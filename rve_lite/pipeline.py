"""Segment-based pipeline with crash-resume (job.json manifests).

Two execution modes, decided at prepare() time and frozen into the manifest:
  "two"    - Pass A (restorations + interpolation) then Pass B (upscale).
             Required whenever 3+ models are chained (4-model stacks segfault).
  "single" - interpolation + upscale in ONE backend run (safe with 2 models).
             No passA intermediates, one model load per segment.

Cleanup contract (user rules, 2026-12-07/08):
  * a segment's passA is deleted as soon as its passB exists
  * the newest intermediate file (highest mtime) is ALWAYS kept
  * src/ segments stay until the job completes; on any failure/pause nothing is deleted
  * model files are never touched; the app never deletes job folders
"""
import json
import os
import threading
import time

from . import backend_runner as br
from . import engine as eng
from . import ffmpeg_utils as fu
from . import models_registry as mr

SEG_SECONDS = 1200.0  # default only; prepare() takes it from settings

# One cached native Engine for the app process: the loaded RIFE/upscale models
# and the captured MIGX/RIFE graphs survive between jobs when the relevant
# settings are unchanged (saves the reload + graph capture on every new job).
# Keyed by engine configuration (not dedup/encoder/output settings); an entry
# is replaced (and the old Engine dropped) when the configuration changes.
_ENGINE_CACHE = {}
_ENGINE_CACHE_LOCK = threading.Lock()


def clear_engine_cache():
    with _ENGINE_CACHE_LOCK:
        _ENGINE_CACHE.clear()


def _get_native_engine(key, log, init_kwargs):
    with _ENGINE_CACHE_LOCK:
        cached = _ENGINE_CACHE.get(key)
        if cached is not None:
            cached.log = log
            log("[engine] reuse cached engine（models/graphs kept）")
            return cached
        if _ENGINE_CACHE:
            _ENGINE_CACHE.clear()          # settings changed: drop old GPU memory
            log("[engine] engine settings changed — reloading models")
        engine = eng.Engine(log, **init_kwargs)
        _ENGINE_CACHE[key] = engine
        return engine




STAGES = ("interpolate", "denoise", "decompress", "upscale")


def _has(s, key):
    """Membership test that works for a plain dict, a Settings object, or anything
    dict-like (`in` on a Settings instance raises TypeError: not a container)."""
    s = s.data if hasattr(s, "data") else s
    try:
        return key in s
    except TypeError:
        return False


def stage_model(settings, key):
    """Model name for a stage, or None when the stage is switched off.

    `use_<key>` is authoritative; older settings files that only carry the model
    name fall back to 'non-empty name means on'.
    """
    s = settings or {}
    name = _val(s, nkey(key))
    if not name:
        return None
    if _has(s, f"use_{key}"):
        return name if _val(s, f"use_{key}") else None
    return name


def nkey(key):
    return "interpolate_model" if key == "interpolate" else f"{key}_model"


VIDEO_EXTS = (".mkv", ".mp4", ".avi", ".mov", ".webm", ".m4v", ".ts", ".flv", ".wmv")


def list_videos(folder):
    """All video files directly inside `folder`, natural-sorted (episode order)."""
    import re as _re
    if not folder or not os.path.isdir(folder):
        return []
    names = [f for f in os.listdir(folder)
             if os.path.splitext(f)[1].lower() in VIDEO_EXTS
             and os.path.isfile(os.path.join(folder, f))]

    def key(n):
        return [int(t) if t.isdigit() else t.lower()
                for t in _re.split(r"(\d+)", n)]

    return [os.path.join(folder, n) for n in sorted(names, key=key)]


def norm_path(p):
    return os.path.normcase(os.path.abspath(p)) if p else ""


def queued_inputs(queue):
    """Normalised input paths already sitting in the render queue.

    Entries are either (manifest, cfg) or (path, cfg) — the lazy folder-mode form.
    """
    out = set()
    for item in queue or []:
        man = None
        if isinstance(item, tuple) and len(item) == 2:
            first = item[0]
            if isinstance(first, str):
                out.add(norm_path(first))
                continue
            man = first
        else:
            man = item
        if isinstance(man, dict) and man.get("input"):
            out.add(norm_path(man["input"]))
    return out


def already_rendered(path):
    """True if an RVE-Lite output for this source already exists next to it."""
    import glob as _glob
    from . import ffmpeg_utils as _fu
    stem = os.path.splitext(os.path.basename(path))[0]
    hits = _glob.glob(os.path.join(os.path.dirname(os.path.abspath(path)),
                                   stem + "_rveLite_*"))
    return bool(hits)


class StopRequested(Exception):
    pass


def even2(v):
    return max(2, int(round(v / 2.0)) * 2)


def effective_scale(settings):
    """Output scale that will actually happen.

    The upscale toggle is authoritative: with the upscale stage off, the engine
    passes frames through untouched (no model, no resize), so the resolution
    multiplier is NOT applied.
    """
    s = settings or {}
    res = float(_val(s, "resolution_multiplier", 1.0) or 1.0)
    if stage_model(s, "upscale") and res > 1.0:
        return res
    return 1.0


def norm_factor(settings):
    """Effective interpolation factor: integer and >= 1.

    RIFE only interpolates by whole factors. The old UI allowed 0.1 steps; the
    native engine rounded while the backend path truncated, so a legacy 1.5
    produced inconsistent frame counts and fps. Normalising once makes engine,
    backend and UI agree.
    """
    f = float(_val(settings, "interpolate_factor", 2.0) or 2.0)
    return float(max(1, int(round(f))))


def target_size(w, h, mult):
    return even2(w * mult), even2(h * mult)


def _val(s, key, default=None):
    try:
        return s.get(key, default)
    except AttributeError:
        return default


def _all(s):
    return s.data if hasattr(s, "data") else s


def _save(job_dir, man):
    tmp = os.path.join(job_dir, "job.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(job_dir, "job.json"))


def load(job_dir):
    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as f:
        return json.load(f)


def _model_path(kind, name, log):
    e = mr.get_entry(kind, name)
    if not e:
        raise RuntimeError(f"model not found: {name}")
    p = e["path"] or mr.ensure_model(e["filename"], e["download"], log)
    if not p:
        raise RuntimeError(f"model missing (download failed): {e['filename']}")
    return p


def _enc_str(s, qp):
    """Encoder from settings; hevc_amf is available but NOT default.

    Hardware AMF ran concurrently with HIP compute caused a GPU hang
    (hipErrorLaunchFailure -> driver TDR) on 2026-12-08, so x265 is the
    stable default and AMF is opt-in only.
    """
    cu = _val(s, "encoder", {}) or {}
    video = cu.get("video", "libx265")
    pix = cu.get("pix_fmt", "yuv420p10le")
    if video.endswith("_amf"):
        if pix not in ("p010le", "yuv420p10le"):
            pix = "p010le"
        qp = int(round(qp))
        # use the encoder the user picked (hevc_amf / av1_amf / h264_amf)
        extra = ""
        if video == "av1_amf":
            # measured at 1440p10: ultralowlatency is both faster AND smaller
            # than the auto default (431 vs 420 fps, 9.60 vs 9.92 MB at qp18).
            # Note AMF's QP scale is wider than x265 CRF: qp~34 ~= crf 18 size.
            extra = " -usage ultralowlatency"
        return (f"-c:v {video}{extra} -rc cqp -qp_i {qp} -qp_p {min(51, qp + 2)} "
                f"-pix_fmt {pix} "
                f"-color_primaries bt709 -color_trc bt709 "
                f"-colorspace bt709 -color_range tv")
    return (f"-c:v {video} -crf {qp:g} "
            f"-preset {cu.get('speed', 'medium')} "
            f"-pix_fmt {pix} "
            f"-color_primaries bt709 -color_trc bt709 "
            f"-colorspace bt709 -color_range tv")


def _newest_intermediate(job_dir):
    """Path of the most recently modified passA_/passB_ file (or None).

    Ties (same mtime) resolve in favour of passB so a just-written passA is
    never treated as \"the newest\" when its passB already exists.
    """
    newest, key = None, None
    try:
        for f in os.listdir(job_dir):
            if f.startswith(("passA_", "passB_")):
                p = os.path.join(job_dir, f)
                try:
                    t = os.path.getmtime(p)
                except OSError:
                    continue
                k = (t, 1 if f.startswith("passB_") else 0)
                if key is None or k > key:
                    newest, key = p, k
    except OSError:
        pass
    return newest


def _drop_pass_a(job_dir, seg, log):
    """Delete this segment's passA unless it is the newest intermediate."""
    pa = os.path.join(job_dir, seg.get("pa") or "")
    if not seg.get("pa") or not os.path.isfile(pa):
        return
    if os.path.normcase(pa) == os.path.normcase(_newest_intermediate(job_dir) or ""):
        return
    try:
        os.remove(pa)
        log(f"[cleanup] removed {seg['pa']}")
    except OSError as e:
        log(f"[cleanup] skip {seg['pa']}: {e}")


def prepare(input_path, settings, job_dir=None):
    info = fu.probe(input_path)
    job_id = time.strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.dirname(os.path.abspath(input_path)) or "."
    job_dir = job_dir or os.path.join(base_dir, "RVELite_jobs", job_id)
    os.makedirs(job_dir, exist_ok=True)

    seg_sec = float(_val(settings, "segment_seconds", SEG_SECONDS) or 0)
    if seg_sec <= 0:
        # 0 = 不分段：直接讀原檔，唔切片（省時省空間，但斷點粒度 = 整條片）
        seg_srcs = [os.path.abspath(input_path)]
    else:
        seg_srcs = fu.split(input_path, seg_sec, os.path.join(job_dir, "src"))

    # integer factor only (RIFE); a legacy fractional value is normalised
    factor = norm_factor(settings) if stage_model(settings, "interpolate") else 1.0
    res = float(_val(settings, "resolution_multiplier", 2.0))
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_fps = max(1, round(info["fps"] * factor))
    _w, h = target_size(info["width"], info["height"], effective_scale(settings))

    n_models = sum(1 for k in STAGES if stage_model(settings, k))
    want_single = bool(_val(settings, "single_pass", False))
    # single-pass only safe for <=2 models; anything heavier must stay two-pass
    pass_mode = "single" if (want_single and n_models <= 2) else "two"

    man = {
        "input": os.path.abspath(input_path),
        "output": os.path.join(base_dir, f"{stem}_rveLite_{h}p{out_fps}fps.mkv"),
        "job_dir": job_dir,
        "info": info,
        "settings": json.loads(json.dumps(_all(settings))),
        "pass_mode": pass_mode,
        "engine": _val(settings, "engine", "native"),
        "segment_seconds": seg_sec,
        "segments": [
            {"src": s, "a": "pending", "b": "pending",
             "pa": f"passA_{i:03d}.mkv", "pb": f"passB_{i:03d}.mkv"}
            for i, s in enumerate(seg_srcs)
        ],
        "state": "prepared",
    }
    _save(job_dir, man)
    return man


def run(man, settings, on_log=print, on_progress=None, stop_flag=None, job_dir=None):
    job_dir = job_dir or man["job_dir"]
    s = settings
    on_log = on_log or (lambda *_: None)      # run() must survive on_log=None

    # mode is frozen in the manifest so a resume never switches pipelines
    pass_mode = man.get("pass_mode", "two")
    engine_mode = man.get("engine", _val(s, "engine", "native"))

    # fail fast instead of rendering for minutes and only then discovering that
    # the source file (needed for the audio copy) walked away
    if not os.path.isfile(man["input"]) and not any(
            sg.get("b") == "done" for sg in man.get("segments") or []):
        man["state"] = "failed"
        _save(job_dir, man)
        raise RuntimeError(f"輸入檔唔存在（或者已經被移走）：{man['input']}")

    _interp_name = stage_model(s, "interpolate")
    interp = _model_path("interpolate", _interp_name, on_log) if _interp_name else None
    raw_factor = float(_val(s, "interpolate_factor", 2.0))
    factor = norm_factor(s) if interp else 1.0
    if interp and abs(raw_factor - factor) > 1e-9:
        on_log(f"[factor] {raw_factor:g} normalised to {factor:g} "
               "(RIFE only interpolates by whole factors)")
    n = int(factor)
    res = effective_scale(s)      # upscale 未開 → 1.0（同 prepare／預覽一致）

    _up_name = stage_model(s, "upscale")
    up = _model_path("upscale", _up_name, on_log) if (res > 1.0 and _up_name) else None
    # the registry holds both 2x and 4x models: the engine must render at the
    # model's native scale; the remux downscales back to `res` when they differ
    _up_entry = mr.get_entry("upscale", _up_name) if _up_name else None
    up_scale = float(_up_entry["scale"]) if _up_entry and _up_entry.get("scale") else 2.0
    need_rescale = res > 1.0 and abs(res - up_scale) > 1e-6
    cu = _val(s, "encoder", {}) or {}
    inter_qp = 16.0 if need_rescale else float(cu.get("quality", 22.0))

    rest = []
    for _k in ("denoise", "decompress"):
        _n = stage_model(s, _k)
        if _n:
            rest.append(_model_path(_k, _n, on_log))
    tiling = _val(s, "tilesize") if _val(s, "tiling") else None

    man["state"] = "running"
    _save(job_dir, man)
    total = len(man["segments"])
    t_job = time.time()
    done_before = sum(1 for x in man["segments"] if x["b"] == "done")
    seg_times = []
    # render kwargs / engine config resolved once (shared by all segments)
    _dedup = _val(s, "dedup_mse", 0)
    _dedup_mse = int(_dedup) if _dedup else 0
    _dedup_mode = str(_val(s, "dedup_mode", "兩個") or "兩個")
    _dedup_up = _dedup_mode in ("只放大", "兩個")
    _dedup_rife = _dedup_mode in ("只補幀", "兩個")
    use_migraphx = bool(_val(s, "use_migraphx", True))
    migx_tune = str(_val(s, "migx_tune", "default") or "default")
    rife_drba = bool(_val(s, "rife_drba", True))
    rife_drba_div = int(_val(s, "rife_drba_div", 4) or 4)
    _ens = bool(_val(s, "ensemble", False))
    up_render = up if res > 1.0 else None

    # one engine for the whole job (and cached across jobs when config is the
    # same): models load once, not once per segment/new job
    native_engine = None
    if engine_mode == "native":
        init_kwargs = dict(
            vram_fraction=float(_val(s, "vram_fraction", 0.8)),
            frame_yield_ms=float(_val(s, "frame_yield_ms", 2.0)),
            edge_aa=float(_val(s, "edge_aa", 0.0)),
            gpu_id=int(float(_val(s, "pytorch_gpu_id", 0))),
        )
        engine_key = (
            eng.Engine, init_kwargs["vram_fraction"], init_kwargs["frame_yield_ms"],
            init_kwargs["edge_aa"], init_kwargs["gpu_id"],
            interp, up_render, _ens, use_migraphx, migx_tune,
            rife_drba, rife_drba_div,
        )
        native_engine = _get_native_engine(engine_key, on_log, init_kwargs)

    for idx, seg in enumerate(man["segments"]):
        if stop_flag is not None and stop_flag.is_set():
            raise StopRequested()
        if seg["b"] == "done":
            continue
        t_seg = time.time()
        pa = os.path.join(job_dir, seg["pa"])
        pb = os.path.join(job_dir, seg["pb"])

        if engine_mode == "native":
            # own frame loop: restorations -> RIFE -> upscale, one pass, no passA
            if on_log:
                on_log(f"[native] segment {idx + 1}/{total}: {os.path.basename(seg['src'])}")
            en = native_engine
            kwargs = dict(
                rife_path=interp,
                upscale_path=up_render,
                restorations=rest,
                factor=n,
                out_scale=up_scale,
                ensemble=_ens,
                encoder_args=_enc_str(s, inter_qp),
                dedup_mse=_dedup_mse,
                dedup_up=_dedup_up,
                dedup_rife=_dedup_rife,
                use_migraphx=use_migraphx,
                migx_tune=migx_tune,
                rife_drba=rife_drba,
                rife_drba_div=rife_drba_div,
                on_progress=((lambda fps, fr_, el, i=idx, t=total: on_progress(fps, fr_, el, i, t, "native"))
                             if on_progress else None),
                stop_flag=stop_flag)
            try:
                rc, _wall = en.render(seg["src"], pb, **kwargs)
            except Exception as e:  # noqa: BLE001 - transient GPU faults are common here
                on_log(f"[native] segment {idx + 1}/{total} failed ({e}); retrying once")
                try:
                    eng.torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(3)
                if stop_flag is not None and stop_flag.is_set():
                    raise StopRequested()
                rc, _wall = en.render(seg["src"], pb, **kwargs)
            if stop_flag is not None and stop_flag.is_set():
                raise StopRequested()
            if rc != 0 or not os.path.isfile(pb):
                seg["a"] = seg["b"] = "failed"
                _save(job_dir, man)
                raise RuntimeError(f"native render failed (segment {idx + 1}/{total}, rc={rc})")
            seg["a"] = seg["b"] = "done"
            man["dedup_rate"] = getattr(en, "last_dedup_rate", 0.0)
            _save(job_dir, man)
            seg_times.append(time.time() - t_seg)
            continue

        if pass_mode == "single":
            # interpolation + upscale in one backend run
            if seg["a"] != "done":
                args = br.build_args(seg["src"], pb, interpolate=interp, factor=n,
                                     upscale=up, resolution_multiplier=res,
                                     restorations=rest, tiling=tiling,
                                     ensemble=_val(s, "ensemble"),
                                     gpu_id=_val(s, "pytorch_gpu_id", 0),
                                     encoder=_enc_str(s, inter_qp))
                on_log(f"[single] segment {idx + 1}/{total}")
                rc = br.run(args, on_line=on_log, on_progress=on_progress,
                            stop_flag=stop_flag, seg=(idx, total, "single"))
                if stop_flag is not None and stop_flag.is_set():
                    raise StopRequested()
                if rc != 0:
                    seg["a"] = seg["b"] = "failed"
                    _save(job_dir, man)
                    raise RuntimeError(f"render failed (segment {idx + 1}/{total}, rc={rc})")
                seg["a"] = seg["b"] = "done"
                _save(job_dir, man)
        else:
            if seg["a"] != "done":
                args = br.build_args(seg["src"], pa, interpolate=interp, factor=n,
                                     restorations=rest, tiling=tiling,
                                     ensemble=_val(s, "ensemble"),
                                     gpu_id=_val(s, "pytorch_gpu_id", 0),
                                     encoder=_enc_str(s, inter_qp))
                on_log(f"[passA] segment {idx + 1}/{total}: {os.path.basename(seg['src'])}")
                rc = br.run(args, on_line=on_log, on_progress=on_progress,
                            stop_flag=stop_flag, seg=(idx, total, "A"))
                if stop_flag is not None and stop_flag.is_set():
                    raise StopRequested()
                if rc != 0:
                    seg["a"] = "failed"
                    _save(job_dir, man)
                    raise RuntimeError(f"pass A failed (segment {idx + 1}/{total}, rc={rc})")
                seg["a"] = "done"
                _save(job_dir, man)

            if up is not None and seg["b"] != "done":
                args = br.build_args(pa, pb, upscale=up,
                                     resolution_multiplier=max(2.0, res),
                                     tiling=tiling,
                                     gpu_id=_val(s, "pytorch_gpu_id", 0),
                                     encoder=_enc_str(s, inter_qp))
                on_log(f"[passB] segment {idx + 1}/{total}")
                rc = br.run(args, on_line=on_log, on_progress=on_progress,
                            stop_flag=stop_flag, seg=(idx, total, "B"))
                if stop_flag is not None and stop_flag.is_set():
                    raise StopRequested()
                if rc != 0:
                    seg["b"] = "failed"
                    _save(job_dir, man)
                    raise RuntimeError(f"pass B failed (segment {idx + 1}/{total}, rc={rc})")
                seg["b"] = "done"
                _save(job_dir, man)
                # pass A of this segment is now disposable (newest one is protected)
                _drop_pass_a(job_dir, seg, on_log)

        seg_times.append(time.time() - t_seg)

    try:
        parts = []
        for seg in man["segments"]:
            # final artefact: pass B if it exists, else pass A.
            # (The native engine only ever writes pass B, so keying off the stage
            #  list used to fail with "no rendered segments to concat".)
            for c in (seg["pb"], seg["pa"]):
                p = os.path.join(job_dir, c)
                if os.path.isfile(p) and os.path.getsize(p) > 0:
                    parts.append(p)
                    break
        if not parts:
            raise RuntimeError("no rendered segments to concat")

        if not os.path.isfile(man["input"]):
            raise RuntimeError(
                f"原本嘅輸入檔唔見咗，冇辦法 copy 音軌：\n{man['input']}\n"
                "（可能被移動、改名或者刪除）\n"
                "把檔案放返原位，再按 Start 續跑即可 — 視訊已經 render 好，只會重做 remux。")

        merged = os.path.join(job_dir, "merged.mkv")
        on_log(f"[concat] {len(parts)} part(s)")
        fu.concat(parts, merged, workdir=job_dir)

        vf = None
        if need_rescale:
            tw, th = target_size(man["info"]["width"], man["info"]["height"], res)
            vf = f"scale={tw}:{th}:flags=lanczos"
        # post-process sharpening (unsharp mask); sharp = percent (B3/Compact auto p100)
        _sharp = _val(s, "sharp", None)
        if _sharp and float(_sharp) > 0:
            _u = f"unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount={float(_sharp) / 100.0}"
            vf = (vf + "," + _u) if vf else _u
        fps_out = None  # integer factor: the encoded stream already carries fps*n
        on_log(f"[final] remux (audio={cu.get('audio', 'copy_audio')}, vf={vf}, fps={fps_out})")
        fu.remux_final(merged, man["input"], man["output"],
                       audio=cu.get("audio", "copy_audio"),
                       audio_bitrate=cu.get("audio_bitrate", "192k"),
                       vf=vf, fps=fps_out,
                       crf=float(cu.get("quality", 22.0)),
                       vcodec=cu.get("video", "hevc_amf"),
                       preset=cu.get("speed", "medium"),
                       pix_fmt=cu.get("pix_fmt", "p010le"))

        # a job is only finished when the final file is really on disk
        if not (os.path.isfile(man["output"]) and os.path.getsize(man["output"]) > 0):
            raise RuntimeError(f"最終輸出檔冇產生：{man['output']}")
    except Exception:
        man["state"] = "failed"
        _save(job_dir, man)
        raise
    man["state"] = "done"
    _save(job_dir, man)

    # only a completed job may be cleaned; the newest intermediate never is
    if not _val(s, "keep_intermediate", True):
        keep = _newest_intermediate(job_dir)
        for fname in os.listdir(job_dir):
            if fname.startswith(("passA_", "passB_", "merged")) or fname == "concat_list.txt":
                p = os.path.join(job_dir, fname)
                if keep and os.path.normcase(p) == os.path.normcase(keep):
                    continue
                try:
                    os.remove(p)
                except OSError:
                    pass
    return man["output"]
