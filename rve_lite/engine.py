"""Native frame engine for RVE-Lite: ffmpeg -> restorations -> RIFE -> upscale -> ffmpeg.

Replaces the RVE 2.4.1 backend subprocess. Measured 74.8 ms/frame vs 152.8 ms/frame
for the same work through the RVE backend (2.04x), because the per-frame plumbing
(shared-memory queues, 10-bit<->RGB round trips, per-frame clone) is gone.

All models still run on the same PyTorch ROCm 10.1 venv.
"""
import os
import queue
import re
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import rife_model as rm
from .ffmpeg_utils import bt709_output_args, decode_scale_filter

import shutil as _sw, os as _so
FFMPEG = (_so.environ.get("RVELITE_FFMPEG") or _sw.which("ffmpeg")
          or r"C:\RVE-2.4.1\bin\ffmpeg.exe")
RVE_BACKEND = r"C:\RVE-2.4.1\backend"

_probe_re = re.compile(r", (\d{2,5})x(\d{2,5})")
_fps_re = re.compile(r"([\d.]+) fps")

# MIGraphX fp16 wins at 720p+ input (0.73x vs torch fp16); below the 256-720p
# cross-over torch fp16 is faster, so the render loop falls back there.
MIGX_MIN_H = 720


def probe(path):
    out = subprocess.run([FFMPEG, "-hide_banner", "-i", path],
                         capture_output=True, text=True, errors="replace").stderr
    w = h = None
    m = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", out)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
    f = _fps_re.search(out)
    # "yuv420p(tv, bt709, progressive)": range, then colorspace (bt709
    # implies primaries/transfer bt709). None when untagged -> decode
    # falls back to bt709 limited (see decode_scale_filter).
    color_space = color_range = None
    m = re.search(r"Video:.*?,\s*[a-z0-9]+\(([^)]*)\)", out)
    if m:
        toks = [t.strip() for t in m.group(1).split(",")]
        if toks and toks[0] in ("tv", "pc"):
            color_range = toks[0]
        if len(toks) > 1 and toks[1] in ("bt709", "bt470bg", "smpte170m",
                                         "smpte240m", "bt2020", "bt2020nc",
                                         "bt2020c", "bt601"):
            color_space = toks[1]
    return {"width": w or 1280, "height": h or 720,
            "fps": float(f.group(1)) if f else 23.976,
            "color_space": color_space, "color_range": color_range}


def _load_spandrel(path):
    try:
        from spandrel import ModelLoader  # pip package (Linux)
    except ImportError:
        if RVE_BACKEND not in sys.path:
            sys.path.insert(0, RVE_BACKEND)
        from src.pytorch.spandrel import ModelLoader  # Windows RVE backend fallback
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # nested training checkpoints need full unpickle
        sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "params" in sd:
        sd = sd["params"]
    m = ModelLoader().load_from_state_dict(sd).model.eval()
    return m.cuda().half()


def _frames_per_pair(factor):
    """factor 2 -> 2 (one mid frame), factor 1 -> 1 (no interpolation)."""
    return max(1, int(round(float(factor))))


class Engine:
    """One process handles one segment end to end."""

    def __init__(self, log=print, vram_fraction=0.80, frame_yield_ms=0.0,
                 low_priority=True, rife_batch_pairs=1, edge_aa=0.0,
                 debug_timing=False, gpu_id=None, nv12_buffers=2, span_nhwc=False):
        self.log = log
        self.span_nhwc = bool(span_nhwc)
        if gpu_id is not None and int(gpu_id) >= 0:
            try:
                torch.cuda.set_device(int(gpu_id))
                self.log(f"[engine] GPU {int(gpu_id)}: {torch.cuda.get_device_name(int(gpu_id))}")
            except Exception as e:  # noqa: BLE001
                self.log(f"[engine] gpu_id not applied: {e}")
        self.dev = torch.device("cuda")
        self.last_dedup_rate = 0.0
        self._rife_cache = {}
        self._up_cache = {}
        self.frame_yield_ms = float(frame_yield_ms)
        self.rife_batch_pairs = max(1, int(rife_batch_pairs))
        # Pinned NV12 buffer pool depth (2 = double buffer). Larger pools
        # absorb burst flushes from rife_batch_pairs>1, at the cost of a
        # few MB of pinned RAM per extra buffer.
        self.nv12_buffers = max(2, int(nv12_buffers))
        self.edge_aa = float(edge_aa)      # 0 = off; else blend strength at detected edges
        self.debug_timing = bool(debug_timing)
        # Keep headroom for the desktop compositor: without a cap, batched 1440p
        # activations filled the 16 GB card and made the screen stutter.
        try:
            torch.cuda.set_per_process_memory_fraction(float(vram_fraction))
            self.log(f"[engine] VRAM cap: {vram_fraction:.0%} of the GPU")
        except Exception as e:  # noqa: BLE001
            self.log(f"[engine] VRAM cap not applied: {e}")
        if low_priority:
            try:
                import ctypes
                BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
                k = ctypes.windll.kernel32
                k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
                self.log("[engine] process priority: below normal (desktop stays responsive)")
            except Exception as e:  # noqa: BLE001
                self.log(f"[engine] priority not changed: {e}")

    def _syncd(self):
        """In debug mode only: make the per-stage timings honest (GPU work is async)."""
        if self.debug_timing:
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass

    # ---------- model loading ----------
    def _interp(self, path, factor, ensemble, drba=False, drba_div=2):
        drba_div = int(drba_div) if int(drba_div) in (1, 2, 4) else 2
        key = (path, bool(ensemble), bool(drba), drba_div if drba else 0)
        if key not in self._rife_cache:
            m = rm.load_model(path, "cuda")
            if isinstance(m, tuple):
                m = m[0]
            m = m.eval()
            f10 = rm.Frame10(m, self.dev, "fp16", ensemble, False)
            if drba:
                if ensemble:
                    self.log("[drba] off (ensemble=True; DRBA 只支援單向 fp16)")
                elif not getattr(m, "use_encode", False) or m.encode is None:
                    self.log("[drba] off (模型冇 encode head，fallback plain RIFE)")
                else:
                    from .drba import DrbaFrame
                    try:
                        f10 = DrbaFrame(f10, div=drba_div)
                        self.log("[drba] on (div=%d, streaming)" % drba_div)
                    except Exception as e:  # noqa: BLE001
                        self.log(f"[drba] off ({e}; fallback plain RIFE)")
            self._rife_cache[key] = f10
        return self._rife_cache[key]

    def _fallback_pth_upscale(self):
        """First available pth upscale model (AniScale2S) for ONNX fallback paths."""
        try:
            from . import models_registry as mr
            for e in mr.list_models("upscale"):
                p = e.get("path")
                if p and str(e.get("filename", "")).lower().endswith((".pth", ".pt", ".safetensors")):
                    return p
        except Exception:  # noqa: BLE001
            pass
        return None

    def _upscaler(self, path, use_migraphx=False, migx_tune="default", span_nhwc=False):
        key = (path, bool(use_migraphx), migx_tune, bool(span_nhwc))
        if key not in self._up_cache:
            if str(path).lower().endswith(".onnx"):
                if use_migraphx:
                    if span_nhwc:
                        try:
                            from .span_upscaler import SpanNHWCUpscaler
                            m = SpanNHWCUpscaler(path)
                            self.log("[span] custom NHWC kernels 啟用 (720p→1440p)")
                            self._up_cache[key] = m
                            return m
                        except Exception as e:  # noqa: BLE001 - never fatal
                            self.log(f"[span] span_nhwc init failed ({e}); fallback MIGX")
                    from .migx_upscaler import MIGXNV12Onnx
                    try:
                        m = MIGXNV12Onnx(path, tune=migx_tune)
                        self._up_cache[key] = m
                        return m
                    except Exception as e:  # noqa: BLE001 - never fatal, pth fallback next
                        self.log(f"[migx] ONNX NV12 wrapper init failed ({e}); fallback pth")
                else:
                    self.log("[migx] ONNX model 只支援 MIGX（720p+）；fallback pth torch fp16")
                fb = self._fallback_pth_upscale()
                if fb and os.path.abspath(fb) != os.path.abspath(path):
                    self.log(f"[migx] ONNX fallback → {os.path.basename(fb)}")
                    m = self._upscaler(fb, use_migraphx=use_migraphx, migx_tune=migx_tune)
                    self._up_cache[key] = m
                    return m
                raise RuntimeError(f"ONNX upscaler needs MIGraphX (no pth fallback): {path}")
            m = _load_spandrel(path)
            if use_migraphx:
                from .migx_upscaler import MIGXNV12
                try:
                    m = MIGXNV12(m, src=path, tune=migx_tune)
                except Exception as e:  # noqa: BLE001 - never fatal, RGB wrapper next
                    self.log(f"[migx] NV12 wrapper init failed ({e}); 用 RGB wrapper")
                    from .migx_upscaler import MIGXUp
                    m = MIGXUp(m, src=path, tune=migx_tune)
            self._up_cache[key] = m
        return self._up_cache[key]

    # ---------- segment render ----------
    def render(self, src, out, *, rife_path=None, upscale_path=None, restorations=(),
               factor=2, ensemble=False, encoder_args="", on_progress=None,
               stop_flag=None, out_scale=2.0, dedup_mse=0, dedup_mse_rife=None,
               dedup_up=True, dedup_rife=True,
               use_migraphx=False, migx_tune="default",
               rife_drba=False, rife_drba_div=2):
        info = probe(src)
        W, H, fps = info["width"], info["height"], info["fps"]
        n = _frames_per_pair(factor)
        out_fps = fps * n

        rest = []  # restorations deleted
        fr = (self._interp(rife_path, n, ensemble,
                           drba=bool(rife_drba), drba_div=rife_drba_div)
              if (rife_path and n > 1) else None)
        has_drba = bool(getattr(fr, "is_drba", False))
        if has_drba:
            fr.reset()   # fresh streaming state per segment / retry
        up = None
        if upscale_path:
            use_mig = bool(use_migraphx) and H >= MIGX_MIN_H
            if use_migraphx:
                self.log("[migx] %s (input %dx%d, tune=%s)" % (
                    "on" if use_mig else "off — below %dp cross-over, torch fp16" % MIGX_MIN_H,
                    W, H, migx_tune))
            span_ok = (self.span_nhwc and use_mig
                       and str(upscale_path).lower().endswith(".onnx")
                       and (W, H) == (1280, 720))
            if self.span_nhwc and use_mig and upscale_path and not span_ok:
                self.log("[span] span_nhwc 只支援 1280x720 → fallback MIGX")
            up = self._upscaler(upscale_path, use_migraphx=use_mig, migx_tune=migx_tune,
                                span_nhwc=span_ok)
        # NV12-direct: the MIGX graph does upscale + BT.709 + uint8 in one go
        # and returns NV12 frame bytes; the engine fills the pinned encoder
        # slot straight from host memory (no to_nv12, no 44MB fp32 round trip,
        # and the ctypes run releases the GIL so the writer never starves).
        # edge_aa needs an RGB intermediate frame -> force the RGB path there.
        nv12_up = False
        if up is not None and getattr(up, "nv12_direct", False):
            if self.edge_aa > 0:
                if getattr(up, "requires_nv12", False):
                    self.log("[migx] edge_aa=%.2f 被忽略（ONNX model 只支援 NV12-direct）"
                             % self.edge_aa)
                    nv12_up = True
                else:
                    up.use_rgb_only()
                    self.log("[migx] NV12-direct off (edge_aa>0 需要 RGB 中間幀)")
            else:
                nv12_up = True
                self.log("[migx] NV12-direct on (BT.709 融合入 graph; ctypes GIL-free run)")

        # output size follows the upscale model's native scale (the registry has
        # both 2x and 4x models); without an upscale model, frames pass through
        if up is not None:
            ow, oh = int(round(W * float(out_scale))), int(round(H * float(out_scale)))
        else:
            ow, oh = W, H
        # Upscaler always consumes fp16 (`up(t.half())`), so DRBA can skip its
        # fp16->fp32 cast when an upscaler follows (the round-trip was lossless).
        if hasattr(fr, "fp16_out"):
            fr.fp16_out = up is not None

        # Decode with the probed matrix/range (scale in_color_matrix; ffmpeg
        # -i -color_* flags do not change decode). to_nv12 below encodes
        # BT.709 limited, so the rawvideo input must be tagged BT.709 --
        # output-side flags alone leave "bt709/unknown/unknown" metadata.
        self.log("[engine] color: input %s/%s -> decode %s, encode bt709 limited"
                 % (info.get("color_space"), info.get("color_range"),
                    decode_scale_filter(W, H, info)))
        rd = subprocess.Popen(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", src,
             "-map", "0:v:0", "-vf", decode_scale_filter(W, H, info),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE)
        wargs = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{ow}x{oh}",
                 "-r", f"{out_fps:.6f}"]
        wargs += bt709_output_args()  # input options: tag the rawvideo frames
        wargs += ["-i", "-"]
        wargs += encoder_args.split()
        wargs += ["-an", out]
        wr = subprocess.Popen(wargs, stdin=subprocess.PIPE)

        q_in = queue.Queue(maxsize=24)
        q_out = queue.Queue(maxsize=16)
        DONE = object()
        stat = {"frames": 0, "t_rife": 0.0, "t_up": 0.0, "t_rest": 0.0,
                "error": "", "read_error": "",
                "n_rife": 0, "n_upf": 0, "n_dup": 0, "t_put": 0.0,
                "t_wr_write": 0.0, "t_wr_ev": 0.0, "t_join": 0.0, "t_encwait": 0.0}
        t_start = time.perf_counter()

        if dedup_mse_rife is None:   # back-compat: one threshold for both stages
            dedup_mse_rife = dedup_mse if dedup_rife else 0
        if not dedup_up:
            dedup_mse = 0
        if not dedup_rife:
            dedup_mse_rife = 0
        need_l4 = (dedup_mse > 0 or dedup_mse_rife > 0) or has_drba

        # ---- pinned input ring + non-blocking H2D ----
        # Reader fills a pinned host buffer (instead of a pageable numpy frame)
        # and the render thread enqueues the H2D copy on the default stream with
        # non_blocking=True (returns immediately; the GPU copy overlaps the CPU
        # launching RIFE). A slot is handed back to the reader after its copy
        # event is recorded; the reader synchronises that event before
        # overwriting the slot. No extra GPU stream is created: a non-default
        # torch stream doing real GPU work triggers the known ROCm
        # hipErrorLaunchFailure bug alongside MIGX ctypes.
        IN_RING = 4
        in_buffers = [torch.empty((H, W, 3), dtype=torch.uint8, pin_memory=True)
                      for _ in range(IN_RING)]
        in_views = [b.numpy() for b in in_buffers]
        in_events = [torch.cuda.Event() for _ in range(IN_RING)]
        in_ready = [False] * IN_RING
        in_free = queue.Queue()
        for _i in range(IN_RING):
            in_free.put(_i)

        def reader():
            fs = W * H * 3
            try:
                while True:
                    slot = in_free.get()
                    if in_ready[slot]:
                        in_events[slot].synchronize()
                        in_ready[slot] = False
                    buf = rd.stdout.read(fs)
                    if len(buf) < fs:
                        break
                    item = in_views[slot]
                    item[:] = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                    if need_l4:
                        # 1/4-res luma for dedup MSE + scene-cut checks: computed
                        # once here on the reader thread (hidden under GPU work)
                        # instead of two slow reductions on the render thread.
                        l4 = item[::4, ::4].mean(axis=2, dtype=np.float32)
                        q_in.put((slot, l4))
                    else:
                        q_in.put((slot, None))
            except Exception as e:  # noqa: BLE001 - decoder died: report, never hang
                stat["read_error"] = str(e)
                self.log(f"[engine] reader failed (decoder died?): {e}")
            finally:
                q_in.put(DONE)      # the main loop must always terminate

        def writer():
            try:
                while True:
                    it = q_out.get()
                    if it is DONE:
                        break
                    if isinstance(it, tuple):
                        idx, ev, view = it
                        if ev is not None:
                            _t0 = time.perf_counter()
                            ev.synchronize()    # wait for the async pinned copy
                            stat["t_wr_ev"] += time.perf_counter() - _t0
                        _t0 = time.perf_counter()
                        wr.stdin.write(view)
                        stat["t_wr_write"] += time.perf_counter() - _t0
                        _release_ref(idx)       # buffer reusable again
                    else:
                        _t0 = time.perf_counter()
                        wr.stdin.write(it)      # plain bytes (legacy path)
                        stat["t_wr_write"] += time.perf_counter() - _t0
                    stat["frames"] += 1
                    if on_progress and stat["frames"] % 8 == 0:
                        el = time.perf_counter() - t_start
                        on_progress(int(stat["frames"] / max(el, 1e-6)),
                                    stat["frames"], el)
            except Exception as e:  # noqa: BLE001 - encoder died: fail loudly
                stat["error"] = str(e)
                self.log(f"[engine] writer failed (encoder died?): {e}")
                while True:          # drain so the producer never blocks
                    it = q_out.get()
                    if it is DONE:
                        break
                    if isinstance(it, tuple):
                        _release_ref(it[0])

        threading.Thread(target=reader, daemon=True).start()
        tw = threading.Thread(target=writer, daemon=True)
        tw.start()

        dbg = {}
        debug = bool(self.debug_timing)

        def _qput(o):
            if debug:
                _t0 = time.perf_counter()
                q_out.put(o)
                stat["t_put"] += time.perf_counter() - _t0
            else:
                q_out.put(o)

        def _dbg(k, t0):
            if debug:
                dbg[k] = dbg.get(k, 0.0) + (time.perf_counter() - t0)

        def to_gpu(slot):
            src = in_buffers[slot]
            dst = torch.empty((H, W, 3), dtype=torch.uint8, device=self.dev)
            dst.copy_(src, non_blocking=True)   # pinned -> GPU, async on default stream
            in_events[slot].record()            # stream order: after the copy
            in_ready[slot] = True
            in_free.put(slot)       # reader may reuse after ev completes
            return (dst.permute(2, 0, 1).unsqueeze(0).float().div_(255.0))

        # ---- NV12 output: halves PCIe bytes vs RGB (1.5 B/px). Pinned
        # ---- buffers + copy stream keep the transfer off the main loop.
        # Buffer slots are reference-counted: every queued output item holds one
        # ref (released by the writer after the pipe write), and `prev_up` holds
        # one more while dedup copies may still need it. A slot is reused only
        # at refcount 0, so the producer can never overwrite a frame the writer
        # is still encoding (the old semaphore scheme double-released prev_up
        # and tore frames under encoder backpressure).
        fr_bytes = ow * oh * 3 // 2
        copy_stream = torch.cuda.Stream()
        nbuf = self.nv12_buffers
        buffers = [torch.empty(fr_bytes, dtype=torch.uint8, pin_memory=True)
                   for _ in range(nbuf)]
        views = [b.numpy() for b in buffers]
        evs = [torch.cuda.Event() for _ in range(nbuf)]
        slot_refs = [0] * nbuf
        slot_cv = threading.Condition()
        buf_cursor = 0

        def _release_ref(idx):
            with slot_cv:
                slot_refs[idx] -= 1
                if slot_refs[idx] <= 0:
                    slot_refs[idx] = 0
                    slot_cv.notify_all()

        def _reserve_slot():
            nonlocal buf_cursor
            with slot_cv:
                while True:
                    for k in range(nbuf):
                        idx = (buf_cursor + k) % nbuf
                        if slot_refs[idx] == 0:
                            slot_refs[idx] = 1     # ref for the queued item
                            buf_cursor = (idx + 1) % nbuf
                            return idx
                    slot_cv.wait()

        def _put_copy(item):
            """Queue a duplicate of an already-encoded frame (dedup path)."""
            with slot_cv:
                slot_refs[item[0]] += 1
            _qput(item)

        def to_nv12(t):
            """t: (N,3,H,W) float 0-1 on GPU -> [(idx, ev, view)] NV12 frames.

            BT.709 limited range. The GPU->pinned copy runs on copy_stream; the
            main loop never waits for it, so the transfer overlaps the next frame's
            inference. Writer syncs ev before writing and then releases the slot.
            """
            rn = t[:, 0:1]
            gn = t[:, 1:2]
            bn = t[:, 2:3]
            Yn = 0.2126 * rn + 0.7152 * gn + 0.0722 * bn
            Y = (16.0 + 219.0 * Yn).clamp(0, 255).to(torch.uint8)
            U = (128.0 + 224.0 * ((bn - Yn) / 1.8556)).clamp(0, 255)
            V = (128.0 + 224.0 * ((rn - Yn) / 1.5748)).clamp(0, 255)
            U = F.avg_pool2d(U, 2)
            V = F.avg_pool2d(V, 2)
            # dim=-1 (last axis) interleaves U,V per sample. dim=3 inserted the
            # axis before W/2 -> each row became [all U | all V] = chroma was
            # scrambled (colour collapse). Fixed 2026-12-30.
            UV = torch.stack([U, V], dim=-1).reshape(
                t.shape[0], 1, t.shape[2] // 2, t.shape[3]).to(torch.uint8)
            gpu = torch.cat([Y.flatten(1), UV.flatten(1)], dim=1)
            # `gpu` is allocated on the compute stream but read asynchronously on
            # copy_stream. Without record_stream the caching allocator may hand
            # the same block to the next op (e.g. MIGX's next H2D output tensor)
            # while the D2H copy is still reading it -> torn frames.
            gpu.record_stream(copy_stream)
            outs = []
            for i in range(gpu.shape[0]):
                idx = _reserve_slot()
                copy_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(copy_stream):
                    buffers[idx].copy_(gpu[i], non_blocking=True)
                    evs[idx].record(copy_stream)
                outs.append((idx, evs[idx], views[idx]))
            return outs

        def _put_nv12_host(row):
            """NV12 bytes from the MIGX graph -> pinned slot, no GPU work.

            The ctypes run is synchronous, so the bytes are already complete
            host memory here; no event is needed (writer only syncs when ev is
            not None). Refcount protocol identical to to_nv12 items, so
            dedup/_put_copy/prev_up all keep working."""
            if row.size != fr_bytes:
                raise ValueError(f"NV12 frame size {row.size} != slot {fr_bytes}")
            idx = _reserve_slot()
            views[idx][:] = row.reshape(views[idx].shape)
            return (idx, None, views[idx])

        prev = None
        first = True
        prev_l4 = None        # previous frame's 1/4-res luma (reader thread)
        prev_up = None        # last upscaled output tuple (idx, ev, view)
        dedup_skipped = 0

        def _set_prev(o):
            nonlocal prev_up
            if o is not None:
                with slot_cv:
                    slot_refs[o[0]] += 1        # prev_up keeps its buffer alive
            if prev_up is not None:
                _release_ref(prev_up[0])        # old prev_up no longer needed
            prev_up = o

        def _mse(a, b):
            # grayscale MSE on the precomputed 1/4-res luma (identical result
            # to subsampling + channel mean on the render thread, ~80x faster).
            return float(np.mean((a - b) ** 2))
        if not rest and up is None:
            self.log("[engine] warning: no models selected")

        # restore_one removed (restorations deleted)

        def _edge_aa(self, y):
            """Anti-alias stair-steps on detected edges only; leave flat areas untouched."""
            g = y.mean(dim=1, keepdim=True)
            k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                             dtype=g.dtype, device=g.device).view(1, 1, 3, 3)
            gx = F.conv2d(g, k, padding=1)
            gy = F.conv2d(g, k.transpose(2, 3), padding=1)
            mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            m = torch.clamp(mag * 6.0, 0.0, 1.0) * self.edge_aa
            blur = F.avg_pool2d(y, 3, stride=1, padding=1)
            return y * (1.0 - m) + blur * m

        def upscale_frames(t):
            """t: (n,3,H,W) float32 -> list of uint8 HWC arrays (n small).

            The retry wraps the whole per-frame unit: a launch failure can surface in
            edge-AA or the CPU transfer, not only in the model forward.
            """
            def _once():
                outs = []
                if up is None:
                    for f in t:
                        outs.append(to_nv12(f.unsqueeze(0))[0])
                    return outs
                t0 = time.perf_counter()
                if nv12_up:
                    # MIGXNV12 sink: the graph's live NV12 output buffer is
                    # copied straight into the pinned encoder slot (saves the
                    # 5.5MB intermediate numpy copy). Returns None on the NV12
                    # path; an RGB tensor means the wrapper fell back.
                    sink_items = []
                    y = up(t.half(), sink=lambda row: sink_items.append(
                        _put_nv12_host(row)))
                    if y is None:
                        _dbg("up_launch", t0)
                        return sink_items
                else:
                    y = up(t.half())
                _dbg("up_launch", t0)
                t0 = time.perf_counter()
                outs.extend(list(to_nv12(_edge_aa(self, y) if self.edge_aa > 0 else y)))
                _dbg("to_nv12", t0)
                return outs

            for attempt in range(3):
                try:
                    with torch.inference_mode():
                        return _once()
                except (torch.AcceleratorError, RuntimeError, ValueError) as e:
                    self.log("[engine] upscale failed (%s: %s), retrying after cache "
                             "flush (%d/3)" % (type(e).__name__, e, attempt + 1))
                    try:
                        torch.cuda.synchronize()
                    except Exception:  # noqa: BLE001
                        pass
                    torch.cuda.empty_cache()
            raise RuntimeError("GPU launch failure persisted after 3 attempts")

        # Frame-by-frame upscale on purpose: batching changes every conv shape,
        # which invalidates MIOpen's kernel cache and triggers a long re-tune.
        # RIFE *can* be batched (few distinct conv shapes) -> rife_batch_pairs.
        pair_buf = []
        src_frames = 0

        def _call_interp(pa, pb, t, reset=False):
            stat["n_rife"] += 1
            if hasattr(fr, "supports_reset"):
                return fr.interp(pa, pb, t, reset=reset)
            return fr.interp(pa, pb, t)

        def flush_pairs():
            nonlocal prev_up  # propagate last upscaled pb to render scope (dedup copy)
            if not pair_buf:
                return
            if len(pair_buf) == 1:
                a, b = pair_buf[0][0], pair_buf[0][1]
            else:
                a = torch.cat([p[0] for p in pair_buf])
                b = torch.cat([p[1] for p in pair_buf])
            has_dup_rife = any(p[3] for p in pair_buf)
            mids = []
            if fr is not None:
                self._syncd()
                t0 = time.perf_counter()
                for attempt in range(3):
                    try:
                        mids = []
                        with torch.inference_mode():
                            for i in range(1, n):
                                if has_dup_rife:
                                    # pair-level RIFE dedup: skip only the dup pairs
                                    for k, (_pa, pb, _dup_up, dup_rife, cut) in enumerate(pair_buf):
                                        if dup_rife:
                                            if hasattr(fr, "reset"):
                                                fr.reset()  # skipped pair: stream broke
                                            mids.append(pb)
                                        else:
                                            mids.append(_call_interp(_pa, pb, i / n, reset=cut))
                                elif has_drba and len(pair_buf) == 1:
                                    p = pair_buf[0]
                                    mids.append(_call_interp(p[0], p[1], i / n, reset=p[4]))
                                else:
                                    stat["n_rife"] += 1
                                    mids.append(fr.interp(a, b, i / n))
                        break
                    except torch.AcceleratorError:
                        self.log("[engine] GPU fault on RIFE, retrying after cache flush "
                                 "(%d/3)" % (attempt + 1))
                        if has_drba:
                            fr.reset()  # state may be half-updated by the failed call
                        try:
                            torch.cuda.synchronize()
                        except Exception:  # noqa: BLE001
                            pass
                        torch.cuda.empty_cache()
                self._syncd()
                stat["t_rife"] += time.perf_counter() - t0
            self._syncd()
            t0 = time.perf_counter()
            for k, (_pa, pb, dup_up, _dup_rife, _cut) in enumerate(pair_buf):
                if dup_up and prev_up is not None:
                    pass
                    # upscale dedup: RIFE ran (or also skipped), upscale copies prev_up
                    for _ in range(n):
                        stat["n_dup"] += 1
                        _put_copy(prev_up)
                else:
                    for m in mids:
                        for o in upscale_frames(m[k:k + 1]):
                            stat["n_upf"] += 1
                            _qput(o)
                    for o in upscale_frames(pb):
                        stat["n_upf"] += 1
                        _qput(o)
                        _set_prev(o)  # last upscaled pb, for dedup copy
            self._syncd()
            stat["t_up"] += time.perf_counter() - t0
            pair_buf.clear()

        while True:
            if stop_flag is not None and stop_flag.is_set():
                break
            if stat["error"] or stat["read_error"]:
                break          # a pipe died; stop feeding it
            t0 = time.perf_counter()
            msg = q_in.get()
            if msg is DONE:
                break
            slot, l4 = msg
            src_frames += 1
            # dedup: duplicate frame → per mode. 兩個: skip all, copy prev_up.
            # 只放大/只補幀: pair flagged, flush_pairs skips the chosen stage.
            is_dup_up = is_dup_rife = False
            if not first and prev_l4 is not None and (dedup_mse > 0 or dedup_mse_rife > 0):
                mse = _mse(l4, prev_l4)
                if dedup_mse > 0 and mse < dedup_mse:
                    is_dup_up = True       # upscale stage may copy prev_up
                if dedup_mse_rife > 0 and mse < dedup_mse_rife:
                    is_dup_rife = True     # RIFE stage may skip interpolation
            if is_dup_up and is_dup_rife:
                # both stages skip: copy last upscaled frame, no H2D copy
                dedup_skipped += 1
                for _ in range(n):
                    stat["n_dup"] += 1
                    _put_copy(prev_up)
                if has_drba:
                    fr.reset()  # skipped pair: DRBA stream no longer continuous
                in_free.put(slot)    # no H2D copy was launched for this frame
                prev_l4 = l4
                continue
            if is_dup_up or is_dup_rife:
                dedup_skipped += 1
            # Scene-cut check on CPU (1/8 luma of the already-computed l4). Plain
            # RIFE ignores it. A mean-abs-diff alone is too trigger-happy: fast/
            # bright anime motion can sit at ~10-13/255 every frame, while real
            # hard cuts are ~50+ and decorrelated. So: large MAD, or moderate MAD
            # with low correlation.
            is_cut = False
            if has_drba and prev_l4 is not None:
                ga = l4[::2, ::2]
                gb = prev_l4[::2, ::2]
                mad = float(np.abs(ga - gb).mean())
                is_cut = mad > 30.0
                if not is_cut and mad > 15.0:
                    da = ga - ga.mean()
                    db = gb - gb.mean()
                    denom = float(np.sqrt((da * da).mean() * (db * db).mean()))
                    corr = float((da * db).mean() / denom) if denom > 1e-6 else 1.0
                    is_cut = corr < 0.55
            _dbg("wait_read", t0)
            t0 = time.perf_counter()
            g = to_gpu(slot)
            _dbg("to_gpu", t0)
            cur = g
            if first:
                t0 = time.perf_counter()
                for o in upscale_frames(cur):
                    stat["n_upf"] += 1
                    _qput(o)
                    _set_prev(o)
                _dbg("emit_first", t0)
                first = False
                prev = cur
                prev_l4 = l4
                continue
            pair_buf.append((prev, cur, is_dup_up, is_dup_rife, is_cut))
            prev = cur
            prev_l4 = l4
            if len(pair_buf) >= self.rife_batch_pairs:
                flush_pairs()
            stat["chunks"] = stat.get("chunks", 0) + 1
            if stat["chunks"] % 60 == 0:
                torch.cuda.empty_cache()
            if self.frame_yield_ms > 0:
                t0 = time.perf_counter()
                time.sleep(self.frame_yield_ms / 1000.0)   # let the desktop compositor draw
                _dbg("yield_sleep", t0)
        flush_pairs()

        q_out.put(DONE)
        _t0 = time.perf_counter()
        tw.join()
        stat["t_join"] = time.perf_counter() - _t0
        try:
            wr.stdin.close()
        except OSError:
            pass
        _t0 = time.perf_counter()
        rc = wr.wait()
        stat["t_encwait"] = time.perf_counter() - _t0
        try:
            rd.stdout.close()
        except OSError:
            pass
        rd.wait()
        wall = time.perf_counter() - t_start
        peak = torch.cuda.max_memory_allocated() / 1024**2
        rate = (dedup_skipped / src_frames * 100) if src_frames else 0.0
        self.last_dedup_rate = rate
        self.log("[engine] %d frames in %.1fs (%.1f fps) | rife %.1fs rest %.1fs up %.1fs | dedup skipped %d/%d (%.1f%%) | peak VRAM %.0f MB"
                 % (stat["frames"], wall, stat["frames"] / max(wall, 1e-6),
                    stat["t_rife"], stat["t_rest"], stat["t_up"], dedup_skipped,
                    src_frames, rate, peak))
        if debug:
            fr_n = max(1, src_frames - dedup_skipped)  # processed frames (exclude dedup-skipped)
            parts = [("rife", stat["t_rife"]), ("up", stat["t_up"])] + list(dbg.items())
            self.log("[engine][debug] wall %.1fs | processed %d/%d frames (skipped %d) | per-frame ms: "
                     % (wall, fr_n, src_frames, dedup_skipped)
                     + " ".join("%s=%.1f" % (k, v / fr_n * 1000)
                                for k, v in sorted(parts, key=lambda kv: -kv[1]))
                     + " | calls rife=%d upf=%d dupcopy=%d | wait: put %.2fs wr_write %.2fs wr_ev %.2fs join %.2fs enc_wait %.2fs"
                     % (stat["n_rife"], stat["n_upf"], stat["n_dup"],
                        stat["t_put"], stat["t_wr_write"], stat["t_wr_ev"],
                        stat["t_join"], stat["t_encwait"]))
        if stat["error"]:
            raise RuntimeError(f"encoder write failed: {stat['error']}")
        if stat["read_error"]:
            raise RuntimeError(f"decoder read failed: {stat['read_error']}")
        return rc, wall
