"""ffmpeg helpers: probe, split (segment muxer), cut, concat, final remux."""
import os
import re
import subprocess

import shutil as _sw, os as _so
FFMPEG = (_so.environ.get("RVELITE_FFMPEG") or _sw.which("ffmpeg")
          or r"C:\RVE-2.4.1\bin\ffmpeg.exe")


def _run(args):
    return subprocess.run(args, capture_output=True, text=True, errors="replace")


_KNOWN_COLORSPACES = {"bt709", "bt470bg", "smpte170m", "smpte240m",
                      "bt2020", "bt2020nc", "bt2020c", "bt601"}

# Output tags for the BT.709 limited pipeline (GPU to_nv12 encodes BT.709).
# Rawvideo inputs are untagged, so these must be set on the input side in
# engine.render; for re-encodes from an already tagged file they go on the
# output side (see remux_final / pipeline._enc_str).
BT709_OUTPUT_FLAGS = ("-color_primaries bt709 -color_trc bt709 "
                      "-colorspace bt709 -color_range tv")


def bt709_output_args():
    return BT709_OUTPUT_FLAGS.split()


def _matrix_for(colorspace):
    """ffmpeg scale in_color_matrix value for a probed colorspace."""
    return {"bt709": "bt709", "bt470bg": "bt601", "smpte170m": "bt601",
            "bt601": "bt601", "smpte240m": "smpte240m",
            "bt2020": "bt2020", "bt2020nc": "bt2020", "bt2020c": "bt2020"}.get(
                colorspace, "bt709")


def decode_scale_filter(width, height, info):
    """scale filter forcing the probed matrix/range on decode to rgb24.

    ffmpeg -i input -color_* flags do NOT change the decode matrix (verified
    2026-12-23: identical rgb24 regardless), but scale's in_color_matrix /
    in_range do. Missing/unknown metadata falls back to bt709 limited,
    matching the BT.709 limited to_nv12 encode on the GPU.
    """
    cs = (info or {}).get("color_space")
    rng = (info or {}).get("color_range")
    return (f"scale={width}:{height}:in_range="
            f"{'full' if rng == 'pc' else 'limited'}"
            f":in_color_matrix={_matrix_for(cs)}")


def probe(path):
    res = _run([FFMPEG, "-hide_banner", "-i", path])
    text = res.stderr
    info = {"width": None, "height": None, "fps": None, "duration": None,
            "vcodec": None, "pix_fmt": None, "acodec": None, "has_audio": False,
            "color_space": None, "color_primaries": None,
            "color_transfer": None, "color_range": None}
    m = re.search(r"Stream #\d+:\d+.*?: Video: ([\w/.-]+).*?, (\d{2,5})x(\d{2,5})", text)
    if m:
        info["vcodec"], info["width"], info["height"] = m.group(1), int(m.group(2)), int(m.group(3))
    m = re.search(r"([\d.]+) fps", text)
    if m:
        info["fps"] = float(m.group(1))
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if m:
        info["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = re.search(r"Video: .*?, ([a-z0-9]+)\(.*?\)", text)
    if m:
        info["pix_fmt"] = m.group(1)
    # ffmpeg -i prints e.g. "yuv420p(tv, bt709, progressive)": range first,
    # then the colorspace (bt709 implies primaries/transfer bt709 too).
    m = re.search(r"Video:.*?,\s*[a-z0-9]+\(([^)]*)\)", text)
    if m:
        toks = [t.strip() for t in m.group(1).split(",")]
        if toks and toks[0] in ("tv", "pc"):
            info["color_range"] = toks[0]
        if len(toks) > 1 and toks[1] in _KNOWN_COLORSPACES:
            info["color_space"] = info["color_primaries"] = info["color_transfer"] = toks[1]
    m = re.search(r"Stream #\d+:\d+.*?: Audio: (\w+)", text)
    if m:
        info["acodec"] = m.group(1)
        info["has_audio"] = True
    return info


def keyframes(path):
    res = _run([FFMPEG, "-hide_banner", "-i", path, "-vf",
                "select='eq(pict_type,I)',showinfo", "-vsync", "0",
                "-an", "-sn", "-f", "null", "-"])
    return sorted(float(x) for x in re.findall(r"pts_time:([\d.]+)", res.stderr))


def split(src, seg_seconds, workdir, prefix="part"):
    """Segment muxer split: keyframe-aligned, video only, timestamps reset."""
    os.makedirs(workdir, exist_ok=True)
    for old in os.listdir(workdir):
        if old.startswith(prefix + "_") and old.endswith(".mkv"):
            os.remove(os.path.join(workdir, old))
    pattern = os.path.join(workdir, f"{prefix}_%03d.mkv")
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-i", src, "-map", "0:v:0", "-an", "-sn", "-c", "copy",
            "-f", "segment", "-segment_time", str(seg_seconds),
            "-reset_timestamps", "1", "-segment_format", "mkv", pattern]
    res = _run(args)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg split failed: {res.stderr[-400:]}")
    parts = sorted(f for f in os.listdir(workdir)
                   if f.startswith(prefix + "_") and f.endswith(".mkv"))
    return [os.path.join(workdir, f) for f in parts]


def plan_segments(kfs, duration, seg=300.0):
    if not duration:
        return [(0.0, None)]
    start = 0.0
    out = []
    while start < duration - 0.05:
        target = start + seg
        if target >= duration - 0.05:
            out.append((start, duration))
            break
        nxt = next((k for k in kfs if k > start + 0.5 and k >= target - 0.001), None)
        if nxt is None:
            nxt = duration
        out.append((start, min(nxt, duration)))
        start = out[-1][1]
    return out or [(0.0, duration)]


def cut(src, start, end, out):
    dur = (end - start) if (end is not None and end > start) else None
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{max(0.0, start):.3f}", "-i", src]
    if dur is not None:
        args += ["-t", f"{dur:.3f}"]
    args += ["-an", "-sn", "-c", "copy", "-avoid_negative_ts", "make_zero", out]
    res = _run(args)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg cut failed: {res.stderr[-400:]}")
    return out


def concat(parts, out, workdir=None):
    workdir = workdir or os.path.dirname(out)
    listfile = os.path.join(workdir, "concat_list.txt")
    with open(listfile, "w", encoding="utf-8") as f:
        for p in parts:
            f.write("file '" + p.replace("'", "'\\''").replace("\\", "/") + "'\n")
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", listfile, "-c", "copy", out]
    res = _run(args)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed: {res.stderr[-400:]}")
    return out


def remux_final(video_only, source, out, audio="copy_audio", audio_bitrate="192k",
                vf=None, fps=None, crf=18.0, vcodec="libx265", pix_fmt="yuv420p10le",
                preset="medium"):
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-i", video_only, "-i", source, "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?"]
    if vf or fps:
        if vcodec.endswith("_amf"):
            qp = int(round(crf))
            args += ["-c:v", vcodec, "-rc", "cqp",
                     "-qp_i", str(qp), "-qp_p", str(min(51, qp + 2)),
                     "-pix_fmt", "p010le" if pix_fmt in ("p010le", "yuv420p10le") else pix_fmt]
        else:
            args += ["-c:v", vcodec, "-crf", f"{crf}", "-preset", preset,
                     "-pix_fmt", pix_fmt]
        # merged was encoded BT.709 limited (engine to_nv12); keep the tag
        # through the re-encode instead of dropping it (untagged output
        # is played back as BT.601 -> colour shift).
        args += bt709_output_args()
        if vf:
            args += ["-vf", vf]
        if fps:
            args += ["-r", f"{fps:.3f}"]
    else:
        args += ["-c:v", "copy"]
    if audio and audio.startswith("copy"):
        args += ["-c:a", "copy"]
    else:
        args += ["-c:a", audio, "-b:a", audio_bitrate]
    args += ["-c:s", "copy", "-avoid_negative_ts", "make_zero", out]
    res = _run(args)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg remux failed: {res.stderr[-400:]}")
    return out
