"""Build + run the RVE backend CLI, streaming progress."""
import os
import os
import re
import subprocess

BACKEND = r"C:\RVE-2.4.1\backend\rve-backend.py"
PY = os.environ.get("RVE_PY") or os.path.join(os.path.expanduser("~"), ".venv", "Scripts", "python.exe")
CWD = r"C:\RVE-2.4.1"
FFMPEG = r"C:\RVE-2.4.1\bin\ffmpeg.exe"

FPS_RE = re.compile(r"FPS: (\d+)\s+Current Frame: (\d+)\s+ETA: (\S+)")


def build_args(inp, out, *, interpolate=None, factor=None, upscale=None,
               resolution_multiplier=2.0, restorations=(), tiling=None,
               ensemble=False, gpu_id=0, encoder=None):
    a = [PY, "-W", "ignore", BACKEND, "-i", inp, "-o", out, "-b", "pytorch",
         "--precision", "auto", "--pytorch_gpu_id", str(gpu_id),
         "--ncnn_gpu_id", "0", "--cwd", CWD, "--ffmpeg_path", FFMPEG,
         "--scene_detect_method", "none", "--overwrite"]
    if tiling:
        a += ["--tilesize", str(int(tiling))]
    if interpolate:
        a += ["--interpolate_model", interpolate,
              "--interpolate_factor", str(int(factor or 2))]
        if ensemble:
            a += ["--ensemble"]
    if upscale and float(resolution_multiplier) > 1.0:
        ovr = 2 if float(resolution_multiplier) < 2 else int(round(resolution_multiplier))
        a += ["--upscale_model", upscale, "--override_upscale_scale", str(ovr)]
    for r in restorations:
        a += ["--extra_restoration_models", r]
    if encoder:
        a += ["--custom_encoder", encoder]
    return a


def run(args, on_line=None, on_progress=None, proc_holder=None, stop_flag=None, seg=None):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", cwd=CWD,
                         creationflags=0x08000000)
    if proc_holder is not None:
        proc_holder.append(p)
    seg = seg or (0, 0, "")
    try:
        for line in p.stdout:
            if stop_flag is not None and stop_flag.is_set():
                p.terminate()
                break
            for piece in line.replace("\r", "\n").splitlines():
                if on_line:
                    on_line(piece)
                m = FPS_RE.search(piece)
                if m and on_progress:
                    on_progress(int(m.group(1)), int(m.group(2)), m.group(3), *seg)
    finally:
        try:
            p.stdout.close()
        except Exception:
            pass
    return p.wait()
