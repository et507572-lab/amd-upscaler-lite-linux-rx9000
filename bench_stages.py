#!/usr/bin/env python3
"""RVE-Lite per-stage timing: run a render with debug_timing, show MS per step.

Usage:
    python bench_stages.py [src] [out]
Defaults: quicktest_in.mkv -> /tmp/rve_stage_test.mkv, RIFE 4.25-lite + AniScale2S.
"""
import sys
import os
import glob
import time

# NV12 + hevc_vaapi need a VAAPI-capable ffmpeg; the static build lacks it.
# Pick the Hermes bundle ffmpeg (9.0.1, --enable-vaapi) before engine reads FFMPEG.
_c = sorted(glob.glob(os.path.expanduser(
    "~/.local/share/hermes/bundles/*/agent-payload/tools/ffmpeg-*/bin/ffmpeg")))
if _c:
    os.environ.setdefault("RVELITE_FFMPEG", _c[-1])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rve_lite.engine import Engine

RVE_ENGINE = os.path.expanduser("~/桌面/RVE-engine")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "quicktest_in.mkv")
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/rve_stage_test.mkv"
RIFE = os.path.join(RVE_ENGINE, "train_log", "flownet.pkl")
UPSCALE = os.path.join(RVE_ENGINE, "2x_AniScale2S_Compact_i8_60K(3,第1季).pth")

print(f"src     = {SRC}")
print(f"out     = {OUT}")
print(f"rife    = {RIFE}")
print(f"upscale = {UPSCALE}")
print("=" * 60)

e = Engine(log=print, debug_timing=True, edge_aa=0)
t0 = time.perf_counter()
e.render(SRC, OUT, rife_path=RIFE, upscale_path=UPSCALE, factor=2,
         encoder_args="-init_hw_device vaapi=va:/dev/dri/renderD128 "
                      "-vf format=nv12,hwupload -c:v hevc_vaapi",
         use_migraphx=True)
print("=" * 60)
print(f"total wall: {time.perf_counter() - t0:.1f}s")
print("per-stage MS above: rife/rest/up = stage totals; debug line = per-frame ms per step")