#!/usr/bin/env python3
"""Wall bottleneck profile: engine.render with debug_timing=True.

debug_timing makes _syncd() actually sync the GPU, so per-stage ms in the
[engine][debug] line are honest (production wall is faster because GPU work
overlaps). Run both MIGX (default) and torch to compare stage shares.

Usage (llama-server STOPPED): python profile_wall.py
"""
import glob
import json
import os
import sys
import time

_c = sorted(glob.glob(os.path.expanduser(
    "~/.local/share/hermes/bundles/*/agent-payload/tools/ffmpeg-*/bin/ffmpeg")))
if _c:
    os.environ.setdefault("RVELITE_FFMPEG", _c[-1])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rve_lite import engine as eng
from rve_lite import pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "quicktest_in.mkv")
OUT = "/tmp/rve_profile"
RIFE = os.path.expanduser("~/桌面/RVE-engine/train_log/flownet.pkl")
UP = os.path.expanduser("~/桌面/RVE-engine/2x_AniScale2S_Compact_i8_60K(3,第1季).pth")


def main():
    with open(os.path.join(HERE, "settings.json"), encoding="utf-8") as f:
        s = json.load(f)
    enc = pipeline._enc_str(s, float(s["encoder"].get("quality", 22.0)))
    os.makedirs(OUT, exist_ok=True)
    for migx in (True, False):
        out = os.path.join(OUT, f"migx_{migx}.mkv")
        e = eng.Engine(print, vram_fraction=0.8, frame_yield_ms=0.0,
                       low_priority=False, debug_timing=True, gpu_id=0)
        t0 = time.perf_counter()
        rc, wall = e.render(SRC, out, rife_path=RIFE, upscale_path=UP,
                            factor=2, out_scale=2.0, dedup_mse=5,
                            dedup_up=True, dedup_rife=False,
                            encoder_args=enc, use_migraphx=migx,
                            migx_tune="default")
        print(f"[profile migx={migx}] rc={rc} wall={wall:.1f}s "
              f"total={time.perf_counter() - t0:.1f}s", flush=True)
    print("READ: [engine][debug] per-frame ms, sorted desc. "
          "wall - sum(parts) = decode/encode/queue residual.")


if __name__ == "__main__":
    main()
