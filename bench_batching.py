#!/usr/bin/env python3
"""Batching validation: current Engine rife_batch_pairs 1 vs 4.

Checks (dedup off, factor 2, torch fp16 upscale):
  - output frame count == 2*N-1 (243 -> 485) and duration matches
  - wall ms/frame vs batch 1 (v0.3.5 history: 73.9 vs 74.4 ms, no gain)

Run with llama-server STOPPED (GPU). Usage: python bench_batching.py
"""
import glob
import json
import os
import subprocess
import sys
import time

_c = sorted(glob.glob(os.path.expanduser(
    "~/.local/share/hermes/bundles/*/agent-payload/tools/ffmpeg-*/bin/ffmpeg")))
if _c:
    os.environ.setdefault("RVELITE_FFMPEG", _c[-1])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rve_lite import engine as eng
from rve_lite import ffmpeg_utils as fu
from rve_lite import pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "quicktest_in.mkv")
OUT = "/tmp/rve_batching"


def count_frames(path):
    # ffprobe count_frames (fallback: decode to null and read frame=)
    ffprobe = fu.FFMPEG.replace("ffmpeg", "ffprobe")
    if os.path.isfile(ffprobe):
        r = subprocess.run([ffprobe, "-v", "error", "-count_frames",
                            "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames", "-of", "csv=p=0", path],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            return int(r.stdout.strip())
    r = subprocess.run([fu.FFMPEG, "-hide_banner", "-i", path, "-f", "null", "-"],
                      capture_output=True, text=True)
    m = r.stderr.rstrip().splitlines()
    return int(m[-1].split("frame=")[1].split()[0]) if m and "frame=" in m[-1] else None


def main():
    with open(os.path.join(HERE, "settings.json"), encoding="utf-8") as f:
        s = json.load(f)
    enc = pipeline._enc_str(s, float(s["encoder"].get("quality", 22.0)))
    rife = os.path.expanduser("~/桌面/RVE-engine/train_log/flownet.pkl")
    up = os.path.expanduser("~/桌面/RVE-engine/2x_AniScale2S_Compact_i8_60K(3,第1季).pth")
    os.makedirs(OUT, exist_ok=True)
    for bp, pool in ((1, 2), (2, 6), (3, 6)):
        out = os.path.join(OUT, f"batch{bp}_pool{pool}.mkv")
        e = eng.Engine(print, vram_fraction=0.8, frame_yield_ms=0.0,
                      low_priority=False, rife_batch_pairs=bp, gpu_id=0,
                      nv12_buffers=pool)
        t0 = time.perf_counter()
        rc, wall = e.render(SRC, out, rife_path=rife, upscale_path=up,
                            factor=2, out_scale=2.0, dedup_mse=0,
                            encoder_args=enc, use_migraphx=False)
        n = count_frames(out)
        info = fu.probe(out)
        print(f"[batch {bp} pool {pool}] rc={rc} wall={wall:.1f}s total={time.perf_counter()-t0:.1f}s "
              f"frames={n} (expect 485) dur={info['duration']:.2f}s "
              f"fps={info['fps']:.2f} res={info['width']}x{info['height']} "
              f"color={info['color_space']}/{info['color_range']}", flush=True)
    print("VERDICT: pool 6 must match frame count/duration; keep batch>1 "
          "only if wall is clearly lower than batch 1 pool 2 (14.1s).")


if __name__ == "__main__":
    main()
