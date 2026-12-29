#!/usr/bin/env python3
"""Trial: real pipeline with use_migraphx=True on quicktest_in.mkv.

Uses a copy of settings.json (real file untouched) and the production path
(pipeline.prepare -> pipeline.run -> Engine.render). Verifies:
  - [migx] log lines show 'on' for 720p input
  - .mxr cache created on first run / reused on second (run twice)
  - output file exists and fps is sane
Usage: python trial_migx.py
"""
import json
import os
import sys
import glob
import time

# ffmpeg discovery (same as bench_stages.py)
_c = sorted(glob.glob(os.path.expanduser(
    "~/.local/share/hermes/bundles/*/agent-payload/tools/ffmpeg-*/bin/ffmpeg")))
if _c:
    os.environ.setdefault("RVELITE_FFMPEG", _c[-1])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rve_lite import pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "quicktest_in.mkv")
OUT_DIR = "/tmp/rve_migx_trial"


def main():
    with open(os.path.join(HERE, "settings.json"), encoding="utf-8") as f:
        s = json.load(f)
    s["use_migraphx"] = True
    s["migx_tune"] = "default"
    s["engine"] = "native"
    s["segment_seconds"] = 0          # no split: 10s clip, one segment
    s["keep_intermediate"] = False

    os.makedirs(OUT_DIR, exist_ok=True)
    man = pipeline.prepare(SRC, s, job_dir=os.path.join(OUT_DIR, "job"))
    t0 = time.perf_counter()
    out = pipeline.run(man, s, on_log=print)
    print(f"TRIAL DONE: {out} in {time.perf_counter() - t0:.1f}s")
    print("exists:", os.path.isfile(out),
          "size:", os.path.getsize(out) if os.path.isfile(out) else 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
