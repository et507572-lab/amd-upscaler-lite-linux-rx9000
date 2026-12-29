#!/usr/bin/env python3
"""Detailed per-stage speed test for the RVE-Lite native engine.

Measures every stage on REAL frames from a video (not synthetic), with
warmup + full-GPU-sync timing, and reports mean/median/p95 ms and % share:

    decode (ffmpeg) -> to_gpu -> RIFE interp -> upscale (torch fp16 / MIGX fp16)
    -> to_nv12 (GPU conversion + pinned copy) -> writer / dedup_mse

Also runs a chained simulation (same order as engine.render) and a real
end-to-end render (debug_timing) to cross-check the sum of parts.

Usage:
    python bench_speed_detail.py [src] [out]
Defaults: quicktest_in.mkv -> /tmp/rve_speed_detail.mkv (RIFE 4.25-lite +
AniScale2S, factor 2). GPU must be free of Strata (VRAM conflict).
"""
import os
import sys
import glob
import time
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

# NV12 + hevc_vaapi need a VAAPI-capable ffmpeg; the static build lacks it.
# Pick the Hermes bundle ffmpeg before engine reads FFMPEG (same as bench_stages.py).
_c = sorted(glob.glob(os.path.expanduser(
    "~/.local/share/hermes/bundles/*/agent-payload/tools/ffmpeg-*/bin/ffmpeg")))
if _c:
    os.environ.setdefault("RVELITE_FFMPEG", _c[-1])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rve_lite.engine import Engine

FFMPEG = os.environ.get("RVELITE_FFMPEG") or "ffmpeg"
RVE_ENGINE = os.path.expanduser("~/桌面/RVE-engine")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "quicktest_in.mkv")
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/rve_speed_detail.mkv"
RIFE = os.path.join(RVE_ENGINE, "train_log", "flownet.pkl")
UPSCALE = os.path.join(RVE_ENGINE, "2x_AniScale2S_Compact_i8_60K(3,第1季).pth")
N_FRAMES = 16        # frames used for the isolated stage tests
REPS = 8             # timed reps per stage (after warmup)


def probe(path):
    out = subprocess.run([FFMPEG, "-hide_banner", "-i", path],
                          capture_output=True, text=True, errors="replace").stderr
    import re
    m = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", out)
    f = re.search(r"([\d.]+) fps", out)
    return int(m.group(1)), int(m.group(2)), float(f.group(1)) if f else 23.976


def extract_frames(path, n, W, H):
    """First n frames as uint8 HWC (streaming, bounded memory)."""
    frames = []
    p = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", path,
                          "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    fs = W * H * 3
    t0 = time.perf_counter()
    while len(frames) < n:
        buf = p.stdout.read(fs)
        if len(buf) < fs:
            break
        frames.append(np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy())
    decode_ms = (time.perf_counter() - t0) * 1000 / max(1, len(frames))
    p.stdout.close()
    p.wait()
    if not frames:
        raise RuntimeError("no frames decoded — check ffmpeg and the input file")
    return frames, decode_ms


def time_gpu(fn, reps=REPS, warmup=3):
    """Wall-clock timing of fn() with full GPU sync (honest for copy streams)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def stats(samples):
    return (float(np.mean(samples)), float(np.median(samples)),
            float(np.percentile(samples, 95)))


def to_nv12(t, buffers, views, evs, copy_stream, cursor):
    """Standalone replica of engine.to_nv12 (BT.709 limited, pinned double buffer)."""
    rn, gn, bn = t[:, 0:1], t[:, 1:2], t[:, 2:3]
    Yn = 0.2126 * rn + 0.7152 * gn + 0.0722 * bn
    Y = (16.0 + 219.0 * Yn).clamp(0, 255).to(torch.uint8)
    U = (128.0 + 224.0 * ((bn - Yn) / 1.8556)).clamp(0, 255)
    V = (128.0 + 224.0 * ((rn - Yn) / 1.5748)).clamp(0, 255)
    U = F.avg_pool2d(U, 2)
    V = F.avg_pool2d(V, 2)
    UV = torch.stack([U, V], dim=3).reshape(t.shape[0], 1, t.shape[2] // 2, t.shape[3]).to(torch.uint8)
    gpu = torch.cat([Y.flatten(1), UV.flatten(1)], dim=1)
    outs = []
    for i in range(gpu.shape[0]):
        idx = cursor[0]
        cursor[0] = (cursor[0] + 1) % 2
        copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(copy_stream):
            buffers[idx].copy_(gpu[i], non_blocking=True)
            evs[idx].record(copy_stream)
        outs.append((idx, evs[idx], views[idx]))
    return outs


def dedup_mse(a, b):
    ga = a.mean(axis=2).astype(np.float32)[::4, ::4]
    gb = b.mean(axis=2).astype(np.float32)[::4, ::4]
    return float(np.mean((ga - gb) ** 2))


def main():
    W, H, fps = probe(SRC)
    print(f"src     = {SRC} ({W}x{H} @ {fps:.2f} fps)")
    print(f"rife    = {RIFE}")
    print(f"upscale = {UPSCALE}")
    print("=" * 72)

    frames, decode_ms = extract_frames(SRC, N_FRAMES, W, H)
    print(f"decode (ffmpeg rawvideo): {decode_ms:.2f} ms/frame (read, first {len(frames)} frames)")
    print("=" * 72)

    e = Engine(log=print, debug_timing=True, edge_aa=0)
    fr = e._interp(RIFE, 2, False)                 # RIFE 4.25-lite, fp16
    up_torch = e._upscaler(UPSCALE, use_migraphx=False)   # spandrel fp16
    try:
        up_migx = e._upscaler(UPSCALE, use_migraphx=True, migx_tune="default")
        migx_ok = True
    except Exception as ex:                        # noqa: BLE001
        print(f"[migx] build failed: {ex} (stage skipped, torch fallback)")
        up_migx, migx_ok = None, False

    def to_gpu(a):
        return (torch.from_numpy(a).to(e.dev, non_blocking=True)
                .permute(2, 0, 1).unsqueeze(0).float().div_(255.0))

    a_np, b_np = frames[0], frames[1]
    a = to_gpu(a_np)
    b = to_gpu(b_np)

    results = {}   # name -> (mean, median, p95)

    def record(name, samples, note=""):
        results[name] = stats(samples)
        print(f"{name:28s} mean {results[name][0]:7.2f} ms | med {results[name][1]:7.2f} | "
              f"p95 {results[name][2]:7.2f}  {note}")

    # --- to_gpu: numpy HWC -> GPU float tensor -----------------------------
    record("to_gpu", time_gpu(lambda: to_gpu(b_np)))

    # --- RIFE interp (one mid frame, factor 2) ------------------------------
    def rife_once():
        with torch.inference_mode():
            return fr.interp(a, b, 0.5)
    record("rife_interp", time_gpu(rife_once))
    mid = rife_once()

    # --- upscale: torch fp16 -------------------------------------------------
    def up_torch_once():
        with torch.inference_mode():
            return up_torch(mid.half())
    record("upscale_torch_fp16", time_gpu(up_torch_once))
    y = up_torch_once()

    # --- upscale: MIGX fp16 (zero-copy, default tune) ------------------------
    if migx_ok:
        def up_migx_once():
            with torch.inference_mode():
                return up_migx(mid.half())
        record("upscale_migx_fp16", time_gpu(up_migx_once))

    # --- to_nv12: GPU conversion + pinned copy ------------------------------
    ow, oh = int(W * 2), int(H * 2)
    fr_bytes = ow * oh * 3 // 2
    buffers = [torch.empty(fr_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    views = [b.numpy() for b in buffers]
    evs = [torch.cuda.Event() for _ in range(2)]
    copy_stream = torch.cuda.Stream()
    cursor = [0]

    def nv12_once():
        return to_nv12(y, buffers, views, evs, copy_stream, cursor)
    record("to_nv12", time_gpu(nv12_once))

    # --- dedup MSE (numpy, 1/4 downscale) -----------------------------------
    t0 = time.perf_counter()
    for _ in range(20):
        dedup_mse(a_np, b_np)
    record("dedup_mse", [(time.perf_counter() - t0) * 1000 / 20] * REPS)

    # --- chained: to_gpu -> rife -> upscale -> to_nv12 (engine order) -------
    def chain(up_fn):
        def _once():
            with torch.inference_mode():
                g = to_gpu(b_np)
                m = fr.interp(a, g, 0.5)
                return to_nv12(up_fn(m), buffers, views, evs, copy_stream, cursor)
        return _once
    print("-" * 72)
    record("CHAIN torch fp16", time_gpu(chain(lambda m: up_torch(m.half()))))
    if migx_ok:
        record("CHAIN migx fp16", time_gpu(chain(lambda m: up_migx(m.half()))))

    # --- end-to-end render (debug_timing, libx265 faster CRF 18) -------------
    print("-" * 72)
    print("end-to-end render (debug_timing, libx265 faster CRF 18)...")
    t0 = time.perf_counter()
    rc, wall = e.render(SRC, OUT, rife_path=RIFE, upscale_path=UPSCALE, factor=2,
                        encoder_args="-c:v libx265 -preset faster -crf 18 -pix_fmt yuv420p10le",
                        use_migraphx=False)
    print(f"e2e wall: {wall:.1f}s (rc={rc}); engine log above has fps + per-frame debug")
    print("=" * 72)

    # --- summary: sorted by mean ms ------------------------------------------
    print("STAGE SUMMARY (isolated, mean ms/frame, descending):")
    for name, (mean, med, p95) in sorted(results.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:28s} {mean:7.2f} ms   (med {med:7.2f}, p95 {p95:7.2f})")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
