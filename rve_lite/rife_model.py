#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rife_vfi.py — 獨立 RIFE VFI 工作流（等價 ComfyUI: Load Video → RIFE VFI → Video Combine）

純 Python + PyTorch + ffmpeg，唔使 ComfyUI、唔使 RVE backend。

Pipeline:
  1. ffmpeg 解碼 video → raw RGB frames（pipe，唔落盤）
  2. RIFE IFNet 逐對幀插幀（multiplier 預設 2）
  3. ffmpeg 編碼 H.265 (libx265) / yuv420p10le / crf 18，原片 audio 直接 copy

通用 checkpoint 支援
  - 支援 Practical-RIFE "IFNet family"（4.6 / 4.9 / 4.15 / 4.15-lite / 4.22 / 4.22-lite / 4.25 …）
  - 網絡架構由 checkpoint 自己嘅 tensor shape 重建：
      * block 數、每 block 嘅 in_planes / c / lastconv 由 key shape 推導
      * encode head 支援兩種樣式（encode.cnn0.. 4-layer  /  encode.0+1 2-layer）
      * 由 block1 輸入寬度自動判斷有冇 concat feat（4.13/4.15/4.9 系 = 冇；4.22-lite = 有）
  - 即係 4.15-lite / 4.9.2 呢類「內置唔支援」嘅版本，本 script 自己就載得入

對應 ComfyUI 節點參數
  multiplier          → --multiplier
  frame_rate (output) → --fps（預設 source_fps × multiplier）
  dtype bfloat16      → --dtype bf16（預設；ROCm 建議）
  ensemble            → --ensemble
  fast_mode           → --fast-mode（最粗嘅 8x 尺度改行 4x：快啲、大位移弱啲）
  batch_size          → --batch-size
  clear_cache_after_n_frames → --clear-cache-every
  crf 18 / h265-mp4 / yuv420p10le → --crf / --preset / --pix-fmt
  pingpong / loop     → --pingpong / --loop

用法（寫好但未執行）:
  python rife_vfi.py ^
      -i "input.mp4" -o "output.mp4" ^
      --model "<path-to-rife.pth>" ^
      --multiplier 2 --fps 60 --ensemble --dtype bf16

  成段片: 唔加 --start/--end 就係全片
  分 chunk: --chunk-size 100（每 100 源幀一個 chunk，chunk 完清 VRAM cache）
"""

import argparse
import math
import queue
import threading
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. RIFE network — 由 state dict 動態重建
# ---------------------------------------------------------------------------

def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.LeakyReLU(0.2, True),
    )


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1, dilation=1, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c, out_mult, num_res):
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(num_res)])
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4 * out_mult, 4, 2, 1), nn.PixelShuffle(2)
        )
        self.emit_feat = out_mult > 6   # L-5 >= 2 → 有 feat 通道

    def forward(self, x, flow=None, scale=1):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear",
                          align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale,
                                 mode="bilinear", align_corners=False) / scale
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear",
                            align_corners=False)
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class Head4(nn.Module):
    """4-layer encode head（4.13/4.15/4.18/4.22-lite 系）"""

    def __init__(self, c0, c1, c2, cout):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, c0, 3, 2, 1)
        self.cnn1 = nn.Conv2d(c0, c1, 3, 1, 1)
        self.cnn2 = nn.Conv2d(c1, c2, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(c2, cout, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = x.clamp(0.0, 1.0)
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


def warp(ten_input, ten_flow, ten_flow_div, backwarp_ten_grid):
    """RIFE warplayer.warp（bilinear grid_sample）"""
    ten_horizontal = ten_flow[:, 0:1] / ten_flow_div[0]
    ten_vertical = ten_flow[:, 1:2] / ten_flow_div[1]
    grid = torch.cat((ten_horizontal, ten_vertical), 1)
    grid = (backwarp_ten_grid + grid).permute(0, 2, 3, 1)
    if ten_input.dtype in (torch.float16, torch.bfloat16):
        grid = grid.to(ten_input.dtype)     # keep warp in half (fp32 math → final cast)
    out = F.grid_sample(ten_input, grid, mode="bilinear", padding_mode="border",
                        align_corners=True)
    return out


class UnifiedIFNet(nn.Module):
    """由 checkpoint shape 重建嘅 RIFE IFNet（4.x family）。"""

    def __init__(self, spec, scale=1.0):
        super().__init__()
        n = len(spec["c"])
        self.scale_list = [2 ** (n - 1 - i) / scale for i in range(n)]
        self.num_ch_for_encode = spec["encode_out"]
        self.use_encode = spec["encode_out"] > 0
        self.feat_used = spec["feat_used"]

        # 用 blockN 屬性命名，對得上 checkpoint key（module.blockN.*）；n 個 block
        self.blocks = [IFBlock(spec["in_planes"][i], spec["c"][i],
                               spec["out_mult"][i], spec["num_res"][i]) for i in range(n)]
        for i, blk in enumerate(self.blocks):
            setattr(self, f"block{i}", blk)

        self.encode = None
        if self.use_encode:
            if spec["encode_style"] == "head4":
                self.encode = Head4(*spec["head_dims"])
            else:
                # 2-layer head 要 key 對得上 encode.0/encode.1
                self.encode = nn.Sequential(
                    nn.Conv2d(3, spec["head_dims"][0], 3, 2, 1),
                    nn.ConvTranspose2d(spec["head_dims"][0],
                                       spec["head_dims"][1], 4, 2, 1),
                )

    # --- 相對於原版:每 block 用自己嘅 lastconv 通道設定 ---
    def forward(self, img0, img1, timestep, ten_flow_div, backwarp_grid,
                f0=None, f1=None, scale=None):
        img0 = img0.clamp(0.0, 1.0)
        img1 = img1.clamp(0.0, 1.0)
        warped_img0, warped_img1 = img0, img1
        flow, mask = None, None
        feat = None

        n = len(self.blocks)
        scales = self.scale_list if scale is None else \
            [2 ** (n - 1 - i) / scale for i in range(n)]

        for i in range(n):
            blk = self.blocks[i]
            if flow is None:
                parts = [img0, img1]
                if self.use_encode:
                    parts += [f0, f1]
                parts += [timestep]
                fd, mask, feat = blk(torch.cat(parts, 1), None, scale=scales[i])
                flow = fd
            else:
                parts = [warped_img0, warped_img1]
                if self.use_encode:
                    parts += [
                        warp(f0, flow[:, :2], ten_flow_div, backwarp_grid),
                        warp(f1, flow[:, 2:4], ten_flow_div, backwarp_grid),
                    ]
                parts += [timestep, mask]
                if self.feat_used:
                    parts += [feat]
                fd, m0, feat = blk(torch.cat(parts, 1), flow, scale=scales[i])
                mask = m0
                flow = flow + fd
            warped_img0 = warp(img0, flow[:, :2], ten_flow_div, backwarp_grid)
            warped_img1 = warp(img1, flow[:, 2:4], ten_flow_div, backwarp_grid)

        mask = torch.sigmoid(mask)
        return warped_img0 * mask + warped_img1 * (1 - mask)


def analyze_state_dict(sd):
    """由 state dict 抽出 UnifiedIFNet 需要嘅 spec。"""
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    if any(k.startswith("flownet.") for k in sd):
        sd = {k[len("flownet."):]: v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith(("teacher.", "caltime."))}

    spec = {
        "in_planes": [], "c": [], "out_mult": [], "num_res": [],
        "encode_out": 0, "encode_style": None, "head_dims": None,
        "feat_used": False,
    }
    n_blocks = max(b for b in range(20) if f"block{b}.conv0.0.0.weight" in sd) + 1
    for b in range(n_blocks):
        w_in = sd[f"block{b}.conv0.0.0.weight"]           # (c//2, in_planes, 3, 3)
        w_c = sd[f"block{b}.conv0.1.0.weight"]            # (c, c//2, 3, 3)
        w_lc = sd[f"block{b}.lastconv.0.weight"]          # (c, 4*L, 4, 4)
        spec["in_planes"].append(w_in.shape[1])
        spec["c"].append(w_c.shape[0])
        spec["out_mult"].append(w_lc.shape[1] // 4)
        n_res = len([k for k in sd if k.startswith(f"block{b}.convblock.")
                     and k.endswith(".conv.weight")])
        spec["num_res"].append(n_res)

    # encode head
    if "encode.cnn3.weight" in sd:                        # 4-layer head
        spec["encode_style"] = "head4"
        d0 = sd["encode.cnn0.weight"].shape[0]
        d1 = sd["encode.cnn1.weight"].shape[0]
        d2 = sd["encode.cnn2.weight"].shape[0]
        d3 = sd["encode.cnn3.weight"].shape[1]   # ConvTranspose: (in, out)
        spec["head_dims"] = (d0, d1, d2, d3)
        spec["encode_out"] = d3
    elif "encode.1.weight" in sd:                          # 2-layer head
        spec["encode_style"] = "head2"
        d0 = sd["encode.0.weight"].shape[0]
        d1 = sd["encode.1.weight"].shape[1]      # ConvTranspose: (in, out)
        spec["head_dims"] = (d0, d1)
        spec["encode_out"] = d1

    # 由 block1 輸入寬度判斷 wiring:
    #   in1 = 6(imgs) + 4(flow, block 內部 cat) + 1(timestep) + 2*E + n_extra
    #   n_extra = 1 → mask only；> 1 → mask + feat（4.22-lite 系）
    e = spec["encode_out"]
    base = 6 + 4 + 1 + 2 * e
    n_extra = spec["in_planes"][1] - base
    spec["feat_used"] = n_extra > 1
    return sd, spec


def load_model(path, device):
    sd = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    sd, spec = analyze_state_dict(sd)
    model = UnifiedIFNet(spec)
    result = model.load_state_dict(sd, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"checkpoint 同重建架構唔 match: missing={result.missing_keys[:3]} "
            f"unexpected={result.unexpected_keys[:3]}"
        )
    return model.to(device).eval(), spec


# ---------------------------------------------------------------------------
# 2. Video I/O（ffmpeg pipe）
# ---------------------------------------------------------------------------

def probe_video(ffmpeg, path):
    """用 ffmpeg -i 解析 width/height/fps（唔用 ffprobe，因為 RVE 個 bin 淨係有 ffmpeg）。"""
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                          capture_output=True, text=True, errors="replace")
    info = {"width": None, "height": None, "fps": None}
    m = re.search(r"Stream #0:0.*Video:.*?, (\d+)x(\d+)", proc.stderr)
    if m:
        info["width"], info["height"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?) fps", proc.stderr)
    if m:
        info["fps"] = float(m.group(1))
    if not all(info.values()):
        raise RuntimeError(f"解析唔到 video 資訊:\n{proc.stderr[-1500:]}")
    return info


def read_frames(ffmpeg, path, width, height, start=None, end=None, every_nth=1):
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start}"]
    if end is not None and start is not None:
        cmd += ["-t", f"{max(0.0, end - start)}"]
    elif end is not None:
        cmd += ["-t", f"{end}"]
    cmd += ["-i", path, "-map", "0:v:0"]
    if every_nth > 1:
        cmd += ["-vf", f"select=not(mod(n\\,{every_nth}))",
                "-vsync", "0"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_size = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(frame_size)
            if len(buf) < frame_size:
                break
            arr = np.frombuffer(buf, np.uint8).reshape(height, width, 3).copy()
            yield arr
    finally:
        proc.stdout.close()
        proc.wait()


def open_writer(ffmpeg, out_path, width, height, fps, src_path, crf, preset,
                pix_fmt, codec, threads=None):
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
        "-i", src_path,
        "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?",
        "-c:v", codec,
    ]
    if codec.endswith("_amf"):
        # AMD 硬件編碼：CRF→QP 映射，冇 preset
        cmd += ["-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(min(51, crf + 2)),
                "-quality", "quality"]
    else:
        cmd += ["-crf", str(crf), "-preset", preset]
    cmd += ["-pix_fmt", pix_fmt]
    if threads:
        cmd += ["-threads", str(threads)]
    cmd += [
        "-c:a", "copy", "-c:s", "copy",
        "-max_interleave_delta", "0",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


# ---------------------------------------------------------------------------
# 3. Interpolation helpers
# ---------------------------------------------------------------------------

class Frame10:
    """成對幀插幀，batch + ensemble + autocast。

    Plain interp pairs are captured into a CUDA/HIP graph per fixed
    (batch, H, W, t) shape: RIFE is a long chain of small kernels and costs
    ~5.8ms of pure CPU launch time per pair; a graph replay replaces that
    with (2 input copies + 1 replay + 1 clone). Falls back to eager launches
    automatically if capture is unsupported/fails (RVELITE_RIFE_GRAPH=0
    disables it too).
    """

    def __init__(self, model, device, dtype_str, ensemble, fast_mode):
        self.model = model
        self.device = device
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                      "fp32": torch.float32}[dtype_str]
        # Store weights in the working dtype once (the DRBA path previously
        # kept fp32 weights while Frame10 claimed "fp16", so the whole graph
        # silently ran fp32). A no-op when the caller already cast the model.
        p0 = next(model.parameters(), None)
        if (p0 is not None and p0.dtype == torch.float32
                and self.dtype in (torch.float16, torch.bfloat16)):
            model.to(dtype=self.dtype)
        self.ensemble = ensemble
        self.fast_mode = fast_mode
        self.grid_cache = {}
        self._graphs = {}       # (bsz, h, w, t) -> (a_s, b_s, out_s, CUDAGraph)
        self._no_graph = False  # capture failed once -> eager forever

    def _grids(self, ph, pw):
        key = (ph, pw)
        if key not in self.grid_cache:
            ten_flow_div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0],
                                        dtype=torch.float32, device=self.device)
            hz = torch.linspace(-1.0, 1.0, pw, device=self.device) \
                .view(1, 1, 1, pw).expand(-1, -1, ph, -1)
            vt = torch.linspace(-1.0, 1.0, ph, device=self.device) \
                .view(1, 1, ph, 1).expand(-1, -1, -1, pw)
            self.grid_cache[key] = (ten_flow_div,
                                    torch.cat([hz, vt], 1).contiguous())
        return self.grid_cache[key]

    @torch.inference_mode()
    def _interp_impl(self, a, b, t):
        """One eager interp (original path; also what gets captured)."""
        dev = self.device
        bsz, _, h, w = a.shape
        pad = 64
        ph, pw = math.ceil(h / pad) * pad, math.ceil(w / pad) * pad
        if (ph, pw) != (h, w):
            a_pad = F.pad(a, (0, pw - w, 0, ph - h), mode="replicate")
            b_pad = F.pad(b, (0, pw - w, 0, ph - h), mode="replicate")
        else:
            a_pad, b_pad = a, b

        ten_flow_div, grid = self._grids(ph, pw)
        ts = torch.full((bsz, 1, ph, pw), t, device=dev, dtype=torch.float32)

        use_autocast = self.dtype != torch.float32 and dev.type == "cuda"
        with torch.autocast("cuda", dtype=self.dtype, enabled=use_autocast):
            f0 = self.model.encode(a_pad) if self.model.use_encode else None
            f1 = self.model.encode(b_pad) if self.model.use_encode else None
            n = len(self.model.blocks)
            if self.fast_mode:
                self.model.scale_list = [2.0 ** (n - 2 - i) for i in range(n - 1)] + [1.0]
            else:
                self.model.scale_list = [2.0 ** (n - 1 - i) for i in range(n)]
            out = self.model(a_pad, b_pad, ts, ten_flow_div, grid, f0, f1)
            if self.ensemble:
                ts2 = torch.full((bsz, 1, ph, pw), 1 - t, device=dev,
                                 dtype=torch.float32)
                out2 = self.model(b_pad, a_pad, ts2, ten_flow_div, grid, f1, f0)
                out = (out + out2) * 0.5

        out = out.clamp(0, 1).to(torch.float32)
        if (ph, pw) != (h, w):
            out = out[:, :, :h, :w]
        return out

    def _capture_graph(self, bsz, h, w, t):
        """Capture one fixed-shape interp into a CUDA/HIP graph.

        Static input buffers get the raw (un-padded) pair via copy_; the
        graph does the replicate-pad internally like the eager path. Output
        is cloned on every replay so callers can queue several interps
        before consuming them (a replay overwrites the static buffer).
        """
        dev = self.device
        a_s = torch.zeros((bsz, 3, h, w), device=dev, dtype=torch.float32)
        b_s = torch.zeros_like(a_s)
        # Warmup on a side stream: MIOpen plan selection + allocator warmup
        # must happen outside capture (host syncs are not capturable).
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._interp_impl(a_s, b_s, t)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_s = self._interp_impl(a_s, b_s, t)
        torch.cuda.synchronize()
        return a_s, b_s, out_s, g

    @torch.inference_mode()
    def interp(self, a, b, t):
        """a,b: (B,3,H,W) float tensor @ [0,1]; t: 0..1 → (B,3,H,W)"""
        if (self.device.type != "cuda" or self._no_graph
                or os.environ.get("RVELITE_RIFE_GRAPH", "1") == "0"):
            return self._interp_impl(a, b, t)
        bsz, _, h, w = a.shape
        key = (bsz, h, w, round(float(t), 6))
        ent = self._graphs.get(key)
        if ent is None:
            if len(self._graphs) >= 8:          # don't hoard graphs/VRAM
                return self._interp_impl(a, b, t)
            try:
                ent = self._capture_graph(bsz, h, w, float(t))
            except Exception as e:  # noqa: BLE001 - capture unsupported -> eager
                self._no_graph = True
                print(f"[rife-graph] capture failed ({type(e).__name__}: {e}); "
                      "用返普通 launch", flush=True)
                return self._interp_impl(a, b, t)
            self._graphs[key] = ent
            print(f"[rife-graph] captured {bsz}x{h}x{w} t={t:g}", flush=True)
        a_s, b_s, out_s, g = ent
        a_s.copy_(a)
        b_s.copy_(b)
        g.replay()
        return out_s.clone()


# ---------------------------------------------------------------------------
# 4. main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Standalone RIFE VFI (ComfyUI videohelper equivalent)")
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", required=True,
                    help="RIFE .pth (4.6-4.26, 包括 -lite)")
    ap.add_argument("--ffmpeg", default=r"C:\RVE-2.4.1\bin\ffmpeg.exe")
    ap.add_argument("--multiplier", type=int, default=2)
    ap.add_argument("--fps", type=float, default=None,
                    help="輸出 fps；留意預設 = source×multiplier")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--fast-mode", action="store_true")
    ap.add_argument("--batch-size", type=int, default=6,
                    help="每個 forward 幾多對幀（VRAM 用量）")
    ap.add_argument("--chunk-size", type=int, default=60,
                    help="每 chunk 幾多源幀（100 = 圖中 meta batch 概念），chunk 完清 cache")
    ap.add_argument("--clear-cache-every", type=int, default=0)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--threads", type=int, default=None,
                    help="x265 thread 數（default：ffmpeg 自己決定）")
    ap.add_argument("--pix-fmt", default="yuv420p10le")
    ap.add_argument("--codec", default="libx265")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--every-nth", type=int, default=1)
    ap.add_argument("--loop", type=int, default=1)
    ap.add_argument("--pingpong", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)} | "
              f"torch {torch.__version__}")
    model, spec = load_model(args.model, dev)
    print(f"[MODEL] {os.path.basename(args.model)} → "
          f"c={spec['c']} in={spec['in_planes']} "
          f"encode={spec['encode_out']}ch feat={spec['feat_used']}")

    info = probe_video(args.ffmpeg, args.input)
    src_fps = info["fps"]
    out_fps = args.fps if args.fps else src_fps * args.multiplier
    width, height = info["width"], info["height"]
    print(f"[VIDEO] {width}x{height} @ {src_fps} fps → 輸出 {out_fps} fps")

    interp = Frame10(model, dev, args.dtype, args.ensemble, args.fast_mode)
    writer = open_writer(args.ffmpeg, args.output, width, height, out_fps,
                         args.input, args.crf, args.preset, args.pix_fmt,
                         args.codec, args.threads)

    # --- 背景 writer 線程：編碼同插幀並行（pipeline overlap）---
    wr_queue = queue.Queue(maxsize=16)   # 每個 item = 一幀 raw bytes
    wr_error = []

    def writer_worker():
        try:
            while True:
                data = wr_queue.get()
                if data is None:
                    break
                writer.stdin.write(data)
        except Exception as e:
            wr_error.append(e)
        finally:
            try:
                writer.stdin.close()
            except Exception:
                pass

    wr_thread = threading.Thread(target=writer_worker, daemon=True)
    wr_thread.start()

    frames = read_frames(args.ffmpeg, args.input, width, height,
                         args.start, args.end, args.every_nth)
    m = max(1, args.multiplier)

    def to_tensor(arr):
        # 保持喺 CPU 做 uint8（每幀 ~6MB 而唔係 25MB），轉 float 留返上 GPU 先做
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # uint8

    def write_frame(t_chw):
        # t_chw: (1,3,H,W) float GPU/CPU [0,1] → 喺 GPU 轉 uint8 先，只搬 6MB 落 CPU
        u8 = t_chw[0].mul(255.0).round_().clamp_(0, 255).to(torch.uint8) \
            .permute(1, 2, 0).contiguous().cpu().numpy()
        writer.stdin.write(u8.tobytes())
        del u8

    written = 0
    tic = time.time()
    ts_list = [k / m for k in range(1, m)]
    t_read = t_interp = t_write = 0.0   # 分項計時
    # 每項: (frame_i CPU, frame_i+1 CPU, frame_i+1 CPU) — 輸出次序 f_i(已寫) → 中間幀 → f_i+1
    pending = []
    prev = None
    frames_in_chunk = 0
    chunk_no = 0

    def to_u8_np(t_chw_batch):
        # 成個 batch 一次過 GPU→uint8→CPU（一個 sync，而唔係逐幀 sync）
        return t_chw_batch.mul(255.0).round_().clamp_(0, 255).to(torch.uint8) \
            .permute(0, 2, 3, 1).contiguous().cpu().numpy()

    def process_pairs(pairs):
        nonlocal written, t_interp, t_write
        _t0 = time.time()
        A = torch.cat([p[0] for p in pairs]).to(dev).float().div_(255.0)
        B = torch.cat([p[1] for p in pairs]).to(dev).float().div_(255.0)
        outs = {t: interp.interp(A, B, t) for t in ts_list}   # 一次 batch 計晒
        _t1 = time.time()
        u8m = {t: to_u8_np(outs[t]) for t in ts_list}          # 1 sync / timestep
        # 原始幀本身已經係 CPU uint8 —— 直接 permute 就得，唔使上 GPU 走一轉
        u8n = torch.cat([p[2] for p in pairs]).permute(0, 2, 3, 1).numpy()
        for i, (a, b, next_frame) in enumerate(pairs):
            for t in ts_list:
                wr_queue.put(u8m[t][i].tobytes())
                written += 1
            wr_queue.put(u8n[i].tobytes())    # 原始幀本身
            written += 1
            if args.clear_cache_every and written % args.clear_cache_every == 0:
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        _t2 = time.time()
        t_interp += _t1 - _t0
        t_write += _t2 - _t1
        del outs, u8m, u8n, A, B

    def end_chunk():
        nonlocal frames_in_chunk, chunk_no, pending
        if pending:
            process_pairs(pending)
            pending = []
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        frames_in_chunk = 0
        chunk_no += 1
        fps_now = written / max(1e-6, time.time() - tic)
        vram = ""
        if dev.type == "cuda":
            vram = (f" | VRAM now {torch.cuda.memory_allocated()/2**30:.2f}G "
                    f"reserved {torch.cuda.memory_reserved()/2**30:.2f}G "
                    f"peak {torch.cuda.max_memory_reserved()/2**30:.2f}G")
        elapsed = time.time() - tic
        print(f"\r[chunk {chunk_no}] {written} frames | {fps_now:.2f} fps | "
              f"read {t_read:.1f}s interp {t_interp:.1f}s "
              f"write {t_write:.1f}s other {max(0, elapsed-t_read-t_interp-t_write):.1f}s "
              f"{vram}", flush=True)

    source_frames = 0
    try:
        _fr = iter(frames)
        while True:
            _ta = time.time()
            try:
                arr = next(_fr)
            except StopIteration:
                break
            t_read += time.time() - _ta
            cur = to_tensor(arr)
            source_frames += 1
            if prev is None:
                prev = cur
                wr_queue.put(prev[0].permute(1, 2, 0).numpy().tobytes())  # 第一幀直接出
                written += 1
                continue
            pending.append((prev, cur, cur))
            prev = cur
            frames_in_chunk += 1
            if len(pending) >= args.batch_size:
                process_pairs(pending)
                pending = []
            if frames_in_chunk >= args.chunk_size:
                end_chunk()
    except BrokenPipeError:
        print("\n[ERROR] ffmpeg writer 死咗，佢嘅 stderr:")
        try:
            _, err = writer.communicate(timeout=10)
            sys.stderr.write((err or b"").decode("utf-8", "replace")[-3000:])
        except Exception:
            pass
        raise SystemExit(1)

    end_chunk()
    print(f"\n[SOURCE] {source_frames} frames processed")
    # 註: 最後一幀已作為最後一個 pair 嘅 next_frame 寫出，唔使重複寫

    if args.pingpong:
        # 反向再插一次（對應 ComfyUI pingpong toggle）
        print("\n[PINGPONG] 未實作，跳過")

    for _ in range(max(0, args.loop - 1)):
        print("[LOOP] 未實作，跳過")

    wr_queue.put(None)
    wr_thread.join()
    if wr_error:
        print("\n[ERROR] writer thread:", wr_error[0])
    _, err = writer.communicate()
    if err:
        sys.stderr.write(err.decode("utf-8", "replace")[-2000:])
    print(f"\n[DONE] {args.output} | {written} frames | "
          f"{time.time() - tic:.1f}s")


if __name__ == "__main__":
    main()
