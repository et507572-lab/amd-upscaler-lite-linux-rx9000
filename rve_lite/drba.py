"""DRBA (Deformable Refinement via Bidirectional ... ) for RVE-Lite.

Optimised pure-torch streaming implementation for UnifiedIFNet (RIFE 4.26-full):
  * dense batched bilinear forward-splat (no bool compaction / host sync)
  * both splat directions batched into one N=2 call
  * flow reversal + DRM computed at 1/div resolution (div=1/2/4, default 2)
  * streaming reuse: carry reverse flow + encoded features between pairs
    (same idea as DRBA official infer.py `reuse`)

`DrbaFrame` wraps an existing `rife_model.Frame10` and is stateful across
consecutive pairs. Call `interp(a, b, t, reset=True)` on a scene cut / stream
break so the current pair falls back to plain RIFE and the next pair starts
with clean history.
"""
import math
import os

import torch
import torch.nn.functional as F

DEFAULT_DIV = 2


# ---------------------------------------------------------------------------
# dense batched softsplat (avg mode with internal ones channel)
# ---------------------------------------------------------------------------
_GRID_CACHE = {}


def _grid(H, W, device, dtype):
    key = (H, W, device, dtype)
    if key not in _GRID_CACHE:
        gy, gx = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij",
        )
        _GRID_CACHE[key] = (gy, gx)
    return _GRID_CACHE[key]


def softsplat_avg(tenIn, tenFlow):
    """Bilinear forward-splat, avg-normalised. tenIn (N,C,H,W), tenFlow (N,2,H,W)."""
    N, C, H, W = tenIn.shape
    device, dtype = tenIn.device, tenIn.dtype
    gy, gx = _grid(H, W, device, dtype)
    yc = gy.unsqueeze(0) + tenFlow[:, 1]
    xc = gx.unsqueeze(0) + tenFlow[:, 0]
    ix = torch.floor(xc)
    iy = torch.floor(yc)
    fx = xc - ix
    fy = yc - iy
    ix = ix.to(torch.int32)
    iy = iy.to(torch.int32)
    total = N * H * W
    tail = total
    base = (torch.arange(N, device=device, dtype=torch.int32) * (H * W)).view(N, 1, 1)
    inp = tenIn.permute(0, 2, 3, 1).reshape(total, C)
    out = torch.zeros((total + 1, C + 1), device=device, dtype=dtype)
    # All four bilinear corners batched into ONE index_add_ (the old per-corner
    # loop launched ~40 tiny kernels on the 1/div flow grid: ~0.9 -> ~0.7 ms).
    ix4 = torch.stack((ix, ix + 1, ix, ix + 1), 0)
    iy4 = torch.stack((iy, iy, iy + 1, iy + 1), 0)
    w4 = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy),
                      (1 - fx) * fy, fx * fy), 0)
    valid = (ix4 >= 0) & (ix4 < W) & (iy4 >= 0) & (iy4 < H) & torch.isfinite(w4)
    idx = torch.where(valid, base + iy4 * W + ix4,
                      torch.full_like(iy4, tail)).reshape(-1)
    ww = torch.where(valid, w4, torch.zeros_like(w4)).reshape(4, total, 1)
    vals = torch.empty((4, total, C + 1), device=device, dtype=dtype)
    vals[:, :, :C] = inp.unsqueeze(0) * ww
    vals[:, :, C] = ww.squeeze(-1)
    out.index_add_(0, idx, vals.reshape(4 * total, C + 1))
    out = out[:total]
    res = out[:, :C] / (out[:, C:C + 1] + 1e-7)
    return res.reshape(N, H, W, C).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------
# DRBA building blocks (batched / low-res)
# ---------------------------------------------------------------------------
def _distance(flow):
    u, v = flow[:, 0:1].float(), flow[:, 1:].float()
    return torch.sqrt(u ** 2 + v ** 2).to(flow.dtype)


def _get_drm_t(drm, t, precision=1e-3):
    dtype = drm.dtype
    _x, b = 0.5, 0.5
    l, r = 0, 1
    x_drm, b_drm = drm.float().clone(), drm.float().clone()
    l_drm, r_drm = x_drm.clone() * 0, x_drm.clone() * 0 + 1
    guard = 0
    while abs(_x - t) > precision and guard < 64:
        guard += 1
        if _x > t:
            r = _x
            _x = _x - (_x - l) * b
            r_drm = x_drm.clone()
            x_drm = x_drm - (x_drm - l_drm) * b_drm
        if _x < t:
            l = _x
            _x = _x + (r - _x) * b
            l_drm = x_drm.clone()
            x_drm = x_drm + (r_drm - x_drm) * b_drm
    return x_drm.to(dtype)


def _splat_rev(flow, div=2):
    """flow: (1,4,H,W) block0 output. Returns (flow_first*2, flow_second*2) at 1/div res."""
    f50, f51 = flow[:, :2], flow[:, 2:]
    if div > 1:
        f = F.interpolate(torch.cat((f50, f51), 0), scale_factor=1.0 / div,
                          mode="area") / div
        f50, f51 = f[:1], f[1:2]
    hh, ww = f50.shape[-2:]
    ones = f50.new_ones(1, 1, hh, ww)
    inp = torch.cat((torch.cat((f50, ones), 1), torch.cat((f51, ones), 1)), 0)  # (2,3,h,w)
    fl = torch.cat((f50, f51), 0)                        # (2,2,h,w)
    out = softsplat_avg(inp, fl)                         # (2,3,h,w)
    o50, o51 = out[0:1], out[1:2]
    f05 = -o50[:, :2]
    f15 = -o51[:, :2]
    big = float(max(hh, ww))
    f05 = torch.where((o50[:, 2:3] < 0.999).expand_as(f05), torch.full_like(f05, big), f05)
    f15 = torch.where((o51[:, 2:3] < 0.999).expand_as(f15), torch.full_like(f15, big), f15)
    return f05 * 2, f15 * 2


def _calc_drm(t, flow10, flow12, linear=True):
    flow10 = flow10.float()
    flow12 = flow12.float()
    d10 = _distance(flow10) + 1e-4
    d12 = _distance(flow12) + 1e-4
    drm10 = d10 / (d10 + d12)
    drm12 = d12 / (d10 + d12)
    if linear:
        a = drm10 * t * 2   # warped along flow12
        b = drm12 * t * 2   # warped along flow10
    else:
        a = _get_drm_t(drm10, t)
        b = _get_drm_t(drm12, t)
    # Callers only need r12 (second batch row); compute only a/flow12*a.
    # softsplat_avg's batch rows are independent (base offset + own tail
    # index), so this is bit-identical and halves _calc_drm splat work.
    ones = torch.ones_like(a)
    inp = torch.cat((a, ones), 1)                        # (1,2,h,w)
    fl = flow12 * a                                      # (1,2,h,w)
    out = softsplat_avg(inp, fl)                         # (1,2,h,w)
    r12 = torch.where(out[:, 1:2] < 0.999, a, out[:, 0:1])
    return r12  # drm_t1_t12


class DrbaOpt:
    """Streaming DRBA core: call interp_pair(I0, I1, I2) per source pair.

    Pass cache returned by the previous pair as `reuse` to skip the reverse
    flow + one encode (1 calc_flow per pair). Set reuse=None at scene cuts /
    first pair.
    """

    def __init__(self, model, f10, div=DEFAULT_DIV, linear=True):
        if int(div) not in (1, 2, 4):
            raise ValueError(f"drba div must be 1, 2 or 4 (got {div})")
        self.model = model
        self.f10 = f10
        self.div = int(div)
        self.linear = bool(linear)
        self._ts_cache = {}     # (H, W, device, dtype) -> constant t=0.5 tensor

    def _grids(self, ph, pw):
        return self.f10._grids(ph, pw)

    def _cf(self, a, b, f0, f1):
        key = (a.shape[-2], a.shape[-1], a.device, a.dtype)
        ts = self._ts_cache.get(key)
        if ts is None:
            ts = torch.full((1, 1, a.shape[-2], a.shape[-1]), 0.5,
                            device=a.device, dtype=a.dtype)
            self._ts_cache[key] = ts
        flow, _, _ = self.model.blocks[0](torch.cat((a, b, f0, f1, ts), 1), None, scale=16.0)
        return _splat_rev(flow.float(), self.div)

    @torch.inference_mode()
    def interp_pair(self, I0, I1, I2, t=0.5, reuse=None, debug=None):
        """I0/I1/I2 padded (1,3,ph,pw). Returns (out_padded, cache).

        reuse: (rev_flow_for_cur, f1_cur) from previous pair, or None.
        """
        ph, pw = I1.shape[-2:]
        model = self.model
        md = next(model.parameters()).dtype
        to_low = md in (torch.float16, torch.bfloat16)
        if to_low:
            I0 = I0.to(md) if I0 is not None else None
            I1 = I1.to(md)
            I2 = I2.to(md)
        # With half/bf16 weights we already cast every input to md; autocast
        # here would force interpolate/grid ops back to fp32, so keep it off.
        amp_dtype = torch.bfloat16 if md == torch.bfloat16 else torch.float16
        with torch.autocast("cuda", dtype=amp_dtype, enabled=False):
            if reuse is None:
                f0 = model.encode(I0)
                f1 = model.encode(I1)
                f2 = model.encode(I2)
                flow10, _ = self._cf(I1, I0, f1, f0)
                flow12, rev12 = self._cf(I1, I2, f1, f2)
            else:
                rev10, f1 = reuse
                f2 = model.encode(I2)
                flow10 = rev10
                flow12, rev12 = self._cf(I1, I2, f1, f2)
            ts = _calc_drm(t, flow10, flow12, self.linear).float()
            if ts.shape[-2:] != (ph, pw):
                ts = F.interpolate(ts, size=(ph, pw), mode="bilinear", align_corners=False)
            if to_low:
                ts = ts.to(md)
            ten_flow_div, grid = self._grids(ph, pw)
            out = model(I1, I2, ts, ten_flow_div, grid, f1, f2)
            if debug is not None:
                debug["ts"] = ts
                debug["ts_mean"] = float(ts.mean())
        return out, (rev12, f2)


class DrbaFrame:
    """Stateful streaming DRBA wrapper around `rife_model.Frame10`.

    Drop-in for `Frame10.interp(a, b, t)` on single-frame pairs (B=1, t=0.5)
    when `a`/`b` are consecutive source frames. Falls back to plain RIFE for
    the first pair, non-0.5 timesteps, ensemble mode, batched calls, or after
    `reset()`; the fallback pair seeds the history for streaming afterwards.
    """

    supports_reset = True
    is_drba = True

    def __init__(self, f10, div=DEFAULT_DIV, linear=True):
        if not getattr(f10.model, "use_encode", False) or f10.model.encode is None:
            raise ValueError("DRBA requires a RIFE model with an encode head")
        self.f10 = f10
        self.model = f10.model
        self.div = int(div)
        self.opt = DrbaOpt(f10.model, f10, div=div, linear=linear)
        self.prev_a = None      # previous frame I0 for the next pair
        self.cache = None       # (rev12, f2) from previous pair, or None
        self._pad_src = None    # last input `b` and its padded copy (reused as next `a`)
        self._pad_b = None
        self.fp16_out = False   # engine can request fp16 output when upscaler follows
        self._graphs = {}       # (ph, pw) -> captured streaming-reuse CUDAGraph state
        self._graph_failed = False

    def _reuse_graph_ok(self):
        return (os.environ.get("RVELITE_DRBA_GRAPH", "1") != "0"
                and self.device.type == "cuda" and not self._graph_failed
                and len(self._graphs) < 4)

    def _capture_reuse_graph(self, pa, pb, reuse, ph, pw):
        """Capture the streaming-reuse (cache != None) DRBA pair into a HIP graph.

        Fresh pairs / scene cuts stay eager (they also warm MIOpen plans for the
        same conv shapes). Static buffers are copied in before each replay; the
        returned cache tensors are cloned because replay overwrites outputs.
        """
        pa_s = torch.empty_like(pa)
        pb_s = torch.empty_like(pb)
        rev_s = torch.empty_like(reuse[0])
        f1_s = torch.empty_like(reuse[1])
        pa_s.copy_(pa)
        pb_s.copy_(pb)
        rev_s.copy_(reuse[0])
        f1_s.copy_(reuse[1])
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_s, cache_out = self.opt.interp_pair(
                None, pa_s, pb_s, t=0.5, reuse=(rev_s, f1_s))
        print(f"[drba-graph] captured {ph}x{pw} (streaming reuse)", flush=True)
        return (pa_s, pb_s, rev_s, f1_s, g, out_s, cache_out)

    def _interp_reuse_graph(self, pa, pb, reuse, ph, pw):
        key = (ph, pw)
        ent = self._graphs.get(key)
        if ent is None:
            try:
                ent = self._capture_reuse_graph(pa, pb, reuse, ph, pw)
            except Exception as e:  # noqa: BLE001 - capture unsupported -> eager
                self._graph_failed = True
                print(f"[drba-graph] capture failed ({type(e).__name__}: {e}); "
                      "用返 eager DRBA", flush=True)
                return None
            self._graphs[key] = ent
        pa_s, pb_s, rev_s, f1_s, g, out_s, cache_out = ent
        pa_s.copy_(pa)
        pb_s.copy_(pb)
        rev_s.copy_(reuse[0])
        f1_s.copy_(reuse[1])
        g.replay()
        out = out_s
        cache = (cache_out[0].clone(), cache_out[1].clone())
        return out, cache

    @property
    def device(self):
        return self.f10.device

    @property
    def ensemble(self):
        return self.f10.ensemble

    def reset(self):
        self.cache = None
        self.prev_a = None
        self._pad_src = None
        self._pad_b = None

    @torch.inference_mode()
    def interp(self, a, b, t, reset=False):
        bsz, _, h, w = a.shape
        if reset:
            self.reset()

        # Fallback: plain RIFE (first pair after start/reset, ensemble, B>1, t!=0.5)
        if (self.prev_a is None or bsz != 1 or abs(float(t) - 0.5) > 1e-6
                or self.f10.ensemble):
            out = self.f10.interp(a, b, t)
            self.cache = None
            if bsz != 1:
                self.prev_a = None
            elif reset:
                # Current pair crosses a scene cut: do not reuse its first frame
                # as I0 for the next pair (that flow would span the cut).
                self.prev_a = None
            else:
                self.prev_a = a
            return out

        pad = 64
        ph, pw = math.ceil(h / pad) * pad, math.ceil(w / pad) * pad
        md = next(self.model.parameters()).dtype
        to_low = md in (torch.float16, torch.bfloat16)

        def _pad(x):
            if to_low and x.dtype != md:
                x = x.to(md)
            if (ph, pw) != (h, w):
                return F.pad(x, (0, pw - w, 0, ph - h), mode="replicate")
            return x

        reuse = self.cache
        if reuse is not None:
            # Streaming reuse path ignores I0 entirely. `a` is the previous
            # call's `b`, so its padded copy can be reused directly -> only the
            # new frame `b` needs an F.pad per pair (was 2-3 pads).
            I0 = None
            pa = self._pad_b if (a is self._pad_src and self._pad_b is not None) else _pad(a)
        else:
            I0 = _pad(self.prev_a)
            pa = _pad(a)
        pb = _pad(b)
        res = None
        if reuse is not None and self._reuse_graph_ok():
            res = self._interp_reuse_graph(pa, pb, reuse, ph, pw)
        if res is not None:
            out, self.cache = res
        else:
            out, self.cache = self.opt.interp_pair(
                I0, pa, pb, t=float(t), reuse=reuse)
        self.prev_a = a
        self._pad_src = b
        self._pad_b = pb
        if (ph, pw) != (h, w):
            out = out[:, :, :h, :w]
        out = out.clamp(0.0, 1.0)
        return out.to(torch.float16) if self.fp16_out else out.to(torch.float32)
