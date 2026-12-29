#!/usr/bin/env python3
"""Correctness check: MIGXUp zero-copy vs torch fp16 on a real frame.

Run AFTER freeing Strata (GPU must be free). Expect: max abs diff small (<0.1),
_failed False. If _failed True or diff large, the MIGX path is broken -> restore
from _backup_torch_121s (torch fp16, 121.4s config).
"""
import os
import sys
sys.path.insert(0, os.path.expanduser("~/桌面/RVE lite"))
import torch
from rve_lite.engine import _load_spandrel
from rve_lite.migx_upscaler import MIGXUp

UP = os.path.expanduser("~/桌面/RVE-engine/2x_AniScale2S_Compact_i8_60K(3,第1季).pth")
m = _load_spandrel(UP)
x = torch.rand(1, 3, 720, 1280, device="cuda").half()
y_t = m(x)                       # torch fp16 reference
mgx = MIGXUp(m)
y_m = mgx(x)                     # MIGX zero-copy
d = (y_t.float() - y_m.float()).abs().max().item()
print("torch:", tuple(y_t.shape), y_t.dtype)
print("migx :", tuple(y_m.shape), y_m.dtype)
print("max abs diff:", d)
print("MIGX _failed:", mgx._failed)
print("VERDICT:", "MIGX OK -> run bench_stages" if (not mgx._failed and d < 0.1)
      else "MIGX BROKEN -> restore _backup_torch_121s")