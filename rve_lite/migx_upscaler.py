"""MIGraphX fp16 upscaler wrapper: torch model -> ONNX -> MIGraphX fp16.

Two runner flavours live here:

* MIGXUp    — RGB in / fp32-RGB out via pybind prog.run. Kept for fallback
              and for edge-AA (which needs an RGB frame on the GPU).
* MIGXNV12  — v2 fast path: the BT.709 limited-range RGB->NV12 conversion is
              fused into the compiled graph, so one call returns NV12 frame
              bytes (uint8, ow*oh*3/2) straight from MIGraphX — the engine
              fills its pinned encoder slot directly and skips to_nv12 plus
              the whole 44MB fp32 round trip. The per-frame run goes through
              the C API (libmigraphx_c.so.3) via ctypes, which releases the
              GIL for the duration of the call; pybind's prog.run holds the
              GIL for ~13ms per frame and stalls the writer thread, which is
              what made use_migraphx=true ~10% slower end-to-end (measured on
              gfx1201 / MIGraphX 2.18 + torch 2.16 rocm).

Both use the default offload path (numpy in/out, host round-trip). The
zero-copy pointer path (compile(offload_copy=False) + argument_from_pointer)
was tried first but hangs the GPU after ~20 runs on gfx1201/MIGraphX 2.18
(kernel hang, SIGINT cannot interrupt, needs reboot). Pinned torch buffers
are ALSO forbidden: MIGraphX's register_on_gpu fails with "already mapped"
and poisons the HIP context for the rest of the process. The numpy path is
the one verified by bench_psnr.py / verify_fp16_quality.py / bench_levers_720p.py.
Falls back to the torch model on any failure.

Compiled programs are cached on disk as .mxr (keyed by model signature, input
resolution, MIGraphX version, Winograd flag, tune) under
~/.cache/rve-lite/migraphx; RVELITE_MIGX_MXR=0 disables the disk cache.
"""
import copy
import ctypes
import os
import queue
import tempfile
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Winograd OFF by default for MIGX fp16 upscales (2026-12-30 A/B: forced on
# is 11–20% slower). Earlier 2026-12-29 note: V3.1 Sharp1 Balanced raw fp16
# diff vs non-Winograd max_abs 0.005, mean_abs 0.0002, diff-PSNR ~69dB;
# quality proxy identical; cache key includes the wino flag). Set env
# MIGRAPHX_ENABLE_WINOGRAD=1 or settings migx_winograd=true to opt in.
os.environ.setdefault("MIGRAPHX_ENABLE_WINOGRAD", "0")


class MIGXUp:
    """Wrap a torch upscaler. __call__(t): (n,3,H,W) cuda -> (n,3,2H,2W) cuda.

    Input is staged to a numpy array (param 'x' stays fp32 after
    quantize_fp16), the program runs with default offload, and the fp16
    output is copied back to a CUDA tensor. Falls back to torch on any
    failure via self._failed.
    """

    def __init__(self, torch_model, src=None, tune="default"):
        self.torch = torch_model
        self._src = src            # model file -> disk cache signature (name, size, mtime)
        self.tune = tune          # "default" | "exhaustive" | "fusion" | "exhaustive+fusion"
        self._cache = {}           # (H, W) -> compiled migraphx program
        self._failed = False      # compile/run failed -> use torch permanently
        try:
            import migraphx
            self._mgx = migraphx
        except ImportError:
            self._mgx = None

    def _mxr_path(self, H, W, suffix=""):
        """Disk cache key: model signature + resolution + MIGraphX/tune state.

        migraphx.save(prog, path) / migraphx.load(path) round-trip compiled
        programs (verified in RVE-engine probe_opts6). First run pays ONNX
        export + compile; later runs load the .mxr directly.
        RVELITE_MIGX_MXR=0 disables the cache.
        suffix="" keeps the historical filename byte-identical (never
        invalidate existing caches); "-NV12" is the fused-NV12 variant.
        """
        if os.environ.get("RVELITE_MIGX_MXR", "1") == "0":
            return None
        mig = self._mgx
        if self._src and os.path.isfile(self._src):
            st = os.stat(self._src)
            sig = f"{os.path.basename(self._src)}-{st.st_size}-{int(st.st_mtime)}"
        else:
            n = sum(p.numel() for p in self.torch.parameters())
            sig = f"params{n}"
        wino = os.environ.get("MIGRAPHX_ENABLE_WINOGRAD", "0")
        d = os.path.join(os.path.expanduser("~/.cache"), "rve-lite", "migraphx")
        # -numpy: default-offload build. Zero-copy builds (offload_copy=False)
        # used a different filename, so stale pointer programs never load here.
        return os.path.join(d, f"{sig}-{H}x{W}-mgx{mig.__version__}-w{wino}-{self.tune}-numpy{suffix}.mxr")

    def _compile(self, H, W):
        key = (H, W)
        if key in self._cache:
            return self._cache[key]
        if self._failed:
            raise RuntimeError("MIGraphX compile failed; torch fallback")
        mig = self._mgx
        # Winograd OFF by default: verified 2026-12-23 on real frames (720p,
        # AniScale2S) — fp16 Winograd spikes single-pixel error (max_abs 0.19
        # vs 0.0085, PSNR 64.5 vs 74.9 dB). Set MIGRAPHX_ENABLE_WINOGRAD=1
        # before starting the app to opt back in.
        if "exhaustive" in self.tune:
            os.environ["MIGRAPHX_MLIR_TUNE_EXHAUSTIVE"] = "1"
        if "fusion" in self.tune:
            os.environ["MIGRAPHX_MLIR_USE_SPECIFIC_OPS"] = "fused_convolution"
            os.environ["MIGRAPHX_ENABLE_MLIR_INPUT_FUSION"] = "1"
        cpath = self._mxr_path(H, W)
        if cpath and os.path.isfile(cpath):
            try:
                prog = mig.load(cpath)
                if list(prog.get_parameter_shapes().keys()) and \
                        tuple(prog.get_parameter_shapes()["x"].lens()) == (1, 3, H, W):
                    self._cache[key] = prog
                    print(f"[migx] cache hit {H}x{W} ({cpath})", flush=True)
                    return prog
            except Exception:
                pass  # stale/corrupt cache -> recompile below
        import time as _time
        _t0 = _time.perf_counter()
        print(f"[migx] compiling {H}x{W} (tune={self.tune}) — first run is slow, "
              "watch for the next line", flush=True)
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            path = f.name
        try:
            import copy
            cpu_model = copy.deepcopy(self.torch).cpu().float()
            torch.onnx.export(cpu_model, torch.zeros(1, 3, H, W), path,
                              input_names=["x"], output_names=["y"], opset_version=18,
                              dynamo=False)
        except Exception:
            self._failed = True
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        print(f"[migx] ONNX exported in {_time.perf_counter() - _t0:.1f}s", flush=True)
        onb = open(path, "rb").read()
        os.unlink(path)
        prog = mig.parse_onnx_buffer(onb)
        mig.quantize_fp16(prog)
        _t1 = _time.perf_counter()
        prog.compile(mig.get_target("gpu"))  # default offload (numpy in/out)
        print(f"[migx] compile done in {_time.perf_counter() - _t1:.1f}s "
              f"(total {_time.perf_counter() - _t0:.1f}s)", flush=True)
        self._cache[key] = prog
        if cpath:
            try:
                os.makedirs(os.path.dirname(cpath), exist_ok=True)
                mig.save(prog, cpath)   # module-level API; never fatal if it fails
                print(f"[migx] cache saved: {cpath}", flush=True)
            except Exception as e:  # noqa: BLE001 - surface, don't hide
                print(f"[migx] cache save FAILED: {e}", flush=True)
        return prog

    def __call__(self, t):
        if self._mgx is None or self._failed:
            return self.torch(t)
        try:
            n, _, H, W = t.shape
            prog = self._compile(H, W)
            outs = []
            for i in range(n):
                # param 'x' is fp32 after quantize_fp16; stage through CPU numpy.
                # NOTE: pinned memory is NOT usable here -- MIGraphX's GPU
                # registration fails on already-mapped ranges (verified
                # 2026-12-24: "register_on_gpu: already mapped").
                xn = t[i:i + 1].float().contiguous().cpu().numpy()
                out = np.array(prog.run({"x": xn})[0])
                outs.append(torch.from_numpy(out).to(t.device))
            return torch.cat(outs, 0) if n > 1 else outs[0]
        except Exception:
            self._failed = True
            return self.torch(t)


# ---------------------------------------------------------------------------
# v2 fast path: NV12 fused into the graph + ctypes (GIL-free) C-API runner
# ---------------------------------------------------------------------------
class _UpNV12(nn.Module):
    """Export wrapper: upscale + BT.709 limited RGB->NV12 + uint8 in one graph.

    Mirrors engine.to_nv12's math (fp16 compute inside MIGX vs fp16 tensor
    math in torch): Y = 16 + 219*Yn clamped; chroma from (b-Yn)/1.8556 and
    (r-Yn)/1.5748, 2x2 avg-pooled, U/V interleaved per sample. Output is
    (N, bytes): [Y plane | interleaved UV plane] = raw NV12 frame bytes.
    """

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):                     # (N,3,H,W) fp32 0-1
        y = self.m(x)                         # (N,3,sH,sW)
        n_, _, sh, sw = y.shape
        rn, gn, bn = y[:, 0:1], y[:, 1:2], y[:, 2:3]
        Yn = 0.2126 * rn + 0.7152 * gn + 0.0722 * bn
        Y = torch.clamp(16.0 + 219.0 * Yn, 0.0, 255.0)
        U = torch.clamp(128.0 + 224.0 * ((bn - Yn) / 1.8556), 0.0, 255.0)
        V = torch.clamp(128.0 + 224.0 * ((rn - Yn) / 1.5748), 0.0, 255.0)
        U = F.avg_pool2d(U, 2)
        V = F.avg_pool2d(V, 2)
        # dim=-1 interleaves U,V per sample (dim=3 put the axis before W/2:
        # each row was [all U | all V] -> chroma scrambled). Fixed 2026-12-30.
        UV = torch.stack([U, V], dim=-1).reshape(n_, sh // 2, sw)
        return torch.cat([Y.reshape(n_, sh * sw).to(torch.uint8),
                          UV.to(torch.uint8).reshape(n_, (sh // 2) * sw)], dim=1)


class _UpNV12HalfIn(nn.Module):
    """fp16-input variant: the MIGX program takes fp16 directly (input param
    becomes half_type after quantize_fp16) -> half the H2D bytes, half the
    host staging, no GPU fp16->fp32 cast before D2H. NV12 output bytes were
    verified identical to the fp32-input graph (0 bytes differ) and run is
    ~0.35ms/frame faster (2026-12-29)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):                     # (N,3,H,W) fp16 0-1
        return _UpNV12(self.m)(x.float())


_C_LIB = None


def _c_api():
    """ctypes handle to MIGraphX's C API (libmigraphx_c.so.3).

    pybind's prog.run holds the GIL for the whole GPU run, which stalls every
    other Python thread in the process — on this engine that starves the
    NV12 writer thread and makes MIGX ~10% slower end-to-end. Calling the
    very same C entry point through ctypes releases the GIL for the duration
    of the call (validated 2026-12-29: bit-identical output vs pybind on the
    same .mxr — maxdiff 0.0 — and a pure-python spinner thread keeps ~full
    speed during runs, 64M it/s vs pybind's 16M).

    `import migraphx` first: it dlopens libmigraphx*.so with the wheel's
    rpaths, so our plain CDLL resolves without touching LD_LIBRARY_PATH.
    """
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    import migraphx
    base = os.path.dirname(os.path.dirname(os.path.abspath(migraphx.__file__)))
    cand = os.path.join(base, "migraphx_libs", "libmigraphx_c.so.3")
    lib = ctypes.CDLL(cand if os.path.isfile(cand) else "libmigraphx_c.so.3")
    P = ctypes.c_void_p
    binds = {
        "migraphx_file_options_create": [ctypes.POINTER(P)],
        "migraphx_load": [ctypes.POINTER(P), ctypes.c_char_p, P],
        "migraphx_program_get_parameter_shapes": [ctypes.POINTER(P), P],
        "migraphx_program_parameter_shapes_get": [ctypes.POINTER(P), P, ctypes.c_char_p],
        "migraphx_shape_lengths": [ctypes.POINTER(ctypes.POINTER(ctypes.c_size_t)),
                                    ctypes.POINTER(ctypes.c_size_t), P],
        "migraphx_shape_type": [ctypes.POINTER(ctypes.c_int), P],
        "migraphx_argument_create": [ctypes.POINTER(P), P, ctypes.c_void_p],
        "migraphx_program_parameters_create": [ctypes.POINTER(P)],
        "migraphx_program_parameters_add": [P, ctypes.c_char_p, P],
        "migraphx_program_run": [ctypes.POINTER(P), P, P],
        "migraphx_arguments_get": [ctypes.POINTER(P), P, ctypes.c_size_t],
        "migraphx_argument_buffer": [ctypes.POINTER(ctypes.c_char_p), P],
        "migraphx_arguments_destroy": [P],
        "migraphx_program_get_output_shapes": [ctypes.POINTER(P), P],
        "migraphx_shapes_get": [ctypes.POINTER(P), P, ctypes.c_size_t],
        "migraphx_shape_bytes": [ctypes.POINTER(ctypes.c_size_t), P],
        "migraphx_shapes_destroy": [P],
    }
    for name, at in binds.items():
        getattr(lib, name).argtypes = at
    _C_LIB = lib
    return lib


def _chk(r, what):
    if r != 0:
        raise RuntimeError(f"migraphx C API: {what} -> status {r}")


class MIGXNV12:
    """MIGX upscaler whose compiled graph also does the NV12 conversion.

    __call__(t) -> NV12 frame bytes (n, ow*oh*3//2) uint8 numpy (the engine
    fills its pinned encoder slot directly — no to_nv12, no 44MB fp32 round
    trip), or an RGB cuda tensor if the NV12 path is disabled/failed (engine
    type-checks the return value and falls back to the to_nv12 route).

    Contract: single caller thread (the engine's render thread). The
    persistent host input buffer + parameter set are reused across calls;
    ctypes releases the GIL inside program_run, so the writer thread keeps
    feeding the encoder while we block on the GPU run.

    Numerics vs the torch fp16 path (engine to_nv12): ~3% of bytes differ by
    1-3 LSB (MIGX conv is ~75dB off torch fp16, then 8-bit quantisation
    snaps most of it back) — bitrate within 0.2%. Validated 2026-12-29.
    """

    nv12_direct = True

    def __init__(self, torch_model=None, src=None, tune="default",
                 onnx_path=None, input_name="x"):
        self.torch = torch_model
        self._src = src or onnx_path
        self.tune = tune
        self._onnx = onnx_path    # prebuilt fused-NV12 ONNX (input_name, fp16 in)
        self._input_name = input_name
        # pth models fall back to the RGB runner; ONNX NV12-only has no torch fallback
        self._rgb = (MIGXUp(torch_model, src=src, tune=tune)
                     if onnx_path is None else None)
        self._cty = {}            # (H, W) -> ctypes state (persistent buffers)
        self._dead = False        # permanent fallback to the RGB path
        self._warned = False
        self._dq = None           # background destroy queue (lazy)
        self._dq_lock = threading.Lock()

    def _cache_path(self, H, W, suffix=""):
        """Disk cache key: model signature + resolution + MIGraphX/tune state."""
        if os.environ.get("RVELITE_MIGX_MXR", "1") == "0":
            return None
        import migraphx as mig
        if self._src and os.path.isfile(self._src):
            st = os.stat(self._src)
            sig = f"{os.path.basename(self._src)}-{st.st_size}-{int(st.st_mtime)}"
        elif self.torch is not None:
            n = sum(p.numel() for p in self.torch.parameters())
            sig = f"params{n}"
        else:
            sig = "onnx"
        wino = os.environ.get("MIGRAPHX_ENABLE_WINOGRAD", "0")
        d = os.path.join(os.path.expanduser("~"), ".cache", "rve-lite", "migraphx")
        return os.path.join(
            d, f"{sig}-{H}x{W}-mgx{mig.__version__}-w{wino}-{self.tune}-numpy{suffix}.mxr")

    def use_rgb_only(self):
        """Force the RGB path (engine does this when edge_aa > 0)."""
        self._dead = True

    # ---------- compile / disk cache (pybind, one-off per resolution) ----------
    def _compile_save(self, H, W, path):
        import migraphx as mig
        if "exhaustive" in self.tune:
            os.environ["MIGRAPHX_MLIR_TUNE_EXHAUSTIVE"] = "1"
        if "fusion" in self.tune:
            os.environ["MIGRAPHX_MLIR_USE_SPECIFIC_OPS"] = "fused_convolution"
            os.environ["MIGRAPHX_ENABLE_MLIR_INPUT_FUSION"] = "1"
        t0 = time.perf_counter()
        print(f"[migx-nv12] compiling {H}x{W} (tune={self.tune}) — first run is slow, "
              "watch for the next line", flush=True)
        if self._onnx is not None:
            # Prebuilt fp16 ONNX (model + fused BT.709/uint8 NV12 tail): already
            # fp16 I/O + weights, so never quantize_fp16 again. Static input
            # dims are required (dynamic shapes / pad folding in MIGraphX).
            onb = open(self._onnx, "rb").read()
            prog = mig.parse_onnx_buffer(
                onb, map_input_dims={self._input_name: [1, 3, H, W]})
            print(f"[migx-nv12] ONNX parsed in {time.perf_counter() - t0:.1f}s "
                  f"({os.path.basename(self._onnx)})", flush=True)
        else:
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                opath = f.name
            try:
                cpu = _UpNV12HalfIn(copy.deepcopy(self.torch).cpu().float()).eval()
                torch.onnx.export(cpu, torch.zeros(1, 3, H, W, dtype=torch.float16), opath,
                                  input_names=["x"], output_names=["y"], opset_version=18,
                                  dynamo=False)
            except Exception:
                os.unlink(opath)
                raise
            print(f"[migx-nv12] ONNX exported in {time.perf_counter() - t0:.1f}s", flush=True)
            onb = open(opath, "rb").read()
            os.unlink(opath)
            prog = mig.parse_onnx_buffer(onb)
            mig.quantize_fp16(prog)
        t1 = time.perf_counter()
        prog.compile(mig.get_target("gpu"))   # default offload (host in/out)
        print(f"[migx-nv12] compile done in {time.perf_counter() - t1:.1f}s "
              f"(total {time.perf_counter() - t0:.1f}s)", flush=True)
        if path:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                mig.save(prog, path)           # module-level API; never fatal
                print(f"[migx-nv12] cache saved: {path}", flush=True)
            except Exception as e:  # noqa: BLE001 - surface, don't hide
                print(f"[migx-nv12] cache save FAILED: {e}", flush=True)
        else:
            fd, path = tempfile.mkstemp(suffix="-nv12.mxr")
            os.close(fd)
            mig.save(prog, path)
        return path

    # ---------- ctypes runtime (persistent handles per resolution) ----------
    def _init_cty(self, H, W):
        key = (H, W)
        if key in self._cty:
            return self._cty[key]
        lib = _c_api()
        P = ctypes.c_void_p

        path = self._cache_path(H, W, suffix="-NV12h")
        tmp = path is None                       # cache disabled -> temp file
        if tmp:
            fd, path = tempfile.mkstemp(suffix="-nv12.mxr")
            os.close(fd)
        if not os.path.isfile(path):
            path = self._compile_save(H, W, path)
        else:
            print(f"[migx-nv12] cache hit {H}x{W} ({path})", flush=True)

        st = {}
        for attempt in (1, 2):                  # second pass after stale-cache nuke
            try:
                fo = P()
                _chk(lib.migraphx_file_options_create(ctypes.byref(fo)), "file_options")
                prog = P()
                _chk(lib.migraphx_load(ctypes.byref(prog), path.encode(), fo), "load")
                st["prog"] = prog
                ps = P()
                _chk(lib.migraphx_program_get_parameter_shapes(ctypes.byref(ps), prog),
                     "param_shapes")
                shp = P()
                _chk(lib.migraphx_program_parameter_shapes_get(
                    ctypes.byref(shp), ps, self._input_name.encode()),
                     "shape input")
                lp = ctypes.POINTER(ctypes.c_size_t)()
                nl = ctypes.c_size_t()
                _chk(lib.migraphx_shape_lengths(ctypes.byref(lp), ctypes.byref(nl), shp),
                     "in lens")
                dims = [lp[i] for i in range(nl.value)]
                if dims != [1, 3, H, W]:
                    raise RuntimeError(f"stale NV12 cache: input shape {dims}")
                dt = ctypes.c_int()
                _chk(lib.migraphx_shape_type(ctypes.byref(dt), shp), "in dtype")
                if dt.value != 3:        # migraphx_shape_half_type
                    raise RuntimeError(f"stale NV12 cache: input dtype {dt.value} != half")
                inp = np.zeros((1, 3, H, W), np.float16)   # persistent staging buffer
                arg = P()
                _chk(lib.migraphx_argument_create(ctypes.byref(arg), shp,
                                                  inp.ctypes.data_as(ctypes.c_void_p)),
                     "argument")
                params = P()
                _chk(lib.migraphx_program_parameters_create(ctypes.byref(params)), "params")
                _chk(lib.migraphx_program_parameters_add(
                    params, self._input_name.encode(), arg), "add")
                shapes = P()
                _chk(lib.migraphx_program_get_output_shapes(ctypes.byref(shapes), prog),
                     "out shapes")
                sh0 = P()
                _chk(lib.migraphx_shapes_get(ctypes.byref(sh0), shapes, 0), "out shape")
                nbytes = ctypes.c_size_t()
                _chk(lib.migraphx_shape_bytes(ctypes.byref(nbytes), sh0), "out bytes")
                lp2 = ctypes.POINTER(ctypes.c_size_t)()
                nl2 = ctypes.c_size_t()
                _chk(lib.migraphx_shape_lengths(ctypes.byref(lp2), ctypes.byref(nl2), sh0),
                     "out lens")
                out_len = 1
                for i in range(nl2.value):
                    out_len *= int(lp2[i])
                if int(nbytes.value) != out_len:
                    raise RuntimeError("NV12 output is not byte-sized (uint8?)")
                lib.migraphx_shapes_destroy(shapes)
                st.update(inp=inp, arg=arg, params=params, out_len=out_len,
                          arr_t=ctypes.c_uint8 * out_len)
                break
            except Exception:
                if attempt == 2 or tmp or not os.path.isfile(path):
                    raise
                print(f"[migx-nv12] stale/corrupt cache, recompiling: {path}", flush=True)
                try:
                    os.unlink(path)
                except OSError:
                    pass
                path = self._compile_save(H, W, path)
        if tmp:
            try:                                  # load() reads to memory; file can go
                os.unlink(path)
            except OSError:
                pass
        self._cty[key] = st
        return st

    def _reap(self, outs):
        """Destroy program_run's output arguments off the render thread.

        migraphx_arguments_destroy costs ~1.2-1.35ms per call (measured on
        gfx1201 720p NV12 — the 5.5MB host+device frame buffers are freed
        synchronously). A small background queue moves that off the critical
        path; if the queue backs up we destroy inline to bound memory."""
        if self._dq is None:
            with self._dq_lock:
                if self._dq is None:
                    q = queue.Queue(maxsize=8)
                    lib = _c_api()

                    def _loop():
                        while True:
                            a = q.get()
                            if a is None:
                                return
                            try:
                                lib.migraphx_arguments_destroy(a)
                            except Exception:  # noqa: BLE001 - never kill reaper
                                pass

                    threading.Thread(target=_loop, daemon=True,
                                     name="migx-reap").start()
                    self._dq = q
        try:
            self._dq.put_nowait(outs)
        except queue.Full:
            _c_api().migraphx_arguments_destroy(outs)

    def _run_one(self, t1, st, sink=None):
        """t1: (1,3,H,W) cuda tensor -> (1, L) uint8 numpy NV12 bytes.

        If `sink` is given, the live 1-D uint8 view of the MIGX output buffer
        is handed to it before the buffer is destroyed (zero intermediate
        copy: the engine copies straight into its pinned encoder slot) and
        None is returned."""
        lib = _c_api()
        P = ctypes.c_void_p
        # fp16 D2H straight into the persistent staging buffer (no fp32 cast,
        # no extra numpy alloc+memcpy): 0.65 -> 0.23 ms/frame measured
        inp_t = st.get("inp_t")
        if inp_t is None:
            inp_t = torch.from_numpy(st["inp"])    # CPU view sharing memory
            st["inp_t"] = inp_t
        inp_t.copy_(t1.half().contiguous())
        outs = P()
        _chk(lib.migraphx_program_run(ctypes.byref(outs), st["prog"], st["params"]), "run")
        oa = P()
        _chk(lib.migraphx_arguments_get(ctypes.byref(oa), outs, 0), "out_get")
        bufp = ctypes.c_char_p()
        _chk(lib.migraphx_argument_buffer(ctypes.byref(bufp), oa), "buffer")
        try:
            arr = np.ctypeslib.as_array(
                st["arr_t"].from_address(
                    ctypes.cast(bufp, ctypes.c_void_p).value))
            if sink is not None:
                sink(arr)                      # consume BEFORE destroy
                return None
            out = np.array(arr).reshape(1, st["out_len"])    # copy BEFORE destroy
            return out
        finally:
            self._reap(outs)

    def __call__(self, t, sink=None):
        """t: (n,3,H,W) cuda -> NV12 bytes (n, L) uint8 numpy, or an RGB
        cuda tensor when the NV12 path is disabled or has failed.

        With `sink`, each frame's live NV12 view is passed to sink(row) and
        None is returned on the NV12 path (falls back to RGB tensor as usual).
        """
        if self._dead:
            return self._rgb(t)
        used_sink = False
        try:
            n_, _, H, W = t.shape
            st = self._init_cty(H, W)
            if sink is not None:
                used_sink = True
                for i in range(n_):
                    self._run_one(t[i:i + 1], st, sink=sink)
                return None
            rows = [self._run_one(t[i:i + 1], st) for i in range(n_)]
            return rows[0] if n_ == 1 else np.concatenate(rows, 0)
        except torch.AcceleratorError:
            raise          # GPU fault: let the engine's retry-and-flush handle it
        except Exception as e:  # noqa: BLE001 - any setup/runtime failure
            if used_sink or self._rgb is None:
                raise      # sink may have emitted frames, or ONNX has no torch fallback
            if not self._warned:
                print(f"[migx-nv12] NV12 path failed ({type(e).__name__}: {e}); "
                      "falling back to the RGB path for good", flush=True)
                self._warned = True
            self._dead = True
            return self._rgb(t)


class MIGXNV12Onnx(MIGXNV12):
    """Prebuilt fp16 ONNX with fused NV12 tail, run through the MIGXNV12 ctypes path.

    Input parameter must be fp16 RGB {1,3,H,W} named 'input'; output uint8 NV12
    (ow*oh*3/2 bytes). No quantize_fp16 (official fp16 graphs already are) and
    no torch model/RGB fallback: requires_nv12=True tells the engine to keep
    NV12-direct even if edge_aa>0 (engine logs that AA is ignored), and when
    MIGX is disabled or input <720p the engine falls back to a pth model.
    """
    requires_nv12 = True

    def __init__(self, onnx_path, tune="default", input_name="input"):
        super().__init__(torch_model=None, src=onnx_path, tune=tune,
                         onnx_path=onnx_path, input_name=input_name)
