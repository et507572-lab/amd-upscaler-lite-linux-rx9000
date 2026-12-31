"""SpanNHWCUpscaler — custom HIP kernels (NHWC full SPAN) as a drop-in upscaler.

Contract matches migx_upscaler.MIGXNV12Onnx:
    nv12_direct = True, requires_nv12 = True
    __call__(t, sink=None): t is (n,3,720,1280) cuda half/float planar RGB (0..1)
    sink(row) receives a 1-D uint8 numpy view (5529600 bytes, NV12 2560x1440)
    or, without sink, returns uint8 numpy (n, 5529600).

Only 1280x720 input is supported by the compiled kernels (internal 360x640 grid);
anything else must fall back to MIGX in the engine.

Startup (once per process, cached on disk under ~/.cache/rve-lite/span/):
  * compile rve_lite/span_lite_kernels.hip -> libspan_lite_<hash>.so (hipcc)
  * convert the ONNX fp16 weights to the packed tap-major layout (numpy/onnx)
  * span_create(): upload weights once, allocate all workspace buffers once,
    create pinned host NV12 buffer (reused for every frame)
Each frame: launches all kernels on torch's current CUDA/HIP stream, then
async D2H into the pinned buffer + stream sync (same sync model as MIGX run).
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading

import numpy as np
import torch

_NV12_BYTES = 5529600


def _cache_root():
    root = os.environ.get("RVELITE_SPAN_CACHE") or os.path.join(
        os.path.expanduser("~/.cache"), "rve-lite", "span")
    os.makedirs(root, exist_ok=True)
    return root


def _hipcc():
    for c in ("/opt/rocm/bin/hipcc", shutil.which("hipcc")):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise RuntimeError("hipcc not found (needed to build span_lite kernels)")


def _src_hip():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "span_lite_kernels.hip")


def _ensure_so():
    src = _src_hip()
    if not os.path.isfile(src):
        raise RuntimeError("span_lite_kernels.hip missing")
    h = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
    out = os.path.join(_cache_root(), f"libspan_lite_{h}.so")
    if os.path.isfile(out):
        return out
    tmp = out + f".tmp{os.getpid()}"
    arch = os.environ.get("RVELITE_SPAN_ARCH", "gfx1201")
    cmd = [_hipcc(), "-O3", f"--offload-arch={arch}", "-shared", "-fPIC", src, "-o", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise RuntimeError("hipcc build failed: " + (r.stderr or r.stdout)[-800:])
    os.replace(tmp, out)
    return out


def _pack3x3(w, pad_ci=None):
    w = np.asarray(w, dtype=np.float16)
    if pad_ci is not None and pad_ci > w.shape[1]:
        oc, ci, kh, kw = w.shape
        z = np.zeros((oc, pad_ci, kh, kw), dtype=np.float16)
        z[:, :ci] = w
        w = z
    return w.transpose(0, 2, 3, 1).reshape(w.shape[0], 9, w.shape[1])


def _ensure_weights(onnx_path):
    st = os.stat(onnx_path)
    tag = f"{st.st_size}-{int(st.st_mtime)}"
    src_tag = hashlib.sha1(b"v1" + open(onnx_path, "rb").read(65536)).hexdigest()[:8]
    wdir = os.path.join(_cache_root(), f"weights_{tag}_{src_tag}")
    marker = os.path.join(wdir, "OK")
    if os.path.isfile(marker):
        return wdir
    import onnx
    m = onnx.load(onnx_path, load_external_data=False)
    W = {i.name: onnx.numpy_helper.to_array(i) for i in m.graph.initializer}
    need = ["conv_1.1.eval_conv.weight", "block_8.att_conv.weight", "conv_cat.weight",
            "to_pixel.eval_conv.weight"]
    for nm in need:
        if nm not in W:
            raise RuntimeError(f"not an AniJaNai-style SPAN onnx ({nm} missing)")
    tmp = tempfile.mkdtemp(dir=_cache_root(), prefix="w_tmp_")
    try:
        def dump(name, arr):
            np.asarray(arr, dtype=np.float16).tofile(os.path.join(tmp, name))
        dump("sw_conv1.bin", _pack3x3(W["conv_1.1.eval_conv.weight"], pad_ci=16))
        dump("sb_conv1.bin", W["conv_1.1.eval_conv.bias"])
        for k in range(1, 9):
            for nm, key in (("c1", "c1_r"), ("c2", "c2_r"), ("c3", "c3_r")):
                dump(f"sw_b{k}_{nm}.bin", _pack3x3(W[f"block_{k}.{key}.eval_conv.weight"]))
                dump(f"sb_b{k}_{nm}.bin", W[f"block_{k}.{key}.eval_conv.bias"])
            dump(f"sw_b{k}_att.bin", np.asarray(W[f"block_{k}.att_conv.weight"], np.float16).reshape(64, 64))
            dump(f"sb_b{k}_att.bin", W[f"block_{k}.att_conv.bias"])
        dump("sw_cat.bin", np.asarray(W["conv_cat.weight"], np.float16).reshape(64, 256))
        dump("sb_cat.bin", W["conv_cat.bias"])
        dump("sw_topix.bin", _pack3x3(W["to_pixel.eval_conv.weight"]))
        dump("sb_topix.bin", W["to_pixel.eval_conv.bias"])
        open(os.path.join(tmp, "OK"), "w").close()
        os.replace(tmp, wdir) if not os.path.exists(wdir) else None
        if not os.path.isfile(marker):
            raise RuntimeError("weights dir race")
    finally:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
    return wdir


class SpanStructureError(RuntimeError):
    """ONNX model does not match the exact graph the SPAN HIP kernels implement."""


_SPAN_ALLOWED_OPS = {
    "Conv", "Relu", "Add", "Mul", "Tanh", "Concat", "DepthToSpace",
    "AveragePool", "Clip", "Cast", "Slice", "Sub", "Div", "Pad",
    "Reshape", "Transpose", "Unsqueeze", "Shape", "Gather", "Mod", "Constant",
}
_SPAN_TAIL_CONSTS = (0.2126, 0.7152, 0.0722, 1.5748, 1.8556,
                     16.0, 128.0, 219.0, 224.0, 255.0)


def validate_span_model(model, input_name="input"):
    """Strict whitelist: accept only the exact 8x64 SPAN -> NV12 ONNX graph
    implemented by span_lite_kernels.hip. Raises SpanStructureError with a
    precise reason; never tries to run an unknown graph.
    """
    import onnx
    from onnx import TensorProto
    g = model.graph

    def fail(msg):
        raise SpanStructureError("span whitelist reject: " + msg)

    def attrs(node):
        return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}

    # ---- graph I/O contract ----
    if len(g.input) != 1:
        fail(f"expected 1 graph input, got {len(g.input)}")
    inp = g.input[0]
    if inp.name != input_name:
        fail(f"input name {inp.name!r} != expected {input_name!r}")
    if not inp.type.HasField("tensor_type") or inp.type.tensor_type.elem_type != TensorProto.FLOAT16:
        fail(f"input dtype must be FLOAT16, got elem_type={inp.type.tensor_type.elem_type}")
    dims = inp.type.tensor_type.shape.dim
    if len(dims) != 4:
        fail(f"input rank must be 4, got {len(dims)}")
    d0 = dims[0].dim_value if dims[0].HasField("dim_value") else None
    d1 = dims[1].dim_value if dims[1].HasField("dim_value") else None
    if d0 != 1 or d1 != 3:
        fail(f"input shape must be [1,3,H,W], got first dims {d0},{d1}")
    for ax, want in ((2, 720), (3, 1280)):
        if dims[ax].HasField("dim_value") and dims[ax].dim_value != want:
            fail(f"input fixed dim[{ax}]={dims[ax].dim_value} != {want}")

    if len(g.output) != 1:
        fail(f"expected 1 graph output (tail NV12), got {len(g.output)}")
    out = g.output[0]
    ot = out.type.tensor_type
    if ot.elem_type != TensorProto.UINT8:
        fail(f"output dtype must be UINT8, got elem_type={ot.elem_type}")
    if len(ot.shape.dim) != 2 or ot.shape.dim[0].dim_value != 1 or ot.shape.dim[1].dim_value != _NV12_BYTES:
        fail(f"output shape must be [1,{_NV12_BYTES}], got "
             f"{[d.dim_value if d.HasField('dim_value') else d.dim_param for d in ot.shape.dim]}")

    # ---- op allowlist / mandatory op mix ----
    nodes = list(g.node)
    by_op = {}
    for n in nodes:
        if n.op_type not in _SPAN_ALLOWED_OPS:
            fail(f"unsupported op {n.op_type} ({n.name or n.output[:1]})")
        by_op.setdefault(n.op_type, []).append(n)
    for op, want in (("Conv", 35), ("Relu", 16), ("Tanh", 8), ("Pad", 1),
                     ("DepthToSpace", 1), ("AveragePool", 2), ("Clip", 3)):
        got = len(by_op.get(op, []))
        if got != want:
            fail(f"{op} count {got} != {want}")

    # ---- initializer whitelist (names / shapes / dtype) ----
    W = {i.name: i for i in g.initializer}
    def arr(i):
        return onnx.numpy_helper.to_array(i)
    expected = {}
    expected["conv_1.1.eval_conv.weight"] = (64, 12, 3, 3)
    expected["conv_1.1.eval_conv.bias"] = (64,)
    for k in range(1, 9):
        for key in ("c1_r", "c2_r", "c3_r"):
            expected[f"block_{k}.{key}.eval_conv.weight"] = (64, 64, 3, 3)
            expected[f"block_{k}.{key}.eval_conv.bias"] = (64,)
        expected[f"block_{k}.att_conv.weight"] = (64, 64, 1, 1)
        expected[f"block_{k}.att_conv.bias"] = (64,)
    expected["conv_cat.weight"] = (64, 256, 1, 1)
    expected["conv_cat.bias"] = (64,)
    expected["to_pixel.eval_conv.weight"] = (48, 64, 3, 3)
    expected["to_pixel.eval_conv.bias"] = (48,)
    for nm, shape in expected.items():
        if nm not in W:
            fail(f"missing initializer {nm}")
        a = arr(W[nm])
        if tuple(a.shape) != shape:
            fail(f"{nm} shape {tuple(a.shape)} != {shape}")
        if a.dtype != np.float16:
            fail(f"{nm} dtype {a.dtype} != float16")
    for nm in W:
        if (nm.endswith(".weight") or nm.endswith(".bias")) and nm not in expected:
            fail(f"unexpected extra weight/bias initializer {nm}")

    # ---- conv lookup helpers ----
    conv_by_w = {}
    for n in by_op["Conv"]:
        if len(n.input) < 3:
            fail(f"Conv {n.name} missing weight/bias input")
        w, b = n.input[1], n.input[2]
        if w not in expected or not w.endswith(".weight"):
            fail(f"Conv uses unknown weight {w}")
        if b != w[:-len(".weight")] + ".bias":
            fail(f"Conv {w} bias {b} mismatch")
        if w in conv_by_w:
            fail(f"duplicate Conv for weight {w}")
        a = attrs(n)
        want_ks = [1, 1] if (".att_conv." in w or w == "conv_cat.weight") else [3, 3]
        want_pad = [0, 0, 0, 0] if (".att_conv." in w or w == "conv_cat.weight") else [1, 1, 1, 1]
        if list(a.get("kernel_shape", [])) != want_ks:
            fail(f"{w} kernel_shape {a.get('kernel_shape')} != {want_ks}")
        if list(a.get("pads", [])) != want_pad:
            fail(f"{w} pads {a.get('pads')} != {want_pad}")
        if list(a.get("strides", [])) != [1, 1] or list(a.get("dilations", [])) != [1, 1]:
            fail(f"{w} stride/dilation must be 1")
        if int(a.get("group", 1)) != 1:
            fail(f"{w} group != 1")
        conv_by_w[w] = n
    for w in expected:
        if w.endswith(".weight") and w not in conv_by_w:
            fail(f"no Conv node consumes {w}")
    for w in ("conv_1.1.eval_conv.weight", "block_8.att_conv.weight",
              "conv_cat.weight", "to_pixel.eval_conv.weight"):
        if w not in conv_by_w:
            fail(f"missing required conv {w}")

    producer = {}
    consumers = {}
    for idx, n in enumerate(nodes):
        for o in n.output:
            producer[o] = (idx, n)
        for i in n.input:
            if i:
                consumers.setdefault(i, []).append(n)

    def consumers_op(t, op):
        return [c for c in consumers.get(t, []) if c.op_type == op]

    # ---- prologue: reflect Pad + pixel_unshuffle(2x) via Reshape/Transpose/Reshape ----
    pads = by_op["Pad"]
    pad = pads[0]
    if str(attrs(pad).get("mode", b"constant")) not in ("reflect", "b'reflect'"):
        fail(f"Pad mode {attrs(pad).get('mode')} != reflect")
    if pad.input[0] != input_name:
        fail("Pad must consume graph input directly")
    if pad.input[1] in W:
        fail("Pad must have dynamic pads")
    c1n = conv_by_w["conv_1.1.eval_conv.weight"]
    r2 = producer.get(c1n.input[0], (None, None))[1]
    if r2 is None or r2.op_type != "Reshape":
        fail("conv_1 input must come from Reshape (unshuffle tail)")
    tr = producer.get(r2.input[0], (None, None))[1]
    if tr is None or tr.op_type != "Transpose" or list(attrs(tr).get("perm", [])) != [0, 1, 3, 5, 2, 4]:
        fail("missing pixel_unshuffle 2x Transpose(perm=[0,1,3,5,2,4]) before conv_1")
    r1 = producer.get(tr.input[0], (None, None))[1]
    if r1 is None or r1.op_type != "Reshape" or r1.input[0] != pad.output[0]:
        fail("pixel_unshuffle prologue must be Pad -> Reshape -> Transpose -> Reshape")

    # ---- 8 identical blocks: c1/relu, c2/relu, c3, Add(prev, c3), att(1x1)+Tanh+Mul ----
    conv1_out = c1n.output[0]
    prev_res = conv1_out
    blocks = {}
    for k in range(1, 9):
        c1 = conv_by_w[f"block_{k}.c1_r.eval_conv.weight"]
        want_in = conv1_out if k == 1 else blocks[k - 1]["mul"]
        if c1.input[0] != want_in:
            fail(f"block_{k} c1 input wiring mismatch")
        r_1 = consumers_op(c1.output[0], "Relu")
        if len(r_1) != 1:
            fail(f"block_{k} c1 output must feed exactly one Relu")
        c2 = conv_by_w[f"block_{k}.c2_r.eval_conv.weight"]
        if c2.input[0] != r_1[0].output[0]:
            fail(f"block_{k} c2 input wiring mismatch")
        r_2 = consumers_op(c2.output[0], "Relu")
        if len(r_2) != 1:
            fail(f"block_{k} c2 output must feed exactly one Relu")
        c3 = conv_by_w[f"block_{k}.c3_r.eval_conv.weight"]
        if c3.input[0] != r_2[0].output[0]:
            fail(f"block_{k} c3 input wiring mismatch")
        adds = consumers_op(c3.output[0], "Add")
        if len(adds) != 1 or set(adds[0].input) != {prev_res, c3.output[0]}:
            fail(f"block_{k} residual Add wiring mismatch")
        add = adds[0]
        att = conv_by_w[f"block_{k}.att_conv.weight"]
        if att.input[0] != c3.output[0]:
            fail(f"block_{k} att_conv must take c3 conv output (not Add output)")
        tanh = consumers_op(att.output[0], "Tanh")
        if len(tanh) != 1:
            fail(f"block_{k} att_conv output must feed exactly one Tanh")
        muls = [c for c in consumers.get(tanh[0].output[0], [])
                if c.op_type == "Mul" and set(c.input) == {add.output[0], tanh[0].output[0]}]
        if len(muls) != 1:
            fail(f"block_{k} att gate must be Mul(Add, Tanh)")
        blocks[k] = {"mul": muls[0].output[0], "relu1": r_1[0].output[0]}
        prev_res = blocks[k]["mul"]
        if k == 8 and len(consumers.get(c3.output[0], [])) != 2:
            fail("block_8 c3 output must feed exactly Add + att_conv")

    # ---- conv_cat concat order: [conv_1, block_8_Mul, block_1_Mul, block_8_c1_relu] ----
    cc = conv_by_w["conv_cat.weight"]
    cat = producer.get(cc.input[0], (None, None))[1]
    if cat is None or cat.op_type != "Concat" or int(attrs(cat).get("axis", -1)) != 1:
        fail("conv_cat input must be Concat(axis=1)")
    want_cat = [conv1_out, blocks[8]["mul"], blocks[1]["mul"], blocks[8]["relu1"]]
    if list(cat.input) != want_cat:
        fail("conv_cat Concat order must be [conv_1, block_8_Mul, block_1_Mul, block_8_c1_relu]")

    # ---- conv_cat -> to_pixel(3x3) -> DepthToSpace(r=4, CRD) ----
    tp = conv_by_w["to_pixel.eval_conv.weight"]
    if tp.input[0] != cc.output[0]:
        fail("to_pixel conv must take conv_cat output")
    d2s = consumers_op(tp.output[0], "DepthToSpace")
    if len(d2s) != 1:
        fail("to_pixel output must feed exactly one DepthToSpace")
    da = attrs(d2s[0])
    if int(da.get("blocksize", 0)) != 4:
        fail(f"DepthToSpace blocksize {da.get('blocksize')} != 4")
    if str(da.get("mode", b"")).replace("b'", "").replace("'", "") != "CRD":
        fail(f"DepthToSpace mode {da.get('mode')} != CRD")

    # ---- NV12 tail: BT.709 limited constants, 2x2 AveragePool chroma, uint8 output ----
    floats = []
    for n in by_op["Constant"]:
        for a in n.attribute:
            if a.name != "value":
                continue
            tv = onnx.helper.get_attribute_value(a)
            if isinstance(tv, onnx.TensorProto) and tv.data_type == TensorProto.FLOAT:
                floats.extend(np.asarray(onnx.numpy_helper.to_array(tv), dtype=np.float32).ravel().tolist())
    for want in _SPAN_TAIL_CONSTS:
        if not any(abs(v - want) < 1e-3 for v in floats):
            fail(f"BT.709/NV12 tail constant {want} missing")
    for ap in by_op["AveragePool"]:
        aa = attrs(ap)
        if list(aa.get("kernel_shape", [])) != [2, 2] or list(aa.get("strides", [])) != [2, 2]:
            fail("tail AveragePool must be 2x2 stride2")
        if list(aa.get("pads", [0, 0, 0, 0])) != [0, 0, 0, 0]:
            fail("tail AveragePool pads must be 0")
        if int(aa.get("ceil_mode", 0)) != 0:
            fail("tail AveragePool ceil_mode must be 0")
    # DepthToSpace output must reach graph output
    seen = set()
    stack = [out.name]
    while stack:
        t = stack.pop()
        if t in seen or t not in producer:
            continue
        seen.add(t)
        n = producer[t][1]
        if t == d2s[0].output[0]:
            break
        stack.extend([i for i in n.input if i])
    else:
        fail("DepthToSpace output does not reach graph output")
    # final output node must be Concat(axis=1) of Y + UV uint8 planes
    fo = producer.get(out.name, (None, None))[1]
    if fo is None or fo.op_type != "Concat" or int(attrs(fo).get("axis", -1)) != 1 or len(fo.input) != 2:
        fail("graph output must be Concat(axis=1, [Y, UV])")
    return True


def _validate_onnx_file(onnx_path, input_name="input"):
    import onnx
    m = onnx.load(onnx_path, load_external_data=False)
    return validate_span_model(m, input_name=input_name)


class SpanNHWCUpscaler:
    nv12_direct = True
    requires_nv12 = True
    supports_resolutions = ((1280, 720),)

    def __init__(self, onnx_path, tune="default", input_name="input"):
        self.onnx_path = onnx_path
        self._lock = threading.Lock()
        # strict whitelist BEFORE compiling/loading anything; raises
        # SpanStructureError with the exact mismatch for engine fallback log
        _validate_onnx_file(onnx_path, input_name=input_name)
        so = _ensure_so()
        wdir = _ensure_weights(onnx_path)
        self._lib = ctypes.CDLL(so)
        self._lib.span_create.restype = ctypes.c_void_p
        self._lib.span_create.argtypes = [ctypes.c_char_p]
        self._lib.span_run.restype = ctypes.c_int
        self._lib.span_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self._lib.span_out_ptr.restype = ctypes.c_void_p
        self._lib.span_out_ptr.argtypes = [ctypes.c_void_p]
        self._lib.span_destroy.argtypes = [ctypes.c_void_p]
        ctx = self._lib.span_create(wdir.encode())
        if not ctx:
            raise RuntimeError("span_create failed (weights/workspace alloc)")
        self._ctx = ctx

    def __del__(self):
        ctx = getattr(self, "_ctx", None)
        if ctx:
            try:
                self._lib.span_destroy(ctx)
            except Exception:  # noqa: BLE001
                pass
            self._ctx = None

    def _run_frame(self, xi, stream):
        if xi.dtype != torch.float16:
            xi = xi.half()
        if not xi.is_contiguous():
            xi = xi.contiguous()
        rc = self._lib.span_run(ctypes.c_void_p(self._ctx),
                                ctypes.c_void_p(xi.data_ptr()),
                                ctypes.c_void_p(int(stream)))
        if rc != 0:
            raise RuntimeError(f"span_run failed rc={rc}")
        ptr = self._lib.span_out_ptr(self._ctx)
        return np.ctypeslib.as_array(
            ctypes.cast(ctypes.c_void_p(ptr), ctypes.POINTER(ctypes.c_uint8)),
            (self._N,))

    _N = _NV12_BYTES

    def __call__(self, t, sink=None):
        n = t.shape[0]
        stream = int(torch.cuda.current_stream(t.device).cuda_stream)
        if sink is not None:
            with self._lock:
                for i in range(n):
                    sink(self._run_frame(t[i:i + 1], stream))
            return None
        rows = []
        with self._lock:
            for i in range(n):
                rows.append(np.array(self._run_frame(t[i:i + 1], stream)))
        out = np.stack(rows, 0)
        return out
