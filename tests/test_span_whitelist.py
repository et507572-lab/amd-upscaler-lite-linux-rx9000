import copy
import os

import pytest

pytest.importorskip("onnx")
import onnx
import numpy as np

from rve_lite.span_upscaler import (
    SpanStructureError,
    SpanNHWCUpscaler,
    validate_span_model,
)

_ENGINE = "/home/elvistong/桌面/RVE-engine"
_BAL = os.path.join(_ENGINE, "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16_nv12.onnx")
_PERF = os.path.join(_ENGINE, "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16_nv12.onnx")
_RGB = os.path.join(_ENGINE, "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx")

pytestmark = pytest.mark.skipif(not os.path.isfile(_BAL), reason="supported SPAN ONNX model not present")


@pytest.fixture(scope="module")
def base_model():
    return onnx.load(_BAL, load_external_data=False)


def _mut(base_model):
    return copy.deepcopy(base_model)


def _node(model, op_type=None, out_name=None, inp=None):
    for n in model.graph.node:
        if op_type and n.op_type != op_type:
            continue
        if out_name and out_name not in n.output:
            continue
        if inp and inp not in n.input:
            continue
        return n
    raise AssertionError("node not found")


def _conv_by_w(model, w):
    for n in model.graph.node:
        if n.op_type == "Conv" and len(n.input) > 1 and n.input[1] == w:
            return n
    raise AssertionError(w)


def _init(model, name):
    for i in model.graph.initializer:
        if i.name == name:
            return i
    raise AssertionError(name)


def _reject(model, needle=None):
    with pytest.raises(SpanStructureError) as ei:
        validate_span_model(model)
    if needle:
        assert needle.lower() in str(ei.value).lower(), str(ei.value)
    return str(ei.value)


def test_accepts_supported_model(base_model):
    assert validate_span_model(base_model) is True


def test_rejects_performance_5x48_model():
    if not os.path.isfile(_PERF):
        pytest.skip("perf model missing")
    m = onnx.load(_PERF, load_external_data=False)
    _reject(m, "conv")


def test_rejects_rgb_model():
    if not os.path.isfile(_RGB):
        pytest.skip("rgb model missing")
    m = onnx.load(_RGB, load_external_data=False)
    _reject(m, "output dtype")


def test_rejects_wrong_input_dtype(base_model):
    m = _mut(base_model)
    m.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    _reject(m, "input dtype")


def test_rejects_fixed_wrong_resolution(base_model):
    m = _mut(base_model)
    d = m.graph.input[0].type.tensor_type.shape.dim[2]
    d.ClearField("dim_param")
    d.dim_value = 1080
    _reject(m, "fixed dim")


def test_rejects_wrong_output_bytes(base_model):
    m = _mut(base_model)
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 123
    _reject(m, "output shape")


def test_rejects_missing_block_initializer(base_model):
    m = _mut(base_model)
    for i, t in enumerate(m.graph.initializer):
        if t.name == "block_8.att_conv.weight":
            del m.graph.initializer[i]
            break
    _reject(m, "missing initializer")


def test_rejects_wrong_conv1_channels(base_model):
    m = _mut(base_model)
    t = _init(m, "conv_1.1.eval_conv.weight")
    new = onnx.numpy_helper.from_array(np.zeros((64, 10, 3, 3), np.float16), "conv_1.1.eval_conv.weight")
    t.CopyFrom(new)
    _reject(m, "shape")


def test_rejects_wrong_conv_cat_channels(base_model):
    m = _mut(base_model)
    t = _init(m, "conv_cat.weight")
    new = onnx.numpy_helper.from_array(np.zeros((64, 128, 1, 1), np.float16), "conv_cat.weight")
    t.CopyFrom(new)
    _reject(m, "shape")


def test_rejects_missing_tanh_att_pattern(base_model):
    m = _mut(base_model)
    n = _node(m, "Tanh", out_name="/block_3/Tanh_output_0")
    n.op_type = "Sigmoid"
    _reject(m)


def test_rejects_wrong_att_conv_input(base_model):
    m = _mut(base_model)
    n = _conv_by_w(m, "block_2.att_conv.weight")
    n.input[0] = "/block_2/Add_output_0"
    _reject(m, "att_conv")


def test_rejects_wrong_block_chain(base_model):
    m = _mut(base_model)
    n = _conv_by_w(m, "block_2.c1_r.eval_conv.weight")
    n.input[0] = "/conv_1/conv_1.1/eval_conv/Conv_output_0"
    _reject(m, "input wiring")


def test_rejects_wrong_residual(base_model):
    m = _mut(base_model)
    n = _node(m, "Add", out_name="/block_2/Add_output_0")
    n.input[0] = "/conv_1/conv_1.1/eval_conv/Conv_output_0"
    _reject(m, "residual")


def test_rejects_wrong_concat_order(base_model):
    m = _mut(base_model)
    cc = _conv_by_w(m, "conv_cat.weight")
    cat = _node(m, "Concat", out_name=cc.input[0])
    cat.input[0], cat.input[1] = cat.input[1], cat.input[0]
    _reject(m, "concat order")


def test_rejects_wrong_depth_to_space(base_model):
    m = _mut(base_model)
    n = _node(m, "DepthToSpace")
    for a in n.attribute:
        if a.name == "blocksize":
            a.i = 2
    _reject(m, "blocksize")


def test_rejects_wrong_d2s_mode(base_model):
    m = _mut(base_model)
    n = _node(m, "DepthToSpace")
    for a in n.attribute:
        if a.name == "mode":
            a.s = b"DCR"
    _reject(m, "mode")


def test_rejects_wrong_pad_mode(base_model):
    m = _mut(base_model)
    n = _node(m, "Pad")
    for a in n.attribute:
        if a.name == "mode":
            a.s = b"constant"
    _reject(m, "pad mode")


def test_rejects_tampered_tail_constant(base_model):
    m = _mut(base_model)
    hit = None
    for n in m.graph.node:
        if n.op_type != "Constant":
            continue
        for a in n.attribute:
            if a.name != "value":
                continue
            tv = onnx.helper.get_attribute_value(a)
            if isinstance(tv, onnx.TensorProto) and tv.data_type == onnx.TensorProto.FLOAT:
                arr = onnx.numpy_helper.to_array(tv)
                if arr.size == 1 and abs(float(arr.ravel()[0]) - 1.5748) < 1e-4:
                    hit = (n, a)
                    break
        if hit:
            break
    assert hit is not None
    n, a = hit
    a.t.CopyFrom(onnx.numpy_helper.from_array(np.array([1.0], np.float32)))
    _reject(m, "constant")


def test_rejects_unsupported_extra_node(base_model):
    m = _mut(base_model)
    extra = onnx.helper.make_node("Sigmoid", ["input"], ["rogue_out"], name="rogue")
    m.graph.node.append(extra)
    _reject(m, "unsupported op")


def test_rejects_missing_relu(base_model):
    m = _mut(base_model)
    for i, n in enumerate(m.graph.node):
        if n.op_type == "Relu":
            del m.graph.node[i]
            break
    _reject(m, "relu count")


def test_upscaler_init_raises_before_compiling(base_model, tmp_path, monkeypatch):
    m = _mut(base_model)
    n = _node(m, "Pad")
    for a in n.attribute:
        if a.name == "mode":
            a.s = b"constant"
    bad = tmp_path / "bad_span.onnx"
    onnx.save(m, str(bad))
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("RVELITE_SPAN_CACHE", str(cache))
    with pytest.raises(SpanStructureError) as ei:
        SpanNHWCUpscaler(str(bad))
    assert "whitelist" in str(ei.value)
    assert not list(cache.glob("libspan_lite_*.so"))
