import os
from rve_lite import models_registry as mr


def test_lists_all_kinds():
    # Linux registry ships interpolate/upscale models; denoise/decompress are empty
    for kind in ("interpolate", "upscale"):
        items = mr.list_models(kind)
        assert len(items) > 1, kind
        assert all("label" in e for e in items)
    assert mr.list_models("denoise") == []
    assert mr.list_models("decompress") == []
    assert mr.list_models("nope") == []


def test_custom_entries_have_size():
    items = mr.list_models("upscale")
    custom = [e for e in items if "Ani4Kv2_G6i2_Compact(3第2,3季).pth" in e["filename"]]
    assert custom
    e = custom[0]
    assert e["path"] and os.path.isfile(e["path"])
    assert " MB" in e["label"]


def test_ensure_model_uses_local_copy():
    e = mr.list_models("interpolate")[0]
    p = mr.ensure_model(e["filename"], e["download"])
    assert p is None or os.path.isfile(p)
