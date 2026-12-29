import os

import pytest

from rve_lite import pipeline
from rve_lite.ui_main import _seg_seconds


def test_seg_seconds_parsing():
    assert _seg_seconds("0（不分段）") == 0
    assert _seg_seconds("5 分鐘") == 300
    assert _seg_seconds("20 分鐘") == 1200


class FakeFU:
    def __init__(self):
        self.split_called = False

    def probe(self, path):
        return {"width": 1280, "height": 720, "fps": 24.0, "duration": 10.0,
                "vcodec": "av1", "pix_fmt": "yuv420p", "acodec": None, "has_audio": False}

    def split(self, src, seg, workdir):
        self.split_called = True
        return ["split_part.mkv"]


def test_prepare_zero_segment_skips_split(tmp_path, monkeypatch):
    fu = FakeFU()
    monkeypatch.setattr(pipeline, "fu", fu)
    src = tmp_path / "ep1.mkv"
    src.write_bytes(b"x")
    cfg = {"interpolate_model": "m", "upscale_model": "", "resolution_multiplier": 2.0,
           "segment_seconds": 0, "encoder": {}, "single_pass": False}
    man = pipeline.prepare(str(src), cfg, job_dir=str(tmp_path / "job"))
    assert fu.split_called is False                      # 0 = no splitting at all
    assert len(man["segments"]) == 1
    assert os.path.normcase(man["segments"][0]["src"]) == os.path.normcase(str(src))
