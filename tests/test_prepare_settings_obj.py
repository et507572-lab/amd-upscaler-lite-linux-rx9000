"""prepare()/run() must accept a Settings object, not only a dict.

Regression: 'argument of type Settings is not a container or iterable' raised
when the UI passed self.settings straight into pipeline.prepare().
"""
import os

import pytest

from rve_lite import pipeline
from rve_lite.settings import Settings


class FakeFU:
    """No real ffmpeg: probe returns 720p24 and split yields one segment."""

    def probe(self, path):
        return {"width": 1280, "height": 720, "fps": 24.0, "duration": 10.0,
                "vcodec": "h264", "pix_fmt": "yuv420p", "acodec": "aac", "has_audio": True}

    def split(self, src, seg, workdir):
        os.makedirs(workdir, exist_ok=True)
        return [src]


@pytest.fixture()
def st(tmp_path):
    return Settings(str(tmp_path / "settings.json"))


def test_stage_model_accepts_settings_object(st):
    assert pipeline.stage_model(st, "upscale")            # B2 default: upscale on
    assert pipeline.stage_model(st, "denoise") is None    # restorations off


def test_has_helper_handles_objects_and_dicts(st):
    assert pipeline._has(st, "use_upscale") is True
    assert pipeline._has({"use_upscale": True}, "use_upscale") is True
    assert pipeline._has(st, "no_such_key") is False
    assert pipeline._has(None, "use_upscale") is False


def test_prepare_accepts_settings_object(st, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "fu", FakeFU())
    src = tmp_path / "ep1.mkv"
    src.write_bytes(b"x")
    man = pipeline.prepare(str(src), st, job_dir=str(tmp_path / "job"))
    assert man["segments"]
    assert "_rveLite_" in os.path.basename(man["output"])
    assert man["info"]["width"] == 1280
