"""Stage on/off must survive a settings round-trip (it used to be silently lost)
and must drive the output filename and the Media info preview.

Regression: with `Interpolate` unchecked the app still wrote `..._48fps.mkv`
while actually rendering 24 fps, and the Media info panel still promised
24.0 -> 48.0 / 286 -> 572 frames.
"""
import os

import pytest

from rve_lite import pipeline
from rve_lite.settings import DEFAULTS, Settings
from rve_lite.ui_main import _info_rows

CLIP = r"C:/agent space/p10.mkv"
needs_clip = pytest.mark.skipif(not os.path.isfile(CLIP), reason="needs the 720p/24 test clip")


def test_stage_model_flag_off_wins():
    s = {"denoise_model": "some.pth", "use_denoise": False}
    assert pipeline.stage_model(s, "denoise") is None
    s2 = {"denoise_model": "some.pth", "use_denoise": True}
    assert pipeline.stage_model(s2, "denoise") == "some.pth"


def test_stage_model_legacy_without_flag():
    assert pipeline.stage_model({"upscale_model": "u.pth"}, "upscale") == "u.pth"
    assert pipeline.stage_model({"upscale_model": ""}, "upscale") is None


def test_stage_model_empty_name_never_runs():
    assert pipeline.stage_model({"upscale_model": "", "use_upscale": True}, "upscale") is None


def test_settings_roundtrip_keeps_stage_flags(tmp_path):
    path = tmp_path / "settings.json"
    s = Settings(str(path))
    s.data.update({"denoise_model": "1x_DeHalo_v1_Compact降噪(2).pth", "use_denoise": False,
                   "upscale_model": "2x_APISR_RRDB_GAN_generator(3時間vsr).pth",
                   "use_upscale": True})
    s.save()
    again = Settings(str(path))
    assert again.data["use_denoise"] is False
    assert again.data["use_upscale"] is True
    assert again.data["denoise_model"] == "1x_DeHalo_v1_Compact降噪(2).pth"   # name kept
    assert pipeline.stage_model(again.data, "denoise") is None                # but stage off
    assert pipeline.stage_model(again.data, "upscale").endswith(".pth")


@needs_clip
def test_interpolate_on_still_doubles_the_name(tmp_path):
    man = pipeline.prepare(CLIP, _cfg(use_interpolate=True, use_upscale=False),
                           job_dir=str(tmp_path / "j"))
    assert "48fps" in os.path.basename(man["output"])


@needs_clip
def test_upscale_off_keeps_source_resolution_in_name(tmp_path):
    man = pipeline.prepare(CLIP, _cfg(use_interpolate=True, use_upscale=False),
                           job_dir=str(tmp_path / "j"))
    assert "720p" in os.path.basename(man["output"])


@needs_clip
def test_preview_rows_follow_the_toggles():
    info = pipeline.fu.probe(CLIP)

    off = dict(_info_rows(info, _cfg(use_interpolate=False, use_upscale=False)))
    assert off["FPS"] == "24.0 -> 24.0（唔插幀：Interpolate 未開）"
    a, b = off["Frame Count"].split(" -> ")
    assert a == b

    on = dict(_info_rows(info, _cfg(use_interpolate=True, use_upscale=False)))
    assert on["FPS"] == "24.0 -> 48.0"
    c, d = on["Frame Count"].split(" -> ")
    assert c != d


def test_interpolate_off_keeps_factor_out_of_the_pipeline():
    """run() must not scale fps/frames when the interpolate stage is off."""
    assert pipeline.stage_model(_cfg(use_interpolate=False), "interpolate") is None
    assert pipeline.stage_model(_cfg(use_interpolate=True), "interpolate")


def test_shipped_defaults_are_b2_core():
    """The shipped defaults must be the B2 route (no restorations)."""
    d = dict(DEFAULTS)
    assert pipeline.stage_model(d, "denoise") is None
    assert pipeline.stage_model(d, "decompress") is None
    assert pipeline.stage_model(d, "upscale") is not None


def _cfg(**over):
    cfg = dict(DEFAULTS)
    cfg.update({
        "interpolate_factor": 2.0,
        "resolution_multiplier": 2.0,
        "upscale_model": "2x_APISR_RRDB_GAN_generator(3時間vsr).pth",
        "denoise_model": "",
        "decompress_model": "",
        "segment_seconds": 0,
    })
    cfg.update(over)
    return cfg


@needs_clip
def test_interpolate_off_names_the_file_at_source_fps(tmp_path):
    man = pipeline.prepare(CLIP, _cfg(use_interpolate=False, use_upscale=False),
                           job_dir=str(tmp_path / "j"))
    name = os.path.basename(man["output"])
    assert "24fps" in name and "48fps" not in name


def test_concat_prefers_pass_b_even_without_upscale(tmp_path, monkeypatch):
    """Native engine writes pass B only.

    The concat step used to pick pass A whenever no upscale model was active,
    which made every native run with Upscale off die with
    'no rendered segments to concat'.
    """
    job = tmp_path / "j"
    job.mkdir()
    (job / "b.mkv").write_bytes(b"payload")
    src = tmp_path / "in.mkv"
    src.write_bytes(b"src")
    man = {
        "job_dir": str(job), "input": str(src), "output": str(tmp_path / "o.mkv"),
        "info": {"fps": 24.0, "width": 1280, "height": 720},
        "segments": [{"a": "done", "b": "done", "pa": "a.mkv", "pb": "b.mkv"}],
    }
    seen = {}
    monkeypatch.setattr(pipeline.fu, "concat",
                        lambda parts, out, workdir=None: seen.setdefault("parts", list(parts)))
    monkeypatch.setattr(pipeline.fu, "remux_final",
                        lambda merged, s, out, **k: open(out, "wb").write(b"v"))
    pipeline.run(man, _cfg(use_interpolate=False, use_upscale=False), on_log=None, job_dir=str(job))
    assert seen["parts"] == [str(job / "b.mkv")]      # pass B, never pass A
    assert man["segments"][0]["b"] == "done"


def test_concat_falls_back_to_pass_a_when_pass_b_is_empty(tmp_path, monkeypatch):
    job = tmp_path / "j"
    job.mkdir()
    (job / "b.mkv").write_bytes(b"")                  # 0-byte pass B must not win
    (job / "a.mkv").write_bytes(b"payload")
    src = tmp_path / "in.mkv"
    src.write_bytes(b"src")
    man = {
        "job_dir": str(job), "input": str(src), "output": str(tmp_path / "o.mkv"),
        "info": {"fps": 24.0, "width": 1280, "height": 720},
        "segments": [{"a": "done", "b": "done", "pa": "a.mkv", "pb": "b.mkv"}],
    }
    seen = {}
    monkeypatch.setattr(pipeline.fu, "concat",
                        lambda parts, out, workdir=None: seen.setdefault("parts", list(parts)))
    monkeypatch.setattr(pipeline.fu, "remux_final",
                        lambda merged, s, out, **k: open(out, "wb").write(b"v"))
    pipeline.run(man, _cfg(), on_log=None, job_dir=str(job))
    assert seen["parts"] == [str(job / "a.mkv")]


def test_missing_input_fails_instead_of_reporting_done(tmp_path, monkeypatch):
    """A render that cannot produce the final file must end as 'failed'.

    The user's song job finished pass B, then lost the source file, so the audio
    copy failed — and the job still showed up as done with no output anywhere.
    """
    job = tmp_path / "j"
    job.mkdir()
    (job / "b.mkv").write_bytes(b"payload")
    man = {
        "job_dir": str(job), "input": str(tmp_path / "gone.mkv"),
        "output": str(tmp_path / "o.mkv"),
        "info": {"fps": 30.0, "width": 1920, "height": 1080},
        "segments": [{"a": "done", "b": "done", "pa": "a.mkv", "pb": "b.mkv"}],
    }
    monkeypatch.setattr(pipeline.fu, "concat", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.fu, "remux_final", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="輸入檔唔見咗"):
        pipeline.run(man, _cfg(), on_log=None, job_dir=str(job))
    assert man["state"] == "failed"
    assert pipeline.load(str(job))["state"] == "failed"      # persisted, so no false 'done'


def test_missing_input_fails_fast_before_rendering(tmp_path):
    man = {
        "job_dir": str(tmp_path), "input": str(tmp_path / "gone.mkv"),
        "output": str(tmp_path / "o.mkv"),
        "info": {"fps": 24.0, "width": 1280, "height": 720},
        "segments": [{"a": "pending", "b": "pending", "pa": "a.mkv", "pb": "b.mkv"}],
    }
    with pytest.raises(RuntimeError, match="輸入檔唔存在"):
        pipeline.run(man, _cfg(), on_log=None, job_dir=str(tmp_path))


def test_output_must_exist_to_finish(tmp_path, monkeypatch):
    job = tmp_path / "j"
    job.mkdir()
    (job / "b.mkv").write_bytes(b"payload")
    src = tmp_path / "in.mkv"
    src.write_bytes(b"src")
    man = {
        "job_dir": str(job), "input": str(src), "output": str(tmp_path / "never.mkv"),
        "info": {"fps": 24.0, "width": 1280, "height": 720},
        "segments": [{"a": "done", "b": "done", "pa": "a.mkv", "pb": "b.mkv"}],
    }
    monkeypatch.setattr(pipeline.fu, "concat", lambda *a, **k: None)
    monkeypatch.setattr(pipeline.fu, "remux_final", lambda *a, **k: None)   # writes nothing
    with pytest.raises(RuntimeError, match="最終輸出檔冇產生"):
        pipeline.run(man, _cfg(), on_log=None, job_dir=str(job))
    assert man["state"] == "failed"
