import json
import os

import pytest

from rve_lite import pipeline, backend_runner


class FakeFU:
    def __init__(self):
        self.concat_calls = []
        self.remux_calls = []

    def probe(self, path):
        return {"width": 1920, "height": 1080, "fps": 30.0, "duration": 10.0,
                "vcodec": "av1", "pix_fmt": "yuv420p", "acodec": "aac", "has_audio": True}

    def split(self, src, seg, workdir):
        os.makedirs(workdir, exist_ok=True)
        parts = []
        for i in range(3):
            p = os.path.join(workdir, f"part_{i:03d}.mkv")
            open(p, "wb").write(b"x")
            parts.append(p)
        return parts

    def concat(self, parts, out, workdir=None):
        self.concat_calls.append(list(parts))
        open(out, "wb").write(b"merged")

    def remux_final(self, video_only, source, out, **kw):
        self.remux_calls.append(kw)
        open(out, "wb").write(b"final")


class FakeRunner:
    def __init__(self):
        self.calls = []

    def build_args(self, *a, **kw):
        return backend_runner.build_args(*a, **kw)

    def run(self, args, on_line=None, on_progress=None, stop_flag=None, **kw):
        out = args[args.index("-o") + 1]
        self.calls.append(out)
        open(out, "wb").write(b"part")
        return 0


@pytest.fixture
def env(tmp_path, monkeypatch):
    fu = FakeFU()
    runner = FakeRunner()
    monkeypatch.setattr(pipeline, "fu", fu)
    monkeypatch.setattr(pipeline, "br", runner)
    monkeypatch.setattr(pipeline, "_model_path", lambda *a, **k: "fake_model.pth")
    src = tmp_path / "in.mp4"
    src.write_bytes(b"src")
    return fu, runner, str(src)


def settings(**kw):
    base = {
        "engine": "rve",
        "interpolate_model": "RIFE 4.15-lite (Custom, Portable)",
        "interpolate_factor": 2.0,
        "denoise_model": "dehalo.pth", "decompress_model": "archivist.pth",
        "upscale_model": "Ani4Kv2.pth", "resolution_multiplier": 2.0,
        "tiling": True, "tilesize": 512, "ensemble": False, "pytorch_gpu_id": 0,
        "encoder": {"video": "libx265", "speed": "medium", "quality": 18.0,
                    "container": "mkv", "pix_fmt": "yuv420p10le",
                    "audio": "copy_audio", "audio_bitrate": "192k",
                    "subtitle": "copy_subtitle"},
        "keep_intermediate": True,
    }
    base.update(kw)
    return base


def test_full_run_two_passes(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings())
    out = pipeline.run(man, settings(), on_log=lambda *_: None)
    assert os.path.isfile(out)
    assert len(runner.calls) == 6
    assert len(fu.concat_calls) == 1
    kw = fu.remux_calls[0]
    assert kw["vf"] is None and kw["fps"] is None
    assert json.load(open(os.path.join(man["job_dir"], "job.json")))["state"] == "done"


def test_resume_skips_done(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings())
    pipeline.run(man, settings(), on_log=lambda *_: None)
    man["segments"][0].update(a="done", b="done")
    man["segments"][1].update(a="done", b="pending")
    man["segments"][2].update(a="pending", b="pending")
    pipeline._save(man["job_dir"], man)
    runner.calls.clear()
    pipeline.run(pipeline.load(man["job_dir"]), settings(), on_log=lambda *_: None)
    assert len(runner.calls) == 3


def test_resolution_one_skips_pass_b(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings(resolution_multiplier=1.0))
    pipeline.run(man, settings(resolution_multiplier=1.0), on_log=lambda *_: None)
    assert len(runner.calls) == 3
    assert fu.remux_calls[0]["vf"] is None


def test_resolution_1_5_adds_scale(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings(resolution_multiplier=1.5))
    pipeline.run(man, settings(resolution_multiplier=1.5), on_log=lambda *_: None)
    assert fu.remux_calls[0]["vf"].startswith("scale=2880:1620")


def test_fractional_factor_is_normalised_to_integer(env):
    """RIFE only interpolates by whole factors.

    A legacy 1.5 used to be rounded by the native engine, ceilinged by the
    pipeline and truncated by the backend, so the frame count and the output
    fps disagreed. It is now normalised once (1.5 -> 2) and no fps resampling
    happens: the encoded stream already carries fps*n.
    """
    fu, runner, src = env
    man = pipeline.prepare(src, settings(interpolate_factor=1.5))
    pipeline.run(man, settings(interpolate_factor=1.5), on_log=lambda *_: None)
    assert fu.remux_calls[0]["fps"] is None
    assert "60fps" in os.path.basename(man["output"])      # 30 * 2, not 30 * 1.5


# ---- new behaviour (2026-12-08) ----

def test_segment_seconds_from_settings(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings(segment_seconds=1200))
    assert man["segment_seconds"] == 1200.0


def test_encoder_uses_settings_default_x265(env):
    fu, runner, src = env
    s = pipeline._enc_str(settings(), 18)
    assert "-c:v libx265" in s and "-preset medium" in s
    s2 = pipeline._enc_str(settings(encoder={"video": "hevc_amf", "pix_fmt": "p010le",
                                             "speed": "medium", "quality": 22}), 22)
    assert "-c:v hevc_amf" in s2 and "-preset" not in s2


def test_pass_mode_two_with_four_models(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings(single_pass=True))
    assert man["pass_mode"] == "two"          # 4 models cannot run single-pass


def test_pass_mode_single_with_two_models(env):
    fu, runner, src = env
    cfg = settings(single_pass=True, denoise_model="", decompress_model="")
    man = pipeline.prepare(src, cfg)
    assert man["pass_mode"] == "single"


def test_single_pass_runs_one_backend_per_segment(env):
    fu, runner, src = env
    cfg = settings(single_pass=True, denoise_model="", decompress_model="")
    man = pipeline.prepare(src, cfg)
    pipeline.run(man, cfg, on_log=lambda *_: None)
    assert len(runner.calls) == 3            # one call per segment, not two
    assert all("passA_" not in c for c in runner.calls)


def test_pass_a_removed_but_newest_kept(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings())
    pipeline.run(man, settings(), on_log=lambda *_: None)
    job = man["job_dir"]
    leftovers = [f for f in os.listdir(job) if f.startswith("passA_")]
    assert len(leftovers) <= 1               # at most the newest intermediate survives
    assert len([f for f in os.listdir(job) if f.startswith("passB_")]) == 3


# ---- native engine (2026-12-11) ----

def test_native_engine_renders_each_segment_once(env, monkeypatch):
    fu, runner, src = env
    calls = []

    class FakeEngine:
        def __init__(self, log=print, **kw):
            self.log = log

        def render(self, src_, out, **kw):
            calls.append((src_, out, kw.get("factor"), kw.get("encoder_args")))
            open(out, "wb").write(b"native")
            return 0, 1.0

    monkeypatch.setattr(pipeline.eng, "Engine", FakeEngine)
    cfg = settings(engine="native")
    man = pipeline.prepare(src, cfg)
    out = pipeline.run(man, cfg, on_log=lambda *_: None)
    assert os.path.isfile(out)
    assert len(calls) == 3                     # one render per segment, no passA/passB pair
    assert all(os.path.basename(c[1]).startswith("passB_") for c in calls)
    assert all(c[2] == 2 for c in calls)
    assert json.load(open(os.path.join(man["job_dir"], "job.json")))["state"] == "done"


def test_native_engine_recorded_in_manifest(env):
    fu, runner, src = env
    man = pipeline.prepare(src, settings(engine="native"))
    assert man["engine"] == "native"
    man2 = pipeline.prepare(src, settings(engine="rve"))
    assert man2["engine"] == "rve"

