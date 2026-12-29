"""v0.5.18 code-review fixes: progress plan, integer factor, true ETA,
upscale-scale plumbing, opt-in env toggles. CPU only — no GPU, no inference."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rve_lite import pipeline  # noqa: E402
from rve_lite import settings as settings_mod  # noqa: E402
from rve_lite.ui_main import _info_rows, _seg_plan, MainWindow  # noqa: E402


# ---------- norm_factor ----------

def test_norm_factor_rounds_to_whole_number():
    assert pipeline.norm_factor({"interpolate_factor": 1.5}) == 2.0
    assert pipeline.norm_factor({"interpolate_factor": 2.5}) == 2.0
    assert pipeline.norm_factor({"interpolate_factor": 3.4}) == 3.0
    assert pipeline.norm_factor({"interpolate_factor": 0.5}) == 1.0
    assert pipeline.norm_factor({}) == 2.0


def test_info_rows_show_the_normalised_factor():
    info = {"width": 1920, "height": 1080, "fps": 30.0, "duration": 10.0,
            "pix_fmt": "yuv420p", "vcodec": "hevc", "path": "x.mkv"}
    cfg = {"interpolate_model": "r.pth", "interpolate_factor": 1.5,
           "upscale_model": "u.pth", "resolution_multiplier": 2.0}
    rows = dict(_info_rows(info, cfg))
    assert rows["FPS"] == "30.0 -> 60.0"
    assert rows["Frame Count"] == "300 -> 600"


# ---------- progress plan ----------

def test_seg_plan_uses_duration_when_unsegmented():
    man = {"segment_seconds": 0,
           "info": {"duration": 100.0, "fps": 24.0},
           "segments": [{}, {}, {}]}
    frames, count = _seg_plan(man, {"interpolate_model": "r.pth",
                                    "interpolate_factor": 2.0})
    assert frames == 4800                  # 100 s * 24 fps * 2, not a 600 s guess
    assert count == 3


def test_seg_plan_interpolate_off_counts_source_frames():
    man = {"segment_seconds": 0,
           "info": {"duration": 100.0, "fps": 24.0},
           "segments": [{}]}
    frames, _ = _seg_plan(man, {"interpolate_model": ""})
    assert frames == 2400                  # 100 s * 24 fps, factor 1


def test_seg_plan_without_duration_falls_back_to_600s():
    man = {"segment_seconds": 0, "info": {"fps": 24.0}, "segments": [{}]}
    frames, _ = _seg_plan(man, {"interpolate_model": ""})
    assert frames == 14400                 # 600 * 24


def test_seg_plan_honours_segmented_length():
    man = {"segment_seconds": 600,
           "info": {"fps": 24.0, "duration": 90.0},
           "segments": [{}, {}]}
    frames, count = _seg_plan(man, {"interpolate_model": "r.pth",
                                    "interpolate_factor": 2.0})
    assert frames == 28800 and count == 2


# ---------- pipeline: upscale scale from the registry ----------

class _FakeEngine:
    calls = []

    def __init__(self, log=print, **kw):
        pass

    def render(self, src_, out, **kw):
        _FakeEngine.calls.append(kw)
        open(out, "wb").write(b"native")
        return 0, 1.0


def _native_cfg(**over):
    cfg = {"engine": "native", "interpolate_model": "r.pth",
           "interpolate_factor": 2.0, "upscale_model": "u.pth",
           "resolution_multiplier": 2.0, "denoise_model": "", "decompress_model": "",
           "encoder": {"video": "libx265", "quality": 18.0, "pix_fmt": "yuv420p10le"}}
    cfg.update(over)
    return cfg


@pytest.fixture
def native_env(tmp_path, monkeypatch):
    remux = []

    class FakeFU:
        def probe(self, path):
            return {"width": 1920, "height": 1080, "fps": 30.0, "duration": 10.0,
                    "vcodec": "hevc", "pix_fmt": "yuv420p10le", "acodec": "aac"}

        def split(self, src, seg, workdir):
            os.makedirs(workdir, exist_ok=True)
            parts = []
            for i in range(2):
                p = os.path.join(workdir, f"part_{i:03d}.mkv")
                open(p, "wb").write(b"x")
                parts.append(p)
            return parts

        def concat(self, parts, out, workdir=None):
            open(out, "wb").write(b"merged")

        def remux_final(self, video_only, source, out, **kw):
            remux.append(kw)
            open(out, "wb").write(b"final")

    monkeypatch.setattr(pipeline, "fu", FakeFU())
    monkeypatch.setattr(pipeline, "_model_path", lambda *a, **k: "fake_model.pth")
    _FakeEngine.calls = []
    monkeypatch.setattr(pipeline.eng, "Engine", _FakeEngine)
    src = tmp_path / "in.mp4"
    src.write_bytes(b"src")
    return str(src), remux


def test_engine_renders_at_the_models_native_scale(native_env, monkeypatch):
    src, remux = native_env
    monkeypatch.setattr(pipeline.mr, "get_entry",
                        lambda kind, name: {"scale": 4} if kind == "upscale" else None)
    man = pipeline.prepare(src, _native_cfg())
    pipeline.run(man, _native_cfg(), on_log=lambda *_: None)
    assert _FakeEngine.calls[0]["out_scale"] == 4.0
    # 4x model rendered; the remux scales back to the 2x the user asked for
    assert remux[0]["vf"] == "scale=3840:2160:flags=lanczos"


def test_two_x_model_needs_no_rescale(native_env, monkeypatch):
    src, remux = native_env
    monkeypatch.setattr(pipeline.mr, "get_entry",
                        lambda kind, name: {"scale": 2} if kind == "upscale" else None)
    man = pipeline.prepare(src, _native_cfg())
    pipeline.run(man, _native_cfg(), on_log=lambda *_: None)
    assert _FakeEngine.calls[0]["out_scale"] == 2.0
    assert remux[0]["vf"] is None


# ---------- UI: integer factor spin, opt-in toggles, true ETA ----------

@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app, monkeypatch):
    monkeypatch.setattr(settings_mod.Settings, "save", lambda self: None)
    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, **k: QMessageBox.No))
    w = MainWindow()
    yield w
    w.close()


def test_factor_spin_is_integer_only(win):
    assert win.factor_spin.singleStep() == 1.0
    assert win.factor_spin.decimals() == 0


def test_opt_in_toggles_reach_settings(win):
    win.chk_alloc.setChecked(True)
    win.chk_wino.setChecked(True)
    d = win.settings.data
    assert d["alloc_expandable"] is True
    assert d["winograd_find"] is True


def test_eta_is_computed_from_the_plan(win):
    win._job_plan = (400, 1)
    win._on_progress(10, 100, 5.0, 0, 1, "native")
    assert win.lbl_eta.text() == "ETA(本段): 15s"     # 5 s elapsed, 300 frames left


def test_backend_eta_string_passes_through(win):
    win._job_plan = (400, 1)
    win._on_progress(10, 100, "0:01:20", 0, 1, "rve")
    assert win.lbl_eta.text() == "ETA(本段): 0:01:20"


# ---------- main.py env toggles ----------

def test_env_toggles_defaults(tmp_path, monkeypatch):
    """winograd_find defaults on since v0.8.0; alloc stays opt-in."""
    import main as app_main
    monkeypatch.setattr(app_main, "APP_DIR", str(tmp_path))
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)
    (tmp_path / "settings.json").write_text("{}", encoding="utf-8")
    try:
        app_main._apply_env()
        assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
        assert os.environ["MIOPEN_FIND_MODE"] == "NORMAL"
    finally:
        os.environ.pop("MIOPEN_FIND_MODE", None)


def test_winograd_find_can_be_disabled(tmp_path, monkeypatch):
    import main as app_main
    monkeypatch.setattr(app_main, "APP_DIR", str(tmp_path))
    monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)
    (tmp_path / "settings.json").write_text('{"winograd_find": false}', encoding="utf-8")
    app_main._apply_env()
    assert "MIOPEN_FIND_MODE" not in os.environ


def test_env_toggles_on_when_enabled(tmp_path, monkeypatch):
    import main as app_main
    monkeypatch.setattr(app_main, "APP_DIR", str(tmp_path))
    (tmp_path / "settings.json").write_text(
        '{"alloc_expandable": true, "winograd_find": true}', encoding="utf-8")
    try:
        app_main._apply_env()
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert os.environ["MIOPEN_FIND_MODE"] == "NORMAL"
    finally:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        os.environ.pop("MIOPEN_FIND_MODE", None)