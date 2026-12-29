"""UI: 單段模式 must hide the Decompress / Denoise rows (leaving the B1/B2 route)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rve_lite import settings as settings_mod  # noqa: E402
from rve_lite.ui_main import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app, monkeypatch):
    monkeypatch.setattr(settings_mod.Settings, "save", lambda self: None)   # never touch settings.json
    w = MainWindow()
    yield w
    w.close()


def test_single_mode_hides_restoration_rows(win):
    win.chk_single.setChecked(True)
    assert win.cmb_decompress.isHidden() and win.cmb_denoise.isHidden()
    assert not win.cmb_interpolate.isHidden() and not win.cmb_upscale.isHidden()
    assert win.settings.data["use_decompress"] is False
    assert win.settings.data["use_denoise"] is False


def test_leaving_single_mode_shows_rows_again(win):
    win.chk_single.setChecked(True)
    win.chk_single.setChecked(False)
    assert not win.cmb_decompress.isHidden() and not win.cmb_denoise.isHidden()
