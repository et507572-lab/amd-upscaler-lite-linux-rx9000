"""UI: Advanced-tab span_nhwc / debug_timing checkboxes wiring + MIGX greying."""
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
    monkeypatch.setattr(settings_mod.Settings, "save", lambda self: None)
    w = MainWindow()
    yield w
    w.close()


def test_span_debug_controls_present_and_saved(win):
    assert hasattr(win, "chk_span") and hasattr(win, "chk_debug_timing")
    win.chk_span.setChecked(False)
    assert win.settings.data["span_nhwc"] is False
    win.chk_span.setChecked(True)
    assert win.settings.data["span_nhwc"] is True
    win.chk_debug_timing.setChecked(True)
    assert win.settings.data["debug_timing"] is True
    win.chk_debug_timing.setChecked(False)
    assert win.settings.data["debug_timing"] is False


def test_span_disabled_when_migx_off(win):
    win.chk_migx.setChecked(False)
    assert not win.chk_span.isEnabled()
    assert win.chk_span.toolTip() != ""
    win.chk_migx.setChecked(True)
    assert win.chk_span.isEnabled()


def test_reset_defaults_restores_span_true_debug_false(win):
    win.chk_span.setChecked(False)
    win.chk_debug_timing.setChecked(True)
    win.reset_defaults()
    assert win.chk_span.isChecked() is True
    assert win.chk_debug_timing.isChecked() is False
    assert win.cmb_drba_div.currentText() == "2"
