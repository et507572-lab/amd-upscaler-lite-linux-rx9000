"""UI: Stop asks first and is a no-op when nothing is running.

Also checks that finishing a job clears the stale FPS/ETA/progress readout.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rve_lite import settings as settings_mod  # noqa: E402
from rve_lite.ui_main import MainWindow  # noqa: E402


class FakeWorker:
    def __init__(self, running):
        self._running = running

    def isRunning(self):
        return self._running


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app, monkeypatch):
    monkeypatch.setattr(settings_mod.Settings, "save", lambda self: None)
    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.No))
    w = MainWindow()
    yield w
    w.close()


def _answer(monkeypatch, value):
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: value))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))


def test_stop_when_idle_is_noop(win, monkeypatch):
    _answer(monkeypatch, QMessageBox.Yes)
    win.worker = None
    win.stop_flag.clear()
    win.lbl_status.setText("Status: Stopping…")
    win.stop_render()
    assert win.lbl_status.text() == "Status: Idle"      # stale "Stopping…" cleared
    assert not win.stop_flag.is_set()                   # nothing was stopped


def test_stop_asks_and_can_be_cancelled(win, monkeypatch):
    win.worker = FakeWorker(running=True)
    win.stop_flag.clear()
    _answer(monkeypatch, QMessageBox.No)                # user presses 取消
    win.stop_render()
    assert not win.stop_flag.is_set()                   # render keeps going
    assert "Stopping" not in win.lbl_status.text()


def test_stop_confirmed_sets_flag(win, monkeypatch):
    win.worker = FakeWorker(running=True)
    win.stop_flag.clear()
    _answer(monkeypatch, QMessageBox.Yes)
    win.stop_render()
    assert win.stop_flag.is_set()
    assert "Stopping" in win.lbl_status.text()


def test_job_done_clears_stale_readout(win):
    win.progress.setMaximum(1000)
    win.progress.setValue(40)
    win.lbl_fps.setText("FPS: 6")
    win.lbl_eta.setText("ETA(本段): 682s")
    win.queue_manifests = []
    win._on_job_done("/no/such/job", "done:/tmp/out.mkv")
    assert win.progress.value() == win.progress.maximum()
    assert win.lbl_fps.text() == "FPS: —"
    assert win.lbl_eta.text() == "ETA(本段): —"
