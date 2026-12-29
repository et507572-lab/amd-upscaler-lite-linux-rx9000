"""UI: adding the same file twice must ask first (guards against double-clicking).

The dialog is stubbed, so this runs headless.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rve_lite import pipeline, settings as settings_mod  # noqa: E402
from rve_lite.ui_main import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app, monkeypatch, tmp_path):
    monkeypatch.setattr(settings_mod.Settings, "save", lambda self: None)
    # every modal must be answered headlessly BEFORE the window is built:
    # MainWindow raises a "found an unfinished render, continue?" prompt on startup
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.No))
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "information",
                        staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: QMessageBox.Ok))
    src = tmp_path / "ep1.mkv"
    src.write_bytes(b"x")
    calls = {"n": 0}

    def fake_prepare(path, cfg, job_dir=None):
        # cfg is a Settings object (as the UI really passes it) - handle both shapes
        cfg_d = cfg.data if hasattr(cfg, "data") else dict(cfg)
        calls["n"] += 1
        return {"input": str(path), "job_dir": str(tmp_path / ("job%d" % calls["n"])),
                "segments": [{"a": "pending", "b": "pending", "src": str(path),
                              "pa": "passA_000.mkv", "pb": "passB_000.mkv"}],
                "output": str(tmp_path / "ep1_rveLite_1440p48fps.mkv"),
                "info": {"width": 1280, "height": 720, "fps": 24.0, "duration": 10.0,
                         "vcodec": "h264", "pix_fmt": "yuv420p", "acodec": None,
                         "has_audio": False},
                "settings": dict(cfg_d)}

    monkeypatch.setattr(pipeline, "prepare", fake_prepare)
    monkeypatch.setattr(pipeline, "already_rendered", lambda p: False)
    w = MainWindow()
    w.current_input = str(src)
    yield w, calls
    w.close()


def _answer(monkeypatch, result):
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: result))


def test_second_add_asks_and_can_be_declined(win, monkeypatch):
    w, calls = win
    _answer(monkeypatch, QMessageBox.Yes)
    w.add_to_queue()
    assert w.table.rowCount() == 1
    assert calls["n"] == 1

    _answer(monkeypatch, QMessageBox.No)          # user declines the duplicate
    w.add_to_queue()
    assert w.table.rowCount() == 1                # nothing added
    assert calls["n"] == 1                        # and prepare not even called


def test_second_add_proceeds_when_confirmed(win, monkeypatch):
    w, calls = win
    _answer(monkeypatch, QMessageBox.Yes)
    w.add_to_queue()
    w.add_to_queue()
    assert w.table.rowCount() == 2
    assert calls["n"] == 2
