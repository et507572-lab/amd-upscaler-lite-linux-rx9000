import os

from rve_lite import caches


def test_cache_dir_default(monkeypatch):
    monkeypatch.delenv("MIOPEN_USER_DB_PATH", raising=False)
    assert caches.cache_dir().endswith(".miopen")


def test_cache_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path))
    assert caches.cache_dir() == str(tmp_path)


def test_cache_info_and_clear(monkeypatch, tmp_path):
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path))
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "gfx1201_32.ukdb").write_bytes(b"x" * 100)
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "gfx120140.HIP.udb.txt").write_bytes(b"y" * 50)

    info = caches.cache_info()
    assert info["files"] == 2 and info["bytes"] == 150

    freed = caches.clear_cache(lambda *_: None)
    assert freed == 150
    assert os.listdir(tmp_path) == []          # cache dir itself is kept
    assert caches.cache_info()["files"] == 0


def test_clear_missing_dir_is_noop(monkeypatch, tmp_path):
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path / "nope"))
    assert caches.clear_cache(lambda *_: None) == 0


def test_safe_mode_env():
    assert caches.safe_mode_env(True) == {"MIOPEN_DISABLE_CACHE": "1"}
    assert caches.safe_mode_env(False) == {}
