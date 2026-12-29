import os

from rve_lite import pipeline


def _touch(path):
    open(path, "wb").write(b"x")


def test_list_videos_filters_and_sorts(tmp_path):
    for name in ("ep10.mkv", "ep2.mkv", "ep1.mp4", "notes.txt", "cover.jpg", "ep3.MKV"):
        _touch(str(tmp_path / name))
    got = [os.path.basename(p) for p in pipeline.list_videos(str(tmp_path))]
    assert got == ["ep1.mp4", "ep2.mkv", "ep3.MKV", "ep10.mkv"]   # natural order, videos only


def test_list_videos_missing_dir(tmp_path):
    assert pipeline.list_videos(str(tmp_path / "nope")) == []


def test_already_rendered(tmp_path):
    src = tmp_path / "ep1.mkv"
    _touch(str(src))
    assert pipeline.already_rendered(str(src)) is False
    _touch(str(tmp_path / "ep1_rveLite_1440p48fps.mkv"))
    assert pipeline.already_rendered(str(src)) is True
