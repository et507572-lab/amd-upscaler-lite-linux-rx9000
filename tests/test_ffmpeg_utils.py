import subprocess
import pytest
from rve_lite import ffmpeg_utils as fu


@pytest.fixture(scope="module")
def fixture_mp4(tmp_path_factory):
    d = tmp_path_factory.mktemp("fx")
    p = str(d / "fixture.mp4")
    subprocess.run([fu.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=12",
                    "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p", p], check=True)
    return p


def test_probe(fixture_mp4):
    info = fu.probe(fixture_mp4)
    assert info["width"] == 640 and info["height"] == 360
    assert abs(info["fps"] - 30.0) < 0.1
    assert 11.5 <= info["duration"] <= 12.5


def test_keyframes(fixture_mp4):
    kfs = fu.keyframes(fixture_mp4)
    assert len(kfs) >= 5 and kfs == sorted(kfs)


def test_split_is_video_only(tmp_path, fixture_mp4):
    parts = fu.split(fixture_mp4, 4, str(tmp_path))
    assert len(parts) >= 3
    info = fu.probe(parts[0])
    assert info["has_audio"] is False and info["width"] == 640


def test_split_concat_duration(tmp_path, fixture_mp4):
    info = fu.probe(fixture_mp4)
    parts = fu.split(fixture_mp4, 4, str(tmp_path))
    merged = str(tmp_path / "merged.mkv")
    fu.concat(parts, merged, workdir=str(tmp_path))
    mi = fu.probe(merged)
    assert abs(mi["duration"] - info["duration"]) < 0.3


def test_cut_still_works(tmp_path, fixture_mp4):
    out = str(tmp_path / "c.mkv")
    fu.cut(fixture_mp4, 0.0, 2.0, out)
    assert fu.probe(out)["width"] == 640
