"""Engine helper tests (no GPU needed)."""
from rve_lite.engine import _frames_per_pair


def test_frames_per_pair():
    assert _frames_per_pair(1) == 1        # no interpolation
    assert _frames_per_pair(1.0) == 1
    assert _frames_per_pair(2) == 2        # one mid frame per pair
    assert _frames_per_pair(2.0) == 2
    assert _frames_per_pair(3) == 3
    assert _frames_per_pair(0.5) == 1      # never below 1
    assert _frames_per_pair(4.0) == 4
