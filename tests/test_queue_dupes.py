"""Duplicate detection for the render queue."""
import os

import pytest

from rve_lite import pipeline


def test_queued_inputs_handles_manifests_and_lazy_paths(tmp_path):
    a = str(tmp_path / "a.mkv")
    b = str(tmp_path / "b.mkv")
    queue = [({"input": a, "job_dir": "x"}, {}), (b, {})]
    got = pipeline.queued_inputs(queue)
    assert pipeline.norm_path(a) in got
    assert pipeline.norm_path(b) in got
    assert len(got) == 2


def test_queued_inputs_empty_and_garbage():
    assert pipeline.queued_inputs([]) == set()
    assert pipeline.queued_inputs(None) == set()
    assert pipeline.queued_inputs([42, "x"]) == set()


@pytest.mark.skipif(os.path.normcase("A") != "a",
                    reason="case-sensitive filesystem: E1.MKV and e1.mkv are two files")
def test_norm_path_is_case_insensitive(tmp_path):
    p1 = str(tmp_path / "E1.MKV")
    p2 = str(tmp_path / "e1.mkv")
    assert pipeline.norm_path(p1) == pipeline.norm_path(p2)
