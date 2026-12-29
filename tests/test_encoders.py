"""Encoder argument construction (x265 vs AMF flavours)."""
from rve_lite import pipeline


def _cfg(video, pix="yuv420p10le"):
    return {"encoder": {"video": video, "pix_fmt": pix, "speed": "faster"}}


def test_libx265_uses_crf_and_preset():
    a = pipeline._enc_str(_cfg("libx265"), 18)
    assert a.startswith("-c:v libx265 -crf 18 -preset faster")


def test_av1_amf_gets_ultralowlatency_and_its_own_name():
    a = pipeline._enc_str(_cfg("av1_amf"), 34)
    assert "-c:v av1_amf" in a
    assert "-usage ultralowlatency" in a          # measured: faster AND smaller
    assert "-qp_i 34" in a


def test_hevc_amf_has_no_av1_flags():
    a = pipeline._enc_str(_cfg("hevc_amf"), 18)
    assert "-c:v hevc_amf" in a and "ultralowlatency" not in a


def test_amf_falls_back_to_p010_for_16bit_unsupported_pixfmt():
    a = pipeline._enc_str(_cfg("av1_amf", "yuv420p"), 18)
    assert "-pix_fmt p010le" in a
