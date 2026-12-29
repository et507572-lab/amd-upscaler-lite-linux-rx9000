from rve_lite import backend_runner as br


def test_fixed_flags():
    a = br.build_args("in.mp4", "out.mkv")
    assert a[a.index("--scene_detect_method") + 1] == "none"
    assert a[a.index("--precision") + 1] == "auto"
    assert a[a.index("-b") + 1] == "pytorch"
    assert a[a.index("--cwd") + 1] == br.CWD
    assert "--overwrite" in a


def test_interpolation():
    a = br.build_args("in.mp4", "out.mkv", interpolate="M.pkl", factor=3, ensemble=True)
    assert a[a.index("--interpolate_model") + 1] == "M.pkl"
    assert a[a.index("--interpolate_factor") + 1] == "3"
    assert "--ensemble" in a


def test_resolution_one_skips_upscale():
    a = br.build_args("in.mp4", "out.mkv", upscale="U.pth", resolution_multiplier=1.0)
    assert "--upscale_model" not in a


def test_small_multiplier_uses_2x_model():
    a = br.build_args("in.mp4", "out.mkv", upscale="U.pth", resolution_multiplier=1.1)
    assert a[a.index("--override_upscale_scale") + 1] == "2"


def test_restorations_appended():
    a = br.build_args("in.mp4", "out.mkv", restorations=["A.pth", "B.pth"])
    idx = [i for i, x in enumerate(a) if x == "--extra_restoration_models"]
    assert len(idx) == 2


def test_tiling_and_encoder():
    a = br.build_args("in.mp4", "out.mkv", tiling=512, encoder="-c:v libx265 -crf 18")
    assert a[a.index("--tilesize") + 1] == "512"
    assert a[a.index("--custom_encoder") + 1] == "-c:v libx265 -crf 18"
