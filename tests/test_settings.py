from rve_lite.settings import Settings, DEFAULTS


def test_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    s = Settings(str(p)); s.data["interpolate_factor"] = 3.0; s.save()
    s2 = Settings(str(p))
    assert s2.data["interpolate_factor"] == 3.0
    assert s2.data["encoder"]["video"] == "libx265"


def test_bad_file_uses_defaults(tmp_path):
    p = tmp_path / "s.json"; p.write_text("{not json", encoding="utf-8")
    s = Settings(str(p))
    assert s.data["resolution_multiplier"] == DEFAULTS["resolution_multiplier"]


def test_dotted_set_get(tmp_path):
    s = Settings(str(tmp_path / "s.json"))
    s.set("encoder.quality", 16.5)
    s2 = Settings(str(tmp_path / "s.json"))
    assert s2.get("encoder.quality") == 16.5


def test_drba_div_default_is_2(tmp_path):
    s = Settings(str(tmp_path / "s.json"))
    assert s.data["rife_drba_div"] == 2
    assert DEFAULTS["rife_drba_div"] == 2
