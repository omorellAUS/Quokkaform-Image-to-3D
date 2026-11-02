"""Known scale: measure mode, turntable detection on synthetic photos, cross-check, exports in mm."""
import numpy as np
import pytest
import trimesh
from PIL import Image

from app.backend import exporter, scale
from tests.fakes.scenes import object_on_turntable, turntable_scene


def test_detect_turntable_basic():
    rgb, mask = turntable_scene()
    d = scale.detect_turntable(rgb, mask)
    assert d is not None
    assert d["major"] == pytest.approx(600, rel=0.02) and d["minor"] == pytest.approx(160, rel=0.04)
    assert d["cx"] == pytest.approx(400, abs=3) and d["cy"] == pytest.approx(420, abs=3)


@pytest.mark.parametrize("kw", [dict(noise=8, seed=1), dict(thick=12),
                                dict(W=1600, H=1200, cx=800, cy=840, a=600, b=160, obj=(660, 300, 940, 860))])
def test_detect_turntable_robust(kw):
    rgb, mask = turntable_scene(**kw)
    d = scale.detect_turntable(rgb, mask)
    expected = 2 * (kw.get("a", 300))
    assert d is not None and d["major"] == pytest.approx(expected, rel=0.03)


def test_no_disc_and_no_mask():
    rgb, mask = turntable_scene(disc=False)
    assert scale.detect_turntable(rgb, mask) is None
    assert scale.measure_photo(rgb, mask) is None
    rgb, mask = turntable_scene()
    assert scale.detect_turntable(rgb) is not None            # works without an object mask too
    assert scale.measure_photo(rgb, np.zeros_like(mask)) is None


def test_mask_size_must_match():
    rgb, mask = turntable_scene()
    with pytest.raises(ValueError):
        scale.detect_turntable(rgb, mask[:-1])


@pytest.mark.parametrize("elev", [12.0, 20.0, 30.0])
def test_estimate_matches_known_geometry(elev):
    rgb, mask = object_on_turntable(diameter_mm=300, height_mm=150, width_mm=80, elevation_deg=elev)
    m = scale.measure_photo(rgb, mask)
    assert m is not None
    e = m.estimate(300)
    assert e["elevation_deg"] == pytest.approx(elev, abs=2.5)
    assert e["width_mm"] == pytest.approx(80, rel=0.04)
    assert e["height_mm"] == pytest.approx(150, rel=0.04)
    assert e["height_mm"] > e["height_uncorrected_mm"]       # corrected for the camera angle


def test_high_camera_gives_no_height():
    m = scale.PhotoMeasure(major_px=600, minor_px=500, width_px=100, height_px=200)
    assert m.elevation_deg > scale.MAX_HEIGHT_CORRECTION_DEG
    assert m.estimate(300)["height_mm"] is None
    with pytest.raises(scale.ScaleError, match="too steeply"):
        scale.resolve("turntable", 0, "z", 300, 0, [m])


def test_median_over_frames_ignores_missing():
    ms = [scale.PhotoMeasure(600, 160, 100, h) for h in (280, 290, 400)] + [None]
    est = scale.turntable_estimate(ms, 300)
    assert est["photos"] == 3 and est["of"] == 4
    one = scale.PhotoMeasure(600, 160, 100, 290).estimate(300)["height_mm"]
    assert est["height_mm"] == pytest.approx(one)             # median, the 400 px outlier does not count


def test_resolve_measure_defaults_to_height():
    assert scale.DEFAULT_SIZE_AXIS == "z"
    p = scale.resolve("measure", 120, None)
    assert (p.target_size_mm, p.size_axis) == (120, "z") and "Height = 120 mm" in p.text
    p = scale.resolve("measure", 0, "x")
    assert p.target_size_mm == 0 and "raw" in p.text
    with pytest.raises(ValueError):
        scale.resolve("bogus", 1)


def test_resolve_turntable_estimate_sets_height():
    m = scale.PhotoMeasure(600, 160, 140, 280)
    p = scale.resolve("turntable", 100, "x", 300, 0, [m])
    est = m.estimate(300)["height_mm"]
    assert p.size_axis == "z" and p.target_size_mm == pytest.approx(est, abs=0.01)
    assert "Approximate" in p.text and "turntable estimate" in p.text
    assert p.meta["estimate"]["width_mm"] == pytest.approx(70, rel=0.01)


def test_resolve_turntable_without_disc_asks_for_measurement():
    with pytest.raises(scale.ScaleError, match="Measure the object"):
        scale.resolve("turntable", 0, "z", 300, 0, [None, None])
    with pytest.raises(scale.ScaleError, match="diameter"):
        scale.resolve("turntable", 0, "z", 0, 0, [])
    p = scale.resolve("turntable", 0, "z", 300, 150, [None])  # known height still works
    assert p.target_size_mm == 150 and "no cross-check" in p.warning


def test_known_height_with_turntable_cross_check():
    m = scale.PhotoMeasure(600, 160, 140, 280)
    est = m.estimate(300)["height_mm"]                      # ~145.6 mm
    ok = scale.resolve("turntable", 0, "z", 300, round(est * 1.03, 1), [m])
    assert ok.target_size_mm == round(est * 1.03, 1) and ok.size_axis == "z"   # known height sets the scale
    assert not ok.warning and "Cross-check" in ok.text and "known height" in ok.text
    assert "differs by -2.9%" in ok.text or "differs by -3.0%" in ok.text
    bad = scale.resolve("turntable", 0, "z", 300, round(est * 1.10, 1), [m])
    assert bad.target_size_mm == round(est * 1.10, 1)
    assert bad.warning.startswith("WARNING") and "5%" in bad.warning
    assert abs(bad.meta["cross_check_diff"]) > 0.05


def test_export_stats_real_world_mm(tmp_path):
    box = trimesh.creation.box(extents=(0.5, 1.0, 0.25))     # Y-up raw mesh: height (Y) 1.0
    stats = {}
    paths, info = exporter.export_meshes(box, ["stl", "glb"], str(tmp_path), target_size_mm=150, size_axis="z",
                                         stats=stats)
    x, y, z = stats["extents_mm"]
    assert stats["scaled"] and z == pytest.approx(150) and x == pytest.approx(75) and y == pytest.approx(37.5)
    stl = trimesh.load(paths["stl"])
    assert stl.extents[2] == pytest.approx(150, rel=1e-4)
    assert "width 75.0 x depth 37.5 x height 150.0 mm" in scale.bbox_text(stats["extents_mm"])


def test_run_generation_turntable_scales_before_trellis(monkeypatch):
    """Turntable mode end to end on the CPU: fake background removal and TRELLIS."""
    from app.backend import background, processor

    rgb, mask = object_on_turntable(diameter_mm=300, height_mm=150, width_mm=80, elevation_deg=20)
    alpha = (mask * 255).astype(np.uint8)
    monkeypatch.setattr(background, "remove_background", lambda im, model=None: (np.array(im.convert("RGB")), alpha))
    monkeypatch.setattr(background, "release_session", lambda: None)
    calls = []

    def fake_generate_mesh(image, **kw):
        calls.append(kw)
        return trimesh.creation.box(extents=(0.4, 1.0, 0.3))

    monkeypatch.setattr(processor, "generate_mesh", fake_generate_mesh)
    res = processor.run_generation(Image.fromarray(rgb), formats=("stl",), scale_mode="turntable",
                                   turntable_mm=300, clean_mask=False)
    assert res.extra["extents_mm"][2] == pytest.approx(150, rel=0.05)
    assert res.extra["scale"]["mode"] == "turntable" and res.extra["scale"]["measures"][0]["major_px"] > 0
    assert "Real-world size" in res.info and "Approximate" in res.info

    # no disc in the photo: stops before TRELLIS with a request to measure
    rgb2, _ = turntable_scene(disc=False)
    calls.clear()
    with pytest.raises(scale.ScaleError):
        processor.run_generation(Image.fromarray(rgb2), formats=("stl",), scale_mode="turntable", turntable_mm=300,
                                 clean_mask=False)
    assert not calls
