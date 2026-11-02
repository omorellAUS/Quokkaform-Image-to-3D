"""Multi-image quality presets, view picking and the multi-image TRELLIS call (fake pipeline)."""
import numpy as np
import pytest
import trimesh
from PIL import Image

from app.backend import model, processor, views
from tests.fakes import trellis_fake
from tests.fakes.scenes import textured


def _img(arr):
    return Image.fromarray(arr)


def _blur(arr, k=21):
    import cv2

    return cv2.GaussianBlur(arr, (k, k), 0)


def test_presets_and_limits():
    assert views.check_preset(None) == "standard"
    assert [views.PRESETS[k]["max"] for k in ("draft", "standard", "high")] == [1, 3, 8]
    assert model.MAX_IMAGES == views.MAX_VIEWS == 8
    assert "8 views" in views.PRESET_INFO and "small" in views.PRESET_INFO
    with pytest.raises(ValueError):
        views.check_preset("ultra")


def test_sharpness_orders_blur():
    a = textured(1)
    assert views.sharpness(a) > 5 * views.sharpness(_blur(a))


def test_pick_views_diverse_and_sharp():
    a, b, c = textured(1), textured(2), textured(3)
    imgs = [a, a.copy(), a.copy(), b, b.copy(), c, _blur(c, 31)]
    picked = views.pick_views(imgs, 3)
    groups = {0: "a", 1: "a", 2: "a", 3: "b", 4: "b", 5: "c", 6: "c"}
    assert sorted(groups[i] for i in picked) == ["a", "b", "c"]
    assert 6 not in picked                                   # the blurred copy of c is skipped
    assert views.pick_views(imgs, 10) == list(range(7))
    assert views.pick_views(imgs, 0) == []


def test_select_for_preset_notes():
    imgs = [_img(textured(i)) for i in range(10)]
    idx, note = views.select_for_preset(imgs, "standard")
    assert len(idx) == 3 and "picked 3 of 10" in note
    idx, note = views.select_for_preset(imgs, "high")
    assert len(idx) == 8
    idx, note = views.select_for_preset(imgs, "draft")
    assert len(idx) == 1
    idx, note = views.select_for_preset(imgs[:2], "high")
    assert idx == [0, 1] and "works best with 4-8" in note
    assert views.select_for_preset(imgs[:1], "high") == ([0], "")
    with pytest.raises(views.InputError):
        views.select_for_preset([imgs[0]] * 41, "high")


def test_pick_inputs_keeps_selections_aligned():
    imgs = [_img(textured(i)) for i in range(5)]
    sels = [None, {"mask": 1}, None, {"mask": 3}, None]
    out, osels, note, meta = processor.pick_inputs(imgs, sels, "standard")
    for im, sel in zip(out, osels):
        i = imgs.index(im)
        assert sel is sels[i]
    assert meta["of"] == 5 and len(meta["picked"]) == 3
    with pytest.raises(ValueError):
        processor.pick_inputs(imgs * 2, [None] * 10, None)   # no preset: at most 8


@pytest.mark.parametrize("mode", ["stochastic", "multidiffusion"])
def test_multi_image_conditioning_uses_trellis_injection(monkeypatch, mode):
    pipe = trellis_fake.install(monkeypatch)
    imgs = [_img(textured(i)) for i in range(8)]
    mesh = model.generate_trellis_mesh(imgs, texture_mode="none", preprocess_image=False, multi_image_mode=mode)
    assert isinstance(mesh, trimesh.Trimesh)
    injects = [c for c in pipe.calls if c[0] == "inject"]
    assert [c[1] for c in injects] == ["sparse_structure_sampler", "slat_sampler"]
    assert all(c[2] == 8 and c[4] == mode for c in injects)
    assert ("ss", 8, 1) in pipe.calls                       # one negative condition for all views


def test_single_image_has_no_injection(monkeypatch):
    pipe = trellis_fake.install(monkeypatch)
    model.generate_trellis_mesh(_img(textured(0)), texture_mode="none", preprocess_image=False)
    assert not [c for c in pipe.calls if c[0] == "inject"]


def test_run_generation_picks_views(monkeypatch):
    pipe = trellis_fake.install(monkeypatch)
    imgs = [_img(textured(i)).convert("RGB") for i in range(6)]
    res = processor.run_generation(imgs, remove_bg=False, formats=("stl",), texture_mode="none",
                                   quality_preset="standard", target_size_mm=100, size_axis="z")
    assert ("get_cond", 3) in pipe.calls and len(res.processed) == 3
    assert res.extra["views"]["of"] == 6 and len(res.extra["views"]["picked"]) == 3
    assert "picked 3 of 6" in res.info
    assert res.extra["extents_mm"][2] == pytest.approx(100)
