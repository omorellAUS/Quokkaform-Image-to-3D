import numpy as np
import pytest
import trimesh
from PIL import Image

from app.backend import llm_assist, processor, views
from tests.fakes import trellis_fake
from tests.fakes.scenes import textured


def img(seed=0):
    return Image.fromarray(textured(seed)).convert("RGB")


def generate(images, mode="multidiffusion", **kw):
    return processor.run_generation(
        images, remove_bg=False, formats=("stl",), texture_mode="none",
        target_size_mm=100, multi_image_mode=mode, **kw
    )


@pytest.mark.parametrize("mode", ["stochastic", "multidiffusion"])
def test_six_copies_use_single_image(monkeypatch, mode):
    pipe = trellis_fake.install(monkeypatch)
    res = generate([img().copy() for _ in range(6)], mode=mode, quality_preset="high")
    assert ("get_cond", 1) in pipe.calls
    assert not [c for c in pipe.calls if c[0] == "inject"]
    assert "Single-image generation uses image 1" in res.info
    assert "generated as a single image" in res.info
    assert res.extra["duplicate_views"] == {"selected": 6, "used": [1], "mode": "single"}
    assert len(res.processed) == 6


def test_distinct_and_partially_duplicate_views(monkeypatch):
    pipe = trellis_fake.install(monkeypatch)
    a, b, c = img(0), img(1), img(2)
    res = generate([a, b, c])
    assert ("get_cond", 3) in pipe.calls
    assert "duplicate_views" not in res.extra

    pipe.calls.clear()
    res = generate([a, a.copy(), b, b.copy()])
    assert ("get_cond", 2) in pipe.calls
    assert res.extra["duplicate_views"]["used"] == [1, 3]


def test_minor_noise_and_different_images():
    a = img()
    arr = np.asarray(a).astype(np.int16)
    noisy = Image.fromarray(np.clip(arr + 1, 0, 255).astype(np.uint8))
    assert views.near_duplicate(a, noisy)
    assert views.near_duplicate(a, a.resize((640, 480), Image.Resampling.NEAREST))
    assert not views.near_duplicate(a, img(1))
    assert not views.near_duplicate(a, a.crop((0, 0, 160, 240)))

    # Two different small objects on a large black background must stay distinct.
    x = np.zeros((128, 128, 3), np.uint8)
    y = x.copy()
    x[30:42, 30:42] = 220
    y[80:92, 80:92] = 220
    assert not views.near_duplicate(Image.fromarray(x), Image.fromarray(y))


def test_transparent_cutouts_compare_visible_pixels():
    x = np.zeros((128, 128, 4), np.uint8)
    y = x.copy()
    x[..., :3] = [255, 0, 0]
    y[..., :3] = [0, 255, 0]
    x[32:96, 32:96] = [100, 120, 140, 255]
    y[32:96, 32:96] = [100, 120, 140, 255]
    assert views.near_duplicate(Image.fromarray(x), Image.fromarray(y))
    y[32:96, 32:96, 3] = 0
    assert not views.near_duplicate(Image.fromarray(x), Image.fromarray(y))


def test_flat_warning_is_rotation_independent(monkeypatch):
    flat = trimesh.creation.box(extents=(72.2, 0.9, 100.0))
    assert "almost flat" in views.flat_multi_image_warning(flat)
    flat.apply_transform(trimesh.transformations.rotation_matrix(0.7, [1, 1, 0]))
    assert "almost flat" in views.flat_multi_image_warning(flat)
    solid = trimesh.creation.box(extents=(67.6, 99.6, 56.1))
    assert views.flat_multi_image_warning(solid) == ""

    trellis_fake.install(monkeypatch)
    monkeypatch.setattr(processor, "generate_mesh", lambda *a, **kw: flat.copy())
    res = generate([img(0), img(1)])
    assert "almost flat" in res.info
    assert res.extra["flat_multi_image_warning"]
    single = generate(img(0))
    assert "flat_multi_image_warning" not in single.extra


def test_preview_and_ai_helper_report_duplicates(monkeypatch):
    a = img()
    _, preview = processor.preview_cutout([a, a.copy()], remove_bg=False)
    assert "Duplicate views" in preview
    cfg = llm_assist.default_config()
    cfg["provider"] = "offline"
    rec = llm_assist.analyze_images([a, a.copy(), a.copy()], config=cfg)
    assert any("Duplicate views" in t for t in rec.tips)
    distinct = llm_assist.analyze_images([a, img(1)], config=cfg)
    assert not any("Duplicate views" in t for t in distinct.tips)
