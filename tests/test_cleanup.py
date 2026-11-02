"""AI Cleanup: colour, shadow lift, edge feathering; pipeline hook and settings."""
import numpy as np
import pytest
from PIL import Image

from app.backend import cleanup, jobs, processor, settings_store as ss


def _object(cast=(1.0, 1.0, 1.0), shadow=False, H=200, W=200):
    rgb = np.full((H, W, 3), 230, np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    yy, xx = np.mgrid[:H, :W]
    disc = (yy - 100) ** 2 + (xx - 100) ** 2 < 70 ** 2
    base = np.array([150, 150, 150], np.float32) * np.array(cast, np.float32)
    rgb[disc] = np.clip(base, 0, 255).astype(np.uint8)
    if shadow:
        sh = disc & (xx > 100)
        rgb[sh] = (rgb[sh] * 0.45).astype(np.uint8)
    alpha[disc] = 255
    return rgb, alpha, disc


def test_options():
    assert cleanup.options(False) is None
    o = cleanup.options(True, feather_px=50)
    assert o == dict(color=True, shadows=True, feather=True, feather_px=10)
    assert cleanup.apply(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), np.uint8), None)[2] == ""


def test_white_balance_removes_cast():
    rgb, alpha, disc = _object(cast=(1.25, 1.0, 0.75))
    out, note = cleanup.auto_color(rgb, alpha)
    before = rgb[disc].mean(0)
    after = out[disc].mean(0)
    assert np.ptp(after) < 0.5 * np.ptp(before) and "white balance" in note


def test_contrast_stretch():
    rgb, alpha, disc = _object()
    rgb[disc] = 120
    rgb[disc & (np.arange(200)[None, :] > 100)] = 140
    out, _ = cleanup.auto_color(rgb, alpha)
    assert np.ptp(out[disc][:, 0]) > np.ptp(rgb[disc][:, 0])


def test_shadow_lift_brightens_dark_side_only():
    rgb, alpha, disc = _object(shadow=True)
    out, note = cleanup.reduce_shadows(rgb, alpha)
    xx = np.arange(200)[None, :].repeat(200, 0)
    dark, lit = disc & (xx > 120), disc & (xx < 80)
    assert out[dark].mean() > rgb[dark].mean() + 15
    assert abs(out[lit].astype(int).mean() - rgb[lit].mean()) < 3
    assert (out[~disc] == rgb[~disc]).all()                  # background untouched
    assert "shadows lifted" in note


def test_feather_edges():
    _, alpha, disc = _object()
    alpha[5, 5] = 255                                          # a speck
    out, note = cleanup.refine_edges(alpha, 3)
    assert out[5, 5] == 0                                      # removed
    assert out[100, 100] == 255 and out[0, 0] == 0
    edge = (out > 0) & (out < 255)
    assert edge.sum() > 100 and "feathered 3 px" in note
    hard, _ = cleanup.refine_edges(alpha, 0)
    assert set(np.unique(hard)) <= {0, 255}


def test_pipeline_hook_and_before_after(monkeypatch):
    from app.backend import background

    rgb, alpha, _ = _object(cast=(1.2, 1.0, 0.8), shadow=True)
    monkeypatch.setattr(background, "remove_background", lambda im, model=None: (np.array(im.convert("RGB")), alpha))
    opts = cleanup.options(True)
    keep = {}
    after, note = processor.preprocess_with_note(Image.fromarray(rgb), clean_mask=False, keep=keep, cleanup=opts)
    assert "AI cleanup" in note and "before" in keep and keep["alpha"] is not None
    assert after.size == keep["before"].size == (518, 518)
    assert np.abs(np.asarray(after, int) - np.asarray(keep["before"], int)).mean() > 2
    # the turntable is measured on the untouched photo
    assert (keep["photo_rgb"] == rgb).all()
    pairs, info = processor.preview_cleanup([Image.fromarray(rgb)] * 2, opts, clean_mask=False)
    assert [c for _, c in pairs] == ["Photo 1 before", "Photo 1 after", "Photo 2 before", "Photo 2 after"]
    _, plain = processor.preprocess_with_note(Image.fromarray(rgb), clean_mask=False)
    assert "AI cleanup" not in plain


def test_settings_and_batch_kwargs():
    assert ss.DEFAULTS["cleanup"] is False and ss.DEFAULTS["feather_px"] == 2
    assert jobs.generation_kwargs(ss.DEFAULTS)["cleanup"] is None
    kw = jobs.generation_kwargs({**ss.DEFAULTS, "cleanup": True, "cleanup_shadows": False})
    assert kw["cleanup"] == dict(color=True, shadows=False, feather=True, feather_px=2)
