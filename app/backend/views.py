"""
Multi-image quality presets and automatic view picking.

TRELLIS-image-large conditions on several photos of one object through
TrellisImageTo3DPipeline.inject_sampler_multi_image (what run_multi_image
uses), mode 'stochastic' or 'multidiffusion'. It was trained on single
images, so this is experimental: more views guide it better, but beyond
about 8 the gains are small while 'multidiffusion' gets ~N times slower.

    Draft     1 image   (the sharpest / first)
    Standard  up to 3
    High      4-8       (fewer are used as they are, with a note)

When more photos are supplied than the preset allows, pick_views() keeps
the sharpest one first and then, greedily, the photo that looks most
different from those already picked (farthest-point sampling on a small
grey thumbnail + colour histogram), skipping clearly blurry photos.
Pure numpy / OpenCV, no GPU.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

PRESETS = {
    "draft": dict(label="Draft (1 image)", min=1, max=1),
    "standard": dict(label="Standard (up to 3 images)", min=1, max=3),
    "high": dict(label="High (4-8 images)", min=4, max=8),
}
DEFAULT_PRESET = "standard"
MAX_VIEWS = 8            # most views sent to TRELLIS
MAX_INPUT_IMAGES = 40    # most photos accepted for picking
BLURRY_FRACTION = 0.35   # sharpness below this share of the median = blurry

PRESET_INFO = ("Draft: 1 photo, fastest. Standard: up to 3. High: 4-8 views. Beyond about 8 views the gains "
               "are small, so upload as many as you like: the sharpest, most different ones are picked "
               "automatically. Experimental: TRELLIS was trained on single images.")


class InputError(ValueError):
    """Unusable input set (message is shown to the user)."""


def check_preset(preset) -> str:
    p = (preset or DEFAULT_PRESET).strip().lower()
    if p not in PRESETS:
        raise ValueError(f"Unknown quality preset '{preset}'. Use one of: {', '.join(PRESETS)}")
    return p


def _gray(img, side: int) -> np.ndarray:
    if isinstance(img, Image.Image):
        im = img.convert("RGB")
        im.thumbnail((side, side))
        arr = np.asarray(im)
    else:
        import cv2

        arr = np.asarray(img)[..., :3]
        s = side / max(arr.shape[:2])
        if s < 1:
            arr = cv2.resize(arr, (max(1, int(arr.shape[1] * s)), max(1, int(arr.shape[0] * s))),
                             interpolation=cv2.INTER_AREA)
    return arr


def sharpness(img, side: int = 512) -> float:
    """Variance of the Laplacian of the grey image (higher = sharper)."""
    import cv2

    arr = _gray(img, side)
    g = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def feature(img) -> np.ndarray:
    """Appearance vector: 24x24 grey thumbnail (normalised) + 4x4x4 colour histogram."""
    import cv2

    arr = _gray(img, 256)
    g = cv2.resize(cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2GRAY), (24, 24),
                   interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    g = (g - g.mean()) / (g.std() + 1e-6)
    hist = cv2.calcHist([np.ascontiguousarray(arr)], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).ravel()
    hist = hist / (hist.sum() + 1e-9)
    return np.concatenate([g / np.sqrt(len(g)), hist * 4])


def pick_views(images: Sequence, n: int, sharp: Optional[Sequence[float]] = None) -> List[int]:
    """Indices (in input order) of n sharp, mutually different images."""
    k = len(images)
    if n >= k:
        return list(range(k))
    if n <= 0:
        return []
    sharp = np.asarray(sharp if sharp is not None else [sharpness(im) for im in images], dtype=np.float64)
    ok = sharp >= BLURRY_FRACTION * np.median(sharp)
    if ok.sum() < n:  # not enough sharp ones: take the sharpest
        ok = np.zeros(k, bool)
        ok[np.argsort(-sharp)[:n]] = True
    feats = np.stack([feature(im) for im in images])
    rel = sharp / (sharp.max() + 1e-9)
    chosen = [int(np.argmax(np.where(ok, sharp, -1)))]
    mind = np.linalg.norm(feats - feats[chosen[0]], axis=1)
    while len(chosen) < n:
        score = np.where(ok, mind * (0.6 + 0.4 * rel), -1.0)
        score[chosen] = -1.0
        i = int(np.argmax(score))
        chosen.append(i)
        mind = np.minimum(mind, np.linalg.norm(feats - feats[i], axis=1))
    return sorted(chosen)


def select_for_preset(images: Sequence, preset: str) -> Tuple[List[int], str]:
    """(indices to use, note) for the quality preset. InputError for too many photos."""
    preset = check_preset(preset)
    k = len(images)
    if k == 0:
        raise InputError("No images to use.")
    if k > MAX_INPUT_IMAGES:
        raise InputError(f"Too many photos: {k}; at most {MAX_INPUT_IMAGES} can be picked from.")
    p = PRESETS[preset]
    idx = pick_views(images, min(p["max"], k))
    label = p["label"].split(" (")[0]
    if k == 1:
        return idx, ""
    if len(idx) < k:
        note = (f"Views: {label} preset picked {len(idx)} of {k} photos ("
                + ", ".join(str(i + 1) for i in idx) + "; sharpest and most different)")
    else:
        note = f"Views: all {k} photos used ({label} preset)"
    if k < p["min"]:
        note += f"; {label} works best with {p['min']}-{p['max']} photos"
    return idx, note


def _comparison_pixels(img: Image.Image) -> np.ndarray:
    rgba = img.convert("RGBA")
    if rgba.size != (128, 128):
        rgba = rgba.resize((128, 128), Image.Resampling.LANCZOS)
    a = np.asarray(rgba, dtype=np.float32)
    out = a.copy()
    out[..., :3] *= a[..., 3:4] / 255.0
    return out


def near_duplicate(a: Image.Image, b: Image.Image) -> bool:
    """Conservative check for copies of the same view; distinct angles stay separate."""
    ra, rb = a.width / a.height, b.width / b.height
    if abs(ra - rb) > 0.01 * max(ra, rb):
        return False
    if a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes():
        return True
    x, y = _comparison_pixels(a), _comparison_pixels(b)
    diff = np.abs(x - y).max(axis=2)
    # Ignore large matching black background areas in framed cut-outs.
    foreground = (x[..., :3].max(axis=2) > 8) | (y[..., :3].max(axis=2) > 8)
    if x[..., 3].min() < 255 or y[..., 3].min() < 255:
        foreground |= (x[..., 3] > 8) | (y[..., 3] > 8)
    if foreground.any():
        mean = float(diff[foreground].mean())
        changed = float((diff[foreground] > 16).mean())
    else:
        mean = changed = 0.0
    blocks = diff.reshape(16, 8, 16, 8).mean(axis=(1, 3))
    return mean <= 3.0 and changed <= 0.01 and float(blocks.max()) <= 10.0


def distinct_views(images: Sequence[Image.Image]) -> List[int]:
    """Indices of the first copy of each nearly identical processed view."""
    kept: List[int] = []
    for i, im in enumerate(images):
        if not any(near_duplicate(images[j], im) for j in kept):
            kept.append(i)
    return kept


def duplicate_view_note(count: int, kept: Sequence[int], original: Optional[Sequence[int]] = None) -> str:
    if len(kept) == count:
        return ""
    nums = [str((original[i] if original is not None else i) + 1) for i in kept]
    if len(kept) == 1:
        return (f"Duplicate views: the {count} selected photos are identical or nearly identical. "
                f"Single-image generation uses image {nums[0]} because copies of one photo do not add depth. "
                "For multi-image generation, use photos from different angles (front, side, back).")
    return (f"Duplicate views: omitted {count - len(kept)} identical or nearly identical photo(s); "
            f"multi-image generation uses images {', '.join(nums)}.")


def flat_multi_image_warning(mesh) -> str:
    """Warn, without changing geometry, when a multi-image result is almost planar."""
    v = np.asarray(getattr(mesh, "vertices", []), dtype=np.float64)
    if v.ndim != 2 or v.shape[0] < 3 or v.shape[1] != 3 or not np.isfinite(v).all():
        return ""
    centered = v - v.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(centered, rowvar=False))
    projected = centered @ axes
    extents = np.ptp(projected, axis=0)
    axis_extents = np.ptp(v, axis=0)
    longest = float(axis_extents.max())
    if longest <= 0:
        return ""
    thickness = min(float(extents.min()), float(axis_extents.min()))
    ratio = thickness / longest
    if ratio >= 0.03:
        return ""
    return (f"WARNING: this multi-image result is almost flat (thickness is {ratio * 100:.1f}% of its length). "
            "Unless the object itself is flat, try Single image mode with one clear photo, "
            "or use photos from clearly different angles.")
