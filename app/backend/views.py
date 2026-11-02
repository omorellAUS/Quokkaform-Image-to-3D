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
