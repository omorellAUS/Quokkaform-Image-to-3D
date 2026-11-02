"""
AI Cleanup: photo fixes between background removal and TRELLIS.

Runs on the cut-out (original photo pixels + the object mask from
BiRefNet / Select object), before it is framed for TRELLIS:

1. auto_color()     white balance (grey world on the object, gains limited
                    to 0.75-1.33 and applied at 70 %) and brightness /
                    contrast (1st-99th percentile of LAB lightness on the
                    object stretched towards 4-251, contrast at most 1.6x).
2. reduce_shadows() LAB shadow lift: the object's large-scale lightness
                    is estimated (mask-normalised Gaussian blur); areas
                    darker than the object's 75th percentile are lifted
                    (gain at most 1.8, never darkened), colour kept.
3. refine_edges()   mask edge refinement: small open / close removes
                    jaggies and specks, then a Gaussian feather of
                    `feather_px` at the edge only (the inside stays opaque).

Every step has its own toggle; the background outside the mask is not
used by TRELLIS (premultiplied on black). Pure numpy / OpenCV, CPU.
"""

from typing import List, Optional, Tuple

import numpy as np

DEFAULT_OPTIONS = dict(color=True, shadows=True, feather=True, feather_px=2)
FEATHER_RANGE = (0, 10)


def options(enabled: bool, color=True, shadows=True, feather=True, feather_px=2) -> Optional[dict]:
    """Settings -> cleanup options (None = AI Cleanup off)."""
    if not enabled:
        return None
    px = int(min(FEATHER_RANGE[1], max(FEATHER_RANGE[0], int(feather_px or 0))))
    return dict(color=bool(color), shadows=bool(shadows), feather=bool(feather), feather_px=px)


def _mask(alpha: np.ndarray) -> np.ndarray:
    m = np.asarray(alpha) >= 128
    return m if m.sum() >= 64 else np.ones_like(m)


def auto_color(rgb: np.ndarray, alpha: np.ndarray) -> Tuple[np.ndarray, str]:
    import cv2

    m = _mask(alpha)
    img = rgb.astype(np.float32)
    means = img[m].mean(axis=0)
    gray = means.mean()
    gains = np.clip(gray / np.maximum(means, 1.0), 0.75, 1.33)
    gains = 1 + 0.7 * (gains - 1)
    img = np.clip(img * gains, 0, 255)
    lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    lo, hi = np.percentile(L[m], [1, 99])
    if hi - lo < 1:
        return img.astype(np.uint8), "colour: flat image, white balance only"
    a = float(np.clip((251 - 4) / (hi - lo), 0.8, 1.6))
    b = 4 - lo * a if a * (hi - lo) <= 247 else (4 + 251) / 2 - a * (lo + hi) / 2
    lab[..., 0] = np.clip(L * a + b, 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out, f"white balance x({gains[0]:.2f}, {gains[1]:.2f}, {gains[2]:.2f}), contrast x{a:.2f}"


def reduce_shadows(rgb: np.ndarray, alpha: np.ndarray, strength: float = 0.7) -> Tuple[np.ndarray, str]:
    import cv2

    m = _mask(alpha)
    mf = m.astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    ys, xs = np.nonzero(m)
    size = max(ys.max() - ys.min(), xs.max() - xs.min(), 8)
    sigma = max(2.0, 0.08 * size)
    num = cv2.GaussianBlur(L * mf, (0, 0), sigma)
    den = cv2.GaussianBlur(mf, (0, 0), sigma)
    illum = num / np.maximum(den, 1e-3)
    target = float(np.percentile(L[m], 75))
    gain = np.clip(target / np.maximum(illum, 1.0), 1.0, 1.8)
    gain = 1 + strength * (gain - 1)
    newL = np.where(m, np.clip(L * gain, 0, 255), L)
    lifted = float((gain[m] > 1.05).mean())
    lab[..., 0] = newL
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out, f"shadows lifted on {lifted * 100:.0f}% of the object"


def refine_edges(alpha: np.ndarray, feather_px: int = 2) -> Tuple[np.ndarray, str]:
    import cv2

    m = (np.asarray(alpha) >= 128).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    if feather_px <= 0:
        return m * 255, "edges cleaned"
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), feather_px / 2.0)
    inside = cv2.erode(m, np.ones((2 * feather_px + 1,) * 2, np.uint8)) > 0
    soft[inside] = 1.0
    soft[cv2.dilate(m, np.ones((2 * feather_px + 1,) * 2, np.uint8)) == 0] = 0.0
    return np.clip(soft * 255 + 0.5, 0, 255).astype(np.uint8), f"edges cleaned and feathered {feather_px} px"


def apply(rgb: np.ndarray, alpha: np.ndarray, opts: Optional[dict]) -> Tuple[np.ndarray, np.ndarray, str]:
    """(rgb, alpha) -> cleaned (rgb, alpha) and a note ('' when off)."""
    if not opts:
        return rgb, alpha, ""
    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3]).astype(np.uint8)
    alpha = np.asarray(alpha).astype(np.uint8)
    notes: List[str] = []
    if opts.get("color"):
        rgb, n = auto_color(rgb, alpha)
        notes.append(n)
    if opts.get("shadows"):
        rgb, n = reduce_shadows(rgb, alpha)
        notes.append(n)
    if opts.get("feather"):
        alpha, n = refine_edges(alpha, int(opts.get("feather_px", 2)))
        notes.append(n)
    return rgb, alpha, ("AI cleanup: " + "; ".join(notes)) if notes else ""
