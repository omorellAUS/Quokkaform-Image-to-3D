"""
'Select object' with SAM 2 (Meta Segment Anything 2, Apache-2.0).

The user clicks points on a photo: Keep (label 1) or Remove (label 0),
optionally a box. SAM 2 turns the clicks into a mask, which replaces the
automatic background removal for that photo (processor.preprocess_with_note
then cleans and frames it exactly as before).

Backend: the official `sam2` package (pip, installed with
SAM2_BUILD_CUDA=0, i.e. no CUDA extension to compile; that extension only
does optional mask hole filling, done here with scipy instead) and the
SAM 2.1 Hiera-Small checkpoint from Hugging Face (facebook/sam2.1-hiera-small,
~176 MB, downloaded on first use into the Hugging Face cache).

Device: CUDA if available (IMG3D_SAM_DEVICE=cpu forces the CPU). The model
holds well under 1 GB of VRAM, but it is released (release()) before
TRELLIS runs: generate_and_export calls release() first thing.

Coordinates: prompts are in pixels of the ORIGINAL photo. Masks are
returned at the 'working' resolution (longest side <= 1024, as the
background removal uses), see background.working_image.
"""

import gc
import hashlib
import os
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .background import working_image

SAM_MODEL_ID = "facebook/sam2.1-hiera-small"
SAM_DOWNLOAD_MB = 176
KEEP, REMOVE = 1, 0

_lock = threading.Lock()
_predictor = None
_device = None
_features: "OrderedDict[str, tuple]" = OrderedDict()  # image key -> cached embedding
_MAX_CACHED = 6


def image_key(image: Image.Image) -> str:
    """Stable id of a photo (its working-resolution RGB pixels)."""
    w = working_image(image)
    return hashlib.md5(w.tobytes() + str(w.size).encode()).hexdigest()


def _pick_device() -> str:
    forced = os.environ.get("IMG3D_SAM_DEVICE")
    if forced:
        return forced
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def is_loaded() -> bool:
    return _predictor is not None


def _load():
    global _predictor, _device
    if _predictor is None:
        from sam2.build_sam import build_sam2_hf
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        _device = _pick_device()
        print(f"Loading SAM 2 ({SAM_MODEL_ID}, ~{SAM_DOWNLOAD_MB} MB download on first use) on {_device} ...", flush=True)
        _predictor = SAM2ImagePredictor(build_sam2_hf(SAM_MODEL_ID, device=_device))
    return _predictor


def release() -> None:
    """Unload SAM 2 completely (weights + cached embeddings) and free VRAM."""
    global _predictor
    with _lock:
        if _predictor is None and not _features:
            return
        _predictor = None
        _features.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("SAM 2 released.", flush=True)


def _set_image(pred, key: str, rgb: np.ndarray) -> None:
    if key in _features:
        feats, hw = _features[key]
        _features.move_to_end(key)
        pred.reset_predictor()
        pred._features, pred._orig_hw, pred._is_image_set, pred._is_batch = feats, [hw], True, False
        return
    pred.set_image(rgb)
    _features[key] = (pred._features, pred._orig_hw[0])
    while len(_features) > _MAX_CACHED:
        _features.popitem(last=False)


def _tidy(mask: np.ndarray, keep_pts: np.ndarray) -> np.ndarray:
    """Drop small islands (< 1 % of the mask) that hold no Keep point, and
    fill small holes (< 0.5 %). Large holes (an open mouth) stay."""
    from scipy import ndimage

    if not mask.any():
        return mask
    total = mask.sum()
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = sizes >= 0.01 * total
        for x, y in keep_pts:
            l = lab[int(y), int(x)]
            if l:
                keep[l - 1] = True
        mask = keep[lab - 1] & (lab > 0)
    holes, n = ndimage.label(~mask)
    if n > 1:
        sizes = ndimage.sum(~mask, holes, range(1, n + 1))
        border = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
        small = np.zeros(n + 1, bool)
        small[1:] = sizes < 0.005 * total
        small[border] = False
        mask = mask | small[holes]
    return mask


def predict_mask(
    image: Image.Image,
    points: Sequence[Sequence[float]] = (),
    box: Optional[Sequence[float]] = None,
) -> Tuple[Optional[np.ndarray], float]:
    """SAM 2 mask for the photo -> (bool mask at working resolution, score).

    points: [(x, y, label)] in original-photo pixels, label 1 = Keep,
    0 = Remove. box: (x0, y0, x1, y1) in original-photo pixels or None.
    Returns (None, 0.0) when there is no Keep point and no box.
    """
    pts = np.array([p[:2] for p in points], np.float32).reshape(-1, 2)
    labels = np.array([int(p[2]) for p in points], np.int32)
    if not (labels == KEEP).any() and box is None:
        return None, 0.0
    w = working_image(image)
    s = w.width / image.width
    pts = pts * s
    b = None if box is None else np.array(box, np.float32) * s
    rgb = np.asarray(w)
    import torch

    with _lock, torch.inference_mode():
        pred = _load()
        _set_image(pred, image_key(image), rgb)
        single = len(pts) == 1 and b is None
        masks, scores, _ = pred.predict(
            point_coords=pts if len(pts) else None,
            point_labels=labels if len(pts) else None,
            box=b,
            multimask_output=single,  # one click is ambiguous: take the best of 3
        )
    i = int(np.argmax(scores))
    mask = masks[i] > 0.5
    return _tidy(mask, pts[labels == KEEP]), float(scores[i])


def overlay(
    image: Image.Image,
    mask: Optional[np.ndarray],
    points: Sequence[Sequence[float]] = (),
    box: Optional[Sequence[float]] = None,
    pending: Optional[Sequence[float]] = None,
) -> Image.Image:
    """Working-resolution preview: kept area normal with a blue edge, the rest
    dimmed; Keep points green, Remove points red, box yellow."""
    from PIL import ImageDraw
    from scipy import ndimage

    w = working_image(image)
    s = w.width / image.width
    arr = np.asarray(w).astype(np.float32)
    if mask is not None:
        dim = arr * 0.35
        arr = np.where(mask[..., None], arr, dim)
        edge = mask ^ ndimage.binary_erosion(mask, iterations=2)
        arr[edge] = (40, 140, 255)
    out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    r = max(4, int(0.012 * max(out.size)))
    if box is not None:
        d.rectangle([v * s for v in box], outline=(255, 210, 0), width=max(2, r // 2))
    if pending is not None:
        x, y = pending[0] * s, pending[1] * s
        d.line([x - 2 * r, y, x + 2 * r, y], fill=(255, 210, 0), width=2)
        d.line([x, y - 2 * r, x, y + 2 * r], fill=(255, 210, 0), width=2)
    for x, y, lab in points:
        x, y = x * s, y * s
        colour = (40, 200, 60) if int(lab) == KEEP else (230, 40, 40)
        d.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline="white", width=2)
    return out


def parse_selections(raw: Optional[str], n_images: int) -> List[Optional[dict]]:
    """API helper: JSON list (one entry per image, null = automatic) of
    {"points": [[x, y, 1|0], ...], "box": [x0, y0, x1, y1]} -> list of dicts.
    Raises ValueError with a readable message."""
    import json

    if raw is None or str(raw).strip() in ("", "null", "[]"):
        return [None] * n_images
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"selections is not valid JSON: {e}") from None
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or len(data) > n_images:
        raise ValueError(f"selections must be a list with at most one entry per image ({n_images}).")
    out: List[Optional[dict]] = []
    for i, item in enumerate(data, 1):
        if item is None:
            out.append(None)
            continue
        if not isinstance(item, dict):
            raise ValueError(f"selections[{i}] must be an object or null.")
        pts = item.get("points") or []
        box = item.get("box")
        try:
            pts = [(float(p[0]), float(p[1]), int(p[2])) for p in pts]
        except Exception:
            raise ValueError(f"selections[{i}].points must be [[x, y, label], ...].") from None
        if any(p[2] not in (0, 1) for p in pts):
            raise ValueError(f"selections[{i}]: point labels must be 1 (keep) or 0 (remove).")
        if box is not None:
            try:
                box = [float(v) for v in box]
                assert len(box) == 4
            except Exception:
                raise ValueError(f"selections[{i}].box must be [x0, y0, x1, y1].") from None
            box = [min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])]
        if not any(p[2] == 1 for p in pts) and box is None:
            raise ValueError(f"selections[{i}] needs at least one keep point (label 1) or a box.")
        out.append({"points": pts, "box": box})
    return out + [None] * (n_images - len(out))


# --------------------------------------------------------------------------
# Auto-select: SAM 2 prompts seeded from the automatic (BiRefNet) mask.
#
# The typical failure of automatic background removal on hand-held objects
# (shoe lasts, tools) is that the hand and sleeve are kept as "foreground".
# Auto-select finds the object in the BiRefNet mask, places Keep points on
# it and Remove points on skin-coloured parts and on other blobs that come
# in from the photo edge (hand, arm, sleeve), and lets SAM 2 cut the object.
# If nothing needs removing, or SAM's answer does not look like the object
# BiRefNet found, it returns None and the photo keeps automatic removal.
# --------------------------------------------------------------------------


def _skin(rgb: np.ndarray) -> np.ndarray:
    """Skin-coloured pixels (YCrCb rule, robust to lighting)."""
    ycc = np.asarray(Image.fromarray(rgb).convert("YCbCr")).astype(np.int16)
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    return (cr >= 136) & (cr <= 175) & (cb >= 80) & (cb <= 128) & (y > 40)


def _touches_border(region: np.ndarray, margin: int = 3) -> bool:
    return bool(
        region[:margin].any() or region[-margin:].any()
        or region[:, :margin].any() or region[:, -margin:].any()
    )


def _peaks(region: np.ndarray, n: int, min_sep: float) -> List[Tuple[float, float]]:
    """Up to n well-separated interior points (distance-transform maxima)."""
    from scipy import ndimage

    dist = ndimage.distance_transform_edt(region)
    h, w = region.shape
    yy, xx = np.mgrid[0:h, 0:w]
    out: List[Tuple[float, float]] = []
    for _ in range(n):
        if dist.max() <= 1.5:
            break
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        if out and dist[y, x] < 0.25 * first:
            break
        if not out:
            first = dist[y, x]
        out.append((float(x), float(y)))
        dist[(xx - x) ** 2 + (yy - y) ** 2 < min_sep ** 2] = 0
    return out


def auto_prompts(rgb: np.ndarray, fg: np.ndarray) -> Optional[dict]:
    """Keep/Remove points and a box (working-resolution pixels) from the
    automatic foreground mask, or None when there is nothing to remove.

    Returns {"points": [(x, y, label)], "box": [x0, y0, x1, y1],
             "object": bool mask of the expected object, "reason": str}.
    """
    from scipy import ndimage

    fg = ndimage.binary_opening(fg, iterations=1)
    total = int(fg.sum())
    if total < 0.002 * fg.size:
        return None

    # 1. skin-coloured parts of the foreground big enough to be a hand/arm
    #    A hand holds the object from outside the photo, so a blob only counts
    #    when it reaches the photo edge, and its typical colour must be clearly
    #    skin (median brightness and Cr): brown wood or leather is darker.
    skin = ndimage.binary_opening(_skin(rgb) & fg, iterations=2)
    slab, sn = ndimage.label(skin)
    hand = np.zeros_like(fg)
    ycc = np.asarray(Image.fromarray(rgb).convert("YCbCr"))
    margin = max(3, int(0.02 * max(fg.shape)))
    for i in range(1, sn + 1):
        blob = slab == i
        if blob.sum() < 0.03 * total or not _touches_border(blob, margin):
            continue
        y_med, cr_med = np.median(ycc[blob][:, 0]), np.median(ycc[blob][:, 2])
        if y_med >= 80 and cr_med >= 143:
            hand |= blob
    if hand.sum() > 0.7 * total:  # (almost) everything is "skin": a skin-coloured object
        hand[:] = False

    def find_object(hand):
        """The object: biggest blob left after removing the hand, preferring
        blobs not cut by the photo edge -> (object, other blobs)."""
        rest = fg & ~ndimage.binary_dilation(hand, iterations=4) if hand.any() else fg
        rlab, rn = ndimage.label(rest)
        best, best_score, blobs = 0, -1.0, []
        for i in range(1, rn + 1):
            blob = rlab == i
            size = float(blob.sum())
            if size < 0.02 * total:
                continue
            score = size * (0.6 if _touches_border(blob) and hand.any() else 1.0)
            blobs.append((i, blob, size))
            if score > best_score:
                best, best_score = i, score
        if not best:
            return None, []
        return rlab == best, [(b, s) for i, b, s in blobs if i != best]

    obj, blobs = find_object(hand)
    if obj is not None and hand.any() and hand.sum() > 1.2 * obj.sum():
        # "hand" bigger than what is left: more likely a skin-coloured object
        # (beige, bone, wood) than a hand holding something: no hand.
        hand[:] = False
        obj, blobs = find_object(hand)
    if obj is None:
        return None
    # other parts: foreground coming in from the edge (sleeve, arm) or a second big object
    others = [b for b, sz in blobs if _touches_border(b) or sz > 0.05 * total]
    if not hand.any() and not others:
        return None  # nothing to remove: automatic removal is already right
    if obj.sum() < 0.08 * total:
        return None  # the "object" would be a small leftover: not trustworthy
    obj_filled = ndimage.binary_fill_holes(obj)

    h, w = fg.shape
    sep = 0.18 * max(h, w)
    keep = _peaks(obj_filled, 3, sep)
    remove = []
    if hand.any():
        remove += _peaks(hand, 3, 0.12 * max(h, w))
    for b in others:
        remove += _peaks(b, 1, sep)
    ys, xs = np.nonzero(obj_filled)
    pad = 0.02 * max(h, w)
    box = [max(0.0, xs.min() - pad), max(0.0, ys.min() - pad),
           min(w - 1.0, xs.max() + pad), min(h - 1.0, ys.max() + pad)]
    reason = []
    if hand.any():
        reason.append("hand/skin")
    if others:
        reason.append(f"{len(others)} other part(s)")
    return {
        "points": [(x, y, KEEP) for x, y in keep] + [(x, y, REMOVE) for x, y in remove],
        "box": box,
        "object": obj,
        "reason": " + ".join(reason),
    }


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def auto_select(
    image: Image.Image,
    bg_model: Optional[str] = None,
    fg: Optional[np.ndarray] = None,
) -> Tuple[Optional[dict], str]:
    """Automatic 'Select object' for one photo -> (selection or None, note).

    selection = {"points": [(x, y, label)], "box": [...], "mask": bool array,
    "score": float} with points and box in ORIGINAL-photo pixels (so the UI
    can show and edit them). None = keep automatic background removal (the
    note says why). fg: the automatic foreground at working resolution
    (computed with BiRefNet / bg_model when not given).
    """
    from . import background

    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        a = np.asarray(image.convert("RGBA"))[..., 3]
        if (a < 250).mean() > 0.01:
            return None, "photo already has a transparent background"
    work = background.working_image(image)
    rgb = np.asarray(work.convert("RGB"))
    if fg is None:
        rgba, _ = background.cutout(image, bg_model or background.DEFAULT_BG_MODEL, clean=True)
        fg = np.asarray(rgba)[..., 3] >= 128
    prompts = auto_prompts(rgb, fg)
    if prompts is None:
        return None, "nothing to remove found, automatic background removal used"
    s = image.width / work.width
    points = [(x * s, y * s, lab) for x, y, lab in prompts["points"]]
    box = [v * s for v in prompts["box"]]
    obj = prompts["object"]
    best = None
    for use_box in (True, False):
        mask, score = predict_mask(image, points, box if use_box else None)
        if mask is None or not mask.any():
            continue
        ratio = mask.sum() / max(1, obj.sum())
        iou = _iou(mask, obj)
        if 0.6 <= ratio <= 1.6 and iou >= 0.6:
            if best is None or iou > best[3]:
                best = (mask, score, use_box, iou)
            if iou >= 0.8:
                break
    if best is None:
        return None, "SAM 2 could not separate the object, automatic background removal used"
    mask, score, use_box, _ = best
    sel = {"points": points, "box": box if use_box else None, "mask": mask, "score": float(score)}
    n_keep = sum(1 for p in points if p[2] == KEEP)
    return sel, (f"auto-selected ({prompts['reason']} removed: {n_keep} keep, "
                 f"{len(points) - n_keep} remove point(s))")
