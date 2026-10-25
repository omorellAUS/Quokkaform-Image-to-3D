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
