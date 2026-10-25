"""
Background removal, alpha clean-up and TRELLIS framing.

TRELLIS's own preprocess_image() runs rembg 'u2net' and keeps its soft
alpha. Inside enclosed openings (the open mouth of a jaw, a handle, the gap
of a ring) u2net often leaves a semi-transparent grey haze, or keeps the
whole opening; after premultiplying on black that haze looks like a grey
sheet and TRELLIS builds a solid surface there.

This module:
- runs rembg with a selectable model (BG_MODELS), sessions cached;
- cleans the alpha (clean_alpha): soft alpha is thresholded, and optionally
  enclosed regions that look like the background are made transparent;
- frames the cut-out exactly like TRELLIS preprocess_image (crop to the
  alpha > 0.8 box with 20 % margin, 518 x 518, premultiplied on black), so
  a preview needs neither the GPU nor the TRELLIS pipeline.
"""

from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

# key -> (label, approximate download size). Models download to ~/.u2net
# (or U2NET_HOME) on first use; rembg runs them on the CPU (onnxruntime).
BG_MODELS = {
    "birefnet-general-lite": ("BiRefNet lite (recommended, ~220 MB)", 224),
    "birefnet-general": ("BiRefNet full (~970 MB, slowest)", 973),
    "isnet-general-use": ("IS-Net general (~180 MB)", 179),
    "u2net": ("U2-Net (TRELLIS default, ~180 MB)", 176),
}
DEFAULT_BG_MODEL = "birefnet-general-lite"
DEFAULT_TOLERANCE = 30  # RGB distance to the background colour, 0-255 scale

_session: Dict[str, object] = {}  # only the last model is kept (RAM)


def _new_session(model: str):
    """rembg session with onnxruntime's CPU memory arena off.

    With the arena, BiRefNet's peak RAM grows from ~6.7 GB after the first
    photo to ~11.4 GB after the second (measured, CPU onnxruntime 1.21);
    without it, it stays at ~6.6 GB with identical masks and about the
    same speed. Otherwise the same as rembg.new_session.
    """
    import os

    import rembg

    try:
        import onnxruntime as ort
        from rembg.sessions import sessions_class
    except ImportError:  # other rembg layout: use rembg's own defaults
        return rembg.new_session(model)
    cls = next((c for c in sessions_class if c.name() == model), None)
    if cls is None:
        return rembg.new_session(model)
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    if "OMP_NUM_THREADS" in os.environ:
        opts.inter_op_num_threads = int(os.environ["OMP_NUM_THREADS"])
        opts.intra_op_num_threads = int(os.environ["OMP_NUM_THREADS"])
    return cls(model, opts)


def release_session() -> None:
    """Drop the cached background model (frees its RAM, ~6 GB for BiRefNet)."""
    import gc

    if _session:
        _session.clear()
        gc.collect()


def check_bg_model(model: Optional[str]) -> str:
    model = (model or DEFAULT_BG_MODEL).lower()
    if model not in BG_MODELS:
        raise ValueError(f"Unknown background model '{model}'. Use one of: {', '.join(BG_MODELS)}")
    return model


def working_image(image: Image.Image) -> Image.Image:
    """RGB, longest side <= 1024 (LANCZOS), as TRELLIS preprocess_image scales before rembg."""
    image = image.convert("RGB")
    scale = min(1.0, 1024 / max(image.size))
    if scale < 1:
        image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    return image


def remove_background(image: Image.Image, model: str = DEFAULT_BG_MODEL) -> Tuple[np.ndarray, np.ndarray]:
    """rembg mask -> (RGB uint8 HxWx3, alpha uint8 HxW).

    Same input scaling as TRELLIS (longest side <= 1024). The RGB is the
    original photo, not rembg's cut-out (that one is blended towards
    transparent black wherever the mask is soft).
    """
    import rembg

    model = check_bg_model(model)
    if model not in _session:
        release_session()
        print(f"Loading background model '{model}' (downloads on first use) ...", flush=True)
        _session[model] = _new_session(model)
    image = working_image(image)
    alpha = rembg.remove(image, session=_session[model], only_mask=True)
    return np.array(image), np.array(alpha.convert("L") if isinstance(alpha, Image.Image) else alpha)


def _border_pixels(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    b = max(4, int(0.02 * min(h, w)))
    return np.concatenate([
        rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
        rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3),
    ]).astype(np.float32)


def estimate_background_colours(rgb: np.ndarray, k: int = 4, min_share: float = 0.1) -> np.ndarray:
    """Backdrop colours sampled from the image border.

    A small k-means on the border frame, so a backdrop with a gradient or
    vignette (studio grey that darkens towards a corner) is described by a
    few colours instead of one median. Clusters with less than `min_share`
    of the border (e.g. a bit of the object touching the edge) are dropped.
    """
    px = _border_pixels(rgb)
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    centres = np.percentile(px, np.linspace(10, 90, k), axis=0, method="nearest")
    for _ in range(10):
        lab = np.argmin(((px[:, None] - centres[None]) ** 2).sum(-1), axis=1)
        centres = np.array([px[lab == i].mean(0) if (lab == i).any() else centres[i] for i in range(k)])
    share = np.bincount(lab, minlength=k) / len(lab)
    keep = share >= min_share
    return centres[keep] if keep.any() else np.median(px, axis=0, keepdims=True)


def clean_alpha(
    rgb: np.ndarray,
    alpha: np.ndarray,
    threshold: Optional[float] = 0.5,
    remove_enclosed: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
    min_region: float = 0.01,
    max_texture: float = 4.0,
    feather: float = 0.8,
) -> Tuple[np.ndarray, dict]:
    """Return (cleaned uint8 alpha, stats).

    threshold: soft alpha below it becomes transparent, above it opaque
      (None keeps the soft alpha). A slight Gaussian feather (sigma
      `feather` px) softens the hard edge again.
    remove_enclosed: opaque regions that (a) are within `tolerance` of the
      backdrop colour(s) sampled from the image border, (b) are smooth (local
      brightness std <= max_texture, so shaded or detailed parts such as
      teeth do not qualify), (c) cover at least `min_region` of the object
      and (d) do not touch the outer background, are made transparent. The
      transparent area is then grown by up to 2 px into adjacent
      backdrop-coloured pixels to remove the edge rim. A removed region is
      extended (hysteresis) into connected smooth pixels within 2.5x the
      tolerance, which catches shadowed backdrop seen through an opening,
      as long as the extended region still does not reach the outside.
    """
    from scipy import ndimage

    rgb_f = rgb[..., :3].astype(np.float32)
    a = alpha.astype(np.float32) / 255.0
    opaque = a >= (threshold if threshold is not None else 0.5)
    stats = {"enclosed_regions": 0, "enclosed_pixels": 0}

    if remove_enclosed and opaque.any():
        bgs = estimate_background_colours(rgb_f)
        stats["background_rgb"] = [[int(round(c)) for c in bg] for bg in bgs]
        dist = np.min([np.linalg.norm(rgb_f - bg, axis=-1) for bg in bgs], axis=0)
        close = dist <= tolerance
        lum = rgb_f @ np.array([0.299, 0.587, 0.114], np.float32)
        mean = ndimage.uniform_filter(lum, 7)
        std = np.sqrt(np.maximum(ndimage.uniform_filter(lum * lum, 7) - mean * mean, 0))
        candidates = opaque & close & (std <= max_texture)

        # Transparent area connected to the image border = outer background.
        labels, _ = ndimage.label(~opaque)
        edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        outer = np.isin(labels, edge[edge > 0])

        comp, n = ndimage.label(candidates, structure=np.ones((3, 3)))
        if n:
            sizes = ndimage.sum(candidates, comp, index=np.arange(1, n + 1))
            big = np.where(sizes >= min_region * opaque.sum())[0] + 1
            outer_near = ndimage.binary_dilation(outer, iterations=2)
            remove = np.zeros_like(opaque)
            for lab in big:
                region = comp == lab
                if (region & outer_near).any():
                    continue  # touches the outside: not enclosed, leave it
                remove |= region
                stats["enclosed_regions"] += 1
            if remove.any():
                # Hysteresis: extend into connected smooth pixels within
                # 2.5x the tolerance (shadowed or vignetted backdrop seen
                # through the opening), unless that would reach the outside.
                weak = opaque & (dist <= 2.5 * tolerance) & (std <= max_texture)
                wcomp, _ = ndimage.label(weak | remove, structure=np.ones((3, 3)))
                for lab in np.unique(wcomp[remove]):
                    region = wcomp == lab
                    if lab and not (region & outer_near).any():
                        remove |= region
                # Eat the 1-2 px rim of backdrop colour around the removed area.
                remove = ndimage.binary_dilation(remove, iterations=2, mask=close & opaque) | remove
                stats["enclosed_pixels"] = int(remove.sum())
                opaque &= ~remove

    if threshold is None:
        out = np.where(opaque, a, 0.0)
    else:
        out = opaque.astype(np.float32)
        if feather:
            out = ndimage.gaussian_filter(out, feather)
            out[~ndimage.binary_dilation(opaque)] = 0.0  # no halo creeping outward
    stats["soft_before"] = float(((alpha > 10) & (alpha < 245)).mean())
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8), stats


def frame_for_trellis(rgba: Image.Image) -> Image.Image:
    """Crop, resize and premultiply exactly like TRELLIS preprocess_image (after rembg)."""
    output_np = np.array(rgba.convert("RGBA"))
    alpha = output_np[:, :, 3]
    bbox = np.argwhere(alpha > 0.8 * 255)
    if bbox.size == 0:
        raise ValueError("The background removal left nothing of the object (empty mask).")
    bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
    center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.2)
    bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
    output = rgba.convert("RGBA").crop(bbox).resize((518, 518), Image.Resampling.LANCZOS)
    output = np.array(output).astype(np.float32) / 255
    output = output[:, :, :3] * output[:, :, 3:4]
    return Image.fromarray((output * 255).astype(np.uint8))


def cutout(
    image: Image.Image,
    model: str = DEFAULT_BG_MODEL,
    clean: bool = True,
    remove_enclosed: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Tuple[Image.Image, dict]:
    """rembg + optional clean-up -> (RGBA cut-out, stats)."""
    rgb, alpha = remove_background(image, model)
    stats = {"model": model}
    if clean:
        alpha, s = clean_alpha(rgb, alpha, remove_enclosed=remove_enclosed, tolerance=tolerance)
        stats.update(s)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA"), stats
