"""
Texture bake modes for the GLB.

TEXTURE_MODES:
- "fast":    one pass over the 100 rendered views. Each visible pixel of
             each view is written to its texel (nearest texel, averaged over
             views) and unseen texels are inpainted. About a second of GPU
             work and well under 100 MB of extra VRAM.
- "quality": TRELLIS's own bake_texture(mode='opt') exactly as to_glb runs
             it: UV/derivative maps for all 100 views are kept on the GPU
             (about 3.6 GB for 100 views at 1024 px) and the texture is optimised
             for 2500 Adam steps. Sharper, but slow and VRAM hungry.
- "none":    no UVs, no renders, no bake. Untextured GLB; STL/OBJ/PLY are
             the same geometry as in the other modes.

Why not TRELLIS's bake_texture(mode='fast')? In TRELLIS commit 442aa1e it
masks every view with the first view's silhouette (masks[0]) and combines a
vertically flipped UV map with an unflipped rasteriser mask, so samples land
on the wrong texels. It also uploads all 100 views to the GPU at once. The
version here follows the image/UV orientation of TRELLIS's 'opt' mode,
uses each view's own mask and streams one view at a time.
"""

from typing import Callable, Optional, Sequence

import numpy as np

TEXTURE_MODES = {
    "fast": "Fast (single pass)",
    "quality": "Quality (optimise, slower)",
    "none": "None (geometry only, fastest)",
}
DEFAULT_TEXTURE_MODE = "fast"


def check_texture_mode(mode: Optional[str]) -> str:
    mode = (mode or DEFAULT_TEXTURE_MODE).lower()
    if mode not in TEXTURE_MODES:
        raise ValueError(f"Unknown texture bake mode '{mode}'. Use one of: {', '.join(TEXTURE_MODES)}")
    return mode


def accumulate_view(texture, weights, observation, uv, mask, texture_size: int) -> None:
    """Add one view to the running texel sums (all torch tensors, in place).

    texture (S*S, 3) float, weights (S*S,) float.
    observation (H, W, 3) float in [0, 1] and uv (H, W, 2) / mask (H, W)
    bool, all in rasteriser row order (row 0 = bottom of the image).
    Texel layout matches TRELLIS's bake: texture image row = S-1-floor(v*S).
    """
    import torch

    texel = (uv[mask] * texture_size).floor().long().clamp_(0, texture_size - 1)
    idx = texel[:, 0] + (texture_size - 1 - texel[:, 1]) * texture_size
    texture.index_add_(0, idx, observation[mask])
    weights.index_add_(0, idx, torch.ones(idx.shape[0], dtype=weights.dtype, device=weights.device))


def finish_texture(texture, weights, texture_size: int) -> np.ndarray:
    """Average the sums, then inpaint texels no view saw. Returns uint8 HxWx3."""
    import cv2

    seen = weights > 0
    texture[seen] /= weights[seen][:, None]
    image = (texture.clamp(0, 1) * 255).round().byte().cpu().numpy()
    image = image.reshape(texture_size, texture_size, 3)
    holes = (~seen).cpu().numpy().astype(np.uint8).reshape(texture_size, texture_size)
    return cv2.inpaint(image, holes, 3, cv2.INPAINT_TELEA)


def _nvdiffrast_rasterizer(vertices, faces, uvs, near: float, far: float) -> Callable:
    """rasterize(extrinsics, intrinsics, height, width) -> (uv map, mask) on CUDA."""
    import torch
    import utils3d

    dev = "cuda" if torch.cuda.is_available() else "cpu"  # CPU only in tests
    ctx = utils3d.torch.RastContext(backend="cuda")
    v = torch.as_tensor(np.ascontiguousarray(vertices), dtype=torch.float32, device=dev)
    f = torch.as_tensor(np.ascontiguousarray(faces).astype(np.int32), device=dev)
    t = torch.as_tensor(np.ascontiguousarray(uvs), dtype=torch.float32, device=dev)

    def rasterize(extrinsics, intrinsics, height: int, width: int):
        view = utils3d.torch.extrinsics_to_view(torch.as_tensor(extrinsics, dtype=torch.float32, device=dev))
        projection = utils3d.torch.intrinsics_to_perspective(
            torch.as_tensor(intrinsics, dtype=torch.float32, device=dev), near, far
        )
        rast = utils3d.torch.rasterize_triangle_faces(
            ctx, v[None], f, width, height, uv=t[None], view=view, projection=projection
        )
        return rast["uv"][0], rast["mask"][0] > 0.5

    return rasterize


def bake_texture_fast(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    observations: Sequence[np.ndarray],
    extrinsics: Sequence,
    intrinsics: Sequence,
    texture_size: int = 1024,
    near: float = 0.1,
    far: float = 10.0,
    rasterize: Optional[Callable] = None,
) -> np.ndarray:
    """Single-pass texture bake from rendered views (see module docstring).

    observations are the uint8 HxWx3 renders from render_multiview (black
    background, row 0 = top). rasterize is injectable for tests; by
    default it is nvdiffrast via utils3d, as in TRELLIS.
    """
    import torch

    if rasterize is None:
        rasterize = _nvdiffrast_rasterizer(vertices, faces, uvs, near, far)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    texture = torch.zeros((texture_size * texture_size, 3), dtype=torch.float32, device=device)
    weights = torch.zeros((texture_size * texture_size,), dtype=torch.float32, device=device)
    with torch.no_grad():
        for obs, extr, intr in zip(observations, extrinsics, intrinsics):
            height, width = obs.shape[:2]
            uv, mask = rasterize(extr, intr, height, width)
            # Renders are top row first; the rasteriser is bottom row first
            # (TRELLIS's 'opt' bake flips the observations the same way).
            image = torch.as_tensor(obs, device=device).flip(0).float().div_(255)
            mask = mask.to(device) & (image > 0).any(dim=-1)
            accumulate_view(texture, weights, image, uv.to(device), mask, texture_size)
            del uv, mask, image
    return finish_texture(texture, weights, texture_size)
