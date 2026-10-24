"""
Model loader for TRELLIS (best free quality).
Falls back gracefully if TRELLIS is not available.
"""

import contextlib
import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from .runtime import StageTimer, free_cuda
from .texturing import bake_texture_fast, check_texture_mode

# Make TRELLIS importable if it sits next to the project
ROOT = Path(__file__).resolve().parent.parent.parent
TRELLIS_PATH = ROOT / "TRELLIS"
if TRELLIS_PATH.exists() and str(TRELLIS_PATH) not in sys.path:
    sys.path.insert(0, str(TRELLIS_PATH))

# TRELLIS reads these at import time. start.bat sets them; these are the
# defaults for manual runs (TRELLIS README: SPCONV_ALGO=native for single
# runs; ATTN_BACKEND is flash_attn unless overridden, e.g. xformers).
os.environ.setdefault("SPCONV_ALGO", "native")

_pipeline = None


def get_pipeline(device: str = "cuda"):
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    try:
        from trellis.pipelines import TrellisImageTo3DPipeline
    except ImportError as e:
        raise ImportError(
            "TRELLIS not found. Clone https://github.com/microsoft/TRELLIS "
            "into the project folder and install its dependencies."
        ) from e

    print("Loading TRELLIS on", device, "...")
    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipe.to(device)
    _pipeline = pipe
    print("TRELLIS ready.")
    return _pipeline


# Z-up (TRELLIS native) -> Y-up (glTF), exactly as postprocessing_utils.to_glb.
_Z_UP_TO_Y_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def _textured_trimesh(vertices, faces, uvs, texture) -> "trimesh.Trimesh":
    """Same mesh/material construction as the end of TRELLIS to_glb."""
    import trimesh
    import trimesh.visual

    material = trimesh.visual.material.PBRMaterial(
        roughnessFactor=1.0,
        baseColorTexture=Image.fromarray(texture),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
    )
    return trimesh.Trimesh(
        vertices @ _Z_UP_TO_Y_UP, faces,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
    )


def _untextured_trimesh(vertices, faces) -> "trimesh.Trimesh":
    """Geometry-only Y-up mesh (Texture bake = None)."""
    import trimesh

    return trimesh.Trimesh(vertices @ _Z_UP_TO_Y_UP, faces, process=False)


MULTI_IMAGE_MODES = ("stochastic", "multidiffusion")

# 360-degree turntable preview (render_utils.render_video): 4 s at 30 fps.
VIDEO_FRAMES = 120
VIDEO_FPS = 30
VIDEO_RESOLUTION = 512


def render_turntable(mesh_result, gaussian, video_path: str) -> str:
    """Write a 360-degree turntable MP4 of the decoded TRELLIS result.

    With Gaussians (texture modes quality/fast): colour (Gaussians) on the
    left, mesh normals on the right, 1024 x 512. Without Gaussians (texture
    mode none, where they are not decoded): mesh normals only, 512 x 512.
    Same camera path as the TRELLIS example (render_utils.render_video).
    """
    import imageio
    from trellis.utils import render_utils

    kw = dict(resolution=VIDEO_RESOLUTION, num_frames=VIDEO_FRAMES, verbose=False)
    normals = render_utils.render_video(mesh_result, **kw)["normal"]
    if gaussian is not None:
        colour = render_utils.render_video(gaussian, **kw)["color"]
        frames = [np.concatenate([c, n], axis=1) for c, n in zip(colour, normals)]
    else:
        frames = list(normals)
    imageio.mimsave(video_path, frames, fps=VIDEO_FPS)
    return video_path
MAX_IMAGES = 6


def _sampler(pipe, name: str, n_images: int, steps, mode: str):
    """Multi-image sampler injection (as run_multi_image); no-op for 1 image."""
    if n_images == 1:
        return contextlib.nullcontext()
    return pipe.inject_sampler_multi_image(name, n_images, steps, mode=mode)


def generate_trellis_mesh(
    image: Union[Image.Image, Sequence[Image.Image]],
    seed: int = 42,
    simplify: float = 0.95,
    texture_size: int = 1024,
    preprocess_image: bool = True,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
    timer: Optional[StageTimer] = None,
    texture_mode: str = "fast",
    multi_image_mode: str = "stochastic",
    video_path: Optional[str] = None,
) -> "trimesh.Trimesh":
    """Run TRELLIS and build the (textured) Y-up mesh.

    image is one image or a list of 1-6 views of the same object. One image
    is equivalent to pipe.run(formats=['mesh', 'gaussian']); several are
    equivalent to pipe.run_multi_image(..., mode=multi_image_mode): every
    view is encoded, and both samplers are wrapped in
    inject_sampler_multi_image ('stochastic': each step is conditioned on
    one view in turn; 'multidiffusion': each step averages the predictions
    for all views). Followed by postprocessing_utils.to_glb(), split into
    timed stages:

    1. Stage 1 (sparse structure flow) and 2 (structured latent flow),
       then decoding to a mesh and 3D Gaussians.
    2. postprocess_mesh: decimate by 'simplify', then remove invisible
       faces / fill holes (1000 rasterised views + MeshFix).
    3. parametrize_mesh: xatlas UV unwrap.
    4. render_multiview: 100 Gaussian renders at 1024 px ('Rendering').
    5. Texture bake. texture_mode 'quality' = TRELLIS bake_texture(
       mode='opt') as in to_glb: rasterise UVs for the 100 views, then 2500
       Adam steps on the texture. 'fast' = texturing.bake_texture_fast, one
       pass. 'none' skips steps 3-5 and returns an untextured mesh.

    video_path: if given, a 360-degree turntable MP4 is written there right
    after decoding (stage 'Render 360° video'), while the decoded mesh and
    Gaussians are still in memory (see render_turntable). For texture mode
    'none' the Gaussians are not decoded and the video shows mesh normals
    only. A failure to render or encode the video is reported as a warning
    and does not stop the mesh generation; check os.path.isfile(video_path).
    """
    from trellis.utils import postprocessing_utils as pu

    texture_mode = check_texture_mode(texture_mode)
    images = [image] if isinstance(image, Image.Image) else list(image)
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"Use 1 to {MAX_IMAGES} images, got {len(images)}.")
    if multi_image_mode not in MULTI_IMAGE_MODES:
        raise ValueError(f"Unknown multi-image mode '{multi_image_mode}'. Use one of: {', '.join(MULTI_IMAGE_MODES)}")
    n = len(images)
    timer = timer or StageTimer()
    free_cuda()
    pipe = get_pipeline()
    cond = coords = slat = outputs = gaussian = mesh_result = None
    observations = extrinsics = intrinsics = None
    try:
        with torch.no_grad():
            if preprocess_image:
                with timer.stage("Preprocess", 0.0):
                    images = [pipe.preprocess_image(im) for im in images]
            ss_params = sparse_structure_sampler_params or {}
            slat_params = slat_sampler_params or {}
            with timer.stage("Stage 1 sampling", 0.05):
                cond = pipe.get_cond(images)
                if n > 1:
                    cond["neg_cond"] = cond["neg_cond"][:1]
                torch.manual_seed(seed)
                steps = {**pipe.sparse_structure_sampler_params, **ss_params}.get("steps")
                with _sampler(pipe, "sparse_structure_sampler", n, steps, multi_image_mode):
                    coords = pipe.sample_sparse_structure(cond, 1, ss_params)
            with timer.stage("Stage 2 sampling", 0.25):
                steps = {**pipe.slat_sampler_params, **slat_params}.get("steps")
                with _sampler(pipe, "slat_sampler", n, steps, multi_image_mode):
                    slat = pipe.sample_slat(cond, coords, slat_params)
            cond = coords = None
            with timer.stage("Decode", 0.5):
                # No Gaussians needed without a texture: skip that decoder.
                formats = ["mesh"] if texture_mode == "none" else ["mesh", "gaussian"]
                outputs = pipe.decode_slat(slat, formats)
            slat = None
            mesh_result = outputs["mesh"][0]
            gaussian = outputs["gaussian"][0] if "gaussian" in outputs else None
            outputs = None

            if video_path:
                with timer.stage("Render 360° video", 0.52):
                    try:
                        render_turntable(mesh_result, gaussian, video_path)
                    except Exception as e:  # the mesh is still worth having
                        print(f"WARNING: 360° preview video failed: {type(e).__name__}: {e}", flush=True)
                        if os.path.exists(video_path):
                            os.remove(video_path)
                free_cuda()

        with timer.stage("Simplify + fill holes", 0.55):
            vertices = mesh_result.vertices.cpu().numpy()
            faces = mesh_result.faces.cpu().numpy()
            mesh_result = None
            vertices, faces = pu.postprocess_mesh(
                vertices, faces,
                simplify=simplify > 0,
                simplify_ratio=simplify,
                fill_holes=True,
                fill_holes_max_hole_size=0.04,
                fill_holes_max_hole_nbe=int(250 * np.sqrt(1 - simplify)),
                fill_holes_resolution=1024,
                fill_holes_num_views=1000,
                debug=False,
                verbose=True,
            )
        print(f"[stage] GLB mesh: {len(vertices):,} vertices, {len(faces):,} faces", flush=True)

        if texture_mode == "none":
            return _untextured_trimesh(vertices, faces)

        with timer.stage("UV unwrap", 0.65):
            vertices, faces, uvs = pu.parametrize_mesh(vertices, faces)

        with timer.stage("Render 100 views", 0.7):
            observations, extrinsics, intrinsics = pu.render_multiview(gaussian, resolution=1024, nviews=100)
        gaussian = None
        free_cuda()  # the Gaussians are no longer needed: give the bake the room

        extrinsics = [e.cpu().numpy() for e in extrinsics]
        intrinsics = [i.cpu().numpy() for i in intrinsics]
        with timer.stage(f"Texture bake ({texture_mode})", 0.75):
            if texture_mode == "quality":
                masks = [np.any(o > 0, axis=-1) for o in observations]
                texture = pu.bake_texture(
                    vertices, faces, uvs,
                    observations, masks, extrinsics, intrinsics,
                    texture_size=texture_size, mode="opt", lambda_tv=0.01, verbose=True,
                )
                masks = None
            else:
                texture = bake_texture_fast(
                    vertices, faces, uvs, observations, extrinsics, intrinsics,
                    texture_size=texture_size,
                )
        observations = extrinsics = intrinsics = None
        return _textured_trimesh(vertices, faces, uvs, texture)
    finally:
        # Also on errors: nothing from this run may stay on the GPU.
        cond = coords = slat = outputs = gaussian = mesh_result = None
        observations = extrinsics = intrinsics = None
        free_cuda()
