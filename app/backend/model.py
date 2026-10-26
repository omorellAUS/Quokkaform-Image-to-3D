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

import time

from .runtime import StageTimer, free_cuda, free_vram_bytes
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
_offloaded = False  # models moved to system RAM to make room (offload_pipeline)


def get_pipeline(device: str = "cuda"):
    global _pipeline, _offloaded
    if _pipeline is not None:
        if _offloaded:
            print("Moving TRELLIS models back to the GPU ...", flush=True)
            _pipeline.to(device)
            _offloaded = False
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

# 360-degree turntable preview (camera path of render_utils.render_video).
# Length is a setting (4-15 s, default 12 s, one rotation). The rotation is
# slowed down rather than rendering more frames: 10 frames per second of
# video, at most 120 and at least 60 rendered frames (so 12 s = 120 frames
# at 10 fps, 4 s = 60 frames at 15 fps, 15 s = 120 frames at 8 fps).
VIDEO_SECONDS = 12.0
VIDEO_SECONDS_RANGE = (4.0, 15.0)
VIDEO_MAX_FRAMES = 120
VIDEO_MIN_FRAMES = 60
VIDEO_RESOLUTION = 512
VIDEO_CHUNK = 10                    # frames per render call; CUDA cache emptied in between
VIDEO_FULL_FREE_GB = 2.5            # below this much free VRAM: offload TRELLIS models, then reduce
VIDEO_LOW_FREE_GB = 1.0             # below this: normals only, 256 px
VIDEO_TIME_CAP_S = float(os.environ.get("IMG3D_VIDEO_TIMEOUT", "90"))


def offload_pipeline() -> bool:
    """Move the cached TRELLIS models to system RAM (back on the next get_pipeline)."""
    global _offloaded
    if _pipeline is None or _offloaded:
        return False
    _pipeline.to("cpu")
    _offloaded = True
    free_cuda()
    return True


def check_video_seconds(seconds) -> float:
    s = float(VIDEO_SECONDS if seconds is None else seconds)
    lo, hi = VIDEO_SECONDS_RANGE
    if not lo <= s <= hi:
        raise ValueError(f"Video length must be {lo:g}-{hi:g} s, got {seconds}.")
    return s


def video_plan(free_bytes: Optional[int], has_gaussian: bool, seconds: float = VIDEO_SECONDS) -> dict:
    """Video settings for the free VRAM (None = unknown/no CUDA: full quality).

    The clip always lasts `seconds` (one rotation); low VRAM renders fewer,
    smaller frames and plays them slower instead of shortening it.
    """
    frames = int(min(VIDEO_MAX_FRAMES, max(VIDEO_MIN_FRAMES, round(10 * seconds))))
    plan = dict(resolution=VIDEO_RESOLUTION, frames=frames, colour=has_gaussian, reduced=False)
    gb = None if free_bytes is None else free_bytes / 1024 ** 3
    if gb is not None and gb < VIDEO_FULL_FREE_GB:
        plan.update(frames=max(30, frames // 2), reduced=True)
        plan.update(resolution=384) if gb >= VIDEO_LOW_FREE_GB else plan.update(resolution=256, colour=False)
    plan["fps"] = plan["frames"] / seconds
    return plan


def render_turntable(mesh_result, gaussian, video_path: str, notes: Optional[list] = None,
                     time_cap: Optional[float] = None, seconds: float = VIDEO_SECONDS) -> bool:
    """Write a 360-degree turntable MP4 of the decoded TRELLIS result; True if written.

    Full plan: colour (Gaussians) left, mesh normals right, 1024 x 512,
    one rotation lasting `seconds` (default 12 s = 120 frames at 10 fps,
    see video_plan); texture mode none (no Gaussians decoded): normals
    only. Before rendering the CUDA cache is emptied; with less than
    VIDEO_FULL_FREE_GB free the TRELLIS models are moved to system RAM, and
    if VRAM is still short the video is reduced (video_plan). Frames are
    rendered VIDEO_CHUNK at a time with the cache emptied in between. If
    the elapsed time passes time_cap, or the projected total exceeds 1.5x
    the cap, the video is abandoned; generation carries on. Reasons go to
    notes (shown in the info box).
    """
    import imageio
    import torch
    from trellis.utils import render_utils as ru

    notes = notes if notes is not None else []
    cap = VIDEO_TIME_CAP_S if time_cap is None else time_cap
    free_cuda()
    free = free_vram_bytes()
    if free is not None and free < VIDEO_FULL_FREE_GB * 1024 ** 3 and offload_pipeline():
        before, free = free, free_vram_bytes()
        notes.append(
            f"360° video: only {before / 1024 ** 3:.1f} GB VRAM free after decoding, so the TRELLIS models were "
            f"moved to system RAM ({free / 1024 ** 3:.1f} GB free now); they move back for the next generation."
        )
    plan = video_plan(free, gaussian is not None, seconds)
    if plan["reduced"]:
        notes.append(
            f"360° video reduced to {plan['resolution']} px, {plan['frames']} frames"
            f"{'' if plan['colour'] else ', normals only'} ({free / 1024 ** 3:.1f} GB VRAM free)."
        )
    n, res = plan["frames"], plan["resolution"]
    yaws = torch.linspace(0, 2 * 3.1415, n).tolist()
    pitch = (0.25 + 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, n))).tolist()
    extr, intr = ru.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, 2, 40)
    passes = [("normal", mesh_result)] + ([("color", gaussian)] if plan["colour"] else [])
    total, done, t0 = n * len(passes), 0, time.perf_counter()
    rendered = {}
    for key, sample in passes:
        frames = []
        for i in range(0, n, VIDEO_CHUNK):
            out = ru.render_frames(sample, extr[i:i + VIDEO_CHUNK], intr[i:i + VIDEO_CHUNK],
                                   {"resolution": res, "bg_color": (0, 0, 0)}, verbose=False)
            frames += out[key]
            done += len(out[key])
            out = None
            free_cuda()
            elapsed = time.perf_counter() - t0
            projected = elapsed / done * total
            if elapsed > cap or (done >= 2 * VIDEO_CHUNK and done < total and projected > 1.5 * cap):
                notes.append(
                    f"360° video abandoned after {elapsed:.0f} s ({done}/{total} frames, projected {projected:.0f} s, "
                    f"time limit {cap:.0f} s; IMG3D_VIDEO_TIMEOUT changes it). The model itself is not affected."
                )
                return False
        rendered[key] = frames
    if "color" in rendered:
        frames = [np.concatenate([c, m], axis=1) for c, m in zip(rendered["color"], rendered["normal"])]
    else:
        frames = rendered["normal"]
    imageio.mimsave(video_path, frames, fps=plan["fps"])
    return True
MAX_IMAGES = 6
# Simplify = fraction of TRELLIS's faces removed before hole filling (pyvista
# decimate). 0.95 is TRELLIS's default; 0.5 keeps half (~10x the faces of 0.95).
SIMPLIFY_RANGE = (0.5, 0.98)


def check_simplify(value) -> float:
    lo, hi = SIMPLIFY_RANGE
    v = float(value)
    if not lo <= v <= hi:
        raise ValueError(f"Simplify must be between {lo} and {hi}, got {v}.")
    return v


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
    video_seconds: float = VIDEO_SECONDS,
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
    Gaussians are still in memory (see render_turntable: low-VRAM offload /
    reduction and a time limit, reasons in timer.notes). For texture mode
    'none' the Gaussians are not decoded and the video shows mesh normals
    only. A failure to render or encode the video is reported as a warning
    and does not stop the mesh generation; check os.path.isfile(video_path).
    """
    from trellis.utils import postprocessing_utils as pu

    texture_mode = check_texture_mode(texture_mode)
    video_seconds = check_video_seconds(video_seconds)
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
                with timer.stage("Preprocess", 0.0, kind="cpu"):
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
                        render_turntable(mesh_result, gaussian, video_path, timer.notes, seconds=video_seconds)
                    except Exception as e:  # the mesh is still worth having
                        print(f"WARNING: 360° preview video failed: {type(e).__name__}: {e}", flush=True)
                        timer.notes.append(f"360° video failed: {type(e).__name__}: {e}")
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

        with timer.stage("UV unwrap", 0.65, kind="cpu"):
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
