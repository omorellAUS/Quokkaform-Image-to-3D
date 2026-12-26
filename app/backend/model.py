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

from .colours import parse_colour
from .runtime import StageTimer, free_cuda, free_vram_bytes
from .texturing import bake_texture_fast, check_texture_mode

# Make TRELLIS importable if it sits next to the project
ROOT = Path(__file__).resolve().parent.parent.parent
TRELLIS_PATH = ROOT / "TRELLIS"
if TRELLIS_PATH.exists() and str(TRELLIS_PATH) not in sys.path:
    sys.path.insert(0, str(TRELLIS_PATH))

# Stand-ins for packages TRELLIS imports but barely uses (kaolin: only
# check_tensor). Appended, so a real installed package always wins.
STUBS_PATH = ROOT / "app" / "stubs"
if str(STUBS_PATH) not in sys.path:
    sys.path.append(str(STUBS_PATH))

# TRELLIS reads these at import time. start.bat sets them; these are the
# defaults for manual runs (TRELLIS README: SPCONV_ALGO=native for single
# runs; ATTN_BACKEND is flash_attn unless overridden, e.g. xformers).
os.environ.setdefault("SPCONV_ALGO", "native")


def choose_attention_backend() -> str:
    """flash_attn when it can run, otherwise PyTorch's built-in sdpa (slower, same result).

    TRELLIS reads ATTN_BACKEND when it is first imported (lazily, in
    get_pipeline), so this runs at import time. flash_attn needs an RTX 30xx
    or newer (compute capability 8.0+) and a working flash-attn install; on
    older GPUs, or if flash-attn cannot be loaded, fall back to sdpa instead
    of failing. A backend the user chose (xformers, sdpa, naive) is kept.
    """
    chosen = os.environ.get("ATTN_BACKEND", "").strip().lower()
    if chosen and chosen != "flash_attn":
        return chosen
    backend, reason = "flash_attn", ""
    try:
        import flash_attn  # noqa: F401
    except Exception as e:  # not installed or broken
        backend, reason = "sdpa", f"flash-attn could not be loaded ({type(e).__name__})"
    else:
        try:
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                if major < 8:
                    backend = "sdpa"
                    reason = (f"this GPU has compute capability {major}.{minor}; "
                              "flash-attn needs 8.0 or newer (RTX 30xx+)")
        except Exception:
            pass
    os.environ["ATTN_BACKEND"] = backend
    if backend != "flash_attn":
        print(f"[attention] {reason}; using PyTorch sdpa instead of flash-attn.", flush=True)
    return backend


ATTN_BACKEND = choose_attention_backend()

_pipeline = None
_offloaded = False  # models moved to system RAM to make room (offload_pipeline)


def get_pipeline(device: str = "cuda"):
    global _pipeline, _offloaded
    from . import llm_assist
    llm_assist.prepare_vram_for_trellis()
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
VIDEO_CHUNK = 10                    # most frames per render call; CUDA cache emptied in between
VIDEO_CHUNK_SECONDS = 2.0           # ...and fewer if a chunk would take longer (time-limit checks)
VIDEO_FULL_FREE_GB = 2.5            # below this much free VRAM: offload TRELLIS models, then reduce
VIDEO_LOW_FREE_GB = 1.0             # below this: normals only, 256 px
VIDEO_TIME_CAP_S = float(os.environ.get("IMG3D_VIDEO_TIMEOUT", "90"))


# TRELLIS models only needed for sampling; decode / bake use the decoders
SAMPLER_MODELS = ("sparse_structure_flow_model", "slat_flow_model", "sparse_structure_decoder")


def _offload_samplers(pipe) -> None:
    """Move the flow models to system RAM before decode (get_pipeline moves them back).
    QF_KEEP_SAMPLERS=1 keeps them on the GPU (faster back-to-back runs on big cards)."""
    global _offloaded
    if not os.environ.get("QF_KEEP_SAMPLERS"):
        models = getattr(pipe, "models", None) or {}
        moved = False
        for name in SAMPLER_MODELS:
            mdl = models.get(name)
            if mdl is not None and hasattr(mdl, "to"):
                mdl.to("cpu")
                moved = True
        if moved and pipe is _pipeline:
            _offloaded = True
    free_cuda()


def offload_pipeline() -> bool:
    """Move the cached TRELLIS models to system RAM (back on the next get_pipeline)."""
    global _offloaded
    if _pipeline is None or _offloaded:
        return False
    _pipeline.to("cpu")
    _offloaded = True
    free_cuda()
    return True


VIDEO_RESOLUTIONS = (256, 384, 512, 768, 1024)
VIDEO_MODES = {"both": "Colour + normals side by side", "colour": "Colour", "normal": "Normals (shape)"}
GIF_MAX_SIDE = 480
GIF_MAX_FPS = 12


def check_video_options(resolution=VIDEO_RESOLUTION, bg="#000000", mode="both", gif=False) -> dict:
    """Turntable export options -> dict(resolution, bg (r, g, b 0-255), mode, gif); ValueError if bad."""
    res = int(resolution or VIDEO_RESOLUTION)
    if res not in VIDEO_RESOLUTIONS:
        raise ValueError(f"Video resolution must be one of {', '.join(map(str, VIDEO_RESOLUTIONS))} px, got {res}.")
    mode = (mode or "both").lower()
    if mode == "color":
        mode = "colour"
    if mode not in VIDEO_MODES:
        raise ValueError(f"Unknown video render mode '{mode}'. Use one of: {', '.join(VIDEO_MODES)}")
    return dict(resolution=res, bg=parse_colour(bg), mode=mode, gif=bool(gif))


def composite_bg(frame: np.ndarray, bg: tuple) -> np.ndarray:
    """Replace the renderer's pure-black background (normal pass) with bg."""
    if tuple(bg) == (0, 0, 0):
        return frame
    out = frame.copy()
    out[(frame == 0).all(axis=-1)] = np.asarray(bg, dtype=frame.dtype)
    return out


def write_gif(path: str, frames: list, fps: float) -> None:
    """Small looping GIF (<= GIF_MAX_SIDE px, <= GIF_MAX_FPS) with Pillow."""
    step = max(1, int(np.ceil(fps / GIF_MAX_FPS)))
    sel = frames[::step]
    h, w = sel[0].shape[:2]
    s = min(1.0, GIF_MAX_SIDE / max(h, w))
    ims = [Image.fromarray(f).resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
           if s < 1 else Image.fromarray(f) for f in sel]
    ims = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for im in ims]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(round(1000 * step / fps)), loop=0,
                optimize=False, disposal=2)


def check_video_seconds(seconds) -> float:
    s = float(VIDEO_SECONDS if seconds is None else seconds)
    lo, hi = VIDEO_SECONDS_RANGE
    if not lo <= s <= hi:
        raise ValueError(f"Video length must be {lo:g}-{hi:g} s, got {seconds}.")
    return s


def video_plan(free_bytes: Optional[int], has_gaussian: bool, seconds: float = VIDEO_SECONDS,
               resolution: int = VIDEO_RESOLUTION) -> dict:
    """Video settings for the free VRAM (None = unknown/no CUDA: full quality).

    The clip always lasts `seconds` (one rotation); low VRAM renders fewer,
    smaller frames and plays them slower instead of shortening it.
    resolution: the chosen size per pass (never raised by the plan).
    """
    frames = int(min(VIDEO_MAX_FRAMES, max(VIDEO_MIN_FRAMES, round(10 * seconds))))
    plan = dict(resolution=int(resolution), frames=frames, colour=has_gaussian, reduced=False)
    gb = None if free_bytes is None else free_bytes / 1024 ** 3
    if gb is not None and gb < VIDEO_FULL_FREE_GB:
        plan.update(frames=max(30, frames // 2), reduced=True)
        if gb >= VIDEO_LOW_FREE_GB:
            plan.update(resolution=min(384, plan["resolution"]))
        else:
            plan.update(resolution=256, colour=False)
    plan["fps"] = plan["frames"] / seconds
    return plan


def _smaller_plans(plan: dict, seconds: float) -> list:
    """Cheaper fallbacks for a plan that would not finish in time, best first."""
    out = []
    for res, frames, colour in (
        (384, max(30, plan["frames"] // 2), plan["colour"]),
        (256, max(30, plan["frames"] // 2), False),
        (256, 30, False),
    ):
        if res <= plan["resolution"] and frames <= plan["frames"] and (colour, res, frames) != (
                plan["colour"], plan["resolution"], plan["frames"]):
            out.append(dict(resolution=res, frames=frames, colour=colour, reduced=True, fps=frames / seconds))
    return out


def _plan_cost(plan: dict, per_frame: dict, measured_res: int, keys: Optional[list] = None) -> float:
    """Seconds to render a plan, from the measured seconds per frame per pass."""
    scale = (plan["resolution"] / measured_res) ** 2
    keys = keys or ["normal"] + (["color"] if plan["colour"] else [])
    return sum(plan["frames"] * per_frame[k] * scale for k in keys)


def to_device(obj, device):
    """Move every tensor attribute of a TRELLIS result (MeshExtractResult,
    Gaussian) to `device` in place; returns obj. None passes through."""
    if obj is None:
        return None
    for k, v in list(vars(obj).items()):
        if isinstance(v, torch.Tensor):
            setattr(obj, k, v.to(device))
    if isinstance(getattr(obj, "device", None), (str, torch.device)):
        obj.device = device
    return obj


class VideoAbandoned(Exception):
    pass


def render_turntable(mesh_result, gaussian, video_path: str, notes: Optional[list] = None,
                     time_cap: Optional[float] = None, seconds: float = VIDEO_SECONDS,
                     should_stop=None, options: Optional[dict] = None) -> bool:
    """Write a 360-degree turntable MP4 of the decoded TRELLIS result; True if written.

    Full plan: colour (Gaussians) left, mesh normals right, 1024 x 512,
    one rotation lasting `seconds` (default 12 s = 120 frames at 10 fps,
    see video_plan); texture mode none (no Gaussians decoded): normals
    only.

    VRAM / time guard (the video must never hang a generation):
    1. The CUDA cache is emptied; with less than VIDEO_FULL_FREE_GB free
       the cached TRELLIS models are moved to system RAM, and if VRAM is
       still short the plan is reduced (video_plan).
    2. Probe: the first two frames of each pass are rendered on their own
       and timed. If the plan would not finish within the time cap
       (IMG3D_VIDEO_TIMEOUT, 90 s) it is reduced further (fewer frames,
       384/256 px, normals only); if even the smallest plan would not fit,
       the video is skipped straight away.
    3. Frames are rendered in chunks of at most VIDEO_CHUNK frames and at
       most ~VIDEO_CHUNK_SECONDS each, with the cache emptied in between;
       after every chunk the clock is checked and the video abandoned as
       soon as the cap is passed or the projection says it will be. The
       chunk size follows the latest measured speed, so a GPU that starts
       spilling mid-video is caught within a few seconds. A single CUDA
       call cannot be interrupted, so the cap can be exceeded by at most
       one chunk (about 2 s at the measured speed).
    should_stop: optional callable; True abandons the video (batch cancel).
    Reasons go to notes (shown in the info box).

    options (check_video_options): resolution per pass, background colour
    (Gaussian renderer bg_color; the black background of the normal pass is
    replaced), render mode 'both' / 'colour' / 'normal' (colour without
    Gaussians falls back to normals, with a note) and gif=True to also
    write <video>.gif next to the MP4.
    """
    import imageio
    from trellis.utils import render_utils as ru

    notes = notes if notes is not None else []
    opts = options or check_video_options()
    mode = opts["mode"]
    if mode == "colour" and gaussian is None:
        notes.append("360° video: colour needs the texture (Gaussians); normals rendered instead.")
        mode = "normal"
    bg = tuple(opts["bg"])
    cap = VIDEO_TIME_CAP_S if time_cap is None else time_cap
    t0 = time.perf_counter()
    free_cuda()
    free = free_vram_bytes()
    if free is not None and free < VIDEO_FULL_FREE_GB * 1024 ** 3 and offload_pipeline():
        before, free = free, free_vram_bytes()
        notes.append(
            f"360° video: only {before / 1024 ** 3:.1f} GB VRAM free, so the TRELLIS models were "
            f"moved to system RAM ({free / 1024 ** 3:.1f} GB free now); they move back for the next generation."
        )
    plan = video_plan(free, gaussian is not None and mode != "normal", seconds, opts["resolution"])
    if plan["reduced"]:
        notes.append(
            f"360° video reduced to {plan['resolution']} px, {plan['frames']} frames"
            f"{'' if plan['colour'] else ', normals only'} ({free / 1024 ** 3:.1f} GB VRAM free)."
        )
    samples = {"normal": mesh_result, "color": gaussian}

    def cameras(n):
        yaws = torch.linspace(0, 2 * 3.1415, n).tolist()
        pitch = (0.25 + 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, n))).tolist()
        return ru.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, 2, 40)

    timing = {"render": 0.0, "free": 0.0}

    def render(key, extr, intr, res):
        t = time.perf_counter()
        bg_color = tuple(c / 255.0 for c in bg) if key == "color" else (0, 0, 0)
        out = ru.render_frames(samples[key], extr, intr, {"resolution": res, "bg_color": bg_color}, verbose=False)
        frames = out[key] if key == "color" else [composite_bg(f, bg) for f in out[key]]
        out = None
        t1 = time.perf_counter()
        free_cuda()
        timing["render"], timing["free"] = t1 - t, time.perf_counter() - t1
        return frames

    def pass_list(p):
        if mode == "colour" and p["colour"]:
            return ["color"]
        return ["normal"] + (["color"] if p["colour"] else [])

    def check(done, total):
        elapsed = time.perf_counter() - t0
        if should_stop is not None and should_stop():
            raise VideoAbandoned(f"360° video cancelled after {elapsed:.0f} s.")
        projected = elapsed / max(done, 1) * total if done else elapsed
        if elapsed > cap or (done >= 2 * VIDEO_CHUNK and done < total and projected > 1.5 * cap):
            raise VideoAbandoned(
                f"360° video abandoned after {elapsed:.0f} s ({done}/{total} frames, projected {projected:.0f} s, "
                f"time limit {cap:.0f} s; IMG3D_VIDEO_TIMEOUT changes it). The model itself is not affected."
            )

    try:
        # ---- probe: frame 0 (warm-up) and frame 1 (timed) of each pass ----
        passes = pass_list(plan)
        extr, intr = cameras(plan["frames"])
        rendered = {k: [] for k in passes}
        per_frame = {}
        for key in passes:
            rendered[key] += render(key, extr[:1], intr[:1], plan["resolution"])
            check(0, 1)
            t = time.perf_counter()
            rendered[key] += render(key, extr[1:2], intr[1:2], plan["resolution"])
            per_frame[key] = timing["render"]
            check(0, 1)
        first = per_frame[passes[0]]
        per_frame.setdefault("color", first)
        per_frame.setdefault("normal", first)
        overhead = timing["free"]  # cache clean-up after every chunk
        remaining = cap - (time.perf_counter() - t0)
        measured_res = plan["resolution"]

        def cost_of(p):
            keys = pass_list(p)
            chunks = -(-p["frames"] // VIDEO_CHUNK) * len(keys)
            return _plan_cost(p, per_frame, measured_res, keys) + chunks * overhead

        cost = cost_of(plan)
        if cost > 0.85 * remaining:
            smaller = [p for p in _smaller_plans(plan, seconds) if cost_of(p) <= 0.85 * remaining]
            if not smaller:
                raise VideoAbandoned(
                    f"360° video abandoned after a test frame: rendering it would take about {cost:.0f} s at the "
                    f"measured speed "
                    f"({per_frame['normal']:.2f} s per frame), more than the {cap:.0f} s time limit "
                    "(the GPU is probably short of VRAM). The model itself is not affected."
                )
            new = smaller[0]
            notes.append(
                f"360° video reduced to {new['resolution']} px, {new['frames']} frames"
                f"{'' if new['colour'] else ', normals only'} to fit the {cap:.0f} s time limit "
                f"(full plan estimated at {cost:.0f} s)."
            )
            plan, passes = new, pass_list(new)
            extr, intr = cameras(plan["frames"])
            rendered = {k: [] for k in passes}
        n, res = plan["frames"], plan["resolution"]
        total = n * len(passes)
        done = sum(len(v) for v in rendered.values())
        for key in passes:
            # Chunk size follows the latest measured speed (and starts small,
            # doubling), so a GPU that slows down mid-video (VRAM spill) is
            # noticed within about VIDEO_CHUNK_SECONDS.
            speed, step = per_frame[key], 1
            i = len(rendered[key])
            while i < n:
                step = max(1, min(VIDEO_CHUNK, 2 * step, int(VIDEO_CHUNK_SECONDS / max(speed, 1e-3))))
                frames = render(key, extr[i:i + step], intr[i:i + step], res)
                rendered[key] += frames
                i += len(frames) or step
                done += len(frames)
                speed = timing["render"] / max(len(frames), 1)
                check(done, total)
    except VideoAbandoned as e:
        notes.append(str(e))
        print(f"WARNING: {e}", flush=True)
        return False
    finally:
        free_cuda()
    if "color" in passes and "normal" in passes:
        frames = [np.concatenate([c, m], axis=1) for c, m in zip(rendered["color"], rendered["normal"])]
    else:
        frames = rendered[passes[0]]
    imageio.mimsave(video_path, frames, fps=plan["fps"])
    if opts.get("gif"):
        try:
            write_gif(os.path.splitext(video_path)[0] + ".gif", frames, plan["fps"])
        except Exception as e:  # the MP4 is still there
            notes.append(f"360° GIF could not be written: {type(e).__name__}: {e}")
    return True


class TurntableJob:
    """A 360° video rendered AFTER the meshes have been exported.

    generate_trellis_mesh() captures the decoded mesh and Gaussians into
    system RAM (capture_*), so neither holds VRAM during hole filling and
    texture baking; render() moves them back to the GPU, renders the
    turntable (render_turntable: VRAM check, probe, time cap) and drops
    them again whatever happens.
    """

    def __init__(self, video_path: str, seconds: float = VIDEO_SECONDS, options: Optional[dict] = None):
        self.video_path = video_path
        self.seconds = check_video_seconds(seconds)
        self.options = options or check_video_options()
        self.mesh = None
        self.gaussian = None
        self.notes: list = []

    @property
    def gif_path(self) -> str:
        return os.path.splitext(self.video_path)[0] + ".gif"

    @property
    def ready(self) -> bool:
        return self.mesh is not None

    def capture_mesh(self, mesh_result):
        self.mesh = to_device(mesh_result, "cpu")
        return self.mesh

    def capture_gaussian(self, gaussian):
        self.gaussian = to_device(gaussian, "cpu")

    def discard(self) -> None:
        self.mesh = self.gaussian = None

    def render(self, notes: Optional[list] = None, time_cap: Optional[float] = None, should_stop=None) -> bool:
        notes = self.notes if notes is None else notes
        if not self.ready:
            notes.append("360° video: nothing to render (generation did not finish).")
            return False
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mesh, gaussian = self.mesh, self.gaussian
        self.discard()
        try:
            to_device(mesh, device)
            to_device(gaussian, device)
            return render_turntable(mesh, gaussian, self.video_path, notes, time_cap=time_cap,
                                    seconds=self.seconds, should_stop=should_stop, options=self.options)
        except Exception as e:  # the mesh is still worth having
            print(f"WARNING: 360° preview video failed: {type(e).__name__}: {e}", flush=True)
            notes.append(f"360° video failed: {type(e).__name__}: {e}")
            if os.path.exists(self.video_path):
                os.remove(self.video_path)
            return False
        finally:
            mesh = gaussian = None
            free_cuda()


MAX_IMAGES = 8  # views sent to TRELLIS (views.MAX_VIEWS); beyond ~8 the gains are small
# Simplify = fraction of TRELLIS's faces removed before hole filling (pyvista
# decimate). 0.95 is TRELLIS's default; 0.5 keeps half (~10x the faces of 0.95).
SIMPLIFY_RANGE = (0.5, 0.98)


def check_simplify(value) -> float:
    lo, hi = SIMPLIFY_RANGE
    v = float(value)
    if not lo <= v <= hi:
        raise ValueError(f"Simplify must be between {lo} and {hi}, got {v}.")
    return v


# CAD quad OBJ / .3dm source: TRELLIS's mesh with fewer faces removed than the
# print mesh (Simplify 0.95 keeps 1 face in 20 and rounds panel edges and folds;
# 0.8 keeps 1 in 5). Only made when quads are exported. QF_CAD_SIMPLIFY overrides
# (a value >= Simplify turns it off: quads then come from the print mesh).
CAD_SIMPLIFY = float(os.environ.get("QF_CAD_SIMPLIFY", "0.8"))


def _cad_source(vertices, faces, ratio: float, timer: StageTimer):
    """Y-up trimesh of the less simplified, hole-filled TRELLIS mesh (None on failure)."""
    from trellis.utils import postprocessing_utils as pu

    try:
        with timer.stage("CAD source mesh", 0.56):
            cv, cf_ = pu.postprocess_mesh(
                vertices.copy(), faces.copy(),
                simplify=ratio > 0, simplify_ratio=ratio, fill_holes=True,
                fill_holes_max_hole_size=0.04,
                fill_holes_max_hole_nbe=int(250 * np.sqrt(1 - ratio)),
                fill_holes_resolution=1024, fill_holes_num_views=1000,
                debug=False, verbose=False,
            )
        print(f"[stage] CAD source mesh: {len(cv):,} vertices, {len(cf_):,} faces", flush=True)
        return _untextured_trimesh(cv, cf_)
    except Exception as e:  # never lose the main export over the optional CAD source
        print(f"[cad] less simplified CAD source skipped ({type(e).__name__}: {e})", flush=True)
        timer.notes.append("CAD quads made from the print mesh (the less simplified source failed).")
        return None
    finally:
        free_cuda()


def _finish_own_video(mesh, job: Optional[TurntableJob], timer: StageTimer):
    """generate_trellis_mesh(video_path=...): render the video now, at the end."""
    if job is not None:
        free_cuda()
        with timer.stage("Render 360° video", 0.86):
            job.render(timer.notes)
    return mesh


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
    video_job: Optional[TurntableJob] = None,
    cad_simplify: Optional[float] = None,
) -> "trimesh.Trimesh":
    """Run TRELLIS and build the (textured) Y-up mesh.

    cad_simplify: also post-process a less simplified copy (this fraction of faces
    removed, below 'simplify') for the CAD quad OBJ / .3dm, kept as
    mesh.metadata["cad_source"] (Y-up like the mesh); skipped if it fails.

    image is one image or a list of 1-8 views of the same object. One image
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

    video_job: a TurntableJob; the decoded mesh (and the Gaussians once
    the texture views are rendered) are kept in system RAM for it and the
    caller renders the video later, after exporting the meshes
    (processor.run_generation / finish_video).
    video_path: older one-call form: a 360-degree turntable MP4 is written
    there at the end of this function (stage 'Render 360° video', after
    the texture bake, so only the cached TRELLIS models are on the GPU;
    see render_turntable: VRAM check, probe, time cap, reasons in
    timer.notes). For texture mode 'none' the Gaussians are not decoded
    and the video shows mesh normals only. A failure to render or encode
    the video is reported as a note and never stops the mesh generation;
    check os.path.isfile(video_path).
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
    own_job = None
    if video_job is None and video_path:
        video_job = own_job = TurntableJob(video_path, video_seconds)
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
            # Room for the decoder: the flow models are done (moved to system RAM, back
            # on the next run) and the sampler's cached blocks go back to the driver.
            # With reserved VRAM above the card's size the Windows driver spills to
            # shared system memory and decode slows ~30x (107.8 s vs 3.4 s, 12 GB card).
            _offload_samplers(pipe)
            with timer.stage("Decode", 0.5):
                # No Gaussians needed without a texture: skip that decoder.
                formats = ["mesh"] if texture_mode == "none" else ["mesh", "gaussian"]
                outputs = pipe.decode_slat(slat, formats)
            slat = None
            mesh_result = outputs["mesh"][0]
            gaussian = outputs["gaussian"][0] if "gaussian" in outputs else None
            outputs = None

            if video_job is not None:
                # Kept in system RAM for the video, rendered after the exports.
                mesh_result = video_job.capture_mesh(mesh_result)
            free_cuda()

        cad_source = None
        with timer.stage("Simplify + fill holes", 0.55):
            vertices = mesh_result.vertices.cpu().numpy()
            faces = mesh_result.faces.cpu().numpy()
            mesh_result = None
            if cad_simplify is not None and 0 <= float(cad_simplify) < simplify:
                cad_source = _cad_source(vertices, faces, float(cad_simplify), timer)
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
            result = _untextured_trimesh(vertices, faces)
            if cad_source is not None:
                result.metadata["cad_source"] = cad_source
            return _finish_own_video(result, own_job, timer)

        with timer.stage("UV unwrap", 0.65, kind="cpu"):
            vertices, faces, uvs = pu.parametrize_mesh(vertices, faces)

        with timer.stage("Render 100 views", 0.7):
            observations, extrinsics, intrinsics = pu.render_multiview(gaussian, resolution=1024, nviews=100)
        if video_job is not None:
            video_job.capture_gaussian(gaussian)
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
        result = _textured_trimesh(vertices, faces, uvs, texture)
        texture = None
        if cad_source is not None:
            result.metadata["cad_source"] = cad_source
        return _finish_own_video(result, own_job, timer)
    except BaseException:
        if own_job is not None:
            own_job.discard()
        raise
    finally:
        # Also on errors: nothing from this run may stay on the GPU.
        cond = coords = slat = outputs = gaussian = mesh_result = None
        observations = extrinsics = intrinsics = None
        free_cuda()
