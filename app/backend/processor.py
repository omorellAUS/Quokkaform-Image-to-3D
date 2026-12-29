"""
Image preprocessing, mesh generation (TRELLIS), and export helpers.
"""

import os
import re
import shutil
import tempfile
import traceback
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import trimesh
from PIL import Image

from . import background, cleanup as ai_cleanup, scale as scaling, selection as sam, views
from .background import DEFAULT_BG_MODEL, DEFAULT_TOLERANCE, check_bg_model
from .exporter import export_meshes
from .model import (CAD_SIMPLIFY, MAX_IMAGES, VIDEO_SECONDS, TurntableJob, check_video_options, check_video_seconds,
                    generate_trellis_mesh)
from .runtime import StageTimer, free_cuda


def _has_transparency(image: Image.Image) -> bool:
    """True if the image has an alpha channel that is not fully opaque."""
    if image.mode != "RGBA":
        return False
    alpha_min, _ = image.getchannel("A").getextrema()
    return alpha_min < 255


def check_tolerance(tolerance) -> float:
    t = float(DEFAULT_TOLERANCE if tolerance is None else tolerance)
    if not 0 <= t <= 100:
        raise ValueError(f"Background tolerance must be 0-100, got {tolerance}.")
    return t


def _clean_note(st: dict, remove_enclosed: bool) -> str:
    note = ", mask cleaned"
    if remove_enclosed:
        n = st.get("enclosed_regions", 0)
        note += f", {n} enclosed background region(s) removed"
        if n:
            note += f" ({st.get('enclosed_pixels', 0):,} px)"
    return note


def _selections_for(images: list, selections) -> list:
    sel = list(selections or [])
    if len(sel) > len(images):
        raise ValueError(f"{len(sel)} selections for {len(images)} image(s).")
    return sel + [None] * (len(images) - len(sel))


def pick_inputs(images: list, sels: list, quality_preset: Optional[str]):
    """Quality preset -> (images, selections, note, views meta) with at most MAX_IMAGES views.

    quality_preset None keeps the images as they are (1 to MAX_IMAGES)."""
    k = len(images)
    if quality_preset is None:
        if not 1 <= k <= MAX_IMAGES:
            raise ValueError(f"Use 1 to {MAX_IMAGES} images, got {k}.")
        return images, sels, "", None
    idx, note = views.select_for_preset(images, quality_preset)
    meta = dict(preset=views.check_preset(quality_preset), picked=[i + 1 for i in idx], of=k)
    return [images[i] for i in idx], [sels[i] for i in idx], note, meta


def preprocess_with_note(
    input_image: Image.Image,
    remove_bg: bool = True,
    bg_model: str = DEFAULT_BG_MODEL,
    clean_mask: bool = True,
    remove_enclosed: bool = True,
    bg_tolerance: float = DEFAULT_TOLERANCE,
    selection: Optional[dict] = None,
    auto_select: bool = False,
    keep: Optional[dict] = None,
    cleanup: Optional[dict] = None,
) -> Tuple[Image.Image, str]:
    """Return (the exact image that will be fed to TRELLIS, one-line note).

    keep: optional dict that receives the ORIGINAL photo at working
    resolution ('photo_rgb', HxWx3 uint8) and the object mask on it
    ('alpha', HxW uint8) whenever a mask was made from the photo (automatic
    removal or a selection). The turntable scale reference measures those
    (scale.measure_photo), since the cut-out no longer shows the turntable.
    With cleanup it also gets 'before' (the framed image without cleanup).

    cleanup: AI Cleanup options (cleanup.options(); None = off): colour,
    shadow lift and edge feathering on the cut-out, after the mask is made
    (the turntable is measured on the untouched photo) and before framing.

    - selection (Select object, SAM 2): {"mask": bool array at working
      resolution} from the UI, or {"points": [(x, y, 1|0)], "box": ...} in
      original-photo pixels (API), turned into a mask with SAM 2 here. The
      mask replaces automatic background removal (and a PNG's own alpha),
      then goes through the same clean-up (if clean_mask) and framing.

    - auto_select=True (and no selection): after the automatic removal,
      selection.auto_select looks for a hand / sleeve / other parts in that
      mask and, if found, cuts the object with SAM 2 instead (see there).

    - remove_bg=True and no transparency: rembg with bg_model, then (if
      clean_mask) background.clean_alpha: soft alpha thresholded and, if
      remove_enclosed, enclosed backdrop-coloured regions made transparent
      (bg_tolerance = RGB distance). Then framed like TRELLIS
      preprocess_image: crop, 518x518, premultiplied on black.
    - The image already has a transparent background (pre-cut PNG): that
      alpha is used unchanged (no rembg, no clean-up) and framed.
    - remove_bg=False otherwise: the image is used as-is (RGB).

    If background removal or framing fails (e.g. model download error,
    empty mask) a warning and traceback are printed and the original RGB
    image is used.
    """
    bg_model = check_bg_model(bg_model)
    bg_tolerance = check_tolerance(bg_tolerance)
    image = input_image
    if image.mode in ("LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        image = image.convert("RGBA")

    try:
        if selection:
            mask = selection.get("mask")
            pts = selection.get("points") or []
            if mask is None:
                mask, _ = sam.predict_mask(image, pts, selection.get("box"))
            work = background.working_image(image)
            if mask is None or mask.shape != (work.height, work.width):
                raise ValueError("the object selection does not match this photo (photo changed?)")
            if not mask.any():
                raise ValueError("the object selection is empty")
            rgb = np.asarray(work)
            alpha = mask.astype(np.uint8) * 255
            n_keep = sum(1 for p in pts if int(p[2]) == 1)
            note = f"selected object (SAM 2: {n_keep} keep, {len(pts) - n_keep} remove point(s)"
            note += ", box)" if selection.get("box") is not None else ")"
            if clean_mask:
                alpha, st = background.clean_alpha(
                    rgb, alpha, remove_enclosed=remove_enclosed, tolerance=bg_tolerance
                )
                note += _clean_note(st, remove_enclosed)
            rgba = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
            _keep(keep, rgb, alpha)
            return _frame(rgba, note, cleanup, keep)
        if _has_transparency(image):
            return _frame(image, "own transparency used (no background removal)", cleanup, keep)
        if remove_bg:
            rgba, st = background.cutout(
                image, bg_model, clean=clean_mask,
                remove_enclosed=remove_enclosed, tolerance=bg_tolerance,
            )
            note = f"background: {bg_model}"
            if clean_mask:
                note += _clean_note(st, remove_enclosed)
            if auto_select:
                fg = np.asarray(rgba)[..., 3] >= 128
                try:
                    sel, anote = sam.auto_select(image, bg_model, fg=fg)
                except ImportError:
                    raise
                except Exception as e:  # never lose the automatic cutout over this
                    traceback.print_exc()
                    sel, anote = None, f"failed ({e}), automatic background removal used"
                if sel is not None:
                    p, snote = preprocess_with_note(
                        image, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance, sel, keep=keep,
                        cleanup=cleanup,
                    )
                    # "selected object (SAM 2: ...)" -> the auto-select note + the clean-up part
                    return p, anote + re.sub(r"^selected object \(SAM 2: .*?point\(s\)(, box)?\)", "", snote)
                note += f"; auto-select: {anote}"
            arr = np.asarray(rgba)
            _keep(keep, arr[..., :3], arr[..., 3])
            return _frame(rgba, note, cleanup, keep)
    except ImportError:
        raise
    except Exception as e:
        print(
            f"WARNING: preprocessing (background removal/cropping) failed: {e}\n"
            "WARNING: continuing with the ORIGINAL image - background NOT removed "
            "and object NOT re-framed. Mesh quality may be poor."
        )
        traceback.print_exc()
        return image.convert("RGB"), f"WARNING: background removal failed ({e}); original image used"

    return image.convert("RGB"), "background kept (removal off)"


def _frame(rgba: Image.Image, note: str, cleanup: Optional[dict], keep: Optional[dict]) -> Tuple[Image.Image, str]:
    """AI Cleanup (if on) on the cut-out, then TRELLIS framing."""
    if cleanup:
        arr = np.asarray(rgba.convert("RGBA"))
        if keep is not None:
            keep["before"] = background.frame_for_trellis(rgba)
        rgb, alpha, cnote = ai_cleanup.apply(arr[..., :3], arr[..., 3], cleanup)
        rgba = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
        if cnote:
            note += "; " + cnote
    return background.frame_for_trellis(rgba), note


def _keep(keep: Optional[dict], rgb, alpha) -> None:
    if keep is not None:
        keep["photo_rgb"], keep["alpha"] = np.ascontiguousarray(rgb), np.ascontiguousarray(alpha)


def preprocess(input_image: Image.Image, remove_bg: bool = True, **kwargs) -> Image.Image:
    """preprocess_with_note() without the note."""
    return preprocess_with_note(input_image, remove_bg, **kwargs)[0]


def preview_cutout(
    input_image: Union[Image.Image, Sequence[Image.Image]],
    remove_bg: bool = True,
    bg_model: str = DEFAULT_BG_MODEL,
    clean_mask: bool = True,
    remove_enclosed: bool = True,
    bg_tolerance: float = DEFAULT_TOLERANCE,
    selections: Optional[Sequence[Optional[dict]]] = None,
    auto_select: bool = False,
    quality_preset: Optional[str] = None,
) -> Tuple[List[Image.Image], str]:
    """The image(s) TRELLIS would get, without loading TRELLIS.

    selections: one entry per image (None = automatic), see
    preprocess_with_note. SAM 2 stays loaded (the user is still selecting).
    quality_preset: pick the views first, as run_generation does.
    """
    images = [input_image] if isinstance(input_image, Image.Image) else list(input_image)
    sels = _selections_for(images, selections)
    images, sels, vnote, vmeta = pick_inputs(images, sels, quality_preset)
    timer = StageTimer()
    out, notes = [], []
    with timer.stage("Preview cutout", 0.0, kind="cpu"):
        for i, (im, sel) in enumerate(zip(images, sels), 1):
            p, note = preprocess_with_note(
                im, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance, sel, auto_select
            )
            out.append(p)
            notes.append(f"Image {i}: {note}" if len(images) > 1 else note)
    if len(out) > 1:
        kept = views.distinct_views(out)
        original = [i - 1 for i in vmeta["picked"]] if vmeta else None
        duplicate_note = views.duplicate_view_note(len(out), kept, original)
        if duplicate_note:
            notes.insert(0, duplicate_note)
    if vnote:
        notes.insert(0, vnote)
    return out, "\n".join(notes) + "\n" + timer.summary(vram=False)


def preview_cleanup(
    input_image: Union[Image.Image, Sequence[Image.Image]],
    cleanup: Optional[dict],
    remove_bg: bool = True,
    bg_model: str = DEFAULT_BG_MODEL,
    clean_mask: bool = True,
    remove_enclosed: bool = True,
    bg_tolerance: float = DEFAULT_TOLERANCE,
    selections: Optional[Sequence[Optional[dict]]] = None,
    auto_select: bool = False,
    quality_preset: Optional[str] = None,
) -> Tuple[List[Tuple[Image.Image, str]], str]:
    """Before / after pairs of AI Cleanup ([(image, caption)], info), without TRELLIS."""
    images = [input_image] if isinstance(input_image, Image.Image) else list(input_image)
    sels = _selections_for(images, selections)
    images, sels, _, _ = pick_inputs(images, sels, quality_preset)
    cleanup = cleanup or ai_cleanup.options(True)
    out, notes = [], []
    for i, (im, sel) in enumerate(zip(images, sels), 1):
        keep: dict = {}
        after, note = preprocess_with_note(im, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance, sel,
                                           auto_select, keep=keep, cleanup=cleanup)
        out += [(keep.get("before", after), f"Photo {i} before"), (after, f"Photo {i} after")]
        notes.append(f"Photo {i}: {note}")
    return out, "\n".join(notes)


def remove_small_components(
    mesh: trimesh.Trimesh, min_face_fraction: float = 0.015
) -> trimesh.Trimesh:
    """Remove disconnected pieces with fewer than min_face_fraction of all faces.

    Connectivity is computed on vertex *positions*: textured meshes from
    TRELLIS have vertices duplicated along UV seams, so index-based
    splitting would treat every UV chart as a separate piece. Faces are
    masked in place (update_faces) so UVs / texture / material are kept.
    """
    if len(mesh.faces) == 0:
        return mesh

    geom = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    geom.merge_vertices(merge_tex=True, merge_norm=True)
    labels = trimesh.graph.connected_component_labels(
        geom.face_adjacency, node_count=len(geom.faces)
    )
    counts = np.bincount(labels)
    if len(counts) <= 1:
        return mesh

    keep_labels = counts >= max(1, min_face_fraction * len(mesh.faces))
    if not keep_labels.any():  # never delete everything
        keep_labels[np.argmax(counts)] = True
    face_mask = keep_labels[labels]
    if face_mask.all():
        return mesh

    print(
        f"Removed {int((~keep_labels).sum())} small fragment(s) "
        f"({int((~face_mask).sum())} faces); kept {int(keep_labels.sum())} part(s)."
    )
    mesh.update_faces(face_mask)
    mesh.remove_unreferenced_vertices()
    return mesh


def generate_mesh(
    image: Union[Image.Image, Sequence[Image.Image]],
    seed: int = 42,
    simplify: float = 0.95,
    texture_size: int = 1024,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
    timer: Optional[StageTimer] = None,
    texture_mode: str = "fast",
    multi_image_mode: str = "stochastic",
    video_path: Optional[str] = None,
    video_seconds: float = VIDEO_SECONDS,
    video_job: Optional[TurntableJob] = None,
    cad_simplify: Optional[float] = None,
) -> trimesh.Trimesh:
    """Run TRELLIS on already preprocessed image(s) and clean up the mesh.

    video_path / video_job: optional 360-degree turntable MP4 (see generate_trellis_mesh).
    """
    timer = timer or StageTimer()
    mesh = generate_trellis_mesh(
        image,
        seed=seed,
        simplify=simplify,
        texture_size=texture_size,
        preprocess_image=False,
        sparse_structure_sampler_params=sparse_structure_sampler_params,
        slat_sampler_params=slat_sampler_params,
        timer=timer,
        texture_mode=texture_mode,
        multi_image_mode=multi_image_mode,
        video_path=video_path,
        video_seconds=video_seconds,
        video_job=video_job,
        cad_simplify=cad_simplify,
    )
    cad_source = mesh.metadata.pop("cad_source", None)

    with timer.stage("Clean-up", 0.88, kind="cpu"):
        mesh = mesh.copy()
        mesh.remove_unreferenced_vertices()

        if hasattr(mesh, "remove_degenerate_faces"):
            mesh.remove_degenerate_faces()
        elif hasattr(mesh, "nondegenerate_faces"):
            mesh.update_faces(mesh.nondegenerate_faces())

        # Drop only tiny disconnected fragments; keep legit multi-part objects.
        mesh = remove_small_components(mesh)

        mesh.fix_normals()
    if cad_source is not None:
        mesh.metadata["cad_source"] = cad_source   # exporter: CAD quads from this mesh
    return mesh


@dataclass
class RunResult:
    """One generation, before (and after) its optional 360° video.

    run_generation() fills everything but the video; finish_video() then
    renders it, so the UI can hand out the meshes first.
    """
    processed: List[Image.Image]
    paths: dict
    info: str                       # input notes + export info + timings (without the video)
    raw_path: str
    timer: StageTimer
    single: bool = True             # one image given (not a list)
    video_job: Optional[TurntableJob] = None
    video_seconds: float = VIDEO_SECONDS
    video_info: str = ""           # filled by finish_video
    extra: dict = field(default_factory=dict)

    @property
    def processed_out(self):
        return self.processed[0] if self.single else self.processed

    @property
    def full_info(self) -> str:
        return self.info + (("\n" + self.video_info) if self.video_info else "")


def run_generation(
    input_image: Union[Image.Image, Sequence[Image.Image]],
    remove_bg: bool = True,
    formats: Tuple[str, ...] = ("glb", "obj", "stl", "ply"),
    seed: int = 42,
    simplify: float = 0.95,
    texture_size: int = 1024,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
    target_size_mm: Optional[float] = 100.0,
    size_axis: str = "longest",
    target_faces: Optional[int] = 0,
    quad_faces: Optional[int] = 0,
    progress: Optional[Callable] = None,
    texture_mode: str = "fast",
    flatten: bool = False,
    cut_mm: Optional[float] = 1.0,
    multi_image_mode: str = "stochastic",
    bg_model: str = DEFAULT_BG_MODEL,
    clean_mask: bool = True,
    remove_enclosed: bool = True,
    bg_tolerance: float = DEFAULT_TOLERANCE,
    render_video: bool = False,
    selections: Optional[Sequence[Optional[dict]]] = None,
    video_seconds: float = VIDEO_SECONDS,
    should_stop: Optional[Callable[[], bool]] = None,
    auto_select: bool = False,
    scale_mode: str = "measure",
    turntable_mm: Optional[float] = 0.0,
    known_height_mm: Optional[float] = 0.0,
    quality_preset: Optional[str] = None,
    cleanup: Optional[dict] = None,
    video_options: Optional[dict] = None,
    cad_options: Optional[dict] = None,
) -> RunResult:
    """Preprocess, TRELLIS, exports; the 360° video (if asked for) is left
    pending in result.video_job for finish_video(). See generate_and_export.

    should_stop: optional callable checked at every stage start; True
    raises runtime.Cancelled (batch cancel).

    Known scale (see scale.py): scale_mode 'measure' uses target_size_mm on
    size_axis; 'turntable' measures the turntable (turntable_mm diameter) in
    the original photo(s) after background removal and BEFORE TRELLIS runs,
    so a photo without a detectable disc fails fast (scale.ScaleError) unless
    known_height_mm is given (which then sets the scale; the estimate is a
    cross-check). result.extra['scale'] holds the plan and pixel
    measurements, result.extra['extents_mm'] the exported size.

    quality_preset ('draft' / 'standard' / 'high', views.py): with more
    photos than the preset allows (up to views.MAX_INPUT_IMAGES), the
    sharpest, most different ones are picked; None = use the 1-8 images
    as given. result.extra['views'] records the choice.

    cleanup: AI Cleanup options for every image (see preprocess_with_note).
    video_options: turntable export (model.check_video_options: resolution,
    background colour, render mode, GIF); None = the defaults.
    """
    scale_mode = scaling.check_scale_mode(scale_mode)
    bg_model = check_bg_model(bg_model)
    bg_tolerance = check_tolerance(bg_tolerance)
    video_seconds = check_video_seconds(video_seconds)
    images = [input_image] if isinstance(input_image, Image.Image) else list(input_image)
    sels = _selections_for(images, selections)
    images, sels, views_note, views_meta = pick_inputs(images, sels, quality_preset)
    sam.release()
    timer = StageTimer(progress, should_stop=should_stop)
    label = "Preprocess" if len(images) == 1 else f"Preprocess ({len(images)} images)"
    keeps = [{} for _ in images]
    with timer.stage(label, 0.0, kind="cpu"):
        results = [
            preprocess_with_note(im, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance, sel, auto_select,
                                 keep=kp, cleanup=cleanup)
            for im, sel, kp in zip(images, sels, keeps)
        ]
        sam.release()
        # Free the background model's RAM (~6 GB for BiRefNet on the CPU)
        # before TRELLIS runs; it reloads in a few seconds next time.
        background.release_session()
    processed = [r[0] for r in results]
    notes = [r[1] for r in results]
    measures = []
    if scale_mode == "turntable":
        with timer.stage("Measure turntable", 0.04, kind="cpu"):
            measures = [scaling.measure_photo(k["photo_rgb"], k["alpha"]) if "alpha" in k else None for k in keeps]
    plan = scaling.resolve(scale_mode, target_size_mm, size_axis, turntable_mm, known_height_mm, measures)
    keeps = None
    job = None
    if render_video:
        job = TurntableJob(os.path.join(tempfile.mkdtemp(prefix="video_"), "turntable.mp4"), video_seconds,
                           video_options or check_video_options())
    from . import llm_assist as _llm_assist, model as _model_mod
    _vram_unloaded = _llm_assist.prepare_vram_for_trellis()
    kept_views = views.distinct_views(processed) if len(processed) > 1 else list(range(len(processed)))
    generation_images = [processed[i] for i in kept_views]
    original_indices = [i - 1 for i in views_meta["picked"]] if views_meta else None
    duplicate_note = views.duplicate_view_note(len(processed), kept_views, original_indices)
    flat_warning = ""
    try:
        mesh = generate_mesh(
            generation_images if len(generation_images) > 1 else generation_images[0],
            seed=seed,
            simplify=simplify,
            texture_size=texture_size,
            sparse_structure_sampler_params=sparse_structure_sampler_params,
            slat_sampler_params=slat_sampler_params,
            timer=timer,
            texture_mode=texture_mode,
            multi_image_mode=multi_image_mode,
            video_job=job,
            video_seconds=video_seconds,
            cad_simplify=CAD_SIMPLIFY if quad_faces and int(quad_faces) > 0 else None,
        )
        if len(images) > 1:
            flat_warning = views.flat_multi_image_warning(mesh)
        with timer.stage("Exports", 0.92, kind="cpu"):
            raw_path = save_raw_mesh(mesh)
            stats: dict = {}
            paths, info = export_meshes(
                mesh,
                list(formats),
                target_size_mm=plan.target_size_mm,
                size_axis=plan.size_axis,
                target_faces=target_faces,
                quad_faces=quad_faces,
                cad_options=cad_options,
                flatten=flatten,
                cut_mm=cut_mm,
                stats=stats,
            )
        mesh = None
    except BaseException:
        if job is not None:
            job.discard()
        raise
    if len(images) > 1:
        notes = [f"Input: {len(images)} images, multi-image mode '{multi_image_mode}' (experimental)"] + [
            f"Image {i}: {n}" for i, n in enumerate(notes, 1)
        ]
    if duplicate_note:
        if len(generation_images) == 1:
            notes[0] = f"Input: {len(images)} images, generated as a single image"
        notes.insert(1, duplicate_note)
    if flat_warning:
        notes.insert(0, flat_warning)
    if views_note:
        notes.insert(0, views_note)
    scale_text = plan.text + "\n" + scaling.bbox_text(stats["extents_mm"], stats["scaled"])
    info = "\n".join(notes) + "\n" + scale_text + "\n" + info + "\n" + timer.summary()
    extra = dict(scale=dict(plan.meta, target_size_mm=plan.target_size_mm, size_axis=plan.size_axis,
                            warning=plan.warning or None),
                 extents_mm=stats["extents_mm"], scale_text=scale_text)
    if views_meta:
        extra["views"] = views_meta
    if duplicate_note:
        extra["duplicate_views"] = {
            "selected": len(images),
            "used": [(original_indices[i] if original_indices is not None else i) + 1 for i in kept_views],
            "mode": "single" if len(generation_images) == 1 else multi_image_mode,
        }
    if flat_warning:
        extra["flat_multi_image_warning"] = flat_warning
    if cleanup:
        extra["cleanup"] = dict(cleanup)
    if stats.get("cad_quads"):
        extra["cad_quads"] = {k: v for k, v in stats["cad_quads"].items() if k != "extents"}
    if stats.get("stages"):
        extra["stages"] = stats["stages"]
    extra["attn_backend"] = _model_mod.ATTN_BACKEND
    try:
        import torch as _torch
        extra["peak_vram_mb"] = round(_torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if _torch.cuda.is_available() else None
    except Exception:
        extra["peak_vram_mb"] = None
    if _vram_unloaded is not None:
        extra["vram_unloaded"] = _vram_unloaded
    return RunResult(
        processed=processed, paths=paths, info=info, raw_path=raw_path, timer=timer,
        single=isinstance(input_image, Image.Image), video_job=job, video_seconds=video_seconds,
        extra=extra,
    )


def finish_video(result: RunResult, progress: Optional[Callable] = None,
                 should_stop: Optional[Callable[[], bool]] = None) -> Optional[str]:
    """Render the pending 360° video of run_generation(); its path or None.

    Sets result.video_info (shown under the export info) and
    result.paths['video'] when written. Never raises for a video problem.
    """
    job = result.video_job
    if job is None:
        return None
    result.video_job = None
    timer = StageTimer(progress, should_stop=None)
    notes: List[str] = []
    try:
        with timer.stage("Render 360° video", 0.95):
            ok = job.render(notes, should_stop=should_stop)
    finally:
        job.discard()
        free_cuda()
    lines = []
    if ok and os.path.isfile(job.video_path):
        result.paths["video"] = job.video_path
        o = job.options
        lines.append(f"360° preview video: turntable.mp4 ({result.video_seconds:g} s, one rotation); "
                     f"{o['resolution']} px, {o['mode']}, background #{''.join(f'{c:02x}' for c in o['bg'])}")
        if os.path.isfile(job.gif_path):
            result.paths["video_gif"] = job.gif_path
            lines.append("360° turntable GIF: turntable.gif")
    else:
        lines.append("WARNING: no 360° preview video (see the notes below / the console); the model is fine.")
    name, dt, _ = timer.stages[-1]
    lines.append(f"Timings: {name} {dt:.1f} s")
    lines += [f"Note: {n}" for n in notes]
    result.video_info = "\n".join(lines)
    return result.paths.get("video")


def generate_and_export(
    input_image: Union[Image.Image, Sequence[Image.Image]],
    remove_bg: bool = True,
    formats: Tuple[str, ...] = ("glb", "obj", "stl", "ply"),
    seed: int = 42,
    simplify: float = 0.95,
    texture_size: int = 1024,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
    target_size_mm: Optional[float] = 100.0,
    size_axis: str = "longest",
    target_faces: Optional[int] = 0,
    quad_faces: Optional[int] = 0,
    progress: Optional[Callable] = None,
    texture_mode: str = "fast",
    flatten: bool = False,
    cut_mm: Optional[float] = 1.0,
    multi_image_mode: str = "stochastic",
    bg_model: str = DEFAULT_BG_MODEL,
    clean_mask: bool = True,
    remove_enclosed: bool = True,
    bg_tolerance: float = DEFAULT_TOLERANCE,
    render_video: bool = False,
    selections: Optional[Sequence[Optional[dict]]] = None,
    video_seconds: float = VIDEO_SECONDS,
    auto_select: bool = False,
    cad_options: Optional[dict] = None,
) -> Tuple[Union[Image.Image, List[Image.Image]], dict, str, str]:
    """Image(s) -> (image(s) fed to TRELLIS, {format: path}, info text, raw mesh path).

    input_image is one image or a list of 1-8 views of the same object
    (several views use TRELLIS multi-image conditioning, multi_image_mode
    'stochastic' or 'multidiffusion'). The first return value is a list
    when a list was given. Background removal applies to every image.

    The raw TRELLIS mesh is saved as raw.glb so export_from_raw() can
    re-export it at another size/triangle count without running TRELLIS.
    The info text ends with per-stage timings and peak VRAM; progress is an
    optional callable(fraction, description) told about each stage.

    bg_model / clean_mask / remove_enclosed / bg_tolerance: see
    preprocess_with_note. render_video=True adds paths['video'], a
    360-degree turntable MP4 rendered AFTER the meshes are exported
    (missing if the render failed or ran out of time; the info text then
    says so). selections: per-image Select-object (SAM 2) masks or
    prompts, see preprocess_with_note.

    One-call form of run_generation() + finish_video(); the UI uses those
    two directly so the downloads appear before the video is rendered.

    VRAM order: SAM 2 (used by the selection UI) is unloaded before
    anything else, and again after preprocessing (API prompts load it),
    so it is never on the GPU while TRELLIS loads or runs.
    """
    result = run_generation(
        input_image, remove_bg=remove_bg, formats=formats, seed=seed, simplify=simplify,
        texture_size=texture_size, sparse_structure_sampler_params=sparse_structure_sampler_params,
        slat_sampler_params=slat_sampler_params, target_size_mm=target_size_mm, size_axis=size_axis,
        target_faces=target_faces, quad_faces=quad_faces, progress=progress, texture_mode=texture_mode,
        flatten=flatten, cut_mm=cut_mm, multi_image_mode=multi_image_mode, bg_model=bg_model,
        clean_mask=clean_mask, remove_enclosed=remove_enclosed, bg_tolerance=bg_tolerance,
        render_video=render_video, selections=selections, video_seconds=video_seconds,
        auto_select=auto_select, cad_options=cad_options,
    )
    finish_video(result, progress)
    return result.processed_out, result.paths, result.full_info, result.raw_path


def save_raw_mesh(mesh: trimesh.Trimesh) -> str:
    """Save the raw (Y-up, textured) TRELLIS mesh to a temp GLB."""
    path = os.path.join(tempfile.mkdtemp(prefix="raw_"), "raw.glb")
    mesh.export(path)
    return path


def export_from_raw(
    raw_path: str,
    formats: Tuple[str, ...] = ("glb", "obj", "stl", "ply"),
    target_size_mm: Optional[float] = 100.0,
    size_axis: str = "longest",
    target_faces: Optional[int] = 0,
    quad_faces: Optional[int] = 0,
    progress: Optional[Callable] = None,
    flatten: bool = False,
    cut_mm: Optional[float] = 1.0,
    stats: Optional[dict] = None,
    cad_options: Optional[dict] = None,
) -> Tuple[dict, str]:
    """Re-export a mesh saved by generate_and_export(); TRELLIS is not run."""
    if not raw_path or not os.path.isfile(raw_path):
        raise FileNotFoundError("No generated mesh to re-export; generate a model first.")
    timer = StageTimer(progress)
    with timer.stage("Load saved mesh", 0.0, kind="cpu"):
        mesh = trimesh.load(raw_path, force="mesh", process=False)
    with timer.stage("Exports", 0.2, kind="cpu"):
        paths, info = export_meshes(
            mesh,
            list(formats),
            target_size_mm=target_size_mm,
            size_axis=size_axis,
            target_faces=target_faces,
            quad_faces=quad_faces,
            cad_options=cad_options,
            flatten=flatten,
            cut_mm=cut_mm,
            stats=stats,
        )
    return paths, info + "\n" + timer.summary(vram=False)


def process_image(
    input_image: Union[Image.Image, Sequence[Image.Image]],
    remove_bg: bool = True,
    foreground_ratio: float = 0.85,
    mc_resolution: int = 256,
    formats: Tuple[str, ...] = ("glb", "obj", "stl", "ply"),
    seed: int = 42,
    simplify: float = 0.95,
    texture_size: int = 1024,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
    target_size_mm: Optional[float] = 100.0,
    size_axis: str = "longest",
    target_faces: Optional[int] = 0,
    texture_mode: str = "fast",
    multi_image_mode: str = "stochastic",
    flatten: bool = False,
    cut_mm: Optional[float] = 1.0,
    bg_model: str = DEFAULT_BG_MODEL,
    clean_mask: bool = True,
    remove_enclosed: bool = True,
    bg_tolerance: float = DEFAULT_TOLERANCE,
    selections: Optional[Sequence[Optional[dict]]] = None,
    auto_select: bool = False,
) -> Tuple[Union[Image.Image, List[Image.Image]], dict]:
    """Image -> (image fed to TRELLIS, {format: path}).

    foreground_ratio and mc_resolution are TripoSR-era parameters kept for
    API compatibility; TRELLIS ignores them (it crops with its own fixed
    margin and does not use marching-cubes resolution).
    """
    processed, paths, _, raw_path = generate_and_export(
        input_image,
        remove_bg=remove_bg,
        formats=formats,
        seed=seed,
        simplify=simplify,
        texture_size=texture_size,
        sparse_structure_sampler_params=sparse_structure_sampler_params,
        slat_sampler_params=slat_sampler_params,
        target_size_mm=target_size_mm,
        size_axis=size_axis,
        target_faces=target_faces,
        texture_mode=texture_mode,
        multi_image_mode=multi_image_mode,
        flatten=flatten,
        cut_mm=cut_mm,
        bg_model=bg_model,
        clean_mask=clean_mask,
        remove_enclosed=remove_enclosed,
        bg_tolerance=bg_tolerance,
        selections=selections,
        auto_select=auto_select,
    )
    # No re-export from this entry point: drop the saved raw mesh.
    shutil.rmtree(os.path.dirname(raw_path), ignore_errors=True)
    return processed, paths
