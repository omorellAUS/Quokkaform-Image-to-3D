import os
import sys
import traceback
from pathlib import Path

# Force project root onto sys.path so "app" imports work when run as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Model caches in %LOCALAPPDATA%\QuokkaForm\models (old caches still found).
# Must run before gradio / huggingface_hub / torch read these variables.
from app.backend import paths  # noqa: E402

paths.apply_env()

import gradio as gr
from PIL import Image
from app import download_models, selection_ui, ui_theme
from app.backend import batch, cleanup as ai_cleanup, envcheck, extrude2d, history, llm_assist, scale as scaling, settings_store, video_frames
from app.backend.background import BG_MODELS, DEFAULT_BG_MODEL, DEFAULT_TOLERANCE, check_bg_model
from app.backend.errors import check_image, friendly_message
from app.backend.cad_quads import DEFAULT_QUADS, QUAD_MAX, QUAD_MIN, QUAD_PRESETS
from app.backend.exporter import check_target_faces
from app.backend.model import MAX_IMAGES, MULTI_IMAGE_MODES, VIDEO_MODES, VIDEO_RESOLUTIONS, check_video_seconds
from app.backend.views import MAX_INPUT_IMAGES, PRESET_INFO, PRESETS
from app.backend.selection import SAM_DOWNLOAD_MB
from app.backend.jobs import GenerationJob, cad_options, oom_context, validate_settings
from app.backend.processor import check_tolerance, export_from_raw, preview_cleanup, preview_cutout
from app.backend.runtime import free_cuda, release_exception
from app.backend.texturing import DEFAULT_TEXTURE_MODE, TEXTURE_MODES, check_texture_mode


MAX_SEED = 2**31 - 1


_gallery_images = selection_ui._gallery_images


def _video_images(video_state, video_pick):
    """The extracted video frames the user left ticked."""
    st = video_state or {}
    frames, labels = st.get("frames") or [], st.get("labels") or []
    if not frames:
        raise gr.Error("Video: upload an MP4 / MOV walk-around clip and press 'Extract frames' first.")
    pick = set(labels if video_pick is None else video_pick)
    images = [f for f, lb in zip(frames, labels) if lb in pick]
    if not images:
        raise gr.Error("Video: every frame is unticked; tick at least one.")
    return images


def video_extract(video_file, quality_preset="standard"):
    """Video tab: sample, score and pick frames; the user can untick some."""
    path = getattr(video_file, "name", None) or (video_file.get("path") if isinstance(video_file, dict) else video_file)
    if not path:
        raise gr.Error("Upload a video first (MP4 or MOV, 10-15 s walking round the object).")
    try:
        out = video_frames.extract(str(path), quality_preset or "standard")
    except ValueError as e:
        raise gr.Error(str(e)) from None
    state = dict(frames=out["frames"], labels=out["labels"], times=out["times"], stats=out["stats"])
    gallery = [(f, lb) for f, lb in zip(out["frames"], out["labels"])]
    return state, gallery, gr.update(choices=out["labels"], value=out["labels"]), out["note"]


def video_show_picked(video_state, video_pick):
    st = video_state or {}
    pick = set(video_pick or [])
    return [(f, lb) for f, lb in zip(st.get("frames") or [], st.get("labels") or []) if lb in pick]


def _collect_images(input_mode, input_image, multi_images, video_state=None, video_pick=None):
    """Images for the chosen input mode or gr.Error (the quality preset then picks
    at most MAX_IMAGES views of a multi-image set)."""
    if input_mode == "video":
        images = _video_images(video_state, video_pick)
        labels = [f"Frame {i}" for i in range(1, len(images) + 1)]
    elif input_mode == "multi":
        images = _gallery_images(multi_images)
        if not images:
            raise gr.Error("Multiple images: upload 2 or more photos of the same object first.")
        if len(images) > MAX_INPUT_IMAGES:
            raise gr.Error(f"Too many photos: {len(images)} uploaded, the maximum is {MAX_INPUT_IMAGES}.")
        labels = [f"Photo {i}" for i in range(1, len(images) + 1)]
    else:
        if input_image is None:
            raise gr.Error("Upload an image first.")
        images, labels = [input_image], ["The image"]
    try:
        for im, label in zip(images, labels):
            check_image(im, label)
    except ValueError as e:
        raise gr.Error(str(e)) from None
    return images


def _ui_error(e: BaseException, action: str, settings=None) -> gr.Error:
    """Console traceback + plain-language gr.Error; frees what the traceback holds."""
    traceback.print_exc()
    message = friendly_message(e, action, settings)
    release_exception(e)  # the traceback would keep CUDA tensors alive
    return gr.Error(message)


def _settings_dict(**kw) -> dict:
    """UI values -> a settings_store dict (unknown keys dropped, missing ones default)."""
    return {**settings_store.DEFAULTS, **{k: v for k, v in kw.items() if k in settings_store.SCHEMA}}


def run_pipeline(
    input_image,
    input_mode,
    multi_images,
    multi_image_mode,
    remove_bg,
    seed,
    ss_steps,
    ss_cfg,
    slat_steps,
    slat_cfg,
    simplify,
    texture_size,
    texture_mode,
    target_size_mm,
    size_axis,
    target_faces,
    export_quads,
    quad_faces,
    flatten,
    cut_mm,
    bg_model=DEFAULT_BG_MODEL,
    clean_mask=True,
    remove_enclosed=True,
    bg_tolerance=DEFAULT_TOLERANCE,
    render_video=False,
    video_seconds=12,
    sel_state=None,
    run_name=None,
    output_dir=None,
    save_history=True,
    auto_select=None,
    scale_mode="measure",
    turntable_mm=0,
    known_height_mm=0,
    quality_preset="standard",
    video_state=None,
    video_pick=None,
    cleanup=False,
    cleanup_color=True,
    cleanup_shadows=True,
    cleanup_feather=True,
    feather_px=2,
    video_resolution=512,
    video_bg="#000000",
    video_mode="both",
    video_gif=False,
    quad_align=True,
    quad_feature_angle=30,
    quad_group_flat=True,
    quad_flat_angle=5,
    quad_adaptive=True,
    cad_nurbs=False,
    nurbs_tolerance=0.2,
    nurbs_spacing=5,
    hard_surface=False,
    hard_surface_strength=0.5,
    llm_rec_state=None,
    progress=gr.Progress(),
):
    if batch.active() is not None:
        raise gr.Error("A batch is running (Batch tab). Wait for it to finish or cancel it first.")
    images = _collect_images(input_mode, input_image, multi_images, video_state, video_pick)
    settings = _settings_dict(
        multi_image_mode=multi_image_mode, remove_bg=remove_bg, seed=seed, ss_steps=ss_steps, ss_cfg=ss_cfg,
        slat_steps=slat_steps, slat_cfg=slat_cfg, simplify=simplify, texture_size=texture_size,
        texture_mode=texture_mode, target_size_mm=target_size_mm, size_axis=size_axis, target_faces=target_faces,
        export_quads=export_quads, quad_faces=quad_faces, flatten=flatten, cut_mm=cut_mm, bg_model=bg_model,
        clean_mask=clean_mask, remove_enclosed=remove_enclosed, bg_tolerance=bg_tolerance,
        render_video=render_video, video_seconds=video_seconds, output_dir=output_dir or "",
        save_history=bool(save_history), auto_select=bool(auto_select),
        scale_mode=scale_mode or "measure", turntable_mm=float(turntable_mm or 0),
        known_height_mm=float(known_height_mm or 0),
        quality_preset=quality_preset or "standard",
        cleanup=bool(cleanup), cleanup_color=bool(cleanup_color), cleanup_shadows=bool(cleanup_shadows),
        cleanup_feather=bool(cleanup_feather), feather_px=int(feather_px or 0),
        video_resolution=int(video_resolution or 512), video_bg=video_bg or "#000000",
        video_mode=video_mode or "both", video_gif=bool(video_gif),
        **_cad_settings(quad_align, quad_feature_angle, quad_group_flat, quad_flat_angle, quad_adaptive,
                        cad_nurbs, nurbs_tolerance, nurbs_spacing, hard_surface, hard_surface_strength),
    )
    try:
        validate_settings(settings)
    except ValueError as e:
        raise gr.Error(str(e)) from e

    def prog(frac, desc):
        progress(frac, desc=desc)

    meta = {}
    if isinstance(llm_rec_state, dict) and llm_rec_state.get("source"):
        meta["llm_assist"] = llm_assist.Recommendation.from_dict(llm_rec_state).metadata()
    else:
        meta["llm_assist"] = {
            "source": "offline_rules",
            "provider": "offline",
            "model": "",
            "vram_unloaded": None,
            "goal": llm_assist.DEFAULT_GOAL,
            "deep_pocket_risk": "none",
            "deep_pocket_reason": "",
        }
    kind = "multi" if len(images) > 1 else "single"
    if input_mode == "video":
        kind = "video"
        meta["video"] = dict((video_state or {}).get("stats") or {},
                             frames_used=[t for t, lb in zip(video_state.get("times", []), video_state.get("labels", []))
                                          if video_pick is None or lb in video_pick])
    job = GenerationJob(images, settings, name=(run_name or "").strip() or None, save=bool(save_history),
                        output_dir=output_dir or "", kind=kind, meta=meta)
    try:
        result = job.generate(selection_ui.selections_for(images, sel_state), prog)
    except Exception as e:
        # Full traceback to the console, readable message in the UI.
        raise _ui_error(e, "Generation", oom_context(settings, len(images))) from None

    def outputs(video, info):
        gif = result.paths.get("video_gif") if video else None
        return (
            result.processed,           # Image(s) fed to TRELLIS (gallery)
            result.paths.get("glb"),    # 3D Preview
            result.paths.get("glb"),    # Download GLB
            result.paths.get("obj"),    # Download OBJ
            result.paths.get("stl"),    # Download STL
            result.paths.get("ply"),    # Download PLY
            result.paths.get("quad_obj"),  # Download quad OBJ (optional)
            info,                       # Final size / triangle counts
            result.raw_path,            # Raw mesh kept for re-export
            gr.update(interactive=True),  # Enable the re-export button
            video,                      # 360° preview video (player)
            video,                      # 360° preview video (download)
            job.folder,                 # history folder of this run (re-exports go there too)
            _scale_md(result.extra),    # Real-world size (mm) + scale notes
            result.extra.get("scale", {}).get("measures"),  # turntable pixel measurements (re-export)
            gif,                        # turntable GIF (optional)
            _regions_md(result.paths),  # CAD regions (flat / curved groups) + NURBS summary
            result.paths.get("quad_groups_glb"),  # regions preview (coloured by group)
            result.paths.get("cad_3dm"),  # NURBS .3dm (optional)
            result.paths.get("cad_step"), # B-Rep .step (optional)
        )

    if result.video_job is None:
        job.finish()
        yield outputs(None, job.info())
        return
    # Meshes first: the downloads are usable while the video renders.
    yield outputs(None, job.info(pending_video=True))
    video = job.render_video(prog)
    job.finish()
    yield outputs(video, job.info())


def _cad_settings(align, feature_angle, group_flat, flat_angle, adaptive, nurbs, tol, spacing,
                  hard_surface=False, hard_surface_strength=0.5) -> dict:
    return dict(hard_surface=bool(hard_surface), hard_surface_strength=float(
                    0.5 if hard_surface_strength is None else hard_surface_strength),
                quad_align=bool(align), quad_feature_angle=float(feature_angle or 30),
                quad_group_flat=bool(group_flat), quad_flat_angle=float(flat_angle or 5),
                quad_adaptive=bool(adaptive), cad_nurbs=bool(nurbs), nurbs_tolerance=float(tol or 0.2),
                nurbs_spacing=float(spacing or 5))


def _regions_md(paths) -> str:
    """'CAD regions' line under the regions preview: group counts from the quad OBJ."""
    obj = (paths or {}).get("quad_obj")
    if not obj or not os.path.isfile(obj):
        return ""
    groups = set()
    try:
        with open(obj) as fh:
            for line in fh:
                if line.startswith("g "):
                    groups.add(line.split(None, 1)[1].strip())
    except OSError:
        return ""
    if not groups:
        return "**CAD regions:** none (grouping off: one uniform quad mesh)"
    flat = sum(1 for g in groups if g.startswith("flat"))
    text = (f"**CAD regions: {len(groups)}** ({flat} flat, {len(groups) - flat} curved), "
            "saved as OBJ groups (g / usemtl) in model_quads.obj")
    if (paths or {}).get("cad_3dm"):
        text += "; NURBS / planar faces in model_nurbs.3dm"
    if (paths or {}).get("cad_step"):
        text += "; B-Rep surfaces in model.step"
    return text


def _scale_md(extra) -> str:
    """'Real-world size' box: the exported size in mm and how the scale was set."""
    text = (extra or {}).get("scale_text") or ""
    if not text:
        return ""
    lines = text.splitlines()
    size = [ln for ln in lines if ln.startswith("Real-world size")]
    rest = [ln for ln in lines if not ln.startswith("Real-world size")]
    out = [f"**{size[0]}**" if size else ""] + [f"- {ln}" for ln in rest]
    return "\n".join(x for x in out if x)


def _measures_from_state(state):
    out = []
    for m in state or []:
        out.append(scaling.PhotoMeasure(**m) if isinstance(m, dict) else None)
    return out


def run_preview(
    input_image, input_mode, multi_images, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance,
    sel_state=None, auto_select=None, quality_preset="standard", video_state=None, video_pick=None,
):
    """Show the image(s) TRELLIS would get (background removal + clean-up + framing), no TRELLIS."""
    images = _collect_images(input_mode, input_image, multi_images, video_state, video_pick)
    try:
        bg_model = check_bg_model(bg_model)
        bg_tolerance = check_tolerance(bg_tolerance)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    try:
        processed, info = preview_cutout(
            images, remove_bg=remove_bg, bg_model=bg_model, clean_mask=bool(clean_mask),
            remove_enclosed=bool(remove_enclosed), bg_tolerance=bg_tolerance,
            selections=selection_ui.selections_for(images, sel_state), auto_select=bool(auto_select),
            quality_preset=quality_preset or "standard",
        )
    except Exception as e:
        raise _ui_error(e, "Preview") from None
    return processed, "Preview only (TRELLIS not run)\n" + info


def run_cleanup_preview(
    input_image, input_mode, multi_images, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance,
    sel_state=None, auto_select=None, quality_preset="standard", video_state=None, video_pick=None,
    cleanup_color=True, cleanup_shadows=True, cleanup_feather=True, feather_px=2,
):
    """AI Cleanup before / after (background removal + the ticked steps), no TRELLIS."""
    images = _collect_images(input_mode, input_image, multi_images, video_state, video_pick)
    opts = ai_cleanup.options(True, cleanup_color, cleanup_shadows, cleanup_feather, feather_px)
    try:
        pairs, info = preview_cleanup(
            images, opts, remove_bg=remove_bg, bg_model=check_bg_model(bg_model), clean_mask=bool(clean_mask),
            remove_enclosed=bool(remove_enclosed), bg_tolerance=check_tolerance(bg_tolerance),
            selections=selection_ui.selections_for(images, sel_state), auto_select=bool(auto_select),
            quality_preset=quality_preset or "standard",
        )
    except Exception as e:
        raise _ui_error(e, "Cleanup preview") from None
    return pairs, info


def run_reexport(
    raw_path, target_size_mm, size_axis, target_faces, export_quads, quad_faces, flatten, cut_mm,
    run_folder=None, scale_mode="measure", turntable_mm=0, known_height_mm=0, scale_state=None,
    quad_align=True, quad_feature_angle=30, quad_group_flat=True, quad_flat_angle=5, quad_adaptive=True,
    cad_nurbs=False, nurbs_tolerance=0.2, nurbs_spacing=5, hard_surface=False, hard_surface_strength=0.5,
    progress=gr.Progress(),
):
    """Regenerate every download from the last raw mesh, without TRELLIS.

    Turntable mode reuses the pixel measurements of the generation
    (scale_state), so a corrected diameter or known height re-scales exactly."""
    if not raw_path:
        raise gr.Error("Nothing to re-export yet: click 'Generate 3D' first.")
    try:
        check_target_faces(target_faces)
        plan = scaling.resolve(scale_mode or "measure", target_size_mm, size_axis, turntable_mm, known_height_mm,
                               _measures_from_state(scale_state))
    except ValueError as e:
        raise gr.Error(str(e)) from e
    stats = {}
    try:
        paths, info = export_from_raw(
            raw_path,
            stats=stats,
            target_size_mm=plan.target_size_mm,
            size_axis=plan.size_axis,
            target_faces=int(target_faces or 0),
            quad_faces=int(quad_faces or 0) if export_quads else 0,
            cad_options=cad_options(_cad_settings(quad_align, quad_feature_angle, quad_group_flat, quad_flat_angle,
                                                  quad_adaptive, cad_nurbs, nurbs_tolerance, nurbs_spacing,
                                                  hard_surface, hard_surface_strength)),
            flatten=bool(flatten),
            cut_mm=float(cut_mm or 0),
            progress=lambda frac, desc: progress(frac, desc=desc),
        )
    except FileNotFoundError as e:
        raise gr.Error("The last generated mesh is gone (app restarted?): generate again.") from e
    except Exception as e:
        raise _ui_error(e, "Re-export") from None
    finally:
        free_cuda()
    scale_text = plan.text + "\n" + scaling.bbox_text(stats["extents_mm"], stats["scaled"])
    info = scale_text + "\n" + info
    if run_folder and os.path.isdir(run_folder):
        try:
            info += f"\nSaved to: {history.save_reexport(run_folder, paths)}"
        except OSError as e:
            info += f"\nWARNING: could not save the re-export to the outputs folder ({e})."
    return (
        paths.get("glb"),
        paths.get("glb"),
        paths.get("obj"),
        paths.get("stl"),
        paths.get("ply"),
        paths.get("quad_obj"),
        info,
        _scale_md({"scale_text": scale_text}),
        _regions_md(paths),
        paths.get("quad_groups_glb"),
        paths.get("cad_3dm"),
        paths.get("cad_step"),
    )


def _env_report():
    rows = download_models.status()
    report = envcheck.environment_report(download_models.missing_mb(rows), download_models.hf_cache_dir())
    report["models"] = rows
    return report


print(f"{ui_theme.TITLE} ({history.APP_VERSION})", flush=True)
ENV_REPORT = _env_report()
envcheck.log_report(ENV_REPORT)
for _row in ENV_REPORT["models"]:
    print(f"[models] {_row['label']}: {'downloaded' if _row['present'] else 'NOT downloaded'}", flush=True)


def _banner_text() -> str:
    """Startup problems and missing models, shown above the tabs (empty = hidden)."""
    parts = []
    errors = [t for level, t in ENV_REPORT["problems"] if level == "error"]
    if errors:
        parts.append("### ⚠️ This PC cannot generate yet\n" + "\n".join(f"- {t}" for t in errors)
                     + "\n\nSee the **Setup** tab for details.")
    missing = [r for r in ENV_REPORT["models"] if not r["present"]]
    if missing:
        gb = download_models.missing_mb(ENV_REPORT["models"]) / 1024
        parts.append(
            f"### ⬇️ Models not downloaded yet (about {gb:.1f} GB)\n"
            f"Missing: {', '.join(r['label'] for r in missing)}. Without them the first generation (or the "
            "first Select-object click) downloads them silently and looks stuck for many minutes. Open "
            "**Setup > Models** and press **Download missing models** (progress shown), or close QuokkaForm and "
            f"run {paths.download_command()}."
        )
    return "\n\n".join(parts)


def _refresh_banner():
    text = _banner_text()
    return gr.update(value=text, visible=bool(text))


def run_env_check():
    global ENV_REPORT
    ENV_REPORT = _env_report()
    envcheck.log_report(ENV_REPORT)
    return envcheck.format_report(ENV_REPORT), download_models.status_markdown(ENV_REPORT["models"]), _refresh_banner()


def run_model_download(progress=gr.Progress(track_tqdm=True)):
    """Setup > Download missing models: everything not yet in the caches."""
    global ENV_REPORT
    results = download_models.download(progress=lambda frac, desc: progress(frac, desc=desc))
    ENV_REPORT = _env_report()
    return (download_models.status_markdown(ENV_REPORT["models"]), download_models.results_markdown(results),
            _refresh_banner())


# ---- History tab ----

def history_list(output_dir=""):
    roots = history.history_roots(output_dir)
    root = roots[0]
    runs = history.list_runs_many(roots)
    items, folders = [], []
    for r in runs:
        try:  # PIL, not paths: gradio only serves files from temp/cwd
            with Image.open(r["thumb"]) as im:
                thumb = im.convert("RGB").copy()
        except (OSError, TypeError, AttributeError):
            thumb = Image.new("RGB", (64, 64), (60, 60, 60))
        thumb.thumbnail((256, 256))
        items.append((thumb, history.run_caption(r)))
        folders.append(r["folder"])
    note = f"Outputs folder: `{root}` ({len(runs)} run{'s' if len(runs) != 1 else ''})"
    if len(roots) > 1:
        note += f"; also showing runs from the old folder `{roots[1]}` (left where they are)"
    return (items, folders, note, "Select a run." if runs else "No runs yet.", None,
            gr.update(interactive=False), gr.update(interactive=False))


def history_on_tab(output_dir, evt: gr.SelectData):
    if evt.value != "History":
        return (gr.update(),) * 7
    return history_list(output_dir)


def _run_details(folder: str) -> str:
    runs = [r for r in history.list_runs(os.path.dirname(folder)) if r["folder"] == folder]
    if not runs:
        return f"Run folder not found: `{folder}`"
    r = runs[0]
    files = ", ".join(sorted(r["files"])) or "none"
    lines = [f"**{history.run_caption(r)}**", f"- Folder: `{folder}`", f"- Status: {r['status']}",
             f"- Files: {files}"]
    if r.get("error"):
        lines.append(f"- Error: {r['error']}")
    return "\n".join(lines)


def history_select(folders, evt: gr.SelectData):
    i = evt.index if isinstance(evt.index, int) else evt.index[0]
    if not folders or i >= len(folders):
        return "Select a run.", None, gr.update(interactive=False), gr.update(interactive=False)
    folder = folders[i]
    return _run_details(folder), folder, gr.update(interactive=True), gr.update(interactive=True)


def history_open(folder):
    if not folder:
        return "Select a run first."
    return _run_details(folder) + "\n\n" + history.open_folder(folder)


def history_load(folder):
    """Load a past run into the Create tab's viewer and downloads."""
    if not folder:
        raise gr.Error("Select a run first.")
    try:
        run = history.load_run(folder)
    except (OSError, ValueError) as e:
        raise gr.Error(f"Could not load this run: {e}") from None
    p = run["paths"]
    status = run["meta"].get("status", "unknown")
    info = (run["info"] or f"(no export info saved; status: {status})") + f"\nLoaded from: {folder}"
    return (
        run["processed"], p.get("glb"), p.get("glb"), p.get("obj"), p.get("stl"), p.get("ply"),
        p.get("quad_obj"), info, p.get("raw"), gr.update(interactive=bool(p.get("raw"))),
        p.get("video"), p.get("video"), folder, gr.Tabs(selected="create"),
        _scale_md({"scale_text": _history_scale_text(run["meta"])}),
        (run["meta"].get("scale") or {}).get("measures"),
        p.get("video_gif"),
        _regions_md(p), p.get("quad_groups_glb"), p.get("cad_3dm"), p.get("cad_step"),
    )


def _history_scale_text(meta: dict) -> str:
    """Scale lines for a past run (settings.json 'scale' + 'extents_mm')."""
    sc, ext = meta.get("scale") or {}, meta.get("extents_mm")
    if not ext:
        return ""
    lines = []
    if sc.get("mode") == "turntable":
        lines.append(f"Scale: turntable reference ({sc.get('turntable_mm') or 0:g} mm diameter)"
                     + (f", known height {sc['known_height_mm']:g} mm" if sc.get("known_height_mm") else ""))
    elif sc.get("target_mm"):
        lines.append(f"Scale: {scaling.AXIS_WORDS.get(sc.get('axis'), sc.get('axis'))} = {sc['target_mm']:g} mm")
    if sc.get("warning"):
        lines.append(sc["warning"])
    return "\n".join(lines + [scaling.bbox_text(ext, bool(sc.get("target_size_mm")))])


# ---- Batch ----
_last_batch = {"b": None}


def _rows_md(rows) -> str:
    """Queue table as Markdown (gr.Dataframe in gradio 4.44 does not redraw
    streamed updates, so the UI shows this; the rows go to the API as JSON)."""
    if not rows:
        return ""
    icon = {"done": "✅ done", "failed": "❌ failed", "running": "⏳ running", "cancelled": "⏹ cancelled",
            "skipped": "skipped", "queued": "queued"}

    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| # | Job | Inputs | Status | Seconds | Size mm (W x D x H) | Scale | Saved to | Message |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        n, name, status, secs, folder, msg = row[:6]
        inputs, size, sc = (list(row[6:9]) + ["", "", ""])[:3]
        lines.append(f"| {n} | {cell(name)} | {cell(inputs)} | {icon.get(status, status)} | {secs} | {cell(size)} | "
                     f"{cell(sc)} | {cell(os.path.basename(folder)) if folder else ''} | {cell(msg)} |")
    return "\n".join(lines)


def _batch_view(b):
    if b is None:
        return "No batch run yet.", "", [], None
    rows = b.rows()
    report = b.report_path if (not b.running and b.report_path and os.path.isfile(b.report_path)) else None
    return b.summary(), _rows_md(rows), rows, report


def batch_queue(files, folder, recursive=False, subfolders=False):
    """Load queue: the jobs that Start batch would run, as the per-job settings table."""
    jobs, notes = batch.collect_jobs(files, folder, bool(recursive), bool(subfolders))
    if not jobs:
        raise gr.Error(" ".join(notes) or "Add photos/videos or enter a folder first.")
    multi = sum(1 for j in jobs if j["kind"] == "multi")
    vids = sum(1 for j in jobs if j["kind"] == "video")
    msg = (f"{len(jobs)} job(s) queued ({multi} multi-image object folder(s), {vids} video(s)). Fill in only "
           "what differs per job; blank cells use the Create-tab settings.")
    return batch.job_table(jobs), msg + ("\n\n" + " ".join(notes) if notes else "")


def batch_run(files, folder, recursive, *values):
    """Queue photos / videos / a folder and run them one by one with the current
    settings (API callers may leave settings out: None = the remembered setting).
    After the settings come: subfolders (each subfolder = one multi-image
    object) and jobs_table (per-job settings rows, see batch.JOB_COLUMNS)."""
    import time as _time

    values = list(values)
    extra = values[len(SETTING_KEYS):] + [None, None]
    values = values[:len(SETTING_KEYS)]
    subfolders, jobs_table = bool(extra[0]), extra[1]
    saved = settings_store.load(log=lambda *a, **k: None)
    given = {k: v for k, v in zip(SETTING_KEYS, values) if v is not None}
    settings = _settings_dict(**{**saved, **given})
    try:
        validate_settings(settings)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    jobs, notes = batch.collect_jobs(files, folder, bool(recursive), subfolders)
    if not jobs:
        raise gr.Error(" ".join(notes) or "Add photos or enter a folder first.")
    b = batch.Batch(jobs, settings, output_dir=settings.get("output_dir") or "",
                    overrides=batch.parse_table(jobs_table))
    try:
        b.start()
    except RuntimeError as e:
        raise gr.Error(str(e)) from None
    _last_batch["b"] = b
    note = ("\n\n" + " ".join(notes)) if notes else ""
    last = None
    while b.running:
        rows = b.rows()
        view = (b.summary() + note, _rows_md(rows), rows, None)
        if view != last:
            last = view
            yield view
        _time.sleep(0.5)
    summary, table, rows, report = _batch_view(b)
    yield summary + note, table, rows, report


def _batch_api_fn():
    """batch_run with named, optional parameters for the API page / gradio_client
    (the setting components are only known once the UI is built)."""
    import inspect

    def batch(files=None, folder=None, recursive=False, *values):
        yield from batch_run(files, folder, recursive, *values)

    P = inspect.Parameter
    batch.__signature__ = inspect.Signature(
        [P("files", P.POSITIONAL_OR_KEYWORD, default=None), P("folder", P.POSITIONAL_OR_KEYWORD, default=None),
         P("recursive", P.POSITIONAL_OR_KEYWORD, default=False)]
        + [P(k, P.POSITIONAL_OR_KEYWORD, default=None) for k in SETTING_KEYS]
        + [P("subfolders", P.POSITIONAL_OR_KEYWORD, default=False),
           P("jobs_table", P.POSITIONAL_OR_KEYWORD, default=None)])
    return batch


def batch_cancel():
    b = batch.active()
    if b is None:
        return "No batch is running."
    b.cancel()
    return "Cancelling: the current photo stops at its next step, the rest are skipped."


def batch_status():
    return _batch_view(_last_batch["b"])


# ---- Remember settings (settings_store) ----
SETTING_KEYS: list = []  # filled once the components exist (same order as their values)


def ui_load_settings():
    """Page load: the last used settings."""
    saved = settings_store.load()
    return [saved[k] for k in SETTING_KEYS]


def ui_save_settings(*values):
    """Generate / Re-export / Preview / Batch: remember what was used."""
    settings_store.save({**settings_store.load(log=lambda *a, **k: None), **dict(zip(SETTING_KEYS, values))})


def ui_reset_settings():
    defaults = settings_store.reset()
    return [defaults[k] for k in SETTING_KEYS] + [
        f"Settings reset to the defaults (saved in `{settings_store.settings_path()}`)."]


# ---- AI Settings Assistant (LLM) ----

def _llm_config_from_ui(
    provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext=False
) -> dict:
    cfg = llm_assist.load_config()
    p = provider if provider in llm_assist.PROVIDERS else "offline"
    cfg["provider"] = p
    cfg["allow_plaintext_key_fallback"] = bool(allow_plaintext)
    if isinstance(ollama_url, str) and ollama_url.strip():
        cfg["ollama_url"] = ollama_url.strip().rstrip("/")
    if p == "ollama":
        m = llm_assist.strip_model_label(ollama_model or "")
        cfg["models"]["ollama"] = m or llm_assist.DEFAULT_MODELS["ollama"]
    elif p in llm_assist.CLOUD_PROVIDERS:
        m = llm_assist.strip_model_label(cloud_model or "")
        cfg["models"][p] = m or llm_assist.DEFAULT_MODELS[p]
        cfg["api_keys"][p] = (api_key or "").strip()
    return cfg


def llm_load_ui():
    cfg = llm_assist.load_config()
    p = cfg["provider"]
    is_ollama = p == "ollama"
    is_cloud = p in llm_assist.CLOUD_PROVIDERS
    cloud_model = cfg["models"].get(p, llm_assist.DEFAULT_MODELS.get(p, "")) if is_cloud else ""
    api_key = cfg["api_keys"].get(p, "") if is_cloud else ""
    return (
        p,
        gr.update(value=cfg["ollama_url"], visible=is_ollama),
        gr.update(visible=is_ollama),
        gr.update(value=cfg["models"].get("ollama", llm_assist.DEFAULT_MODELS["ollama"]), visible=is_ollama),
        gr.update(value=cloud_model, visible=is_cloud),
        gr.update(value=api_key, visible=is_cloud),
        gr.update(value=bool(cfg.get("allow_plaintext_key_fallback", False)), visible=is_cloud),
        f"Using **{llm_assist.PROVIDERS[p]}** (key storage: {cfg.get('key_storage', 'session_only')}).",
    )


def llm_on_provider_change(provider):
    cfg = llm_assist.load_config()
    p = provider if provider in llm_assist.PROVIDERS else "offline"
    is_ollama = p == "ollama"
    is_cloud = p in llm_assist.CLOUD_PROVIDERS
    ollama_model = cfg["models"].get("ollama", llm_assist.DEFAULT_MODELS["ollama"])
    cloud_model = cfg["models"].get(p, llm_assist.DEFAULT_MODELS.get(p, "")) if is_cloud else ""
    api_key = cfg["api_keys"].get(p, "") if is_cloud else ""
    hint = (
        "Offline analyzer needs no API key or extra VRAM."
        if p == "offline"
        else ("Click **Refresh Ollama models** to detect vision-capable models." if is_ollama
              else f"Enter your **{llm_assist.PROVIDERS[p]}** API key (stored in Windows Credential Manager when available).")
    )
    return (
        gr.update(value=cfg["ollama_url"], visible=is_ollama),
        gr.update(visible=is_ollama),
        gr.update(value=ollama_model, visible=is_ollama),
        gr.update(value=cloud_model, visible=is_cloud),
        gr.update(value=api_key, visible=is_cloud),
        gr.update(value=bool(cfg.get("allow_plaintext_key_fallback", False)), visible=is_cloud),
        hint,
    )


def llm_refresh_ollama(ollama_url, current_model):
    try:
        models = llm_assist.list_ollama_models(ollama_url or llm_assist.DEFAULT_OLLAMA_URL)
    except RuntimeError as e:
        return gr.update(), f"❌ Could not reach Ollama ({e})."
    if not models:
        return gr.update(choices=[]), "Connected to Ollama, but no models are installed yet."
    labels = [m["label"] for m in models]
    vision = [m for m in models if m["vision"]]
    cur_clean = llm_assist.strip_model_label(current_model or "")
    chosen = next((m["label"] for m in models if m["name"] == cur_clean), None)
    if chosen is None:
        chosen = vision[0]["label"] if vision else labels[0]
    msg = (
        f"✅ Found {len(models)} Ollama model(s): {len(vision)} vision-capable, "
        f"{len(models) - len(vision)} text-only."
    )
    if not vision:
        msg += " Pull a vision model such as qwen3.5:4b."
    return gr.update(choices=labels, value=chosen), msg


def llm_save_settings(provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext=False):
    cfg = _llm_config_from_ui(provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext)
    saved_path, storage_note = llm_assist.save_config(cfg)
    if not saved_path:
        return "❌ Could not save assistant settings."
    p = cfg["provider"]
    model = cfg["models"].get(p, "")
    extra = f" ({model})" if model and p != "offline" else ""
    note = f" {storage_note}" if storage_note else ""
    return f"✅ Saved assistant settings: **{llm_assist.PROVIDERS[p]}**{extra}.{note}"


def llm_test_connection(provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext=False):
    cfg = _llm_config_from_ui(provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext)
    ok, msg = llm_assist.test_connection(cfg)
    return ("✅ " if ok else "❌ ") + msg


def llm_scan_photo(
    input_mode, input_image, multi_images, video_state, video_pick,
    goal, provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext=False,
):
    images = _collect_images(input_mode, input_image, multi_images, video_state, video_pick)
    cfg = _llm_config_from_ui(provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext)
    try:
        rec = llm_assist.analyze_images(images, config=cfg, goal=goal or llm_assist.DEFAULT_GOAL)
    except (ValueError, RuntimeError) as e:
        raise gr.Error(llm_assist.redact_secrets(str(e))) from None
    except Exception as e:
        raise gr.Error(f"Settings scan failed: {type(e).__name__}") from None
    return rec.to_dict(), llm_assist.format_recommendation_md(rec, applied=False), gr.update(interactive=True)


def llm_apply_recommendation(rec_dict):
    if not isinstance(rec_dict, dict) or not rec_dict.get("settings"):
        raise gr.Error("Click 'Scan photo & suggest settings' first.")
    rec = llm_assist.Recommendation.from_dict(rec_dict)
    updates = [
        rec.settings[k] if k in rec.settings else gr.update()
        for k in llm_assist.APPLY_KEYS
    ]
    return (*updates, llm_assist.format_recommendation_md(rec, applied=True))



def llm_scan_2d(image, goal, provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext=False):
    """Scan the 2D Extrude image with the Setup tab's assistant provider (offline always works)."""
    if image is None:
        raise gr.Error("Upload a 2D image, logo, or PNG first.")
    cfg = _llm_config_from_ui(provider, ollama_url, ollama_model, cloud_model, api_key, allow_plaintext)
    try:
        rec = llm_assist.analyze_2d_extrude(image, config=cfg, goal=goal or llm_assist.DEFAULT_EXTRUDE2D_GOAL)
    except (ValueError, RuntimeError) as e:
        raise gr.Error(llm_assist.redact_secrets(str(e))) from None
    except Exception as e:
        raise gr.Error(f"2D settings scan failed: {type(e).__name__}") from None
    return rec.to_dict(), llm_assist.format_2d_recommendation_md(rec, applied=False), gr.update(interactive=True)


def llm_apply_2d(rec_dict):
    """Apply a 2D recommendation to the 2D Extrude controls (strict allowlist only)."""
    if not isinstance(rec_dict, dict) or not rec_dict.get("settings"):
        raise gr.Error("Click 'Scan image & suggest 2D settings' first.")
    rec = llm_assist.Extrude2DRecommendation.from_dict(rec_dict)
    s = llm_assist.clamp_2d_settings(rec.settings)
    mode = s["mode"]
    backing_t = float(s["backing_thickness_mm"]) if s["backing_enabled"] else 0.0
    return (
        s["mask_source"],
        s["mask_threshold"],
        s["mask_smooth_px"],
        s["min_speckle_mm2"],
        mode,
        s["simplify_mm"],
        s["clearance_mm"],
        s["base_thickness_mm"],
        s["num_layers"],
        s["layer_step_mm"],
        s["height_direction"],
        backing_t,
        s["backing_margin_mm"],
        gr.update(visible=(mode == "silhouette")),
        gr.update(visible=(mode == "inlay")),
        gr.update(visible=(mode == "multilayer")),
        gr.update(visible=(mode in ("silhouette", "multilayer"))),
        llm_assist.format_2d_recommendation_md(rec, applied=True),
    )


def _e2d_mode_visibility(mode):
    return (
        gr.update(visible=(mode == "silhouette")),
        gr.update(visible=(mode == "inlay")),
        gr.update(visible=(mode == "multilayer")),
        gr.update(visible=(mode in ("silhouette", "multilayer"))),
    )


def run_extrude2d_ui(
    image,
    mask_source,
    threshold,
    mode,
    target_size_mm,
    simplify_mm,
    thickness_mm,
    draft_angle_deg,
    bevel_mm,
    add_loop,
    loop_hole_mm,
    loop_wall_mm,
    clearance_mm,
    base_thickness_mm,
    recess_depth_mm,
    base_margin_mm,
    inlay_thickness_mm,
    base_shape,
    num_layers,
    layer_step_mm,
    min_wall_mm,
    export_obj,
    output_dir_val,
    mask_smooth_px=0.0,
    min_speckle_mm2=0.0,
    backing_thickness_mm=0.0,
    backing_margin_mm=2.0,
    height_direction="dark_raised",
):
    """Run local-first 2D Extrude & Inlay Studio (CPU only, zero external API dependencies)."""
    import tempfile

    if image is None:
        raise gr.Error("Upload a 2D image, logo, or transparent PNG first.")
    try:
        out_root = history.output_root(output_dir_val)
        work_dir = Path(tempfile.mkdtemp(prefix="qf_e2d_"))
        res = extrude2d.run_extrude2d(
            image,
            work_dir,
            mode=mode,
            mask_source=mask_source,
            threshold=int(threshold),
            target_size_mm=float(target_size_mm),
            simplify_mm=float(simplify_mm),
            thickness_mm=float(thickness_mm),
            draft_angle_deg=float(draft_angle_deg),
            bevel_mm=float(bevel_mm),
            add_loop=bool(add_loop),
            loop_hole_mm=float(loop_hole_mm),
            loop_wall_mm=float(loop_wall_mm),
            clearance_mm=float(clearance_mm),
            base_thickness_mm=float(base_thickness_mm),
            recess_depth_mm=float(recess_depth_mm),
            base_margin_mm=float(base_margin_mm),
            inlay_thickness_mm=float(inlay_thickness_mm),
            base_shape=base_shape,
            num_layers=int(num_layers),
            layer_step_mm=float(layer_step_mm),
            min_wall_mm=float(min_wall_mm),
            backing_thickness_mm=float(backing_thickness_mm),
            backing_margin_mm=float(backing_margin_mm),
            mask_smooth_px=float(mask_smooth_px),
            min_speckle_mm2=float(min_speckle_mm2),
            height_direction=str(height_direction or "dark_raised"),
            export_obj=bool(export_obj),
            save_history=True,
            history_root=out_root,
            run_name=mode,
        )
        f = res.files
        return (
            res.contour_preview_path,
            res.preview_glb_path,
            res.info_text,
            f.get("stl"),
            f.get("stl_insert"),
            f.get("step"),
            f.get("step_base"),
            f.get("step_insert"),
            f.get("obj"),
            f.get("svg"),
            f.get("dxf"),
            f.get("manifest"),
        )
    except ValueError as exc:
        raise gr.Error(str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"2D Extrude failed: {exc}")


with gr.Blocks(title=ui_theme.TITLE, theme=ui_theme.THEME, css=ui_theme.CSS, js=ui_theme.FORCE_LIGHT_JS) as demo:
    gr.HTML(ui_theme.header_html(), elem_id="qf-header")
    with gr.Accordion("Tips", open=False, elem_id="qf-tips"):
        gr.Markdown(
            """
            - Use a clear, well-lit photo of a single object
            - White or simple backgrounds work best (or upload a PNG with a transparent background)
            - More sampling steps = slightly better quality but slower
            """
        )

    banner = gr.Markdown(_banner_text(), visible=bool(_banner_text()), elem_id="setup-banner")

    with gr.Tabs(selected="create") as tabs:
        with gr.Tab("Create", id="create"), gr.Row():
            with gr.Column():
                input_mode = gr.Radio(
                    choices=[("Single image", "single"), ("Multiple images of one object (experimental)", "multi"),
                             ("Walk-around video (experimental)", "video")],
                    value="single",
                    label="Input", elem_classes="qf-banner",
                )
                with gr.Group(visible=True) as single_group:
                    input_image = gr.Image(type="pil", image_mode="RGBA", label="Upload image",
                                           elem_classes="qf-banner")
                with gr.Group(visible=False) as multi_group:
                    multi_images = gr.Gallery(
                        label=f"Upload 2-{MAX_INPUT_IMAGES} photos of the same object (the preset picks up to {MAX_IMAGES})",
                        type="pil", format="png", columns=3, height=300, interactive=True,
                    )
                    multi_image_mode = gr.Dropdown(
                        choices=[("Stochastic (default)", "stochastic"), ("Multidiffusion", "multidiffusion")],
                        value="stochastic",
                        label="Multi-image mode", elem_classes="qf-banner",
                    )
                    gr.Markdown(
                        "**Experimental.** TRELLIS combines the photos without a model trained for it, so results "
                        "vary, especially if the photos show different poses or inconsistent details. Use photos of "
                        "the same object from different sides with the same lighting, background and distance. "
                        "It is still AI generation: better guided, not measured.\n\n"
                        "*Stochastic*: each sampling step uses one photo in turn, same speed as one image. "
                        "*Multidiffusion*: every step averages all photos, usually more consistent but the two "
                        "sampling stages take roughly N times longer for N photos."
                    )
                with gr.Group(visible=False) as video_group:
                    video_file = gr.File(label="Walk-around video (MP4 / MOV, 10-15 s)", file_count="single",
                                         file_types=list(video_frames.VIDEO_EXTS), height=120)
                    video_extract_btn = gr.Button("Extract frames")
                    video_note = gr.Markdown(
                        "Walk slowly once round the object (10-15 s), keeping it in frame. Frames are sampled, "
                        "blurry and near-duplicate ones dropped, and evenly spread sharp frames chosen (as many "
                        "as the quality preset allows). Untick any you do not want."
                    )
                    video_gallery = gr.Gallery(label="Chosen frames", columns=4, height=220, allow_preview=True)
                    video_pick = gr.CheckboxGroup(choices=[], value=[], label="Use these frames")
                    video_state = gr.State(None)
                quality_preset = gr.Radio(
                    choices=[(p["label"], k) for k, p in PRESETS.items()], value="standard",
                    label="Quality preset (multiple images / video)", info=PRESET_INFO, visible=False,
                    elem_classes="qf-banner",
                )
                input_mode.change(
                    lambda mode: (gr.update(visible=mode == "single"), gr.update(visible=mode == "multi"),
                                  gr.update(visible=mode != "single"), gr.update(visible=mode == "video")),
                    inputs=input_mode,
                    outputs=[single_group, multi_group, quality_preset, video_group],
                )
                video_extract_btn.click(video_extract, inputs=[video_file, quality_preset],
                                        outputs=[video_state, video_gallery, video_pick, video_note],
                                        api_name="video_extract")
                video_file.upload(video_extract, inputs=[video_file, quality_preset],
                                  outputs=[video_state, video_gallery, video_pick, video_note], api_name=False)
                video_pick.change(video_show_picked, inputs=[video_state, video_pick], outputs=video_gallery,
                                  api_name=False)
                with gr.Accordion("AI Settings Assistant (scan photo & suggest settings)", open=True):
                    with gr.Row():
                        llm_goal = gr.Dropdown(
                            choices=llm_assist.GOAL_CHOICES,
                            value=llm_assist.DEFAULT_GOAL,
                            label="Target workflow",
                            scale=2,
                        )
                        llm_scan_btn = gr.Button("Scan photo & suggest settings", variant="secondary", scale=1)
                    llm_rec_md = gr.Markdown(
                        "Upload photo(s) and click **Scan photo & suggest settings** for tailored Image-to-3D "
                        "settings (works offline out of the box; configure Local Ollama or cloud LLMs in **Setup**)."
                    )
                    llm_apply_btn = gr.Button("Apply recommended settings", interactive=False)
                    llm_rec_state = gr.State(None)

                remove_bg = gr.Checkbox(value=True, label="Remove background")
                with gr.Accordion("Background removal", open=False):
                    bg_model = gr.Dropdown(
                        choices=[(label, key) for key, (label, _) in BG_MODELS.items()],
                        value=DEFAULT_BG_MODEL,
                        label="Background model",
                        info="Downloaded once on first use (to the QuokkaForm models folder). Runs on the CPU: BiRefNet lite takes "
                        "~10 s per photo, BiRefNet full ~15-20 s, U2-Net / IS-Net under 1 s. BiRefNet needs ~6-7 GB of RAM "
                        "while it runs (freed before TRELLIS starts).",
                    )
                    with gr.Row():
                        clean_mask = gr.Checkbox(value=True, label="Clean up mask")
                        remove_enclosed = gr.Checkbox(value=True, label="Remove enclosed background")
                    bg_tolerance = gr.Slider(
                        0, 100, value=DEFAULT_TOLERANCE, step=1, label="Background colour tolerance",
                        info="How close (RGB distance) an enclosed area must be to the backdrop colour to be removed.",
                    )
                    gr.Markdown(
                        "*Clean up mask* makes half-transparent mask areas fully transparent or fully opaque, so no "
                        "grey haze reaches TRELLIS. *Remove enclosed background* also clears large, smooth areas "
                        "inside the object that match the backdrop seen at the photo's border (e.g. an open mouth "
                        "or a handle gap). Small or detailed light parts (teeth) are kept; if a large plain part of "
                        "your object has the backdrop's colour, switch it off. Neither applies to PNGs that already "
                        "have a transparent background."
                    )
                    preview_btn = gr.Button("Preview cutout")

                with gr.Accordion("AI Cleanup (before generation)", open=False):
                    gr.Markdown(
                        "Fixes the photo(s) after **background removal** (BiRefNet, the checkbox above) and before "
                        "TRELLIS: white balance and brightness / contrast, a lift of shadows on the object (LAB), "
                        "and a clean, slightly feathered mask edge. Used by Generate and Batch when switched on; "
                        "the turntable scale reference always measures the untouched photo."
                    )
                    cleanup = gr.Checkbox(value=False, label="Enable AI Cleanup")
                    with gr.Row():
                        cleanup_color = gr.Checkbox(value=True, label="Auto brightness / contrast / white balance")
                        cleanup_shadows = gr.Checkbox(value=True, label="Reduce shadows")
                        cleanup_feather = gr.Checkbox(value=True, label="Refine / feather edges")
                    feather_px = gr.Slider(0, 10, value=2, step=1, label="Edge feather (px)")
                    cleanup_preview_btn = gr.Button("Preview before / after")
                    cleanup_gallery = gr.Gallery(label="Before / after", columns=2, height=300)
                    cleanup_info = gr.Markdown()

                with gr.Accordion("Select object (click to keep / remove, SAM 2)", open=False):
                    gr.Markdown(
                        "For photos where automatic removal keeps too much (e.g. the **hand holding the object**). "
                        "Click the object to keep it; switch to *Remove* and click what should go (the hand). "
                        "Start with one Keep click and add points only where the mask is wrong. A photo with a "
                        "selection uses it instead of automatic background removal (Clean up mask still applies); "
                        "photos without clicks are removed automatically. Uses SAM 2.1 Small "
                        f"(~{SAM_DOWNLOAD_MB} MB download on first use); it is unloaded before TRELLIS runs."
                    )
                    with gr.Row():
                        auto_select = gr.Checkbox(
                            value=False, label="Auto-select the object (remove hand / sleeve)", scale=2,
                            info="Photos without clicks: if the automatic cutout contains a hand, arm or other "
                                 "parts coming in from the photo edge, SAM 2 cuts the object out instead. "
                                 "Used by Generate, Preview cutout and Batch.",
                        )
                        sel_auto_btn = gr.Button("Auto-select this photo", scale=1)
                    with gr.Row():
                        sel_photo = gr.Dropdown(choices=[], label="Photo", interactive=True, scale=1)
                        sel_mode = gr.Radio(choices=selection_ui.MODES, value="keep", label="Click adds", scale=2)
                    sel_view = gr.Image(
                        label="Click on the photo", type="pil", interactive=False, show_download_button=False,
                        show_label=True,
                    )
                    with gr.Row():
                        sel_undo = gr.Button("Undo")
                        sel_clear = gr.Button("Clear (use automatic)")
                    sel_status = gr.Markdown("Upload a photo first.")
                    sel_refresh = gr.Button("Refresh photo list", size="sm")
                    sel_state = gr.State(None)
                    # Hidden: same as clicking the image at (x, y); for scripted use / tests.
                    sel_x = gr.Number(visible=False)
                    sel_y = gr.Number(visible=False)
                    sel_click_btn = gr.Button(visible=False)

                with gr.Accordion("Generation settings", open=False):
                    # Defaults match TRELLIS-image-large's pipeline.json (25 steps,
                    # guidance 5.0), i.e. the same result as calling pipe.run()
                    # without sampler params.
                    seed = gr.Slider(0, MAX_SEED, value=42, step=1, label="Seed")
                    gr.Markdown("Stage 1: sparse structure")
                    with gr.Row():
                        ss_steps = gr.Slider(1, 50, value=25, step=1, label="Sampling steps")
                        ss_cfg = gr.Slider(0.0, 10.0, value=5.0, step=0.1, label="Guidance strength")
                    gr.Markdown("Stage 2: structured latent")
                    with gr.Row():
                        slat_steps = gr.Slider(1, 50, value=25, step=1, label="Sampling steps")
                        slat_cfg = gr.Slider(0.0, 10.0, value=5.0, step=0.1, label="Guidance strength")

                with gr.Accordion("Mesh export settings", open=False):
                    simplify = gr.Slider(
                        0.5, 0.98, value=0.95, step=0.01, label="Simplify (fraction of faces removed)",
                        info="0.95 keeps 5% of TRELLIS's faces. Lower keeps more detail (0.5 keeps half, about 10x the "
                             "faces of 0.95) but everything after gets slower and files bigger; with a texture the UV "
                             "unwrap can take many minutes below about 0.9 (Texture bake: None skips it).",
                    )
                    texture_size = gr.Slider(512, 2048, value=1024, step=512, label="Texture size")
                    texture_mode = gr.Radio(
                        choices=[(label, key) for key, label in TEXTURE_MODES.items()],
                        value=DEFAULT_TEXTURE_MODE,
                        label="Texture bake",
                        info="Fast: one pass, seconds. Quality: TRELLIS optimisation, slower and needs "
                        "~4 GB more VRAM. None: untextured GLB (STL printing does not use texture).",
                    )
                    target_faces = gr.Number(
                        value=0, minimum=0, maximum=500000, precision=0,
                        label="Target triangle count for STL/OBJ/PLY (0 = off, or 500 to 500,000)",
                    )
                    gr.Markdown(
                        "Simplify and Texture size shape the textured GLB. The target triangle count "
                        "then decimates the STL/OBJ/PLY further (quadric decimation); decimated OBJ/PLY "
                        "have no texture, the GLB keeps it."
                    )
                    with gr.Group():
                        export_quads = gr.Checkbox(
                            value=False, label="Also export CAD quad OBJ (Fusion 360)",
                            info="Even, all-quad, watertight mesh in mm (Known scale) for Fusion 360's "
                                 "Convert Mesh to T-spline / solid body. Saved as model_quads.obj.",
                        )
                        quad_faces = gr.Slider(
                            QUAD_MIN, QUAD_MAX, value=DEFAULT_QUADS, step=1, label="Target quad count",
                            info=f"{QUAD_MIN:,}-{QUAD_MAX:,} (type an exact value in the box). More quads keep more "
                                 "detail. Fusion converts up to ~5,000 quads to T-splines comfortably; 20,000-100,000 "
                                 "is for detailed meshes (slow to convert). Above 30,000 the quads are even "
                                 "(not feature-aligned).",
                        )
                        with gr.Row():
                            quad_presets = [gr.Button(f"{n:,}", size="sm", scale=0) for n in QUAD_PRESETS]
                        quad_align = gr.Checkbox(
                            value=True, label="Align quads to features",
                            info="Quad edges run along sharp edges and creases (snapped onto them) and the "
                                 "borders of flat faces, so CAD edges stay crisp. Off: even quads everywhere.",
                        )
                        quad_feature_angle = gr.Slider(
                            5, 90, value=30, step=1, label="Feature angle (°)",
                            info="An edge counts as sharp when its faces meet at more than this angle.",
                        )
                        quad_group_flat = gr.Checkbox(
                            value=True, label="Group flat faces",
                            info="Flat areas become their own regions (flat_001 ...), curved ones curved_001 ...; "
                                 "saved as OBJ groups and shown below the downloads.",
                        )
                        quad_flat_angle = gr.Slider(
                            0.5, 30, value=5, step=0.5, label="Flatness angle (°)",
                            info="Faces within this angle of the region's plane belong to one flat face. "
                                 "Raise it for noisy scans.",
                        )
                        quad_adaptive = gr.Checkbox(
                            value=True, label="Adaptive density",
                            info="Bigger quads on flat faces, smaller on curved areas; the total still "
                                 "matches the target count.",
                        )
                        cad_nurbs = gr.Checkbox(
                            value=False, label="NURBS & B-Rep surfaces (.3dm + .step)",
                            info="Also saves model_nurbs.3dm and AP214 model.step (opens in Fusion 360): flat groups "
                                 "as planar trimmed faces, curved groups as degree-3 NURBS surfaces fitted "
                                 "to the mesh. Faces are separate: stitch them in your CAD tool.",
                        )
                        nurbs_tolerance = gr.Slider(
                            0.01, 2, value=0.2, step=0.01, label="NURBS fit tolerance (mm)",
                            info="Control points are added until the surfaces are within this distance "
                                 "of the mesh (or the 40 x 40 limit is reached; Export info shows the result).",
                        )
                        nurbs_spacing = gr.Slider(
                            1, 30, value=5, step=0.5, label="NURBS control-point spacing (mm)",
                            info="Starting density: smaller = more control points, closer but wavier fits.",
                        )
                    for _b, _n in zip(quad_presets, QUAD_PRESETS):
                        _b.click(lambda n=_n: n, outputs=quad_faces, api_name=False, queue=False)

                render_video = gr.Checkbox(
                    value=False, label="Render 360° preview video",
                    info="Turntable MP4, one rotation (colour + normals; normals only with Texture bake None). "
                    "Adds about 30-50 s on an RTX 3060.",
                )
                video_seconds = gr.Slider(
                    4, 15, value=12, step=1, label="Video length (s)",
                    info="One slow rotation; longer videos spin slower (at most 120 frames are rendered).",
                )
                with gr.Accordion("Turntable export settings", open=False):
                    with gr.Row():
                        video_resolution = gr.Dropdown(
                            choices=[(f"{r} px", r) for r in VIDEO_RESOLUTIONS], value=512,
                            label="Resolution (per view)",
                            info="Colour + normals side by side is twice as wide. Lower VRAM reduces it automatically.",
                        )
                        video_mode = gr.Radio(choices=[(v, k) for k, v in VIDEO_MODES.items()], value="both",
                                              label="Render mode")
                    with gr.Row():
                        video_bg = gr.ColorPicker(value="#000000", label="Background colour")
                        video_gif = gr.Checkbox(value=False, label="Also save a GIF (<= 480 px, loops)")
                    gr.Markdown("Rendered from the generated model with TRELLIS's own renderer, after the meshes are "
                                "exported; saved next to them (turntable.mp4 / .gif) and in History.")

                with gr.Accordion("Known scale (real-world mm)", open=True):
                    scale_mode = gr.Radio(
                        choices=[("Measure object (most accurate)", "measure"),
                                 ("Turntable reference", "turntable")],
                        value="measure", label="Scale from", elem_classes="qf-banner",
                        info="Exports (STL/OBJ/PLY in mm, GLB in metres) are scaled uniformly to real size.",
                    )
                    with gr.Group(visible=True) as measure_group:
                        with gr.Row():
                            target_size_mm = gr.Number(
                                value=100, minimum=0, label="Measured size (mm), 0 = keep raw size"
                            )
                            size_axis = gr.Dropdown(
                                choices=[
                                    ("Height Z", "z"),
                                    ("Width X", "x"),
                                    ("Depth Y", "y"),
                                    ("Longest side", "longest"),
                                ],
                                value="z",
                                label="Applies to",
                            )
                    with gr.Group(visible=False) as turntable_group:
                        with gr.Row():
                            turntable_mm = gr.Number(
                                value=0, minimum=0, label="Turntable diameter (mm)",
                                info="Thickness is not needed. The disc must be visible under the object.",
                            )
                            known_height_mm = gr.Number(
                                value=0, minimum=0, label="Known object height (mm, optional)",
                                info="If entered, it sets the scale and the turntable estimate is a cross-check "
                                     "(warning above 5% difference).",
                            )
                        gr.Markdown(
                            "Background removal strips the turntable from the model, so QuokkaForm finds the "
                            "disc's rim (an ellipse) in the **original** photo(s): its long axis is the diameter, "
                            "which gives mm per pixel; the object's height is corrected for the camera angle. "
                            "Several photos / video frames: the median. **Approximate** (within a few percent "
                            "with a clear rim and a low camera); if no disc is found you are asked to measure."
                        )
                    scale_mode.change(
                        lambda m: (gr.update(visible=m == "measure"), gr.update(visible=m == "turntable")),
                        inputs=scale_mode, outputs=[measure_group, turntable_group], api_name=False,
                    )
                    with gr.Row():
                        flatten = gr.Checkbox(value=False, label="Flatten base")
                        cut_mm = gr.Number(value=1.0, minimum=0.1, label="Cut height (mm)")
                    with gr.Row():
                        hard_surface = gr.Checkbox(
                            value=False, label="Hard-surface / sharp edges",
                            info="For mechanical models (robots, parts): flattens wavy panels and restores "
                                 "crisp edges (feature-preserving denoise + snapping to fitted planes) in "
                                 "STL/OBJ/PLY and the CAD quads. Leave off for organic models.",
                        )
                        hard_surface_strength = gr.Slider(
                            0.0, 1.0, value=0.5, step=0.05, label="Sharpen strength",
                            info="Higher = flatter panels and sharper edges, moves the surface more.",
                        )
                    gr.Markdown(
                        "Flatten base slices the bottom cut height off STL/OBJ/PLY and closes it with a flat face "
                        "at Z = 0 (size stays exact; the GLB is unchanged; flattened OBJ/PLY have no texture). Only "
                        "the parts that cross the cut become flat, so use a cut height a bit larger than the "
                        "unevenness of the bottom."
                    )
                    gr.Markdown(
                        "STL/OBJ/PLY are exported Z-up in millimetres, sitting on the build plate. "
                        "GLB follows the glTF standard: Y-up and in metres, so 100 mm is 0.1 units."
                    )

                with gr.Accordion("Outputs folder and run name", open=False):
                    with gr.Row():
                        run_name = gr.Textbox(label="Run name (optional)", placeholder="e.g. last-size-9",
                                              max_lines=1, scale=1)
                        save_history = gr.Checkbox(value=True, label="Save every run to the outputs folder", scale=1)
                    output_dir = gr.Textbox(
                        label="Outputs folder", max_lines=1,
                        placeholder=f"empty = {history.default_output_root()}",
                        info="Each run gets its own folder <date>_<time>_<name> with the photo(s), the processed "
                        "input(s), all exports, the video, settings.json and log.txt. See the History tab.",
                    )

                generate_btn = gr.Button("Generate 3D", variant="primary")
                reexport_btn = gr.Button(
                    "Re-export with these settings (no regeneration)", interactive=False
                )
                with gr.Row():
                    reset_settings_btn = gr.Button("Reset settings to defaults", size="sm", scale=0)
                    settings_status = gr.Markdown(
                        "Settings are remembered between sessions (saved when you generate).")
                raw_mesh = gr.State(None)  # path of the last raw TRELLIS mesh (per session)
                run_folder = gr.State(None)  # history folder of the shown result (re-exports go there)

            with gr.Column():
                gr.Markdown("Outputs", elem_classes="qf-section-title")
                processed_image = gr.Gallery(label="Processed input(s) (fed to TRELLIS)", columns=3, height=200)
                scale_md = gr.Markdown(elem_id="qf-scale")  # real-world size (mm) + scale notes
                scale_state = gr.State(None)  # turntable pixel measurements of the shown result
                model_viewer = gr.Model3D(label="3D Preview (GLB)")
                glb_file = gr.File(label="Download GLB")
                obj_file = gr.File(label="Download OBJ")
                stl_file = gr.File(label="Download STL")
                ply_file = gr.File(label="Download PLY")
                quad_file = gr.File(label="Download quad mesh (OBJ)")
                regions_md = gr.Markdown(elem_id="qf-regions")  # CAD region count
                regions_viewer = gr.Model3D(label="CAD regions preview (coloured by group)")
                with gr.Row():
                    nurbs_file = gr.File(label="Download NURBS surfaces (.3dm)")
                    step_file = gr.File(label="Download B-Rep surfaces (.step)")
                video_player = gr.Video(label="360° preview video", interactive=False)
                video_file = gr.File(label="Download 360° video (MP4)")
                gif_file = gr.File(label="Download turntable GIF")
                info_box = gr.Textbox(label="Export info (size, triangles, timings, VRAM)", lines=6, interactive=False)

        with gr.Tab("2D Extrude", id="extrude2d"):
            gr.Markdown("2D Extrude & Inlay Studio", elem_classes="qf-section-title")
            gr.Markdown(
                "Convert a 2D silhouette, logo, or cutout PNG into deterministic **SVG / DXF** contours "
                "(outer CCW, holes CW, nested islands preserved) and watertight, manifold **STL / OBJ** "
                "extrusions — **100% local on CPU**, no external API or GPU required."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    e2d_image = gr.Image(type="pil", image_mode="RGBA", label="Upload 2D image / logo / PNG")
                    with gr.Accordion("AI Settings Helper (scan image & suggest 2D settings)", open=False):
                        gr.Markdown(
                            "Uses the assistant provider saved in **Setup** (Offline rules need no key; "
                            "Local Ollama runs locally and unloads before anything else uses the GPU). "
                            "Suggestions are advisory — review them before generating.",
                        )
                        with gr.Row():
                            e2d_llm_goal = gr.Dropdown(
                                choices=[(label, key) for key, label in llm_assist.EXTRUDE2D_GOALS.items()],
                                value=llm_assist.DEFAULT_EXTRUDE2D_GOAL,
                                label="2D goal",
                            )
                            e2d_llm_scan_btn = gr.Button("Scan image & suggest 2D settings", variant="secondary")
                        e2d_llm_md = gr.Markdown("Upload an image and click **Scan image & suggest 2D settings**.")
                        e2d_llm_apply_btn = gr.Button("Apply 2D settings", interactive=False)
                        e2d_llm_state = gr.State(None)
                    e2d_mask_source = gr.Dropdown(
                        choices=[
                            ("Auto background removal (BiRefNet lite)", "auto_bg"),
                            ("Image alpha (transparent PNG)", "alpha"),
                            ("Dark on light (luminance < threshold)", "dark_on_light"),
                            ("Light on dark (luminance > threshold)", "light_on_dark"),
                        ],
                        value="dark_on_light",
                        label="Mask source",
                    )
                    e2d_threshold = gr.Slider(
                        1, 254, value=128, step=1,
                        label="Mask threshold (0-255)",
                        info="Alpha >= threshold, Dark on light < threshold, Light on dark > threshold.",
                    )
                    with gr.Row():
                        e2d_mask_smooth_px = gr.Slider(
                            0.0, 12.0, value=0.0, step=0.5,
                            label="Mask edge smoothing (px)",
                            info="Higher = softer, rounder mask edges and fewer pixel stair-steps (0 = off).",
                        )
                        e2d_min_speckle_mm2 = gr.Number(
                            value=0.0, minimum=0.0, maximum=25.0, step=0.5,
                            label="Speckle cleanup min area (mm²)",
                            info="Higher = drops more small fragments & micro-holes below this area (0 = off; logged).",
                        )
                    e2d_mode = gr.Radio(
                        choices=[
                            ("Silhouette / Ornament", "silhouette"),
                            ("2-Part Inlay (Base + Insert)", "inlay"),
                            ("Multi-layer / Colour-swap", "multilayer"),
                        ],
                        value="inlay",
                        label="Extrusion mode",
                    )
                    with gr.Row():
                        e2d_size_mm = gr.Number(value=80.0, minimum=5.0, maximum=500.0, label="Longest XY side (mm)")
                        e2d_simplify_mm = gr.Number(
                            value=0.15, minimum=0.0, maximum=2.0, step=0.05,
                            label="Simplify tolerance (mm)",
                            info="Lower = finer detail & more vertices (0 = off).",
                        )
                        e2d_min_wall_mm = gr.Number(
                            value=0.80, minimum=0.2, maximum=5.0, step=0.1,
                            label="Min wall warning (mm)",
                            info="Flags walls/bridges thinner than this value.",
                        )

                    with gr.Group(visible=False) as e2d_sil_group:
                        with gr.Row():
                            e2d_thickness_mm = gr.Number(value=4.0, minimum=0.5, maximum=100.0, label="Thickness (mm)")
                            e2d_draft_deg = gr.Slider(
                                0.0, 15.0, value=0.0, step=0.5,
                                label="Draft angle (deg)",
                                info="Positive tapers top face inward for mold/print release.",
                            )
                            e2d_bevel_mm = gr.Slider(
                                0.0, 2.0, value=0.0, step=0.1,
                                label="Top bevel (mm)",
                                info="Positive chamfers top rim inward by bevel_mm.",
                            )
                        with gr.Row():
                            e2d_add_loop = gr.Checkbox(value=False, label="Add hanging loop / keychain eyelet")
                            e2d_loop_hole_mm = gr.Number(value=4.0, minimum=1.5, maximum=20.0, label="Loop hole dia (mm)")
                            e2d_loop_wall_mm = gr.Number(value=2.0, minimum=1.0, maximum=10.0, label="Loop wall (mm)")

                    with gr.Group(visible=True) as e2d_inlay_group:
                        gr.Markdown(
                            "**Clearance direction:** Positive **clearance_mm** is the total per-wall radial gap — "
                            "**female pocket expands outward by +clearance/2** and **male insert shrinks inward by -clearance/2** "
                            "(true geometric polygon offset on every wall and inner hole, never uniform XY scaling)."
                        )
                        with gr.Row():
                            e2d_clearance_mm = gr.Number(
                                value=0.20, minimum=0.0, maximum=2.0, step=0.05,
                                label="Radial clearance (mm)",
                                info="0.15 tight / 0.20 standard / 0.25 easy press-fit.",
                            )
                            e2d_base_shape = gr.Dropdown(
                                choices=[("Rounded rectangle plate", "rounded_rect"), ("Offset contour plate", "contour")],
                                value="rounded_rect",
                                label="Base plate shape",
                            )
                        with gr.Row():
                            e2d_base_thick_mm = gr.Number(value=5.0, minimum=1.6, maximum=50.0, label="Base thickness (mm)")
                            e2d_recess_mm = gr.Number(value=2.5, minimum=0.4, maximum=40.0, label="Pocket recess depth (mm)")
                            e2d_margin_mm = gr.Number(value=6.0, minimum=1.5, maximum=50.0, label="Base margin (mm)")
                            e2d_inlay_thick_mm = gr.Number(value=3.0, minimum=0.5, maximum=50.0, label="Insert thickness (mm)")

                    with gr.Group(visible=False) as e2d_multi_group:
                        with gr.Row():
                            e2d_num_layers = gr.Slider(
                                2, 6, value=3, step=1,
                                label="Height tiers (2-6, incl. base)",
                                info="Higher = more separate filament-swap height steps (raised tiers = tiers - 1).",
                            )
                            e2d_layer_step_mm = gr.Number(value=1.0, minimum=0.4, maximum=10.0, label="Step per tier (mm)")
                        e2d_height_direction = gr.Radio(
                            choices=[
                                ("Dark raised — darker tones stand higher (dark text / outlines on light art)", "dark_raised"),
                                ("Light raised — lighter tones stand higher (bright details on dark art)", "light_raised"),
                            ],
                            value="dark_raised",
                            label="Height direction",
                            info="dark_raised: darker pixels = taller. light_raised: lighter pixels = taller.",
                        )

                    with gr.Group(visible=False) as e2d_backing_group:
                        with gr.Row():
                            e2d_backing_thick_mm = gr.Number(
                                value=0.0, minimum=0.0, maximum=20.0, step=0.5,
                                label="Solid backing plate (mm)",
                                info=">= 0 mm; 0 = off; > 0 adds a unified solid silhouette plate underneath to tie floating islands/text into 1 printable piece.",
                            )
                            e2d_backing_margin_mm = gr.Number(
                                value=2.0, minimum=0.0, maximum=15.0, step=0.5,
                                label="Backing plate margin (mm)",
                                info="Outward border & island-bridging padding around silhouette when backing > 0.",
                            )

                    e2d_export_obj = gr.Checkbox(value=True, label="Also export OBJ")
                    e2d_run_btn = gr.Button("Generate 2D Vectors & 3D Extrusion", variant="primary")

                with gr.Column(scale=1):
                    e2d_contour_img = gr.Image(
                        label="2D Contour Preview (Blue: Outer CCW | Orange: Holes CW | Multilayer: colour-coded tiers T0 base -> higher)",
                        interactive=False,
                    )
                    e2d_viewer = gr.Model3D(label="3D Extrusion Preview (GLB, colour-coded per Z tier in multilayer / backed modes)")
                    e2d_info = gr.Textbox(
                        label="Validation & Export Info (watertight, 3-axis parity, clearance, silent_drops)",
                        lines=8, interactive=False,
                    )
                    with gr.Row():
                        e2d_stl_file = gr.File(label="Download STL (or Inlay Base STL)")
                        e2d_stl_insert_file = gr.File(label="Download Inlay Insert STL")
                    with gr.Row():
                        e2d_step_file = gr.File(label="Download B-Rep STEP (model.step / inlay_assembly.step)")
                        e2d_step_base_file = gr.File(label="Download Inlay Base STEP")
                        e2d_step_insert_file = gr.File(label="Download Inlay Insert STEP")
                    with gr.Row():
                        e2d_obj_file = gr.File(label="Download OBJ")
                        e2d_svg_file = gr.File(label="Download SVG (mm)")
                        e2d_dxf_file = gr.File(label="Download DXF (mm)")
                        e2d_manifest_file = gr.File(label="Download manifest.json")

        with gr.Tab("Batch", id="batch"):
            gr.Markdown("Batch", elem_classes="qf-section-title")
            gr.Markdown(
                "Make one 3D model **per photo, video or object folder**, using the current settings from the "
                "Create tab (background, Auto-select, AI Cleanup, quality preset, Known scale, export, CAD quads and "
                "video settings; the Select-object clicks are not used). Each model is saved to its own folder in "
                "the outputs folder and appears in **History**. A job that fails is noted with the reason and the "
                "batch carries on; at the end a **CSV summary** is saved to the outputs folder (batch_reports)."
            )
            with gr.Row():
                batch_files = gr.File(label="Photos / videos", file_count="multiple",
                                      file_types=["image", ".mp4", ".mov", ".m4v"], scale=2, height=180)
                with gr.Column(scale=1):
                    batch_folder = gr.Textbox(label="...and/or a folder of photos",
                                              placeholder=r"e.g. C:\Users\me\Pictures\lasts")
                    batch_recursive = gr.Checkbox(value=False, label="Include subfolders")
                    batch_subfolders = gr.Checkbox(
                        value=False, label="Each subfolder = one object (multi-image)",
                        info="All photos in a subfolder are views of ONE object (quality preset picks the best "
                             "views). Files directly in the folder stay one model each.")
            with gr.Accordion("Per-job settings (optional)", open=False):
                gr.Markdown(
                    "Press **Load queue**, then fill in only what differs per job; a blank cell uses the Create-tab "
                    "setting. *Scale mode*: measure / turntable. *Size mm* + *Axis* (height, width, depth, longest) "
                    "for Measure object; *Turntable mm* (+ optional *Known height mm*, which then sets the scale and "
                    "the turntable is a cross-check). *Preset*: draft / standard / high. *Cleanup*: yes / no. "
                    "*Quads*: CAD quad OBJ target 200-100,000 (0 = off). A row that cannot be read fails only "
                    "that job, with the reason."
                )
                batch_load = gr.Button("Load queue", size="sm")
                batch_jobs = gr.Dataframe(headers=batch.JOB_COLUMNS, datatype=["number"] + ["str"] * 10,
                                          col_count=(len(batch.JOB_COLUMNS), "fixed"), interactive=True,
                                          type="array", label="Jobs", wrap=True)
            with gr.Row():
                batch_start = gr.Button("Start batch", variant="primary")
                batch_stop = gr.Button("Cancel batch", variant="stop")
                batch_refresh = gr.Button("Show progress", size="sm", scale=0)
            batch_msg = gr.Markdown()
            batch_summary = gr.Markdown("No batch run yet.")
            batch_table = gr.Markdown(elem_id="batch-queue")
            batch_rows = gr.JSON(visible=False, label="Queue")  # API: [[#, job, status, s, folder, message, inputs, size, scale]]
            batch_report = gr.File(label="Batch report (CSV)")
            gr.Markdown(
                "*Cancel stops the current photo at its next step (a running TRELLIS sampling stage finishes "
                "first, up to a minute) and skips the rest. Closing this page does not stop a batch; open it "
                "again and press **Show progress**.*"
            )

        with gr.Tab("History", id="history"):
            gr.Markdown("History", elem_classes="qf-section-title")
            gr.Markdown(
                "Every run saved to the outputs folder (newest first). Click a run, then **Load into viewer** to get "
                "its 3D preview, downloads and video back on the Create tab (Re-export works on it too)."
            )
            with gr.Row():
                hist_refresh = gr.Button("Refresh", size="sm", scale=0)
                hist_root = gr.Markdown()
            hist_gallery = gr.Gallery(label="Past runs", columns=5, height=420, allow_preview=False,
                                      show_label=False, object_fit="contain")
            hist_details = gr.Markdown("Select a run.")
            with gr.Row():
                hist_load = gr.Button("Load into viewer", variant="primary", interactive=False)
                hist_open = gr.Button("Open folder", interactive=False)
            hist_runs = gr.State([])      # run folders in gallery order
            hist_sel = gr.State(None)     # selected run folder

        with gr.Tab("Setup", id="setup"):
            gr.Markdown("Setup", elem_classes="qf-section-title")
            with gr.Accordion("Models", open=True):
                gr.Markdown(
                    "All models QuokkaForm uses, downloaded once into the QuokkaForm models folder (`%LOCALAPPDATA%\\QuokkaForm\\models`; models already in the old Hugging Face / torch / `~/.u2net` caches are used from there). "
                    f"Downloading them here, or with {paths.download_command()}, avoids a long silent wait on the "
                    "first generation. Other background models (BiRefNet full, IS-Net, U2-Net) download when first "
                    "chosen."
                )
                models_md = gr.Markdown(download_models.status_markdown(ENV_REPORT["models"]))
                models_btn = gr.Button("Download missing models", variant="primary")
                models_result = gr.Markdown()
            with gr.Accordion("System check", open=True):
                env_md = gr.Markdown(envcheck.format_report(ENV_REPORT))
                env_btn = gr.Button("Run the check again", size="sm")
            with gr.Accordion("AI Settings Assistant (LLM)", open=False):
                gr.Markdown(
                    "Choose how **Scan photo & suggest settings** on the Create tab inspects your photo(s). "
                    "**Offline (built-in)** needs no setup or extra VRAM. **Local Ollama** sends "
                    "keep_alive: 0 after scanning so VRAM is freed before TRELLIS runs. Cloud API keys are stored in "
                    "Windows Credential Manager when available and never logged."
                )
                llm_provider = gr.Dropdown(
                    choices=llm_assist.PROVIDER_CHOICES,
                    value="offline",
                    label="Provider",
                )
                with gr.Row():
                    llm_ollama_url = gr.Textbox(
                        value=llm_assist.DEFAULT_OLLAMA_URL,
                        label="Ollama base URL",
                        visible=False,
                        scale=3,
                    )
                    llm_ollama_refresh = gr.Button("Refresh Ollama models", size="sm", visible=False, scale=1)
                llm_ollama_model = gr.Dropdown(
                    choices=[],
                    value=llm_assist.DEFAULT_MODELS["ollama"],
                    allow_custom_value=True,
                    label="Ollama model (vision models marked [vision])",
                    visible=False,
                )
                llm_cloud_model = gr.Textbox(
                    value="",
                    label="Model",
                    visible=False,
                    max_lines=1,
                )
                llm_api_key = gr.Textbox(
                    value="",
                    label="API key (Windows Credential Manager when available; masked)",
                    type="password",
                    visible=False,
                    max_lines=1,
                )
                llm_plaintext_fallback = gr.Checkbox(
                    value=False,
                    label="Allow plaintext key fallback in settings.json (only if Windows Credential Manager is unavailable)",
                    info="Leave unchecked on Windows (uses Windows Credential Manager) or to keep keys session-only in memory.",
                    visible=False,
                )
                with gr.Row():
                    llm_save_btn = gr.Button("Save assistant settings", variant="primary")
                    llm_test_btn = gr.Button("Test connection")
                llm_setup_status = gr.Markdown("Using **Offline (built-in)**.")
    env_btn.click(run_env_check, outputs=[env_md, models_md, banner], api_name="env_check")
    models_btn.click(run_model_download, outputs=[models_md, models_result, banner], api_name="download_models")

    setting_components = {
        "multi_image_mode": multi_image_mode, "remove_bg": remove_bg, "bg_model": bg_model,
        "clean_mask": clean_mask, "remove_enclosed": remove_enclosed, "bg_tolerance": bg_tolerance,
        "seed": seed, "ss_steps": ss_steps, "ss_cfg": ss_cfg, "slat_steps": slat_steps, "slat_cfg": slat_cfg,
        "simplify": simplify, "texture_size": texture_size, "texture_mode": texture_mode,
        "target_faces": target_faces, "export_quads": export_quads, "quad_faces": quad_faces,
        "render_video": render_video, "video_seconds": video_seconds, "target_size_mm": target_size_mm,
        "size_axis": size_axis, "flatten": flatten, "cut_mm": cut_mm,
        "output_dir": output_dir, "save_history": save_history, "auto_select": auto_select,
        "scale_mode": scale_mode, "turntable_mm": turntable_mm, "known_height_mm": known_height_mm,
        "quality_preset": quality_preset, "cleanup": cleanup, "cleanup_color": cleanup_color,
        "cleanup_shadows": cleanup_shadows, "cleanup_feather": cleanup_feather, "feather_px": feather_px,
        "video_resolution": video_resolution, "video_bg": video_bg, "video_mode": video_mode, "video_gif": video_gif,
        "quad_align": quad_align, "quad_feature_angle": quad_feature_angle, "quad_group_flat": quad_group_flat,
        "quad_flat_angle": quad_flat_angle, "quad_adaptive": quad_adaptive, "cad_nurbs": cad_nurbs,
        "nurbs_tolerance": nurbs_tolerance, "nurbs_spacing": nurbs_spacing,
        "hard_surface": hard_surface, "hard_surface_strength": hard_surface_strength,
    }
    SETTING_KEYS[:] = [k for k in settings_store.KEYS if k in setting_components]
    settings_inputs = [setting_components[k] for k in SETTING_KEYS]
    demo.load(ui_load_settings, outputs=settings_inputs, api_name=False, queue=False)
    for _btn in (generate_btn, reexport_btn, preview_btn, batch_start):
        _btn.click(ui_save_settings, inputs=settings_inputs, api_name=False, queue=False, show_progress="hidden")
    reset_settings_btn.click(ui_reset_settings, outputs=settings_inputs + [settings_status], api_name=False)

    llm_cfg_inputs = [llm_provider, llm_ollama_url, llm_ollama_model, llm_cloud_model, llm_api_key, llm_plaintext_fallback]
    llm_apply_outputs = [setting_components[k] for k in llm_assist.APPLY_KEYS] + [llm_rec_md]
    demo.load(
        llm_load_ui,
        outputs=[llm_provider, llm_ollama_url, llm_ollama_refresh, llm_ollama_model,
                 llm_cloud_model, llm_api_key, llm_plaintext_fallback, llm_setup_status],
        api_name=False,
        queue=False,
    )
    llm_provider.change(
        llm_on_provider_change,
        inputs=[llm_provider],
        outputs=[llm_ollama_url, llm_ollama_refresh, llm_ollama_model, llm_cloud_model,
                 llm_api_key, llm_plaintext_fallback, llm_setup_status],
        api_name=False,
        queue=False,
    )
    llm_ollama_refresh.click(
        llm_refresh_ollama,
        inputs=[llm_ollama_url, llm_ollama_model],
        outputs=[llm_ollama_model, llm_setup_status],
        api_name="llm_refresh_ollama",
    )
    llm_save_btn.click(
        llm_save_settings,
        inputs=llm_cfg_inputs,
        outputs=[llm_setup_status],
        api_name="llm_save",
        queue=False,
    )
    llm_test_btn.click(
        llm_test_connection,
        inputs=llm_cfg_inputs,
        outputs=[llm_setup_status],
        api_name="llm_test",
    )
    llm_scan_btn.click(
        llm_scan_photo,
        inputs=[input_mode, input_image, multi_images, video_state, video_pick, llm_goal] + llm_cfg_inputs,
        outputs=[llm_rec_state, llm_rec_md, llm_apply_btn],
        api_name="llm_scan",
    )
    llm_apply_btn.click(
        llm_apply_recommendation,
        inputs=[llm_rec_state],
        outputs=llm_apply_outputs,
        api_name="llm_apply",
        queue=False,
    )

    generate_btn.click(
        fn=run_pipeline,
        inputs=[
            input_image,
            input_mode,
            multi_images,
            multi_image_mode,
            remove_bg,
            seed,
            ss_steps,
            ss_cfg,
            slat_steps,
            slat_cfg,
            simplify,
            texture_size,
            texture_mode,
            target_size_mm,
            size_axis,
            target_faces,
            export_quads,
            quad_faces,
            flatten,
            cut_mm,
            bg_model,
            clean_mask,
            remove_enclosed,
            bg_tolerance,
            render_video,
            video_seconds,
            sel_state,
            run_name,
            output_dir,
            save_history,
            auto_select,
            scale_mode,
            turntable_mm,
            known_height_mm,
            quality_preset,
            video_state,
            video_pick,
            cleanup,
            cleanup_color,
            cleanup_shadows,
            cleanup_feather,
            feather_px,
            video_resolution,
            video_bg,
            video_mode,
            video_gif,
            quad_align,
            quad_feature_angle,
            quad_group_flat,
            quad_flat_angle,
            quad_adaptive,
            cad_nurbs,
            nurbs_tolerance,
            nurbs_spacing,
            hard_surface,
            hard_surface_strength,
            llm_rec_state,
        ],
        outputs=[
            processed_image, model_viewer, glb_file, obj_file, stl_file, ply_file, quad_file, info_box,
            raw_mesh, reexport_btn, video_player, video_file, run_folder, scale_md, scale_state, gif_file,
            regions_md, regions_viewer, nurbs_file, step_file,
        ],
    )

    preview_btn.click(
        fn=run_preview,
        inputs=[input_image, input_mode, multi_images, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance,
                sel_state, auto_select, quality_preset, video_state, video_pick],
        outputs=[processed_image, info_box],
        api_name="preview_cutout",
    )

    cleanup_preview_btn.click(
        fn=run_cleanup_preview,
        inputs=[input_image, input_mode, multi_images, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance,
                sel_state, auto_select, quality_preset, video_state, video_pick, cleanup_color, cleanup_shadows,
                cleanup_feather, feather_px],
        outputs=[cleanup_gallery, cleanup_info],
        api_name="preview_cleanup",
    )

    reexport_btn.click(
        fn=run_reexport,
        inputs=[raw_mesh, target_size_mm, size_axis, target_faces, export_quads, quad_faces, flatten, cut_mm,
                run_folder, scale_mode, turntable_mm, known_height_mm, scale_state, quad_align, quad_feature_angle,
                quad_group_flat, quad_flat_angle, quad_adaptive, cad_nurbs, nurbs_tolerance, nurbs_spacing,
                hard_surface, hard_surface_strength],
        outputs=[model_viewer, glb_file, obj_file, stl_file, ply_file, quad_file, info_box, scale_md,
                 regions_md, regions_viewer, nurbs_file, step_file],
    )

    sel_outputs = [sel_state, sel_photo, sel_view, sel_status]
    sel_load_inputs = [input_mode, input_image, multi_images, sel_state]
    input_image.change(selection_ui.load, inputs=sel_load_inputs, outputs=sel_outputs, api_name="sel_load")
    # gr.Gallery fires .upload (not .change) when photos are dropped into an empty gallery;
    # .change covers the clear (x) button. Both, plus a manual refresh button as a fallback.
    multi_images.upload(selection_ui.load, inputs=sel_load_inputs, outputs=sel_outputs, api_name=False)
    multi_images.change(selection_ui.load, inputs=sel_load_inputs, outputs=sel_outputs, api_name=False)
    sel_refresh.click(selection_ui.load, inputs=sel_load_inputs, outputs=sel_outputs, api_name=False)
    input_mode.change(selection_ui.load, inputs=sel_load_inputs, outputs=sel_outputs, api_name=False)
    sel_photo.change(selection_ui.switch, inputs=[sel_state, sel_photo], outputs=[sel_view, sel_status],
                     api_name="sel_switch")
    sel_view.select(selection_ui.on_select, inputs=[sel_state, sel_photo, sel_mode],
                    outputs=[sel_state, sel_view, sel_status], api_name=False)
    sel_click_btn.click(selection_ui.click, inputs=[sel_state, sel_photo, sel_mode, sel_x, sel_y],
                        outputs=[sel_state, sel_view, sel_status], api_name="sel_click")
    sel_undo.click(selection_ui.undo, inputs=[sel_state, sel_photo], outputs=[sel_state, sel_view, sel_status],
                   api_name="sel_undo")
    sel_auto_btn.click(selection_ui.auto, inputs=[sel_state, sel_photo, bg_model],
                       outputs=[sel_state, sel_view, sel_status], api_name="sel_auto")
    sel_clear.click(selection_ui.clear, inputs=[sel_state, sel_photo], outputs=[sel_state, sel_view, sel_status],
                    api_name="sel_clear")

    e2d_mode.change(
        _e2d_mode_visibility,
        inputs=[e2d_mode],
        outputs=[e2d_sil_group, e2d_inlay_group, e2d_multi_group, e2d_backing_group],
        api_name=False,
    )
    e2d_llm_scan_btn.click(
        llm_scan_2d,
        inputs=[e2d_image, e2d_llm_goal] + llm_cfg_inputs,
        outputs=[e2d_llm_state, e2d_llm_md, e2d_llm_apply_btn],
        api_name="extrude2d_llm_scan",
    )
    e2d_llm_apply_btn.click(
        llm_apply_2d,
        inputs=[e2d_llm_state],
        outputs=[
            e2d_mask_source, e2d_threshold, e2d_mask_smooth_px, e2d_min_speckle_mm2, e2d_mode,
            e2d_simplify_mm, e2d_clearance_mm, e2d_base_thick_mm, e2d_num_layers, e2d_layer_step_mm,
            e2d_height_direction, e2d_backing_thick_mm, e2d_backing_margin_mm,
            e2d_sil_group, e2d_inlay_group, e2d_multi_group, e2d_backing_group, e2d_llm_md,
        ],
        api_name="extrude2d_llm_apply",
    )
    e2d_run_btn.click(
        run_extrude2d_ui,
        inputs=[
            e2d_image, e2d_mask_source, e2d_threshold, e2d_mode, e2d_size_mm, e2d_simplify_mm,
            e2d_thickness_mm, e2d_draft_deg, e2d_bevel_mm, e2d_add_loop, e2d_loop_hole_mm, e2d_loop_wall_mm,
            e2d_clearance_mm, e2d_base_thick_mm, e2d_recess_mm, e2d_margin_mm, e2d_inlay_thick_mm,
            e2d_base_shape, e2d_num_layers, e2d_layer_step_mm, e2d_min_wall_mm, e2d_export_obj, output_dir,
            e2d_mask_smooth_px, e2d_min_speckle_mm2, e2d_backing_thick_mm, e2d_backing_margin_mm,
            e2d_height_direction,
        ],
        outputs=[
            e2d_contour_img, e2d_viewer, e2d_info, e2d_stl_file, e2d_stl_insert_file,
            e2d_step_file, e2d_step_base_file, e2d_step_insert_file,
            e2d_obj_file, e2d_svg_file, e2d_dxf_file, e2d_manifest_file,
        ],
        api_name="extrude2d_run",
    )

    batch_load.click(batch_queue, inputs=[batch_files, batch_folder, batch_recursive, batch_subfolders],
                     outputs=[batch_jobs, batch_msg], api_name="batch_queue", queue=False)
    batch_start.click(_batch_api_fn(), inputs=[batch_files, batch_folder, batch_recursive] + settings_inputs
                      + [batch_subfolders, batch_jobs],
                      outputs=[batch_summary, batch_table, batch_rows, batch_report], api_name="batch_run",
                      concurrency_limit=None)
    batch_stop.click(batch_cancel, outputs=[batch_msg], api_name="batch_cancel", queue=False)
    batch_refresh.click(batch_status, outputs=[batch_summary, batch_table, batch_rows, batch_report],
                        api_name="batch_status", queue=False)

    hist_outputs = [hist_gallery, hist_runs, hist_root, hist_details, hist_sel, hist_load, hist_open]
    hist_refresh.click(history_list, inputs=[output_dir], outputs=hist_outputs, api_name="history_list")
    tabs.select(history_on_tab, inputs=[output_dir], outputs=hist_outputs, api_name=False)
    hist_gallery.select(history_select, inputs=[hist_runs], outputs=[hist_details, hist_sel, hist_load, hist_open],
                        api_name=False)
    hist_open.click(history_open, inputs=[hist_sel], outputs=[hist_details], api_name=False)
    hist_load.click(
        history_load, inputs=[hist_sel],
        outputs=[processed_image, model_viewer, glb_file, obj_file, stl_file, ply_file, quad_file, info_box,
                 raw_mesh, reexport_btn, video_player, video_file, run_folder, tabs, scale_md, scale_state, gif_file,
                 regions_md, regions_viewer, nurbs_file, step_file],
        api_name="history_load",
    )

    gr.Markdown("*Open-source · MIT · Powered by TRELLIS · Select object: SAM 2 (Meta, Apache-2.0)*")


if __name__ == "__main__":
    # Local only by default (the app reads and writes local folders: outputs,
    # batch folders). IMG3D_HOST=0.0.0.0 makes it reachable from the network.
    demo.launch(server_name=os.environ.get("IMG3D_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("IMG3D_PORT", "7860")),
                favicon_path=ui_theme.FAVICON)
