import os
import sys
import traceback
from pathlib import Path

# Force project root onto sys.path so "app" imports work when run as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from app import download_models, selection_ui
from app.backend import envcheck, settings_store
from app.backend.background import BG_MODELS, DEFAULT_BG_MODEL, DEFAULT_TOLERANCE, check_bg_model
from app.backend.errors import check_image, friendly_message
from app.backend.exporter import check_target_faces
from app.backend.model import MAX_IMAGES, MULTI_IMAGE_MODES, check_simplify, check_video_seconds
from app.backend.selection import SAM_DOWNLOAD_MB
from app.backend.processor import check_tolerance, export_from_raw, finish_video, preview_cutout, run_generation
from app.backend.runtime import free_cuda, release_exception
from app.backend.texturing import DEFAULT_TEXTURE_MODE, TEXTURE_MODES, check_texture_mode


MAX_SEED = 2**31 - 1


_gallery_images = selection_ui._gallery_images


def _collect_images(input_mode, input_image, multi_images):
    """Images to send to TRELLIS for the chosen input mode (1-6) or gr.Error."""
    if input_mode == "multi":
        images = _gallery_images(multi_images)
        if not images:
            raise gr.Error("Multiple images: upload 2 to 6 photos of the same object first.")
        if len(images) > MAX_IMAGES:
            raise gr.Error(f"Too many photos: {len(images)} uploaded, the maximum is {MAX_IMAGES}.")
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
    progress=gr.Progress(),
):
    images = _collect_images(input_mode, input_image, multi_images)
    try:
        check_target_faces(target_faces)
        texture_mode = check_texture_mode(texture_mode)
        if multi_image_mode not in MULTI_IMAGE_MODES:
            raise ValueError(f"Unknown multi-image mode '{multi_image_mode}'.")
        bg_model = check_bg_model(bg_model)
        bg_tolerance = check_tolerance(bg_tolerance)
        check_video_seconds(video_seconds)
        check_simplify(simplify)
    except ValueError as e:
        raise gr.Error(str(e)) from e

    try:
        result = run_generation(
            images,
            multi_image_mode=multi_image_mode,
            remove_bg=remove_bg,
            seed=int(seed),
            simplify=float(simplify),
            texture_size=int(texture_size),
            texture_mode=texture_mode,
            sparse_structure_sampler_params={
                "steps": int(ss_steps),
                "cfg_strength": float(ss_cfg),
            },
            slat_sampler_params={
                "steps": int(slat_steps),
                "cfg_strength": float(slat_cfg),
            },
            target_size_mm=float(target_size_mm or 0),
            size_axis=size_axis,
            target_faces=int(target_faces or 0),
            quad_faces=int(quad_faces or 0) if export_quads else 0,
            flatten=bool(flatten),
            cut_mm=float(cut_mm or 0),
            bg_model=bg_model,
            clean_mask=bool(clean_mask),
            remove_enclosed=bool(remove_enclosed),
            bg_tolerance=bg_tolerance,
            render_video=bool(render_video),
            video_seconds=float(video_seconds or 12),
            selections=selection_ui.selections_for(images, sel_state),
            progress=lambda frac, desc: progress(frac, desc=desc),
        )
    except Exception as e:
        # Full traceback to the console, readable message in the UI.
        raise _ui_error(e, "Generation", dict(
            texture_mode=texture_mode, texture_size=texture_size, render_video=render_video,
            n_images=len(images), multi_image_mode=multi_image_mode)) from None
    finally:
        free_cuda()

    def outputs(video, info):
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
        )

    if result.video_job is None:
        yield outputs(None, result.full_info)
        return
    # Meshes first: the downloads are usable while the video renders.
    yield outputs(None, result.info + "\n360° preview video: rendering ... (the downloads above are ready)")
    video = finish_video(result, progress=lambda frac, desc: progress(frac, desc=desc))
    yield outputs(video, result.full_info)


def run_preview(
    input_image, input_mode, multi_images, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance,
    sel_state=None,
):
    """Show the image(s) TRELLIS would get (background removal + clean-up + framing), no TRELLIS."""
    images = _collect_images(input_mode, input_image, multi_images)
    try:
        bg_model = check_bg_model(bg_model)
        bg_tolerance = check_tolerance(bg_tolerance)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    try:
        processed, info = preview_cutout(
            images, remove_bg=remove_bg, bg_model=bg_model, clean_mask=bool(clean_mask),
            remove_enclosed=bool(remove_enclosed), bg_tolerance=bg_tolerance,
            selections=selection_ui.selections_for(images, sel_state),
        )
    except Exception as e:
        raise _ui_error(e, "Preview") from None
    return processed, "Preview only (TRELLIS not run)\n" + info


def run_reexport(
    raw_path, target_size_mm, size_axis, target_faces, export_quads, quad_faces, flatten, cut_mm,
    progress=gr.Progress(),
):
    """Regenerate every download from the last raw mesh, without TRELLIS."""
    if not raw_path:
        raise gr.Error("Nothing to re-export yet: click 'Generate 3D' first.")
    try:
        check_target_faces(target_faces)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    try:
        paths, info = export_from_raw(
            raw_path,
            target_size_mm=float(target_size_mm or 0),
            size_axis=size_axis,
            target_faces=int(target_faces or 0),
            quad_faces=int(quad_faces or 0) if export_quads else 0,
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
    return (
        paths.get("glb"),
        paths.get("glb"),
        paths.get("obj"),
        paths.get("stl"),
        paths.get("ply"),
        paths.get("quad_obj"),
        info,
    )


def _env_report():
    rows = download_models.status()
    report = envcheck.environment_report(download_models.missing_mb(rows), download_models.hf_cache_dir())
    report["models"] = rows
    return report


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
            "**Setup > Models** and press **Download missing models** (progress shown), or close the app and "
            "run `start.bat --download-models`."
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


with gr.Blocks(title="Free Image-to-3D") as demo:
    gr.Markdown(
        """
        # Free Image-to-3D
        Upload a photo of a real object (or 2-6 photos of it from different sides). The app removes
        the background, runs TRELLIS (microsoft/TRELLIS-image-large) on your NVIDIA GPU, and gives you a
        downloadable textured 3D mesh.

        **Tips**
        - Use a clear, well-lit photo of a single object
        - White or simple backgrounds work best (or upload a PNG with a transparent background)
        - More sampling steps = slightly better quality but slower
        """
    )

    banner = gr.Markdown(_banner_text(), visible=bool(_banner_text()), elem_id="setup-banner")

    with gr.Tab("Create", id="create"), gr.Row():
        with gr.Column():
            input_mode = gr.Radio(
                choices=[("Single image", "single"), (f"Multiple images (2-{MAX_IMAGES}, experimental)", "multi")],
                value="single",
                label="Input",
            )
            with gr.Group(visible=True) as single_group:
                input_image = gr.Image(type="pil", image_mode="RGBA", label="Upload image")
            with gr.Group(visible=False) as multi_group:
                multi_images = gr.Gallery(
                    label=f"Upload 2-{MAX_IMAGES} photos of the same object",
                    type="pil", format="png", columns=3, height=300, interactive=True,
                )
                multi_image_mode = gr.Dropdown(
                    choices=[("Stochastic (default)", "stochastic"), ("Multidiffusion", "multidiffusion")],
                    value="stochastic",
                    label="Multi-image mode",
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
            input_mode.change(
                lambda mode: (gr.update(visible=mode == "single"), gr.update(visible=mode == "multi")),
                inputs=input_mode,
                outputs=[single_group, multi_group],
            )
            remove_bg = gr.Checkbox(value=True, label="Remove background")
            with gr.Accordion("Background removal", open=False):
                bg_model = gr.Dropdown(
                    choices=[(label, key) for key, (label, _) in BG_MODELS.items()],
                    value=DEFAULT_BG_MODEL,
                    label="Background model",
                    info="Downloaded once on first use (to ~/.u2net). Runs on the CPU: BiRefNet lite takes "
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
                         "faces of 0.95) but hole filling, UV unwrap and texture bake get slower and files bigger.",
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
                with gr.Row():
                    export_quads = gr.Checkbox(value=False, label="Also export quad mesh (OBJ)")
                    quad_faces = gr.Number(value=2000, minimum=100, precision=0, label="Target quad count")

            render_video = gr.Checkbox(
                value=False, label="Render 360° preview video",
                info="Turntable MP4, one rotation (colour + normals; normals only with Texture bake None). "
                "Adds about 30-50 s on an RTX 3060.",
            )
            video_seconds = gr.Slider(
                4, 15, value=12, step=1, label="Video length (s)",
                info="One slow rotation; longer videos spin slower (at most 120 frames are rendered).",
            )

            with gr.Accordion("Print size", open=True):
                with gr.Row():
                    target_size_mm = gr.Number(
                        value=100, minimum=0, label="Target size (mm), 0 = keep raw size"
                    )
                    size_axis = gr.Dropdown(
                        choices=[
                            ("Longest side", "longest"),
                            ("Width X", "x"),
                            ("Depth Y", "y"),
                            ("Height Z", "z"),
                        ],
                        value="longest",
                        label="Applies to",
                    )
                with gr.Row():
                    flatten = gr.Checkbox(value=False, label="Flatten base")
                    cut_mm = gr.Number(value=1.0, minimum=0.1, label="Cut height (mm)")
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

            generate_btn = gr.Button("Generate 3D", variant="primary")
            reexport_btn = gr.Button(
                "Re-export with these settings (no regeneration)", interactive=False
            )
            with gr.Row():
                reset_settings_btn = gr.Button("Reset settings to defaults", size="sm", scale=0)
                settings_status = gr.Markdown(
                    "Settings are remembered between sessions (saved when you generate).")
            raw_mesh = gr.State(None)  # path of the last raw TRELLIS mesh (per session)

        with gr.Column():
            processed_image = gr.Gallery(label="Processed input(s) (fed to TRELLIS)", columns=3, height=200)
            model_viewer = gr.Model3D(label="3D Preview (GLB)")
            glb_file = gr.File(label="Download GLB")
            obj_file = gr.File(label="Download OBJ")
            stl_file = gr.File(label="Download STL")
            ply_file = gr.File(label="Download PLY")
            quad_file = gr.File(label="Download quad mesh (OBJ)")
            video_player = gr.Video(label="360° preview video", interactive=False)
            video_file = gr.File(label="Download 360° video (MP4)")
            info_box = gr.Textbox(label="Export info (size, triangles, timings, VRAM)", lines=6, interactive=False)

    with gr.Tab("Setup", id="setup"):
        with gr.Accordion("Models", open=True):
            gr.Markdown(
                "All models the app uses, downloaded once (Hugging Face cache, torch hub cache and `~/.u2net`). "
                "Downloading them here, or with `start.bat --download-models`, avoids a long silent wait on the "
                "first generation. Other background models (BiRefNet full, IS-Net, U2-Net) download when first "
                "chosen."
            )
            models_md = gr.Markdown(download_models.status_markdown(ENV_REPORT["models"]))
            models_btn = gr.Button("Download missing models", variant="primary")
            models_result = gr.Markdown()
        with gr.Accordion("System check", open=True):
            env_md = gr.Markdown(envcheck.format_report(ENV_REPORT))
            env_btn = gr.Button("Run the check again", size="sm")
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
    }
    SETTING_KEYS[:] = [k for k in settings_store.KEYS if k in setting_components]
    settings_inputs = [setting_components[k] for k in SETTING_KEYS]
    demo.load(ui_load_settings, outputs=settings_inputs, api_name=False, queue=False)
    for _btn in (generate_btn, reexport_btn, preview_btn):
        _btn.click(ui_save_settings, inputs=settings_inputs, api_name=False, queue=False, show_progress="hidden")
    reset_settings_btn.click(ui_reset_settings, outputs=settings_inputs + [settings_status], api_name=False)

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
        ],
        outputs=[
            processed_image, model_viewer, glb_file, obj_file, stl_file, ply_file, quad_file, info_box,
            raw_mesh, reexport_btn, video_player, video_file,
        ],
    )

    preview_btn.click(
        fn=run_preview,
        inputs=[input_image, input_mode, multi_images, remove_bg, bg_model, clean_mask, remove_enclosed, bg_tolerance,
                sel_state],
        outputs=[processed_image, info_box],
        api_name="preview_cutout",
    )

    reexport_btn.click(
        fn=run_reexport,
        inputs=[raw_mesh, target_size_mm, size_axis, target_faces, export_quads, quad_faces, flatten, cut_mm],
        outputs=[model_viewer, glb_file, obj_file, stl_file, ply_file, quad_file, info_box],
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
    sel_clear.click(selection_ui.clear, inputs=[sel_state, sel_photo], outputs=[sel_state, sel_view, sel_status],
                    api_name="sel_clear")

    gr.Markdown("*Open-source · MIT · Powered by TRELLIS · Select object: SAM 2 (Meta, Apache-2.0)*")


if __name__ == "__main__":
    # Local only by default (the app reads and writes local folders: outputs,
    # batch folders). IMG3D_HOST=0.0.0.0 makes it reachable from the network.
    demo.launch(server_name=os.environ.get("IMG3D_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("IMG3D_PORT", "7860")))
