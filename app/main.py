import sys
import traceback
from pathlib import Path

# Force project root onto sys.path so "app" imports work when run as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from app.backend.processor import process_image


MAX_SEED = 2**31 - 1


def run_pipeline(
    input_image,
    remove_bg,
    seed,
    ss_steps,
    ss_cfg,
    slat_steps,
    slat_cfg,
    simplify,
    texture_size,
):
    if input_image is None:
        return None, None, None, None, None, None

    try:
        processed, paths = process_image(
            input_image,
            remove_bg=remove_bg,
            seed=int(seed),
            simplify=float(simplify),
            texture_size=int(texture_size),
            sparse_structure_sampler_params={
                "steps": int(ss_steps),
                "cfg_strength": float(ss_cfg),
            },
            slat_sampler_params={
                "steps": int(slat_steps),
                "cfg_strength": float(slat_cfg),
            },
        )
    except Exception as e:
        # Full traceback to the console, readable message in the UI.
        traceback.print_exc()
        raise gr.Error(f"Generation failed: {e}") from e

    return (
        processed,                  # Image fed to TRELLIS
        paths.get("glb"),           # 3D Preview
        paths.get("glb"),           # Download GLB
        paths.get("obj"),           # Download OBJ
        paths.get("stl"),           # Download STL
        paths.get("ply"),           # Download PLY
    )


with gr.Blocks(title="Free Image-to-3D") as demo:
    gr.Markdown(
        """
        # Free Image-to-3D
        Upload a photo of a real object. The app removes the background, runs TRELLIS
        (microsoft/TRELLIS-image-large) on your NVIDIA GPU, and gives you a downloadable textured 3D mesh.

        **Tips**
        - Use a clear, well-lit photo of a single object
        - White or simple backgrounds work best (or upload a PNG with a transparent background)
        - More sampling steps = slightly better quality but slower
        """
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", image_mode="RGBA", label="Upload image")
            remove_bg = gr.Checkbox(value=True, label="Remove background")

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
                simplify = gr.Slider(0.9, 0.98, value=0.95, step=0.01, label="Simplify (fraction of faces removed)")
                texture_size = gr.Slider(512, 2048, value=1024, step=512, label="Texture size")

            generate_btn = gr.Button("Generate 3D", variant="primary")

        with gr.Column():
            processed_image = gr.Image(label="Processed input (fed to TRELLIS)")
            model_viewer = gr.Model3D(label="3D Preview (GLB)")
            glb_file = gr.File(label="Download GLB")
            obj_file = gr.File(label="Download OBJ")
            stl_file = gr.File(label="Download STL")
            ply_file = gr.File(label="Download PLY")

    generate_btn.click(
        fn=run_pipeline,
        inputs=[
            input_image,
            remove_bg,
            seed,
            ss_steps,
            ss_cfg,
            slat_steps,
            slat_cfg,
            simplify,
            texture_size,
        ],
        outputs=[processed_image, model_viewer, glb_file, obj_file, stl_file, ply_file],
    )

    gr.Markdown("*Open-source · MIT · Powered by TRELLIS*")


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
