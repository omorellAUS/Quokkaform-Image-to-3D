"""
Optional FastAPI backend.
"""

import io
import shutil
import traceback
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from starlette.background import BackgroundTask

from .processor import process_image

app = FastAPI(title="Free Image-to-3D API", version="1.0")

MEDIA_TYPES = {
    "glb": "model/gltf-binary",
    "obj": "model/obj",
    "stl": "model/stl",
    "ply": "application/x-ply",
}


@app.get("/")
def root():
    return {"message": "Free Image-to-3D API. POST /generate with an image."}


# Plain (sync) def: FastAPI runs it in a worker thread, so the long GPU job
# does not block the event loop.
@app.post("/generate")
def generate(
    file: UploadFile = File(...),
    remove_bg: bool = Form(True),
    foreground_ratio: float = Form(0.85),
    mc_resolution: int = Form(256),
    format: str = Form("glb"),
):
    format = format.lower().lstrip(".")
    if format not in MEDIA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{format}'. Use one of: {', '.join(MEDIA_TYPES)}",
        )

    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGBA")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from e

    try:
        _, paths = process_image(
            image,
            remove_bg=remove_bg,
            foreground_ratio=foreground_ratio,
            mc_resolution=mc_resolution,
            formats=(format,),
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}") from e

    out_path = paths.get(format)
    if not out_path or not Path(out_path).exists():
        raise HTTPException(status_code=500, detail="Generation failed: no output file")

    return FileResponse(
        out_path,
        media_type=MEDIA_TYPES[format],
        filename=f"model.{format}",
        # Remove the per-request temp folder once the file has been sent.
        background=BackgroundTask(shutil.rmtree, str(Path(out_path).parent), ignore_errors=True),
    )
