"""
Optional FastAPI backend.
"""

import io
import shutil
import traceback
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from starlette.background import BackgroundTask

from .background import BG_MODELS, DEFAULT_BG_MODEL, DEFAULT_TOLERANCE
from .errors import check_image, friendly_message
from .exporter import SIZE_AXES, check_target_faces
from .model import MAX_IMAGES, MULTI_IMAGE_MODES
from .processor import process_image
from .runtime import free_cuda, release_exception
from .selection import parse_selections
from .texturing import check_texture_mode

app = FastAPI(title="QuokkaForm API", version="1.0")

MEDIA_TYPES = {
    "glb": "model/gltf-binary",
    "obj": "model/obj",
    "stl": "model/stl",
    "ply": "application/x-ply",
}


@app.get("/")
def root():
    return {"message": "QuokkaForm Images To Mesh Expert API. POST /generate with an image."}


# Plain (sync) def: FastAPI runs it in a worker thread, so the long GPU job
# does not block the event loop.
@app.post("/generate")
def generate(
    file: Optional[UploadFile] = File(None),
    files: Optional[List[UploadFile]] = File(None),
    remove_bg: bool = Form(True),
    foreground_ratio: float = Form(0.85),
    mc_resolution: int = Form(256),
    format: str = Form("glb"),
    target_size_mm: float = Form(100.0),
    size_axis: str = Form("longest"),
    target_faces: int = Form(0),
    texture_mode: str = Form("fast"),
    multi_image_mode: str = Form("stochastic"),
    flatten_base: bool = Form(False),
    cut_height_mm: float = Form(1.0),
    bg_model: str = Form(DEFAULT_BG_MODEL),
    clean_mask: bool = Form(True),
    remove_enclosed: bool = Form(True),
    bg_tolerance: float = Form(DEFAULT_TOLERANCE),
    selections: Optional[str] = Form(None),
    auto_select: bool = Form(False),
):
    """Image(s) -> one mesh file.

    Send one image as 'file' or 1-8 views of the same object as repeated
    'files' fields (both may be combined; 'file' comes first). Several
    images use TRELLIS multi-image conditioning (experimental),
    multi_image_mode 'stochastic' (default) or 'multidiffusion'.
    flatten_base slices cut_height_mm off the bottom of STL/OBJ/PLY and caps it.
    target_size_mm (0 = raw size) scales uniformly so size_axis
    (longest, x, y or z; Z-up) has that length; STL/OBJ/PLY are in mm,
    GLB in metres. target_faces (0 = off) decimates STL/OBJ/PLY.
    texture_mode: fast (default), quality (TRELLIS optimisation) or none.
    bg_model: birefnet-general-lite (default), birefnet-general,
    isnet-general-use or u2net (TRELLIS's own). clean_mask (default true)
    thresholds the soft mask; remove_enclosed (default true) also clears
    enclosed backdrop-coloured areas within bg_tolerance (0-100, RGB
    distance). Neither applies to images that already have transparency.
    selections (optional JSON, 'Select object' with SAM 2): one entry per
    image in upload order, null = automatic background removal, e.g.
    [{"points": [[x, y, 1], [x, y, 0]], "box": [x0, y0, x1, y1]}, null];
    pixels of the original image, label 1 = keep, 0 = remove.
    auto_select (default false): for images without a selection, look for a
    hand / sleeve / other parts in the automatic mask and cut the object
    out with SAM 2 instead (falls back to automatic removal).
    """
    format = format.lower().lstrip(".")
    size_axis = size_axis.lower()
    if size_axis not in SIZE_AXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported size_axis '{size_axis}'. Use one of: {', '.join(SIZE_AXES)}",
        )
    if flatten_base and cut_height_mm <= 0:
        raise HTTPException(status_code=400, detail="cut_height_mm must be > 0")
    if target_size_mm < 0 or target_faces < 0:
        raise HTTPException(status_code=400, detail="target_size_mm and target_faces must be >= 0")
    try:
        check_target_faces(target_faces)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        texture_mode = check_texture_mode(texture_mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if format not in MEDIA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{format}'. Use one of: {', '.join(MEDIA_TYPES)}",
        )
    multi_image_mode = multi_image_mode.lower()
    if multi_image_mode not in MULTI_IMAGE_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported multi_image_mode '{multi_image_mode}'. Use one of: {', '.join(MULTI_IMAGE_MODES)}",
        )
    bg_model = bg_model.lower()
    if bg_model not in BG_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported bg_model '{bg_model}'. Use one of: {', '.join(BG_MODELS)}",
        )
    if not 0 <= bg_tolerance <= 100:
        raise HTTPException(status_code=400, detail="bg_tolerance must be between 0 and 100")
    uploads = ([file] if file is not None else []) + list(files or [])
    if not uploads:
        raise HTTPException(status_code=400, detail="Send an image as 'file' or 1-8 images as 'files'.")
    if len(uploads) > MAX_IMAGES:
        raise HTTPException(status_code=400, detail=f"Too many images: {len(uploads)}, the maximum is {MAX_IMAGES}.")

    images = []
    for upload in uploads:
        try:
            images.append(Image.open(io.BytesIO(upload.file.read())).convert("RGBA"))
            check_image(images[-1], f"Image '{upload.filename}'")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image '{upload.filename}': {e}") from e

    try:
        sels = parse_selections(selections, len(images))
        for i, (sel, im) in enumerate(zip(sels, images), 1):
            if sel is None:
                continue
            coords = [(p[0], p[1]) for p in sel["points"]]
            if sel["box"] is not None:
                coords += [tuple(sel["box"][:2]), tuple(sel["box"][2:])]
            if any(not (0 <= x <= im.width and 0 <= y <= im.height) for x, y in coords):
                raise ValueError(f"selections[{i}] has points outside the {im.width}x{im.height} image.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        _, paths = process_image(
            images[0] if len(images) == 1 else images,
            multi_image_mode=multi_image_mode,
            flatten=flatten_base,
            cut_mm=cut_height_mm,
            remove_bg=remove_bg,
            foreground_ratio=foreground_ratio,
            mc_resolution=mc_resolution,
            formats=(format,),
            target_size_mm=target_size_mm,
            size_axis=size_axis,
            target_faces=target_faces,
            texture_mode=texture_mode,
            bg_model=bg_model,
            clean_mask=clean_mask,
            remove_enclosed=remove_enclosed,
            bg_tolerance=bg_tolerance,
            selections=sels,
            auto_select=auto_select,
        )
    except Exception as e:
        traceback.print_exc()
        detail = friendly_message(e, "Generation", dict(texture_mode=texture_mode, n_images=len(images),
                                                        multi_image_mode=multi_image_mode))
        release_exception(e)  # the traceback would keep CUDA tensors alive
        raise HTTPException(status_code=500, detail=detail) from None
    finally:
        free_cuda()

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
