"""
Image preprocessing, mesh generation (TRELLIS), and export helpers.
"""

import os
import tempfile
import traceback
from typing import List, Optional, Tuple

import numpy as np
import trimesh
from PIL import Image

from .model import generate_trellis_mesh, get_pipeline


def _has_transparency(image: Image.Image) -> bool:
    """True if the image has an alpha channel that is not fully opaque."""
    if image.mode != "RGBA":
        return False
    alpha_min, _ = image.getchannel("A").getextrema()
    return alpha_min < 255


def preprocess(input_image: Image.Image, remove_bg: bool = True) -> Image.Image:
    """Return the exact image that will be fed to TRELLIS.

    - remove_bg=True: TRELLIS's own preprocess_image (rembg u2net background
      removal unless the image already has transparency, then crop + resize
      to 518x518 on black).
    - remove_bg=False and the image already has a transparent background
      (pre-cut PNG): preprocess_image too; it uses the existing alpha and
      does not run rembg.
    - remove_bg=False otherwise: the image is used as-is (RGB).

    If TRELLIS preprocessing fails (e.g. rembg error, empty mask) a warning
    and traceback are printed and the original RGB image is used.
    """
    image = input_image
    if image.mode in ("LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        image = image.convert("RGBA")

    if remove_bg or _has_transparency(image):
        try:
            return get_pipeline().preprocess_image(image)
        except ImportError:
            raise
        except Exception as e:
            print(
                f"WARNING: TRELLIS preprocessing (background removal/cropping) failed: {e}\n"
                "WARNING: continuing with the ORIGINAL image - background NOT removed "
                "and object NOT re-framed. Mesh quality may be poor."
            )
            traceback.print_exc()

    return image.convert("RGB")


def generate_mesh(
    image: Image.Image,
    seed: int = 42,
    simplify: float = 0.95,
    texture_size: int = 1024,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
) -> trimesh.Trimesh:
    """Run TRELLIS on an already preprocessed image and clean up the mesh."""
    mesh = generate_trellis_mesh(
        image,
        seed=seed,
        simplify=simplify,
        texture_size=texture_size,
        preprocess_image=False,
        sparse_structure_sampler_params=sparse_structure_sampler_params,
        slat_sampler_params=slat_sampler_params,
    )

    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()

    if hasattr(mesh, "remove_degenerate_faces"):
        mesh.remove_degenerate_faces()
    elif hasattr(mesh, "nondegenerate_faces"):
        mesh.update_faces(mesh.nondegenerate_faces())

    # Drop small disconnected pieces (common residual planes)
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        mesh = max(components, key=lambda m: len(m.faces))

    mesh.fix_normals()
    return mesh


def export_meshes(
    mesh: trimesh.Trimesh,
    formats: List[str] = ("glb", "obj", "stl", "ply"),
    output_dir: Optional[str] = None,
) -> dict:
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="mesh_")
    os.makedirs(output_dir, exist_ok=True)

    paths = {}
    for fmt in formats:
        path = os.path.join(output_dir, f"model.{fmt}")
        mesh.export(path)
        paths[fmt] = path
    return paths


def process_image(
    input_image: Image.Image,
    remove_bg: bool = True,
    foreground_ratio: float = 0.85,
    mc_resolution: int = 256,
    formats: Tuple[str, ...] = ("glb", "obj", "stl", "ply"),
    seed: int = 42,
    simplify: float = 0.95,
    texture_size: int = 1024,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
) -> Tuple[Image.Image, dict]:
    """Image -> (image fed to TRELLIS, {format: path}).

    foreground_ratio and mc_resolution are TripoSR-era parameters kept for
    API compatibility; TRELLIS ignores them (it crops with its own fixed
    margin and does not use marching-cubes resolution).
    """
    processed = preprocess(input_image, remove_bg)
    mesh = generate_mesh(
        processed,
        seed=seed,
        simplify=simplify,
        texture_size=texture_size,
        sparse_structure_sampler_params=sparse_structure_sampler_params,
        slat_sampler_params=slat_sampler_params,
    )
    paths = export_meshes(mesh, list(formats))
    return processed, paths
