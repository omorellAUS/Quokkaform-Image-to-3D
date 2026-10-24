"""
Image preprocessing, mesh generation (TRELLIS), and export helpers.
"""

import os
import shutil
import tempfile
import traceback
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import trimesh
from PIL import Image

from .exporter import export_meshes
from .model import MAX_IMAGES, generate_trellis_mesh, get_pipeline
from .runtime import StageTimer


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
) -> trimesh.Trimesh:
    """Run TRELLIS on already preprocessed image(s) and clean up the mesh."""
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
    )

    with timer.stage("Clean-up", 0.88):
        mesh = mesh.copy()
        mesh.remove_unreferenced_vertices()

        if hasattr(mesh, "remove_degenerate_faces"):
            mesh.remove_degenerate_faces()
        elif hasattr(mesh, "nondegenerate_faces"):
            mesh.update_faces(mesh.nondegenerate_faces())

        # Drop only tiny disconnected fragments; keep legit multi-part objects.
        mesh = remove_small_components(mesh)

        mesh.fix_normals()
    return mesh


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
) -> Tuple[Union[Image.Image, List[Image.Image]], dict, str, str]:
    """Image(s) -> (image(s) fed to TRELLIS, {format: path}, info text, raw mesh path).

    input_image is one image or a list of 1-6 views of the same object
    (several views use TRELLIS multi-image conditioning, multi_image_mode
    'stochastic' or 'multidiffusion'). The first return value is a list
    when a list was given. Background removal applies to every image.

    The raw TRELLIS mesh is saved as raw.glb so export_from_raw() can
    re-export it at another size/triangle count without running TRELLIS.
    The info text ends with per-stage timings and peak VRAM; progress is an
    optional callable(fraction, description) told about each stage.
    """
    images = [input_image] if isinstance(input_image, Image.Image) else list(input_image)
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"Use 1 to {MAX_IMAGES} images, got {len(images)}.")
    timer = StageTimer(progress)
    label = "Preprocess" if len(images) == 1 else f"Preprocess ({len(images)} images)"
    with timer.stage(label, 0.0):
        processed = [preprocess(im, remove_bg) for im in images]
    mesh = generate_mesh(
        processed if len(processed) > 1 else processed[0],
        seed=seed,
        simplify=simplify,
        texture_size=texture_size,
        sparse_structure_sampler_params=sparse_structure_sampler_params,
        slat_sampler_params=slat_sampler_params,
        timer=timer,
        texture_mode=texture_mode,
        multi_image_mode=multi_image_mode,
    )
    with timer.stage("Exports", 0.92):
        raw_path = save_raw_mesh(mesh)
        paths, info = export_meshes(
            mesh,
            list(formats),
            target_size_mm=target_size_mm,
            size_axis=size_axis,
            target_faces=target_faces,
            quad_faces=quad_faces,
            flatten=flatten,
            cut_mm=cut_mm,
        )
    if len(images) > 1:
        info = f"Input: {len(images)} images, multi-image mode '{multi_image_mode}' (experimental)\n" + info
    if isinstance(input_image, Image.Image):
        processed = processed[0]
    return processed, paths, info + "\n" + timer.summary(), raw_path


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
) -> Tuple[dict, str]:
    """Re-export a mesh saved by generate_and_export(); TRELLIS is not run."""
    if not raw_path or not os.path.isfile(raw_path):
        raise FileNotFoundError("No generated mesh to re-export; generate a model first.")
    timer = StageTimer(progress)
    with timer.stage("Load saved mesh", 0.0):
        mesh = trimesh.load(raw_path, force="mesh", process=False)
    with timer.stage("Exports", 0.2):
        paths, info = export_meshes(
            mesh,
            list(formats),
            target_size_mm=target_size_mm,
            size_axis=size_axis,
            target_faces=target_faces,
            quad_faces=quad_faces,
            flatten=flatten,
            cut_mm=cut_mm,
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
    )
    # No re-export from this entry point: drop the saved raw mesh.
    shutil.rmtree(os.path.dirname(raw_path), ignore_errors=True)
    return processed, paths
