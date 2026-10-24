"""
Export helpers: orientation and placement for slicers / CAD.

Axis conventions
----------------
TRELLIS generates meshes Z-up, but postprocessing_utils.to_glb() rotates
them to Y-up for glTF (vertices @ [[1,0,0],[0,0,-1],[0,1,0]], i.e.
(x, y, z) -> (x, z, -y)). So the mesh we receive is Y-up.

- GLB stays Y-up: the glTF spec defines +Y as up.
- STL / OBJ / PLY are rotated back to Z-up, which is what slicers
  (Bambu, Prusa, Elegoo, Cura) and CAD tools such as Fusion expect.

Every export is also placed "on the build plate": centred in the two
horizontal axes with the lowest point at 0 on the up axis.
"""

import os
import tempfile
from typing import List, Optional

import numpy as np
import trimesh

# glTF Y-up -> Z-up: rotate +90 degrees about X, (x, y, z) -> (x, -z, y).
# This is the exact inverse of the rotation TRELLIS applies in to_glb().
Y_UP_TO_Z_UP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

PRINT_FORMATS = ("stl", "obj", "ply")


def place_on_plate(mesh: trimesh.Trimesh, up_axis: int) -> trimesh.Trimesh:
    """Centre the mesh on the two horizontal axes and put its lowest point at 0."""
    lo, hi = mesh.bounds
    offset = -(lo + hi) / 2.0
    offset[up_axis] = -lo[up_axis]
    mesh.apply_translation(offset)
    return mesh


def gltf_mesh(raw: trimesh.Trimesh) -> trimesh.Trimesh:
    """Mesh for GLB: Y-up (glTF spec), on the plate, texture kept."""
    mesh = raw.copy()
    return place_on_plate(mesh, up_axis=1)


def print_mesh(raw: trimesh.Trimesh) -> trimesh.Trimesh:
    """Mesh for STL/OBJ/PLY: rotated to Z-up and placed on the plate."""
    mesh = raw.copy()
    mesh.apply_transform(Y_UP_TO_Z_UP)
    return place_on_plate(mesh, up_axis=2)


def export_meshes(
    raw: trimesh.Trimesh,
    formats: List[str] = ("glb", "obj", "stl", "ply"),
    output_dir: Optional[str] = None,
) -> dict:
    """Export the raw (Y-up) TRELLIS mesh to the requested formats."""
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="mesh_")
    os.makedirs(output_dir, exist_ok=True)

    paths = {}
    if "glb" in formats:
        path = os.path.join(output_dir, "model.glb")
        gltf_mesh(raw).export(path)
        paths["glb"] = path

    if any(fmt in PRINT_FORMATS for fmt in formats):
        zmesh = print_mesh(raw)
        for fmt in formats:
            if fmt in PRINT_FORMATS:
                path = os.path.join(output_dir, f"model.{fmt}")
                zmesh.export(path)
                paths[fmt] = path
    return paths
