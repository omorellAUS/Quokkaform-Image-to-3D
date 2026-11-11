"""CAD quads come from the less simplified TRELLIS mesh when the run kept one."""
import numpy as np
import trimesh

from app.backend.exporter import export_meshes


def test_quads_use_the_less_simplified_cad_source(tmp_path):
    coarse = trimesh.creation.icosphere(subdivisions=2, radius=0.5)      # Y-up raw units
    fine = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    raw = coarse.copy()
    raw.metadata["cad_source"] = fine
    stats = {}
    paths, info = export_meshes(raw, ["stl"], output_dir=str(tmp_path), target_size_mm=50.0,
                                quad_faces=2000, stats=stats)
    assert stats.get("cad_source_faces") == len(fine.faces)
    assert "less simplified mesh" in info
    q = trimesh.load(paths["quad_obj"], force="mesh")
    # the fine sphere is round: quad corners sit on radius 25 mm, not on the coarse facets
    c = q.vertices - q.bounds.mean(axis=0)
    r = np.linalg.norm(c, axis=1)
    assert abs(r.mean() - 25.0) < 0.15 and r.std() < 0.1


def test_without_cad_source_the_print_mesh_is_used(tmp_path):
    raw = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    stats = {}
    paths, info = export_meshes(raw, ["stl"], output_dir=str(tmp_path), target_size_mm=50.0,
                                quad_faces=2000, stats=stats)
    assert "cad_source_faces" not in stats and "less simplified" not in info
