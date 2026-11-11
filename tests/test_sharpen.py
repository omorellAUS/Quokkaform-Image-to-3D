"""Hard-surface option: noisy flat panels get flatter, box edges stay sharp."""
import numpy as np
import trimesh

from app.backend import sharpen as sh
from app.backend.exporter import export_meshes


def _noisy_box(seed=0):
    b = trimesh.creation.box(extents=(40, 30, 20)).subdivide().subdivide().subdivide()
    b.merge_vertices()
    rng = np.random.default_rng(seed)
    b.vertices = b.vertices + rng.normal(0, 0.25, b.vertices.shape)
    return b


def _box_error(v):
    half = np.array([20, 15, 10.0])
    return np.abs(np.abs(v) - half).min(axis=1)


def test_sharpen_flattens_a_noisy_box_and_keeps_its_edges():
    b = _noisy_box()
    out, info = sh.sharpen(b, 0.6)
    assert len(out.vertices) == len(b.vertices) and np.array_equal(out.faces, b.faces)
    assert _box_error(out.vertices).mean() < 0.6 * _box_error(b.vertices).mean()
    assert info["after"]["flat_pct"] > info["before"]["flat_pct"] + 20
    assert info["planes"] >= 6
    # the 12 box edges (90°) are still there
    ang = np.degrees(out.face_adjacency_angles)
    assert (ang > 60).sum() >= 0.8 * (np.degrees(trimesh.creation.box(extents=(40, 30, 20)).subdivide().subdivide()
                                                 .subdivide().face_adjacency_angles) > 60).sum()


def test_strength_zero_is_a_no_op_and_range_is_checked():
    b = _noisy_box(1)
    out, info = sh.sharpen(b, 0.0)
    assert np.allclose(out.vertices, b.vertices)
    try:
        sh.check_strength(1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("1.5 accepted")


def test_export_hard_surface_option(tmp_path):
    raw = _noisy_box(2)
    raw.apply_scale(0.01)                      # TRELLIS-like units, Y-up
    stats = {}
    paths, info = export_meshes(raw, ["stl", "obj"], output_dir=str(tmp_path), target_size_mm=40.0,
                                quad_faces=1500, stats=stats, cad_options=dict(sharpen=0.6))
    assert "Hard-surface sharpening" in info
    assert stats["sharpen"]["planes"] >= 6
    assert "quad_obj" in paths
