"""Broken TRELLIS-like figure (thin legs on a base, holes, flipped patches, an inner
shell, loose specks): the quad OBJ must be closed, consistently outward, without
floating fragments, and stay on the original surface."""
import numpy as np
import pytest
import trimesh

from app.backend import cad_quads as cq, cad_rebuild as cr


def broken_figure(seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    base = trimesh.creation.box((60, 40, 6)); base.apply_translation((0, 0, 3)); parts.append(base)
    for x in (-12, 12):  # thin legs, separate overlapping shells like TRELLIS output
        leg = trimesh.creation.cylinder(radius=3.5, height=40, sections=24)
        leg.apply_translation((x, 0, 26)); parts.append(leg)
    body = trimesh.creation.icosphere(4, radius=20); body.vertices[:, 2] *= 1.3
    body.apply_translation((0, 0, 68)); parts.append(body)
    inner = trimesh.creation.icosphere(2, radius=8); inner.invert()
    inner.apply_translation((0, 0, 68)); parts.append(inner)  # inner shell
    m = trimesh.util.concatenate(parts)
    m = m.subdivide().subdivide() if len(m.faces) < 20000 else m
    m.vertices += rng.normal(0, 0.15, m.vertices.shape)
    f = m.faces.copy()
    f[rng.choice(len(f), len(f) // 30, replace=False)] = f[rng.choice(len(f), len(f) // 30, replace=False)][:, ::-1]
    keep = np.ones(len(f), bool)
    keep[rng.choice(len(f), len(f) // 100, replace=False)] = False  # holes
    m = trimesh.Trimesh(m.vertices, f[keep], process=False)
    specks = []
    for p in ((40, 0, 30), (-35, 10, 50), (0, 25, 10)):
        s = trimesh.creation.box((0.6, 0.6, 0.6)); s.apply_translation(p); specks.append(s)
    return trimesh.util.concatenate([m] + specks)


def _check(v, polys, rep, src):
    tris = np.array([[p[0], p[i], p[i + 1]] for p in polys for i in range(1, len(p) - 1)])
    out = trimesh.Trimesh(np.asarray(v), tris, process=False)
    assert out.is_watertight and out.is_winding_consistent
    parts = out.split(only_watertight=False)
    assert len(parts) <= 2, len(parts)  # the figure (legs fused to base and body), nothing loose
    for p in parts:
        assert p.volume > 0  # outward
        assert p.area > 0.02 * out.area  # no floating fragments
    assert rep["quad_ratio"] >= 0.95 and rep["degenerate"] == 0
    diag = np.linalg.norm(out.extents)
    _, d = cr.SurfaceDistance(src, max_edge=0.005 * diag).query(out.sample(5000))
    assert np.percentile(np.abs(d), 95) < 0.02 * diag


@pytest.mark.parametrize("target", [3000, 20000])
def test_broken_figure_closed_outward_no_fragments(target):
    m = broken_figure()
    v, polys, rep, src = cq.cad_quad_mesh(m, target, return_source=True)
    _check(v, polys, rep, src)
    assert abs(rep["faces"] / target - 1) <= 0.15
