"""NURBS .3dm export (rhino3dm): planar faces for flat groups, degree-3 NURBS for curved
groups, deviation from the source mesh, re-read of the file, exporter wiring."""
import os
import tempfile

import numpy as np
import pytest

rhino3dm = pytest.importorskip("rhino3dm")

from app.backend import cad_nurbs as cn, cad_quads as cq, exporter  # noqa: E402
from tests.fakes import cad_shapes as shp  # noqa: E402

_cache = {}
MAKERS = {"fillet": shp.fillet_box, "cylinder": shp.cylinder, "chamfer": shp.chamfer_cube,
          "nfillet": lambda: shp.noisy(shp.fillet_box(), 0.05)}


def nurbs(name, target, tol=0.2, spacing=5.0):
    key = (name, target, tol, spacing)
    if key not in _cache:
        mkey = ("mesh", name, target)
        if mkey not in _cache:
            _cache[mkey] = cq.cad_quad_mesh(MAKERS[name](), target, return_source=True)
        v, polys, rep, src = _cache[mkey]
        path = os.path.join(tempfile.mkdtemp(prefix="nurbs_test_"), "model_nurbs.3dm")
        r = cn.export_3dm(path, v, polys, rep["groups"], src, tol, spacing)
        _cache[key] = (r, rep, src)
    return _cache[key]


def test_bspline_basics():
    k = cn.knots(6)
    assert len(k) == 6 + 4 and list(k[:4]) == [0] * 4 and list(k[-4:]) == [1] * 4
    u, v = np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 12))
    uv = np.column_stack([u.ravel(), v.ravel()])
    xyz = np.column_stack([10 * uv[:, 0], 5 * uv[:, 1], 2 * uv[:, 0] * uv[:, 1]])
    ctrl = cn.fit_surface(uv, xyz, 5, 5, smooth=0.0)        # a bilinear patch is reproduced exactly
    assert np.abs(cn.evaluate(ctrl, uv[:, 0], uv[:, 1]) - xyz).max() < 1e-6
    t = uv[:, 0] * 2 * np.pi
    cyl = np.column_stack([np.cos(t) * 10, np.sin(t) * 10, uv[:, 1] * 20])
    ctrl = cn.fit_surface(uv, cyl, 12, 4, closed_u=True)    # closed band: u=0 and u=1 edges coincide
    assert np.abs(ctrl[0] - ctrl[-1]).max() < 1e-9


@pytest.mark.parametrize("name,planes,curved", [("fillet", 6, 4), ("cylinder", 2, 1)])
@pytest.mark.parametrize("target", [1000, 5000])
def test_deviation_within_tolerance(name, planes, curved, target):
    r, rep, src = nurbs(name, target)
    assert r["planes"] == planes and r["nurbs"] == curved and r["meshes"] == 0, r["notes"]
    assert r["within"], [(f["group"], f["max"]) for f in r["faces"]]
    assert r["max"] <= 0.2 and r["rms"] <= 0.03
    assert r["edge_gap"] <= 0.25           # neighbouring faces meet closely (stitchable)
    assert r["joined"] is False            # best-effort: separate faces


def test_tighter_tolerance_adds_control_points():
    # coarse start (20 mm spacing): the tight tolerance has to refine, the loose one not
    loose, _, _ = nurbs("fillet", 5000, tol=1.0, spacing=20.0)
    tight, _, _ = nurbs("fillet", 5000, tol=0.03, spacing=20.0)

    def n(r):
        return sum(int(np.prod(f["ctrl"])) for f in r["faces"] if f["kind"] == "nurbs")

    assert n(tight) > n(loose)
    assert tight["max"] <= loose["max"] + 1e-9


def test_planar_only_shape():
    r, rep, _ = nurbs("chamfer", 1000)
    assert r["planes"] == 26 and r["nurbs"] == 0 and r["max"] < 1e-6


def test_noisy_fillet_writes_and_reports():
    r, rep, _ = nurbs("nfillet", 2000)
    assert r["planes"] + r["nurbs"] + r["meshes"] == len(set(rep["groups"]))
    assert r["rms"] < 0.15                 # noise sigma 0.05 mm


def test_3dm_reread():
    import trimesh

    r, rep, src = nurbs("fillet", 1000)
    back = cn.read_3dm(r["path"])
    assert back["units"].endswith("Millimeters")
    objs = back["objects"]
    assert sorted(o["name"] for o in objs) == sorted(set(rep["groups"]))
    for o in objs:
        assert o["type"] == "Brep" and o["valid"]
        if o["name"].startswith("flat"):
            assert o["layer"] == "Flat faces" and o["planar"]
        else:
            assert o["layer"] == "NURBS surfaces" and o["degree"] == (3, 3) and not o["planar"]
            assert 4 <= min(o["ctrl"]) and max(o["ctrl"]) <= cn.MAX_CTRL
    # the stored surfaces are where the mesh is: sample each curved face from the file
    f = rhino3dm.File3dm.Read(r["path"])
    for o in f.Objects:
        if o.Attributes.Name.startswith("curved"):
            s = o.Geometry.Surfaces[0]
            du, dv = s.Domain(0), s.Domain(1)
            pts = [s.PointAt(du.T0 + (du.T1 - du.T0) * a, dv.T0 + (dv.T1 - dv.T0) * b)
                   for a in np.linspace(0, 1, 9) for b in np.linspace(0, 1, 9)]
            P = np.array([[p.X, p.Y, p.Z] for p in pts])
            _, d, _ = trimesh.proximity.closest_point(src, P)
            assert d.max() < 0.25


def test_options_clamped():
    assert cn.check_nurbs_options(0, 1000) == (0.01, 50.0)
    with pytest.raises(ValueError):
        cn.check_nurbs_options("a", 1)


def test_exporter_writes_obj_groups_preview_and_3dm(tmp_path):
    import trimesh

    raw = shp.fillet_box()
    raw.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # Y-up like TRELLIS
    stats = {}
    paths, info = exporter.export_meshes(
        raw, ["glb", "stl"], output_dir=str(tmp_path), target_size_mm=60, quad_faces=2000, stats=stats,
        cad_options=dict(align=True, feature_angle=30, group_flat=True, flat_angle=5, adaptive=True, nurbs=True,
                         nurbs_tolerance=0.2, nurbs_spacing=5))
    for k in ("quad_obj", "quad_groups_glb", "cad_3dm"):
        assert k in paths, (k, info)
    assert (tmp_path / "model_quads.mtl").is_file()
    st = stats["cad_quads"]
    assert st["regions"] == 10 and st["flat"] == 6 and st["curved"] == 4 and st["mode"] == "feature"
    assert st["nurbs"]["within"] and st["nurbs"]["planes"] == 6 and st["nurbs"]["nurbs"] == 4
    assert "10 regions" in info and "NURBS .3dm:" in info
    assert len(cn.read_3dm(paths["cad_3dm"])["objects"]) == 10
    # grouping off: no preview / groups, and the .3dm is skipped with a reason
    paths2, info2 = exporter.export_meshes(
        raw, ["stl"], output_dir=str(tmp_path / "b"), target_size_mm=60, quad_faces=1000,
        cad_options=dict(align=False, group_flat=False, nurbs=True))
    assert "cad_3dm" not in paths2 and "quad_groups_glb" not in paths2
    assert "NURBS .3dm not written" in info2


def test_organic_closed_shape_is_cut_into_fitted_patches(tmp_path):
    """Godzilla regression (1.0.0): a smooth closed shape was one curved region, so the
    .3dm was a single mesh fallback reported as 'deviation 0.000 mm'."""
    import trimesh
    from app.backend import cad_quads as cq, cad_nurbs as cn

    s = trimesh.creation.icosphere(4, radius=30)
    s.vertices[:, 2] *= 1.6
    v, polys, rep, src = cq.cad_quad_mesh(s, 4000, align=False, return_source=True)
    assert rep["features"]["regions"] > 1 and rep["features"].get("split")
    assert "one smooth closed surface" in rep["features"]["note"]
    r = cn.export_3dm(str(tmp_path / "o.3dm"), v, polys, rep["groups"], src)
    assert r["nurbs"] >= 1 and r["fitted_area"] > 0.5
    assert "of the surface fitted" in cn.report_line(r)


def test_report_without_any_fit_says_so():
    from app.backend import cad_nurbs as cn

    rep = dict(planes=0, nurbs=0, meshes=1, max=0.0, rms=0.0, edge_gap=0.0, tolerance=0.2, within=True,
               notes=["curved_001: kept as mesh (0 outlines)"], fitted_area=0.0)
    line = cn.report_line(rep)
    assert "0.000" not in line and "deviation n/a" in line and "0 outlines" in line


def test_nurbs_alloc_budget_and_bounded_memory_on_large_curved_region(tmp_path):
    """Toothless .3dm OOM regression: pre-fit allocation guard & bounded proximity on large/mismatched meshes."""
    import trimesh

    # 1. Pre-allocation budget guard rejects oversized (n_points, nu, nv) before allocating
    with pytest.raises(cn.NurbsError, match="memory budget"):
        cn._check_alloc_budget(n_points=500_000, nu=40, nv=40, max_bytes=16 * 1024 * 1024)

    # 2. High-aspect sculpted curved mesh + deliberately mismatched clipped quad mesh
    #    (the exact geometry that previously blew up trimesh.proximity.closest_point to 5.9 GiB)
    tall = trimesh.creation.icosphere(4, radius=25.0)
    tall.vertices[:, 2] = (tall.vertices[:, 2] + 25.0) * 2.0  # 50 x 50 x 100 mm
    stub = trimesh.creation.cylinder(radius=16.0, height=28.0, sections=32)
    stub.apply_translation((0.0, 0.0, 14.0))
    v_s, polys_s, rep_s = cq.cad_quad_mesh(stub, target_quads=1000, align=True, group_flat=True)

    out_path = str(tmp_path / "bounded.3dm")
    res = cn.export_3dm(out_path, v_s, polys_s, rep_s["groups"], tall)
    assert res["status"] in {"fitted", "partial", "na"}
    assert isinstance(res["note"], str) and len(res["note"]) > 0
    # Verify _assign_samples respects explicit point caps
    assigned = cn._assign_samples(v_s, polys_s, rep_s["groups"], tall, spacing=0.5)
    for g, pts in assigned.items():
        assert len(pts) <= cn.MAX_PATCH_SAMPLES


def test_report_line_shows_status_badge():
    base = dict(planes=1, nurbs=51, meshes=5, max=3.140, rms=0.147, edge_gap=1.185,
                tolerance=0.2, within=False, fitted_area=0.9, notes=[])
    partial = cn.report_line({**base, "status": "partial"})
    fitted = cn.report_line({**base, "meshes": 0, "within": True, "max": 0.1, "status": "fitted"})
    na = cn.report_line(dict(planes=0, nurbs=0, meshes=1, max=0.0, rms=0.0, edge_gap=0.0,
                             tolerance=0.2, within=True, notes=["curved_001: kept as mesh (0 outlines)"],
                             fitted_area=0.0, status="na"))
    assert partial.startswith("NURBS .3dm: [partial]")
    assert fitted.startswith("NURBS .3dm: [fitted]")
    assert na.startswith("NURBS .3dm: [na]")
    # reports written before the status field still get a badge
    assert "[partial]" in cn.report_line(base)
