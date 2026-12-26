"""CAD quad OBJ for Fusion 360: quad ratio, watertight / manifold, count within 15 %, mm scale, clamping."""
import numpy as np
import pytest
import trimesh

from app.backend import cad_quads as cq, exporter, settings_store as ss


def messy_sphere(seed=0):
    """Unwelded, noisy sphere with holes and a loose speck (like a raw TRELLIS mesh)."""
    rng = np.random.default_rng(seed)
    s = trimesh.creation.icosphere(5, radius=50)
    s.vertices += rng.normal(0, 0.3, s.vertices.shape)
    keep = np.ones(len(s.faces), bool)
    keep[rng.choice(len(s.faces), 40, replace=False)] = False
    s.update_faces(keep)
    s = trimesh.Trimesh(s.vertices[s.faces].reshape(-1, 3), np.arange(len(s.faces) * 3).reshape(-1, 3), process=False)
    speck = trimesh.creation.box((1, 1, 1))
    speck.apply_translation((80, 0, 0))
    return trimesh.util.concatenate([s, speck])


def test_clamp_range():
    assert (cq.QUAD_MIN, cq.QUAD_MAX) == (200, 100000)
    assert cq.QUAD_PRESETS == (1000, 5000, 20000, 50000, 100000) and cq.DEFAULT_QUADS == 20000
    assert cq.check_quad_target(50) == 200 and cq.check_quad_target(10 ** 6) == 100000
    assert cq.check_quad_target(99999) == 99999
    assert cq.check_quad_target("1234.4") == 1234 and cq.check_quad_target(None) == cq.DEFAULT_QUADS
    assert ss.validate({"quad_faces": 5})["quad_faces"] == 200
    assert ss.validate({"quad_faces": 99999})["quad_faces"] == 99999
    assert ss.validate({"quad_faces": 250000})["quad_faces"] == 100000
    assert ss.validate({})["quad_faces"] == 20000


@pytest.mark.parametrize("target", [200, 1000, 5000, 20000])
def test_quality_at_presets_and_both_ends(target):
    v, polys, rep = cq.cad_quad_mesh(messy_sphere(), target)
    assert rep["target"] == target
    assert abs(rep["faces"] / target - 1) <= 0.15, rep["faces"]
    assert rep["quad_ratio"] >= 0.95, rep
    assert rep["watertight"] and rep["boundary_edges"] == 0 and rep["nonmanifold_edges"] == 0
    assert rep["degenerate"] == 0
    assert rep["edge_cv"] < 0.35                        # even edge lengths
    assert abs(v[:, 2].min()) < 1e-9                    # on the plate


def test_out_of_range_targets_are_clamped():
    _, _, lo = cq.cad_quad_mesh(messy_sphere(), 10)
    assert lo["target"] == 200 and abs(lo["faces"] / 200 - 1) <= 0.15


def test_clean_polys_closes_holes_and_drops_bad_faces():
    # an open box made of quads: top missing; one degenerate quad; one duplicated face
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
                  [0, 0, 0]], float)                        # vertex 8 duplicates vertex 0
    f = np.array([[0, 3, 2, 1], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 8, 4, 7],
                  [4, 4, 5, 5], [0, 3, 2, 1]])
    vv, polys = cq.clean_polys(v, f)
    rep = cq.analyse(vv, polys)
    assert len(vv) == 8 and rep["watertight"] and rep["quads"] == 6 and rep["degenerate"] == 0


def test_long_hole_gets_a_fan():
    v = np.array([[np.cos(a), np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, 7)[:-1]] + [[0, 0, 1]], float)
    polys = [[i, (i + 1) % 6, 6] for i in range(6)]          # a cone without its base (6-edge hole)
    vv, out = cq.clean_polys(v, np.array(polys))
    assert cq.analyse(vv, out)["watertight"] and len(vv) == 8


def test_export_meshes_writes_mm_quad_obj(tmp_path):
    raw = trimesh.creation.icosphere(4, radius=0.5)           # Y-up raw units
    raw.vertices[:, 1] *= 2.0                                 # 1 x 2 x 1 (tall in Y = height)
    stats = {}
    paths, info = exporter.export_meshes(raw, ["stl"], str(tmp_path), target_size_mm=120, size_axis="z",
                                         quad_faces=3000, stats=stats)
    v, polys = cq.read_obj(paths["quad_obj"])
    rep = cq.analyse(v, polys)
    assert rep["watertight"] and rep["quad_ratio"] >= 0.95
    ext = v.max(0) - v.min(0)
    assert ext[2] == pytest.approx(120, rel=0.02) and ext[0] == pytest.approx(60, rel=0.03)   # mm, Known scale
    assert "CAD quad OBJ (Fusion 360)" in info and "watertight" in info and "mm" in info
    assert stats["cad_quads"]["watertight"] and abs(stats["cad_quads"]["faces"] / 3000 - 1) <= 0.15
    tri = trimesh.load(paths["quad_obj"], force="mesh", process=True)
    tri.merge_vertices(merge_tex=True, merge_norm=True)  # trimesh keeps one vertex copy per OBJ group
    assert tri.is_watertight


def test_pinched_hole_split_into_simple_loops():
    assert cq._simple_loops([1, 2, 3, 4, 2, 5, 6]) == [[2, 3, 4], [1, 2, 5, 6]]


@pytest.mark.parametrize("target", [200, 20000])
def test_lumpy_shape_both_ends(target):
    rng = np.random.default_rng(3)
    s = trimesh.creation.icosphere(5, radius=40)
    s.vertices *= (1 + 0.25 * np.sin(3 * s.vertices[:, [0]] / 40) * np.cos(2 * s.vertices[:, [2]] / 40))
    s.vertices[:, 2] *= 1.8
    keep = np.ones(len(s.faces), bool)
    keep[rng.choice(len(s.faces), 25, replace=False)] = False
    s.update_faces(keep)
    _, _, rep = cq.cad_quad_mesh(s, target)
    assert rep["watertight"] and rep["degenerate"] == 0 and rep["quad_ratio"] >= 0.95
    assert abs(rep["faces"] / target - 1) <= 0.15


def test_report_says_when_the_target_was_clamped():
    rep = dict(faces=100, target=100000, requested=150000, quad_ratio=1.0, triangles=0, watertight=True,
               boundary_edges=0, nonmanifold_edges=0, extents=[1, 2, 3], features={})
    assert "asked for 150,000" in cq.report_line(rep)
    rep["requested"] = 100000
    assert "asked for" not in cq.report_line(rep)


def test_unfold_removes_a_folded_quad():
    from app.backend.cad_quads import _unfold
    n = 6
    v = np.array([[x, y, 0.0] for y in range(n) for x in range(n)])
    polys = [[y * n + x, y * n + x + 1, (y + 1) * n + x + 1, (y + 1) * n + x]
             for y in range(n - 1) for x in range(n - 1)]
    v[2 * n + 2] = [4.6, 4.4, 0.3]   # dragged over its neighbours: quads fold back
    _, before = _unfold(v.copy(), polys, rounds=1)  # count before the one move
    v2, left = _unfold(v, polys)
    assert before > 0 and left == 0
    assert np.abs(v2[2 * n + 2] - [2, 2, 0]).max() < 0.6


def test_check_bbox_parity_catches_single_axis_clip():
    # Toothless failure case: upper 70 mm chopped off
    bad = cq.check_bbox_parity([50.1, 52.5, 100.0], [33.1, 36.0, 30.0])
    assert not bad["ok"]
    assert bad["ratios"]["z"] < 0.35
    assert len(bad["failed_axes"]) == 3
    # Single-axis clip even when longest side matches (X=100 preserved, Z clipped)
    z_clip = cq.check_bbox_parity([100.0, 50.0, 50.0], [100.0, 50.0, 20.0])
    assert not z_clip["ok"]
    assert z_clip["ratios"]["x"] == pytest.approx(1.0)
    assert z_clip["ratios"]["z"] == pytest.approx(0.4)
    assert len(z_clip["failed_axes"]) == 1 and z_clip["failed_axes"][0].startswith("z=")
    # Good 3-axis parity
    good = cq.check_bbox_parity([50.1, 52.5, 100.0], [50.0, 52.4, 100.0])
    assert good["ok"] and good["min_ratio"] >= 0.99


def _synthetic_tall_figurine_on_base():
    """100 mm tall sculpted organic figurine on a flat circular chess base (z=0)."""
    # Build a single watertight lofted/sculpted surface of revolution with asymmetric lobes/wings
    # and a flat circular bottom cap at z=0 (matching TRELLIS + flatten=True Toothless geometry).
    n_z, n_t = 64, 48
    zs = np.linspace(0.0, 100.0, n_z)
    ts = np.linspace(0.0, 2 * np.pi, n_t, endpoint=False)
    verts = [[0.0, 0.0, 0.0]]  # bottom center (id 0)
    for z in zs:
        if z < 15.0:
            r_base = 17.0 - 0.25 * z
        elif z < 35.0:
            r_base = 13.25 - 0.2 * (z - 15.0)
        elif z < 85.0:
            r_base = 11.0 + 10.0 * np.sin((z - 35.0) / 50.0 * np.pi)
        else:
            r_base = max(1.5, 11.0 * (1.0 - (z - 85.0) / 16.0))
        for th in ts:
            # Asymmetric organic wings/head ridges above z=35
            wing = 1.0 + (0.35 * np.cos(2 * th) + 0.15 * np.sin(3 * th)) * max(0.0, (z - 30.0) / 70.0)
            r = r_base * wing
            verts.append([r * np.cos(th), r * np.sin(th), z])
    top_id = len(verts)
    verts.append([0.0, 0.0, 100.0])
    faces = []
    # Bottom flat cap (outward normal -Z)
    for j in range(n_t):
        j1 = (j + 1) % n_t
        faces.append([0, 1 + j1, 1 + j])
    # Side rings
    for iz in range(n_z - 1):
        r0 = 1 + iz * n_t
        r1 = 1 + (iz + 1) * n_t
        for j in range(n_t):
            j1 = (j + 1) % n_t
            faces.append([r0 + j, r0 + j1, r1 + j1])
            faces.append([r0 + j, r1 + j1, r1 + j])
    # Top cap
    r_last = 1 + (n_z - 1) * n_t
    for j in range(n_t):
        j1 = (j + 1) % n_t
        faces.append([r_last + j, r_last + j1, top_id])
    mesh = trimesh.Trimesh(np.asarray(verts, float), np.asarray(faces, np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    assert mesh.is_watertight
    return mesh


def test_tall_figurine_on_flat_base_preserves_3axis_extents():
    """Toothless regression: tall sculpted figurine on a flat base must never clip to the base."""
    fig = _synthetic_tall_figurine_on_base()
    src_ext = fig.extents.copy()
    v, polys, rep = cq.cad_quad_mesh(
        fig, target_quads=4000, align=True, feature_angle=45.0, group_flat=True, adaptive=True
    )
    assert rep["watertight"] and rep["boundary_edges"] == 0 and rep["nonmanifold_edges"] == 0
    assert rep["quad_ratio"] >= 0.95 and rep["degenerate"] == 0
    bp = rep["bbox_parity"]
    assert bp["ok"], bp
    for ax, s, o in zip(("x", "y", "z"), src_ext, rep["extents"]):
        assert o / s >= 0.90, f"axis {ax} clipped: {o:.2f} vs {s:.2f} mm"


def test_cad_quad_mesh_falls_back_if_feature_remesh_clips_bbox(monkeypatch):
    """Even if feature_remesh returns a watertight stub, 3-axis bbox parity rejects it and falls back."""
    from app.backend import cad_features as cf

    fig = _synthetic_tall_figurine_on_base()

    def clipped_stub(mf, target, *args, **kwargs):
        box = trimesh.creation.box((30.0, 30.0, 25.0))
        v = np.asarray(box.vertices, float)
        polys = [list(map(int, f)) for f in box.faces]
        return v, polys, ["flat_001"] * len(polys), {"adaptive": False, "crease_edges": 12}

    monkeypatch.setattr(cf, "feature_remesh", clipped_stub)
    v, polys, rep = cq.cad_quad_mesh(fig, target_quads=2000, align=True, feature_angle=45.0, group_flat=True)
    assert rep["features"]["mode"] == "uniform"
    assert "bounding-box parity failed" in rep["features"]["note"]
    assert rep["bbox_parity"]["ok"] and rep["bbox_parity"]["ratios"]["z"] >= 0.90
