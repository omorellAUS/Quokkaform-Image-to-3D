"""Feature-aligned CAD quads: creases kept, flat faces grouped, quad ratio / watertight /
count, OBJ groups, settings, fallback. Synthetic shapes in mm (fakes/cad_shapes.py)."""
from collections import Counter

import numpy as np
import pytest

from app.backend import cad_features as cf, cad_quads as cq, jobs, settings_store as ss
from tests.fakes import cad_shapes as shp

SHAPES = {
    "cube": shp.cube,
    "chamfer": shp.chamfer_cube,
    "cylinder": shp.cylinder,
    "fillet": shp.fillet_box,
}
# expected (flat, curved) groups on the clean shapes
GROUPS = {"cube": (6, 0), "chamfer": (26, 0), "cylinder": (2, 1), "fillet": (6, 4)}
_cache = {}


def shape(name):
    if name not in _cache:
        base = name[1:] if name.startswith("n") and name[1:] in SHAPES else name
        m = SHAPES[base]()
        _cache[name] = shp.noisy(m, 0.05) if base != name else m
    return _cache[name]


def run(name, target, **kw):
    key = (name, target, tuple(sorted(kw.items())))
    if key not in _cache:
        _cache[key] = cq.cad_quad_mesh(shape(name), target, return_source=True, **kw)
    return _cache[key]


def check_clean(rep, target, tol=0.15):
    assert rep["watertight"] and rep["boundary_edges"] == 0 and rep["nonmanifold_edges"] == 0, rep
    assert rep["degenerate"] == 0
    assert rep["quad_ratio"] >= 0.99, rep
    assert abs(rep["faces"] / target - 1) <= tol, (rep["faces"], target)


def crease_error(name, v, polys, src, clean=None):
    """Crease Hausdorff (original sharp edges -> nearest quad edge), in the output's frame."""
    clean = clean or shape(name)
    P = shp.crease_points(clean)
    if not len(P):
        return np.zeros(1)
    # the output is moved onto the plate like the prepared source: move the creases the same way
    shift = src.bounds[0] - shape(name).bounds[0]
    return shp.edge_distance(P + shift, v, polys)


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("target", [1000, 5000])
def test_clean_shapes(name, target):
    v, polys, rep, src = run(name, target)
    check_clean(rep, target)
    assert rep["features"]["mode"] == "feature", rep["features"]
    kinds = Counter(g.split("_")[0] for g in set(rep["groups"]))
    assert (kinds["flat"], kinds["curved"]) == GROUPS[name], kinds
    d = crease_error(name, v, polys, src)
    limit = {"cube": 0.01, "chamfer": 0.01, "cylinder": 0.1, "fillet": 0.2}[name]
    assert d.max() <= limit, (name, target, d.max())


def test_cube_six_flat_groups_all_sizes():
    for target in (200, 2000, 20000):
        v, polys, rep, _ = run("cube", target)
        assert sorted(set(rep["groups"])) == [f"flat_{i:03d}" for i in range(1, 7)]
        check_clean(rep, target)


def test_quads_follow_creases_better_than_uniform():
    v, polys, rep, src = run("chamfer", 2000)
    vu, pu, repu, srcu = run("chamfer", 2000, align=False, group_flat=False)
    assert repu["features"]["mode"] == "uniform" and repu["groups"] is None
    d_feat = crease_error("chamfer", v, polys, src).max()
    d_uni = crease_error("chamfer", vu, pu, srcu).max()
    assert d_feat < 0.01 < d_uni, (d_feat, d_uni)


@pytest.mark.parametrize("name", ["ncube", "nchamfer", "ncylinder", "nfillet"])
def test_noisy_shapes(name):
    target = 2000
    v, polys, rep, src = run(name, target)
    check_clean(rep, target)
    assert rep["features"]["mode"] == "feature"
    kinds = Counter(g.split("_")[0] for g in set(rep["groups"]))
    base = name[1:]
    assert kinds["flat"] >= GROUPS[base][0] * 0.8, kinds   # noise can split / merge a few small faces
    d = crease_error(name, v, polys, src, clean=shape(base))
    assert np.median(d) < 0.15 and d.max() < 2.0, (np.median(d), d.max())


def test_noisy_cube_six_flat():
    v, polys, rep, _ = run("ncube", 2000)
    assert Counter(g.split("_")[0] for g in set(rep["groups"]))["flat"] == 6


def test_adaptive_density_coarser_on_flat():
    v, polys, rep, _ = run("fillet", 5000)
    flat = np.array([g.startswith("flat") for g in rep["groups"]])

    def mean_edge(sel):
        return np.mean([np.linalg.norm(v[p[i]] - v[p[(i + 1) % len(p)]])
                        for k in np.nonzero(sel)[0] for p in [polys[k]] for i in range(len(p))])

    assert mean_edge(flat) > 1.5 * mean_edge(~flat)
    v2, p2, rep2, _ = run("fillet", 5000, adaptive=False)
    check_clean(rep2, 5000)
    assert not rep2["features"]["adaptive"] and rep["features"]["adaptive"]


def test_feature_angle_setting():
    v, polys, rep, _ = run("chamfer", 1000, feature_angle=60.0)
    check_clean(rep, 1000)
    assert rep["features"]["feature_angle"] == 60.0


def test_obj_groups_roundtrip(tmp_path):
    v, polys, rep, _ = run("fillet", 1000)
    path = str(tmp_path / "model_quads.obj")
    mtl = cq.write_obj(path, v, polys, "test", groups=rep["groups"])
    text = open(path).read()
    assert "mtllib model_quads.mtl" in text and "\ng flat_001\nusemtl flat_001\n" in text
    V2, P2, G2 = cq.read_obj(path, with_groups=True)
    assert len(V2) == len(v) and len(P2) == len(polys)
    assert Counter(G2) == Counter(rep["groups"])
    rep2 = cq.analyse(V2, P2)
    assert rep2["watertight"] and rep2["quad_ratio"] >= 0.99
    names = [ln.split()[1] for ln in open(mtl) if ln.startswith("newmtl")]
    assert sorted(names) == sorted(set(rep["groups"]))
    # without groups: plain OBJ as before
    assert cq.write_obj(str(tmp_path / "plain.obj"), v, polys) is None
    assert "\ng " not in open(tmp_path / "plain.obj").read()


def test_groups_preview_glb(tmp_path):
    import trimesh

    v, polys, rep, _ = run("fillet", 1000)
    g = cf.groups_preview(v, polys, rep["groups"])
    path = tmp_path / "groups.glb"
    g.export(path)
    back = trimesh.load(path, force="mesh")
    cols = {tuple(c[:3]) for c in back.visual.vertex_colors}
    assert len(cols) == len(set(rep["groups"]))
    assert abs(back.extents[1] - 25.0) < 0.5       # Y-up: the 25 mm box height is along Y


def test_fallback_to_uniform(monkeypatch):
    def boom(*a, **k):
        raise cf.FeatureError("test")

    monkeypatch.setattr(cf, "feature_remesh", boom)
    v, polys, rep = cq.cad_quad_mesh(shape("fillet"), 1000)
    check_clean(rep, 1000)
    assert rep["features"]["mode"] == "uniform" and "test" in rep["features"]["note"]
    assert rep["groups"] is not None and len(rep["groups"]) == len(polys)    # groups from the segmentation
    assert "note:" in cq.report_line(rep)


def test_report_line_mentions_regions():
    v, polys, rep, _ = run("fillet", 1000)
    line = cq.report_line(rep)
    assert "10 regions (6 flat, 4 curved)" in line and "aligned to creases > 30°" in line


def test_settings_defaults_and_clamps():
    d = ss.DEFAULTS
    assert d["quad_align"] is True and d["quad_group_flat"] is True and d["quad_adaptive"] is True
    assert d["quad_feature_angle"] == 30.0 and d["quad_flat_angle"] == 5.0 and d["cad_nurbs"] is False
    v = ss.validate({"quad_feature_angle": 200, "quad_flat_angle": 0.0, "nurbs_tolerance": 99, "nurbs_spacing": 0})
    assert v["quad_feature_angle"] == 90.0 and v["quad_flat_angle"] == 0.5
    assert v["nurbs_tolerance"] == 5.0 and v["nurbs_spacing"] == 0.5
    co = jobs.cad_options({**d, "quad_align": False, "cad_nurbs": True})
    assert co == dict(align=False, feature_angle=30.0, group_flat=True, flat_angle=5.0, adaptive=True,
                      nurbs=True, nurbs_tolerance=0.2, nurbs_spacing=5.0, sharpen=0.0)
    assert jobs.cad_options({**d, "hard_surface": True, "hard_surface_strength": 0.7})["sharpen"] == 0.7
    assert jobs.generation_kwargs({**d, "export_quads": True})["cad_options"]["align"] is True
    assert cf.check_angle("x", 30, 5, 90) == 30 and cf.check_angle(1, 30, 5, 90) == 5


def test_align_only_has_no_groups():
    v, polys, rep, _ = run("fillet", 1000, group_flat=False)
    check_clean(rep, 1000)
    assert rep["groups"] is None and "regions" not in cq.report_line(rep)
