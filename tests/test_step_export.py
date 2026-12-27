"""Tests for pure-Python ISO 10303-21 AP214 B-Rep STEP export (2D Extrude & 3D CAD)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry import box

from app.backend import cad_quads as cq, exporter, extrude2d, step_export
from tests.fakes import cad_shapes as shp


def _make_logo_with_hole(size: int = 256) -> Image.Image:
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.ellipse([28, 28, size - 28, size - 28], fill=(15, 15, 15))
    d.ellipse([86, 86, size - 86, size - 86], fill=(255, 255, 255))
    return im


def _make_multilayer_badge(size: int = 256) -> Image.Image:
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([24, 24, size - 24, size - 24], radius=24, fill=(185, 185, 185))
    d.ellipse([60, 60, size - 60, size - 60], fill=(100, 100, 100))
    d.rectangle([105, 95, 151, 161], fill=(15, 15, 15))
    return im


def _assert_bbox_parity(step_bbox, stl_extents, tol_mm: float = 0.05):
    for a, b in zip(step_bbox, stl_extents):
        assert abs(float(a) - float(b)) <= tol_mm, f"STEP bbox {step_bbox} vs STL {stl_extents}"


def test_step_silhouette_with_hole_and_backing(tmp_path):
    im = _make_logo_with_hole()
    res = extrude2d.run_extrude2d(
        im,
        tmp_path,
        mode="silhouette",
        mask_source="dark_on_light",
        target_size_mm=60.0,
        thickness_mm=3.0,
        backing_thickness_mm=1.8,
        backing_margin_mm=2.0,
        simplify_mm=0.05,
    )
    step_path = Path(res.files["step"])
    assert step_path.name == "model.step" and step_path.is_file()
    val = step_export.validate_step_file(step_path)
    assert val["passed"], val["errors"]
    assert val["manifold_closed_shells"] is True
    assert val["nonmanifold_edges"] == 0 and val["degenerate_edges"] == 0
    assert val["solid_count"] >= 2
    assert "backing_plate" in val["solid_names"]

    stl = trimesh.load(res.files["stl"])
    _assert_bbox_parity(val["bbox_mm"], stl.extents, tol_mm=0.05)
    manifest = json.loads(Path(res.files["manifest"]).read_text(encoding="utf-8"))
    assert "step_checks" in manifest and manifest["step_checks"]["model"]["passed"] is True
    assert "B-Rep STEP" in res.info_text


def test_step_inlay_base_insert_and_assembly(tmp_path):
    im = _make_logo_with_hole()
    res = extrude2d.run_extrude2d(
        im,
        tmp_path,
        mode="inlay",
        mask_source="dark_on_light",
        target_size_mm=60.0,
        clearance_mm=0.20,
        base_thickness_mm=5.0,
        recess_depth_mm=2.5,
        inlay_thickness_mm=3.0,
        simplify_mm=0.05,
    )
    for key, fname in (
        ("step_base", "inlay_base.step"),
        ("step_insert", "inlay_insert.step"),
        ("step_assembly", "inlay_assembly.step"),
    ):
        p = Path(res.files[key])
        assert p.name == fname and p.is_file()
        val = step_export.validate_step_file(p)
        assert val["passed"], f"{fname}: {val['errors']}"
        assert val["manifold_closed_shells"] is True
        assert val["nonmanifold_edges"] == 0 and val["degenerate_edges"] == 0

    v_base = step_export.validate_step_file(res.files["step_base"])
    v_ins = step_export.validate_step_file(res.files["step_insert"])
    v_asm = step_export.validate_step_file(res.files["step_assembly"])
    assert v_base["solid_count"] == 1 and v_base["solid_names"] == ["inlay_base"]
    assert v_ins["solid_count"] >= 1
    assert v_asm["solid_count"] == v_base["solid_count"] + v_ins["solid_count"]
    assert "inlay_base" in v_asm["solid_names"]
    assert any(n.startswith("inlay_insert") for n in v_asm["solid_names"])

    stl_base = trimesh.load(res.files["stl_base"])
    stl_ins = trimesh.load(res.files["stl_insert"])
    _assert_bbox_parity(v_base["bbox_mm"], stl_base.extents, tol_mm=0.05)
    _assert_bbox_parity(v_ins["bbox_mm"], stl_ins.extents, tol_mm=0.05)


def test_step_multilayer_tiers_and_backing(tmp_path):
    im = _make_multilayer_badge()
    res = extrude2d.run_extrude2d(
        im,
        tmp_path,
        mode="multilayer",
        mask_source="dark_on_light",
        target_size_mm=60.0,
        num_layers=3,
        base_thickness_mm=2.0,
        layer_step_mm=1.0,
        backing_thickness_mm=1.6,
        backing_margin_mm=2.0,
        simplify_mm=0.05,
    )
    step_path = Path(res.files["step"])
    assert step_path.name == "model.step" and step_path.is_file()
    val = step_export.validate_step_file(step_path)
    assert val["passed"], val["errors"]
    assert val["manifold_closed_shells"] is True
    assert val["nonmanifold_edges"] == 0 and val["degenerate_edges"] == 0
    assert "backing_plate" in val["solid_names"]
    assert any(n.startswith("tier_") for n in val["solid_names"])

    stl = trimesh.load(res.files["stl"])
    _assert_bbox_parity(val["bbox_mm"], stl.extents, tol_mm=0.05)


def test_step_3d_nurbs_fillet_and_cylinder(tmp_path):
    for name, maker, exp_planes, exp_nurbs in (
        ("fillet", shp.fillet_box, 6, 4),
        ("cylinder", shp.cylinder, 2, 1),
    ):
        v, polys, rep, src = cq.cad_quad_mesh(maker(), 1200, return_source=True)
        spath = tmp_path / f"{name}.step"
        srep = step_export.export_nurbs_step(spath, v, polys, rep["groups"], src)
        assert spath.is_file()
        assert srep["status"] == "fitted"
        assert srep["planes"] == exp_planes and srep["nurbs"] == exp_nurbs
        val = srep["validation"]
        assert val["passed"], val["errors"]
        assert val["open_shell_count"] == 1
        assert val["plane_count"] >= exp_planes
        assert val["bspline_surface_count"] == exp_nurbs
        _assert_bbox_parity(val["bbox_mm"], src.extents, tol_mm=1.0)
        line = step_export.step_report_line(srep)
        assert "B-Rep .step: [fitted]" in line


def test_step_3d_exporter_pipeline_integration(tmp_path):
    mesh = shp.fillet_box()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    stats = {}
    paths, info = exporter.export_meshes(
        mesh,
        ["stl"],
        output_dir=str(tmp_path),
        target_size_mm=60,
        quad_faces=1500,
        cad_options={"align": True, "feature_angle": 30, "group_flat": True, "flat_angle": 5, "nurbs": True, "nurbs_tolerance": 0.25},
        stats=stats,
    )
    assert "cad_step" in paths and Path(paths["cad_step"]).name == "model.step"
    assert Path(paths["cad_step"]).is_file()
    val = step_export.validate_step_file(paths["cad_step"])
    assert val["passed"], val["errors"]
    assert val["bspline_surface_count"] >= 1 and val["plane_count"] >= 1
    assert "B-Rep .step:" in info
    assert stats["stages"]["cad_step"]["status"] in ("fitted", "partial")
    assert stats["stages"]["cad_step"]["validation_passed"] is True


def test_step_ocp_kernel_import_if_available(tmp_path):
    ocp_step = pytest.importorskip("OCP.STEPControl")
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.IFSelect import IFSelect_RetDone

    poly = box(0, 0, 20, 10).difference(box(6, 3, 14, 7))
    p = tmp_path / "ocp_prism.step"
    step_export.export_prisms_step(p, [("plate", [poly], 0.0, 3.0)])
    reader = ocp_step.STEPControl_Reader()
    assert reader.ReadFile(str(p)) == IFSelect_RetDone
    reader.TransferRoots()
    shape = reader.OneShape()
    assert BRepCheck_Analyzer(shape).IsValid()
