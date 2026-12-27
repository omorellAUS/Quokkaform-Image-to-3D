"""Comprehensive tests for Phase 3 — 2D Extrude & Inlay Studio (app/backend/extrude2d.py)."""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from app.backend import extrude2d as e2d


# ---------------------------------------------------------------------------
# Synthetic Test Fixtures (100% deterministic, zero external assets/APIs)
# ---------------------------------------------------------------------------

def _donut_with_island_image(size: int = 256) -> Image.Image:
    """Transparent PNG with outer ring, circular cutout hole, and nested center island."""
    im = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([24, 24, size - 24, size - 24], fill=(35, 50, 80, 255))
    d.ellipse([74, 74, size - 74, size - 74], fill=(0, 0, 0, 0))
    d.ellipse([104, 104, size - 104, size - 104], fill=(130, 155, 195, 255))
    return im


def _multi_island_and_holes_image(size: int = 320) -> Image.Image:
    """Two separate shapes: a plate with TWO cutout holes + a nested island, plus a second standalone island."""
    im = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    d = ImageDraw.Draw(im)
    # Main rounded-rect body on left with two cutout holes and an island inside hole 1
    d.rectangle([20, 40, 210, 280], fill=(30, 40, 55, 255))
    # Hole 1 (top) with nested island inside
    d.ellipse([55, 65, 175, 165], fill=(0, 0, 0, 0))
    d.ellipse([95, 95, 135, 135], fill=(60, 90, 140, 255))
    # Hole 2 (bottom)
    d.rectangle([65, 195, 165, 255], fill=(0, 0, 0, 0))
    # Second standalone outer island on right
    d.ellipse([235, 100, 305, 220], fill=(45, 70, 110, 255))
    return im


def _l_shape_image(size: int = 256) -> Image.Image:
    """Dark-on-light crisp L-shape for testing true geometric offsetting vs ad-hoc XY scaling."""
    im = Image.new("RGB", (size, size), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.rectangle([32, 32, 112, 224], fill=(20, 20, 25))
    d.rectangle([32, 144, 224, 224], fill=(20, 20, 25))
    return im


def _ring_with_hole_image(size: int = 256) -> Image.Image:
    """Light-on-dark ring with inner hole (for outer-shrink + inner-hole-expand inlay offset test)."""
    im = Image.new("RGB", (size, size), (12, 14, 18))
    d = ImageDraw.Draw(im)
    d.ellipse([28, 28, size - 28, size - 28], fill=(235, 240, 245))
    d.ellipse([86, 86, size - 86, size - 86], fill=(12, 14, 18))
    return im


def _thin_bridge_image(size: int = 256) -> Image.Image:
    """Two squares connected by a very thin 3-pixel (~0.9 mm at 80 mm) bridge."""
    im = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 60, 100, 196], fill=(30, 30, 30, 255))
    d.rectangle([156, 60, 236, 196], fill=(30, 30, 30, 255))
    # Very narrow bridge (2 px high -> ~0.7 mm at 80 mm scale)
    d.rectangle([100, 127, 156, 129], fill=(30, 30, 30, 255))
    return im


def _multitone_badge_image(size: int = 256) -> Image.Image:
    """Multi-tone badge on transparent background for 3-layer colour-swap testing."""
    im = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([24, 24, size - 24, size - 24], fill=(210, 215, 220, 255))
    d.ellipse([58, 58, size - 58, size - 58], fill=(120, 125, 130, 255))
    d.ellipse([96, 96, size - 96, size - 96], fill=(30, 35, 40, 255))
    return im


def _parse_dxf_polylines(dxf_text: str):
    """Parse LWPOLYLINE entities from ASCII DXF -> list of (layer, closed_flag, [(x, y), ...])."""
    lines = [l.strip() for l in dxf_text.splitlines()]
    out = []
    i = 0
    while i < len(lines) - 1:
        if lines[i] == "0" and lines[i + 1] == "LWPOLYLINE":
            layer = ""
            closed = 0
            pts = []
            i += 2
            cur_x = None
            while i < len(lines) - 1:
                code, val = lines[i], lines[i + 1]
                if code == "0":
                    break
                if code == "8":
                    layer = val
                elif code == "70":
                    closed = int(val)
                elif code == "10":
                    cur_x = float(val)
                elif code == "20" and cur_x is not None:
                    pts.append((cur_x, float(val)))
                    cur_x = None
                i += 2
            out.append((layer, closed, pts))
        else:
            i += 2
    return out


# ---------------------------------------------------------------------------
# 1. Winding, Hole Separation, Multi-Island & SVG/DXF/STL Cross-Format Tests
# ---------------------------------------------------------------------------

def test_donut_with_nested_island_winding_and_extrusion(tmp_path):
    im = _donut_with_island_image()
    mask, _, _ = e2d.extract_mask(im, mask_source="alpha")
    contours = e2d.mask_to_polygons(mask, target_size_mm=80.0)

    assert contours.outer_count == 2
    assert contours.hole_count == 1
    assert contours.island_count == 1
    assert contours.component_count == 2

    # Explicit winding: every exterior strictly CCW (>0), every hole strictly CW (<0)
    for poly in contours.polygons:
        assert e2d.signed_area(list(poly.exterior.coords)) > 0
        for hole in poly.interiors:
            assert e2d.signed_area(list(hole.coords)) < 0

    res = e2d.run_extrude2d(
        im, tmp_path / "donut", mode="silhouette", mask_source="alpha",
        target_size_mm=80.0, thickness_mm=4.0, save_history=False,
    )
    mc = res.manifest["mesh_checks"]["silhouette"]
    assert mc["passed"] is True
    assert mc["is_watertight"] is True
    assert mc["boundary_edges"] == 0
    assert mc["non_manifold_edges"] == 0
    assert mc["degenerate_faces"] == 0
    assert mc["volume_mm3"] > 0
    assert res.silent_drops == 0


def test_multi_island_and_cutout_holes_across_svg_dxf_stl(tmp_path):
    """Multi-island + multiple cutout holes verified consistently across SVG, DXF, and STL."""
    im = _multi_island_and_holes_image()
    res = e2d.run_extrude2d(
        im, tmp_path / "multi_island", mode="silhouette", mask_source="alpha",
        target_size_mm=100.0, thickness_mm=5.0, save_history=False,
    )
    c_info = res.manifest["contours"]
    # 3 outer polygons: main plate, standalone right island, nested island inside hole 1
    assert c_info["outer_count"] == 3
    assert c_info["hole_count"] == 2
    assert c_info["island_count"] == 1
    assert res.silent_drops == 0

    # --- SVG checks ---
    svg_text = Path(res.files["svg"]).read_text(encoding="utf-8")
    assert 'fill-rule="evenodd"' in svg_text
    assert 'width="' in svg_text and 'mm"' in svg_text
    assert 'height="' in svg_text and 'mm"' in svg_text
    root = ET.fromstring(svg_text)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    paths = root.findall(".//svg:path", ns)
    assert len(paths) == 3
    # Main plate path contains 3 subpaths (1 outer + 2 holes -> 3 'M ' commands)
    subpath_counts = sorted(p.attrib["d"].count("M ") for p in paths)
    assert subpath_counts == [1, 1, 3]

    # --- DXF checks (explicit OUTER CCW and HOLE CW layers) ---
    dxf_text = Path(res.files["dxf"]).read_text(encoding="utf-8")
    assert "$INSUNITS" in dxf_text
    polylines = _parse_dxf_polylines(dxf_text)
    outer_pls = [pl for pl in polylines if pl[0] == "OUTER"]
    hole_pls = [pl for pl in polylines if pl[0] == "HOLE"]
    assert len(outer_pls) == 3
    assert len(hole_pls) == 2
    for _, closed, pts in outer_pls:
        assert closed == 1
        assert e2d.signed_area(pts) > 0, "DXF OUTER ring must be CCW"
    for _, closed, pts in hole_pls:
        assert closed == 1
        assert e2d.signed_area(pts) < 0, "DXF HOLE ring must be CW"

    # --- STL checks (watertight, manifold, 3 separate bodies, positive volume, 3-axis parity) ---
    mesh = trimesh.load(res.files["stl"], force="mesh")
    mv = e2d.validate_mesh(mesh, "stl_reloaded")
    assert mv.passed is True
    assert mv.is_watertight is True
    assert mv.boundary_edges == 0
    assert mv.non_manifold_edges == 0
    assert mv.volume_mm3 > 0
    bodies = mesh.split(only_watertight=True)
    assert len(bodies) == 3, f"Expected 3 watertight bodies (2 islands + 1 main plate), got {len(bodies)}"
    bp = res.manifest["bbox_parity"]["silhouette"]
    assert bp["passed"] is True
    assert bp["min_ratio"] >= 0.99


# ---------------------------------------------------------------------------
# 2. Inlay Clearance Gate Tests (L-Shape, Ring w/ Hole, Parametric Sweep)
# ---------------------------------------------------------------------------

def test_inlay_clearance_l_shape_and_ring_true_radial_offset(tmp_path):
    """Verify true geometric radial offset (NOT uniform XY scaling) on both L-shape and ring-with-hole."""
    # A) L-shape (dark_on_light)
    l_res = e2d.run_extrude2d(
        _l_shape_image(), tmp_path / "l_inlay", mode="inlay", mask_source="dark_on_light",
        target_size_mm=80.0, clearance_mm=0.25, base_thickness_mm=5.0,
        recess_depth_mm=2.5, inlay_thickness_mm=3.0, save_history=False,
    )
    cr_l = l_res.manifest["clearance_report"]
    assert cr_l["passed"] is True
    assert cr_l["male_strictly_smaller"] is True
    assert cr_l["female_strictly_larger"] is True
    assert cr_l["male_inside_female"] is True
    assert abs(cr_l["measured_gap_median_mm"] - 0.25) < 0.03
    assert l_res.manifest["mesh_checks"]["inlay_base"]["passed"] is True
    assert l_res.manifest["mesh_checks"]["inlay_insert"]["passed"] is True
    assert l_res.silent_drops == 0

    # B) Ring with inner hole (light_on_dark):
    # Outer edge must shrink inward AND inner hole must expand outward on the male insert!
    r_res = e2d.run_extrude2d(
        _ring_with_hole_image(), tmp_path / "ring_inlay", mode="inlay", mask_source="light_on_dark",
        target_size_mm=80.0, clearance_mm=0.25, base_thickness_mm=5.0,
        recess_depth_mm=2.5, inlay_thickness_mm=3.0, save_history=False,
    )
    cr_r = r_res.manifest["clearance_report"]
    assert cr_r["passed"] is True
    assert abs(cr_r["outer_wall_gap_median_mm"] - 0.25) < 0.03
    assert cr_r["inner_hole_gap_median_mm"] is not None
    assert abs(cr_r["inner_hole_gap_median_mm"] - 0.25) < 0.03
    assert r_res.manifest["mesh_checks"]["inlay_base"]["passed"] is True
    assert r_res.manifest["mesh_checks"]["inlay_insert"]["passed"] is True
    assert r_res.silent_drops == 0


def test_inlay_parametric_clearance_sweep_015_020_025(tmp_path):
    """Parametric sweep across clearance_mm in (0.15, 0.20, 0.25): strictly monotonic radial gap,
    strictly decreasing male insert area, strictly increasing female pocket area."""
    im = _ring_with_hole_image()
    clearances = (0.15, 0.20, 0.25)
    measured_gaps = []
    male_areas = []
    female_areas = []
    hole_gaps = []

    for clr in clearances:
        res = e2d.run_extrude2d(
            im, tmp_path / f"sweep_{int(clr * 100)}",
            mode="inlay", mask_source="light_on_dark",
            target_size_mm=80.0, clearance_mm=clr,
            base_thickness_mm=5.0, recess_depth_mm=2.5, inlay_thickness_mm=3.0,
            save_history=False,
        )
        cr = res.manifest["clearance_report"]
        assert cr["passed"] is True, f"Clearance gate failed at {clr} mm: {cr}"
        assert abs(cr["measured_gap_median_mm"] - clr) < 0.03
        assert abs(cr["inner_hole_gap_median_mm"] - clr) < 0.03
        assert res.manifest["mesh_checks"]["inlay_base"]["passed"] is True
        assert res.manifest["mesh_checks"]["inlay_insert"]["passed"] is True
        assert res.silent_drops == 0
        measured_gaps.append(cr["measured_gap_median_mm"])
        hole_gaps.append(cr["inner_hole_gap_median_mm"])
        male_areas.append(cr["male_insert_area_mm2"])
        female_areas.append(cr["female_pocket_area_mm2"])

    # Strictly monotonic radial gap on both outer walls and inner holes
    assert measured_gaps[0] < measured_gaps[1] < measured_gaps[2]
    assert hole_gaps[0] < hole_gaps[1] < hole_gaps[2]
    # Male insert strictly shrinks as clearance_mm increases
    assert male_areas[0] > male_areas[1] > male_areas[2]
    # Female pocket strictly expands as clearance_mm increases
    assert female_areas[0] < female_areas[1] < female_areas[2]


def test_inlay_zero_clearance_vs_positive_and_min_wall_warning(tmp_path):
    im = _l_shape_image()
    r0 = e2d.run_extrude2d(
        im, tmp_path / "clr0", mode="inlay", mask_source="dark_on_light",
        target_size_mm=80.0, clearance_mm=0.0, save_history=False,
    )
    cr0 = r0.manifest["clearance_report"]
    assert cr0["passed"] is True
    assert cr0["measured_gap_median_mm"] == 0.0
    assert abs(cr0["male_insert_area_mm2"] - cr0["nominal_area_mm2"]) < 1e-2

    # Thin bridge triggers explicit min-wall warning
    thin_res = e2d.run_extrude2d(
        _thin_bridge_image(), tmp_path / "thin", mode="silhouette", mask_source="alpha",
        target_size_mm=80.0, min_wall_mm=1.5, save_history=False,
    )
    wr = thin_res.manifest["wall_report"]
    assert wr["thin_wall_warning"] is True
    assert any("Thin wall" in w for w in thin_res.warnings)
    assert thin_res.silent_drops == 0


# ---------------------------------------------------------------------------
# 3. Watertight, Manifold & 3-Axis Parity Across All 3 Modes + History/Manifest
# ---------------------------------------------------------------------------

def test_silhouette_with_hanging_loop_draft_and_bevel(tmp_path):
    im = _donut_with_island_image()
    res = e2d.run_extrude2d(
        im, tmp_path / "ornament", mode="silhouette", mask_source="alpha",
        target_size_mm=70.0, thickness_mm=4.5, draft_angle_deg=4.0, bevel_mm=0.5,
        add_loop=True, loop_hole_mm=4.0, loop_wall_mm=2.2,
        save_history=True, history_root=tmp_path / "history", run_name="ornament",
    )
    mc = res.manifest["mesh_checks"]["silhouette"]
    bp = res.manifest["bbox_parity"]["silhouette"]
    assert mc["passed"] is True
    assert mc["is_watertight"] is True
    assert mc["boundary_edges"] == 0
    assert mc["non_manifold_edges"] == 0
    assert mc["degenerate_faces"] == 0
    assert bp["passed"] is True
    assert abs(mc["extents_mm"][2] - 4.5) < 0.01
    # Loop adds height above the 70 mm circle
    assert mc["extents_mm"][1] > 72.0
    assert res.silent_drops == 0

    # Manifest + History stage attribution check
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    for stage in ("mask_extract", "contour_vectorize", "offset_clearance", "extrude_solid", "export_2d_3d"):
        assert stage in manifest["stages"]
    assert manifest["local_only"] is True
    assert manifest["external_api_used"] is False
    assert res.history_folder is not None
    assert (Path(res.history_folder) / "settings.json").is_file()
    assert (Path(res.history_folder) / "manifest.json").is_file()


def test_multilayer_colour_swap_watertight_and_stepped(tmp_path):
    im = _multitone_badge_image()
    res = e2d.run_extrude2d(
        im, tmp_path / "multi", mode="multilayer", mask_source="alpha",
        target_size_mm=75.0, num_layers=3, base_thickness_mm=2.0, layer_step_mm=1.2,
        save_history=False,
    )
    mc = res.manifest["mesh_checks"]["multilayer"]
    bp = res.manifest["bbox_parity"]["multilayer"]
    tiers = res.manifest["stages"]["extrude_solid"]["tiers"]
    assert len(tiers) == 3
    assert mc["passed"] is True
    assert mc["is_watertight"] is True
    assert mc["boundary_edges"] == 0
    assert mc["non_manifold_edges"] == 0
    assert mc["degenerate_faces"] == 0
    assert bp["passed"] is True
    assert abs(mc["extents_mm"][2] - 4.4) < 0.05  # 2.0 + 2 * 1.2
    assert res.silent_drops == 0


def test_gradio_ui_extrude2d_endpoint_wired(tmp_path):
    os.environ.setdefault("IMG3D_CONFIG_DIR", str(tmp_path / "cfg"))
    os.environ.setdefault("IMG3D_OUTPUT_DIR", str(tmp_path / "out"))
    sys.argv = ["x"]
    from app import main as m

    api = m.demo.get_api_info()["named_endpoints"]
    assert "/extrude2d_run" in api
    # Call UI handler directly on an L-shape inlay (and verify new printability params are wired)
    assert len(api["/extrude2d_run"]["parameters"]) == 28  # + height_direction
    out = m.run_extrude2d_ui(
        _l_shape_image(), "dark_on_light", 128, "inlay", 60.0, 0.15,
        4.0, 0.0, 0.0, False, 4.0, 2.0,
        0.20, 5.0, 2.5, 6.0, 3.0, "rounded_rect",
        3, 1.0, 0.80, True, str(tmp_path / "out"),
        0.0, 0.0, 0.0, 2.0,
    )
    contour_png, glb_path, info_text, stl_base, stl_ins, step_asm, step_base, step_ins, obj_path, svg_path, dxf_path, manifest_path = out
    for fp in (contour_png, glb_path, stl_base, stl_ins, step_asm, step_base, step_ins, obj_path, svg_path, dxf_path, manifest_path):
        assert fp and Path(fp).is_file(), f"Missing output file: {fp}"
    assert "PASS (watertight, manifold)" in info_text
    assert "silent_drops: 0" in info_text

    # Also verify silhouette + backing plate + smoothing + speckle cleanup via UI handler
    out2 = m.run_extrude2d_ui(
        _l_shape_image(), "dark_on_light", 128, "silhouette", 60.0, 0.15,
        3.0, 0.0, 0.0, True, 4.0, 2.0,
        0.20, 5.0, 2.5, 6.0, 3.0, "rounded_rect",
        3, 1.0, 0.80, True, str(tmp_path / "out"),
        1.5, 0.5, 2.0, 2.0,
    )
    _, _, info2, stl2, _, step2, _, _, _, _, _, man2 = out2
    assert step2 and Path(step2).is_file()
    assert stl2 and Path(stl2).is_file()
    assert "Backing plate: ON" in info2
    assert "PASS (watertight, manifold)" in info2
    assert "silent_drops: 0" in info2
    m2 = json.loads(Path(man2).read_text(encoding="utf-8"))
    assert m2["parameters"]["backing_thickness_mm"] == 2.0
    assert m2["parameters"]["mask_smooth_px"] == 1.5
    assert m2["parameters"]["min_speckle_mm2"] == 0.5
def _noisy_multicontour_checkerboard_image() -> Image.Image:
    """Noisy multi-tone ornament-like image with dozens of contours, holes, thin walls, and checkerboard pinches."""
    rng = np.random.default_rng(42)
    h, w = 220, 170
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2)
    inside = dist < 72
    pattern = (
        120
        + 65 * np.sin(xx * 0.35) * np.cos(yy * 0.35)
        + 40 * np.sin((xx + yy) * 0.25)
        + rng.integers(-35, 36, size=(h, w))
    )
    gray = np.clip(pattern, 10, 245).astype(np.uint8)
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for c in range(3):
        img[:, :, c] = np.where(inside, gray, 255)
    # Explicit diagonal checkerboard touches (pixel-grid kissing vertices)
    for dy in range(44, 72, 2):
        for dx in range(56, 84, 2):
            img[dy, dx] = 20
            img[dy + 1, dx + 1] = 20
            img[dy, dx + 1] = 250
            img[dy + 1, dx] = 250
    return Image.fromarray(img, mode="RGB")


def test_depinch_and_cdt_preserve_collinear_and_kissing_contours():
    from shapely.geometry import Polygon

    # Clean non-touching polygons must be returned untouched
    clean = [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]
    assert e2d._has_pinched_contacts(clean) is False
    assert e2d._depinch_polygons(clean) is clean

    # Diagonal checkerboard kissing squares would create a 4-face non-manifold vertical edge if not depinched
    kissing = [
        Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
        Polygon([(5, 5), (10, 5), (10, 10), (5, 10)]),
    ]
    assert e2d._has_pinched_contacts(kissing) is True
    fixed = e2d._depinch_polygons(kissing)
    assert len(fixed) == 2
    assert e2d._has_pinched_contacts(fixed) is False
    mesh = e2d.extrude_polygons(fixed, 0.0, 4.0)
    mesh.merge_vertices()
    mv = e2d.validate_mesh(mesh, "depinched")
    assert mv.passed is True
    assert mv.boundary_edges == 0
    assert mv.non_manifold_edges == 0
    assert mv.degenerate_faces == 0
    assert mv.volume_mm3 > 0

    # Multiple holes sharing exact same horizontal row (regression for earcut collinear-bridge boundary drops)
    collinear_holes = Polygon(
        [(0, 0), (40, 0), (40, 20), (0, 20)],
        holes=[
            [(4, 8), (4, 12), (10, 12), (10, 8)],
            [(14, 8), (14, 12), (22, 12), (22, 8)],
            [(26, 8), (26, 12), (34, 12), (34, 8)],
        ],
    )
    m_col = e2d.extrude_polygon_solid(collinear_holes, 0.0, 5.0)
    mv_col = e2d.validate_mesh(m_col, "collinear_holes")
    assert mv_col.passed is True
    assert mv_col.is_watertight is True
    assert mv_col.boundary_edges == 0
    assert mv_col.non_manifold_edges == 0
    assert mv_col.degenerate_faces == 0
    assert mv_col.volume_mm3 > 0


def test_multilayer_noisy_multicontour_checkerboard_watertight(tmp_path):
    im = _noisy_multicontour_checkerboard_image()
    for mode in ("multilayer", "silhouette", "inlay"):
        res = e2d.run_extrude2d(
            im,
            tmp_path / mode,
            mode=mode,
            mask_source="dark_on_light",
            threshold=128,
            target_size_mm=80.0,
            simplify_mm=0.15,
            num_layers=3,
            base_thickness_mm=5.0,
            layer_step_mm=1.0,
            save_history=False,
        )
        assert res.manifest["contours"]["outer_count"] >= 40
        assert res.manifest["contours"]["hole_count"] >= 20
        assert res.silent_drops == 0
        for name, mc in res.manifest["mesh_checks"].items():
            assert mc["passed"] is True, f"{mode}/{name} failed: {mc}"
            assert mc["is_watertight"] is True
            assert mc["boundary_edges"] == 0
            assert mc["non_manifold_edges"] == 0
            assert mc["degenerate_faces"] == 0
            assert mc["volume_mm3"] > 0
        for name, bp in res.manifest["bbox_parity"].items():
            assert bp["passed"] is True, f"{mode}/{name} bbox parity failed: {bp}"
        # Verify reloaded STL (as a slicer loads and welds vertices) is strictly watertight & manifold
        for k, fp in res.files.items():
            if fp.endswith(".stl"):
                reloaded = trimesh.load(fp, force="mesh", process=True)
                mv = e2d.validate_mesh(reloaded, f"reload:{mode}:{k}")
                assert mv.passed is True, f"Reloaded STL {mode}/{k} failed: {mv.errors}"
                assert mv.boundary_edges == 0
                assert mv.non_manifold_edges == 0
                assert mv.degenerate_faces == 0


def _multi_island_ornament_image() -> Image.Image:
    """Multi-island ornament fixture: main ring-with-hole + 3 separated floating text/dot islands."""
    img = Image.new("RGB", (260, 260), (255, 255, 255))
    d = ImageDraw.Draw(img)
    # Main medallion with interior hole and darker inner shade for multilayer tiers
    d.ellipse([55, 25, 205, 165], fill=(110, 110, 110))
    d.ellipse([85, 50, 175, 140], fill=(30, 30, 30))
    d.ellipse([112, 77, 148, 113], fill=(255, 255, 255))
    # Separated floating islands (like detached lettering below the medallion)
    d.rectangle([38, 195, 82, 232], fill=(40, 40, 40))
    d.rectangle([108, 195, 152, 232], fill=(80, 80, 80))
    d.rectangle([178, 195, 222, 232], fill=(35, 35, 35))
    return img


def test_solid_backing_plate_unifies_floating_islands_and_loop(tmp_path):
    im = _multi_island_ornament_image()

    # Baseline without backing: floating islands remain multiple disconnected components
    res_no_back = e2d.run_extrude2d(
        im,
        tmp_path / "no_back",
        mode="silhouette",
        mask_source="dark_on_light",
        threshold=180,
        target_size_mm=80.0,
        simplify_mm=0.15,
        thickness_mm=3.0,
        backing_thickness_mm=0.0,
        save_history=False,
    )
    reloaded_no_back = trimesh.load(res_no_back.files["stl"], force="mesh", process=True)
    assert len(reloaded_no_back.split()) >= 4

    # Silhouette WITH solid backing plate + hanging loop -> 1 unified watertight manifold solid
    res_sil = e2d.run_extrude2d(
        im,
        tmp_path / "sil_backed",
        mode="silhouette",
        mask_source="dark_on_light",
        threshold=180,
        target_size_mm=80.0,
        simplify_mm=0.15,
        thickness_mm=3.0,
        add_loop=True,
        loop_hole_mm=4.0,
        loop_wall_mm=2.0,
        backing_thickness_mm=2.0,
        backing_margin_mm=2.0,
        save_history=False,
    )
    assert res_sil.silent_drops == 0
    assert res_sil.manifest["parameters"]["backing_thickness_mm"] == 2.0
    assert res_sil.manifest["mesh_checks"]["silhouette"]["passed"] is True
    assert res_sil.manifest["bbox_parity"]["silhouette"]["passed"] is True

    reloaded_sil = trimesh.load(res_sil.files["stl"], force="mesh", process=True)
    mv_sil = e2d.validate_mesh(reloaded_sil, "reload:sil_backed")
    assert mv_sil.passed is True, mv_sil.errors
    assert mv_sil.is_watertight is True
    assert mv_sil.boundary_edges == 0
    assert mv_sil.non_manifold_edges == 0
    assert mv_sil.degenerate_faces == 0
    assert mv_sil.volume_mm3 > 0
    assert len(reloaded_sil.split()) == 1
    assert abs(float(reloaded_sil.extents[2]) - 5.0) < 1e-2

    # Multilayer WITH solid backing plate + hanging loop -> 1 unified watertight manifold solid
    res_ml = e2d.run_extrude2d(
        im,
        tmp_path / "ml_backed",
        mode="multilayer",
        mask_source="dark_on_light",
        threshold=180,
        target_size_mm=80.0,
        simplify_mm=0.15,
        num_layers=3,
        base_thickness_mm=2.0,
        layer_step_mm=1.0,
        add_loop=True,
        backing_thickness_mm=2.0,
        backing_margin_mm=2.0,
        save_history=False,
    )
    assert res_ml.silent_drops == 0
    assert res_ml.manifest["mesh_checks"]["multilayer"]["passed"] is True
    assert res_ml.manifest["bbox_parity"]["multilayer"]["passed"] is True
    tiers = res_ml.manifest["stages"]["extrude_solid"]["tiers"]
    assert tiers[0]["role"] == "backing_plate"
    exp_z_ml = tiers[-1]["z_to_mm"]
    assert exp_z_ml >= 5.0  # 2.0 backing + 2.0 base + >=1 tier step

    reloaded_ml = trimesh.load(res_ml.files["stl"], force="mesh", process=True)
    mv_ml = e2d.validate_mesh(reloaded_ml, "reload:ml_backed")
    assert mv_ml.passed is True, mv_ml.errors
    assert mv_ml.is_watertight is True
    assert mv_ml.boundary_edges == 0
    assert mv_ml.non_manifold_edges == 0
    assert mv_ml.degenerate_faces == 0
    assert mv_ml.volume_mm3 > 0
    assert len(reloaded_ml.split()) == 1
    assert abs(float(reloaded_ml.extents[2]) - exp_z_ml) < 1e-2


def test_mask_smoothing_and_speckle_cleanup_honest_accounting(tmp_path):
    im = _noisy_multicontour_checkerboard_image()

    res_raw = e2d.run_extrude2d(
        im,
        tmp_path / "raw",
        mode="silhouette",
        mask_source="dark_on_light",
        threshold=128,
        target_size_mm=80.0,
        simplify_mm=0.15,
        thickness_mm=3.0,
        mask_smooth_px=0.0,
        min_speckle_mm2=0.0,
        save_history=False,
    )

    hist_root = tmp_path / "history"
    res_clean = e2d.run_extrude2d(
        im,
        tmp_path / "clean",
        mode="silhouette",
        mask_source="dark_on_light",
        threshold=128,
        target_size_mm=80.0,
        simplify_mm=0.15,
        thickness_mm=3.0,
        mask_smooth_px=3.0,
        min_speckle_mm2=2.0,
        backing_thickness_mm=1.5,
        backing_margin_mm=2.0,
        save_history=True,
        history_root=hist_root,
        run_name="cleaned_ornament",
    )

    # Smoothing + speckle cleanup substantially reduces contour clutter & mesh face jaggedness
    raw_outers = res_raw.manifest["contours"]["outer_count"]
    clean_outers = res_clean.manifest["contours"]["outer_count"]
    raw_faces = res_raw.manifest["mesh_checks"]["silhouette"]["face_count"]
    clean_faces = res_clean.manifest["mesh_checks"]["silhouette"]["face_count"]
    assert clean_outers < raw_outers
    assert clean_faces < raw_faces

    # Honest speckle accounting in manifest.json
    f_out = res_clean.manifest["filtered_speckles_outer"]
    f_hol = res_clean.manifest["filtered_speckles_holes"]
    f_tot = res_clean.manifest["filtered_speckles_total"]
    assert f_tot == f_out + f_hol
    assert f_tot > 0
    assert res_clean.manifest["stages"]["mask_extract"]["mask_smooth_px"] == 3.0
    assert res_clean.manifest["stages"]["contour_vectorize"]["filtered_speckles_total"] == f_tot
    assert res_clean.silent_drops == 0
    assert "speckle filter" in res_clean.info_text.lower()
    assert "silent_drops: 0" in res_clean.info_text

    # Honest accounting in History settings.json
    assert res_clean.history_folder is not None
    hist_meta = json.loads((Path(res_clean.history_folder) / "settings.json").read_text(encoding="utf-8"))
    assert hist_meta["settings"]["mask_smooth_px"] == 3.0
    assert hist_meta["settings"]["min_speckle_mm2"] == 2.0
    assert hist_meta["filtered_speckles_outer"] == f_out
    assert hist_meta["filtered_speckles_holes"] == f_hol
    assert hist_meta["filtered_speckles_total"] == f_tot
    assert hist_meta["silent_drops"] == 0

    # Reloaded STL (process=True) is 1 single watertight manifold solid
    reloaded = trimesh.load(res_clean.files["stl"], force="mesh", process=True)
    mv = e2d.validate_mesh(reloaded, "reload:cleaned_backed")
    assert mv.passed is True, mv.errors
    assert mv.is_watertight is True
    assert mv.boundary_edges == 0
    assert mv.non_manifold_edges == 0
    assert mv.degenerate_faces == 0
    assert mv.volume_mm3 > 0
    assert len(reloaded.split()) == 1



# ---------------------------------------------------------------------------
# Multilayer thin-text preservation, height direction, 2-6 tiers, tier colours
# ---------------------------------------------------------------------------

def _thin_text_image(w: int = 320, h: int = 200) -> Image.Image:
    """Light-grey plaque with 2 px and 3 px dark strokes spelling thin lettering (like 'See you in 2027')."""
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([16, 16, w - 16, h - 16], radius=20, fill=(225, 225, 225))
    # Mid-tone band so the luminance percentiles fall between tones (a plaque of one flat
    # tone would put every percentile on that tone and merge all tiers).
    d.rectangle([30, 30, w - 30, 52], fill=(140, 140, 140))
    d.rectangle([30, 164, w - 30, 184], fill=(140, 140, 140))
    # Dark filled blocks (~1/3 of the plaque) so the lowest percentile lands on the dark tone.
    d.rectangle([36, 56, 110, 160], fill=(25, 25, 25))
    d.rectangle([214, 56, 286, 160], fill=(25, 25, 25))
    # 2 px strokes
    for x in range(50, 270, 22):
        d.line([(x, 60), (x + 10, 100)], fill=(15, 15, 15), width=2)
        d.line([(x + 10, 100), (x + 18, 60)], fill=(15, 15, 15), width=2)
    # 3 px strokes
    d.line([(60, 140), (260, 140)], fill=(20, 20, 20), width=3)
    d.line([(160, 120), (160, 160)], fill=(20, 20, 20), width=3)
    return im


def _top_z_sampler(stl_path):
    m = trimesh.load(stl_path, force="mesh", process=True)
    top = m.triangles[m.face_normals[:, 2] > 0.9]

    def z_at(x, y):
        best = None
        for t in top:
            (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = t
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-12:
                continue
            a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
            b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
            c = 1 - a - b
            if a >= -1e-9 and b >= -1e-9 and c >= -1e-9:
                z = a * z0 + b * z1 + c * z2
                best = z if best is None else max(best, z)
        return best

    return m, z_at


def _px_to_mm_mapper(mask: np.ndarray, target_mm: float):
    # mask_to_polygons uses contour pixel bounds; foreground pixel bounds match within ~1 px.
    ys, xs = np.nonzero(mask)
    x0, y1 = float(xs.min()), float(ys.max())
    scale = target_mm / max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 1e-6)
    return lambda px, py: ((px - x0) * scale, (y1 - py) * scale)


def test_multilayer_preserves_thin_text_strokes(tmp_path):
    im = _thin_text_image()
    res = e2d.run_extrude2d(
        im, tmp_path / "thin", mode="multilayer", mask_source="dark_on_light", threshold=240,
        target_size_mm=80.0, simplify_mm=0.05, num_layers=3, base_thickness_mm=3.0, layer_step_mm=1.0,
        backing_thickness_mm=2.0, backing_margin_mm=2.0, save_history=False,
    )
    mc = res.manifest["mesh_checks"]["multilayer"]
    assert mc["passed"] is True, mc
    assert mc["is_watertight"] is True
    assert mc["non_manifold_edges"] == 0
    assert res.manifest["bbox_parity"]["multilayer"]["passed"] is True
    assert res.silent_drops == 0
    reloaded = trimesh.load(res.files["stl"], force="mesh", process=True)
    assert e2d.validate_mesh(reloaded, "reload").passed is True

    mask, _rgb, _ = e2d.extract_mask(im, mask_source="dark_on_light", threshold=240)
    to_mm = _px_to_mm_mapper(mask, 80.0)
    _m, z_at = _top_z_sampler(res.files["stl"])
    arr = np.asarray(im.convert("L"))
    stroke_pts = [(x, y) for y in range(arr.shape[0]) for x in range(arr.shape[1]) if arr[y, x] < 40]
    zs = [z_at(*to_mm(x, y)) for x, y in stroke_pts[::3]]
    zs = [z for z in zs if z is not None]
    top_z = float(reloaded.bounds[1][2])
    raised = sum(1 for z in zs if z >= top_z - 1e-3)
    assert len(zs) > 50
    assert raised / len(zs) >= 0.6, f"thin strokes lost: only {raised}/{len(zs)} stroke samples on top tier"
    # Plaque background (light grey) must stay on the base tier, below the strokes.
    bg = z_at(*to_mm(40, 176))  # mid-tone band
    plaque = z_at(*to_mm(150, 110))  # light plaque body
    assert bg is not None and bg < top_z - 0.5
    assert plaque is not None and plaque < top_z - 0.5


def test_multilayer_height_direction_and_six_tiers_and_glb_colours(tmp_path):
    im = Image.new("RGB", (300, 200), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 280, 180], fill=(150, 150, 150))
    d.rectangle([40, 60, 130, 140], fill=(20, 20, 20))
    d.rectangle([170, 60, 260, 140], fill=(235, 235, 235))

    results = {}
    for hd in ("dark_raised", "light_raised"):
        res = e2d.run_extrude2d(
            im, tmp_path / hd, mode="multilayer", mask_source="dark_on_light", threshold=250,
            target_size_mm=80.0, simplify_mm=0.05, num_layers=3, base_thickness_mm=3.0,
            layer_step_mm=1.0, height_direction=hd, save_history=False,
        )
        assert res.manifest["parameters"]["height_direction"] == hd
        assert res.manifest["mesh_checks"]["multilayer"]["passed"] is True
        assert hd in res.info_text
        results[hd] = res

    mask, _, _ = e2d.extract_mask(im, mask_source="dark_on_light", threshold=250)
    to_mm = _px_to_mm_mapper(mask, 80.0)
    _m, zd = _top_z_sampler(results["dark_raised"].files["stl"])
    _m, zl = _top_z_sampler(results["light_raised"].files["stl"])
    dark_pt, light_pt = to_mm(85, 100), to_mm(215, 100)
    assert zd(*dark_pt) > zd(*light_pt) + 0.5, "dark_raised: dark block should stand higher than light block"
    assert zl(*light_pt) > zl(*dark_pt) + 0.5, "light_raised: light block should stand higher than dark block"

    # num_layers up to 6 (and clamped above 6)
    badge = _multitone_badge_image()
    r6 = e2d.run_extrude2d(
        badge, tmp_path / "six", mode="multilayer", mask_source="alpha", target_size_mm=75.0,
        num_layers=6, base_thickness_mm=2.0, layer_step_mm=1.0, save_history=False,
    )
    assert r6.manifest["parameters"]["num_layers"] == 6
    tiers6 = r6.manifest["stages"]["extrude_solid"]["tiers"]
    assert len(tiers6) >= 4
    assert r6.manifest["mesh_checks"]["multilayer"]["passed"] is True
    r9 = e2d.run_extrude2d(
        badge, tmp_path / "nine", mode="multilayer", mask_source="alpha", target_size_mm=75.0,
        num_layers=9, save_history=False,
    )
    assert r9.manifest["parameters"]["num_layers"] == 6

    # GLB preview is colour-coded per Z tier with crisp (unblended) palette colours.
    res = e2d.run_extrude2d(
        im, tmp_path / "col", mode="multilayer", mask_source="dark_on_light", threshold=250,
        target_size_mm=80.0, num_layers=3, backing_thickness_mm=2.0, save_history=False,
    )
    scene = trimesh.load(res.files["glb"])
    geom = list(scene.geometry.values())[0]
    cols = {tuple(int(c) for c in row[:3]) for row in np.unique(np.asarray(geom.visual.vertex_colors), axis=0)}
    palette = {tuple(c[:3]) for c in e2d.TIER_PREVIEW_PALETTE}
    assert tuple(e2d.BACKING_PREVIEW_RGBA[:3]) in cols
    assert len(cols & palette) >= 3, cols
    assert cols <= (palette | {tuple(e2d.BACKING_PREVIEW_RGBA[:3])}), cols
    tiers = res.manifest["stages"]["extrude_solid"]["tiers"]
    assert all("preview_color" in t for t in tiers)
    # STL export stays a plain single-mesh binary STL.
    stl = trimesh.load(res.files["stl"], force="mesh")
    assert isinstance(stl, trimesh.Trimesh) and stl.is_watertight

    # 2D preview draws tier overlay (differs from a plain contour preview).
    prev = np.asarray(Image.open(res.files["contour_preview"]).convert("RGB")).astype(int)
    plain = tmp_path / "plain.png"
    e2d.render_contour_preview(
        e2d.mask_to_polygons(e2d.extract_mask(im, mask_source="dark_on_light", threshold=250)[0], target_size_mm=80.0),
        plain,
    )
    plain_arr = np.asarray(Image.open(plain).convert("RGB")).astype(int)
    assert np.abs(prev - plain_arr).sum() > 0


def test_height_direction_rejects_unknown():
    with pytest.raises(ValueError):
        e2d.normalize_height_direction("sideways")
    assert e2d.normalize_height_direction(None) == "dark_raised"
