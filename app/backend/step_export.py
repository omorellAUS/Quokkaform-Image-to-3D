"""Pure-Python ISO 10303-21 AP214 (AUTOMOTIVE_DESIGN) B-Rep STEP exporter & validator.

Zero external CAD kernel dependencies (100% pure Python + numpy + shapely).
Compatible with Fusion 360, SolidWorks, FreeCAD, Rhino, and OpenCASCADE (OCP).

Two export paths:
  1. export_prisms_step / export_recessed_inlay_step:
     Exact 2.5D closed MANIFOLD_SOLID_BREP solids in millimetres (Z-up, 1:1 with STL).
     Every EDGE_CURVE in every CLOSED_SHELL is shared by exactly 2 ORIENTED_EDGEs
     with opposite orientations (.T. and .F.).
  2. export_nurbs_step:
     3D B-Rep surface model (SHELL_BASED_SURFACE_MODEL / OPEN_SHELL) combining exact
     trimmed PLANE faces (including inner hole loops), degree-3 B_SPLINE_SURFACE_WITH_KNOTS
     NURBS patches bounded by exact B_SPLINE_CURVE_WITH_KNOTS iso-curves, and planar quad/tri
     fallback faces.
  3. validate_step_file:
     Built-in structural & topological STEP validator checking AP214 sections, zero dangling
     #id references, zero NaN/Inf values, strict 2-sided opposite-orientation manifold edge
     sharing on every CLOSED_SHELL, non-degenerate edge lengths, and exact 3-axis bounding box.
"""

from __future__ import annotations

import datetime
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient


MIN_EDGE_LEN_MM = 1e-4
MIN_POLY_AREA_MM2 = 1e-5
COLLINEAR_SIN_TOL = 1e-6


def _fmt(val: float) -> str:
    """Format a finite float cleanly for STEP (no NaN/Inf, avoid '-0.0')."""
    v = float(val)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite coordinate in STEP export: {val!r}")
    if abs(v) < 1e-12:
        v = 0.0
    s = f"{v:.8f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if s == "-0.0":
        s = "0.0"
    return s


def _esc(text: str) -> str:
    """Escape a STEP single-quoted string."""
    return str(text or "").replace("\\", "\\\\").replace("'", "''")


def _unit_vec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Zero-length direction vector in STEP export")
    return v / n


def _ortho_ref(normal: np.ndarray) -> np.ndarray:
    """Return a unit vector orthogonal to normal for AXIS2_PLACEMENT_3D."""
    n = _unit_vec(normal)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ref = ref - float(np.dot(ref, n)) * n
    return _unit_vec(ref)


def _clean_ring_2d(
    coords: Sequence[Tuple[float, float]],
    want_ccw: bool,
    min_edge: float = MIN_EDGE_LEN_MM,
) -> Optional[List[Tuple[float, float]]]:
    """Deduplicate near-zero edges, drop collinear vertices, and enforce winding."""
    pts = [(float(p[0]), float(p[1])) for p in coords]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < min_edge:
        pts.pop()
    if len(pts) < 3:
        return None

    dedup: List[Tuple[float, float]] = []
    for p in pts:
        if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) >= min_edge:
            dedup.append(p)
    while len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) < min_edge:
        dedup.pop()
    if len(dedup) < 3:
        return None

    for _ in range(3):
        if len(dedup) < 3:
            return None
        cleaned: List[Tuple[float, float]] = []
        n = len(dedup)
        for i in range(n):
            p_prev = dedup[(i - 1) % n]
            p_curr = dedup[i]
            p_next = dedup[(i + 1) % n]
            vx1, vy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            vx2, vy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1 = math.hypot(vx1, vy1)
            l2 = math.hypot(vx2, vy2)
            if l1 < min_edge or l2 < min_edge:
                continue
            cross = (vx1 * vy2 - vy1 * vx2) / (l1 * l2)
            dot = (vx1 * vx2 + vy1 * vy2) / (l1 * l2)
            if abs(cross) < COLLINEAR_SIN_TOL and dot > 0.0:
                continue
            cleaned.append(p_curr)
        if len(cleaned) == len(dedup):
            break
        dedup = cleaned

    if len(dedup) < 3:
        return None

    area2 = 0.0
    n = len(dedup)
    for i in range(n):
        x0, y0 = dedup[i]
        x1, y1 = dedup[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    if abs(area2) * 0.5 < MIN_POLY_AREA_MM2:
        return None
    if want_ccw and area2 < 0.0:
        dedup.reverse()
    elif not want_ccw and area2 > 0.0:
        dedup.reverse()
    return dedup


def _clean_ring_3d(
    pts: np.ndarray,
    normal: np.ndarray,
    want_ccw: bool,
    min_edge: float = MIN_EDGE_LEN_MM,
) -> Optional[np.ndarray]:
    """Deduplicate close/collinear 3D planar loop vertices and enforce winding wrt normal."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 3:
        return None
    if np.linalg.norm(arr[0] - arr[-1]) < min_edge:
        arr = arr[:-1]
    if len(arr) < 3:
        return None

    dedup: List[np.ndarray] = []
    for p in arr:
        if not dedup or float(np.linalg.norm(p - dedup[-1])) >= min_edge:
            dedup.append(p)
    while len(dedup) >= 2 and float(np.linalg.norm(dedup[0] - dedup[-1])) < min_edge:
        dedup.pop()
    if len(dedup) < 3:
        return None

    for _ in range(3):
        if len(dedup) < 3:
            return None
        cleaned: List[np.ndarray] = []
        n = len(dedup)
        for i in range(n):
            v1 = dedup[i] - dedup[(i - 1) % n]
            v2 = dedup[(i + 1) % n] - dedup[i]
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 < min_edge or l2 < min_edge:
                continue
            cross_n = float(np.linalg.norm(np.cross(v1, v2))) / (l1 * l2)
            dot = float(np.dot(v1, v2)) / (l1 * l2)
            if cross_n < COLLINEAR_SIN_TOL and dot > 0.0:
                continue
            cleaned.append(dedup[i])
        if len(cleaned) == len(dedup):
            break
        dedup = cleaned

    if len(dedup) < 3:
        return None

    out = np.asarray(dedup, dtype=np.float64)
    nrm = _unit_vec(normal)
    c = out.mean(axis=0)
    rel = out - c
    area_vec = 0.5 * np.cross(rel, np.roll(rel, -1, axis=0)).sum(axis=0)
    signed_area = float(np.dot(area_vec, nrm))
    if abs(signed_area) < MIN_POLY_AREA_MM2:
        return None
    if want_ccw and signed_area < 0.0:
        out = out[::-1].copy()
    elif not want_ccw and signed_area > 0.0:
        out = out[::-1].copy()
    return out


class _StepWriter:
    """Low-level ISO 10303-21 AP214 entity builder."""

    def __init__(self, product_name: str = "QuokkaForm", filename: str = "model.step") -> None:
        self.product_name = product_name
        self.filename = filename
        self._lines: List[str] = []
        self._next_id = 1
        self._dir_cache: Dict[Tuple[str, str, str], int] = {}

    def add(self, entity: str) -> int:
        eid = self._next_id
        self._next_id += 1
        self._lines.append(f"#{eid}={entity};")
        return eid

    def cartesian_point(self, x: float, y: float, z: float, name: str = "") -> int:
        return self.add(f"CARTESIAN_POINT('{_esc(name)}',({_fmt(x)},{_fmt(y)},{_fmt(z)}))")

    def direction(self, dx: float, dy: float, dz: float, name: str = "") -> int:
        u = _unit_vec(np.array([dx, dy, dz], dtype=np.float64))
        key = (_fmt(u[0]), _fmt(u[1]), _fmt(u[2]))
        if not name and key in self._dir_cache:
            return self._dir_cache[key]
        eid = self.add(f"DIRECTION('{_esc(name)}',({key[0]},{key[1]},{key[2]}))")
        if not name:
            self._dir_cache[key] = eid
        return eid

    def vector(self, dir_id: int, mag: float = 1.0, name: str = "") -> int:
        return self.add(f"VECTOR('{_esc(name)}',#{dir_id},{_fmt(mag)})")

    def axis2_placement_3d(
        self,
        origin: Tuple[float, float, float],
        axis: Tuple[float, float, float],
        ref_dir: Optional[Tuple[float, float, float]] = None,
        name: str = "",
    ) -> int:
        p_id = self.cartesian_point(*origin)
        z_id = self.direction(*axis)
        if ref_dir is None:
            r = _ortho_ref(np.array(axis, dtype=np.float64))
            ref_dir = (float(r[0]), float(r[1]), float(r[2]))
        x_id = self.direction(*ref_dir)
        return self.add(f"AXIS2_PLACEMENT_3D('{_esc(name)}',#{p_id},#{z_id},#{x_id})")

    def plane(
        self,
        origin: Tuple[float, float, float],
        normal: Tuple[float, float, float],
        ref_dir: Optional[Tuple[float, float, float]] = None,
        name: str = "",
    ) -> int:
        ax = self.axis2_placement_3d(origin, normal, ref_dir=ref_dir)
        return self.add(f"PLANE('{_esc(name)}',#{ax})")

    def vertex_point(self, x: float, y: float, z: float) -> Tuple[int, int]:
        cp = self.cartesian_point(x, y, z)
        vp = self.add(f"VERTEX_POINT('',#{cp})")
        return vp, cp

    def line_edge(
        self,
        v_start: int,
        p_start: Tuple[float, float, float],
        v_end: int,
        p_end: Tuple[float, float, float],
    ) -> int:
        dx = p_end[0] - p_start[0]
        dy = p_end[1] - p_start[1]
        dz = p_end[2] - p_start[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-7:
            raise ValueError(f"Degenerate zero-length edge ({length:.3e} mm) in STEP export")
        cp = self.cartesian_point(*p_start)
        d = self.direction(dx, dy, dz)
        vec = self.vector(d, 1.0)
        line = self.add(f"LINE('',#{cp},#{vec})")
        return self.add(f"EDGE_CURVE('',#{v_start},#{v_end},#{line},.T.)")

    def oriented_edge(self, edge_curve_id: int, orientation: bool) -> int:
        flag = ".T." if orientation else ".F."
        return self.add(f"ORIENTED_EDGE('',*,*,#{edge_curve_id},{flag})")

    def edge_loop(self, oriented_edges: Sequence[int]) -> int:
        refs = ",".join(f"#{e}" for e in oriented_edges)
        return self.add(f"EDGE_LOOP('',({refs}))")

    def face_outer_bound(self, loop_id: int, orientation: bool = True) -> int:
        flag = ".T." if orientation else ".F."
        return self.add(f"FACE_OUTER_BOUND('',#{loop_id},{flag})")

    def face_bound(self, loop_id: int, orientation: bool = True) -> int:
        flag = ".T." if orientation else ".F."
        return self.add(f"FACE_BOUND('',#{loop_id},{flag})")

    def advanced_face(self, bound_ids: Sequence[int], surface_id: int, same_sense: bool = True) -> int:
        refs = ",".join(f"#{b}" for b in bound_ids)
        flag = ".T." if same_sense else ".F."
        return self.add(f"ADVANCED_FACE('',({refs}),#{surface_id},{flag})")

    def setup_ap214_header_entities(self) -> Tuple[int, int, int]:
        """Emit AP214 product, context, and mm unit entities.

        Returns (product_def_shape_id, geom_context_id, origin_axis_id).
        """
        app_ctx = self.add("APPLICATION_CONTEXT('automotive design')")
        self.add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})")
        prod_ctx = self.add(f"PRODUCT_CONTEXT('',#{app_ctx},'mechanical')")
        prod = self.add(
            f"PRODUCT('{_esc(self.product_name)}','{_esc(self.product_name)}','',(#{prod_ctx}))"
        )
        prod_form = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
        pd_ctx = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
        pd = self.add(f"PRODUCT_DEFINITION('design','',#{prod_form},#{pd_ctx})")
        pds = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")

        len_u = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        ang_u = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        sol_u = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        unc = self.add(
            f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#{len_u},"
            "'distance_accuracy_value','confusion accuracy')"
        )
        ctx = self.add(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
            f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_u},#{ang_u},#{sol_u}))"
            f"REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY'))"
        )
        origin_ax = self.axis2_placement_3d((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), name="Origin")
        return pds, ctx, origin_ax

    def render(self) -> str:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        header = [
            "ISO-10303-21;",
            "HEADER;",
            "FILE_DESCRIPTION(('QuokkaForm B-Rep STEP export'),'2;1');",
            f"FILE_NAME('{_esc(self.filename)}','{ts}',('QuokkaForm'),('QuokkaForm'),"
            "'QuokkaForm Pure-Python STEP Exporter','QuokkaForm','');",
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
            "ENDSEC;",
            "DATA;",
        ]
        footer = ["ENDSEC;", "END-ISO-10303-21;", ""]
        return "\n".join(header + self._lines + footer)


# ---------------------------------------------------------------------------
# 1. Exact 2.5D Planar Prism Solids (MANIFOLD_SOLID_BREP)
# ---------------------------------------------------------------------------

def _emit_ring_prism_geometry(
    w: _StepWriter,
    ring: List[Tuple[float, float]],
    z0: float,
    z1: float,
) -> Tuple[List[int], List[int], List[int]]:
    """Create bottom/top vertices and bottom/top/vertical EDGE_CURVEs for one closed 2D ring."""
    m = len(ring)
    vb: List[int] = []
    vt: List[int] = []
    pb: List[Tuple[float, float, float]] = []
    pt: List[Tuple[float, float, float]] = []
    for x, y in ring:
        p0 = (x, y, z0)
        p1 = (x, y, z1)
        v0, _ = w.vertex_point(*p0)
        v1, _ = w.vertex_point(*p1)
        vb.append(v0)
        vt.append(v1)
        pb.append(p0)
        pt.append(p1)

    eb: List[int] = []
    et: List[int] = []
    ev: List[int] = []
    for i in range(m):
        j = (i + 1) % m
        eb.append(w.line_edge(vb[i], pb[i], vb[j], pb[j]))
        et.append(w.line_edge(vt[i], pt[i], vt[j], pt[j]))
        ev.append(w.line_edge(vb[i], pb[i], vt[i], pt[i]))
    return eb, et, ev


def _emit_prism_solid(
    w: _StepWriter,
    name: str,
    poly: Polygon,
    z0: float,
    z1: float,
) -> Optional[int]:
    """Emit one exact watertight MANIFOLD_SOLID_BREP for a planar polygon extruded z0..z1."""
    if z1 <= z0 + 1e-6 or poly.is_empty:
        return None
    poly = orient(poly, sign=1.0)
    outer = _clean_ring_2d(list(poly.exterior.coords), want_ccw=True)
    if outer is None:
        return None
    holes: List[List[Tuple[float, float]]] = []
    for h in poly.interiors:
        hr = _clean_ring_2d(list(h.coords), want_ccw=False)
        if hr is not None:
            holes.append(hr)

    rings = [outer] + holes
    ring_edges: List[Tuple[List[Tuple[float, float]], List[int], List[int], List[int]]] = []
    for r in rings:
        eb, et, ev = _emit_ring_prism_geometry(w, r, z0, z1)
        ring_edges.append((r, eb, et, ev))

    faces: List[int] = []

    # Bottom face at z = z0 (normal -Z): reverse every ring so outer is CCW from -Z, holes CW from -Z.
    bot_bounds: List[int] = []
    for idx, (_r, eb, _et, _ev) in enumerate(ring_edges):
        oes = [w.oriented_edge(eb[i], False) for i in range(len(eb) - 1, -1, -1)]
        lp = w.edge_loop(oes)
        bot_bounds.append(w.face_outer_bound(lp) if idx == 0 else w.face_bound(lp))
    bot_plane = w.plane((outer[0][0], outer[0][1], z0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    faces.append(w.advanced_face(bot_bounds, bot_plane, same_sense=True))

    # Top face at z = z1 (normal +Z): forward order (outer CCW, holes CW).
    top_bounds: List[int] = []
    for idx, (_r, _eb, et, _ev) in enumerate(ring_edges):
        oes = [w.oriented_edge(et[i], True) for i in range(len(et))]
        lp = w.edge_loop(oes)
        top_bounds.append(w.face_outer_bound(lp) if idx == 0 else w.face_bound(lp))
    top_plane = w.plane((outer[0][0], outer[0][1], z1), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    faces.append(w.advanced_face(top_bounds, top_plane, same_sense=True))

    # Vertical side faces for outer ring and every hole ring.
    # For both CCW outer and CW hole rings, outward solid normal is (dy, -dx, 0) / L.
    for r, eb, et, ev in ring_edges:
        m = len(r)
        for i in range(m):
            j = (i + 1) % m
            x0, y0 = r[i]
            x1, y1 = r[j]
            dx, dy = x1 - x0, y1 - y0
            nx, ny = dy, -dx
            side_plane = w.plane((x0, y0, z0), (nx, ny, 0.0), (dx, dy, 0.0))
            oes = [
                w.oriented_edge(eb[i], True),
                w.oriented_edge(ev[j], True),
                w.oriented_edge(et[i], False),
                w.oriented_edge(ev[i], False),
            ]
            lp = w.edge_loop(oes)
            faces.append(w.advanced_face([w.face_outer_bound(lp)], side_plane, same_sense=True))

    frefs = ",".join(f"#{f}" for f in faces)
    shell = w.add(f"CLOSED_SHELL('',({frefs}))")
    return w.add(f"MANIFOLD_SOLID_BREP('{_esc(name)}',#{shell})")


def _emit_recessed_base_solid(
    w: _StepWriter,
    name: str,
    base_outer: Polygon,
    pocket_polygons: Sequence[Polygon],
    z_floor: float,
    z_top: float,
) -> Optional[int]:
    """Emit ONE monolithic watertight MANIFOLD_SOLID_BREP for the recessed inlay base plate.

    Topology (matches extrude2d.build_recessed_inlay_base 1:1):
      - Bottom face at z = 0 (-Z normal): exterior of base_outer
      - Outer vertical walls (0 -> z_top): exterior of base_outer
      - Pocket floor faces at z = z_floor (+Z normal): each pocket polygon (with any interior islands)
      - Pocket vertical walls (z_floor -> z_top): outward normal pointing INTO the pocket
      - Top rim & raised island cap faces at z = z_top (+Z normal): exact topological difference B \\ P.
    """
    if z_top <= z_floor + 1e-6 or z_floor <= 1e-6:
        return None
    base_outer = orient(base_outer, sign=1.0)
    outer_ring = _clean_ring_2d(list(base_outer.exterior.coords), want_ccw=True)
    if outer_ring is None:
        return None

    eb_out, et_out, ev_out = _emit_ring_prism_geometry(w, outer_ring, 0.0, z_top)

    faces: List[int] = []

    # 1. Bottom face at z = 0 (-Z normal)
    bot_oes = [w.oriented_edge(eb_out[i], False) for i in range(len(eb_out) - 1, -1, -1)]
    bot_plane = w.plane((outer_ring[0][0], outer_ring[0][1], 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    faces.append(w.advanced_face([w.face_outer_bound(w.edge_loop(bot_oes))], bot_plane, same_sense=True))

    # 2. Outer wall (0 -> z_top)
    m_out = len(outer_ring)
    for i in range(m_out):
        j = (i + 1) % m_out
        x0, y0 = outer_ring[i]
        x1, y1 = outer_ring[j]
        dx, dy = x1 - x0, y1 - y0
        side_plane = w.plane((x0, y0, 0.0), (dy, -dx, 0.0), (dx, dy, 0.0))
        oes = [
            w.oriented_edge(eb_out[i], True),
            w.oriented_edge(ev_out[j], True),
            w.oriented_edge(et_out[i], False),
            w.oriented_edge(ev_out[i], False),
        ]
        faces.append(w.advanced_face([w.face_outer_bound(w.edge_loop(oes))], side_plane, same_sense=True))

    # 3. Clean pockets and emit pocket floors (z_floor) + pocket walls (z_floor -> z_top).
    cleaned_pockets: List[Tuple[Polygon, List[int], List[Tuple[Polygon, List[int]]]]] = []

    for p in pocket_polygons:
        if p.is_empty:
            continue
        p = orient(p, sign=1.0)
        p_ext = _clean_ring_2d(list(p.exterior.coords), want_ccw=True)
        if p_ext is None:
            continue
        p_ints: List[List[Tuple[float, float]]] = []
        for h in p.interiors:
            hr = _clean_ring_2d(list(h.coords), want_ccw=False)
            if hr is not None:
                p_ints.append(hr)

        p_rings = [p_ext] + p_ints
        floor_bounds: List[int] = []
        et_ext_edges: List[int] = []
        island_caps: List[Tuple[Polygon, List[int]]] = []

        for r_idx, r in enumerate(p_rings):
            ef, et, ev = _emit_ring_prism_geometry(w, r, z_floor, z_top)
            fl_oes = [w.oriented_edge(ef[i], True) for i in range(len(ef))]
            fl_lp = w.edge_loop(fl_oes)
            floor_bounds.append(w.face_outer_bound(fl_lp) if r_idx == 0 else w.face_bound(fl_lp))

            # Pocket wall (z_floor -> z_top): outward normal points INTO the pocket = (-dy, +dx, 0)
            mr = len(r)
            for i in range(mr):
                j = (i + 1) % mr
                x0, y0 = r[i]
                x1, y1 = r[j]
                dx, dy = x1 - x0, y1 - y0
                wall_plane = w.plane((x1, y1, z_floor), (-dy, dx, 0.0), (-dx, -dy, 0.0))
                oes = [
                    w.oriented_edge(ef[i], False),
                    w.oriented_edge(ev[i], True),
                    w.oriented_edge(et[i], True),
                    w.oriented_edge(ev[j], False),
                ]
                faces.append(w.advanced_face([w.face_outer_bound(w.edge_loop(oes))], wall_plane, same_sense=True))

            if r_idx == 0:
                et_ext_edges = et
            else:
                island_poly = orient(Polygon(list(reversed(r))), sign=1.0)
                island_caps.append((island_poly, et))

        fl_plane = w.plane((p_ext[0][0], p_ext[0][1], z_floor), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        faces.append(w.advanced_face(floor_bounds, fl_plane, same_sense=True))
        cleaned_pockets.append((orient(Polygon(p_ext), sign=1.0), et_ext_edges, island_caps))

    # 4. Top rim & raised island cap faces at z = z_top (+Z normal).
    cap_candidates: List[Tuple[Polygon, List[int], bool]] = [(base_outer, et_out, True)]
    for _pp, _et_ext, islands in cleaned_pockets:
        for isl_poly, isl_et in islands:
            cap_candidates.append((isl_poly, isl_et, False))

    cap_holes: List[List[List[int]]] = [[] for _ in cap_candidates]
    for p_poly, p_et_ext, _islands in cleaned_pockets:
        rep = p_poly.representative_point()
        containing = [
            idx for idx, (cpoly, _cet, _fwd) in enumerate(cap_candidates)
            if cpoly.area > p_poly.area and cpoly.contains(rep)
        ]
        if containing:
            owner = min(containing, key=lambda idx: cap_candidates[idx][0].area)
            cap_holes[owner].append(p_et_ext)

    top_plane_ref = (outer_ring[0][0], outer_ring[0][1], z_top)
    for (cpoly, c_et, is_fwd), hole_ets in zip(cap_candidates, cap_holes):
        if is_fwd:
            outer_oes = [w.oriented_edge(c_et[i], True) for i in range(len(c_et))]
        else:
            outer_oes = [w.oriented_edge(c_et[i], False) for i in range(len(c_et) - 1, -1, -1)]
        bounds = [w.face_outer_bound(w.edge_loop(outer_oes))]
        for h_et in hole_ets:
            h_oes = [w.oriented_edge(h_et[i], False) for i in range(len(h_et) - 1, -1, -1)]
            bounds.append(w.face_bound(w.edge_loop(h_oes)))
        tp = w.plane(top_plane_ref, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        faces.append(w.advanced_face(bounds, tp, same_sense=True))

    frefs = ",".join(f"#{f}" for f in faces)
    shell = w.add(f"CLOSED_SHELL('',({frefs}))")
    return w.add(f"MANIFOLD_SOLID_BREP('{_esc(name)}',#{shell})")


def _unpack_polygons(geoms: Iterable[Any]) -> List[Polygon]:
    out: List[Polygon] = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if isinstance(g, Polygon):
            out.append(g)
        elif isinstance(g, MultiPolygon):
            out.extend(list(g.geoms))
    return out


def export_prisms_step(
    path: str | Path,
    solid_specs: Sequence[Tuple[str, Sequence[Polygon], float, float]],
    product_name: str = "QuokkaForm_2D",
) -> Dict[str, Any]:
    """Export one or more named 2.5D planar prism groups as an AP214 STEP solid file.

    Each entry in solid_specs is (name, polygons, z_from_mm, z_to_mm) and produces
    one MANIFOLD_SOLID_BREP per polygon extruded from z_from_mm to z_to_mm (mm, Z-up).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = _StepWriter(product_name=product_name, filename=out_path.name)
    pds, ctx, origin_ax = w.setup_ap214_header_entities()

    solid_ids: List[int] = []
    body_names: List[str] = []
    for spec_name, raw_polys, z0, z1 in solid_specs:
        polys = _unpack_polygons(raw_polys)
        multi = len(polys) > 1
        for idx, poly in enumerate(polys):
            bname = f"{spec_name}_{idx + 1}" if multi else spec_name
            sid = _emit_prism_solid(w, bname, poly, float(z0), float(z1))
            if sid is not None:
                solid_ids.append(sid)
                body_names.append(bname)

    if not solid_ids:
        raise ValueError("No valid planar polygons to export to STEP.")

    items = ",".join(f"#{i}" for i in [origin_ax] + solid_ids)
    rep = w.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{_esc(product_name)}',({items}),#{ctx})")
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")

    out_path.write_text(w.render(), encoding="utf-8")
    val = validate_step_file(out_path)
    return {
        "path": str(out_path),
        "solid_count": len(solid_ids),
        "body_names": body_names,
        "validation": val,
    }


def export_recessed_inlay_step(
    base_path: str | Path,
    insert_path: str | Path,
    assembly_path: str | Path,
    base_outer: Polygon,
    female_polys: Sequence[Polygon],
    male_polys: Sequence[Polygon],
    z_floor: float,
    base_thickness_mm: float,
    inlay_thickness_mm: float,
    insert_z_offset_mm: Optional[float] = None,
) -> Dict[str, Dict[str, Any]]:
    """Export inlay_base.step, inlay_insert.step, and combined inlay_assembly.step.

    All three files are true AP214 MANIFOLD_SOLID_BREP files in millimetres (Z-up):
      - inlay_base.step: single monolithic solid body with the recessed pocket.
      - inlay_insert.step: male insert solid body/bodies at z = 0..inlay_thickness_mm.
      - inlay_assembly.step: combined multi-body STEP with inlay_base + inlay_insert
        seated directly in the pocket at z = z_floor..z_floor + inlay_thickness_mm.
    """
    b_path = Path(base_path)
    i_path = Path(insert_path)
    a_path = Path(assembly_path)
    for p in (b_path, i_path, a_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    # 1. inlay_base.step
    wb = _StepWriter(product_name="QuokkaForm_Inlay_Base", filename=b_path.name)
    pds_b, ctx_b, ax_b = wb.setup_ap214_header_entities()
    base_sid = _emit_recessed_base_solid(
        wb, "inlay_base", base_outer, female_polys, float(z_floor), float(base_thickness_mm)
    )
    if base_sid is None:
        raise ValueError("Failed to build recessed inlay base STEP solid.")
    rep_b = wb.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('QuokkaForm_Inlay_Base',(#{ax_b},#{base_sid}),#{ctx_b})")
    wb.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds_b},#{rep_b})")
    b_path.write_text(wb.render(), encoding="utf-8")
    base_rep = {
        "path": str(b_path),
        "solid_count": 1,
        "body_names": ["inlay_base"],
        "validation": validate_step_file(b_path),
    }

    # 2. inlay_insert.step (z = 0..inlay_thickness_mm, matching inlay_insert.stl 1:1)
    ins_rep = export_prisms_step(
        i_path,
        [("inlay_insert", male_polys, 0.0, float(inlay_thickness_mm))],
        product_name="QuokkaForm_Inlay_Insert",
    )

    # 3. inlay_assembly.step (base + insert seated in pocket)
    z_ins0 = float(z_floor) if insert_z_offset_mm is None else float(insert_z_offset_mm)
    z_ins1 = z_ins0 + float(inlay_thickness_mm)
    wa = _StepWriter(product_name="QuokkaForm_Inlay_Assembly", filename=a_path.name)
    pds_a, ctx_a, ax_a = wa.setup_ap214_header_entities()
    asm_ids: List[int] = []
    asm_names: List[str] = []
    ab_sid = _emit_recessed_base_solid(
        wa, "inlay_base", base_outer, female_polys, float(z_floor), float(base_thickness_mm)
    )
    if ab_sid is not None:
        asm_ids.append(ab_sid)
        asm_names.append("inlay_base")
    m_polys = _unpack_polygons(male_polys)
    multi = len(m_polys) > 1
    for idx, poly in enumerate(m_polys):
        bname = f"inlay_insert_{idx + 1}" if multi else "inlay_insert"
        sid = _emit_prism_solid(wa, bname, poly, z_ins0, z_ins1)
        if sid is not None:
            asm_ids.append(sid)
            asm_names.append(bname)
    items_a = ",".join(f"#{i}" for i in [ax_a] + asm_ids)
    rep_a = wa.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('QuokkaForm_Inlay_Assembly',({items_a}),#{ctx_a})")
    wa.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds_a},#{rep_a})")
    a_path.write_text(wa.render(), encoding="utf-8")
    asm_rep = {
        "path": str(a_path),
        "solid_count": len(asm_ids),
        "body_names": asm_names,
        "validation": validate_step_file(a_path),
    }

    return {"step_base": base_rep, "step_insert": ins_rep, "step_assembly": asm_rep}


# ---------------------------------------------------------------------------
# 2. 3D B-Rep Surface STEP Export (PLANEs + NURBS B-Splines + Quad Fallbacks)
# ---------------------------------------------------------------------------

def _knots_and_mults(knot_vec: np.ndarray, tol: float = 1e-10) -> Tuple[List[float], List[int]]:
    """Convert a clamped knot vector into STEP (unique_knots, multiplicities)."""
    kv = [float(x) for x in knot_vec]
    uniq: List[float] = []
    mults: List[int] = []
    for k in kv:
        if uniq and abs(k - uniq[-1]) <= tol:
            mults[-1] += 1
        else:
            uniq.append(k)
            mults.append(1)
    return uniq, mults


def _emit_planar_face_3d(
    w: _StepWriter,
    origin: np.ndarray,
    normal: np.ndarray,
    outer: np.ndarray,
    holes: Sequence[np.ndarray] = (),
) -> Optional[int]:
    """Emit a trimmed planar ADVANCED_FACE (outer CCW + optional CW hole loops)."""
    nrm = _unit_vec(normal)
    out_ring = _clean_ring_3d(outer, nrm, want_ccw=True)
    if out_ring is None:
        return None
    hole_rings: List[np.ndarray] = []
    for h in holes:
        hr = _clean_ring_3d(h, nrm, want_ccw=False)
        if hr is not None:
            hole_rings.append(hr)

    bounds: List[int] = []
    for r_idx, ring in enumerate([out_ring] + hole_rings):
        m = len(ring)
        verts: List[int] = []
        pts: List[Tuple[float, float, float]] = []
        for p in ring:
            pt = (float(p[0]), float(p[1]), float(p[2]))
            vp, _ = w.vertex_point(*pt)
            verts.append(vp)
            pts.append(pt)
        oes: List[int] = []
        for i in range(m):
            j = (i + 1) % m
            ec = w.line_edge(verts[i], pts[i], verts[j], pts[j])
            oes.append(w.oriented_edge(ec, True))
        lp = w.edge_loop(oes)
        bounds.append(w.face_outer_bound(lp) if r_idx == 0 else w.face_bound(lp))

    org = (float(origin[0]), float(origin[1]), float(origin[2]))
    pl = w.plane(org, (float(nrm[0]), float(nrm[1]), float(nrm[2])))
    return w.advanced_face(bounds, pl, same_sense=True)


def _emit_bspline_curve(
    w: _StepWriter,
    cp_ids: Sequence[int],
    degree: int,
    knots_u: Sequence[float],
    mults_u: Sequence[int],
    closed: bool = False,
) -> int:
    c_refs = ",".join(f"#{c}" for c in cp_ids)
    m_str = ",".join(str(int(m)) for m in mults_u)
    k_str = ",".join(_fmt(k) for k in knots_u)
    cl = ".T." if closed else ".F."
    return w.add(
        f"B_SPLINE_CURVE_WITH_KNOTS('',{int(degree)},({c_refs}),.UNSPECIFIED.,"
        f"{cl},.F.,({m_str}),({k_str}),.UNSPECIFIED.)"
    )


def _emit_nurbs_face_3d(
    w: _StepWriter,
    ctrl: np.ndarray,
    degree: int = 3,
    name: str = "",
) -> Optional[int]:
    """Emit a degree-3 B_SPLINE_SURFACE_WITH_KNOTS bounded by its 4 iso-curves."""
    from .cad_nurbs import knots as nurbs_knots

    arr = np.asarray(ctrl, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    nu, nv, _ = arr.shape
    if nu < degree + 1 or nv < degree + 1:
        return None

    cp_grid: List[List[int]] = []
    for i in range(nu):
        row: List[int] = []
        for j in range(nv):
            row.append(w.cartesian_point(float(arr[i, j, 0]), float(arr[i, j, 1]), float(arr[i, j, 2])))
        cp_grid.append(row)

    ku_uniq, mu_uniq = _knots_and_mults(nurbs_knots(nu, degree))
    kv_uniq, mv_uniq = _knots_and_mults(nurbs_knots(nv, degree))

    u_closed = bool(np.linalg.norm(arr[0] - arr[-1], axis=-1).max() < 1e-4)
    v_closed = bool(np.linalg.norm(arr[:, 0] - arr[:, -1], axis=-1).max() < 1e-4)

    rows_str = ",".join("(" + ",".join(f"#{c}" for c in row) + ")" for row in cp_grid)
    mu_str = ",".join(str(m) for m in mu_uniq)
    mv_str = ",".join(str(m) for m in mv_uniq)
    ku_str = ",".join(_fmt(k) for k in ku_uniq)
    kv_str = ",".join(_fmt(k) for k in kv_uniq)
    surf_id = w.add(
        f"B_SPLINE_SURFACE_WITH_KNOTS('{_esc(name)}',{degree},{degree},({rows_str}),"
        f".UNSPECIFIED.,.F.,.F.,.F.,({mu_str}),({mv_str}),({ku_str}),({kv_str}),.UNSPECIFIED.)"
    )

    v00 = w.add(f"VERTEX_POINT('',#{cp_grid[0][0]})")
    v10 = v00 if u_closed else w.add(f"VERTEX_POINT('',#{cp_grid[nu - 1][0]})")
    v01 = v00 if v_closed else w.add(f"VERTEX_POINT('',#{cp_grid[0][nv - 1]})")
    if u_closed and v_closed:
        v11 = v00
    elif u_closed:
        v11 = v01
    elif v_closed:
        v11 = v10
    else:
        v11 = w.add(f"VERTEX_POINT('',#{cp_grid[nu - 1][nv - 1]})")

    c_v0 = _emit_bspline_curve(w, [cp_grid[i][0] for i in range(nu)], degree, ku_uniq, mu_uniq, closed=u_closed)
    e_v0 = w.add(f"EDGE_CURVE('',#{v00},#{v10},#{c_v0},.T.)")

    c_v1 = _emit_bspline_curve(w, [cp_grid[i][nv - 1] for i in range(nu)], degree, ku_uniq, mu_uniq, closed=u_closed)
    e_v1 = w.add(f"EDGE_CURVE('',#{v01},#{v11},#{c_v1},.T.)")

    c_u0 = _emit_bspline_curve(w, [cp_grid[0][j] for j in range(nv)], degree, kv_uniq, mv_uniq, closed=v_closed)
    e_u0 = w.add(f"EDGE_CURVE('',#{v00},#{v01},#{c_u0},.T.)")

    if u_closed:
        e_u1 = e_u0
    else:
        c_u1 = _emit_bspline_curve(w, [cp_grid[nu - 1][j] for j in range(nv)], degree, kv_uniq, mv_uniq, closed=v_closed)
        e_u1 = w.add(f"EDGE_CURVE('',#{v10},#{v11},#{c_u1},.T.)")

    oes = [
        w.oriented_edge(e_v0, True),
        w.oriented_edge(e_u1, True),
        w.oriented_edge(e_v1, False),
        w.oriented_edge(e_u0, False),
    ]
    lp = w.edge_loop(oes)
    return w.advanced_face([w.face_outer_bound(lp)], surf_id, same_sense=True)


def _collect_quad_fallback_faces(
    w: _StepWriter,
    V: np.ndarray,
    polys: Sequence[Sequence[int]],
) -> List[int]:
    """Emit fallback quad/tri polygons as planar ADVANCED_FACEs and return their IDs."""
    out: List[int] = []
    V_arr = np.asarray(V, dtype=np.float64)
    for p in polys:
        if len(p) < 3:
            continue
        pts = V_arr[list(p)]
        tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [(pts[0], pts[1], pts[2])]
        if len(p) == 4:
            n1 = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            ln1 = float(np.linalg.norm(n1))
            if ln1 > 1e-10 and abs(float(np.dot(pts[3] - pts[0], n1 / ln1))) < 1e-3:
                fid = _emit_planar_face_3d(w, pts[0], n1 / ln1, pts)
                if fid is not None:
                    out.append(fid)
                continue
            tris.append((pts[0], pts[2], pts[3]))
        elif len(p) > 4:
            tris = [(pts[0], pts[j], pts[j + 1]) for j in range(1, len(p) - 1)]

        for a, b, c in tris:
            n = np.cross(b - a, c - a)
            if float(np.linalg.norm(n)) < 1e-10:
                continue
            fid = _emit_planar_face_3d(w, a, n, np.asarray([a, b, c]))
            if fid is not None:
                out.append(fid)
    return out


def export_nurbs_step(
    path: str | Path,
    V: np.ndarray,
    polys: List[List[int]],
    groups: List[str],
    source: Any,
    tolerance: float = 0.2,
    spacing: float = 5.0,
    fitted_records: Optional[List[Dict[str, Any]]] = None,
    nurbs_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Export 3D CAD fitted planar + NURBS + fallback surfaces as an AP214 STEP B-Rep file.

    When fitted_records is provided (from cad_nurbs.export_3dm), reuses the exact fitted
    planes and degree-3 NURBS control nets without re-running the solver.
    """
    from . import cad_nurbs as cn

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tolerance, spacing = cn.check_nurbs_options(tolerance, spacing)

    if fitted_records is None:
        by_group: Dict[str, List[List[int]]] = defaultdict(list)
        for p, g in zip(polys, groups):
            by_group[g].append(p)
        samples_of = cn._assign_samples(V, polys, groups, source, spacing)
        fitted_records = []
        notes: List[str] = []
        all_d_max, sq_sum, n_pts = 0.0, 0.0, 0
        for g in sorted(by_group):
            gp = by_group[g]
            try:
                if g.startswith("flat"):
                    res = cn.fit_flat(V, gp, source)
                    fitted_records.append(dict(group=g, kind="plane", res=res, polys=gp))
                else:
                    res = cn.fit_curved(V, gp, source, tolerance, spacing, samples_of.get(g))
                    fitted_records.append(dict(group=g, kind="nurbs", res=res, polys=gp))
                all_d_max = max(all_d_max, float(res["max"]))
                sq_sum += float(res["rms"]) ** 2
                n_pts += 1
            except Exception as e:
                notes.append(f"{g}: kept as planar quad fallback ({e})")
                fitted_records.append(dict(group=g, kind="mesh", res=None, polys=gp))
    else:
        notes = list((nurbs_report or {}).get("notes") or [])
        all_d_max = float((nurbs_report or {}).get("max", 0.0))
        sq_sum = float((nurbs_report or {}).get("rms", 0.0)) ** 2
        n_pts = 1

    w = _StepWriter(product_name="QuokkaForm_3D_BRep", filename=out_path.name)
    pds, ctx, origin_ax = w.setup_ap214_header_entities()

    face_ids: List[int] = []
    planes_n = 0
    nurbs_n = 0
    fallback_groups_n = 0
    fallback_faces_n = 0
    edge_gaps: List[float] = []
    within_flags: List[bool] = []

    for rec in fitted_records:
        g = rec["group"]
        kind = rec["kind"]
        res = rec.get("res")
        gp = rec.get("polys") or []
        if kind == "plane" and res is not None:
            fid = _emit_planar_face_3d(w, res["origin"], res["normal"], res["outer"], res.get("holes") or ())
            if fid is not None:
                face_ids.append(fid)
                planes_n += 1
                edge_gaps.append(float(res.get("edge_gap", 0.0)))
                within_flags.append(float(res.get("max", 0.0)) <= tolerance + 1e-9)
                continue
        elif kind == "nurbs" and res is not None:
            fid = _emit_nurbs_face_3d(w, res["ctrl"], degree=cn.DEGREE, name=g)
            if fid is not None:
                face_ids.append(fid)
                nurbs_n += 1
                edge_gaps.append(float(res.get("edge_gap", 0.0)))
                within_flags.append(float(res.get("max", 0.0)) <= tolerance + 1e-9)
                continue

        fb_faces = _collect_quad_fallback_faces(w, V, gp)
        if fb_faces:
            face_ids.extend(fb_faces)
            fallback_groups_n += 1
            fallback_faces_n += len(fb_faces)

    if not face_ids:
        raise ValueError("No B-Rep faces could be written to STEP.")

    frefs = ",".join(f"#{f}" for f in face_ids)
    open_shell = w.add(f"OPEN_SHELL('QuokkaForm_Surfaces',({frefs}))")
    sbsm = w.add(f"SHELL_BASED_SURFACE_MODEL('QuokkaForm_BRep',(#{open_shell}))")
    rep = w.add(
        f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('QuokkaForm_3D_BRep',(#{origin_ax},#{sbsm}),#{ctx})"
    )
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")

    out_path.write_text(w.render(), encoding="utf-8")
    val = validate_step_file(out_path)

    if nurbs_report is not None:
        status = nurbs_report.get("status", "partial")
        note = nurbs_report.get("note", "")
        rms_val = float(nurbs_report.get("rms", 0.0))
        max_val = float(nurbs_report.get("max", 0.0))
        edge_gap = float(nurbs_report.get("edge_gap", 0.0))
        within_val = bool(nurbs_report.get("within", False))
        fitted_area = float(nurbs_report.get("fitted_area", 0.0))
    else:
        rms_val = float(math.sqrt(sq_sum / max(n_pts, 1)))
        max_val = float(all_d_max)
        edge_gap = max(edge_gaps, default=0.0)
        within_val = all(within_flags) if within_flags else False
        if planes_n + nurbs_n == 0:
            status = "na"
            note = "no planar or NURBS surface could be fitted (fallback faces only)"
        elif fallback_groups_n == 0 and within_val:
            status = "fitted"
            note = f"{planes_n} planar + {nurbs_n} NURBS fitted within {tolerance:g} mm (max {max_val:.3f} mm)"
        else:
            status = "partial"
            note = (
                f"{planes_n} planar + {nurbs_n} NURBS fitted, {fallback_groups_n} fallback group(s); "
                f"max {max_val:.3f} mm vs {tolerance:g} mm tolerance"
            )
        fitted_area = (planes_n + nurbs_n) / max(planes_n + nurbs_n + fallback_groups_n, 1)

    return {
        "status": status,
        "note": note,
        "path": str(out_path),
        "planes": planes_n,
        "nurbs": nurbs_n,
        "fallback_groups": fallback_groups_n,
        "fallback_faces": fallback_faces_n,
        "total_faces": len(face_ids),
        "fitted_area": fitted_area,
        "max": max_val,
        "rms": rms_val,
        "edge_gap": edge_gap,
        "tolerance": float(tolerance),
        "within": within_val,
        "notes": notes,
        "joined": False,
        "bbox_mm": val["bbox_mm"],
        "validation": val,
    }


def step_report_line(rep: Dict[str, Any]) -> str:
    """One-line Export Info summary for 3D B-Rep .step matching cad_nurbs.report_line."""
    status = rep.get("status", "na")
    s = (
        f"B-Rep .step: [{status}] {rep.get('planes', 0)} planar faces + "
        f"{rep.get('nurbs', 0)} NURBS surfaces (degree 3)"
    )
    if rep.get("fallback_groups", 0):
        s += f" + {rep['fallback_groups']} fallback group(s) ({rep.get('fallback_faces', 0)} planar faces)"
    if rep.get("planes", 0) + rep.get("nurbs", 0) == 0:
        s += "; no planar/NURBS surface fitted; deviation n/a"
        return s
    within = "within" if rep.get("within") else "NOT all within"
    s += (
        f"; max {rep.get('max', 0.0):.3f} mm, RMS {rep.get('rms', 0.0):.3f} mm "
        f"({within} {rep.get('tolerance', 0.2):g} mm)"
    )
    s += f"; separate surface patches (edge gap up to {rep.get('edge_gap', 0.0):.3f} mm): stitch in your CAD tool"
    return s


# ---------------------------------------------------------------------------
# 3. Built-in STEP Structural & Manifold Validator
# ---------------------------------------------------------------------------

_ENTITY_RE = re.compile(r"^#(\d+)\s*=\s*(.+);\s*$")
_REF_RE = re.compile(r"#(\d+)")
_CP_RE = re.compile(
    r"CARTESIAN_POINT\s*\(\s*'[^']*'\s*,\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^)]+)\s*\)\s*\)"
)
_VP_RE = re.compile(r"VERTEX_POINT\s*\(\s*'[^']*'\s*,\s*#(\d+)\s*\)")
_EC_RE = re.compile(r"EDGE_CURVE\s*\(\s*'[^']*'\s*,\s*#(\d+)\s*,\s*#(\d+)\s*,\s*#(\d+)\s*,\s*\.(T|F)\.\s*\)")
_OE_RE = re.compile(r"ORIENTED_EDGE\s*\(\s*'[^']*'\s*,\s*\*\s*,\s*\*\s*,\s*#(\d+)\s*,\s*\.(T|F)\.\s*\)")
_EL_RE = re.compile(r"EDGE_LOOP\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)\s*\)")
_FB_RE = re.compile(r"FACE_(?:OUTER_)?BOUND\s*\(\s*'[^']*'\s*,\s*#(\d+)\s*,\s*\.(T|F)\.\s*\)")
_AF_RE = re.compile(r"ADVANCED_FACE\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)\s*,\s*#(\d+)\s*,\s*\.(T|F)\.\s*\)")
_CS_RE = re.compile(r"CLOSED_SHELL\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)\s*\)")
_OS_RE = re.compile(r"OPEN_SHELL\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)\s*\)")
_MSB_RE = re.compile(r"MANIFOLD_SOLID_BREP\s*\(\s*'([^']*)'\s*,\s*#(\d+)\s*\)")


def validate_step_file(path: str | Path) -> Dict[str, Any]:
    """Parse and validate a STEP AP214 file for structure, references, manifoldness, and bbox."""
    text = Path(path).read_text(encoding="utf-8")
    errors: List[str] = []

    if not text.lstrip().startswith("ISO-10303-21;"):
        errors.append("Missing ISO-10303-21; header")
    if "HEADER;" not in text or "DATA;" not in text or "END-ISO-10303-21;" not in text:
        errors.append("Missing required HEADER;/DATA;/END-ISO-10303-21; sections")
    if re.search(r"\b(NaN|nan|Inf|inf|-Inf)\b", text):
        errors.append("Non-finite NaN/Inf value found in STEP text")

    in_data = False
    entities: Dict[int, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line == "DATA;":
            in_data = True
            continue
        if line == "ENDSEC;":
            in_data = False
            continue
        if not in_data or not line:
            continue
        m = _ENTITY_RE.match(line)
        if not m:
            errors.append(f"Unparseable DATA line: {line[:80]}")
            continue
        eid = int(m.group(1))
        if eid in entities:
            errors.append(f"Duplicate entity id #{eid}")
        entities[eid] = m.group(2)

    dangling: List[int] = []
    for eid, body in entities.items():
        for ref_s in _REF_RE.findall(body):
            rid = int(ref_s)
            if rid not in entities:
                dangling.append(rid)
    if dangling:
        errors.append(f"Dangling entity reference(s): {sorted(set(dangling))[:10]}")

    cps: Dict[int, Tuple[float, float, float]] = {}
    vps: Dict[int, int] = {}
    ecs: Dict[int, Tuple[int, int, int]] = {}
    oes: Dict[int, Tuple[int, bool]] = {}
    els: Dict[int, List[int]] = {}
    fbs: Dict[int, int] = {}
    afs: Dict[int, Tuple[List[int], int]] = {}
    closed_shells: Dict[int, List[int]] = {}
    open_shells: Dict[int, List[int]] = {}
    solids: List[Tuple[str, int]] = []
    bspline_surfaces = 0
    planes = 0

    for eid, body in entities.items():
        if body.startswith("CARTESIAN_POINT("):
            m = _CP_RE.match(body)
            if m:
                cps[eid] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        elif body.startswith("VERTEX_POINT("):
            m = _VP_RE.match(body)
            if m:
                vps[eid] = int(m.group(1))
        elif body.startswith("EDGE_CURVE("):
            m = _EC_RE.match(body)
            if m:
                ecs[eid] = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        elif body.startswith("ORIENTED_EDGE("):
            m = _OE_RE.match(body)
            if m:
                oes[eid] = (int(m.group(1)), m.group(2) == "T")
        elif body.startswith("EDGE_LOOP("):
            m = _EL_RE.match(body)
            if m:
                els[eid] = [int(x) for x in _REF_RE.findall(m.group(1))]
        elif body.startswith("FACE_OUTER_BOUND(") or body.startswith("FACE_BOUND("):
            m = _FB_RE.match(body)
            if m:
                fbs[eid] = int(m.group(1))
        elif body.startswith("ADVANCED_FACE("):
            m = _AF_RE.match(body)
            if m:
                afs[eid] = ([int(x) for x in _REF_RE.findall(m.group(1))], int(m.group(2)))
        elif body.startswith("CLOSED_SHELL("):
            m = _CS_RE.match(body)
            if m:
                closed_shells[eid] = [int(x) for x in _REF_RE.findall(m.group(1))]
        elif body.startswith("OPEN_SHELL("):
            m = _OS_RE.match(body)
            if m:
                open_shells[eid] = [int(x) for x in _REF_RE.findall(m.group(1))]
        elif body.startswith("MANIFOLD_SOLID_BREP("):
            m = _MSB_RE.match(body)
            if m:
                solids.append((m.group(1), int(m.group(2))))
        elif body.startswith("B_SPLINE_SURFACE_WITH_KNOTS("):
            bspline_surfaces += 1
        elif body.startswith("PLANE("):
            planes += 1

    manifold_ok = True
    degenerate_edges = 0
    nonmanifold_edges = 0
    for cs_id, face_list in closed_shells.items():
        if len(face_list) < 4:
            manifold_ok = False
            errors.append(f"CLOSED_SHELL #{cs_id} has < 4 faces ({len(face_list)})")
        edge_uses: Dict[int, List[bool]] = defaultdict(list)
        for fid in face_list:
            if fid not in afs:
                manifold_ok = False
                errors.append(f"CLOSED_SHELL #{cs_id} references missing ADVANCED_FACE #{fid}")
                continue
            b_ids, _surf = afs[fid]
            for bid in b_ids:
                lid = fbs.get(bid)
                if lid is None or lid not in els:
                    manifold_ok = False
                    errors.append(f"Face #{fid} references missing EDGE_LOOP via bound #{bid}")
                    continue
                for oe_id in els[lid]:
                    if oe_id not in oes:
                        manifold_ok = False
                        continue
                    ec_id, orient_flag = oes[oe_id]
                    edge_uses[ec_id].append(orient_flag)
        for ec_id, flags in edge_uses.items():
            if len(flags) != 2 or flags[0] == flags[1]:
                manifold_ok = False
                nonmanifold_edges += 1
            if ec_id in ecs:
                vs, ve, _curve = ecs[ec_id]
                p0 = cps.get(vps.get(vs, -1))
                p1 = cps.get(vps.get(ve, -1))
                if p0 is None or p1 is None:
                    degenerate_edges += 1
                else:
                    dist = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
                    if dist < 1e-5:
                        degenerate_edges += 1

    if nonmanifold_edges > 0:
        errors.append(f"CLOSED_SHELL manifold failure: {nonmanifold_edges} edge(s) not shared by 2 opposite faces")
    if degenerate_edges > 0:
        errors.append(f"Degenerate edge(s) (< 1e-5 mm): {degenerate_edges}")

    used_pts: List[Tuple[float, float, float]] = []
    for cp_id in vps.values():
        if cp_id in cps:
            used_pts.append(cps[cp_id])
    if not used_pts:
        used_pts = list(cps.values())
    if used_pts:
        arr = np.asarray(used_pts, dtype=np.float64)
        bmin = arr.min(axis=0)
        bmax = arr.max(axis=0)
        ext = bmax - bmin
        bbox_min = [round(float(x), 4) for x in bmin]
        bbox_max = [round(float(x), 4) for x in bmax]
        bbox_mm = [round(float(x), 4) for x in ext]
    else:
        bbox_min = [0.0, 0.0, 0.0]
        bbox_max = [0.0, 0.0, 0.0]
        bbox_mm = [0.0, 0.0, 0.0]

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "entity_count": len(entities),
        "solid_count": len(solids),
        "solid_names": [s[0] for s in solids],
        "closed_shell_count": len(closed_shells),
        "open_shell_count": len(open_shells),
        "face_count": len(afs),
        "plane_count": planes,
        "bspline_surface_count": bspline_surfaces,
        "manifold_closed_shells": manifold_ok and len(closed_shells) > 0,
        "nonmanifold_edges": nonmanifold_edges,
        "degenerate_edges": degenerate_edges,
        "bbox_min_mm": bbox_min,
        "bbox_max_mm": bbox_max,
        "bbox_mm": bbox_mm,
    }
