"""
Phase 3 — 2D Extrude & Inlay Studio (100% local CPU, zero external API dependencies).

Converts clean alpha / threshold / BiRefNet-lite cutout masks into:
- Deterministic 2D vector contours with explicit winding & hole separation
  (outer rings strictly CCW, interior holes strictly CW, nested islands as
  separate outer polygons) exported as SVG (mm, fill-rule="evenodd") and
  ASCII DXF R2000 (mm, closed LWPOLYLINE on OUTER / HOLE layers).
- Watertight, manifold 3D solid extrusions (STL + optional OBJ + preview GLB)
  in three modes:
    1. silhouette  — single solid with optional draft angle, top bevel, and
                     hanging loop / keychain eyelet.
    2. inlay       — 2-part female base recess + male insert using true
                     geometric polygon offsetting (never uniform XY scaling).
    3. multilayer  — 2–4 stepped height tiers for colour-swap printing.

Explicit Parameter Direction Reference
--------------------------------------
- clearance_mm (>= 0, default 0.20 mm):
    Total per-wall radial clearance gap between female pocket and male insert.
    Positive clearance_mm expands the female pocket outward by +clearance_mm / 2
    and shrinks the male insert inward by -clearance_mm / 2 (outer insert walls
    move inward, interior insert holes move outward; outer pocket walls move
    outward, interior pocket posts move inward).
- draft_angle_deg (0–15 deg, default 0 deg):
    Positive draft_angle_deg tapers the top face inward relative to the bottom
    face by dz * tan(draft_angle_deg) for easier mold / print release.
- bevel_mm (0–2.0 mm, default 0 mm):
    Positive bevel_mm chamfers the top rim inward by bevel_mm in XY over the
    top bevel_mm of Z height.
- min_wall_mm (> 0, default 0.80 mm):
    Minimum wall / bridge thickness warning threshold in millimetres. Features
    thinner than min_wall_mm trigger an explicit thin-wall warning.
- simplify_mm (>= 0, default 0.15 mm):
    Douglas-Peucker contour simplification tolerance in mm. Lower = finer
    detail and more vertices (0.0 = no simplification).
- backing_thickness_mm (>= 0, default 0.0 mm):
    Solid silhouette backing plate thickness (mm) underneath the geometry in
    silhouette and multilayer modes. 0.0 = off; > 0.0 extrudes a single
    unified solid plate from z = 0 to z = backing_thickness_mm that ties
    floating decal islands and fine text into 1 connected printable solid.
    (Inlay mode already includes a unified recessed base plate.)
- backing_margin_mm (>= 0, default 2.0 mm):
    Outward silhouette border & island-bridging padding (mm) when
    backing_thickness_mm > 0. Higher = wider border around the silhouette.
- mask_smooth_px (0–12 px, default 0.0 px):
    Gaussian mask edge-smoothing radius in pixels before contour extraction.
    Higher = softer, rounder edges and fewer pixel stair-steps (0.0 = off).
- num_layers (2–6, default 3):
    Number of luminance height tiers in multilayer mode, INCLUDING the base
    silhouette tier. Higher = more separate filament-swap height steps
    (raised tiers = num_layers - 1).
- height_direction ("dark_raised" | "light_raised", default "dark_raised"):
    "dark_raised": darker tones stand HIGHER (best for dark text, outlines and
    line art on a light background). "light_raised": lighter tones stand HIGHER
    (best for bright details on a dark background).
- min_speckle_mm2 (0–25 mm^2, default 0.0 mm^2):
    Minimum area threshold (mm^2) for speckle cleanup. Higher = more small
    isolated outer fragments and micro-holes below this area are intentionally
    filtered out (0.0 = off). Exact filtered counts are logged in manifest.json,
    History, and Export info so silent_drops == 0 stays strictly honest.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mapbox_earcut as earcut
import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union
from skimage.morphology import skeletonize
import trimesh

from app.backend import history


# ---------------------------------------------------------------------------
# Constants & Explicit Parameter Direction Metadata
# ---------------------------------------------------------------------------

BBOX_PARITY_MIN_RATIO = 0.85
DEFAULT_CLEARANCE_MM = 0.20
DEFAULT_MIN_WALL_MM = 0.80
DEFAULT_SIMPLIFY_MM = 0.15
MIN_POLY_AREA_MM2 = 0.05

# Multilayer tier controls.
MIN_MULTILAYER_TIERS = 2
MAX_MULTILAYER_TIERS = 6
HEIGHT_DIRECTIONS = ("dark_raised", "light_raised")
DEFAULT_HEIGHT_DIRECTION = "dark_raised"
# Inward safety inset (mm) applied to the tier below before clipping the next raised
# tier, guaranteeing strictly nested tiers (watertight stepped solid). Kept tiny so
# thin text / line strokes are not shrunk away (previously 0.20 mm).
TIER_CLIP_INSET_MM = 0.05

# Preview colours (GLB 3D preview + 2D tier preview). The exported STL is unaffected.
BACKING_PREVIEW_RGBA = (230, 220, 200, 255)  # neutral warm beige
TIER_PREVIEW_PALETTE: Tuple[Tuple[int, int, int, int], ...] = (
    (0x3A, 0x7D, 0x5C, 255),
    (0xE0, 0x6D, 0x3B, 255),
    (0x2B, 0x5B, 0x84, 255),
    (0xD4, 0xA0, 0x17, 255),
    (0x8B, 0x3A, 0x62, 255),
    (0x1F, 0x29, 0x37, 255),
)


def normalize_height_direction(value: Optional[str]) -> str:
    """Return a valid multilayer height_direction ('dark_raised' or 'light_raised')."""
    v = (value or DEFAULT_HEIGHT_DIRECTION).strip().lower().replace("-", "_").replace(" ", "_")
    if v in HEIGHT_DIRECTIONS:
        return v
    if v in ("dark", "darker_raised", "dark_high"):
        return "dark_raised"
    if v in ("light", "lighter_raised", "light_high", "bright_raised"):
        return "light_raised"
    raise ValueError(
        f"Unknown height_direction {value!r}. Use 'dark_raised' (darker tones stand higher) "
        "or 'light_raised' (lighter tones stand higher)."
    )

PARAMETER_DIRECTIONS: Dict[str, str] = {
    "clearance_mm": (
        "Positive clearance_mm is total per-wall radial gap (mm): female pocket "
        "expands outward by +clearance_mm/2 and male insert shrinks inward by "
        "-clearance_mm/2 via true geometric polygon offsetting (no uniform scaling)."
    ),
    "draft_angle_deg": (
        "Positive draft_angle_deg (0-15 deg) tapers the top face inward relative "
        "to the bottom face by dz * tan(angle) for print/mold release."
    ),
    "bevel_mm": (
        "Positive bevel_mm (0-2 mm) chamfers the top rim inward by bevel_mm in XY "
        "over the top bevel_mm of Z height."
    ),
    "min_wall_mm": (
        "Warning threshold (mm): walls or bridges thinner than min_wall_mm are "
        "explicitly flagged in wall_report and warnings."
    ),
    "simplify_mm": (
        "Douglas-Peucker tolerance (mm): lower = more detail and more vertices "
        "(0.0 disables simplification)."
    ),
    "backing_thickness_mm": (
        "Solid silhouette backing plate thickness (mm, >= 0): 0.0 = off; > 0.0 adds "
        "a unified solid plate underneath (z = 0..backing_thickness_mm) tying floating "
        "islands and text into 1 connected printable solid (silhouette & multilayer modes)."
    ),
    "backing_margin_mm": (
        "Outward border & island-bridge padding (mm, >= 0, default 2.0) around the "
        "silhouette when backing_thickness_mm > 0. Higher = wider unified margin."
    ),
    "mask_smooth_px": (
        "Gaussian mask edge-smoothing sigma in pixels (0-12 px, default 0 = off): "
        "higher = softer, rounder edges and less pixel stair-stepping."
    ),
    "min_speckle_mm2": (
        "Minimum contour/hole area threshold in mm^2 (0-25 mm^2, default 0 = off): "
        "higher = more small isolated fragments and micro-holes below this area are "
        "intentionally filtered out and explicitly counted (silent_drops == 0)."
    ),
    "num_layers": (
        "Luminance height tiers in multilayer mode (2-6, default 3), including the base "
        "silhouette tier: higher = more separate filament-swap height steps."
    ),
    "height_direction": (
        "'dark_raised' (default): darker tones stand HIGHER - best for dark text/outlines on "
        "light backgrounds. 'light_raised': lighter tones stand HIGHER - best for bright "
        "details on dark backgrounds."
    ),
    "tier_clip_inset_mm": (
        f"Each raised tier is clipped to the tier below inset by only {TIER_CLIP_INSET_MM:.2f} mm "
        "(safety gap for watertight nesting; was 0.20 mm) so thin strokes are not shrunk away."
    ),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class VectorContourSet:
    polygons: List[Polygon]
    width_mm: float
    height_mm: float
    scale_mm_per_px: float
    outer_count: int
    hole_count: int
    island_count: int
    component_count: int
    dropped_tiny_contours: int = 0
    filtered_speckles_outer: int = 0
    filtered_speckles_holes: int = 0
    filtered_speckles_total: int = 0

    def union_geometry(self):
        if not self.polygons:
            return Polygon()
        if len(self.polygons) == 1:
            return self.polygons[0]
        return MultiPolygon(self.polygons)


@dataclass
class MeshValidation:
    name: str
    is_watertight: bool
    boundary_edges: int
    non_manifold_edges: int
    degenerate_faces: int
    volume_mm3: float
    face_count: int
    vertex_count: int
    extents_mm: List[float]
    passed: bool
    errors: List[str] = field(default_factory=list)


@dataclass
class BBoxParityReport:
    name: str
    expected_mm: List[float]
    actual_mm: List[float]
    axis_ratios: List[float]
    min_ratio: float
    threshold: float
    passed: bool


@dataclass
class ClearanceReport:
    clearance_mm: float
    nominal_area_mm2: float
    female_pocket_area_mm2: float
    male_insert_area_mm2: float
    male_strictly_smaller: bool
    female_strictly_larger: bool
    male_inside_female: bool
    measured_gap_min_mm: float
    measured_gap_median_mm: float
    measured_gap_max_mm: float
    outer_wall_gap_median_mm: float
    inner_hole_gap_median_mm: Optional[float]
    passed: bool
    notes: List[str] = field(default_factory=list)


@dataclass
class WallThicknessReport:
    threshold_mm: float
    measured_min_mm: float
    thin_wall_warning: bool
    eroded_components_lost: int
    message: str


@dataclass
class Extrude2DResult:
    mode: str
    output_dir: str
    files: Dict[str, str]
    contour_preview_path: str
    preview_glb_path: str
    manifest_path: str
    manifest: Dict
    info_text: str
    warnings: List[str]
    silent_drops: int
    history_folder: Optional[str] = None


# ---------------------------------------------------------------------------
# 1. Geometry Helpers & Winding Enforcement
# ---------------------------------------------------------------------------

def signed_area(coords: Sequence[Tuple[float, float]]) -> float:
    """Shoelace signed area of a 2D ring (> 0 for CCW, < 0 for CW)."""
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _extract_polygons(geom, min_area: float = MIN_POLY_AREA_MM2) -> List[Polygon]:
    """Flatten any Shapely geometry into valid, oriented Polygons (outer CCW, holes CW)."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    raw: List[Polygon] = []
    if isinstance(geom, Polygon):
        raw = [geom]
    elif isinstance(geom, MultiPolygon):
        raw = list(geom.geoms)
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            raw.extend(_extract_polygons(g, min_area=min_area))
        return raw

    out: List[Polygon] = []
    for p in raw:
        if p.is_empty or p.area < min_area:
            continue
        p = orient(p, sign=1.0)
        holes = []
        for interior in p.interiors:
            hole_poly = Polygon(interior)
            if hole_poly.area >= min_area * 0.25:
                coords = list(interior.coords)
                if signed_area(coords) > 0:
                    coords = list(reversed(coords))
                holes.append(coords)
        ext = list(p.exterior.coords)
        if signed_area(ext) < 0:
            ext = list(reversed(ext))
        clean = Polygon(ext, holes)
        if not clean.is_valid:
            clean = shapely.make_valid(clean)
            for sub in _extract_polygons(clean, min_area=min_area):
                out.append(sub)
        elif clean.area >= min_area:
            out.append(orient(clean, sign=1.0))
    out.sort(key=lambda g: (-round(g.area, 6), round(g.centroid.x, 4), round(g.centroid.y, 4)))
    return out


def _ring_points_open(ring) -> np.ndarray:
    """Return Nx2 float64 ring points without repeated closing or collinear vertices."""
    pts = np.asarray(ring.coords, dtype=np.float64)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return pts
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-7:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(pts[keep[-1]] - pts[keep[0]]) <= 1e-7:
        keep.pop()
    pts = pts[keep]
    # Remove strictly collinear middle vertices so earcut never emits zero-area bridge slivers
    changed = True
    while changed and len(pts) > 3:
        changed = False
        n = len(pts)
        out_idx = []
        for i in range(n):
            a = pts[(i - 1) % n]
            b = pts[i]
            c = pts[(i + 1) % n]
            v1 = b - a
            v2 = c - b
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 < 1e-7 or l2 < 1e-7:
                changed = True
                continue
            cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0])) / (l1 * l2)
            dot = float(v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
            if cross < 1e-6 and dot > 0.0:
                changed = True
                continue
            out_idx.append(i)
        if len(out_idx) < 3:
            break
        pts = pts[out_idx]
    return pts


def _has_pinched_contacts(polys: Sequence[Polygon], tol: float = 1e-4) -> bool:
    """Detect kissing/pinched vertices or touching rings that create non-manifold edges on extrusion."""
    if not polys:
        return False
    pts_list: List[np.ndarray] = []
    ring_ids: List[np.ndarray] = []
    ring_spans: List[Tuple[int, int]] = []
    rid = 0
    cursor = 0
    for p in polys:
        ext_pts = _ring_points_open(p.exterior)
        if len(ext_pts) >= 3:
            pts_list.append(ext_pts)
            ring_ids.append(np.full(len(ext_pts), rid, dtype=np.int64))
            ring_spans.append((cursor, cursor + len(ext_pts) - 1))
            cursor += len(ext_pts)
            rid += 1
        holes = list(p.interiors)
        for hi, h in enumerate(holes):
            if h.distance(p.exterior) < tol:
                return True
            for hj in range(hi + 1, len(holes)):
                if h.distance(holes[hj]) < tol:
                    return True
            h_pts = _ring_points_open(h)
            if len(h_pts) >= 3:
                pts_list.append(h_pts)
                ring_ids.append(np.full(len(h_pts), rid, dtype=np.int64))
                ring_spans.append((cursor, cursor + len(h_pts) - 1))
                cursor += len(h_pts)
                rid += 1
    if not pts_list:
        return False
    all_pts = np.vstack(pts_list)
    all_rids = np.concatenate(ring_ids)
    tree = cKDTree(all_pts)
    for i, j in tree.query_pairs(r=tol):
        ri, rj = int(all_rids[i]), int(all_rids[j])
        if ri != rj:
            return True
        lo, hi = ring_spans[ri]
        if abs(i - j) > 1 and not ((i == lo and j == hi) or (j == lo and i == hi)):
            return True
    if len(polys) > 1:
        stree = shapely.STRtree(list(polys))
        pairs = stree.query(list(polys), predicate="dwithin", distance=tol)
        for a, b in zip(pairs[0].tolist(), pairs[1].tolist()):
            if a < b:
                return True
    return False


def _depinch_polygons(
    polys: List[Polygon],
    min_area: float = MIN_POLY_AREA_MM2,
    tol: float = 1e-4,
) -> List[Polygon]:
    """Separate kissing vertices / pixel-grid diagonal pinches with a minimal inward mitre inset.

    Clean polygons with zero pinched contacts are returned untouched.
    When contacts exist, applies the smallest inset in (1e-3, 2.5e-3, 5e-3) mm
    so extruded vertical walls are strictly manifold (no 4-face vertical edges).
    """
    if not polys or not _has_pinched_contacts(polys, tol=tol):
        return polys
    geom = unary_union(polys)
    best: List[Polygon] = polys
    for eps in (1e-3, 2.5e-3, 5e-3):
        eroded = geom.buffer(-eps, join_style="mitre", mitre_limit=2.0)
        cand = _extract_polygons(eroded, min_area=min_area)
        if cand:
            best = cand
            if not _has_pinched_contacts(cand, tol=tol):
                return cand
    return best


# ---------------------------------------------------------------------------
# 2. Mask Extraction & Deterministic Contour Vectorization
# ---------------------------------------------------------------------------

def extract_mask(
    image: Image.Image,
    mask_source: str = "auto_bg",
    threshold: int = 128,
    mask_smooth_px: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Extract a clean binary foreground mask (uint8 0/255) and RGB array.

    mask_source:
      - alpha: use image alpha channel (>= threshold)
      - dark_on_light: dark foreground on light background (luma < threshold)
      - light_on_dark: light foreground on dark background (luma > threshold)
      - auto_bg: BiRefNet-lite via app.backend.background.remove_background
    """
    if image is None:
        raise ValueError("Please upload an image first.")
    source = (mask_source or "alpha").strip().lower()
    thr = int(np.clip(threshold, 1, 254))
    t0 = time.perf_counter()

    if source == "auto_bg":
        from app.backend import background as bg

        rgb, alpha = bg.remove_background(image, model=bg.DEFAULT_BG_MODEL)
        alpha_clean, clean_stats = bg.clean_alpha(rgb, alpha, threshold=thr / 255.0, remove_enclosed=True)
        mask = np.where(alpha_clean >= thr, 255, 0).astype(np.uint8)
        stats = {"mask_source": "auto_bg", "bg_model": bg.DEFAULT_BG_MODEL, "threshold": thr, **clean_stats}
    elif source == "alpha":
        rgba = np.array(image.convert("RGBA"))
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3]
        if int(alpha.min()) >= 250 and int(alpha.max()) >= 250:
            raise ValueError(
                "This image has no transparent background (alpha is fully opaque). "
                "Switch Mask source to Dark on light, Light on dark, or Auto background removal."
            )
        mask = np.where(alpha >= thr, 255, 0).astype(np.uint8)
        stats = {"mask_source": "alpha", "threshold": thr}
    elif source in ("dark_on_light", "light_on_dark"):
        rgba = np.array(image.convert("RGBA"))
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3]
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        fg = (luma < thr) if source == "dark_on_light" else (luma > thr)
        if int(alpha.min()) < 250:
            fg = fg & (alpha >= 128)
        mask = np.where(fg, 255, 0).astype(np.uint8)
        stats = {"mask_source": source, "threshold": thr}
    else:
        raise ValueError(f"Unknown mask_source {mask_source!r}. Expected alpha, dark_on_light, light_on_dark, or auto_bg.")

    fg_px_raw = int(np.count_nonzero(mask))
    if fg_px_raw < 9:
        raise ValueError("No foreground shape found in the mask. Adjust the Mask source or threshold.")

    smooth_px = float(np.clip(mask_smooth_px, 0.0, 12.0))
    if smooth_px > 0.0:
        blurred = cv2.GaussianBlur(
            mask.astype(np.float32),
            (0, 0),
            sigmaX=smooth_px,
            sigmaY=smooth_px,
            borderType=cv2.BORDER_REPLICATE,
        )
        mask = np.where(blurred >= 128.0, 255, 0).astype(np.uint8)
        fg_px = int(np.count_nonzero(mask))
        if fg_px < 9:
            raise ValueError(
                f"Mask edge smoothing (mask_smooth_px={smooth_px:.1f}) removed all foreground pixels. "
                "Lower mask_smooth_px or adjust the mask threshold."
            )
    else:
        fg_px = fg_px_raw

    stats["mask_smooth_px"] = round(smooth_px, 3)
    stats["fg_px_before_smooth"] = fg_px_raw
    stats["fg_px_after_smooth"] = fg_px
    stats["foreground_px"] = fg_px
    stats["image_size"] = [int(mask.shape[1]), int(mask.shape[0])]
    stats["duration_s"] = round(time.perf_counter() - t0, 4)
    return mask, rgb, stats


def mask_to_polygons(
    mask: np.ndarray,
    target_size_mm: float = 80.0,
    simplify_mm: float = DEFAULT_SIMPLIFY_MM,
    min_area_mm2: float = MIN_POLY_AREA_MM2,
    min_speckle_mm2: float = 0.0,
) -> VectorContourSet:
    """Convert a binary mask (0/255) into deterministic mm-scaled Shapely polygons.

    Explicit hierarchy & winding guarantee:
      - Even nesting depths (0, 2, 4...) -> outer rings (strictly CCW, signed_area > 0).
      - Odd nesting depths (1, 3, 5...)  -> direct holes of their parent outer ring
        (strictly CW, signed_area < 0).
      - Islands inside holes (depth >= 2) become separate outer Polygons so they
        never invert during extrusion.
      - Image Y is flipped so CAD +Y is upward, and longest XY side == target_size_mm.
    """
    if target_size_mm <= 0:
        raise ValueError("target_size_mm must be > 0.")
    mask_u8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    ys, xs = np.nonzero(mask_u8)
    if len(xs) < 3:
        raise ValueError("Mask has too few foreground pixels to vectorize.")

    pad = 2
    padded = np.pad(mask_u8, pad, mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        raise ValueError("No contours found in mask.")
    hier = hierarchy[0]

    all_pts = np.vstack([c.reshape(-1, 2) - pad for c in contours if len(c) >= 3]).astype(np.float64)
    min_x, min_y = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    max_x, max_y = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    scale = float(target_size_mm) / max(span_x, span_y)

    def _to_mm(cnt: np.ndarray) -> List[Tuple[float, float]]:
        pts = cnt.reshape(-1, 2).astype(np.float64) - pad
        x_mm = (pts[:, 0] - min_x) * scale
        y_mm = (max_y - pts[:, 1]) * scale
        return list(zip(x_mm.tolist(), y_mm.tolist()))

    depths = [0] * len(contours)
    for i in range(len(contours)):
        d = 0
        p = int(hier[i][3])
        while p != -1:
            d += 1
            p = int(hier[p][3])
        depths[i] = d

    speckle_thr = float(np.clip(min_speckle_mm2, 0.0, 25.0))
    eff_min_outer = max(min_area_mm2, speckle_thr)
    base_min_hole = min_area_mm2 * 0.25
    eff_min_hole = max(base_min_hole, speckle_thr) if speckle_thr > 0.0 else base_min_hole

    polygons: List[Polygon] = []
    island_count = 0
    dropped_tiny = 0
    filtered_speckles_outer = 0
    filtered_speckles_holes = 0

    for i, cnt in enumerate(contours):
        if depths[i] % 2 != 0:
            continue
        if len(cnt) < 3:
            dropped_tiny += 1
            continue
        ext_pts = _to_mm(cnt)
        ext_area = abs(signed_area(ext_pts))
        if speckle_thr > 0.0 and min_area_mm2 <= ext_area < speckle_thr:
            filtered_speckles_outer += 1
            continue

        hole_rings: List[List[Tuple[float, float]]] = []
        child = int(hier[i][2])
        while child != -1:
            if len(contours[child]) >= 3:
                h_pts = _to_mm(contours[child])
                h_area = abs(signed_area(h_pts))
                if speckle_thr > 0.0 and base_min_hole <= h_area < eff_min_hole:
                    filtered_speckles_holes += 1
                elif h_area >= eff_min_hole:
                    hole_rings.append(h_pts)
            child = int(hier[child][0])

        poly = Polygon(ext_pts, hole_rings)
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
        if simplify_mm > 0:
            poly = poly.simplify(float(simplify_mm), preserve_topology=True)
        extracted_base = _extract_polygons(poly, min_area=min_area_mm2)
        if not extracted_base:
            dropped_tiny += 1
            continue
        if speckle_thr > 0.0:
            extracted = [p for p in extracted_base if p.area >= eff_min_outer]
            filtered_speckles_outer += len(extracted_base) - len(extracted)
        else:
            extracted = extracted_base
        if not extracted:
            continue
        if depths[i] >= 2:
            island_count += len(extracted)
        polygons.extend(extracted)

    if not polygons:
        if speckle_thr > 0.0:
            raise ValueError(
                f"All extracted contours were below min_speckle_mm2={speckle_thr:.2f} mm^2. "
                "Lower the speckle cleanup threshold."
            )
        raise ValueError("All extracted contours were below the minimum area threshold.")

    u = unary_union(polygons)
    minx, miny, maxx, maxy = u.bounds
    cur_span = max(maxx - minx, maxy - miny, 1e-6)
    renorm = float(target_size_mm) / cur_span

    norm_polys: List[Polygon] = []
    for p in polygons:
        ext = [((x - minx) * renorm, (y - miny) * renorm) for x, y in p.exterior.coords]
        holes = [
            [((x - minx) * renorm, (y - miny) * renorm) for x, y in ring.coords]
            for ring in p.interiors
        ]
        norm_polys.extend(_extract_polygons(Polygon(ext, holes), min_area=min_area_mm2))

    norm_polys = _depinch_polygons(norm_polys, min_area=min_area_mm2)
    u2 = unary_union(norm_polys)
    bx0, by0, bx1, by1 = u2.bounds
    hole_count = sum(len(p.interiors) for p in norm_polys)
    filtered_speckles_total = filtered_speckles_outer + filtered_speckles_holes

    return VectorContourSet(
        polygons=norm_polys,
        width_mm=round(bx1 - bx0, 4),
        height_mm=round(by1 - by0, 4),
        scale_mm_per_px=round(scale * renorm, 6),
        outer_count=len(norm_polys),
        hole_count=hole_count,
        island_count=island_count,
        component_count=len(norm_polys),
        dropped_tiny_contours=dropped_tiny,
        filtered_speckles_outer=filtered_speckles_outer,
        filtered_speckles_holes=filtered_speckles_holes,
        filtered_speckles_total=filtered_speckles_total,
    )


# ---------------------------------------------------------------------------
# 3. 2D Vector Exports (SVG & ASCII DXF R2000) + Contour Preview
# ---------------------------------------------------------------------------

def export_svg(contours: VectorContourSet, path: str | Path) -> str:
    """Export contours to SVG in exact millimetres with fill-rule=evenodd."""
    p = Path(path)
    w = max(contours.width_mm, 1e-3)
    h = max(contours.height_mm, 1e-3)

    def _ring_d(ring) -> str:
        pts = _ring_points_open(ring)
        if len(pts) < 3:
            return ""
        segs = [f"M {pts[0, 0]:.4f} {h - pts[0, 1]:.4f}"]
        for x, y in pts[1:]:
            segs.append(f"L {x:.4f} {h - y:.4f}")
        segs.append("Z")
        return " ".join(segs)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}mm" height="{h:.3f}mm" '
        f'viewBox="0 0 {w:.3f} {h:.3f}">',
        '  <g id="quokkaform_contours" fill="#1f6feb" fill-rule="evenodd" '
        'stroke="#0d3b66" stroke-width="0.15">',
    ]
    for idx, poly in enumerate(contours.polygons):
        parts = [_ring_d(poly.exterior)]
        for hole in poly.interiors:
            parts.append(_ring_d(hole))
        d_str = " ".join(s for s in parts if s)
        lines.append(f'    <path id="poly_{idx}" d="{d_str}" fill-rule="evenodd" />')
    lines.append("  </g>")
    lines.append("</svg>")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def export_dxf(contours: VectorContourSet, path: str | Path) -> str:
    """Export contours as pure-Python ASCII DXF R2000 (mm) with OUTER and HOLE layers."""
    p = Path(path)
    out: List[str] = [
        "0", "SECTION", "2", "HEADER",
        "9", "$ACADVER", "1", "AC1015",
        "9", "$INSUNITS", "70", "4",
        "9", "$MEASUREMENT", "70", "1",
        "0", "ENDSEC",
        "0", "SECTION", "2", "TABLES",
        "0", "TABLE", "2", "LAYER", "70", "2",
        "0", "LAYER", "2", "OUTER", "70", "0", "62", "5", "6", "CONTINUOUS",
        "0", "LAYER", "2", "HOLE", "70", "0", "62", "30", "6", "CONTINUOUS",
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]

    def _add_lwpolyline(ring, layer: str) -> None:
        pts = _ring_points_open(ring)
        if len(pts) < 3:
            return
        out.extend([
            "0", "LWPOLYLINE",
            "8", layer,
            "90", str(len(pts)),
            "70", "1",
        ])
        for x, y in pts:
            out.extend(["10", f"{x:.4f}", "20", f"{y:.4f}"])

    for poly in contours.polygons:
        _add_lwpolyline(poly.exterior, "OUTER")
        for hole in poly.interiors:
            _add_lwpolyline(hole, "HOLE")

    out.extend(["0", "ENDSEC", "0", "EOF"])
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return str(p)


def render_contour_preview(
    contours: VectorContourSet,
    path: str | Path,
    size: int = 640,
    female_pocket: Optional[List[Polygon]] = None,
    male_insert: Optional[List[Polygon]] = None,
    tier_overlays: Optional[List[Tuple[List[Polygon], Tuple[int, int, int, int]]]] = None,
) -> str:
    """Render a crisp 2D contour diagram (outer=blue, holes=orange, optional inlay overlays).

    tier_overlays (multilayer mode): list of (polygons, RGBA) for the base tier followed by
    each raised tier, drawn as semi-transparent colour-coded fills (holes respected) so the
    2D preview shows which artwork / text regions stand at each filament-swap height.
    """
    img = Image.new("RGB", (size, size), (250, 250, 252))
    draw = ImageDraw.Draw(img)

    all_polys = list(contours.polygons)
    if female_pocket:
        all_polys.extend(female_pocket)
    if male_insert:
        all_polys.extend(male_insert)
    if tier_overlays:
        for tp, _c in tier_overlays:
            all_polys.extend(tp)
    u = unary_union(all_polys)
    minx, miny, maxx, maxy = u.bounds
    span = max(maxx - minx, maxy - miny, 1e-3)
    margin = 44
    scale = (size - 2 * margin) / span
    ox = margin + (size - 2 * margin - (maxx - minx) * scale) / 2.0
    oy = margin + (size - 2 * margin - (maxy - miny) * scale) / 2.0

    def _px(ring) -> List[Tuple[float, float]]:
        pts = _ring_points_open(ring)
        res = [(ox + (x - minx) * scale, size - (oy + (y - miny) * scale)) for x, y in pts]
        if res:
            res.append(res[0])
        return res

    for g in range(margin, size - margin + 1, 64):
        draw.line([(g, margin), (g, size - margin)], fill=(235, 238, 242), width=1)
        draw.line([(margin, g), (size - margin, g)], fill=(235, 238, 242), width=1)

    if tier_overlays:
        base_rgba = img.convert("RGBA")
        for tp, rgba in tier_overlays:
            alpha = int(rgba[3]) if len(rgba) > 3 else 255
            # Per-tier mask (outer fill, holes cleared) so holes never erase lower tiers.
            tmask = Image.new("L", img.size, 0)
            mdraw = ImageDraw.Draw(tmask)
            for p in tp:
                ext = _px(p.exterior)[:-1]
                if len(ext) >= 3:
                    mdraw.polygon(ext, fill=alpha)
                for h in p.interiors:
                    hp = _px(h)[:-1]
                    if len(hp) >= 3:
                        mdraw.polygon(hp, fill=0)
            layer = Image.new("RGBA", img.size, tuple(rgba[:3]) + (0,))
            layer.putalpha(tmask)
            base_rgba = Image.alpha_composite(base_rgba, layer)
        img = base_rgba.convert("RGB")
        draw = ImageDraw.Draw(img)

    if female_pocket and male_insert:
        for p in female_pocket:
            draw.line(_px(p.exterior), fill=(220, 80, 50), width=2)
            for h in p.interiors:
                draw.line(_px(h), fill=(220, 80, 50), width=2)
        for p in male_insert:
            draw.line(_px(p.exterior), fill=(30, 110, 235), width=2)
            for h in p.interiors:
                draw.line(_px(h), fill=(235, 145, 20), width=2)
        legend = "Blue: Male insert (outer) | Orange: Holes | Red: Female pocket"
    else:
        for p in contours.polygons:
            draw.line(_px(p.exterior), fill=(30, 110, 235), width=3)
            for h in p.interiors:
                draw.line(_px(h), fill=(235, 130, 20), width=3)
        if tier_overlays:
            legend = (
                f"Multilayer tiers (low -> high): "
                + " ".join(f"T{i}" for i in range(len(tier_overlays)))
                + f" | {contours.width_mm:.1f} x {contours.height_mm:.1f} mm"
            )
        else:
            legend = (
                f"Blue: Outer CCW ({contours.outer_count}) | "
                f"Orange: Holes CW ({contours.hole_count}) | "
                f"{contours.width_mm:.1f} x {contours.height_mm:.1f} mm"
            )

    draw.text((14, 12), legend, fill=(35, 42, 54))
    if tier_overlays and not (female_pocket and male_insert):
        x0 = 14
        y0 = 28
        for i, (_tp, rgba) in enumerate(tier_overlays):
            draw.rectangle([x0, y0, x0 + 14, y0 + 10], fill=tuple(rgba[:3]), outline=(60, 60, 60))
            draw.text((x0 + 17, y0 - 1), f"T{i}", fill=(35, 42, 54))
            x0 += 44
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path))
    return str(path)


# ---------------------------------------------------------------------------
# 4. Watertight & Manifold 3D Solid Extrusion Engine
# ---------------------------------------------------------------------------

def _ring_boundary_edges(rings: Sequence[np.ndarray]) -> set[Tuple[int, int]]:
    """Return the exact set of undirected boundary edges for a sequence of open rings."""
    edges: set[Tuple[int, int]] = set()
    off = 0
    for r in rings:
        n = len(r)
        for i in range(n):
            a = off + i
            b = off + ((i + 1) % n)
            edges.add((a, b) if a < b else (b, a))
        off += n
    return edges


def _cap_matches_rings(verts: np.ndarray, faces: np.ndarray, ring_edges: set[Tuple[int, int]]) -> bool:
    """Verify cap triangulation preserves every ring boundary edge 1-to-1 with zero degenerate faces."""
    if len(faces) == 0:
        return False
    es = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u, c = np.unique(np.sort(es, axis=1), axis=0, return_counts=True)
    if np.any(c > 2):
        return False
    cap_bnd = set(map(tuple, u[c == 1].tolist()))
    if cap_bnd != ring_edges:
        return False
    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    areas = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    return bool(np.all(areas >= 1e-10))


def _triangulate_cdt(rings: Sequence[np.ndarray], verts: np.ndarray) -> Optional[np.ndarray]:
    """Exact Constrained Delaunay Triangulation via GEOS (Shapely >= 2.1)."""
    if not hasattr(shapely, "constrained_delaunay_triangles"):
        return None
    clean_poly = orient(Polygon(rings[0], rings[1:]), sign=1.0)
    if not clean_poly.is_valid:
        return None
    gc = shapely.constrained_delaunay_triangles(clean_poly)
    if gc.is_empty:
        return None
    vmap: Dict[Tuple[float, float], int] = {
        (float(p[0]), float(p[1])): idx for idx, p in enumerate(verts)
    }
    tris: List[Tuple[int, int, int]] = []
    for tri in gc.geoms:
        coords = list(tri.exterior.coords)[:3]
        if len(coords) < 3:
            continue
        idxs: List[int] = []
        for x, y in coords:
            key = (float(x), float(y))
            vi = vmap.get(key)
            if vi is None:
                d2 = np.sum((verts - np.array([x, y], dtype=np.float64)) ** 2, axis=1)
                vi = int(np.argmin(d2))
                if d2[vi] > 1e-10:
                    return None
            idxs.append(vi)
        if idxs[0] == idxs[1] or idxs[1] == idxs[2] or idxs[2] == idxs[0]:
            continue
        p0, p1, p2 = verts[idxs[0]], verts[idxs[1]], verts[idxs[2]]
        cr = float((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if cr < 0:
            tris.append((idxs[0], idxs[2], idxs[1]))
        else:
            tris.append((idxs[0], idxs[1], idxs[2]))
    if not tris:
        return None
    return np.asarray(tris, dtype=np.int64)


def _triangulate_polygon_2d(poly: Polygon) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate an oriented Polygon (outer CCW, holes CW) preserving all boundary edges 1-to-1.

    Uses GEOS Constrained Delaunay Triangulation (Shapely >= 2.1) as the primary path
    so pixel-grid collinear edges never produce T-junctions, with mapbox_earcut fallback.
    Returns (verts_2d [N, 2], faces_ccw [M, 3]) with CCW winding (+Z normal).
    """
    poly = orient(poly, sign=1.0)
    rings = [_ring_points_open(poly.exterior)]
    for h in poly.interiors:
        pts = _ring_points_open(h)
        if len(pts) >= 3:
            rings.append(pts)
    verts = np.vstack(rings).astype(np.float64)
    ring_edges = _ring_boundary_edges(rings)

    cdt_faces = _triangulate_cdt(rings, verts)
    if cdt_faces is not None and _cap_matches_rings(verts, cdt_faces, ring_edges):
        return verts, cdt_faces

    ring_ends = np.cumsum([len(r) for r in rings], dtype=np.uint32)
    tri_idx = earcut.triangulate_float64(verts, ring_ends).reshape(-1, 3).astype(np.int64)
    if len(tri_idx) == 0:
        raise ValueError("Polygon triangulation produced 0 triangles.")
    p0 = verts[tri_idx[:, 0]]
    p1 = verts[tri_idx[:, 1]]
    p2 = verts[tri_idx[:, 2]]
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = cross < 0
    if np.any(flip):
        tri_idx[flip] = tri_idx[flip][:, [0, 2, 1]]
    tri_idx = _eliminate_collinear_tris(verts, tri_idx, boundary_edges=ring_edges)
    return verts, tri_idx


def _eliminate_collinear_tris(
    verts: np.ndarray,
    faces: np.ndarray,
    boundary_edges: Optional[set[Tuple[int, int]]] = None,
) -> np.ndarray:
    """Split adjacent interior triangles in-place to remove zero-area collinear earcut triangles.

    Never splits or flips an edge in boundary_edges so cap boundaries stay matched to vertical walls.
    """
    tris: List[Optional[Tuple[int, int, int]]] = [tuple(int(x) for x in f) for f in faces]
    for _ in range(8):
        changed = False
        edge_to_face: Dict[Tuple[int, int], int] = {}
        for fi, tri in enumerate(tris):
            if tri is None:
                continue
            a, b, c = tri
            edge_to_face[(a, b)] = fi
            edge_to_face[(b, c)] = fi
            edge_to_face[(c, a)] = fi
        for fi in range(len(tris)):
            tri = tris[fi]
            if tri is None:
                continue
            a, b, c = tri
            pa, pb, pc = verts[a], verts[b], verts[c]
            area2 = abs(float((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])))
            if area2 >= 1e-9:
                continue
            d_ab = float(np.sum((pb - pa) ** 2))
            d_bc = float(np.sum((pc - pb) ** 2))
            d_ca = float(np.sum((pa - pc) ** 2))
            if d_ab >= d_bc and d_ab >= d_ca:
                u, v, w = a, b, c
            elif d_bc >= d_ab and d_bc >= d_ca:
                u, v, w = b, c, a
            else:
                u, v, w = c, a, b
            if boundary_edges is not None and ((u, v) if u < v else (v, u)) in boundary_edges:
                continue
            # Opposite face shares undirected edge {u, v} (try both directions)
            adj = edge_to_face.get((v, u))
            if adj is None or adj == fi or tris[adj] is None:
                adj = edge_to_face.get((u, v))
            if adj is not None and adj != fi and tris[adj] is not None:
                fa, fb, fc = tris[adj]
                d = fa if fa not in (u, v) else (fb if fb not in (u, v) else fc)
                if d in (u, v, w):
                    continue
                # Verify both replacement triangles have non-zero area and consistent CCW winding
                t_list = []
                ok = True
                for t0, t1, t2 in ((u, w, d), (w, v, d)):
                    p0, p1, p2 = verts[t0], verts[t1], verts[t2]
                    cr = float((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
                    if abs(cr) < 1e-12:
                        ok = False
                        break
                    t_list.append((t0, t1, t2) if cr > 0 else (t0, t2, t1))
                if not ok:
                    continue
                # Remove old edge mappings and update in-place
                for old_fi in (fi, adj):
                    oa, ob, oc = tris[old_fi]
                    edge_to_face.pop((oa, ob), None)
                    edge_to_face.pop((ob, oc), None)
                    edge_to_face.pop((oc, oa), None)
                tris[fi] = t_list[0]
                tris[adj] = t_list[1]
                for new_fi in (fi, adj):
                    na, nb, nc = tris[new_fi]
                    edge_to_face[(na, nb)] = new_fi
                    edge_to_face[(nb, nc)] = new_fi
                    edge_to_face[(nc, na)] = new_fi
                changed = True
        if not changed:
            break
    return np.asarray([t for t in tris if t is not None], dtype=np.int64)


def _inset_ring_1to1(pts: np.ndarray, inset: float) -> np.ndarray:
    """Displace every vertex of a 2D ring in the solid-shrinking direction by inset mm.

    Left normal (-dy, dx) moves CCW exteriors inward and CW holes outward (expanding the hole).
    """
    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)
    e_prev = pts - prev_pts
    e_next = next_pts - pts
    l_prev = np.maximum(np.linalg.norm(e_prev, axis=1, keepdims=True), 1e-12)
    l_next = np.maximum(np.linalg.norm(e_next, axis=1, keepdims=True), 1e-12)
    u_prev = e_prev / l_prev
    u_next = e_next / l_next
    n_prev = np.column_stack([-u_prev[:, 1], u_prev[:, 0]])
    n_next = np.column_stack([-u_next[:, 1], u_next[:, 0]])
    bis = n_prev + n_next
    bis_len = np.linalg.norm(bis, axis=1, keepdims=True)
    bis_unit = np.where(bis_len > 1e-6, bis / np.maximum(bis_len, 1e-6), n_prev)
    cos_half = np.sum(bis_unit * n_prev, axis=1, keepdims=True)
    miter = np.clip(1.0 / np.maximum(cos_half, 0.35), 1.0, 2.5)
    return pts + bis_unit * (inset * miter)


def _try_inset_polygon_1to1(poly: Polygon, inset: float) -> Optional[Polygon]:
    """Attempt a 1-to-1 vertex count inset of poly; return valid Polygon or None."""
    if inset <= 1e-9:
        return orient(poly, sign=1.0)
    ext_in = _inset_ring_1to1(_ring_points_open(poly.exterior), inset)
    holes_in = [_inset_ring_1to1(_ring_points_open(h), inset) for h in poly.interiors]
    try:
        cand = Polygon(ext_in, holes_in)
    except Exception:
        return None
    if not cand.is_valid or cand.is_empty or cand.area <= MIN_POLY_AREA_MM2:
        return None
    if signed_area(ext_in) <= 0:
        return None
    for h_in in holes_in:
        if signed_area(h_in) >= 0:
            return None
    if cand.difference(poly.buffer(1e-5)).area > 1e-4:
        return None
    return cand


def _safe_1to1_inset(poly: Polygon, requested_inset: float) -> Tuple[Polygon, float]:
    """Find the largest safe 1-to-1 inset <= requested_inset via binary search."""
    if requested_inset <= 1e-9:
        return orient(poly, sign=1.0), 0.0
    cand = _try_inset_polygon_1to1(poly, requested_inset)
    if cand is not None:
        return cand, requested_inset
    lo, hi = 0.0, requested_inset
    best_poly, best_d = orient(poly, sign=1.0), 0.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        c = _try_inset_polygon_1to1(poly, mid)
        if c is not None:
            best_poly, best_d = c, mid
            lo = mid
        else:
            hi = mid
    return best_poly, best_d


def _loft_rings(
    rings_lo: List[np.ndarray],
    z_lo: float,
    rings_hi: List[np.ndarray],
    z_hi: float,
    invert_wall: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build watertight quad-strip side walls between matched 2D rings at z_lo and z_hi."""
    all_v: List[np.ndarray] = []
    all_f: List[np.ndarray] = []
    offset = 0
    for r_lo, r_hi in zip(rings_lo, rings_hi):
        n = len(r_lo)
        assert n == len(r_hi), "Loft rings must have identical vertex counts."
        v_lo = np.column_stack([r_lo, np.full(n, z_lo, dtype=np.float64)])
        v_hi = np.column_stack([r_hi, np.full(n, z_hi, dtype=np.float64)])
        all_v.append(v_lo)
        all_v.append(v_hi)
        idx = np.arange(n, dtype=np.int64)
        nxt = (idx + 1) % n
        b0 = offset + idx
        b1 = offset + nxt
        t0 = offset + n + idx
        t1 = offset + n + nxt
        if not invert_wall:
            f1 = np.column_stack([b0, b1, t1])
            f2 = np.column_stack([b0, t1, t0])
        else:
            f1 = np.column_stack([b0, t1, b1])
            f2 = np.column_stack([b0, t0, t1])
        all_f.append(f1)
        all_f.append(f2)
        offset += 2 * n
    return np.vstack(all_v), np.vstack(all_f)


def _assemble_clean_mesh(parts: List[Tuple[np.ndarray, np.ndarray]]) -> trimesh.Trimesh:
    """Concatenate (vertices, faces) parts, weld coincident vertices, and return a clean Trimesh."""
    vs, fs = [], []
    off = 0
    for v, f in parts:
        if len(v) == 0 or len(f) == 0:
            continue
        vs.append(np.asarray(v, dtype=np.float64))
        fs.append(np.asarray(f, dtype=np.int64) + off)
        off += len(v)
    verts = np.vstack(vs)
    faces = np.vstack(fs)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False, validate=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.remove_unreferenced_vertices()
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    return mesh


def extrude_polygon_solid(
    poly: Polygon,
    z0: float,
    z1: float,
    draft_angle_deg: float = 0.0,
    bevel_mm: float = 0.0,
    warnings_out: Optional[List[str]] = None,
) -> trimesh.Trimesh:
    """Extrude a single oriented Polygon from z0 to z1 with optional draft angle and top bevel.

    Guaranteed watertight, manifold, and positive signed volume.
    """
    poly = orient(poly, sign=1.0)
    height = float(z1 - z0)
    if height <= 1e-6:
        raise ValueError("Extrusion thickness must be > 0.")

    draft_deg = float(np.clip(draft_angle_deg, 0.0, 15.0))
    bevel = float(np.clip(bevel_mm, 0.0, min(2.0, height * 0.45)))

    slices: List[Tuple[float, Polygon]] = [(z0, poly)]

    if bevel > 1e-6:
        z_bevel_start = z1 - bevel
        draft_inset = (z_bevel_start - z0) * math.tan(math.radians(draft_deg)) if draft_deg > 1e-6 else 0.0
        mid_poly, actual_draft = _safe_1to1_inset(poly, draft_inset)
        if draft_inset > 1e-4 and actual_draft < draft_inset * 0.9:
            if warnings_out is not None:
                warnings_out.append(
                    f"Draft inset clamped from {draft_inset:.3f} mm to {actual_draft:.3f} mm "
                    "to prevent narrow-feature self-intersection."
                )
        slices.append((z_bevel_start, mid_poly))
        top_poly, actual_bevel = _safe_1to1_inset(mid_poly, bevel)
        if actual_bevel < bevel * 0.9 and warnings_out is not None:
            warnings_out.append(
                f"Top bevel clamped from {bevel:.3f} mm to {actual_bevel:.3f} mm "
                "to keep narrow corners watertight."
            )
        slices.append((z1, top_poly))
    elif draft_deg > 1e-6:
        draft_inset = height * math.tan(math.radians(draft_deg))
        top_poly, actual_draft = _safe_1to1_inset(poly, draft_inset)
        if actual_draft < draft_inset * 0.9 and warnings_out is not None:
            warnings_out.append(
                f"Draft inset clamped from {draft_inset:.3f} mm to {actual_draft:.3f} mm "
                "to prevent narrow-feature self-intersection."
            )
        slices.append((z1, top_poly))
    else:
        slices.append((z1, poly))

    parts: List[Tuple[np.ndarray, np.ndarray]] = []

    b_verts_2d, b_faces = _triangulate_polygon_2d(slices[0][1])
    b_verts = np.column_stack([b_verts_2d, np.full(len(b_verts_2d), z0, dtype=np.float64)])
    parts.append((b_verts, b_faces[:, [0, 2, 1]]))

    t_verts_2d, t_faces = _triangulate_polygon_2d(slices[-1][1])
    t_verts = np.column_stack([t_verts_2d, np.full(len(t_verts_2d), z1, dtype=np.float64)])
    parts.append((t_verts, t_faces))

    for (za, pa), (zb, pb) in zip(slices[:-1], slices[1:]):
        rings_a = [_ring_points_open(pa.exterior)] + [_ring_points_open(h) for h in pa.interiors]
        rings_b = [_ring_points_open(pb.exterior)] + [_ring_points_open(h) for h in pb.interiors]
        parts.append(_loft_rings(rings_a, za, rings_b, zb, invert_wall=False))

    return _assemble_clean_mesh(parts)


def extrude_polygons(
    polygons: Sequence[Polygon],
    z0: float,
    z1: float,
    draft_angle_deg: float = 0.0,
    bevel_mm: float = 0.0,
    warnings_out: Optional[List[str]] = None,
) -> trimesh.Trimesh:
    """Extrude a list of disjoint oriented polygons into one combined Trimesh."""
    meshes = [
        extrude_polygon_solid(p, z0, z1, draft_angle_deg=draft_angle_deg, bevel_mm=bevel_mm, warnings_out=warnings_out)
        for p in polygons
    ]
    if not meshes:
        raise ValueError("No polygons available to extrude.")
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def add_hanging_loop(
    polygons: Sequence[Polygon],
    loop_hole_mm: float = 4.0,
    loop_wall_mm: float = 2.0,
) -> List[Polygon]:
    """Fuse a circular hanging eyelet / keychain loop onto the topmost point of the silhouette."""
    u = unary_union(polygons)
    outer_r = max(loop_hole_mm / 2.0 + loop_wall_mm, 1.5)
    inner_r = max(loop_hole_mm / 2.0, 0.5)

    best_pt = None
    for p in polygons:
        pts = _ring_points_open(p.exterior)
        idx = int(np.argmax(pts[:, 1]))
        cand = pts[idx]
        if best_pt is None or cand[1] > best_pt[1]:
            best_pt = cand
    assert best_pt is not None
    cx, top_y = float(best_pt[0]), float(best_pt[1])
    cy = top_y + outer_r - min(loop_wall_mm * 0.85, outer_r * 0.55)
    outer_disc = Point(cx, cy).buffer(outer_r, quad_segs=24)
    inner_disc = Point(cx, cy).buffer(inner_r, quad_segs=24)
    merged = unary_union([u, outer_disc]).difference(inner_disc)
    return _extract_polygons(merged, min_area=MIN_POLY_AREA_MM2)


def build_backing_plate_polygon(
    polygons: Sequence[Polygon],
    margin_mm: float = 2.0,
    add_loop: bool = False,
    loop_hole_mm: float = 4.0,
    loop_wall_mm: float = 2.0,
) -> Polygon:
    """Build a single unified outer silhouette polygon enclosing all foreground islands.

    Algorithm:
      1. Strip all interior holes from the foreground polygons and pad outward by
         eff_margin = max(margin_mm, 0.35) mm (rounded join) so every decal wall sits
         strictly inside the backing plate with >= 0.35 mm analytic deck clearance.
      2. If floating islands remain farther apart than 2 * eff_margin, connect the
         closest pair iteratively with rounded minimum-spanning-tree bridges of radius
         max(eff_margin, 1.5) mm until unary_union yields 1 single connected polygon,
         then strip any enclosed void holes so the plate is completely solid (0 holes).
      3. When add_loop=True, fuse a hanging eyelet onto the topmost point of the
         backing plate (ensuring the through-hole never intersects the decal region).
    """
    if not polygons:
        raise ValueError("No polygons available to build backing plate.")

    eff_margin = max(float(margin_mm), 0.35)
    filled_outers = [orient(Polygon(p.exterior), sign=1.0) for p in polygons]
    u_filled = unary_union(filled_outers)

    padded = u_filled.buffer(eff_margin, join_style="round", quad_segs=16)
    comps = [
        orient(Polygon(p.exterior), sign=1.0)
        for p in _extract_polygons(padded, min_area=MIN_POLY_AREA_MM2)
    ]
    if not comps:
        raise ValueError("Failed to construct backing plate silhouette.")

    bridge_r = max(eff_margin, 1.5)
    while len(comps) > 1:
        best_pair = (0, 1)
        best_dist = float("inf")
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                d = comps[i].distance(comps[j])
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)
        pi, pj = comps[best_pair[0]], comps[best_pair[1]]
        pt_a, pt_b = nearest_points(pi, pj)
        bridge = LineString([pt_a, pt_b]).buffer(
            bridge_r, cap_style="round", join_style="round", quad_segs=12
        )
        merged = unary_union(comps + [bridge])
        comps = [
            orient(Polygon(p.exterior), sign=1.0)
            for p in _extract_polygons(merged, min_area=MIN_POLY_AREA_MM2)
        ]

    backing_poly = orient(Polygon(comps[0].exterior), sign=1.0)

    if add_loop:
        outer_r = max(loop_hole_mm / 2.0 + loop_wall_mm, 1.5)
        inner_r = max(loop_hole_mm / 2.0, 0.5)
        pts = _ring_points_open(backing_poly.exterior)
        idx = int(np.argmax(pts[:, 1]))
        cx, top_y = float(pts[idx, 0]), float(pts[idx, 1])
        cy = top_y + outer_r - min(loop_wall_mm * 0.85, outer_r * 0.55)
        decal_guard = u_filled.buffer(0.20, join_style="round", quad_segs=8)
        for _ in range(10):
            inner_disc = Point(cx, cy).buffer(inner_r, quad_segs=24)
            if not decal_guard.intersects(inner_disc):
                break
            cy += max(0.5, inner_r * 0.5)
        outer_disc = Point(cx, cy).buffer(outer_r, quad_segs=24)
        inner_disc = Point(cx, cy).buffer(inner_r, quad_segs=24)
        merged_loop = unary_union([backing_poly, outer_disc]).difference(inner_disc)
        looped = _extract_polygons(merged_loop, min_area=MIN_POLY_AREA_MM2)
        if looped:
            backing_poly = orient(max(looped, key=lambda p: p.area), sign=1.0)

    depinched = _depinch_polygons([backing_poly], min_area=MIN_POLY_AREA_MM2)
    return orient(max(depinched, key=lambda p: p.area), sign=1.0)


def build_backed_silhouette_solid(
    backing_poly: Polygon,
    decal_polygons: Sequence[Polygon],
    backing_thickness_mm: float,
    decal_thickness_mm: float,
    draft_angle_deg: float = 0.0,
    bevel_mm: float = 0.0,
    warnings_out: Optional[List[str]] = None,
) -> trimesh.Trimesh:
    """Analytically stitch a unified backing plate (z = 0..backing_t) under decal extrusions (z = backing_t..backing_t + decal_t).

    Uses exact shared-boundary CDT deck triangulation at z = backing_t so the result is
    strictly 1 single connected, watertight, manifold solid with zero T-junctions and
    zero internal coplanar faces.
    """
    backing_t = max(float(backing_thickness_mm), 0.4)
    decal_t = max(float(decal_thickness_mm), 0.4)
    z_mid = backing_t
    z_top = backing_t + decal_t
    draft_deg = float(np.clip(draft_angle_deg, 0.0, 15.0))
    bevel = float(np.clip(bevel_mm, 0.0, min(2.0, decal_t * 0.45)))

    backing_clean = orient(backing_poly, sign=1.0)
    decal_clean = _depinch_polygons(list(decal_polygons), min_area=MIN_POLY_AREA_MM2)

    parts: List[Tuple[np.ndarray, np.ndarray]] = []

    # 1. Backing plate bottom cap at z = 0 (-Z normal)
    bv2, bf = _triangulate_polygon_2d(backing_clean)
    parts.append((np.column_stack([bv2, np.zeros(len(bv2), dtype=np.float64)]), bf[:, [0, 2, 1]]))

    # 2. Backing plate vertical walls (0 -> z_mid), including any eyelet hole
    b_rings = [_ring_points_open(backing_clean.exterior)] + [_ring_points_open(h) for h in backing_clean.interiors]
    parts.append(_loft_rings(b_rings, 0.0, b_rings, z_mid, invert_wall=False))

    # 3. Analytic transition deck at z = z_mid: backing_clean  decal_clean
    cap_outers: List[Polygon] = [orient(Polygon(_ring_points_open(backing_clean.exterior)), sign=1.0)]
    for p in decal_clean:
        for dh in p.interiors:
            cap_outers.append(orient(Polygon(_ring_points_open(dh)[::-1]), sign=1.0))

    hole_rings_cw: List[Tuple[np.ndarray, Polygon]] = []
    for bh in backing_clean.interiors:
        pts_cw = _ring_points_open(bh)
        hole_rings_cw.append((pts_cw, Polygon(pts_cw)))
    for p in decal_clean:
        pts_cw = _ring_points_open(p.exterior)[::-1]
        hole_rings_cw.append((pts_cw, Polygon(pts_cw)))

    cap_holes: List[List[np.ndarray]] = [[] for _ in cap_outers]
    for pts_cw, hpoly in hole_rings_cw:
        rep = hpoly.representative_point()
        containing = [idx for idx, cap in enumerate(cap_outers) if cap.area > hpoly.area and cap.contains(rep)]
        if containing:
            owner = min(containing, key=lambda idx: cap_outers[idx].area)
            cap_holes[owner].append(pts_cw)

    for cap, holes in zip(cap_outers, cap_holes):
        cap_poly = orient(Polygon(_ring_points_open(cap.exterior), holes), sign=1.0)
        dv2, df = _triangulate_polygon_2d(cap_poly)
        parts.append((np.column_stack([dv2, np.full(len(dv2), z_mid, dtype=np.float64)]), df))

    # 4. Raised decal extrusions from z_mid to z_top (with optional draft & bevel)
    for p in decal_clean:
        poly = orient(p, sign=1.0)
        slices: List[Tuple[float, Polygon]] = [(z_mid, poly)]
        if bevel > 1e-6:
            z_bevel_start = z_top - bevel
            draft_inset = (z_bevel_start - z_mid) * math.tan(math.radians(draft_deg)) if draft_deg > 1e-6 else 0.0
            mid_poly, actual_draft = _safe_1to1_inset(poly, draft_inset)
            if draft_inset > 1e-4 and actual_draft < draft_inset * 0.9 and warnings_out is not None:
                warnings_out.append(
                    f"Draft inset clamped from {draft_inset:.3f} mm to {actual_draft:.3f} mm "
                    "to prevent narrow-feature self-intersection."
                )
            slices.append((z_bevel_start, mid_poly))
            top_poly, actual_bevel = _safe_1to1_inset(mid_poly, bevel)
            if actual_bevel < bevel * 0.9 and warnings_out is not None:
                warnings_out.append(
                    f"Top bevel clamped from {bevel:.3f} mm to {actual_bevel:.3f} mm "
                    "to keep narrow corners watertight."
                )
            slices.append((z_top, top_poly))
        elif draft_deg > 1e-6:
            draft_inset = decal_t * math.tan(math.radians(draft_deg))
            top_poly, actual_draft = _safe_1to1_inset(poly, draft_inset)
            if actual_draft < draft_inset * 0.9 and warnings_out is not None:
                warnings_out.append(
                    f"Draft inset clamped from {draft_inset:.3f} mm to {actual_draft:.3f} mm "
                    "to prevent narrow-feature self-intersection."
                )
            slices.append((z_top, top_poly))
        else:
            slices.append((z_top, poly))

        for (za, pa), (zb, pb) in zip(slices[:-1], slices[1:]):
            rings_a = [_ring_points_open(pa.exterior)] + [_ring_points_open(h) for h in pa.interiors]
            rings_b = [_ring_points_open(pb.exterior)] + [_ring_points_open(h) for h in pb.interiors]
            parts.append(_loft_rings(rings_a, za, rings_b, zb, invert_wall=False))

        tv2, tf = _triangulate_polygon_2d(slices[-1][1])
        parts.append((np.column_stack([tv2, np.full(len(tv2), z_top, dtype=np.float64)]), tf))

    return _assemble_clean_mesh(parts)


def build_recessed_inlay_base(
    pocket_polygons: Sequence[Polygon],
    base_margin_mm: float = 6.0,
    base_thickness_mm: float = 5.0,
    recess_depth_mm: float = 2.5,
    base_shape: str = "rounded_rect",
) -> Tuple[trimesh.Trimesh, Polygon]:
    """Build a single-shell, watertight, manifold female base with an exact recessed pocket.

    Analytic two-tier stitching (no flaky boolean CSG, zero internal coplanar faces):
      - Bottom face at z = 0: outer base plate B (-Z normal)
      - Outer wall (0 -> base_thickness_mm): exterior of B
      - Pocket floor at z = z_floor: each pocket polygon P (+Z normal)
      - Pocket walls (z_floor -> base_thickness_mm): rings of P with inward-to-pocket normals
      - Top rim at z = base_thickness_mm: exact topological difference B \ P (+Z normal).
    """
    margin = max(float(base_margin_mm), 1.5)
    thickness = max(float(base_thickness_mm), 1.6)
    recess = float(np.clip(recess_depth_mm, 0.4, thickness - 0.6))
    z_floor = thickness - recess

    pocket_union = unary_union(pocket_polygons)
    minx, miny, maxx, maxy = pocket_union.bounds

    if base_shape == "contour":
        outer_geom = pocket_union.buffer(margin, join_style="round", quad_segs=16)
        outer_polys = _extract_polygons(outer_geom)
        if len(outer_polys) != 1:
            outer_geom = pocket_union.convex_hull.buffer(margin, join_style="round", quad_segs=16)
            outer_polys = _extract_polygons(outer_geom)
        base_outer = Polygon(outer_polys[0].exterior)
    else:
        corner_r = min(margin * 0.6, 4.0)
        rect = shapely.geometry.box(
            minx - margin + corner_r,
            miny - margin + corner_r,
            maxx + margin - corner_r,
            maxy + margin - corner_r,
        )
        base_outer = orient(Polygon(rect.buffer(corner_r, quad_segs=12).exterior), sign=1.0)

    base_outer = orient(base_outer, sign=1.0)
    pockets = _extract_polygons(pocket_union, min_area=MIN_POLY_AREA_MM2)

    parts: List[Tuple[np.ndarray, np.ndarray]] = []

    b_v2, b_f = _triangulate_polygon_2d(base_outer)
    parts.append((np.column_stack([b_v2, np.zeros(len(b_v2))]), b_f[:, [0, 2, 1]]))

    b_ext = [_ring_points_open(base_outer.exterior)]
    parts.append(_loft_rings(b_ext, 0.0, b_ext, thickness, invert_wall=False))

    # Build top-cap regions analytically with exact nested hierarchy:
    # Each pocket p has exterior (which punches a hole in its direct enclosing cap)
    # and interiors (each interior becomes a raised island cap at z = thickness, which
    # may itself enclose smaller nested pockets!).
    for p in pockets:
        pf_v2, pf_f = _triangulate_polygon_2d(p)
        parts.append((np.column_stack([pf_v2, np.full(len(pf_v2), z_floor)]), pf_f))

        p_rings = [_ring_points_open(p.exterior)] + [_ring_points_open(h) for h in p.interiors]
        parts.append(_loft_rings(p_rings, z_floor, p_rings, thickness, invert_wall=True))

    # Candidate top-level caps at z = thickness: base_outer plus every pocket interior ring
    cap_candidates: List[Polygon] = [base_outer]
    for p in pockets:
        for h in p.interiors:
            cap_candidates.append(orient(Polygon(_ring_points_open(h)[::-1]), sign=1.0))

    # Assign each pocket's exterior as a hole to the SMALLEST cap candidate that contains it
    cap_holes: List[List[np.ndarray]] = [[] for _ in cap_candidates]
    for p in pockets:
        rep = p.representative_point()
        containing = [idx for idx, cap in enumerate(cap_candidates) if cap.area > p.area and cap.contains(rep)]
        if containing:
            owner = min(containing, key=lambda idx: cap_candidates[idx].area)
            cap_holes[owner].append(_ring_points_open(p.exterior)[::-1])

    for cap, holes in zip(cap_candidates, cap_holes):
        cap_poly = orient(Polygon(_ring_points_open(cap.exterior), holes), sign=1.0)
        cv2, cfc = _triangulate_polygon_2d(cap_poly)
        parts.append((np.column_stack([cv2, np.full(len(cv2), thickness)]), cfc))

    mesh = _assemble_clean_mesh(parts)
    return mesh, base_outer


def build_multilayer_solid(
    rgb: np.ndarray,
    mask: np.ndarray,
    base_contours: VectorContourSet,
    num_layers: int = 3,
    base_thickness_mm: float = 2.0,
    layer_step_mm: float = 1.0,
    simplify_mm: float = DEFAULT_SIMPLIFY_MM,
    backing_poly: Optional[Polygon] = None,
    backing_thickness_mm: float = 0.0,
    min_speckle_mm2: float = 0.0,
    height_direction: str = DEFAULT_HEIGHT_DIRECTION,
    tier_polys_out: Optional[List[List[Polygon]]] = None,
) -> Tuple[trimesh.Trimesh, List[Dict]]:
    """Quantize foreground luminance into 2–6 nested height tiers and stitch into a watertight STL.

    height_direction:
      - "dark_raised" (default): darker tones stand HIGHER (dark text / outlines on light art).
      - "light_raised": lighter tones stand HIGHER (bright details on dark art).
    Thin strokes are preserved: the raw luminance-thresholded pixels are contoured directly
    (no 3x3 morphological opening), each tier is clipped to the tier below with only a
    TIER_CLIP_INSET_MM (0.05 mm) safety inset, and area filtering of tier fragments only
    happens when min_speckle_mm2 > 0 (higher = more small fragments removed).
    If tier_polys_out is a list, the per-tier polygon lists (same order as tier_meta) are
    appended to it for colour-coded previews.

    When backing_poly is provided and backing_thickness_mm > 0, prepends a unified solid
    backing slab at z = 0..backing_thickness_mm and stacks all luminance tiers above it so
    total Z height = backing_thickness_mm + base_thickness_mm + (n_luma_tiers - 1) * layer_step_mm.
    """
    n_layers = int(np.clip(num_layers, MIN_MULTILAYER_TIERS, MAX_MULTILAYER_TIERS))
    direction = normalize_height_direction(height_direction)
    base_t = max(float(base_thickness_mm), 0.8)
    step = max(float(layer_step_mm), 0.4)
    has_backing = backing_poly is not None and float(backing_thickness_mm) > 0.0
    backing_t = max(float(backing_thickness_mm), 0.4) if has_backing else 0.0
    z_off = backing_t
    speckle = float(np.clip(min_speckle_mm2, 0.0, 25.0))
    # Only apply user speckle area filtering when explicitly requested (> 0); otherwise keep
    # every fragment down to the tiny degenerate-polygon floor so thin strokes survive.
    sub_min_area = max(MIN_POLY_AREA_MM2, speckle) if speckle > 0.0 else MIN_POLY_AREA_MM2

    luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    fg = mask > 0
    fg_vals = luma[fg]

    base_clean = _depinch_polygons(list(base_contours.polygons), min_area=MIN_POLY_AREA_MM2)
    tier_polys: List[List[Polygon]] = []
    tier_meta: List[Dict] = []
    if has_backing and backing_poly is not None:
        tier_polys.append([orient(backing_poly, sign=1.0)])
        tier_meta.append({
            "tier": 0,
            "role": "backing_plate",
            "z_from_mm": 0.0,
            "z_to_mm": round(backing_t, 3),
            "components": 1,
        })
    tier_polys.append(base_clean)
    tier_meta.append({
        "tier": 1,
        "role": "base_tier",
        "height_direction": direction,
        "z_from_mm": round(z_off, 3),
        "z_to_mm": round(z_off + base_t, 3),
        "components": len(base_clean),
    })

    u0 = unary_union(base_contours.polygons)
    minx, miny, maxx, maxy = u0.bounds
    target_mm = max(maxx - minx, maxy - miny)

    qs = np.linspace(100.0 / n_layers, 100.0 * (n_layers - 1) / n_layers, n_layers - 1)
    if direction == "light_raised":
        # Lightest pixels first become the highest tier: ascending thresholds on luma >= thr.
        thresholds = [float(np.percentile(fg_vals, q)) for q in qs]
    else:
        # Darkest pixels end up in the highest tier: descending thresholds on luma <= thr.
        thresholds = [float(np.percentile(fg_vals, q)) for q in reversed(qs)]

    prev_geom = u0
    pad = 2
    ys, xs = np.nonzero(fg)
    px_min_x, px_max_x = float(xs.min()), float(xs.max())
    px_min_y, px_max_y = float(ys.min()), float(ys.max())
    px_scale = target_mm / max(px_max_x - px_min_x, px_max_y - px_min_y, 1e-6)

    for idx, thr in enumerate(thresholds, start=1):
        if direction == "light_raised":
            sub_mask = np.where(fg & (luma >= thr), 255, 0).astype(np.uint8)
        else:
            sub_mask = np.where(fg & (luma <= thr), 255, 0).astype(np.uint8)
        # NOTE: no morphological opening here - a 3x3 MORPH_OPEN erased 2-3 px text strokes.
        nested_prev = prev_geom.buffer(-TIER_CLIP_INSET_MM, join_style="mitre", mitre_limit=3.0)
        if nested_prev.is_empty:
            nested_prev = prev_geom
        if np.count_nonzero(sub_mask) < 4:
            cand_geom = prev_geom.buffer(-max(0.6, target_mm * 0.03), join_style="mitre", mitre_limit=3.0)
        else:
            padded = np.pad(sub_mask, pad, mode="constant", constant_values=0)
            cnts, hier = cv2.findContours(padded, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
            polys = []
            if cnts and hier is not None:
                h0 = hier[0]
                for ci, c in enumerate(cnts):
                    d, p = 0, int(h0[ci][3])
                    while p != -1:
                        d += 1
                        p = int(h0[p][3])
                    if d % 2 != 0 or len(c) < 3:
                        continue
                    pts = c.reshape(-1, 2).astype(np.float64) - pad
                    ext = [((x - px_min_x) * px_scale, (px_max_y - y) * px_scale) for x, y in pts]
                    holes = []
                    ch = int(h0[ci][2])
                    while ch != -1:
                        if len(cnts[ch]) >= 3:
                            hp = cnts[ch].reshape(-1, 2).astype(np.float64) - pad
                            holes.append([((x - px_min_x) * px_scale, (px_max_y - y) * px_scale) for x, y in hp])
                        ch = int(h0[ch][0])
                    polys.extend(_extract_polygons(Polygon(ext, holes), min_area=MIN_POLY_AREA_MM2))
            cand_geom = unary_union(polys) if polys else Polygon()
            if simplify_mm > 0 and not cand_geom.is_empty:
                cand_geom = cand_geom.simplify(simplify_mm, preserve_topology=True)
            cand_geom = cand_geom.intersection(nested_prev)

        sub_polys = _extract_polygons(cand_geom, min_area=sub_min_area)
        if not sub_polys:
            fallback_geom = prev_geom.buffer(-max(0.8, target_mm * 0.04), join_style="mitre", mitre_limit=3.0)
            sub_polys = _extract_polygons(fallback_geom, min_area=MIN_POLY_AREA_MM2)
        if not sub_polys:
            break
        sub_polys = _depinch_polygons(sub_polys, min_area=MIN_POLY_AREA_MM2)
        tier_polys.append(sub_polys)
        prev_geom = unary_union(sub_polys)
        tier_meta.append({
            "tier": idx + 1,
            "role": "raised_tier",
            "luminance_threshold": round(float(thr), 2),
            "z_from_mm": round(z_off + base_t + (idx - 1) * step, 3),
            "z_to_mm": round(z_off + base_t + idx * step, 3),
            "components": len(sub_polys),
        })

    if tier_polys_out is not None:
        tier_polys_out.extend(tier_polys)

    parts: List[Tuple[np.ndarray, np.ndarray]] = []
    n_actual = len(tier_polys)
    z_levels = [0.0] + [float(tm["z_to_mm"]) for tm in tier_meta]

    for ti in range(n_actual):
        z_lo = z_levels[ti]
        z_hi = z_levels[ti + 1]
        cur_polys = tier_polys[ti]
        next_polys = tier_polys[ti + 1] if ti + 1 < n_actual else []

        if ti == 0:
            for p in cur_polys:
                v2, f = _triangulate_polygon_2d(p)
                parts.append((np.column_stack([v2, np.zeros(len(v2))]), f[:, [0, 2, 1]]))

        for p in cur_polys:
            rings = [_ring_points_open(p.exterior)] + [_ring_points_open(h) for h in p.interiors]
            parts.append(_loft_rings(rings, z_lo, rings, z_hi, invert_wall=False))

        if not next_polys:
            for p in cur_polys:
                v2, f = _triangulate_polygon_2d(p)
                parts.append((np.column_stack([v2, np.full(len(v2), z_hi)]), f))
        else:
            # Exact topological difference cur_polys \ next_polys at z = z_hi:
            #   outer rings = cur_polys exteriors (CCW) + next_polys interiors (reversed -> CCW)
            #   hole rings  = cur_polys interiors (CW)  + next_polys exteriors (reversed -> CW)
            cap_outers: List[Polygon] = []
            for p in cur_polys:
                cap_outers.append(orient(Polygon(_ring_points_open(p.exterior)), sign=1.0))
            for npoly in next_polys:
                for nh in npoly.interiors:
                    cap_outers.append(orient(Polygon(_ring_points_open(nh)[::-1]), sign=1.0))

            hole_rings_cw: List[Tuple[np.ndarray, Polygon]] = []
            for p in cur_polys:
                for h in p.interiors:
                    pts_cw = _ring_points_open(h)
                    hole_rings_cw.append((pts_cw, Polygon(pts_cw)))
            for npoly in next_polys:
                pts_cw = _ring_points_open(npoly.exterior)[::-1]
                hole_rings_cw.append((pts_cw, Polygon(pts_cw)))

            cap_holes: List[List[np.ndarray]] = [[] for _ in cap_outers]
            for pts_cw, hpoly in hole_rings_cw:
                rep = hpoly.representative_point()
                containing = [idx for idx, cap in enumerate(cap_outers) if cap.area > hpoly.area and cap.contains(rep)]
                if containing:
                    owner = min(containing, key=lambda idx: cap_outers[idx].area)
                    cap_holes[owner].append(pts_cw)

            for cap, holes in zip(cap_outers, cap_holes):
                cap_poly = orient(Polygon(_ring_points_open(cap.exterior), holes), sign=1.0)
                v2, f = _triangulate_polygon_2d(cap_poly)
                parts.append((np.column_stack([v2, np.full(len(v2), z_hi)]), f))

    mesh = _assemble_clean_mesh(parts)
    return mesh, tier_meta


# ---------------------------------------------------------------------------
# 5. Hard Validation Gates (Clearance, Min-Wall, Watertight/Manifold, Parity)
# ---------------------------------------------------------------------------

def validate_mesh(mesh: trimesh.Trimesh, name: str) -> MeshValidation:
    """Strict watertight, manifold, degenerate-face, and positive-volume gate."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    boundary_edges = int(np.sum(counts == 1))
    non_manifold_edges = int(np.sum(counts > 2))
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    degenerate_faces = int(np.sum(areas < 1e-10))
    is_wt = bool(mesh.is_watertight)
    vol = float(mesh.volume) if is_wt else 0.0
    ext = [round(float(x), 4) for x in mesh.extents]

    errors: List[str] = []
    if not is_wt:
        errors.append("Mesh is not watertight.")
    if boundary_edges > 0:
        errors.append(f"Found {boundary_edges} boundary edges.")
    if non_manifold_edges > 0:
        errors.append(f"Found {non_manifold_edges} non-manifold edges.")
    if degenerate_faces > 0:
        errors.append(f"Found {degenerate_faces} degenerate faces.")
    if vol <= 0:
        errors.append(f"Non-positive signed volume ({vol:.4f} mm^3).")

    return MeshValidation(
        name=name,
        is_watertight=is_wt,
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        degenerate_faces=degenerate_faces,
        volume_mm3=round(vol, 4),
        face_count=int(len(faces)),
        vertex_count=int(len(mesh.vertices)),
        extents_mm=ext,
        passed=(len(errors) == 0),
        errors=errors,
    )


def check_bbox_parity(
    actual_extents: Sequence[float],
    expected_extents: Sequence[float],
    name: str,
    min_ratio: float = BBOX_PARITY_MIN_RATIO,
) -> BBoxParityReport:
    """3-axis bounding-box parity check across X, Y, and Z independently."""
    act = [float(x) for x in actual_extents]
    exp = [float(x) for x in expected_extents]
    ratios: List[float] = []
    for a, e in zip(act, exp):
        if e <= 1e-6:
            ratios.append(1.0)
        else:
            ratios.append(min(a / e, e / max(a, 1e-9)))
    min_r = min(ratios)
    return BBoxParityReport(
        name=name,
        expected_mm=[round(x, 4) for x in exp],
        actual_mm=[round(x, 4) for x in act],
        axis_ratios=[round(r, 4) for r in ratios],
        min_ratio=round(min_r, 4),
        threshold=min_ratio,
        passed=(min_r >= min_ratio),
    )


def _sample_ring_distances(ring, target_boundary, n_samples: int = 80) -> List[float]:
    length = ring.length
    if length <= 1e-9:
        return []
    dists = []
    for s in np.linspace(0.0, length, n_samples, endpoint=False):
        pt = ring.interpolate(float(s))
        dists.append(float(pt.distance(target_boundary)))
    return dists


def validate_clearance(
    nominal_polys: Sequence[Polygon],
    female_polys: Sequence[Polygon],
    male_polys: Sequence[Polygon],
    clearance_mm: float,
) -> ClearanceReport:
    """Verify positive/zero inlay clearance offsets across outer walls AND interior holes."""
    nom = unary_union(nominal_polys)
    fem = unary_union(female_polys)
    mal = unary_union(male_polys)
    nom_a = float(nom.area)
    fem_a = float(fem.area)
    mal_a = float(mal.area)

    notes: List[str] = []
    if clearance_mm <= 1e-9:
        same_area = abs(fem_a - nom_a) < 1e-3 and abs(mal_a - nom_a) < 1e-3
        return ClearanceReport(
            clearance_mm=0.0,
            nominal_area_mm2=round(nom_a, 4),
            female_pocket_area_mm2=round(fem_a, 4),
            male_insert_area_mm2=round(mal_a, 4),
            male_strictly_smaller=False,
            female_strictly_larger=False,
            male_inside_female=True,
            measured_gap_min_mm=0.0,
            measured_gap_median_mm=0.0,
            measured_gap_max_mm=0.0,
            outer_wall_gap_median_mm=0.0,
            inner_hole_gap_median_mm=0.0 if any(p.interiors for p in nominal_polys) else None,
            passed=same_area,
            notes=["Zero clearance requested (nominal fit)."],
        )

    male_smaller = mal_a < nom_a
    female_larger = fem_a > nom_a
    overflow_area = float(mal.difference(fem).area) if not mal.is_empty else 0.0
    male_inside = (not mal.is_empty) and (overflow_area < 1e-4)

    outer_gaps: List[float] = []
    hole_gaps: List[float] = []
    fem_boundary = fem.boundary
    for p in male_polys:
        outer_gaps.extend(_sample_ring_distances(p.exterior, fem_boundary, n_samples=96))
        for h in p.interiors:
            hole_gaps.extend(_sample_ring_distances(h, fem_boundary, n_samples=64))

    all_gaps = outer_gaps + hole_gaps
    if all_gaps:
        g_min = float(np.min(all_gaps))
        g_med = float(np.median(all_gaps))
        g_max = float(np.max(all_gaps))
        outer_med = float(np.median(outer_gaps)) if outer_gaps else 0.0
        hole_med = float(np.median(hole_gaps)) if hole_gaps else None
    else:
        g_min = g_med = g_max = outer_med = 0.0
        hole_med = None

    tol = max(0.05, 0.20 * clearance_mm)
    gap_ok = bool(all_gaps) and abs(g_med - clearance_mm) <= tol and g_min >= clearance_mm * 0.70
    if hole_med is not None and abs(hole_med - clearance_mm) > tol:
        gap_ok = False
        notes.append(f"Inner hole radial gap {hole_med:.3f} mm deviated from target {clearance_mm:.3f} mm.")
    if not male_smaller:
        notes.append("Male insert area is not smaller than nominal.")
    if not female_larger:
        notes.append("Female pocket area is not larger than nominal.")
    if not male_inside:
        notes.append(f"Male insert overflows female pocket by {overflow_area:.4f} mm^2.")

    passed = male_smaller and female_larger and male_inside and gap_ok
    if passed:
        notes.append(
            f"Verified radial gap {g_med:.3f} mm (min {g_min:.3f} mm) matches target {clearance_mm:.3f} mm."
        )

    return ClearanceReport(
        clearance_mm=round(clearance_mm, 4),
        nominal_area_mm2=round(nom_a, 4),
        female_pocket_area_mm2=round(fem_a, 4),
        male_insert_area_mm2=round(mal_a, 4),
        male_strictly_smaller=male_smaller,
        female_strictly_larger=female_larger,
        male_inside_female=male_inside,
        measured_gap_min_mm=round(g_min, 4),
        measured_gap_median_mm=round(g_med, 4),
        measured_gap_max_mm=round(g_max, 4),
        outer_wall_gap_median_mm=round(outer_med, 4),
        inner_hole_gap_median_mm=round(hole_med, 4) if hole_med is not None else None,
        passed=passed,
        notes=notes,
    )


def validate_min_wall(
    polygons: Sequence[Polygon],
    min_wall_mm: float = DEFAULT_MIN_WALL_MM,
) -> WallThicknessReport:
    """Measure minimum wall/bridge thickness via medial-axis distance transform + erosion check."""
    u = unary_union(polygons)
    if u.is_empty:
        return WallThicknessReport(
            threshold_mm=min_wall_mm,
            measured_min_mm=0.0,
            thin_wall_warning=True,
            eroded_components_lost=len(polygons),
            message="Empty geometry.",
        )

    minx, miny, maxx, maxy = u.bounds
    span = max(maxx - minx, maxy - miny, 1e-3)
    grid = min(512, max(128, int(math.ceil(span / 0.10))))
    px_mm = span / (grid - 8)
    canvas = Image.new("L", (grid, grid), 0)
    draw = ImageDraw.Draw(canvas)

    def _to_grid(ring):
        pts = _ring_points_open(ring)
        return [(4.0 + (x - minx) / px_mm, 4.0 + (y - miny) / px_mm) for x, y in pts]

    for p in polygons:
        draw.polygon(_to_grid(p.exterior), fill=255)
        for h in p.interiors:
            draw.polygon(_to_grid(h), fill=0)

    arr = np.array(canvas) > 0
    dist_mm = ndimage.distance_transform_edt(arr) * px_mm
    skel = skeletonize(arr)
    skel_vals = dist_mm[skel]
    if len(skel_vals) > 0:
        measured_min = float(2.0 * np.percentile(skel_vals, 5))
    else:
        measured_min = float(2.0 * dist_mm.max())

    eroded = u.buffer(-min_wall_mm / 2.0, join_style="mitre", mitre_limit=4.0)
    eroded_polys = _extract_polygons(eroded, min_area=MIN_POLY_AREA_MM2 * 0.25)
    lost = max(0, len(polygons) - len(eroded_polys))
    warn = (measured_min < min_wall_mm) or (lost > 0) or (len(eroded_polys) == 0)

    if warn:
        msg = (
            f"Thin wall / bridge detected: estimated min wall {measured_min:.2f} mm "
            f"< {min_wall_mm:.2f} mm threshold (erosion drops {lost} component(s))."
        )
    else:
        msg = f"Wall thickness OK: min ~{measured_min:.2f} mm (>= {min_wall_mm:.2f} mm threshold)."

    return WallThicknessReport(
        threshold_mm=round(min_wall_mm, 3),
        measured_min_mm=round(measured_min, 3),
        thin_wall_warning=warn,
        eroded_components_lost=lost,
        message=msg,
    )


# ---------------------------------------------------------------------------
# 6. End-to-End Pipeline + Preview GLB + Manifest + History Attribution
# ---------------------------------------------------------------------------

def colour_mesh_by_z_bands(
    mesh: trimesh.Trimesh,
    bands: Sequence[Tuple[float, Tuple[int, int, int, int]]],
) -> np.ndarray:
    """Return per-face RGBA colours for a stepped solid, keyed by the face's top Z.

    bands: ascending list of (z_top_mm, rgba). A face is coloured with the first band whose
    z_top >= max(z of its vertices) - eps, so each exposed tier top and the vertical walls
    rising up to it share that tier's filament colour. Preview only; STL is untouched.
    """
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    zmax = tris[:, :, 2].max(axis=1)
    cols = np.tile(np.asarray(bands[-1][1], dtype=np.uint8), (len(tris), 1))
    assigned = np.zeros(len(tris), dtype=bool)
    for z_top, rgba in bands:
        sel = (~assigned) & (zmax <= float(z_top) + 1e-3)
        cols[sel] = np.asarray(rgba, dtype=np.uint8)
        assigned |= sel
    return cols


def _export_preview_glb(
    meshes_with_colors: List[Tuple[...]],
    path: str | Path,
) -> str:
    """Export one or more coloured solids as a Y-up preview GLB (metres) for Gradio Model3D.

    Each item is (name, mesh, rgba) for a flat colour, or (name, mesh, face_colors array)
    with one RGBA per face (used for Z-tier colour-coded multilayer / backing previews).
    """
    scene = trimesh.Scene()
    for name, m, rgba in meshes_with_colors:
        copy = m.copy()
        face_cols = np.asarray(rgba)
        per_face = face_cols.ndim == 2 and len(face_cols) == len(copy.faces)
        if per_face:
            # Split shared vertices so GLB vertex colours stay crisp per face
            # (otherwise colours blend across tier boundaries).
            copy.unmerge_vertices()
        copy.apply_scale(0.001)
        rot = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0])
        copy.apply_transform(rot)
        if per_face and len(face_cols) == len(copy.faces):
            copy.visual = trimesh.visual.ColorVisuals(mesh=copy, face_colors=face_cols.astype(np.uint8))
        else:
            copy.visual = trimesh.visual.ColorVisuals(mesh=copy, face_colors=np.tile(rgba, (len(copy.faces), 1)))
        scene.add_geometry(copy, node_name=name, geom_name=name)
    scene.export(str(path))
    return str(path)


def run_extrude2d(
    image: Image.Image,
    output_dir: str | Path,
    *,
    mode: str = "silhouette",
    mask_source: str = "auto_bg",
    threshold: int = 128,
    target_size_mm: float = 80.0,
    simplify_mm: float = DEFAULT_SIMPLIFY_MM,
    thickness_mm: float = 4.0,
    draft_angle_deg: float = 0.0,
    bevel_mm: float = 0.0,
    add_loop: bool = False,
    loop_hole_mm: float = 4.0,
    loop_wall_mm: float = 2.0,
    clearance_mm: float = DEFAULT_CLEARANCE_MM,
    base_thickness_mm: float = 5.0,
    recess_depth_mm: float = 2.5,
    base_margin_mm: float = 6.0,
    inlay_thickness_mm: float = 3.0,
    base_shape: str = "rounded_rect",
    num_layers: int = 3,
    layer_step_mm: float = 1.0,
    min_wall_mm: float = DEFAULT_MIN_WALL_MM,
    backing_thickness_mm: float = 0.0,
    backing_margin_mm: float = 2.0,
    mask_smooth_px: float = 0.0,
    min_speckle_mm2: float = 0.0,
    height_direction: str = DEFAULT_HEIGHT_DIRECTION,
    export_obj: bool = True,
    save_history: bool = True,
    history_root: Optional[str | Path] = None,
    run_name: str = "extrude2d",
) -> Extrude2DResult:
    """Run the complete local-first 2D Extrude & Inlay Studio pipeline."""
    mode = (mode or "silhouette").strip().lower()
    if mode not in ("silhouette", "inlay", "multilayer"):
        raise ValueError(f"Unknown mode {mode!r}. Use silhouette, inlay, or multilayer.")
    height_dir = normalize_height_direction(height_direction)
    n_layers_req = int(np.clip(num_layers, MIN_MULTILAYER_TIERS, MAX_MULTILAYER_TIERS))
    tier_overlays: Optional[List[Tuple[List[Polygon], Tuple[int, int, int, int]]]] = None

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages: Dict[str, Dict] = {}
    warnings: List[str] = []
    files: Dict[str, str] = {}
    mesh_checks: Dict[str, Dict] = {}
    bbox_checks: Dict[str, Dict] = {}
    clearance_report: Optional[ClearanceReport] = None
    dropped_components = 0
    silent_drops = 0

    backing_t = max(0.0, float(backing_thickness_mm))
    backing_m = max(0.0, float(backing_margin_mm))
    smooth_px = float(np.clip(mask_smooth_px, 0.0, 12.0))
    speckle_mm2 = float(np.clip(min_speckle_mm2, 0.0, 25.0))

    mask, rgb, mask_stats = extract_mask(
        image,
        mask_source=mask_source,
        threshold=threshold,
        mask_smooth_px=smooth_px,
    )
    stages["mask_extract"] = mask_stats

    t1 = time.perf_counter()
    contours = mask_to_polygons(
        mask,
        target_size_mm=target_size_mm,
        simplify_mm=simplify_mm,
        min_speckle_mm2=speckle_mm2,
    )
    stages["contour_vectorize"] = {
        "duration_s": round(time.perf_counter() - t1, 4),
        "outer_count": contours.outer_count,
        "hole_count": contours.hole_count,
        "island_count": contours.island_count,
        "component_count": contours.component_count,
        "width_mm": contours.width_mm,
        "height_mm": contours.height_mm,
        "dropped_tiny_contours": contours.dropped_tiny_contours,
        "min_speckle_mm2": round(speckle_mm2, 3),
        "filtered_speckles_outer": contours.filtered_speckles_outer,
        "filtered_speckles_holes": contours.filtered_speckles_holes,
        "filtered_speckles_total": contours.filtered_speckles_total,
    }

    t_exp = time.perf_counter()
    svg_path = export_svg(contours, out_dir / "contours.svg")
    dxf_path = export_dxf(contours, out_dir / "contours.dxf")
    files["svg"] = svg_path
    files["dxf"] = dxf_path

    t2 = time.perf_counter()
    step_checks: Dict[str, Any] = {}
    from . import step_export

    preview_meshes: List[Tuple[str, trimesh.Trimesh, Tuple[int, int, int, int]]] = []
    female_polys_for_preview: Optional[List[Polygon]] = None
    male_polys_for_preview: Optional[List[Polygon]] = None

    if mode == "silhouette":
        work_polys = list(contours.polygons)
        backing_poly: Optional[Polygon] = None
        if backing_t > 0.0:
            backing_poly = build_backing_plate_polygon(
                work_polys,
                margin_mm=backing_m,
                add_loop=bool(add_loop),
                loop_hole_mm=loop_hole_mm,
                loop_wall_mm=loop_wall_mm,
            )
        elif add_loop:
            work_polys = add_hanging_loop(work_polys, loop_hole_mm=loop_hole_mm, loop_wall_mm=loop_wall_mm)
        wall_report = validate_min_wall(work_polys, min_wall_mm=min_wall_mm)
        if wall_report.thin_wall_warning:
            warnings.append(wall_report.message)
        stages["offset_clearance"] = {
            "duration_s": round(time.perf_counter() - t2, 4),
            "mode": "silhouette",
            "add_loop": bool(add_loop),
            "backing_thickness_mm": round(backing_t, 3),
            "backing_margin_mm": round(backing_m, 3),
        }

        t3 = time.perf_counter()
        if backing_poly is not None:
            solid = build_backed_silhouette_solid(
                backing_poly,
                work_polys,
                backing_thickness_mm=backing_t,
                decal_thickness_mm=thickness_mm,
                draft_angle_deg=draft_angle_deg,
                bevel_mm=bevel_mm,
                warnings_out=warnings,
            )
            bx0, by0, bx1, by1 = backing_poly.bounds
            exp_z = max(backing_t, 0.4) + max(float(thickness_mm), 0.4)
            exp_ext = [bx1 - bx0, by1 - by0, exp_z]
        else:
            solid = extrude_polygons(
                work_polys,
                0.0,
                thickness_mm,
                draft_angle_deg=draft_angle_deg,
                bevel_mm=bevel_mm,
                warnings_out=warnings,
            )
            u_work = unary_union(work_polys)
            bx0, by0, bx1, by1 = u_work.bounds
            exp_ext = [bx1 - bx0, by1 - by0, float(thickness_mm)]
        stages["extrude_solid"] = {
            "duration_s": round(time.perf_counter() - t3, 4),
            "mode": "silhouette",
            "backing_enabled": backing_poly is not None,
            "backing_thickness_mm": round(backing_t, 3),
        }
        mv = validate_mesh(solid, "silhouette")
        bp = check_bbox_parity(mv.extents_mm, exp_ext, "silhouette")
        mesh_checks["silhouette"] = asdict(mv)
        bbox_checks["silhouette"] = asdict(bp)
        if not mv.passed:
            warnings.extend(mv.errors)
        if not bp.passed:
            warnings.append(f"3-axis bbox parity failed for silhouette: ratios={bp.axis_ratios}")

        stl_path = str(out_dir / "silhouette.stl")
        solid.export(stl_path)
        files["stl"] = stl_path
        if export_obj:
            obj_path = str(out_dir / "silhouette.obj")
            solid.export(obj_path)
            files["obj"] = obj_path

        if backing_poly is not None:
            bt_s = max(backing_t, 0.4)
            dt_s = max(float(thickness_mm), 0.4)
            sil_specs = [
                ("backing_plate", [backing_poly], 0.0, bt_s),
                ("silhouette", work_polys, bt_s, bt_s + dt_s),
            ]
        else:
            sil_specs = [("silhouette", work_polys, 0.0, max(float(thickness_mm), 0.4))]
        step_rep = step_export.export_prisms_step(
            out_dir / "model.step", sil_specs, product_name="QuokkaForm_Silhouette"
        )
        files["step"] = step_rep["path"]
        step_checks["model"] = {
            "filename": "model.step",
            "solid_count": step_rep["solid_count"],
            "body_names": step_rep["body_names"],
            **step_rep["validation"],
        }
        if not step_rep["validation"]["passed"]:
            warnings.extend(step_rep["validation"]["errors"])
        if backing_poly is not None:
            sil_bands = [
                (max(backing_t, 0.4), BACKING_PREVIEW_RGBA),
                (float(solid.bounds[1][2]), (55, 130, 225, 255)),
            ]
            preview_meshes.append(("silhouette", solid, colour_mesh_by_z_bands(solid, sil_bands)))
        else:
            preview_meshes.append(("silhouette", solid, (55, 130, 225, 255)))

    elif mode == "inlay":
        clr = max(0.0, float(clearance_mm))
        half = clr / 2.0
        nom_union = unary_union(contours.polygons)
        if half > 1e-9:
            fem_geom = nom_union.buffer(+half, join_style="mitre", mitre_limit=4.0)
            mal_geom = nom_union.buffer(-half, join_style="mitre", mitre_limit=4.0)
        else:
            fem_geom = nom_union
            mal_geom = nom_union

        female_polys = _depinch_polygons(_extract_polygons(fem_geom, min_area=MIN_POLY_AREA_MM2), min_area=MIN_POLY_AREA_MM2)
        male_polys = _depinch_polygons(_extract_polygons(mal_geom, min_area=MIN_POLY_AREA_MM2), min_area=MIN_POLY_AREA_MM2)
        if not male_polys:
            raise ValueError(
                f"clearance_mm={clr:.2f} mm completely collapsed the male insert. "
                "Reduce clearance_mm or increase target_size_mm."
            )

        if len(male_polys) < len(contours.polygons):
            dropped_components = len(contours.polygons) - len(male_polys)
            warnings.append(
                f"Explicit component drop: clearance_mm={clr:.2f} mm collapsed "
                f"{dropped_components} small island(s) in the male insert."
            )

        clearance_report = validate_clearance(contours.polygons, female_polys, male_polys, clr)
        if not clearance_report.passed:
            warnings.extend(clearance_report.notes)
        wall_report = validate_min_wall(male_polys, min_wall_mm=min_wall_mm)
        if wall_report.thin_wall_warning:
            warnings.append(wall_report.message)

        stages["offset_clearance"] = {
            "duration_s": round(time.perf_counter() - t2, 4),
            "clearance_mm": clr,
            "female_offset_mm": round(+half, 4),
            "male_offset_mm": round(-half, 4),
            "input_components": len(contours.polygons),
            "female_components": len(female_polys),
            "male_components": len(male_polys),
            "dropped_components": dropped_components,
        }

        t3 = time.perf_counter()
        base_mesh, base_outer = build_recessed_inlay_base(
            female_polys,
            base_margin_mm=base_margin_mm,
            base_thickness_mm=base_thickness_mm,
            recess_depth_mm=recess_depth_mm,
            base_shape=base_shape,
        )
        insert_mesh = extrude_polygons(
            male_polys,
            0.0,
            inlay_thickness_mm,
            draft_angle_deg=draft_angle_deg,
            bevel_mm=bevel_mm,
            warnings_out=warnings,
        )
        if backing_t > 0.0:
            warnings.append(
                "Note: Inlay mode already builds a unified recessed base plate; "
                "extra backing_thickness_mm is skipped for inlay mode."
            )
        stages["extrude_solid"] = {
            "duration_s": round(time.perf_counter() - t3, 4),
            "mode": "inlay",
            "backing_enabled": False,
            "backing_note": "Inlay mode includes its own unified recessed base plate.",
        }

        mv_base = validate_mesh(base_mesh, "inlay_base")
        mv_ins = validate_mesh(insert_mesh, "inlay_insert")
        mesh_checks["inlay_base"] = asdict(mv_base)
        mesh_checks["inlay_insert"] = asdict(mv_ins)

        b_minx, b_miny, b_maxx, b_maxy = base_outer.bounds
        bp_base = check_bbox_parity(
            mv_base.extents_mm,
            [b_maxx - b_minx, b_maxy - b_miny, float(max(base_thickness_mm, 1.6))],
            "inlay_base",
        )
        m_minx, m_miny, m_maxx, m_maxy = unary_union(male_polys).bounds
        bp_ins = check_bbox_parity(
            mv_ins.extents_mm,
            [m_maxx - m_minx, m_maxy - m_miny, float(inlay_thickness_mm)],
            "inlay_insert",
        )
        bbox_checks["inlay_base"] = asdict(bp_base)
        bbox_checks["inlay_insert"] = asdict(bp_ins)
        for mv in (mv_base, mv_ins):
            if not mv.passed:
                warnings.extend(mv.errors)
        for bp in (bp_base, bp_ins):
            if not bp.passed:
                warnings.append(f"3-axis bbox parity failed for {bp.name}: ratios={bp.axis_ratios}")

        base_stl = str(out_dir / "inlay_base.stl")
        ins_stl = str(out_dir / "inlay_insert.stl")
        base_mesh.export(base_stl)
        insert_mesh.export(ins_stl)
        files["stl"] = base_stl
        files["stl_base"] = base_stl
        files["stl_insert"] = ins_stl
        if export_obj:
            base_obj = str(out_dir / "inlay_base.obj")
            ins_obj = str(out_dir / "inlay_insert.obj")
            base_mesh.export(base_obj)
            insert_mesh.export(ins_obj)
            files["obj"] = base_obj
            files["obj_insert"] = ins_obj

        base_t_eff = max(float(base_thickness_mm), 1.6)
        z_floor = base_t_eff - float(np.clip(recess_depth_mm, 0.4, base_t_eff - 0.6))
        inlay_steps = step_export.export_recessed_inlay_step(
            out_dir / "inlay_base.step",
            out_dir / "inlay_insert.step",
            out_dir / "inlay_assembly.step",
            base_outer=base_outer,
            female_polys=female_polys,
            male_polys=male_polys,
            z_floor=z_floor,
            base_thickness_mm=base_t_eff,
            inlay_thickness_mm=float(inlay_thickness_mm),
        )
        files["step"] = inlay_steps["step_assembly"]["path"]
        files["step_assembly"] = inlay_steps["step_assembly"]["path"]
        files["step_base"] = inlay_steps["step_base"]["path"]
        files["step_insert"] = inlay_steps["step_insert"]["path"]
        for skey, sname in (
            ("step_base", "inlay_base"),
            ("step_insert", "inlay_insert"),
            ("step_assembly", "inlay_assembly"),
        ):
            srep = inlay_steps[skey]
            step_checks[sname] = {
                "filename": os.path.basename(srep["path"]),
                "solid_count": srep["solid_count"],
                "body_names": srep["body_names"],
                **srep["validation"],
            }
            if not srep["validation"]["passed"]:
                warnings.extend(srep["validation"]["errors"])

        ins_preview = insert_mesh.copy()
        ins_preview.apply_translation([0.0, 0.0, z_floor + 0.5])
        preview_meshes.append(("inlay_base", base_mesh, (195, 200, 210, 255)))
        preview_meshes.append(("inlay_insert", ins_preview, (45, 130, 235, 255)))
        female_polys_for_preview = female_polys
        male_polys_for_preview = male_polys

    else:
        wall_report = validate_min_wall(contours.polygons, min_wall_mm=min_wall_mm)
        if wall_report.thin_wall_warning:
            warnings.append(wall_report.message)
        backing_poly_ml: Optional[Polygon] = None
        if backing_t > 0.0:
            backing_poly_ml = build_backing_plate_polygon(
                contours.polygons,
                margin_mm=backing_m,
                add_loop=bool(add_loop),
                loop_hole_mm=loop_hole_mm,
                loop_wall_mm=loop_wall_mm,
            )
        stages["offset_clearance"] = {
            "duration_s": round(time.perf_counter() - t2, 4),
            "mode": "multilayer",
            "num_layers": n_layers_req,
            "height_direction": height_dir,
            "backing_thickness_mm": round(backing_t, 3),
            "backing_margin_mm": round(backing_m, 3),
            "add_loop": bool(add_loop),
        }

        t3 = time.perf_counter()
        ml_tier_polys: List[List[Polygon]] = []
        multi_mesh, tier_meta = build_multilayer_solid(
            rgb,
            mask,
            contours,
            num_layers=num_layers,
            base_thickness_mm=base_thickness_mm,
            layer_step_mm=layer_step_mm,
            simplify_mm=simplify_mm,
            backing_poly=backing_poly_ml,
            backing_thickness_mm=backing_t,
            min_speckle_mm2=speckle_mm2,
            height_direction=height_dir,
            tier_polys_out=ml_tier_polys,
        )
        stages["extrude_solid"] = {
            "duration_s": round(time.perf_counter() - t3, 4),
            "mode": "multilayer",
            "backing_enabled": backing_poly_ml is not None,
            "backing_thickness_mm": round(backing_t, 3),
            "tiers": tier_meta,
        }
        mv = validate_mesh(multi_mesh, "multilayer")
        exp_z = tier_meta[-1]["z_to_mm"]
        if backing_poly_ml is not None:
            bx0, by0, bx1, by1 = backing_poly_ml.bounds
            exp_xy = [bx1 - bx0, by1 - by0]
        else:
            exp_xy = [contours.width_mm, contours.height_mm]
        bp = check_bbox_parity(mv.extents_mm, [exp_xy[0], exp_xy[1], exp_z], "multilayer")
        mesh_checks["multilayer"] = asdict(mv)
        bbox_checks["multilayer"] = asdict(bp)
        if not mv.passed:
            warnings.extend(mv.errors)
        if not bp.passed:
            warnings.append(f"3-axis bbox parity failed for multilayer: ratios={bp.axis_ratios}")

        stl_path = str(out_dir / "multilayer.stl")
        multi_mesh.export(stl_path)
        files["stl"] = stl_path
        if export_obj:
            obj_path = str(out_dir / "multilayer.obj")
            multi_mesh.export(obj_path)
            files["obj"] = obj_path

        ml_specs = []
        for tm, tp in zip(tier_meta, ml_tier_polys):
            tname = "backing_plate" if tm.get("role") == "backing_plate" else f"tier_{tm['tier']}"
            ml_specs.append((tname, tp, float(tm["z_from_mm"]), float(tm["z_to_mm"])))
        step_rep = step_export.export_prisms_step(
            out_dir / "model.step", ml_specs, product_name="QuokkaForm_Multilayer"
        )
        files["step"] = step_rep["path"]
        step_checks["model"] = {
            "filename": "model.step",
            "solid_count": step_rep["solid_count"],
            "body_names": step_rep["body_names"],
            **step_rep["validation"],
        }
        if not step_rep["validation"]["passed"]:
            warnings.extend(step_rep["validation"]["errors"])
        ml_bands: List[Tuple[float, Tuple[int, int, int, int]]] = []
        tier_overlays = []
        luma_i = 0
        for tm, tp in zip(tier_meta, ml_tier_polys):
            if tm.get("role") == "backing_plate":
                col = BACKING_PREVIEW_RGBA
            else:
                col = TIER_PREVIEW_PALETTE[luma_i % len(TIER_PREVIEW_PALETTE)]
                luma_i += 1
                tier_overlays.append((tp, col[:3] + (215,)))
            tm["preview_color"] = "#%02x%02x%02x" % tuple(col[:3])
            ml_bands.append((float(tm["z_to_mm"]), col))
        preview_meshes.append(("multilayer", multi_mesh, colour_mesh_by_z_bands(multi_mesh, ml_bands)))

    contour_png = render_contour_preview(
        contours,
        out_dir / "contours_preview.png",
        female_pocket=female_polys_for_preview,
        male_insert=male_polys_for_preview,
        tier_overlays=tier_overlays,
    )
    preview_glb = _export_preview_glb(preview_meshes, out_dir / "preview.glb")
    files["contour_preview"] = contour_png
    files["glb"] = preview_glb

    stages["export_2d_3d"] = {
        "duration_s": round(time.perf_counter() - t_exp, 4),
        "exported_keys": sorted(files.keys()),
    }

    manifest = {
        "pipeline": "extrude2d",
        "mode": mode,
        "local_only": True,
        "external_api_used": False,
        "parameters": {
            "mask_source": mask_source,
            "threshold": int(threshold),
            "target_size_mm": float(target_size_mm),
            "simplify_mm": float(simplify_mm),
            "thickness_mm": float(thickness_mm),
            "draft_angle_deg": float(draft_angle_deg),
            "bevel_mm": float(bevel_mm),
            "add_loop": bool(add_loop),
            "loop_hole_mm": float(loop_hole_mm),
            "loop_wall_mm": float(loop_wall_mm),
            "clearance_mm": float(clearance_mm),
            "base_thickness_mm": float(base_thickness_mm),
            "recess_depth_mm": float(recess_depth_mm),
            "base_margin_mm": float(base_margin_mm),
            "inlay_thickness_mm": float(inlay_thickness_mm),
            "base_shape": base_shape,
            "num_layers": n_layers_req,
            "layer_step_mm": float(layer_step_mm),
            "height_direction": height_dir,
            "min_wall_mm": float(min_wall_mm),
            "backing_thickness_mm": round(backing_t, 3),
            "backing_margin_mm": round(backing_m, 3),
            "mask_smooth_px": round(smooth_px, 3),
            "min_speckle_mm2": round(speckle_mm2, 3),
        },
        "parameter_directions": PARAMETER_DIRECTIONS,
        "contours": {
            "outer_count": contours.outer_count,
            "hole_count": contours.hole_count,
            "island_count": contours.island_count,
            "component_count": contours.component_count,
            "width_mm": contours.width_mm,
            "height_mm": contours.height_mm,
        },
        "stages": stages,
        "mesh_checks": mesh_checks,
        "bbox_parity": bbox_checks,
        "step_checks": step_checks,
        "clearance_report": asdict(clearance_report) if clearance_report else None,
        "wall_report": asdict(wall_report),
        "filtered_speckles_outer": contours.filtered_speckles_outer,
        "filtered_speckles_holes": contours.filtered_speckles_holes,
        "filtered_speckles_total": contours.filtered_speckles_total,
        "dropped_components": dropped_components,
        "silent_drops": silent_drops,
        "warnings": warnings,
        "files": {k: os.path.basename(v) for k, v in files.items()},
    }

    manifest_path = str(out_dir / "manifest.json")
    Path(manifest_path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    files["manifest"] = manifest_path

    info_lines = [
        f"2D Extrude & Inlay Studio — Mode: {mode} (100% local CPU)",
        f"Contours: {contours.outer_count} outer (CCW), {contours.hole_count} hole(s) (CW), "
        f"{contours.island_count} nested island(s) | 2D size: {contours.width_mm:.2f} x {contours.height_mm:.2f} mm",
    ]
    for name, mc in mesh_checks.items():
        bp = bbox_checks[name]
        ex = mc["extents_mm"]
        status = "PASS (watertight, manifold)" if mc["passed"] else "FAIL"
        info_lines.append(
            f"Mesh [{name}]: {ex[0]:.2f} x {ex[1]:.2f} x {ex[2]:.2f} mm | "
            f"{mc['face_count']:,} tris | vol {mc['volume_mm3']:.1f} mm^3 | {status} | "
            f"3-axis parity min={bp['min_ratio']:.3f}"
        )
    for sname, sc in step_checks.items():
        sex = sc.get("bbox_mm") or [0.0, 0.0, 0.0]
        s_status = "PASS (watertight manifold B-Rep)" if (sc.get("passed") and sc.get("manifold_closed_shells")) else "CHECK"
        info_lines.append(
            f"B-Rep STEP [{sc.get('filename', sname)}]: {sc.get('solid_count', 0)} solid body(ies) | "
            f"{sex[0]:.2f} x {sex[1]:.2f} x {sex[2]:.2f} mm | {s_status}"
        )
    if clearance_report:
        cr = clearance_report
        info_lines.append(
            f"Inlay clearance: target {cr.clearance_mm:.2f} mm (female +{cr.clearance_mm/2:.3f}, "
            f"male -{cr.clearance_mm/2:.3f}) | measured median {cr.measured_gap_median_mm:.3f} mm "
            f"(min {cr.measured_gap_min_mm:.3f} mm) | {'PASS' if cr.passed else 'CHECK'}"
        )
    if mode == "multilayer":
        dir_txt = (
            "darker tones stand higher" if height_dir == "dark_raised" else "lighter tones stand higher"
        )
        info_lines.append(
            f"Height tiers: {n_layers_req} requested (2-6) | height_direction={height_dir} ({dir_txt}) | "
            "3D/2D previews are colour-coded per Z tier (STL unchanged)"
        )
    if backing_t > 0.0 and mode in ("silhouette", "multilayer"):
        info_lines.append(
            f"Backing plate: ON ({backing_t:.2f} mm thick, {backing_m:.2f} mm margin"
            f"{', + hanging loop' if add_loop else ''})"
        )
    if smooth_px > 0.0 or speckle_mm2 > 0.0 or contours.filtered_speckles_total > 0:
        info_lines.append(
            f"Mask cleanup: smooth={smooth_px:.1f} px | speckle filter (< {speckle_mm2:.2f} mm^2): "
            f"filtered {contours.filtered_speckles_outer} outer fragment(s) and "
            f"{contours.filtered_speckles_holes} micro-hole(s) (total {contours.filtered_speckles_total})"
        )
    info_lines.append(f"Wall check: {wall_report.message}")
    info_lines.append(f"silent_drops: {silent_drops} | dropped_components: {dropped_components}")
    if warnings:
        info_lines.append("Warnings:")
        for w in warnings:
            info_lines.append(f"  - {w}")
    info_text = "\n".join(info_lines)

    hist_folder: Optional[str] = None
    if save_history:
        try:
            root = Path(history_root) if history_root else history.output_root()
            run = history.Run(root, name=f"2d-{mode}-{run_name}", kind="extrude2d")
            run.save_inputs([image.convert("RGBA")])
            with Image.open(contour_png) as prev_im:
                run.save_processed([prev_im.copy()])
            for k, src_path in files.items():
                if os.path.isfile(src_path):
                    dst = run.folder / os.path.basename(src_path)
                    if os.path.abspath(src_path) != os.path.abspath(dst):
                        shutil.copy2(src_path, dst)
                    run.meta["files"][k] = dst.name
            run.finish(
                status="done",
                settings=manifest["parameters"],
                info=info_text,
                extra={
                    "pipeline": "extrude2d",
                    "stages": stages,
                    "silent_drops": silent_drops,
                    "filtered_speckles_outer": contours.filtered_speckles_outer,
                    "filtered_speckles_holes": contours.filtered_speckles_holes,
                    "filtered_speckles_total": contours.filtered_speckles_total,
                    "clearance_report": manifest["clearance_report"],
                    "bbox_parity": bbox_checks,
                },
            )
            hist_folder = str(run.folder)
        except Exception as exc:
            warnings.append(f"History save skipped: {exc}")

    return Extrude2DResult(
        mode=mode,
        output_dir=str(out_dir),
        files=files,
        contour_preview_path=contour_png,
        preview_glb_path=preview_glb,
        manifest_path=manifest_path,
        manifest=manifest,
        info_text=info_text,
        warnings=warnings,
        silent_drops=silent_drops,
        history_folder=hist_folder,
    )
