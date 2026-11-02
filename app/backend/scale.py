"""
Known scale: make the exports real-world millimetres.

Two modes (setting ``scale_mode``):

measure    (default, most accurate) the user measured the real object: one
           dimension in mm on an axis of the Z-up print frame (Height Z by
           default, Width X, Depth Y or Longest side). The mesh is scaled
           uniformly so that dimension matches (exporter.scale_factor).

turntable  the photo shows the object standing on a round turntable of known
           diameter. Background removal strips the turntable from the mesh,
           so it is measured in the ORIGINAL photo instead:

           1. detect_turntable(): the turntable rim is an ellipse in the
              photo. Canny edges (the object's own edges masked out), an
              ellipse fit per edge contour (OpenCV fitEllipse), each candidate
              scored by how much of its outline lies on edges; the object's
              base must sit on the disc. Major axis (pixels) = the diameter.
           2. measure_photo(): mm per pixel = diameter / major axis; the
              object's width and height come from its mask bounding box.
              The disc looks squashed by the viewing angle (minor / major =
              sin(elevation)), which also foreshortens the object's height,
              so the height is divided by cos(elevation) when the camera is
              not too high (<= 45 degrees); above that only the width is
              trusted.
           3. resolve(): several photos / video frames -> the median. The
              estimated height sets the mesh height (Z). If a known height is
              entered too, that sets the scale and the turntable estimate is a
              cross-check (warning beyond CROSS_CHECK_TOLERANCE).

           The estimate is approximate (typically within a few percent for a
           clear rim at a low camera angle). Without a detected disc the
           user is asked for a manual measurement (ScaleError).

Everything here is CPU-only numpy / OpenCV; no TRELLIS, no GPU.
"""

import math
from dataclasses import dataclass, field
from statistics import median
from typing import List, Optional, Sequence

import numpy as np

SCALE_MODES = {"measure": "Measure object", "turntable": "Turntable reference"}
DEFAULT_SCALE_MODE = "measure"
DEFAULT_SIZE_AXIS = "z"  # Height is the default axis in Measure object mode
CROSS_CHECK_TOLERANCE = 0.05
MAX_HEIGHT_CORRECTION_DEG = 45.0   # above this camera elevation the height is not estimated
DETECT_MAX_SIDE = 800              # photos are measured at most this large (speed)


class ScaleError(ValueError):
    """The scale cannot be worked out (shown to the user as is)."""


def check_scale_mode(mode) -> str:
    mode = (mode or DEFAULT_SCALE_MODE).strip().lower()
    if mode not in SCALE_MODES:
        raise ValueError(f"Unknown scale mode '{mode}'. Use one of: {', '.join(SCALE_MODES)}")
    return mode


# ------------------------------------------------------------------ detection

def _ellipse_points(cx, cy, w, h, angle_deg, n=180) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = w / 2.0, h / 2.0
    phi = np.deg2rad(angle_deg)
    x = cx + a * np.cos(t) * np.cos(phi) - b * np.sin(t) * np.sin(phi)
    y = cy + a * np.cos(t) * np.sin(phi) + b * np.sin(t) * np.cos(phi)
    return np.stack([x, y], axis=1)


def _major_direction(w, h, angle_deg) -> float:
    """Direction of the major axis in degrees, folded into [-90, 90)."""
    d = angle_deg if w >= h else angle_deg + 90.0
    return (d + 90.0) % 180.0 - 90.0


def _mask_bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def detect_turntable(rgb: np.ndarray, object_mask: Optional[np.ndarray] = None,
                     min_major_frac: float = 0.2, min_support: float = 0.6) -> Optional[dict]:
    """Find the turntable rim (largest well-supported ellipse) in an RGB photo.

    rgb: HxWx3 uint8 (the original photo, background included).
    object_mask: optional HxW bool / uint8 (object = True / >= 128) at the
    same size; its edges are ignored and the disc must lie under the object.
    Returns {cx, cy, major, minor, angle, support, ratio} in photo pixels,
    or None if no disc is found.
    """
    import cv2

    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        rgb = np.dstack([rgb] * 3)
    H, W = rgb.shape[:2]
    s = min(1.0, DETECT_MAX_SIDE / max(H, W))
    small = cv2.resize(rgb[..., :3], (max(1, round(W * s)), max(1, round(H * s))),
                       interpolation=cv2.INTER_AREA) if s < 1 else rgb[..., :3].copy()
    h, w = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(small), cv2.COLOR_RGB2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 30, 90)

    mask = None
    if object_mask is not None:
        m = np.asarray(object_mask)
        m = (m >= 128) if m.dtype != bool else m
        if m.shape != (H, W):
            raise ValueError("object_mask must have the photo's size")
        mask = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if not mask.any():
            mask = None
    excl = None
    if mask is not None:
        excl = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        edges[excl] = 0
    obox = _mask_bbox(mask) if mask is not None else None

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours = sorted((c for c in contours if len(c) >= 30), key=len, reverse=True)[:25]
    if not contours:
        return None
    cands = [cv2.fitEllipse(c) for c in contours]
    for k in (2, 3, 4):  # an occluded rim breaks into several arcs
        if len(contours) >= k:
            cands.append(cv2.fitEllipse(np.concatenate(contours[:k])))
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)

    best, best_score = None, 0.0
    for (cx, cy), (ew, eh), ang in cands:
        major, minor = max(ew, eh), min(ew, eh)
        if not (np.isfinite(major) and np.isfinite(minor)) or minor <= 0:
            continue
        if major < min_major_frac * max(h, w) or major > 1.5 * w:
            continue
        ratio = minor / major
        if ratio < 0.08:
            continue
        if ratio < 0.85 and abs(_major_direction(ew, eh, ang)) > 20:
            continue  # a turntable seen from the side is a horizontal ellipse
        if obox is not None:
            x0, y0, x1, y1 = obox
            if not (cy - minor / 2 - 3 <= y1 <= cy + minor / 2 + 3):
                continue  # the object's base must stand on the disc
            if not (cx - major / 2 <= (x0 + x1) / 2 <= cx + major / 2):
                continue
        pts = _ellipse_points(cx, cy, ew, eh, ang)
        xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        vis = inside.copy()
        if excl is not None:
            vis[inside] &= ~excl[yi[inside], xi[inside]]
        frac = vis.mean()
        if frac < 0.35:
            continue
        support = float((dist[yi[vis], xi[vis]] <= 2.0).mean())
        if support < min_support:
            continue
        score = support * frac * major
        if score > best_score:
            best_score = score
            best = dict(cx=cx / s, cy=cy / s, major=major / s, minor=minor / s, angle=float(ang),
                        support=round(support, 3), ratio=round(ratio, 4))
    return best


# ------------------------------------------------------------------ measuring

@dataclass
class PhotoMeasure:
    """Pixel measurements of one photo (independent of the diameter)."""
    major_px: float
    minor_px: float
    width_px: float
    height_px: float

    @property
    def elevation_deg(self) -> float:
        return math.degrees(math.asin(min(1.0, self.minor_px / self.major_px)))

    def estimate(self, diameter_mm: float) -> dict:
        mpp = float(diameter_mm) / self.major_px
        elev = self.elevation_deg
        height_raw = self.height_px * mpp
        corrected = elev <= MAX_HEIGHT_CORRECTION_DEG
        height = height_raw / math.cos(math.radians(elev)) if corrected else None
        return dict(mm_per_px=mpp, width_mm=self.width_px * mpp, height_mm=height,
                    height_uncorrected_mm=height_raw, elevation_deg=elev)

    def to_dict(self) -> dict:
        return dict(major_px=round(self.major_px, 2), minor_px=round(self.minor_px, 2),
                    width_px=self.width_px, height_px=self.height_px)


def measure_photo(rgb: np.ndarray, object_mask: np.ndarray) -> Optional[PhotoMeasure]:
    """Turntable + object pixel sizes for one original photo, or None (no disc)."""
    m = np.asarray(object_mask)
    m = (m >= 128) if m.dtype != bool else m
    box = _mask_bbox(m)
    if box is None:
        return None
    disc = detect_turntable(rgb, m)
    if disc is None:
        return None
    x0, y0, x1, y1 = box
    return PhotoMeasure(disc["major"], disc["minor"], float(x1 - x0 + 1), float(y1 - y0 + 1))


# ------------------------------------------------------------------ deciding the scale

@dataclass
class ScalePlan:
    """What the exporter gets (target_size_mm on size_axis) and what the user is told."""
    target_size_mm: float
    size_axis: str
    lines: List[str] = field(default_factory=list)
    warning: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(self.lines + ([self.warning] if self.warning else []))


AXIS_WORDS = {"z": "Height", "x": "Width", "y": "Depth", "longest": "Longest side"}


def turntable_estimate(measures: Sequence[Optional[PhotoMeasure]], diameter_mm: float) -> Optional[dict]:
    """Median estimate over the photos with a detected disc (None if none)."""
    ests = [m.estimate(diameter_mm) for m in measures if m is not None]
    if not ests:
        return None
    heights = [e["height_mm"] for e in ests if e["height_mm"] is not None]
    return dict(
        photos=len(ests), of=len(measures),
        width_mm=median(e["width_mm"] for e in ests),
        height_mm=median(heights) if heights else None,
        elevation_deg=median(e["elevation_deg"] for e in ests),
        mm_per_px=median(e["mm_per_px"] for e in ests),
    )


def resolve(scale_mode: str, target_size_mm, size_axis: str = DEFAULT_SIZE_AXIS, turntable_mm=0,
            known_height_mm=0, measures: Sequence[Optional[PhotoMeasure]] = ()) -> ScalePlan:
    """Settings (+ turntable measurements) -> ScalePlan; ScaleError if impossible.

    measure:   target_size_mm on size_axis (0 = keep the raw TRELLIS size).
    turntable: turntable_mm > 0 needed. known_height_mm > 0 sets the scale
               (Height Z) and the turntable estimate is only compared with it;
               otherwise the estimated height sets the scale.
    """
    mode = check_scale_mode(scale_mode)
    if mode == "measure":
        t = float(target_size_mm or 0)
        axis = (size_axis or DEFAULT_SIZE_AXIS).lower()
        lines = ([f"Scale: {AXIS_WORDS.get(axis, axis)} = {t:g} mm (measured)"] if t > 0
                 else ["Scale: raw TRELLIS size (no measurement entered)"])
        return ScalePlan(t, axis, lines, meta=dict(mode=mode, axis=axis, target_mm=t))

    d = float(turntable_mm or 0)
    known = float(known_height_mm or 0)
    if d <= 0:
        if known > 0:
            return ScalePlan(known, "z", [f"Scale: Height = {known:g} mm (known height; no turntable diameter)"],
                             meta=dict(mode=mode, known_height_mm=known))
        raise ScaleError("Turntable reference: enter the turntable diameter in mm (or switch to "
                         "'Measure object' and enter the object's height).")
    est = turntable_estimate(list(measures), d)
    meta = dict(mode=mode, turntable_mm=d, known_height_mm=known or None,
                measures=[m.to_dict() if m else None for m in measures], estimate=est)
    if est is None:
        if known > 0:
            return ScalePlan(known, "z", [f"Scale: Height = {known:g} mm (known height)"],
                             warning="Turntable not detected in the photo(s), so no cross-check was possible.",
                             meta=meta)
        raise ScaleError(
            "No turntable found in the photo(s): the round disc under the object must be visible with a clear "
            "rim. Measure the object instead: switch Scale to 'Measure object' and enter its height in mm "
            "(or enter a known height here).")
    used = f"{est['photos']} of {est['of']} photo(s)" if est["of"] > 1 else "the photo"
    est_line = (f"Turntable estimate ({used}, median, camera about {est['elevation_deg']:.0f} deg above the disc): "
                f"width ~{est['width_mm']:.1f} mm"
                + (f", height ~{est['height_mm']:.1f} mm" if est["height_mm"] is not None else
                   ", height not estimated (camera too high)"))
    note = "Approximate: usually within a few percent; measure the object for exact sizes."
    if known > 0:
        plan = ScalePlan(known, "z", [f"Scale: Height = {known:g} mm (known height)", est_line], meta=meta)
        if est["height_mm"] is not None:
            diff = (est["height_mm"] - known) / known
            meta["cross_check_diff"] = round(diff, 4)
            plan.lines.append(f"Cross-check: turntable estimate differs by {diff * 100:+.1f}% from the known height.")
            if abs(diff) > CROSS_CHECK_TOLERANCE:
                plan.warning = (f"WARNING: the turntable estimate ({est['height_mm']:.1f} mm) and the known height "
                                f"({known:g} mm) differ by more than {CROSS_CHECK_TOLERANCE * 100:.0f}%: check the "
                                "diameter, the measurement, or that the whole disc rim is visible.")
        return plan
    if est["height_mm"] is None:
        raise ScaleError("Turntable found, but the camera looks down too steeply to estimate the height. Use a "
                         "lower camera angle, or enter the object's height in mm.")
    return ScalePlan(round(est["height_mm"], 2), "z",
                     [f"Scale: Height = {est['height_mm']:.1f} mm (turntable estimate)", est_line, note], meta=meta)


def bbox_text(extents_mm, scaled: bool = True) -> str:
    x, y, z = (float(v) for v in extents_mm)
    unit = "mm" if scaled else "raw units"
    return f"Real-world size: width {x:.1f} x depth {y:.1f} x height {z:.1f} {unit}"
