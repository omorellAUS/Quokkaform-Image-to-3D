"""
CAD-friendly quad OBJ for Fusion 360 (Mesh > Convert to T-Spline / BRep).

Fusion's T-spline conversion wants a clean, closed, all-quad (or nearly
all-quad) manifold mesh with an even edge length and a modest face count.
The print mesh (Z-up, mm, Known scale applied) is turned into one:

1. prepare():     weld vertices by position, drop degenerate / duplicate
                  faces and tiny loose parts, close small holes (trimesh)
                  so the field-aligned remesher sees a closed surface.
2. Instant Meshes (Jakob et al. 2015, BSD-3-Clause) via
                  pynanoinstantmeshes (BSD): field-aligned remesh to about
                  target/4 faces, then one regular subdivision -> pure quads
                  with even edge lengths. The request is corrected and
                  re-run (up to 3 times) if the count is off by > 8 %.
3. clean_polys(): collapse repeated corners (quads that degenerated into
                  triangles), drop faces with < 3 distinct corners or zero
                  area, merge coincident vertices, remove faces on
                  non-manifold edges (> 2 faces) and close what is left
                  open: a 3/4-edge hole becomes one face, a longer one quads
                  around a new centre vertex (one triangle if the loop is
                  odd), so the result is watertight and nearly all quads.
4. analyse():     quad ratio, boundary / non-manifold edge counts,
                  degenerate faces -> shown in Export info.

The target quad count is 200-100,000 (clamped, check_quad_target). No GPL
code: MeshFix (pymeshfix, GPL) is deliberately not used here.
"""

import contextlib
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh

QUAD_MIN = 200
QUAD_MAX = 100_000
QUAD_PRESETS = (1000, 5000, 20000, 50000, 100000)
DEFAULT_QUADS = 20_000
COUNT_TOLERANCE = 0.08     # re-run Instant Meshes when further off than this
FEATURE_MAX_QUADS = 30_000  # feature-aligned patch remesh up to this count, uniform above
FEATURE_FACES = 40_000      # the patch remesh / segmentation works on at most ~this many triangles


def check_quad_target(n) -> int:
    """Target quad count as an int, clamped to QUAD_MIN..QUAD_MAX."""
    try:
        v = int(round(float(n)))
    except (TypeError, ValueError):
        v = DEFAULT_QUADS
    return int(min(QUAD_MAX, max(QUAD_MIN, v)))


@contextlib.contextmanager
def _quiet_stdout():
    """Instant Meshes prints its progress straight to file descriptor 1."""
    try:
        sys.stdout.flush()
        saved = os.dup(1)
    except (OSError, ValueError):
        yield
        return
    try:
        with open(os.devnull, "w") as null:
            os.dup2(null.fileno(), 1)
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


# ------------------------------------------------------------------ 1. input

def prepare(mesh: trimesh.Trimesh, min_part_fraction: float = 0.01) -> trimesh.Trimesh:
    """Welded, closed-as-far-as-possible triangle mesh for the remesher."""
    m = trimesh.Trimesh(np.asarray(mesh.vertices, float).copy(), np.asarray(mesh.faces).copy(), process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        keep = [p for p in parts if len(p.faces) >= min_part_fraction * len(m.faces)] or [max(parts, key=lambda p: len(p.faces))]
        m = trimesh.util.concatenate(keep)
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    from .cad_rebuild import fix_normals_fast
    fix_normals_fast(m)
    return m


# ------------------------------------------------------------------ 3. clean-up

def _dedupe_corners(face) -> List[int]:
    idx: List[int] = []
    for i in face:
        i = int(i)
        if i not in idx:
            idx.append(i)
    return idx


def _edges(poly: Sequence[int]):
    return [(min(a, b), max(a, b)) for a, b in zip(poly, list(poly[1:]) + [poly[0]])]


def _poly_area(verts: np.ndarray, poly: Sequence[int]) -> float:
    p = verts[list(poly)]
    c = p.mean(axis=0)
    return float(sum(np.linalg.norm(np.cross(p[i] - c, p[(i + 1) % len(p)] - c)) for i in range(len(p))) / 2)


def _areas(verts: np.ndarray, polys: List[List[int]]) -> np.ndarray:
    """_poly_area for many polygons at once (grouped by corner count)."""
    out = np.zeros(len(polys))
    by_len = defaultdict(list)
    for i, p in enumerate(polys):
        by_len[len(p)].append(i)
    for n, idx in by_len.items():
        if n == 0:
            continue
        P = verts[np.asarray([polys[i] for i in idx], np.int64)]
        c = P.mean(axis=1, keepdims=True)
        a = P - c
        b = np.roll(P, -1, axis=1) - c
        out[idx] = np.linalg.norm(np.cross(a, b), axis=2).sum(axis=1) / 2
    return out


def _boundary_loops(polys: List[List[int]]) -> List[List[int]]:
    """Closed loops of directed boundary edges (each used by one face)."""
    count: Dict[Tuple[int, int], int] = defaultdict(int)
    for p in polys:
        for e in _edges(p):
            count[e] += 1
    nxt: Dict[int, List[int]] = defaultdict(list)
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            if count[(min(a, b), max(a, b))] == 1:
                nxt[b].append(a)  # reversed: the hole is walked opposite to the faces
    loops, used = [], set()
    for start in list(nxt):
        for first in list(nxt[start]):
            if (start, first) in used:
                continue
            loop, cur, prev = [start], first, start
            used.add((start, first))
            ok = True
            while cur != start:
                loop.append(cur)
                cands = [n for n in nxt.get(cur, []) if (cur, n) not in used]
                if not cands or len(loop) > 100000:
                    ok = False
                    break
                prev, cur = cur, cands[0]
                used.add((prev, cur))
            if ok:
                loops.extend(_simple_loops(loop))
    # leftovers (faces with flipped winding around the hole): walk undirected
    left = {(min(u, w), max(u, w)) for u, outs in nxt.items() for w in outs if (u, w) not in used}
    adj: Dict[int, List[int]] = defaultdict(list)
    for a, b in left:
        adj[a].append(b)
        adj[b].append(a)
    while left:
        a, b = next(iter(left))
        left.discard((a, b))
        loop, prev, cur = [a], a, b
        ok = True
        while cur != a:
            loop.append(cur)
            cands = [n for n in adj[cur] if (min(cur, n), max(cur, n)) in left]
            if not cands or len(loop) > 100000:
                ok = False
                break
            nxt_v = cands[0]
            left.discard((min(cur, nxt_v), max(cur, nxt_v)))
            prev, cur = cur, nxt_v
        if ok:
            loops.extend(_simple_loops(loop))
    return loops


def _simple_loops(loop: List[int]) -> List[List[int]]:
    """Split a loop that passes a vertex twice (a pinched hole) into simple loops."""
    out, stack, pos = [], [], {}
    for v in loop:
        if v in pos:
            i = pos[v]
            sub = stack[i:]
            for u in sub[1:]:
                pos.pop(u, None)
            stack = stack[:i + 1]
            if len(sub) >= 3:
                out.append(sub)
        else:
            pos[v] = len(stack)
            stack.append(v)
    if len(stack) >= 3:
        out.append(stack)
    return out



def _drop_nonmanifold(polys: List[List[int]]) -> List[List[int]]:
    for _ in range(3):
        count: Dict[Tuple[int, int], int] = defaultdict(int)
        for p in polys:
            for e in _edges(p):
                count[e] += 1
        bad = {e for e, c in count.items() if c > 2}
        if not bad:
            break
        polys = [p for p in polys if not any(e in bad for e in _edges(p))]
    return polys

def clean_polys(verts: np.ndarray, faces: np.ndarray, merge_tol: float = 1e-6) -> Tuple[np.ndarray, List[List[int]]]:
    """Instant Meshes output -> (vertices, polygons) manifold and closed (see module doc)."""
    verts = np.asarray(verts, dtype=np.float64)
    # merge coincident vertices
    scale = max(float(np.ptp(verts, axis=0).max()), 1e-9)
    keys = np.round(verts / (scale * merge_tol)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    verts = verts[first]
    cand = []
    seen = set()
    for f in np.asarray(faces):
        p = _dedupe_corners(inverse[np.asarray(f, dtype=np.int64)])
        if len(p) < 3:
            continue
        key = tuple(sorted(p))
        if key in seen:
            continue
        seen.add(key)
        cand.append(p)
    area = _areas(verts, cand) if cand else np.zeros(0)
    polys = [p for p, a in zip(cand, area) if a > 1e-12 * scale * scale]
    # faces on non-manifold edges go, then the holes are closed; repeated in
    # case a pinched hole (a loop that touches itself) made a new bad edge
    extra_verts: list = []
    for _round in range(6):
        polys = _drop_nonmanifold(polys)
        loops = _boundary_loops(polys)
        if not loops:
            break
        for loop in loops:
            if len(loop) in (3, 4):
                polys.append(list(loop))
            else:  # quads around a centre vertex (one triangle closes an odd loop)
                c = len(verts) + len(extra_verts)
                allv = verts if not extra_verts else np.vstack([verts, np.asarray(extra_verts)])
                extra_verts.append(allv[loop].mean(axis=0))
                n = len(loop)
                for i in range(0, n - 1, 2):
                    polys.append([loop[i], loop[i + 1], loop[(i + 2) % n], c])
                if n % 2:
                    polys.append([loop[n - 1], loop[0], c])
        polys = [p for p in polys if len(set(p)) == len(p)]
    if extra_verts:
        verts = np.vstack([verts, np.asarray(extra_verts)])
    # drop unreferenced vertices
    used = sorted({i for p in polys for i in p})
    remap = {old: new for new, old in enumerate(used)}
    return verts[used], [[remap[i] for i in p] for p in polys]


# ------------------------------------------------------------------ 4. checks

def analyse(verts: np.ndarray, polys: List[List[int]]) -> dict:
    count: Dict[Tuple[int, int], int] = defaultdict(int)
    for p in polys:
        for e in _edges(p):
            count[e] += 1
    quads = sum(1 for p in polys if len(p) == 4)
    tris = sum(1 for p in polys if len(p) == 3)
    area = _areas(np.asarray(verts, float), polys) if polys else np.zeros(0)
    degenerate = int(sum(1 for p, a in zip(polys, area) if len(set(p)) < 3 or a <= 0))
    boundary = sum(1 for c in count.values() if c == 1)
    nonmanifold = sum(1 for c in count.values() if c > 2)
    n = max(len(polys), 1)
    if count:
        E = np.asarray(list(count.keys()), np.int64)
        lengths = np.linalg.norm(np.asarray(verts)[E[:, 0]] - np.asarray(verts)[E[:, 1]], axis=1)
    else:
        lengths = np.zeros(1)
    return dict(faces=len(polys), quads=quads, triangles=tris, other=len(polys) - quads - tris,
                quad_ratio=quads / n, boundary_edges=boundary, nonmanifold_edges=nonmanifold,
                degenerate=degenerate, watertight=boundary == 0 and nonmanifold == 0,
                edge_cv=float(lengths.std() / max(lengths.mean(), 1e-12)))


# ------------------------------------------------------------------ 2. remesh

def _remesh(m: trimesh.Trimesh, request: int, crease: float = 0.0):
    import pynanoinstantmeshes as pim

    with _quiet_stdout():
        v, f = pim.remesh(np.ascontiguousarray(m.vertices, dtype=np.float32),
                          np.ascontiguousarray(m.faces, dtype=np.uint32),
                          vertex_count=-1, face_count=max(int(request), 4), creaseAngle=float(crease or 0.0),
                          deterministic=True)
    return np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)


def _uniform(m: trimesh.Trimesh, target: int, tries: int, crease: float = 0.0):
    request = max(int(np.ceil(target / 4.0)), 4)  # Instant Meshes subdivides each face into 4 quads
    best = None
    for _ in range(tries):
        v, f = _remesh(m, request, crease)
        v, polys = clean_polys(v, f)
        rep = analyse(v, polys)
        off = rep["faces"] / target - 1
        if best is None or (not rep["watertight"], abs(off)) < (not best[2]["watertight"],
                                                                abs(best[2]["faces"] / target - 1)):
            best = (v, polys, rep)
        if abs(off) <= COUNT_TOLERANCE and rep["watertight"]:
            break
        request = max(4, int(round(request / (1 + off))))
    # thin parts (claws, spike tips) can be pinched off by the remesher and are then
    # dropped as loose bits; the lattice shifts with the count, so a few nearby counts
    # are tried and the one that keeps the most in one piece wins (Godzilla 20k:
    # 70 -> 6 quads lost)
    from . import cad_rebuild as cr

    def lost(polys):
        sz = np.bincount(cr.components(polys))
        return int(sz.sum() - sz.max())

    if best[2]["watertight"] and not os.environ.get("QF_NO_RETRY_PINCH"):
        best_lost = lost(best[1])
        req0 = max(int(np.ceil(target / 4.0)), 4)
        for fac in (0.98, 1.02, 0.96, 1.04):
            if best_lost == 0:
                break
            v, f = _remesh(m, max(4, int(round(req0 * fac))), crease)
            v, polys = clean_polys(v, f)
            rep = analyse(v, polys)
            if not rep["watertight"] or abs(rep["faces"] / target - 1) > COUNT_TOLERANCE:
                continue
            ls = lost(polys)
            if ls < best_lost:
                best, best_lost = (v, polys, rep), ls
    return best


def _groups_by_nearest(m, v, polys, labels, names) -> List[str]:
    """Group name per polygon from the closest face of the segmented input mesh."""
    from scipy.spatial import cKDTree

    cent = np.array([v[p].mean(axis=0) for p in polys])
    _, idx = cKDTree(m.triangles_center).query(cent)
    return [names[int(labels[i])] for i in idx]


def prepare_closed(mesh: trimesh.Trimesh, target: int):
    """(closed manifold mesh for the remesher, SurfaceDistance to the original surface, info).

    A raw TRELLIS mesh (holes, non-manifold or flipped faces, inner shells, specks) is
    rebuilt watertight first (cad_rebuild.rebuild); a mesh that already is one clean
    closed surface is only welded."""
    from . import cad_rebuild as cr

    m = prepare(mesh)
    h = float(np.sqrt(max(m.area, 1e-12) / max(int(target), 1)))
    if cr.needs_rebuild(m) or len(m.split(only_watertight=False)) > 1:
        src = _weld_only(mesh)
        try:
            rb, info = cr.rebuild(src, h, target_quads=target)
            if rb.is_watertight and len(rb.faces):
                sd = rb.metadata.pop("surface")
                info["rebuilt"] = True
                return rb, sd, info
            err = "rebuild was not closed"
        except Exception as e:  # MemoryError included: the plain clean-up still works
            err = f"{type(e).__name__}: {e}"
        sd = cr.SurfaceDistance(cr.smooth_surface(m, target), max_edge=max(h, 1e-9))
        return m, sd, dict(rebuilt=False, error=err)
    sd = cr.SurfaceDistance(cr.smooth_surface(m, target), max_edge=max(h, 1e-9))
    return m, sd, dict(rebuilt=False)


def _weld_only(mesh: trimesh.Trimesh, min_part_fraction: float = 0.002) -> trimesh.Trimesh:
    m = trimesh.Trimesh(np.asarray(mesh.vertices, float).copy(), np.asarray(mesh.faces).copy(), process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    return m


ADAPT_ROUNDS = int(os.environ.get("QF_ADAPT_ROUNDS", 8))      # curvature-adaptive vertex placement in the uniform remesh
ADAPT_RATIO = float(os.environ.get("QF_ADAPT_RATIO", 3.0))     # neighbour weight on the most detailed areas vs smooth ones


def _fit(v, polys, sd, h, relax=True, groups=None, density=None):
    """Quad vertices back onto the original surface (detail), tangential relaxation;
    with density: more quads on detailed areas first (cad_rebuild.fit_to_surface)."""
    from . import cad_rebuild as cr

    rounds = 0 if (density is None or os.environ.get("QF_NO_ADAPT")) else ADAPT_ROUNDS
    try:
        v2, fit = cr.fit_to_surface(v, polys, sd, max_move=1.5 * h, relax_rounds=(1 if rounds else 3) if relax else 0,
                                    density=density, adapt_rounds=rounds, adapt_ratio=ADAPT_RATIO)
        return v2, polys, fit
    except Exception as e:
        return v, polys, dict(error=str(e))


def _orient(v, polys, groups, h=None):
    """Drop slivers the remesher pinched off (closed bits of a few faces with no volume,
    e.g. the tip of a part thinner than the quads), then consistent outward winding."""
    from . import cad_rebuild as cr

    comp = cr.components(polys)
    sizes = np.bincount(comp)
    if len(sizes) > 1:
        tri, owner = [], []
        for i, p in enumerate(polys):
            for k in range(1, len(p) - 1):
                tri.append((p[0], p[k], p[k + 1]))
                owner.append(i)
        T = v[np.asarray(tri, np.int64)]
        tv = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6.0
        vol = np.bincount(comp[np.asarray(owner)], weights=tv, minlength=len(sizes))
        hh = float(h) if h else float(np.sqrt(_areas(v, polys).mean()))
        small = (sizes < max(8, 0.005 * len(polys))) | (np.abs(vol) < 2.0 * hh ** 3)
        small[np.argmax(sizes)] = False
        if small.any():
            keep = ~small[comp]
            polys = [p for p, k in zip(polys, keep) if k]
            if groups is not None:
                groups = [g for g, k in zip(groups, keep) if k]
    out, _ = cr.orient_polys(v, polys)
    return out, groups


def _crease(align, fa):
    """Instant Meshes crease angle: with 'Align quads to features' the orientation field
    follows the sharp edges (dihedral above the feature angle) in the uniform remesh too."""
    if os.environ.get("QF_NO_CREASE"):
        return 0.0
    return float(fa) if align else 0.0


BBOX_PARITY_MIN_RATIO = 0.85  # X, Y, and Z extents must each retain >= 85% of input (catches height/body clipping)


def check_bbox_parity(src_extents, out_extents, min_ratio: float = BBOX_PARITY_MIN_RATIO,
                      min_axis_mm: float = 1e-3) -> dict:
    """Explicit 3-axis bounding-box parity check (X, Y, Z independently, not just longest side)."""
    src = np.asarray(src_extents, dtype=np.float64)
    out = np.asarray(out_extents, dtype=np.float64)
    ratios = {}
    failed = []
    for ax, s, o in zip(("x", "y", "z"), src, out):
        if s > min_axis_mm:
            r = float(o / s)
            ratios[ax] = r
            if r < min_ratio:
                failed.append(f"{ax}={o:.2f}/{s:.2f} mm ({r:.1%})")
        else:
            ratios[ax] = 1.0
    min_r = min(ratios.values()) if ratios else 1.0
    return {
        "ok": len(failed) == 0,
        "ratios": ratios,
        "min_ratio": float(min_r),
        "src_extents": [float(x) for x in src],
        "out_extents": [float(x) for x in out],
        "failed_axes": failed,
    }


def _compact(v, polys):
    used = sorted({i for p in polys for i in p})
    if len(used) == len(v):
        return v, polys
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(v)[used], [[int(remap[i]) for i in p] for p in polys]


def cad_quad_mesh(mesh: trimesh.Trimesh, target_quads: int = DEFAULT_QUADS, tries: int = 3,
                  align: bool = True, feature_angle: float = None, group_flat: bool = True,
                  flat_angle: float = None, adaptive: bool = True, return_source: bool = False):
    """Print mesh (Z-up, mm) -> (vertices, polygons, report) for the CAD OBJ.

    align / group_flat: feature-aligned patch remesh (cad_features): quad edges on the
    creases and flat-region borders, flat faces as groups, adaptive density. If that
    cannot be built the uniform Instant Meshes remesh is used (groups then come from the
    nearest segmented face). rep["groups"] = group name per polygon (or None).
    return_source: also return the prepared input mesh, moved like the output (for the
    NURBS fit and deviation checks)."""
    from . import cad_features as cf

    from . import cad_rebuild as cr

    target = check_quad_target(target_quads)
    fa = cf.check_angle(feature_angle, cf.FEATURE_ANGLE, 5.0, 90.0)
    fl = cf.check_angle(flat_angle, cf.FLAT_ANGLE, 0.5, 30.0)
    m, sd, rinfo = prepare_closed(mesh, target)
    src_ext = np.asarray(m.extents, dtype=np.float64)
    h = float(np.sqrt(m.area / target))
    groups = None
    feat = dict(mode="uniform", align=bool(align), group_flat=bool(group_flat), feature_angle=fa if align else None,
                flat_angle=fl if group_flat else None, adaptive=False, note="", rebuild=rinfo)
    fitted = False
    mf = m
    if align or group_flat:
        mf = m.metadata.get("coarse") if isinstance(m.metadata.get("coarse"), trimesh.Trimesh) else None
        if mf is None or len(mf.faces) < 2 * target:
            mf = cr.decimate_closed(m, max(FEATURE_FACES, 2 * target))
    if align or group_flat:
        try:
            if target > FEATURE_MAX_QUADS:
                raise cf.FeatureError(f"feature-aligned quads go up to {FEATURE_MAX_QUADS:,}, asked for {target:,}; "
                                      f"set {FEATURE_MAX_QUADS:,} or fewer for edge-aligned quads")
            with _quiet_stdout():
                v, polys, groups, info = cf.feature_remesh(mf, target, align, fa, group_flat, fl, adaptive)
            feat_ext = v.max(axis=0) - v.min(axis=0) if len(v) else np.zeros(3)
            bp_feat = check_bbox_parity(src_ext, feat_ext)
            if not bp_feat["ok"]:
                raise cf.FeatureError(f"3-axis bounding-box parity failed ({', '.join(bp_feat['failed_axes'])})")
            rep = analyse(v, polys)
            feat.update(mode="feature", adaptive=bool(info["adaptive"]), crease_edges=int(info["crease_edges"]))
        except Exception as e:  # FeatureError or anything unexpected: never lose the export
            v, polys, rep = _uniform(m, target, tries, crease=_crease(align, fa))
            v, polys, fit = _fit(v, polys, sd, h, relax=True,
                                 density=cr.detail_density(m, h) if adaptive else None)
            fitted = True
            feat["note"] = f"feature-aligned remesh not possible ({e}); uniform quads used"
            try:
                labels, kinds, _ = cf.segment(mf, float(np.sqrt(mf.area / target)), align, fa, group_flat, fl)
                names = cf._group_names(kinds, np.bincount(labels, weights=mf.area_faces, minlength=len(kinds)))
                groups = _groups_by_nearest(mf, v, polys, labels, names)
            except Exception:
                groups = None
    else:
        v, polys, rep = _uniform(m, target, tries, crease=_crease(align, fa))
    if not fitted:
        # feature mode keeps its crease samples (already on the surface): projection only
        v, polys, fit = _fit(v, polys, sd, h, relax=feat["mode"] != "feature", groups=groups,
                             density=cr.detail_density(m, h) if (adaptive and feat["mode"] != "feature") else None)
    polys, groups = _orient(v, polys, groups, h)
    if feat["mode"] != "feature":  # feature quads sit on crease samples: leave them
        v, feat["folds_left"] = _unfold(v, polys, sd)
    polys, groups = _remove_doublets(v, polys, groups, max_angle=40.0 if feat["mode"] == "feature" else 180.0)
    v, polys = _split_pinched(v, polys)
    v, polys = _compact(v, polys)
    rep = analyse(v, polys)
    rep["fit"] = fit
    # back on the plate (remeshing moves the surface slightly)
    lo, hi = v.min(axis=0), v.max(axis=0)
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    v = v - shift
    rep["shift"] = [float(x) for x in shift]
    rep["target"] = target
    try:
        rep["requested"] = int(round(float(target_quads)))
    except (TypeError, ValueError):
        rep["requested"] = None
    rep["extents"] = [float(x) for x in (hi - lo)]
    rep["bbox_parity"] = check_bbox_parity(src_ext, hi - lo)
    if not group_flat:  # patches from the creases alone are not exported as groups
        groups = None
    if groups is not None and not os.environ.get("QF_NO_PATCH_SPLIT"):
        # organic shapes: big / closed curved regions cut into patches (NURBS needs outlines)
        try:
            groups, feat["split"] = cf.split_curved_groups(v, polys, groups)
        except Exception as e:  # never lose the export over the grouping
            feat["split_error"] = str(e)
    rep["groups"] = groups
    if groups is not None:
        names = sorted(set(groups))
        feat["regions"] = len(names)
        feat["flat"] = sum(1 for n in names if n.startswith("flat"))
        feat["curved"] = len(names) - feat["flat"]
    rep["features"] = feat
    if return_source:
        src = m.copy()
        src.apply_translation(-shift)
        return v, polys, rep, src
    return v, polys, rep


def _unfold(v: np.ndarray, polys: List[List[int]], sd=None, rounds: int = 12, cos_fold: float = -0.3):
    """Quads folded back onto a neighbour (normals more than ~107 degrees apart, shown
    as yellow backfaces in Fusion) appear where the projection meets a feature thinner
    than the quads (a ridge, a claw tip). Their corners are moved to the average of
    their neighbours until no fold is left (or rounds run out), then put back onto the
source surface wherever that does not fold them again. Returns (v, folds left)."""
    from . import cad_rebuild as cr

    if not polys:
        return v, 0
    v = np.asarray(v, float).copy()
    arr = cr._pad(polys)
    lens = np.fromiter((len(p) for p in polys), int, len(polys))
    flat = np.fromiter((x for p in polys for x in p), np.int64, int(lens.sum()))
    start = np.repeat(np.cumsum(lens) - lens, lens)
    pos = np.arange(len(flat)) - start
    nxt = flat[start + (pos + 1) % np.repeat(lens, lens)]
    owner = np.repeat(np.arange(len(polys)), lens)
    key = np.minimum(flat, nxt) * (int(flat.max()) + 1) + np.maximum(flat, nxt)
    order = np.argsort(key, kind="stable")
    ks, ow = key[order], owner[order]
    same = ks[1:] == ks[:-1]
    fa, fb = ow[:-1][same], ow[1:][same]
    edges = cr._neighbours(polys, len(v))
    deg = np.bincount(edges.reshape(-1), minlength=len(v)).astype(float)
    def folds(x):
        n = cr._poly_normals(x, arr, None)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        bad = (n[fa] * n[fb]).sum(1) < cos_fold
        return bad, np.unique(np.r_[fa[bad], fb[bad]])

    left = 0
    moved = np.zeros(len(v), bool)
    for _ in range(rounds):
        bad, fq = folds(v)
        left = int(bad.sum())
        if not left:
            break
        mv = np.zeros(len(v), bool)
        mv[np.unique(arr[fq].ravel())] = True
        moved |= mv
        acc = np.zeros_like(v)
        np.add.at(acc, edges[:, 0], v[edges[:, 1]])
        np.add.at(acc, edges[:, 1], v[edges[:, 0]])
        avg = acc / np.maximum(deg, 1)[:, None]
        v[mv] = avg[mv]
    if sd is not None and moved.any():
        idx = np.flatnonzero(moved)
        on = v.copy()
        on[idx] = sd.query(v[idx])[0]
        for _ in range(4):
            bad, fq = folds(on)
            if len(fq) == 0:
                break
            back = np.zeros(len(v), bool)
            back[np.unique(arr[fq].ravel())] = True
            back &= moved & (on != v).any(1)
            if not back.any():
                break
            on[back] = v[back]
        v = on
        left = int(folds(v)[0].sum())
    return v, left


def _remove_doublets(v: np.ndarray, polys: List[List[int]], groups=None, rounds: int = 8,
                     max_angle: float = 40.0):
    """A vertex used by only two quads (a 'doublet': the two quads share two edges and
    fold onto each other) is a classic remesher defect; CAD importers see two nearly
    coincident faces. Merge the pair into one quad [a, x, b, y] and drop the vertex.
    Runs after _orient, so both quads are wound the same way. A pair folded across a
    crease (normals more than max_angle apart, e.g. a cube edge split by one vertex in
    the feature-aligned mesh) is a valid layout and is kept; in the uniform mesh a
    doublet is always a fold (max_angle 180)."""
    v = np.asarray(v, float)
    cos_lim = np.cos(np.radians(max_angle))

    def nrm(p):
        P = v[p]
        n = np.cross(P[2] - P[0], P[3] - P[1])
        return n / (np.linalg.norm(n) + 1e-30)

    polys = [list(p) for p in polys]
    groups = list(groups) if groups is not None else None
    for _ in range(rounds):
        inc = defaultdict(list)
        for i, p in enumerate(polys):
            for x in p:
                inc[x].append(i)
        dead = set()
        changed = False
        for vtx, fs in inc.items():
            if len(fs) != 2 or fs[0] in dead or fs[1] in dead:
                continue
            p, q = polys[fs[0]], polys[fs[1]]
            if len(p) != 4 or len(q) != 4:
                continue
            k = p.index(vtx)
            a, x, b = p[(k + 1) % 4], p[(k + 2) % 4], p[(k + 3) % 4]
            j = q.index(vtx)
            if q[(j + 1) % 4] != b or q[(j + 3) % 4] != a:
                continue  # not wound as expected: leave it
            y = q[(j + 2) % 4]
            if y != x and max_angle < 180 and float(np.dot(nrm(p), nrm(q))) < cos_lim:
                continue
            dead.add(fs[1])
            changed = True
            if y == x:
                dead.add(fs[0])  # two copies of the same triangle + vtx: both go
            else:
                polys[fs[0]] = [a, x, b, y]
        if not changed:
            break
        keep = [i for i in range(len(polys)) if i not in dead]
        polys = [polys[i] for i in keep]
        if groups is not None:
            groups = [groups[i] for i in keep]
    return polys, groups


def _split_pinched(v: np.ndarray, polys: List[List[int]]):
    """A vertex where two closed fans of quads only touch (an hourglass point) is not a
    manifold vertex: CAD importers and watertight checks reject it. Give each fan its own
    copy of the vertex (the polygons are consistently wound at this point)."""
    if not polys:
        return v, polys
    lens = np.fromiter((len(p) for p in polys), int, len(polys))
    flat = np.fromiter((x for p in polys for x in p), int, int(lens.sum()))
    start = np.repeat(np.cumsum(lens) - lens, lens)
    pos = np.arange(len(flat)) - start
    ln = np.repeat(lens, lens)
    nxt = flat[start + (pos + 1) % ln]
    prv = flat[start + (pos - 1) % ln]
    n = len(flat)
    # corner c at vertex x with incoming edge prv->x; the polygon across its outgoing
    # edge x->nxt holds the edge nxt->x, i.e. the corner at x with incoming edge nxt->x
    key_in = prv.astype(np.int64) * (int(flat.max()) + 1) + flat
    key_out = nxt.astype(np.int64) * (int(flat.max()) + 1) + flat
    order = np.argsort(key_in)
    k_sorted = key_in[order]
    idx = np.searchsorted(k_sorted, key_out)
    idx = np.clip(idx, 0, n - 1)
    ok = k_sorted[idx] == key_out
    if not ok.any():
        return v, polys
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = np.nonzero(ok)[0]
    b = order[idx[ok]]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    # fans per vertex: distinct corner components among its corners
    pair = np.unique(np.stack([flat, lab], 1), axis=0)
    cnt = np.bincount(pair[:, 0], minlength=len(v))
    if (cnt <= 1).all():
        return v, polys
    v = np.asarray(v, float)
    new_v = [v]
    remap = {}
    nv = len(v)
    for x in np.nonzero(cnt > 1)[0]:
        for fan in pair[pair[:, 0] == x][1:, 1]:
            remap[(int(x), int(fan))] = nv
            new_v.append(v[x][None])
            nv += 1
    flat2 = flat.copy()
    for (x, fan), j in remap.items():
        flat2[(flat == x) & (lab == fan)] = j
    out = np.split(flat2, np.cumsum(lens)[:-1])
    return np.vstack(new_v), [list(map(int, p)) for p in out]


def write_obj(path: str, verts: np.ndarray, polys: List[List[int]], header: str = "",
              groups: Optional[List[str]] = None) -> Optional[str]:
    """OBJ (Z-up, mm). With groups: one `g` / `usemtl` block per group and a .mtl next to
    it (flat groups blue/green, curved warm); returns the .mtl path."""
    mtl_path = None
    order = list(range(len(polys)))
    if groups is not None:
        order.sort(key=lambda i: (groups[i], i))
        mtl_path = os.path.splitext(path)[0] + ".mtl"
        from .cad_features import region_colours

        names = sorted(set(groups))
        cols = region_colours(names)
        with open(mtl_path, "w", newline="\n") as f:
            f.write("# QuokkaForm CAD quad mesh groups\n")
            for n in names:
                r, g, b = (c / 255.0 for c in cols[n][:3])
                f.write(f"newmtl {n}\nKd {r:.3f} {g:.3f} {b:.3f}\nKa 0 0 0\nKs 0 0 0\nd 1\nillum 1\n\n")
    with open(path, "w", newline="\n") as f:
        f.write("# QuokkaForm CAD quad mesh, Z-up, millimetres\n")
        if header:
            f.write(f"# {header}\n")
        if mtl_path:
            f.write(f"mtllib {os.path.basename(mtl_path)}\n")
        f.write("o quokkaform_cad\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        cur = None
        for i in order:
            if groups is not None and groups[i] != cur:
                cur = groups[i]
                f.write(f"g {cur}\nusemtl {cur}\n")
            f.write("f " + " ".join(str(j + 1) for j in polys[i]) + "\n")
    return mtl_path


def read_obj(path: str, with_groups: bool = False):
    """Minimal OBJ reader (tests): vertices and polygons, 0-based (and group per polygon)."""
    verts, polys, groups = [], [], []
    cur = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("g "):
                cur = line.split(None, 1)[1].strip()
            elif line.startswith("f "):
                polys.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
                groups.append(cur)
    if with_groups:
        return np.asarray(verts), polys, groups
    return np.asarray(verts), polys


def report_line(rep: dict, scaled: bool = True) -> str:
    x, y, z = rep["extents"]
    unit = "mm" if scaled else "raw units"
    state = "watertight, manifold" if rep["watertight"] else (
        f"{rep['boundary_edges']} open / {rep['nonmanifold_edges']} non-manifold edges")
    s = (f"CAD quad OBJ (Fusion 360): {rep['faces']:,} faces for {rep['target']:,} wanted, "
         f"{rep['quad_ratio'] * 100:.1f}% quads ({rep['triangles']} triangles), {state}, "
         f"{x:.1f} x {y:.1f} x {z:.1f} {unit}")
    req = rep.get("requested")
    if req is not None and req != rep["target"]:
        s += f" (asked for {req:,}: the quad target is limited to {QUAD_MIN:,}-{QUAD_MAX:,})"
    feat = rep.get("features") or {}
    if feat.get("mode") == "feature":
        bits = []
        if feat.get("align"):
            bits.append(f"aligned to creases > {feat['feature_angle']:g}°")
        if feat.get("adaptive"):
            bits.append("adaptive density")
        s += "; " + (", ".join(bits) if bits else "feature-aligned")
    if feat.get("regions"):
        s += (f"; {feat['regions']} regions ({feat['flat']} flat, {feat['curved']} curved) as OBJ groups")
        if feat.get("split"):
            s += " (closed or holed curved areas cut into patches)"
    if feat.get("note"):
        s += f"; note: {feat['note']}"
    return s
