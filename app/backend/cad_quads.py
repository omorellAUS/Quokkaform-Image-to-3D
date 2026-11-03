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

The target quad count is 200-20,000 (clamped, check_quad_target). No GPL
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
QUAD_MAX = 20_000
QUAD_PRESETS = (1000, 5000, 20000)
DEFAULT_QUADS = 5000
COUNT_TOLERANCE = 0.08     # re-run Instant Meshes when further off than this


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
    trimesh.repair.fix_normals(m)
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
    polys = []
    seen = set()
    for f in np.asarray(faces):
        p = _dedupe_corners(inverse[np.asarray(f, dtype=np.int64)])
        if len(p) < 3:
            continue
        key = tuple(sorted(p))
        if key in seen:
            continue
        if _poly_area(verts, p) <= 1e-12 * scale * scale:
            continue
        seen.add(key)
        polys.append(p)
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
    degenerate = sum(1 for p in polys if len(set(p)) < 3 or _poly_area(verts, p) <= 0)
    boundary = sum(1 for c in count.values() if c == 1)
    nonmanifold = sum(1 for c in count.values() if c > 2)
    n = max(len(polys), 1)
    lengths = np.array([np.linalg.norm(verts[a] - verts[b]) for a, b in count]) if count else np.zeros(1)
    return dict(faces=len(polys), quads=quads, triangles=tris, other=len(polys) - quads - tris,
                quad_ratio=quads / n, boundary_edges=boundary, nonmanifold_edges=nonmanifold,
                degenerate=degenerate, watertight=boundary == 0 and nonmanifold == 0,
                edge_cv=float(lengths.std() / max(lengths.mean(), 1e-12)))


# ------------------------------------------------------------------ 2. remesh

def _remesh(m: trimesh.Trimesh, request: int):
    import pynanoinstantmeshes as pim

    with _quiet_stdout():
        v, f = pim.remesh(np.ascontiguousarray(m.vertices, dtype=np.float32),
                          np.ascontiguousarray(m.faces, dtype=np.uint32),
                          vertex_count=-1, face_count=max(int(request), 4), deterministic=True)
    return np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)


def _uniform(m: trimesh.Trimesh, target: int, tries: int):
    request = max(int(np.ceil(target / 4.0)), 4)  # Instant Meshes subdivides each face into 4 quads
    best = None
    for _ in range(tries):
        v, f = _remesh(m, request)
        v, polys = clean_polys(v, f)
        rep = analyse(v, polys)
        off = rep["faces"] / target - 1
        if best is None or (not rep["watertight"], abs(off)) < (not best[2]["watertight"],
                                                                abs(best[2]["faces"] / target - 1)):
            best = (v, polys, rep)
        if abs(off) <= COUNT_TOLERANCE and rep["watertight"]:
            break
        request = max(4, int(round(request / (1 + off))))
    return best


def _groups_by_nearest(m, v, polys, labels, names) -> List[str]:
    """Group name per polygon from the closest face of the segmented input mesh."""
    from scipy.spatial import cKDTree

    cent = np.array([v[p].mean(axis=0) for p in polys])
    _, idx = cKDTree(m.triangles_center).query(cent)
    return [names[int(labels[i])] for i in idx]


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

    target = check_quad_target(target_quads)
    fa = cf.check_angle(feature_angle, cf.FEATURE_ANGLE, 5.0, 90.0)
    fl = cf.check_angle(flat_angle, cf.FLAT_ANGLE, 0.5, 30.0)
    m = prepare(mesh)
    groups = None
    feat = dict(mode="uniform", align=bool(align), group_flat=bool(group_flat), feature_angle=fa if align else None,
                flat_angle=fl if group_flat else None, adaptive=False, note="")
    if align or group_flat:
        try:
            with _quiet_stdout():
                v, polys, groups, info = cf.feature_remesh(m, target, align, fa, group_flat, fl, adaptive)
            rep = analyse(v, polys)
            feat.update(mode="feature", adaptive=bool(info["adaptive"]), crease_edges=int(info["crease_edges"]))
        except Exception as e:  # FeatureError or anything unexpected: never lose the export
            v, polys, rep = _uniform(m, target, tries)
            feat["note"] = f"feature-aligned remesh not possible ({e}); uniform quads used"
            try:
                h0 = float(np.sqrt(m.area / target))
                labels, kinds, _ = cf.segment(m, h0, align, fa, group_flat, fl)
                names = cf._group_names(kinds, np.bincount(labels, weights=m.area_faces, minlength=len(kinds)))
                groups = _groups_by_nearest(m, v, polys, labels, names)
            except Exception:
                groups = None
    else:
        v, polys, rep = _uniform(m, target, tries)
    # back on the plate (remeshing moves the surface slightly)
    lo, hi = v.min(axis=0), v.max(axis=0)
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    v = v - shift
    rep["target"] = target
    rep["extents"] = [float(x) for x in (hi - lo)]
    if not group_flat:  # patches from the creases alone are not exported as groups
        groups = None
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
    if feat.get("note"):
        s += f"; note: {feat['note']}"
    return s
