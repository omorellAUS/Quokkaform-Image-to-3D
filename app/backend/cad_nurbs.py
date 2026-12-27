"""
NURBS surfaces for the CAD export (.3dm, Rhino / Fusion 360 / most CAD tools).

Input: the feature-aligned quad mesh with its face groups (cad_features).

- Flat groups  -> planar trimmed faces: best-fit plane, the group outline
                  (on the feature chains) projected onto it as the trim
                  curve (rhino3dm Brep.CreateTrimmedPlane). Holes in a flat
                  face are not cut (rhino3dm cannot add inner trims); the
                  hole outlines are written as curves on the same layer.
- Curved groups (fillets, rounded edges, free-form) -> one degree-3
                  B-spline surface each (non-rational NURBS), least-squares
                  fitted to the quad patch:
                    * parameters: a disc-shaped patch is mapped onto the
                      unit square (its 4 sharpest outline corners -> the
                      square's corners, outline by arc length, inside by a
                      harmonic / Tutte map); a band (2 outlines, e.g. a
                      cylinder side) gets u = angle round its axis and a
                      harmonic v from one outline (0) to the other (1);
                    * clamped uniform knots, control points from the
                      density setting (spacing in mm), a light bending
                      penalty, outline points weighted up so neighbouring
                      faces meet closely;
                    * refined (more control points) until the deviation
                      from the source mesh is within the tolerance or the
                      40 x 40 cap is reached.
                  Patches of other shapes (3+ outlines) go in as meshes.
- Deviation:      surface points (data parameters + a grid) -> distance to
                  the source mesh: max and RMS in mm, per face and overall.
- Joining:        rhino3dm (openNURBS, MIT) has no join / stitch, so the
                  faces are separate objects (named like the OBJ groups,
                  layers "Flat faces" / "NURBS surfaces" / "Mesh fallback").
                  Edges meet within the reported edge gap; in Fusion 360
                  use Surface > Stitch with a tolerance a bit above it to
                  get a closed body. This is best-effort.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

DEFAULT_TOLERANCE_MM = 0.2
DEFAULT_SPACING_MM = 5.0
MAX_CTRL = 40
DEGREE = 3
SMOOTHING = (1e-3, 1e-4, 1e-2)  # bending penalties tried per control-point grid
MAX_ASSIGN_SAMPLES = 40_000     # total source-surface samples across all curved groups
MAX_PATCH_SAMPLES = 8_000       # extra source-surface samples per curved group
MAX_FIT_POINTS = 12_000         # cap on (uv, xyz) points passed to fit_surface per patch
MAX_PROXIMITY_BYTES = 32 * 1024 * 1024   # 32 MiB worst-case ceiling per closest_point chunk
MAX_FIT_ARRAY_BYTES = 64 * 1024 * 1024   # 64 MiB pre-allocation guard before fitting


class NurbsError(RuntimeError):
    pass


def check_nurbs_options(tolerance=DEFAULT_TOLERANCE_MM, spacing=DEFAULT_SPACING_MM) -> Tuple[float, float]:
    try:
        t = float(tolerance)
        s = float(spacing)
    except (TypeError, ValueError):
        raise ValueError("NURBS tolerance and control-point spacing must be numbers (mm).") from None
    return float(min(5.0, max(0.01, t))), float(min(50.0, max(0.5, s)))


# ------------------------------------------------------------- B-spline basics

def knots(n: int, k: int = DEGREE) -> np.ndarray:
    """Full clamped uniform knot vector on [0, 1] for n control points."""
    inner = np.linspace(0, 1, n - k + 1)
    return np.concatenate([[0.0] * k, inner, [1.0] * k])


def design(t: np.ndarray, n: int, k: int = DEGREE):
    from scipy.interpolate import BSpline

    return BSpline.design_matrix(np.clip(t, 0, 1), knots(n, k), k).tocsr()


def evaluate(ctrl: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu, nv, _ = ctrl.shape
    Bu = design(u, nu).toarray()
    Bv = design(v, nv).toarray()
    return np.einsum("pi,pj,ijd->pd", Bu, Bv, ctrl)


def _check_alloc_budget(n_points: int, nu: int, nv: int, max_bytes: int = MAX_FIT_ARRAY_BYTES) -> None:
    """Guard point-array & normal-equation allocations before fitting so no single patch can OOM."""
    n_ctrl = int(nu) * int(nv)
    # Sparse A has at most (DEGREE+1)^2 = 16 nonzeros per row (float64 + int32 = 12 B),
    # plus normal matrix M upper bound (n_ctrl^2 * 8 B) and xyz/uv buffers (n_points * 48 B).
    est_bytes = int(n_points) * (16 * 12 + 48) + min(n_ctrl * n_ctrl, n_ctrl * 256) * 8
    if est_bytes > max_bytes:
        raise NurbsError(f"patch exceeds memory budget ({est_bytes / (1024 * 1024):.1f} MiB > "
                         f"{max_bytes / (1024 * 1024):.1f} MiB for {n_points:,} pts, {nu}x{nv} grid)")


def _sparse_row_kron(Bu, Bv):
    """Row-wise Kronecker product of two CSR B-spline design matrices without dense intermediate."""
    from scipy.sparse import csr_matrix

    n_rows, nu = Bu.shape
    nv = Bv.shape[1]
    u_ptr, u_idx, u_dat = Bu.indptr, Bu.indices, Bu.data
    v_ptr, v_idx, v_dat = Bv.indptr, Bv.indices, Bv.data
    u_cnt = np.diff(u_ptr)
    v_cnt = np.diff(v_ptr)
    out_cnt = u_cnt * v_cnt
    total_nnz = int(out_cnt.sum())
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(out_cnt, out=indptr[1:])
    if total_nnz == 0:
        return csr_matrix((n_rows, nu * nv), dtype=np.float64)
    # Fast vectorized path when every row has the same nonzero count (standard degree-k BSpline: k+1)
    if (u_cnt == u_cnt[0]).all() and (v_cnt == v_cnt[0]).all():
        ku, kv = int(u_cnt[0]), int(v_cnt[0])
        ui = u_idx.reshape(n_rows, ku)[:, :, None]
        vi = v_idx.reshape(n_rows, kv)[:, None, :]
        ud = u_dat.reshape(n_rows, ku)[:, :, None]
        vd = v_dat.reshape(n_rows, kv)[:, None, :]
        indices = (ui * nv + vi).reshape(-1)
        data = (ud * vd).reshape(-1)
        return csr_matrix((data, indices, indptr), shape=(n_rows, nu * nv))
    indices = np.empty(total_nnz, dtype=np.int64)
    data = np.empty(total_nnz, dtype=np.float64)
    pos = 0
    for r in range(n_rows):
        ui = u_idx[u_ptr[r]:u_ptr[r + 1]]
        ud = u_dat[u_ptr[r]:u_ptr[r + 1]]
        vi = v_idx[v_ptr[r]:v_ptr[r + 1]]
        vd = v_dat[v_ptr[r]:v_ptr[r + 1]]
        k = len(ui) * len(vi)
        if k:
            indices[pos:pos + k] = (ui[:, None] * nv + vi[None, :]).ravel()
            data[pos:pos + k] = (ud[:, None] * vd[None, :]).ravel()
            pos += k
    return csr_matrix((data, indices, indptr), shape=(n_rows, nu * nv))


def fit_surface(uv: np.ndarray, xyz: np.ndarray, nu: int, nv: int, weights: Optional[np.ndarray] = None,
                smooth: float = 1e-4, closed_u: bool = False) -> np.ndarray:
    """Least-squares tensor B-spline (degree 3) control grid (nu, nv, 3).

    closed_u: the first and last control-point columns are the same unknowns, so the
    u = 0 and u = 1 edges coincide (a closed band, e.g. a cylinder side; C0 seam)."""
    from scipy.sparse import csr_matrix, diags, identity, kron, vstack
    from scipy.sparse.linalg import spsolve

    _check_alloc_budget(len(uv), nu, nv)
    Bu = design(uv[:, 0], nu)
    Bv = design(uv[:, 1], nv)
    A = _sparse_row_kron(Bu, Bv)
    w = np.ones(len(uv)) if weights is None else weights
    W = diags(w)

    def d2(n):
        if n < 3:
            return csr_matrix((0, n))
        return diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))

    R = vstack([kron(d2(nu), identity(nv)), kron(identity(nu), d2(nv))]).tocsr()
    if closed_u:  # merge column nu-1 into column 0
        T = np.zeros((nu * nv, (nu - 1) * nv))
        for i in range(nu):
            for j in range(nv):
                T[i * nv + j, (i % (nu - 1)) * nv + j] = 1.0
        T = csr_matrix(T)
        A = A @ T
        R = R @ T
    scale = float(np.sum(w)) / max(len(uv), 1)
    M = (A.T @ W @ A + smooth * scale * len(uv) / (nu * nv) * (R.T @ R)).tocsc()
    rhs = A.T @ (w[:, None] * xyz)
    ctrl = np.column_stack([spsolve(M, rhs[:, d]) for d in range(3)])
    if closed_u:
        ctrl = (T @ ctrl)
    return ctrl.reshape(nu, nv, 3)


# ------------------------------------------------------------- parametrisation

def _loops(polys: List[List[int]]) -> List[List[int]]:
    from .cad_features import _boundary_loops_of

    lp = _boundary_loops_of(polys)
    if lp is None:
        raise NurbsError("pinched outline")
    return lp


def _harmonic(n_verts: int, edges: np.ndarray, fixed: Dict[int, np.ndarray]) -> np.ndarray:
    """Tutte (uniform weight) map with fixed outline values."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    dim = len(next(iter(fixed.values())))
    i, j = edges[:, 0], edges[:, 1]
    Wm = coo_matrix((np.ones(len(i) * 2), (np.r_[i, j], np.r_[j, i])), shape=(n_verts, n_verts)).tocsr()
    Wm.data[:] = 1.0
    deg = np.asarray(Wm.sum(axis=1)).ravel()
    L = (diags(deg) - Wm).tocsr()
    is_fixed = np.zeros(n_verts, bool)
    X = np.zeros((n_verts, dim))
    for k, val in fixed.items():
        is_fixed[k] = True
        X[k] = val
    free = np.nonzero(~is_fixed)[0]
    fx = np.nonzero(is_fixed)[0]
    if len(free):
        Lff = L[free][:, free].tocsc()
        rhs = -(L[free][:, fx] @ X[fx])
        X[free] = np.column_stack([spsolve(Lff, rhs[:, d]) for d in range(dim)])
    return X


def _edges_of(polys):
    s = set()
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            s.add((min(a, b), max(a, b)))
    return np.array(sorted(s))


def _turning(P: np.ndarray) -> np.ndarray:
    a = np.roll(P, 1, axis=0) - P
    b = np.roll(P, -1, axis=0) - P
    c = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    return np.pi - np.arccos(np.clip(c, -1, 1))  # 0 = straight


def param_disc(V: np.ndarray, polys: List[List[int]], loop: List[int]) -> np.ndarray:
    P = V[loop]
    n = len(loop)
    if n < 4:
        raise NurbsError("outline too short")
    seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    turn = _turning(P)
    order = np.argsort(-turn)
    corners: List[int] = []
    for i in order:  # 4 sharpest corners, at least 1/8 of the outline apart
        if all(min(abs(cum[i] - cum[c]), L - abs(cum[i] - cum[c])) > L / 8 for c in corners):
            corners.append(int(i))
        if len(corners) == 4:
            break
    if len(corners) < 4:
        corners = [int(np.argmin(np.abs(cum[:-1] - L * q / 4))) for q in range(4)]
    corners.sort()
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    fixed = {}
    for s_ in range(4):
        a, b = corners[s_], corners[(s_ + 1) % 4]
        idx = [(a + t) % n for t in range(((b - a) % n) + 1)]
        d = np.concatenate([[0], np.cumsum(seg[idx[:-1]])])
        d = d / max(d[-1], 1e-12)
        for k, t in zip(idx, d):
            fixed[loop[k]] = sq[s_] + t * (sq[(s_ + 1) % 4] - sq[s_])
    return _harmonic(len(V), _edges_of(polys), fixed)


def param_band(V: np.ndarray, polys: List[List[int]], loops: List[List[int]]) -> np.ndarray:
    A, B = loops
    allp = V[np.r_[A, B]]
    c = allp.mean(axis=0)
    # band axis: normal of the best-fit plane of the first outline
    _, _, vt = np.linalg.svd(V[A] - V[A].mean(axis=0))
    axis = vt[2]
    e1 = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    fixed = {i: np.array([0.0]) for i in A}
    fixed.update({i: np.array([1.0]) for i in B})
    vcoord = _harmonic(len(V), _edges_of(polys), fixed)[:, 0]
    d = V - c
    ang = np.arctan2(d @ e2, d @ e1)
    u = (ang + np.pi) / (2 * np.pi)
    # the band must wind once round the axis
    for lp in (A, B):
        a = np.arctan2((V[lp] - c) @ e2, (V[lp] - c) @ e1)
        dif = (np.diff(np.r_[a, a[0]]) + np.pi) % (2 * np.pi) - np.pi
        if abs(abs(dif.sum()) / (2 * np.pi) - 1) > 0.25:
            raise NurbsError("band does not wind round an axis")
    return np.column_stack([u, vcoord])


# ------------------------------------------------------------- faces

def _sub(V, polys):
    ids = sorted({i for p in polys for i in p})
    remap = {o: k for k, o in enumerate(ids)}
    return V[ids], [[remap[i] for i in p] for p in polys]


def _surface_samples(ctrl, uv_data, periodic_u):
    g = np.linspace(0, 1, 25)
    gu, gv = np.meshgrid(g, g)
    uv = np.vstack([uv_data, np.column_stack([gu.ravel(), gv.ravel()])])
    return evaluate(ctrl, uv[:, 0], uv[:, 1])


def _safe_closest_point(mesh: trimesh.Trimesh, points: np.ndarray,
                        max_bytes: int = MAX_PROXIMITY_BYTES) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked trimesh.proximity.closest_point with a hard worst-case memory cap.

    Prevents rtree candidate explosions (e.g. (263M, 3) float64 = 5.9 GiB) when querying
    many points or points far from a dense triangle mesh."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    n_faces = max(len(mesh.faces), 1)
    # Worst-case every point intersects every triangle: 24 B per (point, tri) candidate
    safe_chunk = max(16, min(1024, (max_bytes // 24) // n_faces))
    # Fast-path: if points are close to the mesh surface, larger batches are safe and faster
    from scipy.spatial import cKDTree
    vd, _ = cKDTree(mesh.vertices).query(pts)
    bbox_diag = float(np.linalg.norm(mesh.extents)) if len(mesh.vertices) else 1.0
    near_thresh = max(0.05 * bbox_diag, 1e-3)
    cp_out = np.empty((n, 3), dtype=np.float64)
    d_out = np.empty(n, dtype=np.float64)
    tid_out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        step = min(512, n - i) if float(vd[i:i + min(512, n - i)].max()) <= near_thresh else min(safe_chunk, n - i)
        cp, d, tid = trimesh.proximity.closest_point(mesh, pts[i:i + step])
        cp_out[i:i + step] = cp
        d_out[i:i + step] = d
        tid_out[i:i + step] = tid
        i += step
    return cp_out, d_out, tid_out


def _deviation(points: np.ndarray, source: trimesh.Trimesh) -> np.ndarray:
    _, d, _ = _safe_closest_point(source, points)
    return d


def fit_curved(V, polys, source, tolerance, spacing, samples=None):
    """-> dict(ctrl, kind, max, rms, edge_gap, n=(nu, nv)) for one curved group."""
    V, polys = _sub(V, polys)
    loops = _loops(polys)
    periodic = False
    if len(loops) == 1:
        uv_all = param_disc(V, polys, loops[0])
    elif len(loops) == 2:
        uv_all = param_band(V, polys, loops)
        periodic = True
    else:
        raise NurbsError(f"{len(loops)} outlines")
    pts, uv = V, uv_all
    w = np.ones(len(pts))
    on_border = np.zeros(len(pts), bool)
    for lp in loops:
        on_border[lp] = True
    w[on_border] = 10.0
    if samples is not None and len(samples) >= 16:
        if len(samples) > MAX_PATCH_SAMPLES:
            idx = np.random.default_rng(0).choice(len(samples), MAX_PATCH_SAMPLES, replace=False)
            samples = samples[idx]
        suv = _sample_uv(V, polys, uv_all, samples, periodic)
        uv = np.vstack([uv, suv])
        pts = np.vstack([pts, samples])
        w = np.concatenate([w, np.ones(len(samples))])
    if len(uv) > MAX_FIT_POINTS:
        # Preserve all border vertices; deterministically downsample interior & extra samples
        n_v = len(V)
        border_mask = np.zeros(len(uv), dtype=bool)
        border_mask[:n_v] = on_border
        border_idx = np.nonzero(border_mask)[0]
        other_idx = np.nonzero(~border_mask)[0]
        budget = max(0, MAX_FIT_POINTS - len(border_idx))
        if budget < len(other_idx):
            keep_other = np.random.default_rng(0).choice(other_idx, budget, replace=False)
            keep_idx = np.sort(np.concatenate([border_idx, keep_other]))
            uv, pts, w = uv[keep_idx], pts[keep_idx], w[keep_idx]
    if periodic:  # wrap the seam: copy samples near u=0 / u=1 across
        lo, hi = uv[:, 0] < 0.15, uv[:, 0] > 0.85
        uv = np.vstack([uv, uv[lo] + [1, 0], uv[hi] - [1, 0]])
        pts = np.vstack([pts, pts[lo], pts[hi]])
        w = np.concatenate([w, w[lo], w[hi]])
        keep = (uv[:, 0] >= -0.03) & (uv[:, 0] <= 1.03)
        uv, pts, w = uv[keep], pts[keep], w[keep]
        uv[:, 0] = np.clip(uv[:, 0], 0, 1)
    # sizes along u / v from the data
    lu = _iso_length(uv, pts, 0)
    lv = _iso_length(uv, pts, 1)
    nu = int(np.clip(np.ceil(lu / spacing) + DEGREE, DEGREE + 1, MAX_CTRL))
    nv = int(np.clip(np.ceil(lv / spacing) + DEGREE, DEGREE + 1, MAX_CTRL))
    cap = int(np.clip(np.sqrt(len(uv) / 4.0), DEGREE + 1, MAX_CTRL))
    nu, nv = min(nu, cap), min(nv, cap)
    best = None
    for _ in range(6):
        res = None
        for smooth in SMOOTHING:  # a stiffer surface wiggles less where the samples are sparse
            ctrl = fit_surface(uv, pts, nu, nv, w, smooth=smooth, closed_u=periodic)
            d = _deviation(_surface_samples(ctrl, uv_all, periodic), source)
            r_ = dict(ctrl=ctrl, max=float(d.max()), rms=float(np.sqrt(np.mean(d ** 2))), n=(nu, nv),
                      kind="band" if periodic else "disc", smooth=smooth)
            if res is None or r_["max"] < res["max"]:
                res = r_
            if res["max"] <= tolerance:
                break
        if best is None or res["max"] < best["max"]:
            best = res
        if res["max"] <= tolerance or (nu >= cap and nv >= cap):
            break
        nu = int(min(cap, max(nu + 1, round(nu * 1.5))))
        nv = int(min(cap, max(nv + 1, round(nv * 1.5))))
    # edge gap: outline points of the patch vs the fitted surface at their parameters
    border_ids = np.nonzero(on_border)[0]
    s_b = evaluate(best["ctrl"], uv_all[border_ids, 0], uv_all[border_ids, 1])
    best["edge_gap"] = float(np.linalg.norm(s_b - V[border_ids], axis=1).max()) if len(border_ids) else 0.0
    return best


def _sample_uv(V, polys, uv_all, samples, periodic):
    """Parameters of source-mesh samples: closest point on the patch, barycentric uv."""
    tris = []
    for p in polys:
        for k in range(1, len(p) - 1):
            tris.append([p[0], p[k], p[k + 1]])
    tris = np.array(tris)
    tm = trimesh.Trimesh(V, tris, process=False)
    cp, _, tid = _safe_closest_point(tm, samples)
    T = V[tris[tid]]
    bc = trimesh.triangles.points_to_barycentric(T, cp)
    bc = np.clip(np.nan_to_num(bc, nan=1 / 3), 0, 1)
    bc /= np.maximum(bc.sum(axis=1, keepdims=True), 1e-12)
    UV = uv_all[tris[tid]].copy()
    if periodic:  # triangles across the seam: unwrap u before blending
        span = UV[:, :, 0].max(axis=1) - UV[:, :, 0].min(axis=1)
        wrap = span > 0.5
        sub = UV[wrap, :, 0]
        sub[sub < 0.5] += 1.0
        UV[wrap, :, 0] = sub
    out = np.einsum("pk,pkd->pd", bc, UV)
    if periodic:
        out[:, 0] = np.mod(out[:, 0], 1.0)
    return out


def _iso_length(uv, pts, axis):
    """Rough patch size along a parameter direction (mm)."""
    other = 1 - axis
    lens = []
    for c in (0.25, 0.5, 0.75):
        sel = np.abs(uv[:, other] - c) < 0.08
        if sel.sum() >= 2:
            q = pts[sel][np.argsort(uv[sel, axis])]
            lens.append(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    return max(lens) if lens else float(np.ptp(pts, axis=0).max())


def fit_flat(V, polys, source):
    Vs, ps = _sub(V, polys)
    loops = _loops(ps)
    c = Vs.mean(axis=0)
    _, _, vt = np.linalg.svd(Vs - c)
    nrm = vt[2]
    fn = np.cross(Vs[ps[0][1]] - Vs[ps[0][0]], Vs[ps[0][2]] - Vs[ps[0][0]])
    if fn @ nrm < 0:
        nrm = -nrm
    proj = lambda P: P - np.outer((P - c) @ nrm, nrm)
    areas = [abs(float(0.5 * np.cross(Vs[lp], np.roll(Vs[lp], -1, axis=0)).sum(axis=0) @ nrm)) for lp in loops]
    oi = int(np.argmax(areas))
    outer = proj(Vs[loops[oi]])
    holes = [proj(Vs[lp]) for k, lp in enumerate(loops) if k != oi]
    d = _deviation(proj(Vs), source)
    return dict(origin=c, normal=nrm, outer=outer, holes=holes, max=float(d.max()),
                rms=float(np.sqrt(np.mean(d ** 2))), edge_gap=float(np.abs((Vs - c) @ nrm).max()))


def _assign_samples(V, polys, groups, source, spacing, cap=MAX_ASSIGN_SAMPLES):
    """Dense points on the source mesh, each given to the curved group whose quads are closest.

    Uses bounded-memory _safe_closest_point with explicit point caps (never unchunked rtree
    closest_point), preventing multi-GiB candidate-array OOMs while keeping exact triangle ownership."""
    from .cad_quads import _areas

    curved = [k for k, g in enumerate(groups) if not g.startswith("flat")]
    if not curved:
        return {}
    V_arr = np.asarray(V, dtype=np.float64)
    tris, owner = [], []
    for k, p in enumerate(polys):
        for j in range(1, len(p) - 1):
            tris.append([p[0], p[j], p[j + 1]])
            owner.append(groups[k])
    tm = trimesh.Trimesh(V_arr, np.asarray(tris, dtype=np.int64), process=False)
    poly_areas = _areas(V_arr, polys)
    area_c = float(poly_areas[curved].sum())
    cap_total = int(min(cap, MAX_ASSIGN_SAMPLES))
    n = int(np.clip(area_c / max(spacing / 10.0, 0.05) ** 2, 4000, cap_total))
    total = float(source.area)
    n_sample = int(min(cap_total, max(4000, round(n * total / max(area_c, 1e-9)))))
    pts, _ = trimesh.sample.sample_surface(source, n_sample, seed=0)
    _, _, tid = _safe_closest_point(tm, pts)
    own = np.array(owner)[tid]
    per_group_cap = int(min(MAX_PATCH_SAMPLES, cap_total // 2))
    out = {}
    for g in set(groups[k] for k in curved):
        sel = own == g
        if sel.sum():
            q = pts[sel]
            if len(q) > per_group_cap:
                q = q[np.random.default_rng(0).choice(len(q), per_group_cap, replace=False)]
            out[g] = q
    return out


# ------------------------------------------------------------- .3dm

def _rhino_surface(r, ctrl):
    nu, nv, _ = ctrl.shape
    s = r.NurbsSurface.Create(3, False, DEGREE + 1, DEGREE + 1, nu, nv)
    for i in range(nu):
        for j in range(nv):
            x, y, z = (float(t) for t in ctrl[i, j])
            s.Points[i, j] = r.Point4d(x, y, z, 1.0)
    for kl, n in ((s.KnotsU, nu), (s.KnotsV, nv)):
        k = knots(n)[1:-1]
        for i, val in enumerate(k):
            kl[i] = float(val)
    return s


def _polyline_curve(r, P, close=True):
    pl = r.Polyline(0)
    for p in P:
        pl.Add(float(p[0]), float(p[1]), float(p[2]))
    if close:
        pl.Add(float(P[0][0]), float(P[0][1]), float(P[0][2]))
    return r.PolylineCurve(pl)


def export_3dm(path: str, V: np.ndarray, polys: List[List[int]], groups: List[str], source: trimesh.Trimesh,
               tolerance: float = DEFAULT_TOLERANCE_MM, spacing: float = DEFAULT_SPACING_MM,
               include_fitted: bool = False) -> dict:
    """Write the .3dm; returns a report (counts, deviations, notes)."""
    import rhino3dm as r

    tolerance, spacing = check_nurbs_options(tolerance, spacing)
    f = r.File3dm()
    f.Settings.ModelUnitSystem = r.UnitSystem.Millimeters
    f.Settings.ModelAbsoluteTolerance = float(tolerance)
    layer_ids = {}
    for name, colour in (("Flat faces", (66, 133, 244, 255)), ("NURBS surfaces", (239, 108, 0, 255)),
                         ("Mesh fallback", (150, 150, 150, 255))):
        lay = r.Layer()
        lay.Name = name
        lay.Color = colour
        layer_ids[name] = f.Layers.Add(lay)
    by_group: Dict[str, List[List[int]]] = defaultdict(list)
    for p, g in zip(polys, groups):
        by_group[g].append(p)
    samples_of = _assign_samples(V, polys, groups, source, spacing)
    faces = []
    fitted_records = []
    notes = []
    all_d_max, sq_sum, n_pts = 0.0, 0.0, 0
    for g in sorted(by_group):
        gp = by_group[g]
        attr = r.ObjectAttributes()
        attr.Name = g
        try:
            if g.startswith("flat"):
                res = fit_flat(V, gp, source)
                plane = r.Plane(r.Point3d(*map(float, res["origin"])), r.Vector3d(*map(float, res["normal"])))
                brep = r.Brep.CreateTrimmedPlane(plane, _polyline_curve(r, res["outer"]))
                if brep is None or not brep.IsValid:
                    raise NurbsError("planar trim failed")
                attr.LayerIndex = layer_ids["Flat faces"]
                f.Objects.AddBrep(brep, attr)
                for h in res["holes"]:
                    ha = r.ObjectAttributes()
                    ha.Name = g + "_hole"
                    ha.LayerIndex = layer_ids["Flat faces"]
                    f.Objects.AddCurve(_polyline_curve(r, h), ha)
                if res["holes"]:
                    notes.append(f"{g}: {len(res['holes'])} hole(s) not cut (outline curves added)")
                kind = "plane"
                if include_fitted:
                    fitted_records.append(dict(group=g, kind="plane", res=res, polys=gp))
            else:
                res = fit_curved(V, gp, source, tolerance, spacing, samples_of.get(g))
                srf = _rhino_surface(r, res["ctrl"])
                brep = r.Brep.CreateFromSurface(srf)
                if brep is None or not brep.IsValid:
                    raise NurbsError("invalid surface")
                attr.LayerIndex = layer_ids["NURBS surfaces"]
                f.Objects.AddBrep(brep, attr)
                kind = "nurbs"
                if include_fitted:
                    fitted_records.append(dict(group=g, kind="nurbs", res=res, polys=gp))
        except Exception as e:  # anything odd: keep the quads of that group as a mesh
            mesh = r.Mesh()
            Vs, ps = _sub(V, gp)
            for x, y, z in Vs:
                mesh.Vertices.Add(float(x), float(y), float(z))
            for p in ps:
                if len(p) == 4:
                    mesh.Faces.AddFace(*p)
                elif len(p) == 3:
                    mesh.Faces.AddFace(p[0], p[1], p[2])
            attr.LayerIndex = layer_ids["Mesh fallback"]
            f.Objects.AddMesh(mesh, attr)
            notes.append(f"{g}: kept as mesh ({e})")
            faces.append(dict(group=g, kind="mesh", max=None, rms=None, edge_gap=None))
            if include_fitted:
                fitted_records.append(dict(group=g, kind="mesh", res=None, polys=gp))
            continue
        faces.append(dict(group=g, kind=kind, max=res["max"], rms=res["rms"], edge_gap=res["edge_gap"],
                          ctrl=list(res.get("n", ())) or None))
        all_d_max = max(all_d_max, res["max"])
        sq_sum += res["rms"] ** 2
        n_pts += 1
    if not f.Write(path, 7):
        raise NurbsError(f"could not write {path}")
    fitted = [x for x in faces if x["kind"] != "mesh"]
    from .cad_quads import _areas
    pa = _areas(np.asarray(V, float), polys)
    a_of = defaultdict(float)
    for g, a in zip(groups, pa):
        a_of[g] += float(a)
    a_tot = max(sum(a_of.values()), 1e-30)
    planes_n = sum(x["kind"] == "plane" for x in faces)
    nurbs_n = sum(x["kind"] == "nurbs" for x in faces)
    meshes_n = sum(x["kind"] == "mesh" for x in faces)
    rms_val = float(np.sqrt(sq_sum / max(n_pts, 1)))
    within_val = all(x["max"] <= tolerance + 1e-9 for x in fitted)
    if planes_n + nurbs_n == 0:
        fit_status = "na"
        why = notes[0].split(": ", 1)[-1] if notes else "no region could be fitted"
        fit_note = f"no surface could be fitted ({why})"
    elif meshes_n == 0 and within_val:
        fit_status = "fitted"
        fit_note = f"{planes_n} planar + {nurbs_n} NURBS fitted within {tolerance:g} mm (max {all_d_max:.3f} mm)"
    else:
        fit_status = "partial"
        fit_note = (
            f"{planes_n} planar + {nurbs_n} NURBS fitted, {meshes_n} mesh fallback(s); "
            f"max {all_d_max:.3f} mm vs {tolerance:g} mm tolerance"
        )
    out = dict(status=fit_status, note=fit_note,
               fitted_area=sum(a_of[x["group"]] for x in fitted) / a_tot,
               path=path, faces=faces, planes=planes_n,
               nurbs=nurbs_n, meshes=meshes_n,
               max=all_d_max, rms=rms_val,
               edge_gap=max((x["edge_gap"] for x in fitted), default=0.0), tolerance=tolerance,
               within=within_val, notes=notes, joined=False)
    if include_fitted:
        out["_fitted_records"] = fitted_records
    return out


def report_line(rep: dict) -> str:
    status = rep.get("status")
    if status not in ("fitted", "partial", "na"):
        # Older reports without a status field: derive the same three labels.
        if rep.get("planes", 0) + rep.get("nurbs", 0) == 0:
            status = "na"
        elif rep.get("meshes", 0) == 0 and rep.get("within"):
            status = "fitted"
        else:
            status = "partial"
    s = (f"NURBS .3dm: [{status}] {rep['planes']} planar faces + {rep['nurbs']} NURBS surfaces (degree 3)"
         + (f" + {rep['meshes']} mesh fallback(s)" if rep["meshes"] else ""))
    if rep["planes"] + rep["nurbs"] == 0:
        # nothing was fitted: a deviation of 0.000 mm would read as a perfect fit
        why = ""
        if rep.get("notes"):
            why = rep["notes"][0].split(": ", 1)[-1]
        s += (f"; no surface could be fitted, every region was kept as a quad mesh"
              + (f" ({why})" if why else "") + "; deviation n/a")
        return s
    within = "within" if rep["within"] else "NOT all within"
    if "fitted_area" in rep:
        s += f" ({rep['fitted_area'] * 100:.0f}% of the surface fitted)"
    s += (f"; deviation of the fitted faces from the mesh max {rep['max']:.3f} mm, RMS {rep['rms']:.3f} mm "
          f"({within} {rep['tolerance']:g} mm)")
    if rep["meshes"]:
        s += f"; mesh fallbacks are the quads themselves (no fit)"
    s += (f"; faces are separate (edge gap up to {rep['edge_gap']:.3f} mm): stitch them in your CAD tool")
    return s


def read_3dm(path: str) -> dict:
    """Read a .3dm back (tests / checks): objects by layer and name, surface info."""
    import rhino3dm as r

    f = r.File3dm.Read(path)
    if f is None:
        raise NurbsError(f"cannot read {path}")
    layers = {i: f.Layers[i].Name for i in range(len(f.Layers))}
    objs = []
    for o in f.Objects:
        g = o.Geometry
        info = dict(name=o.Attributes.Name, layer=layers.get(o.Attributes.LayerIndex), type=type(g).__name__)
        if isinstance(g, r.Brep):
            info["faces"] = len(g.Faces)
            info["valid"] = g.IsValid
            srf = g.Surfaces[0] if len(g.Surfaces) else None
            if srf is not None:
                ns = srf.ToNurbsSurface()
                info["degree"] = (ns.Degree(0), ns.Degree(1))
                info["ctrl"] = (ns.Points.CountU, ns.Points.CountV)
                info["planar"] = srf.IsPlanar()
        objs.append(info)
    return dict(objects=objs, units=str(f.Settings.ModelUnitSystem))
