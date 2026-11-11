"""
Watertight rebuild of a raw TRELLIS mesh and surface fitting for the CAD quad OBJ.

Raw TRELLIS meshes are not closed: holes where "invisible" faces were removed,
non-manifold edges and inner shells on thin parts (legs, feet, bases), flipped
faces and loose fragments. A field-aligned remesher run on such a mesh tears the
thin parts apart and the hole filling then leaves spikes and inverted faces.

rebuild():   the surface is rebuilt as ONE closed, manifold, outward-oriented
             shell per part, from a narrow-band distance field on a voxel grid:
             exact point-triangle distances near the surface, the inside from a
             flood fill of the outside (a morphological closing seals holes up to
             a few voxels, wider ones are found automatically), marching cubes
             (scikit-image, BSD) on the outer offset, then every vertex is put
             back onto the original surface. Inner shells, self-intersections and
             fragments too small for the quad size disappear.
fit_to_surface(): quad vertices are projected onto the original surface
             (detail kept), a few rounds of tangential relaxation even them out
             without smoothing the shape, and no face is allowed to flip.
orient_polys(): consistent, outward winding for every closed part.

No GPL code (scipy, scikit-image, trimesh, fast-simplification: BSD / MIT).
"""

import os
from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np
import trimesh

MIN_RES = 160          # voxels along the longest side (topology needs this many)
MAX_RES = 384          # memory cap (the grid is ~ MAX_RES^3 / 4 voxels on a figure)


# ------------------------------------------------------------------ distances

class SurfaceDistance:
    """Exact closest points on a triangle mesh (candidate triangles from a KD-tree of
    the centres of a finely split copy, so large triangles do not hide the nearest)."""

    def __init__(self, mesh: trimesh.Trimesh, max_edge: float, k: int = 10):
        from scipy.spatial import cKDTree

        v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
        try:
            v, f = trimesh.remesh.subdivide_to_size(v, f, max_edge=max_edge, max_iter=12)
        except Exception:
            pass
        tri = v[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ok = np.linalg.norm(n, axis=1) > 1e-12 * max(float(np.ptp(v, axis=0).max()), 1e-9) ** 2
        if ok.any():
            tri = tri[ok]
        self.tri = tri
        n = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        self.normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        self.k = int(min(k, len(f)))
        self.tree = cKDTree(self.tri.mean(axis=1))

    def query(self, pts: np.ndarray, chunk: int = 200_000, normals: bool = False):
        """(closest points, distances[, normal of the closest triangle])."""
        pts = np.asarray(pts, float)
        cp = np.empty_like(pts)
        dist = np.empty(len(pts))
        nrm = np.empty_like(pts) if normals else None
        for i in range(0, len(pts), chunk):
            p = pts[i:i + chunk]
            _, idx = self.tree.query(p, k=self.k)
            idx = np.asarray(idx).reshape(len(p), -1)
            tri = self.tri[idx.reshape(-1)]
            pp = np.repeat(p, idx.shape[1], axis=0)
            c = trimesh.triangles.closest_point(tri, pp).reshape(len(p), idx.shape[1], 3)
            d = np.linalg.norm(c - p[:, None, :], axis=2)
            j = d.argmin(axis=1)
            r = np.arange(len(p))
            cp[i:i + chunk] = c[r, j]
            dist[i:i + chunk] = d[r, j]
            if normals:
                nrm[i:i + chunk] = self.normals[idx[r, j]]
        if normals:
            return cp, dist, nrm
        return cp, dist


# ------------------------------------------------------------------ rebuild

def fix_normals_fast(m: trimesh.Trimesh, multibody: bool = True) -> trimesh.Trimesh:
    """Consistent winding and outward normals per connected part, in place (a vectorised
    trimesh.repair.fix_normals: that one walks the faces in Python and took ~3 s per call
    on a 100k-face mesh). Faces whose orientation is ambiguous (non-orientable patches)
    are left as they are."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(m.faces)
    nf = len(F)
    if nf == 0:
        return m
    adj = np.asarray(m.face_adjacency)
    flip = np.zeros(nf, bool)
    if len(adj):
        e = np.asarray(m.face_adjacency_edges)
        a, b = e[:, 0:1], e[:, 1:2]
        F0, F1 = F[adj[:, 0]], F[adj[:, 1]]
        d0 = ((F0 == a) & (np.roll(F0, -1, 1) == b)).any(1)
        d1 = ((F1 == a) & (np.roll(F1, -1, 1) == b)).any(1)
        rel = (d0 == d1).astype(int)          # 1: one of the two must be flipped
        # doubled graph: node f = face as is, f + nf = face flipped
        i = np.concatenate([adj[:, 0], adj[:, 0] + nf])
        j = np.concatenate([adj[:, 1] + rel * nf, adj[:, 1] + (1 - rel) * nf])
        g = coo_matrix((np.ones(len(i)), (i, j)), shape=(2 * nf, 2 * nf))
        _, lab = connected_components(g, directed=False)
        cp, cm = lab[:nf], lab[nf:]
        flip = (cp != cm) & (cp > cm)
    if flip.any():
        F = F.copy()
        F[flip] = F[flip][:, ::-1]
    if multibody and len(adj):
        g = coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(nf, nf))
        ncomp, comp = connected_components(g, directed=False)
    else:
        ncomp, comp = 1, np.zeros(nf, int)
    V = np.asarray(m.vertices, float)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]]))
    inv = np.bincount(comp, weights=vol, minlength=ncomp) < 0
    if inv.any():
        F = F.copy() if not flip.any() else F
        sel = inv[comp]
        F[sel] = F[sel][:, ::-1]
    if flip.any() or inv.any():
        m.faces = F
    return m


def smooth_surface(m: trimesh.Trimesh, target_quads: int, max_iter: int = 2,
                   crease_deg: float = 30.0) -> trimesh.Trimesh:
    """The surface the quads are projected onto. A raw mesh with fewer triangles than
    the quads need is Loop-subdivided first (1-2 rounds), so a high quad count follows a
    smooth surface instead of copying the flat triangles (no 'mosaic' look). Sharp
    edges (dihedral above crease_deg) are not rounded."""
    n = len(m.faces)
    it = 0
    while n * 4 ** it < 2 * int(target_quads) and it < max_iter:
        it += 1
    if not it or not os.environ.get("QF_SMOOTH_TARGET"):
        # off by default (Godzilla, 1.0.0): projecting onto a Loop-smoothed copy wiped
        # out scales and fine folds at 50k-100k quads (RMS 0.018 vs 0.012 mm on the
        # exact surface); the exact source surface is the target
        return m
    try:
        v, f = np.asarray(m.vertices, float), np.asarray(m.faces)
        for _ in range(it):
            vl, fl = trimesh.remesh.subdivide_loop(v, f, iterations=1)
            vf, ff = trimesh.remesh.subdivide(v, f)
            if len(vl) != len(vf) or not np.array_equal(fl, ff):
                v, f = vl, fl
                continue
            # creases stay sharp: around edges with a dihedral above the crease angle the
            # plain midpoint split is kept (Loop would round them off)
            flat = trimesh.Trimesh(vf, ff, process=False)
            ang = flat.face_adjacency_angles
            sharp = np.zeros(len(vf), bool)
            sharp[flat.face_adjacency_edges[ang > np.radians(crease_deg)].ravel()] = True
            if sharp.any():
                ring = np.zeros(len(vf), bool)
                ring[ff[sharp[ff].any(1)].ravel()] = True
                sharp |= ring
            v, f = np.where(sharp[:, None], vf, vl), fl
        out = trimesh.Trimesh(v, f, process=False)
        if not np.isfinite(out.vertices).all():
            return m
        return out
    except Exception:
        return m


def needs_rebuild(m: trimesh.Trimesh) -> bool:
    """True unless the mesh already is one clean, closed, consistently wound surface."""
    try:
        if not (m.is_watertight and m.is_winding_consistent):
            return True
        return float(m.volume) <= 0
    except Exception:
        return True


def _parity_votes(tri: np.ndarray, lo: np.ndarray, vox: float, dims) -> np.ndarray:
    """Inside votes (0..6) per voxel: crossings counted along +-x, +-y, +-z rays.

    A ray from one side that passes through a hole in the raw mesh miscounts, but the
    hole rarely spoils the rays from the other sides as well, so the majority is right
    even for open meshes. Flipped faces do not matter (only crossings are counted)."""
    dims = tuple(int(x) for x in dims)
    votes = np.zeros(dims, np.uint8)
    P = (tri - lo) / vox          # grid units: voxel i has its centre at i
    for a in range(3):
        u, w = [k for k in range(3) if k != a]
        A, B, C = P[:, 0], P[:, 1], P[:, 2]
        umin = np.ceil(np.minimum(np.minimum(A[:, u], B[:, u]), C[:, u])).astype(np.int64)
        umax = np.floor(np.maximum(np.maximum(A[:, u], B[:, u]), C[:, u])).astype(np.int64)
        wmin = np.ceil(np.minimum(np.minimum(A[:, w], B[:, w]), C[:, w])).astype(np.int64)
        wmax = np.floor(np.maximum(np.maximum(A[:, w], B[:, w]), C[:, w])).astype(np.int64)
        su = int(max(0, (umax - umin).max()) + 1) if len(umin) else 0
        sw = int(max(0, (wmax - wmin).max()) + 1) if len(wmin) else 0
        count = np.zeros(dims, np.int32)
        # tiny offsets so a column never runs exactly through an edge or a vertex
        ju, jw = 1.37e-4, 2.71e-4
        d1 = B - A
        d2 = C - A
        den = d1[:, u] * d2[:, w] - d1[:, w] * d2[:, u]
        ok_t = np.abs(den) > 1e-14
        for du in range(su):
            for dw in range(sw):
                cu = umin + du
                cw = wmin + dw
                sel = ok_t & (cu <= umax) & (cw <= wmax)
                if not sel.any():
                    continue
                idx = np.nonzero(sel)[0]
                pu = cu[idx] + ju - A[idx, u]
                pw = cw[idx] + jw - A[idx, w]
                l1 = (pu * d2[idx, w] - pw * d2[idx, u]) / den[idx]
                l2 = (d1[idx, u] * pw - d1[idx, w] * pu) / den[idx]
                hit = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
                if not hit.any():
                    continue
                idx, l1, l2 = idx[hit], l1[hit], l2[hit]
                t = A[idx, a] + l1 * d1[idx, a] + l2 * d2[idx, a]
                k = np.ceil(t).astype(np.int64)          # first voxel centre past the crossing
                ci, cj = cu[idx], cw[idx]
                inb = (ci >= 0) & (ci < dims[u]) & (cj >= 0) & (cj < dims[w])
                k = np.clip(k[inb], 0, dims[a])
                ci, cj = ci[inb], cj[inb]
                keep = k < dims[a]
                index = [None, None, None]
                index[a], index[u], index[w] = k[keep], ci[keep], cj[keep]
                np.add.at(count, tuple(index), 1)
        below = np.cumsum(count, axis=a, dtype=np.int32)
        total = np.take(below, [dims[a] - 1], axis=a)
        votes += (below % 2 == 1).astype(np.uint8)
        votes += ((total - below) % 2 == 1).astype(np.uint8)
        del count, below, total
    return votes


def winding_numbers(tri: np.ndarray, pts: np.ndarray, cells: int = 12) -> np.ndarray:
    """Generalised winding number (Jacobson et al. 2013) of each point, with the
    far-field dipole approximation of Barill et al. 2018 on a uniform grid of cells:
    exact solid angles for triangles in the 3x3x3 cells around a point, one dipole per
    cell further away. ~0 outside, ~1 inside, robust to holes in the surface."""
    tri = np.asarray(tri, float)
    pts = np.asarray(pts, float)
    if len(pts) == 0:
        return np.zeros(0)
    lo = np.minimum(tri.reshape(-1, 3).min(0), pts.min(0)) - 1e-9
    hi = np.maximum(tri.reshape(-1, 3).max(0), pts.max(0)) + 1e-9
    size = (hi - lo) / cells
    cen = tri.mean(axis=1)
    cid3 = np.clip(((cen - lo) / size).astype(np.int64), 0, cells - 1)
    cid = (cid3[:, 0] * cells + cid3[:, 1]) * cells + cid3[:, 2]
    an = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])   # area vectors
    nc = cells ** 3
    dip_n = np.zeros((nc, 3))
    np.add.at(dip_n, cid, an)
    area = np.linalg.norm(an, axis=1)
    dip_c = np.zeros((nc, 3))
    np.add.at(dip_c, cid, cen * area[:, None])
    asum = np.bincount(cid, weights=area, minlength=nc)
    dip_c = dip_c / np.maximum(asum, 1e-30)[:, None]
    has = asum > 0
    order = np.argsort(cid, kind="stable")
    starts = np.searchsorted(cid[order], np.arange(nc + 1))
    pc3 = np.clip(((pts - lo) / size).astype(np.int64), 0, cells - 1)
    pcid = (pc3[:, 0] * cells + pc3[:, 1]) * cells + pc3[:, 2]
    w = np.zeros(len(pts))
    all_cells = np.nonzero(has)[0]
    ac3 = np.stack([all_cells // (cells * cells), (all_cells // cells) % cells, all_cells % cells], 1)
    for c in np.unique(pcid):
        pi = np.nonzero(pcid == c)[0]
        c3 = np.array([c // (cells * cells), (c // cells) % cells, c % cells])
        nearm = (np.abs(ac3 - c3) <= 1).all(1)
        near_cells = all_cells[nearm]
        far_cells = all_cells[~nearm]
        P = pts[pi]
        # far field: dipoles
        if len(far_cells):
            fc, fn_ = dip_c[far_cells], dip_n[far_cells]
            step = max(1, 4_000_000 // max(len(far_cells), 1))
            for j in range(0, len(P), step):
                d = fc[None, :, :] - P[j:j + step, None, :]
                r3 = np.maximum(np.linalg.norm(d, axis=2) ** 3, 1e-30)
                w[pi[j:j + step]] += ((d * fn_[None]).sum(2) / r3).sum(1) / (4 * np.pi)
        # near field: exact solid angles (Van Oosterom & Strackee)
        ti = np.concatenate([order[starts[k]:starts[k + 1]] for k in near_cells]) if len(near_cells) else []
        if len(ti):
            T = tri[ti]
            step = max(1, min(256, 2_000_000 // max(len(T), 1)))
            for j in range(0, len(P), step):
                Q = P[j:j + step]
                a = T[None, :, 0] - Q[:, None]
                b = T[None, :, 1] - Q[:, None]
                cc = T[None, :, 2] - Q[:, None]
                la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, cc))
                num = (a * np.cross(b, cc)).sum(2)
                den = la * lb * lc + (a * b).sum(2) * lc + (b * cc).sum(2) * la + (cc * a).sum(2) * lb
                w[pi[j:j + step]] += (2 * np.arctan2(num, den)).sum(1) / (4 * np.pi)
    return w   # outward (counter-clockwise) faces: +1 inside


def rebuild(mesh: trimesh.Trimesh, quad_size: float, max_res: int = MAX_RES,
            min_part_quads: float = 40.0, coarse_faces: int = 40_000, target_quads: Optional[int] = None) -> Tuple[trimesh.Trimesh, dict]:
    """Raw mesh -> closed, manifold, outward triangle mesh on the original surface."""
    from scipy import ndimage
    from skimage.measure import marching_cubes

    src = trimesh.Trimesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces), process=False)
    src.merge_vertices()
    src.update_faces(src.nondegenerate_faces())
    src.remove_unreferenced_vertices()
    ext = src.extents
    longest = float(ext.max())
    vox = float(np.clip(quad_size / 1.5, longest / max_res, longest / MIN_RES))
    pad = 4
    lo = src.bounds[0] - pad * vox
    dims = np.ceil((src.bounds[1] - src.bounds[0]) / vox).astype(int) + 2 * pad + 1
    # consistent winding (flipped patches would cancel out in the winding number, and
    # the projection compares normals)
    src_w = src.copy()
    try:
        fix_normals_fast(src_w)
    except Exception:
        pass
    sd = SurfaceDistance(src_w, max_edge=1.5 * vox)
    if target_quads:
        sm = smooth_surface(src_w, target_quads)
        sd_fit = sd if sm is src_w else SurfaceDistance(sm, max_edge=1.5 * vox)
    else:
        sd_fit = sd
    # minimum thickness the quads can follow: parts thinner than this, and parts whose
    # inside cannot be told (one side missing), become a closed skin around the surface
    t_min = max(0.6 * quad_size, 0.75 * vox)

    # inside / outside: majority of six ray-parity votes, cavities (inner shells) filled
    votes = _parity_votes(sd.tri, lo, vox, dims).astype(np.float32)
    # where the rays disagree (holes spoil some of them) the winding number decides
    amb = (votes >= 2) & (votes <= 4)
    n_amb = int(amb.sum())
    if n_amb:
        idx = np.nonzero(amb)
        cen_amb = lo + np.stack(idx, axis=1) * vox
        gw = winding_numbers(src_w.triangles, cen_amb)
        votes[idx] = np.clip(gw, 0.0, 1.0).astype(np.float32) * 6.0
        del cen_amb, gw
    del amb
    # inside cannot be told (rays and winding number undecided, e.g. one side missing)
    unsure = (votes > 1.5) & (votes < 4.5)
    # lightly smoothed vote: across a hole the surface is a smooth cap, not voxel steps
    vs = ndimage.gaussian_filter(votes, 0.8) / np.float32(6.0) - np.float32(0.5)
    del votes
    inside = vs > 0
    filled = ndimage.binary_fill_holes(inside)
    vs[filled & ~inside] = np.float32(0.2)
    inside = filled
    del filled
    # thin parts: solid whose largest inscribed distance stays below t_min / 2... t_min
    edt = ndimage.distance_transform_edt(inside).astype(np.float32) * np.float32(vox)
    r = int(np.ceil(t_min / vox)) + 1
    thick = ndimage.maximum_filter(edt, size=2 * r + 1)
    thin = inside & (thick < t_min)
    del edt, thick

    # exact distances in a narrow band around the surface (dense surface samples)
    pts = np.vstack([sd.tri.reshape(-1, 3), sd.tri.mean(axis=1)])
    ijk = np.unique(np.floor((pts - lo) / vox + 0.5).astype(np.int64), axis=0)
    near = np.zeros(dims, bool)
    ijk = ijk[(ijk >= 0).all(1) & (ijk < dims).all(1)]
    near[tuple(ijk.T)] = True
    clip = max(3 * vox, t_min + 2 * vox)
    near = ndimage.binary_dilation(near, iterations=int(np.ceil(clip / vox)))
    # the inside/outside border must lie in the band (it does, except across holes)
    edge = inside ^ ndimage.binary_erosion(inside)
    edge |= ndimage.binary_dilation(inside) & ~inside
    near |= edge
    band_idx = np.nonzero(near)
    centres = lo + np.stack(band_idx, axis=1) * vox
    _, d = sd.query(centres)
    dist = np.full(dims, np.float32(clip), np.float32)
    dist[band_idx] = np.minimum(d, clip)
    del centres, near, edge
    signed = np.where(inside, -dist, dist)
    # near the surface the exact distance; over holes (no surface close by) the vote
    field = np.where(dist < 1.2 * vox, signed, -vs * np.float32(2.5 * vox)).astype(np.float32)
    del signed, vs
    # skin of half-thickness t_min around the surface where the part is thin or unsure
    # open sheets: surface with no inside next to it on either side (a hole lets the
    # outside in) -> skin as well, so no tunnel goes through a part
    sheet = (dist < vox) & ~ndimage.binary_dilation(inside, iterations=r)
    zone = (unsure & (dist < clip)) | thin | sheet
    del sheet
    n_zone = int(zone.sum())
    if n_zone:
        zone = ndimage.binary_dilation(zone, iterations=r)
        wz = np.clip(ndimage.gaussian_filter(zone.astype(np.float32), 1.0) * 1.5, 0, 1)
        skin = np.minimum(field, dist - np.float32(t_min))
        field = (1 - wz) * field + wz * skin
        del wz, skin
    del dist, inside, unsure, thin, zone
    def surface(step):
        verts, faces, _, _ = marching_cubes(field, 0.0, spacing=(vox, vox, vox), step_size=int(step),
                                            allow_degenerate=False)
        verts += lo
        out = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
        out.update_faces(out.nondegenerate_faces())
        out.remove_unreferenced_vertices()
        # parts too small for a few dozen quads go (TRELLIS specks, floaters)
        parts = out.split(only_watertight=False)
        n_drop = 0
        if len(parts) > 1:
            areas = np.array([p.area for p in parts])
            keep = [p for p, a in zip(parts, areas)
                    if a >= max(min_part_quads * quad_size ** 2, 0.01 * areas.max())]
            n_drop = len(parts) - len(keep)
            out = trimesh.util.concatenate(keep)
        return out, n_drop

    rb, dropped = surface(1)
    # fewer triangles for the remesher (still finer than the quads)
    cap = int(min(400_000, max(60_000, 4 * rb.area / max(quad_size, 1e-9) ** 2)))
    if len(rb.faces) > cap:
        rb = decimate_closed(rb, cap)
    if len(rb.faces) > 1.5 * cap:
        rb, dropped = surface(int(np.ceil(np.sqrt(len(rb.faces) / cap))))
    # a coarser copy for the patch segmentation / feature-aligned remesh
    coarse = None
    if len(rb.faces) > coarse_faces:
        coarse = decimate_closed(rb, coarse_faces)
        if len(coarse.faces) > 1.5 * coarse_faces:
            coarse, _ = surface(int(np.ceil(np.sqrt(len(rb.faces) / coarse_faces))))
    del field
    # exactly onto the original surface (marching cubes is within a fraction of a voxel)
    rb = _project_mesh(rb, sd_fit, max_move=0.75 * vox)
    fix_normals_fast(rb)
    if coarse is not None:
        coarse = _project_mesh(coarse, sd_fit, max_move=0.75 * vox)
        fix_normals_fast(coarse)
        if not coarse.is_watertight:
            coarse = None
    rb.metadata["t_min"] = t_min
    rb.metadata["coarse"] = coarse
    info = dict(voxel=vox, skin_voxels=n_zone, parts=len(rb.split(only_watertight=False)), dropped=dropped,
                faces=len(rb.faces), watertight=bool(rb.is_watertight))
    rb.metadata["surface"] = sd_fit
    return rb, info


def decimate_closed(m: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    """Quadric decimation (fast-simplification, MIT) in halving steps while the mesh stays
    closed and manifold; the last good step is kept."""
    if len(m.faces) <= max_faces:
        return m
    try:
        import fast_simplification
    except ImportError:
        return m
    cur = m
    for _ in range(8):
        if len(cur.faces) <= max_faces:
            break
        ratio = min(0.5, 1.0 - max_faces / len(cur.faces))
        try:
            v2, f2 = fast_simplification.simplify(np.asarray(cur.vertices, np.float32),
                                                  np.asarray(cur.faces, np.int32), ratio)
        except Exception:
            break
        dec = _repair_closed(trimesh.Trimesh(v2, f2, process=True))
        if dec is None:
            break
        cur = dec
    return cur


def _fan_fill_holes(m: trimesh.Trimesh, max_loop: int = 64) -> trimesh.Trimesh:
    """Close small boundary loops with a fan around their centre (winding follows the
    faces next to the hole)."""
    F = np.asarray(m.faces)
    d = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(d, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bd = d[cnt[inv.reshape(-1)] == 1]
    if len(bd) == 0:
        return m
    nxt = {}
    for a, b in bd:
        nxt.setdefault(int(b), []).append(int(a))   # walk the hole opposite to the faces
    V = list(np.asarray(m.vertices, float))
    new_f = []
    seen = set()
    for s0 in list(nxt):
        if s0 in seen or len(nxt[s0]) != 1:
            continue
        loop, cur = [s0], nxt[s0][0]
        ok = True
        while cur != s0:
            if cur in seen or cur not in nxt or len(nxt[cur]) != 1 or len(loop) > max_loop:
                ok = False
                break
            loop.append(cur)
            cur = nxt[cur][0]
        seen.update(loop)
        if not ok or len(loop) < 3:
            continue
        if len(loop) == 3:
            new_f.append(loop)
            continue
        c = len(V)
        V.append(np.asarray(m.vertices)[loop].mean(axis=0))
        for i in range(len(loop)):
            new_f.append([loop[i], loop[(i + 1) % len(loop)], c])
    if not new_f:
        return m
    return trimesh.Trimesh(np.asarray(V), np.vstack([F, np.asarray(new_f)]), process=False)


def _repair_closed(m: trimesh.Trimesh) -> Optional[trimesh.Trimesh]:
    """A decimated mesh with a few non-manifold edges: drop the faces on them and close
    the small holes left. None if it does not come out closed and manifold."""
    if len(m.faces) == 0:
        return None
    if m.is_watertight and m.is_winding_consistent:
        return m
    from trimesh.grouping import group_rows

    m = m.copy()
    for _ in range(3):
        e = m.edges_sorted
        rows = [r for r in group_rows(e) if len(r) > 2]
        if rows:
            bad = np.unique(np.concatenate(rows) // 3)
            keep = np.ones(len(m.faces), bool)
            keep[bad] = False
            m.update_faces(keep)
            m.remove_unreferenced_vertices()
        m = _fan_fill_holes(m)
        m.update_faces(m.nondegenerate_faces())
        fix_normals_fast(m)
        if m.is_watertight and m.is_winding_consistent:
            if m.volume < 0:
                m.invert()
            return m
    return None


def _face_normals_of(v, F):
    n = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
    return n


def _project_mesh(m: trimesh.Trimesh, sd: SurfaceDistance, max_move: float) -> trimesh.Trimesh:
    v0 = np.asarray(m.vertices, float)
    F = np.asarray(m.faces)
    cp, d, sn = sd.query(v0, normals=True)
    vn = np.asarray(m.vertex_normals, float)
    same_side = (sn * vn).sum(1) > 0.3
    target = np.where(((d < max_move) & same_side)[:, None], cp, v0)
    v = _guarded_move(v0, target, [list(f) for f in F], tri_faces=F)
    out = trimesh.Trimesh(v, F, process=False)
    return out


def _poly_normals(v, polys_arr, lens):
    """Newell normals for polygons given as a padded index array (pad = repeat last)."""
    P = v[polys_arr]
    Q = np.roll(P, -1, axis=1)
    n = np.cross(P, Q).sum(axis=1)
    return n


def _pad(polys: List[List[int]]):
    L = max(len(p) for p in polys)
    arr = np.array([list(p) + [p[0]] * (L - len(p)) for p in polys], np.int64)
    return arr


def _guarded_move(v0: np.ndarray, target: np.ndarray, polys: List[List[int]], tri_faces=None,
                  rounds: int = 6) -> np.ndarray:
    """Move vertices to target, but never let a face flip or collapse: vertices of faces
    that would turn over (normal turned > ~80 deg) are moved back halfway, repeatedly."""
    arr = tri_faces if tri_faces is not None else _pad(polys)
    n0 = _poly_normals(v0, arr, None)
    a0 = np.linalg.norm(n0, axis=1)
    t = np.ones(len(v0))
    for _ in range(rounds):
        v = v0 + t[:, None] * (target - v0)
        n1 = _poly_normals(v, arr, None)
        a1 = np.linalg.norm(n1, axis=1)
        cos = (n0 * n1).sum(1) / np.maximum(a0 * a1, 1e-30)
        bad = (cos < 0.5) | (a1 < 0.25 * a0)          # no flips, no squashed faces
        if not bad.any():
            return v
        ids = np.unique(arr[bad].reshape(-1))
        t[ids] *= 0.5
    t[t < 0.05] = 0.0
    v = v0 + t[:, None] * (target - v0)
    # last resort: faces that still flip keep their vertices where they were
    n1 = _poly_normals(v, arr, None)
    a1 = np.linalg.norm(n1, axis=1)
    bad = (((n0 * n1).sum(1) / np.maximum(a0 * a1, 1e-30)) < 0.5) | (a1 < 0.25 * a0)
    if bad.any():
        ids = np.unique(arr[bad].reshape(-1))
        v[ids] = v0[ids]
    return v


# ------------------------------------------------------------------ quads -> surface

def _neighbours(polys: List[List[int]], n: int):
    a, b = [], []
    for p in polys:
        for x, y in zip(p, p[1:] + p[:1]):
            a.append(x)
            b.append(y)
    a, b = np.asarray(a), np.asarray(b)
    e = np.unique(np.sort(np.stack([a, b], 1), axis=1), axis=0)
    return e


def detail_density(m: trimesh.Trimesh, h: float, strength: float = 1.0):
    """Per-face 'detail' of a closed mesh (0 = flat or gently curved .. 1 = spikes, scales,
    claws): the bending between neighbouring faces, scaled by the quad size h (a bend that
    a quad of size h spans), spread over about 1.5 h. Returns (face centres, value) for a
    nearest-neighbour lookup, or None."""
    from scipy.spatial import cKDTree
    try:
        adj, ang = m.face_adjacency, m.face_adjacency_angles
        c = np.zeros(len(m.faces))
        np.maximum.at(c, adj[:, 0], ang)
        np.maximum.at(c, adj[:, 1], ang)
        # dihedral per unit length -> bend over one quad
        el = np.sqrt(np.maximum(m.area_faces, 1e-30) * 2.0)
        bend = np.clip(c * h / np.maximum(el, 1e-12), 0, np.pi)
        cen = m.triangles_center
        tree = cKDTree(cen)
        k = int(min(32, len(cen)))
        dist, idx = tree.query(cen, k=k, distance_upper_bound=1.5 * h)
        valid = np.isfinite(dist)
        idx = np.where(valid, idx, 0)
        sm = np.where(valid, bend[idx], 0).sum(1) / np.maximum(valid.sum(1), 1)
        hi = float(np.percentile(sm, 95)) or 1.0
        return cen, np.clip(sm / hi, 0, 1) * float(strength)
    except Exception:
        return None


def fit_to_surface(verts: np.ndarray, polys: List[List[int]], sd: SurfaceDistance, max_move: float,
                   fixed: Optional[np.ndarray] = None, relax_rounds: int = 3,
                   density=None, adapt_rounds: int = 0, adapt_ratio: float = 3.0) -> Tuple[np.ndarray, dict]:
    """Project quad vertices onto the original surface, tangential relaxation, no flips.

    density = detail_density(...): adapt_rounds of weighted tangential smoothing first
    pull vertices towards detailed areas (weights up to adapt_ratio), so spikes, scales
    and claws get smaller quads and smooth areas bigger ones (same quad count and
    connectivity), each round projected back onto the surface."""
    v = np.asarray(verts, float).copy()
    n = len(v)
    fixed_mask = np.zeros(n, bool)
    if fixed is not None and len(fixed):
        fixed_mask[np.asarray(list(fixed), np.int64)] = True
    arr = _pad(polys)
    edges = _neighbours(polys, n)
    deg = np.bincount(edges.reshape(-1), minlength=n).astype(float)

    def vnormals(x):
        fn = _poly_normals(x, arr, None)
        vn = np.zeros_like(x)
        for c in range(arr.shape[1]):
            np.add.at(vn, arr[:, c], fn)
        return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)

    def project(x):
        cp, d, sn = sd.query(x, normals=True)
        # only moves (mostly) along the normal, onto surface facing the same way: a cap
        # over a hole is not pulled sideways onto the hole's rim, and the two sides of a
        # thin part are not pulled onto the same side
        vn = vnormals(x)
        along = np.abs(((cp - x) * vn).sum(1)) >= 0.7 * d
        same = (sn * vn).sum(1) > 0.3
        ok = (d < max_move) & ~fixed_mask & same & (along | (d < 1e-3 * max_move))
        tgt = np.where(ok[:, None], cp, x)
        return _guarded_move(x, tgt, polys, tri_faces=arr), d

    v, d_first = project(v)
    if density is not None and adapt_rounds > 0:
        from scipy.spatial import cKDTree
        dc, dv = density
        tree = cKDTree(dc)
        a_, b_ = edges[:, 0], edges[:, 1]
        for _ in range(adapt_rounds):
            _, nn = tree.query(v)
            wv = 1.0 + (adapt_ratio - 1.0) * dv[nn]
            vn = vnormals(v)
            acc = np.zeros_like(v)
            ws = np.zeros(n)
            np.add.at(acc, a_, wv[b_, None] * v[b_])
            np.add.at(ws, a_, wv[b_])
            np.add.at(acc, b_, wv[a_, None] * v[a_])
            np.add.at(ws, b_, wv[a_])
            avg = acc / np.maximum(ws, 1e-30)[:, None]
            delta = 0.5 * (avg - v)
            delta -= (delta * vn).sum(1, keepdims=True) * vn
            delta[fixed_mask] = 0
            v = _guarded_move(v, v + delta, polys, tri_faces=arr)
            v, _ = project(v)
    for _ in range(relax_rounds):
        vn = vnormals(v)   # tangent plane
        acc = np.zeros_like(v)
        np.add.at(acc, edges[:, 0], v[edges[:, 1]])
        np.add.at(acc, edges[:, 1], v[edges[:, 0]])
        avg = acc / np.maximum(deg, 1)[:, None]
        delta = 0.5 * (avg - v)
        delta -= (delta * vn).sum(1, keepdims=True) * vn     # tangential only: the shape stays
        delta[fixed_mask] = 0
        v = _guarded_move(v, v + delta, polys, tri_faces=arr)
        v, _ = project(v)
    _, d_last = sd.query(v)
    return v, dict(dev_max=float(d_last.max()), dev_rms=float(np.sqrt((d_last ** 2).mean())),
                   dev_before_rms=float(np.sqrt((d_first ** 2).mean())))


# ------------------------------------------------------------------ orientation

def orient_polys(verts: np.ndarray, polys: List[List[int]]) -> Tuple[List[List[int]], int]:
    """Consistent winding per connected part (BFS over shared edges), then outward
    (positive volume) for closed parts. Returns (polys, number of faces flipped)."""
    polys = [list(p) for p in polys]
    owners = defaultdict(list)
    for i, p in enumerate(polys):
        for a, b in zip(p, p[1:] + p[:1]):
            owners[(min(a, b), max(a, b))].append(i)
    flipped = np.zeros(len(polys), bool)
    seen = np.zeros(len(polys), bool)
    comp = np.full(len(polys), -1)
    nc = 0

    def directed(i):
        p = polys[i][::-1] if flipped[i] else polys[i]
        return set(zip(p, p[1:] + p[:1]))

    for s in range(len(polys)):
        if seen[s]:
            continue
        seen[s] = True
        comp[s] = nc
        stack = [s]
        while stack:
            i = stack.pop()
            di = directed(i)
            p = polys[i]
            for a, b in zip(p, p[1:] + p[:1]):
                for j in owners[(min(a, b), max(a, b))]:
                    if j == i or seen[j]:
                        continue
                    # consistent if j uses the shared edge in the opposite direction
                    dj = directed(j)
                    shared = [(x, y) for (x, y) in di if {x, y} == {a, b}]
                    if shared and shared[0] in dj:
                        flipped[j] = True
                    seen[j] = True
                    comp[j] = nc
                    stack.append(j)
        nc += 1
    out = [p[::-1] if f else p for p, f in zip(polys, flipped)]
    # outward: signed volume per part
    v = np.asarray(verts, float)
    tri = [(p[0], p[k], p[k + 1]) for p in out for k in range(1, len(p) - 1)]
    owner = np.repeat(comp, [max(len(p) - 2, 0) for p in out])
    if tri:
        T = v[np.asarray(tri, np.int64)]
        vol = np.bincount(owner, weights=np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])), minlength=nc)
    else:
        vol = np.zeros(nc)
    for i in np.nonzero(vol[comp] < 0)[0]:
        out[i] = out[i][::-1]
        flipped[i] = not flipped[i]
    return out, int(flipped.sum())


def components(polys: List[List[int]]) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    owners = defaultdict(list)
    for i, p in enumerate(polys):
        for a, b in zip(p, p[1:] + p[:1]):
            owners[(min(a, b), max(a, b))].append(i)
    r, c = [], []
    for fs in owners.values():
        for j in fs[1:]:
            r.append(fs[0])
            c.append(j)
    n = len(polys)
    if not r:
        return np.arange(n)
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return connected_components(g, directed=False)[1]
