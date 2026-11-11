"""Hard-surface / sharp edges: feature-preserving denoise + plane snapping.

TRELLIS meshes of mechanical objects come out soft: flat panels are wavy and the
edges between them are rounded over 2-4 triangles. This restores them without a
new model, on the mesh itself:

1. Bilateral normal filtering (Zheng et al. 2011): each face normal becomes the
   area-weighted average of nearby face normals, weighted down by distance and by
   normal difference, so panels flatten while the normals on both sides of an edge
   stay apart (the edge is not averaged away).
2. Vertex update (Sun et al. 2007): vertices move so the faces take the filtered
   normals. Creases come back as sharp lines.
3. Plane snapping: connected faces whose filtered normals agree become planar
   regions (region growing, a plane fit per region, kept only if the region is
   close to its plane). Each vertex goes to the least-squares point of the planes
   of its faces (1 plane: onto it, 2: onto the crease line, 3: onto the corner),
   held weakly to where it was.

Moves are capped (a few edge lengths) and any face that would flip is undone, so
the surface stays where the model put it. strength 0..1 sets the iterations and
how different two normals must be to count as an edge.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.csgraph import connected_components

STRENGTH_RANGE = (0.0, 1.0)
DEFAULT_STRENGTH = 0.5


def check_strength(value) -> float:
    s = float(DEFAULT_STRENGTH if value is None else value)
    lo, hi = STRENGTH_RANGE
    if not lo <= s <= hi:
        raise ValueError(f"Sharpen strength must be between {lo:g} and {hi:g}, got {value}.")
    return s


def sharp_edge_stats(m: trimesh.Trimesh, angle: float = 30.0) -> dict:
    """Edges sharper than angle (count and length share) and the dihedral histogram."""
    ang = np.degrees(m.face_adjacency_angles)
    ln = np.linalg.norm(np.diff(m.vertices[m.face_adjacency_edges], axis=1)[:, 0], axis=1)
    hist, _ = np.histogram(ang, bins=[0, 5, 10, 20, 30, 45, 60, 90, 180])
    return dict(sharp_edges=int((ang > angle).sum()),
                sharp_length_pct=round(100.0 * float(ln[ang > angle].sum() / max(ln.sum(), 1e-12)), 2),
                flat_pct=round(100.0 * float((ang < 5).mean()) if len(ang) else 0.0, 1),
                hist=dict(zip(["0-5", "5-10", "10-20", "20-30", "30-45", "45-60", "60-90", "90+"],
                              hist.tolist())))


def _face_pairs(f: np.ndarray, nv: int) -> np.ndarray:
    """Pairs (i, j), i != j, of faces sharing a vertex (1-ring of the face)."""
    nf = len(f)
    inc = sp.csr_matrix((np.ones(3 * nf), (np.repeat(np.arange(nf), 3), f.ravel())), shape=(nf, nv))
    a = (inc @ inc.T).tocoo()
    keep = a.row != a.col
    return np.c_[a.row[keep], a.col[keep]]


def _filter_normals(c, n, area, pairs, sigma_s, sigma_r, iters):
    i, j = pairs[:, 0], pairs[:, 1]
    ws = area[j] * np.exp(-((c[i] - c[j]) ** 2).sum(1) / (2 * sigma_s ** 2))
    nf = len(n)
    for _ in range(iters):
        wr = np.exp(-((n[i] - n[j]) ** 2).sum(1) / (2 * sigma_r ** 2))
        w = sp.csr_matrix((ws * wr, (i, j)), shape=(nf, nf))
        out = w @ n + area[:, None] * n
        n = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)
    return n


def _vertex_update(v, f, nt, iters):
    nv = len(v)
    cnt = np.bincount(f.ravel(), minlength=nv).astype(float)[:, None]
    for _ in range(iters):
        c = v[f].mean(axis=1)
        d = np.zeros_like(v)
        for k in range(3):
            off = ((c - v[f[:, k]]) * nt).sum(1)[:, None] * nt
            np.add.at(d, f[:, k], off)
        v = v + d / np.maximum(cnt, 1)
    return v


def _planes(v, f, n, area, adj, angle, tol, min_area):
    """Planar regions: label per face (-1 = none) and (normal, offset) per region."""
    a, b = adj[:, 0], adj[:, 1]
    ok = (n[a] * n[b]).sum(1) > np.cos(np.radians(angle))
    g = sp.csr_matrix((np.ones(int(ok.sum())), (a[ok], b[ok])), shape=(len(f), len(f)))
    ncomp, lab = connected_components(g, directed=False)
    reg_area = np.bincount(lab, weights=area, minlength=ncomp)
    big = np.flatnonzero(reg_area >= min_area)
    labels = np.full(len(f), -1)
    planes = []
    c = v[f].mean(axis=1)
    for r in big:
        fs = np.flatnonzero(lab == r)
        if len(fs) < 8:
            continue
        w = area[fs]
        p0 = (c[fs] * w[:, None]).sum(0) / w.sum()
        cov = ((c[fs] - p0) * w[:, None]).T @ (c[fs] - p0)
        nn = np.linalg.eigh(cov)[1][:, 0]
        if nn @ (n[fs] * w[:, None]).sum(0) < 0:
            nn = -nn
        vs = np.unique(f[fs])
        if np.abs((v[vs] - p0) @ nn).max() > tol:   # not a plane (a gentle curve): leave it
            continue
        labels[fs] = len(planes)
        planes.append((nn, float(nn @ p0)))
    return labels, planes


def _snap(v, f, labels, planes, lam):
    """Least-squares point of the planes around each vertex, held weakly in place."""
    if not planes:
        return v, 0
    pn = np.array([p[0] for p in planes])
    pd = np.array([p[1] for p in planes])
    vf = f.ravel()
    lf = np.repeat(labels, 3)
    keep = lf >= 0
    pairs = np.unique(np.c_[vf[keep], lf[keep]], axis=0)       # (vertex, plane), each once
    vv, pp = pairs[:, 0], pairs[:, 1]
    A = np.zeros((len(v), 3, 3))
    rhs = np.zeros((len(v), 3))
    np.add.at(A, vv, pn[pp][:, :, None] * pn[pp][:, None, :])
    np.add.at(rhs, vv, pn[pp] * pd[pp][:, None])
    touched = np.bincount(vv, minlength=len(v)) > 0
    A[touched] += lam * np.eye(3)
    rhs[touched] += lam * v[touched]
    out = v.copy()
    out[touched] = np.linalg.solve(A[touched], rhs[touched][:, :, None])[:, :, 0]
    return out, int(touched.sum())


def sharpen(mesh: trimesh.Trimesh, strength: float = DEFAULT_STRENGTH, snap_planes: bool = True
            ) -> Tuple[trimesh.Trimesh, dict]:
    """Sharpened copy of the mesh (same faces, vertices moved) and a report."""
    s = check_strength(strength)
    # weld (UV seams split vertices) for the filtering; the result keeps the input's
    # vertices, faces and texture, only moved
    vin = np.asarray(mesh.vertices, float)
    uniq, inv = trimesh.grouping.unique_rows(vin, digits=8)
    m = trimesh.Trimesh(vin[uniq], inv[np.asarray(mesh.faces)], process=False)
    info = dict(strength=s, before=sharp_edge_stats(m))
    if s <= 0 or len(m.faces) < 20:
        info.update(after=info["before"], planes=0, moved_max=0.0, moved_rms=0.0)
        return mesh.copy(), info
    v0 = m.vertices.copy()
    f = m.faces.copy()
    edge = float(m.edges_unique_length.mean())
    diag = float(np.linalg.norm(m.extents))
    area = m.area_faces
    pairs = _face_pairs(f, len(v0))
    n = _filter_normals(m.triangles_center, m.face_normals.copy(), area, pairs,
                        sigma_s=2.0 * edge, sigma_r=0.45 - 0.2 * s, iters=int(round(4 + 16 * s)))
    v = _vertex_update(v0, f, n, iters=int(round(8 + 22 * s)))
    nplanes = 0
    if snap_planes:
        mm = trimesh.Trimesh(v, f, process=False)
        labels, planes = _planes(v, f, n, mm.area_faces, mm.face_adjacency, angle=4.0 + 4.0 * s,
                                 tol=max(0.6 * edge, 0.002 * diag), min_area=max(12 * edge ** 2, 1e-4 * mm.area))
        v, _ = _snap(v, f, labels, planes, lam=0.05)
        nplanes = len(planes)
    # cap the move, then undo moves that flip a face
    cap = 2.0 * edge
    d = v - v0
    dl = np.linalg.norm(d, axis=1)
    v = v0 + d * np.minimum(1.0, cap / np.maximum(dl, 1e-30))[:, None]
    n0 = m.face_normals
    for _ in range(5):
        nn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        bad = (nn * n0).sum(1) <= 0
        if not bad.any():
            break
        back = np.unique(f[bad])
        v[back] = v0[back]
    welded = trimesh.Trimesh(v, f, process=False)
    out = mesh.copy()
    out.vertices = v[inv]
    dl = np.linalg.norm(v - v0, axis=1)
    info.update(after=sharp_edge_stats(welded), planes=nplanes, moved_max=float(dl.max()),
                moved_rms=float(np.sqrt((dl ** 2).mean())), edge=edge)
    return out, info


def report_line(info: dict) -> str:
    b, a = info["before"], info["after"]
    return (f"Hard-surface sharpening (strength {info['strength']:.2f}): sharp edges (>30°) "
            f"{b['sharp_edges']:,} -> {a['sharp_edges']:,}, flat-ish edges (<5°) {b['flat_pct']}% -> "
            f"{a['flat_pct']}%, {info.get('planes', 0)} planar regions snapped, vertices moved up to "
            f"{info.get('moved_max', 0):.2f} (RMS {info.get('moved_rms', 0):.3f})")
