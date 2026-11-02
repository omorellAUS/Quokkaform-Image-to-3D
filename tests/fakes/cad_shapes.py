"""Synthetic CAD-like test shapes (mm) with known sharp edges, for the CAD quad / NURBS tests.

Even triangulations (no T-junctions, no slivers), so a dihedral threshold finds exactly
the real creases: cube, chamfered cube, cylinder with flat ends, box with filleted
vertical edges, and noisy copies (Gaussian vertex noise)."""

import itertools

import numpy as np
import trimesh


def _contains(poly2d, pts):
    from matplotlib.path import Path as MPath

    return MPath(poly2d).contains_points(pts)


def extrude_convex(ring2d, H, s):
    """Closed prism over a convex 2D outline: Delaunay caps with an interior grid, side grid."""
    from scipy.spatial import Delaunay, cKDTree

    ring2d = np.asarray(ring2d, float)
    n = len(ring2d)
    L = max(1, int(np.ceil(H / s)))
    verts, faces = [], []

    def add(p):
        verts.append(p)
        return len(verts) - 1

    side = [[add((*ring2d[i], -H / 2 + H * j / L)) for i in range(n)] for j in range(L + 1)]
    for j in range(L):
        for i in range(n):
            a, b = side[j][i], side[j][(i + 1) % n]
            c, d = side[j + 1][(i + 1) % n], side[j + 1][i]
            faces += [[a, b, c], [a, c, d]]
    gx = np.arange(ring2d[:, 0].min(), ring2d[:, 0].max(), s)
    gy = np.arange(ring2d[:, 1].min(), ring2d[:, 1].max(), s)
    G = np.array([(x, y) for x in gx for y in gy])
    dmin, _ = cKDTree(ring2d).query(G)
    G = G[_contains(ring2d, G) & (dmin > 0.6 * s)]
    for top in (False, True):
        z = H / 2 if top else -H / 2
        ids = list(side[L] if top else side[0]) + [add((*p, z)) for p in G]
        for t in Delaunay(np.vstack([ring2d, G])).simplices:
            faces.append([ids[i] for i in t])
    m = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _circle(r, s):
    n = max(24, int(np.ceil(2 * np.pi * r / s)))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def _rrect(L, W, r, s):
    pts = []
    for cx, cy, a0 in [(L / 2 - r, W / 2 - r, 0), (-(L / 2 - r), W / 2 - r, 90), (-(L / 2 - r), -(W / 2 - r), 180),
                       (L / 2 - r, -(W / 2 - r), 270)]:
        k = max(6, int(np.ceil((np.pi / 2 * r) / s)))
        for t in np.radians(np.linspace(a0, a0 + 90, k + 1)):
            pts.append((cx + r * np.cos(t), cy + r * np.sin(t)))
        nxt = {0: (-(L / 2 - r), W / 2), 90: (-L / 2, -(W / 2 - r)), 180: (L / 2 - r, -W / 2), 270: (L / 2, W / 2 - r)}[a0]
        p0, p1 = np.array(pts[-1]), np.array(nxt)
        m_ = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / s)))
        for i in range(1, m_):
            pts.append(tuple(p0 + (p1 - p0) * i / m_))
    return np.array(pts)


def polyhedron(hull, s):
    """Even triangulation of a convex polyhedron (per planar facet, shared edge samples)."""
    from scipy.spatial import Delaunay, cKDTree

    verts = [tuple(v) for v in hull.vertices]
    edge_pts = {}

    def edge(a, b):
        k = (min(a, b), max(a, b))
        if k not in edge_pts:
            p, q = hull.vertices[k[0]], hull.vertices[k[1]]
            n = max(1, int(np.ceil(np.linalg.norm(q - p) / s)))
            ids = [k[0]]
            for i in range(1, n):
                verts.append(tuple(p + (q - p) * i / n))
                ids.append(len(verts) - 1)
            ids.append(k[1])
            edge_pts[k] = ids
        ids = edge_pts[k]
        return ids if a == k[0] else ids[::-1]

    faces = []
    groups = [(hull.facets_normal[i], hull.facets_boundary[i]) for i in range(len(hull.facets))]
    inf = set(np.concatenate(hull.facets)) if len(hull.facets) else set()
    for f in range(len(hull.faces)):
        if f not in inf:
            t = hull.faces[f]
            groups.append((hull.face_normals[f], np.array([[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])))
    for normal, bnd in groups:
        nxt = {}
        for a, b in bnd:
            nxt.setdefault(a, []).append(b)
            nxt.setdefault(b, []).append(a)
        start = bnd[0][0]
        loop, prev, cur = [start], None, start
        while True:
            nb = [x for x in nxt[cur] if x != prev]
            if not nb:
                break
            prev, cur = cur, nb[0]
            if cur == start:
                break
            loop.append(cur)
        ring = []
        for a, b in zip(loop, loop[1:] + loop[:1]):
            ring += edge(a, b)[:-1]
        u = np.cross(normal, [1, 0, 0] if abs(normal[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        w = np.cross(normal, u)
        P = np.array([verts[i] for i in ring])
        xy = np.stack([P @ u, P @ w], 1)
        gx = np.arange(xy[:, 0].min(), xy[:, 0].max(), s)
        gy = np.arange(xy[:, 1].min(), xy[:, 1].max(), s)
        G = np.array([(x, y) for x in gx for y in gy]).reshape(-1, 2)
        if len(G):
            G = G[_contains(xy, G) & (cKDTree(xy).query(G)[0] > 0.6 * s)]
        off = P.mean(0) @ normal
        ids = list(ring)
        for x, y in G:
            verts.append(tuple(u * x + w * y + normal * off))
            ids.append(len(verts) - 1)
        for t in Delaunay(np.vstack([xy, G]) if len(G) else xy).simplices:
            faces.append([ids[i] for i in t])
    m = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    trimesh.repair.fix_normals(m)
    return m


def cube(s=40.0, size=1.5):
    return polyhedron(trimesh.creation.box((s, s, s)), size)


def chamfer_cube(s=40.0, c=5.0, size=1.5):
    a, b = s / 2, s / 2 - c
    pts = set()
    for p in itertools.permutations([a, b, b]):
        for sg in itertools.product([1, -1], repeat=3):
            pts.add(tuple(np.multiply(p, sg)))
    return polyhedron(trimesh.convex.convex_hull(np.array(list(pts))), size)


def cylinder(r=15.0, h=40.0, size=1.2):
    return extrude_convex(_circle(r, size), h, size)


def fillet_box(L=60, W=40, H=25, r=6, size=1.2):
    return extrude_convex(_rrect(L, W, r, size), H, size)


def noisy(m, sigma=0.05, seed=0):
    m = m.copy()
    m.vertices = m.vertices + np.random.default_rng(seed).normal(0, sigma, m.vertices.shape)
    return m


# ------------------------------------------------------------- metrics

def crease_points(m, angle=30.0, step=0.5):
    """Points along the sharp edges (dihedral > angle) of a clean shape."""
    E = m.face_adjacency_edges[m.face_adjacency_angles > np.radians(angle)]
    V = m.vertices
    pts = []
    for a, b in E:
        p, q = V[a], V[b]
        n = max(2, int(np.linalg.norm(q - p) / step))
        pts.append(p + np.linspace(0, 1, n)[:, None] * (q - p))
    return np.vstack(pts) if pts else np.zeros((0, 3))


def edge_distance(points, V, polys):
    """Distance from each point to the nearest polygon edge of (V, polys): one side of the
    crease Hausdorff distance (how far the original sharp edges are from the quad edges)."""
    from scipy.spatial import cKDTree

    E = set()
    for p in polys:
        for i in range(len(p)):
            E.add(tuple(sorted((p[i], p[(i + 1) % len(p)]))))
    E = np.array(sorted(E))
    A, B = V[E[:, 0]], V[E[:, 1]]
    mid = (A + B) / 2
    _, idx = cKDTree(mid).query(points, k=min(16, len(mid)))
    idx = np.asarray(idx).reshape(len(points), -1)
    a, b = A[idx], B[idx]
    ab = b - a
    p = points[:, None, :]
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0, 1)
    return np.linalg.norm(a + t[..., None] * ab - p, axis=-1).min(axis=1)
