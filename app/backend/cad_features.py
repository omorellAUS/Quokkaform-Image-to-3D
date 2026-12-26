"""
Feature-aligned, flat-grouped CAD quad remesh (used by cad_quads.cad_quad_mesh).

Instant Meshes on its own follows a smooth orientation field: quads run
across chamfers and the sharp edges of a part get rounded off. Here the
surface is split into patches first and every patch is remeshed with its
boundary held fixed, so quad edges run along the features and sharp edges
stay sharp:

1. segment():   crease edges = dihedral angle above the feature angle
                (default 30 deg). With "Group flat faces", flat regions are
                grown from the flattest faces: neighbours whose (lightly
                smoothed) normal stays within the flatness angle of the
                region normal and that lie within a distance tolerance of
                the region plane. The rest is split into curved patches at
                the creases. Patches that are too small for the quad size
                are merged into the neighbour they share most edge with.
2. chains:      the patch borders (creases and flat-region outlines) as
                polylines between corners, resampled at 2 x the final quad
                size. Neighbouring patches use the SAME samples, which is
                what keeps the result watertight. Samples lie exactly on
                the original crease polylines.
3. per patch:   Instant Meshes (pynanoinstantmeshes, BSD-3-Clause) with
                align_to_boundaries on the patch alone -> a quad grid whose
                edges follow the patch outline. The outer ring of that grid
                is dropped and the rest is zipped to the fixed boundary
                samples (triangle strip, paired into quads). Small patches
                are filled straight from their outline (earcut, ISC).
                Adaptive density: flat patches get quads twice as large as
                curved ones; the overall count still hits the target.
4. subdivide:   one regular split (n-gon -> n quads through edge midpoints
                and the face centre) makes everything quads; midpoints on
                a feature chain are put back onto the chain, all other new
                points are projected onto the original surface, then two
                rounds of tangential smoothing (features held fixed).

Every quad keeps its patch, so the OBJ gets one group per region
(flat_001 ..., curved_001 ...). Anything unexpected raises FeatureError and
cad_quads falls back to the plain uniform remesh (groups still assigned).
No GPL code anywhere.
"""

import contextlib
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

FEATURE_ANGLE = 30.0     # degrees: dihedral above this = crease
FLAT_ANGLE = 5.0         # degrees: normal deviation allowed inside a flat region
FLAT_SMOOTH_ROUNDS = 3   # normal smoothing (1-ring rounds, never across creases) before the flat test
FLAT_PCT = 0.9           # percentile of neighbour normal angles that must be under FLAT_ANGLE
FLAT_RHO = 0.04          # flat test radius, fraction of the bounding-box diagonal
# Hard-surface models (after sharpen.py): panels are small next to the model, so the
# flat test looks at a smaller neighbourhood and tolerates a few stray normals
HARD_SURFACE_FLAT_TEST = dict(FLAT_SMOOTH_ROUNDS=3, FLAT_PCT=0.75, FLAT_RHO=0.01)
ADAPTIVE_FLAT_SCALE = 2.0  # flat quads are this much larger (edge length) than curved


SOFT_CHAIN_ANGLE = np.radians(20.0)  # patch borders below this dihedral are smoothed


class FeatureError(RuntimeError):
    """The feature-aligned remesh could not be built for this mesh."""


class ShortLoop(FeatureError):
    """A patch outline got fewer than 3 samples: these chains need one more segment."""

    def __init__(self, chains):
        super().__init__("border loop with fewer than 3 samples")
        self.chains = chains


# --------------------------------------------------------------- 1. segmentation

def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(pairs) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _relabel(labels: np.ndarray) -> np.ndarray:
    _, inv = np.unique(labels, return_inverse=True)
    return inv.reshape(-1)


def segment(m: trimesh.Trimesh, h: float, align: bool = True, feature_angle: float = FEATURE_ANGLE,
            group_flat: bool = True, flat_angle: float = FLAT_ANGLE, flat_tol: Optional[float] = None
            ) -> Tuple[np.ndarray, Dict[int, str], int]:
    """Face labels, {label: 'flat' | 'curved'} and the number of crease edges (cached on
    the mesh, so the uniform fallback does not segment the same mesh twice)."""
    key = (len(m.faces), round(float(h), 9), bool(align), float(feature_angle), bool(group_flat),
           float(flat_angle), flat_tol, FLAT_SMOOTH_ROUNDS, FLAT_PCT, FLAT_RHO)
    cache = m.metadata.get("_segment_cache")
    if cache and cache[0] == key:
        labels, kinds, n = cache[1]
        return labels.copy(), dict(kinds), n
    out = _segment(m, h, align, feature_angle, group_flat, flat_angle, flat_tol)
    m.metadata["_segment_cache"] = (key, (out[0].copy(), dict(out[1]), out[2]))
    return out


def _segment(m, h, align, feature_angle, group_flat, flat_angle, flat_tol):
    F = len(m.faces)
    adj = m.face_adjacency
    ang = m.face_adjacency_angles
    crease = (ang > np.radians(feature_angle)) if align else np.zeros(len(adj), bool)
    diag = float(np.linalg.norm(m.extents))
    if crease.any():
        crease = _clean_creases(m, crease, min_len=max(4.0 * h, 0.1 * diag))
    smooth_pairs = adj[~crease]
    comp = _components(F, smooth_pairs)
    area = m.area_faces
    total = float(area.sum())
    kinds: Dict[int, str] = {}
    if not group_flat:
        labels = comp.copy()
        flat = np.zeros(F, bool)
    else:
        n = m.face_normals
        # light smoothing (1 ring, never across a crease) against scan / TRELLIS noise
        ns = n.copy()
        for _ in range(FLAT_SMOOTH_ROUNDS):  # rounds of 1-ring averaging
            acc = ns * area[:, None]
            np.add.at(acc, smooth_pairs[:, 0], ns[smooth_pairs[:, 1]] * area[smooth_pairs[:, 1], None])
            np.add.at(acc, smooth_pairs[:, 1], ns[smooth_pairs[:, 0]] * area[smooth_pairs[:, 0], None])
            ns = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
        # a face is a flat candidate if the surface stays within the flatness angle
        # over a neighbourhood of radius rho (a cylinder of radius r has rho/r rad)
        c = m.triangles_center
        rho = max(FLAT_RHO * diag, 2.0 * float(np.sqrt(np.median(area))))
        rng = np.random.default_rng(0)
        sample = np.arange(F) if F <= 12000 else rng.choice(F, 12000, replace=False)
        from scipy.spatial import cKDTree

        tree = cKDTree(c[sample])
        k = min(48, len(sample))
        dist, idx = tree.query(c, k=k, distance_upper_bound=rho)
        if k == 1:
            dist, idx = dist[:, None], idx[:, None]
        valid = np.isfinite(dist)
        idx_c = np.where(valid, idx, 0)
        nb = sample[idx_c]
        same = valid & (comp[nb] == comp[:, None])
        cosang = np.einsum("ij,ikj->ik", ns, ns[nb])
        angs = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        # 90th percentile of the valid angles per row (np.nanpercentile, vectorised: that
        # one loops over rows in Python and warned on rows with no valid neighbour)
        srt = np.sort(np.where(same, angs, np.inf), axis=1)
        cnt = same.sum(1)
        pos = FLAT_PCT * np.maximum(cnt - 1, 0)
        lo_i = np.floor(pos).astype(int)
        hi_i = np.minimum(lo_i + 1, np.maximum(cnt - 1, 0))
        rows = np.arange(len(srt))
        a_lo, a_hi = srt[rows, lo_i], srt[rows, hi_i]
        dev = np.where(cnt > 0, a_lo + (pos - lo_i) * np.where(np.isfinite(a_hi), a_hi - a_lo, 0.0), 0.0)
        cand = dev < flat_angle
        tol = flat_tol if flat_tol else max(0.004 * diag, 1e-6)
        cos_lim = np.cos(np.radians(flat_angle))
        nbrs = [[] for _ in range(F)]
        for a, b in smooth_pairs:
            nbrs[a].append(b)
            nbrs[b].append(a)
        labels = np.full(F, -1, np.int64)
        order = np.lexsort((-area, dev))
        min_flat = max(0.001 * total, 0.5 * (2 * h) ** 2)
        V = m.vertices
        faces = m.faces
        next_label = 0
        flat = np.zeros(F, bool)
        for seed in order:
            if not cand[seed] or labels[seed] != -1:
                continue
            members = [seed]
            labels[seed] = next_label
            nr = n[seed] * area[seed]
            pr = c[seed] * area[seed]
            ar = area[seed]
            normal, point = n[seed].copy(), c[seed].copy()
            refit = 8
            stack = [seed]
            while stack:
                f = stack.pop()
                for g in nbrs[f]:
                    if labels[g] != -1 or not cand[g]:
                        continue
                    if float(ns[g] @ normal) < cos_lim:
                        continue
                    if np.abs((V[faces[g]] - point) @ normal).max() > tol:
                        continue
                    labels[g] = next_label
                    members.append(g)
                    stack.append(g)
                    nr += n[g] * area[g]
                    pr += c[g] * area[g]
                    ar += area[g]
                    if len(members) >= refit:
                        refit *= 2
                        normal = nr / max(np.linalg.norm(nr), 1e-12)
                        point = pr / ar
            if ar >= min_flat:
                flat[members] = True
                kinds[next_label] = "flat"
                next_label += 1
            else:
                labels[members] = -2   # too small to be a flat face: never re-grown from its other faces
        labels[labels == -2] = -1
        rest = ~flat
        # curved patches: what is left, split at creases and at flat outlines
        pairs = smooth_pairs[rest[smooth_pairs[:, 0]] & rest[smooth_pairs[:, 1]]]
        cc = _components(F, pairs)
        labels[rest] = next_label + _relabel(cc[rest])
    labels = _relabel(labels)
    if group_flat:
        kinds = {}
        for lb in np.unique(labels):
            kinds[int(lb)] = "flat" if flat[labels == lb].all() else "curved"
    else:
        kinds = {int(lb): "curved" for lb in np.unique(labels)}
    labels, kinds = _merge_small(m, labels, kinds, min_area=max(0.3 * (2 * h) ** 2, 0.002 * total))
    labels, kinds = _fix_pinches(m, labels, kinds)
    return labels, kinds, int(crease.sum())


def _fix_pinches(m, labels, kinds, rounds=20):
    """A patch whose outline touches itself at a vertex (noisy region borders) cannot be
    filled as a disc: move the smaller fans of faces at such a vertex to a neighbour patch."""
    labels = labels.copy()
    faces = m.faces
    adj = m.face_adjacency
    nbr = defaultdict(list)
    for a, b in adj:
        nbr[a].append(b)
        nbr[b].append(a)
    vf = defaultdict(list)
    for f, tri in enumerate(faces):
        for v in tri:
            vf[v].append(f)
    for _ in range(rounds):
        changed = False
        for v, fl in vf.items():
            labs = labels[fl]
            for lb in set(labs.tolist()):
                fs = [f for f in fl if labels[f] == lb]
                if len(fs) == len(fl):
                    continue
                # fans of patch lb around v: connected through edges that contain v
                fset = set(fs)
                fans, seen = [], set()
                for f in fs:
                    if f in seen:
                        continue
                    fan, stack = [], [f]
                    seen.add(f)
                    while stack:
                        g = stack.pop()
                        fan.append(g)
                        for q in nbr[g]:
                            if q in fset and q not in seen and len(set(faces[q]) & set(faces[g]) & {v}) == 1:
                                seen.add(q)
                                stack.append(q)
                    fans.append(fan)
                if len(fans) < 2:
                    continue
                fans.sort(key=len, reverse=True)
                for fan in fans[1:]:
                    for g in fan:
                        other = [labels[q] for q in nbr[g] if labels[q] != lb]
                        if other:
                            labels[g] = max(set(other), key=other.count)
                            changed = True
        if not changed:
            break
    new = _relabel(labels)
    old_of = {int(n_): int(o) for o, n_ in zip(labels, new)}
    return new, {int(k): kinds.get(old_of[int(k)], "curved") for k in np.unique(new)}


def _clean_creases(m, crease, min_len):
    """Drop crease edges that do not belong to a crease line of some length
    (noise makes short, isolated sharp edges; real features form long lines)."""
    e = m.face_adjacency_edges[crease]
    if len(e) == 0:
        return crease
    verts, inv = np.unique(e.reshape(-1), return_inverse=True)
    pairs = inv.reshape(-1, 2)
    comp = _components(len(verts), pairs)
    L = np.linalg.norm(m.vertices[e[:, 0]] - m.vertices[e[:, 1]], axis=1)
    ecomp = comp[pairs[:, 0]]
    total = np.bincount(ecomp, weights=L)
    keep = total[ecomp] >= min_len
    out = crease.copy()
    out[np.nonzero(crease)[0][~keep]] = False
    return out


def _merge_small(m, labels, kinds, min_area):
    """Merge patches smaller than min_area into the neighbour with the longest shared border."""
    area = m.area_faces
    adj = m.face_adjacency
    elen = np.linalg.norm(m.vertices[m.face_adjacency_edges[:, 0]] - m.vertices[m.face_adjacency_edges[:, 1]], axis=1)
    for _ in range(50):
        pa = defaultdict(float)
        np_area = np.bincount(labels, weights=area)
        la, lb = labels[adj[:, 0]], labels[adj[:, 1]]
        diff = la != lb
        for a, b, L in zip(la[diff], lb[diff], elen[diff]):
            pa[(a, b)] += L
            pa[(b, a)] += L
        small = [lb_ for lb_ in np.argsort(np_area) if np_area[lb_] < min_area and np_area[lb_] > 0]
        if not small or len(np_area[np_area > 0]) <= 1:
            break
        changed = False
        taken = set()
        for s in small:
            if s in taken:
                continue
            best = None
            for (a, b), L in pa.items():
                if a == s and b not in taken and (best is None or L > best[1]):
                    best = (b, L)
            if best is None:
                continue
            tgt = best[0]
            labels = np.where(labels == s, tgt, labels)
            if kinds.get(tgt) != "flat" or kinds.get(s) != "flat":
                kinds[tgt] = "curved" if np_area[s] > 0.5 * np_area[tgt] and kinds.get(s) == "curved" else kinds.get(tgt, "curved")
            taken.update((s, tgt))
            changed = True
        if not changed:
            break
    new = _relabel(labels)
    old_of = {int(n_): int(o) for o, n_ in zip(labels, new)}
    return new, {int(k): kinds.get(old_of[int(k)], "curved") for k in np.unique(new)}


# --------------------------------------------------------------- 2. border chains

class Chains:
    """Patch borders as polylines between corners, resampled with shared vertex ids."""

    def __init__(self, m: trimesh.Trimesh, labels: np.ndarray, h_of: Dict[int, float],
                 min_seg: Optional[Dict[int, int]] = None):
        self.m = m
        self.min_seg = min_seg or {}
        V = m.vertices
        adj = m.face_adjacency
        e = m.face_adjacency_edges
        diff = labels[adj[:, 0]] != labels[adj[:, 1]]
        bedges = e[diff]
        self.edge_labels = {}
        self.edge_angle = {}
        for (a, b), (fa, fb), ang in zip(bedges, adj[diff], m.face_adjacency_angles[diff]):
            self.edge_labels[(min(a, b), max(a, b))] = (labels[fa], labels[fb])
            self.edge_angle[(min(a, b), max(a, b))] = float(ang)
        nbr = defaultdict(list)
        for a, b in bedges:
            nbr[a].append(b)
            nbr[b].append(a)
        vlabels = defaultdict(set)
        for f, lb in enumerate(labels):
            for v in m.faces[f]:
                vlabels[v].add(lb)
        corner = {v for v in nbr if len(nbr[v]) != 2 or len(vlabels[v]) >= 3}
        self.pos: List[np.ndarray] = []
        self.vid: Dict[int, int] = {}      # original corner vertex -> coarse id
        self.chains = []                   # dict(orig=[...], ids=[...], mids={(i,j): pos})
        self.seg_mid: Dict[Tuple[int, int], np.ndarray] = {}
        self.fixed: set = set()
        used = set()

        def key(a, b):
            return (min(a, b), max(a, b))

        def walk(start, nxt):
            path = [start, nxt]
            used.add(key(start, nxt))
            while path[-1] not in corner and path[-1] != start:
                cur, prev = path[-1], path[-2]
                cands = [w for w in nbr[cur] if w != prev and key(cur, w) not in used]
                if not cands:
                    break
                used.add(key(cur, cands[0]))
                path.append(cands[0])
            return path

        for c in sorted(corner):
            for w in nbr[c]:
                if key(c, w) not in used:
                    self._add(walk(c, w), h_of)
        for v in sorted(nbr):  # closed loops without corners (e.g. a cylinder rim)
            for w in nbr[v]:
                if key(v, w) not in used:
                    corner.add(v)
                    self._add(walk(v, w), h_of)
        self.corner = corner
        # directed lookup: (first, second) original vertex -> (chain, forward?)
        self.lookup = {}
        for ci, ch in enumerate(self.chains):
            o = ch["orig"]
            self.lookup[(o[0], o[1])] = (ci, True)
            self.lookup[(o[-1], o[-2])] = (ci, False)

    def _id_for_corner(self, v):
        if v not in self.vid:
            self.vid[v] = len(self.pos)
            self.pos.append(self.m.vertices[v].copy())
            self.fixed.add(self.vid[v])
        return self.vid[v]

    def _smooth_chain(self, P, sigma, closed):
        """Soft (tangent) borders follow the mesh's triangle edges and zig-zag: smooth them
        along their length (Gaussian, sigma ~ the quad size), keep the ends, project back."""
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = cum[-1]
        if L <= 0:
            return P
        Q = P.copy()
        n = len(P)
        for i0 in range(0, n, 512):
            t = cum[i0:i0 + 512, None]
            d = np.abs(t - cum[None, :])
            if closed:
                d = np.minimum(d, L - d)
                sig = np.full((len(t), 1), sigma)
            else:  # taper towards the fixed ends
                sig = np.maximum(np.minimum(sigma, np.minimum(t, L - t) / 2.0), 1e-9)
            w = np.exp(-0.5 * (d / sig) ** 2)
            w[d > 3 * sig] = 0.0
            Q[i0:i0 + 512] = (w @ P) / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        if not closed:
            Q[0], Q[-1] = P[0], P[-1]
        else:
            Q[-1] = Q[0]
        cp, _, _ = trimesh.proximity.closest_point(self.m, Q)
        if not closed:
            cp[0], cp[-1] = P[0], P[-1]
        else:
            cp[-1] = cp[0]
        return cp

    def _add(self, path, h_of):
        V = self.m.vertices
        a, b = path[0], path[1]
        la, lb = self.edge_labels[(min(a, b), max(a, b))]
        sp = 2.0 * min(h_of[la], h_of[lb])
        P = V[path]
        closed = path[0] == path[-1]
        angs = [self.edge_angle.get((min(x, y), max(x, y)), 0.0) for x, y in zip(path, path[1:])]
        if len(path) > 3 and float(np.median(angs)) < SOFT_CHAIN_ANGLE:
            P = self._smooth_chain(P, sp, closed)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        n = max(1, int(round(L / sp)), self.min_seg.get(len(self.chains), 1))
        if closed:
            n = max(n, 3)

        def at(t):
            i = int(np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(seg) - 1))
            u = 0.0 if seg[i] == 0 else (t - cum[i]) / seg[i]
            return P[i] + u * (P[i + 1] - P[i])

        ids = [self._id_for_corner(path[0])]
        for i in range(1, n):
            ids.append(len(self.pos))
            self.pos.append(at(L * i / n))
            self.fixed.add(ids[-1])
        ids.append(self._id_for_corner(path[-1]))
        for i in range(n):
            self.seg_mid[(min(ids[i], ids[i + 1]), max(ids[i], ids[i + 1]))] = at(L * (i + 0.5) / n)
        self.chains.append(dict(orig=list(path), ids=ids, labels=(la, lb), length=L))

    def patch_loops(self, faces_of_patch: np.ndarray) -> List[List[int]]:
        """Boundary loops of a patch as coarse ids, oriented like the patch's faces."""
        F = self.m.faces[faces_of_patch]
        nxt: Dict[int, List[int]] = defaultdict(list)
        border = self.edge_labels
        for f in F:
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                if (min(a, b), max(a, b)) in border:
                    nxt[a].append(b)
        if any(len(v) > 1 for v in nxt.values()):
            raise FeatureError("a patch touches itself at a vertex")
        loops, seen = [], set()
        for s in list(nxt):
            if s in seen:
                continue
            loop, cur = [s], nxt[s][0]
            seen.add(s)
            while cur != s:
                if cur in seen or cur not in nxt:
                    raise FeatureError("open patch border")
                seen.add(cur)
                loop.append(cur)
                cur = nxt[cur][0]
            loops.append(loop)
        out = []
        for loop in loops:
            n = len(loop)
            starts = [i for i, v in enumerate(loop) if v in self.corner]
            if not starts:
                raise FeatureError("border loop without a corner")
            i0 = starts[0]
            ids: List[int] = []
            i = i0
            steps = 0
            while True:
                a, b = loop[i % n], loop[(i + 1) % n]
                if (a, b) not in self.lookup:
                    raise FeatureError("border chain not found")
                ci, fwd = self.lookup[(a, b)]
                ch = self.chains[ci]
                seq = ch["ids"] if fwd else ch["ids"][::-1]
                ids.extend(seq[:-1])
                i += len(ch["orig"]) - 1
                steps += len(ch["orig"]) - 1
                if steps >= n:
                    break
            if steps != n:
                raise FeatureError("border chains do not close")
            if len(ids) < 3:
                raise ShortLoop(sorted({self.lookup[(loop[j], loop[(j + 1) % n])][0] for j in range(n)
                                        if (loop[j], loop[(j + 1) % n]) in self.lookup}))
            out.append(ids)
        return out


# --------------------------------------------------------------- 3. patch fills

def _orient_like(polys, pos, ref_normal):
    out = []
    for p in polys:
        q = pos[p]
        nrm = np.zeros(3)
        for i in range(len(q)):
            nrm += np.cross(q[i], q[(i + 1) % len(q)])
        out.append(list(p) if nrm @ ref_normal >= 0 else list(p)[::-1])
    return out


def _pair_triangles(tris: List[List[int]], pos) -> List[List[int]]:
    """Greedy: merge two triangles sharing an edge into a quad where the quad is decent."""
    if len(tris) < 2:
        return [list(t) for t in tris]
    edge_owner: Dict[Tuple[int, int], int] = {}
    for ti, t in enumerate(tris):
        for k in range(3):
            edge_owner[(t[k], t[(k + 1) % 3])] = ti
    cands = []
    for ti, t in enumerate(tris):
        for k in range(3):
            u, v, a = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            tj = edge_owner.get((v, u))
            if tj is None or tj <= ti:
                continue
            s = tris[tj]
            b = [x for x in s if x not in (u, v)]
            if len(b) != 1:
                continue
            quad = [u, b[0], v, a]
            q = pos[quad]
            angs = []
            ok = True
            for i in range(4):
                d1 = q[(i - 1) % 4] - q[i]
                d2 = q[(i + 1) % 4] - q[i]
                n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
                if n1 < 1e-12 or n2 < 1e-12:
                    ok = False
                    break
                angs.append(np.degrees(np.arccos(np.clip(d1 @ d2 / (n1 * n2), -1, 1))))
            if not ok or max(angs) > 165 or min(angs) < 15:
                continue
            na = np.cross(q[1] - q[0], q[3] - q[0])
            nb_ = np.cross(q[3] - q[2], q[1] - q[2])
            if na @ nb_ <= 0:
                continue
            cands.append((sum(abs(x - 90) for x in angs), ti, tj, quad))
    cands.sort(key=lambda c: c[0])
    used = set()
    out = []
    for _, ti, tj, quad in cands:
        if ti in used or tj in used:
            continue
        used.update((ti, tj))
        out.append(quad)
    out.extend(list(t) for i, t in enumerate(tris) if i not in used)
    return out


def _zip(outer: List[int], inner: List[int], pos) -> List[List[int]]:
    """Triangle strip between a fixed outer loop and an inner loop (same rotational sense)."""
    n, mm = len(outer), len(inner)
    P = pos
    j0 = int(np.argmin(np.linalg.norm(P[inner] - P[outer[0]], axis=1)))
    I = inner[j0:] + inner[:j0]
    tris = []
    k = j = 0
    while k < n or j < mm:
        o, o1 = outer[k % n], outer[(k + 1) % n]
        i, i1 = I[j % mm], I[(j + 1) % mm]
        if k >= n:
            adv_outer = False
        elif j >= mm:
            adv_outer = True
        else:
            adv_outer = np.linalg.norm(P[o1] - P[i]) <= np.linalg.norm(P[o] - P[i1])
        if adv_outer:
            tris.append([o, o1, i])
            k += 1
        else:
            tris.append([o, i1, i])
            j += 1
    return tris


def _boundary_loops_of(polys: List[List[int]]) -> List[List[int]]:
    cnt = defaultdict(int)
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            cnt[(min(a, b), max(a, b))] += 1
    nxt = defaultdict(list)
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            if cnt[(min(a, b), max(a, b))] == 1:
                nxt[a].append(b)
    if any(len(v) > 1 for v in nxt.values()):
        return None
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, cur = [s], nxt[s][0]
        seen.add(s)
        while cur != s:
            if cur in seen or cur not in nxt:
                return None
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur][0]
        loops.append(loop)
    return loops


def _unpinch(polys: List[List[int]], rounds: int = 4) -> List[List[int]]:
    """Drop faces at vertices where the open border touches itself (Instant Meshes does
    this now and then on noisy patches) until the border is a set of simple loops."""
    for _ in range(rounds):
        if _boundary_loops_of(polys) is not None:
            return polys
        cnt = defaultdict(int)
        for p in polys:
            for a, b in zip(p, p[1:] + p[:1]):
                cnt[(min(a, b), max(a, b))] += 1
        out_deg = defaultdict(int)
        for p in polys:
            for a, b in zip(p, p[1:] + p[:1]):
                if cnt[(min(a, b), max(a, b))] == 1:
                    out_deg[a] += 1
        bad = {v for v, d in out_deg.items() if d > 1}
        if not bad:
            return polys
        polys = [p for p in polys if not any(i in bad for i in p)]
    return polys


def _loop_area_vec(pos, loop):
    q = pos[loop]
    return 0.5 * np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)


def _earcut_fill(loops: List[List[int]], pos, normal) -> List[List[int]]:
    import mapbox_earcut as earcut

    nrm = normal / max(np.linalg.norm(normal), 1e-12)
    a = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nrm, a)
    u /= np.linalg.norm(u)
    w = np.cross(nrm, u)
    areas = [float(_loop_area_vec(pos, lp) @ nrm) for lp in loops]
    order = np.argsort([-abs(x) for x in areas])
    ids, rings = [], []
    for oi in order:
        ids.extend(loops[oi])
        rings.append(len(ids))
    xy = np.stack([pos[ids] @ u, pos[ids] @ w], axis=1).astype(np.float64)
    tri = np.asarray(earcut.triangulate_float64(xy, np.asarray(rings, dtype=np.uint32))).reshape(-1, 3)
    if len(tri) == 0:
        raise FeatureError("earcut could not fill a patch")
    tris = [[ids[a], ids[b], ids[c]] for a, b, c in tri]
    return _orient_like(tris, pos, nrm)


def _plane_basis(normal, pts):
    nrm = normal / max(np.linalg.norm(normal), 1e-12)
    # in-plane axes along the longest border segment, so the grid lines up with the outline
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    d = d - np.outer(d @ nrm, nrm)
    u = d[int(np.argmax(np.linalg.norm(d, axis=1)))]
    if np.linalg.norm(u) < 1e-12:
        a = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(nrm, a)
    u = u / np.linalg.norm(u)
    return nrm, u, np.cross(nrm, u)


def _small_fill(loops, pos_list, normal, h):
    """Planar-ish patch: Delaunay of the border samples plus an interior grid
    (accepted only if every border segment survives), else earcut."""
    pos = np.asarray(pos_list)
    try:
        from scipy.spatial import Delaunay
        from shapely.geometry import Point, Polygon

        nrm, u, w = _plane_basis(normal, pos[loops[0]])
        xy = {i: (pos[i] @ u, pos[i] @ w) for lp in loops for i in lp}
        areas = [abs(float(_loop_area_vec(pos, lp) @ nrm)) for lp in loops]
        oi = int(np.argmax(areas))
        poly = Polygon([xy[i] for i in loops[oi]], [[xy[i] for i in lp] for k, lp in enumerate(loops) if k != oi])
        if not poly.is_valid or poly.area <= 0:
            raise FeatureError("invalid outline")
        sp = 2 * h
        x0, y0, x1, y1 = poly.bounds
        gx = np.arange(x0 + sp / 2, x1, sp)
        gy = np.arange(y0 + sp / 2, y1, sp)
        inner = [(x, y) for x in gx for y in gy
                 if poly.contains(Point(x, y)) and poly.exterior.distance(Point(x, y)) > 0.55 * sp
                 and all(r.distance(Point(x, y)) > 0.55 * sp for r in poly.interiors)]
        ids = [i for lp in loops for i in lp]
        pts2 = np.array([xy[i] for i in ids] + inner)
        tri = Delaunay(pts2).simplices
        cen = pts2[tri].mean(axis=1)
        keep = [t for t, c in zip(tri, cen) if poly.contains(Point(*c))]
        # project the new interior points back to 3D on the patch plane
        base = len(pos_list)
        c0 = pos[ids].mean(axis=0)
        off = float(c0 @ nrm)
        for x, y in inner:
            pos_list.append(u * x + w * y + nrm * off)
        gid = ids + list(range(base, base + len(inner)))
        tris = [[gid[a], gid[b], gid[c]] for a, b, c in keep]
        have = set()
        for t in tris:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                have.add((min(a, b), max(a, b)))
        need = {(min(a, b), max(a, b)) for lp in loops for a, b in zip(lp, lp[1:] + lp[:1])}
        P = np.asarray(pos_list)
        tris = _orient_like(tris, P, nrm)
        areas_t = [np.linalg.norm(np.cross(P[b] - P[a], P[c] - P[a])) for a, b, c in tris]
        if need <= have and len(tris) == len(keep) and min(areas_t) > 1e-9 * sp * sp:
            return _pair_triangles(tris, P)
        del pos_list[base:]
    except FeatureError:
        pass
    except Exception:
        pass
    return _pair_triangles(_earcut_fill(loops, np.asarray(pos_list), normal), np.asarray(pos_list))


def _im(sub: trimesh.Trimesh, face_count: int):
    import pynanoinstantmeshes as pim

    from .cad_quads import _quiet_stdout

    with _quiet_stdout():
        v, f = pim.remesh(np.ascontiguousarray(sub.vertices, dtype=np.float32),
                          np.ascontiguousarray(sub.faces, dtype=np.uint32), vertex_count=-1,
                          face_count=max(int(face_count), 4), align_to_boundaries=True, deterministic=True)
    return np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)


PATCH_BBOX_MIN_RATIO = 0.85  # every non-degenerate 3D axis of a filled patch must keep >= 85% of sub.extents


def _fill_preserves_bounds(sub: trimesh.Trimesh, polys: List[List[int]], pos_list: List[np.ndarray],
                           h: float, min_ratio: float = PATCH_BBOX_MIN_RATIO) -> bool:
    """Verify a patch fill retains X, Y, and Z extents of sub independently (blocks 2D planar collapse)."""
    if not polys or len(sub.vertices) == 0:
        return False
    used = sorted({i for p in polys for i in p})
    if not used:
        return False
    pts = np.asarray(pos_list, dtype=np.float64)[used]
    out_ext = pts.max(axis=0) - pts.min(axis=0)
    sub_ext = np.asarray(sub.extents, dtype=np.float64)
    thresh = max(2.0 * float(h), 1e-3)
    for d in range(3):
        if sub_ext[d] > thresh and out_ext[d] < min_ratio * sub_ext[d]:
            return False
    return True


def _fill_patch(sub: trimesh.Trimesh, loops: List[List[int]], pos_list: List[np.ndarray], h: float,
                normal: np.ndarray) -> List[List[int]]:
    """Polygons (coarse ids, appending new vertices to pos_list) covering one patch."""
    expected = sub.area / (2 * h) ** 2
    if len(loops) == 2 and expected < 14:  # a small band: rows of quads between its two outlines
        out = _loft(sub, loops[0], loops[1], pos_list, h)
        if _fill_preserves_bounds(sub, out, pos_list, h):
            return out
    if loops and expected < 14:
        trial = list(pos_list)
        out = _safe_small_fill(loops, trial, normal, h)
        if out and _fill_preserves_bounds(sub, out, trial, h):
            pos_list.extend(trial[len(pos_list):])
            return out
    # Instant Meshes sometimes gives a grid with an extra hole, one that will not zip, or
    # (rarely, on noisy patches) one far too dense: nearby sizes usually work. Each try
    # works on a copy of the vertex list; the first with a sensible count is kept, else
    # the closest to the expected count.
    cands = []

    def attempt(factor):
        trial = list(pos_list)
        out = _im_fill(sub, loops, trial, h / factor, expected * factor * factor, h)
        if out is None or not _fill_preserves_bounds(sub, out, trial, h):
            return False
        cands.append((abs(np.log(max(len(out), 1) / max(expected, 1.0))), out, trial[len(pos_list):]))
        return 0.6 <= len(out) / max(expected, 1.0) <= 1.6

    def take():
        _, out, new = min(cands, key=lambda c: c[0])
        pos_list.extend(new)
        return out

    for factor in (1.0, 1.12, 0.9, 1.25):
        if attempt(factor):
            return take()
    if len(loops) == 2 and not cands:  # a band (e.g. a cylinder side) Instant Meshes could not grid
        trial = list(pos_list)
        out = _loft(sub, loops[0], loops[1], trial, h)
        if out and _fill_preserves_bounds(sub, out, trial, h):
            pos_list.extend(trial[len(pos_list):])
            return out
    trial = list(pos_list)  # Delaunay fill with an interior grid (valid only when 3D bounds are preserved)
    try:
        out = _safe_small_fill(loops, trial, normal, h) if loops else []
        if out and _fill_ok(out, loops) and _fill_preserves_bounds(sub, out, trial, h):
            cands.append((abs(np.log(max(len(out), 1) / max(expected, 1.0))), out, trial[len(pos_list):]))
            if 0.6 <= len(out) / max(expected, 1.0) <= 1.6:
                return take()
    except FeatureError:
        pass
    for factor in (2, 4):  # finer grids zip more easily but overshoot the count
        if attempt(factor):
            return take()
    if cands:
        return take()
    trial = list(pos_list)
    out = _safe_small_fill(loops, trial, normal, h) if loops else []
    if out and _fill_ok(out, loops) and _fill_preserves_bounds(sub, out, trial, h):
        pos_list.extend(trial[len(pos_list):])
        return out
    raise FeatureError("patch fill could not preserve 3D bounds")


def _resample_loop(P: np.ndarray, n: int, start: int = 0) -> np.ndarray:
    Q = np.vstack([P[start:], P[:start], P[start:start + 1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, cum[-1], n, endpoint=False)
    out = np.empty((n, 3))
    for d in range(3):
        out[:, d] = np.interp(t, cum, Q[:, d])
    return out


def _loft(sub, loop_a: List[int], loop_b: List[int], pos_list, h) -> List[List[int]]:
    """Fill a band between two outlines with rings of points projected onto the patch."""
    pos = np.asarray(pos_list)
    A = loop_a
    B = loop_b[::-1]  # same rotational sense as A
    jb = int(np.argmin(np.linalg.norm(pos[B] - pos[A[0]], axis=1)))
    B = B[jb:] + B[:jb]
    dist = float(np.mean([np.min(np.linalg.norm(pos[B] - pos[a], axis=1)) for a in A]))
    rows = max(1, int(round(dist / (2 * h))))
    rings = [A]
    for r in range(1, rows):
        s_ = r / rows
        n = max(3, int(round((1 - s_) * len(A) + s_ * len(B))))
        ra = _resample_loop(pos[A], n)
        rb = _resample_loop(pos[B], n)
        pts = (1 - s_) * ra + s_ * rb
        cp, _, _ = trimesh.proximity.closest_point(sub, pts)
        ids = list(range(len(pos_list), len(pos_list) + n))
        pos_list.extend(cp)
        rings.append(ids)
    rings.append(B)
    P = np.asarray(pos_list)
    out = []
    for r0, r1 in zip(rings[:-1], rings[1:]):
        out.extend(_pair_triangles(_zip(r0, r1, P), P))
    return out


def _safe_small_fill(loops, pos_list, normal, h):
    try:
        return _small_fill(loops, pos_list, normal, h)
    except Exception:
        return []


def _im_fill(sub, loops, pos_list, h_grid, expected, h):
    """Instant Meshes grid inside the patch zipped to the fixed outline (None if it does not fit)."""
    v, f = _im(sub, int(np.ceil(expected / 4.0)))
    if len(f) == 0:
        return None
    v, polys = _clean_open(v, f)
    # same winding as the patch
    tri_n = sub.face_normals
    from scipy.spatial import cKDTree

    _, near = cKDTree(sub.triangles_center).query(v)
    vn = tri_n[near]
    s = 0.0
    for p in polys:
        q = v[p]
        s += np.cross(q[1] - q[0], q[2] - q[0]) @ vn[p[0]]
    if s < 0:
        polys = [p[::-1] for p in polys]
    if not loops:
        base = len(pos_list)
        pos_list.extend(v)
        return [[base + i for i in p] for p in polys]
    polys = _unpinch(polys)
    if not polys or not _one_piece(polys):
        return None
    first = _boundary_loops_of(polys)
    if first is None or len(first) != len(loops):
        return None  # e.g. at coarse sizes Instant Meshes may close a band over its openings
    # drop the outer ring (everything touching the open border of the grid), and more
    # rings while the grid still comes closer than ~0.4 quad to the fixed outline
    pos_now = np.asarray(pos_list)
    seg_a = np.vstack([pos_now[lp] for lp in loops])
    seg_b = np.vstack([pos_now[lp[1:] + lp[:1]] for lp in loops])
    for ring in range(4):
        bl = _boundary_loops_of(polys)
        if bl is None:
            return None
        on_border = {i for lp in bl for i in lp}
        keep = [p for p in polys if not any(i in on_border for i in p)]
        if not keep:
            return None
        cand_loops = _boundary_loops_of(keep)
        polys = keep
        if cand_loops is not None and len(cand_loops) == len(loops) and _one_piece(keep):
            ids = sorted({i for lp in cand_loops for i in lp})
            if _seg_distance(v[ids], seg_a, seg_b).min() > 0.4 * (2 * h_grid):
                break
    inner = _boundary_loops_of(polys) if polys else []
    if not polys or inner is None or len(inner) != len(loops) or not _one_piece(polys):
        return None
    used = sorted({i for p in polys for i in p})
    remap = {o: len(pos_list) + k for k, o in enumerate(used)}
    pos_list.extend(v[used])
    polys = [[remap[i] for i in p] for p in polys]
    inner = [[remap[i] for i in lp] for lp in inner]
    pos = np.asarray(pos_list)
    out = list(polys)
    # match every outer loop with the nearest inner loop
    cents_i = [pos[lp].mean(axis=0) for lp in inner]
    free = list(range(len(inner)))
    for lp in loops:
        c = pos[lp].mean(axis=0)
        j = min(free, key=lambda t: np.linalg.norm(cents_i[t] - c))
        free.remove(j)
        out.extend(_pair_triangles(_zip(lp, inner[j], pos), pos))
    return out


def _seg_distance(points, A, B):
    """Distance from each point to the nearest of the segments A[i]-B[i]."""
    from scipy.spatial import cKDTree

    mid = (A + B) / 2
    k = min(12, len(mid))
    _, idx = cKDTree(mid).query(points, k=k)
    idx = np.asarray(idx).reshape(len(points), -1)
    a, b = A[idx], B[idx]
    ab = b - a
    p = points[:, None, :]
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0, 1)
    return np.linalg.norm(a + t[..., None] * ab - p, axis=-1).min(axis=1)


def _fill_ok(polys, loops) -> bool:
    """The fill's open edges are exactly the outline edges, nothing used more than twice."""
    if not polys:
        return False
    cnt = defaultdict(int)
    for p in polys:
        if len(set(p)) != len(p):
            return False
        for a, b in zip(p, p[1:] + p[:1]):
            cnt[(min(a, b), max(a, b))] += 1
    need = {(min(a, b), max(a, b)) for lp in loops for a, b in zip(lp, lp[1:] + lp[:1])}
    open_ = {e for e, c in cnt.items() if c == 1}
    return open_ == need and all(c <= 2 for c in cnt.values())


def _fan_fill(loop, pos_list):
    c = len(pos_list)
    pos_list.append(np.asarray(pos_list)[loop].mean(axis=0))
    n = len(loop)
    out = [[loop[i], loop[(i + 1) % n], loop[(i + 2) % n], c] for i in range(0, n - 1, 2)]
    if n % 2:
        out.append([loop[n - 1], loop[0], c])
    return out


def _one_piece(polys) -> bool:
    ids = sorted({i for p in polys for i in p})
    index = {v: k for k, v in enumerate(ids)}
    pairs = []
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            pairs.append((index[a], index[b]))
    return len(np.unique(_components(len(ids), np.asarray(pairs)))) == 1


def _clean_open(v, f):
    """Weld and drop degenerate faces of an open Instant Meshes grid (no hole filling)."""
    scale = max(float(np.ptp(v, axis=0).max()), 1e-9)
    keys = np.round(v / (scale * 1e-7)).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    v = v[first]
    polys, seen = [], set()
    for face in f:
        p = []
        for i in inv[face]:
            if int(i) not in p:
                p.append(int(i))
        if len(p) < 3 or tuple(sorted(p)) in seen:
            continue
        seen.add(tuple(sorted(p)))
        polys.append(p)
    cnt = defaultdict(int)
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            cnt[(min(a, b), max(a, b))] += 1
    bad = {e for e, c in cnt.items() if c > 2}
    polys = [p for p in polys if not any((min(a, b), max(a, b)) in bad for a, b in zip(p, p[1:] + p[:1]))]
    return v, polys


# --------------------------------------------------------------- 4. subdivide + fit

def _subdivide(pos, polys, plabel, chains: Chains):
    pos = list(pos)
    mid: Dict[Tuple[int, int], int] = {}
    free = []  # new vertices to project: (id, patch)
    out, olab = [], []
    for p, lb in zip(polys, plabel):
        ids = []
        for a, b in zip(p, p[1:] + p[:1]):
            k = (min(a, b), max(a, b))
            if k not in mid:
                mid[k] = len(pos)
                if k in chains.seg_mid:
                    pos.append(chains.seg_mid[k])
                    chains.fixed.add(mid[k])
                else:
                    pos.append((np.asarray(pos[a]) + np.asarray(pos[b])) / 2)
                    free.append((mid[k], lb))
            ids.append(mid[k])
        c = len(pos)
        pos.append(np.mean([pos[i] for i in p], axis=0))
        free.append((c, lb))
        n = len(p)
        for i in range(n):
            out.append([p[i], ids[i], c, ids[(i - 1) % n]])
            olab.append(lb)
    return np.asarray(pos), out, olab, free


def _project(pos, ids_by_patch, subs):
    for lb, ids in ids_by_patch.items():
        if not ids:
            continue
        ids = np.asarray(ids)
        cp, _, _ = trimesh.proximity.closest_point(subs[lb], pos[ids])
        pos[ids] = cp
    return pos


def _smooth(pos, polys, plabel, fixed, subs, rounds=2):
    nbr = defaultdict(set)
    vpatch = {}
    for p, lb in zip(polys, plabel):
        for a, b in zip(p, p[1:] + p[:1]):
            nbr[a].add(b)
            nbr[b].add(a)
        for i in p:
            vpatch.setdefault(i, lb)
    movable = [i for i in nbr if i not in fixed]
    by_patch = defaultdict(list)
    for i in movable:
        by_patch[vpatch[i]].append(i)
    for _ in range(rounds):
        new = pos.copy()
        for i in movable:
            nb = list(nbr[i])
            new[i] = 0.5 * pos[i] + 0.5 * pos[nb].mean(axis=0)
        pos = _project(new, by_patch, subs)
    return pos


# --------------------------------------------------------------- driver

def feature_remesh(m: trimesh.Trimesh, target: int, align: bool = True, feature_angle: float = FEATURE_ANGLE,
                   group_flat: bool = True, flat_angle: float = FLAT_ANGLE, adaptive: bool = True,
                   tries: int = 6, tolerance: float = 0.08):
    """Prepared, closed mesh -> (verts, polys, group name per poly, info dict). FeatureError if it fails."""
    if not m.is_watertight:
        raise FeatureError("the mesh is not closed after clean-up")
    A = float(m.area)
    h0 = np.sqrt(A / target)
    labels, kinds, n_crease = segment(m, h0, align, feature_angle, group_flat, flat_angle)
    if len(kinds) < 2:
        # a closed surface without outlines: nothing to align to (and the patch fill
        # cannot close it: the 1.0.0 run left 156 open edges and fell back anyway)
        raise FeatureError("no sharp edges or flat faces found (one smooth closed surface)")
    np_area = np.bincount(labels, weights=m.area_faces)
    flat_ids = [lb for lb, k in kinds.items() if k == "flat"]
    a_flat = float(sum(np_area[lb] for lb in flat_ids))
    k = ADAPTIVE_FLAT_SCALE if (adaptive and group_flat and a_flat < A - 1e-9 and a_flat > 0) else 1.0
    subs = {}
    for lb in kinds:
        fi = np.nonzero(labels == lb)[0]
        subs[lb] = m.submesh([fi], append=True, repair=False)
    h = np.sqrt(((A - a_flat) + a_flat / k ** 2) / target)
    best = None
    tried = {}
    for _ in range(tries):
        h_of = {lb: (h * k if kinds[lb] == "flat" else h) for lb in kinds}
        res = _build(m, labels, kinds, subs, h_of)
        n = len(res[1])
        off = n / target - 1
        tried[h] = n
        if best is None or abs(off) < abs(len(best[1]) / target - 1):
            best = res
        if abs(off) <= tolerance:
            break
        step = np.sqrt(n / target)
        nh = h * step
        # the count moves in steps (whole samples per border): push on if it got stuck
        while any(abs(nh - th) < 1e-3 * h or (tn == n and (th - h) * (nh - h) > 0 and abs(nh - h) <= abs(th - h))
                  for th, tn in tried.items() if th != h):
            nh = h * step ** 1.5
            step = step ** 1.5
        h = nh
    v, polys, plab = best
    if abs(len(polys) / target - 1) > 0.15:  # e.g. organic shapes cut into many tiny patches
        raise FeatureError(f"{len(polys)} faces for {target} wanted (patches too small for this count)")
    from .cad_quads import analyse

    rep = analyse(v, polys)
    if not rep["watertight"] or rep["degenerate"]:
        raise FeatureError(f"result not clean ({rep['boundary_edges']} open, {rep['nonmanifold_edges']} "
                           f"non-manifold edges, {rep['degenerate']} degenerate faces)")
    names = _group_names(kinds, np_area)
    info = dict(patches=len(kinds), flat=len(flat_ids), curved=len(kinds) - len(flat_ids), crease_edges=n_crease,
                adaptive=k > 1, feature_angle=float(feature_angle) if align else None,
                flat_angle=float(flat_angle) if group_flat else None,
                names=names, labels=labels, kinds=kinds)
    return v, polys, [names[lb] for lb in plab], info


def _group_names(kinds, np_area):
    names = {}
    for kind in ("flat", "curved"):
        ids = sorted((lb for lb, kd in kinds.items() if kd == kind), key=lambda lb: -np_area[lb])
        for i, lb in enumerate(ids, 1):
            names[lb] = f"{kind}_{i:03d}"
    return names


def _build(m, labels, kinds, subs, h_of):
    min_seg: Dict[int, int] = {}
    for _ in range(6):
        chains = Chains(m, labels, h_of, min_seg)
        try:
            loops_of = {lb: chains.patch_loops(np.nonzero(labels == lb)[0]) for lb in sorted(kinds)}
            break
        except ShortLoop as e:
            for ci in e.chains:
                min_seg[ci] = min_seg.get(ci, 1) + 1
    else:
        raise FeatureError("patch outlines too short for the quad size")
    pos_list = list(chains.pos)
    polys, plab = [], []
    for lb in sorted(kinds):
        fi = np.nonzero(labels == lb)[0]
        loops = loops_of[lb]
        normal = (m.face_normals[fi] * m.area_faces[fi, None]).sum(axis=0)
        p = _fill_patch(subs[lb], loops, pos_list, h_of[lb], normal)
        if loops and not _fill_ok(p, loops):
            if len(loops) == 1:
                trial = list(pos_list)
                cand = _fan_fill(loops[0], trial)
                if _fill_ok(cand, loops) and _fill_preserves_bounds(subs[lb], cand, trial, h_of[lb]):
                    pos_list.extend(trial[len(pos_list):])
                    p = cand
            if not _fill_ok(p, loops):
                raise FeatureError("a patch could not be filled cleanly")
        polys.extend(p)
        plab.extend([lb] * len(p))
    pos = np.asarray(pos_list)
    pos, out, olab, free = _subdivide(pos, polys, plab, chains)
    by_patch = defaultdict(list)
    for i, lb in free:
        by_patch[lb].append(i)
    pos = _project(pos, by_patch, subs)
    pos = _smooth(pos, out, olab, chains.fixed, subs)
    return pos, out, olab


def region_colours(names: List[str]) -> Dict[str, Tuple[int, int, int]]:
    """Stable preview colours: blues/greens for flat groups, warm colours for curved."""
    flat_pal = [(66, 133, 244), (52, 168, 83), (0, 172, 193), (124, 179, 66), (92, 107, 192), (38, 166, 154),
                (121, 134, 203), (3, 155, 229), (67, 160, 71), (0, 137, 123)]
    curved_pal = [(239, 108, 0), (229, 57, 53), (251, 192, 45), (216, 27, 96), (255, 112, 67), (244, 81, 30),
                  (255, 167, 38), (194, 24, 91)]
    out = {}
    for nm in sorted(set(names)):
        kind, _, num = nm.partition("_")
        i = int(num or 1) - 1
        out[nm] = (flat_pal if kind == "flat" else curved_pal)[i % (len(flat_pal) if kind == "flat" else len(curved_pal))]
    return out


def check_angle(value, default: float, lo: float, hi: float) -> float:
    """Angle setting in degrees, clamped (None / junk -> default)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(v):
        return float(default)
    return float(min(hi, max(lo, v)))


def groups_preview(verts: np.ndarray, polys: List[List[int]], groups: Optional[List[str]]) -> trimesh.Trimesh:
    """Triangle mesh for the viewer, every group in its own colour (vertices split per group),
    turned from Z-up (print/CAD) to Y-up (glTF)."""
    names = sorted(set(groups)) if groups is not None else ["mesh"]
    cols = region_colours(names) if groups is not None else {"mesh": (180, 180, 180)}
    V, F, C = [], [], []
    for nm in names:
        sel = [p for p, g in zip(polys, groups)] if groups is None else [p for p, g in zip(polys, groups) if g == nm]
        ids = sorted({i for p in sel for i in p})
        remap = {o: len(V) + k for k, o in enumerate(ids)}
        V.extend(verts[ids])
        C.extend([tuple(cols[nm][:3]) + (255,)] * len(ids))
        for p in sel:
            for k in range(1, len(p) - 1):
                F.append([remap[p[0]], remap[p[k]], remap[p[k + 1]]])
    V = np.asarray(V, float)
    V = np.column_stack([V[:, 0], V[:, 2], -V[:, 1]])  # Z-up -> Y-up
    return trimesh.Trimesh(V, np.asarray(F), vertex_colors=np.asarray(C, np.uint8), process=False)


# ------------------------------------------------------------------ organic patches

def split_curved_groups(v: np.ndarray, polys: List[List[int]], groups: List[str],
                        patch_frac: float = 0.15, min_quads: int = 150, max_patches: int = 400,
                        smooth_rounds: int = 3) -> Tuple[List[str], int]:
    """Cut big or closed curved regions of the quad mesh into roughly round patches.

    An organic shape (no sharp edges, no flat faces) is one closed curved region: no
    outline, so no NURBS surface can be fitted to it (the whole model fell back to one
    mesh) and Fusion sees one group. Each curved region without exactly one outline (closed, with holes or pinched; a
    band with two outlines is kept) is cut into cells of about (patch_frac x bounding-box
    diagonal)^2: geodesic Voronoi cells (farthest-point seeds on the quad adjacency graph, three Lloyd
    rounds, a few majority-vote passes to smooth the borders; the cut with the least area
    left without one outline is kept). Small curved islands join the region round them
    first. Flat regions are kept.
    Returns (group per polygon, number of curved regions split)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    groups = list(groups)
    n = len(polys)
    if n == 0:
        return groups, 0
    v = np.asarray(v, float)
    cen = np.array([v[p].mean(axis=0) for p in polys])
    lens = np.fromiter((len(p) for p in polys), int, n)
    flat = np.fromiter((x for p in polys for x in p), np.int64, int(lens.sum()))
    start = np.repeat(np.cumsum(lens) - lens, lens)
    pos = np.arange(len(flat)) - start
    nxt = flat[start + (pos + 1) % np.repeat(lens, lens)]
    owner = np.repeat(np.arange(n), lens)
    a, b = np.minimum(flat, nxt), np.maximum(flat, nxt)
    key = a * (int(flat.max()) + 1) + b
    order = np.argsort(key, kind="stable")
    ks, ow = key[order], owner[order]
    same = ks[1:] == ks[:-1]
    fa, fb = ow[:-1][same], ow[1:][same]                     # polygons sharing an edge
    from .cad_quads import _areas
    area = _areas(v, polys)
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))
    a_patch = max((patch_frac * diag) ** 2, float(area.sum()) / max_patches)
    names = sorted(set(groups))
    gid = {g: i for i, g in enumerate(names)}
    lab = np.array([gid[g] for g in groups])
    # curved islands (a small curved region with one curved neighbour all round) are
    # holes in their neighbour: no surface can be fitted to a patch with holes, so the
    # island joins it first
    is_curved = np.array([g.startswith("curved") for g in names])
    a_lab = np.bincount(lab, weights=area, minlength=len(names))
    for _ in range(20):
        la, lb_ = lab[fa], lab[fb]
        diff = la != lb_
        pairs = np.unique(np.sort(np.stack([la[diff], lb_[diff]], 1), axis=1), axis=0)
        nbrs = defaultdict(set)
        for x, y in pairs:
            nbrs[x].add(y)
            nbrs[y].add(x)
        merged = False
        for r in sorted(nbrs, key=lambda r: a_lab[r]):
            if not is_curved[r] or len(nbrs[r]) != 1:
                continue
            q = next(iter(nbrs[r]))
            if is_curved[q] and a_lab[r] < a_lab[q]:
                lab[lab == r] = q
                a_lab[q] += a_lab[r]
                a_lab[r] = 0
                merged = True
                break
        if not merged:
            break
    out_lab = lab.copy()
    next_id = len(names)
    split = 0
    # count of edges per key -> outline edges of a group: edge used by polys of 2 groups
    for g in names:
        if not g.startswith("curved"):
            continue
        sel = np.nonzero(lab == gid[g])[0]
        if len(sel) < 2 * min_quads:
            continue
        inside = (lab[fa] == gid[g]) & (lab[fb] == gid[g])
        a_g = float(area[sel].sum())
        lp = _boundary_loops_of([polys[i] for i in sel])
        disc = lp is not None and len(lp) in (1, 2)
        if disc:
            continue  # one outline (or a band): a NURBS surface can take it as it is
        k = int(min(max(2, round(a_g / a_patch)), len(sel) // min_quads, max_patches))
        if k < 2:
            continue
        loc = -np.ones(n, np.int64)
        loc[sel] = np.arange(len(sel))
        i0, i1 = loc[fa[inside]], loc[fb[inside]]
        w = np.linalg.norm(cen[fa[inside]] - cen[fb[inside]], axis=1) + 1e-12
        G = coo_matrix((np.r_[w, w], (np.r_[i0, i1], np.r_[i1, i0])), shape=(len(sel), len(sel))).tocsr()
        nb = defaultdict(list)
        for x, y in zip(i0, i1):
            nb[x].append(y)
            nb[y].append(x)
        sel_polys = [polys[i] for i in sel]

        def voronoi(kk, first):
            seeds = [int(first)]
            dmin = dijkstra(G, indices=seeds[0])
            for _ in range(kk - 1):
                dd = np.where(np.isfinite(dmin), dmin, -1)
                s_ = int(np.argmax(dd))
                if dd[s_] <= 0:
                    break
                seeds.append(s_)
                dmin = np.minimum(dmin, dijkstra(G, indices=s_))
            for _ in range(3):  # Lloyd: seed = cell face closest to the cell's centroid
                _, _, cell_ = dijkstra(G, indices=seeds, min_only=True, return_predecessors=True)
                new = []
                for s_ in seeds:
                    m_ = np.nonzero(cell_ == s_)[0]
                    if not len(m_):
                        continue
                    c = (cen[sel][m_] * area[sel][m_, None]).sum(0) / max(area[sel][m_].sum(), 1e-30)
                    new.append(int(m_[np.argmin(np.linalg.norm(cen[sel][m_] - c, axis=1))]))
                seeds = new
            _, _, cell_ = dijkstra(G, indices=seeds, min_only=True, return_predecessors=True)
            for _ in range(smooth_rounds):  # a face takes the label most of its neighbours have
                changed = 0
                for f_, ns in nb.items():
                    if len(ns) < 3:
                        continue
                    vals, cnt = np.unique(cell_[ns], return_counts=True)
                    j = int(np.argmax(cnt))
                    if cnt[j] >= 3 and vals[j] != cell_[f_]:
                        cell_[f_] = vals[j]
                        changed += 1
                if not changed:
                    break
            bad = 0.0   # area of cells a NURBS surface cannot take (not one outline)
            for c in np.unique(cell_):
                m_ = np.nonzero(cell_ == c)[0]
                lp_ = _boundary_loops_of([sel_polys[i] for i in m_])
                if lp_ is None or len(lp_) != 1:
                    bad += float(area[sel][m_].sum())
            return cell_, bad

        far = np.argsort(-np.linalg.norm(cen[sel] - cen[sel].mean(0), axis=1))
        best = None
        for kk, first in ((k, far[0]), (k + 1, far[0]), (k, far[len(far) // 3]), (max(2, k - 1), far[0]),
                          (k + 2, far[len(far) // 2])):
            cell_, bad = voronoi(kk, first)
            if best is None or bad < best[1]:
                best = (cell_, bad)
            if bad == 0:
                break
        cell = best[0]
        if best[1] >= a_g - 1e-12:
            continue  # splitting would not let any of the area become NURBS
        ids = {s: i for i, s in enumerate(sorted(set(cell.tolist())))}
        if len(ids) < 2:
            continue
        out_lab[sel] = next_id + np.array([ids[c] for c in cell])
        next_id += len(ids)
        split += 1
    if not split:
        return groups, 0
    # names again: flat_ kept, curved_ renumbered by area (biggest first)
    keep_names = {gid[g]: g for g in names if not g.startswith("curved")}
    curved = [lb for lb in np.unique(out_lab) if lb not in keep_names]
    a_of = np.bincount(out_lab, weights=area)
    curved.sort(key=lambda lb: -a_of[lb])
    new_names = dict(keep_names)
    for i, lb in enumerate(curved, 1):
        new_names[lb] = f"curved_{i:03d}"
    return [new_names[lb] for lb in out_lab], split


@contextlib.contextmanager
def flat_test(**values):
    """Temporarily change the flat-test knobs (FLAT_SMOOTH_ROUNDS, FLAT_PCT, FLAT_RHO)."""
    g = globals()
    old = {k: g[k] for k in values}
    g.update(values)
    try:
        yield
    finally:
        g.update(old)
