"""Sidewalk slabs with real joints. Every slab is its own piece of 3 ft squares laid out from the kerb along its straight runs, with a groove
between them (walls down to a joint 5 mm below the surface); slabs beside a tree are lifted by its roots. Beds round the trees and the covers
that are set into the walk are holes here, for others to fill.

  slabs(walk, kerbs, holes, trees, rng) -> [mesh dicts]
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy.spatial import cKDTree

from geo import polys, triangulate

S = 0.9144          # 3 ft
W = 0.009           # width of a joint
DEPTH = 0.006       # how deep it is
KERB_W = 0.17       # the kerb's own top, from the line of its foot
LIFT = 1.8          # m from a tree inside which roots lift slabs


class Surface:
    """Heights of the original walk at any point of its plan: off its triangles, else the nearest vertex."""

    def __init__(self, heights):
        self.h = heights
        self.kd = cKDTree(heights.V[:, [0, 2]])

    def __call__(self, p):
        p = np.asarray(p, float).reshape(-1, 2)
        y, _ = self.h(p[:, 0], p[:, 1], eps=1e-6)
        bad = ~np.isfinite(y)
        if bad.any():
            _, k = self.kd.query(p[bad])
            y[bad] = self.h.V[k, 1]
        return y


def regions(comp, R):
    """The walk split by the kerb run that lies nearest: {run number: polygon}."""
    pts, lab = [], []
    for k, (a, b) in enumerate(R):
        n = max(int(np.hypot(*(b - a)) / 0.4), 1)
        t = (np.arange(n) + 0.5) / n
        pts.append(a + (b - a) * t[:, None])
        lab += [k] * n
    if not pts:
        return {}
    P = np.concatenate(pts)
    cells = np.array(shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(P), extend_to=comp.envelope.buffer(20), ordered=True)))
    lab = np.array(lab)
    out = {}
    for k in np.unique(lab):
        g = shapely.intersection(shapely.union_all(cells[lab == k]), comp)
        if not g.is_empty and g.area > 0.05:
            out[int(k)] = g
    return out


def layout(region, a, b):
    """Slab outlines of one region, laid from the run a -> b, before the joints are cut."""
    u = (b - a) / np.hypot(*(b - a))
    n = np.array([-u[1], u[0]])
    c = np.asarray(region.representative_point().coords[0])
    if (c - a) @ n < 0:
        n = -n
    q = np.concatenate([np.asarray(r.coords) for p in polys(region) for r in (p.exterior, *p.interiors)])
    uu, vv = (q - a) @ u, (q - a) @ n
    ku = np.arange(np.floor(uu.min() / S) - 1, np.ceil(uu.max() / S) + 1)
    kv = np.arange(np.floor((vv.min() - KERB_W) / S) - 1, np.ceil((vv.max() - KERB_W) / S) + 1)
    U0, V0 = np.meshgrid(ku * S, KERB_W + kv * S)
    U0, V0 = U0.ravel(), V0.ravel()
    corners = np.stack([np.column_stack([U0 + du, V0 + dv]) for du, dv in ((0, 0), (S, 0), (S, S), (0, S), (0, 0))], 1)
    world = a + corners[..., :1] * u + corners[..., 1:] * n
    rects = shapely.polygons(world)
    keep = shapely.intersects(rects, region)
    return shapely.intersection(rects[keep], region)


def slabs(walk, kerb_lines, holes, trees, rng, surface):
    """walk: (Multi)Polygon of the sidewalk; kerb_lines: [(a, b)] runs of the kerb's foot; holes: [Polygon]; trees: (n, 2)."""
    hole = shapely.union_all(holes) if holes else shapely.Polygon()
    tops, walls, bottoms = [], [], []
    tk = cKDTree(trees) if len(trees) else None
    nslab = 0
    for comp in polys(walk, 0.5):
        near = [(a, b) for a, b in kerb_lines if shapely.distance(comp, shapely.LineString([a, b])) < 0.6]
        open_ = comp.difference(hole)
        pieces = []
        for k, reg in regions(comp, near).items():
            a, b = near[k]
            cells = layout(reg, a, b)
            cells = shapely.difference(cells, hole)
            cells = shapely.buffer(cells, -W / 2, join_style="mitre")
            pieces += [p for c in cells for p in polys(c, 0.003)]
        if not pieces:
            continue
        # every slab: its own triangles, lifted beside a tree
        for p in pieces:
            V2, F = triangulate(p)
            if not len(F):
                continue
            y = surface(V2)
            if tk is not None:
                d, _ = tk.query(V2)
                if d.min() < LIFT and rng.random() < 0.7:
                    y = y + rng.uniform(0.006, 0.035) * np.clip(1 - d / LIFT, 0, 1) ** 1.5
            tops.append((V2, y, F))
            nslab += 1
            for r, ext in [(p.exterior, True), *((q, False) for q in p.interiors)]:
                c = np.asarray(r.coords)[:-1]
                if r.is_ccw == ext:                          # outer rings clockwise, holes anticlockwise: the right-hand normal faces out of the slab
                    c = c[::-1]
                walls.append(c)
        joint = open_.difference(shapely.union_all(pieces))
        for g in polys(joint, 1e-6):
            V2, F = triangulate(g)
            if len(F):
                bottoms.append((V2, F, comp))
    return tops, walls, bottoms, nslab


def meshes(tops, walls, bottoms, surface):
    """The three kinds of pieces as meshes in the plan's world: tops of slabs, their sides, the joints."""
    def flat(V2, y, F):
        V = np.column_stack([V2[:, 0], y, V2[:, 1]])
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(C - A, B - A)
        n[n[:, 1] < 0] *= -1
        N = np.zeros_like(V)
        for q in range(3):
            np.add.at(N, F[:, q], n)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        return V, N
    out = {}
    # tops
    Vs, Ns, Fs, n = [], [], [], 0
    top_y = {}
    for V2, y, F in tops:
        V, N = flat(V2, y, F)
        Vs.append(V); Ns.append(N); Fs.append(F + n); n += len(V)
        for p, h in zip(map(tuple, np.round(V2, 6)), y):
            top_y[p] = h
    out["slab"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs))
    # sides: from each slab's edge down to the joint
    Vs, Ns, Fs, n = [], [], [], 0
    for c in walls:
        d = np.roll(c, -1, 0) - c
        yt = np.array([top_y.get(tuple(q), np.nan) for q in np.round(c, 6)])
        yb = surface(c) - DEPTH
        yt = np.where(np.isfinite(yt), yt, yb + DEPTH)
        m = len(c)
        V = np.concatenate([np.column_stack([c[:, 0], yt, c[:, 1]]), np.column_stack([c[:, 0], yb, c[:, 1]])])
        V = np.concatenate([V[:m], V[m:], V[:m], V[m:]])           # each edge its own normal: four copies, two used per edge
        nrm = np.column_stack([d[:, 1], np.zeros(m), -d[:, 0]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        k = np.arange(m)
        k1 = (k + 1) % m
        # quad per edge with its own four vertices
        P = np.concatenate([V[k], V[k1], V[m + k1], V[m + k]])
        Nq = np.concatenate([nrm, nrm, nrm, nrm])
        F = np.concatenate([np.column_stack([k, k + m, k + 2 * m]), np.column_stack([k, k + 2 * m, k + 3 * m])])
        Vs.append(P); Ns.append(Nq); Fs.append(F + n); n += len(P)
    out["slab side"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs))
    # joints: 6 mm down, but at the walk's own edge where it meets the kerb, the lots and the ramps
    Vs, Ns, Fs, n = [], [], [], 0
    for V2, F, comp in bottoms:
        y = surface(V2)
        edge = shapely.distance(comp.boundary, shapely.points(V2)) < 1e-6
        y = np.where(edge, y, y - DEPTH)
        V, N = flat(V2, y, F)
        Vs.append(V); Ns.append(N); Fs.append(F + n); n += len(V)
    out["joint"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs))
    return out
