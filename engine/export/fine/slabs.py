"""Sidewalk slabs with real joints. Every slab is its own piece of 3 ft squares laid out from the kerb along its straight runs, with a groove
between them (walls down to a joint 6 mm below the surface); each has settled or tipped by a few mm, slabs beside a tree are lifted by its roots. Beds round the trees and the covers
that are set into the walk are holes here, for others to fill.

  slabs(walk, kerbs, holes, trees, rng) -> [mesh dicts]
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy.spatial import cKDTree

from geo import polys, rng_at, triangulate

S = 0.9144          # 3 ft
W = 0.009           # width of a joint
DEPTH = 0.006       # how deep it is
KERB_W = 0.17       # the kerb's own top, from the line of its foot
LIFT = 1.8          # m from a tree inside which roots lift slabs (a tree of 30 cm trunk radius; reach() scales it by the trunk)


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
    P, first = np.unique(np.round(P, 6), axis=0, return_index=True)     # (a run that two rings share gives its points twice)
    lab = np.array(lab)[first]
    cells = np.array(shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(P), extend_to=comp.envelope.buffer(20), ordered=True)))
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


def arcs(R):
    """Chains of short kerb runs that turn the same way, a corner's curve cut into chords: [(run numbers, centre, radius)]. Their slabs are
    laid round the curve's centre."""
    out, i = [], 0
    L = [np.hypot(*(b - a)) for a, b in R]
    U = [(b - a) / max(l, 1e-9) for (a, b), l in zip(R, L)]

    def turn(i):                                            # signed turn from run i to run i + 1, None if they don't meet
        if i + 1 >= len(R) or np.hypot(*(R[i][1] - R[i + 1][0])) > 1e-6:
            return None
        return float(np.arctan2(U[i][0] * U[i + 1][1] - U[i][1] * U[i + 1][0], U[i] @ U[i + 1]))

    while i < len(R):
        if L[i] > 3.5:
            i += 1
            continue
        j, sg, tot = i, 0.0, 0.0
        while True:
            t = turn(j)
            if t is None or not (np.radians(4) < abs(t) < np.radians(50)) or (sg and np.sign(t) != sg) or L[j + 1] > 3.5:
                break
            sg = np.sign(t); tot += abs(t); j += 1
        if j > i and tot > np.radians(25):
            P = np.array([R[i][0]] + [R[k][1] for k in range(i, j + 1)])
            A = np.column_stack([2 * P, np.ones(len(P))])
            cx, cz, k = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
            r = float(np.sqrt(max(k + cx * cx + cz * cz, 0)))
            if 0.8 < r < 30:
                out.append((list(range(i, j + 1)), np.array([cx, cz]), r))
        i = j + 1
    return out


def layout_arc(region, c, r0, a0, a1):
    """Slab outlines of the walk along a kerb's curve (foot of radius r0 round c, from angle a0 to a1): joints along radii about S apart at
    the kerb, and arcs at the distances from the kerb that the straight walks' long joints keep; the last piece round the centre whole."""
    q = np.concatenate([np.asarray(rr.coords) for p in polys(region) for rr in (p.exterior, *p.interiors)])
    d = np.hypot(*(q - c).T)
    mid = (a0 + a1) / 2
    ang = mid + (np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]) - mid + np.pi) % (2 * np.pi) - np.pi
    inside = np.hypot(*(np.asarray(region.representative_point().coords[0]) - c)) < r0
    n = max(1, int(round(abs(a1 - a0) * r0 / S)))
    step = (a1 - a0) / n
    k0 = int(np.floor((ang.min() - a0) / step)) if step > 0 else int(np.floor((ang.max() - a0) / step))
    k1 = int(np.ceil((ang.max() - a0) / step)) if step > 0 else int(np.ceil((ang.min() - a0) / step))
    th = a0 + np.arange(min(k0, k1) - 1, max(k0, k1) + 2) * step
    th = np.sort(th)
    if inside:
        rad = [d.max() + 1]
        k = 0
        while r0 - KERB_W - k * S > 1.6:
            rad.append(r0 - KERB_W - k * S); k += 1
        rad.append(0.0)
    else:
        rad = [max(d.min() - 1, 0.0)]
        k = 0
        while r0 + KERB_W + k * S < d.max():
            rad.append(r0 + KERB_W + k * S); k += 1
        rad.append(d.max() + 1)
    rad = np.sort(rad)
    cells = []
    for t0, t1 in zip(th[:-1], th[1:]):
        m = max(2, int(np.ceil((t1 - t0) / np.radians(3))) + 1)
        tt = np.linspace(t0, t1, m)
        e = np.column_stack([np.cos(tt), np.sin(tt)])
        for j, (ra, rb) in enumerate(zip(rad[:-1], rad[1:])):
            if ra <= 0 and inside:
                continue                                     # the piece round the centre: one cell, below
            cells.append(shapely.Polygon(np.concatenate([c + ra * e, c + rb * e[::-1]])))
    if inside and rad[1] > 0:
        tt = np.linspace(th[0], th[-1], max(3, int(np.ceil((th[-1] - th[0]) / np.radians(3))) + 1))
        cells.append(shapely.Polygon(np.concatenate([[c], c + rad[1] * np.column_stack([np.cos(tt), np.sin(tt)])])))
    cells = shapely.make_valid(np.array(cells))
    keep = shapely.intersects(cells, region)
    return shapely.intersection(cells[keep], region)


def tone(c, rng, dirt):
    """A slab's tint (sRGB bytes) and dirt: each a little different, and now and then a few together that were poured again later (lighter,
    cooler) or are older than the rest (darker, warmer), decided by 2.7 m cells of the plan so that they come in groups."""
    h = (int(np.floor(c.x / 2.7)) * 73856093 ^ int(np.floor(c.y / 2.7)) * 19349663) & 0xffffff
    g = (h * 2654435761 & 0xffffffff) / 2 ** 32
    k = 1.0 + rng.normal(0, 0.025)
    t = np.array([1.0, 1.0, 1.0])
    if g < 0.07:
        t = np.array([1.09, 1.10, 1.12])
        dirt *= 0.3
    elif g < 0.13:
        t = np.array([0.90, 0.87, 0.82])
        dirt = min(1.0, dirt + 0.25)
    rgb = np.clip(t * k, 0, 1.25) / 1.25
    return np.array([*np.clip(rgb ** (1 / 2.2) * 255, 0, 255), dirt * 255]).round().astype(np.uint8)


def reach(trees):
    """trees (n, 2) or (n, 3) with the trunk's radius (m) third: (x, z), how far the roots lift (1.2 m + twice the trunk, LIFT for 30 cm),
    and the most they lift (2 cm + 5 % of the trunk: 3.5 cm for 30 cm, 6.5 cm for 90 cm)."""
    trees = np.asarray(trees, float).reshape(len(trees), -1) if len(trees) else np.zeros((0, 2))
    t = trees[:, 2] if trees.shape[1] > 2 else np.full(len(trees), 0.3)
    return trees[:, :2], 1.2 + 2.0 * t, 0.02 + 0.05 * t


def crack(pieces, tk, trees, rng, near=0.5, far=0.03):
    """Some slabs broken in two by a crack: most of those beside a tree, whose roots lift them (the crack runs across the roots, round the
    tree), and a few anywhere else (across the slab). A crack is a ragged line 3 to 8 mm wide; each half settles and lifts on its own."""
    out = []
    trees, lift, _ = reach(trees)
    for p in pieces:
        c = np.asarray(p.centroid.coords[0])
        rng = rng_at(11, c)
        d, k = tk.query(c) if tk is not None else (np.inf, 0)
        if p.area < 0.25 or rng.random() > (near if len(lift) and d < lift[k] else far):
            out.append(p)
            continue
        if d < lift[k]:
            r = (c - trees[k]) / max(d, 1e-6)
            u = np.array([-r[1], r[0]])                     # round the tree
        else:
            a = rng.uniform(0, np.pi)
            u = np.array([np.cos(a), np.sin(a)])
        n = np.array([-u[1], u[0]])
        t = np.linspace(-1.0, 1.0, 7)
        line = c + rng.uniform(-0.15, 0.15) * n + np.outer(t, u) + np.outer(rng.normal(0, 0.025, len(t)), n)
        g = p.difference(shapely.LineString(line).buffer(rng.uniform(0.0015, 0.004), cap_style="flat", join_style="mitre"))
        parts = polys(g, 0.01)
        out += parts if len(parts) >= 2 else [p]
    return out


def slabs(walk, kerb_lines, holes, trees, rng, surface):
    """walk: (Multi)Polygon of the sidewalk; kerb_lines: [(a, b)] runs of the kerb's foot; holes: [Polygon]; trees: (n, 2), or (n, 3) with
    the trunk's radius."""
    hole = shapely.union_all(holes) if holes else shapely.Polygon()
    tops, walls, bottoms = [], [], []
    xy, lift, most = reach(trees)
    tk = cKDTree(xy) if len(xy) else None
    nslab = 0
    for comp in polys(walk, 0.5):
        near = [(a, b) for a, b in kerb_lines if shapely.distance(comp, shapely.LineString([a, b])) < 0.6]
        open_ = comp.difference(hole)
        pieces = []
        regs = regions(comp, near)
        # a corner's curve: its runs' regions as one, laid round its centre
        done = {}
        for ks, c, r0 in arcs(near):
            g = shapely.union_all([regs[k] for k in ks if k in regs])
            if g.is_empty:
                continue
            a0 = np.arctan2(near[ks[0]][0][1] - c[1], near[ks[0]][0][0] - c[0])
            a1 = a0 + (np.arctan2(near[ks[-1]][1][1] - c[1], near[ks[-1]][1][0] - c[0]) - a0 + np.pi) % (2 * np.pi) - np.pi
            for k in ks:
                regs.pop(k, None)
            done[len(done)] = layout_arc(g, c, r0, a0, a1)
        lays = list(done.values()) + [layout(reg, *near[k]) for k, reg in regs.items()]
        for cells in lays:
            cells = shapely.difference(cells, hole)
            cells = shapely.buffer(cells, -W / 2, join_style="mitre")
            pieces += [p for c in cells for p in polys(c, 0.003)]
        if not pieces:
            continue
        pieces = crack(pieces, tk, trees, rng)
        # every slab: its own triangles, lifted beside a tree
        for p in pieces:
            V2, F = triangulate(p)
            if not len(F):
                continue
            y = surface(V2)
            rng = rng_at(12, p.centroid.coords[0])
            dirt = rng.uniform(0.05, 0.4)
            if tk is not None:
                d, k = tk.query(V2)
                k0 = k[np.argmin(d)]
                if d.min() < lift[k0] and rng.random() < 0.7:
                    y = y + rng.uniform(0.006, most[k0]) * np.clip(1 - d / lift[k0], 0, 1) ** 1.5
                    dirt = min(1.0, dirt + 0.3)
            # settling: every slab has sunk or tipped a little on its own ground, a few mm, and one in ten has rocked further; water finds it
            c0 = V2.mean(0)
            a = rng.uniform(0, 2 * np.pi)
            g = rng.uniform(0.0005, 0.005) if rng.random() > 0.1 else rng.uniform(0.008, 0.016)
            y = y + np.clip(rng.normal(-0.001, 0.0012), -0.0035, 0.002) + g * ((V2 - c0) @ np.array([np.cos(a), np.sin(a)]))
            y = np.maximum(y, surface(V2) - DEPTH + 0.0015)
            tops.append((V2, y, F, tone(p.centroid, rng, dirt)))
            nslab += 1
            for r, ext in [(p.exterior, True), *((q, False) for q in p.interiors)]:
                c = np.asarray(r.coords)[:-1]
                if r.is_ccw != ext:                          # outer rings anticlockwise seen from above, holes clockwise: (dz, -dx) then faces out of the slab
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
    Vs, Ns, Fs, Cs, n = [], [], [], [], 0
    top_y, top_c = {}, {}
    for V2, y, F, c in tops:
        V, N = flat(V2, y, F)
        Vs.append(V); Ns.append(N); Fs.append(F + n); Cs.append(np.tile(c, (len(V), 1))); n += len(V)
        for p, h in zip(map(tuple, np.round(V2, 6)), y):
            top_y[p] = h
            top_c[p] = c
    if Vs:                                                  # (a tile with no walk to speak of has none)
        out["slab"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs), np.concatenate(Cs))
    # sides: from each slab's edge down to the joint
    Vs, Ns, Fs, Cs, n = [], [], [], [], 0
    for c in walls:
        d = np.roll(c, -1, 0) - c
        yt = np.array([top_y.get(tuple(q), np.nan) for q in np.round(c, 6)])
        col = top_c.get(tuple(np.round(c[0], 6)), np.array([186, 186, 186, 60], np.uint8))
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
        Vs.append(P); Ns.append(Nq); Fs.append(F + n); Cs.append(np.tile(col, (len(P), 1))); n += len(P)
    if Vs:                                                  # (a tile with no walk to speak of has none)
        out["slab side"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs), np.concatenate(Cs))
    # joints: 6 mm down, but at the walk's own edge where it meets the kerb, the lots and the ramps
    Vs, Ns, Fs, n = [], [], [], 0
    for V2, F, comp in bottoms:
        y = surface(V2)
        edge = shapely.distance(comp.boundary, shapely.points(V2)) < 1e-6
        y = np.where(edge, y, y - DEPTH)
        V, N = flat(V2, y, F)
        Vs.append(V); Ns.append(N); Fs.append(F + n); n += len(V)
    if Vs:                                                  # (a tile with no walk to speak of has none)
        out["joint"] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs))
    return out
