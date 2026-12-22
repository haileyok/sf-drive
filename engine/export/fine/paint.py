"""Paint on the road as thin solids: whole crosswalk bars laid from the bands, the other lines made whole from STREETS' pieces.

STREETS laid every line as pieces of about 1 m, a few mm above the road, and where two edges of the street graph meet at one
crosswalk both laid their bars, so the bars came out torn and doubled. Here the bands of one crosswalk are merged first,
each bar is a single rectangle that ends square before the gutter, and everything is 2.5 mm thick on the road's own
triangles, with its edges as walls, so it follows the crown and shades like paint, not like a sheet floating above it.
"""
from __future__ import annotations

import pickle
from collections import defaultdict

import numpy as np
import shapely

from geo import polys, triangulate
from tiles import R7

THICK = 0.0025      # thermoplastic above the asphalt
SINK = 0.001        # the walls reach this far into the road, so that no crack shows at grazing angles
CLEAR = 0.45        # bars and lines keep this much off the kerb face: the gutter pan is not painted
PITCH, BAR = 1.22, 0.6
SLICE = 0.02


def right_of(t):
    return np.array([t[1], -t[0]])


def bands(box, pad=30.0):
    """The crosswalks near `box`, one per OSM way: [{c, u, t, w, spans: [(lo, hi)], style, color}]."""
    rows = pickle.load(open(R7 / "work/streets/crosswalks.pkl", "rb"))
    x0, z0, x1, z1 = box
    near = [b for b in rows if b["style"] and x0 - pad < b["c"][0] < x1 + pad and z0 - pad < b["c"][1] < z1 + pad]
    ways = defaultdict(list)
    for b in near:
        ways[b["way"]].append(b)
    out = []
    for group in ways.values():
        b0 = group[0]
        c0, u0, t0 = np.asarray(b0["c"], float), np.asarray(b0["u"], float), np.asarray(b0["t"], float)
        M = np.linalg.inv(np.column_stack([u0, t0]))
        spans, qs, ts = [], [], []
        for b in group:
            u, t = np.asarray(b["u"], float), np.asarray(b["t"], float)
            ts.append(t * np.sign(t @ t0))
            ends = [np.asarray(b["c"]) + u * b["a"], np.asarray(b["c"]) + u * b["b"]]
            s = sorted(float((M @ (e - c0))[0]) for e in ends)
            spans.append(s)
            qs.append(float((M @ (np.asarray(b["c"]) - c0))[1]))
        t = np.mean(ts, 0)
        t /= np.linalg.norm(t)
        spans.sort()
        merged = [list(spans[0])]
        for lo, hi in spans[1:]:
            if lo < merged[-1][1] + 2.0:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        styles = {b["style"] for b in group}
        style = "ladder" if "ladder" in styles else "bars" if "bars" in styles else "lines"
        color = "yellow" if sum(b["color"] == "yellow" for b in group) * 2 > len(group) else "white"
        out.append(dict(c=c0 + t0 * float(np.mean(qs)), u=u0, t=t, w=max(b["w"] for b in group), spans=merged, style=style,
                        color=color, way=b0["way"], n=len(group), parts=group))
    return out


def area_of(b):
    """Where STREETS laid the bars of this crosswalk (each of its bands as a parallelogram, a little larger), to take them out."""
    out = []
    for p in b["parts"]:
        c, u, t, w = np.asarray(p["c"], float), np.asarray(p["u"], float), np.asarray(p["t"], float), p["w"] / 2 + 0.15
        lo, hi = p["a"] - .3, p["b"] + .3
        out.append(shapely.Polygon([c + u * lo - t * w, c + u * hi - t * w, c + u * hi + t * w, c + u * lo + t * w]))
    return shapely.union_all(out)


def _runs(ok, least):
    """(first, last) index pairs of runs of True at least `least` long."""
    k = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    return [(a, b - 1) for a, b in zip(k[::2], k[1::2]) if b - a >= least]


def strip(c, along, across, length, width, allowed, least, longest):
    """Rectangles of `width` along `along` from c - length/2 to c + length/2, keeping only the stretches whose full width is on
    the allowed ground, cut square at their ends."""
    s = np.arange(-length / 2, length / 2 + 1e-9, SLICE)
    p = c + s[:, None] * along
    a, b = p - across * width / 2, p + across * width / 2
    lines = shapely.linestrings(np.stack([a, (a + b) / 2, b], 1))
    ok = shapely.contains(allowed, lines)
    R = _runs(ok, int(least / SLICE))
    if longest and R:
        R = [max(R, key=lambda r: r[1] - r[0])]
    out = []
    for i, j in R:
        s0, s1 = s[i], s[j]
        if i > 0:
            s0 += SLICE / 2
        if j < len(s) - 1:
            s1 -= SLICE / 2
        q0, q1 = c + along * s0, c + along * s1
        out.append(shapely.Polygon([q0 - across * width / 2, q1 - across * width / 2, q1 + across * width / 2, q0 + across * width / 2]))
    return out


def crosswalks(B, allowed, ways=None):
    """{material: [polygons]} of the bars and side lines of the merged bands. The longest crosswalks are laid first, and a later
    one stops square before ground an earlier one has painted, so that two never cross. ways, if given, gets the angle of the way
    cars go over each piece (by id)."""
    out = defaultdict(list)
    taken = []
    for b in sorted(B, key=lambda b: -sum(hi - lo for lo, hi in b["spans"])):
        free = allowed.difference(shapely.union_all(taken)) if taken else allowed
        shapely.prepare(free)
        mat = "paint_yellow" if b["color"] == "yellow" else "paint_white"
        u, t, w = b["u"], b["t"], b["w"]
        r = right_of(t)
        cosang = abs(u @ r)
        for lo, hi in b["spans"]:
            mine = []
            if b["style"] in ("bars", "ladder"):
                n = max(2, int((hi - lo - .5) / PITCH))
                for k in range(n + 1):
                    c = b["c"] + u * (lo + .3 + (hi - lo - .6) * k / n)
                    mine += strip(c, t, r, w, BAR * cosang, free, min(1.0, .5 * w), True)
            if b["style"] in ("lines", "ladder"):
                for sgn in (-1, 1):
                    c = b["c"] + u * (lo + hi) / 2 + t * sgn * (w / 2 - .15)
                    mine += strip(c, u, right_of(u), hi - lo, .3, free, 1.0, False)
            if mine:
                out[mat] += mine
                if ways is not None:
                    ways.update({id(q): float(np.arctan2(t[1], t[0])) for q in mine})
                taken.append(shapely.convex_hull(shapely.union_all(mine)).buffer(0.25))
    return out


def others(markings, B):
    """{material: [polygons]} of STREETS' paint outside the crosswalks, its pieces joined again."""
    gone = shapely.union_all([area_of(b) for b in B])
    shapely.prepare(gone)
    out = {}
    for mat in ("paint_white", "paint_yellow", "paint_red", "paint_green"):
        T = [m.V[m.F][:, :, [0, 2]] for m in markings if m.material == mat]
        if not T:
            continue
        T = np.concatenate(T)
        c = T.mean(1)
        T = T[~shapely.contains_xy(gone, c[:, 0], c[:, 1])]
        d1, d2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        T = T[np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) > 1e-8]
        g = shapely.union_all(shapely.polygons(T), grid_size=1e-5)
        g = shapely.simplify(g, 0.004)
        out[mat] = [p for p in polys(g, 0.004)]
    return out


class Road:
    """The road's triangles, to lay paint on them exactly."""

    def __init__(self, meshes):
        V3, P = [], []
        for m in meshes:
            T = m.V[m.F]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            k = np.abs(n[:, 1]) > 0.3 * np.linalg.norm(n, axis=1)
            V3.append(T[k])
        self.T = np.concatenate(V3)
        self.poly = shapely.polygons(self.T[:, :, [0, 2]])
        self.tree = shapely.STRtree(self.poly)
        # plane y = a x + b z + c of each triangle
        A = np.concatenate([self.T[:, :, [0, 2]], np.ones((len(self.T), 3, 1))], 2)
        self.plane = np.linalg.solve(A, self.T[:, :, 1:2])[:, :, 0]
        n = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        n *= np.sign(n[:, 1:2])
        self.n = n / np.linalg.norm(n, axis=1, keepdims=True)

    def y(self, k, xz):
        a, b, c = self.plane[k]
        return a * xz[:, 0] + b * xz[:, 1] + c


def drape(road, P, thick=THICK):
    """Top triangles and wall quads of one polygon laid `thick` over the road: (V, N, F) lists in world metres."""
    Vs, Ns, Fs, n = [], [], [], 0
    cand = road.tree.query(P, predicate="intersects")
    if not len(cand):
        return Vs, Ns, Fs
    edge = P.boundary
    shapely.prepare(edge)
    for k, piece in zip(cand, shapely.intersection(P, road.poly[cand])):
        for q in polys(piece, 1e-6):
            q = shapely.orient_polygons(q, exterior_cw=False)
            V2, F = triangulate(q)
            if not len(F):
                continue
            y = road.y(k, V2) + thick
            Vs.append(np.column_stack([V2[:, 0], y, V2[:, 1]])); Ns.append(np.tile(road.n[k], (len(V2), 1))); Fs.append(F + n); n += len(V2)
            for ring in (q.exterior, *q.interiors):
                c = np.asarray(ring.coords)[:-1]
                c1 = np.roll(c, -1, 0)
                mid = (c + c1) / 2
                on = shapely.dwithin(edge, shapely.points(mid), 1e-6)
                if not on.any():
                    continue
                a, b = c[on], c1[on]
                d = b - a
                nrm = np.column_stack([d[:, 1], np.zeros(len(d)), -d[:, 0]])
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                ya, yb = road.y(k, a), road.y(k, b)
                m = len(a)
                Q = np.concatenate([np.column_stack([a[:, 0], ya + thick, a[:, 1]]), np.column_stack([b[:, 0], yb + thick, b[:, 1]]),
                                    np.column_stack([b[:, 0], yb - SINK, b[:, 1]]), np.column_stack([a[:, 0], ya - SINK, a[:, 1]])])
                i = np.arange(m)
                Vs.append(Q); Ns.append(np.tile(nrm, (4, 1)))
                Fs.append(np.concatenate([np.column_stack([i, i + m, i + 2 * m]), np.column_stack([i, i + 2 * m, i + 3 * m])]) + n)
                n += len(Q)
    return Vs, Ns, Fs


def age(c):
    """How worn the paint at plan point c is before tyres and feet (0 fresh .. 0.3): a slow field, so that a crosswalk or a stretch of line,
    painted on one day, ages as one, and a little of each piece's own."""
    x, z = c
    f = 0.5 + 0.25 * (np.sin(x / 13.1 + 1.3) * np.sin(z / 17.7 + 0.4) + np.sin((x - z) / 23.3 + 2.1) * np.cos((x + z) / 9.7))
    h = (np.sin(x * 12.9898 + z * 78.233) * 43758.5453) % 1.0
    return float(np.clip(0.02 + 0.24 * f + 0.06 * (h - 0.5), 0.0, 0.3))


class Lanes:
    """The way cars go at any point of the road, off roadwear's wear strips (uv: offset from the lane's middle, metres along it)."""

    def __init__(self, wear):
        P, G = [], []
        for m in wear:
            if m.name != "wear" or m.uv is None:
                continue
            T = m.V[m.F][:, :, [0, 2]]
            A = np.asarray(m.uv, float)[m.F][:, :, 1]
            e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
            d1, d2 = A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            ok = np.abs(det) > 1e-9
            g = np.column_stack([(d1 * e2[:, 1] - d2 * e1[:, 1]), (d2 * e1[:, 0] - d1 * e2[:, 0])])[ok] / det[ok, None]
            good = np.hypot(*g.T) > 0.5                     # metres along per metre: about 1 inside a strip
            P.append(T[ok][good]); G.append(g[good])
        self.P = np.concatenate(P) if P else np.zeros((0, 3, 2))
        self.G = np.concatenate(G) if G else np.zeros((0, 2))
        self.tree = shapely.STRtree(shapely.polygons(self.P)) if len(self.P) else None

    def angle(self, c):
        """The angle of the way at plan point c, None off the strips."""
        if self.tree is None:
            return None
        k = self.tree.query(shapely.Point(c), predicate="intersects")
        if not len(k):
            return None
        g = self.G[k[0]]
        return float(np.arctan2(g[1], g[0]))


def meshes(road, shapes, lanes=None, ways=None):
    """{material: (V, N, F, C)} of all painted polygons. C: rg the way cars go over it (cos and sin of twice its angle, from 0..255), a its
    age (0..0.3: older paint is a little greyer and yellower, and wears through sooner). The way is the lanes' where there are any, else the
    piece's long side; a crosswalk's pieces have theirs in `ways` (by id), whatever lanes cross there."""
    out = {}
    for mat, P in shapes.items():
        Vs, Ns, Fs, Cs, n = [], [], [], [], 0
        for p in P:
            v, nn, f = drape(road, p)
            a = age(p.centroid.coords[0])
            th = (ways or {}).get(id(p))
            if th is None and lanes is not None:
                th = lanes.angle(p.centroid.coords[0])
            if th is None:
                r = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:3]
                e = r[1:] - r[:-1]
                q = e[int(np.argmax(np.hypot(*e.T)))]
                th = float(np.arctan2(q[1], q[0]))
            c = np.round([127.5 + 127 * np.cos(2 * th), 127.5 + 127 * np.sin(2 * th), 255, 255 * a]).astype(np.uint8)
            Vs += v; Ns += nn; Fs += [q + n for q in f]; Cs += [np.tile(c, (len(q), 1)) for q in v]
            n += sum(len(q) for q in v)
        if Vs:
            out[mat] = (np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs), np.concatenate(Cs))
    return out


def drape_tris(road, T, A, lift):
    """Flat triangles T (m, 3, 2) with attributes A (m, 3, k), cut along the road's triangles and laid `lift` above them, the attributes carried
    over by where each new corner lies in its old triangle: (V, N, F, A). Both are convex, so is every piece, and a fan triangulates it."""
    src = shapely.polygons(T)
    ok = shapely.area(src) > 1e-10
    i_src, i_road = road.tree.query(src[ok], predicate="intersects")
    i_src = np.flatnonzero(ok)[i_src]
    pieces = shapely.intersection(src[i_src], road.poly[i_road], grid_size=None)
    Vs, Ns, Fs, As, n = [], [], [], [], 0
    for s, k, g in zip(i_src, i_road, pieces):
        for q in shapely.get_parts(g):
            if q.geom_type != "Polygon" or q.area < 1e-9:
                continue
            c = np.asarray(shapely.orient_polygons(q, exterior_cw=False).exterior.coords)[:-1]
            if len(c) < 3:
                continue
            a, b, d = T[s]
            M = np.array([[b[0] - a[0], d[0] - a[0]], [b[1] - a[1], d[1] - a[1]]])
            w = np.linalg.solve(M, (c - a).T).T
            bary = np.column_stack([1 - w.sum(1), w])
            m = len(c)
            Vs.append(np.column_stack([c[:, 0], road.y(k, c) + lift, c[:, 1]]))
            Ns.append(np.tile(road.n[k], (m, 1)))
            As.append(bary @ A[s])
            Fs.append(np.column_stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)]) + n)
            n += m
    if not Vs:
        return None
    return np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Fs), np.concatenate(As)
