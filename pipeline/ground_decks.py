"""Elevated freeways, their ramps, and footbridges, from the lidar's points on bridge decks.

  python ground_decks.py        # after ground_surface.py; ground_mesh.py puts the result into the tiles
  -> WORK/ground_structures.pkl and _far.pkl {(i, j): [mesh, ...]}, WORK/ground_decks.pkl [{outline, y0, ...}]

The survey shows the top deck only. Decks are cut into pieces wherever the height jumps; a piece that runs on below another
one is joined through the gap. Every piece becomes a box girder with overhanging slab, parapets, and columns that keep off the
streets below. Bridges in ground_levels.py (streets over tunnels and the creek) are not repeated here.
Not there: the lower decks of I-280 and of the Bay Bridge approach, which nobody can see from the air.
"""
from __future__ import annotations

import copy
import pickle
import sys
from collections import defaultdict

import numpy as np
import shapely
import triangle as trilib
from scipy import sparse
from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter, gaussian_filter1d, label, map_coordinates, maximum_filter, minimum_filter, minimum_filter1d
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString, Point, Polygon

import ground_sites
from common import CORE, TILE, WORK
from ground_io import put
from ground_surface import fit, rasterize
from heightfield import NX, NZ, X0, Z0

JUMP = 0.6                    # neighbouring cells further apart in height are different decks
SLAB, OVER, DEPTH = 0.35, 1.5, 1.9      # edge of the slab, its overhang, depth of the girder
RAIL, RAIL_W = 0.86, 0.28
SPAN = 30.0


def parts(g):
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0.05]


def freeways():
    from ground_osm import load

    return [g for g, t in load()[0] if t.get("highway", "").startswith("motorway")]


def footprint():
    """What lies below the freeways, from the last run of this script; ground_classes.py paves it."""
    f = WORK / "ground_decks.pkl"
    ps = [p["poly"].buffer(0.8).simplify(0.4) for p in pickle.load(open(f, "rb")) if p["freeway"]] if f.exists() else []
    return shapely.unary_union(ps)


# ---- pieces ----------------------------------------------------------------------------------------------------------

def pieces(d, g):
    """[(k0, i0, mask, height with NaN where hidden[, it is a street])]"""
    import ground_levels as gl

    under = []
    for b in pickle.loads((WORK / "ground_under.pkl").read_bytes()):
        q, y, (w0, w1) = b["p"][:b["last"] + 1], b["y"][:b["last"] + 1], b["w"]
        u = np.gradient(q, axis=0)
        u /= np.maximum(np.hypot(*u.T), 1e-6)[:, None]
        s = np.column_stack([-u[:, 1], u[:, 0]])
        area = shapely.Polygon(np.concatenate([q - s * w0, (q + s * w1)[::-1]])).buffer(0)
        x0, z0, x1, z1 = area.bounds
        i0, k0, i1, k1 = int(x0 - X0) - 12, int(z0 - Z0) - 12, int(x1 - X0) + 14, int(z1 - Z0) + 14
        zz, xx = np.mgrid[k0:k1, i0:i1]
        c = np.column_stack([xx.ravel() + X0, zz.ravel() + Z0]).astype(float)
        near = np.argmin(((c[:, None] - q[None]) ** 2).sum(-1), 1)
        hh = y[near].reshape(zz.shape)
        own = np.isfinite(d[k0:k1, i0:i1]) & (np.abs(d[k0:k1, i0:i1] - hh) < 0.8) & shapely.contains_xy(area.buffer(4), *c.T).reshape(zz.shape)      # what is seen of it
        mk = shapely.contains_xy(area, *c.T).reshape(zz.shape)
        under.append((k0, i0, mk, np.where(mk, hh, np.nan), own))
    m = np.isfinite(d)
    m = binary_closing(m, np.ones((3, 3))) & (rasterize([gl.zones_union().buffer(4)]) == 0)
    _, idx = distance_transform_edt(~np.isfinite(d), return_indices=True)
    h = np.where(m, d[tuple(idx)], np.nan)
    m &= h - g > 0.12
    for k0, i0, mk, _, own in under:
        m[k0:k0 + mk.shape[0], i0:i0 + mk.shape[1]] &= ~own
    # two roadways side by side, one higher than the other: they stay apart up to where they meet. Not where one passes under the other: there's
    # little enough to be seen of it
    lo, hi = minimum_filter(np.where(m, h, 1e9), 3), maximum_filter(np.where(m, h, -1e9), 3)
    step = m & (hi - lo > 1.5 * JUMP) & (hi - lo < 2.5)
    sl, ns = label(step, np.ones((3, 3)))
    step &= (np.bincount(sl.ravel()) >= 10)[sl]
    m &= ~step
    n = int(m.sum())
    ids = np.full(m.shape, -1)
    ids[m] = np.arange(n)
    rows, cols = [], []
    for a, b in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))), ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
        ok = m[a] & m[b] & (np.abs(np.nan_to_num(h[a]) - np.nan_to_num(h[b])) < JUMP)
        rows.append(ids[a][ok])
        cols.append(ids[b][ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    _, lab = connected_components(sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    size = np.bincount(lab)
    L = np.full(m.shape, -1)
    L[m] = np.where(size[lab] >= 24, lab, -1)               # a street between two freeways above it shows only in strips; what stays small goes in build()
    k, i = np.nonzero(L >= 0)
    y, lb = h[k, i], L[k, i]
    # cells of a deck that end below another one
    up = np.full(m.shape, -1)
    top = np.where(L >= 0, h, -1e9)
    for dk in range(-3, 4):
        for di in range(-3, 4):
            a = np.roll(top, (dk, di), (0, 1))
            b = np.roll(L, (dk, di), (0, 1))
            q = (L >= 0) & (a > np.nan_to_num(h) + 2.5)
            up = np.where(q, b, up)
    clusters = []
    for u in np.unique(up[up >= 0]):
        c, nc = label(up == u, np.ones((3, 3)))
        for q in range(1, nc + 1):
            kk, ii = np.nonzero(c == q)
            for l in np.unique(L[kk, ii]):
                s = L[kk, ii] == l
                if s.sum() >= 4:
                    clusters.append(dict(u=u, l=l, k=kk[s], i=ii[s], c=np.array([ii[s].mean(), kk[s].mean()]), y=h[kk[s], ii[s]].mean()))
    parent = {}

    def root(a):
        while parent.get(a, a) != a:
            a = parent[a]
        return a

    hulls = defaultdict(list)
    cand = []
    for a in range(len(clusters)):
        for b in range(a + 1, len(clusters)):
            A, B = clusters[a], clusters[b]
            r = np.hypot(*(A["c"] - B["c"]))
            if A["u"] != B["u"] or r > 70 or abs(A["y"] - B["y"]) > 0.6 + 0.05 * r:
                continue
            t = np.linspace(0.1, 0.9, 17)[:, None]
            q = np.rint(A["c"] + (B["c"] - A["c"]) * t).astype(int)
            if (L[q[:, 1], q[:, 0]] == A["u"]).mean() > 0.6:
                cand.append((r, a, b))
    used, joined = set(), 0
    for r, a, b in sorted(cand):
        if a in used or b in used:
            continue
        used |= {a, b}
        A, B = clusters[a], clusters[b]
        p = np.concatenate([np.column_stack([c["i"], c["k"]]) for c in (A, B)])
        hu = shapely.MultiPoint(p).convex_hull.buffer(0.3)
        parent[root(A["l"])] = root(B["l"])
        hulls[A["l"]].append(hu)
        joined += 1
    groups, hull = defaultdict(list), defaultdict(list)
    for l in np.unique(lb):
        groups[root(l)].append(l)
        hull[root(l)] += hulls.get(l, [])
    out = [(*u[:4], True) for u in under]
    order = np.argsort(lb, kind="stable")
    st = {l: (s, e) for l, s, e in zip(*np.unique(lb[order], return_index=True), np.append(np.unique(lb[order], return_index=True)[1][1:], len(lb)))}
    for r, ls in groups.items():
        sel = np.concatenate([order[slice(*st[l])] for l in ls])
        k0, k1, i0, i1 = k[sel].min() - 12, k[sel].max() + 13, i[sel].min() - 12, i[sel].max() + 13
        mk, hh = np.zeros((k1 - k0, i1 - i0), bool), np.full((k1 - k0, i1 - i0), np.nan)
        mk[k[sel] - k0, i[sel] - i0] = True
        hh[k[sel] - k0, i[sel] - i0] = y[sel]
        for q in hull[r]:
            zz, xx = np.mgrid[k0:k1, i0:i1]
            mk |= shapely.contains_xy(q, xx.ravel(), zz.ravel()).reshape(mk.shape)
        out.append((k0, i0, mk, hh))
    print(f"{len(out)} decks, {joined} joined below another one, {len(under)} whole bridges of streets below freeways")
    return out


def straighten(r, sigma=5.0, step=1.0, most=0.45):
    """The edge without the lidar's wiggles; real corners stay."""
    n = max(int(r.length / step), 8)
    c = shapely.get_coordinates(shapely.line_interpolate_point(r, np.arange(n) * r.length / n))
    v = gaussian_filter1d(c, sigma / (r.length / n), axis=0, mode="wrap")
    d = np.hypot(*(v - c).T)
    f = np.clip((most * 1.6 - d) / (most * 0.6), 0, 1)
    f = gaussian_filter1d(minimum_filter1d(f, 5, mode="wrap"), 1.0, mode="wrap")
    return c + (v - c) * f[:, None]


class Piece:
    end = None                                                       # how it leaves its measured height towards a wall that it is joined to

    def __init__(self, k0, i0, mk, hh, street=False):
        import contourpy

        self.street = street                                  # a street's bridge, whatever runs above it

        self.org = np.array([i0 + X0, k0 + Z0], float)
        ok = np.isfinite(hh)
        v, m = fit(np.where(ok, hh, np.nanmedian(hh)), ok.astype(float), 4.0, 0.08)
        have = m > 0.02
        d, idx = distance_transform_edt(~have, return_indices=True)
        v = np.where(have, v, v[tuple(idx)])
        v = self.beside(v, np.where(ok, hh, np.nan), have, mk & ~have)
        if (mk & ~have).any():
            # below another deck: a smooth surface from one side to the other
            w = v.copy()
            for _ in range(400):
                w = np.where(have, v, (np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1)) / 4)
            v = w
        self.h, self.mk = v, mk
        x, z = self.org[0] + np.arange(mk.shape[1]), self.org[1] + np.arange(mk.shape[0])
        ls = contourpy.contour_generator(x, z, gaussian_filter(mk.astype(float), 1.1), line_type="Separate").lines(0.5)
        ps = [Polygon(l) for l in ls if len(l) > 6]
        ps = sorted([p.buffer(0) for p in ps if p.area > 12], key=lambda p: -p.area)
        g = shapely.Polygon()
        for p in ps:
            g = g.symmetric_difference(p)
        g = shapely.unary_union([Polygon(straighten(p.exterior), [straighten(q) for q in p.interiors
                                                                         if Polygon(q).area > 4 and not Polygon(q).buffer(-0.9).is_empty]).buffer(0)
                                 for p in parts(g)]).simplify(0.025)
        self.poly = max(parts(g), key=lambda p: p.area) if parts(g) else shapely.Polygon()

    @staticmethod
    def beside(v, h, have, below):
        """The fit mixes a deck with the higher one next to it; along such an edge each one is smoothed by itself."""
        k = np.isfinite(h)
        n = distance_transform_edt(~k, return_indices=True)[1]
        f = np.where(k, h, h[tuple(n)])                                                 # beyond the edge the height of the nearest side goes on
        jump = maximum_filter(f, 3) - minimum_filter(f, 3) > 1.5 * JUMP
        if not jump.any():
            return v
        a, b = (np.abs(np.diff(f, axis=x)) < JUMP for x in (0, 1))                       # what is joined
        w = f.copy()
        for _ in range(16):
            dz, dx = np.diff(w, axis=0) * a * 0.2, np.diff(w, axis=1) * b * 0.2
            w[:-1] += dz
            w[1:] -= dz
            w[:, :-1] += dx
            w[:, 1:] -= dx
        t = np.clip((distance_transform_edt(~jump) - 9) / 6, 0, 1)
        return np.where(below, v, np.where(have, v * t + w * (1 - t), np.where(t < 1, w, v)))

    def y(self, p):
        q = (np.asarray(p, float) - self.org)[..., ::-1]
        v = map_coordinates(self.h, np.moveaxis(np.atleast_2d(q), -1, 0), order=1, mode="nearest")
        if self.end:
            a, n, run, more = self.end
            v = v + more * np.clip(1 - ((np.atleast_2d(p) - a) @ n) / run, 0, 1)
        return v if q.ndim > 1 else v[0]

    def join(self, J):
        """Goes on straight to an opening in a wall (ground_sites.JOINS). Returns where the parapet stays open and the piece as its parapets see it, whose top ends at the wall's."""
        a, b = np.array(J["ends"], float)
        t = (b - a) / np.hypot(*(b - a))
        n = np.array([-t[1], t[0]])
        n *= np.sign((np.array(J["at"]) - a) @ n)
        c, d = a - t * 30 + n * J["run"], b + t * 30 + n * J["run"]
        p, q = sorted(np.asarray(self.poly.intersection(LineString([c, d])).coords)[[0, -1]], key=lambda v: v @ t)
        rest = max(parts(self.poly.difference(Polygon([c, d, d - n * 60, c - n * 60]))), key=lambda g: g.area)
        self.poly = max(parts(rest.union(Polygon([a - t * RAIL_W, b + t * RAIL_W, q, p]).buffer(0.002, join_style="mitre"))), key=lambda g: g.area)
        s = (RAIL_W + 0.03) / J["run"]
        free = Polygon([a - n * 0.1, b - n * 0.1, b + (q - t * RAIL_W - b) * s, a + (p + t * RAIL_W - a) * s])
        y, rail = float(self.y((a + b) / 2)), copy.copy(self)
        self.end, rail.end = (a, n, J["run"], J["floor"] - y), (a, n, J["run"], J["top"] - J["rail"] - y)
        return free, rail

    def grad(self, p, e=1.5):
        p = np.asarray(p)
        return np.stack([(self.y(p + [e, 0]) - self.y(p - [e, 0])) / (2 * e), (self.y(p + [0, e]) - self.y(p - [0, e])) / (2 * e)], -1)


# ---- meshes ----------------------------------------------------------------------------------------------------------

class Bag:
    """Triangles by tile and name."""

    def __init__(self):
        self.t = defaultdict(list)

    def add(self, name, P, N, U, ix):
        P, N, U, ix = np.asarray(P, float), np.asarray(N, float), np.asarray(U, float), np.asarray(ix)
        c = P[ix].mean(1)
        ij = np.floor(c[:, [0, 2]] / TILE).astype(int)
        for a, b in np.unique(ij, axis=0):
            s = (ij == (a, b)).all(1)
            u, jx = np.unique(ix[s], return_inverse=True)
            self.t[int(a), int(b)].append((name, P[u] - [a * TILE, 0, b * TILE], N[u], U[u], jx.reshape(-1, 3)))

    def meshes(self):
        out = {}
        for ij, l in self.t.items():
            by = defaultdict(list)
            for m in l:
                by[m[0]].append(m[1:])
            out[ij] = []
            for name, q in by.items():
                n = np.cumsum([0] + [len(a[0]) for a in q])
                out[ij].append(dict(name=name, material="structure", position=np.concatenate([a[0] for a in q]), normal=np.concatenate([a[1] for a in q]),
                                    uv=np.concatenate([a[2] for a in q]), index=np.concatenate([a[3] + o for a, o in zip(q, n)])))
        return out


def cdt(poly, step=8.0, seg=4.0):
    """Triangles of a polygon, counter-clockwise from above, with a grid of points inside."""
    segs, n = [], 0
    V, holes = [], []
    for i, r in enumerate([poly.exterior] + list(poly.interiors)):
        c = np.asarray(r.segmentize(seg).coords)[:-1]
        k = np.arange(len(c)) + n
        segs.append(np.column_stack([k, np.roll(k, -1)]))
        V.append(c)
        n += len(c)
        if i:
            holes.append(np.asarray(Polygon(r).representative_point().coords)[0])
    x0, z0, x1, z1 = poly.bounds
    X, Z = np.meshgrid(np.arange(np.ceil(x0 / step), x1 / step) * step, np.arange(np.ceil(z0 / step), z1 / step) * step)
    q = np.column_stack([X.ravel(), Z.ravel()])
    q = q[shapely.contains_xy(poly.buffer(-0.35 * step), *q.T)] if len(q) else q.reshape(-1, 2)
    V = np.concatenate(V + [q])
    o = V.mean(0)
    a = dict(vertices=V - o, segments=np.concatenate(segs))
    if holes:
        a["holes"] = np.array(holes) - o
    t = trilib.triangulate(a, "p")
    V, T = t["vertices"] + o, t["triangles"]
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    ar = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return V, np.where((ar < 0)[:, None], T[:, [0, 2, 1]], T)[np.abs(ar) > 1e-9]


def flat(bag, name, pc, poly, dy, up, u=None, seg=4.0):
    """The shader (groundMaterial.ts, deckSurf) reads uv: x 1 for a roadway of asphalt; y as in sides()."""
    for p in parts(poly):
        V, T = cdt(p, 2 * seg, seg)
        g = pc.grad(V)
        n = np.column_stack([-g[:, 0], np.ones(len(V)), -g[:, 1]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        uv = np.column_stack([np.full(len(V), 1.0 if u is None else u), np.zeros(len(V))])
        bag.add(name, np.column_stack([V[:, 0], pc.y(V) + dy, V[:, 1]]), n if up else -n, uv, T if up else T[:, ::-1])


def soffit(bag, pc, poly, dy, ways, wt, seg=4.0):
    """The underside of a girder. uv: metres along and across the nearest roadway, so that the marks of the formwork follow it."""
    for p in parts(poly):
        V, T = cdt(p, 2 * seg, seg)
        g = pc.grad(V)
        n = np.column_stack([g[:, 0], -np.ones(len(V)), g[:, 1]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        if ways is None:
            r = p.minimum_rotated_rectangle.exterior.coords
            e = max(((np.subtract(r[k + 1], r[k])) for k in (0, 1)), key=lambda e: np.hypot(*e))
            e = e / max(np.hypot(*e), 1e-9)
            uv = np.column_stack([V @ e, V @ [-e[1], e[0]]])
            W, ix = V, T
            nn = n
        else:
            w = wt.query_nearest(shapely.points(V[T].mean(1)), all_matches=False)[1]
            key, ix = np.unique(np.column_stack([T.ravel(), np.repeat(w, 3)]), axis=0, return_inverse=True)
            ix = ix.reshape(-1, 3)
            W, nn = V[key[:, 0]], n[key[:, 0]]
            L, q = np.array(ways, dtype=object)[key[:, 1]], shapely.points(W)
            s = shapely.line_locate_point(L, q)
            at = lambda s: shapely.get_coordinates(shapely.line_interpolate_point(L, s))
            t = at(s + 1) - at(np.maximum(s - 1, 0))
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
            d = W - at(s)
            uv = np.column_stack([s + (d * t).sum(1), t[:, 0] * d[:, 1] - t[:, 1] * d[:, 0]])
        bag.add("girder", np.column_stack([W[:, 0], pc.y(W) + dy, W[:, 1]]), nn, uv, ix[:, ::-1])


def sides(bag, name, pc, poly, lo, hi, seg=4.0):
    """Upright faces round a polygon, looking outward. uv: metres along, height above the lower edge, plus 4 on girders; columns count downwards from -1."""
    off = 4.0 if name == "girder" else 0.0
    for p in parts(poly):
        p = shapely.geometry.polygon.orient(p)
        for r in [p.exterior] + list(p.interiors):
            c = np.asarray(r.segmentize(seg).coords)
            a, b = c[:-1], c[1:]
            d = b - a
            ln = np.maximum(np.hypot(*d.T), 1e-9)
            n = np.column_stack([d[:, 1] / ln, np.zeros(len(a)), -d[:, 0] / ln])
            # round where the edge only bends
            m = n + np.roll(n, 1, 0)
            m /= np.maximum(np.linalg.norm(m, axis=1), 1e-9)[:, None]
            m = np.where(((n * np.roll(n, 1, 0)).sum(1) > 0.9)[:, None], m, np.nan)
            na, nb = np.where(np.isfinite(m), m, n), np.where(np.isfinite(np.roll(m, -1, 0)), np.roll(m, -1, 0), n)
            ya, yb = pc.y(a), pc.y(b)
            Q = np.stack([np.column_stack(q) for q in ((a[:, 0], ya + lo, a[:, 1]), (b[:, 0], yb + lo, b[:, 1]), (b[:, 0], yb + hi, b[:, 1]), (a[:, 0], ya + hi, a[:, 1]))], 1)
            z, s1 = np.full(len(a), off), np.cumsum(ln)
            s0 = s1 - ln
            uv = np.stack([np.column_stack(q) for q in ((s0, z), (s1, z), (s1, z + hi - lo), (s0, z + hi - lo))], 1)
            ix = (np.arange(len(a))[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
            bag.add(name, Q.reshape(-1, 3), np.stack([na, nb, nb, na], 1).reshape(-1, 3), uv.reshape(-1, 2), ix)


def column(bag, x, z, y0, y1, r, n=15):
    a = np.linspace(0, 2 * np.pi, n)
    c, s = np.cos(a), np.sin(a)
    P = np.concatenate([np.column_stack([x + r * c, np.full(n, y), z + r * s]) for y in (y0, y1)])
    N = np.tile(np.column_stack([c, np.zeros(n), s]), (2, 1))
    U = np.concatenate([np.column_stack([a * r, np.full(n, y)]) for y in (-1.0, -1.0 - (y1 - y0))])
    i = np.arange(n - 1)
    # seen from outside, up is to the left of the way round
    bag.add("column", P, N, U, np.concatenate([np.column_stack([i, i + n + 1, i + n]), np.column_stack([i, i + 1, i + n + 1])]))


def build():
    d = np.load(WORK / "deck.npy")
    g = np.load(WORK / "ground_h_final.npy")
    cls = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    P = [q for q in (Piece(*p) for p in pieces(d, g)) if q.poly.area > 40]
    ways = freeways()
    wt = shapely.STRtree(ways)
    core = shapely.box(*CORE)
    P = [p for p in P if p.poly.intersects(core)]
    pt = shapely.STRtree([p.poly for p in P])
    bag, far, info, ncol, skipped = Bag(), Bag(), [], 0, 0

    def ground(p):
        k, i = np.clip(np.rint(p[..., 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(p[..., 0] - X0).astype(int), 0, NX - 1)
        return g[k, i]

    for me, pc in enumerate(P):
        poly = pc.poly
        w = 2 * poly.area / poly.length
        road = wt.query(poly, predicate="intersects")
        fw = len(road) > 0 and not pc.street
        lines = shapely.unary_union([ways[i].intersection(poly.buffer(3)) for i in road]) if fw else None
        depth, over, slab = (DEPTH, min(OVER, 0.28 * w), SLAB) if fw else (1.1 if pc.street else 0.55, min(0.3, 0.2 * w), 0.25)
        # open ends: the edge runs across the road, or the next surface is right there
        ends = []
        for r in [poly.exterior] + list(poly.interiors):
            c = np.asarray(r.segmentize(3.0).coords)
            a, b = c[:-1], c[1:]
            m, e = (a + b) / 2, b - a
            ln = np.maximum(np.hypot(*e.T), 1e-9)
            y = pc.y(m)
            out = m + np.column_stack([e[:, 1], -e[:, 0]]) / ln[:, None] * (1.8 if r.is_ccw else -1.8)
            meet = np.abs(ground(out) - y) < (0.9 if pc.street else 0.5)
            other = np.zeros(len(m), bool)
            i, j = pt.query(shapely.points(out), predicate="intersects")
            for q, o in zip(i, j):
                if o != me and abs(P[o].y(out[q]) - y[q]) < 0.7:
                    other[q] = True
            if fw:
                i, j = wt.query_nearest(shapely.points(m), all_matches=False)
                L = np.array(ways, dtype=object)[j]
                s = shapely.line_locate_point(L, shapely.points(m))
                t = shapely.get_coordinates(shapely.line_interpolate_point(L, s + 1)) - shapely.get_coordinates(shapely.line_interpolate_point(L, np.maximum(s - 1, 0)))
                across = np.abs((t * e).sum(1)) / np.maximum(np.hypot(*t.T), 1e-9) / ln < 0.6
                meet &= across
            ends += [LineString([p, q]) for p, q, f in zip(a, b, meet | other) if f]
        gone = shapely.unary_union(ends).buffer(0.45, cap_style="flat") if ends else shapely.Polygon()
        rh, by = RAIL if fw else 1.05, pc
        for J in ground_sites.JOINS:
            if poly.contains(Point(J["at"])):
                free, by = pc.join(J | dict(rail=rh))
                gone, poly = gone.union(free), pc.poly
        rail = poly.difference(poly.buffer(-RAIL_W, join_style="mitre")).difference(gone)
        edge = poly.exterior if not poly.interiors else shapely.unary_union([poly.exterior] + list(poly.interiors))
        shapely.prepare(edge)
        girder = poly.buffer(-over, join_style="mitre")
        for q, seg, tol in ((bag, 4.0, 0.0), (far, 12.0, 0.12)):
            slim = lambda g: g.simplify(tol) if tol else g
            top, gi, ra = slim(poly), slim(girder), rail
            if tol:
                ra = top.difference(top.buffer(-RAIL_W, join_style="mitre")).difference(gone)
            flat(q, "deck", pc, top, 0.0, True, 1.0 if fw else 0.0, seg)
            flat(q, "parapet", by, ra, rh, True, 0.0, seg)
            sides(q, "parapet", by, ra, 0.0, rh, seg)
            sides(q, "girder", pc, top, -slab, 0.0, seg)
            if not tol:
                soffit(q, pc, poly.difference(girder), -slab, ways if fw else None, wt)
            sides(q, "girder", pc, gi, -depth, -slab, seg)
            soffit(q, pc, gi, -depth, ways if fw else None, wt, seg)
        # columns
        spots = []
        if fw:
            for l in shapely.get_parts(shapely.line_merge(lines) if lines.geom_type == "MultiLineString" else lines):
                if l.geom_type == "LineString" and l.length > 8:
                    spots += [(l, s) for s in np.arange(min(12.0, l.length / 2), l.length, SPAN)]
        else:
            r = poly.minimum_rotated_rectangle
            c = np.asarray(r.exterior.coords)
            k = 0 if np.hypot(*(c[1] - c[0])) > np.hypot(*(c[2] - c[1])) else 1
            l = LineString([(c[k] + c[(k + 3) % 4]) / 2, (c[k + 1] + c[(k + 2) % 4]) / 2])
            spots = [(l, l.length * f) for f in (0.12, 0.88)]
        done = []
        for l, s0 in spots:
            for ds in (0, 4, -4, 8, -8, 12, -12):
                s = s0 + ds
                if not 0 <= s <= l.length:
                    continue
                c = np.asarray(l.interpolate(s).coords)[0]
                t = np.asarray(l.interpolate(min(s + 1, l.length)).coords)[0] - np.asarray(l.interpolate(max(s - 1, 0)).coords)[0]
                t /= max(np.hypot(*t), 1e-9)
                n = np.array([-t[1], t[0]])
                cut = LineString([c - n * 40, c + n * 40]).intersection(poly)
                cut = [q for q in shapely.get_parts(cut) if q.geom_type == "LineString" and q.distance(Point(c)) < 2]
                if not cut:
                    break
                a, b = np.asarray(cut[0].coords)[[0, -1]]
                mid, wd = (a + b) / 2, np.hypot(*(b - a))
                if any(np.hypot(*(mid - q)) < 0.55 * SPAN for q in done):
                    break
                k = 1 if wd < 12 else 2 if wd < 26 else 3
                f = [0.5] if k == 1 else [0.24, 0.76] if k == 2 else [0.15, 0.5, 0.85]
                q = np.array([a + (b - a) * v for v in f])
                R = 0.95 if fw and k == 1 else 0.75 if fw else 0.3
                yt, yg = pc.y(q) - depth, ground(q)
                if (yt - yg < 1.2).any():
                    break                                       # an abutment or a bank
                ring = np.concatenate([q + [np.cos(v) * (R + 0.5), np.sin(v) * (R + 0.5)] for v in np.arange(0, 6.3, 0.8)] + [q])
                kk, ii = np.clip(np.rint(ring[:, 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(ring[:, 0] - X0).astype(int), 0, NX - 1)
                low = [o for o in pt.query(shapely.MultiPoint(q).buffer(R + 0.4), predicate="intersects") if o != me and P[o].y(q[0]) < yt.min()]
                if (cls[kk, ii] == 1).any() or low:
                    continue
                for (x, z), y1, y0 in zip(q, yt, yg):
                    column(bag, x, z, y0 - 0.4, y1 + 0.05, R)
                    column(far, x, z, y0 - 0.4, y1 + 0.05, R, 7)
                    ncol += 1
                done.append(mid)
                break
            else:
                skipped += 1
        info.append(dict(poly=poly, freeway=fw, y0=float(pc.y(np.asarray(poly.exterior.coords)).min()), columns=done))
    out = []
    for q, name in ((bag, "ground_structures.pkl"), (far, "ground_structures_far.pkl")):
        out.append({k: v for k, v in q.meshes().items() if CORE[0] <= k[0] * TILE < CORE[2] and CORE[1] <= k[1] * TILE < CORE[3]})
        put(WORK / name, out[-1])
    M = out[0]
    f = np.array([sum(len(m["index"]) for m in v) for v in out[1].values()])
    print(f"far: {f.sum()} triangles in {len(f)} tiles, most {f.max() if len(f) else 0}")
    put(WORK / "ground_decks.pkl", info)
    n = defaultdict(int)
    for l in M.values():
        for m in l:
            n[m["name"]] += len(m["index"])
    print(f"{len(P)} pieces ({sum(p['freeway'] for p in info)} of freeways), {sum(p['poly'].area for p in info) / 1e4:.1f} ha, {ncol} columns, {skipped} bents without a place; triangles {dict(n)}")


if __name__ == "__main__":
    sys.exit(build())
