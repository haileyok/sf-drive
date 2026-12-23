"""What carries the decks within the map (landmarks_plan.json `decks_list`): girders, columns, bent caps, parapets, retaining walls, lamp posts.

  python engine/export/landmarks_decks.py [dump folder]      -> <dump>/decks_<i>_<j>.json and .bin, one per tile, in landmarks_dump.py's form
  then landmarks_prep.py and landmarks.mjs as for any landmark: each tile's piece goes into landmarks@i_j.

GROUND makes each deck's slab (fine/decks.py): the top from work/ground/deck_tops.npz, 25 cm thick, flush with the outline, its edge and its
underside. Here, from the same tops:
- the girder under the slab, set back by the overhang: upright webs from the slab's underside down to the girder's depth, a flat soffit;
- parapets along every edge that does not run on into the ground or into another deck: on freeways a concrete barrier (Caltrans' F-shape,
  86 cm), on other decks a low concrete curb with a steel railing;
- retaining walls under the edge where the deck is less than 3.2 m over the ground beside it (the approaches on fill);
- the columns at the plan's `columns` (the survey's, kept off the streets), round, standing on the street under the deck
  (ground_h_deck.npy); those of one bent under a cap beam, a lone one with a flared head;
- lamp posts on the freeways' barriers every 48 m, each with its light at night.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import shapely
import triangle as trilib
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

H = Path.home()
PLAN = Path(__file__).resolve().parent / "landmarks_plan.json"
TOPS = Path(os.environ.get("SF_DECKS", H / "scratch-ref/sf-drive/work/ground/deck_tops.npz"))
WORK = Path(os.environ.get("SF_WORK", H / "scratch-ref/sf-drive/work_west"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "scratch-ref/sf-drive/work/landmarks/eng/dump"
ORIGIN = np.array([830.0, 0.0, 2135.0])
X0G, Z0G = -3884.0, -3628.0               # ground_h_deck.npy: 1 m cells, world x, z of [0, 0]
SLAB, TILE = 0.25, 256
I0, I1, J0, J1 = -17, 5, -21, 1
SEG = 3.0                                  # m: longest piece of an edge
STEP = 1.2                                 # m: more between the ends of a piece of edge and the deck's top is another level (a branch under a branch)


def lin(h, k=1.0):
    h = h.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.minimum(1.0, np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4) * k / .75)      # tint: the sheets' mean albedo is 0.75


MATS = [dict(name="lm_smooth", color=[1, 1, 1], rough=.5, metal=0.0, emit=None, double=False, tile=3.0, engine=None, sheet="smooth"),
        dict(name="lm_metal", color=[1, 1, 1], rough=.5, metal=0.0, emit=None, double=False, tile=4.0, engine=None, sheet="metal"),
        dict(name="decks_lens_glow", color=[.9, .9, .86], rough=.2, metal=0, emit=[1, 1, 1], double=False, tile=1.0, engine=None, sheet=None)]
CONCRETE, METAL, LENS = 0, 1, 2
TILE_OF = [3.0, 4.0, 1.0]
GREY = lin("#a29e96")                      # weathered freeway concrete
SOFFIT = lin("#8f8c86")
STEEL = lin("#8c9092")


class Bag:
    """triangles in scene coordinates with the normal each should face, uv in metres, linear tint per corner, material per triangle"""

    def __init__(self):
        self.P, self.N, self.U, self.C, self.M = [], [], [], [], []

    def add(self, P, N, U, C, m):
        P = np.asarray(P, float).reshape(-1, 3, 3)
        t = len(P)
        if not t:
            return
        self.P.append(P)
        self.N.append(np.broadcast_to(np.asarray(N, float), (t, 3)).copy() if np.ndim(N) == 1 else np.asarray(N, float).reshape(t, 3))
        self.U.append(np.asarray(U, float).reshape(t, 3, 2) / TILE_OF[m])
        self.C.append(np.broadcast_to(np.asarray(C, float), (t, 3, 3)).copy() if np.ndim(C) == 1 else np.asarray(C, float).reshape(t, 3, 3))
        self.M.append(np.full(t, m, np.uint16))

    def quads(self, A, B, C, D, N, UA, UB, UC, UD, tint, m):
        """quads A B C D (arrays of points), N their normals"""
        A, B, C, D = (np.asarray(v, float).reshape(-1, 3) for v in (A, B, C, D))
        q = len(A)
        if not q:
            return
        N = np.broadcast_to(np.asarray(N, float), (q, 3))
        P = np.stack([np.stack([A, B, C], 1), np.stack([A, C, D], 1)], 1).reshape(-1, 3, 3)
        U = np.stack([np.stack([UA, UB, UC], 1), np.stack([UA, UC, UD], 1)], 1).reshape(-1, 3, 2)
        tint = np.asarray(tint, float)
        T = np.repeat(np.broadcast_to(tint, (q, 3)) if tint.ndim == 1 else tint.reshape(q, 3), 2, axis=0)
        self.add(P, np.repeat(N, 2, axis=0), U, np.repeat(T[:, None, :], 3, axis=1), m)

    def done(self):
        cat = lambda L, s: np.concatenate(L) if L else np.zeros(s)
        return cat(self.P, (0, 3, 3)), cat(self.N, (0, 3)), cat(self.U, (0, 3, 2)), cat(self.C, (0, 3, 3)), cat(self.M, (0,)).astype(np.uint16)


class Deck:
    def __init__(self, k, q, tops, G):
        self.k, self.q = k, q
        p = Polygon(q["outline"], q["holes"])
        self.poly = orient(shapely.make_valid(p) if not p.is_valid else p, 1.0)
        if self.poly.geom_type != "Polygon":
            self.poly = orient(max(shapely.get_parts(self.poly), key=lambda g: g.area), 1.0)
        h, self.o = tops[f"h{k}"].astype(np.float64), tops[f"o{k}"].astype(np.float64)
        bad = np.isnan(h)
        if bad.all():
            raise ValueError(f"deck {k} has no top")
        ind = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        self.h = h[tuple(ind)]
        x0, z0, x1, z1 = self.poly.bounds
        self.g0 = (int(np.floor(x0 + ORIGIN[0] - X0G)) - 12, int(np.floor(z0 + ORIGIN[2] - Z0G)) - 12)
        self.g = np.asarray(G[self.g0[1]:int(np.ceil(z1 + ORIGIN[2] - Z0G)) + 12, self.g0[0]:int(np.ceil(x1 + ORIGIN[0] - X0G)) + 12], np.float64)
        w = 2 * self.poly.area / self.poly.length
        self.fw = bool(q["freeway"])
        self.kind = "freeway" if self.fw else "street" if w > 6 else "foot"
        self.depth, self.over = {"freeway": (1.9, min(1.5, .28 * w)), "street": (1.1, min(.6, .2 * w)), "foot": (.55, min(.25, .2 * w))}[self.kind]

    def top(self, p):
        p = np.asarray(p, float).reshape(-1, 2)
        return ndimage.map_coordinates(self.h, [p[:, 1] - self.o[1], p[:, 0] - self.o[0]], order=1, mode="nearest")

    def ground(self, p):
        p = np.asarray(p, float).reshape(-1, 2)
        return ndimage.map_coordinates(self.g, [p[:, 1] + ORIGIN[2] - Z0G - self.g0[1], p[:, 0] + ORIGIN[0] - X0G - self.g0[0]], order=1, mode="nearest")


def rings(poly):
    """each ring of an oriented polygon, cut to SEG: (points, closed); the deck lies left of the way, outward is to the right"""
    return [np.asarray(shapely.segmentize(r, SEG).coords)[:-1] for r in [poly.exterior, *poly.interiors]]


def normals(a, b):
    e = b - a
    ln = np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-9)
    return np.column_stack([e[:, 1], -e[:, 0]]) / ln[:, None], ln


def open_edges(d, decks, tree, r):
    """per piece of the ring r: True where the deck runs on into the ground or into another deck"""
    a, b = r, np.roll(r, -1, axis=0)
    n, _ = normals(a, b)
    m = (a + b) / 2
    y = d.top(m)
    out = m + n * 1.8
    meet = np.abs(d.ground(out) - y) < .6
    other = np.zeros(len(m), bool)
    i, j = tree.query(shapely.points(out), predicate="intersects")
    for q, o in zip(i, j):
        if o != d.k and abs(decks[o].top(out[q])[0] - y[q]) < .7:
            other[q] = True
    jump = np.abs(d.top(a) - d.top(b)) > STEP
    return meet | other | jump


def miter(n_prev, n_next, most=2.0):
    v = n_prev + n_next
    v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
    c = np.maximum((v * n_next).sum(1), 1 / most)
    return v / c[:, None]


def runs(mask):
    """runs of False in a cyclic mask: [(start, count)] of pieces; one run of all when none is open"""
    n = len(mask)
    if not mask.any():
        return [(0, n, True)]
    s = int(np.argmax(mask))
    out, i = [], 0
    while i < n:
        k = (s + i) % n
        if mask[k]:
            i += 1
            continue
        j = i
        while j < n and not mask[(s + j) % n]:
            j += 1
        out.append(((s + i) % n, j - i, False))
        i = j
    return out


# profiles (d out of the edge, y over the deck's top), from outside bottom round the solid to inside bottom
BARRIER = [(0.0, -.03), (0.0, .86), (-.24, .86), (-.31, .33), (-.46, .08), (-.46, -.03)]
CURB = [(0.0, -.03), (0.0, .56), (-.32, .56), (-.32, -.03)]


def parapet(bag, d, r, mask, rng):
    prof = np.array(BARRIER if d.kind == "freeway" else CURB)
    n = len(r)
    nseg, _ = normals(r, np.roll(r, -1, axis=0))
    lamps, rails = [], []
    for s, cnt, closed in runs(mask):
        idx = [(s + i) % n for i in range(cnt + (0 if closed else 1))]
        P = r[idx]
        segn = nseg[[(s + i) % n for i in range(cnt)]]
        if closed:
            nv = miter(np.roll(segn, 1, axis=0), segn)
        else:
            nv = np.vstack([segn[:1], miter(segn[:-1], segn[1:]), segn[-1:]])
        y = d.top(P)
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0).T))]
        V = [np.column_stack([P[:, 0] + nv[:, 0] * dd, y + yy, P[:, 1] + nv[:, 1] * dd]) for dd, yy in prof]
        per = np.r_[0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]
        m = len(P)
        a, b = (np.arange(m), np.r_[np.arange(1, m), 0]) if closed else (np.arange(m - 1), np.arange(1, m))
        streak = 1 + rng.uniform(-.06, .06, len(a))
        for k in range(len(prof) - 1):
            dd, dy = prof[k + 1] - prof[k]
            pn = np.array([dy, -dd]) / max(np.hypot(dd, dy), 1e-9)
            mid = (nv[a] + nv[b]) / 2
            N = np.column_stack([mid[:, 0] * pn[0], np.full(len(a), pn[1]), mid[:, 1] * pn[0]])
            la, lb = L[a], np.where(b == 0, L[-1], L[b]) if closed else L[b]
            tint = GREY * (streak[:, None] * (.86 if k == 0 else 1.0))
            bag.quads(V[k][a], V[k][b], V[k + 1][b], V[k + 1][a], N, np.column_stack([la, np.full(len(a), per[k])]), np.column_stack([lb, np.full(len(a), per[k])]),
                      np.column_stack([lb, np.full(len(a), per[k + 1])]), np.column_stack([la, np.full(len(a), per[k + 1])]), tint, CONCRETE)
        if not closed:
            for e, sgn in ((0, -1), (m - 1, 1)):
                t = P[min(e + 1, m - 1)] - P[max(e - 1, 0)]
                t = t / max(np.linalg.norm(t), 1e-9) * sgn
                ring = np.array([V[k][e] for k in range(len(prof))])
                Tn = np.array([t[0], 0, t[1]])
                tri = np.array([[ring[0], ring[i], ring[i + 1]] for i in range(1, len(ring) - 1)])
                bag.add(tri, Tn, np.stack([tri[:, :, 0] * t[1] - tri[:, :, 2] * t[0], tri[:, :, 1]], -1), GREY, CONCRETE)
        if d.kind != "freeway":
            rails.append((P, nv, y, L))
        elif L[-1] > 60:
            for s0 in np.arange(24.0, L[-1] - 10, 60.0):
                i = int(np.searchsorted(L, s0)) - 1
                i = max(0, min(i, m - 2))
                f = (s0 - L[i]) / max(L[i + 1] - L[i], 1e-9)
                p = P[i] + (P[i + 1] - P[i]) * f
                nn = nv[i] + (nv[i + 1] - nv[i]) * f
                lamps.append((p, nn / np.linalg.norm(nn), float(d.top(p)[0])))
    return lamps, rails


def railing(bag, rails):
    """steel railing on the curbs of street and foot bridges: posts every 2 m, a top rail and a mid rail"""
    for P, nv, y, L in rails:
        q = np.column_stack([P[:, 0] - nv[:, 0] * .16, P[:, 1] - nv[:, 1] * .16])
        for z0, z1, w in ((1.02, 1.1, .06), (.78, .82, .03)):
            a, b = q[:-1], q[1:]
            ya, yb = y[:-1], y[1:]
            nn, _ = normals(a, b)
            for side in (1, -1):
                o = nn * w / 2 * side
                N = np.column_stack([nn[:, 0] * side, np.zeros(len(a)), nn[:, 1] * side])
                A = np.column_stack([a[:, 0] + o[:, 0], ya + z0, a[:, 1] + o[:, 1]])
                B = np.column_stack([b[:, 0] + o[:, 0], yb + z0, b[:, 1] + o[:, 1]])
                bag.quads(A, B, B + [0, z1 - z0, 0], A + [0, z1 - z0, 0], N, *[np.zeros((len(a), 2))] * 4, STEEL, METAL)
            A = np.column_stack([a[:, 0] - nn[:, 0] * w / 2, ya + z1, a[:, 1] - nn[:, 1] * w / 2])
            B = np.column_stack([b[:, 0] - nn[:, 0] * w / 2, yb + z1, b[:, 1] - nn[:, 1] * w / 2])
            bag.quads(A, B, B + np.column_stack([nn[:, 0] * w, np.zeros(len(a)), nn[:, 1] * w]), A + np.column_stack([nn[:, 0] * w, np.zeros(len(a)), nn[:, 1] * w]), [0, 1, 0],
                      *[np.zeros((len(a), 2))] * 4, STEEL, METAL)
        tot = L[len(P) - 1]
        for s0 in np.arange(0.0, tot + .01, 2.0):
            i = max(0, min(int(np.searchsorted(L, s0)) - 1, len(P) - 2))
            f = (s0 - L[i]) / max(L[i + 1] - L[i], 1e-9)
            c = q[i] + (q[i + 1] - q[i]) * f
            box(bag, c, y[i] + (y[i + 1] - y[i]) * f + .5, y[i] + (y[i + 1] - y[i]) * f + 1.03, .05, .05, (P[i + 1] - P[i]), STEEL, METAL)


def box(bag, c, y0, y1, wa, wb, along, tint, m, faces="NSEWT"):
    """upright box over c: wa along `along`, wb across"""
    t = np.asarray(along, float)
    t = t / max(np.linalg.norm(t), 1e-9)
    s = np.array([-t[1], t[0]])
    k = [c + t * wa / 2 * i + s * wb / 2 * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    P = lambda p, y: np.array([p[0], y, p[1]])
    for e in range(4):
        a, b = k[e], k[(e + 1) % 4]
        n = np.array([(b - a)[1], -(b - a)[0]])
        n = n / max(np.linalg.norm(n), 1e-9)
        if np.dot(n, (a + b) / 2 - c) < 0:
            n = -n
        L = np.linalg.norm(b - a)
        bag.quads(P(a, y0), P(b, y0), P(b, y1), P(a, y1), [n[0], 0, n[1]], [[0, y0]], [[L, y0]], [[L, y1]], [[0, y1]], tint, m)
    if "T" in faces:
        bag.quads(P(k[0], y1), P(k[1], y1), P(k[2], y1), P(k[3], y1), [0, 1, 0], [k[0]], [k[1]], [k[2]], [k[3]], tint, m)
    if "B" in faces:
        bag.quads(P(k[0], y0), P(k[1], y0), P(k[2], y0), P(k[3], y0), [0, -1, 0], [k[0]], [k[1]], [k[2]], [k[3]], tint, m)


def girder(bag, d, rng):
    G = d.poly.buffer(-d.over, join_style="mitre", mitre_limit=2.0)
    for g in shapely.get_parts(G):
        if g.geom_type != "Polygon" or g.area < 4:
            continue
        g = g.simplify(.05)
        if not g.is_valid:
            g = shapely.make_valid(g)
            g = max((q for q in shapely.get_parts(g) if q.geom_type == "Polygon"), key=lambda q: q.area, default=None)
            if g is None or g.area < 4:
                continue
        g = orient(g, 1.0)
        for r in rings(g):
            a, b = r, np.roll(r, -1, axis=0)
            n, ln = normals(a, b)
            ta, tb = d.top(a), d.top(b)
            L = np.r_[0, np.cumsum(ln)][:-1]
            ok = np.abs(ta - tb) < STEP                    # where a branch runs under another the top jumps: nothing there
            a, b, n, ln, ta, tb, L = a[ok], b[ok], n[ok], ln[ok], ta[ok], tb[ok], L[ok]
            A = np.column_stack([a[:, 0], ta - d.depth, a[:, 1]])
            B = np.column_stack([b[:, 0], tb - d.depth, b[:, 1]])
            Ct = np.column_stack([b[:, 0], tb - SLAB + .05, b[:, 1]])
            D = np.column_stack([a[:, 0], ta - SLAB + .05, a[:, 1]])
            tint = GREY * (1 + rng.uniform(-.05, .05, len(a)))[:, None] * .94
            bag.quads(A, B, Ct, D, np.column_stack([n[:, 0], np.zeros(len(a)), n[:, 1]]), np.column_stack([L, A[:, 1]]), np.column_stack([L + ln, B[:, 1]]),
                      np.column_stack([L + ln, Ct[:, 1]]), np.column_stack([L, D[:, 1]]), tint, CONCRETE)
        # the soffit: the outline cut to SEG, triangles of at most 60 m2
        R = rings(g)
        V = np.concatenate(R)
        S, o = [], 0
        for r in R:
            k = len(r)
            S.append(np.column_stack([np.arange(k) + o, (np.arange(k) + 1) % k + o]))
            o += k
        inp = dict(vertices=V, segments=np.concatenate(S))
        if g.interiors:
            inp["holes"] = np.array([Polygon(h).representative_point().coords[0] for h in g.interiors])
        try:
            T = trilib.triangulate(inp, "pq15a60")
        except Exception:
            continue
        v, t = T["vertices"], T["triangles"]
        c = v[t].mean(1)
        t = t[shapely.contains_xy(g.buffer(.01), c[:, 0], c[:, 1])]        # none outside the girder, should the outline cross itself
        y = d.top(v) - d.depth
        t = t[np.ptp(y[t], axis=1) < STEP * 1.25]
        P = np.column_stack([v[:, 0], y, v[:, 1]])[t]
        bag.add(P, [0, -1, 0], v[t], SOFFIT, CONCRETE)


def walls(bag, d, r, mask, rng):
    """retaining walls under the edge where the deck is low over the ground beside it"""
    a, b = r, np.roll(r, -1, axis=0)
    n, ln = normals(a, b)
    out = (a + b) / 2 + n * 1.0
    gr = d.ground(out)
    ta, tb = d.top(a), d.top(b)
    low = (np.minimum(ta, tb) - SLAB - gr < 3.2) & ~mask & (np.maximum(ta, tb) - gr > .4) & (np.abs(ta - tb) < STEP)
    if not low.any():
        return
    a, b, n, ln, gr, ta, tb = a[low], b[low], n[low], ln[low], gr[low], ta[low], tb[low]
    ga, gb = gr - .6, gr - .6
    L = np.cumsum(ln) - ln
    A = np.column_stack([a[:, 0], ga, a[:, 1]])
    B = np.column_stack([b[:, 0], gb, b[:, 1]])
    Ct = np.column_stack([b[:, 0], tb - SLAB + .01, b[:, 1]])
    D = np.column_stack([a[:, 0], ta - SLAB + .01, a[:, 1]])
    panel = 1 + rng.uniform(-.07, .07, len(a))
    bag.quads(A, B, Ct, D, np.column_stack([n[:, 0], np.zeros(len(a)), n[:, 1]]), np.column_stack([L, ga]), np.column_stack([L + ln, gb]), np.column_stack([L + ln, Ct[:, 1]]),
              np.column_stack([L, D[:, 1]]), GREY * panel[:, None] * .92, CONCRETE)


def column(bag, c, y0, y1, R, flare, tint, seg=16):
    """round column from y0 to y1 over c; flare: the head widens to R * flare over its last 1.4 m"""
    zs = [y0, y0 + 1.6, y1 - 1.4, y1] if flare > 1 else [y0, y0 + 1.6, y1]
    rs = [R, R, R, R * flare] if flare > 1 else [R, R, R]
    if zs[2] <= zs[1]:
        zs, rs = [y0, y1], [R, R * flare]
    ang = np.linspace(0, 2 * np.pi, seg + 1)
    for k in range(len(zs) - 1):
        ca, sa = np.cos(ang), np.sin(ang)
        p0 = np.column_stack([c[0] + ca * rs[k], np.full(seg + 1, zs[k]), c[1] + sa * rs[k]])
        p1 = np.column_stack([c[0] + ca * rs[k + 1], np.full(seg + 1, zs[k + 1]), c[1] + sa * rs[k + 1]])
        slope = (rs[k] - rs[k + 1]) / max(zs[k + 1] - zs[k], 1e-6)
        mid = (ang[:-1] + ang[1:]) / 2
        N = np.column_stack([np.cos(mid), np.full(seg, slope), np.sin(mid)])
        u = ang * R
        tk = tint * (.8 if k == 0 else 1.0)
        bag.quads(p0[:-1], p0[1:], p1[1:], p1[:-1], N, np.column_stack([u[:-1], p0[:-1, 1]]), np.column_stack([u[1:], p0[1:, 1]]), np.column_stack([u[1:], p1[1:, 1]]),
                  np.column_stack([u[:-1], p1[:-1, 1]]), tk, CONCRETE)


def columns(bag, d, rng):
    C = np.asarray(d.q["columns"], float).reshape(-1, 2)
    if not len(C):
        return 0
    axis = []
    for c in C:
        near = d.poly.intersection(Point(c).buffer(20))
        r = np.asarray(near.minimum_rotated_rectangle.exterior.coords) if not near.is_empty else np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
        e1, e2 = r[1] - r[0], r[2] - r[1]
        t = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        axis.append(t / max(np.linalg.norm(t), 1e-9))
    axis = np.array(axis)
    par = list(range(len(C)))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    inside = d.poly.buffer(1.0)
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            v = C[j] - C[i]
            if np.linalg.norm(v) < 40 and abs(v @ axis[i]) < 3.0 and inside.contains(LineString([C[i], C[j]])):
                par[root(i)] = root(j)
    groups = {}
    for i in range(len(C)):
        groups.setdefault(root(i), []).append(i)
    n = 0
    for g in groups.values():
        P = C[g]
        soff = d.top(P) - d.depth
        gr = d.ground(P)
        if (soff - gr < 1.2).any():
            continue
        tint = GREY * (1 + rng.uniform(-.04, .04))
        if len(g) == 1:
            R = .95 if d.kind == "freeway" else .5 if d.kind == "street" else .3
            column(bag, P[0], gr[0] - .5, soff[0] + .05, R, 1.35 if d.kind == "freeway" else 1.0, tint, 16 if d.kind != "foot" else 10)
        else:
            a = axis[g[0]]
            e = np.array([-a[1], a[0]])
            s = (P - P.mean(0)) @ e
            o = np.argsort(s)
            P, s, gr = P[o], s[o], gr[o]
            ends = [P.mean(0) + e * (s[0] - 1.3), P.mean(0) + e * (s[-1] + 1.3)]
            ytop = float(min(d.top(np.array(ends)).min(), soff.min() + d.depth)) - d.depth + .05
            cap = 1.7 if d.kind == "freeway" else 1.0
            box(bag, P.mean(0) + e * (s[0] + s[-1]) / 2, ytop - cap, ytop, s[-1] - s[0] + 2.6, 2.0, e, tint * .97, CONCRETE, "NSEWB")
            R = .75 if d.kind == "freeway" else .45
            for p, y in zip(P, gr):
                column(bag, p, y - .5, ytop - cap + .05, R, 1.0, tint, 16)
        n += len(g)
    return n


def lamp(bag, lights, p, nrm, y):
    """a post on the barrier, its arm over the lanes, the head with its lens"""
    inward = -nrm
    c = p + inward * .14
    top = y + .86 + 10.5
    seg = 8
    ang = np.linspace(0, 2 * np.pi, seg + 1)
    for z0, z1, r0, r1 in ((y + .86, top, .11, .07),):
        p0 = np.column_stack([c[0] + np.cos(ang) * r0, np.full(seg + 1, z0), c[1] + np.sin(ang) * r0])
        p1 = np.column_stack([c[0] + np.cos(ang) * r1, np.full(seg + 1, z1), c[1] + np.sin(ang) * r1])
        mid = (ang[:-1] + ang[1:]) / 2
        bag.quads(p0[:-1], p0[1:], p1[1:], p1[:-1], np.column_stack([np.cos(mid), np.zeros(seg), np.sin(mid)]), *[np.zeros((seg, 2))] * 4, STEEL, METAL)
    tip = c + inward * 2.4
    box(bag, (c + tip) / 2, top - .1, top, 2.4, .09, inward, STEEL, METAL, "NSEWTB")
    head = c + inward * 2.6
    box(bag, head, top - .22, top - .02, .8, .34, inward, STEEL, METAL, "NSEWT")
    t = inward / np.linalg.norm(inward)
    s = np.array([-t[1], t[0]])
    k = [head + t * .36 * i + s * .14 * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    P = lambda q: np.array([q[0], top - .23, q[1]])
    bag.quads(P(k[0]), P(k[1]), P(k[2]), P(k[3]), [0, -1, 0], *[[[0, 0]]] * 4, np.array([1.0, 1.0, 1.0]), LENS)
    dv = np.array([t[0] * .25, -1.0, t[1] * .25]) / np.sqrt(1 + .0625)
    lights.append(dict(kind="spot", pos=[float(head[0]), top - .35, float(head[1])], dir=[round(float(v), 5) for v in dv], radius=0.15, angle=[50, 72],
                       lumens=14000, color=[1.0, .82, .62], when="night", why="lamp post on a freeway", inside=False))


def main():
    plan = json.loads(PLAN.read_text())["decks_list"]
    tops = np.load(TOPS)
    G = np.load(WORK / "ground_h_deck.npy", mmap_mode="r")
    decks = [Deck(k, q, tops, G) for k, q in enumerate(plan)]
    tree = shapely.STRtree([d.poly for d in decks])
    bag, lights, ncol, posts = Bag(), [], 0, []
    for d in decks:
        rng = np.random.default_rng(d.k)
        girder(bag, d, rng)
        for r in rings(d.poly):
            mask = open_edges(d, decks, tree, r)
            walls(bag, d, r, mask, rng)
            lamps, rails = parapet(bag, d, r, mask, rng)
            railing(bag, rails)
            for p, nn, y in lamps:
                if all(np.hypot(*(p - q)) > 40 for q in posts):       # one post for both sides of a narrow deck, none too close to another's
                    lamp(bag, lights, p, nn, y)
                    posts.append(p)
        ncol += columns(bag, d, rng)
    P, N, U, C, M = bag.done()
    cen = P.mean(1)
    ti, tj = np.rint(cen[:, 0] / TILE).astype(int), np.rint(cen[:, 2] / TILE).astype(int)
    inmap = (ti >= I0) & (ti <= I1) & (tj >= J0) & (tj <= J1)
    lt = {}
    for L in lights:
        lt.setdefault((int(round(L["pos"][0] / TILE)), int(round(L["pos"][2] / TILE))), []).append(L)
    OUT.mkdir(parents=True, exist_ok=True)
    have = {f"decks_{a}_{b}" for a, b in zip(ti[inmap], tj[inmap])}
    for old in OUT.glob("decks_*_*.json"):
        if old.stem not in have:                     # a tile no deck reaches any more
            old.unlink()
            old.with_suffix(".bin").unlink(missing_ok=True)
    total = 0
    for i, j in sorted({(a, b) for a, b in zip(ti[inmap], tj[inmap])}):
        sel = inmap & (ti == i) & (tj == j)
        cx, cz = i * TILE, j * TILE
        Pm = np.stack([-(P[sel][..., 0] - cx), -(P[sel][..., 2] - cz), P[sel][..., 1]], -1)           # scene -> the model's frame of a site at the tile's middle
        Nm = np.column_stack([-N[sel][:, 0], -N[sel][:, 2], N[sel][:, 1]])
        g = np.cross(Pm[:, 1] - Pm[:, 0], Pm[:, 2] - Pm[:, 0])
        flip = (g * Nm).sum(1) < 0
        Uu, Cc = U[sel].copy(), C[sel].copy()
        for A in (Pm, Uu, Cc):
            A[flip, 1], A[flip, 2] = A[flip, 2].copy(), A[flip, 1].copy()
        ok = np.linalg.norm(g, axis=1) > 1e-10
        Pm, Uu, Cc, Mm = Pm[ok], Uu[ok], Cc[ok], M[sel][ok]
        name = f"decks_{i}_{j}"
        Ls = []
        for L in lt.get((i, j), []):
            q = dict(L)
            q["pos"] = [-(L["pos"][0] - cx), -(L["pos"][2] - cz), L["pos"][1]]
            q["dir"] = [-L["dir"][0], -L["dir"][2], L["dir"][1]]
            Ls.append(q)
        site = [cx + ORIGIN[0], cz + ORIGIN[2], 0.0, 0.0]
        parts = [Pm.astype(np.float32).ravel(), Uu.astype(np.float32).ravel(), np.clip(Cc, 0, 1).astype(np.float32).ravel(), Mm.astype(np.uint16)]
        with open(OUT / f"{name}.bin", "wb") as f:
            for a in parts:
                b = a.tobytes()
                f.write(b + b"\0" * ((16 - len(b) % 16) % 16))
        (OUT / f"{name}.json").write_text(json.dumps(dict(name=name, script="landmarks_decks", site=site, tris=int(len(Mm)), corners=int(len(Mm) * 3), mats=MATS, mid=False,
                                                          words=False, fixed=False, lights=Ls)))
        total += len(Mm)
        print(f"{name}: {len(Mm)} triangles, {len(Ls)} lights", flush=True)
    print(f"decks: {len(decks)} decks, {ncol} columns, {len(lights)} lamp posts, {total} triangles", flush=True)


if __name__ == "__main__":
    main()
