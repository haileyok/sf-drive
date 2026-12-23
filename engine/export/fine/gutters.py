"""Concrete gutters beside ring A's kerbs, where the city's road map has them (roadwear.py's roadmap.png: a street's gutter is concrete in six
of ten, by its name; in ring A a quarter of the kerbs' length).

A gutter is a pan of concrete 42 to 60 cm wide whose shape across is the road's beside the kerb (the tiles' road already falls into its
gutter), lower than the asphalt by the lip that overlays have left on it (7 to 18 mm, more or less along it) and dished a few mm across.
Its joints are the kerb's: grooves 6 mm wide and deep. The asphalt's edge on it is ragged, bitten out here and there, its rim crumbled into a
bevel. At its ends, and before any lid or box that lies in it, it rises over 35 cm to meet the asphalt flush.

The kerbs ask where their feet must stand lower (stations, depth). Then meshes() gives the gutters and the asphalt's edges over them, and
cut() the road's triangles without what the gutters took.

  g = Gutters(road, covers, box); kerbs.build(..., gut=g); M, chunks, stats = g.meshes(); road = cut(road, chunks)
"""
from __future__ import annotations

import os

import numpy as np
import shapely
from PIL import Image

from geo import polys, triangulate
from tiles import R7, Heights, Mesh

TAPER = 0.35            # how far an end rises to the asphalt
STEP = 0.05             # stations along a gutter (the ragged edge wants them this close; the inner columns keep fewer, see EDGE)
GROOVE = (0.006, 0.006)  # a joint's width and depth
U = np.array([0.0, 0.18, 0.4, 0.62, 0.82, 0.93, 1.0])     # columns across, as shares of the asphalt edge's distance from the kerb
UNDER = 0.004           # the gutter reaches this far under the kerb's foot
MAP_OUT = 1.0           # the road map is read this far out from the kerb (its 2 m cells belong to the street)
EDGE = 2                # the columns by the asphalt's edge keep every station (the ragged line); the inner ones only what their shape needs:
FLAT = 0.0005           # a station goes from them where the concrete and the kerb's line stay within this of the straight line past it,
REACH = 0.3             # and inner stations lie at most this far apart


class Noise:
    """Smooth value noise 0..1 along a line, knots `scale` apart, the same whatever stations ask for it."""

    def __init__(self, L, scale, rr):
        self.scale, self.v = scale, rr.random(int(L / scale) + 3)

    def __call__(self, s):
        q = np.clip(np.asarray(s, float), 0, None) / self.scale
        k = np.minimum(np.floor(q).astype(int), len(self.v) - 2)
        f = q - k
        f = f * f * (3 - 2 * f)
        return self.v[k] * (1 - f) + self.v[k + 1] * f


def jitter(s, seed):
    """-0.5..0.5 per station, from its place: the edge's crumbs."""
    k = np.round(np.asarray(s, float) / 0.01)
    return np.modf(np.abs(np.sin(k * 12.9898 + seed * 78.233) * 43758.5453))[0] - 0.5


def inner_rows(s, P, Y, ends):
    """Which stations of a smooth piece the inner columns keep: the first and last, all within `ends` (the rising ends), and else only
    where leaving one out would move the concrete's height (Y: stations x inner columns) or the kerb's line (P) by more than FLAT."""
    n = len(s)
    if n <= 2:
        return np.arange(n)
    keep, k, r = [0], 0, 2
    must = (s <= ends[0]) | (s >= ends[1])
    while r < n:
        ok = s[r] - s[k] <= REACH and not must[r - 1]
        if ok:
            m = np.arange(k + 1, r)
            w = ((s[m] - s[k]) / max(s[r] - s[k], 1e-9))[:, None]
            dy = np.abs(Y[m] - (Y[k] * (1 - w) + Y[r] * w)).max()
            d = P[r] - P[k]
            sag = np.abs((P[m, 0] - P[k, 0]) * d[1] - (P[m, 1] - P[k, 1]) * d[0]).max() / max(np.hypot(*d), 1e-9)
            ok = dy <= FLAT and sag <= FLAT
        if ok:
            r += 1
            continue
        k = r - 1
        keep.append(k)
        r = k + 2
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return np.array(keep)


def piece_faces(n, nC, K):
    """Triangles of a smooth piece (n stations x nC columns, vertex = row * nC + column): the inner columns on the stations K only, the last
    EDGE columns on all of them, and between the two a fan, so that no corner lies on another triangle's edge."""
    c0 = nC - EDGE                      # the first column that keeps every station
    F = []
    a, b = K[:-1], K[1:]
    for c in range(c0 - 1):             # inner quads
        F += [np.column_stack([a * nC + c, b * nC + c, b * nC + c + 1]), np.column_stack([a * nC + c, b * nC + c + 1, a * nC + c + 1])]
    r = np.arange(n - 1)                # the edge's quads
    for c in range(c0, nC - 1):
        F += [np.column_stack([r * nC + c, (r + 1) * nC + c, (r + 1) * nC + c + 1]), np.column_stack([r * nC + c, (r + 1) * nC + c + 1, r * nC + c + 1])]
    seg = np.searchsorted(K, r, side="right") - 1   # the fan: each fine step of column c0 to its coarse station on column c0 - 1
    F.append(np.column_stack([K[seg] * nC + c0 - 1, r * nC + c0, (r + 1) * nC + c0]))
    F.append(np.column_stack([a * nC + c0 - 1, b * nC + c0, b * nC + c0 - 1]))
    return np.concatenate(F)


class GLine:
    """The gutter runs of one kerb line and what is decided for them by the line's own random numbers."""

    def __init__(self, ln, runs, s_grid, omax, rr):
        self.ln, self.runs = ln, runs
        L = ln.L
        self.w0 = rr.uniform(0.42, 0.6)
        self.lip0 = rr.uniform(0.007, 0.018)
        self.dish = rr.uniform(0.004, 0.009)
        self.seed = int(rr.integers(1 << 20))
        self.n_lip, self.n_e1, self.n_e2, self.n_bv = Noise(L, 2.0, rr), Noise(L, 0.3, rr), Noise(L, 0.1, rr), Noise(L, 0.2, rr)
        self.bites = []
        s = rr.uniform(0.5, 4.0)
        while s < L - 0.5:
            n = rr.uniform(0.08, 0.35)
            self.bites.append((s, s + n, rr.uniform(0.015, 0.06)))
            s += n + rr.uniform(1.5, 6.0)
        self.s_grid, self.omax = s_grid, omax
        self.joints = [j for j in ln.joints if any(a + 0.15 < j < b - 0.15 for a, b in runs)]

    def taper(self, s):
        s = np.asarray(s, float)
        t = np.zeros(len(s))
        for a, b in self.runs:
            k = (s >= a) & (s <= b)
            u = np.clip(np.minimum(s[k] - a, b - s[k]) / TAPER, 0, 1)
            t[k] = u * u * (3 - 2 * u)
        return t

    def lip(self, s):
        return self.lip0 * (0.7 + 0.6 * self.n_lip(s))

    def bite(self, s):
        out = np.zeros(len(s))
        for a, b, d in self.bites:
            k = (s > a) & (s < b)
            if k.any():
                out[k] = np.maximum(out[k], d * np.sin(np.pi * (s[k] - a) / (b - a)) ** 0.6 * (0.75 + 0.5 * self.n_e2(s[k])))
        return out

    def edge(self, s):
        """Distance of the asphalt's ragged edge from the kerb's foot, and the width of its crumbled bevel."""
        bt = self.bite(s)
        inset = 0.003 + 0.014 * self.n_e1(s) + 0.007 * self.n_e2(s) + 0.004 * (jitter(s, self.seed) + 0.5) + bt
        oe = np.minimum(self.w0 - inset, np.interp(s, self.s_grid, self.omax))
        bv = 0.003 + 0.006 * self.n_bv(s) + 0.4 * bt + 0.002 * (jitter(s, self.seed + 1) + 0.5)
        return np.maximum(oe, 0.2), bv

    def depth(self, s, o):
        """How far the concrete lies below the road's own surface at (s, o): (len(s), o's columns)."""
        t = np.clip(np.asarray(o, float) / self.w0, 0, 1)
        return self.taper(s)[:, None] * (self.lip(s)[:, None] + self.dish * 4 * t * (1 - t))


class Gutters:
    def __init__(self, road, covers, box):
        """road: the tiles' asphalt meshes; covers: covers.rows() (a gutter ends before any of them); box: where the road is rebuilt."""
        self.rh = Heights(road)
        # the pipeline reads the round's own data (as kerbs.kerb_paint_fn has it): common must not be imported before that is said
        os.environ.setdefault("SF_OUT", str(R7 / "data"))
        os.environ.setdefault("SF_WORK", str(R7 / "work"))
        from common import CORE
        img = np.asarray(Image.open(R7 / "data/roadmap.png"))
        self.x0, self.z0 = CORE[0], CORE[1]
        if img.shape[:2] != ((CORE[3] - CORE[1]) // 2, (CORE[2] - CORE[0]) // 2):
            print(f"gutters: roadmap.png {img.shape} is not of the core {CORE}: no gutters", flush=True)
            img = None
        self.code = None if img is None else (255 - img[..., 3].astype(int)) // 8
        self.covers = [c.plan for c in covers if c.kind != "steel_plate"]
        self.ctree = shapely.STRtree(self.covers) if self.covers else None
        self.box = shapely.box(*box).buffer(-1.0)
        self.lines = {}

    def concrete(self, P):
        """Whether the road map has the gutter concrete at points P (on the road, a metre out from the kerb)."""
        if self.code is None:
            return np.zeros(len(P), bool)
        c = np.clip(((P[:, 0] - self.x0) / 2).astype(int), 0, self.code.shape[1] - 1)
        r = np.clip(((P[:, 1] - self.z0) / 2).astype(int), 0, self.code.shape[0] - 1)
        return self.code[r, c] >= 8

    def plan(self, ln):
        key = id(ln)
        if key in self.lines:
            return self.lines[key]
        s = np.unique(np.r_[np.arange(0, ln.L, STEP), ln.L])
        P, T, N = ln.frame(s)
        ok = self.concrete(P - N * MAP_OUT) & shapely.contains_xy(self.box, *P.T)
        ok &= np.isfinite(self.rh(*(P - N * 0.004).T)[0]) & np.isfinite(self.rh(*(P - N * 0.65).T)[0])
        # where the road side lies inside a bend, the gutter may reach no further than keeps its sections from crossing
        dT = np.gradient(T, s, axis=0) if len(s) > 2 else np.zeros_like(T)
        kap = (T[:, 0] * dT[:, 1] - T[:, 1] * dT[:, 0]) * ln.side
        omax = np.where(kap < -1e-6, 0.7 / np.maximum(-kap, 1e-6), 9.0)
        from scipy import ndimage
        omax = ndimage.minimum_filter1d(omax, 13, mode="nearest")
        ok &= omax > 0.3
        # lids and boxes in the road near the kerb: the gutter ends 10 cm before them
        if self.ctree is not None and ok.any():
            line = shapely.LineString(ln.c)
            for k in self.ctree.query(line, predicate="dwithin", distance=0.8):
                c = np.asarray(self.covers[k].exterior.coords)
                sp = shapely.line_locate_point(line, shapely.points(c))
                ok &= ~((s > sp.min() - 0.1) & (s < sp.max() + 0.1))
        runs = []
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for a, b in zip(edges[0::2], edges[1::2]):
            sa, sb = s[a], s[min(b - 1, len(s) - 1)]
            if sb - sa >= 1.5:
                runs.append((float(sa), float(sb)))
        rr = np.random.default_rng(int(abs(ln.anchor[0] * 7919 + ln.anchor[1] * 104729)) % 2 ** 31)     # (kerbs.Line: from its corner)
        g = GLine(ln, runs, s, omax, rr) if runs else None
        self.lines[key] = g
        return g

    def stations(self, ln, y0):
        """Extra stations the kerb wants to follow its gutters' ends and lip."""
        g = self.plan(ln)
        if g is None:
            return np.zeros(0)
        S = []
        for a, b in g.runs:
            S += [np.arange(a, a + TAPER, 0.05), np.arange(b - TAPER, b, 0.05), np.arange(a, b, 0.5), [a, b]]     # the lip changes over metres
        return np.concatenate(S)

    def depth(self, ln, S):
        """How much lower the kerb's foot stands at its stations S."""
        g = self.plan(ln)
        if g is None:
            return np.zeros(len(S))
        return g.depth(np.asarray(S, float), [0.0])[:, 0]

    def meshes(self):
        """-> ({'gutter': {position, normal, index, color, uv}, 'gutter lip': {position, normal, index}}, plan chunks the road must lose,
        stats)"""
        top, lip, chunks = [], [], []
        st = dict(runs=0, metres=0.0, joints=0)
        for g in (g for g in self.lines.values() if g is not None):
            ln = g.ln
            for a, b in g.runs:
                S = list(np.linspace(a, b, int(np.ceil((b - a) / STEP)) + 1))
                inset = []
                for j in g.joints:
                    if a + 0.15 < j < b - 0.15:
                        h = GROOVE[0] / 2
                        S += [j - h - 0.0006, j - h, j + h, j + h + 0.0006]
                        inset += [j - h, j + h]
                        st["joints"] += 1
                S = np.unique(np.round(S, 5))
                S = S[np.r_[True, np.diff(S) > 3e-4]]
                gi = np.isin(np.round(S, 5), np.round(inset, 5))
                r = self.run(g, S, gi)
                if r is None:
                    continue
                t, l, c = r
                top.append(t); lip.append(l); chunks += c
                st["runs"] += 1; st["metres"] += b - a
        out = {}
        for nm, items in (("gutter", top), ("gutter lip", lip)):
            if not items:
                continue
            base, Fs = 0, []
            for it in items:
                Fs.append(it["index"] + base)
                base += len(it["position"])
            out[nm] = {k: np.concatenate([it[k] for it in items]) for k in items[0] if k != "index"}
            out[nm]["index"] = np.concatenate(Fs)
            out[nm]["normal"] = out[nm]["normal"].astype(np.float32)
        st["metres"] = round(st["metres"], 1)
        return out, chunks, st

    def run(self, g, S, gi):
        """One run's concrete (top, groove walls, end skirts), its asphalt edge, and the plan it takes from the road in chunks of 2 m."""
        ln = g.ln
        P, T, N = ln.frame(S)
        nS, nC = len(S), len(U) + 1
        oe, bv = g.edge(S)
        O = np.column_stack([np.full(nS, -UNDER), U[None, :] * oe[:, None]])
        XZ = P[:, None, :] - N[:, None, :] * np.maximum(O, 0.004)[..., None]
        yr = self.rh(XZ[..., 0].ravel(), XZ[..., 1].ravel())[0].reshape(nS, nC)
        for c in range(nC):
            ok = np.isfinite(yr[:, c])
            if ok.sum() < 2:
                return None
            yr[~ok, c] = np.interp(S[~ok], S[ok], yr[ok, c])
        Y = yr - g.depth(S, O) - np.where(gi, GROOVE[1], 0.0)[:, None]
        V = np.stack([P[:, None, 0] - N[:, None, 0] * O, Y, P[:, None, 1] - N[:, None, 1] * O], -1)        # (nS, nC, 3)
        UV = np.stack([np.broadcast_to(S[:, None], O.shape), O], -1)
        # panels between joints: each its own tone (some newer, lighter); the grooves darker; col.a says how near the asphalt's edge
        rr = np.random.default_rng(g.seed + int(S[0] * 100))
        cut = np.r_[S[0] - 1, sorted(g.joints), S[-1] + 1]
        panel = np.searchsorted(cut, S) - 1
        tone = rr.uniform(0.74, 0.96, len(cut))
        tone[rr.random(len(cut)) < 0.1] = 1.0
        warm = rr.uniform(-0.025, 0.025, len(cut))
        g3 = tone[panel][:, None] * np.column_stack([1 + warm[panel], np.ones(nS), 1 - warm[panel]])
        g3 = np.where(gi[:, None], g3 * 0.55, g3)
        A = np.zeros(nC)
        A[-1], A[-2] = 255, 90
        Cs = np.concatenate([np.repeat(np.clip(g3 * 255, 0, 255)[:, None, :], nC, 1), np.broadcast_to(A[None, :, None], (nS, nC, 1))], -1)
        Vs, Ns, Fs, CC, UU, base = [], [], [], [], [], 0

        def add(v, n, f, col, uv):
            nonlocal base
            Vs.append(v); Ns.append(n); Fs.append(f + base); CC.append(col); UU.append(uv); base += len(v)

        # smooth pieces between the grooves' walls, normals from the grid
        i = 0
        while i < nS - 1:
            if gi[i] != gi[i + 1]:
                # a groove's wall: flat, facing into the groove
                q = np.stack([V[i, :-1], V[i + 1, :-1], V[i + 1, 1:], V[i, 1:]], 1).reshape(-1, 3)
                th = np.array([T[i, 0], 0.0, T[i, 1]]) * (1.0 if gi[i + 1] else -1.0)
                m = nC - 1
                k = np.arange(m) * 4
                F = np.concatenate([np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 3])])
                col = np.stack([Cs[i, :-1], Cs[i + 1, :-1], Cs[i + 1, 1:], Cs[i, 1:]], 1).reshape(-1, 4) * [0.55, 0.55, 0.55, 1]
                uv = np.stack([UV[i, :-1], UV[i + 1, :-1], UV[i + 1, 1:], UV[i, 1:]], 1).reshape(-1, 2)
                add(q, np.tile(th, (len(q), 1)), F, col, uv)
                i += 1
                continue
            j = i
            while j < nS - 1 and gi[j] == gi[j + 1]:
                j += 1
            G = V[i:j + 1]
            n = len(G)
            dS = np.gradient(G, axis=0) if n > 1 else np.zeros_like(G)
            dO = np.gradient(G, axis=1)
            nr = np.cross(dO, dS)
            nr *= np.sign(nr[..., 1:2] + 1e-12)
            nr /= np.maximum(np.linalg.norm(nr, axis=-1, keepdims=True), 1e-12)
            K = inner_rows(S[i:j + 1], P[i:j + 1], G[:, :nC - EDGE, 1], (S[0] + TAPER + 0.01, S[-1] - TAPER - 0.01))
            F = piece_faces(n, nC, K)
            # the grid's order (along, then across) faces up; keep each triangle so
            gn = np.cross(G.reshape(-1, 3)[F[:, 1]] - G.reshape(-1, 3)[F[:, 0]], G.reshape(-1, 3)[F[:, 2]] - G.reshape(-1, 3)[F[:, 0]])
            flip = (gn * nr.reshape(-1, 3)[F].sum(1)).sum(1) < 0
            F[flip] = F[flip][:, ::-1]
            used = np.unique(F)
            back = np.full(n * nC, -1)
            back[used] = np.arange(len(used))
            add(G.reshape(-1, 3)[used], nr.reshape(-1, 3)[used], back[F], Cs[i:j + 1].reshape(-1, 4)[used], UV[i:j + 1].reshape(-1, 2)[used])
            i = j
        # the ends: a skirt 6 mm down under the edge where the concrete meets the asphalt flush
        for i, sg in ((0, -1.0), (nS - 1, 1.0)):
            e = V[i]
            q = np.concatenate([e, e - [0, 0.006, 0]])
            k = np.arange(nC - 1)
            F = np.concatenate([np.column_stack([k, k + nC, k + nC + 1]), np.column_stack([k, k + nC + 1, k + 1])])
            th = np.array([T[i, 0], 0.0, T[i, 1]]) * sg
            add(q, np.tile(th, (len(q), 1)), F, np.concatenate([Cs[i], Cs[i]]) * [0.8, 0.8, 0.8, 1], np.concatenate([UV[i], UV[i]]))
        top = dict(position=np.concatenate(Vs), normal=np.concatenate(Ns), index=np.concatenate(Fs),
                   color=np.rint(np.concatenate(CC)).astype(np.uint8), uv=np.concatenate(UU).astype(np.float32))
        # the asphalt's edge: from just under the concrete at the edge up its crumbled bevel to the road (half a millimetre over it, so
        # that no crack shows between)
        ot = oe + bv
        yt = self.rh(*(P - N * ot[:, None]).T)[0]
        ok = np.isfinite(yt)
        yt[~ok] = np.interp(S[~ok], S[ok], yt[ok]) if ok.sum() >= 2 else Y[~ok, -1] + g.lip0
        bot = np.column_stack([P[:, 0] - N[:, 0] * (oe - 0.002), Y[:, -1] - 0.003, P[:, 1] - N[:, 1] * (oe - 0.002)])
        tp = np.column_stack([P[:, 0] - N[:, 0] * ot, yt + 0.0005, P[:, 1] - N[:, 1] * ot])
        Q = np.concatenate([bot, tp])
        k = np.arange(nS - 1)
        F = np.concatenate([np.column_stack([k, k + 1, k + nS + 1]), np.column_stack([k, k + nS + 1, k + nS])])
        fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])
        toward = np.column_stack([N[:, 0], np.zeros(nS), N[:, 1]])
        fn *= np.sign((fn * np.concatenate([toward[k], toward[k]])).sum(1) + 1e-12)[:, None]
        vn = np.zeros_like(Q)
        for c in range(3):
            np.add.at(vn, F[:, c], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        lipm = dict(position=Q, normal=vn, index=F)
        # the plan the road loses: from just inside the kerb's foot out to the bevel's top, in chunks of about 2 m
        inner = P + N * 0.002
        outer = P - N * ot[:, None]
        chunks, i = [], 0
        while i < nS - 1:
            j = min(i + 40, nS - 1)
            ring = np.concatenate([inner[i:j + 1], outer[i:j + 1][::-1]])
            p = shapely.make_valid(shapely.Polygon(ring))
            chunks += polys(p, 1e-6)
            i = j
        return top, lipm, chunks


def cut(road, chunks):
    """The road's meshes without what the gutters took: {id(mesh): Mesh} for those that changed. Each triangle that the chunks touch is cut
    exactly; what is left keeps the triangle's own plane and its normals, carried over by where each new corner lies."""
    if not chunks:
        return {}
    tree = shapely.STRtree(chunks)
    out = {}
    for m in road:
        T = m.V[m.F]
        pl = shapely.polygons(T[:, :, [0, 2]])
        ti, ci = tree.query(pl, predicate="intersects")
        if not len(ti):
            continue
        order = np.argsort(ti, kind="stable")
        ti, ci = ti[order], ci[order]
        starts = np.flatnonzero(np.r_[True, np.diff(ti) != 0])
        gone = np.zeros(len(m.F), bool)
        Vn, Nn, Fn, n0 = [], [], [], len(m.V)
        for a, b in zip(starts, np.r_[starts[1:], len(ti)]):
            t = ti[a]
            tri = T[t]
            nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if abs(nrm[1]) < 0.3 * np.linalg.norm(nrm):
                continue
            G = shapely.union_all([chunks[c] for c in ci[a:b]])
            left = shapely.difference(pl[t], G)
            if abs(left.area - pl[t].area) < 1e-9:
                continue
            gone[t] = True
            M2 = np.array([[tri[1, 0] - tri[0, 0], tri[2, 0] - tri[0, 0]], [tri[1, 2] - tri[0, 2], tri[2, 2] - tri[0, 2]]])
            for q in polys(left, 1e-7):
                V2, F = triangulate(shapely.orient_polygons(q, exterior_cw=False))
                if not len(F):
                    continue
                w = np.linalg.solve(M2, (V2 - tri[0, [0, 2]]).T).T
                bary = np.column_stack([1 - w.sum(1), w])
                y = bary @ tri[:, 1]
                nn = bary @ m.N[m.F[t]]
                nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
                # keep the triangle's winding
                P3 = np.column_stack([V2[:, 0], y, V2[:, 1]])
                fn = np.cross(P3[F[:, 1]] - P3[F[:, 0]], P3[F[:, 2]] - P3[F[:, 0]])
                flip = (fn @ nrm) < 0
                F[flip] = F[flip][:, ::-1]
                Vn.append(P3); Nn.append(nn); Fn.append(F + n0); n0 += len(P3)
        if not gone.any():
            continue
        V = np.concatenate([m.V] + Vn) if Vn else m.V
        Nm = np.concatenate([m.N] + Nn) if Nn else m.N
        F = np.concatenate([m.F[~gone]] + Fn) if Fn else m.F[~gone]
        used = np.unique(F)
        remap = np.full(len(V), -1)
        remap[used] = np.arange(len(used))
        out[id(m)] = Mesh(m.name, m.material, V[used], Nm[used], remap[F], None)
    return out
