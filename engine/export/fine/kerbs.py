"""The kerbs of ring A as geometry, swept along every kerb line: from under the gutter's edge up the face, over the rounded arris and the top to
under the walk's first joint.

Concrete kerbs lean back 1 : 6 (as the plan's profile), have a rounded arris of 1.5 to 4 cm, a top that falls to the road, sawn joints every
2.4 to 3.6 m, and chips knocked out of the arris every few metres. About a third carry the steel angle that old San Francisco kerbs have on
their arris (7.6 cm down the face and over the top, a sharp corner). Their paint (red, yellow, white, green, blue) is roadwear.kerb_paint's,
in the vertex colour: rgb the paint, a 255 painted, 0 bare. Heights come from the tiles' own road and kerb, so ramps and drives keep the low
kerb the plan gave them. uv is the kerb's own: metres along the line and up the profile from the foot; `word` what is stencilled on the
face there (stencils.py).

  build(curb, road, walk_h, near, letters) -> ({'kerb': {position, normal, index, color, uv, word}, 'kerb steel': {...}}, plan covered, stats,
                                              [{foot, y_foot, y_top, paint}] every line's foot (x, z) with its heights, for the others)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage

import geo
import stencils
from geo import footprint
from tiles import Heights

PAINT = {1: (178, 64, 54), 2: (214, 178, 62), 3: (214, 214, 208), 4: (66, 138, 80), 5: (56, 96, 156)}
BATTER = 6.0
W = 0.17            # foot to the joint with the walk
UNDER = 0.012       # how far the kerb reaches under the road and under the walk
STEP = 0.5
STEEL = 0.076
GROOVE = (0.006, 0.008)     # a joint's width and depth
NP = 11                     # points of a profile: skirt, foot, face, arc (5), top, back, skirt


def profile(h, hb, r, steel):
    """(NP, 2) points (o behind the foot, y above it) and the material of each of the NP - 1 segments (0 concrete, 1 steel).
    h: height of the arris above the foot, hb: of the back of the top."""
    h = max(h, 0.002)
    r = float(np.clip(0.004 if steel else r, 0.0008, 0.6 * h))
    ph = np.arctan(1 / BATTER)
    cy = h - r
    cx = cy / BATTER + r / np.cos(ph)
    a = np.linspace(np.pi - ph, np.pi / 2, 5)
    arc = np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])
    lo = max(min(h - STEEL, arc[0, 1] - 0.002), 0.3 * arc[0, 1])
    top = min(cx + STEEL, 0.5 * (cx + W))
    P = np.array([(-UNDER, -0.008), (0.0, 0.0), (lo / BATTER, lo), *arc, (top, h + (hb - h) * (top - cx) / max(W - cx, 1e-3)), (W, hb),
                  (W + UNDER, hb - 0.008)])
    mats = np.zeros(NP - 1, int)
    if steel:
        mats[2:8] = 1
    return P, mats


class Line:
    """One kerb line and everything that is decided for it by its own random numbers."""

    def __init__(self, coords, K, heights):
        c = np.asarray(coords, float)
        c = c[np.r_[True, np.hypot(*np.diff(c, axis=0).T) > 1e-4]]
        self.c = c
        self.s0 = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        self.L = self.s0[-1]
        self.K = K
        # directions: the line's own, smoothed over some 20 cm, so that at a sharp corner the sections fan out and never cross (the back of
        # the top lies 17 cm in: a turn tighter than that would fold it)
        q = np.arange(0, self.L + 0.005, 0.01)
        d = np.gradient(self.at(q), axis=0)
        d = ndimage.gaussian_filter1d(d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12), 20, axis=0, mode="nearest")
        self.dq, self.dd = q, d
        # what is drawn hangs on the line's corners, not on where it begins (a line the build cut short begins elsewhere): the steel and the
        # arris from its corner furthest south-west (self.anchor, also the gutters' and the words'), the joints and chips afresh from each corner
        closed = len(c) > 3 and np.array_equal(c[0], c[-1])
        ck = geo.corners(c, closed)
        self.anchor = c[ck[np.lexsort((c[ck, 1], c[ck, 0]))[0]]] if len(ck) else c[0]
        rr = geo.rng_at(61, self.anchor)
        self.steel = rr.random() < 0.33
        self.r = rr.uniform(0.015, 0.04)
        self.joints, self.chips = [], []
        marks = np.unique(np.r_[0.0, self.s0[ck], self.L])
        for sa, sb in zip(marks[:-1], marks[1:]):
            rr = geo.rng_at(62, self.at(np.array([sa]))[0])
            s = sa + rr.uniform(0.4, 3.0)
            while s < sb - 0.3:
                self.joints.append(s)
                s += rr.uniform(2.4, 3.6)
            if not self.steel:
                s = sa + rr.uniform(0.2, 4.0)
                while s < sb - 0.1:
                    n = rr.uniform(0.04, 0.25)
                    self.chips.append((s, min(s + n, sb), rr.uniform(0.006, 0.025), int(rr.integers(1 << 30))))
                    s += n + rr.uniform(2.5, 9.0)
        # stations: as few as keep the line within 2 mm of its plan, its turn under 3 degrees and the heights of the road and of the kerb
        # within 2 mm of what they are, at most STEP apart; then every 2 cm over a chip and four at every joint
        cand = np.unique(np.r_[np.arange(0, self.L, 0.0625), self.s0, self.L])
        self.set(cand)
        hy = heights(self)
        y0, yt = hy if hy is not None else (np.zeros(len(cand)), np.zeros(len(cand)))
        P, ang = self.P, np.unwrap(np.arctan2(self.T[:, 1], self.T[:, 0]))
        keep, last = [0], 0
        for i in range(1, len(cand) - 1):
            j = i + 1
            m = slice(last + 1, j)
            t = (cand[m] - cand[last]) / (cand[j] - cand[last])
            chord = P[last] + t[:, None] * (P[j] - P[last])
            dev = max(np.abs(y0[m] - (y0[last] + t * (y0[j] - y0[last]))).max(), np.abs(yt[m] - (yt[last] + t * (yt[j] - yt[last]))).max(),
                      np.hypot(*(P[m] - chord).T).max())
            if cand[j] - cand[last] > STEP or abs(ang[j] - ang[last]) > np.radians(3) or dev > 0.002:
                keep.append(i)
                last = i
        keep.append(len(cand) - 1)
        S = list(cand[keep])
        for a, b, _, _ in self.chips:
            S += list(np.arange(max(a - 0.02, 0), min(b + 0.02, self.L), 0.02))
        for j in self.joints:
            g = GROOVE[0] / 2
            S += [j - g - 0.0006, j - g, j + g, j + g + 0.0006]
        S = np.unique(np.round(np.clip(S, 0, self.L), 5))
        self.set(S[np.r_[True, np.diff(S) > 3e-4]])

    def at(self, s):
        return np.column_stack([np.interp(s, self.s0, self.c[:, 0]), np.interp(s, self.s0, self.c[:, 1])])

    def set(self, S):
        """Stations S: their points, tangents and normals into the kerb."""
        self.S = S
        self.P = self.at(S)
        T = np.column_stack([np.interp(S, self.dq, self.dd[:, 0]), np.interp(S, self.dq, self.dd[:, 1])])
        self.T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        N = np.column_stack([-self.T[:, 1], self.T[:, 0]])
        if not hasattr(self, "side"):
            self.side = 1.0 if shapely.contains_xy(self.K, *(self.P + N * 0.08).T).mean() >= 0.5 else -1.0
        self.N = N * self.side

    def frame(self, s):
        """Points, tangents and normals into the kerb at any s, as set() makes them."""
        P = self.at(s)
        T = np.column_stack([np.interp(s, self.dq, self.dd[:, 0]), np.interp(s, self.dq, self.dd[:, 1])])
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        return P, T, np.column_stack([-T[:, 1], T[:, 0]]) * self.side


def sweep(ln, y0, yt, yb, paint):
    """Rings (nS, NP, 3), materials (nS - 1, NP - 1), colours (nS, 4), where the smooth runs break (sections that are grooves' walls,
    shaded flat), and each ring point's distance up the profile from the foot (nS, NP)."""
    nS = len(ln.S)
    rings = np.zeros((nS, NP, 3))
    up = np.zeros((nS, NP))
    mats = np.zeros((nS, NP - 1), int)
    groove = np.zeros(nS, bool)
    for i, s in enumerate(ln.S):
        h, hb = yt[i] - y0[i], yb[i] - y0[i]
        P, mats[i] = profile(h, hb, ln.r, ln.steel and h > 0.06)
        if h > 0.03:
            for j in ln.joints:
                if abs(s - j) <= GROOVE[0] / 2 + 1e-5:                # inside the groove: the face and the top 8 mm in, the arris round it
                    d = GROOVE[1]
                    Q, _ = profile(h - d, hb - d, max(ln.r - d, 0.001) if not ln.steel else 0.001, ln.steel and h > 0.06)
                    Q[1:-2, 0] += d * np.hypot(1, 1 / BATTER)
                    Q[-2, 0] = W
                    P = Q
                    groove[i] = True
            for a, b, d, sd in ln.chips:
                if a <= s <= b:
                    t = (s - a) / max(b - a, 1e-6)
                    f = np.sin(np.pi * t) ** 0.8 * (0.45 + 0.9 * ((sd * 2654435761 ^ int(round(s / 0.02)) * 40503) & 0xffff) / 65535.0)
                    corner = P[5]
                    dist = np.hypot(*(P - corner).T)
                    w = np.clip(1 - dist / (2.2 * d + 1e-9), 0, 1) ** 1.3
                    w[[0, 1, -2, -1]] = 0
                    P += np.outer(w * min(d * f, 0.5 * h), [0.7071, -0.7071])
        rings[i] = np.column_stack([ln.P[i, 0] + ln.N[i, 0] * P[:, 0], y0[i] + P[:, 1], ln.P[i, 1] + ln.N[i, 1] * P[:, 0]])
        seg = np.hypot(*np.diff(P, axis=0).T)
        up[i] = np.r_[-seg[0], 0.0, np.cumsum(seg[1:])]
    C = np.array([[*PAINT[p], 255] if p in PAINT else [255, 255, 255, 0] for p in paint], np.uint8)
    return rings, np.minimum(mats[:-1], mats[1:]), C, groove, up


def grid_mesh(rings, C, Nh, Th, groove, i0, i1, smooth, UV, Wd):
    """Quads between sections i0..i1 as (V, N, F, C, segment of each triangle, section of each triangle, uv, word); vertex normals averaged
    over the run's quads within each smooth group of profile segments (skirt, the face round to the top, skirt), flat if not smooth (a groove's
    wall). Normals point out of the kerb: towards the road and up, or along the line into a groove. Nh, Th: into the kerb, along the line
    (nS, 3); UV (nS, NP, 2) and Wd (nS,): each ring point's uv and each section's word (a triangle takes its first corner's: the section where
    its quad begins)."""
    R = rings[i0:i1 + 1]
    Q = UV[i0:i1 + 1]
    n, m = R.shape[0], R.shape[1]
    groups = [(0, 1), (1, m - 2), (m - 2, m - 1)]           # segment ranges [a, b): points a..b
    Vs, Ns, Fs, Cs, Ss, Rs, Us, Ws, base = [], [], [], [], [], [], [], [], 0
    up = np.array([0.0, 1.0, 0.0])
    for a, b in groups:
        G = R[:, a:b + 1]                                    # (n, k, 3)
        GU = Q[:, a:b + 1]
        k = G.shape[1]
        A, B_, Cc, D = G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]
        qn = np.cross(Cc - A, B_ - D)
        qn /= np.maximum(np.linalg.norm(qn, axis=-1, keepdims=True), 1e-12)
        if smooth:
            dp = (D - A + Cc - B_) / 2
            nh = Nh[i0:i1][:, None, :]
            want = -dp[..., 1:2] * nh + (dp * nh).sum(-1, keepdims=True) * up
        else:
            want = np.broadcast_to((Th[i0:i1] * np.where(groove[i0 + 1:i1 + 1], 1.0, -1.0)[:, None])[:, None, :], qn.shape)
        qn = np.where((qn * want).sum(-1, keepdims=True) < 0, -qn, qn)
        if smooth:
            vn = np.zeros_like(G)
            vn[:-1, :-1] += qn; vn[1:, :-1] += qn; vn[1:, 1:] += qn; vn[:-1, 1:] += qn
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-12)
            V = G.reshape(-1, 3); N = vn.reshape(-1, 3)
            uv = GU.reshape(-1, 2); wd = np.repeat(Wd[i0:i1 + 1], k)
            col = np.repeat(C[i0:i1 + 1], k, axis=0)
            ii, jj = np.meshgrid(np.arange(n - 1), np.arange(k - 1), indexing="ij")
            v00 = ii * k + jj; v10 = v00 + k; v11 = v10 + 1; v01 = v00 + 1
            F = np.concatenate([np.column_stack([v00.ravel(), v10.ravel(), v11.ravel()]), np.column_stack([v00.ravel(), v11.ravel(), v01.ravel()])])
            seg = np.concatenate([jj.ravel(), jj.ravel()]) + a
            row = np.concatenate([ii.ravel(), ii.ravel()]) + i0
        else:
            q = np.stack([A, B_, Cc, D], 2).reshape(-1, 4, 3)
            V = q.reshape(-1, 3); N = np.repeat(qn.reshape(-1, 3), 4, axis=0)
            uv = np.stack([GU[:-1, :-1], GU[1:, :-1], GU[1:, 1:], GU[:-1, 1:]], 2).reshape(-1, 2)
            wd = np.repeat(np.repeat(Wd[i0:i1], k - 1), 4)
            ci = np.stack([np.arange(n - 1), np.arange(1, n), np.arange(1, n), np.arange(n - 1)], 1) + i0
            col = C[np.repeat(ci[:, None, :], k - 1, axis=1)].reshape(-1, 4)
            t = np.arange(len(q)) * 4
            F = np.concatenate([np.column_stack([t, t + 1, t + 2]), np.column_stack([t, t + 2, t + 3])])
            jj = np.tile(np.arange(k - 1), n - 1)
            ii = np.repeat(np.arange(n - 1), k - 1)
            seg = np.concatenate([jj, jj]) + a
            row = np.concatenate([ii, ii]) + i0
        Vs.append(V); Ns.append(N); Fs.append(F + base); Cs.append(col); Ss.append(seg); Rs.append(row); Us.append(uv); Ws.append(wd); base += len(V)
    return tuple(np.concatenate(a) for a in (Vs, Ns, Fs, Cs, Ss, Rs, Us, Ws))


def cap(ring, normal):
    """The profile closed down to the foot's level, as a flat polygon facing `normal`: (V, N, F)."""
    import mapbox_earcut as earcut
    P = ring[1:-1]                                           # foot .. back of the top
    base = P[0] + (P[-1] - P[0]) * np.array([1, 0, 1])       # under the back, at the foot's height
    base[1] = P[0, 1]
    Q = np.vstack([P, base])
    ax = Q[-1] - Q[0]; ax[1] = 0
    ax /= max(np.linalg.norm(ax), 1e-9)
    q2 = np.column_stack([(Q - Q[0]) @ ax, Q[:, 1] - Q[0, 1]])
    F = earcut.triangulate_float64(q2, np.array([len(q2)], np.uint32)).reshape(-1, 3).astype(np.int64)
    if not len(F):
        return None
    T = Q[F]
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    F[(fn @ normal) < 0] = F[(fn @ normal) < 0][:, ::-1]
    return Q, np.tile(normal, (len(Q), 1)), F


def kerb_paint_fn():
    """roadwear.kerb_paint on the round's own data: numbers of KERB for points along the kerbs; bare if it can't be had."""
    from tiles import R7
    os.environ.setdefault("SF_OUT", str(R7 / "data"))
    os.environ.setdefault("SF_WORK", str(R7 / "work"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
    try:
        import roadwear
        return lambda p: np.asarray(roadwear.kerb_paint(np.asarray(p, float)), int)
    except Exception as e:
        print("kerb paint not available:", repr(e), flush=True)
        return lambda p: np.zeros(len(p), int)


def canon(g):
    """A kerb line as every build gives it, wherever GEOS began it: a closed one anticlockwise from its corner furthest south-west, an open
    one from its end furthest south-west. Its joints, chips, steel and words are drawn from its start."""
    c = np.asarray(g.coords, float)
    if len(c) > 3 and np.array_equal(c[0], c[-1]):
        r = c[:-1]
        if (r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]).sum() < 0:
            r = r[::-1]
        k = np.lexsort((r[:, 1], r[:, 0]))[0]
        c = np.concatenate([r[k:], r[:k], r[k:k + 1]])
    elif (c[-1, 0], c[-1, 1]) < (c[0, 0], c[0, 1]):
        c = c[::-1]
    return shapely.LineString(c)


def build(curb, road, walk_h, near, letters, least=0.3, gut=None):
    """curb, road: the tiles' meshes; walk_h(points) -> heights of the walk; near: where kerbs are rebuilt; letters: where the picture of the
    stencils' letters goes; gut: the gutters (gutters.py), which are told each line and say where its foot must stand lower and where it
    needs more sections for that.
    -> ({name: {position, normal, index, color, uv, word}}, plan the new kerbs cover, stats)"""
    width = stencils.atlas(letters)
    K, R = footprint(curb, up=0.0), footprint(road)
    lines = shapely.line_merge(shapely.intersection(K.boundary, R.buffer(0.01)))
    lines = [canon(g) for g in shapely.get_parts(lines) if g.length > least and g.intersects(near)]
    road_h, curb_h = Heights(road), Heights(curb)

    def heights(ln):
        """The road's height just before the foot and the old kerb's top behind it, at the line's stations; gaps filled along the line.
        None where either is known at fewer than two stations."""
        y0 = road_h(*(ln.P - ln.N * 0.004).T, eps=1e-6)[0]
        yt = curb_h(*(ln.P + ln.N * 0.09).T, eps=1e-6)[0]
        for v in (y0, yt):
            ok = np.isfinite(v)
            if ok.sum() < 2:
                return None
            v[~ok] = np.interp(ln.S[~ok], ln.S[ok], v[ok])
        return y0, yt

    L = [Line(shapely.simplify(g, 0.003).coords, K, heights) for g in lines]
    L = [ln for ln in L if len(ln.S) > 1]
    allP = np.concatenate([ln.P for ln in L]) if L else np.zeros((0, 2))       # (a tile with roads and no walk beside them has none)
    paint = kerb_paint_fn()(allP) if L else np.zeros(0, int)
    out = {0: [], 1: []}
    caps, plan, stat, told = [], [], dict(lines=len(L), steel=0, chips=0, joints=0, painted=0.0, words=0, numbers=0), []
    k0 = 0
    for ln in L:
        n = len(ln.S)
        pc = paint[k0:k0 + n]; k0 += n
        hy = heights(ln)
        if hy is None:
            continue
        y0, yt = hy
        yb = walk_h(ln.P + ln.N * (W + 0.006))
        yb = np.where(np.isfinite(yb) & (np.abs(yb - yt) < 0.03), yb, yt + 0.003)
        yt = np.maximum(yt, y0 + 0.002)
        # a change of paint: two sections a centimetre apart round the middle, so that it stops where it stops
        ch = np.flatnonzero(np.diff(pc) != 0)
        if len(ch):
            mid = (ln.S[ch] + ln.S[ch + 1]) / 2
            S = np.concatenate([ln.S, mid - 0.005, mid + 0.005])
            code = np.concatenate([pc, pc[ch], pc[ch + 1]])
            o = np.argsort(S, kind="stable")
            S, code = S[o], code[o]
            keep = np.r_[True, np.diff(S) > 3e-4]
            S, code = S[keep], code[keep]
            y0, yt, yb = (np.interp(S, ln.S, v) for v in (y0, yt, yb))
            pc = code
            ln.set(S)
        if gut is not None:
            more = gut.stations(ln, y0)
            if len(more):
                S = np.unique(np.round(np.r_[ln.S, more], 5))
                S = S[np.r_[True, np.diff(S) > 3e-4]]
                y0, yt, yb = (np.interp(S, ln.S, v) for v in (y0, yt, yb))
                pc = pc[np.clip(np.searchsorted(ln.S, S + 1e-9, "right") - 1, 0, len(ln.S) - 1)]
                ln.set(S)
            y0 = y0 - gut.depth(ln, ln.S)
        rings, mats, C, groove, up = sweep(ln, y0, yt, yb, pc)
        told.append(dict(foot=np.round(ln.P, 3).tolist(), y_foot=np.round(y0, 3).tolist(), y_top=np.round(yt, 3).tolist(), paint=[int(v) for v in pc]))
        Wd = stencils.place(ln, ln.S, pc, up[:, 3], width)      # the straight face ends where the arris begins
        ids = {int(w) for w in Wd if w}
        stat["words"] += sum(1 for w in ids if w >> 18 < 16); stat["numbers"] += sum(1 for w in ids if w >> 18 >= 16)
        UV = np.stack([np.broadcast_to(ln.S[:, None], up.shape), up], -1)
        stat["steel"] += ln.steel; stat["chips"] += len(ln.chips); stat["joints"] += len(ln.joints); stat["painted"] += float((pc > 0).sum())
        # smooth runs of sections of one kind (full, or a groove's inset ones); between a full and an inset section a groove's wall, flat
        pieces, i = [], 0
        while i < len(ln.S) - 1:
            if groove[i] != groove[i + 1]:
                pieces.append((i, i + 1, False))
                i += 1
                continue
            j = i
            while j < len(ln.S) - 1 and groove[j] == groove[j + 1]:
                j += 1
            pieces.append((i, j, True))
            i = j
        for a, b, sm in pieces:
            Nh = np.column_stack([ln.N[:, 0], np.zeros(len(ln.S)), ln.N[:, 1]])
            Th = np.column_stack([ln.T[:, 0], np.zeros(len(ln.S)), ln.T[:, 1]])
            V, N, F, Cv, seg, row, uv, wd = grid_mesh(rings, C, Nh, Th, groove, a, b, sm, UV, Wd)
            mt = mats[row, seg]
            for q in (0, 1):
                keep = mt == q
                if keep.any():
                    out[q].append((V, N, F[keep], Cv, uv, wd))
        for i, sg in ((0, -1), (len(ln.S) - 1, 1)):
            if yt[i] - y0[i] > 0.03:
                c = cap(rings[i], np.array([ln.T[i, 0], 0.0, ln.T[i, 1]]) * sg)
                if c is not None:
                    cu = np.column_stack([np.full(len(c[0]), ln.S[i]), c[0][:, 1] - y0[i]])     # (an end has no face to write on: word 0)
                    caps.append((*c, np.tile([255, 255, 255, 0] if pc[i] not in PAINT else [*PAINT[pc[i]], 255], (len(c[0]), 1)), cu, np.zeros(len(c[0]), np.uint32)))
        ring_plan = np.concatenate([ln.P, (ln.P + ln.N * W)[::-1]])
        plan.append(shapely.make_valid(shapely.Polygon(ring_plan)).buffer(0.004))
    res = {}
    for q, nm in ((0, "kerb"), (1, "kerb steel")):
        items = out[q] + (caps if q == 0 else [])
        if not items:
            continue
        Vs, Ns, Fs, Cs, Us, Ws, base = [], [], [], [], [], [], 0
        for V, N, F, Cv, uv, wd in items:
            used = np.unique(F)
            remap = np.full(len(V), -1); remap[used] = np.arange(len(used))
            Vs.append(V[used]); Ns.append(N[used]); Fs.append(remap[F] + base); Cs.append(np.asarray(Cv)[used]); Us.append(uv[used]); Ws.append(wd[used])
            base += len(used)
        res[nm] = dict(position=np.concatenate(Vs), normal=np.concatenate(Ns).astype(np.float32), index=np.concatenate(Fs),
                       color=np.concatenate(Cs).astype(np.uint8), uv=np.concatenate(Us).astype(np.float32), word=np.concatenate(Ws).astype(np.float32))
    stat["painted"] = round(stat["painted"] / max(len(paint), 1), 3)
    return res, shapely.union_all(plan) if plan else shapely.Polygon(), stat, told
