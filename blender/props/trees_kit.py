"""Growing, meshing and exporting trees (numpy only; Blender is used for the sheets and the impostors).

Everything is in Blender's axes (metres, Z up, front = -Y); write_glb() turns it into glTF's.
A mesh is a dict of arrays {pos, nrm, uv, col, idx}; col = (sway, flutter, phase, occlusion), 0..1, linear.
"""
import json
import math
import struct

import numpy as np
from scipy.spatial import cKDTree


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def KD(P):
    """nearest-point search. The balanced tree of SciPy 1.18.1 crashes inside Blender 5.3.1 for some point sets"""
    return cKDTree(P, balanced_tree=False)


def smooth(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ skeleton

class Skel:
    """nodes with a parent; node 0 is the base of the trunk"""

    def __init__(self):
        self.P, self.par, self.lvl, self.limb, self.D = [], [], [], [], []

    def add(self, p, par, lvl, limb, d):
        self.P.append(np.asarray(p, float))
        self.par.append(par)
        self.lvl.append(lvl)
        self.limb.append(limb)
        self.D.append(unit(d))
        return len(self.P) - 1

    def path(self, pts, par, lvl, limb):
        ids = []
        for p in pts:
            q = self.P[par] if par >= 0 else np.asarray(p) - (0, 0, 1)
            par = self.add(p, par, lvl, limb, np.asarray(p) - q)
            ids.append(par)
        return ids

    def freeze(self):
        self.P = np.array(self.P)
        self.par = np.array(self.par)
        self.lvl = np.array(self.lvl)
        self.limb = np.array(self.limb)
        self.n = len(self.P)
        return self


def curve(p0, d0, p1, step, rng, wob=.06, d1=None):
    """cubic from p0 (leaving along d0) to p1, resampled about every `step`, with a slow wobble"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    a = p0 + unit(d0) * L * .42
    b = p1 - unit(d1 if d1 is not None else (p1 - a)) * L * .30
    n = max(3, int(L * 1.08 / step))
    t = np.linspace(0, 1, n + 1)[:, None]
    P = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t ** 2 * b + t ** 3 * p1
    ph = rng.uniform(0, 6.28, (3, 3))
    amp = rng.normal(0, wob * L, (3, 3)) / np.array([[1], [1.8], [3.0]])
    w = sum(amp[k] * np.sin(t * (k + 1) * np.pi * 1.7 + ph[k]) for k in range(3))
    w = w - w[0] * (1 - t)                                        # stay attached at the start
    return (P + w * t ** .5 * 1.0)[1:]


def colonize(sk, A, step, di, dk, rng, lvl, inertia=.6, trop=(0, 0, .08), noise=.12, frm=None, maxit=120, spread=.35):
    """space colonisation: grow from the nodes `frm` (default: every node) towards the attractors A"""
    cap = len(sk.P) + 80000
    P = np.empty((cap, 3))
    n = len(sk.P)
    P[:n] = sk.P
    ok = np.zeros(cap, bool)
    ok[list(range(n)) if frm is None else frm] = True
    kids = {}
    trop = np.asarray(trop, float)
    dist, near = KD(P[:n][ok[:n]]).query(A)
    near = np.nonzero(ok[:n])[0][near]
    alive = dist > dk
    for it in range(maxit):
        s = alive & (dist < di)
        if not s.any():
            break
        ns, inv = np.unique(near[s], return_inverse=True)
        d = unit(A[s] - P[near[s]])
        acc = np.zeros((len(ns), 3))
        np.add.at(acc, inv, d)
        prev = np.array([sk.D[i] for i in ns])
        d = unit(acc) + inertia * prev + trop + rng.normal(0, noise, (len(ns), 3))
        d = unit(d)
        new0, m = [], 0
        for i, e in zip(ns, d):
            q = P[i] + e * step
            if any(np.linalg.norm(q - P[c]) < spread * step for c in kids.get(i, ())):
                continue
            j = sk.add(q, int(i), max(lvl, sk.lvl[i]), sk.limb[i], e)
            P[j] = q
            kids.setdefault(int(i), []).append(j)
            new0.append(j)
        if not new0:
            alive &= ~s                                            # stuck between two pulls: give those up
            continue
        N = P[new0]
        dd = np.linalg.norm(A[:, None] - N[None], axis=2)
        k = dd.argmin(1)
        v = dd[np.arange(len(A)), k]
        b = v < dist
        dist[b], near[b] = v[b], np.array(new0)[k[b]]
        alive &= dist > dk
    return sk


def finish(sk, r_tip, r_base, expo=2.4, smooth_it=3, taper=.84):
    """smooth the axes, radii from the pipe model (bent so that the trunk gets the wanted radius), chains"""
    n = sk.n
    par = sk.par
    kids = [[] for _ in range(n)]
    for i in range(1, n):
        kids[par[i]].append(i)
    acc = np.zeros(n)
    for i in range(n - 1, -1, -1):
        acc[i] += 1.0 if not kids[i] else .02
        if par[i] >= 0:
            acc[par[i]] += acc[i]
    q = acc ** (1 / expo)
    g = math.log(r_base / r_tip) / math.log(q[0])
    r = r_tip * q ** g
    # main child: stays in the same limb and level if there is one, else the thickest
    main = np.full(n, -1)
    for i in range(n):
        if kids[i]:
            main[i] = max(kids[i], key=lambda c: (sk.lvl[c] == sk.lvl[i] and sk.limb[c] == sk.limb[i] and sk.lvl[i] < 2, acc[c]))
    for i in range(1, n):                                          # a stem never loses more than a share of its width per step
        if main[par[i]] == i:
            r[i] = max(r[i], r[par[i]] * taper)
    P = sk.P.copy()
    idx = np.nonzero((main >= 0) & (par >= 0))[0]
    for _ in range(smooth_it):
        Q = P.copy()
        Q[idx] = .5 * P[idx] + .25 * (P[par[idx]] + P[main[idx]])
        Q[0] = P[0]
        P = Q
    sk.P = P
    chains = []
    start = [(0, -1)]
    while start:
        i, p = start.pop()
        c = [] if p < 0 else [p]
        while i >= 0:
            c.append(i)
            for k in kids[i]:
                if k != main[i]:
                    start.append((k, i))
            i = main[i]
        chains.append(c)
    # radius along each chain: never thicker than the parent, slender at the start of a side branch
    sk.r, sk.kids, sk.main, sk.chains, sk.acc = r, kids, main, chains, acc
    L = np.zeros(n)
    for i in range(1, n):
        L[i] = L[par[i]] + np.linalg.norm(P[i] - P[par[i]])
    sk.L = L
    sk.sway = (L / L.max()) ** 1.5
    return sk


# ------------------------------------------------------------------ wood

def simplify(P, R, tol, keep):
    """Douglas-Peucker on a chain with a tolerance per point (metres)"""
    n = len(P)
    use = np.zeros(n, bool)
    use[[0, n - 1]] = True
    use[keep] = True
    pts = np.nonzero(use)[0]
    stack = [(a, b) for a, b in zip(pts[:-1], pts[1:])]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        ab = P[b] - P[a]
        t = np.clip(((P[a + 1:b] - P[a]) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        d = np.linalg.norm(P[a + 1:b] - (P[a] + t[:, None] * ab), axis=1)
        dr = np.abs(R[a + 1:b] - (R[a] + t * (R[b] - R[a])))
        e = np.maximum(d, dr * 1.0) / tol[a + 1:b]
        k = int(e.argmax())
        if e[k] > 1:
            use[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.nonzero(use)[0]


def frames(P):
    n = len(P)
    T = unit(np.gradient(P, axis=0)) if n > 2 else np.repeat(unit(P[-1:] - P[:1]), n, 0)
    N = np.empty_like(P)
    ref = np.array([0, 1.0, 0]) if abs(T[0][1]) < .9 else np.array([1.0, 0, 0])
    v = unit(ref - T[0] * ref.dot(T[0]))
    for i in range(n):
        v = unit(v - T[i] * v.dot(T[i]))
        N[i] = v
    return T, N, np.cross(T, N)


class Soup:
    """collects vertices and triangles of one material"""

    def __init__(self):
        self.p, self.n, self.u, self.c, self.i, self.k = [], [], [], [], [], 0

    def add(self, p, n, u, c, i):
        self.p.append(np.asarray(p, float))
        self.n.append(np.asarray(n, float))
        self.u.append(np.asarray(u, float))
        self.c.append(np.asarray(c, float))
        self.i.append(np.asarray(i, int).reshape(-1, 3) + self.k)
        self.k += len(p)

    def mesh(self):
        if not self.p:
            return None
        return {"pos": np.concatenate(self.p), "nrm": unit(np.concatenate(self.n)), "uv": np.concatenate(self.u),
                "col": np.clip(np.concatenate(self.c), 0, 1), "idx": np.concatenate(self.i)}


def ring_ids(m, wrap):
    a = np.arange(m)
    return a, (a + 1) % m if wrap else a + 1


def wood(sk, tile, sides, tol=.35, rmin=0.0, flare=.45, flare_h=.35, below=.3, lumps=.06, phase=None, ao=None, rng=None, maxchains=None,
         collar=.45, min_len=0.0, buttress=0, strip=None):
    """tubes for every chain. tile = (metres round, metres along) of the bark picture. sides(r) -> polygon sides.
    strip = (uv box, metres wide, metres high): bark from a strip of an atlas, which can't repeat"""
    s = Soup()
    rng = rng or np.random.default_rng(1)
    phases = phase if phase is not None else np.zeros(sk.limb.max() + 2)
    voff = np.zeros(sk.n)
    done = 0
    for ci, c in enumerate(sk.chains):
        c = np.array(c)
        root = ci == 0
        r0 = sk.r[c[1]] if not root else sk.r[c[0]]
        if r0 < rmin and not root:
            continue
        P, R = sk.P[c].copy(), sk.r[c].copy()
        ln = np.linalg.norm(P[-1] - P[0])
        if ln < min_len and not root:
            continue
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        sway = sk.sway[c].copy()
        if root:
            # denser rings at the foot, which flares into the ground
            z = np.array([-below, -.02, .06, .16, .32, .6])
            q = P[0] + np.outer(z, unit(P[1] - P[0]) * [1, 1, 0] + [0, 0, 1.0])
            far = L > .8
            P = np.concatenate([q, P[far]])
            Lk = np.concatenate([z, L[far]])
            R = np.interp(np.maximum(Lk, 0), L, R)
            sway = np.interp(np.maximum(Lk, 0), L, sway)
            R = R * (1 + flare * np.exp(-np.maximum(Lk, 0) / flare_h))
            keep = list(range(6))
            L = Lk + below
        else:
            Rp = sk.r[c[0]]                                       # parent's radius at the fork
            R[0] = min(R[1] if len(R) > 1 else R[0], Rp * .92)
            if len(P) > 2 and R[0] > .015:
                # collar: extra rings where the branch leaves its parent
                a = min(Rp * .7, L[-1] * .3)
                ex = [e for e in (a, a + 1.0 * R[0], a + 2.6 * R[0]) if e < L[-1] * .8]
                Lk = np.unique(np.concatenate([L, ex]))
                P = np.stack([np.interp(Lk, L, P[:, k]) for k in range(3)], 1)
                R = np.interp(Lk, L, R)
                sway = np.interp(Lk, L, sway)
                R = R * (1 + collar * np.exp(-np.maximum(Lk - a, 0) / (1.1 * R[0])))
                R = np.minimum(R, Rp * .97)
                L = Lk
            keep = []
        use = simplify(P, R, np.maximum(tol * R, .004), keep)
        P, R, L, sway = P[use], R[use], L[use], sway[use]
        m = sides(max(r0, R[0] if root else 0))
        T, N, B = frames(P)
        circ = 2 * np.pi * r0
        full = circ > tile[0] * .55 and m >= 6 and not strip
        rep = max(1, round(circ / tile[0]))
        k = m + 1 if full else m
        a = np.arange(k) / m * 2 * np.pi
        if full:
            u = np.arange(k) / m * rep
        else:                                                      # mirrored: no seam on thin branches
            tri = np.abs((np.arange(m) / m * 2) % 2 - 1)          # (an even number of sides, or one face gets no width)
            u = tri * circ / 2 / tile[0]
        u = u + (rng.random() if not root else 0)
        # slightly irregular sections
        lum = np.ones((len(P), k))
        if r0 > .03 and lumps:
            ph = rng.uniform(0, 6.28, 4)
            am = lumps * rng.uniform(.5, 1.2, 4)
            for j, f in enumerate((2, 3, 2, 5)):
                lum += am[j] * np.sin(a[None] * f + ph[j] + L[:, None] * (1.3 + j) / max(r0 * 6, .4)) / (1 + .4 * j)
            if root and buttress:
                w = np.exp(-np.maximum(L - below, 0) / (flare_h * 1.3))[:, None]
                lum += w * .22 * np.cos(a[None] * buttress + ph[0] + .5 * np.sin(a[None] * 2 + ph[1]))
        rr = R[:, None] * lum
        if full:
            rr[:, -1] = rr[:, 0]
        rad = N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]
        V = P[:, None] + rad * rr[..., None]
        # normals from the surface itself
        dl = np.gradient(rr, axis=0) / np.maximum(np.gradient(L), 1e-4)[:, None] if len(P) > 1 else np.zeros_like(rr)
        rx = np.concatenate([rr[:, :-1], rr[:, :-1], rr[:, :-1]], 1) if full else np.concatenate([rr, rr, rr], 1)
        da = (rx[:, m + 1:2 * m + 1] - rx[:, m - 1:2 * m - 1]) / (4 * np.pi / m)
        da = np.concatenate([da, da[:, :1]], 1) if full else da
        tan = -N[:, None] * np.sin(a)[None, :, None] + B[:, None] * np.cos(a)[None, :, None]
        nn = unit(rad - T[:, None] * np.clip(dl, -1, 1)[..., None] - tan * (da / np.maximum(rr, 1e-4))[..., None])
        v0 = voff[c[0]]
        if not root:                                               # soften the crease: the collar looks like its parent
            x = sk.P[c[0]]
            tp = unit(sk.P[c[0]] - sk.P[sk.par[c[0]]]) if sk.par[c[0]] >= 0 else np.array([0, 0, 1.0])
            rel = V - x
            np_ = unit(rel - (rel @ tp)[..., None] * tp)
            w = np.clip(1 - (L - sk.r[c[0]] * .8) / max(1.6 * R[0], .02), 0, 1)[:, None, None] * .65
            nn = unit(nn * (1 - w) + np_ * w)
        vv = (v0 + L) / tile[1]
        voff[c[1:] if not root else c] = v0 + sk.L[c[1:] if not root else c] - (sk.L[c[0]])
        if strip:
            (ua, va, ub, vb), sw, sh = strip[:3]
            u = ua + (ub - ua) * to_and_fro(np.abs((np.arange(m) / m * 2) % 2 - 1), circ / 2 / sw)
            foot = strip[3] if len(strip) > 3 else 0                   # metres that only the trunk has
            vv = va + (vb - va) * np.clip(L / sh + (0 if root else rng.uniform(foot / sh, max(foot / sh + .05, 1 - L[-1] / sh))), 0, 1)
        UV = np.stack([np.repeat(u[None], len(P), 0), np.repeat(vv[:, None], k, 1)], -1)
        limb = sk.limb[c[-1]]
        col = np.zeros((len(P), k, 4))
        col[..., 0] = sway[:, None]
        col[..., 2] = phases[limb]
        col[..., 3] = 1.0 if ao is None else ao(P + 0)[:, None]
        # faces
        i0, i1 = ring_ids(m, not full)
        F = []
        for j in range(len(P) - 1):
            q0, q1 = j * k, (j + 1) * k
            F.append(np.stack([q0 + i0, q0 + i1, q1 + i1], 1))
            F.append(np.stack([q0 + i0, q1 + i1, q1 + i0], 1))
        s.add(V.reshape(-1, 3), nn.reshape(-1, 3), UV.reshape(-1, 2), col.reshape(-1, 4), np.concatenate(F))
        done += 1
    return s


# ------------------------------------------------------------------ light

SPHERE = None


def sphere_dirs(n=48):
    i = np.arange(n) + .5
    z = 1 - 2 * i / n
    a = i * 2.39996323
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


class Shade:
    """leaf-area voxels; open(p) = share of the sky and surroundings seen from p through the crown (0..1)"""

    def __init__(self, pts, area, cell=.35, k=.55):
        self.cell = cell
        self.lo = pts.min(0) - 3 * cell
        dim = np.ceil((pts.max(0) - self.lo) / cell).astype(int) + 4
        g = np.zeros(dim)
        q = (pts - self.lo) / cell - .5
        i = np.floor(q).astype(int)
        f = q - i
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]) * np.abs(1 - dz - f[:, 2])
                    np.add.at(g, (i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz), w * area)
        self.g = g / cell ** 3 * k                                 # extinction per metre
        self.d = sphere_dirs()
        self.w = .35 + .65 * np.clip(self.d[:, 2] * .8 + .45, 0, 1)   # the sky counts most, the street a bit

    def open(self, p, off=None, power=1.0):
        from scipy.ndimage import map_coordinates
        p = np.atleast_2d(np.asarray(p, float))
        t = np.arange(.5, 26) * self.cell
        out = np.zeros(len(p))
        for d, w in zip(self.d, self.w):
            q = p[:, None] + d * t[None, :, None]
            c = ((q - self.lo) / self.cell - .5).reshape(-1, 3).T
            v = map_coordinates(self.g, c, order=1, mode="constant").reshape(len(p), -1)
            out += w * np.exp(-v.sum(1) * self.cell)
        return (out / self.w.sum()) ** power


# ------------------------------------------------------------------ leaf cards

def cards(P, D, N, cell, scale, sheet, fold, nfun, sway, phase, ao, soup, folded=True, flut=(.15, 1.0), dsway=.04, bend=0.0):
    """twig cards. P base points, D stem directions, N face normals, cell index, scale, all per card.
    nfun(points, card normal, card index) -> shading normals"""
    cs = sheet["cells"]
    n = len(P)
    D = unit(D)
    N = unit(N - D * (N * D).sum(1)[:, None])
    X = np.cross(D, N)
    x0 = np.array([cs[c]["x0"] for c in cell]) * scale
    x1 = np.array([cs[c]["x1"] for c in cell]) * scale
    y0 = np.array([cs[c]["y0"] for c in cell]) * scale
    y1 = np.array([cs[c]["y1"] for c in cell]) * scale
    uv = np.array([cs[c]["uv"] for c in cell])
    cf, sf = np.cos(fold), np.sin(fold)
    cols = 3 if folded else 2
    k = cols * 2
    V = np.empty((n, k, 3))
    U = np.empty((n, k, 2))
    um = uv[:, 0] + (uv[:, 2] - uv[:, 0]) * (0 - x0) / (x1 - x0)
    j = 0
    for row, (y, v) in enumerate(((y0, uv[:, 1]), (y1, uv[:, 3]))):
        b = P + D * y[:, None] + (N * (-bend * y * y / np.maximum(y1, .01))[:, None] if row else 0)
        for cidx in range(cols):
            if folded:
                x = (x0, 0 * x0, x1)[cidx]
                u = (uv[:, 0], um, uv[:, 2])[cidx]
                V[:, j] = b + X * (x * cf)[:, None] + N * (np.abs(x) * sf)[:, None]
            else:
                x = (x0, x1)[cidx]
                u = (uv[:, 0], uv[:, 2])[cidx]
                V[:, j] = b + X * x[:, None]
            U[:, j, 0], U[:, j, 1] = u, v
            j += 1
    # front side is +N: X = D x N, so (x right, y up) is right-handed about N
    q = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)] if folded else [(0, 1, 3), (0, 3, 2)]
    F = (np.arange(n)[:, None, None] * k + np.array(q)[None]).reshape(-1, 3)
    ids = np.repeat(np.arange(n), k)
    VV = V.reshape(-1, 3)
    nn = nfun(VV, np.repeat(N, k, 0), ids)
    col = np.empty((n, k, 4))
    top = np.repeat([0, 1], cols)
    col[..., 0] = sway[:, None] + dsway * top
    col[..., 1] = np.where(top, flut[1], flut[0])
    col[..., 2] = phase[:, None]
    col[..., 3] = ao(VV).reshape(n, k) if callable(ao) else ao
    soup.add(VV, nn, U.reshape(-1, 2), col.reshape(-1, 4), F)


def to_and_fro(t, wide):
    """where the corners of a ring lie in a strip of bark: t = 0..1 half round, wide = half the way round in widths of the strip. A trunk wider
    than the strip goes to and fro in it; when it was held at the strip's edge, that column of pixels was drawn out to bands round the trunk"""
    n = min((1, 2, 4), key=lambda n: abs(np.log(max(wide, .1) / n)))
    return (1 - np.abs(t * n % 2 - 1)) * min(1, wide / n) if n > 1 else np.minimum(t * wide, 1)


def unband(mesh, box, sw):
    """the same for LOD1 that was grown before to_and_fro(): finds the rings of eight corners which end at the strip's edge"""
    (ua, _, ub, _), U = box, mesh["uv"][:, 0].copy()
    f, i, n = (U - ua) / (ub - ua), 0, 0
    eq = lambda a, b: abs(f[a] - f[b]) < 2e-4
    while i + 8 <= len(f):
        r = f[i:i + 8]
        if r[0] > .999 and abs(r[4]) < 1e-4 and .02 < r[3] < 1.001 and eq(i + 1, i + 7) and eq(i + 2, i + 6) and eq(i + 3, i + 5) and r[1] >= r[2] >= r[3]:
            wide = 4 * r[3] if r[3] < .999 else 4.0
            U[i:i + 8] = ua + (ub - ua) * to_and_fro(np.abs((np.arange(8) / 8 * 2) % 2 - 1), wide)
            i, n = i + 8, n + 1
        else:
            i += 1
    return {**mesh, "uv": np.stack([U, mesh["uv"][:, 1]], 1)}, n


def merge(ms):
    ms = [m for m in ms if m is not None]
    out, k = {}, 0
    idx = []
    for m in ms:
        idx.append(m["idx"] + k)
        k += len(m["pos"])
    for a in ("pos", "nrm", "uv", "col"):
        out[a] = np.concatenate([m[a] for m in ms])
    out["idx"] = np.concatenate(idx)
    return out


def tri_count(prims):
    return sum(len(m["idx"]) for m in prims.values())


# ------------------------------------------------------------------ GLB

def vertex_order(idx, nv):
    """renumber vertices in the order of use (gzip and the vertex cache like it)"""
    f = idx.ravel()
    _, first = np.unique(f, return_index=True)
    order = f[np.sort(first)]
    new = np.empty(nv, int)
    new[order] = np.arange(len(order))
    return order, new[idx]


def write_glb(path, nodes, materials, images, extras=None):
    """nodes: [(name, {material: mesh})]; materials: {name: glTF dict with image names under *Texture index};
    images: {name: webp bytes}. Attributes are quantised (KHR_mesh_quantization): position int16 with a node scale,
    normal int8, colour uint8 (linear), uv uint16 where 0..1, else float."""
    views, acc, blob = [], [], bytearray()

    def view(b, target=None, stride=None):
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(b)}
        if target:
            v["target"] = target
        if stride:
            v["byteStride"] = stride
        blob.extend(b)
        views.append(v)
        return len(views) - 1

    def accessor(a, ct, typ, norm=False, target=34962, stride=None, mm=False):
        d = {"bufferView": view(a.tobytes(), target, stride), "componentType": ct, "count": a.shape[0] if a.ndim > 1 else len(a), "type": typ}
        if norm:
            d["normalized"] = True
        if mm:
            d["min"], d["max"] = mm
        acc.append(d)
        return len(acc) - 1

    names = list(materials)
    imgs = list(images)
    J = {"asset": {"version": "2.0", "generator": "sf-drive trees"}, "scene": 0, "extensionsUsed": ["KHR_mesh_quantization", "EXT_texture_webp"],
         "extensionsRequired": ["KHR_mesh_quantization", "EXT_texture_webp"]}
    if any("extensions" in m for m in materials.values()):
        J["extensionsUsed"] += sorted({e for m in materials.values() for e in m.get("extensions", {})})
    J["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}, {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]

    def fix(o):
        if isinstance(o, dict):
            r = {}
            for k, v in o.items():
                if k == "image":
                    r["index"] = [t["name"] for t in tex].index(v)
                else:
                    r[k] = fix(v)
            return r
        return [fix(x) for x in o] if isinstance(o, list) else o
    J["images"] = [{"name": n, "mimeType": "image/webp", "bufferView": view(images[n])} for n in imgs]
    tex = [{"name": n, "sampler": 0 if n.startswith("bark") else 1, "extensions": {"EXT_texture_webp": {"source": i}}} for i, n in enumerate(imgs)]
    J["textures"] = tex
    J["materials"] = [{"name": n, **fix(materials[n])} for n in names]
    J["meshes"], J["nodes"] = [], []
    for name, prims in nodes:
        allp = np.concatenate([m["pos"] for m in prims.values()])
        g = np.stack([allp[:, 0], allp[:, 2], -allp[:, 1]], 1)
        lo, hi = g.min(0), g.max(0)
        mid = (lo + hi) / 2
        sc = float((hi - lo).max() / 2 / 32766)
        ps = []
        for mat, m in prims.items():
            order, idx = vertex_order(m["idx"], len(m["pos"]))
            p, n, u, c = (m[a][order] for a in ("pos", "nrm", "uv", "col"))
            p = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)
            n = np.stack([n[:, 0], n[:, 2], -n[:, 1]], 1)
            u = np.stack([u[:, 0], 1 - u[:, 1]], 1)
            q = np.zeros((len(p), 4), np.int16)
            q[:, :3] = np.round((p - mid) / sc)
            nq = np.zeros((len(p), 4), np.int8)
            nq[:, :3] = np.round(unit(n) * 127)
            at = {"POSITION": accessor(q, 5122, "VEC3", stride=8, mm=(q[:, :3].min(0).tolist(), q[:, :3].max(0).tolist())),
                  "NORMAL": accessor(nq, 5120, "VEC3", True, stride=4)}
            if u.min() >= -1e-6 and u.max() <= 1 + 1e-6:
                at["TEXCOORD_0"] = accessor(np.round(np.clip(u, 0, 1) * 65535).astype(np.uint16), 5123, "VEC2", True, stride=4)
            else:
                at["TEXCOORD_0"] = accessor(u.astype(np.float32), 5126, "VEC2", stride=8)
            if c is not None:
                at["COLOR_0"] = accessor(np.round(np.clip(c, 0, 1) * 255).astype(np.uint8), 5121, "VEC4", True, stride=4)
            big = len(p) > 65535
            ia = idx.ravel().astype(np.uint32 if big else np.uint16)
            ps.append({"attributes": at, "indices": accessor(ia, 5125 if big else 5123, "SCALAR", target=34963), "material": names.index(mat)})
        J["meshes"].append({"name": name, "primitives": ps})
        J["nodes"].append({"name": name, "mesh": len(J["meshes"]) - 1, "translation": mid.tolist(), "scale": [sc] * 3})
    J["scenes"] = [{"nodes": list(range(len(J["nodes"])))}]
    J["accessors"], J["bufferViews"] = acc, views
    if not imgs:                                                   # textures come from the shared materials
        for k in ("images", "textures", "samplers"):
            del J[k]
        for k in ("extensionsUsed", "extensionsRequired"):
            J[k] = [e for e in J[k] if e != "EXT_texture_webp"]
    while len(blob) % 4:
        blob.append(0)
    J["buffers"] = [{"byteLength": len(blob)}]
    if extras:
        J["asset"]["extras"] = extras
    js = json.dumps(J, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
    return 28 + len(js) + len(blob)


def locked_manifest(kit, folder, family, entries):
    """kit.manifest() under a lock: several builds may run at once"""
    import fcntl
    from pathlib import Path
    with open(Path(folder) / ".manifest.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        kit.manifest(folder, family, entries)
