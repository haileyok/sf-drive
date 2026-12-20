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


def calm(png, cells, k):
    """Sprays of one leaf sheet that differ too much in colour read as single broad leaves from a few metres on: brings tufts and cells towards the
    mean of all by the share k, and leaves the needles as they are. The untouched sheet is kept beside it, so it can be done again."""
    from pathlib import Path
    import PIL.Image as PI
    from scipy.ndimage import gaussian_filter as blur
    png = Path(png)
    raw = png.with_name("_" + png.stem + "_raw.png")
    meta = png.with_name(png.stem + ".calm")
    if not (meta.exists() and raw.exists()) or png.with_name(png.stem.replace("_albedo", "_sheet") + ".json").stat().st_mtime > meta.stat().st_mtime:      # a new sheet
        raw.write_bytes(png.read_bytes())
    im = np.asarray(PI.open(raw).convert("RGBA")) / 255.
    lin = np.where(im[..., :3] <= .04045, im[..., :3] / 12.92, ((im[..., :3] + .055) / 1.055) ** 2.4)
    leaf = np.zeros(im.shape[:2], bool)
    for c in cells:
        if c["type"] in ("fan", "side", "mass"):
            x, y, w, h = c["box"]
            leaf[y:y + h, x:x + w] = True
    m = leaf & (im[..., 3] > .4)
    low = np.stack([blur(lin[..., i] * m, 9) for i in range(3)], -1) / np.maximum(blur(m.astype(float), 9), 1e-4)[..., None]
    f = np.clip(lin[m].mean(0) / np.maximum(low, 1e-3), .3, 3) ** k
    lin = np.where(leaf[..., None], lin * f, lin)
    q = np.where(lin <= .0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - .055)
    PI.fromarray((np.dstack([np.clip(q, 0, 1), im[..., 3]]) * 255 + .5).astype(np.uint8), "RGBA").save(png)
    meta.write_text(str(k))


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


def rooted(mesh, big=.03):
    """LOD1's wood is plain tubes with few rings, and a thick trunk may run as one straight piece past the places where its limbs begin, so that these start
    beside it with a cut end. Every start is a true point of the parent: the parent gets a ring there, and the limb starts further down inside it,
    thinner, and comes out of it. The wood lies before the leaves in the mesh. Returns the mesh and the number of limbs"""
    G, F0 = mesh["col"][:, 1], mesh["idx"]
    end = int(np.argmax(G > 0)) if (G > 0).any() else len(G)
    wood = F0.max(1) < end
    F, lo, hi = F0[wood], F0[wood].min(1), F0[wood].max(1)
    names, tubes, i = ("pos", "nrm", "uv", "col"), [], 0
    while i < len(F):                                                # a tube's first triangle is (a, a + 1, a + m + 1)
        v0, m, top, j = int(F[i, 0]), int(F[i, 2] - F[i, 0] - 1), int(hi[i]), i
        while j < len(F) and v0 <= lo[j] <= top:
            top, j = max(top, int(hi[j])), j + 1
        n = top + 1 - v0
        if m < 3 or n % m or (n // m - 1) * m * 2 != j - i:
            return mesh, 0                                           # not made by wood(): leave it
        q = {a: mesh[a][v0:v0 + n].reshape(n // m, m, -1).astype(float) for a in names}
        c = q["pos"].mean(1)
        tubes.append([m, q, c, np.linalg.norm(q["pos"] - c[:, None], axis=2).mean(1)])
        i = j

    def ring(q, j, w, c, r):
        """a ring between j and j + 1, laid round c"""
        o = {a: b[j] * (1 - w) + b[j + 1] * w for a, b in q.items()}
        v = o["pos"] - o["pos"].mean(0)
        o["pos"] = c + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * r
        return o

    def along(c, p):
        d = np.diff(c, axis=0)
        w = np.clip(((p - c[:-1]) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
        return w, np.linalg.norm(c[:-1] + d * w[:, None] - p, axis=1)

    limbs = []
    for t, (m, q, c, r) in enumerate(tubes):
        if not t or r[1] < big:
            continue
        best, on = 2.5, None                                         # what carries it: the thicker tube whose line passes nearest to its start
        for u, (_, _, pc, pr) in enumerate(tubes[:t]):               # parents come before their children
            w, d = along(pc, c[0])
            rr = pr[:-1] + np.diff(pr) * w
            e = d / rr + 3 * (rr < .7 * r[0])
            if e.min() < best:
                best, on = e.min(), u
        if on is None:
            continue
        limbs.append((t, on))
        m1, q1, pc, pr = tubes[on]
        w, d = along(pc, c[0])
        j = int(d.argmin())
        w = w[j]
        near = min(np.linalg.norm(pc[j] - c[0]), np.linalg.norm(pc[j + 1] - c[0]))
        if len(c) < 4 and d[j] > .3 * r[0]:                          # what was left of a sawn limb: goes to where the wood is
            tubes[t][1] = {**q, "pos": q["pos"] + pc[j] * (1 - w) + pc[j + 1] * w - c[0]}
            tubes[t][2] = tubes[t][1]["pos"].mean(1)
        elif d[j] > .02 and near > 3 * d[j]:
            o = ring(q1, j, w, c[0], max(pr[j] * (1 - w) + pr[j + 1] * w, r[0] / .92))
            tubes[on][1] = q1 = {a: np.concatenate([b[:j + 1], o[a][None], b[j + 1:]]) for a, b in q1.items()}
            tubes[on][2] = q1["pos"].mean(1)
            tubes[on][3] = np.linalg.norm(q1["pos"] - tubes[on][2][:, None], axis=2).mean(1)
    for t, on in limbs:
        m, q, c, r = tubes[t]
        _, _, pc, pr = tubes[on]
        w, d = along(pc, c[0])
        j = int(d.argmin())
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pc, axis=0), axis=1))])
        l = max(L[j] + w[j] * (L[j + 1] - L[j]) - 3.0 * r[1], 0)
        p = np.array([np.interp(l, L, pc[:, x]) for x in range(3)])
        gap = np.linalg.norm(c[1] - c[0])
        if gap > 2.6 * r[1]:                                         # or the thin start would reach far up the limb
            f = 1.5 * r[1] / gap
            o = ring(q, 0, f, c[0] * (1 - f) + c[1] * f, r[1])
            q = {a: np.concatenate([b[:1], o[a][None], b[1:]]) for a, b in q.items()}
        v = q["pos"][0] - c[0]
        q["pos"][0] = p + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * min(.5 * r[1], .6 * np.interp(l, L, pr))
        tubes[t][1] = q
    parts, faces, base = {a: [] for a in names}, [], 0
    for m, q, _, _ in tubes:
        k = len(q["pos"])
        i0, i1 = ring_ids(m, True)
        for j in range(k - 1):
            a, b = base + j * m, base + (j + 1) * m
            faces += [np.stack([a + i0, a + i1, b + i1], 1), np.stack([a + i0, b + i1, b + i0], 1)]
        for a, b in q.items():
            parts[a].append(b.reshape(m * k, -1))
        base += m * k
    out = {a: np.concatenate(b + [mesh[a][end:]]).astype(mesh[a].dtype) for a, b in parts.items()}
    out["nrm"][:base] = unit(out["nrm"][:base])
    out["idx"] = np.concatenate(faces + [F0[~wood] + base - end]).astype(F0.dtype)
    return {**mesh, **out}, len(limbs)


def clumps(L, wood, far=.25, join=.35):
    """clumps of leaves (corners L; what lies within `join` of each other hangs together) that no wood comes nearer to than `far`: their points"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    q = np.unique(np.round(L / .12).astype(int), axis=0) * .12
    pair = cKDTree(q).query_pairs(join, output_type="ndarray")
    n, of = connected_components(coo_matrix((np.ones(len(pair)), (pair[:, 0], pair[:, 1])), (len(q), len(q))), directed=False)
    near, size = np.full(n, 1e9), np.bincount(of, minlength=n)
    np.minimum.at(near, of, cKDTree(wood).query(q)[0])
    return [q[of == k] for k in np.flatnonzero((near > far) & (size >= 40))]


def on_surface(m, use, step=.06):
    """points on the triangles `use` of a mesh, close enough together that none is missed"""
    T = m["pos"][m["idx"][use]]
    n = np.maximum(1, np.ceil(np.linalg.norm(T - T[:, [1, 2, 0]], axis=2).max(1) / step)).astype(int)
    out = [T.reshape(-1, 3)]
    for k in np.unique(n[n > 1]):
        i, j = (x.ravel() for x in np.mgrid[:k + 1, :k + 1])
        i, j = i[i + j <= k] / k, j[i + j <= k] / k
        t = T[n == k]
        out.append((t[:, None, 0] * (1 - i - j)[None, :, None] + t[:, None, 1] * i[None, :, None] + t[:, None, 2] * j[None, :, None]).reshape(-1, 3))
    return np.concatenate(out)


def reach(m, bark0, leaves0, box):
    """LOD1 has only the thick limbs, and in an open crown clumps of leaves would hang in the air. For each such clump the limb of LOD0 that carries it is
    followed back to the wood that LOD1 has, and a thin tube of three sides laid along it, with bark from `box` of the leaves' atlas. For the leaves of LOD0
    too, whose outermost ones lie on LOD1 in the middle distance. Returns the mesh and the number of tubes"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    leaf1, leaf0 = (x["col"][x["idx"][:, 0], 1] > 0 for x in (m, leaves0))
    have = on_surface(m, ~leaf1)
    src = np.concatenate([bark0["pos"], leaves0["pos"][leaves0["col"][:, 1] == 0]])
    tint = np.concatenate([bark0["col"], leaves0["col"][leaves0["col"][:, 1] == 0]])
    twigs = [on_surface(x, u) for x, u in ((bark0, np.ones(len(bark0["idx"]), bool)), (leaves0, ~leaf0)) if u.any()]
    all_ = np.concatenate(twigs)
    _, at, num = np.unique(np.round(all_ / .06).astype(int), axis=0, return_inverse=True, return_counts=True)
    at = at.ravel()
    W = np.stack([np.bincount(at, all_[:, k]) for k in range(3)], 1) / num[:, None]             # the wood of LOD0, a point every 6 cm
    tree = cKDTree(W)
    pair = tree.query_pairs(.16, output_type="ndarray")
    d = np.linalg.norm(W[pair[:, 0]] - W[pair[:, 1]], axis=1)
    net = coo_matrix((d ** 1.5 + 1e-6, (pair[:, 0], pair[:, 1])), (len(W), len(W))).tocsr()         # short steps: it stays in the limb
    old, near_old = cKDTree(src), cKDTree(all_)
    s, tubes = Soup(), 0
    for L in (m["pos"][m["idx"][leaf1]], leaves0["pos"][leaves0["idx"][leaf0]]):
        for _ in range(3):
            some = clumps(L.reshape(-1, 3), have)
            if not some:
                break
            goal = cKDTree(have).query(W)[0] < .06
            if not goal.any():
                break
            for q in some:
                away, i = tree.query(q.mean(0) * .7 + q[cKDTree(have).query(q)[0].argmin()] * .3)
                if away > 1.2:
                    continue
                cost, before = dijkstra(net, directed=False, indices=i, return_predecessors=True)
                cost[~goal] = np.inf
                j = int(cost.argmin())
                if not np.isfinite(cost[j]):
                    continue
                way = [j]
                while way[-1] != i:
                    way.append(int(before[way[-1]]))
                P = W[way].copy()
                P[0] = have[cKDTree(have).query(P[0])[1]]
                for _ in range(4):
                    if len(P) > 2:
                        P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
                if len(P) < 2:
                    continue
                T = unit(np.gradient(P, axis=0))
                R = []
                for x, t in zip(P, T):                                 # as thick as the limb is there
                    v = all_[near_old.query_ball_point(x, .11)] - x
                    R.append(np.median(np.linalg.norm(v - (v @ t)[:, None] * t, axis=1)) if len(v) > 5 else .015)
                R = np.minimum.accumulate(np.clip(R, .012, .07))
                use = simplify(P, R, np.full(len(P), .07), [])
                P, R = P[use], R[use]
                _, N, B = frames(P)
                a = np.arange(3) / 3 * 2 * np.pi
                rad = N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]
                V = P[:, None] + rad * R[:, None, None] * 1.15
                l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                uv = np.stack([np.tile(box[0] + (box[2] - box[0]) * np.array([.2, .8, .5]), (len(P), 1)), np.repeat((box[1] + (box[3] - box[1]) * (.55 + .4 * np.minimum(l / 4, 1)))[:, None], 3, 1)], -1)
                col = np.repeat(tint[old.query(P)[1]][:, None], 3, 1)
                col[..., 1] = 0
                i0, i1 = ring_ids(3, True)
                F = [f for r in range(len(P) - 1) for f in (np.stack([r * 3 + i0, r * 3 + i1, r * 3 + 3 + i1], 1), np.stack([r * 3 + i0, r * 3 + 3 + i1, r * 3 + 3 + i0], 1))]
                s.add(V.reshape(-1, 3), rad.reshape(-1, 3), uv.reshape(-1, 2), col.reshape(-1, 4), np.concatenate(F))
                tubes += 1
                w = np.linspace(0, 1, 9)[None, :, None]
                v = (P[:-1, None] * (1 - w) + P[1:, None] * w).reshape(-1, 3)
                have = np.concatenate([have, v])
                goal[[k for near in tree.query_ball_point(v, .1) for k in near]] = True  # the next one may branch off this one
    if not tubes:
        return m, 0
    new = s.mesh()
    end = int(np.argmax(m["col"][:, 1] > 0))                             # the wood lies before the leaves
    wood, n = m["idx"].max(1) < end, len(new["pos"])
    out = {k: np.concatenate([m[k][:end], new[k], m[k][end:]]).astype(m[k].dtype) for k in ("pos", "nrm", "uv", "col")}
    out["idx"] = np.concatenate([m["idx"][wood], new["idx"] + end, m["idx"][~wood] + n]).astype(m["idx"].dtype)
    return {**m, **out}, tubes


def rounder(m, top=2.6, sag=.003, rounds=2):
    """more triangles where the outline of a thick trunk would show corners from a few steps away: long edges between corners whose normals differ
    get a middle that bulges as the normals say (curved PN triangles); below `top` m, where one may stand close. Seams split alike on both sides"""
    m = {k: np.array(v) for k, v in m.items()}
    for _ in range(rounds):
        P, N, F = m["pos"], unit(m["nrm"]), m["idx"]
        _, at = np.unique(np.round(P, 5), axis=0, return_inverse=True)     # corners at one place count as one
        at = at.ravel()
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        d = P[E[:, 1]] - P[E[:, 0]]
        w0, w1 = (d * N[E[:, 0]]).sum(1), -(d * N[E[:, 1]]).sum(1)
        off = -(w0[:, None] * N[E[:, 0]] + w1[:, None] * N[E[:, 1]]) / 8
        q = np.linalg.norm(off, axis=1)
        off *= np.minimum(1, .03 / np.maximum(q, 1e-9))[:, None]
        z = P[E][:, :, 2]
        cut = (q > sag) & (z.min(1) < top) & (z.min(1) > -.12) & (np.linalg.norm(d, axis=1) > .022)
        key = np.sort(at[E], axis=1)
        _, same = np.unique(key[:, 0].astype(np.int64) * (at.max() + 1) + key[:, 1], return_inverse=True)
        same = same.ravel()
        n = np.bincount(same)
        cut = (np.bincount(same, cut) > 0)[same]
        if not cut.any():
            break
        off = np.stack([np.bincount(same, off[:, k]) for k in range(3)], 1)[same] / n[same][:, None]      # the same middle for all who share the edge
        e = np.sort(E, axis=1)
        _, first, mine = np.unique(e[:, 0].astype(np.int64) * len(P) + e[:, 1], return_index=True, return_inverse=True)
        mine = mine.ravel()
        use = np.zeros(len(first), bool)
        use[mine[cut]] = True
        no = np.full(len(first), -1)
        no[use] = len(P) + np.arange(use.sum())
        a, b = E[first[use]].T
        m["pos"] = np.concatenate([P, (P[a] + P[b]) / 2 + off[first[use]]])
        m["nrm"] = np.concatenate([N, unit(N[a] + N[b])])
        for k in ("uv", "col"):
            m[k] = np.concatenate([m[k], (m[k][a] + m[k][b]) / 2])
        if m["col"].shape[1] > 2:
            m["col"][len(P):, 2] = m["col"][a, 2]                            # phase of the limb, not a mean
        T = no[mine].reshape(3, -1).T                                     # middle of the edges 01, 12, 20, or -1
        out = []
        for i in range(8):
            t = np.nonzero(((T >= 0) * [1, 2, 4]).sum(1) == i)[0]
            if not len(t):
                continue
            (x, y, w), (p, r, s) = F[t].T, T[t].T
            for tri in {0: [(x, y, w)], 1: [(x, p, w), (p, y, w)], 2: [(x, y, r), (x, r, w)], 4: [(x, y, s), (y, w, s)], 3: [(p, y, r), (x, p, r), (x, r, w)], 6: [(r, w, s), (x, y, r), (x, r, s)], 5: [(x, p, s), (p, y, w), (p, w, s)],
                        7: [(x, p, s), (p, y, r), (s, r, w), (p, r, s)]}[i]:
                out.append(np.stack(tri, 1))
        m["idx"] = np.concatenate(out)
    return m


def lowest(m):
    """how high above the ground the crown begins, m: a hundredth of the leaves beside the trunk hangs lower"""
    p = np.asarray(m["pos"])
    q = p[(m["col"][:, 1] > 0) & (np.hypot(p[:, 0], p[:, 1]) > .6), 2]
    return round(float(np.percentile(q, 1)), 2) if len(q) else 0.0


def under(*leaves):
    """how high the lowest leaf hangs at up to 2, 3, 4 m from the trunk and beyond (99: none there)"""
    out = [99.0] * 4
    for m in leaves:
        p = np.asarray(m["pos"], float)[np.asarray(m["col"])[:, 1] > 0]
        r = np.hypot(p[:, 0], p[:, 1])
        for i, (a, b) in enumerate(((.5, 2), (2, 3), (3, 4), (4, 99))):
            q = p[(r >= a) & (r < b), 2]
            if len(q):
                out[i] = min(out[i], round(float(q.min()), 2))
    return out


def girth(bark):
    """radius of the wood where it meets the ground, and the trunk's width at 1.3 m (of the thickest stem)"""
    P = bark["pos"]
    r = np.hypot(P[:, 0], P[:, 1])
    lo = (P[:, 2] > -.05) & (P[:, 2] < .06)
    foot = float(np.percentile(r[lo], 99)) if lo.sum() > 8 else 0.0
    e = P[bark["idx"]]
    z = e[..., 2]
    t = np.nonzero((z.min(1) < 1.3) & (z.max(1) > 1.3))[0]                 # where the triangles cross that height
    if not len(t):
        return round(foot, 3), 0.0
    cut = np.full((len(t), 3, 2), np.nan)                                # every triangle leaves a line there, from edge to edge
    for i, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        k = (z[t, a] - 1.3) * (z[t, b] - 1.3) < 0
        f = (1.3 - z[t[k], a]) / (z[t[k], b] - z[t[k], a])
        cut[k, i] = (e[t[k], a] + (e[t[k], b] - e[t[k], a]) * f[:, None])[:, :2]
    real = ~np.isnan(cut[..., 0])
    q, of = cut[real], np.nonzero(real)[0]                               # ends that touch and the two ends of a line hang together
    link = (np.linalg.norm(q[:, None] - q[None], axis=2) < .02) | (of[:, None] == of[None])
    wide, left = 0.0, np.ones(len(q), bool)
    while left.any():                                                    # one stem after the other
        at = np.zeros(len(q), bool)
        at[np.argmax(left)] = True
        while True:
            near = link[at].any(0)
            if (near == at).all():
                break
            at = near
        wide = max(wide, float(np.sqrt(np.prod(np.ptp(q[at], axis=0)))))
        left &= ~at
    return round(foot, 3), round(wide, 3)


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
