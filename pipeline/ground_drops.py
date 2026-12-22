"""Upright walls inside the lots, which the survey's terrain of 1 m shows as ramps of three or four metres.

  python ground_drops.py     # after ground_points.py and ground_surface.py, before the mesh
  -> WORK/ground_drops.pkl (walls), ground_h_{lot,street,road,final}.npy and height.bin with the ground level up to them, ground_changed.npy

The lidar's own points know better than the terrain that the survey made of them: a wall leaves none between its foot and its top, a bank does. Every
steep place is fitted with two levels and a rise of its own width between them (`fit`). Where the narrowest rise fits, places grow into straight pieces
(`grow`), those join into lines, and lines beside a plot's border move onto it. The ground on either side is then read from those points only that can be
seen from there without looking through a wall (`level`), so it runs level up to both faces. ground_mesh.py cuts the lots along the walls, and
ground_walls.py builds them. Also here: decks beside the bay that the survey lets run down to the water (`quays`), and models with a podium of their own.
"""
from __future__ import annotations

import os
from functools import lru_cache

os.environ.setdefault("NUMBA_NUM_THREADS", os.environ.get("SF_PROCS", "12"))

import numba
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

import ground_ways
from common import OUT, WORK
from ground_io import put
from heightfield import NX, NZ, X0, Z0

CURB_H = 0.15
SLOPE = 0.27                   # rise per metre in the terrain of 1 m from which on a step is looked for
REACH, HALF = 3.25, 1.0        # metres across and along the line that a fit looks at
TS = np.arange(-1.5, 1.51, 0.25)
WS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])


@numba.njit(cache=True, fastmath=True)
def solve4(A, b):
    for i in range(4):
        p = A[i, i]
        for j in range(i + 1, 4):
            f = A[j, i] / p
            if f != 0.0:
                for k in range(i, 4):
                    A[j, k] -= f * A[i, k]
                b[j] -= f * b[i]
    for i in range(3, -1, -1):
        for k in range(i + 1, 4):
            b[i] -= A[i, k] * b[k]
        b[i] /= A[i, i]


@numba.njit(parallel=True, cache=True, fastmath=True)
def fit(x, z, nx, nz, lo, hi, cnt, TS, WS, REACH, HALF):
    """For lines through (x, z), in cells of 0.5 m, with the unit vector (nx, nz) uphill: the ground as two levels with slopes of their own and a rise
    of the width w between them. -> (place of the rise along n, smallest w that fits, largest w that fits, lower level, upper level, slopes, cost,
    cost of the best, cells below, cells above)"""
    out = np.zeros((len(x), 11), np.float32)
    H, W = cnt.shape
    r = int(np.ceil(np.hypot(REACH, HALF) * 2))
    for q in numba.prange(len(x)):
        t, y, w = np.empty(600), np.empty(600), np.empty(600)
        m = 0
        i0, k0 = int(round(x[q])), int(round(z[q]))
        for k in range(max(k0 - r, 0), min(k0 + r + 1, H)):
            for i in range(max(i0 - r, 0), min(i0 + r + 1, W)):
                if cnt[k, i] == 0:
                    continue
                dx, dz = (i - x[q]) * 0.5, (k - z[q]) * 0.5
                a, b = dx * nx[q] + dz * nz[q], dx * nz[q] - dz * nx[q]
                if abs(a) > REACH or abs(b) > HALF:
                    continue
                t[m], y[m], w[m] = a, lo[k, i], 0.5
                t[m + 1], y[m + 1], w[m + 1] = a, hi[k, i], 0.5
                m += 2
        out[q, 7] = 9.0
        if m < 12:
            continue
        cost = np.full((len(TS), len(WS)), 9.0)
        par = np.zeros((len(TS), len(WS), 4))
        num = np.zeros((len(TS), len(WS), 2))
        for e in range(len(TS)):
            for g in range(len(WS)):
                a, b = TS[e] - WS[g] / 2, TS[e] + WS[g] / 2
                A, v = np.zeros((4, 4)), np.zeros(4)
                f = np.zeros(4)
                below = above = 0
                for j in range(m):
                    if t[j] <= a:
                        f[0], f[1], f[2], f[3] = 1.0, 0.0, t[j] - a, 0.0
                        if t[j] > a - 1.8:
                            below += 1
                    elif t[j] >= b:
                        f[0], f[1], f[2], f[3] = 0.0, 1.0, 0.0, t[j] - b
                        if t[j] < b + 1.8:
                            above += 1
                    else:
                        c = (t[j] - a) / (b - a)
                        f[0], f[1], f[2], f[3] = 1 - c, c, 0.0, 0.0
                    for c1 in range(4):
                        if f[c1] == 0.0:
                            continue
                        v[c1] += w[j] * f[c1] * y[j]
                        for c2 in range(4):
                            A[c1, c2] += w[j] * f[c1] * f[c2]
                if below < 6 or above < 6:
                    continue
                for c in range(2, 4):
                    A[c, c] += 1.0
                A[0, 0] += 1e-6
                A[1, 1] += 1e-6
                solve4(A, v)
                s = sw = 0.0
                for j in range(m):
                    if t[j] <= a:
                        p = v[0] + v[2] * (t[j] - a)
                    elif t[j] >= b:
                        p = v[1] + v[3] * (t[j] - b)
                    else:
                        c = (t[j] - a) / (b - a)
                        p = v[0] * (1 - c) + v[1] * c
                    s += w[j] * min(abs(y[j] - p), 0.4)
                    sw += w[j]
                cost[e, g] = s / sw
                par[e, g] = v
                num[e, g, 0], num[e, g, 1] = below / 2, above / 2
        best = cost.min()
        if best >= 9.0:
            continue
        lim = best * 1.2 + 0.01
        g0 = g1 = -1
        for g in range(len(WS)):
            if cost[:, g].min() <= lim:
                if g0 < 0:
                    g0 = g
                g1 = g
        e = int(cost[:, g0].argmin())
        out[q, 0], out[q, 1], out[q, 2] = TS[e], WS[g0], WS[g1]
        out[q, 3:7] = par[e, g0]
        out[q, 7], out[q, 8] = cost[e, g0], best
        out[q, 9], out[q, 10] = num[e, g0, 0], num[e, g0, 1]
    return out


def candidates(ok):
    """Cells of the 1 m terrain where it is steepest across a slope: (x, z) in metres, the unit vector uphill, the slope."""
    h = np.load(WORK / "ground_h.npy")
    f = gaussian_filter(h, 0.8)
    gz, gx = np.gradient(f)
    s = np.hypot(gx, gz)
    k, i = np.nonzero(ok & (s > SLOPE))
    m = (k > 1) & (i > 1) & (k < NZ - 2) & (i < NX - 2)
    k, i = k[m], i[m]
    from scipy.ndimage import map_coordinates

    v = s[k, i]
    nx, nz = gx[k, i] / v, gz[k, i] / v
    a = map_coordinates(s, [k + nz, i + nx], order=1)
    b = map_coordinates(s, [k - nz, i - nx], order=1)
    m = (v >= a - 0.02) & (v >= b - 0.02)
    # the direction of the slope a little further round is steadier
    gz, gx = gaussian_filter(gz, 1.0), gaussian_filter(gx, 1.0)
    k, i = k[m], i[m]
    v = np.maximum(np.hypot(gx[k, i], gz[k, i]), 1e-6)
    return i + X0, k + Z0, gx[k, i] / v, gz[k, i] / v, s[k, i]


def points():
    c0 = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    ok = np.asarray(c0) == 0
    x, z, nx, nz, s = candidates(ok)
    lo, hi, n = (np.load(WORK / f"ground05_{k}.npy") for k in ("lo", "hi", "n"))
    r = fit((x - X0) * 2, (z - Z0) * 2, nx, nz, lo, hi, n, TS, WS, REACH, HALF)
    return x, z, nx, nz, s, r


@numba.njit(cache=True)
def grow(p, nrm, J, order, ptr, nbr, ANG, OFF):
    """Straight pieces as they grow from the best points on: number of its piece for each point, -1 none."""
    own = np.full(len(p), -1, np.int64)
    stack = np.empty(len(p), np.int64)
    n = 0
    for s in order:
        if own[s] >= 0:
            continue
        own[s] = n
        stack[0] = s
        m = 1
        sx, sz, sxx, szz, sxz = p[s, 0], p[s, 1], p[s, 0] ** 2, p[s, 1] ** 2, p[s, 0] * p[s, 1]
        nx, nz, sj = nrm[s, 0], nrm[s, 1], J[s]
        a = 0
        while a < m:
            c = stack[a]
            a += 1
            for q in nbr[ptr[c]:ptr[c + 1]]:
                if own[q] >= 0:
                    continue
                l = np.hypot(nx, nz)
                ux, uz = nx / l, nz / l
                if nrm[q, 0] * ux + nrm[q, 1] * uz < ANG:
                    continue
                cx, cz = sx / m, sz / m
                if m > 5:                       # the line through the points is better than the mean of their directions
                    vxx, vzz, vxz = sxx / m - cx * cx, szz / m - cz * cz, sxz / m - cx * cz
                    if vxx + vzz > 0.7:
                        th = 0.5 * np.arctan2(2 * vxz, vxx - vzz)
                        tx, tz = -np.sin(th), np.cos(th)
                        if tx * ux + tz * uz < 0:
                            tx, tz = -tx, -tz
                        ux, uz = tx, tz
                if abs((p[q, 0] - cx) * ux + (p[q, 1] - cz) * uz) > OFF:
                    continue
                if abs(J[q] - sj / m) > 0.5 * max(J[q], sj / m) + 0.3:
                    continue
                own[q] = n
                stack[m] = q
                m += 1
                sx += p[q, 0]
                sz += p[q, 1]
                sxx += p[q, 0] ** 2
                szz += p[q, 1] ** 2
                sxz += p[q, 0] * p[q, 1]
                nx += nrm[q, 0]
                nz += nrm[q, 1]
                sj += J[q]
        n += 1
    return own, n


def pieces():
    """Straight pieces of wall: arrays a, b (ends, the upper ground on the left of a -> b), J (rise), sure (share of its points that can't be a bank), n"""
    from scipy.spatial import cKDTree

    D = np.load(WORK / "ground_drops_raw.npz")
    x, z, nx, nz, r = (D[k].astype(float) for k in ("x", "z", "nx", "nz", "r"))
    t0, w0, w1, L, U, _, _, c, _, nl, nu = r.T
    J = U - L
    ok = (c < 0.2) & (nl >= 3) & (nu >= 3) & (J > 0.45) & (J / (w0 + 0.3) > 1.1)
    sure = J / (w1 + 0.3) > 1.1
    k = np.nonzero(ok)[0]
    p, nrm, J, sure = np.column_stack([x + nx * t0 - X0, z + nz * t0 - Z0])[k], np.column_stack([nx, nz])[k], J[k], sure[k]
    pr = cKDTree(p).query_pairs(1.45, output_type="ndarray")
    pr = np.concatenate([pr, pr[:, ::-1]])
    pr = pr[np.lexsort((np.hypot(*(p[pr[:, 0]] - p[pr[:, 1]]).T), pr[:, 0]))]
    ptr = np.searchsorted(pr[:, 0], np.arange(len(p) + 1))
    order = np.argsort(-(sure * 10 + np.minimum(J, 3)), kind="stable")
    own, n = grow(p, nrm, J, order, ptr, pr[:, 1], np.cos(np.radians(24)), 0.42)
    m = np.bincount(own, minlength=n)
    c = np.column_stack([np.bincount(own, p[:, i], n) for i in (0, 1)]) / m[:, None]
    d = p - c[own]
    xx, zz, xz = (np.bincount(own, v, n) / m for v in (d[:, 0] ** 2, d[:, 1] ** 2, d[:, 0] * d[:, 1]))
    th = 0.5 * np.arctan2(2 * xz, xx - zz)
    e = np.column_stack([np.cos(th), np.sin(th)])
    up = np.column_stack([np.bincount(own, nrm[:, i], n) for i in (0, 1)])
    few = xx + zz < 0.3
    e[few] = np.column_stack([up[few, 1], -up[few, 0]]) / np.maximum(np.hypot(*up[few].T), 1e-9)[:, None]
    e[-e[:, 1] * up[:, 0] + e[:, 0] * up[:, 1] < 0] *= -1             # the left of e is uphill
    s = (d * e[own]).sum(1)
    s0, s1 = np.full(n, 1e9), np.full(n, -1e9)
    np.minimum.at(s0, own, s)
    np.maximum.at(s1, own, s)
    jm = np.bincount(own, J, n) / m
    return dict(a=c + e * s0[:, None] + [X0, Z0], b=c + e * s1[:, None] + [X0, Z0], J=jm, sure=np.bincount(own, sure, n) / m, n=m,
                rms=np.sqrt(np.maximum(np.bincount(own, (d[:, 0] * -e[own, 1] + d[:, 1] * e[own, 0]) ** 2, n) / m, 0)))


def parcel_lines():
    """The plots' borders as long straight lines (n, 4), each once."""
    import shapely

    from ground_curbs import parcels

    G = list({g.wkb: g for g, _ in parcels()}.values())
    seg = []
    for g in G:
        for p in shapely.get_parts(g):
            for r in (p.exterior, *p.interiors):
                c = np.round(np.asarray(r.coords), 2)
                seg.append(np.concatenate([c[:-1], c[1:]], 1))
    seg = np.concatenate(seg)
    f = (seg[:, 0] > seg[:, 2]) | ((seg[:, 0] == seg[:, 2]) & (seg[:, 1] > seg[:, 3]))
    seg[f] = seg[f][:, [2, 3, 0, 1]]
    seg = np.unique(seg, axis=0)
    ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    seg, ln = seg[ln > 0.3], ln[ln > 0.3]
    # what lies on one line and touches or overlaps is one: direction within a degree, offset within 0.25 m
    seg = seg[np.argsort(-ln[ln > 0.3], kind="stable")]
    return merge(seg, 0.6, np.radians(1.5), 0.25)[0]


@numba.njit(cache=True)
def _merge(seg, wt, val, cell, CW, H, gap, ang, off):
    """Greedy: every line takes up those that go on along it. seg is changed in place; returns who went into whom. `cell`: buckets of ends."""
    n = len(seg)
    into = np.arange(n)
    for turn in range(6):
        changed = 0
        # buckets of the ends
        key = np.empty(2 * n, np.int64)
        for i in range(n):
            for e in range(2):
                key[2 * i + e] = int(seg[i, 2 * e + 1] / cell) * CW + int(seg[i, 2 * e] / cell) if into[i] == i else -1
        order = np.argsort(key)
        ks = key[order]
        for i in range(n):
            if into[i] != i:
                continue
            again = True
            while again:
                again = False
                dx, dz = seg[i, 2] - seg[i, 0], seg[i, 3] - seg[i, 1]
                l = np.hypot(dx, dz)
                dx, dz = dx / l, dz / l
                for e in range(2):
                    ex, ez = seg[i, 2 * e], seg[i, 2 * e + 1]
                    cx, cz = int(ex / cell), int(ez / cell)
                    for a in range(cz - 1, cz + 2):
                        for b in range(cx - 1, cx + 2):
                            q = np.searchsorted(ks, a * CW + b)
                            while q < 2 * n and ks[q] == a * CW + b:
                                j = order[q] // 2
                                q += 1
                                if j == i or into[j] != j:
                                    continue
                                fx, fz = seg[j, 2] - seg[j, 0], seg[j, 3] - seg[j, 1]
                                m = np.hypot(fx, fz)
                                c = (fx * dx + fz * dz) / m
                                if (abs(c) if val[i] < 0 else c) < np.cos(ang if min(l, m) > 1.5 else ang * 1.8):
                                    continue
                                s0 = (seg[j, 0] - seg[i, 0]) * dx + (seg[j, 1] - seg[i, 1]) * dz
                                s1 = (seg[j, 2] - seg[i, 0]) * dx + (seg[j, 3] - seg[i, 1]) * dz
                                o0 = (seg[j, 1] - seg[i, 1]) * dx - (seg[j, 0] - seg[i, 0]) * dz
                                o1 = (seg[j, 3] - seg[i, 1]) * dx - (seg[j, 2] - seg[i, 0]) * dz
                                if s0 > s1:
                                    s0, s1, o0, o1 = s1, s0, o1, o0
                                if s0 > l + gap or s1 < -gap or abs(o0) > off or abs(o1) > off:
                                    continue
                                if val[i] >= 0 and abs(val[i] - val[j]) > 0.35 * max(val[i], val[j]) + 0.3:
                                    continue
                                # the new line: through the weighted middle, its direction from both
                                w0, w1 = wt[i], wt[j]
                                lo, hi = min(0.0, s0), max(l, s1)
                                if val[i] < 0:
                                    nx0, nz0, nx1, nz1 = seg[i, 0] + dx * lo, seg[i, 1] + dz * lo, seg[i, 0] + dx * hi, seg[i, 1] + dz * hi
                                else:
                                    o = (o0 + o1) / 2 * w1 / (w0 + w1)
                                    g = c if c > 0 else -c
                                    ux, uz = dx * w0 * l + fx / m * np.sign(c) * w1 * m, dz * w0 * l + fz / m * np.sign(c) * w1 * m
                                    mx, mz = seg[i, 0] + dx * (lo + hi) / 2 - dz * o, seg[i, 1] + dz * (lo + hi) / 2 + dx * o
                                    # two pieces in one row say more by where they lie than by how they are turned
                                    ox, oz = (seg[j, 0] + seg[j, 2] - seg[i, 0] - seg[i, 2]) / 2, (seg[j, 1] + seg[j, 3] - seg[i, 1] - seg[i, 3]) / 2
                                    if ox * dx + oz * dz < 0:
                                        ox, oz = -ox, -oz
                                    ux, uz = ux + ox * min(w0, w1) * 2, uz + oz * min(w0, w1) * 2
                                    v = np.hypot(ux, uz)
                                    ux, uz = ux / v, uz / v
                                    h = (hi - lo) / 2
                                    nx0, nz0, nx1, nz1 = mx - ux * h, mz - uz * h, mx + ux * h, mz + uz * h
                                    val[i] = (val[i] * w0 + val[j] * w1) / (w0 + w1)
                                seg[i, 0], seg[i, 1], seg[i, 2], seg[i, 3] = nx0, nz0, nx1, nz1
                                wt[i] += wt[j]
                                into[j] = i
                                changed += 1
                                again = True
                                break
                            if again:
                                break
                        if again:
                            break
                    if again:
                        break
        if changed == 0:
            break
    return into


def merge(seg, gap, ang, off, wt=None, val=None):
    o = np.array([X0 - 100, Z0 - 100, X0 - 100, Z0 - 100])
    seg = np.array(seg, float) - o
    wt = np.ones(len(seg)) if wt is None else np.array(wt, float)
    val = np.full(len(seg), -1.0) if val is None else np.array(val, float)
    into = _merge(seg, wt, val, max(gap * 1.5, 1.0), 1 << 20, 0, gap, ang, off)
    k = into == np.arange(len(seg))
    return seg[k] + o, wt[k], val[k], into


STEP = 0.5


def probe(seg, more, lidar):
    """The fit along lines, `more` metres beyond their ends: a list of dicts per line."""
    a, b = seg[:, :2], seg[:, 2:]
    l = np.hypot(*(b - a).T)
    e = (b - a) / l[:, None]
    m = np.maximum(np.rint((l + 2 * more) / STEP).astype(int), 2) + 1
    own = np.repeat(np.arange(len(seg)), m)
    at = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
    s = -more + at * ((l + 2 * more) / (m - 1))[own]
    p = a[own] + e[own] * s[:, None]
    n = np.column_stack([-e[:, 1], e[:, 0]])[own]
    r = fit((p[:, 0] - X0) * 2, (p[:, 1] - Z0) * 2, n[:, 0], n[:, 1], *lidar, TS, WS, REACH, HALF)
    return own, s, p, r


def spans(good, bad, gap, least):
    """Runs of `good`, over gaps of up to `gap` samples with hardly a `bad` one: [(from, to)]"""
    d = np.diff(np.concatenate([[0], good.astype(int), [0]]))
    out = []
    for u, v in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        if out and u - out[-1][1] <= gap and bad[out[-1][1]:u].sum() <= 0.15 * (u - out[-1][1]):
            out[-1][1] = v
        else:
            out.append([u, v])
    return [(u, v) for u, v in out if v - u >= least]


def walls_on(seg, more, lidar, side, kind):
    """Where along the lines there is a wall: [dict(a, b, J, L, U, sure, ...)]. side: how far the rise may lie beside the line."""
    from scipy.ndimage import median_filter

    own, s, p, r = probe(seg, more, lidar)
    t0, w0, w1, L, U, sL, sU, c, _, nl, nu = r.T
    J = U - L
    fit_ = (c < 0.22) & (nl >= 3) & (nu >= 3)
    good = fit_ & (J > 0.4) & (J / (w0 + 0.3) > 1.05) & (np.abs(t0) <= side) & (np.abs(sL) < 0.6) & (np.abs(sU) < 0.6)
    bad = fit_ & ((J < 0.25) | (J / (w1 + 0.3) < 0.8) & (J / (w0 + 0.3) < 0.9))
    sure = J / (w1 + 0.3) > 1.1
    cut = np.nonzero(np.diff(own))[0] + 1
    e = (seg[:, 2:] - seg[:, :2]) / np.hypot(*(seg[:, 2:] - seg[:, :2]).T)[:, None]
    out = []
    for k, m in zip(own[np.r_[0, cut]], np.split(np.arange(len(own)), cut)):
        for u, v in spans(good[m], bad[m], 14 if kind == "plot" else 7, 4):
            q = m[u:v]
            g = q[good[q]]
            if len(g) < 0.5 * len(q):
                continue
            n = np.array([-e[k, 1], e[k, 0]])
            off = float(np.median(t0[g]))
            out.append(dict(a=p[q[0]] + n * off, b=p[q[-1]] + n * off, off=off, J=float(np.median(J[g])), sure=float(sure[g].mean()), line=int(k), kind=kind,
                            share=len(g) / len(q), w=float(np.median(w0[g])), cost=float(np.median(c[g])), sL=float(np.median(sL[g])), sU=float(np.median(sU[g]))))
    return out


def find(seg, par, log=print):
    """Walls along the plots' borders and along the free pieces `seg`."""
    import shapely

    lidar = [np.load(WORK / f"ground05_{k}.npy") for k in ("lo", "hi", "n")]
    ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    # the plots' borders first: which of them has pieces beside it, and on which side the upper ground lies
    geo = shapely.linestrings(par.reshape(-1, 2, 2))
    tree = shapely.STRtree(geo)
    e = (seg[:, 2:] - seg[:, :2]) / ln[:, None]
    f = (par[:, 2:] - par[:, :2]) / np.hypot(*(par[:, 2:] - par[:, :2]).T)[:, None]
    mid = (seg[:, :2] + seg[:, 2:]) / 2
    a, b = tree.query(shapely.points(mid), predicate="dwithin", distance=1.0)
    c = (e[a] * f[b]).sum(1)
    turn = np.degrees(np.arccos(np.clip(np.abs(c), 0, 1)))
    ok = turn < np.where(ln[a] > 3, 7, 14)
    sup = np.zeros((len(par), 2))
    np.add.at(sup, (b[ok], (c[ok] < 0).astype(int)), ln[a[ok]])
    lines = np.concatenate([par[sup[:, 0] > 1.2], par[sup[:, 1] > 1.2][:, [2, 3, 0, 1]]])
    W = walls_on(lines, 0.0, lidar, 1.0, "plot")
    log(len(lines), "borders of plots with steps beside them ->", len(W), "walls", f"{sum(np.hypot(*(w['b'] - w['a'])) for w in W) / 1000:.1f} km")
    V = walls_on(seg[ln > 1.4], 2.5, lidar, 0.8, "free")
    log((ln > 1.4).sum(), "free pieces ->", len(V), "walls", f"{sum(np.hypot(*(w['b'] - w['a'])) for w in V) / 1000:.1f} km")
    return W, V


def masks():
    """Where no wall is drawn, on a grid of half metres over the terrain: 1 a house, 2 a front yard (planes of ground_yards.py), 4 no lot, 8 public stairs"""
    import pickle

    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from scipy.ndimage import distance_transform_edt

    from ground_curbs import buildings
    import ground_levels as gl

    T = Affine(0.5, 0, X0 - 0.25, 0, 0.5, Z0 - 0.25)
    sh = (2 * NZ - 1, 2 * NX - 1)
    ras = lambda G: rasterize([(g, 1) for g in G], sh, transform=T, dtype=np.uint8) if len(G) else np.zeros(sh, np.uint8)
    m = ras([q for g, _ in buildings() for q in [g.buffer(-0.2)] if not q.is_empty])
    m |= 2 * ras([f["poly"] for f in pickle.load(open(WORK / "ground_yards.pkl", "rb"))["faces"]])
    cls = np.load(WORK / "ground_class0.npy")
    c = np.isin(cls, (0, 5)).repeat(2, 0).repeat(2, 1)[1:, 1:]                       # a cell of 1 m reaches from half a metre before its place to half behind
    zone = ras([gl.zones_union().buffer(14)])
    m |= 4 * ((~c) | (zone > 0)).astype(np.uint8)
    m |= 8 * ras(stairways())
    return m


@lru_cache(1)
def stairways():
    """Where the public stairs run, with room for their cheeks: a wall has an opening there."""
    import ground_extras as gx

    return [g.buffer(gx.width(t) / 2 + 0.35, cap_style="flat") for g, t in gx.lines()]


def samples(w, step=STEP):
    l = np.hypot(*(w["b"] - w["a"]))
    n = max(int(np.ceil(l / step)), 2)
    return w["a"] + (w["b"] - w["a"]) * (np.linspace(0, 1, n + 1)[:, None])


def pick(W, V, log=print):
    """Each wall once: the best first, of the others what is not beside one that is there."""
    import pickle

    from scipy.spatial import cKDTree

    C = W + V
    for w in C:
        w["len"] = float(np.hypot(*(w["b"] - w["a"])))
        w["rank"] = w["len"] * (0.5 + w["sure"]) * w["share"] * (1.6 if w["kind"] == "plot" else 1.0) / (0.05 + w["cost"])
    C.sort(key=lambda w: -w["rank"])
    # the walls beside the sidewalks stand already
    R = pickle.load(open(WORK / "ground_walls.pkl", "rb"))
    old = np.concatenate([r["fp"] for r in R])
    d = np.concatenate([np.gradient(r["fp"], axis=0) for r in R])
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    tree = cKDTree(old)
    M = masks()
    grid, out, lost = {}, [], dict(short=0, twice=0, there=0, mask=0)
    for w in C:
        p = samples(w)
        e = (w["b"] - w["a"]) / max(w["len"], 1e-9)
        k, i = np.rint((p[:, 1] - Z0) * 2).astype(int), np.rint((p[:, 0] - X0) * 2).astype(int)
        ok = M[k, i] == 0
        lost["mask"] += (~ok).sum()
        near, j = tree.query(p, distance_upper_bound=3.2)
        hit = np.isfinite(near)
        ok[hit] &= ~(np.abs(d[j[hit]] @ e) > 0.9)
        lost["there"] += hit.sum()
        for q in np.nonzero(ok)[0]:
            a, b = int(p[q, 0] // 1), int(p[q, 1] // 1)
            for u in range(a - 1, a + 2):
                for v in range(b - 1, b + 2):
                    for x, z, ex, ez in grid.get((u, v), ()):
                        r = p[q, 0] - x, p[q, 1] - z
                        c = abs(ex * e[0] + ez * e[1])
                        if c > 0.8 and abs(r[1] * ex - r[0] * ez) < 0.95 and abs(r[0] * ex + r[1] * ez) < 0.6 or c <= 0.8 and r[0] ** 2 + r[1] ** 2 < 0.09:
                            ok[q] = False
        # a gap of a sample or two is one of the reckoning
        for a, b in spans(ok, np.zeros(len(ok), bool), 2, 4):
            l = (b - 1 - a) * w["len"] / (len(p) - 1)
            if l < (1.9 if w["J"] > 0.7 else 2.9):
                lost["short"] += 1
                continue
            if not (w["sure"] > 0.25 or w["kind"] == "plot" or l >= 3.9 and w["cost"] < 0.09):
                lost["twice"] += 1
                continue
            for q in range(a, b):
                grid.setdefault((int(p[q, 0] // 1), int(p[q, 1] // 1)), []).append((p[q, 0], p[q, 1], e[0], e[1]))
            out.append({**w, "a": p[a], "b": p[b - 1], "len": l})
    log(len(out), "walls", f"{sum(w['len'] for w in out) / 1000:.1f} km", lost)
    return out


def lots():
    """The open ground of the lots as one shape: no streets, no paving, no front yards."""
    import pickle

    import shapely

    from ground_mesh import LOTS

    F = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    g = [f[2] for f, l in zip(F["faces"], F["level"]) if f[3] in LOTS and f[5] > -10 and not l]
    return g


def beside_walk(W, log=print):
    """Walls that run along the sidewalk stand just inside the lot, or paving would lie on both sides of them."""
    import shapely

    F = lots()
    tree = shapely.STRtree(F)
    P = [w["a"] + (w["b"] - w["a"]) * t for w in W for t in (0.1, 0.3, 0.5, 0.7, 0.9)]
    N = np.repeat([[-(w["b"] - w["a"])[1] / w["len"], (w["b"] - w["a"])[0] / w["len"]] for w in W], 5, 0)
    T = np.arange(-0.9, 0.91, 0.06)                       # where across the line the lot is
    q = (np.array(P)[:, None] + N[:, None] * T[None, :, None]).reshape(-1, 2)
    a = tree.query(shapely.points(q), predicate="intersects")[0]
    on = np.zeros(len(q), bool)
    on[a] = True
    on = on.reshape(len(W), 5, len(T))
    n = 0
    for k, w in enumerate(W):
        edge = []
        for r in on[k]:
            if r.all() or not r.any() or np.abs(np.diff(r.astype(int))).sum() != 1:
                break
            i = int(np.nonzero(np.diff(r.astype(int)))[0][0])
            edge.append((T[i] + 0.03, 1 if r[-1] else -1))         # the lot begins at this place and lies on that side
        if len(edge) < 5 or len({e[1] for e in edge}) > 1 or np.ptp([e[0] for e in edge]) > 0.35:
            continue
        x, side = np.median([e[0] for e in edge]), edge[0][1]
        if x * side > -0.09:                                       # hardly inside, or outside
            m = N[5 * k] * (x + side * 0.1)
            w["a"], w["b"] = w["a"] + m, w["b"] + m
            n += 1
    log(n, "walls moved to just inside the lot")


def cross(a, u, b, v):
    """Where the line through a along u meets the one through b along v: metres along each, or None."""
    det = u[0] * -v[1] + u[1] * v[0]
    if abs(det) < 0.3:
        return None
    d = b - a
    return (d[0] * -v[1] + d[1] * v[0]) / det, (u[0] * d[1] - u[1] * d[0]) / det


def join(W, log=print, wide=False):
    """Corners closed, ends taken on to the next wall, house or street. wide: pieces of one line are a metre apart at most and may differ in height."""
    import pickle

    import shapely

    n = dict(corner=0, line=0, wall=0, house=0, street=0, free=0)
    beside_walk(W, log)
    E = np.array([[w["a"], w["b"]] for w in W])
    D = (E[:, 1] - E[:, 0]) / np.hypot(*(E[:, 1] - E[:, 0]).T)[:, None]
    J = np.array([w["J"] for w in W])
    fast = np.zeros((len(W), 2), bool)
    ends = E.reshape(-1, 2)
    from scipy.spatial import cKDTree

    way = shapely.STRtree(stairways())
    free = lambda p, q: not len(way.query(shapely.LineString([p, q]), predicate="intersects"))
    pr = cKDTree(ends).query_pairs(3.0, output_type="ndarray")
    d = np.hypot(*(ends[pr[:, 0]] - ends[pr[:, 1]]).T)
    for i, j in pr[np.argsort(d)]:
        a, b, ea, eb = i // 2, j // 2, i % 2, j % 2
        if a == b or fast[a, ea] or fast[b, eb] or not free(E[a, ea], E[b, eb]):
            continue
        ua, ub = D[a] * (1 if ea else -1), D[b] * (1 if eb else -1)               # outwards
        c, gap = float(ua @ ub), E[b, eb] - E[a, ea]
        if ea != eb and c < -0.9:                                                  # one goes on as the other
            if abs(gap[0] * ua[1] - gap[1] * ua[0]) < (1.0 if wide else 0.75) and np.hypot(*gap) < 2.4 and abs(J[a] - J[b]) < (1.0 if wide else 0.5) + (0.5 if wide else 0.3) * max(J[a], J[b]):
                E[a, ea] = E[b, eb] = (E[a, ea] + E[b, eb]) / 2
                fast[a, ea] = fast[b, eb] = True
                n["line"] += 1
            continue
        q = cross(E[a, ea], ua, E[b, eb], ub)
        if q and -1.6 < q[0] < 2.2 and -1.6 < q[1] < 2.2:
            E[a, ea] = E[b, eb] = E[a, ea] + ua * q[0]
            fast[a, ea] = fast[b, eb] = True
            n["corner"] += 1
    line = shapely.linestrings(E)
    tree = shapely.STRtree(line)
    H = list({g.wkb: g for a, _ in pickle.load(open(WORK / "ground_houses.pkl", "rb")).values() for g in a}.values())
    ht = shapely.STRtree(H)
    F = lots()
    ft = shapely.STRtree(F)
    for a in range(len(W)):
        for e in (0, 1):
            if fast[a, e]:
                continue
            u = D[a] * (1 if e else -1)
            p = E[a, e].copy()
            ray = shapely.LineString([p - u * 0.8, p + u * 2.2])
            if not free(p, p + u * 2.2):
                continue
            # the next wall across the way
            best = None
            for b in tree.query(ray, predicate="intersects"):
                if b == a:
                    continue
                q = cross(p, u, E[b, 0], D[b])
                if q and (best is None or q[0] < best):
                    best = q[0]
            if best is not None:
                E[a, e] = p + u * best
                fast[a, e] = True
                n["wall"] += 1
                continue
            k = ht.query(ray, predicate="intersects")
            if len(k):
                t = min(ray.intersection(H[i]).distance(shapely.Point(p - u * 0.8)) for i in k) - 0.8
                E[a, e] = p + u * (t + 0.15)
                fast[a, e] = True
                n["house"] += 1
                continue
            out = ray.difference(shapely.union_all([F[i] for i in ft.query(ray, predicate="intersects")]).buffer(0.02))
            if not out.is_empty:
                t = out.distance(shapely.Point(p - u * 0.8)) - 0.8
                E[a, e] = p + u * t
                fast[a, e] = True
                n["street"] += 1
                continue
            n["free"] += 1
    out = []
    for a, w in enumerate(W):
        l = float(np.hypot(*(E[a, 1] - E[a, 0])))
        if l > 1.2 and (E[a, 1] - E[a, 0]) @ D[a] > 0:
            loose = 2 - int(fast[a].sum())
            lean = (w["sL"] + w["sU"]) / 2                  # on a hillside that falls by itself a short step says little
            if l < (4.0 if loose == 2 else 2.4 if loose else 0) and w["J"] < 1.6 or lean > 0.3 and l < 8 and w["kind"] == "free" and w["J"] < 1.2 + 2 * lean:
                n["alone"] = n.get("alone", 0) + 1
                continue
            out.append({**w, "a": E[a, 0], "b": E[a, 1], "len": l, "tied": tuple(fast[a])})
    log("ends", n)
    log(len(out), "walls", f"{sum(w['len'] for w in out) / 1000:.1f} km")
    return out


def onward(W, log=print):
    """Ends that hang free go on as long as the terrain has its ramp there: the lidar shows a wall in pieces, between bushes and sheds. It stops where
    another wall, a house, the paving or a stair comes, or where the ramp is no steeper than the ground around."""
    from ground_yards import bil

    h = np.load(WORK / "ground_h_lot0.npy", mmap_mode="r")
    M, wild = masks(), np.load(WORK / "wild.npy", mmap_mode="r")
    grid, ends = {}, []
    put_ = lambda p, e, k: grid.setdefault((int(p[0] // 1), int(p[1] // 1)), []).append((p[0], p[1], e[0], e[1], k))
    for k, w in enumerate(W):
        u = (w["b"] - w["a"]) / w["len"]
        for p in samples(w):
            put_(p, u, k)
        ends += [(k, e, w["b"] if e else w["a"], u if e else -u, np.array([-u[1], u[0]])) for e in (0, 1) if not w["tied"][e]]
    S = np.arange(1, 29) * 0.5
    P, U, N = (np.array([q[c] for q in ends]) for c in (2, 3, 4))
    J = np.array([W[q[0]]["J"] for q in ends])
    A = P[:, None] + U[:, None] * S[None, :, None]
    y = [bil(h, (A + N[:, None] * o).reshape(-1, 2)).reshape(A.shape[:2]) for o in (-4, -2, 2, 4)]
    ramp = (y[2] - y[1]) - np.abs(y[3] - y[2] + y[1] - y[0]) > np.clip(0.3 * J, 0.3, 0.6)[:, None]
    k5, i5 = np.rint((A[..., 1] - Z0) * 2).astype(int), np.rint((A[..., 0] - X0) * 2).astype(int)
    free = (M[k5, i5] == 0) & (np.asarray(wild)[k5 // 2, i5 // 2] == 0)
    long, many = 0.0, 0
    for q in np.argsort(-J, kind="stable"):
        k, e, p, u, _ = ends[q]
        last, miss = 0, 0
        for s in range(len(S)):
            if not free[q, s]:
                break
            x, z = A[q, s]
            c = int(x // 1), int(z // 1)
            hit = False
            for a in range(c[0] - 1, c[0] + 2):
                for b in range(c[1] - 1, c[1] + 2):
                    for gx, gz, ex, ez, o in grid.get((a, b), ()):
                        if o != k:
                            r = x - gx, z - gz
                            v = abs(ex * u[0] + ez * u[1])
                            hit |= abs(r[1] * ex - r[0] * ez) < 0.95 and abs(r[0] * ex + r[1] * ez) < 0.6 if v > 0.8 else r[0] ** 2 + r[1] ** 2 < 0.16
            if hit:
                last = s + 1 if miss == 0 else last
                break
            miss = 0 if ramp[q, s] else miss + 1
            if miss > 2:
                break
            if not miss:
                last = s + 1
        if last < 2:
            continue
        for s in range(last):
            put_(A[q, s], u, k)
        end = p + u * S[last - 1]
        W[k] = {**W[k], "b" if e else "a": end}
        W[k]["len"] = float(np.hypot(*(W[k]["b"] - W[k]["a"])))
        long, many = long + S[last - 1], many + 1
    log(f"{many} of {len(ends)} free ends go on along the ramp, {long / 1000:.1f} km")
    return W


def wings(W, log=print):
    """At an end that stays free both levels meet: the wall sinks into the slope that is there. w["g"]: 0 at such an end, 1 where the wall is whole.
    What is hardly longer than high and free on both sides is left out."""
    import pickle

    import shapely

    from ground_yards import bil

    h = np.load(WORK / "ground_h_lot0.npy", mmap_mode="r")
    line = shapely.linestrings([[w["a"], w["b"]] for w in W])
    tree = shapely.STRtree(line)
    H = shapely.STRtree(list({g.wkb: g for a, _ in pickle.load(open(WORK / "ground_houses.pkl", "rb")).values() for g in a}.values()))
    free = np.array([[not w["tied"][0], not w["tied"][1]] for w in W])
    for e in (0, 1):
        q = shapely.points([w["b"] if e else w["a"] for w in W])
        a, b = tree.query(q, predicate="dwithin", distance=0.7)
        free[a[a != b], e] = False
        free[H.query(q, predicate="dwithin", distance=0.7)[0], e] = False
    n, out = 0, []
    for w, fr in zip(W, free):
        p, J = w["p"], w["hi"] - w["lo"]
        if fr.all() and w["len"] < max(3.0, 1.7 * J.max()):
            continue
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        g = np.ones(len(p))
        for e, d in ((0, s), (1, s[-1] - s)):
            j = J[-1 if e else 0]
            if fr[e] and j > 0.3:
                g = np.minimum(g, ease(d / np.clip(1.3 * j, 0.9, max(0.9, min(4.0, 0.45 * s[-1])))))
                n += 1
        w["g"] = g
        if g.min() < 1:
            y = np.clip(bil(h, p) + CURB_H, w["lo"], w["hi"])
            w["hi"], w["lo"] = y + (w["hi"] - y) * g, y + (w["lo"] - y) * g
        out.append(w)
    log(f"{n} free ends sink into the slope, {len(W) - len(out)} short pieces left out")
    return out


# ---- heights -------------------------------------------------------------------------------------------------------

CELL = 4.0                     # buckets of the walls, metres
FULL, FADE = 2.2, 3.6          # metres from a wall: the ground as the points say to here, the terrain as before from there on


@numba.njit(cache=True)
def _buckets(seg, more, cell, CW, CH_):
    """The walls (n, 4) near every bucket, as ptr and list."""
    for turn in range(2):
        if turn == 0:
            cnt = np.zeros(CW * CH_ + 1, np.int64)
        else:
            ptr = np.zeros(CW * CH_ + 1, np.int64)
            for q in range(CW * CH_):
                ptr[q + 1] = ptr[q] + cnt[q]
            at, lst = ptr.copy(), np.empty(ptr[-1], np.int64)
        for i in range(len(seg)):
            x0, x1 = min(seg[i, 0], seg[i, 2]) - more, max(seg[i, 0], seg[i, 2]) + more
            z0, z1 = min(seg[i, 1], seg[i, 3]) - more, max(seg[i, 1], seg[i, 3]) + more
            for b in range(max(int(z0 / cell), 0), min(int(z1 / cell) + 1, CH_)):
                for a in range(max(int(x0 / cell), 0), min(int(x1 / cell) + 1, CW)):
                    # the bucket's middle against the line: only what comes near
                    mx, mz = (a + 0.5) * cell, (b + 0.5) * cell
                    dx, dz = seg[i, 2] - seg[i, 0], seg[i, 3] - seg[i, 1]
                    t = ((mx - seg[i, 0]) * dx + (mz - seg[i, 1]) * dz) / max(dx * dx + dz * dz, 1e-9)
                    t = min(max(t, 0.0), 1.0)
                    if np.hypot(seg[i, 0] + dx * t - mx, seg[i, 1] + dz * t - mz) > more + cell * 0.71:
                        continue
                    if turn == 0:
                        cnt[b * CW + a] += 1
                    else:
                        lst[at[b * CW + a]] = i
                        at[b * CW + a] += 1
    return ptr, lst


def buckets(seg):
    o = np.array([X0, Z0, X0, Z0])
    CW, CH_ = int(NX / CELL) + 2, int(NZ / CELL) + 2
    return _buckets(np.asarray(seg, float) - o, FADE + 0.5, CELL, CW, CH_)


@numba.njit(cache=True)
def _level(x, z, seg, near, lo, hi, cnt, close, scale, R, SIG):
    """The ground at the points (metres from the grid's corner) as the cells around say that can be seen from there, past no wall.
    cells: lo, hi, cnt on a grid of `scale` cells to the metre; close: cells that a wall runs through. -> (height, how much says so)"""
    H, W = cnt.shape
    r = int(np.ceil(R * scale))
    i0, k0 = int(round(x * scale)), int(round(z * scale))
    t = np.empty((4 * r * r + 8 * r + 4, 4))
    m = 0
    for k in range(max(k0 - r, 0), min(k0 + r + 1, H)):
        for i in range(max(i0 - r, 0), min(i0 + r + 1, W)):
            if cnt[k, i] == 0 or close[k, i]:
                continue
            cx, cz = i / scale, k / scale
            dx, dz = cx - x, cz - z
            d = dx * dx + dz * dz
            if d > R * R:
                continue
            see = True
            for w in near:
                ax, az = seg[w, 0], seg[w, 1]
                ex, ez = seg[w, 2] - ax, seg[w, 3] - az
                det = dx * -ez + dz * ex
                if abs(det) < 1e-9:
                    continue
                fx, fz = ax - x, az - z
                s = (fx * -ez + fz * ex) / det
                u = (dx * fz - dz * fx) / det
                if 0.0 < s < 1.0 and -0.001 <= u <= 1.001:
                    see = False
                    break
            if not see:
                continue
            a, c = lo[k, i], hi[k, i]
            t[m, 0], t[m, 1], t[m, 2], t[m, 3] = dx, dz, (a + c) / 2 if c - a < 0.25 else a + 0.05, np.exp(-d / (2 * SIG * SIG))
            m += 1
    if m < 4:
        return np.nan, 0.0, 0.0, 0.0
    v0 = v1 = v2 = 0.0
    for turn in range(3):
        s00 = s01 = s02 = s11 = s12 = s22 = r0 = r1 = r2 = 0.0
        for j in range(m):
            w = t[j, 3]
            if turn > 0:
                e = (t[j, 2] - v0 - v1 * t[j, 0] - v2 * t[j, 1]) / 0.12
                w /= (1 + e * e) ** 1.5
            s00 += w
            s01 += w * t[j, 0]
            s02 += w * t[j, 1]
            s11 += w * t[j, 0] ** 2
            s12 += w * t[j, 0] * t[j, 1]
            s22 += w * t[j, 1] ** 2
            r0 += w * t[j, 2]
            r1 += w * t[j, 0] * t[j, 2]
            r2 += w * t[j, 1] * t[j, 2]
        s11 += 0.35 * s00
        s22 += 0.35 * s00
        # the slopes against 0, the height free
        m0 = r0 / s00
        a11, a12, a22 = s11 - s01 * s01 / s00, s12 - s01 * s02 / s00, s22 - s02 * s02 / s00
        b1, b2 = r1 - s01 * m0, r2 - s02 * m0
        det = a11 * a22 - a12 * a12
        v1, v2 = (b1 * a22 - b2 * a12) / det, (a11 * b2 - a12 * b1) / det
        v0 = m0 - (v1 * s01 + v2 * s02) / s00
    y0, y1 = 1e9, -1e9
    for j in range(m):
        if t[j, 3] > 0.05:
            y0, y1 = min(y0, t[j, 2]), max(y1, t[j, 2])
    return (min(max(v0, y0 - 0.15), y1 + 0.15) if y1 > -1e8 else v0), s00, v1, v2


@numba.njit(parallel=True, cache=True)
def level(px, pz, seg, ptr, lst, CW, lo, hi, cnt, close, scale, R, SIG):
    """_level for many points: (n, 4), height, how much says so, slopes along x and z"""
    out = np.zeros((len(px), 4), np.float32)
    for q in numba.prange(len(px)):
        b = int(pz[q] / CELL) * CW + int(px[q] / CELL)
        y, w, a, c = _level(px[q], pz[q], seg, lst[ptr[b]:ptr[b + 1]], lo, hi, cnt, close, scale, R, SIG)
        out[q, 0] = y
        out[q, 1], out[q, 2], out[q, 3] = w, a, c
    return out


@numba.njit(cache=True)
def level_one(px, pz, seg, ptr, lst, CW, lo, hi, cnt, close, scale, R, SIG):
    """level() without threads, for processes that run side by side"""
    out = np.zeros((len(px), 4), np.float32)
    for q in range(len(px)):
        b = int(pz[q] / CELL) * CW + int(px[q] / CELL)
        y, w, a, c = _level(px[q], pz[q], seg, lst[ptr[b]:ptr[b + 1]], lo, hi, cnt, close, scale, R, SIG)
        out[q, 0] = y
        out[q, 1], out[q, 2], out[q, 3] = w, a, c
    return out


class Ground:
    """Heights beside the walls: what the lidar's points say that can be seen from a place without looking through a wall."""

    def __init__(self, W, lidar=None):
        self.seg = np.array([[*w["a"], *w["b"]] for w in W])
        self.rel = self.seg - [X0, Z0, X0, Z0]
        self.ptr, self.lst = buckets(self.seg)
        self.CW = int(NX / CELL) + 2
        self.lidar = lidar
        if lidar:
            self.close = self.band(0.42, 2)

    def band(self, r, scale):
        """Cells within r metres of a wall, on a grid of `scale` cells to the metre."""
        import shapely
        from rasterio.features import rasterize
        from rasterio.transform import Affine

        g = shapely.buffer(shapely.linestrings(self.seg.reshape(-1, 2, 2)), r, cap_style="square", quad_segs=2)
        sh = ((NZ - 1) * scale + 1, (NX - 1) * scale + 1)
        t = Affine(1 / scale, 0, X0 - 0.5 / scale, 0, 1 / scale, Z0 - 0.5 / scale)
        return rasterize([(q, 1) for q in g], sh, transform=t, dtype=np.uint8) > 0

    def at(self, p, R=2.6, SIG=0.9):
        p = np.asarray(p, float) - [X0, Z0]
        lo, hi, n = self.lidar
        return level(p[:, 0], p[:, 1], self.rel, self.ptr, self.lst, self.CW, lo, hi, n, self.close, 2.0, R, SIG)


def smooth_line(y):
    """Heights along a wall without gaps, outliers and noise; None if hardly anything is known."""
    from scipy.ndimage import gaussian_filter1d, median_filter

    ok = np.isfinite(y)
    if ok.mean() < 0.35:
        return None
    i = np.arange(len(y))
    y = np.interp(i, i[ok], y[ok])
    return gaussian_filter1d(median_filter(y, 5, mode="nearest"), 1.0, mode="nearest")


def heights(W, lidar, ways=(), log=print):
    """Both levels along every wall, sampled every half metre: w["p"], w["lo"], w["hi"]. Walls that turn out to hold nothing back are left out."""
    for turn in range(3):
        G = Ground(W, lidar)
        P = [samples(w) for w in W]
        n = [np.array([-(w["b"] - w["a"])[1], (w["b"] - w["a"])[0]]) / w["len"] for w in W]
        cut = np.cumsum([len(p) for p in P])[:-1]
        # at its ends another wall may come in: there it is read a little before
        Q = np.concatenate([np.r_[p[:1] + (p[1] - p[0]) * 0.7, p[1:-1], p[-1:] + (p[-2] - p[-1]) * 0.7] for p in P])
        N = np.repeat(np.array(n), [len(p) for p in P], 0)
        both = []
        for s in (-1, 1):
            y = G.at(Q + N * 0.03 * s)
            far = ~np.isfinite(y[:, 0])
            y[far] = G.at((Q + N * 0.03 * s)[far], 4.0, 1.6)
            both.append(np.split(y[:, 0], cut))
        out, gone, cutoff = [], 0, 0
        for w, p, m, lo, hi in zip(W, P, n, *both):
            lo, hi = smooth_line(lo), smooth_line(hi)
            if lo is None or hi is None:
                gone += 1
                continue
            if "way" in w:                                                     # the cheek of a public stair
                lo = np.clip(lo, *ground_ways.bounds(ways[w["way"]], p))
            J = hi - lo
            good = J > 0.3
            a, b = 0, len(p)
            if not w["tied"][0]:
                a = int(np.argmax(good)) if good.any() else len(p)
            if not w["tied"][1]:
                b = len(p) - int(np.argmax(good[::-1])) if good.any() else 0
            if b - a < 4 or np.median(J[a:b]) < 0.4 or good[a:b].mean() < 0.7:
                gone += 1
                continue
            if a > 0 or b < len(p):
                cutoff += 1
            out.append({**w, "a": p[a], "b": p[b - 1], "len": float(np.hypot(*(p[b - 1] - p[a]))), "p": p[a:b], "lo": lo[a:b], "hi": hi[a:b], "n": m})
        log(f"turn {turn}: {gone} walls hold nothing back, {cutoff} are shorter; {len(out)} left, {sum(w['len'] for w in out) / 1000:.1f} km")
        W = out
        if gone + cutoff < 0.002 * len(W):
            break
    return W


def dress(W, log=print):
    """The walls as runs for ground_walls.mesh, one owner's all alike. The ground behind gives way to the wall's level top: w["hi"] is changed."""
    import pickle

    import shapely

    import ground_walls as gw
    from ground_curbs import parcels

    par = [g for g, _ in parcels()]
    tree = shapely.STRtree(par)
    mid = np.array([w["p"][len(w["p"]) // 2] + w["n"] * 0.8 for w in W])
    who = np.full(len(W), -1)
    a, b = tree.query(shapely.points(mid), predicate="intersects")
    who[a] = b
    # a street up there, close behind: the top goes along with it, and where the survey saw something stand on the wall it has a parapet
    from scipy.ndimage import distance_transform_edt

    cls, high = np.load(WORK / "ground_class0.npy", mmap_mode="r"), np.load(WORK / "dsm05.npy", mmap_mode="r")
    paved = distance_transform_edt(~((cls >= 1) & (cls <= 3)))
    homes = {y["k"] for y in pickle.load(open(WORK / "ground_yards.pkl", "rb"))["yards"]}      # one owner, one look: their front walls have it
    # corners: the direction of the joint between two walls that go on into each other
    ends = {}
    for k, w in enumerate(W):
        for e, q in ((0, w["a"]), (1, w["b"])):
            ends.setdefault(tuple(np.rint(q * 100).astype(int)), []).append((k, e))
    joint = {}
    for l in ends.values():
        if len(l) == 2 and l[0][1] != l[1][1] and l[0][0] != l[1][0]:
            m = W[l[0][0]]["n"] + W[l[1][0]]["n"]
            m = m / max(np.hypot(*m), 1e-9)
            m = m / max(float(m @ W[l[0][0]]["n"]), 0.5)
            joint[l[0]] = joint[l[1]] = m
    runs = []
    for k, w in enumerate(W):
        n = len(w["p"])
        s = np.linspace(0, w["len"], n)
        seed = int(who[k]) if who[k] >= 0 else int(abs(w["a"] @ [73, 179]))
        made = gw.look(seed, "yard" if who[k] in homes or w["J"] < 1.3 else "lot")
        sizes = gw.shape(np.random.default_rng(seed), made)
        r = dict(p=w["p"], n=np.tile(w["n"], (n, 1)), corner=np.zeros(n, bool), foot=w["lo"], up=True, wild=False)
        hi = w["hi"]
        new = hi.copy()
        q = w["p"][n // 2] + w["n"] * 1.5
        street = paved[int(round(q[1] - Z0)), int(round(q[0] - X0))] < 2.0
        q = np.stack([w["p"] + w["n"] * o for o in (0, 0.25)])
        q = high[np.rint((q[..., 1] - Z0) * 2).astype(int), np.rint((q[..., 0] - X0) * 2).astype(int)].max(0) - hi
        q = q[(q > 0.45) & (q < 2.6)]
        w["fence"] = float(np.median(q)) if len(q) > n / 2 else 0.0           # something as high as that stands on it, says the survey
        r["guard"] = np.full(n, bool(street and w["fence"] > 0))
        ps = gw.level_top(s, hi, hi if street else w["lo"], street)
        for q, (s0, s1, v) in enumerate(ps):
            m = np.nonzero((s >= s0 - 1e-6) & (s <= s1 + 1e-6))[0]
            if len(m) < 2:
                continue
            v = np.maximum(v, w["lo"][m] + 0.1)
            new[m] = np.where(hi[m] >= v - 0.35, v, hi[m] + 0.35) if q == 0 else np.minimum(np.where(hi[m] >= v - 0.35, v, hi[m] + 0.35), np.where(np.arange(len(m)) == 0, new[m[0]], np.inf))
            t = gw.piece(r, m, s[m], v, sizes, made)
            for e, at in ((0, 0), (1, -1)):
                if (k, e) in joint and m[at] == (0 if e == 0 else n - 1):
                    t["off"][at] = joint[k, e]
            t["deep"] = 1.2
            thin(t)
            runs.append(t)
        w["hi"] = new
    log(len(runs), "pieces of wall;", {name: int(sum(r["look"][0] == i for r in runs)) for i, name in enumerate(("poured", "boards", "stucco", "brick", "stone"))})
    return runs


def thin(r, tol=0.06):
    """Points of a straight wall that the line between its neighbours gives as well."""
    s, Y = r["s"], np.column_stack([r["foot"], r["back"], r["top"]])
    keep = [0]
    todo = [(0, len(s) - 1)]
    while todo:
        a, b = todo.pop()
        keep.append(b)
        if b - a < 2:
            continue
        t = ((s[a + 1:b] - s[a]) / max(s[b] - s[a], 1e-9))[:, None]
        e = np.abs(Y[a + 1:b] - (Y[a] + (Y[b] - Y[a]) * t)).max(1)
        if e.max() > tol:
            q = a + 1 + int(e.argmax())
            todo += [(a, q), (q, b)]
    k = np.unique(keep)
    for n in ("p", "off", "foot", "back", "top", "s"):
        r[n] = r[n][k]


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def apply(W, G, lot, log=print):
    """The lots' field with the ground level up to both sides of every wall."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    cls = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    around = G.band(FADE + 0.1, 1)
    k, i = np.nonzero(around & ((cls == 0) | (cls == 5)))
    q = np.column_stack([i + X0, k + Z0]).astype(float)
    P = np.concatenate([w["p"] for w in W])
    lo, hi = np.concatenate([w["lo"] for w in W]), np.concatenate([w["hi"] for w in W])
    N = np.repeat(np.array([w["n"] for w in W]), [len(w["p"]) for w in W], 0)
    d, j = cKDTree(P).query(q)
    side = ((q - P[j]) * N[j]).sum(1)
    whole = np.concatenate([w["g"] for w in W])[j]
    old = lot[k, i] + CURB_H
    y = G.at(q)[:, 0]
    say = np.where(side >= 0, hi[j], lo[j])
    y = np.where(np.isfinite(y), y, np.where(d < FULL, say, old))
    # close to the wall its own level
    x = 1 - ease(d / 1.8)
    y = y + (np.clip(say, y - 0.4, y + 0.4) - y) * np.where(np.abs(side) > 0.05, x, 0)
    f = 1 - ease((d - FULL) / (FADE - FULL))
    # beside the sidewalk it keeps to the sidewalk, behind a wall that stands there already to that wall
    hard = (cls >= 1) & (cls <= 3)
    dp = distance_transform_edt(~hard)[k, i]
    street = np.load(WORK / "ground_h_street.npy", mmap_mode="r")[k, i] + CURB_H
    near = np.abs(y - street) < 0.35
    y = np.where(near, street + (y - street) * ease(dp / 2.0), y)
    import pickle

    R = pickle.load(open(WORK / "ground_walls.pkl", "rb"))
    t = cKDTree(np.concatenate([r["fp"] for r in R]))
    f *= whole * ease((t.query(q, distance_upper_bound=3.0)[0].clip(0, 3) - 0.7) / 2.0)
    new = lot.copy()
    new[k, i] = old * (1 - f) + y * f - CURB_H
    c = np.abs(new - lot)
    log(f"{(c > 0.05).sum()} m2 of the lots moved by more than 5 cm, {(c > 0.3).sum()} by more than 0.3 m, {(c > 1).sum()} by more than 1 m")
    return new


def quays(G, H, log=print):
    """Beside a quay's edge the survey runs down to the water over three to eight metres, because no point says where the deck ends. There the deck goes on
    level to its edge. H: the fields lot, street, road; changed in place. Natural shores have points down to the water and stay."""
    from scipy.ndimage import distance_transform_edt

    from common import CORE

    cls = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    core = np.zeros(cls.shape, bool)
    core[int(CORE[1] - Z0):int(CORE[3] - Z0) + 1, int(CORE[0] - X0):int(CORE[2] - X0) + 1] = True
    dw = distance_transform_edt(cls != 6)
    k, i = np.nonzero((dw > 0) & (dw < 12) & core & np.isin(cls, (0, 2, 3)) & (np.load(WORK / "wild.npy", mmap_mode="r") == 0))
    lo, hi, n = G.lidar
    # the points' own ground: far from water, or high enough above it for a deck
    d, (a, b) = distance_transform_edt(n == 0, return_indices=True)
    d, near = d[k * 2, i * 2] / 2, lo[a[k * 2, i * 2], b[k * 2, i * 2]]
    y = G.at(np.column_stack([i + X0, k + Z0]).astype(float), 3.4, 1.3)[:, 0]
    y = np.where(np.isfinite(y), y, near)
    lot = np.isin(cls[k, i], (0, 5))
    old = np.where(lot, H["lot"][k, i], H["street"][k, i]) + CURB_H
    ok = (d < 9) & (near > 2.0) & (y > 2.0) & (y > old + 0.05)
    f = 1 - ease((dw[k, i] - 8) / 4)
    add = np.where(ok, (y - old) * f, 0)
    m = add > 0
    k, i, add, lot, y, f = k[m], i[m], add[m], lot[m], y[m], f[m]
    H["lot"][k, i] += np.where(lot, add, np.maximum(y - CURB_H - H["lot"][k, i], 0) * f)          # under the paving it may be up there already
    for name in ("street", "road"):
        H[name][k, i] = np.where(lot, np.maximum(H[name][k, i], H["lot"][k, i]), H[name][k, i] + add)
    log(f"quays: {len(k)} m2 raised to the deck, by {np.median(add):.2f} m in the middle, {(~lot).sum()} of it pavement; {(add > 0.3).sum()} by more than 0.3 m")
    return k, i


# St. Mary's Cathedral brings its own podium: one walks at these heights there, and the ground stays below the slabs
PODIUM = ((66.66, ((-819.6, 747.2), (-859.1, 740.6), (-850.7, 690.1), (-869.5, 687.0), (-864.5, 657.3), (-881.6, 654.4), (-878.6, 636.9), (-861.6, 639.7),
                   (-856.8, 611.2), (-779.9, 624.0), (-784.6, 652.5), (-766.2, 655.6), (-769.1, 673.2), (-787.6, 670.1), (-792.5, 699.8), (-811.2, 696.7))),
          (67.42, tuple((-823.92 + 35.3 * (a * np.cos(6.118) + b * np.sin(6.118)), 655.21 + 35.3 * (b * np.cos(6.118) - a * np.sin(6.118)))
                        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)))))


def podiums(H, walk, log=print):
    """The ground below the slabs of models that bring their own, and in `walk`, 1 m grids for whoever stands there, their height."""
    from ground_surface import rasterize
    from shapely.geometry import Polygon

    for y, ring in PODIUM:
        m = rasterize([Polygon(ring)]) > 0
        if not m.any():
            continue                                         # not in this core (SF_CORE)
        log(f"podium at {y}: {m.sum()} m2, the ground there was at {np.percentile(H['lot'][m] + CURB_H, [0, 50, 100]).round(2)}")
        for a in H.values():
            a[m] = np.minimum(a[m], y - 0.12 - CURB_H)
        for a in walk:
            a[m] = y - CURB_H


FIELDS = ("lot", "street", "road", "final")


def main(log=print):
    """The whole step: fields as ground_surface.py left them in, the same with walls and quays out. Run again, it starts from the same."""
    import pickle

    from ground_surface import shore

    mark = WORK / "ground_drops.pkl"
    first = WORK / "ground_h_lot0.npy"
    if not first.exists() or mark.exists() and (WORK / "ground_h_lot.npy").stat().st_mtime > mark.stat().st_mtime:
        for k in FIELDS:
            put(WORK / f"ground_h_{k}0.npy", np.load(WORK / f"ground_h_{k}.npy"))
        put(WORK / "height0.bin", (OUT / "height.bin").read_bytes())
    H = {k: np.load(WORK / f"ground_h_{k}0.npy") for k in FIELDS}
    old = H["lot"].copy()
    ways = ground_ways.ways(H["street"], log)
    W = walls(ways, log)
    G = Ground(W)
    runs = dress(W, log)
    G.lidar = [np.load(WORK / f"ground05_{k}.npy") for k in ("lo", "hi", "n")]
    G.close = G.band(0.42, 2)
    H["lot"] = ground_ways.lower(apply(W, G, H["lot"], log), ways, W, log)
    k, i = quays(G, H, log)
    # what one stands on: the lots' own height but for the first metre beside the paving
    m = np.abs(H["final"] - old) < 1e-4
    final = np.where(m, H["lot"], H["final"])
    final[k, i] = np.maximum(final[k, i], H["street"][k, i])
    grid = final.copy()
    H.pop("final")
    podiums(H, (final, grid), log)
    for name, a in H.items():
        put(WORK / f"ground_h_{name}.npy", a)
    height_bin(final, grid, log)
    put(WORK / "ground_h_final.npy", final)
    put(WORK / "ground_drops_near.npy", G.band(FADE + 0.1, 1).astype(np.uint8) + G.band(1.2, 1))
    put(mark, dict(walls=W, runs=runs, ways=[{k: w[k] for k in ("g", "corridor", "half")} for w in ways], gaps=ground_ways.yards(ways)))
    changed(final, log)


def height_bin(final, grid, log=print):
    """The game's grid of 2 m with the new heights, but not within three metres of the paving: the coarse grid would smear a wall over it."""
    import json

    from scipy.ndimage import distance_transform_edt

    from ground_surface import shore

    J = json.loads((OUT / "height.json").read_text())
    q = np.frombuffer((WORK / "height0.bin").read_bytes(), "<u2").reshape(J["nz"], J["nx"])
    y = J["base"] + q * J["scale"]
    k0, i0 = int(J["z0"] - Z0), int(J["x0"] - X0)
    s = np.s_[k0:k0 + 2 * J["nz"] - 1:2, i0:i0 + 2 * J["nx"] - 1:2]
    cls = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    was = np.load(WORK / "ground_h_final0.npy", mmap_mode="r")
    away = distance_transform_edt(~((cls >= 1) & (cls <= 3)))
    d = np.where((away >= 2.9) | (cls == 2) | (cls == 3), final - was, 0)
    # a quay's edge: the water's cells beside it go with it
    to, of = shore()
    d.ravel()[to] = d.ravel()[of]
    d = d[s]
    new = np.where(np.abs(d) > 1e-4, y + d, y)
    out = np.clip(np.rint((new - J["base"]) / J["scale"]), 0, 65535).astype("<u2")
    out = np.where(np.abs(d) > 1e-4, out, q)
    log(f"height.bin: {(np.abs(d) > 0.05).sum()} of {d.size} places moved by more than 5 cm; {((new < J['base']) | (new > J['base'] + 65535 * J['scale'])).sum()} beyond its range")
    put(OUT / "height.bin", out.tobytes())


def changed(final, log=print):
    """WORK/ground_changed.npz: the cells of 1 m that moved by more than 5 cm, for those who have placed things there."""
    was = np.load(WORK / "ground_h_final0.npy", mmap_mode="r")
    d = final - was
    k, i = np.nonzero(np.abs(d) > 0.05)
    cls = np.load(WORK / "ground_class0.npy", mmap_mode="r")[k, i]
    put(WORK / "ground_changed.npy", np.abs(d) > 0.05)
    np.savez_compressed(WORK / "ground_changed.npz", x=(i + X0).astype(np.int16), z=(k + Z0).astype(np.int16), old=was[k, i] + CURB_H, new=final[k, i] + CURB_H, kind=cls)
    log(f"{len(k)} cells of 1 m moved by more than 5 cm: {np.isin(cls, (0, 5)).sum()} on lots, {np.isin(cls, (2, 3)).sum()} on pavements, {(cls == 1).sum()} on roads")


def walls(ways=(), log=print):
    """All upright walls inside the lots, each with the ground's height on both sides; with those beside the openings `ways` (ground_ways.py)."""
    import time

    t = time.time()
    x, z, nx, nz, s, r = points()
    np.savez(WORK / "ground_drops_raw.npz", x=x, z=z, nx=nx, nz=nz, s=s, r=r)
    P, L = pieces(), parcel_lines()
    k = np.hypot(*(P["b"] - P["a"]).T) > 0.4
    o = np.argsort(-P["n"][k], kind="stable")
    seg, wt, val, _ = merge(np.concatenate([P["a"], P["b"]], 1)[k][o], 2.2, np.radians(9), 0.4, P["n"][k][o], P["J"][k][o])
    log(f"{len(x)} places with a step looked at, {k.sum()} straight pieces, {len(seg)} once they are joined; {time.time() - t:.0f} s")
    W = join(onward(join(pick(*find(seg, L, log), log), log), log), log, True)
    W = heights(W + ground_ways.cheeks(ways, W), [np.load(WORK / f"ground05_{q}.npy") for q in ("lo", "hi", "n")], ways, log)
    W = wings(W, log)
    J, ln, sure, plot = (np.array([w[q] for w in W]) for q in ("J", "len", "sure", "kind"))
    log(f"{len(W)} walls, {ln.sum() / 1000:.1f} km, {ln[plot == 'plot'].sum() / 1000:.1f} on plots' borders; without any slope between the levels {ln[sure > 0.3].sum() / 1000:.1f}; "
        f"by rise " + ", ".join(f"> {q} m {ln[J > q].sum() / 1000:.1f}" for q in (0.8, 1.5, 3, 5)) + f"; {time.time() - t:.0f} s")
    return W


# ---- for the mesh --------------------------------------------------------------------------------------------------

class Lines:
    """The walls as ground_mesh.py needs them: which lines cross a tile, and the ground's height right beside them."""

    def __init__(self, D, lot):
        import shapely

        from common import TILE

        self.W, self.lot = D["walls"], lot
        self.g = Ground(self.W)
        self.none = np.zeros((1, 1), bool)
        self.tiles = {}
        for k, w in enumerate(self.W):
            a, b = np.round(w["a"], 3), np.round(w["b"], 3)
            # cut at the tiles' borders once, so that both tiles have the same point there
            t = [0.0, 1.0]
            for x in (0, 1):
                if a[x] != b[x]:
                    q = np.arange(np.ceil(min(a[x], b[x]) / TILE), np.floor(max(a[x], b[x]) / TILE) + 1) * TILE
                    t += [float(v) for v in (q - a[x]) / (b[x] - a[x]) if 0 < v < 1]
            t = sorted(set(t))
            p = [np.round(a + (b - a) * v, 3) for v in t]
            for c, d in zip(p[:-1], p[1:]):
                if np.hypot(*(d - c)) > 0.002:
                    self.tiles.setdefault(tuple(np.floor((c + d) / 2 / TILE).astype(int).tolist()), []).append((k, shapely.LineString([c, d])))
        self.one = np.ones((1, 1), np.uint8)

    def ground(self, p):
        """Height and slope of the lots at points (n, 2) as seen from there, NaN where nothing is known: (n, 3)"""
        q = np.asarray(p, float) - [X0, Z0]
        g = self.g
        r = level_one(q[:, 0], q[:, 1], g.rel, g.ptr, g.lst, g.CW, self.lot, self.lot, self.full(), self.empty(), 1.0, 2.1, 0.7)
        return r[:, [0, 2, 3]].astype(float)

    def full(self):
        return np.broadcast_to(self.one, self.lot.shape)

    def empty(self):
        return np.broadcast_to(self.none, self.lot.shape)

    def beside(self, k, p, side):
        """The lot's height on one side (1 above, -1 below) of wall k at the points p on it."""
        w = self.W[k]
        s = np.clip((p - w["a"]) @ (w["b"] - w["a"]) / w["len"] ** 2, 0, 1) * (len(w["p"]) - 1)
        return np.interp(s, np.arange(len(w["p"])), w["hi"] if side > 0 else w["lo"]) - CURB_H


if __name__ == "__main__":
    main()
