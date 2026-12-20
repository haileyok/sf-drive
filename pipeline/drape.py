"""Lays flat shapes exactly on the drawn road: cuts them along the edges of GROUND's triangles.

  from drape import drape
  for (i, j), (pos, normal, index) in drape(T, lift=.004): ...      # T (n, 3, 2): triangles in world x, z; lots: on the car parks instead

What hangs over a kerb is cut off at the end of the asphalt. Positions are local to the tile, heights are those of the road plus `lift`,
normals are the road's own, so paint is lit like the asphalt under it.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import sfm
from common import OUT, TILE, tile_id
from heightfield import H

CELL = 2.0
N = int(TILE / CELL)
MIN_AREA = 4e-5


@lru_cache(maxsize=8)
def _road(i, j, lots=False):
    """Road triangles (or those of the car parks) of one tile by 2 m cells: corners, normals of the corners, triangle numbers sorted by cell, start of each cell."""
    f = OUT / "ground" / f"{tile_id(i, j)}.sfm"
    P, Q = [], []
    for m in sfm.read(f) if f.exists() else []:
        if m["name"] == ("path" if lots else "road"):
            k = m["index"]
            if lots:                                          # uv.x: 1 = asphalt (ground_mesh.py)
                k = k[np.abs(m["uv"][k[:, 0], 0] - 1) < .1]
            P.append(np.asarray(m["position"], float)[k])
            Q.append(np.asarray(m["normal"], float)[k][:, :, :3] / 127)
    if not P:
        return None
    P, Q = np.concatenate(P), np.concatenate(Q)
    det = _area2(P[:, :, [0, 2]])
    ok = np.abs(det) > 1e-7
    P, Q, det = P[ok], Q[ok], det[ok]
    neg = det < 0                                             # counter-clockwise in (x, z)
    P[neg], Q[neg] = P[neg][:, ::-1], Q[neg][:, ::-1]
    lo = np.clip(np.floor(P[:, :, [0, 2]].min(1) / CELL), 0, N - 1).astype(int)
    hi = np.clip(np.floor(P[:, :, [0, 2]].max(1) / CELL), 0, N - 1).astype(int)
    tri, cell = _cells(lo, hi)
    o = np.argsort(cell, kind="stable")
    return P, Q, tri[o], np.searchsorted(cell[o], np.arange(N * N + 1))


def _area2(t):
    return (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])


def _cells(lo, hi):
    nx, nz = (hi - lo + 1).T
    n = nx * nz
    k = np.repeat(np.arange(len(n)), n)
    r = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return k, (lo[k, 1] + r // nx[k]) * N + lo[k, 0] + r % nx[k]


def _clip(poly, n, a, b):
    """Convex polygons (m, 9, 2) with n corners each, cut to the left of the lines a -> b."""
    m, K = len(poly), poly.shape[1]
    d = b - a
    s = d[:, None, 0] * (poly[:, :, 1] - a[:, None, 1]) - d[:, None, 1] * (poly[:, :, 0] - a[:, None, 0])
    out, cnt = np.zeros_like(poly), np.zeros(m, int)
    R = np.arange(m)
    for k in range(K):
        on = k < n
        if not on.any():
            break
        nx = np.where(k + 1 < n, k + 1, 0)
        s0, s1 = s[:, k], s[R, nx]
        p0, p1 = poly[:, k], poly[R, nx]
        w = np.nonzero(on & (s0 >= 0))[0]
        out[w, cnt[w]] = p0[w]
        cnt[w] += 1
        w = np.nonzero(on & ((s0 >= 0) != (s1 >= 0)))[0]
        t = (s0[w] / (s0[w] - s1[w]))[:, None]
        out[w, cnt[w]] = p0[w] + (p1[w] - p0[w]) * t
        cnt[w] += 1
    return out, cnt


def drape(T, lift: float, lots=False):
    T = np.asarray(T, float).copy()
    a = _area2(T)
    T, a = T[np.abs(a) > 1e-7], a[np.abs(a) > 1e-7]
    T[a < 0] = T[a < 0][:, ::-1]
    lo, hi = np.floor(T.min(1) / TILE).astype(int), np.floor(T.max(1) / TILE).astype(int)
    who = {}
    for c in {(x, y) for x, y in np.concatenate([lo, hi, np.c_[lo[:, 0], hi[:, 1]], np.c_[hi[:, 0], lo[:, 1]]]).tolist()}:
        who[c] = np.nonzero((lo[:, 0] <= c[0]) & (hi[:, 0] >= c[0]) & (lo[:, 1] <= c[1]) & (hi[:, 1] >= c[1]))[0]
    for (i, j), w in sorted(who.items()):
        r = _road(i, j, lots)
        if r is None or not len(w):
            continue
        P, Q, tri, start = r
        t = T[w] - [i * TILE, j * TILE]
        k, cell = _cells(np.clip(np.floor(t.min(1) / CELL), 0, N - 1).astype(int), np.clip(np.floor(t.max(1) / CELL), 0, N - 1).astype(int))
        n = start[cell + 1] - start[cell]
        kk = np.repeat(k, n)
        g = tri[np.repeat(start[cell], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
        if not len(kk):
            continue
        u = np.unique(kk.astype(np.int64) * len(P) + g)
        kk, g = u // len(P), u % len(P)
        A, B = t[kk], P[g][:, :, [0, 2]]
        hit = ((A.min(1) <= B.max(1)) & (A.max(1) >= B.min(1))).all(1)
        kk, g, A, B = kk[hit], g[hit], A[hit], B[hit]
        poly, cnt = np.zeros((len(A), 9, 2)), np.full(len(A), 3)
        poly[:, :3] = A
        for e in range(3):
            poly, cnt = _clip(poly, cnt, B[:, e], B[:, (e + 1) % 3])
            q = cnt >= 3
            poly, cnt, B, g = poly[q], cnt[q], B[q], g[q]
        # fans from the first corner
        idx, own = [], []
        for c in range(1, 8):
            q = np.nonzero(cnt > c + 1)[0]
            idx.append(np.stack([poly[q, 0], poly[q, c], poly[q, c + 1]], 1))
            own.append(g[q])
        F, g = np.concatenate(idx), np.concatenate(own)
        q = _area2(F) > MIN_AREA
        F, g = F[q], g[q]
        if not len(F):
            continue
        X, G = F.reshape(-1, 2), np.repeat(g, 3)
        a, b, c = (P[G, m][:, [0, 2]] for m in range(3))
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        v = ((X[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (X[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / d
        s = ((b[:, 0] - a[:, 0]) * (X[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (X[:, 0] - a[:, 0])) / d
        W = np.clip(np.stack([1 - v - s, v, s], 1), 0, 1)
        y = (W * P[G][:, :, 1]).sum(1)
        nn = (W[:, :, None] * Q[G]).sum(1)
        nn /= np.linalg.norm(nn, axis=1)[:, None]
        # bridges: only the level the streets run on
        off = np.abs(y - H.sample(X[:, 0] + i * TILE, X[:, 1] + j * TILE)).reshape(-1, 3).min(1) < 1.5
        q = np.repeat(off, 3)
        key = np.round(np.c_[X, y][q], 3)
        if not len(key):
            continue
        u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        ix = inv.reshape(-1, 3)
        ix = ix[(ix[:, 0] != ix[:, 1]) & (ix[:, 1] != ix[:, 2]) & (ix[:, 2] != ix[:, 0])]
        yield (i, j), (np.c_[u[:, 0], u[:, 1 + 1] + lift, u[:, 1]], nn[q][first], ix)
