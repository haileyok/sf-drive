"""Rasterise the lidar tiles fetched by lidar_fetch.py.

Writes to WORK (rows go north, like ground_h.npy):
  dsm.npy          1 m, highest first return, holes filled, same grid as ground_h.npy
  deck.npy         1 m, highest return classed as bridge deck (class 17: freeways, overpasses), NaN elsewhere
  canopy.npy       1 m, height of vegetation above the ground, 0 where there is none (needs footprints)
  dsm05.npy        0.5 m, highest first return, NaN where no point fell; cell k is centred on X0 + k/2
  low05.npy        0.5 m, lowest return, NaN where no point fell
  multi05.npy      0.5 m, share of the pulses that gave several returns, 0..255 (vegetation, edges, wires)
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import laspy
import numpy as np
from pyproj import Transformer

import lidar_fetch as L
from common import E0, N0, WORK
from heightfield import NX, NZ, X0, Z0

W5, H5 = (NX - 1) * 2 + 1, (NZ - 1) * 2 + 1
_t = None


def read_points(key):
    """x, z, y, class, return number, number of returns; world metres, noise removed."""
    global _t
    _t = _t or Transformer.from_crs(3857, 26910, always_xy=True)
    a = laspy.read(L.path(key))
    c = np.asarray(a.classification)
    ok = (c != 7) & (c != 18) & (np.asarray(a.withheld) == 0)
    e, n = _t.transform(np.asarray(a.x)[ok], np.asarray(a.y)[ok])
    return (e - E0, n - N0, np.asarray(a.z)[ok].astype(np.float32), c[ok],
            np.asarray(a.return_number)[ok], np.asarray(a.number_of_returns)[ok])


def _reduce(idx, *ops):
    """Group by idx; ops are (values, ufunc)."""
    o = np.argsort(idx, kind="stable")
    s = idx[o]
    st = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]) if len(s) else np.zeros(0, int)
    return s[st], [u.reduceat(v[o], st) if len(st) else v[:0] for v, u in ops]


def _node(key):
    x, z, y, c, r, n = read_points(key)
    out = []
    i, k = np.rint((x - X0) * 2).astype(np.int64), np.rint((z - Z0) * 2).astype(np.int64)
    ok = (i >= 0) & (i < W5) & (k >= 0) & (k < H5)
    x, z, y, c, r, n, i, k = (v[ok] for v in (x, z, y, c, r, n, i, k))
    if not len(x):
        return None
    id5 = k * W5 + i
    f = r == 1
    out.append(_reduce(id5[f], (y[f], np.maximum), (np.ones(f.sum(), np.int32), np.add), ((n[f] > 1).astype(np.int32), np.add)))
    out.append(_reduce(id5, (y, np.minimum)))
    id1 = np.rint(z - Z0).astype(np.int64) * NX + np.rint(x - X0).astype(np.int64)
    out.append(_reduce(id1[f], (y[f], np.maximum)))
    b = c == 17
    out.append(_reduce(id1[b], (y[b], np.maximum)))
    return out


def build():
    from scipy.ndimage import distance_transform_edt

    keys = sorted(k for k in L.wanted() if L.path(k).exists())
    hi, lo = np.full(W5 * H5, -np.inf, np.float32), np.full(W5 * H5, np.inf, np.float32)
    cnt, mul = np.zeros(W5 * H5, np.uint16), np.zeros(W5 * H5, np.uint16)
    d1, deck = np.full(NX * NZ, -np.inf, np.float32), np.full(NX * NZ, -np.inf, np.float32)
    with ProcessPoolExecutor(20) as ex:
        for r in ex.map(_node, keys, chunksize=16):
            if r is None:
                continue
            (i, (y, c, m)), (j, (ylo,)), (a, (ya,)), (b, (yb,)) = r
            hi[i] = np.maximum(hi[i], y)
            cnt[i] += c.astype(np.uint16)
            mul[i] += m.astype(np.uint16)
            lo[j] = np.minimum(lo[j], ylo)
            d1[a] = np.maximum(d1[a], ya)
            deck[b] = np.maximum(deck[b], yb)
    hi[np.isinf(hi)] = np.nan
    lo[np.isinf(lo)] = np.nan
    deck[np.isinf(deck)] = np.nan
    np.save(WORK / "dsm05.npy", hi.reshape(H5, W5))
    np.save(WORK / "low05.npy", lo.reshape(H5, W5))
    np.save(WORK / "multi05.npy", (255.0 * mul / np.maximum(cnt, 1)).astype(np.uint8).reshape(H5, W5))
    np.save(WORK / "deck.npy", deck.reshape(NZ, NX))
    d1 = d1.reshape(NZ, NX)
    g = np.load(WORK / "ground_h.npy")
    miss = np.isinf(d1)
    d, idx = distance_transform_edt(miss, return_indices=True)
    d1 = np.where(miss & (d > 4), g, d1[tuple(idx)])
    np.save(WORK / "dsm.npy", d1)
    print(f"cells without a first return: 1 m {miss.mean():.2%}, 0.5 m {np.isnan(hi).mean():.2%}")


if __name__ == "__main__":
    build()
    sys.stdout.flush()
