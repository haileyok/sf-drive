"""The lidar's points on the ground, finer than the survey's own terrain of 1 m, which turns a wall into a ramp of three or four metres.

  python ground_points.py       # after lidar_fetch.py -> WORK/ground05_lo.npy, ground05_hi.npy (lowest and highest point of a cell, NaN without one), ground05_n.npy

0.5 m grid, rows go north, cell k is centred on X0 + k / 2, like dsm05.npy. Only points that the survey itself calls ground (class 2).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import lidar_fetch as L
from common import WORK
from ground_io import put
from heightfield import NX, NZ, X0, Z0
from lidar_dsm import H5, W5, _reduce, read_points


def _node(key):
    x, z, y, c, *_ = read_points(key)
    i, k = np.rint((x - X0) * 2).astype(np.int64), np.rint((z - Z0) * 2).astype(np.int64)
    ok = (c == 2) & (i >= 0) & (i < W5) & (k >= 0) & (k < H5)
    if not ok.any():
        return None
    y = y[ok]
    return _reduce((k * W5 + i)[ok], (y, np.minimum), (y, np.maximum), (np.ones(len(y), np.int32), np.add))


def build():
    keys = sorted(k for k in L.wanted() if L.path(k).exists())
    lo, hi, n = np.full(W5 * H5, np.inf, np.float32), np.full(W5 * H5, -np.inf, np.float32), np.zeros(W5 * H5, np.uint16)
    with ProcessPoolExecutor(int(os.environ.get("SF_PROCS", 18))) as ex:
        for r in ex.map(_node, keys, chunksize=16):
            if r is not None:
                i, (a, b, c) = r
                lo[i], hi[i], n[i] = np.minimum(lo[i], a), np.maximum(hi[i], b), n[i] + c.astype(np.uint16)
    lo[n == 0] = hi[n == 0] = np.nan
    for name, a in (("lo", lo), ("hi", hi), ("n", n)):
        put(WORK / f"ground05_{name}.npy", a.reshape(H5, W5))
    print(f"{len(keys)} nodes, {n.sum() / 1e6:.0f} M points on the ground; {(n > 0).mean():.1%} of the cells of 0.5 m have one")


if __name__ == "__main__":
    build()
