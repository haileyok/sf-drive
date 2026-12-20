"""Heights of the finished ground, read from the triangles that the game draws. Exact: these are the meshes themselves.

  from ground_height import road_y, walk_y, ground_y
  y = road_y(x, z)               # arrays or numbers; NaN where there is no road
  y, n = road_y(x, z, normal=True)

  road_y    asphalt: crown and gutters included
  walk_y    paving: sidewalks, medians, kerbs, ramps, dome plates
  ground_y  whatever lies on top, lots and grass included, freeway decks not
  deck_y    freeway decks and footbridges (the top one where two run above each other)

Works on world x and z. Reads public/data/ground/{tile}.sfm on demand, so run it after ground_mesh.py.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import sfm
from common import TILE, tile_id
from ground_io import tile_file

ROAD = ("road",)
WALK = ("sidewalk", "brick", "median", "curb", "ramp", "tactile")
LAND = ("lot", "yard", "grass", "meadow", "dirt", "rock", "path", "pitch")
CELL = 2.0
N = int(TILE / CELL)


class _Tile:
    """Triangles of one tile, sorted into cells of 2 m."""

    def __init__(self, i, j, names):
        f = tile_file(f"{tile_id(i, j)}.sfm")
        T = [np.asarray(m["position"], float)[np.asarray(m["index"]).reshape(-1, 3)] for m in (sfm.read(f) if f.exists() else []) if m["name"] in names]
        self.t = t = np.concatenate(T) if T else np.zeros((0, 3, 3))
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        self.det = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0])
        k = np.abs(self.det) > 1e-9                       # upright faces have no height
        self.t, self.det = t[k], self.det[k]
        lo = np.clip(np.floor(self.t[:, :, [0, 2]].min(1) / CELL - 1e-6), 0, N - 1).astype(int)
        hi = np.clip(np.floor(self.t[:, :, [0, 2]].max(1) / CELL + 1e-6), 0, N - 1).astype(int)
        nx, nz = (hi - lo + 1).T
        n = nx * nz
        tri = np.repeat(np.arange(len(n)), n)
        r = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        cell = (lo[tri, 1] + r // nx[tri]) * N + lo[tri, 0] + r % nx[tri]
        o = np.argsort(cell, kind="stable")
        self.tri, self.start = tri[o], np.searchsorted(cell[o], np.arange(N * N + 1))

    def at(self, x, z):
        """Highest triangle over tile-local points: (height, triangle or -1)."""
        y, best = np.full(len(x), np.nan), np.full(len(x), -1)
        cell = np.clip((z / CELL).astype(int), 0, N - 1) * N + np.clip((x / CELL).astype(int), 0, N - 1)
        s, n = self.start[cell], self.start[cell + 1] - self.start[cell]
        if not n.sum():
            return y, best
        p = np.repeat(np.arange(len(x)), n)
        t = self.tri[np.repeat(s, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
        a, b, c = self.t[t, 0], self.t[t, 1], self.t[t, 2]
        px, pz, d = x[p] - a[:, 0], z[p] - a[:, 2], self.det[t]
        u = (px * (c[:, 2] - a[:, 2]) - pz * (c[:, 0] - a[:, 0])) / d
        v = (pz * (b[:, 0] - a[:, 0]) - px * (b[:, 2] - a[:, 2])) / d
        # a hair of tolerance (0.1 mm), so that no point falls between two triangles
        e = 1e-4 * np.sqrt(np.maximum(((b - a) ** 2).sum(1), ((c - a) ** 2).sum(1))) / np.abs(d)
        ok = (u >= -e) & (v >= -e) & (u + v <= 1 + e)
        h = a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1])
        p, t, h = p[ok], t[ok], h[ok]
        o = np.lexsort((h, p))
        last = o[np.r_[p[o][1:] != p[o][:-1], True]] if len(o) else o
        y[p[last]], best[p[last]] = h[last], t[last]
        return y, best


@lru_cache(maxsize=600)
def _tile(i, j, names):
    return _Tile(i, j, names)


def _sample(x, z, names, normal):
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    shape, x, z = x.shape, x.ravel(), z.ravel()
    y, n = np.full(len(x), np.nan), np.zeros((len(x), 3))
    i, j = np.floor(x / TILE).astype(int), np.floor(z / TILE).astype(int)
    for a, b in set(zip(i.tolist(), j.tolist())):
        m = np.nonzero((i == a) & (j == b))[0]
        t = _tile(a, b, names)
        y[m], k = t.at(x[m] - a * TILE, z[m] - b * TILE)
        if normal:
            g = k >= 0
            q = t.t[k[g]]
            c = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            c *= np.where(c[:, 1] < 0, -1, 1)[:, None]
            n[m[g]] = c / np.linalg.norm(c, axis=1)[:, None]
    y = y.reshape(shape) if shape else float(y[0])
    return (y, n.reshape(shape + (3,))) if normal else y


def road_y(x, z, normal=False):
    return _sample(x, z, ROAD, normal)


def walk_y(x, z, normal=False):
    return _sample(x, z, WALK, normal)


def ground_y(x, z, normal=False):
    return _sample(x, z, ROAD + WALK + LAND, normal)


def deck_y(x, z, normal=False):
    return _sample(x, z, ("deck",), normal)
