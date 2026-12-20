"""Lawns: where the turf really ends and how it stands above the paving.

ground_classes.py asks `turf` for the outline: up to OVER m over the neighbour, and in places a worn strip of bare dirt between
the two, up to BARE m wide. ground_mesh.py lifts the turf by `lift` m, all of it within RIM m of the outline.
"""
from __future__ import annotations

import numpy as np
import shapely

OVER, BARE = 0.05, 0.055       # metres
RIM = 0.03
STEP = 0.3                     # length of the outline's pieces
SPILL = 0.12                   # so far soil and clippings lie on the paving; its mesh has a line there and says how near the lawn is (`edge`)


def noise(p, size, seed=0):
    """Smooth value noise in 0..1 at points (n, 2); the bumps are about `size` metres across."""
    q = np.asarray(p, float) / size
    c = np.floor(q).astype(np.int64)
    f = q - c
    f = f * f * (3 - 2 * f)

    def h(i, k):
        v = (i * 374761393 + k * 668265263 + seed * 2147483647) & 0xFFFFFFFF
        v = ((v ^ (v >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((v ^ (v >> 16)) & 0xFFFFFF) / 0xFFFFFF

    i, k = c[:, 0], c[:, 1]
    a = h(i, k) * (1 - f[:, 0]) + h(i + 1, k) * f[:, 0]
    b = h(i, k + 1) * (1 - f[:, 0]) + h(i + 1, k + 1) * f[:, 0]
    return a * (1 - f[:, 1]) + b * f[:, 1]


def reach(p):
    """How far the turf goes beyond the drawn edge at points on it; negative where the ground is worn bare."""
    z = np.clip((0.55 * noise(p, 4.1, 1) + 0.45 * noise(p, 1.7, 2) - 0.54) / 0.10, 0, 1)
    worn = z * (0.5 + 0.5 * noise(p, 0.8, 3)) * BARE
    return np.where(z > 0, -worn, OVER * noise(p, 0.36, 4))


def lift(p):
    return 0.022 + 0.018 * noise(p, 0.7, 5)


def _ring(r):
    """The ring with its irregular edge: inside on the left for shells, on the right for holes (both as `orient` leaves them)."""
    c = np.asarray(shapely.segmentize(r, STEP).coords)[:-1]
    if len(c) < 3:
        return None
    a, b = np.roll(c, 1, 0), np.roll(c, -1, 0)
    u = (c - a) / np.maximum(np.hypot(*(c - a).T), 1e-9)[:, None]
    v = (b - c) / np.maximum(np.hypot(*(b - c).T), 1e-9)[:, None]
    n = np.column_stack([u[:, 1] + v[:, 1], -u[:, 0] - v[:, 0]])
    n /= np.maximum(np.hypot(*n.T), 0.5)[:, None]            # the way out; shorter at sharp corners
    return c + n * reach(c)[:, None]


def turf(p):
    """Polygon p with the turf's own outline."""
    p = shapely.geometry.polygon.orient(p)
    s = _ring(p.exterior)
    if s is None or p.area < 1.0:
        return p
    g = shapely.make_valid(shapely.Polygon(s))
    holes = [_ring(r) for r in p.interiors]
    holes = [shapely.make_valid(shapely.Polygon(h)) for h in holes if h is not None]
    if holes:
        g = g.difference(shapely.union_all(holes))
    return shapely.set_precision(g.buffer(-0.01).buffer(0.01, join_style="mitre"), 0.001)
