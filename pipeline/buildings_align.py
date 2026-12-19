"""Bring footprints, lidar and the city's survey base (parcels, curbs) into one frame.

The city footprints and OSM outlines come from aerial work and sit within half a metre to a metre of the lidar. Parcels and curbs
come from the survey base map and are off by up to two metres, by a different amount in each block. Streets and sidewalks are
built from the curbs, so the buildings move to the parcels: one shift per block.
"""
from __future__ import annotations

import numpy as np
import rasterio.features as rf
import shapely
from affine import Affine
from scipy.ndimage import gaussian_filter, median_filter

from common import WORK
from heightfield import NX, NZ, X0, Z0

W5, H5 = (NX - 1) * 2 + 1, (NZ - 1) * 2 + 1
T5 = Affine(0.5, 0, X0 - 0.25, 0, 0.5, Z0 - 0.25)


def high_mask():
    hi = np.load(WORK / "dsm05.npy", mmap_mode="r")
    g = np.load(WORK / "ground_h.npy")
    out = np.zeros((H5, W5), np.float32)
    gg = np.repeat(np.repeat(g, 2, 0), 2, 1)[:H5, :W5]
    with np.errstate(invalid="ignore"):
        d = np.asarray(hi) - gg
        out[d > 2.5] = 1
        out[d <= 2.5] = -1  # NaN stays 0
    return out


class ShiftField:
    """Shift to add to a layer to bring it onto the lidar; smooth over the city."""

    def __init__(self, polys, high, step=160, win=320, reach=5):
        M = rf.rasterize([(p, 1) for p in polys if not p.is_empty], out_shape=(H5, W5), transform=T5, dtype="uint8").astype(np.float32)
        s, w = int(step * 2), int(win * 2)
        self.step = step
        self.nu, self.nv = (W5 - 1) // s + 1, (H5 - 1) // s + 1
        F, C = np.zeros((self.nv, self.nu, 2)), np.zeros((self.nv, self.nu))
        for v in range(self.nv):
            for u in range(self.nu):
                cz, cx = v * s, u * s
                a, b = slice(max(0, cz - w // 2), cz + w // 2), slice(max(0, cx - w // 2), cx + w // 2)
                m, h = M[a, b], high[a, b]
                m = m[reach:-reach, reach:-reach]
                if m.size == 0 or m.mean() < 0.03:
                    continue
                sc = np.array([[(m * h[reach + dz:reach + dz + m.shape[0], reach + dx:reach + dx + m.shape[1]]).sum()
                                for dx in range(-reach, reach + 1)] for dz in range(-reach, reach + 1)])
                k, i = np.unravel_index(np.argmax(sc), sc.shape)

                def sub(p, q, r):
                    d = p - 2 * q + r
                    return 0.0 if d >= 0 else float(np.clip(0.5 * (p - r) / d, -0.5, 0.5))

                fx = sub(sc[k, i - 1], sc[k, i], sc[k, i + 1]) if 0 < i < 2 * reach else 0
                fz = sub(sc[k - 1, i], sc[k, i], sc[k + 1, i]) if 0 < k < 2 * reach else 0
                F[v, u] = (i - reach + fx) / 2, (k - reach + fz) / 2
                C[v, u] = m.mean()
        med = np.median(F[C > 0], 0)
        F[C == 0] = med
        F = np.stack([median_filter(F[..., c], 3) for c in (0, 1)], -1)
        wgt = gaussian_filter(C + 0.01, 0.7)
        self.F = np.stack([gaussian_filter(F[..., c] * (C + 0.01), 0.7) / wgt for c in (0, 1)], -1)

    def at(self, x, z):
        fu = np.clip((np.asarray(x) - X0) / self.step, 0, self.nu - 1.001)
        fv = np.clip((np.asarray(z) - Z0) / self.step, 0, self.nv - 1.001)
        i, k = fu.astype(int), fv.astype(int)
        a, b = (fu - i)[..., None], (fv - k)[..., None]
        F = self.F
        return (F[k, i] * (1 - a) + F[k, i + 1] * a) * (1 - b) + (F[k + 1, i] * (1 - a) + F[k + 1, i + 1] * a) * b


def block_shifts(blocks, polys, lots, reach=2.6, step=0.2):
    """For each block, the shift that lays the walls of its buildings on the lot lines. polys are in the lidar frame."""
    tree = shapely.STRtree(polys)
    n = int(round(reach / step))
    grid = np.arange(-n, n + 1) * step
    raw, wt = np.zeros((len(blocks), 2)), np.zeros(len(blocks))
    curves = []
    for b, block in enumerate(blocks):
        ids = tree.query(block, predicate="intersects")
        ids = [i for i in ids if block.contains(polys[i].centroid)]
        S = np.zeros((len(grid), len(grid)))
        if ids:
            a = np.concatenate([np.asarray(polys[i].exterior.coords)[:-1] for i in ids])
            c = np.concatenate([np.roll(np.asarray(polys[i].exterior.coords)[:-1], -1, 0) for i in ids])
            ln = np.hypot(*(c - a).T)
            k = ln > 3
            a, c, ln = a[k], c[k], ln[k]
            if len(a):
                d, mid = (c - a) / ln[:, None], (a + c) / 2
                e, l = lots.tree.query(shapely.buffer(shapely.points(mid), reach + 1.2), predicate="intersects")
                par = np.abs((d[e] * lots.d[l]).sum(1)) > np.cos(0.09)
                e, l = e[par], l[par]
                nrm = lots.n[l]
                off = ((lots.a[l] - mid[e]) * nrm).sum(1)  # how far the wall must move along nrm to lie on the lot line
                # the score of a shift (tx, tz) is a sum of bumps over lines nx tx + nz tz = off
                TX, TZ = np.meshgrid(grid, grid)
                w = np.minimum(ln[e], 25.0)
                for q in range(0, len(e), 4000):
                    r = nrm[q:q + 4000, 0, None, None] * TX + nrm[q:q + 4000, 1, None, None] * TZ - off[q:q + 4000, None, None]
                    S += (w[q:q + 4000, None, None] * np.exp(-(r / 0.35) ** 2)).sum(0)
                wt[b] = ln.sum()
        curves.append(S)
    # prior: the shifts of the surroundings
    cen = np.array([[p.centroid.x, p.centroid.y] for p in blocks])
    TX, TZ = np.meshgrid(grid, grid)
    prior = np.zeros((len(blocks), 2))
    for it in range(3):
        for b, S in enumerate(curves):
            if wt[b] <= 0:
                raw[b] = prior[b]
                continue
            lam = 0.05 if it == 0 else 0.12
            sc = S / max(S.max(), 1e-9) - lam * ((TX - prior[b, 0]) ** 2 + (TZ - prior[b, 1]) ** 2)
            k, i = np.unravel_index(np.argmax(sc), sc.shape)
            raw[b] = grid[i], grid[k]
        for b in range(len(blocks)):
            d = np.hypot(*(cen - cen[b]).T)
            near = np.argsort(d)[:14]
            near = near[(wt[near] > 60)]
            if len(near):
                prior[b] = np.median(raw[near], 0)
    return raw, wt
