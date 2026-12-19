"""The final ground surface: smooth roads, sidewalks and lots that join them without steps.

  python ground_surface.py   # WORK/ground_h_final.npy, public/data/height.bin + height.json

H is the *road level* everywhere: the true surface is H on roads and water and H + CURB_H on everything
that stands behind a kerb. It is continuous across the kerb line, so kerbs are always CURB_H high.

Roads: a robust, moving, second-order local fit (Gaussian weights, only road cells count) to the 1 m lidar
DEM. The quadratic terms keep the crests at intersections that a plain blur would shave off.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import binary_erosion, correlate1d, distance_transform_edt, gaussian_filter

from common import CORE, OUT, WORK
from heightfield import NX, NZ, X0, Z0

CURB_H = 0.15
PROCS = int(os.environ.get("SF_PROCS", 18))
CH, PADC = 512, 40            # chunk and overlap in cells
S_ROAD, S_WALK = 4.0, 3.0     # Gaussian sigma of the fits, metres

_g = {}


def rasterize(polys, dtype=np.uint8, value=None, all_touched=False):
    from rasterio.features import rasterize as rz
    from rasterio.transform import Affine

    shapes = [(p, 1 if value is None else value[i]) for i, p in enumerate(polys)]
    t = Affine(1, 0, X0 - 0.5, 0, 1, Z0 - 0.5)
    if not shapes:
        return np.zeros((NZ, NX), dtype)
    return rz(shapes, (NZ, NX), transform=t, dtype=dtype, all_touched=all_touched)


def fit(h, w, sigma, c, iters=3, ridge=(2e-3, 2e-3)):
    """Local quadratic fit around every cell, weights w. Returns the value of the fit and the support."""
    r = int(np.ceil(3 * sigma))
    u = np.arange(-r, r + 1, dtype=float)
    g = np.exp(-u * u / (2 * sigma * sigma))
    g /= g.sum()
    s = u / sigma                      # scaled offsets keep the system well conditioned
    k = [g * s ** a for a in range(5)]
    ab = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    base, ww = np.median(h), w.astype(float)
    h0 = h - base
    fitv = None
    for it in range(iters):
        if it:
            res = (h0 - fitv) / c
            ww = w / (1 + res * res) ** 2
        rows = {}
        need = {(a1 + a2, b1 + b2) for a1, b1 in ab for a2, b2 in ab}
        for b in range(5):
            tz = correlate1d(ww, k[b], axis=0, mode="nearest")
            for a in range(5 - b):
                if (a, b) in need:
                    rows[a, b] = correlate1d(tz, k[a], axis=1, mode="nearest")
        rhs = np.empty(h.shape + (6,))
        wh = ww * h0
        for i, (a, b) in enumerate(ab):
            rhs[..., i] = correlate1d(correlate1d(wh, k[b], axis=0, mode="nearest"), k[a], axis=1, mode="nearest")
        A = np.empty(h.shape + (6, 6))
        for i, (a1, b1) in enumerate(ab):
            for j, (a2, b2) in enumerate(ab):
                A[..., i, j] = rows[a1 + a2, b1 + b2]
        m = rows[0, 0]
        good = m > 1e-4
        for i in range(1, 6):
            A[..., i, i] += (ridge[0] if i < 3 else ridge[1]) * m
        val = np.full(h.shape, np.nan)
        sol = np.linalg.solve(A[good], rhs[good][..., None])[..., 0]
        val[good] = sol[:, 0]
        fitv = np.where(good, val, 0)
        if it == iters - 1:
            return fitv + base, np.where(good, m, 0)


def fill_nearest(a, ok):
    if ok.all():
        return a, np.zeros(a.shape)
    d, idx = distance_transform_edt(~ok, return_indices=True)
    return a[tuple(idx)], d


def _init():
    _g["h"] = np.load(WORK / "ground_h.npy", mmap_mode="r")
    _g["c"] = np.load(WORK / "ground_class0.npy", mmap_mode="r")


def _chunk(job):
    k0, i0 = job
    a, b = max(k0 - PADC, 0), min(k0 + CH + PADC, NZ)
    c, d = max(i0 - PADC, 0), min(i0 + CH + PADC, NX)
    h = np.array(_g["h"][a:b, c:d], float)
    cls = np.array(_g["c"][a:b, c:d])
    road, walk, water, rough = cls == 1, cls == 2, cls == 6, cls == 5
    out = np.array(h)
    # lots, yards, parks: light smoothing; rock keeps its detail
    soft = gaussian_filter(h, 1.2)
    out = np.where(rough, h, soft) - CURB_H
    if walk.any():
        # the kerb itself and building fronts blur into the first cells, so give them less weight
        w = np.where(walk, np.where(binary_erosion(walk), 1.0, 0.25), 0.0)
        v, m = fit(h, w, S_WALK, 0.08)
        out = np.where(walk, np.where(m > 0.01, v - CURB_H, out), out)
    if road.any():
        w = np.where(road, np.where(binary_erosion(road), 1.0, 0.1), 0.0)
        v, m = fit(h, w, S_ROAD, 0.05)
        ok = road & (m > 1e-4)
        # carry the road level across the kerb and fade into the block's own height
        near, dist = fill_nearest(np.where(ok, v, 0), ok)
        ext = np.where(m > 0.05, np.where(np.abs(v - near) < 0.08 * np.maximum(dist, 1), v, near), near)
        t = np.exp(-(np.maximum(dist - 0.7, 0) / 2.2) ** 2)
        out = np.where(road, np.where(ok, v, out), out * (1 - t) + ext * t)
    out = np.where(water, 0.0, out)
    return k0, i0, out[k0 - a:k0 - a + CH, i0 - c:i0 - c + CH].astype(np.float32)


def class0():
    """Coarse classes for the smoothing: 1 road, 2 sidewalk or island, 5 keep detail, 6 water, 0 the rest."""
    import shapely

    D = pickle.load(open(WORK / "ground_faces.pkl", "rb"))
    from ground_curbs import buildings, parcels

    lab, faces = D["label"], D["faces"]
    cls = np.zeros((NZ, NX), np.uint8)
    solid = rasterize([f for f, l in zip(faces, lab) if l in ("block", "island", "sliver")])
    par = rasterize([g for g, _ in parcels()])
    bld = rasterize([g for g, _ in buildings()])
    d_road = distance_transform_edt(solid > 0)
    cls[(solid > 0) & (par == 0) & (bld == 0) & (d_road < 14)] = 2
    cls[rasterize([f for f, l in zip(faces, lab) if l == "island"]) > 0] = 2
    cls[rasterize([f for f, l in zip(faces, lab) if l == "road"]) > 0] = 1
    cls[rasterize([f for f, l in zip(faces, lab) if l == "water"]) > 0] = 6
    ys, xs = np.mgrid[0:NZ, 0:NX]
    ch = (np.hypot(xs + X0 + 2010, ys + Z0 + 1470) < 170) & (cls == 0) & (bld == 0)
    cls[ch] = 5
    # outside the curb data's domain: whatever is not a parcel is street
    x0, z0, x1, z1 = shapely.unary_union([shapely.box(*f.bounds) for f in faces]).bounds
    out = np.ones((NZ, NX), bool)
    out[int(z0 - Z0) + 1:int(z1 - Z0), int(x0 - X0) + 1:int(x1 - X0)] = False
    cls[out] = np.where(par[out] > 0, 0, 1)
    nod = np.load(WORK / "ground_nodata.npy")
    cls[out & nod] = 6
    return cls


def write_height_bin(H):
    """2 m grid, uint16, over the core plus 64 m."""
    m, st = 64, 2
    i0, i1 = int(CORE[0] - m - X0), int(CORE[2] + m - X0)
    k0, k1 = int(CORE[1] - m - Z0), int(CORE[3] + m - Z0)
    a = H[k0:k1 + 1:st, i0:i1 + 1:st]
    lo, hi = float(np.floor(a.min())), float(np.ceil(a.max()))
    q = np.rint((a - lo) / (hi - lo) * 65535).astype("<u2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "height.bin").write_bytes(q.tobytes())
    (OUT / "height.json").write_text(json.dumps(dict(
        x0=X0 + i0, z0=Z0 + k0, step=st, nx=a.shape[1], nz=a.shape[0], base=lo, scale=(hi - lo) / 65535, curb=CURB_H,
        note="row k is z = z0 + k*step (south to north); y = base + q*scale; road level, add curb behind kerbs")))
    print("height.bin", a.shape, f"{(hi - lo) / 65535 * 1000:.1f} mm steps", file=sys.stderr)


def main():
    cls = class0()
    np.save(WORK / "ground_class0.npy", cls)
    H = np.empty((NZ, NX), np.float32)
    jobs = [(k, i) for k in range(0, NZ, CH) for i in range(0, NX, CH)]
    with Pool(PROCS, _init) as p:
        for k0, i0, v in p.imap_unordered(_chunk, jobs):
            H[k0:k0 + v.shape[0], i0:i0 + v.shape[1]] = v
    assert np.isfinite(H).all()
    tmp = WORK / "ground_h_final.tmp.npy"
    np.save(tmp, H)
    tmp.replace(WORK / "ground_h_final.npy")
    write_height_bin(H)


if __name__ == "__main__":
    main()
