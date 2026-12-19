"""The final ground surface: smooth roads, sidewalks and lots that join them without steps.

  python ground_surface.py [levels]   # WORK/ground_h_{final,lower,upper,deck}.npy, public/data/height.bin + height.json

The four differ near the places in ground_levels.py only: final has the lower street inside the zones and the upper
ground outside, lower and upper continue each across the walls, deck is the upper street with its bridges.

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


def smooth(h, cls, valid=None):
    """The road-level surface of one window. Cells that are not valid belong to another level and count for nothing."""
    road, walk, water, rough = cls == 1, cls == 2, cls == 6, cls == 5
    if valid is None:
        soft = gaussian_filter(h, 1.2)
        ok_ = np.ones(h.shape)
    else:
        ok_ = valid.astype(float)
        m = gaussian_filter(ok_, 1.2)
        soft, _ = fill_nearest(gaussian_filter(np.where(valid, h, 0), 1.2) / np.maximum(m, 1e-9), m > 0.02)
    # lots, yards, parks: light smoothing; rock keeps its detail
    out = np.where(rough, h, soft) - CURB_H
    if walk.any():
        # the kerb itself and building fronts blur into the first cells, so give them less weight
        w = np.where(walk, np.where(binary_erosion(walk), 1.0, 0.25), 0.0) * ok_
        v, m = fit(h, w, S_WALK, 0.08)
        out = np.where(walk, np.where(m > 0.01, v - CURB_H, out), out)
    if road.any():
        w = np.where(road, np.where(binary_erosion(road), 1.0, 0.1), 0.0) * ok_
        v, m = fit(h, w, S_ROAD, 0.05)
        ok = road & (m > 1e-4)
        # carry the road level across the kerb and fade into the block's own height
        near, dist = fill_nearest(np.where(ok, v, 0), ok)
        ext = np.where(m > 0.05, np.where(np.abs(v - near) < 0.08 * np.maximum(dist, 1), v, near), near)
        t = np.exp(-(np.maximum(dist - 0.7, 0) / 2.2) ** 2)
        out = np.where(road, np.where(ok, v, out), out * (1 - t) + ext * t)
    if valid is not None:
        # do not trust the fits further than a step beyond their data
        out, _ = fill_nearest(out, distance_transform_edt(~valid) <= 2.0)
    return np.where(water, 0.0, out)


def _chunk(job):
    k0, i0 = job
    a, b = max(k0 - PADC, 0), min(k0 + CH + PADC, NZ)
    c, d = max(i0 - PADC, 0), min(i0 + CH + PADC, NX)
    out = smooth(np.array(_g["h"][a:b, c:d], float), np.array(_g["c"][a:b, c:d]))
    return k0, i0, out[k0 - a:k0 - a + CH, i0 - c:i0 - c + CH].astype(np.float32)


def levels(H):
    """Second fits around the places with two levels, full size: dict of
    final (the lower street inside the zones, the upper ground elsewhere), lower, upper and deck (bridges included)."""
    import shapely

    import ground_levels as gl

    h0, c0 = np.load(WORK / "ground_h.npy", mmap_mode="r"), np.load(WORK / "ground_class0.npy", mmap_mode="r")
    deck = np.load(WORK / "deck.npy", mmap_mode="r")
    R = {k: H.copy() for k in ("final", "lower", "upper", "deck")}
    P = PADC + 4
    line = shapely.LineString
    for b, names in gl.windows():
        i0, k0, i1, k1 = int(b[0] - X0), int(b[1] - Z0), int(b[2] - X0) + 1, int(b[3] - Z0) + 1
        i1, k1 = min(i1, NX), min(k1, NZ)
        sl = np.s_[max(k0 - P, 0):min(k1 + P, NZ), max(i0 - P, 0):min(i1 + P, NX)]
        zz, xx = np.mgrid[sl]
        x, z = (xx + X0).ravel(), (zz + Z0).ravel()

        def inside(g):
            return shapely.contains_xy(g, x, z).reshape(xx.shape)

        h, c, dk = np.array(h0[sl], float), np.array(c0[sl]), np.array(deck[sl], float)
        W = [w for n in names for w in gl.walls(n)]
        near = shapely.unary_union([w.buffer(1.0) for w in W] + [w.buffer(2.5) for n in names for w in gl.walls(n, "p")])
        above = inside(shapely.unary_union([gl.one_side(w, gl.REACH, False) for w in W] + [near]))
        below = inside(shapely.unary_union([gl.one_side(w, gl.REACH, True) for w in W] + [near] +
                                          [gl.one_side(w, gl.PORTAL.get(n, 4.0), False) for n in names for w in gl.walls(n, "p")]))
        zone = shapely.unary_union([gl.zone_poly(n) for n in names])
        inz, near = inside(zone), inside(near)
        decks = [(n, d) for n, d in gl.DECKS.items() if d["zone"] in names]
        # the lower level: what lies under a bridge is street, unless it is water. The survey has no points there and
        # slopes up to the bridge's ends, so those cells say nothing
        cl, bad = c.copy(), np.zeros(c.shape, bool)
        for n in names:
            for kind, g in gl.UNDER.get(n, []):
                g = gl.zone_poly(n) if g is None else gl.deck_poly(n) if g == "deck" else g
                m = inside(g.intersection(gl.zone_poly(n)))
                cl[m] = np.where((cl[m] == 6) | (kind == "water"), 6, 1 if kind == "road" else 2)
        for n, d in decks:
            bad |= inside(gl.deck_poly(n).intersection(shapely.unary_union([w.buffer(gl.SMEAR) for w in gl.walls(d["zone"])])))
        L = smooth(h, cl, ~above & ~bad | inz & ~near & ~bad)
        # nor does it know exactly where the bridges end
        ends = shapely.unary_union([w.intersection(gl.deck_poly(n).buffer(1.5)) for n, d in decks for w in gl.walls(d["zone"])]).buffer(3.5)
        below |= inside(ends)
        # the upper level, without and with the bridges
        A = smooth(h, c, ~below)
        cu, hu, valid, band = c.copy(), h.copy(), ~below, np.zeros(c.shape, bool)
        for n, d in decks:
            Z = gl.zone_poly(d["zone"]).buffer(1.0)
            band |= inside(shapely.unary_union([gl.one_side(line(d["left"]).intersection(Z), gl.REACH, True),
                                                gl.one_side(line(d["right"]).intersection(Z), gl.REACH, False)]))
        for n, d in decks:
            m = inside(gl.deck_strip(n)) & (inz | near)
            band &= ~m
            got = m & np.isfinite(dk)
            hu[got] = dk[got]
            valid[m] = got[m]
            cu[m] = 1
        cu[(band | inz) & (cu == 6)] = 0
        D = smooth(hu, cu, valid & ~band)
        core = np.s_[k0 - sl[0].start:k1 - sl[0].start, i0 - sl[1].start:i1 - sl[1].start]
        full = np.s_[k0:k1, i0:i1]
        up = np.where(band, A, D)
        for k, v in dict(final=np.where(inz, L, up), lower=np.where(inz | above | bad, L, up), upper=up, deck=D).items():
            R[k][full] = v[core]
        far = ~inside(zone.buffer(REACH_FAR))
        far = far[core]
        dif = np.abs(up[core] - H[full])[far]
        print(f"levels {'+'.join(names)}: {inz.sum()} cells below, {dif.max() if dif.size else 0:.3f} m change outside")
    return R


REACH_FAR = 28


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
    np.save(WORK / "ground_h_base.npy", H)
    finish(H)


def finish(H):
    for k, a in levels(H).items():
        assert np.isfinite(a).all()
        tmp = WORK / f"ground_h_{k}.tmp.npy"
        np.save(tmp, a)
        tmp.replace(WORK / f"ground_h_{k}.npy")
        if k == "final":
            write_height_bin(a)


if __name__ == "__main__":
    if sys.argv[1:] == ["levels"]:
        finish(np.load(WORK / "ground_h_base.npy"))
    else:
        main()
