"""The final ground surface: smooth roads, planar sidewalks, and lots that join them or stand behind a wall.

  python ground_surface.py [levels|walls]   # after ground_classes.py
  -> WORK/ground_h_{final,street,road,lot,lower,upper,deck}.npy, WORK/ground_walls.pkl, public/data/height.bin + height.json

street  roads and sidewalks, running on smoothly into the lots
road    the same with the roads' crown (ground_crown.py); top: with the gutters as well
lot     the same, but behind a retaining wall (ground_walls.py) the lot's own level up to the wall
final   what one stands on: lot behind the walls, top elsewhere; for everyone who places things
lower, upper, deck   differ from street near the places in ground_levels.py only: street has the lower street inside the
        zones and the upper ground outside, lower and upper continue each across the walls, deck is the upper street with its bridges

H is the *road level* everywhere: the true surface is H on roads and water and H + CURB_H on everything
that stands behind a kerb. It is continuous across the kerb line, so kerbs are always CURB_H high.

Roads: a robust, moving, second-order local fit (Gaussian weights, only road cells count) to the 1 m lidar
DEM. The quadratic terms keep the crests at intersections that a plain blur would shave off.

Sidewalks: a plane that rises CROSS from the kerb, whose height comes from the road. The lidar says nothing about them
up to WIDE metres from the kerb, because hedges, stoops and walls beside a 3 m strip bend a 1 m grid. Wide plazas follow the lidar.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import (binary_dilation, binary_erosion, correlate1d, distance_transform_edt, gaussian_filter, label,
                           maximum_filter, median_filter)
from scipy.spatial import cKDTree

import ground_profile as gp
from common import CORE, OUT, WORK
from ground_io import put
from heightfield import NX, NZ, X0, Z0

CURB_H = gp.CURB_H
PROCS = int(os.environ.get("SF_PROCS", 18))
CH, PADC = 512, 40            # chunk and overlap in cells
S_ROAD, S_WALK = 4.0, 3.0     # Gaussian sigma of the fits, metres
CROSS = gp.CROSS              # cross slope of a sidewalk
WIDE = (5.5, 9.0)             # from here to there a wide sidewalk turns from the kerb's plane to the lidar's surface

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
    _g["h"] = np.load(WORK / "ground_h_in.npy", mmap_mode="r")
    _g["c"] = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    _g["s"] = np.load(WORK / "ground_sides.npy", mmap_mode="r")


def soft_ground(h, valid=None):
    """Lots, yards, parks: lightly smoothed terrain."""
    if valid is None:
        return gaussian_filter(h, 1.2)
    m = gaussian_filter(valid.astype(float), 1.2)
    return fill_nearest(gaussian_filter(np.where(valid, h, 0), 1.2) / np.maximum(m, 1e-9), m > 0.02)[0]


def from_kerbs(road_h, road, street, flat, solid, near):
    """Height of the sidewalk plane on the cells `near`: the kerb's height, averaged over the block's kerb with weights that fall
    with the distance (so that the two sides of a corner blend), plus the cross slope. NaN where no kerb is within 30 m."""
    lab, _ = label(solid)
    P, V, L = [], [], []
    for ax in (0, 1):
        for up in (False, True):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[ax], b[ax] = slice(1, None) if up else slice(None, -1), slice(None, -1) if up else slice(1, None)
            a, b = tuple(a), tuple(b)                       # a: the road's cell, b: the raised one beside it
            k, i = np.nonzero(road[a] & street[b] & np.isfinite(road_h[a]) & np.isfinite(road_h[b]))
            if not len(k):
                continue
            ka, ia, kb, ib = k + a[0].indices(road.shape[0])[0], i + a[1].indices(road.shape[1])[0], \
                k + b[0].indices(road.shape[0])[0], i + b[1].indices(road.shape[1])[0]
            P.append(np.column_stack([(ka + kb) / 2, (ia + ib) / 2]))
            V.append((road_h[ka, ia] + road_h[kb, ib]) / 2)
            L.append(lab[kb, ib])
    out, dist = np.full(road.shape, np.nan), np.full(road.shape, np.inf)
    if not P:
        return out, dist
    P, V, L = np.concatenate(P), np.concatenate(V), np.concatenate(L)
    o = np.argsort(L, kind="stable")
    P, V, L = P[o], V[o], L[o]
    qk, qi = np.nonzero(near)
    ql = lab[qk, qi]
    oq = np.argsort(ql, kind="stable")
    qk, qi, ql = qk[oq], qi[oq], ql[oq]
    ids = np.unique(L)
    s0, s1 = np.searchsorted(L, ids), np.searchsorted(L, ids, side="right")
    q0, q1 = np.searchsorted(ql, ids), np.searchsorted(ql, ids, side="right")
    for a, b, c, d in zip(s0, s1, q0, q1):
        if d <= c:
            continue
        n = min(b - a, 48)
        q = np.column_stack([qk[c:d], qi[c:d]]).astype(float)
        r, j = cKDTree(P[a:b]).query(q, k=[*range(1, n + 1)], distance_upper_bound=30.0)
        ok = np.isfinite(r)
        j = np.where(ok, j, 0)
        w = np.where(ok, 1 / (np.where(ok, r, 1) + 0.25) ** 3, 0)
        sw = w.sum(1)
        good = sw > 0
        out[qk[c:d][good], qi[c:d][good]] = (w * V[a:b][j]).sum(1)[good] / sw[good]
        dist[qk[c:d], qi[c:d]] = r[:, 0]
    d = np.minimum(np.where(np.isfinite(dist), dist, 0), 6.0)
    return out + np.where(flat, 0.0, CROSS) * d, dist


def back_to_lidar(h, v, on, lim):
    """The fits are for streets. Where they miss the lidar by more than lim over a wider patch (islands that are really banks of
    a freeway, a road's end above a ledge, a tunnel's mouth) the lidar is right: what to add to the fit v there.
    The outermost cells say little, walls beside the street smear into them: they follow the lidar only where the fit has left
    the cells inside of them and the lidar has not."""
    inner = binary_erosion(on)
    if not inner.any():
        return np.zeros(v.shape)

    def soft(r):
        a = np.abs(r)
        return np.where(a > lim, r - np.sign(r) * lim * lim / np.maximum(a, lim), 0)

    add = np.where(inner, soft(median_filter(fill_nearest(h - v, inner)[0], 5)), 0)
    if add.any():
        add = gaussian_filter(add, 1.0) / np.maximum(gaussian_filter(inner.astype(float), 1.0), 0.3)
    near = fill_nearest(v + add, inner)[0]
    edge = on & ~inner & (np.abs(h - near) < np.abs(v + add - near))
    return np.where(on, add + np.where(edge, soft(h - v - add), 0), 0)


def apart(h, w, sigma, c, side):
    """`fit` with the streets above and below a bank each by itself. side: 1 above the bank, 2 below it, 0 neither."""
    v, m = fit(h, w, sigma, c)
    r = int(np.ceil(3 * sigma)) + 1
    for s in (1, 2) if side is not None else ():
        k, i = np.nonzero(side == s)
        if len(k):
            b = np.s_[max(k.min() - r, 0):k.max() + r + 1, max(i.min() - r, 0):i.max() + r + 1]
            v2, m2 = fit(h[b], w[b] * (side[b] != 3 - s), sigma, c)
            q = (side[b] == s) & (m2 > 1e-4)
            v[b][q], m[b][q] = v2[q], m2[q]
    return v, m


def smooth(h, cls, valid=None, side=None):
    """The road-level surface of one window. Cells that are not valid belong to another level and count for nothing.
    Classes: 1 road, 2 sidewalk, 3 island, 5 keep detail, 6 water, 0 the rest. side: see `apart`."""
    road, walk, isl, water, rough = (cls == c for c in (1, 2, 3, 6, 5))
    street = walk | isl
    ok_ = np.ones(h.shape) if valid is None else valid.astype(float)
    low = soft_ground(h, valid) - CURB_H
    out = np.where(rough, h - CURB_H, low)
    # paving after the lidar
    if street.any():
        # the kerb itself and building fronts blur into the first cells, so give them less weight
        w = np.where(street, np.where(binary_erosion(street), 1.0, 0.25), 0.0) * ok_
        v, m = apart(h, w, S_WALK, 0.08, side)
        out = np.where(street & (m > 0.01), v - CURB_H, out)
    if road.any():
        w = np.where(road, np.where(binary_erosion(road), 1.0, 0.1), 0.0) * ok_
        v, m = apart(h, w, S_ROAD, 0.05, side)
        ok = road & (m > 1e-4)
        v = v + back_to_lidar(h, np.where(ok, v, h), ok & (ok_ > 0), 0.25)
        near, dist = fill_nearest(np.where(ok, v, 0), ok)
        # the fit runs on across the kerb; further out it may bend away, so keep it near the closest road cell
        ext = np.where(m > 0.05, np.where(dist < 2.5, v, np.clip(v, near - 0.2 * dist, near + 0.2 * dist)), near)
        base = np.where(road, np.where(ok, v, out), out)
        # paving as a plane from the kerb, three cells into the lots as well
        margin = binary_dilation(street, np.ones((3, 3)), iterations=3) & ~road & ~water
        S, d = from_kerbs(np.where(m > 0.05, ext, np.nan), ok, street, isl, ~road & ~water, margin)
        have = np.isfinite(S)
        t = np.exp(-(np.maximum(dist - 0.7, 0) / 0.8) ** 2)              # the kerb line itself keeps the road's height
        S = np.where(have, S * (1 - t) + (ext + np.where(isl, 0, CROSS) * np.minimum(d, 6)) * t, 0)
        x = np.clip((d - WIDE[0]) / (WIDE[1] - WIDE[0]), 0, 1)
        b = x * x * (3 - 2 * x)
        # paving that leaves the street, up a flight of stairs for instance, does so sooner where the plane is far off
        x, y = np.clip((d - 3.8) / 1.7, 0, 1), np.clip((np.abs(S - out) - 0.8) / 0.8, 0, 1)
        b = np.where(have & street, np.maximum(b, x * x * (3 - 2 * x) * y), b)
        paved = np.where(street & have, S * (1 - b) + out * b, base)
        # carry the paving's level into the lots and fade into the lot's own height
        hard = road | street
        edge, dl = fill_nearest(np.where(margin & have & ~street, S, paved), hard | margin & have & (distance_transform_edt(~hard) <= 2.9))
        dl = distance_transform_edt(~hard)
        wide = distance_transform_edt(~(street & (b > 0))) <= 3.0         # beside a wide plaza its own edge is the better guess
        edge = np.where(wide & ~hard, fill_nearest(paved, hard)[0], edge)
        t = np.exp(-(np.maximum(dl - 1.6, 0) / 2.0) ** 2)
        shelf = out * (1 - t) + edge * t
        # on a slope that would be a shelf, or a ditch, beside the street: there the terrain keeps its shape and only what it misses the
        # paving by at the edge fades out. The nearer of the two to the survey wins.
        slope = out + fill_nearest(paved - low, hard)[0] * t
        w = np.clip((np.abs(shelf - out) - np.abs(slope - out)) / 0.4, 0, 1)
        out = np.where(hard, paved, shelf + (slope - shelf) * w * w * (3 - 2 * w))
    if isl.any():
        out = out + back_to_lidar(h - CURB_H, out, isl & (ok_ > 0), 0.4)
    if valid is not None:
        # do not trust the fits further than a step beyond their data
        out, _ = fill_nearest(out, distance_transform_edt(~valid) <= 2.0)
    return np.where(water, 0.0, out)


def _chunk(job):
    k0, i0 = job
    a, b = max(k0 - PADC, 0), min(k0 + CH + PADC, NZ)
    c, d = max(i0 - PADC, 0), min(i0 + CH + PADC, NX)
    out = smooth(np.array(_g["h"][a:b, c:d], float), np.array(_g["c"][a:b, c:d]), side=np.array(_g["s"][a:b, c:d]))
    return k0, i0, out[k0 - a:k0 - a + CH, i0 - c:i0 - c + CH].astype(np.float32)


def levels(H):
    """Second fits around the places with two levels, full size: dict of
    final (the lower street inside the zones, the upper ground elsewhere), lower, upper and deck (bridges included)."""
    import shapely

    import ground_levels as gl

    h0, c0 = np.load(WORK / "ground_h_in.npy", mmap_mode="r"), np.load(WORK / "ground_class0.npy", mmap_mode="r")
    s0 = np.load(WORK / "ground_sides.npy", mmap_mode="r")
    deck = np.load(WORK / "deck.npy", mmap_mode="r")
    R = {k: H.copy() for k in ("final", "lower", "upper", "deck")}
    P = PADC + 4
    line = shapely.LineString
    for b, names in gl.windows():
        i0, k0, i1, k1 = int(b[0] - X0), int(b[1] - Z0), int(b[2] - X0) + 1, int(b[3] - Z0) + 1
        i1, k1 = min(i1, NX), min(k1, NZ)
        if i1 + P <= 0 or k1 + P <= 0 or i0 - P >= NX or k0 - P >= NZ:
            continue                                         # not in this core (SF_CORE)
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
        for n in names:
            if n in gl.VOID:
                bad |= inside(gl.VOID[n])
            if n in gl.BLUR:
                below |= inside(gl.BLUR[n])
        for n, d in decks:
            bad |= inside(gl.deck_poly(n).intersection(shapely.unary_union([w.buffer(gl.SMEAR) for w in gl.walls(d["zone"])])))
        sd = np.array(s0[sl])
        L = smooth(h, cl, ~above & ~bad | inz & ~near & ~bad, sd)
        # nor does it know exactly where the bridges end
        ends = shapely.unary_union([w.intersection(gl.deck_poly(n).buffer(1.5)) for n, d in decks for w in gl.walls(d["zone"])]).buffer(3.5)
        below |= inside(ends)
        # the upper level, without and with the bridges
        A = smooth(h, c, ~below, sd)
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
        D = smooth(hu, cu, valid & ~band, sd)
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


def with_piers():
    """The survey's terrain, with the decks of those piers that it left out (it shows the water under them)."""
    import shapely

    from ground_curbs import piers
    from ground_osm import load

    h = np.load(WORK / "ground_h.npy")
    dsm = np.load(WORK / "dsm.npy", mmap_mode="r")
    for g in piers(load()[1]):
        m = rasterize([g.buffer(0.7)]) > 0
        core_ = rasterize([g.buffer(-1.5)]) > 0
        if core_.sum() < 20 or np.median(h[core_]) > 1.5:
            continue
        top = float(np.nanpercentile(dsm[core_], 30))
        h[m & (h < 1.5)] = top
        print(f"pier at {shapely.centroid(g)}: deck at {top:.2f} m")
    return h


def fill_shafts(h, cls):
    """Stairs down to the trains, lifts and open vaults: the survey looks into them. The paving goes on above; whoever wants the opening cuts it."""
    from scipy.ndimage import grey_closing, label, maximum

    import ground_levels as gl

    up = grey_closing(h, (13, 13)) - h
    lab, n = label((up > 0.4) & (cls >= 1) & (cls <= 2) & (rasterize([gl.zones_union().buffer(14)]) == 0), np.ones((3, 3)))
    ok = np.r_[False, (maximum(up, lab, np.arange(1, n + 1)) > 2.2) & (np.bincount(lab.ravel(), minlength=n + 1)[1:] < 260)]
    print(f"shafts closed: {ok.sum()}")
    return np.where(ok[lab], h + up, h).astype(np.float32)


DRIVEN = ("primary", "secondary", "tertiary", "unclassified", "residential", "primary_link", "secondary_link", "tertiary_link", "motorway_link")


def cell(p):
    return np.clip(np.rint(p[..., 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(p[..., 0] - X0).astype(int), 0, NX - 1)


def lift(out, H, p, want, width, down=False, spare=None):
    """Gives a street with the middle line p (a point a metre) the heights `want` there; crown and crossfall stay. down: it may be lowered as well.
    spare: not these places."""
    import shapely

    d = np.gradient(p, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    b = shapely.LineString(p).buffer(width, cap_style="flat")
    x0, z0, x1, z1 = (int(v) for v in b.bounds)
    zz, xx = np.mgrid[z0:z1 + 2, x0:x1 + 2]
    m = shapely.contains_xy(b if spare is None else b.difference(spare), xx.ravel(), zz.ravel())
    if not m.any():
        return
    g = np.column_stack([xx.ravel()[m], zz.ravel()[m]]).astype(float)
    k = np.argmin(((g[:, None] - p[None]) ** 2).sum(-1), 1)
    along, at = np.clip(k + ((g - p[k]) * d[k]).sum(1), 0, len(p) - 1), np.arange(len(p))
    w = cell(g)
    was, new = np.interp(along, at, H[cell(p)]), np.interp(along, at, want)
    raw = H[w] - was
    side = raw * (1 if down else np.clip((len(p) - 1 - along) / 4, 0, 1))       # close to the bridge the ground says nothing about the street
    y = np.where(np.abs(raw) < 1.5, new + np.clip(side, -0.35, 0.35) + (side - np.clip(side, -0.35, 0.35)) * (np.abs(new - was) < 0.02), H[w])
    y = H[w] + (y - H[w]) * np.clip((width + 0.5 - np.hypot(*(g - p[k]).T)) / 2, 0, 1)
    out[w] = np.where(np.abs(new - was) < 0.02, out[w], y if down else np.maximum(out[w], y))


def ease(H):
    """No street climbs a step: where the middle of one rises more than half a metre in a metre, it gets a ramp between the two levels.
    Not beside bridges, nor where the step is higher than a ramp could take: there the line on the map runs over a wall."""
    import shapely

    import ground_levels as gl
    from ground_osm import load

    deck, cls = np.load(WORK / "deck.npy", mmap_mode="r"), np.load(WORK / "ground_class0.npy")
    zones = gl.zones_union().buffer(6)
    shapely.prepare(zones)
    out, n = H.copy(), 0
    for g, t in load()[0]:
        if t.get("highway") not in DRIVEN + ("service", "living_street") or t.get("bridge", "no") != "no" or t.get("tunnel", "no") != "no" or g.length < 6:
            continue
        p = shapely.get_coordinates(shapely.line_interpolate_point(g, np.arange(0, g.length)))
        h = H[cell(p)]
        s = np.abs(np.diff(h))
        if s.max() < 0.5 or shapely.intersects_xy(zones, p).any() or np.isfinite(np.asarray(deck)[cell(p)]).any():
            continue
        lim = float(np.clip(np.percentile(s, 80) + 0.05, 0.25, 0.36))
        a = lim * np.abs(np.subtract.outer(np.arange(len(p)), np.arange(len(p))))
        new = ((h + a).min(1) + (h - a).max(1)) / 2
        on = np.r_[0, np.abs(new - h) > 0.02, 0]
        for i, j in zip(np.flatnonzero(np.diff(on) > 0), np.flatnonzero(np.diff(on) < 0)):
            i, j = max(i - 1, 0), min(j + 1, len(p))
            if j - i > 2 and (cls[cell(p[i:j])] == 1).mean() > 0.6 and np.abs(np.diff(h[i:j])).max() > 0.5 and np.abs(new - h)[i:j].max() < 0.9:
                lift(out, H, p[i:j], new[i:j], 3.5 if t["highway"] == "service" else 7.5, True)
                n += 1
    print(f"steps in streets: {n}, {int((np.abs(out - H) > 0.05).sum())} m2 changed, at most {float(np.abs(out - H).max()):.2f} m")
    return out


def meet_decks(H, back=12):
    """The fit pulls a street down just before its bridge, because the ground below the bridge is so near: from `back` m before the deck on, the
    street goes straight to where the deck begins. Where a bridge is hidden by a freeway above it, the street behind is raised to its end."""
    import shapely

    import ground_levels as gl
    import ground_under
    from ground_osm import load

    deck = np.load(WORK / "deck.npy", mmap_mode="r")
    zones = gl.zones_union().buffer(6)
    shapely.prepare(zones)
    ways = [(np.asarray(g.coords)[:, :2], t) for g, t in load()[0] if t.get("highway") in DRIVEN]
    at = {}
    for i, (c, _) in enumerate(ways):
        for e in (0, -1):
            at.setdefault(tuple(c[e].round(1)), []).append((i, e))

    lines = [shapely.LineString(c) for c, _ in ways]
    tree = shapely.STRtree(lines)

    def below(p, want, width):
        """Streets that cross this one at least 2.5 m lower."""
        l, got = shapely.LineString(p), []
        for j in tree.query(l, predicate="dwithin", distance=width):
            if ways[j][1].get("bridge", "no") != "no":
                continue
            c = shapely.get_coordinates(shapely.segmentize(lines[j].intersection(l.buffer(width)), 1.0))
            if len(c) < 2:
                continue
            u = unit(c[-1] - c[0]) @ unit(p[-1] - p[0])
            if abs(u) < 0.8 and np.median(H[cell(c)]) < np.median(want) - 2.5:
                got.append(lines[j].buffer(8.0))
        return shapely.unary_union(got) if got else None

    def unit(v):
        return v / max(np.hypot(*v), 1e-6)

    def onward(i, e, far=30.0):
        """The points of the street that goes on most nearly straight from end e of way i."""
        c = ways[i][0] if e else ways[i][0][::-1]
        line, u, k = [c[-1]], unit(c[-1] - c[-2]), i
        while len(line) < 2 or shapely.LineString(line).length < far:
            best = None
            for j, f in at.get(tuple(np.round(line[-1], 1)), ()):
                b = ways[j][0] if f == 0 else ways[j][0][::-1]
                v = unit(b[1] - b[0]) @ u
                if j != k and v > 0.8 and (best is None or v > best[0]):
                    best = v, b, j
            if best is None or len(line) > 60:
                break
            line += list(best[1][1:])
            u, k = unit(line[-1] - line[-2]), best[2]
        return line[1:]

    out, n = H.copy(), 0
    hidden = ground_under.bridges(deck, H)
    put(WORK / "ground_under.pkl", hidden)
    for b in hidden:
        k = max(b["last"] - 2, 0)
        q, want, width = b["p"][k:][::-1], b["y"][k:][::-1].copy(), float(b["w"].max()) + 1
        want[-2:] -= 0.3
        lift(out, H, q, want, width, spare=below(q, want, width))
        print(f"{b['name']}: {b['last']} m of bridge below another one, the street behind it raised by at most {float((want - H[cell(q)])[:-2].max(initial=0)):.1f} m")
    H = out.copy()
    for i, (c, t) in enumerate(ways):
        q = shapely.get_coordinates(shapely.segmentize(shapely.LineString(c), 2.0))
        if not np.isfinite(np.asarray(deck)[cell(q)]).any():
            continue
        full = np.array(onward(i, 0)[::-1] + list(c) + onward(i, -1))
        width = max(1.8 * float(str(t.get("lanes", "2")).split(";")[0]), 3.6) + 3.5
        for path in (full, full[::-1]):                                          # towards the bridge each time
            l = shapely.LineString(path)
            p = shapely.get_coordinates(shapely.line_interpolate_point(l, np.arange(0, l.length)))
            if len(p) < back + 4:
                continue
            d = np.gradient(p, axis=0)
            d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
            q = p[:, None] + np.column_stack([d[:, 1], -d[:, 0]])[:, None] * np.arange(-2, 3)[None, :, None]
            dk, hh = np.asarray(deck)[cell(q)], H[cell(p)]
            some = np.isfinite(dk).sum(1) > 2
            dk = np.where(some, np.nanmedian(np.where(some[:, None], dk, 0), 1), np.nan)
            on = some & (dk - hh > 0.12)
            for k in np.flatnonzero(on[back:] & ~on[back - 1:-1]) + back:           # the first metre of a deck
                r = np.arange(k - back, k + 1)
                y1, y0 = hh[r[0]], dk[k:k + 2][np.isfinite(dk[k:k + 2])].min()
                line = y1 + (y0 - y1) * np.arange(back + 1) / back
                if on[r[:-1]].any() or abs(y1 - y0) > 2.5 or (line - hh[r])[:-1].max() < 0.08 or shapely.intersects_xy(zones, p[r]).any():
                    continue
                # and a little on below it, so that no gap is left between the street's mesh and the deck's
                r2 = np.arange(k + 1, min(k + 3, len(p)))
                r2 = r2[np.isfinite(dk[r2])]
                r2, line = np.r_[r, r2], np.r_[line, dk[r2] - 0.3]
                lift(out, H, p[r2], line, width, spare=below(p[r2], line, width))
                n += 1
    print(f"streets lifted to their bridges: {n}, {int((out - H > 0.05).sum())} m2, at most {float((out - H).max()):.2f} m")
    return out


def class0():
    """Coarse classes for the smoothing: 1 road, 2 sidewalk, 3 island, 5 keep detail, 6 water, 0 the rest."""
    import shapely

    import ground_banks
    import ground_levels as gl
    from ground_curbs import buildings, parcels

    D = pickle.load(open(WORK / "ground_faces.pkl", "rb"))
    lab, faces = D["label"], D["faces"]
    cls = np.zeros((NZ, NX), np.uint8)
    solid = rasterize([f for f, l in zip(faces, lab) if l in ("block", "island", "sliver")])
    par = rasterize([g for g, _ in parcels()])
    bld = rasterize([g for g, _ in buildings()])
    d_road = distance_transform_edt(solid > 0)
    cls[(solid > 0) & (par == 0) & (bld == 0) & (d_road < 14)] = 2
    cls[rasterize([f for f, l in zip(faces, lab) if l == "island"]) > 0] = 3
    cls[rasterize([f for f, l in zip(faces, lab) if l == "road"]) > 0] = 1
    cls[rasterize([f for f, l in zip(faces, lab) if l == "water"]) > 0] = 6
    # the partition knows better where the paving is; under and over bridges it has the lower street, so not there
    S = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    code = dict(road=1, sidewalk=2, brick=2, curbtop=2, tactile=2, median=3, water=6)
    r = rasterize([f[2] for f in S["faces"]], np.uint8, [10 + code.get(f[3], 0) for f in S["faces"]])
    r[rasterize([gl.zones_union().buffer(4)]) > 0] = 0
    r = np.where(r == 0, 255, r - 10)
    # a green island is still an island, unless it is a hillside between two streets, or as large as a block
    wild, isle = (np.load(WORK / "wild.npy") > 0) & (bld == 0), (r == 0) & (cls == 3)
    g = np.gradient(gaussian_filter(np.load(WORK / "ground_h.npy"), 2.0))
    hill = isle & (wild | (np.hypot(*g) > 0.35))
    hill &= distance_transform_edt(distance_transform_edt(hill) <= 2.5) <= 4
    hill |= isle & (distance_transform_edt(distance_transform_edt(cls == 3) <= 8) <= 10)
    r = np.where((r == 0) & (cls == 3) & ~hill, 3, np.where((r == 2) & (cls == 3), 3, r))
    cls = np.where(r == 255, cls, r).astype(np.uint8)
    # hills that nobody has graded keep every bump
    cls[wild & (cls == 0)] = 5
    # a stray cell of paving in there is a sliver of the partition; smoothed as paving it stands out as a lump
    lab, n = label((cls >= 1) & (cls <= 3), np.ones((3, 3)))
    small = np.bincount(lab.ravel(), minlength=n + 1) <= 12
    small[0] = False
    crumb = small[lab]
    cls[crumb & (maximum_filter(np.where(crumb, 0, cls), 3 + 2 * 3) == 5)] = 5
    # the kerb round a bank between two streets is no sidewalk: the paving above would take its height from the street below
    cls[ground_banks.load()] = 0
    # outside the curb data's domain: whatever is not a parcel is street
    x0, z0, x1, z1 = shapely.unary_union([shapely.box(*f.bounds) for f in faces]).bounds
    out = np.ones((NZ, NX), bool)
    out[int(z0 - Z0) + 1:int(z1 - Z0), int(x0 - X0) + 1:int(x1 - X0)] = False
    cls[out] = np.where(par[out] > 0, 0, 1)
    nod = np.load(WORK / "ground_nodata.npy")
    cls[out & nod] = 6
    return cls


def shore():
    """Cells of the bay within three metres of land, and for each the cell of land next to it: (2, n) places in the height fields."""
    bay = (np.load(WORK / "ground_class0.npy", mmap_mode="r") == 6) & (np.load(WORK / "ground_h_street.npy", mmap_mode="r") == 0)
    d, (r, c) = distance_transform_edt(bay, return_indices=True)
    a = np.flatnonzero(bay & (d < 3.5))
    return np.array([a, (r * bay.shape[1] + c).ravel()[a]])


def write_height_bin(H):
    """2 m grid, uint16, over the core plus 64 m."""
    m, st = 64, 2
    i0, i1 = int(CORE[0] - m - X0), int(CORE[2] + m - X0)
    k0, k1 = int(CORE[1] - m - Z0), int(CORE[3] + m - Z0)
    a = H[k0:k1 + 1:st, i0:i1 + 1:st]
    lo, hi = float(np.floor(a.min())), float(np.ceil(a.max()))
    q = np.rint((a - lo) / (hi - lo) * 65535).astype("<u2")
    put(OUT / "height.bin", q.tobytes())
    put(OUT / "height.json", json.dumps(dict(
        x0=X0 + i0, z0=Z0 + k0, step=st, nx=a.shape[1], nz=a.shape[0], base=lo, scale=(hi - lo) / 65535, curb=CURB_H,
        note="row k is z = z0 + k*step (south to north); y = base + q*scale; road level, add curb behind kerbs")))
    print("height.bin", a.shape, f"{(hi - lo) / 65535 * 1000:.1f} mm steps", file=sys.stderr)


def main():
    import ground_banks
    import ground_wells

    h, cls = with_piers(), class0()
    put(WORK / "ground_class0.npy", cls)
    h = fill_shafts(ground_wells.shut(np.array(h)), cls)
    put(WORK / "ground_h_in.npy", h)
    put(WORK / "ground_sides.npy", ground_banks.sides(cls, h))
    H = np.empty((NZ, NX), np.float32)
    jobs = [(k, i) for k in range(0, NZ, CH) for i in range(0, NX, CH)]
    with Pool(PROCS, _init) as p:
        for k0, i0, v in p.imap_unordered(_chunk, jobs):
            H[k0:k0 + v.shape[0], i0:i0 + v.shape[1]] = v
    H = ease(meet_decks(H))
    put(WORK / "ground_h_base.npy", H)
    finish(H)


def finish(H):
    for k, a in levels(H).items():
        assert np.isfinite(a).all()
        put(WORK / f"ground_h_{'land' if k == 'final' else k}.npy", a)
    walls()


def on_plane(H, hard, k, i):
    """The heights of the cells k, i on the plane of the nearest paving."""
    d, near = distance_transform_edt(~hard, return_indices=True)
    h0 = H[near[0][k, i], near[1][k, i]].astype(float)
    S, R = np.zeros((len(k), 3, 3)), np.zeros((len(k), 3))
    for a in range(-3, 4):
        for b in range(-3, 4):
            q = np.clip(k + a, 0, NZ - 1), np.clip(i + b, 0, NX - 1)
            y = H[q] - h0
            w = np.exp(-(a * a + b * b) / 4.5) * hard[q] / (1 + (y / 0.3) ** 2) ** 2          # paving on another level counts for nothing
            v = np.array([1.0, a, b])
            S += w[:, None, None] * np.outer(v, v)
            R += (w * y)[:, None] * v
    S[:, 0, 0] += 1e-6
    S[:, 1, 1] += 0.1 * S[:, 0, 0]
    S[:, 2, 2] += 0.1 * S[:, 0, 0]
    return h0 + np.clip(np.linalg.solve(S, R[..., None])[:, 0, 0], -0.5, 0.5)


def level_rim(H, cls, side):
    """`H` with the first cell beside the paving on the plane of the paving next to it: the edge of a sidewalk is read half from that cell, and
    beside a bank it would go up and down with it. The planted ground between two streets is no paving either: its cells hold a mean of both levels.
    Returns a field that knows both levels where the bank is narrower than the grid can show (ground_profile.Two)."""
    import ground_banks
    import ground_profile

    bank = ground_banks.load()
    hard = (cls >= 1) & (cls <= 3) & ~bank
    d, near = distance_transform_edt(~hard, return_indices=True)
    k, i = np.nonzero((d > 0) & (d <= 1.45) & (cls != 6))
    out = H.copy()
    out[k, i] = on_plane(H, hard, k, i)
    # whose level that is; paving that `sides` leaves open goes with the street it is level with
    own = np.where(hard, side, 0).astype(np.uint8)
    du, iu = distance_transform_edt(own != 1, return_indices=True)
    dl, il = distance_transform_edt(own != 2, return_indices=True)
    k, i = np.nonzero(hard & (own == 0) & (du <= 4) & (dl <= 4))
    up, low = H[iu[0][k, i], iu[1][k, i]], H[il[0][k, i], il[1][k, i]]
    own[k, i] = np.where(up - low < 0.5, 0, np.where(np.abs(H[k, i] - up) < np.abs(H[k, i] - low), 1, 2))
    rim = ~hard & (d > 0) & (d <= 3.0)
    own[rim] = np.where(own[near[0][rim], near[1][rim]] > 0, own[near[0][rim], near[1][rim]] + 2, 0)
    alt = np.full(H.shape, np.nan, np.float32)
    for s in (1, 2):
        mine = hard & (own == s)
        k, i = np.nonzero((own > 0) & (own != s) & (own != s + 2) & (distance_transform_edt(~mine) <= 3.0))
        alt[k, i] = on_plane(H, mine, k, i)
    put(WORK / "ground_two_own.npy", own)
    put(WORK / "ground_two_alt.npy", alt)
    print(f"two levels closer than the grid shows: {np.isfinite(alt).sum()} m2")
    return ground_profile.two(out, own, alt)


def walls():
    import ground_banks
    import ground_crown
    import ground_plazas
    import ground_walls
    import ground_yards

    land, upper = np.load(WORK / "ground_h_land.npy"), np.load(WORK / "ground_h_upper.npy")
    side = np.load(WORK / "ground_sides.npy")
    street = level_rim(land, np.load(WORK / "ground_class0.npy"), side)
    put(WORK / "ground_h_street.npy", street)
    Y = ground_yards.levels(street)
    beds = ground_yards.walls(Y, street)
    banks = ground_banks.shelf(np.asarray(street), side)
    lot, behind, runs = ground_walls.build(land, upper, [f["poly"] for f in Y["faces"]], beds, street, banks)
    runs += beds + ground_plazas.rims(lambda p: ground_walls.bil(lot, p) + CURB_H)
    put(WORK / "ground_walls.pkl", runs)
    # the yards' levels for everyone who reads the grids
    ids = rasterize([f["poly"] for f in Y["faces"]], np.int32, np.arange(len(Y["faces"])) + 1)
    k, i = np.nonzero(ids)
    q, c = np.column_stack([i + X0, k + Z0]).astype(float), ids[k, i] - 1
    o = np.argsort(c, kind="stable")
    for m in np.split(o, np.nonzero(np.diff(c[o]))[0] + 1) if len(o) else []:
        f = Y["faces"][c[m[0]]]
        lot[k[m], i[m]] = ground_yards.height(f, Y["yards"][f["yard"]], q[m])[0] - CURB_H
    # but a grid cell half on a yard's wall must not lift the sidewalk
    c0 = np.load(WORK / "ground_class0.npy")
    behind[k, i] = np.minimum(9.0, distance_transform_edt((c0 == 0) | (c0 > 3))[k, i] - 0.5)
    put(WORK / "ground_h_lot.npy", lot)
    # roads with their crown
    ground_crown.build()
    street = np.load(WORK / "ground_h_top.npy")
    put(WORK / "ground_h_final.npy", np.where(behind >= 1.0, lot, street).astype(np.float32))
    # the game's coarse grid would smear a wall over the sidewalk: there the paving wins
    grid = np.where(behind >= 2.9, lot, street)
    to, of = shore()
    grid.ravel()[to] = grid.ravel()[of]                          # or it falls towards the bay in front of a quay's edge
    write_height_bin(grid)


if __name__ == "__main__":
    if sys.argv[1:] == ["levels"]:
        finish(np.load(WORK / "ground_h_base.npy"))
    elif sys.argv[1:] == ["walls"]:
        walls()
    else:
        main()
