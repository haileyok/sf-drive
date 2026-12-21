"""Crown of the roads: three rasters that ground_profile.road() turns into the cross-section.

  python ground_crown.py        # after ground_surface.py, which calls it
  -> WORK/ground_crown.npy (3, NZ, NX): D, A, W;  WORK/ground_h_road.npy: roads with their crown and the paving's planes;
     WORK/ground_h_top.npy: the same with the gutters, for everybody who reads heights from a grid

The lidar shows the crown, but blurred, and mixed with parked cars at the kerb. So the road is rebuilt from what the lidar
does know well: the kerbs' heights E, spread over the road as a membrane between both sides, plus a parabola of the height A
that fits the lidar, kept between ground_profile.CROWN's limits, over the half width W.  D = f (E - B) moves the base surface
there. The factor f is 0 in junctions, where the lidar's fit stays as it is, and where the model does not suit the place.
"""
from __future__ import annotations

import os
import pickle
from multiprocessing import Pool

import numpy as np
import shapely
from scipy import sparse
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter
from scipy.sparse.linalg import spsolve

import ground_levels as gl
import ground_profile as gp
from common import CORE, WORK
from ground_io import put
from heightfield import NX, NZ, X0, Z0

PROCS = int(os.environ.get("SF_PROCS", 18))
CH, PAD = 512, 64
DRIVE = {"primary", "secondary", "tertiary", "residential", "unclassified", "living_street", "trunk", "primary_link",
         "secondary_link", "tertiary_link", "trunk_link", "motorway_link", "busway"}
FADE = 9.0                     # metres from a junction's edge to the full crown
_g = {}


def step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def junctions():
    """Points where three or more arms of streets meet."""
    from ground_osm import load

    arms = {}
    for g, t in load()[0]:
        if t.get("highway") not in DRIVE or t.get("tunnel") == "yes":
            continue
        c = [tuple(np.round(p, 2)) for p in np.asarray(g.coords)[:, :2]]
        for i, p in enumerate(c):
            arms[p] = arms.get(p, 0) + (i > 0) + (i < len(c) - 1)
    return np.array([p for p, n in arms.items() if n >= 3])


def _init():
    _g["B"] = gp.two(np.load(WORK / "ground_h_street.npy", mmap_mode="r"))
    _g["own"] = np.load(WORK / "ground_two_own.npy", mmap_mode="r")
    _g["c"] = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    _g["kerbs"] = gp.Kerbs(pickle.load(open(WORK / "surfaces.pkl", "rb"))["kerbs"][0])
    J = junctions()
    d, _ = _g["kerbs"].near(J, 16.0)
    _g["J"] = shapely.STRtree(shapely.points(J)), d
    _g["zones"] = gl.zones_union()


def _chunk(job):
    k0, i0 = job
    a, b, c, d_ = max(k0 - PAD, 0), min(k0 + CH + PAD, NZ), max(i0 - PAD, 0), min(i0 + CH + PAD, NX)
    B, cl = np.array(_g["B"][a:b, c:d_], float), np.array(_g["c"][a:b, c:d_])
    road = cl == 1
    core = np.s_[k0 - a:min(k0 + CH, NZ) - a, i0 - c:min(i0 + CH, NX) - c]
    D, A, W, H = np.zeros(B.shape), np.zeros(B.shape), np.full(B.shape, 8.0), B.copy()
    zone = binary_dilation(road, np.ones((3, 3)), iterations=4)
    kk, ii = np.nonzero(zone)
    if not len(kk):
        return k0, i0, np.stack([D, A, W])[:, core[0], core[1]], H[core], H[core]
    P = np.column_stack([ii + c + X0, kk + a + Z0]).astype(float)
    dist, g = _g["kerbs"].near(P, 40.0)
    d = np.full(B.shape, 40.0)
    d[kk, ii] = dist
    # junctions
    tree, r = _g["J"]
    f1 = np.ones(len(P))
    x0, z0, x1, z1 = P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()
    for j in tree.query(shapely.box(x0 - 30, z0 - 30, x1 + 30, z1 + 30)):
        q = shapely.get_coordinates(tree.geometries[j])[0]
        f1 = np.minimum(f1, step((np.hypot(*(P - q).T) - r[j] - 0.5) / FADE))
    near = np.array(shapely.distance(_g["zones"], shapely.points(P)))
    f1 *= step((near - 6) / 12)
    f = np.zeros(B.shape)
    f[kk, ii] = f1
    # kerb heights as a membrane over the road
    fixed = np.zeros(B.shape, bool)
    fixed[kk, ii] = np.where(road[kk, ii], dist < 0.6, dist < 1.6)
    E = B.copy()
    foot = P - g * dist[:, None]
    m = fixed[kk, ii]
    E[kk[m], ii[m]] = gp.bil(_g["B"], foot[m])
    E = np.where(~road & (np.abs(E - B) > 0.6), B, E)               # that kerb belongs to a street on another level
    own = np.array(_g["own"][a:b, c:d_])
    own = np.where(own > 2, own - 2, own)
    free = road & ~fixed
    idx = np.full(B.shape, -1)
    n = int(free.sum())
    if n:
        idx[free] = np.arange(n)
        known = free | fixed
        rows, cols, vals, rhs, diag = [], [], [], 1e-5 * B[free], np.full(n, 1e-5)
        for s0, s1 in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))), ((slice(None), slice(1, None)), (slice(None), slice(None, -1)))):
            for p, q in ((s0, s1), (s1, s0)):
                m = free[p] & known[q]
                m &= ~(own[p] + own[q] == 3)
                me, ot, v = idx[p][m], idx[q][m], E[q][m]
                np.add.at(diag, me, 1.0)
                h = ot >= 0
                rows.append(me[h])
                cols.append(ot[h])
                np.add.at(rhs, me[~h], v[~h])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        M = sparse.coo_matrix((-np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr() + sparse.diags(diag)
        E[free] = spsolve(M.tocsc(), rhs)
    # half width, from the middle of the street; junctions would make it too large
    s = 27
    w = maximum_filter(np.where(road & (f > 0.25) & (d < 25), d, 0), s)
    w = np.where(w > 0, w, np.minimum(d, 8.0))
    lw = gaussian_filter(road.astype(float), 3.0)
    w = np.where(lw > 1e-3, gaussian_filter(np.where(road, w, 0), 3.0) / np.maximum(lw, 1e-3), w)
    w = np.maximum(w, 1.5)
    q = d / w
    cr = gp.crown(q)[0]
    ok = road & (f > 0.3) & (q > 0.5)
    lw = gaussian_filter(np.where(ok, cr, 0), 8.0)
    raw = gaussian_filter(np.where(ok, B - E - gp.GUTTER_H, 0), 8.0) / np.maximum(lw, 1e-6)
    raw = np.where(lw > 0.01, raw, gp.CROWN[1] * w)
    C = np.minimum(np.clip(raw, gp.CROWN[0] * w, gp.CROWN[2] * w), gp.CROWN_MAX)
    # where the lidar disagrees with all this, it wins
    lw = np.maximum(gaussian_filter(road.astype(float), 4.0), 1e-3)
    res = gaussian_filter(np.where(road, np.abs(B - E - C * cr - gp.gutter(d)[0]) * (f > 0), 0), 4.0) / lw
    f *= 1 - step((res - 0.10) / 0.20)
    f *= 1 - step((w - 13) / 6)
    D[zone] = (f * (E - B))[zone]
    A, W = np.where(zone, f * C, 0), np.where(zone, w, 8.0)
    H = np.where(road, B + D + A * cr, B)
    m = np.isin(cl[kk, ii], (2, 3)) & (dist < 2.5)
    H[kk[m], ii[m]] = gp.plane(P[m], dist[m], g[m], _g["B"], np.where(cl[kk, ii] == 3, 0.0, gp.CROSS)[m])[0]
    top = H + np.where(road, gp.gutter(d)[0], 0)
    return k0, i0, np.stack([D, A, W])[:, core[0], core[1]], H[core], top[core]


def build():
    out, H, top = np.empty((3, NZ, NX), np.float32), np.empty((NZ, NX), np.float32), np.empty((NZ, NX), np.float32)
    with Pool(PROCS, _init) as p:
        for k0, i0, v, h, t in p.imap_unordered(_chunk, [(k, i) for k in range(0, NZ, CH) for i in range(0, NX, CH)]):
            out[:, k0:k0 + v.shape[1], i0:i0 + v.shape[2]] = v
            H[k0:k0 + h.shape[0], i0:i0 + h.shape[1]] = h
            top[k0:k0 + h.shape[0], i0:i0 + h.shape[1]] = t
    assert np.isfinite(out).all() and np.isfinite(H).all()
    put(WORK / "ground_crown.npy", out)
    put(WORK / "ground_h_road.npy", H)
    put(WORK / "ground_h_top.npy", top)
    road = np.load(WORK / "ground_class0.npy") == 1
    core = np.zeros(road.shape, bool)
    core[int(CORE[1] - Z0):int(CORE[3] - Z0), int(CORE[0] - X0):int(CORE[2] - X0)] = True
    road &= core
    B = np.load(WORK / "ground_h_street.npy")
    d = np.abs(H - B)[road & (out[1] > 0.01)]
    a = out[1][road] / out[2][road]
    print(f"crown on {(a > 0.01).mean():.0%} of the core's road, rise over half width p10, p50, p90 {np.percentile(a[a > 0.01], [10, 50, 90]).round(3)}; "
          f"moved the lidar's fit by median {np.median(d) * 100:.1f} cm, p99 {np.percentile(d, 99) * 100:.1f}")


if __name__ == "__main__":
    build()
