"""Hills, bay and ocean out to 20 km around the core: public/data/backdrop.sfm and backdrop.jpg.

  python ground_backdrop.py        # after ground_aerial.py has fetched the pictures

Terrain: USGS 1 m lidar DEMs near the core (5 m grid), the 1/3 arc-second DEM beyond (20 m grid), as triangles whose error stays
below 1.2 mm per metre of distance from the core, a pixel or so on the screen. The shore is an edge of the mesh; the water is flat
at 0. Everything sinks with the earth's curvature (refraction included), counted from the core's corners.

Texture: 4608 px, NAIP, row 0 = north. It is stretched: the middle 11.5 km take 3200 px (3.6 m each), the 15 km on either side 704 px
(21 m each). The mesh has edges on those borders, so plain linear UVs are exact.
"""
from __future__ import annotations

import sys

import numpy as np
import triangle as trilib
from PIL import Image

import sfm
from common import CORE, E0, N0, OUT, RAW, WORK
from ground_aerial import BACK_C, BACK_HALF, BCH, BPX, RCH, RING_HALF, back_jobs, mosaic, ring_jobs
from ground_io import put

PX, INNER = 4608, 3200
OUTER = (PX - INNER) // 2
SEA = 0.5                       # lower ground is water: the DEM has the bay's floor near the shore
INSET = 8.0                     # the hole for the core is this much smaller than the core
R_EFF = 7.43e6
FLAT = float(np.hypot(CORE[2] - CORE[0], CORE[3] - CORE[1]) / 2)
TOL = 0.0012


def dem(files, half, n):
    """Heights on (n + 1)^2 points of the square around the core centre; row 0 = south."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    s = 2 * half / n
    x0, z0 = BACK_C[0] - half, BACK_C[1] - half
    t = from_origin(x0 + E0 - s / 2, z0 + N0 + (n + 0.5) * s, s, s)
    out = np.full((n + 1, n + 1), np.nan, np.float32)
    for f in files:
        with rasterio.open(f) as ds:
            a = np.full_like(out, np.nan)
            reproject(rasterio.band(ds, 1), a, src_nodata=ds.nodata, dst_nodata=np.nan, dst_transform=t, dst_crs="EPSG:26910", resampling=Resampling.average)
            out = np.where(np.isnan(out), a, out)
    return out[::-1].astype(float)


class Grid:
    def __init__(self, a, half):
        self.a, self.half, self.n = a, half, a.shape[0] - 1
        self.s = 2 * half / self.n
        self.o = np.array(BACK_C) - half

    def at(self, p, a=None):
        a = self.a if a is None else a
        f = np.clip((p - self.o) / self.s, 0, self.n - 1e-6)
        i = f.astype(int)
        u, v = (f - i).T
        i, k = i.T
        return (a[k, i] * (1 - u) + a[k, i + 1] * u) * (1 - v) + (a[k + 1, i] * (1 - u) + a[k + 1, i + 1] * u) * v


def off_core(x, z):
    return np.hypot(np.maximum(np.maximum(CORE[0] - x, x - CORE[2]), 0), np.maximum(np.maximum(CORE[1] - z, z - CORE[3]), 0))


def quadtree(g, big, small, skip=None):
    """Corners of cells in which bilinear interpolation of g keeps the tolerance. big and small: cell sizes in grid steps."""
    n = g.n
    x = g.o[0] + g.s * np.arange(n + 1)
    z = g.o[1] + g.s * np.arange(n + 1)
    X, Z = np.meshgrid(x[:-1] + g.s / 2, z[:-1] + g.s / 2)
    tol = np.clip(TOL * off_core(X, Z), 0.5, 12.0)
    act = np.ones((n // big, n // big), bool)
    pts, s = {}, big
    while act.any():
        m = n // s
        c = g.a[::s, ::s]
        w = np.arange(s) / s
        rows = (c[:-1, None, :] * (1 - w)[None, :, None] + c[1:, None, :] * w[None, :, None]).reshape(n, m + 1)
        up = (rows[:, :-1, None] * (1 - w)[None, None, :] + rows[:, 1:, None] * w[None, None, :]).reshape(n, n)
        bad = (np.abs(up - g.a[:-1, :-1]) > tol).reshape(m, s, m, s).any((1, 3)) if s > small else np.zeros((m, m), bool)
        if skip is not None:
            # cells that lie across the border of the inner square are split, those inside it dropped
            cx, cz = np.meshgrid(g.o[0] + g.s * s * (np.arange(m) + 0.5), g.o[1] + g.s * s * (np.arange(m) + 0.5))
            r = np.maximum(np.abs(cx - BACK_C[0]), np.abs(cz - BACK_C[1]))
            h = g.s * s / 2
            act &= ~(r + h <= skip + 1e-6)
            if s > small:
                bad |= (r - h < skip - 1e-6)
        for k, q in zip(*np.nonzero(act & ~bad)):
            for a in (0, 1):
                for b in (0, 1):
                    key = ((q + b) * s, (k + a) * s)
                    pts[key] = min(pts.get(key, 1 << 20), s)
        act = np.repeat(np.repeat(act & bad, 2, 0), 2, 1)
        s //= 2
        if s < small:
            break
    k = np.array(list(pts), float)
    return g.o + k * g.s, np.array(list(pts.values()), float) * g.s


def shore(g, water, tol):
    """Shoreline as segments."""
    import contourpy
    import shapely

    # a contour of the height itself, where the water has been pushed down, so that it follows the real slope of the beach
    f = np.where(water, np.minimum(g.a - SEA, -0.05), np.maximum(g.a - SEA, 0.05))
    x, z = g.o[0] + g.s * np.arange(g.n + 1), g.o[1] + g.s * np.arange(g.n + 1)
    ls = [shapely.LineString(l) for l in contourpy.contour_generator(x, z, np.clip(f, -1, 1), line_type="Separate").lines(0.0) if len(l) > 3]
    ls = [l.simplify(tol) for l in ls if l.length > 12 * g.s]
    u = shapely.unary_union(ls)
    return u


def big_water(low, cell):
    """Low ground in pieces of at least 4 ha."""
    from scipy.ndimage import binary_opening, label

    low = binary_opening(low, np.ones((3, 3)))
    lab, n = label(low)
    return (np.bincount(lab.ravel(), minlength=n + 1) * cell * cell >= 4e4)[lab] & low


def drop(p):
    d = np.maximum(np.hypot(*(p - BACK_C).T) - FLAT, 0)
    return d * d / (2 * R_EFF)


def uv(p):
    q = p - BACK_C                                               # x east, z north
    a = np.abs(q)
    t = np.where(a <= RING_HALF, a / RING_HALF * INNER / 2, INNER / 2 + (a - RING_HALF) / (BACK_HALF - RING_HALF) * OUTER) * np.sign(q)
    return np.column_stack([0.5 + t[:, 0] / PX, 0.5 + t[:, 1] / PX])


def texture():
    ring, back = mosaic(ring_jobs(), RCH, BPX), mosaic(back_jobs(), BCH, BPX)
    out = np.zeros((PX, PX, 3), np.uint8)
    half = back.shape[0] * RING_HALF / BACK_HALF / 2
    mid = back.shape[0] / 2
    # columns and rows in three stretches; the middle square comes from the sharper pictures
    src = [(0, mid - half), (mid - half, mid + half), (mid + half, back.shape[0])]
    dst = [(0, OUTER), (OUTER, OUTER + INNER), (OUTER + INNER, PX)]
    im = Image.fromarray(back)
    for (z0, z1), (v0, v1) in zip(src, dst):
        for (x0, x1), (u0, u1) in zip(src, dst):
            out[v0:v1, u0:u1] = np.asarray(im.resize((u1 - u0, v1 - v0), Image.LANCZOS, box=(x0, z0, x1, z1)))
    a, b = dst[1]
    out[a:b, a:b] = np.asarray(Image.fromarray(ring).resize((INNER, INNER), Image.LANCZOS))
    return Image.fromarray(out[::-1])


def main():
    import shapely

    far = Grid(dem([RAW / "dem/USGS_13_n38w123_20250826.tif"], BACK_HALF, 2048), BACK_HALF)
    near = dem(sorted((RAW / "dem").glob("USGS_1M_*.tif")), RING_HALF, int(RING_HALF / 2.5))
    x, z = np.meshgrid(*(c - RING_HALF + 5.0 * np.arange(int(RING_HALF / 2.5) + 1) for c in BACK_C))
    f = far.at(np.column_stack([x.ravel(), z.ravel()])).reshape(x.shape)
    near = Grid(np.where(np.isfinite(near), near, np.where(f < SEA, f, SEA - 1)), RING_HALF)
    wf, wn = big_water(far.a < SEA, 20.0), big_water(near.a < SEA, 5.0)
    square = shapely.box(*(np.array(BACK_C) - RING_HALF), *(np.array(BACK_C) + RING_HALF))
    lf = shore(far, wf, 9.0).difference(square)
    ln = shore(near, wn, 2.5).intersection(square)
    for g, w in ((far, wf), (near, wn)):
        g.a = np.where(w, 0.0, np.maximum(g.a, 0.3))
    pn, sn = quadtree(near, 256, 2)
    pf, sf = quadtree(far, 128, 2, RING_HALF)
    hole = shapely.box(CORE[0] + INSET, CORE[1] + INSET, CORE[2] - INSET, CORE[3] - INSET)
    whole = shapely.box(*(np.array(BACK_C) - BACK_HALF), *(np.array(BACK_C) + BACK_HALF))
    # the borders carry the vertices of the quadtree
    ring = np.concatenate([pn, pf])
    lines = [whole.boundary, square.boundary, hole.boundary.segmentize(40.0), lf, ln.difference(hole)]
    net = shapely.unary_union(shapely.set_precision(np.array(lines, dtype=object), 0.01), grid_size=0.01)
    segs = np.concatenate([np.stack([c[:-1], c[1:]], 1) for c in (shapely.get_coordinates(l) for l in shapely.get_parts(net))])
    size = np.concatenate([sn, sf])
    st = shapely.STRtree(shapely.linestrings(segs))
    pts = shapely.points(ring)
    d = np.zeros(len(ring))
    i, dist = st.query_nearest(pts, return_distance=True, all_matches=False)
    d[i[0]] = dist
    on = d < 0.02
    keep = (on | (d > 0.3 * size)) & ~shapely.contains_xy(hole, *ring.T)
    ring, size, on = ring[keep], size[keep], on[keep]
    # points on a border split its segments
    allp = np.concatenate([segs.reshape(-1, 2), ring[on]])
    cut = []
    st2 = shapely.STRtree(shapely.points(ring[on]))
    for (a, b), g in zip(segs, shapely.linestrings(segs)):
        k = st2.query(g, predicate="dwithin", distance=0.02)
        q = ring[on][k]
        t = (q - a) @ (b - a) / max((b - a) @ (b - a), 1e-9)
        q = q[(t > 1e-6) & (t < 1 - 1e-6)][np.argsort(t[(t > 1e-6) & (t < 1 - 1e-6)])]
        c = np.concatenate([[a], q, [b]])
        cut.append(np.stack([c[:-1], c[1:]], 1))
    segs = np.concatenate(cut)
    V, inv = np.unique(np.round(np.concatenate([segs.reshape(-1, 2), ring[~on]]) * 100).astype(np.int64), axis=0, return_inverse=True)
    V, E = V / 100.0, inv.ravel()[:2 * len(segs)].reshape(-1, 2)
    E = np.unique(np.sort(E[E[:, 0] != E[:, 1]], 1), axis=0)
    t = trilib.triangulate(dict(vertices=V - BACK_C, segments=E, holes=[[0.0, 0.0]]), "p")
    V, T = t["vertices"] + BACK_C, t["triangles"]
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    ar = (p1 - p0)[:, 0] * (p2 - p0)[:, 1] - (p1 - p0)[:, 1] * (p2 - p0)[:, 0]
    T, ar = np.where((ar < 0)[:, None], T[:, [0, 2, 1]], T), np.abs(ar)
    T = T[ar > 1e-6]
    cen = V[T].mean(1)

    def pick(p, a, b):
        r = np.abs(p - BACK_C).max(1) <= RING_HALF
        out = np.zeros(len(p))
        out[r], out[~r] = near.at(p[r], a), far.at(p[~r], b)
        return out

    wet = pick(cen, wn.astype(float), wf.astype(float)) > 0.5
    y = pick(V, None, None)
    shape = np.zeros(len(V), bool)
    shape[T[wet].ravel()] = True
    e = 12.0
    gx = (pick(V + [e, 0], None, None) - pick(V - [e, 0], None, None)) / (2 * e)
    gz = (pick(V + [0, e], None, None) - pick(V - [0, e], None, None)) / (2 * e)
    y[shape] = 0.0
    n = np.column_stack([-gx, np.ones(len(V)), -gz])
    n /= np.linalg.norm(n, axis=1)[:, None]
    # under the core's edge
    y -= np.where(off_core(*V.T) <= 0, 1.2, 0.25 * np.exp(-off_core(*V.T) / 15.0))
    y -= drop(V)
    y0 = -drop(V)
    meshes = []
    cell = np.floor((cen - (np.array(BACK_C) - BACK_HALF)) / 5120.0).astype(int)
    code = cell[:, 1] * 8 + cell[:, 0]
    for c in np.unique(code):
        for name, w in (("terrain", False), ("sea", True)):
            s = (code == c) & (wet == w)
            if not s.any():
                continue
            u, ix = np.unique(T[s], return_inverse=True)
            m = dict(name=f"{name} {c % 8} {c // 8}", material="water" if w else "backdrop", index=ix.reshape(-1, 3),
                     position=np.column_stack([V[u, 0], (y0 if w else y)[u], V[u, 1]]))
            if w:
                m["normal"] = np.tile([0.0, 1, 0], (len(u), 1))
            else:
                m["normal"], m["uv"] = n[u], uv(V[u])
            meshes.append(m)
    f = OUT / "backdrop.sfm"
    sfm.write(f.with_suffix(".part"), meshes)
    f.with_suffix(".part").replace(f)
    k = {a: sum(len(m["index"]) for m in meshes if m["name"].startswith(a)) for a in ("terrain", "sea")}
    print(f"backdrop.sfm {f.stat().st_size / 1e6:.1f} MB, {k} triangles in {len(meshes)} meshes, land {(ar[ar > 1e-6][~wet].sum() / 2) / 1e6:.0f} km2")
    im = texture()
    put(OUT / "backdrop.jpg", im, quality=86, subsampling=2, progressive=True)
    print(f"backdrop.jpg {(OUT / 'backdrop.jpg').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
