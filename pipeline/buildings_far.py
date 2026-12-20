"""Plain blocks for the 2.6 km ring outside the core: public/data/buildings_far.sfm.

Heights are of 2023 (lidar levels 0..6, about one point per square metre); outlines from the city, plus OSM where the city has none.
Near the core every building is a block of its own; farther out neighbours of about the same height are joined.
One mesh per 1 km cell, material `far_building`, vertex colours linear: walls and roofs in muted colours.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

import mapbox_earcut as earcut
import numpy as np
import rasterio.features as rf
import shapely
from affine import Affine
from shapely.geometry.polygon import orient

import buildings_data as D
import lidar_fetch as LF
import sfm
from common import CORE, E0, N0, OUT, RAW, WORK

M = 2600.0
BOX = (CORE[0] - M, CORE[1] - M, CORE[2] + M, CORE[3] + M)
NEAR = 260.0
CELL = 1024.0
WALLS = np.array([[226, 220, 208], [214, 205, 190], [200, 194, 186], [232, 228, 220], [205, 196, 172], [190, 198, 202], [214, 196, 184],
                  [184, 186, 176], [196, 178, 160], [222, 214, 190], [176, 170, 164], [208, 210, 208]]) * 0.92
ROOFS = np.array([[150, 148, 143], [128, 125, 120], [170, 167, 160], [112, 108, 104], [140, 128, 116], [186, 184, 178]]) * 0.92


def _points(key):
    import lidar_dsm

    x, z, y, *_ = lidar_dsm.read_points(key)
    k = (x > BOX[0]) & (x < BOX[2]) & (z > BOX[1]) & (z < BOX[3])
    return x[k].astype(np.float32), z[k].astype(np.float32), y[k]


def ground_grid(step=4.0):
    """Bare-earth heights of the ring on a coarse grid, from the 1 m DEM tiles."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    nx, nz = int((BOX[2] - BOX[0]) / step) + 1, int((BOX[3] - BOX[1]) / step) + 1
    t = from_origin(BOX[0] + E0 - step / 2, BOX[3] + N0 + step / 2, step, step)
    out = np.full((nz, nx), np.nan, np.float32)
    for f in sorted((RAW / "dem").glob("USGS_1M_*.tif")):
        with rasterio.open(f) as ds:
            tmp = np.full((nz, nx), np.nan, np.float32)
            reproject(rasterio.band(ds, 1), tmp, src_nodata=ds.nodata, dst_nodata=np.nan, dst_transform=t, dst_crs="EPSG:26910",
                      resampling=Resampling.average)
            out = np.where(np.isnan(out), tmp, out)
    return np.nan_to_num(out[::-1], nan=0.0)


def heights(polys):
    """Median elevation of the lidar points on each polygon, NaN where fewer than 4 fall."""
    LF.MAX_LEVEL = 6
    keys = LF.wanted(6, M)
    with ThreadPoolExecutor(64) as ex:
        list(ex.map(lambda k: LF.get(f"ept-data/{k}.laz"), keys))
    nx, nz = int(BOX[2] - BOX[0]), int(BOX[3] - BOX[1])
    lab = rf.rasterize([(p, i + 1) for i, p in enumerate(polys)], out_shape=(nz, nx), transform=Affine(1, 0, BOX[0], 0, 1, BOX[1]), dtype="int32")
    ids, ys = [], []
    with ProcessPoolExecutor(16, get_context("spawn")) as ex:           # a fork after the threads above can hang
        for x, z, y in ex.map(_points, keys, chunksize=8):
            i = lab[(z - BOX[1]).astype(int).clip(0, nz - 1), (x - BOX[0]).astype(int).clip(0, nx - 1)]
            ids.append(i[i > 0] - 1)
            ys.append(y[i > 0])
    ids, ys = np.concatenate(ids), np.concatenate(ys)
    o = np.lexsort((ys, ids))
    ids, ys = ids[o], ys[o]
    n = np.bincount(ids, minlength=len(polys))
    st = np.concatenate([[0], np.cumsum(n)[:-1]])
    return np.array([ys[s + c // 2] if c >= 4 else np.nan for s, c in zip(st, n)])


def main():
    core = shapely.box(*CORE)
    box = shapely.box(*BOX)
    city = [f for f in D.footprints() if box.contains(f["poly"].centroid) and not core.contains(f["poly"].centroid)]
    P = np.array([f["poly"] for f in city])
    osm = [b for b in D.osm()["buildings"] if b["poly"].area > 60 and box.contains(b["poly"].centroid) and not core.contains(b["poly"].centroid)
           and b["tags"]["building"] not in ("roof", "bridge", "construction", "ship")]
    Q = np.array([b["poly"] for b in osm])
    i, j = shapely.STRtree(P).query(Q, predicate="intersects")
    cov = np.bincount(i, shapely.area(shapely.intersection(Q[i], P[j])), minlength=len(Q)) / shapely.area(Q)
    new = Q[cov < 0.3]
    P = shapely.coverage_simplify(P, 1.2)
    P = np.concatenate([P, shapely.simplify(new, 0.8)])
    keep = shapely.area(P) > 45
    P = P[keep]
    print(f"far ring: {len(P)} outlines, {len(new)} of them from OSM", flush=True)
    g = ground_grid()
    c = shapely.centroid(P)
    cx, cz = shapely.get_x(c), shapely.get_y(c)
    gi, gk = ((cx - BOX[0]) / 4).round().astype(int).clip(0, g.shape[1] - 1), ((cz - BOX[1]) / 4).round().astype(int).clip(0, g.shape[0] - 1)
    gr = np.array([min(g[k0, i0] for k0 in (max(k - 2, 0), k, min(k + 2, g.shape[0] - 1)) for i0 in (max(a - 2, 0), a, min(a + 2, g.shape[1] - 1)))
                   for a, k in zip(gi, gk)])
    top = heights(P)
    ok = np.isfinite(top) & (top - gr > 2.2)
    print(f"{(~ok).sum()} without a height or gone", flush=True)
    P, top, gr, cx, cz = P[ok], top[ok], gr[ok], cx[ok], cz[ok]
    dist = np.maximum(np.maximum(CORE[0] - cx, cx - CORE[2]), np.maximum(CORE[1] - cz, cz - CORE[3]))
    # join far neighbours of similar height
    recs = [(p, t, b, k) for k, (p, t, b, d) in enumerate(zip(P, top, gr, dist)) if d <= NEAR]
    far = np.flatnonzero(dist > NEAR)
    cells = {}
    for k in far:
        f = dist[k] > 1100
        w, h = (150, 5) if f else (75, 3.5)
        cells.setdefault((bool(f), int(cx[k] // w), int(cz[k] // w), int((top[k] - gr[k]) // h)), []).append(k)
    for (f, *_), ks in cells.items():
        r = 2.5 if f else 1.2
        u = shapely.union_all(P[ks]).buffer(r, join_style="mitre").buffer(-r, join_style="mitre")
        for q in shapely.get_parts(shapely.simplify(u, 3.0 if f else 1.8)):
            if q.geom_type == "Polygon" and q.area > (200 if f else 90):
                recs.append((shapely.Polygon(q.exterior), float(np.mean(top[ks])), float(np.min(gr[ks])), int(ks[0])))
    polys = np.array([r[0] for r in recs])
    tops = np.array([r[1] for r in recs])
    tree = shapely.STRtree(polys)
    rng = np.random.default_rng(7)
    meshes = {}
    for n, (p, t, b, k) in enumerate(recs):
        for q in shapely.get_parts(p):
            if q.geom_type != "Polygon" or q.area < 20:
                continue
            q = orient(shapely.simplify(shapely.Polygon(q.exterior, [h for h in q.interiors if shapely.Polygon(h).area > 60]), 0.3), 1)
            wall = WALLS[rng.integers(len(WALLS))] * rng.uniform(0.86, 1.04)
            if t - b > 35:
                wall = np.array([[150, 160, 168], [176, 172, 164], [198, 194, 186]])[rng.integers(3)] * rng.uniform(0.85, 1.05)
            roof = ROOFS[rng.integers(len(ROOFS))]
            m = meshes.setdefault((int(q.centroid.x // CELL), int(q.centroid.y // CELL)), {"p": [], "n": [], "c": [], "i": [], "o": 0})
            rings = [np.asarray(r.coords)[:-1] for r in (q.exterior, *q.interiors)]
            for r in rings:
                a, e = r, np.roll(r, -1, 0)
                d = e - a
                ln = np.hypot(*d.T)
                nm = np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(ln, 1e-6)[:, None]
                mid = shapely.points((a + e) / 2 + nm * 0.6)
                x, y = tree.query(mid, predicate="intersects")
                lo = np.full(len(a), b - 6.0)
                s = y != n
                np.maximum.at(lo, x[s], tops[y[s]])
                for w in np.flatnonzero((ln > 0.4) & (lo < t - 0.4)):
                    o = m["o"]
                    m["p"] += [(a[w, 0], lo[w], a[w, 1]), (e[w, 0], lo[w], e[w, 1]), (e[w, 0], t, e[w, 1]), (a[w, 0], t, a[w, 1])]
                    m["n"] += [(nm[w, 0], 0, nm[w, 1])] * 4
                    m["c"] += [wall] * 4
                    # counter-clockwise from outside, see the contract
                    m["i"] += [o, o + 1, o + 2, o, o + 2, o + 3]
                    m["o"] += 4
            pts = np.concatenate(rings)
            tri = earcut.triangulate_float64(pts, np.cumsum([len(r) for r in rings]).astype(np.uint32)).reshape(-1, 3)
            A, B, C = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
            cr = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
            tri[cr < 0] = tri[cr < 0][:, ::-1]
            o = m["o"]
            m["p"] += [(x, t, z) for x, z in pts]
            m["n"] += [(0, 1, 0)] * len(pts)
            m["c"] += [roof] * len(pts)
            m["i"] += (tri + o).ravel().tolist()
            m["o"] += len(pts)
    out = []
    for (i, j), m in sorted(meshes.items()):
        out.append({"name": f"far_{i}_{j}", "material": "far_building", "position": np.array(m["p"]), "normal": np.array(m["n"], float),
                    "color": (np.array(m["c"]).clip(0, 255) / 255) ** 2.2 * 0.85, "index": np.array(m["i"])})
    tmp = OUT / "buildings_far.tmp"
    sfm.write(tmp, out)
    tmp.rename(OUT / "buildings_far.sfm")
    print(f"buildings_far.sfm: {len(recs)} blocks, {sum(len(m['index']) for m in out) // 3} triangles, {len(out)} meshes, "
          f"{(OUT / 'buildings_far.sfm').stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
