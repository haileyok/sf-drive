"""far_land.sfm unfolded into plain meshes (it is packed by sfm_small), for ground.mjs, with the land lowered where LANDMARKS lay an island
of their own:  python ground_land.py <pipeline dir> <in.sfm> <out.sfm>

ISLANDS: LANDMARKS' terrain grid of the island (npz: h in metres, rows to the north, x0 z0 the world position of h[0, 0], step; NaN sea) and
the island's OSM coastline (a way of their far_osm.json). Within REACH of the coastline every corner of the far land goes UNDER m below
their ground (the lowest of a cell and its neighbours), or to SEA where their grid has none, taking the lowest such point within its
longest edge: a triangle is flat between its corners, so none comes up through their ground, not even at the foot of a cliff. The corners
moved get normals pointing straight up. A missing grid is reported and skipped.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, sys.argv[1])
import sfm  # noqa: E402

FAR = Path(os.environ.get("SF_LANDMARKS_FAR", Path.home() / "scratch-ref/sf-drive/work/landmarks/far"))
ISLANDS = [("alcatraz", FAR / "alcatraz_terrain.npz", 295140461)]
UNDER = 1.0         # m below their ground
SEA = -0.3          # m: where they have no ground, 10 cm under the far sea (at -0.2)
REACH = 12.0        # m round the coastline: the round's island reaches up to 9 m beyond OSM's
CELL = 1.0          # m: the raster the lowest points are found on


def lower(meshes, grid, coast):
    """Move the corners of the land meshes (not water) down under the island, in place; returns how many moved."""
    import shapely
    z = np.load(grid)
    h, x0, z0, st = z["h"].astype(float), float(z["x0"]), float(z["z0"]), float(z["step"])
    # the lowest of each cell and its eight neighbours: however their ground runs between the cells' heights, it is not below that
    h = np.where(np.isfinite(h), ndimage.minimum_filter(np.where(np.isfinite(h), h, np.inf), size=3, mode="nearest"), np.nan)
    R = shapely.Polygon(coast).buffer(REACH)
    moved = 0
    for m in meshes:
        if m["material"] == "water":
            continue
        P, F = m["position"], np.asarray(m["index"], np.int64).reshape(-1, 3)
        # each corner's reach: its longest edge in plan
        e = np.linalg.norm(P[F[:, [1, 2, 0]]][:, :, [0, 2]] - P[F][:, :, [0, 2]], axis=2)
        reach = np.zeros(len(P))
        for a, b in ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (0, 2)):
            np.maximum.at(reach, F[:, a], e[:, b])
        d = shapely.distance(R, shapely.points(P[:, [0, 2]]))
        near = np.flatnonzero(d < reach)
        if not len(near):
            continue
        # the floor on a raster round them: their ground less UNDER inside R, SEA where they have none, no limit outside R
        far = reach[near].max() + CELL
        gx = np.arange(min(P[near, 0].min() - far, R.bounds[0]), max(P[near, 0].max() + far, R.bounds[2]), CELL)
        gz = np.arange(min(P[near, 2].min() - far, R.bounds[1]), max(P[near, 2].max() + far, R.bounds[3]), CELL)
        X, Z = np.meshgrid(gx, gz)
        c = np.floor((X - x0) / st).astype(int)
        r = np.floor((Z - z0) / st).astype(int)
        inside = (c >= 0) & (r >= 0) & (c < h.shape[1]) & (r < h.shape[0])
        H = np.full(X.shape, np.nan)
        H[inside] = h[r[inside], c[inside]]
        floor = np.where(np.isfinite(H), H - UNDER, SEA)
        floor = np.where(shapely.contains_xy(R, X, Z), floor, np.inf)
        for v in near:
            k = (X - P[v, 0]) ** 2 + (Z - P[v, 2]) ** 2 <= (reach[v] + CELL) ** 2
            lo = floor[k].min() if k.any() else np.inf
            if P[v, 1] > lo:
                P[v, 1] = lo
                m["normal"][v] = (0.0, 1.0, 0.0)
                moved += 1
    return moved


meshes = [{k: v for k, v in m.items() if k in ("name", "material", "position", "normal", "index")}
          | {"normal": m["normal"][:, :3] / 127.0 if m["normal"].dtype.kind == "i" else m["normal"].copy(), "position": m["position"].copy()}
          for m in sfm.read(sys.argv[2])]
for name, grid, way in ISLANDS:
    if not grid.exists():
        print(f"{name}: no grid at {grid}, left as it was")
        continue
    coast = [w for w in json.loads((FAR / "far_osm.json").read_text())[name] if w["id"] == way][0]["pts"]
    print(f"{name}: {lower(meshes, grid, coast)} corners of the far land lowered under the island")
sfm.write(sys.argv[3], meshes)
print(len(meshes), "meshes")
