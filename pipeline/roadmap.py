"""What a spot on the road needs to know about its street, on a 2 m grid over the core: public/data/roadmap.png (RGBA).

  R  distance to the nearest kerb, 0..12.75 m in steps of 5 cm (0 outside the road)
  G  offset from the centre line, -12.8..12.75 m in steps of 10 cm, positive to the right of the direction
  B  direction of the street as angle / pi (0..1, a street has no front or back); the texture repeats at the ends
  A  how clearly this is one street: 0 in junctions, 1 from 14 m away from them
Row k runs south to north, like height.bin.

  python roadmap.py   # needs WORK/road_polygons.pkl and public/data/roadgraph.json; run again when they change
"""
import json
import pickle

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from common import CORE, OUT, WORK

x0, z0, x1, z1 = CORE
S, SUB = 2.0, 4  # cell size, and how much finer the distance is worked out
nx, nz = int((x1 - x0) / S), int((z1 - z0) / S)

polys = pickle.load(open(WORK / "road_polygons.pkl", "rb"))
geo = polys if hasattr(polys, "geom_type") else shapely.unary_union([g for g in polys])

import rasterio.features  # noqa: E402
from affine import Affine  # noqa: E402

fine = S / SUB
road = rasterio.features.rasterize([(geo, 1)], out_shape=(nz * SUB, nx * SUB), transform=Affine(fine, 0, x0, 0, fine, z0), dtype=np.uint8)
d = ndimage.distance_transform_edt(road) * fine
dist = d[SUB // 2 :: SUB, SUB // 2 :: SUB]

g = json.load(open(OUT / "roadgraph.json"))
P, T, O, J = [], [], [], []
deg = {}
for e in g["edges"]:
    for n in (e["a"], e["b"]):
        deg[n] = deg.get(n, 0) + 1
nodes = {n["id"]: (n["x"], n["z"]) for n in g["nodes"]}
for e in g["edges"]:
    if e.get("level", 0) != 0:
        continue
    p = np.asarray(e["points"], float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] < 1:
        continue
    t = np.arange(0.5, s[-1], 1.0)
    q = np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
    k = np.clip(np.searchsorted(s, t) - 1, 0, len(p) - 2)
    dv = np.diff(p, axis=0)[k]
    dv /= np.maximum(np.hypot(*dv.T), 1e-6)[:, None]
    flip = (dv[:, 0] < 0) | ((dv[:, 0] == 0) & (dv[:, 1] < 0))
    dv[flip] *= -1  # one direction per street, whichever way the edge was drawn
    P.append(q)
    T.append(dv)
P, T = np.concatenate(P), np.concatenate(T)
X, Z = np.meshgrid(x0 + (np.arange(nx) + 0.5) * S, z0 + (np.arange(nz) + 0.5) * S)
c = np.column_stack([X.ravel(), Z.ravel()])
_, i = cKDTree(P).query(c, workers=8)
r = c - P[i]
off = r[:, 0] * T[i, 1] - r[:, 1] * T[i, 0]  # right of the direction (x east, z north)
ang = np.mod(np.arctan2(T[i, 1], T[i, 0]) / np.pi, 1.0)
J = np.array([nodes[n] for n, k in deg.items() if k >= 3])
dj, _ = cKDTree(J).query(c, workers=8)
im = np.stack([
    np.clip(dist / 0.05, 0, 255), np.clip(off.reshape(nz, nx) / 0.1 + 128, 0, 255),
    (ang.reshape(nz, nx) * 256) % 256, np.clip((dj.reshape(nz, nx) - 9) / 14, 0, 1) * 255], -1).astype(np.uint8)
tmp = OUT / "roadmap.tmp.png"
Image.fromarray(im, "RGBA").save(tmp, optimize=True)
tmp.replace(OUT / "roadmap.png")
print(im.shape, (OUT / "roadmap.png").stat().st_size // 1024, "kB; road", round(road.mean() * 100, 1), "% of the core; widest half", dist.max())
