"""Places in the finished tiles where paving hangs like a cloth, and where the ground stands against a landmark's wall in two layers. To be looked at after every new run.

  SF_WORK=<work> SF_OUT=<data> python ground_steep.py [file for the list]

steep   paving, asphalt or an open lot that falls by more than STEEP over more than HIGH metres, where neither a bank nor a lawn is drawn, outside every house: a wall or
        a flight of steps that the terrain shows as a slope. Neighbouring faces are one place.
twice   within REACH of a landmark's wall, outside it, two layers of ground one above the other: the upper one goes through the wall above its foot
"""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool

import numpy as np
import shapely

import landmark_mask
import sfm
from common import OUT, TILE, WORK
from heightfield import NX, NZ, X0, Z0

STEEP, HIGH, REACH = 1.0, 1.0, 1.0
WALLS = ("retaining", "curb")


def faces(f):
    """(corners in the world, kind, name) of one tile's ground; kind 0 paving, 1 open lot, 2 planted, 3 walls and kerbs"""
    i, j = map(int, f.stem.split("_"))
    P, K = [], []
    for m in sfm.read(f):
        t = np.asarray(m["index"]).reshape(-1, 3)
        p = np.asarray(m["position"], float)[t] + [i * TILE, 0, j * TILE]
        n, mat = m.get("name"), m["material"]
        u = np.asarray(m["uv"], float)[t][:, :, 0].min(1) if "uv" in m else np.zeros(len(t))
        if mat in ("structure", "curb"):
            k = np.full(len(t), 3)
        elif mat in ("grass", "dirt", "rock", "water") or n == "yard" and mat == "path":
            k = np.full(len(t), 2)
        elif mat == "lot":
            k = np.full(len(t), 1)
        elif n == "path":
            k = np.where(np.abs(u - 5) < 0.3, 2, 0)                             # 5: trodden earth
        else:
            k = np.zeros(len(t), int)
        P.append(p)
        K.append(k)
    return np.concatenate(P), np.concatenate(K)


def steep(f):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    P, K = faces(f)
    # a lot that the picture from the air shows green is drawn as a lawn (src/world/lawn.ts)
    c = P.mean(1)
    k, i = np.clip((c[:, 2] - Z0 + 0.5).astype(int), 0, NZ - 1), np.clip((c[:, 0] - X0 + 0.5).astype(int), 0, NX - 1)
    K = np.where((K == 1) & _lawn[k, i], 2, K)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    plan = np.abs(n[:, 1])
    s = (K < 2) & (np.hypot(n[:, 0], n[:, 2]) > STEEP * plan) & (plan > 0.03 * np.linalg.norm(n, axis=1))
    P, K, plan = P[s], K[s], plan[s] / 2
    if not len(P):
        return []
    key = np.unique(np.round(P.reshape(-1, 3) * 50).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 3)
    a, b = key.ravel(), np.repeat(np.arange(len(P)), 3) + key.max() + 1
    lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(b.max() + 1,) * 2), directed=False)[1][key[:, 0]]
    i, j = map(int, f.stem.split("_"))
    box = shapely.box(i * TILE - 1, j * TILE - 1, (i + 1) * TILE + 1, (j + 1) * TILE + 1)
    out = []
    for q in np.unique(lab):
        m = lab == q
        y = P[m][:, :, 1]
        if np.ptp(y) < HIGH:
            continue
        c = P[m].mean(1)
        out.append([np.ptp(y), plan[m].sum(), int((K[m] * plan[m]).sum() > 0.5 * plan[m].sum()), c, y.min(), np.ptp(P[m][:, :, [0, 2]].reshape(-1, 2), 0)])
    if not out:
        return []
    H = _houses()
    res = []
    for h, a, kind, c, low, size in out:
        p = shapely.points(c[:, [0, 2]])
        inside = np.zeros(len(p), bool)
        inside[H.query(p, predicate="dwithin", distance=0.05)[0]] = True
        inside |= [landmark_mask.inside(x, z) is not None for x, _, z in c]
        if (~inside).sum() == 0:
            continue
        v = c[~inside]
        if np.ptp(v[:, 1]) < 0.5 * HIGH and len(v) > 1 or a < 0.3:
            continue
        m = v[len(v) // 2]
        res.append((round(float(np.ptp(v[:, 1]) if len(v) > 1 else h), 2), round(float(a * (~inside).mean()), 1), "lot" if kind else "paving", round(float(m[0]), 1), round(float(m[2]), 1), round(float(low), 2), round(float(size.max()), 1)))
    return res


_h = _lawn = None


def _houses():
    global _h
    if _h is None:
        import json
        P = []
        for f in (OUT / "buildings").glob("*.json"):
            if len(f.stem.split("_")) == 2:
                o = np.array([int(k) for k in f.stem.split("_")]) * TILE
                P += [shapely.Polygon(np.reshape(p["ring"], (-1, 2)) + o) for b in json.loads(f.read_text())["buildings"] for p in b["parts"]]
        _h = shapely.STRtree(P)
    return _h


def twice(m):
    """Cells of one landmark's surroundings with two layers of ground."""
    from scipy.ndimage import distance_transform_edt, label

    name, x0, z0, _, solid, floor, _ = m
    C = landmark_mask.CELL
    d = distance_transform_edt(~solid) * C
    k, i = np.nonzero((d > 0) & (d <= REACH) & (floor == 0))
    if not len(k):
        return []
    p = np.column_stack([x0 + (i + .5) * C, z0 + (k + .5) * C])
    lo, hi = np.full(len(p), 9e9), np.full(len(p), -9e9)
    for a in range(int(p[:, 0].min() // TILE), int(p[:, 0].max() // TILE) + 1):
        for b in range(int(p[:, 1].min() // TILE), int(p[:, 1].max() // TILE) + 1):
            f = OUT / "ground" / f"{a}_{b}.sfm"
            if not f.exists():
                continue
            P, K = faces(f)
            n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            P = P[(K < 3) & (np.abs(n[:, 1]) > 0.3 * np.linalg.norm(n, axis=1))]
            q = (P[:, :, 0].max(1) > p[:, 0].min()) & (P[:, :, 0].min(1) < p[:, 0].max()) & (P[:, :, 2].max(1) > p[:, 1].min()) & (P[:, :, 2].min(1) < p[:, 1].max())
            P = P[q]
            t = shapely.STRtree(shapely.polygons(P[:, :, [0, 2]]))
            u, v = t.query(shapely.points(p), predicate="within")
            A, B, D = P[v, 0], P[v, 1], P[v, 2]
            det = (B[:, 0] - A[:, 0]) * (D[:, 2] - A[:, 2]) - (B[:, 2] - A[:, 2]) * (D[:, 0] - A[:, 0])
            s = ((p[u, 0] - A[:, 0]) * (D[:, 2] - A[:, 2]) - (p[u, 1] - A[:, 2]) * (D[:, 0] - A[:, 0])) / det
            r = ((B[:, 0] - A[:, 0]) * (p[u, 1] - A[:, 2]) - (B[:, 2] - A[:, 2]) * (p[u, 0] - A[:, 0])) / det
            y = A[:, 1] + s * (B[:, 1] - A[:, 1]) + r * (D[:, 1] - A[:, 1])
            np.minimum.at(lo, u, y)
            np.maximum.at(hi, u, y)
    g = np.zeros(solid.shape)
    g[k, i] = np.where(hi > -9e8, hi - lo, 0)
    lab, n = label(g > 0.15, np.ones((3, 3)))
    return [(round(float(g[lab == q].max()), 2), round(float((lab == q).sum() * C * C), 2), name, *np.round(np.array(np.nonzero(lab == q)).mean(1)[::-1] * C + [x0, z0], 1).tolist()) for q in range(1, n + 1)]


if __name__ == "__main__":
    T = sorted(f for f in (OUT / "ground").glob("*_*.sfm") if len(f.stem.split("_")) == 2)
    from ground_lots import grown
    from ground_surface import rasterize
    _lawn = grown(X0, Z0, (NZ, NX), rasterize([f[2] for f in pickle.load(open(WORK / "surfaces.pkl", "rb"))["faces"] if f[3] == "road"]) > 0)
    with Pool(12) as pool:
        A = sorted((r for l in pool.imap_unordered(steep, T, 4) for r in l), reverse=True)
        B = sorted((r for l in pool.imap_unordered(twice, landmark_mask._load()) for r in l), reverse=True)
    A = [r for r in A if r[0] >= HIGH]
    print(f"steep: {len(A)} places in {len(T)} tiles, {sum(r[2] == 'paving' for r in A)} of them paving; higher than 2 m: {sum(r[0] > 2 for r in A)}")
    for r in A[:25]:
        print("  %.2f m high, %.1f m2 in plan, %s at (%.1f, %.1f), foot %.2f, %.1f m long" % r)
    print(f"twice: {len(B)} places at landmarks")
    for r in B[:25]:
        print("  %.2f m apart, %.2f m2, %s at (%.1f, %.1f)" % r)
    if len(sys.argv) > 1:
        import csv
        with open(sys.argv[1], "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["what", "metres", "m2", "kind", "x", "z", "foot", "long"])
            w.writerows([("steep", *r) for r in A] + [("twice", *r) for r in B])
