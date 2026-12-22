"""Pits beside the landmarks: building sites of 2023 and the insides of older blocks that the lidar took for ground, and that reach out past the model's walls.

  python ground_fills.py [--dry]     after ground_drops.py, before ground_mesh.py
  -> WORK/ground_h_*.npy, WORK/ground_drops.pkl (walls that held a pit's edge go), WORK/ground_yards.pkl (yards that were laid out on its floor), OUT/height.bin; WORK/ground_fills.npz: x, z, old, new of every cell that moved

Only lots are filled, and only what no water would run out of: a pit is filled to its rim, a slope stays as it is.
"""
from __future__ import annotations

import heapq
import json
import pickle
import sys

import numpy as np
import shapely

import landmark_mask
from common import OUT, WORK
from ground_io import put
from heightfield import X0, Z0

CURB = 0.15
LEAST = 0.25                       # m, what is shallower is no pit
ROOM = 6                           # m round a model's walls
# paved today: corners, height at the building's walls. Outside of them the ground is right.
PAVED = {"millennium_tower": ([(1720.1, 1374.2), (1708.8, 1363.0), (1742.0, 1329.4), (1754.1, 1341.4)], 4.12)}

# where a model's neighbourhood was found to be steeper than any yard: name, x and z from, x and z to. A sunken court that is really there looks like a pit
# as well, so nothing else is filled. City Hall's places are its own slopes.
SEEN = [
    ("101_california", 1560, 1664, 1564, 1666), ("555_california", 1042, 1512, 1043, 1514), ("555_california", 1038, 1513, 1040, 1518),
    ("555_california", 1068, 1513, 1072, 1514), ("555_california", 1074, 1514, 1078, 1515), ("555_california", 1080, 1516, 1084, 1516),
    ("555_california", 1086, 1516, 1090, 1517), ("555_california", 1092, 1518, 1095, 1518), ("555_california", 1091, 1518, 1092, 1519),
    ("555_california", 1038, 1522, 1038, 1524), ("555_california", 1036, 1526, 1037, 1530), ("castro_theatre", -1608, -1810, -1606, -1804),
    ("castro_theatre", -1635, -1800, -1619, -1798), ("davies_symphony_hall", -463, -87, -462, -85), ("grace_cathedral", 212, 1488, 227, 1491),
    ("grace_cathedral", 239, 1492, 245, 1496), ("grace_cathedral", 260, 1495, 261, 1497), ("grace_cathedral", 247, 1496, 249, 1497),
    ("grace_cathedral", 263, 1496, 268, 1500), ("grace_cathedral", 163, 1504, 168, 1519), ("grace_cathedral", 232, 1523, 242, 1530),
    ("grace_cathedral", 246, 1528, 250, 1531), ("old_mint", 790, 469, 792, 470), ("old_mint", 803, 479, 806, 482),
    ("old_mint", 807, 483, 808, 485), ("old_mint", 815, 492, 822, 498), ("old_mint", 729, 498, 733, 501),
    ("old_mint", 820, 499, 822, 501), ("old_mint", 775, 543, 776, 545), ("painted_ladies", -1459, -234, -1457, -232),
    ("painted_ladies", -1460, -214, -1458, -205), ("palace_hotel", 1237, 1017, 1238, 1018), ("palace_hotel", 1234, 1020, 1236, 1022),
    ("palace_hotel", 1224, 1022, 1234, 1034), ("palace_hotel", 1226, 1032, 1231, 1036), ("peace_pagoda", -1227, 728, -1212, 731),
    ("peace_pagoda", -1229, 730, -1225, 732), ("peace_pagoda", -1225, 730, -1222, 732), ("peace_pagoda", -1214, 732, -1210, 734),
    ("sfmoma", 1324, 886, 1342, 903), ("st_marys_cathedral", -780, 623, -775, 624), ("st_marys_cathedral", -888, 631, -882, 636),
    ("st_marys_cathedral", -889, 632, -887, 638), ("st_marys_cathedral", -891, 634, -890, 637), ("sutro_tower", -3215, -2608, -3213, -2603),
]


def flood(h, rim):
    """The lowest level at which water that falls on each cell runs off to a cell of `rim`."""
    out = np.where(rim, h, np.inf)
    q = [(h[k, i], k, i) for k, i in zip(*np.nonzero(rim))]
    heapq.heapify(q)
    while q:
        y, k, i = heapq.heappop(q)
        if y > out[k, i]:
            continue
        for a, b in ((k - 1, i), (k + 1, i), (k, i - 1), (k, i + 1)):
            if 0 <= a < h.shape[0] and 0 <= b < h.shape[1]:
                v = max(y, h[a, b])
                if v < out[a, b]:
                    out[a, b] = v
                    heapq.heappush(q, (v, a, b))
    return out


def between(h, free, rounds=3000):
    """The free cells as a skin stretched between the others."""
    y = np.where(free, h[~free].mean(), h)
    for _ in range(rounds):
        p = np.pad(y, 1, mode="edge")
        y = np.where(free, (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4, y)
    return y


def clear(x, z, log=print):
    """Takes away the walls beside the pavement (WORK/ground_walls.pkl) that held the edge of a pit: both sides are level now."""
    at = shapely.union_all(shapely.box(x - 0.5, z - 0.5, x + 0.5, z + 0.5)).buffer(2.6)
    shapely.prepare(at)
    W = pickle.load(open(WORK / "ground_walls.pkl", "rb"))
    keep, n = [], 0.0
    for w in W:
        p = np.asarray(w["p"])
        inside = shapely.contains_xy(at, p[:, 0], p[:, 1])
        tall = float(np.max(np.asarray(w["top"]) - np.asarray(w["foot"])))
        if inside.mean() > 0.6:
            n += float(np.hypot(*np.diff(p, axis=0).T).sum())
            log(f"  wall at ({p[:, 0].mean():.0f}, {p[:, 1].mean():.0f}), {np.hypot(*np.diff(p, axis=0).T).sum():.0f} m, {tall:.1f} m high")
        else:
            keep.append(w)
    log(f"{len(W) - len(keep)} walls beside the pavement taken away, {n:.0f} m")
    put(WORK / "ground_walls.pkl", keep)


def yards(x, z, log=print):
    """Front yards that were laid out on the floor of a pit are level with the pavement in front of them, like the filled ground behind."""
    from ground_yards import bil

    Y, h = pickle.load(open(WORK / "ground_yards.pkl", "rb")), np.load(WORK / "ground_h_final.npy", mmap_mode="r")
    pit, own, n = shapely.STRtree(shapely.points(x, z)), {}, 0
    for f in Y["faces"]:
        own.setdefault(f["yard"], []).append(f)
    for k, F in own.items():
        y = Y["yards"][k]
        if not len(pit.query(shapely.union_all([f["poly"] for f in F]), predicate="dwithin", distance=0.7)):
            continue
        u = np.arange(0.25, y["len"], 0.5)
        wall = float(bil(h, y["o"] + y["t"] * u[:, None] + y["n"] * y["D"]).mean()) + CURB
        if wall - y["L"] < 0.4 or y["kind"] == "flush":
            continue
        log(f"  yard {k} at ({y['o'][0]:.0f}, {y['o'][1]:.0f}): {y['kind']}, {y['T']:.2f} m, now level with the pavement at {y['a']:.2f}")
        y.update(kind="flush", nt=1, bank=0.0, L=wall, T=y["a"] - 0.02 * y["D"], by=y["b"])
        for f in F:
            f.pop("rim", None)
            f.update(kind="flush" if f["kind"] == "bed" else f["kind"], k=0, coef=(y["a"], y["b"], -0.02, 0.0))
        n += 1
    log(f"{n} front yards laid level")
    if n:
        put(WORK / "ground_yards.pkl", Y)


def main(log=print, dry=False):
    from scipy.ndimage import distance_transform_edt, label

    lot = np.load(WORK / "ground_h_lot.npy")
    cls = np.load(WORK / "surface_class.npy", mmap_mode="r")
    new, moved = lot.copy(), np.zeros(lot.shape, bool)
    for name, x0, z0, _, solid, *_ in landmark_mask._load():
        n = solid.shape[0] // 4 + 40, solid.shape[1] // 4 + 40
        k0, i0 = int(z0 - Z0) - 20, int(x0 - X0) - 20
        s = np.s_[k0:k0 + n[0], i0:i0 + n[1]]
        h = lot[s].astype(float)
        zz, xx = np.meshgrid(np.arange(n[0]) + k0 + Z0, np.arange(n[1]) + i0 + X0, indexing="ij")
        a, b = np.rint((zz - z0) * 4).astype(int), np.rint((xx - x0) * 4).astype(int)
        ok = (a >= 0) & (b >= 0) & (a < solid.shape[0]) & (b < solid.shape[1])
        body = ok & solid[np.clip(a, 0, solid.shape[0] - 1), np.clip(b, 0, solid.shape[1] - 1)]
        own = np.isin(cls[s], (0, 4, 5, 7, 8))
        if name in PAVED:
            ring, level = PAVED[name]
            free = shapely.contains_xy(shapely.Polygon(ring).buffer(1.5), xx, zz) & own
            y = between(np.where(body, level - CURB, h), free & ~body)
            y[free & body] = level - CURB
            m = free & (np.abs(y - h) > 0.02)
        else:
            near = distance_transform_edt(~body) <= ROOM
            edge = np.zeros(n, bool)
            edge[[0, -1]] = edge[:, [0, -1]] = True
            y = flood(h, edge)
            m = near & own & (y - h > LEAST)
            k, c = label(m)
            seen = np.zeros(n, bool)
            for _, xa, za, xb, zb in (q for q in SEEN if q[0] == name):
                seen |= (xx > xa - 2) & (xx < xb + 2) & (zz > za - 2) & (zz < zb + 2)
            m = np.isin(k, np.setdiff1d(np.unique(k[seen]), [0]))
        out = m & ~body
        if m.any():
            log(f"{name}: {int(m.sum())} m2, {int(out.sum())} of them in the open; deepest there {(y - h)[out].max() if out.any() else 0:.2f} m")
        new[s] = np.where(m, y, new[s])
        moved[s] |= m
    k, i = np.nonzero(moved)
    log(len(k), "cells moved")
    if dry:
        return
    f = np.load(WORK / "ground_fills.npz") if (WORK / "ground_fills.npz").exists() else None
    # the step `drops` starts from the survey again: the file alone doesn't say that the heights are filled
    if f is not None and np.median(np.abs(lot[(f["z"] - Z0).astype(int), (f["x"] - X0).astype(int)] + CURB - f["new"])) < 0.05:
        log("filled before: only the yards and walls are looked at again")
        yards(f["x"], f["z"], log)
        return clear(f["x"].astype(float), f["z"].astype(float), log)
    for f in ("lot", "final"):
        q = np.load(WORK / f"ground_h_{f}.npy")
        q[moved] = new[moved]
        put(WORK / f"ground_h_{f}.npy", q)
    # a wall that held the edge of a pit has the same ground on both sides now
    D = pickle.load(open(WORK / "ground_drops.pkl", "rb"))
    at = shapely.union_all(shapely.box(i + X0 - 0.5, k + Z0 - 0.5, i + X0 + 0.5, k + Z0 + 0.5)).buffer(1.2)
    shapely.prepare(at)
    go = [at.contains(shapely.LineString([w["a"], w["b"]])) for w in D["walls"]]
    stay = [not at.contains(shapely.LineString(np.asarray(r["p"])[:, :2])) if len(r["p"]) > 1 else True for r in D["runs"]]
    log(sum(go), "walls and", len(stay) - sum(stay), "runs taken away")
    D["walls"], D["runs"] = [w for w, g in zip(D["walls"], go) if not g], [r for r, g in zip(D["runs"], stay) if g]
    put(WORK / "ground_drops.pkl", D)
    clear((i + X0).astype(float), (k + Z0).astype(float), log)
    yards((i + X0).astype(float), (k + Z0).astype(float), log)
    J = json.loads((OUT / "height.json").read_text())
    q = np.frombuffer((OUT / "height.bin").read_bytes(), "<u2").reshape(J["nz"], J["nx"]).copy()
    a, b = k + Z0 - J["z0"], i + X0 - J["x0"]
    g = (a % J["step"] == 0) & (b % J["step"] == 0)
    u, v = (a[g] // J["step"]).astype(int), (b[g] // J["step"]).astype(int)
    y = np.rint((new[k[g], i[g]] - J["base"]) / J["scale"]).astype("<u2")
    log("height.bin:", int((q[u, v] != y).sum()), "knots")
    q[u, v] = y
    put(OUT / "height.bin", q.tobytes())
    np.savez_compressed(WORK / "ground_fills.npz", x=i + X0, z=k + Z0, old=lot[k, i] + CURB, new=new[k, i] + CURB)


if __name__ == "__main__":
    main(dry="--dry" in sys.argv)
