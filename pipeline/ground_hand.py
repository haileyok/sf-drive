"""Ramps between two walls that the survey's terrain shows as a hump: the second wall, which ground_drops.py did not find, and an even way up between them.

  python ground_hand.py [--dry]     after ground_drops.py (and ground_fills.py), before ground_mesh.py; run again it changes nothing more
  -> WORK/ground_h_{lot,final}.npy, ground_drops.pkl, ground_drops_near.npy, OUT/height.bin; WORK/ground_hand.npz: x, z, old, new of every cell that moved
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import shapely

import ground_drops as gd
import ground_walls as gw
from common import OUT, WORK
from ground_io import put
from heightfield import X0, Z0

CURB = gd.CURB_H
# wall: the line of the one that is there, by its ends. new: from, to (what it holds back lies to the left of that direction). way: x and height of the drawn
# ground at both ends of the ramp. low: height of the drawn ground beyond the new wall. The way beside the end of the alley at (553, 1980) runs down from the
# playground's level to the yard in the east; in the photo it is a light strip between two edges, in the survey a ridge a metre over both sides.
RAMPS = [dict(wall=((555.2, 1981.6), (572.4, 1984.5)), new=((572.6, 1987.4), (563.1, 1986.3)), way=((558.0, 37.55), (576.0, 35.2)), low=35.15, back=2.5)]


def ways():
    """The ramps from their upper end to the end of the walls: nothing grows there."""
    out = []
    for r in RAMPS:
        (a, b), (c, d), top = np.array(r["wall"]), np.array(r["new"]), r["way"][0][0]
        on = lambda p, q, x: p + (q - p) * (x - p[0]) / (q[0] - p[0])
        out.append(shapely.Polygon([on(a, b, top - 1.5), b, c, d, on(c, d, top - 1.5)]))
    return out


def main(log=print, dry=False):
    D = pickle.load(open(WORK / "ground_drops.pkl", "rb"))
    F = {k: np.load(WORK / f"ground_h_{k}.npy") for k in ("lot", "final")}
    cls = np.load(WORK / "surface_class.npy", mmap_mode="r")
    moved = []
    for r in RAMPS:
        a, b = (np.array(q) for q in r["new"])
        if any(np.hypot(*(w["a"] - a)) < 0.2 and np.hypot(*(w["b"] - b)) < 0.2 for w in D["walls"]):
            log("is there already:", r["new"])
            continue
        (xa, ya), (xb, yb) = r["way"]
        level = lambda x: np.interp(x, [xa, xb], [ya, yb])
        old = next(w for w in D["walls"] if np.hypot(*(w["a"] - r["wall"][0])) < 0.2 and np.hypot(*(w["b"] - r["wall"][1])) < 0.2)
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.hypot(*(b - a))
        new = dict(old, a=a, b=b, len=float(np.hypot(*(b - a))), tied=(True, True), n=n)
        p = gd.samples(new)
        new |= dict(p=p, g=np.ones(len(p)), hi=level(p[:, 0]), lo=np.minimum(np.full(len(p), r["low"]), level(p[:, 0]) - 0.15))
        new["J"] = float(np.median(new["hi"] - new["lo"]))
        m = old["p"][:, 0] > b[0] - 0.75                      # the old wall holds the ramp from here on, not a level strip
        old["hi"] = np.where(m, np.maximum(level(old["p"][:, 0]), old["lo"] + 0.1), old["hi"])
        # both walls go down with the ramp and stand a hand's breadth over it; the old one keeps its first piece
        at = old["p"][m]
        gone = [q for q in D["runs"] if any(np.hypot(*(np.asarray(q["p"])[-1, :2] - old["b"])) < 0.05 and np.hypot(*(c - at[0])) < 1.5 for c in np.asarray(q["p"])[:1, :2])]
        look = gone[0]["look"]
        D["runs"] = [q for q in D["runs"] if not any(q is g for g in gone)]
        sizes = (0.09, 0.0, 0.26, 0.18, 0.18)
        for w, k in ((old, np.nonzero(m)[0]), (new, np.arange(len(p)))):
            c = len(w["p"])
            run = gw.piece(dict(p=w["p"], n=np.tile(w["n"], (c, 1)), corner=np.zeros(c, bool), foot=w["lo"], up=True, wild=False), k, np.linspace(0, w["len"], c)[k], w["hi"][k], sizes, look)
            run["deep"] = 1.2
            gd.thin(run)
            D["runs"].append(run)
        D["walls"].append(new)
        log(len(gone), "piece of the old wall made anew")
        # the ground: the ramp between both walls, level ground beyond the new one, with a soft end
        way = shapely.Polygon([old["p"][m][0], old["b"], a, b])
        beyond = shapely.Polygon([a, b, b - n * r["back"], a - n * r["back"]])
        x0, z0, x1, z1 = (int(v) for v in np.round(np.array(shapely.union(way, beyond).buffer(3).bounds)))
        k0, i0 = int(z0 - Z0), int(x0 - X0)
        s = np.s_[k0:k0 + z1 - z0 + 1, i0:i0 + x1 - x0 + 1]
        zz, xx = np.meshgrid(np.arange(z0, z1 + 1.0), np.arange(x0, x1 + 1.0), indexing="ij")
        h = F["lot"][s].astype(float)
        pt = shapely.points(xx, zz)
        # upstream of the walls the hump's shoulder goes over into the ramp, within three metres
        up = shapely.Polygon([old["p"][m][0], b, b + (-3.5, -0.6), old["p"][m][0] + (-3.5, -0.6)])
        y = h.copy()
        y[shapely.intersects(beyond, pt)] = r["low"] - CURB
        q = shapely.distance(way, pt) < 0.01
        y[q] = level(xx[q]) - CURB
        q = shapely.intersects(up, pt) & ~q
        f = np.clip((old["p"][m][0][0] - xx) / 3.5, 0, 1)
        y[q] = (h * f + (level(xx) - CURB) * (1 - f))[q]
        go = (np.abs(y - h) > 0.02) & np.isin(cls[s], (0, 4, 5, 7, 8))
        k, i = np.nonzero(go)
        moved.append(np.column_stack([i + x0, k + z0, h[go] + CURB, y[go] + CURB]))
        log(f"{len(k)} cells moved, up to {np.abs(y - h)[go].max():.2f} m; slope of the ramp {100 * (ya - yb) / (xb - xa):.0f} %")
        for g in F.values():
            t = g[s]
            t[go] = y[go]
    if dry or not moved:
        return D, F, moved
    M = np.concatenate(moved)
    for k, g in F.items():
        put(WORK / f"ground_h_{k}.npy", g)
    put(WORK / "ground_drops.pkl", D)
    G = gd.Ground(D["walls"])
    put(WORK / "ground_drops_near.npy", G.band(gd.FADE + 0.1, 1).astype(np.uint8) + G.band(1.2, 1))
    J = json.loads((OUT / "height.json").read_text())
    q = np.frombuffer((OUT / "height.bin").read_bytes(), "<u2").reshape(J["nz"], J["nx"]).copy()
    u, v = (M[:, 1] - J["z0"]) / J["step"], (M[:, 0] - J["x0"]) / J["step"]
    g = (u % 1 == 0) & (v % 1 == 0)
    q[u[g].astype(int), v[g].astype(int)] = np.rint((M[g, 3] - CURB - J["base"]) / J["scale"]).astype("<u2")
    put(OUT / "height.bin", q.tobytes())
    log("height.bin:", int(g.sum()), "knots")
    np.savez_compressed(WORK / "ground_hand.npz", x=M[:, 0], z=M[:, 1], old=M[:, 2], new=M[:, 3])
    return D, F, moved


if __name__ == "__main__":
    main(dry="--dry" in sys.argv)
