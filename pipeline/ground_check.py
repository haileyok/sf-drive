"""Does the drawn ground follow the survey? Compares the meshes of public/data/ground with the lidar's bare earth on every metre of the map.

  python ground_check.py [out.json]      # after ground_mesh.py

Counted is open ground: no streets and paving, no front yards (they are terraces on purpose), nothing within a metre of a house, 1.5 m of a
retaining wall or under a deck. Off: more than LIM metres above everything the survey has within NEAR metres, or as much below it.
Prints how many places, how large, by what lies beside them; the list goes to out.json (WORK/ground_check.json), worst first.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt, label, maximum_filter, minimum_filter

from common import CORE, TILE, WORK
from ground_height import _Tile
from heightfield import X0, Z0

LIM, NEAR = 0.8, 1
OPEN = ("lot", "yard", "grass", "meadow", "dirt", "rock", "path", "pitch")
_g = {}


def _init():
    from ground_curbs import buildings

    _g["h"] = np.load(WORK / "ground_h.npy", mmap_mode="r")
    _g["none"] = np.load(WORK / "ground_nodata.npy", mmap_mode="r")
    _g["deck"] = np.load(WORK / "deck.npy", mmap_mode="r")
    _g["house"] = shapely.STRtree([g for g, _ in buildings()])
    _g["wall"] = shapely.STRtree([shapely.LineString(r["p"]) for r in pickle.load(open(WORK / "ground_walls.pkl", "rb"))])
    Y = pickle.load(open(WORK / "ground_yards.pkl", "rb"))
    _g["yard"] = shapely.STRtree([f["poly"] for f in Y["faces"]])


def tile(ij):
    i, j = ij
    n = int(TILE)
    c = np.arange(n) + 0.5
    x, z = (v.ravel() for v in np.meshgrid(c, c))
    y, _ = _Tile(i, j, OPEN).at(x, z)
    x, z = x + i * TILE, z + j * TILE
    k0, i0 = int(j * TILE - Z0), int(i * TILE - X0)
    s = np.s_[k0 - 4:k0 + n + 5, i0 - 4:i0 + n + 5]
    h = np.array(_g["h"][s], float)
    # the survey at the cells' middles, and the most and least of it around them
    h = (h[:-1, :-1] + h[1:, :-1] + h[:-1, 1:] + h[1:, 1:]) / 4
    w = 2 * NEAR + 1
    hi, lo = maximum_filter(h, w)[4:-4, 4:-4].ravel(), minimum_filter(h, w)[4:-4, 4:-4].ravel()
    d = np.where(y > hi, y - hi, np.where(y < lo, y - lo, 0.0))
    raw = y - h[4:-4, 4:-4].ravel()
    a = np.nonzero(np.isfinite(y))[0]
    bad = a[np.abs(d[a]) > 0.3]
    p = shapely.points(x[bad], z[bad])
    use = np.ones(len(bad), bool)
    for t, r in (("house", 1.0), ("wall", 1.5), ("yard", 0.3)):
        if len(p):
            use[np.unique(_g[t].query(p, predicate="dwithin", distance=r)[0])] = False
    under = distance_transform_edt(~(np.isfinite(_g["deck"][s]) | (np.asarray(_g["none"][s]) > 0)))[4:-5, 4:-5].ravel() < 3
    use &= ~under[bad]
    bad = bad[use]
    return len(a), np.column_stack([x[bad], z[bad], d[bad], raw[bad]])


def main():
    out = Path(sys.argv[1]) if sys.argv[1:] else WORK / "ground_check.json"
    I = [(i, j) for i in range(int(CORE[0] // TILE), int(CORE[2] // TILE)) for j in range(int(CORE[1] // TILE), int(CORE[3] // TILE))]
    with Pool(int(os.environ.get("SF_PROCS", 12)), _init) as p:
        R = p.map(tile, I, 4)
    P = np.concatenate([r[1] for r in R])
    w, h = int(CORE[2] - CORE[0]), int(CORE[3] - CORE[1])
    D = np.zeros((h, w), np.float32)
    D[(P[:, 1] - CORE[1]).astype(int), (P[:, 0] - CORE[0]).astype(int)] = P[:, 2]
    S = np.load(WORK / "ground_class0.npy", mmap_mode="r")[int(CORE[1] - Z0):, int(CORE[0] - X0):][:h, :w]
    from_street = distance_transform_edt((S == 0) | (S > 3))
    got = []
    for sign in (1, -1):
        lab, n = label(sign * D > LIM, np.ones((3, 3)))
        k, i = np.nonzero(lab)
        o = np.argsort(lab[k, i], kind="stable")
        k, i = k[o], i[o]
        for q in np.split(np.arange(len(k)), np.flatnonzero(np.diff(lab[k, i])) + 1) if len(k) else []:
            v = D[k[q], i[q]] * sign
            b = q[v.argmax()]
            got.append(dict(x=float(i[b] + CORE[0] + 0.5), z=float(k[b] + CORE[1] + 0.5), most=round(float(v.max() * sign), 2), m2=len(q),
                            street=round(float(from_street[k[b], i[b]]), 1)))
    got.sort(key=lambda g: -abs(g["most"]) * np.sqrt(g["m2"]))
    out.write_text(json.dumps(got))
    A = np.array([(g["most"], g["m2"], g["street"]) for g in got]).reshape(-1, 3)
    print(f"open ground {sum(r[0] for r in R) / 1e6:.2f} km2; off by more than {LIM} m: {len(got)} places, {int(A[:, 1].sum())} m2; "
          f"above {(A[:, 0] > 0).sum()}, below {(A[:, 0] < 0).sum()}; of 3 m2 and more {(A[:, 1] >= 3).sum()}; by more than 2 m {(np.abs(A[:, 0]) > 2).sum()}; "
          f"within 7 m of a street {(A[:, 2] < 7).sum()}")
    for g in got[:12]:
        print(g)


if __name__ == "__main__":
    main()
