"""The numbers of the houses are the city's own: what fixtures.ts hangs up as a `house_number` becomes the figures of that lot's address (raw/sfgov parcels), one item `digit` each, in one of 14 makes.

items_place.py calls `figures(rows of all tiles)`; it gives back a function (tile, row) -> rows. A lot with several doors gets its first number at one end and its last at the other.
"""
import pickle

import numpy as np
import shapely

from common import WORK
from streets_base import rnd

STEP = [.074, .075, .080, .098, .066, .084, .080, .080, .070, .084, .108, .056, .080, .072]      # as in blender/items/recipes_number.py


def figures(tiles):
    lots = pickle.loads((WORK / "bld_parcels.pkl").read_bytes())
    ids, polys = list(lots), [p["poly"] for p in lots.values()]
    tree = shapely.STRtree(polys)
    rows = [(t, n, r) for t, l in tiles.items() for n, r in enumerate(l) if r[0] == "house_number"]
    P = np.array([(int(t.split("_")[0]) * 256 + r[2] - np.sin(r[5]) * 1.2, int(t.split("_")[1]) * 256 + r[4] - np.cos(r[5]) * 1.2) for t, _, r in rows]).reshape(-1, 2)
    a, b = tree.query(shapely.points(P), predicate="within")
    lot = dict(zip(a.tolist(), b.tolist()))
    doors = {}
    for i, (t, n, r) in enumerate(rows):
        if i in lot:
            doors.setdefault((lot[i], round(r[5], 1)), []).append(i)
    num = {}
    for (l, _), d in doors.items():
        q = lots[ids[l]]
        try:
            lo = int(q["addr"].split(" ", 1)[0])
            hi = int(q["to"] or lo)
        except ValueError:
            continue
        if lo <= 0:
            continue
        h = rows[d[0]][2][5]
        d.sort(key=lambda i: P[i] @ (np.cos(h), -np.sin(h)))
        have = list(range(lo, hi + 1, 2)) if lo <= hi < lo + 60 else [lo]
        for m, i in enumerate(d):
            num[i] = have[min(len(have) - 1, round(m * (len(have) - 1) / max(1, len(d) - 1)))]
    out = {}
    for i, (t, n, r) in enumerate(rows):
        key = ("number", lot.get(i, -1 - i))
        s = str(num.get(i) or 2 * int(40 + 1100 * rnd("made", *key)) + int(2 * rnd("odd", *key)))
        st = int(len(STEP) * rnd("make", *key))
        w = np.array([-np.cos(r[5]), np.sin(r[5])]) * STEP[st]                      # to the right for who stands before it
        out[t, n] = [["digit", st * 10 + int(c), round(r[2] + w[0] * (m - (len(s) - 1) / 2), 3), r[3], round(r[4] + w[1] * (m - (len(s) - 1) / 2), 3), r[5], 1] for m, c in enumerate(s)]
    print("numbers", len(rows), "real", len(num), "of", len(set(lot.values())), "lots")
    return lambda t, n, r: out.get((t, n), [r])
