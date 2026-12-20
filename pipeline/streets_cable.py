"""Cable cars that stand at the ends of their lines, and the turntable, on the tracks of OpenStreetMap. The ones that drive are for the traffic.

  python streets_cable.py                # into the tile files that are there (those of the last time go out first)
  python streets_cable.py --out DIR      # the same, but the files go to DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

from common import OUT, TILE
from streets_base import Props, ground, log
from streets_data import osm

TABLE = (730.4, 718.0)                             # Powell and Market
#        near this place on the track, looks to, variant, half the distance of the trucks
STAND = [((730.4, 718.0), (727.5, 737.2), 0, 1.95), ((718.9, 771.0), (722.0, 751.7), 1, 1.95), ((716.9, 783.4), (722.0, 751.7), 2, 1.95), ((1742.6, 1724.4), (1734.6, 1722.9), 3, 2.75)]


def track(p, to):
    """nearest place on the rails, and their direction there"""
    best = None
    for w in osm()["rail"]:
        if w["t"].get("gauge") != "1067" or w["t"]["railway"] == "turntable":
            continue
        L = np.asarray(w["p"], float)
        for a, b in zip(L[:-1], L[1:]):
            d = b - a
            t = np.clip((np.asarray(p) - a) @ d / max(d @ d, 1e-9), 0, 1)
            q = a + d * t
            r = np.linalg.norm(q - p)
            if best is None or r < best[0]:
                best = r, q, d / max(np.linalg.norm(d), 1e-9)
    r, q, d = best
    return q, d if d @ (np.asarray(to) - p) > 0 else -d, r


def run() -> Props:
    P = Props()
    for p, to, v, half in STAND:
        table = p == TABLE
        q, d, r = track(p, to)
        if table:                                 # the car stands in the middle of the table, whatever track ends there
            q, d = np.array(p), (np.array(to) - p) / np.linalg.norm(np.array(to) - p)
        h = float(np.arctan2(d[0], d[1]))
        side = np.array([d[1], -d[0]])
        y = ground(np.array([q + d * half * a + side * .533 * b for a in (1, -1) for b in (1, -1)]))
        pitch, roll = -float(np.arctan2(y[:2].mean() - y[2:].mean(), 2 * half)), float(np.arctan2(y[[0, 2]].mean() - y[[1, 3]].mean(), 1.066))
        up = .018 if table else .004
        P.add("cable_car", q[0], float(y.mean()) + up, q[1], h, 1, v, -1, round(pitch, 4), round(roll, 4))
        if table:
            P.add("cable_table", q[0], float(y.mean()) + .004, q[1], h, 1, 0, -1, round(pitch, 4), round(roll, 4))
        log("cable car", v, q.round(1), "heading", round(np.degrees(h)), "off the track", round(float(r), 2), "pitch", round(np.degrees(pitch), 1), "roll", round(np.degrees(roll), 1), "uneven", round(float(abs(y[0] - y[1] - y[2] + y[3]) / 4), 3))
    return P


if __name__ == "__main__":
    d = OUT / "props"
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else d
    new = run().tiles()
    src = out if out != d else d
    for f in sorted(src.glob("*.json")):
        t = json.loads(f.read_text())
        had = [t.pop(k, None) for k in ("cable_car", "cable_table")]
        t.update(new.get(f.stem, {}))
        if any(had) or f.stem in new:
            f.with_suffix(".new").write_text(json.dumps(t, separators=(",", ":")))
            f.with_suffix(".new").replace(f)
            log("tile", f.stem, {k: len(v) for k, v in new.get(f.stem, {}).items()})
