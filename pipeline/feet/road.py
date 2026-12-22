"""road.py: no tree on the asphalt. Looks at every tree of the finished tiles and ends with 1 if one stands on the roadway or within 20 cm of it. Needs SF_RAW, SF_WORK, SF_OUT."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import OUT, TILE
from streets_data import masks
T = [(f"{f.stem} {k} {n}", r[0] + int(f.stem.split("_")[0]) * TILE, r[2] + int(f.stem.split("_")[1]) * TILE)
     for f in sorted((OUT / "props").glob("*_*.json")) for k, rows in json.loads(f.read_text()).items() if k.startswith(("tree_", "palm_")) for n, r in enumerate(rows)]
P = np.array([t[1:] for t in T]); c = masks().curb(P[:, 0], P[:, 1]); bad = np.flatnonzero(c > -.2)
for k in bad: print(f"on the road: {T[k][0]} at {P[k].round(1).tolist()}, {c[k]:+.2f} m into it")
print(len(T), "trees,", len(bad), "on the roadway; the closest of the others", round(float(-c[c <= -.2].max()), 2), "m from it")
sys.exit(len(bad) > 0)
