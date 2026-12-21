"""assets/player/shops.bin: every shop front with the glass it is lit through, so that people before it stand in its light (src/player/shops.ts).

  python shops.py WORK/shops.json out/shops.bin [extent.ts]          again when BUILDINGS wrote a new WORK/shops.json; extent.ts: that of the map the table was made for (default: this tree's)

Twelve bytes each: x0, z0, x1, z1 in decimetres from the map's corner (X0, Z0 of src/core/extent.ts), the glass from (decimetres above -50 m) as uint16, its height in decimetres and
the byte of its light (src/buildings/shopLight.ts). Sorted by squares of 32 m, row by row; what comes first is how many there are (uint32), then the first of every square.
"""
import json
import os
import re
import sys

import numpy as np

ext = open(sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src/core/extent.ts")).read()
TILE, I0, I1, J0, J1 = (int(re.search(rf"\b{k} = (-?\d+)", ext)[1]) for k in ("TILE", "I0", "I1", "J0", "J1"))
X, Z, SIDE, CELL = I0 * TILE, J0 * TILE, (I1 - I0) * TILE, 32
assert SIDE == (J1 - J0) * TILE and SIDE * 10 < 65536, "the squares and the decimetres in sixteen bits are made for a square map below 6.5 km"
N = SIDE // CELL
R = []
for rows in json.load(open(sys.argv[1])).values():
    for r in rows:
        x0, z0, x1, z1, lo, hi, byte = *r[2:6], r[7], r[8], r[14]
        if hi > lo + .3 and min(x0, x1) >= X and min(z0, z1) >= Z and max(x0, x1) < X + SIDE and max(z0, z1) < Z + SIDE:
            R.append((x0, z0, x1, z1, lo, hi, byte))
R = np.array(R)
c = ((R[:, 1] + R[:, 3]) / 2 - Z) // CELL * N + ((R[:, 0] + R[:, 2]) / 2 - X) // CELL
o = np.argsort(c, kind="stable")
R, c = R[o], c[o].astype(int)
D = np.zeros(len(R), np.dtype([("p", "<u2", 4), ("y", "<u2"), ("h", "u1"), ("b", "u1")]))
D["p"] = np.rint((R[:, :4] - [X, Z, X, Z]) * 10)
D["y"] = np.rint((R[:, 4] + 50) * 10)
D["h"] = np.minimum(np.rint((R[:, 5] - R[:, 4]) * 10), 255)
D["b"] = R[:, 6]
first = np.searchsorted(c, np.arange(N * N + 1)).astype("<u2" if len(R) < 65536 else "<u4")
with open(sys.argv[2], "wb") as f:
    f.write(np.uint32(len(R)).tobytes() + D.tobytes() + first.tobytes())
print(len(R), "shop fronts,", 4 + D.nbytes + first.nbytes, "bytes; longest", round(np.hypot(R[:, 2] - R[:, 0], R[:, 3] - R[:, 1]).max(), 1), "m")
