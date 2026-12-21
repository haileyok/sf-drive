"""Things that no list of the city has and that everybody knows. `put(rows, height)` for streets.py;
  SF_OUT=<public/data> python streets_hand.py     puts them into finished tiles (data/props) on the ground that is drawn there; again it changes nothing"""
from __future__ import annotations

import json
import math
import os

# the four floodlights of Kezar Stadium look at the middle of the field: (kind, x, z, what they face)
KEZAR = (-3511.0, -1289.0)
THINGS = [("stadium_mast", x, z, KEZAR) for x, z in ((-3485.0, -1219.0), (-3539.0, -1220.0), (-3537.0, -1358.0), (-3483.0, -1357.0))]


def put(rows, height, x0=0.0, z0=0.0, size=None):
    """-> how many are new. rows: {kind: [row]} in metres from (x0, z0); size: only what lies in that square"""
    new = 0
    for k, x, z, at in THINGS:
        a, b = x - x0, z - z0
        if size and not (0 <= a < size and 0 <= b < size) or any(math.hypot(r[0] - a, r[2] - b) < 1 for r in rows.get(k, [])):
            continue
        rows.setdefault(k, []).append([round(a, 2), round(height(x, z), 2), round(b, 2), round(math.atan2(at[0] - x, at[1] - z), 3), 1.0, 0])
        new += 1
    return new


if __name__ == "__main__":
    import numpy as np

    from common import OUT, TILE
    from streets_walls import surface

    def ground(x, z):
        """also where a house stood in their place and left a hole"""
        ring = [(x, z), *((x + 1.4 * math.cos(a), z + 1.4 * math.sin(a)) for a in range(6))]
        y = surface(OUT, np.array(ring))
        return float(y[0] if np.isfinite(y[0]) else np.nanmedian(y))

    for i, j in sorted({(math.floor(x / TILE), math.floor(z / TILE)) for _, x, z, _ in THINGS}):
        f = OUT / "props" / f"{i}_{j}.json"
        rows = json.loads(f.read_text())
        n = put(rows, ground, i * TILE, j * TILE, TILE)
        if n:
            t = f.with_suffix(f".{os.getpid()}.tmp")
            t.write_text(json.dumps(rows, separators=(",", ":")))
            os.replace(t, f)
        print(f.name, n, "new", [r for k in {k for k, *_ in THINGS} for r in rows.get(k, [])])
