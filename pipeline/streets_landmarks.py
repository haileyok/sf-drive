"""Props and the landmarks of blender/landmarks: nothing stands in their walls, no tree within 2.5 m of them, and what stands on their own steps or plinth stands on top of those.

  clear(rows)                                         rows of all kinds in world metres, as streets.py gathers them
  SF_OUT=<public/data> python streets_landmarks.py    the same for finished tiles (data/props); writes only those that change"""
from __future__ import annotations

import json
import os
import re

from landmark_mask import floor, inside

CROWN = 2.5
FREE = re.compile(r"cable_|subway_entrance")   # they have a place of their own


def clear(rows, x0=0.0, z0=0.0):
    """Takes out and lifts; says what: [(kind, x, z, landmark or metres up)]"""
    said = []
    for k, a in rows.items():
        if FREE.match(k):
            continue
        tree, keep = re.match(r"tree_|palm_", k), []
        for r in a:
            x, z = r[0] + x0, r[2] + z0
            name = inside(x, z, CROWN if tree else 0.0)
            if name:
                said.append((k, round(x, 1), round(z, 1), name))
                continue
            y = floor(x, z)
            # signs hang on their posts: only what stands at the ground's height is told by the floor
            if y is not None and 0.04 < abs(y - r[1]) < 1.2 and not k.startswith(("sign", "street_blade")):
                said.append((k, round(x, 1), round(z, 1), round(y - r[1], 2)))
                r = [r[0], round(y, 2), *r[2:]]
            keep.append(r)
        rows[k] = keep
    return said


if __name__ == "__main__":
    from common import OUT, TILE
    for f in sorted((OUT / "props").glob("*_*.json")):
        i, j = (int(v) for v in f.stem.split("_"))
        rows = json.loads(f.read_text())
        said = clear(rows, i * TILE, j * TILE)
        if said:
            print(f.name, *said, sep="\n  ")
            t = f.with_suffix(f".{os.getpid()}.tmp")
            t.write_text(json.dumps(rows, separators=(",", ":")))
            os.replace(t, f)
