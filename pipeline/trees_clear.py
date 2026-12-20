"""Trees out of the way: public/data/props/*.json, changed in place after streets.py, ground and buildings are there.

The lists the trees come from are off by a metre or two, so some stood on the roadway or in a wall. A tree on asphalt goes to the nearest paving within 3 m
and one in or at a wall steps back from it, or both go. A crown that would reach through a house is cut back to what fits: a street tree is pruned too.
    python trees_clear.py [--dry]
"""
import json
import sys
from collections import Counter

import numpy as np

from common import OUT, TILE
from streets_base import ground, masks
from streets_trees import CLASS

ROOM, KERB = 0.7, 0.55                       # from the trunk to a wall and to the kerb
LEAST = 0.62                                 # a crown is cut back to this at most
RING = np.array([(r * np.sin(a), r * np.cos(a)) for r in np.arange(0.4, 3.01, 0.2) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])


def main():
    m, stat, seen = masks(), Counter(), 0
    for f in sorted((OUT / "props").glob("*.json")):
        d = json.loads(f.read_text())
        i, j = map(int, f.stem.split("_"))
        x0, z0, touched = i * TILE, j * TILE, False
        for k in [k for k in d if k.startswith(("tree_", "palm_"))]:
            keep = []
            wide = CLASS[k][1] / 2 if k in CLASS else 2.0
            for r in d[k]:
                seen += 1
                x, z = r[0] + x0, r[2] + z0
                road, wall = float(m.curb(x, z)), float(m.bdist(x, z))
                if road > -0.15 or wall < ROOM * 0.6:
                    q = RING + (x, z)
                    good = (m.curb(q[:, 0], q[:, 1]) < -KERB) & (m.bdist(q[:, 0], q[:, 1]) > ROOM)
                    if not good.any():
                        stat["gone, on the road" if road > -0.15 else "gone, in a wall"] += 1
                        touched = True
                        continue
                    x, z = q[good][0]
                    r = [round(x - x0, 2), round(float(ground([(x, z)])[0]), 2), round(z - z0, 2), *r[3:]]
                    stat["moved, from the road" if road > -0.15 else "moved, from a wall"] += 1
                    wall, touched = float(m.bdist(x, z)), True
                room = wall * 1.2 + 0.6                       # twigs may touch a wall
                if wide * r[4] > room and not k.startswith("palm_"):
                    s = max(LEAST, room / (wide * r[4]))
                    if s < 0.97:
                        r = [*r[:4], round(r[4] * s, 3), *r[5:]]
                        stat["cut back"] += 1
                        touched = True
                keep.append(r)
            d[k] = keep
        if touched and "--dry" not in sys.argv:
            f.write_text(json.dumps(d, separators=(",", ":")))
    print(seen, "trees;", ", ".join(f"{k} {v}" for k, v in sorted(stat.items())))


if __name__ == "__main__":
    main()
