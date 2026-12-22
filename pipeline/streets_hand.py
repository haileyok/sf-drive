"""Things that no list of the city has and that everybody knows. `put(rows, height)` for streets.py;
  SF_OUT=<public/data> python streets_hand.py     puts them into finished tiles (data/props) on the ground that is drawn there; again it changes nothing"""
from __future__ import annotations

import json
import math
import os

# (kind, x, z, what they face[, look]); the four floodlights of Kezar Stadium look at the middle of the field
KEZAR = (-3511.0, -1289.0)
THINGS = [("stadium_mast", x, z, KEZAR) for x, z in ((-3485.0, -1216.9), (-3539.0, -1218.0), (-3537.0, -1359.6), (-3483.0, -1358.9))]      # each behind its hut
# post lamps along the edges of the Peace Plaza, which was black at night: 1.8 m free all round, not before the pagoda's steps. Plain globes (v1); which lamps the real square has isn't known
THINGS += [("lamp_acorn", x, z, (-1212.0, 757.0), 1) for x, z in ((-1235.35, 766.0), (-1232.65, 749.5), (-1192.6, 777.5), (-1189.5, 760.0), (-1189.5, 744.0), (-1204.0, 738.0))]
# trees that stand on the drive and the walk before the Fairmont (ground_sites.py): over onto the lawn
MOVED = [("tree_elm", (451.0, 1588.0), (450.6, 1603.0)), ("tree_cherry", (461.0, 1584.0), (456.2, 1595.0))]
# and one more there, for which the lawn has no room: it goes (the second place is where an older list had put it, in the roadway of Sacramento Street)
GONE = [("tree_pittosporum", 460.0, 1575.0), ("tree_pittosporum", 453.2, 1610.0)]
KERB, ROOM = .55, .7                          # metres from a trunk to the kerb and to a wall, as in trees_clear.py, which runs before this and doesn't see what is moved here
# its two lowered kerbs: nobody parks there (x, z, metres round it)
FREE = [(448.35, 1583.3, 6.5), (454.3, 1548.9, 6.5)]
# lamps at the edge of a pier whose deck the heights don't have: they stood in the bay
SUNK = [("lamp_acorn", 2217.2, 1534.5), ("lamp_acorn", 2225.2, 1510.5), ("lamp_acorn", 2230.2, 1497.0)]


def put(rows, height, x0=0.0, z0=0.0, size=None):
    """-> how many are new. rows: {kind: [row]} in metres from (x0, z0); size: only what lies in that square"""
    new = 0
    for k, x, z, at, *look in THINGS:
        a, b = x - x0, z - z0
        if size and not (0 <= a < size and 0 <= b < size) or any(math.hypot(r[0] - a, r[2] - b) < 1 for r in rows.get(k, [])):
            continue
        rows.setdefault(k, []).append([round(a, 2), round(height(x, z), 2), round(b, 2), round(math.atan2(at[0] - x, at[1] - z), 3), 1.0, *(look or [0])])
        new += 1
    return new


def tidy(rows, height, x0, z0):
    """-> how many trees went over to their new places and how many cars are gone"""
    from streets_base import masks

    moved, m = 0, masks()
    for k, _, to in MOVED:                    # typed by hand, so looked up: a wrong metre put a tree onto the asphalt once
        if m.curb(*to) > -KERB or m.bdist(*to) < ROOM:
            raise SystemExit(f"{k} can't move to {to}: {float(m.curb(*to)):+.2f} m into the road, {float(m.bdist(*to)):.2f} m from a wall")
    for k, (x, z), to in MOVED:
        for r in rows.get(k, []):
            if math.hypot(r[0] + x0 - x, r[2] + z0 - z) < .7:
                r[:3] = round(to[0] - x0, 2), round(height(*to), 2), round(to[1] - z0, 2)
                del r[6:]
                moved += 1
    for k, x, z in SUNK + GONE:
        if k in rows:
            rows[k] = [r for r in rows[k] if math.hypot(r[0] + x0 - x, r[2] + z0 - z) > 1]
    cars = rows.get("parked_car", [])
    rows["parked_car"] = [r for r in cars if all(math.hypot(r[0] + x0 - x, r[2] + z0 - z) > d for x, z, d in FREE)]
    gone = len(cars) - len(rows["parked_car"])
    if not cars:
        del rows["parked_car"]
    return moved, gone


if __name__ == "__main__":
    import numpy as np

    from common import OUT, TILE
    from streets_walls import surface

    def ground(x, z):
        """also where a house stood in their place and left a hole"""
        ring = [(x, z), *((x + 1.4 * math.cos(a), z + 1.4 * math.sin(a)) for a in range(6))]
        y = surface(OUT, np.array(ring))
        return float(y[0] if np.isfinite(y[0]) else np.nanmedian(y))

    for i, j in sorted({(math.floor(x / TILE), math.floor(z / TILE)) for x, z in [*(t[1:3] for t in THINGS), *(m[1] for m in MOVED), *(f[:2] for f in FREE), *(s[1:] for s in SUNK + GONE)]}):
        f = OUT / "props" / f"{i}_{j}.json"
        was = f.read_text()
        rows = json.loads(was)
        n = put(rows, ground, i * TILE, j * TILE, TILE)
        moved, gone = tidy(rows, ground, i * TILE, j * TILE)
        if json.dumps(rows, separators=(",", ":")) != was:
            t = f.with_suffix(f".{os.getpid()}.tmp")
            t.write_text(json.dumps(rows, separators=(",", ":")))
            os.replace(t, f)
        print(f.name, n, "new,", moved, "moved,", gone, "cars gone", [r for k in {k for k, *_ in THINGS} for r in rows.get(k, [])])
