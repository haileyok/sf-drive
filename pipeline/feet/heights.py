"""heights.py <list.csv> [--write]: things stand on the ground again where GROUND has raised or lowered it. The list: x, z, old, new, one line per square metre that moved (round*/heights_changed*.csv).
What stands there gets the height of the ground as it is drawn; what hangs on a pole goes up or down with it. Run it before houses.py and lay.py."""
import json, math, os, sys
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import OUT, TILE
from streets_walls import surface
D = {}
for l in open(sys.argv[1]).read().split("\n")[1:]:
    if l.strip(): x, z, a, b = map(float, l.split(",")); D[math.floor(x), math.floor(z)] = b - a
stat, most, n = Counter(), 0, 0
for i, j in sorted({(int(x // TILE), int(z // TILE)) for x, z in D}):
    f = OUT / "props" / f"{i}_{j}.json"
    if not f.exists(): continue
    d = json.loads(f.read_text()); was = json.dumps(d); at = lambda r: (r[0] + i * TILE, r[2] + j * TILE); feet = []
    for hang in (False, True):
        for k, rows in d.items():
            if (k in ("sign", "street_blade")) != hang: continue
            for r in rows:
                x, z = at(r)
                if (math.floor(x), math.floor(z)) not in D: continue
                if hang:
                    m = [q for q in feet if math.hypot(q[0] - x, q[1] - z) < .45]; up = m[0][2] if m else D[math.floor(x), math.floor(z)]
                else:
                    y = float(surface(OUT, np.array([[x, z]]))[0]); up = y - r[1] if np.isfinite(y) else D[math.floor(x), math.floor(z)]; feet.append((x, z, up))
                    if k.startswith(("tree_", "palm_")): del r[6:]
                if abs(up) > .01: r[1] = round(r[1] + up, 2); stat[k] += 1; most = max(most, abs(up)); print(k, round(x, 1), round(z, 1), f"{up:+.2f} m")
    if json.dumps(d) != was and "--write" in sys.argv: t = f.with_suffix(".tmp"); t.write_text(json.dumps(d, separators=(",", ":"))); os.replace(t, f); n += 1
print(len(D), "cells;", dict(stat), f"by up to {most:.2f} m;", n, "tiles written")
