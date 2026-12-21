"""no_grate.py <bare_c.json> [--write]: trees on squares where roadwear.py finds no place for a grate get the game's own bed: free = 3 instead of 0"""
import json, os, sys
import numpy as np, shapely
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ground_plazas
from common import OUT, TILE
b = json.load(open(sys.argv[1])); q = shapely.points([(r[1], r[2]) for r in b]); T = shapely.STRtree([g for g, s, _ in ground_plazas.load() if s != ground_plazas.LID]); n = 0
for i in sorted(set(T.query(q, predicate="intersects")[0].tolist())):
    k, x, z = b[i][:3]; t = (int(x // TILE), int(z // TILE)); f = OUT / "props" / f"{t[0]}_{t[1]}.json"; D = json.loads(f.read_text())
    for r in D[k]:
        if np.hypot(r[0] + t[0] * TILE - x, r[2] + t[1] * TILE - z) < .03: r[6:] = [*(r[6:8] if len(r) > 7 else (0, 0)), 3.0]; n += 1; print(k, x, z, r)
    if "--write" in sys.argv: o = f.with_suffix(".tmp"); o.write_text(json.dumps(D, separators=(",", ":"))); os.replace(o, f)
print(n, "trees with the game's bed")
