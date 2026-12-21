"""no_grate.py [--write]: trees on squares have a grate from roadwear.py (free = 0) only where beds.npy (beds.py) knows one; the others, on uneven ground, a sunken floor or a lawn, get the game's own
bed or ring of bark: free = 3"""
import json, os, sys
import numpy as np, shapely
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.spatial import cKDTree
import ground_plazas
from common import OUT, TILE
beds, squares, n = cKDTree(np.load("beds.npy")), shapely.STRtree([g for g, s, _ in ground_plazas.load() if s != ground_plazas.LID]), [0, 0]
for f in sorted((OUT / "props").glob("*.json")):
    i, j = map(int, f.stem.split("_")); D = json.loads(f.read_text()); rows = [r for k, q in D.items() if k.startswith(("tree_", "palm_")) for r in q if len(r) > 8]
    if not rows: continue
    p = np.array([(r[0] + i * TILE, r[2] + j * TILE) for r in rows]); on = np.unique(squares.query(shapely.points(p), predicate="intersects")[0])
    if not len(on): continue
    for a, has in zip(on, beds.query(p[on])[0] < .3): rows[a][8] = 0 if has else 3.0; n[int(has)] += 1
    if "--write" in sys.argv: o = f.with_suffix(".tmp"); o.write_text(json.dumps(D, separators=(",", ":"))); os.replace(o, f)
print("trees on squares:", n[1], "with a grate,", n[0], "with the game's bed")
