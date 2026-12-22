"""soft.py <list.json> [--write]: trees on bare paving that room.py found no bed for: up to 3 m aside onto lawn, bed or soil, else they go. [(kind, x, z, ground, ...)]"""
import json, os, sys
import numpy as np, shapely
from collections import Counter
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import items_ground, ground_plazas
from common import OUT, TILE
from streets_walls import surface
SOFT = [items_ground.NAMES.index(n) for n in ("park", "soil", "lawn", "bed", "median")]
S = shapely.STRtree([g for g, s, _ in ground_plazas.load() if s != ground_plazas.LID]); A = []
for f in sorted((OUT / "props").glob("*.json")):
    i, j = map(int, f.stem.split("_"))
    A += [(f, k, n, q, q[0] + i * TILE, q[2] + j * TILE) for k, rows in json.loads(f.read_text()).items() if k.startswith(("tree_", "palm_")) for n, q in enumerate(rows)]
C = np.array([a[4:] for a in A]); near = cKDTree(C); L = json.load(open(sys.argv[1]))
P = np.array([q[1:3] for q in L]); d, me = near.query(P); hard = np.array([q[3] in ("path", "sidewalk", "paved", "asphalt") for q in L])
me = me[hard & (d < .06) & ~np.isin(np.arange(len(P)), S.query(shapely.points(P), predicate="intersects")[0])]
STEPS = np.array([(r * np.cos(e), r * np.sin(e)) for r in np.arange(.2, 3.01, .2) for e in np.arange(16) * np.pi / 8]); RING = np.array([(0, 0), (.3, 0), (-.3, 0), (0, .3), (0, -.3)])
pt = C[me][:, None, None] + STEPS[None, :, None] + RING; ok = np.isin(items_ground.code(pt.reshape(-1, 2)), SOFT).reshape(len(me), len(STEPS), 5).all(2)
move, go = {}, []
for a, n in enumerate(me):
    c = C[n] + STEPS[ok[a]]
    if len(c):
        y = surface(OUT, c); old = surface(OUT, C[n][None])[0]
        for k in np.flatnonzero(np.abs(y - old) < .6):
            dd, o = near.query(c[k], 3)
            if all(e >= 1.2 for e, b in zip(dd, o) if b != n): move[n] = (*c[k], float(y[k])); C[n] = c[k]; break
    if n not in move: go.append(n)
print(len(me), "on bare paving:", len(move), "step onto soil", np.round(np.percentile([np.hypot(*(np.array(m[:2]) - [A[n][4], A[n][5]])) for n, m in move.items()], [5, 50, 95]), 1).tolist(), "m;", len(go), "go", Counter(A[n][1] for n in go).most_common(6))
if "--write" in sys.argv:
    assert not (OUT / "props").is_symlink(); by = {}
    for n in [*move, *go]: by.setdefault(A[n][0], []).append(n)
    for f, v in by.items():
        i, j = map(int, f.stem.split("_")); T = json.loads(f.read_text())
        for n in v:
            if n in move: x, z, y = move[n]; r = T[A[n][1]][A[n][2]]; r[:3] = [round(x - i * TILE, 2), round(y, 2), round(z - j * TILE, 2)]; del r[6:]
        out = {(A[n][1], A[n][2]) for n in v if n not in move}
        for k in {k for k, _ in out}: T[k] = [q for m, q in enumerate(T[k]) if (k, m) not in out]
        t = f.with_suffix(".tmp"); t.write_text(json.dumps(T, separators=(",", ":"))); os.replace(t, f)
