"""room.py <bare.json> [--write]: trees on sidewalks round which roadwear.py finds no room for a bed step aside, up to 1.2 m, to where it does (roadwear.beds()):
half a metre from the kerb line and an even square of 0.7 m. bare.json: [(kind, x, z, ...)] of the trees without one."""
import json, os, sys
import numpy as np
from collections import Counter
from scipy.spatial import cKDTree
import shapely
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roadwear
from common import OUT, TILE
from streets_data import masks
from walks import heights, things
m = masks(); A = []
for f in sorted((OUT / "props").glob("*.json")):
    i, j = map(int, f.stem.split("_"))
    A += [(f, k, n, q, q[0] + i * TILE, q[2] + j * TILE) for k, rows in json.loads(f.read_text()).items() if k not in ("sign", "street_blade", "parked_car", "cable_car") for n, q in enumerate(rows)]
C = np.array([a[4:] for a in A]); near = cKDTree(C)
B = np.array([(b[1], b[2]) for b in json.load(open(sys.argv[1]))]); d, me = near.query(B); me = me[d < .05]
G = [b for _, g in things(heights(), 0.) for b in g]; tG = shapely.STRtree(G)
ring = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]) * float(os.environ.get('HALF', .37))
left, got = np.array(me), {}


def fits(c):
    room = -m.curb(c[:, 0], c[:, 1]); ok = room > float(os.environ.get('ROOM', .56)); y0 = np.full(len(c), np.nan)
    if ok.any():
        g = np.c_[m.grad(c[ok, 0], c[ok, 1], 1.0)]; t = np.c_[g[:, 1], -g[:, 0]]
        y = roadwear.surface((c[ok, None] + g[:, None] * ring[None, :, :1] + t[:, None] * ring[None, :, 1:]).reshape(-1, 2), True)[0].reshape(-1, 9)
        good = ~np.isnan(y).any(1); good[good] = np.ptp(y[good], axis=1) < .16; y0[np.flatnonzero(ok)] = y[:, 4]; ok[np.flatnonzero(ok)] = good
    return ok, y0


STEPS = np.array([(0, 0)] + [(r * np.cos(e), r * np.sin(e)) for r in np.arange(.1, 1.21, .1) for e in np.arange(16) * np.pi / 8])
T = np.floor(C[left] / TILE).astype(int); stay, have = [], 0
for t_ in np.unique(T, axis=0):
    own = left[(T == t_).all(1)]
    ok, y = fits((C[own][:, None] + STEPS).reshape(-1, 2)); ok, y = ok.reshape(len(own), -1), y.reshape(len(own), -1)
    for a, n in enumerate(own):
        if ok[a, 0]: have += 1; continue
        for k in np.flatnonzero(ok[a]):
            c = C[n] + STEPS[k]; dd, o = near.query(c, 4)
            if any(d_ < (1.6 if A[b][1].startswith(("tree", "palm")) else .55) for d_, b in zip(dd, o) if b != n) or abs(y[a, k] - A[n][3][1]) > .5 or len(tG.query(shapely.Point(c), predicate="dwithin", distance=.35)): continue
            got[n] = (*c, float(y[a, k]), float(np.hypot(*STEPS[k]))); break
        else: stay.append(n)
for n, g in got.items(): C[n] = g[:2]
left = np.array(stay, int); print(len(me), "trees,", have, "have room as they stand")
print(len(got), "step aside by", np.round(np.percentile([g[3] for g in got.values()], [5, 50, 95]), 2).tolist(), "m;", len(left), "find no room:", Counter(A[n][1] for n in left).most_common(8))
json.dump([(A[n][1], *C[n].tolist()) for n in left.tolist()], open(sys.argv[1].replace(".json", "_left.json"), "w"))
if "--write" in sys.argv:
    assert not (OUT / "props").is_symlink(); by = {}
    for n, g in got.items(): by.setdefault(A[n][0], []).append((A[n][1], A[n][2], g))
    for f, v in by.items():
        i, j = map(int, f.stem.split("_")); T = json.loads(f.read_text())
        for a, n, g in v: T[a][n][:3] = [round(g[0] - i * TILE, 2), round(g[2], 2), round(g[1] - j * TILE, 2)]
        t = f.with_suffix(".tmp"); t.write_text(json.dumps(T, separators=(",", ":"))); os.replace(t, f)
