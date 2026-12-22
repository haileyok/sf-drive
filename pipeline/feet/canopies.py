"""canopies.py <trees.<hash>.json> [--write]: no crown grows through the marquee, the awning or the cornice of a landmark (landmark_mask.over). Which look a tree has and how large it is comes from
woods.bin (tools/woods.mjs, made from these same tiles). A tree whose crown is hit steps up to 6 m along the sidewalk to where the sky over it is open and a bed fits, or goes.
Moved trees may get another look: run tools/woods.mjs and this again until it finds none."""
import json, os, sys
import numpy as np, shapely
from collections import defaultdict
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import landmark_mask, roadwear
from common import CORE, OUT, TILE
from streets_data import masks
from walks import heights, things

SHARE = .02                     # of the crown's area from above: less is the tip of a twig on a cornice
kinds = json.load(open(sys.argv[1])); kinds = kinds.get("kinds", kinds)
b = (OUT / "woods.bin").read_bytes(); h = int(np.frombuffer(b, "<u4", 1)[0]); head = json.loads(b[4:4 + h])
W = np.frombuffer(b, np.dtype([("x", "<u2"), ("z", "<u2"), ("y", "<u2"), ("s", "u1"), ("h", "u1"), ("look", "u1"), ("_", "u1", 3)]), head["n"], 4 + h)
trees = np.c_[W["x"] / 8 + CORE[0], W["z"] / 8 + CORE[1]], W["y"] / 100 - 10, W["s"] / 100
crown = np.array([kinds[k]["far"][5:10] for k in head["looks"]])[W["look"]] * trees[2][:, None]      # x, y, z, half axes across and up
boxes = [(m[1], m[2], m[1] + m[4].shape[1] * .25, m[2] + m[4].shape[0] * .25) for m in landmark_mask._load()]
near = np.flatnonzero(np.any([(trees[0][:, 0] > a - 6) & (trees[0][:, 0] < c + 6) & (trees[0][:, 1] > e - 6) & (trees[0][:, 1] < d + 6) for a, e, c, d in boxes], 0))


def hit(x, z, y, c):
    """share of the crown over which something of a landmark hangs in it"""
    n = t = 0
    for a in np.arange(-c[3], c[3] + .01, .4):
        for d in np.arange(-c[3], c[3] + .01, .4):
            q = (a * a + d * d) / c[3] ** 2
            if q <= 1:
                t += 1; o = landmark_mask.over(x + a, z + d)
                n += o is not None and abs(o - y - c[1]) < c[4] * np.sqrt(1 - q) + .15
    return n / max(t, 1)


bad = [(k, q) for k in near for q in [hit(*trees[0][k], trees[1][k], crown[k])] if q > SHARE]
print(len(near), "trees near landmarks,", len(bad), "crowns with a canopy in them")
m, A = masks(), []
for t in sorted({tuple(np.floor(trees[0][k] / TILE).astype(int) + d) for k, _ in bad for d in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0))}):
    f = OUT / "props" / f"{t[0]}_{t[1]}.json"
    if f.exists(): A += [(f, k, n, q, q[0] + t[0] * TILE, q[2] + t[1] * TILE) for k, rows in json.loads(f.read_text()).items() if k not in ("sign", "street_blade", "parked_car", "cable_car") for n, q in enumerate(rows)]
if bad:
    C = np.array([a[4:] for a in A]); T = cKDTree(C); wood = np.array([a[1].startswith(("tree_", "palm_")) for a in A]); G = shapely.STRtree([g for _, l in things(heights(), 0.) for g in l])
ring = np.array([(a, d) for a in (-1, 0, 1) for d in (-1, 0, 1)]) * .52
do = defaultdict(list)
for k, q in bad:
    p, best = trees[0][k], None; me = min(np.flatnonzero(wood), key=lambda n: np.hypot(*(C[n] - p)))
    assert np.hypot(*(C[me] - p)) < .3, "woods.bin is older than the tiles"
    for r in np.arange(.5, 6.01, .5):
        for e in np.arange(24) * np.pi / 12:
            c = C[me] + r * np.array([np.cos(e), np.sin(e)]); room = -m.curb(c[:1], c[1:])[0]
            if room < .75 or room > 4 and room > -m.curb(C[me][:1], C[me][1:])[0] + .5: continue
            g = np.array(m.grad(c[:1], c[1:], 1.0)).ravel(); y = roadwear.surface(c + g * ring[:, :1] + np.array([g[1], -g[0]]) * ring[:, 1:], True)[0]
            if np.isnan(y).any() or np.ptp(y) > .16 or landmark_mask.inside(*c, 2.5): continue
            d, o = T.query(c, 5)
            if any(v < (3.5 if wood[n] else .8) for v, n in zip(d, o) if n != me) or len(G.query(shapely.Point(c), predicate="dwithin", distance=.35)) or hit(*c, y[4], crown[k] * [1, 1, 1, 1.15, 1.1]) > 0: continue
            best = (*c, float(y[4])); break
        if best: break
    print(f"{A[me][1]:18s} {C[me][0]:8.1f} {C[me][1]:8.1f} {q:4.0%} of the crown,", f"steps {np.hypot(best[0] - C[me][0], best[1] - C[me][1]):.1f} m to {best[0]:.1f} {best[1]:.1f}" if best else "GOES")
    do[A[me][0]].append((A[me][1], A[me][2], best))
    if best: C[me] = best[:2]
if "--write" in sys.argv:
    for f, l in do.items():
        i, j = map(int, f.stem.split("_")); D = json.loads(f.read_text())
        for a, n, g in l:
            if g: D[a][n][:3] = [round(g[0] - i * TILE, 2), round(g[2], 2), round(g[1] - j * TILE, 2)]
        for a in {a for a, _, g in l if not g}: D[a] = [q for n, q in enumerate(D[a]) if (a, n, None) not in l]
        t = f.with_suffix(".tmp"); t.write_text(json.dumps(D, separators=(",", ":"))); os.replace(t, f)
