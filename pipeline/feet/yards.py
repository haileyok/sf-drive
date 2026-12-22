"""yards.py [--write]: parked cars that stand on beds and paths of front yards or on planted banks leave the finished tiles (SF_OUT/props);
trees in a playground, or on a square in or beside a tub, a bench or the pagoda, step aside or go;
trees on paved squares say that nothing fits at their foot (row[8] = 0), for a steel grate lies there (roadwear.py --beds, to be run after this). Give the trees' tiles to woods.mjs afterwards."""
import json, os, re, sys
import numpy as np, shapely
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import OUT, TILE
from streets_cars import ground, on_beds, outline
from walks import heights, play, things
from scipy.spatial import cKDTree
from streets_data import masks
from streets_walls import surface
import ground_plazas
R, B = [], []
for f in sorted((OUT / "props").glob("*.json")):
    i, j = map(int, f.stem.split("_")); T = json.loads(f.read_text())
    for n, q in enumerate(T.get("parked_car", [])):
        R.append((f, n)); B.append(outline(q[0] + i * TILE, q[2] + j * TILE, q[3], q[5]))
bad = {}
for (f, n), b, g in zip(R, on_beds(B), B):
    if b: bad.setdefault(f, set()).add(n); print("away", f.stem, round(g.centroid.x, 1), round(g.centroid.y, 1))
print(len(R), "cars,", sum(map(len, bad.values())), "of them on beds, in", len(bad), "tiles")
# ---- trees: none on rubber, sand or chips, on squares none in or beside a tub, a bench or the pagoda: they step aside, or go where there is no room
LAND = heights(); P, S = play(), [g for g, sign, _ in ground_plazas.load() if sign != ground_plazas.LID]
t, tS, moved, away = shapely.STRtree(P), shapely.STRtree(S), {}, {}
THING = re.compile(r"_pot$|planter|(^|_)tub(s|_|$)|bench|sculpture|fence|library|table|chair|seat|kiosk|cart|rack|stall|fountain|wall|bollard|box|bin$|counter|shelf|statue|bed$|set$|barrier")
kinds, G = [], []
for name, b in things(LAND, 0.):
    if THING.search(name): kinds += [name] * len(b); G += list(b)
tG = shapely.STRtree(G); T_ = []
for f in sorted((OUT / "props").glob("*.json")):
    i, j = map(int, f.stem.split("_"))
    T_ += [(f, k, n, q, q[0] + i * TILE, q[2] + j * TILE) for k, rows in json.loads(f.read_text()).items() if k.startswith(("tree_", "palm_")) for n, q in enumerate(rows)]
C = np.array([v[4:] for v in T_]); near_ = cKDTree(C)
masks_ok = lambda a, b: masks().curb(np.array([a]), np.array([b]))[0] < -.6       # not in the street


def pagoda(x, z):                                                        # blender/landmarks/peace_pagoda.py: platform with steps, fluted wall, bed
    dx, dz = x + 1220.563, z - 745.65; r = np.hypot(dx, dz); a = (80.5 - np.degrees(np.arctan2(dx, dz))) % 360
    return (r < 11.8) & ((a > 246) | (a < 98)) | (r > 12.3) & (r < 14) & (a > 226) & (a < 288) | (r < 8.4)


def why(x, z, me, air=.8):
    p = shapely.Point(x, z)
    if len(t.query(p, predicate="dwithin", distance=.5)): return "playground"
    if pagoda(x, z): return "pagoda"
    if len(tS.query(p, predicate="intersects")):
        h = tG.query(p, predicate="dwithin", distance=air)
        if len(h): return kinds[h[0]]
    return ""


for m, (f, k, n, q, x, z) in enumerate(T_):
    w = why(x, z, m)
    if not w: continue
    best = None; here = len(tS.query(shapely.Point(x, z), predicate="intersects")) > 0
    for r in np.arange(.25, 6.01, .25):
        for e in np.arange(24) * np.pi / 12:
            a, b = x + r * np.cos(e), z + r * np.sin(e); d = [d for d, o in zip(*near_.query([a, b], 6)) if o != m]
            if why(a, b, m) or min(d) < min(2.2, near_.query([x, z], 2)[0][1] + .01) or len(tG.query(shapely.Point(a, b), predicate="dwithin", distance=.5)): continue
            if (len(tS.query(shapely.Point(a, b), predicate="intersects")) > 0) != here: continue
            y = surface(OUT, np.array([[a, b], [x, z], [a + .6, b], [a - .6, b], [a, b + .6], [a, b - .6]]))
            if not np.isfinite(y).all() or np.ptp(y[[0, 2, 3, 4, 5]]) > .35 or abs(y[0] - y[1]) > 1.2 or not here and not masks_ok(a, b): continue
            best = a, b, float(y[0] - y[1]); break
        if best: break
    i, j = map(int, f.stem.split("_"))
    if best:
        moved.setdefault(f, []).append((k, n, round(best[0] - i * TILE, 2), round(q[1] + best[2], 2), round(best[1] - j * TILE, 2))); C[m] = best[:2]
        print(f"{k:18s} {x:8.1f} {z:8.1f} {w:16s} steps {np.hypot(best[0] - x, best[1] - z):.2f} m aside")
    else: away.setdefault(f, []).append((k, n)); print(f"{k:18s} {x:8.1f} {z:8.1f} {w:16s} GOES")
print(sum(map(len, moved.values())), "trees step aside,", sum(map(len, away.values())), "go")
t2, grates, at = tS, {}, []
for f in sorted((OUT / "props").glob("*.json")):
    i, j = map(int, f.stem.split("_")); T = json.loads(f.read_text())
    for a, n, x, y, z in moved.get(f, ()): T[a][n][:3] = [x, y, z]
    at += [(f, k, n, q, q[0] + i * TILE, q[2] + j * TILE) for k, rows in T.items() if k.startswith(("tree_", "palm_")) for n, q in enumerate(rows) if (k, n) not in away.get(f, ())]
a, _ = t2.query(shapely.points(np.array([v[4:] for v in at])), predicate="intersects"); at = [at[k] for k in sorted(set(a))]
c = np.array([v[4:] for v in at]); ring = np.array([(0, 0), *((np.cos(w) * .9, np.sin(w) * .9) for w in np.arange(8) * np.pi / 4)])
y = surface(OUT, (c[:, None] + ring).reshape(-1, 2)).reshape(-1, 9); off, had = [], 0
for v, ys in zip(at, y):
    f, k, n, q = v[:4]; ok = np.isfinite(ys); had += len(q) > 8
    if not ok[0]: print("no ground found for", k, np.round(v[4:], 1), "off", round(float(ys[0] - q[1]), 2)); g, h = (0., 0.), q[1]
    else: g = np.linalg.lstsq(np.c_[ring[ok], np.ones(ok.sum())], ys[ok], rcond=None)[0][:2] if ok.sum() > 5 else (0., 0.); h = float(ys[0]); off.append(h - q[1])
    if np.hypot(*g) > .3: g = (0., 0.)
    grates.setdefault(f, []).append((k, n, round(h, 2), [round(float(g[0]), 2), round(float(g[1]), 2), 0]))
print(len(at), "trees on squares,", had, "of them had three numbers; the ground there is higher than their row by", np.round(np.percentile(off, [0, 5, 50, 95, 100]), 2).tolist())
if "--write" in sys.argv:
    assert not (OUT / "props").is_symlink()
    for f in {*bad, *moved, *grates, *away}:
        k = bad.get(f, ())
        assert not f.is_symlink(); T = json.loads(f.read_text()); T["parked_car"] = [q for n, q in enumerate(T["parked_car"]) if n not in k] if "parked_car" in T else []
        if not T["parked_car"]: del T["parked_car"]
        for a, n, x, y, z in moved.get(f, ()): T[a][n][:3] = [x, y, z]
        for a, n, h, e in grates.get(f, ()): T[a][n][1] = h; T[a][n][6:] = e
        for a in {a for a, _ in away.get(f, ())}: T[a] = [q for n, q in enumerate(T[a]) if (a, n) not in away[f]]
        t = f.with_suffix(".tmp"); t.write_text(json.dumps(T, separators=(",", ":"))); os.replace(t, f)
