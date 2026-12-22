"""houses.py [--write]: nothing of the street stands in a house. Houses move and new ones come after streets.py has placed trees, lamps and signs beside the old outlines. Here everything is
held against the houses as they are drawn (data/buildings: the walls between knee and head; bays and storeys above don't count). What stands in a wall steps to the nearest free place, up to 3 m away
(lamps 10, along their street), with all that hangs on it: posts and tubs on the pavement, a tree also in the same garden or park. Where there is none, it goes, and a lamp that would leave more than 45 m dark is named. Where the house itself stands on the kerb (less than 1.3 m of pavement), the house is wrong: it is named (houses_out.json) and nothing before it moves. Traffic lights, subway entrances and flagpoles are only named. Needs SF_RAW, SF_WORK, SF_OUT, ITEMS_OUT or the items beside the data.
Afterwards lay.py, wires.py (its lamps and poles), woods.mjs, nightlight.py if a lamp moved."""
import json, os, sys
import numpy as np, shapely
from collections import Counter, defaultdict
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CORE, OUT, TILE
from streets_data import masks
from streets_walls import surface
Image.MAX_IMAGE_PIXELS = None
TREE, POST = lambda k: k.startswith(("tree_", "palm_")), ("sign_post", "lamp_", "utility_pole", "muni_pole", "bus_stop_pole")
TRUNK = .12                                                              # a tree moves only when its trunk is in a wall or its bark touches one: one that stands free in a garden stays
HANGS = ("sign", "street_blade", "bus_stop_flag", "lamp_wood_arm")      # rows of their own at the pole that carries them (the wooden arm on its utility pole)
NAMED = ("signal_", "subway_", "flagpole", "street_toilet", "stadium_")
files = {f.stem: json.loads(f.read_text()) for f in sorted((OUT / "props").glob("*_*.json"))}
R = [(t, k, n) for t, d in files.items() for k, l in d.items() for n in range(len(l))]
at = lambda t: np.array([int(q) * TILE for q in t.split("_")])
row = lambda i: files[R[i][0]][R[i][1]][R[i][2]]
P = np.array([[row(i)[0] + at(R[i][0])[0], row(i)[2] + at(R[i][0])[1], row(i)[1]] for i in range(len(R))])
kind = np.array([k for _, k, _ in R])
W, lo, hi, whose = [], [], [], []
for f in sorted((OUT / "buildings").glob("*_*.json")):
    if f.stem.count("_") != 1 or not f.stem.replace("_", "").replace("-", "").isdigit(): continue
    for b in json.loads(f.read_text())["buildings"]:
        for p in b["parts"]:
            q = [np.array(q, float).reshape(-1, 2) + at(f.stem) for q in [p["ring"], *p.get("holes", [])]]
            W.append(shapely.make_valid(shapely.Polygon(q[0], [x for x in q[1:] if len(x) > 2]))); lo.append(p["y0"]); hi.append(p["y1"]); whose.append((b["id"], b.get("name"), f.stem))
W, lo, hi = np.array(W), np.array(lo), np.array(hi)
walls, things = shapely.STRtree(W), shapely.STRtree(shapely.points(P[:, :2]))
I = []
for f in (OUT / "items").glob("*_*.json"):
    if f.stem in files: I += [(r[2] + at(f.stem)[0], r[4] + at(f.stem)[1]) for r in json.loads(f.read_text()).get("rows", [])]
items = shapely.STRtree(shapely.points(np.array(I)))
m, plan = masks(), np.asarray(Image.open(OUT / "surface.png"))
paved = lambda q: plan[np.clip((CORE[3] - q[:, 1]).astype(int), 0, plan.shape[0] - 1), np.clip((q[:, 0] - CORE[0]).astype(int), 0, plan.shape[1] - 1)]


def room(q, y, far):
    """metres to the nearest house that stands there between knee and head, at most `far`; 0 inside"""
    d = np.full(len(q), far); a, b = walls.query(shapely.points(q), predicate="dwithin", distance=far)
    k = (lo[b] < y + 1.6) & (hi[b] > y + .6); a, b = a[k], b[k]
    np.minimum.at(d, a, shapely.distance(shapely.points(q[a]), W[b])); return d


ring = np.concatenate([[(r * np.sin(a), r * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 32, endpoint=False)] for r in np.arange(.1, 10.01, .1)]); reach = np.hypot(*ring.T)
near = np.unique(walls.query(shapely.points(P[:, :2]), predicate="dwithin", distance=.45)[0]); near = near[[room(P[i:i + 1, :2], P[i, 2], .45)[0] < (TRUNK if TREE(kind[i]) else .02) for i in near]]
out = np.array([(a, b) for a in np.arange(-4, 4.01, .25) for b in np.arange(-4, 4.01, .25)]); out = out[np.hypot(*out.T) < 4]


def on_kerb(p, y):
    """the house at this place if it leaves less than 1.3 m of pavement: (its number in W, how far its wall is over the kerb line)"""
    q = p + out; c = m.curb(q[:, 0], q[:, 1]); q, c = q[c > -1.3], c[c > -1.3]
    a, b = walls.query(shapely.points(q), predicate="within"); k = (lo[b] < y + 1.6) & (hi[b] > y + .6) & (shapely.distance(W[b], shapely.Point(p)) < .5)
    return (int(b[k][np.argmax(c[a[k]])]), float(c[a[k]].max())) if k.any() else None


stat, named, gone, moved, wrong = Counter(), [], set(), {}, defaultdict(list)
for i in near:
    k = kind[i]; b = on_kerb(P[i, :2], P[i, 2])
    if b: wrong[whose[b[0]]].append((k, *P[i, :2].round(1).tolist(), round(b[1], 2))); stat[k, "before a house on the kerb"] += 1; continue
    if k.startswith(NAMED): named.append((k, *P[i, :2].round(1).tolist())); continue
    if k in HANGS and any(j != i and kind[j].startswith((*POST, "signal_")) for j in things.query(shapely.Point(P[i, :2]), predicate="dwithin", distance=.45)): continue       # goes with its pole
    with_ = [j for j in things.query(shapely.Point(P[i, :2]), predicate="dwithin", distance=.45) if j != i and kind[j] in HANGS] if k.startswith(POST) else []
    away, kerb = (.62, .55) if TREE(k) else (.12, .3) if k.startswith(POST) or k in HANGS else (.3, .35)
    if k == "parked_car": gone.add(i); stat[k, "gone"] += 1; continue
    own = int(paved(P[i:i + 1, :2])[0]); on = {2, 0, 4, 5, own} if TREE(k) else {2, 0, 7, own} if k.startswith(POST) else {2, own}                      # 0 a lot, 2 sidewalk, 4 grass, 5 soil; never 1 road, 6 water, 8 house, 9 asphalt
    q = P[i, :2] + ring[reach < (10.05 if k.startswith("lamp_") else 3.05)]; q = q[(m.curb(q[:, 0], q[:, 1]) < -kerb) & np.isin(paved(q), list(on - {1, 6, 8, 9}))]
    if len(q): q = q[room(q, P[i, 2], away + .3) > away]
    if len(q):
        mine = {i, *with_}; o = [j for j in things.query(shapely.Point(P[i, :2]), predicate="dwithin", distance=6) if j not in mine and j not in gone and kind[j] not in HANGS]
        D = np.hypot(*(q[:, None] - np.array([moved.get(j, P[j, :2]) for j in o]).reshape(-1, 2)[None]).transpose(2, 0, 1)); need = np.array([3 if TREE(k) and TREE(kind[j]) else 2.2 if "car" in kind[j] else .9 for j in o])
        q = q[(D > need[None]).all(1)] if len(o) else q
    if len(q):
        c = np.bincount(items.query(shapely.points(q), predicate="dwithin", distance=.55)[0], minlength=len(q)); q = q[c == 0]
    if len(q):
        y = surface(OUT, q[:1]); q = q if np.isfinite(y[0]) and abs(y[0] - P[i, 2]) < .8 else q[:0]
    if not len(q):
        gone |= {i, *with_}; stat[k, "gone"] += 1; stat["sign", "gone with it"] += len(with_); continue
    for j in (i, *with_): moved[j] = P[j, :2] + q[0] - P[i, :2]
    r = row(i); d = float(y[0]) - r[1]
    for j in (i, *with_):
        r, o = row(j), at(R[j][0]); r[0], r[1], r[2] = round(float(moved[j][0] - o[0]), 2), round(r[1] + d, 2), round(float(moved[j][1] - o[1]), 2)
        if TREE(k): del r[6:]
    stat[k, "moved"] += 1; stat["metres"] = max(stat["metres"], round(float(np.hypot(*(q[0] - P[i, :2]))), 1))
for t, k in {R[i][:2] for i in gone}: files[t][k] = [r for n, r in enumerate(files[t][k]) if (t, k, n) not in {R[i] for i in gone if R[i][:2] == (t, k)}]
print(len(R), "things,", len(near), "in a wall or at it;", {" ".join(k) if isinstance(k, tuple) else k: v for k, v in sorted(stat.items(), key=str)})
print("left where they are:", named)
print(len(wrong), "houses stand on the kerb, with", sum(map(len, wrong.values())), "things in or at their walls"); json.dump([dict(id=k[0], name=k[1], tile=k[2], over=max(q[3] for q in v), things=v) for k, v in wrong.items()], open("houses_out.json", "w"))
lamp = np.flatnonzero(np.char.startswith(kind, "lamp_")); L = np.array([moved.get(i, P[i, :2]) for i in lamp]); lit = np.array([i not in gone for i in lamp])
for i in [i for i in lamp if i in gone]:                             # along the street: the nearest lamp to either side, whichever kerb it stands on
    d = L[lit] - P[i, :2]; g = np.array(m.grad(*P[i, :2])).ravel(); along, across = d @ [g[1], -g[0]], np.abs(d @ g); k = (across < 32) & (np.abs(along) < 90)
    a, b = along[k & (along > 0)], -along[k & (along <= 0)]; dark = (a.min() if len(a) else 99) + (b.min() if len(b) else 99)
    print(f"lamp gone at {P[i, :2].round(1).tolist()}: {dark:.0f} m from lamp to lamp there now{'  <-- DARK' if dark > 45 else ''}")
bare = P[[i for i in gone if TREE(kind[i])], :2]; near_ = shapely.STRtree(shapely.points(bare)).query(shapely.points(bare), predicate="dwithin", distance=14)
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
c = connected_components(coo_matrix((np.ones(len(near_[0])), near_), (len(bare),) * 2))[1]
for j in np.flatnonzero(np.bincount(c) > 3): print("trees gone in a row:", int((c == j).sum()), "around", bare[c == j].mean(0).round().tolist())
json.dump({"named": [(str(k), x, z) for k, x, z in named], "moved": [(kind[j], *P[j, :2].round(2).tolist(), *np.round(q, 2).tolist()) for j, q in moved.items()], "gone": [(kind[j], *P[j, :2].round(2).tolist()) for j in gone]}, open("houses.json", "w"))
if "--write" in sys.argv:
    assert not (OUT / "props").is_symlink(); n = 0
    for t in {R[i][0] for i in (*moved, *gone)}:
        f = OUT / "props" / f"{t}.json"; o = f.with_suffix(".tmp"); o.write_text(json.dumps(files[t], separators=(",", ":"))); os.replace(o, f); n += 1
    print(n, "tiles written")
