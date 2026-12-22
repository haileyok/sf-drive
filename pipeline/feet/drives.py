"""drives.py [list.json]: what of the street stands in a driveway, between a garage door at the street (WORK/driveways.json, one per door: x, z, width, heading out of it) and the kerb,
where the kerb is cut and the strip is paved. Counts by kind; names the worst places. (Next: move them to the nearest free spot of the planting strip, or drop them.)"""
import json, os, sys
import numpy as np, shapely
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import OUT, TILE, WORK
from streets_data import layer, masks, osm, xz
from streets_base import real_poles
SORT = (("tree", ("tree_", "palm_")), ("lamp", ("lamp_",)), ("pole", ("utility_pole", "muni_pole", "sign_post", "bus_stop_pole", "meter", "paystation", "signal_")), ("bin", ("bin",)))
HALF = {"tree": .25, "lamp": .15, "pole": .12, "bin": .3, "other": .25}       # how far from its middle a thing is in the way
sort = lambda k: next((s for s, p in SORT if k.startswith(p)), "other")


def real():
    """where a kind stands in the city's or OSM's data: {kind prefix: ({source: points}, how far ours may have been shifted off it)}; what is not here is placed by us"""
    pts = lambda rows: xz([r for r in rows if r["g"] is not None and r["g"].geom_type == "Point"])
    node = lambda **kv: np.array([[n["x"], n["z"]] for n in osm()["node"] if all(n["t"].get(k) == v for k, v in kv.items())]).reshape(-1, 2)
    signs = {"sfgov street_signs": pts(layer("street_signs")), "sfgov stop_signs": pts(layer("stop_signs"))}
    return {("tree_", "palm_"): ({"sfgov trees": pts(layer("trees")), "osm natural=tree": node(natural="tree")}, 1.5), ("meter",): ({"sfgov meters": pts([r for r in layer("meters") if r["meter_type"] == "SS"])}, 1.5),
            ("paystation",): ({"sfgov meters (pay station)": pts([r for r in layer("meters") if r["meter_type"] == "MS" and r["ms_space_num"] == "0"])}, 3.0),
            ("sign_post",): (signs, 1.5), ("lamp_",): ({"osm highway=street_lamp": node(highway="street_lamp"), **{f"sfgov street_signs on a {k.lower()}": real_poles()[k] for k in ("LIGHT POLE", "MUNI POLE", "UTILITY POLE")}}, 2.0),
            ("hydrant",): ({"osm emergency=fire_hydrant": node(emergency="fire_hydrant")}, 2.0), ("utility_pole",): ({"osm power=pole": node(power="pole"), "sfgov street_signs on a utility pole": real_poles()["UTILITY POLE"]}, 2.0),
            ("bus_stop_pole",): ({"sfgov muni_stops": pts(layer("muni_stops"))}, 3.0), ("signal_",): ({"sfgov signals": pts(layer("signals")), "sfgov street_signs on a signal pole": real_poles()["SIGNAL POLE"]}, 20.0)}
files = {f.stem: json.loads(f.read_text()) for f in sorted((OUT / "props").glob("*_*.json"))}
rows = [(k, r[0] + int(t.split("_")[0]) * TILE, r[2] + int(t.split("_")[1]) * TILE, t, n) for t, d in files.items() for k, l in d.items() if k not in ("sign", "street_blade", "bus_stop_flag", "lamp_wood_arm", "parked_car") for n, r in enumerate(l)]
P = np.array([r[1:3] for r in rows]); kind = [r[0] for r in rows]; tree = shapely.STRtree(shapely.points(P))
m = masks(); D = json.loads((WORK / "driveways.json").read_text())
C, seen, where, long_, door = Counter(), set(), Counter(), [], {}
for di, (x, z, w, h) in enumerate(D):
    d = np.array([np.sin(h), np.cos(h)]); s = np.arange(0, 15.01, .25); q = np.array([x, z]) + s[:, None] * d
    out = np.flatnonzero(np.asarray(m.curb(q[:, 0], q[:, 1])) > 0)
    if not len(out): C["drive", "no kerb within 15 m"] += 1; continue
    L = s[out[0]]; long_.append(L)
    for j in tree.query(shapely.Point(x + d[0] * L / 2, z + d[1] * L / 2), predicate="dwithin", distance=L / 2 + w / 2 + 1):
        v = P[j] - [x, z]; a, c = v @ d, abs(v @ [d[1], -d[0]]); g = sort(kind[j])
        if -.1 < a < L + .1 and c < w / 2 + HALF[g] and j not in seen:
            seen.add(j); door[j] = di; C[g] += 1; C[g, kind[j]] += 1; where[round(x, -1), round(z, -1)] += 1
REAL = real(); src, named = {}, {}
for j in seen:
    s_, n_ = "ours", None
    for pre, (qs, far) in REAL.items():
        if kind[j].startswith(pre):
            near = {n: np.hypot(*(q - P[j]).T).min() for n, q in qs.items() if len(q)}
            if near and min(near.values()) < far: s_, n_ = "data", min(near, key=near.get)
            break
    src[j], named[j] = s_, n_
by = Counter((sort(kind[j]), src[j]) for j in seen); kinds = Counter((kind[j], src[j]) for j in seen)
many = Counter()
print(len(D), "garage doors at the street; kerb", np.percentile(long_, [10, 50, 90]).round(1), "m away;", C.pop(("drive", "no kerb within 15 m"), 0), "without a kerb within 15 m")
print({g: C[g] for g in ("tree", "lamp", "pole", "bin", "other")})
print("from the city's or OSM's data / placed by us:", {g: (by[g, "data"], by[g, "ours"]) for g in ("tree", "lamp", "pole", "bin", "other")})
print(sorted(((k, kinds[k, "data"], kinds[k, "ours"]) for k in {k for k, _ in kinds}), key=lambda t: -t[1] - t[2])[:25])
if len(sys.argv) > 1:
    # per thing: door = its index in driveways.json; from = "data" (stands where the city's or OSM's data puts one) or "ours" (placed by our rules); source = which data, or null;
    # tile and row = where it is in data/props (<tile>.json, list of its kind)
    things = [{"door": door[j], "kind": kind[j], "x": round(float(P[j, 0]), 2), "z": round(float(P[j, 1]), 2), "from": src[j], "source": named[j], "tile": rows[j][3], "row": rows[j][4]} for j in sorted(seen, key=lambda j: (door[j], j))]
    json.dump({"driveways": str(WORK / "driveways.json"), "count": {g: C[g] for g in ("tree", "lamp", "pole", "bin", "other")}, "things": things}, open(sys.argv[1], "w"), indent=0)
