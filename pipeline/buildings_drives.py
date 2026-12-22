"""Garage doors with a real tree, meter, sign post, lamp, pole or hydrant in their drive: facade.ts moves them along the front to a free place, or leaves them out.

  python buildings_drives.py [--old <driveways.json> <lotline.json>]

1. `keep` in the building tiles of OUT: [x, z, r] tile-local, of the real things of the street within REACH of one of a house's street walls; r: how far from its
   middle a thing is in the way. Real are the things in OUT/props that stand where the city's or OSM's data puts one of their kind, as pipeline/feet/drives.py
   decides (940f5c7: pay stations too); signal posts don't count, they are matched loosely (20 m).
2. `shut` anew, as buildings_doors.py makes it: a garage that moved may no longer reach the street.
3. WORK/{lotline,driveways,doors}.json as buildings_doors.py writes them. Steps and the names of the shops stay as they are: nothing of that moves with a garage.
With --old: WORK/driveways_map.json, for each door of the old driveways.json its index in the new one, -1 where it went (matched by house through both lotlines),
and counts of what stayed, moved, went and came.
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
import shapely

import buildings_doors as bd
from common import OUT, TILE, WORK
from streets_base import real_poles
from streets_data import layer, osm, xz

SKIP = ("sign", "street_blade", "bus_stop_flag", "lamp_wood_arm", "parked_car")
SORT = (("tree", ("tree_", "palm_")), ("lamp", ("lamp_",)), ("pole", ("utility_pole", "muni_pole", "sign_post", "bus_stop_pole", "meter", "paystation")), ("bin", ("bin",)))
HALF = {"tree": .25, "lamp": .15, "pole": .12, "bin": .3, "other": .25}
REACH = 15.5


def sort(k):
    return next((s for s, p in SORT if k.startswith(p)), "other")


def real():
    """where a kind stands in the city's or OSM's data: {kind prefixes: ({source: points}, how far ours may lie from it)} (pipeline/feet/drives.py, without the signals)"""
    pts = lambda rows: xz([r for r in rows if r["g"] is not None and r["g"].geom_type == "Point"])  # noqa: E731
    node = lambda **kv: np.array([[n["x"], n["z"]] for n in osm()["node"] if all(n["t"].get(k) == v for k, v in kv.items())]).reshape(-1, 2)  # noqa: E731
    poles, meters = real_poles(), layer("meters")
    signs = {"sfgov street_signs": pts(layer("street_signs")), "sfgov stop_signs": pts(layer("stop_signs"))}
    return {("tree_", "palm_"): ({"sfgov trees": pts(layer("trees")), "osm natural=tree": node(natural="tree")}, 1.5), ("meter",): ({"sfgov meters": pts([r for r in meters if r["meter_type"] == "SS"])}, 1.5),
            ("paystation",): ({"sfgov meters, pay stations": pts([r for r in meters if r["meter_type"] == "MS" and r["ms_space_num"] == "0"])}, 3.0),
            ("sign_post",): (signs, 1.5), ("lamp_",): ({"osm highway=street_lamp": node(highway="street_lamp"), **{f"on a {k.lower()}": poles[k] for k in ("LIGHT POLE", "MUNI POLE", "UTILITY POLE")}}, 2.0),
            ("hydrant",): ({"osm emergency=fire_hydrant": node(emergency="fire_hydrant")}, 2.0), ("utility_pole",): ({"osm power=pole": node(power="pole"), "on a utility pole": poles["UTILITY POLE"]}, 2.0),
            ("bus_stop_pole",): ({"sfgov muni_stops": pts(layer("muni_stops"))}, 3.0)}


def things():
    """The real things of the street: [x, z, r] in world metres, and how many of each kind."""
    rows = []
    for f in sorted((OUT / "props").glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        for k, v in json.loads(f.read_text()).items():
            if k in SKIP or k.startswith("signal_"):
                continue
            rows += [(k, r[0] + i * TILE, r[2] + j * TILE) for r in v]
    P = np.array([r[1:] for r in rows]).reshape(-1, 2)
    kind = np.array([r[0] for r in rows])
    ok = np.zeros(len(P), bool)
    for pre, (qs, far) in real().items():
        m = np.zeros(len(kind), bool)
        for q in pre:
            m |= np.char.startswith(kind, q)
        idx = np.flatnonzero(m)
        Q = [q for q in qs.values() if len(q)]
        if not len(idx) or not Q:
            continue
        hit = shapely.STRtree(shapely.points(np.concatenate(Q))).query(shapely.points(P[idx]), predicate="dwithin", distance=far)[0]
        ok[idx[np.unique(hit)]] = True
    half = np.array([HALF[sort(k)] for k in kind])
    return np.column_stack([P, half])[ok], Counter(kind[ok].tolist())


def write_keep(T, tiles):
    """`keep` into every building with a street wall that has real things before or behind it within REACH (facade.ts sees which side). Returns houses, things."""
    tree, n = shapely.STRtree(shapely.points(T[:, :2])), [0, 0]
    for f in sorted(tiles.glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        d = json.loads(f.read_text())
        for b in d["buildings"]:
            b.pop("keep", None)
            strips = []
            for p in b["parts"]:
                R = np.array(p["ring"], float).reshape(-1, 2) + [i * TILE, j * TILE]
                for e, a, c in zip(p["edges"], R, np.roll(R, -1, 0)):
                    L = np.hypot(*(c - a))
                    if e.get("k") == "street" and L > 0.5:
                        t = (c - a) / L * 2     # 2 m past both ends: a drive is as wide as the door and the thing
                        strips.append(shapely.LineString([a - t, c + t]).buffer(REACH, cap_style="flat"))
            if not strips:
                continue
            got = sorted({int(k) for s in strips for k in tree.query(s, predicate="intersects")})
            if got:
                b["keep"] = [[round(float(T[k, 0] - i * TILE), 2), round(float(T[k, 1] - j * TILE), 2), float(T[k, 2])] for k in got]
                n[0] += 1
                n[1] += len(got)
        t = f.with_suffix(".json.tmp")
        t.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        t.rename(f)
    return n


def garages(lotline):
    """(house, x, z) of the garages of a lotline, in the order of driveways.json"""
    return [(q["id"], q["x"], q["z"]) for q in lotline if q["kind"] == "garage"]


def match(old, new, far=4.0):
    """for each old garage the index of the new one of the same house that lies nearest, if within `far` (a door moves along its own stretch of wall), each new one taken once; nearest pairs first"""
    by = {}
    for k, (h, x, z) in enumerate(new):
        by.setdefault(h, []).append(k)
    pairs = sorted((np.hypot(x - new[k][1], z - new[k][2]), i, k) for i, (h, x, z) in enumerate(old) for k in by.get(h, []))
    to, used = [-1] * len(old), set()
    for dist, i, k in pairs:
        if dist <= far and to[i] < 0 and k not in used:
            to[i] = k
            used.add(k)
    return to


def main(tiles=OUT / "buildings", work=WORK):
    T, kinds = things()
    print("real things of the street:", len(T), dict(kinds.most_common(12)))
    print("houses with real things before a street wall, things:", write_keep(T, tiles))
    o = bd.openings("all", tiles)
    shut = bd.out_of_reach(o)
    bd.write_shut(o, shut, tiles)
    print("garages left out, no drive could reach them:", len(shut))
    o = bd.openings("steps", tiles)
    bd.openings(None, tiles)     # doors.json as drawn, for items_place.py
    seen = ~bd.walled_in(o)
    o = {c: v[seen] for c, v in o.items()}
    out, foot = bd.level_yards(o)
    d, _ = bd.to_walk(o)
    r = lambda v, n=2: None if not np.isfinite(v) else round(float(v), n) + 0.0  # noqa: E731
    rec = [{"id": str(o["id"][k]), "kind": str(o["kind"][k]), "x": r(o["x"][k]), "z": r(o["z"][k]), "nx": r(o["nx"][k], 4), "nz": r(o["nz"][k], 4),
            "w": r(o["w"][k]), "out": r(out[k]), "y": r(o["y"][k]), "foot": r(foot[k]), "d": r(d[k])} for k in range(len(o["x"]))]
    drive = [[q["x"], q["z"], q["w"], r(np.arctan2(q["nx"], q["nz"]) % (2 * np.pi), 3)] for q in rec if q["kind"] == "garage"]
    if "--old" in sys.argv:
        a = sys.argv.index("--old")
        old_drive, old_lot = (json.loads(open(p).read()) for p in sys.argv[a + 1:a + 3])
        og = garages(old_lot)
        assert len(og) == len(old_drive), "the old lotline and driveways do not go together"
        to = match(og, garages(rec))
        # the new file in the order of the old one, those that came at the end: then the map only grows
        order = [k for k in to if k >= 0]
        taken = set(order)
        order += [k for k in range(len(drive)) if k not in taken]
        at = {k: n for n, k in enumerate(order)}
        drive = [drive[k] for k in order]
        g = [q for q in rec if q["kind"] == "garage"]
        rest = [q for q in rec if q["kind"] != "garage"]
        rec = rest + [g[k] for k in order]
        new_to = [at[k] if k >= 0 else -1 for k in to]
        moved = [i for i, k in enumerate(new_to) if k >= 0 and np.hypot(old_drive[i][0] - drive[k][0], old_drive[i][1] - drive[k][1]) > 0.05]
        c = {"doors before": len(old_drive), "after": len(drive), "same place": sum(k >= 0 for k in new_to) - len(moved), "moved": len(moved), "gone": new_to.count(-1),
             "new": len(drive) - sum(k >= 0 for k in new_to)}
        far = [np.hypot(old_drive[i][0] - drive[new_to[i]][0], old_drive[i][1] - drive[new_to[i]][1]) for i in moved]
        if far:
            c["moved by, m, percentiles 10 50 90 max"] = [round(float(v), 2) for v in np.percentile(far, [10, 50, 90, 100])]
        print(c)
        t = work / "driveways_map.json.tmp"
        t.write_text(json.dumps({"old": str(sys.argv[a + 1]), "to": new_to, "count": c}, separators=(",", ":")))
        t.rename(work / "driveways_map.json")
    for name, v in (("lotline", rec), ("driveways", drive)):
        t = work / f"{name}.json.tmp"
        t.write_text(json.dumps(v, separators=(",", ":"), allow_nan=False))
        t.rename(work / f"{name}.json")


if __name__ == "__main__":
    main()
