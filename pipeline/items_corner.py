"""Where the things of blender/items/recipes_corner.py stand: bags of water and guards round young trees, birthdays and games on the lawns, chairs that keep a parking space, open manholes,
platforms on ropes before tall houses, tyres and engines before garages, coyotes on the hills.

items_sites.py calls `run` when the kinds are in the catalogue. The wreaths hang on doors: src/buildings/dev/fixtures.ts."""
import json
import pickle

import numpy as np
import shapely

import buildings_data
import items_ground
import landmark_mask
from common import OUT, WORK
from items_rnd import rnd
from streets_base import masks

WILD = {"Twin Peaks", "Bernal Heights Park", "Corona Heights Park", "Glen Canyon Park", "Mount Davidson Park", "Golden Gate Park", "Buena Vista Park", "Mount Sutro Open Space Reserve", "John McLaren Park"}


def trees(P, inside):
    """Every eighth young tree on a sidewalk has a bag of water at its foot, every seventh something round it; the same thing along a street."""
    n, m = 0, masks()
    for f in sorted((OUT / "props").glob("*.json")):
        i, j = map(int, f.stem.split("_"))
        for r in json.loads(f.read_text()).get("tree_young", ()):
            p = np.array([r[0] + i * 256, r[2] + j * 256])
            q = rnd("yt", round(p[0], 1), round(p[1], 1))
            if q > .27 or not inside(p) or P.bed(p) or m.curb(*p) > -.3 or items_ground.name(p) in ("lawn", "park", "house"):
                continue
            what = "tree_bag" if q < .125 else "tree_guard"
            street = rnd("ys", int(p[0] // 90), int(p[1] // 90))                       # one gardener per block
            look = street if rnd("yo", round(p[0], 1)) < .7 else rnd("yl", round(p[1], 1))
            n += P.put(what, p, r[1], np.pi / 2 * round(r[3] / (np.pi / 2)) if len(r) > 3 else 0, ("young", round(p[0], 1), round(p[1], 1)), "tree_bed", look)
    return n


def lawns(P, inside, Scene, on):
    """A lawn on a fine afternoon: somebody has a birthday, somebody plays, somebody stretches, one kite lies in the grass."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    for g, t in areas:
        if t.get("leisure") != "park" or g.area < 2500 or t.get("name") in ("Twin Peaks",) or t.get("access") == "private":
            continue
        shapely.prepare(g)
        x0, z0, x1, z1 = g.bounds
        for what, per, most in (("park_party", 16000, 6), ("lawn_game", 9000, 10), ("yoga_mats", 11000, 8), ("kite", 30000, 4)):
            many = g.area / per
            for i in range(min(most, int(many) + (rnd("pm", what, t["osm"]) < many % 1))):
                key = ("lawn", what, t["osm"], i)
                for q in range(14):
                    p = np.array([x0 + (x1 - x0) * rnd("x", *key, q), z0 + (z1 - z0) * rnd("z", *key, q)])
                    if not shapely.contains_xy(g, *p) or not inside(p) or not all(on("grass", p + 1.8 * np.array(d)) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                        continue
                    h = 6.28 * rnd("h", *key)
                    S = Scene(P, p, (np.sin(h), np.cos(h)), key, "park")
                    if S.put(what, 0, 0):
                        n += 1
                        if what == "park_party":
                            S.put("balloon_bunch", 2.3, .2, look=(int(6 * rnd("bl", *key)) + .5) / 6)
                            S.put("picnic_blanket", -.6, 3.4, .3)
                        break
    return n


def kerb(P, runs, Scene, right_of):
    """Chairs that keep a space free, and holes in the road with men below: both only where the parking lane is free anyway."""
    n, best = 0, {}
    for r in runs:
        best.setdefault((int(r["c"][0] // 210), int(r["c"][1] // 210)), []).append(r)
    for cell, l in sorted(best.items()):
        r = min(l, key=lambda r: rnd("kc", *r["key"]))
        q = rnd("kc?", *cell)
        if q < .34:
            S = Scene(P, r["c"], r["out"], ("keep", *r["key"]), "kerb_bulk")
            n += S.put("kerb_chairs", 0, min(r["road"], 1.0) - .55, np.pi if rnd("kt", *r["key"]) < .15 else 0)
        elif q < .50 and r["L"] > 7:
            S = Scene(P, r["c"], r["out"], ("hole", *r["key"]), "street_work")
            k = np.sign(S.along @ r["go"]) or 1
            if S.put("manhole_work", 0, -.10, look=rnd("hl", *cell)):
                n += 1
                for i in range(3):
                    S.put("traffic_cone", -k * (2.2 + 1.1 * i), .75 - .55 * i, 6.28 * rnd("hc", *cell, i), look=1)
    return n


def gardeners(P, runs, Scene, away):
    """Somebody is at work in a front yard: the tools at the kerb where they park, leaves swept together on the sidewalk, bags for the green bin; elsewhere only the bags are left."""
    n, best = 0, {}
    for r in runs:
        if away(r["c"]):
            best.setdefault((int(r["c"][0] // 150), int(r["c"][1] // 150)), []).append(r)
    for cell, l in sorted(best.items()):
        r, q = min(l, key=lambda r: rnd("gc", *r["key"])), rnd("gc?", *cell)
        if q > .30:
            continue
        S = Scene(P, r["c"], r["out"], ("garden", *r["key"]), "sidewalk_home")
        k, v = 1 if rnd("gs", *cell) < .5 else -1, -r["kerb"]
        if q < .11 and S.put("gardener_kit", 0, .1, look=rnd("gl", *cell)):
            n += 1
            S.put("leaf_pile", 2.9 * k, v - .95, look=rnd("lp", *cell))
        for i in range(1 + int(2.4 * rnd("yn", *cell))):
            n += S.put("yard_waste", (4.9 + 1.5 * i) * k if q < .11 else 1.5 * i * k, v - .55, np.pi, look=rnd("yw", *cell, i))
    return n


def garages(P, fronts, inside, F):
    """Before workshops: tyres, rims, an engine on its hoist."""
    n = 0
    for q in buildings_data.osm()["pois"]:
        kind = q["tags"].get("shop")
        if kind not in ("car_repair", "tyres", "car_parts") or q["geom"].is_empty:
            continue
        p = np.array(q["geom"].centroid.coords[0])
        if not inside(p):
            continue
        key = ("workshop", round(p[0], 1), round(p[1], 1))
        hit = F.at(p, 26, lambda f: f[5] > 3)
        if not hit:
            continue
        a, u, out, L = hit[0][2], hit[0][3], hit[0][4], hit[0][5]
        for i, what in enumerate(("tyre_rack", "engine_hoist") if kind != "tyres" else ("tyre_rack", "tyre_rack", "engine_hoist")):
            if rnd("ws", *key, i) > (.75 if what == "tyre_rack" else .45):
                continue
            for s in np.argsort([rnd("wx", *key, i, m) for m in range(9)]):
                c = P.cat[what]["size"]
                e = a + u * (c[0] / 2 + .2 + (L - c[0] - .4) * s / 8) + out * (.06 if what == "tyre_rack" else c[2] / 2 + .25)
                if any(r["kind"] not in (0, 10) and np.hypot(*(r["m"] - e)) < r["L"] / 2 + c[0] / 2 for g in ((int(e[0] // 24) + i_, int(e[1] // 24) + j_) for i_ in (-1, 0, 1) for j_ in (-1, 0, 1)) for r in P.rooms.get(g, ())):
                    continue                                                          # that is the window of a barber or a cafe
                if L > c[0] + .6 and P.free(e + out * c[2] * .5, c[0] * .42) and P.put(what, e, None, float(np.arctan2(*out)), (*key, i), "workshop", rnd("wl", *key, i)):
                    P.block(e + out * c[2] * .5, c[0] * .5)
                    n += 1
                    break
    return n


def washers(P, inside, F):
    """Somebody cleans the window of a shop, at least 260 m from the next."""
    n, there = 0, []
    for q in buildings_data.osm()["pois"]:
        if q["geom"].is_empty or not (q["tags"].get("shop") or q["tags"].get("amenity") in ("cafe", "restaurant", "bank")):
            continue
        p = np.array(q["geom"].centroid.coords[0])
        key = ("washer", round(p[0], 1), round(p[1], 1))
        if rnd("w", *key) > .10 or not inside(p) or any(np.hypot(*(p - o)) < 260 for o in there):
            continue
        hit = F.at(p, 14, lambda f: f[5] > 3)
        if not hit:
            continue
        a, u, out, L = hit[0][2], hit[0][3], hit[0][4], hit[0][5]
        for i in range(5):
            e = a + u * (1 + (L - 2) * rnd("wx", *key, i)) + out * .42
            if P.free(e + out * .2, .5) and P.put("window_washer", e, None, float(np.arctan2(*out)), key, "sidewalk_shop", rnd("wl", *key)):
                P.block(e + out * .2, .6)
                there.append(p)
                n += 1
                break
    return n


def stages(P, fronts, inside):
    """On ropes before the front of a tall house: one in nine of those over 40 m."""
    n, most = 0, P.cat["swing_stage"]["looks"]
    for b, key, a, u, out, L, ya, yb, *_ in fronts:
        # the wall may be the podium's, and the tower stands further back
        y = max((p["y1"] + ((p.get("roof") or {}).get("parapet") or 0) for p in b["parts"] if all(np.abs((e - np.array(p["ring"]).reshape(-1, 2) + 128) % 256 - 128).max(1).min() < .03 for e in (a, a + u * L))), default=-99)
        up = y - min(ya, yb)
        if up < 41 or L < 9 or b.get("landmark") or not inside(a) or landmark_mask.inside(*(a + u * L / 2), 3) or rnd("swing", *key) > .11 or P.lone.get("swing_stage") and min(np.hypot(*(np.array(q) - a)) for q in P.lone["swing_stage"]) < 150:
            continue
        look = int(rnd("sw", *key) * most)
        p = a + u * (L * (.3 + .4 * rnd("sx", *key)))
        if P.put("swing_stage", p, y, float(np.arctan2(*out)), (*key, "swing"), "facade", (look + .5) / most):
            P.lone.setdefault("swing_stage", []).append(p)
            n += 1
    return n


def coyotes(P, inside):
    """One, seldom two, in the scrub beside a path of the hills and the great parks, at least 250 m from the next."""
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    wild = shapely.STRtree([g for g, t in areas if t.get("name") in WILD])
    n, there = 0, []
    for g, t in ways:
        if t.get("highway") not in ("path", "footway") or g.length < 60 or not len(wild.query(g, predicate="intersects")):
            continue
        for i in range(int(g.length // 120) + 1):
            key = ("coyote", t["osm"], i)
            s = min(g.length - 2, 120 * (i + rnd("s", *key)))
            p, p2 = np.array(g.interpolate(s).coords[0]), np.array(g.interpolate(s + 1).coords[0])
            d = (p2 - p) / max(1e-6, np.hypot(*(p2 - p)))
            q = p + np.array([d[1], -d[0]]) * (1 if rnd("d", *key) < .5 else -1) * (4 + 6 * rnd("w", *key))
            if rnd("c", *key) > .3 or not inside(q) or items_ground.name(q) not in items_ground.SOFT or not P.free(q, .6) or any(np.hypot(*(q - o)) < 250 for o in there):
                continue
            look = int(4 * rnd("l", *key))
            if P.put("coyote", q, None, float(np.arctan2(*(p - q))) + (rnd("h", *key) - .5) * 1.6, key, "animals", (look + .5) / 4):
                P.block(q, .6)
                there.append(q)
                n += 1
                if rnd("two", *key) < .25:
                    P.put("coyote", q + d * 2.2, None, float(np.arctan2(*d)) + rnd("h2", *key), (*key, 2), "animals", ((look + 2) % 4 + .5) / 4)
    return n


def quiet(P):
    """A test for streets where people live: no shop within 45 m, neither one of OpenStreetMap nor a room behind a shop window."""
    shop = shapely.STRtree([shapely.Point(q["geom"].centroid) for q in buildings_data.osm()["pois"] if q["tags"].get("shop") and not q["geom"].is_empty] + [shapely.Point(r["m"]) for l in P.rooms.values() for r in l])
    return lambda p: not len(shop.query(shapely.Point(*p), predicate="dwithin", distance=45))


def run(P, near, fronts, runs, F, Scene, right_of):
    if "swing_stage" not in P.cat:
        return 0
    inside = lambda p: not near or np.hypot(p[0] - near[0], p[1] - near[1]) < near[2]  # noqa: E731
    away = quiet(P)
    return dict(gardens=gardeners(P, runs, Scene, away), trees=trees(P, inside), lawns=lawns(P, inside, Scene, P.on), kerb=kerb(P, runs, Scene, right_of), workshops=garages(P, fronts, inside, F), stages=stages(P, fronts, inside), washers=washers(P, inside, F), coyotes=coyotes(P, inside))
