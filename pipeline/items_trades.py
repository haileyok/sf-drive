"""Where the things of blender/items/recipes_reno.py and recipes_corso.py stand: carpenters, painters and plumbers at the kerb before houses, machines that wash the sidewalk, windows that lean on a wall,
figures, sacks and seedlings before the shops that would have them, ices in the parks, mahjong in the squares of Chinatown, stones in the old churchyard, guns and anchors, ducks on the creek, rushes in
the marshes, mounds of gophers in the lawns.

items_sites.py calls `run` when the kinds are in the catalogue. Signs at the mouths of garages: src/buildings/dev/fixtures.ts."""
import pickle

import numpy as np
import shapely

import buildings_data
import items_corner
import items_ground
import items_over
from common import WORK, ll_to_xz
from items_busy import at_wall, left, still, there_looks
from items_rnd import rnd
from streets_base import ground as on_ground

CHINATOWN, MISSION = (560, 1300, 990, 2170), (-900, -3200, 120, -1150)               # x0, z0, x1, z1
# what stands in the parking lane while a house is worked on, with the room it takes; looks that go together
JOBS = ((("miter_saw", 2.4, (0, 1)), ("sawhorses", 2.8, (1, 3)), ("window_frames", 0, None), ("insulation_rolls", 2.3, None)),
        (("old_tub", 2.1, (0, 1, 2)), ("drain_machine", 2.9, None), ("miter_saw", 2.9, (2,)), ("soil_bags", 1.9, (3,))),
        (("painters_kit", 2.7, None), ("sawhorses", 2.8, (0, 1)), ("window_frames", 0, None)),
        (("sod_pallet", 2.0, (0, 2)), ("soil_bags", 1.9, (0, 1, 2)), ("broken_slabs", 2.3, (0, 1)), ("wheelbarrow", 1.8, None)),
        (("broken_slabs", 2.3, None), ("skid_steer", 4.2, (0, 1)), ("mixer", 1.7, None), ("cement_bags", 1.6, None)),
        (("sawhorses", 2.8, (2,)), ("miter_saw", 2.4, (3,)), ("old_tub", 2.2, (3,)), ("insulation_rolls", 2.3, (0,))))
# parks with soil under them, where gophers live: the others lie on roofs, on fill or between towers
DIGS = {"Alamo Square", "Mission Dolores Park", "Duboce Park", "Buena Vista Park", "Corona Heights Park", "Bernal Heights Park", "Panhandle", "Golden Gate Park", "Lafayette Park", "Alta Plaza Park", "Jefferson Square Park",
        "Precita Park", "McKinley Square", "Potrero Hill Recreation Center", "Holly Park", "Billy Goat Hill", "Glen Canyon Park", "Twin Peaks", "Garfield Square", "Franklin Square", "Kezar Triangle", "Presidio Open Space"}


def look(P, kind, m, *key):
    """Look m of a kind, or one of the same that is painted anew."""
    n = P.cat[kind]["looks"]
    return (m + .5) / n if m is not None else rnd("tl", kind, *key)


def level(p, r, most=.08):
    return np.ptp(on_ground([np.asarray(p) + r * np.array(d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))])) <= most


def within(p, b):
    return b[0] < p[0] < b[2] and b[1] < p[1] < b[3]


def jobs(P, runs, Scene, away, fronts):
    """Somebody has a house done: tools and material between cones where a car would stand; what leans on a wall stands at the house behind it."""
    n = {}
    front = {}
    for f in fronts:
        m = f[2] + f[3] * f[5] / 2
        front.setdefault((int(m[0] // 16), int(m[1] // 16)), []).append(f)
    for c, r in left(runs, 205, "job", lambda r: 8.5 < r["L"] and away(r["c"])):
        key = ("job", *r["key"])
        if rnd("is", *key) > .62 or not still(P, r):
            continue
        S, L = Scene(P, r["c"], r["out"], key, "construction"), min(r["L"] - .8, 13)
        job = JOBS[int(rnd("what", *key) * len(JOBS))]
        at, stood = -L / 2 + .9, 0
        for i, (what, w, looks) in enumerate(job):
            if not w:
                near = [f for a in (-1, 0, 1) for b in (-1, 0, 1) for f in front.get((int(r["c"][0] // 16) + a, int(r["c"][1] // 16) + b), ()) if f[8] > 3.4 and not f[9] and f[5] > 4.5 and f[4] @ r["out"] > .9]
                near = min(near, key=lambda f: abs((f[2] + f[3] * f[5] / 2 - r["c"]) @ f[3]), default=None)
                if near:
                    _, _, a, u, out, FL, _, _, _, _ = near
                    d = P.cat[what]["size"][2]
                    for e in (.3, .7, .5, .2, .8):
                        q = a + u * FL * e + out * (.05 + d / 2)
                        if P.free(q, .7) and P.put(what, q, None, float(np.arctan2(*out)), (*key, i), "construction", look(P, what, None, *key)):
                            P.block(q, .7)
                            n[what] = n.get(what, 0) + 1
                            break
                continue
            if at + w > L / 2 - .4:
                break
            m = looks[int(rnd("look", *key, i) * len(looks))] if looks else None
            if S.put(what, at + w / 2, -.28, 0 if rnd("t", *key, i) < .6 else np.pi, look=look(P, what, m, *key), jitter=.08):
                n[what] = n.get(what, 0) + 1
                stood += 1
            at += w + .25
        for i, x in enumerate((-L / 2 + .2, at, (at - L / 2) / 2)[:2 + (at + L / 2 > 6)] if stood else ()):
            S.put("traffic_cone", x, .78 - .1 * (i == 1), 6.28 * rnd("tc", *key, i))
    return n


def washing(P, runs, Scene):
    """At night and early in the morning the sidewalks before shops are washed; the machine stands at the kerb."""
    n = 0
    for c, r in left(runs, 480, "steam", lambda r: r["L"] > 5.5 and still(P, r)):
        key = ("steam", *r["key"])
        if rnd("is", *key) < .42:
            S = Scene(P, r["c"], r["out"], key, "street_work")
            if S.put("steam_cleaner", 0, -.45, np.pi if rnd("t", *key) < .7 else 0):
                n += 1
                for x in (-2.2, 2.2):
                    S.put("traffic_cone", x, .7, 6.28 * rnd("tc", *key, x))
    return n


def shops(P, F, inside):
    """What a shop puts before its door: figures of what it sells, sacks, plants, a rail with pinatas."""
    n, done = {}, []

    def stand(p, what, key, m=None, far=60, **kw):
        if any(k == what and np.hypot(*(p - q)) < far for k, q in done):
            return
        if at_wall(P, F, p, what, key, 16, .05, None if m is None else look(P, what, m), 1.8 if what in ("rice_sacks", "soil_bags") else 1.25, "sidewalk_shop"):
            done.append((what, p))
            n[what] = n.get(what, 0) + 1
    for q in buildings_data.osm()["pois"]:
        t = q["tags"]
        if q["geom"].is_empty or not (t.get("shop") or t.get("amenity")):
            continue
        p = np.array(q["geom"].centroid.coords[0])
        if not inside(p):
            continue
        s, food, key = t.get("shop") or t["amenity"], t.get("cuisine", ""), ("trade", round(p[0], 1), round(p[1], 1))
        c, old, mission = rnd("is", *key), within(p, CHINATOWN), within(p, MISSION)
        figure = (3, .75) if "donut" in food else (0, .6) if s == "ice_cream" else (5, .45) if "pizza" in food else (2, .3) if "burger" in food or "hot_dog" in food else (1, .055) if s == "cafe" else (4, .4) if s == "dentist" else (6, .5) if s in ("shoes", "shoe_repair") \
            else (7, .35) if s == "greengrocer" else None
        if figure and c < figure[1] and not any(np.hypot(*(p - o)) < 260 for o in (x for x, m in there_looks(P, "giant_food", p, 260) if m == figure[0])):
            stand(p, "giant_food", key, figure[0])
        elif s in ("convenience", "grocery", "supermarket", "greengrocer", "deli") and c < (.85 if old else .32 if mission else .10):
            stand(p, "rice_sacks", key, None, 24 if old else 90)
        if s in ("hardware", "doityourself", "garden_centre", "trade"):
            stand(p, "soil_bags", (*key, "b"))
        if s == "garden_centre" or s == "florist" and c < .5 or s in ("greengrocer", "hardware") and c < .4:
            stand(p, "seedling_table", (*key, "s"))
        if s == "party" or mission and s in ("convenience", "variety_store", "gift", "bakery", "grocery") and rnd("pn", *key) < .42:
            stand(p, "pinatas", (*key, "p"), None, 130)
    return n


def in_parks(P, inside, Scene):
    """Ices, mahjong and gophers."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = dict(ices=0, mahjong=0, mounds=0)
    hard = ("path", "sidewalk", "paved")
    for g, t in areas:
        name = t.get("name", "")
        if t.get("leisure") not in ("park", "common", "garden", "playground", "nature_reserve", "recreation_ground") and name != "Portsmouth Square" or t.get("access") == "private":
            continue
        x0, z0, x1, z1 = g.bounds
        any_ = lambda *k: np.array([x0 + (x1 - x0) * rnd("x", *k), z0 + (z1 - z0) * rnd("z", *k)])  # noqa: E731
        shapely.prepare(g)
        many = {"Portsmouth Square": 9, "Willie \"Woo Woo\" Wong Park": 2, "Woh Hei Yuen Recreation Center": 2, "Saint Mary's Square": 2}.get(name, 0)
        carts = 0 if g.area < 7000 or name == "Twin Peaks" else 4 if name == "Mission Dolores Park" else int(rnd("ices", t["osm"]) < .6) + int(g.area > 40000 and rnd("ice2", t["osm"]) < .5)
        for what, m, r in (("mahjong_table", many, 1.3), ("paleta_cart", carts, 1.1)):
            for i in range(m):
                for q in range(120):
                    key = (what, t["osm"], i, q)
                    p = any_(*key)
                    if not shapely.contains_xy(g, *p) or not inside(p) or items_ground.name(p) not in hard or any(items_ground.name(p + d) not in hard for d in np.array([(r, 0), (-r, 0), (0, r), (0, -r)]) * .7) or not P.free(p, r) or not level(p, r, .10):
                        continue
                    a = 6.28 * rnd("h", *key)
                    if P.put(what, p, None, a, key, "park"):
                        P.block(p, r)
                        n["mahjong" if m == many and what == "mahjong_table" else "ices"] += 1
                        break
        if name in DIGS:
            for i in range(int(min(60, g.area / 2600)) + 1):
                key = ("dig", t["osm"], i)
                c = any_(*key)
                if not shapely.contains_xy(g, *c) or not inside(c):
                    continue
                for j in range(2 + int(6 * rnd("n", *key))):
                    a, d = 6.28 * rnd("a", *key, j), 5.5 * rnd("d", *key, j) ** .6
                    p = c + d * np.array([np.cos(a), np.sin(a)])
                    if P.on("grass", p) and P.free(p, .35) and P.put("gopher_mounds", p, None, 6.28 * rnd("h", *key, j), (*key, j), "wild"):
                        P.block(p, .35)
                        n["mounds"] += 1
    return n


def churchyard(P, inside):
    """Old stones in rows that nobody straightens, and a bell on its crook before the mission."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    for g, t in areas:
        if t.get("amenity") != "grave_yard" or not inside(np.array(g.centroid.coords[0])):
            continue
        r = np.array(shapely.minimum_rotated_rectangle(g).exterior.coords)
        a, b = r[1] - r[0], r[2] - r[1]
        u, v = (a, b) if np.hypot(*a) > np.hypot(*b) else (b, a)
        L, D = np.hypot(*u), np.hypot(*v)
        u, v, room = u / L, v / D, g.buffer(-.5)
        shapely.prepare(room)
        stones = []
        for i in range(int(D / 2.1)):
            for j in range(int(L / 1.35)):
                key = ("grave", i, j)
                p = r[1] - (r[1] - r[0] if np.hypot(*a) > np.hypot(*b) else 0) + u * (1.35 * (j + .5) + .5 * (rnd("ju", *key) - .5)) + v * (2.1 * (i + .5) + .5 * (rnd("jv", *key) - .5))
                if not shapely.contains_xy(room, *p) or rnd("is", *key) > .72 or not P.free(p, .45) or items_ground.name(p) in ("house", "sidewalk", "road"):
                    continue
                looks = P.cat["gravestone"]["looks"]      # as far as can be from the next one of its sort, and no name twice in sight
                best = max(range(looks), key=lambda m: min([np.hypot(*(p - q)) for q, o in stones if o % 9 == m % 9] + [3.4]) + .4 * min([np.hypot(*(p - q)) for q, o in stones if o == m] + [16]) + .8 * rnd("gl", *key, m))
                if P.put("gravestone", p, None, float(np.arctan2(*v)) + .12 * (rnd("h", *key) - .5), key, "park", (best + .5) / looks):
                    stones.append((p, best))
                    P.block(p, .5)
                    n += 1
        c = np.array(g.centroid.coords[0])
        for s in sorted((np.array([x, z]) for x in np.arange(-46, 47, 2.0) for z in np.arange(-60, 61, 2.0)), key=lambda e: np.hypot(*e)):      # the nearest free sidewalk
            p = c + s
            if items_ground.name(p) == "sidewalk" and P.free(p, .8) and P.put("mission_bell", p, None, 1.5, ("bell",), "park"):
                P.block(p, .6)
                break
    return n


# lat, lon, kind, look
OLD = ((37.79835, -122.44640, "cannon", 0), (37.79815, -122.44660, "cannon", 1), (37.80010, -122.44900, "cannon", 2), (37.78255, -122.38800, "anchor", 0), (37.79090, -122.38860, "anchor", 1), (37.79860, -122.39700, "anchor", 3), (37.79560, -122.39330, "anchor", 2),
       (37.77230, -122.39700, "anchor", 0))


def iron(P, inside):
    n = 0
    for i, (la, lo, kind, m) in enumerate(OLD):
        c = np.array(ll_to_xz(lo, la), float).ravel()[:2]
        if not inside(c):
            continue
        for q in range(90):
            a, d = 2.4 * q, 3.2 * np.sqrt(q)
            p = c + d * np.array([np.cos(a), np.sin(a)])
            if items_ground.name(p) in ("park", "path", "paved", "lawn") and P.free(p, 1.6) and level(p, 1.2, .14) and P.put(kind, p, None, 6.28 * rnd("old", i), ("old", i), "park", look(P, kind, m)):
                P.block(p, 1.4)
                n += 1
                break
    return n


def water(P, inside):
    """Ducks where the water is calm, a few metres from the bank; rushes in the marshes. The ponds of the map are paved in the game, so nothing swims there."""
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n, at = dict(ducks=0, rushes=0), items_over.sea()
    for g, t in areas:
        if t.get("natural") == "water" and t.get("water") == "river":
            for line in [p.exterior for p in shapely.get_parts(g) if p.geom_type == "Polygon"]:
                for i in range(int(line.length // 34)):
                    key = ("duck", t["osm"], i)
                    if rnd("is", *key) > .34:
                        continue
                    s = 34 * (i + rnd("s", *key))
                    p, p2 = np.array(line.interpolate(s).coords[0]), np.array(line.interpolate(s + .8).coords[0])
                    u = (p2 - p) / max(1e-6, np.hypot(*(p2 - p)))
                    v = np.array([u[1], -u[0]])
                    v = v if shapely.contains_xy(g, *(p + v * 2)) else -v
                    for e in (3, 5, 8, 12):
                        q = p + v * (e + 2 * rnd("e", *key))
                        if inside(q) and all(items_ground.name(q + d) == "water" and at(q + d) is not None for d in np.array([(0, 0), (1.3, 0), (-1.3, 0), (0, 1.3), (0, -1.3)])) and P.free(q, 1.2) and P.put("ducks", q, at(q) - .055, 6.28 * rnd("h", *key), key, "animals"):
                            P.block(q, 1.2)
                            n["ducks"] += 1
                            break
        if t.get("natural") == "wetland" and g.area > 20:
            x0, z0, x1, z1 = g.bounds
            shapely.prepare(g)
            deep = np.median(on_ground(np.array([[x0 + (x1 - x0) * rnd("wx", t["osm"], i), z0 + (z1 - z0) * rnd("wz", t["osm"], i)] for i in range(40)])))
            for i in range(int(min(520, g.area / 7))):
                key = ("rush", t["osm"], i)
                p = np.array([x0 + (x1 - x0) * rnd("x", *key), z0 + (z1 - z0) * rnd("z", *key)])
                q = p / 11
                patch = np.sin(q[0] * 1.7 + np.sin(q[1] * 2.3)) + np.sin(q[1] * 1.9 + 1.3 * np.sin(q[0]))      # they stand in stands
                if shapely.contains_xy(g, *p) and inside(p) and patch > .1 and float(on_ground([p])[0]) < deep + .5 and items_ground.name(p) in items_ground.SOFT and P.free(p, .3) and P.put("cattails", p, None, 6.28 * rnd("h", *key), key, "wild"):
                    P.block(p, .3)
                    n["rushes"] += 1
    return n


def run(P, near, fronts, runs, F, Scene):
    if "miter_saw" not in P.cat:
        return 0
    inside = lambda p: not near or np.hypot(p[0] - near[0], p[1] - near[1]) < near[2]  # noqa: E731
    away = items_corner.quiet(P)
    return dict(jobs=jobs(P, runs, Scene, away, fronts), washing=washing(P, [r for r in runs if P.free(r["c"], 1.0) and not away(r["c"])], Scene), shops=shops(P, F, inside), parks=in_parks(P, inside, Scene), stones=churchyard(P, inside), iron=iron(P, inside),
                water=water(P, inside))
