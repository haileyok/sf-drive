"""Things that belong to one kind of address, at the places the city's data has (OSM through buildings_data.osm): marquees and tall signs of cinemas and theatres, canopies of hotels and of old apartment houses, luggage trolleys,
notice boards of churches, pay phones, stands to repair bicycles, flags at car washes and garages, bicycles locked to racks and posts,
scooters in rows, paper on wooden poles, and what children draw, sell and sell off before their houses. items_sites.py calls `run(P, fronts, near)`; the recipes are in recipes_civic.py."""
import json

import numpy as np
import shapely

import buildings_data
import items_ground
from common import OUT, WORK
from ground_height import ground_y, walk_y
from items_rnd import rnd

FLAGS = {"car_wash": (0, .9, 2), "car_repair": (2, .3, 1), "tyres": (5, .8, 2), "car": (4, .8, 3), "furniture": (4, .3, 1), "bed": (4, .4, 1), "fitness_centre": (6, .5, 1), "fuel": (0, .25, 1), "carpet": (4, .4, 1)}      # look, how likely, how many


class Fronts:
    """The street fronts of all houses, to find the one that belongs to a point."""

    def __init__(self, fronts):
        self.f = fronts
        self.tree = shapely.STRtree([shapely.LineString([a, a + u * L]) for _, _, a, u, n, L, *_ in fronts])

    def at(self, p, far, ok=lambda f: True):
        """nearest front within `far` metres for which ok(front) holds: (front, metres along it)"""
        g = shapely.Point(p)
        best = None
        for i in self.tree.query(g.buffer(far), predicate="intersects"):
            f = self.f[i]
            if ok(f):
                s = float(np.clip((p - f[2]) @ f[3], 0, f[5]))
                d = np.hypot(*(p - f[2] - f[3] * s))
                if best is None or d < best[0]:
                    best = (d, f, s)
        return best and best[1:]


def top(b):
    return max(p["y1"] for p in b["parts"])


def run(P, fronts, near):
    n = {}

    def put(what, *a, **k):
        if what in P.cat and P.put(what, *a, **k):
            n[what] = n.get(what, 0) + 1
            return True
        return False

    F = Fronts(fronts)
    inside = lambda p: not near or np.hypot(p[0] - near[0], p[1] - near[1]) < near[2]  # noqa: E731
    size = lambda k: P.cat[k]["size"]  # noqa: E731
    doors = {}
    f = WORK / "doors.json"
    for r in json.loads(f.read_text()) if f.exists() else ():
        if r[1] != "garage":
            doors.setdefault(r[0], []).append(r)
    P.bare = getattr(P, "bare", [])
    by = {}
    for q in buildings_data.osm()["pois"]:
        t, g = q["tags"], q["geom"]
        p = np.array(g.centroid.coords[0]) if not g.is_empty else None
        if p is None or not inside(p):
            continue
        for k in ("amenity", "shop", "tourism", "leisure"):
            if k in t:
                by.setdefault(t[k], []).append((p, t))

    # cinemas and theatres
    for p, t in by.get("cinema", []) + by.get("theatre", []):
        key = ("poi", "stage", round(p[0]), round(p[1]))
        i = int(rnd("look", *key) * P.cat["marquee"]["looks"]) if "marquee" in P.cat else 0
        W, D = 6.6, 2.5
        hit = F.at(p, 32, lambda f: f[5] > 5.4 and f[8] > D + .9 and top(f[0]) - f[6] > 6.2)
        if not hit or "marquee" not in P.cat:
            n["no front for a stage"] = n.get("no front for a stage", 0) + 1
            continue
        (b, k2, a, u, out, L, ya, yb, d, _), s = hit
        s = float(np.clip(s, 3.3, L - 3.3)) if L > 6.6 else L / 2
        m = a + u * s
        if any(np.hypot(*(m - q[0])) < 25 for q in P.bare):      # two halls in one house share it
            continue
        y = np.array([[float(f(*(m + u * w + out * 1.2))) for w in (-2.8, 0, 2.8)] for f in (walk_y, ground_y)])
        y = np.nanmax(np.where(np.isnan(y[0]), y[1], y[0])) + 3.3 if np.isfinite(y).any() else np.nan
        put("marquee", m + out * .02, y, np.arctan2(*out), key, "stage", (i + .5) / P.cat["marquee"]["looks"], size=1)
        P.bare.append((m, u, out, 3.6, y - .7, y + 2.6))
        if i < P.cat["theatre_blade"]["looks"]:
            w = 3.9 if rnd("side", *key) < .5 else -3.9
            q = m + u * w
            if .8 < s + w < L - .8 and top(b) > y + 1.7 + size("theatre_blade")[1] * .82:
                put("theatre_blade", q + out * .02, y + 1.6, np.arctan2(*out), (*key, "blade"), "stage", (i + .5) / P.cat["theatre_blade"]["looks"], size=1)
                P.bare.append((q, u, out, 1.3, y + 1.2, y + 8.5))
        q = m + u * 2.2 + out * 1.4
        if P.free(q, .6):
            put("rope_stanchion", q, None, np.arctan2(*out), (*key, "rope"), "stage")

    # hotels, and apartment houses that would like to be one
    def canopy(b, r, d, key, cart):
        door, out = np.array(r[2:4]), np.array(r[4:6])
        c = P.cat["hotel_canopy"]
        if d < c["size"][2] + .75 or abs(r[7] - r[9]) > .5 or r[8] > 1.0:
            return False
        q = door + out * (c["size"][2] / 2 + .03)
        if not P.free(door + out * (c["size"][2] - .1), 1.0, True) or not put("hotel_canopy", q, None, np.arctan2(*out), key, "hotel"):
            return False
        y = walk_y(*q)
        P.bare.append((door, np.array([out[1], -out[0]]), out, 1.25, y + 2.0, y + 3.3))
        for s in (-1, 1):
            P.block(door + out * (c["size"][2] - .1) + np.array([out[1], -out[0]]) * s * .95, .15)
        side = 1.45 if rnd("side", *key) < .5 else -1.45
        q = door + out * .5 + np.array([out[1], -out[0]]) * side
        if cart and P.free(q, .4):
            if put("luggage_cart", q, None, np.arctan2(*out) + (rnd("ct", *key) - .5) * .3, (*key, "cart"), "hotel"):
                P.block(q, .6)
        return True

    if "hotel_canopy" in P.cat:
        face = {}
        for f in fronts:
            face.setdefault(f[0]["id"], []).append(f)
        d_of = lambda b, r: next((f[8] for f in face.get(b["id"], ()) if f[4] @ np.array(r[4:6]) > .9 and abs((np.array(r[2:4]) - f[2]) @ f[4]) < 2.5), 0)  # noqa: E731
        for p, t in by.get("hotel", []) + by.get("hostel", []):
            hit = F.at(p, 26, lambda f: f[0]["id"] in doors)
            if hit:
                b = hit[0][0]
                r = min(doors[b["id"]], key=lambda r: np.hypot(r[2] - p[0], r[3] - p[1]))
                canopy(b, r, d_of(b, r), ("poi", "hotel", r[0], round(r[2])), rnd("cart", r[0]) < .6)
        for i, l in face.items():
            b = l[0][0]
            if b["use"] == "apartments" and b.get("stories", 0) >= 5 and b.get("year", 0) < 1965 and rnd("canopy", i) < .3 and i in doors:
                r = max(doors[i], key=lambda r: r[6])
                canopy(b, r, d_of(b, r), ("poi", "flats", i, round(r[2])), False)

    # churches
    for p, t in by.get("place_of_worship", []):
        key = ("poi", "church", round(p[0]), round(p[1]))
        hit = F.at(p, 30, lambda f: f[5] > 4 and f[8] > 2.4)
        if hit:
            (b, _, a, u, out, L, _, _, d, _), s = hit
            for w in sorted((.15, .85, .3, .7, .5), key=lambda w: rnd("w", *key, w)):
                q = a + u * L * w + out * (.36 if d < 6 else 1.2)
                if P.free(q, .75) and put("church_board", q, None, np.arctan2(*out), key, "church"):
                    P.block(q, .9)
                    break

    def kerb(p, what, key, back=.62, heading=None, look=None, away=16, turn=np.pi, r=.4):
        """at the kerb before the front that is nearest to p, facing the house"""
        hit = F.at(p, away, lambda f: f[8] > 2.3)
        if not hit:
            return False
        (b, _, a, u, out, L, _, _, d, _), s = hit
        for w in (0, .9, -.9, 1.8, -1.8, 3, -3):
            q = a + u * (s + w) + out * (min(d, 9) - back)
            if P.free(q, r) and put(what, q, None, np.arctan2(*out) + turn, (*key, w), "kerb things", look):
                P.block(q, r + .15)
                return True
        return False

    # rented scooters, put down in rows near places people go to
    for kind, chance in (("cafe", .10), ("bar", .10), ("supermarket", .3), ("cinema", .8), ("theatre", .8), ("university", .5), ("hotel", .25)):
        for p, t in by.get(kind, []):
            key = ("poi", "scooters", kind, round(p[0]), round(p[1]))
            hit = F.at(p, 18, lambda f: f[8] > 3) if rnd("is", *key) < chance else None
            if hit:
                (_, _, a, u, out, L, _, _, d, _), s = hit
                m, look, lean = 3 + int(4 * rnd("n", *key)), rnd("make", *key), (rnd("lean", *key) - .5) * .5
                spots = [a + u * (s + (q - m / 2) * .58) + out * (min(d, 9) - .85) for q in range(m)]
                if all(P.free(q, .3) for q in spots):
                    for q, c in enumerate(spots):
                        if rnd("gone", *key, q) > .12 and put("rental_scooter", c, None, np.arctan2(*out) + np.pi / 2 + lean + (rnd("h", *key, q) - .5) * .16, (*key, q), "locked bikes", look):
                            P.block(c, .3)
    for p, t in by.get("telephone", []):
        kerb(p, "pay_phone", ("poi", "phone", round(p[0]), round(p[1])))
    for p, t in by.get("bicycle_repair_station", []):
        kerb(p, "repair_stand", ("poi", "repair", round(p[0]), round(p[1])), back=.7)
    if "feather_flag" in P.cat:
        looks = P.cat["feather_flag"]["looks"]
        for kind, (look, chance, many) in FLAGS.items():
            for p, t in by.get(kind, []):
                key = ("poi", "flag", kind, round(p[0]), round(p[1]))
                if rnd("is", *key) < chance:
                    for m in range(1 + int(rnd("many", *key) * many)):
                        kerb(p, "feather_flag", (*key, m), back=.8, look=((5 if kind == "car_repair" and rnd("t", *key) < .4 else look) + .5) / looks, turn=0 if rnd("turn", *key) < .5 else np.pi, r=.7)
        for kind in ("car", "car_wash", "tyres", "furniture", "bed"):                  # somebody of cloth waves at the cars
            for p, t in by.get(kind, []):
                key = ("poi", "tube", kind, round(p[0]), round(p[1]))
                if "tube_man" in P.cat and rnd("is", *key) < .4:
                    kerb(p, "tube_man", key, back=1.3, turn=0, r=1.0)
        for i, l in ((f[0]["id"], f) for f in fronts):
            b = l[0]
            if b["use"] in ("apartments", "mixed") and b.get("year", 0) >= 2012 and b.get("stories", 0) >= 4 and l[5] > 12 and l[8] > 3 and rnd("lease", i) < .2:
                kerb(l[2] + l[3] * l[5] * (.2 + .6 * rnd("lw", i)), "feather_flag", ("lease", i), back=l[8] - .5, look=3.5 / looks, r=.6)

    # before shops, one here and there: rides for children, machines with plush animals or money, a fridge for everybody; bicycles with thermal boxes, pedicabs, a stand to have shoes shined
    def wall(p, what, key, away=14, back=.06):
        """at the front that is nearest to p, beside the door"""
        hit = F.at(p, away, lambda f: f[8] > 2.6) if what in P.cat else None
        if not hit:
            return False
        (b, _, a, u, out, L, _, _, d, _), s = hit
        w, l = size(what)[2] / 2, size(what)[0] / 2
        if d < w * 2 + 1.7:
            return False
        for e in (1.5, -1.5, 2.4, -2.4, 3.4, -3.4, 4.6, -4.6):
            q = a + u * (s + e) + out * (back + w)
            if l < s + e < L - l and all(P.free(q + u * l * t, max(.25, w)) for t in (-.7, 0, .7)) and put(what, q, None, np.arctan2(*out), (*key, e), "at a shop"):
                P.block(q, max(l, w) + .1)
                return True
        return False

    for kind, l in {"convenience": (("kiddie_ride", .10), ("atm", .16), ("claw_machine", .05)), "supermarket": (("kiddie_ride", .35), ("claw_machine", .12), ("atm", .15)), "laundry": (("kiddie_ride", .08), ("claw_machine", .07)), "bar": (("atm", .05),),
                    "toys": (("kiddie_ride", .5),), "greengrocer": (("community_fridge", .2), ("kiddie_ride", .15)), "community_centre": (("community_fridge", .5),), "social_facility": (("community_fridge", .15),), "bank": (("shoeshine_stand", .10),)}.items():
        for p, t in by.get(kind, []):
            for m, (what, chance) in enumerate(l):
                key = ("poi", what, round(p[0]), round(p[1]))
                if rnd("is", *key) < chance and wall(p, what, key):
                    break
    for kind, what, chance in (("restaurant", "delivery_bike", .07), ("fast_food", "delivery_bike", .16), ("attraction", "pedicab", .3), ("hotel", "pedicab", .06), ("museum", "pedicab", .2), ("attraction", "busker_kit", .5)):
        for p, t in by.get(kind, []):
            key = ("poi", what, round(p[0]), round(p[1]))
            if what in P.cat and rnd("is", *key) < chance:
                kerb(p, what, key, back=1.0 if what == "pedicab" else .9 if what == "busker_kit" else .6, turn=np.pi if what == "busker_kit" else 0 if rnd("turn", *key) < .5 else np.pi, away=30, r=.95 if what == "busker_kit" else .45)

    # before homes: what children draw, sell and sell off
    for f in fronts:
        b, k2, a, u, out, L, ya, yb, d, drive = f
        m = a + u * L * .5
        if not inside(m) or b["use"] not in ("house", "flats") or d < 2.4 or d > 9 or abs(ya - yb) > L * .07:
            continue
        key = ("kids", b["id"], k2[1] if len(k2) > 1 else 0)
        t = rnd("what", *key)
        if t < .010 and "chalk_art" in P.cat:
            for q in range(1 + int(2.4 * rnd("n", *key))):
                c = a + u * L * (.2 + .6 * rnd("at", *key, q)) + out * (.75 + (d - 1.9) * rnd("deep", *key, q))
                if P.free(c, .8, True) and put("chalk_art", c, None, np.arctan2(*-out) + (rnd("h", *key, q) - .5) * .8, (*key, q), "chalk", up=.001):
                    P.block(c, .9)
        elif t < .0130 and "lemonade_stand" in P.cat:
            c = a + u * L * (.25 + .5 * rnd("at", *key)) + out * .85
            if P.free(c, 1.0) and put("lemonade_stand", c, None, np.arctan2(*out) + (rnd("h", *key) - .5) * .2, key, "chalk"):
                P.block(c, 1.1)
        elif t < .0165 and L > 5.5:      # sells what the garage was full of
            P.group("sidewalk_home", 5 + int(4 * rnd("n", *key)), key, m + out * .05, u, out, L * .95, True, "sale_table", only=["sale_table", "clothes_rail", "nightstand", "bookshelf", "floor_lamp", "moving_box", "wood_chair", "picture_stack", "luggage_stack", "old_tv", "kids_bike", "shoe_rack", "storage_tubs", "lamp_group"])

    # bicycles where bicycles get locked
    shops = shapely.STRtree([shapely.Point(p) for k in ("cafe", "bar", "restaurant", "supermarket", "books", "clothes", "library", "university") for p, _ in by.get(k, [])] or [shapely.Point(1e9, 0)])
    for f in (OUT / "props").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        if near and np.hypot((i + .5) * 256 - near[0], (j + .5) * 256 - near[1]) > near[2] + 190:
            continue
        D = json.loads(f.read_text())
        for r in D.get("bike_rack", ()):
            p = np.array([r[0] + i * 256, r[2] + j * 256])
            key = ("rack", round(p[0], 1), round(p[1], 1))
            busy = .30 + .12 * min(4, len(shops.query(shapely.Point(p).buffer(45))))
            along = np.array([np.cos(r[3]), -np.sin(r[3])])
            side = np.array([along[1], -along[0]])
            for q, s in enumerate((-1, 1)):
                if rnd("bike", *key, q) < busy * (.62 if q else 1):
                    c = p + side * s * .20 + along * (rnd("al", *key, q) - .5) * .3
                    left = "bike_remains" in P.cat and rnd("left", *key, q) < .08             # locked long ago; what could be taken off is gone
                    put("bike_remains" if left else "bicycle", c, None, r[3] + (np.pi if rnd("way", *key, q) < .5 else 0) + (rnd("tw", *key, q) - .5) * .10, (*key, q), "locked bikes")
        for k in ("bus_shelter", "bus_stop_pole"):      # who waits leaves something behind
            for r in D.get(k, ()):
                p = np.array([r[0] + i * 256, r[2] + j * 256])
                key = ("stop", round(p[0], 1), round(p[1], 1))
                hit = F.at(p, 12, lambda f: f[8] > 2.3) if rnd("is", *key) < .55 else None
                if hit:
                    (_, _, a, u, out, *_), _ = hit
                    for m in range(1 + int(rnd("n", *key) * 3)):
                        q = p - out * (.15 + 1.3 * rnd("bo", *key, m)) + u * (rnd("bu", *key, m) - .5) * 5
                        what = P.pick("bus_stop", (*key, m), "litter" if rnd("ty", *key, m) < .55 else None, False, q)
                        w = P.cat[what]["size"] if what else (0, 0, 0)
                        if what and P.free(q, max(w[0], w[2]) * .5) and put(what, q, None, np.arctan2(*out) + (np.pi if w[1] > .9 else 6.28 * rnd("bh", *key, m)), (*key, m), "bus_stop"):
                            P.block(q, max(w[0], w[2]) * .5)
        for k in (k for k in D if k.startswith("tree_") and "tree_grate" in P.cat):      # iron round the trees of the streets with shops
            for r in D[k]:
                p = np.array([r[0] + i * 256, r[2] + j * 256])
                if P.bed(p):
                    continue
                key = ("grate", round(p[0], 1), round(p[1], 1))
                if rnd("street", int(p[0] // 150), int(p[1] // 150)) < .4 and len(shops.query(shapely.Point(p).buffer(30))) and items_ground.name(p) != "path" and (hit := F.at(p, 9, lambda f: f[8] > 2.5 and f[0]["use"] not in ("house", "flats"))):
                    if put("tree_grate", p, None, np.arctan2(*hit[0][4]), key, "sidewalk_flat", (int(rnd("gl", int(p[0] // 150), int(p[1] // 150)) * 3) + .5) / 3, .003):
                        P.block(p, .7)
        for r in D.get("utility_pole", ()):      # paper on poles of wood: much of it where there are shops
            p = np.array([r[0] + i * 256, r[2] + j * 256])
            key = ("paper", round(p[0], 1), round(p[1], 1))
            if "pole_flyers" in P.cat and rnd("is", *key) < .22 + .2 * len(shops.query(shapely.Point(p).buffer(40))) and (hit := F.at(p, 12)):
                put("pole_flyers", p, None, np.arctan2(*-hit[0][4]) + (rnd("h", *key) - .5) * 1.2, key, "paper", up=.0)
        for k in ("sign_post", "meter", "utility_pole"):
            for r in D.get(k, ()):
                p = np.array([r[0] + i * 256, r[2] + j * 256])
                key = ("post", round(p[0], 1), round(p[1], 1))
                if k == "sign_post" and rnd("white", *key) < .012 and "ghost_bike" in P.cat:      # somebody died here on a bicycle
                    hit = F.at(p, 12, lambda f: f[8] > 2.7)
                    if hit:
                        out, u = hit[0][4], hit[0][3]
                        put("ghost_bike", p - out * .26, None, float(np.arctan2(-u[1], u[0])), (*key, "white"), "locked bikes")
                if rnd("is", *key) > .05 or rnd("shops", *key) > .15 + .25 * len(shops.query(shapely.Point(p).buffer(30))):
                    continue
                hit = F.at(p, 9, lambda f: f[8] > 2.7)
                if hit:
                    (_, _, a, u, out, _, _, _, d, _), _ = hit
                    c = p - out * .26 + u * (rnd("al", *key) - .5) * .5
                    if P.free(c - out * .3 + u * .7, .2) and P.free(c - out * .3 - u * .7, .2):
                        put("bike_remains" if "bike_remains" in P.cat and rnd("left", *key) < .1 else "bicycle", c, None, float(np.arctan2(-u[1], u[0])) + (np.pi if rnd("way", *key) < .5 else 0), key, "locked bikes")
    return n
