"""What stands on wheels: food trucks at the kerb and on parking lots, cars under a cover, trailers, caravans, semi-trailers in the streets of the workshops, machines on closed lots, and the lorries of those who
work here: movers, builders, the city's own, fire engines before their stations, ambulances at hospitals; school buses at schools, open double-deckers and rows of three-wheelers at the sights, coaches of commuters, buses that
bring a library, a doctor or showers.

items_sites.py calls `kerb(P, runs, rooms)` with what is left of the free stretches of the parking lane, and `lots(P, near)` after the bays are laid out.
A recipe's +x is (-cos h, sin h) in the map, its front (sin h, cos h). A food truck's nose is at +x, its hatch on the front, towards the kerb; the nose or tongue of all else is at -x.
"""
import json
import pickle

import numpy as np
import shapely

from common import WORK
from items_rnd import rnd
from streets_base import ground as on_ground
from streets_data import right_of

HALF = {"food_truck": (3.6, 1.15), "car_cover": (2.3, .9), "cargo_trailer": (1.9, .95), "utility_trailer": (1.7, .85), "boat_trailer": (2.6, .9), "camper": (2.2, .95)}      # half length and width of its foot
# the lorries at the kerb by what is around: (kind, or kind:looks, how often)
LORRIES = dict(
    shops=(("box_truck", 9), ("refuse_truck", 1.2), ("armored_truck", 1.1), ("bucket_truck:0,2,3", .8), ("tank_truck:2", .7), ("tow_truck", .8), ("parking_cart:0,1,3", 1.6), ("flat_truck:3,4,5", .7), ("ambulance", .3), ("sweeper_truck", .3),
           ("shuttle_coach:0,1,2", .8), ("shuttle_coach:3", .5), ("service_bus", 1.8), ("pump_truck", .2), ("mobile_crane:0,1", .3)),
    homes=(("box_truck:0,2,4,6", 4), ("flat_truck", 2.6), ("dump_truck:0,2,3,4", 1.3), ("bucket_truck", 1.5), ("refuse_truck", 1.2), ("tow_truck", .7), ("tank_truck:0,1", .5), ("parking_cart", .9), ("mixer_truck", .4), ("sweeper_truck", .35), ("ambulance", .2),
           ("shuttle_coach:0,1,2", .7), ("service_bus:0,1,2,4", 1.3), ("school_bus:3", .25), ("school_bus:1", .3), ("backhoe:0,2", .5), ("pump_truck", .35)),
    works=(("box_truck", 4), ("flat_truck", 2), ("dump_truck", 2.5), ("mixer_truck", 1.6), ("tank_truck", 1), ("refuse_truck", 1), ("tow_truck", 1), ("bucket_truck", .6), ("school_bus", 1.6), ("shuttle_coach:0,1,2", 1.2),
           ("tour_bus", .6), ("mobile_crane:0,1", .8), ("pump_truck", .6), ("backhoe", .8), ("asphalt_paver", .4)),
    site=(("dump_truck", 4), ("flat_truck:0,3,4", 3), ("mixer_truck", 3), ("tank_truck:0", .6), ("backhoe", 1.8), ("mobile_crane:0,1", 1.6), ("pump_truck", 1.8), ("asphalt_paver", .8)))
CHANCE = dict(shops=.24, homes=.13, works=.30, site=.60)
# where those go who came to look: x, z, how many open buses, how many rows of three-wheelers
SIGHTS = ((-69, 3312, 2, 3), (430, 3400, 1, 2), (-560, 3090, 1, 2), (1940, 1900, 1, 0), (746, 1083, 1, 1), (905, 1370, 1, 0), (830, 2150, 1, 1), (-1560, -230, 1, 1), (-2790, 2716, 1, 1), (-252, 2643, 0, 1), (882, 2640, 0, 1),
          (-2690, -930, 1, 1), (-1690, -1800, 1, 0), (-4560, -850, 1, 1), (-5180, 3200, 1, 1), (150, 240, 1, 0), (-2679, -2607, 1, 1), (353, 1838, 0, 1), (1330, 860, 1, 0), (-8290, -1000, 0, 1), (-1190, 760, 1, 0))
# what the catalogue only knows for a whole kind: how far each look of a service_bus stands out over the walk, how wide a crane is that has its feet drawn in
OVER, WIDE = (1.15, 2.15, 0, .65, .85), {"mobile_crane": 1.52}
CONES = {"backhoe", "mobile_crane", "pump_truck", "asphalt_paver", "dump_truck", "flat_truck", "bucket_truck", "mixer_truck", "tank_truck", "tow_truck"}
KERB = (("car_cover", .60), ("camper", .13), ("cargo_trailer", .11), ("utility_trailer", .09), ("boat_trailer", .07))


def heading(kind, nose):
    f = right_of(nose) if kind == "food_truck" else -right_of(nose)
    return float(np.arctan2(*f))


def rest(P, kind, p, nose, key, place, look=None, half=None, steep=.075):
    """On its wheels: it leans with the road. Nothing where the road is uneven or steep."""
    if kind not in P.cat:
        return False
    p, nose = np.asarray(p, float), np.asarray(nose, float)
    a, b = half or HALF[kind]
    r = right_of(nose)
    q = [p + nose * (s * a) + r * (t * b) for s in (-1, 1) for t in (-1, 1)]
    if not all(P.free(p + nose * e, b * .8) for e in np.linspace(-a + b * .8, a - b * .8, max(2, int(a * 2 / 1.2)))):
        return False
    h = on_ground([*q, p])
    along, across = (h[2] + h[3] - h[0] - h[1]) / (4 * a), (h[1] + h[3] - h[0] - h[2]) / (4 * b)
    if abs(h[0] + h[3] - h[1] - h[2]) > .12 or abs(h[4] - h[:4].mean()) > .06 or abs(along) > steep or abs(across) > .06:
        return False
    if not P.put(kind, p, float(h[:4].mean()), heading(kind, nose), key, place, look if look is None else (look + .5) / P.cat[kind]["looks"], 0, nose * along + r * across):
        return False
    for e in np.linspace(-a, a, max(3, int(a * 2 / 1.2))):
        P.block(p + nose * e, b + .1)
    return True


def picks(key, table):
    t = rnd("kind", *key) * sum(w for _, w in table)
    for k, w in table:
        t -= w
        if t < 0:
            return k
    return table[-1][0]


def works():
    """Where the city keeps its workshops: land for industry and railways, and 180 m round it."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    return shapely.union_all([g.buffer(180) for g, t in areas if t.get("landuse") in ("industrial", "railway", "depot") and g.area > 3000])


class Lorries:
    """Puts them at the kerb: none like it (the same look) within 700 m, none of its kind within 330 m, or 150 m for the vans of the trades."""

    def __init__(self, P):
        self.P, self.there, self.n = P, [], {}
        _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
        self.sites = shapely.union_all([g.buffer(70) for g, t in areas if t.get("landuse") == "construction" and g.area > 220])

    def put(self, r, what, key, place="lorries", apart=True):
        P, (kind, _, some) = self.P, what.partition(":")
        if kind not in P.cat:
            return False
        c, C = r["c"], P.cat[kind]
        some = [int(e) for e in some.split(",")] if some else list(range(C["looks"]))
        some.sort(key=lambda m: rnd("ll", *key, m))
        near = [(k, m, np.hypot(*(c - q))) for k, m, q in self.there]
        if apart and any(k == kind and d < (150 if kind == "box_truck" else 330) for k, _, d in near):
            return False
        for m in some:
            a = C["half"][m]
            if 2 * a + 1.5 > r["L"] or any(k == kind and i == m and d < 700 for k, i, d in near):
                continue
            street = WIDE.get(kind, C["max"][2])
            wide = min(1.32, street - .07)                                        # its side is 8 cm from the kerb, a mirror hangs over the walk
            if wide + street - r["kerb"] > r["road"] + .55:                       # what stands out into the lane beside it
                continue
            if any(np.hypot(*(c - q)) < r["L"] / 2 + 9 and abs((q - c) @ r["go"]) < a + 14 for q in getattr(P, "halts", ())):      # where buses halt
                continue
            p = c - r["out"] * (r["kerb"] - wide) + r["go"] * (r["L"] / 2 - a - .7) * (2 * rnd("lu", *key) - 1) * .8
            over = OVER[m] if kind == "service_bus" else 0                             # steps, an awning, a flap over the walk: only where nothing stands
            walk = [p + r["go"] * e - r["out"] * (wide + max(.5, over / 2)) for e in np.linspace(-a + 1.2, a - 1.2, 6)] if over > .3 else []
            if not all(P.free(q, max(.45, over / 2 - .1)) for q in walk):
                continue
            if not rest(P, kind, p, r["go"], key, place, m, (a, wide - .12), .07):
                continue
            for q in walk:
                P.block(q, max(.45, over / 2))
            self.there.append((kind, m, c))
            self.n[kind] = self.n.get(kind, 0) + 1
            if kind in CONES and rnd("lc", *key) < .55:
                for i in range(3):
                    P.put("traffic_cone", p - r["go"] * (a + 1.0 + 1.1 * i) + r["out"] * (.95 - .55 * i), None, 0.0, (*key, "c", i), "street_work", 1)
            return True
        return False

    def calls(self, runs):
        """Fire engines before their stations, ambulances at hospitals, school buses at schools. Returns the runs that are left."""
        from buildings_data import osm
        taken = set()
        all_ = [(t.get("amenity") or t.get("building"), g) for t, g in ((q["tags"], q.get("geom", q.get("poly"))) for l in ("pois", "buildings") for q in osm()[l]) if g is not None and not g.is_empty]
        seen = []
        for sort, g in sorted(((t, g) for t, g in all_ if t in ("fire_station", "hospital")), key=lambda q: (-q[1].area, *np.round(q[1].centroid.coords[0], 1))):
            fire, p, size = sort == "fire_station", np.array(g.centroid.coords[0]), np.sqrt(g.area) / 2
            key = ("call", round(p[0]), round(p[1]))
            if any(np.hypot(*(p - q)) < 90 for q in seen):                             # drawn as a house and as a point
                continue
            seen.append(p)
            l = sorted((float(np.hypot(*(r["c"] - p))), i) for i, r in enumerate(runs) if i not in taken and np.hypot(*(r["c"] - p)) < size + (75 if fire else 95))
            got = 0
            for d, i in l:
                if got < (1 if fire else 2) and self.put(runs[i], "fire_engine" if fire else "ambulance", (*key, i), apart=False):
                    taken.add(i)
                    got += 1
        seen = []
        for g in sorted((g for t, g in all_ if t == "school" and g.area > 900), key=lambda g: (-g.area, *np.round(g.centroid.coords[0], 1))):
            p, size = np.array(g.centroid.coords[0]), np.sqrt(g.area) / 2
            key = ("school", round(p[0]), round(p[1]))
            if any(np.hypot(*(p - q)) < 150 for q in seen) or rnd("bus", *key) > .62:
                continue
            seen.append(p)
            look = ("school_bus:0,2", "school_bus:0,2", "school_bus:1")[int(3 * rnd("bl", *key))]
            for d, i in sorted((float(np.hypot(*(r["c"] - p))), i) for i, r in enumerate(runs) if i not in taken and np.hypot(*(r["c"] - p)) < size + 70):
                if self.put(runs[i], look, (*key, i), "school buses", apart=False):
                    taken.add(i)
                    break
        return [r for i, r in enumerate(runs) if i not in taken]

    def visitors(self, runs):
        """Open buses and rows of three-wheelers at the sights. Returns the runs that are left."""
        P, taken = self.P, set()
        for x, z, buses, rows_ in SIGHTS:
            l = [i for _, i in sorted((float(np.hypot(*(r["c"] - (x, z)))), i) for i, r in enumerate(runs) if i not in taken and np.hypot(*(r["c"] - (x, z))) < 210)]
            for i in l:
                if buses and self.put(runs[i], "tour_bus", ("tour", x, z, i), "for visitors", apart=False):
                    taken.add(i)
                    buses -= 1
            for i in l:
                r = runs[i]
                if not rows_ or i in taken or r["L"] < 9 or "scoot_car" not in P.cat:
                    continue
                key = ("scoot", x, z, i)
                m, k, got = int(5 * rnd("sl", *key)), int(min(5, (r["L"] - 1.2) // 2.95)), 0
                for j in range(k):
                    p = r["c"] - r["out"] * (r["kerb"] - .82) + r["go"] * ((j - (k - 1) / 2) * 2.95 + .2 * (rnd("so", *key, j) - .5))
                    got += rest(P, "scoot_car", p, r["go"], (*key, j), "for visitors", (m, m, 3 if m == 0 else m, (m + 1) % 5, m)[j], (1.25, .62), .07)
                if got:
                    taken.add(i)
                    rows_ -= 1
                    self.n["scoot_car"] = self.n.get("scoot_car", 0) + got
        return [r for i, r in enumerate(runs) if i not in taken]


def kerb(P, runs, rooms):
    """runs: free_kerb() of items_sites.py, without those that are taken."""
    n = dict(food=0, semi=0, home=0)
    trucks, semis = [], []
    zone = works()
    looks = P.cat["food_truck"]["looks"] if "food_truck" in P.cat else 0
    lorries = P.lorries = Lorries(P)
    runs = lorries.visitors(lorries.calls(runs))
    for r in sorted(runs, key=lambda r: rnd("wh", *r["key"])):
        key, go, c = ("wheels", *r["key"]), r["go"], r["c"]
        right = float(-r["out"] @ right_of(go)) > .9                                  # the kerb is on the right of the traffic
        g = (int(c[0] // 24), int(c[1] // 24))
        shops = sum(len(rooms.get((g[0] + i, g[1] + j), ())) for i in range(-2, 3) for j in range(-2, 3))
        # lunch, where people work and shop
        if looks and right and r["L"] > 9.2 and shops >= 7 and len(trucks) < 42 and rnd("food", *key) < .5 and not any(np.hypot(*(c - q)) < 360 for q, _ in trucks):
            near = {m for q, m in trucks if np.hypot(*(c - q)) < 900}
            m = next((m for m in ((int(looks * rnd("fl", *key)) + e) % looks for e in range(looks)) if m not in near), int(looks * rnd("fl", *key)))
            p = c - r["out"] * (r["kerb"] - 1.27) + go * (r["L"] / 2 - 4.4) * (2 * rnd("fu", *key) - 1)
            if rest(P, "food_truck", p, go, key, "food trucks", m, steep=.05):
                trucks.append((c, m))
                n["food"] += 1
                w = p - r["out"] * (1.27 + .55)                                       # on the walk, for those who come along it
                P.put("sandwich_board", w + go * 4.3, None, float(np.arctan2(*go)), (*key, "b"), "sidewalk_shop") if P.free(w + go * 4.3, .4) else None
                if P.free(w - go * 3.6, .35):
                    P.put("traffic_cone", p - go * 4.2 + r["out"] * .7, None, 0.0, (*key, "c"), "food trucks")
                continue
        if r["L"] > 10 and rnd("semi", *key) < .5 and zone.contains(shapely.Point(c)):
            long = r["L"] > 15.4
            m = [1, 2, 3, 4][int(4 * rnd("sm", *key))] if long else [0, 5][int(2 * rnd("sm", *key))]
            a = [4.3, 6.85, 6.1, 6.1, 6.2, 4.3][m]
            if not any(np.hypot(*(c - q)) < 70 for q in semis) and rest(P, "semi_trailer", c - r["out"] * (r["kerb"] - 1.38), go, key, "semi trailers", m, (a, 1.2), .045):
                semis.append(c)
                n["semi"] += 1
                continue
        what = "site" if lorries.sites.contains(shapely.Point(c)) else "works" if zone.contains(shapely.Point(c)) else "shops" if shops >= 5 else "homes"
        if rnd("lorry", *key) < CHANCE[what] and lorries.put(r, picks((*key, "lk"), LORRIES[what]), (*key, "l")):
            continue
        if rnd("home", *key) < .28:                                                    # what somebody left there weeks ago
            k = picks(key, KERB)
            p = c - r["out"] * (r["kerb"] - HALF[k][1] - .22) + go * (r["L"] / 2 - HALF[k][0] - .9) * (2 * rnd("hu", *key) - 1)
            n["home"] += rest(P, k, p, go, key, "left at the kerb")
    return n | lorries.n


def rows(l):
    """Neighbouring free bays of a lot: lists of indices."""
    out, run = [], []
    for i, b in enumerate(l["bays"]):
        ok = b[6] >= l["full"]
        if run and (not ok or b[5] != l["bays"][run[-1]][5] or np.hypot(b[0] - l["bays"][run[-1]][0], b[1] - l["bays"][run[-1]][1]) > b[3] * 1.35):
            out.append(run)
            run = []
        if ok:
            run.append(i)
    return [r for r in [*out, run] if r]


def lots(P, near):
    """On bays without a car: food trucks side by side on a few big lots, covered cars and trailers on others, containers and machines on lots that are closed."""
    n = dict(food=0, left=0, yard=0)
    f = WORK / "lots.json"
    all_ = json.loads(f.read_text()) if f.exists() else []
    parks = []
    for l in sorted(all_, key=lambda l: rnd("lotw", l["osm"], l["part"])):
        key, B = ("lotw", l["osm"], l["part"]), l["bays"]
        c = np.array(B[0][:2])
        if near and np.hypot(*(c - near[:2])) > near[2] + 60:
            continue
        free = rows(l)
        if l["full"] == 0 and len(B) > 20:                                            # closed: somebody stores things here
            for r in free:
                for i in range(0, len(r) - 2, 3):
                    k = (*key, "y", r[i])
                    if rnd("yes", *k) > .45:
                        continue
                    b = B[r[i + 1]]
                    p, fr = np.array(b[:2]), np.array([np.sin(b[2]), np.cos(b[2])])
                    what = picks(k, (("shipping_container", 5), ("scissor_lift", 2), ("boom_lift", 1.5), ("forklift", 1), ("ibc_tote", 1), ("cargo_trailer", 1), ("oil_drums", 1), ("k_rail", 2), ("backhoe", 1.2), ("asphalt_paver", .4)))
                    c_ = P.cat.get(what)
                    if c_ and P.free(p, 1.2) and P.put(what, p, None, float(np.arctan2(*-fr)) + (rnd("tu", *k) - .5) * .1, k, "parking_lot"):
                        for e in np.linspace(c_["min"][0], c_["max"][0], 5):
                            P.block(p + np.array([fr[1], -fr[0]]) * e, 1.2)
                        n["yard"] += 1
            continue
        big = [r for r in free if len(r) >= 3]
        if len(B) >= 45 and l["access"] != "customers" and len(big) >= 3 and len(parks) < 6 and not any(np.hypot(*(c - q)) < 700 for q in parks):
            m0, put = int(8 * rnd("m0", *key)), 0
            for r in big:
                for i in range(0, len(r) - 2, 3):
                    b = B[r[i + 1]]
                    fr = np.array([np.sin(b[2]), np.cos(b[2])])
                    p = np.array(b[:2]) + fr * (b[4] / 2 - 1.55)
                    if put < 6 and rest(P, "food_truck", p, right_of(fr), (*key, "f", put), "food trucks", (m0 + put * 3) % 8, steep=.04):
                        put += 1
                        for e, k in ((-1.3, "sandwich_board"), (3.1, "bin_black")):
                            P.put(k, np.array(b[:2]) - fr * (b[4] / 2 - 1.2) + right_of(fr) * e, None, float(np.arctan2(*-fr)), (*key, k, put), "food trucks")
            if put >= 2:
                parks.append(c)
                n["food"] += put
                left = 0
                for r in free:                                                         # tables on the bays beside them
                    for i in r:
                        b = B[i]
                        p = np.array(b[:2])
                        if left < put * 3 and any(np.hypot(*(p - np.array(q[:2]))) < 16 for q in (B[x] for y in big for x in y)) and P.free(p, 1.1) and rnd("tb", *key, i) < .6:
                            for s in (-1.35, 1.35):
                                if P.put("picnic_table", p + np.array([np.sin(b[2]), np.cos(b[2])]) * s, None, b[2] + np.pi / 2, (*key, "t", i, s), "food trucks", rnd("tl", *key)):
                                    left += 1
                            P.block(p, 1.3)
                continue
        for r in free:
            for i in r:
                k, b = (*key, "l", i), B[i]
                if rnd("left", *k) < (.035 if l["access"] in ("private", "permit") else .010):
                    fr = np.array([np.sin(b[2]), np.cos(b[2])])
                    n["left"] += rest(P, picks(k, (("car_cover", 6), ("cargo_trailer", 2), ("utility_trailer", 1), ("boat_trailer", 1), ("camper", 1.5))), np.array(b[:2]), fr * (1 if rnd("bk", *k) < .7 else -1), k, "parking_lot")
    return n
