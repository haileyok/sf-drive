"""What stands on wheels for days: food trucks at the kerb and on parking lots, cars under a cover, trailers, caravans, semi-trailers in the streets of the workshops, machines on closed lots.

items_sites.py calls `kerb(P, runs, rooms)` with what is left of the free stretches of the parking lane, and `lots(P, near)` after the bays are laid out.
A recipe's +x is (-cos h, sin h) in the map, its front (sin h, cos h). A food truck's nose is at +x, its hatch on the front, towards the kerb; the nose or tongue of all else is at -x.
"""
import json
import pickle

import numpy as np
import shapely

from common import WORK
from streets_base import ground as on_ground
from streets_base import rnd
from streets_data import right_of

HALF = {"food_truck": (3.6, 1.15), "car_cover": (2.3, .9), "cargo_trailer": (1.9, .95), "utility_trailer": (1.7, .85), "boat_trailer": (2.6, .9), "camper": (2.2, .95)}      # half length and width of its foot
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


def kerb(P, runs, rooms):
    """runs: free_kerb() of items_sites.py, without those that are taken."""
    n = dict(food=0, semi=0, home=0)
    trucks, semis = [], []
    zone = works()
    looks = P.cat["food_truck"]["looks"] if "food_truck" in P.cat else 0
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
        if rnd("home", *key) < .28:                                                    # what somebody left there weeks ago
            k = picks(key, KERB)
            p = c - r["out"] * (r["kerb"] - HALF[k][1] - .22) + go * (r["L"] / 2 - HALF[k][0] - .9) * (2 * rnd("hu", *key) - 1)
            n["home"] += rest(P, k, p, go, key, "left at the kerb")
    return n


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
                    what = picks(k, (("shipping_container", 5), ("scissor_lift", 2), ("boom_lift", 1.5), ("forklift", 1), ("ibc_tote", 1), ("cargo_trailer", 1), ("oil_drums", 1), ("k_rail", 2)))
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
