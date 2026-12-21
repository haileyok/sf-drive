"""What comes and goes with the day: boxes that a removal firm has set down, racks for bicycles where a car stood, castles of air and stages in the parks, carts with something hot, cabins that sell trips."""
import pickle

import numpy as np
import shapely

import items_ground
from items_city import broad, kerb_side
from common import WORK, ll_to_xz
from items_rnd import rnd

# along the water, where people come for the boats: from, to in lat/lon, metres from one cabin to the next
PIERS = (((37.79520, -122.39420), (37.80790, -122.41600), 110), ((37.79370, -122.39250), (37.78200, -122.38850), 130))
BOATS = "ticket_booth souvenir_cart caricature_stand hotdog_cart jewelry_table ticket_booth candy_cart bucket_drums souvenir_cart"
CARTS = "hotdog_cart hotdog_cart candy_cart corn_cart fruit_cart souvenir_cart caricature_stand"


def look_of(P, kind, there, p, key, far):
    """A look that nobody shows within `far` metres."""
    m = P.cat[kind]["looks"]
    l = sorted(range(m), key=lambda i: rnd("fl", *key, i))
    k = next((i for i in l if not any(q == i and np.hypot(*(p - c)) < far for c, q in there)), l[0])
    there.append((np.asarray(p), k))
    return (k + .5) / m


def kerbs(P, runs, rooms, Scene):
    n, pods, racks = dict(pods=0, racks=0), [], []
    for r in sorted(runs, key=lambda r: rnd("fr", *r["key"])):
        key, c = ("fair", *r["key"]), r["c"]
        g = (int(c[0] // 24), int(c[1] // 24))
        shops = sum(len(rooms.get((g[0] + i, g[1] + j), ())) for i in range(-2, 3) for j in range(-2, 3))
        S = Scene(P, c, r["out"], key, "kerb")
        if shops <= 2 and rnd("pod", *key) < .11 and r["L"] > 7 and not any(np.hypot(*(c - q)) < 240 for q, _ in pods):
            look = look_of(P, "storage_pod", pods, c, key, 900)
            deep = (2.13, 2.35, 1.52, 2.35)[int(look * 4)]
            n["pod tries"] = n.get("pod tries", 0) + 1
            n["too deep"] = n.get("too deep", 0) + (deep >= r["kerb"] + r["road"] + .1)
            if deep < r["kerb"] + r["road"] + .1 and S.put("storage_pod", 0, deep / 2 + .16 - r["kerb"], np.pi if rnd("pt", *key) < .5 else 0, look, jitter=.015):
                n["pods"] += 1
                for i, u in enumerate((-1, 1)):
                    S.put("traffic_cone", u * ((1.25, 2.5, 1.1, 1.9)[int(look * 4)] + .55), deep + .05 - r["kerb"], clear=False)
            else:
                pods.pop()
        elif shops >= 4 and rnd("rack", *key) < .14 and not any(np.hypot(*(c - q)) < 260 for q, _ in racks):
            look = look_of(P, "bike_corral", racks, c, key, 700)
            v = .98 - r["kerb"]
            if S.put("bike_corral", 0, v, 0, look, jitter=.01):
                n["racks"] += 1
                q = (5, 6, 5)[int(look * 3)]
                L = (4.6, 5.0, 4.4)[int(look * 3)]
                for i in range(q):
                    if rnd("bi", *key, i) < .52:                                           # locked to a hoop, some the other way round
                        S.put("bicycle", (-L / 2 + .55 + i * (L - 1.1) / (q - 1)) + .26, v + .05 * (rnd("bv", *key, i) - .5), np.pi / 2 + (np.pi if rnd("bt", *key, i) < .5 else 0) - (.55 if look * 3 // 1 == 1 else 0), rnd("bl", *key, i), clear=False, jitter=.04)
            else:
                racks.pop()
    return n


def greens(P, inside, Scene):
    """Parks and squares: a birthday, music, dogs at work, something to eat beside the path."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n, there = {}, {}
    for g, t in sorted(areas, key=lambda q: q[1]["osm"]):
        dogs = t.get("leisure") == "dog_park" or t.get("dog") in ("yes", "unleashed") and t.get("leisure") in ("park", "pitch")
        square = t.get("place") == "square" or t.get("highway") == "pedestrian" and g.area > 1200
        if not (t.get("leisure") in ("park", "common", "dog_park") or t.get("landuse") == "recreation_ground" or square) or g.area < (1200 if square or dogs else 6000) or t.get("access") == "private" \
                or t.get("name") in ("Twin Peaks", "Corona Heights Park", "Bernal Heights Park", "Glen Canyon Park"):
            continue
        shapely.prepare(g)
        x0, z0, x1, z1 = g.bounds
        lawn, hard = (lambda p, r: P.on("grass", p) and broad(p, r, ("lawn", "park"))), (lambda p, r: broad(p, r, ("path", "paved", "sidewalk")))
        for what, per, most, room, on, least in (("bounce_house", 90000, 2, 3.1, lawn, 9000), ("small_stage", 150000, 1, 3.6, lawn, 30000), ("small_stage", 9000, 1, 3.6, hard, 2500), ("agility_set", 6000 if dogs else 1e9, 3, 2.1, lawn, 0), (CARTS, 11000 if square else 26000, 4, 1.35, hard, 2500)):
            many = min(most, g.area / per) if g.area > least else 0
            for i in range(int(many) + (rnd("fm", what, t["osm"]) < many % 1)):
                key = ("fair", what[:6], t["osm"], i)
                kind = what.split()[int(rnd("fk", *key) * len(what.split()))]
                for q in range(90):
                    p = np.array([x0 + (x1 - x0) * rnd("x", *key, q), z0 + (z1 - z0) * rnd("z", *key, q)])
                    if not inside(p) or not shapely.contains_xy(g, *p) or not P.free(p, room) or not on(p, room) or any(np.hypot(*(p - c)) < (60 if what == CARTS else 25) for c, _ in there.get(what, [])):
                        continue
                    a = 6.28 * rnd("h", *key)
                    if kind == "agility_set":
                        look = (i % 3 + .5) / 3
                    else:
                        look = look_of(P, kind, there.setdefault(kind, []), p, key, 600)
                    if Scene(P, p, (np.sin(a), np.cos(a)), key, "park").put(kind, 0, 0, 0, look):
                        there.setdefault(what, []).append((p, 0))
                        n[kind] = n.get(kind, 0) + 1
                        break
    return n


def piers(P, inside):
    n, there, j = {}, {}, 0
    kinds = BOATS.split()
    for i, (a, b, step) in enumerate(PIERS):
        a, b = (np.array(ll_to_xz(lo, la), float).ravel()[:2] for la, lo in (a, b))
        L = np.hypot(*(b - a))
        u = (b - a) / L
        v = np.array([u[1], -u[0]])
        for m in range(max(1, int(L / step))):
            key = ("tickets", i, m)
            c, j = a + u * step * (m + .2 + .6 * rnd("s", *key)), j + 1
            if not inside(c):
                continue
            kind = kinds[j % len(kinds)]
            r = 1.35 if kind in ("ticket_booth", "souvenir_cart", "hotdog_cart") else 1.1
            for q in range(44):
                p = c + u * 3 * (q // 2) * (-1) ** (q // 4) + v * (1 if (q + (rnd("side", *key) < .5)) % 2 else -1) * 15
                at = next((at for back in (1.7, 2.2, 2.8, 3.6, 4.6, 6) if (at := kerb_side(p, back, 10)) and P.free(at[0], r) and broad(at[0], r) and items_ground.name(at[0] - at[1] * (r + 1.5)) in ("sidewalk", "paved")), None)
                if at and P.put(kind, at[0], None, float(np.arctan2(*(-at[1]))), key, "waterfront", look_of(P, kind, there.setdefault(kind, []), at[0], key, 900)):
                    P.block(at[0], r + .1)
                    n[kind] = n.get(kind, 0) + 1
                    break
    return n


def run(P, near, runs, rooms, Scene):
    if "storage_pod" not in P.cat:
        return 0
    inside = lambda p: not near or np.hypot(p[0] - near[0], p[1] - near[1]) < near[2]  # noqa: E731
    return dict(kerbs=kerbs(P, [r for r in runs if P.free(r["c"], 1.2) and P.free(r["c"] + r["go"] * 1.8, 1.0) and P.free(r["c"] - r["go"] * 1.8, 1.0)], rooms, Scene), greens=greens(P, inside, Scene), tickets=piers(P, inside))
