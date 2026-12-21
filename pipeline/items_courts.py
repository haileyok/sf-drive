"""Playgrounds, playing fields, dog runs, parking bays, petrol stations and works of art: what stands where the map knows of such a place (docs/ITEMS.md).

items_place.py calls `courts(P, near)` right after the building sites. A playground gets one large thing, then smaller ones as long as there is room to run around
them; courts get their hoops, nets and goals where the lines are, and one fence around courts that lie side by side. The lines are the ground's matter.
"""
import json
import pickle

import numpy as np
import shapely

import items_ground
from items_windows import street
from common import OUT, WORK
from items_rnd import rnd
from streets_base import ground as on_ground
from streets_base import masks

OPEN = {"path", "paved", "park", "lawn", "soil", "bed", "median", "asphalt"}
MAIN = "play_tower play_tower play_tower rope_pyramid climbing_dome".split()
MORE = "park_swing spring_rider spinner monkey_bars seesaw climbing_dome balance_posts play_panel sand_box spring_rider spring_rider".split()


def frame(g):
    """Middle, the long axis as a unit vector, half the length, half the width of the smallest rectangle around g."""
    q = np.array(g.minimum_rotated_rectangle.exterior.coords)
    a, b = q[1] - q[0], q[2] - q[1]
    A, B = np.hypot(*a), np.hypot(*b)
    return q[:4].mean(0), (a / A if A >= B else b / B), max(A, B) / 2, min(A, B) / 2


def put(P, kind, p, out, key, look=None, size=None, clear=0.0, place="playground"):
    """One thing with its front towards `out`; clear: room it needs around its foot."""
    c = P.cat.get(kind)
    if not c:
        return 0
    if clear and not P.free(p, clear):
        return 0
    look = None if look is None else (look + .5) / c["looks"]
    if not P.put(kind, np.asarray(p, float), None, float(np.arctan2(*out)), key, place, look, size=size):
        return 0
    if clear:
        P.block(p, clear)
    return 1


def fence(P, line, look, key, gate=0, skip=lambda p: False, odd=None):
    """Wire fence along a closed ring; `gate`: so many metres stay open once, at the side nearest to a way in; odd: a look for one piece in nine."""
    q, n, at = np.array(line.simplify(.4).coords), 0, 0.0
    way = rnd("gate", *key) * line.length
    for a, b in zip(q, q[1:]):
        L = np.hypot(*(b - a))
        if L < 1.8:
            at += L
            continue
        u, k = (b - a) / L, max(1, round(L / 3))
        for i in range(k):
            m = a + (b - a) * (i + .5) / k
            s = at + L * (i + .5) / k
            if gate and abs(s - way) < gate or skip(m) or items_ground.name(m) not in OPEN or masks().curb(*m) > -.25 or masks().in_building(*m):
                continue
            what = odd if odd is not None and rnd("odd", *key, round(s)) < .11 else look
            c = P.cat["court_fence"]
            n += P.put("court_fence", m, None, float(np.arctan2(-u[1], u[0])), (*key, round(s, 1)), "playground", (what + .5) / c["looks"], size=L / k / 3)
        for t in np.arange(0, L, .9):
            P.block(a + u * t, .3)
        at += L
    return n


def playground(P, g, key):
    n, inner = 0, g.buffer(-1.0)
    if inner.is_empty or inner.area < 12:
        return 0
    shapely.prepare(inner)
    x0, z0, x1, z1 = inner.bounds
    _, ax, _, _ = frame(g)
    want = [MAIN[int(rnd("main", *key) * len(MAIN))]] + sorted(MORE, key=lambda k: rnd("more", *key, k, MORE.index(k)))[:max(1, min(9, int(g.area / 38)))]
    if g.area > 700:
        want.insert(1, "play_tower")
    used, looks = set(), {}
    for i, kind in enumerate(want):
        c = P.cat.get(kind)
        if not c or kind in used and kind not in ("spring_rider", "play_tower"):
            continue
        a, b = c["size"][0] / 2, c["size"][2] / 2
        for q in range(26):
            k = (*key, i, q)
            p = np.array([x0 + (x1 - x0) * rnd("x", *k), z0 + (z1 - z0) * rnd("z", *k)])
            turn = int(4 * rnd("t", *k)) * np.pi / 2 + (rnd("tt", *k) - .5) * .3
            h = np.arctan2(*ax) + turn
            u, v = np.array([np.cos(h), -np.sin(h)]), np.array([np.sin(h), np.cos(h)])
            foot = [p + u * s * a + v * t * b for s in (-1, -.33, .33, 1) for t in (-1, 0, 1)]
            if not all(shapely.contains_xy(inner, *f) and items_ground.name(f) in OPEN for f in foot) or not all(P.free(f, .75) for f in foot):
                continue
            look = int(rnd("look", *key, kind) * c["looks"]) + looks.get(kind, 0)                # a second one of its kind looks different
            if put(P, kind, p, v, k, look % c["looks"]):
                n += 1
                looks[kind] = looks.get(kind, 0) + 1
                used.add(kind)
                for s in np.linspace(-1, 1, max(2, int(a / .5) + 1)):
                    for t in np.linspace(-1, 1, max(2, int(b / .5) + 1)):
                        P.block(p + u * s * a + v * t * b, .8)
                break
    ring = g.buffer(.15, join_style="mitre").exterior
    return n + (fence(P, ring, 5, (*key, "f"), 2.2) if rnd("fenced", *key) < .7 else 0)


def pitch(P, g, sport, key):
    """What stands on one field. Returns how many, and the piece of ground that a high fence should enclose (or None)."""
    c, ax, L, W = frame(g)
    ac = np.array([ax[1], -ax[0]])
    look = lambda k, n: int(rnd("look", *key, k) * n)  # noqa: E731
    rect = lambda a, b: shapely.Polygon([c + ax * s * (L + a) + ac * t * (W + b) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])  # noqa: E731
    n = 0
    if sport in ("basketball", "multi", "netball"):
        if L < 5:
            return 0, None
        hoop = look("hoop", 4)
        for e in ((1, -1) if L > 9 else (1,)):
            n += put(P, "court_hoop", c + ax * e * (L - 1.2), -ax * e, (*key, "hoop", e), hoop)
            P.block(c + ax * e * L, .5)
        if rnd("bench", *key) < .6:
            n += put(P, "bleachers", c + ac * (W + 1.1) + ax * (rnd("bu", *key) - .5) * L * .6, -ac, (*key, "bench"), 2, clear=1.0)
        return n, rect(1.3, 2.2) if rnd("fenced", *key) < .7 else None
    if sport in ("tennis", "pickleball"):
        n += put(P, "tennis_net", c, ax, (*key, "net"), 2 if W < 4.6 else look("net", 2))
        if W >= 4.6 and rnd("bench", *key) < .5:
            n += put(P, "bleachers", c + ac * (W + 1.6) + ax * 2.6, -ac, (*key, "bench"), 2, clear=1.0)
        return n, rect(4.5, 2.6) if W >= 4.6 else rect(2.2, 1.5)
    if sport in ("soccer", "futsal", "american_football;soccer", "soccer;american_football", "field_hockey"):
        what = 0 if L > 38 else 1 if L > 20 else 3 if L > 11 else 2
        for e in (1, -1):
            n += put(P, "soccer_goal", c + ax * e * (L - (.1 if L > 20 else .4)), -ax * e, (*key, "goal", e), what)
        if L > 20 and rnd("stand", *key) < .7:
            n += put(P, "bleachers", c + ac * (W + 2.2) + ax * 4 * (rnd("bu", *key) - .5), -ac, (*key, "stand"), int(2 * rnd("bl", *key)), clear=1.6)
        return n, rect(1.6, 1.2) if L < 20 else None
    if sport in ("baseball", "softball"):                                               # home plate is the corner that is closest to a right angle between long sides
        q = np.array(g.convex_hull.simplify(1.0).exterior.coords)[:-1]
        best = None
        for i in range(len(q)):
            a, b = q[i - 1] - q[i], q[(i + 1) % len(q)] - q[i]
            A, B = np.hypot(*a), np.hypot(*b)
            s = abs(a @ b / (A * B)) - .4 * min(A, B, 30) / 30
            if best is None or s < best[0]:
                best = (s, q[i], (a / A + b / B) / max(.1, np.hypot(*(a / A + b / B))))
        _, home, to = best
        n += put(P, "backstop", home + to * 1.0, to, (*key, "stop"), look("stop", 2))
        for e in (1, -1):
            s = np.array([to[1], -to[0]]) * e
            n += put(P, "bleachers", home + to * 7 + s * 8.5, -s, (*key, "bench", e), 2, clear=1.0)
            if g.area > 1800:                                                         # each team has its bench along the line to first and third base
                line, off = (to + s) / 2 ** .5, (s - to) / 2 ** .5
                n += put(P, "dugout", home + line * 17 + off * 4.4, -off, (*key, "dugout", e), look("dugout", 4), clear=1.5)
        if g.area > 1800:
            far = max(q, key=lambda p: (p - home) @ to)
            at = home + to * ((far - home) @ to + 1.2) + np.array([to[1], -to[0]]) * 9
            if items_ground.name(at) in items_ground.SOFT | {"path", "paved"} and masks().curb(*at) < -1:
                n += put(P, "scoreboard", at, -to, (*key, "score"), look("score", 4), clear=1.2)
        return n, None
    return 0, None


def courts(P, near):
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n, high = dict(play=0, field=0, fence=0), []
    here = lambda g: not near or np.hypot(*(np.array(g.representative_point().coords[0]) - near[:2])) < near[2] + 60  # noqa: E731
    fields = [(g, t) for g, t in areas if t.get("leisure") == "pitch" and here(g) and t.get("indoor") != "yes" and int(t.get("layer", 0) or 0) == 0 and not t.get("building")]
    for g, t in fields:
        got = [items_ground.name(p) for p in shapely.get_coordinates(g.buffer(-1))[::3]] if g.area > 30 else ["house"]
        if sum(x not in OPEN for x in got) > .15 * len(got):                             # on a roof, or the houses are where the field was
            continue
        k, area = pitch(P, g, t.get("sport", ""), ("pitch", t["osm"]))
        n["field"] += k
        if area is not None and k:
            high.append((area, t["osm"]))
    for g, t in areas:
        if t.get("leisure") == "playground" and here(g) and t.get("indoor") != "yes":
            for m, q in enumerate(shapely.get_parts(g)):
                n["play"] += playground(P, q, ("play", t["osm"], m))
        elif t.get("leisure") == "dog_park" and here(g) and g.area < 3000:
            for m, q in enumerate(shapely.get_parts(g.buffer(-.3))):
                n["fence"] += fence(P, q.exterior, 5, ("dogs", t["osm"], m), 1.4)
        elif t.get("leisure") == "bleachers" and here(g):
            c, ax, L, W = frame(g)
            if g.area < 400:
                n["field"] += put(P, "bleachers", c, np.array([ax[1], -ax[0]]), ("stand", t["osm"]), 0, clear=1.6)
    f = WORK / "play_edges.json"                                                       # where the edge round the soft ground is open (GROUND): nothing stands there
    for e in json.loads(f.read_text()) if f.exists() else ():
        P.block(np.array([e["x"], e["z"]]), .5 * e["w"] + .25)
    if high:                                                                           # courts side by side share one fence; none stands on a field
        inside = shapely.union_all([g.buffer(.2) for g, _ in fields])
        shapely.prepare(inside)
        for m, g in enumerate(shapely.get_parts(shapely.union_all([a for a, _ in high]).buffer(.6, join_style="mitre").buffer(-.6, join_style="mitre"))):
            key = ("cage", min(o for a, o in high if a.intersects(g)))
            style = [0, 0, 3, 4][int(rnd("style", *key) * 4)]
            n["fence"] += fence(P, g.exterior, style, key, 0, lambda p: shapely.contains_xy(inside, *p), {0: 1 if rnd("o", *key) < .5 else 2, 3: 4}.get(style))
    return n


def bays(P, near):
    """Parking lots, from WORK/lots.json (lots_layout.py): stops at the head of the bays, light, and at the way in a sign, a machine for the money, an arm."""
    f = WORK / "lots.json"
    n = dict(stops=0, lamps=0, gates=0)
    for l in json.loads(f.read_text()) if f.exists() else ():
        b, key = l["bays"], ("bays", l["osm"], l["part"])
        c = np.array(b[0][:2])
        if near and np.hypot(*(c - near[:2])) > near[2] + 60:
            continue
        look, stops = int(5 * rnd("sl", *key)), rnd("stops", *key) < .55 and l["full"] > 0
        for i, (x, z, h, w, d, row, taken) in enumerate(b):
            p, fr, r = np.array([x, z]), np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
            if stops and rnd("gone", *key, i) > .07 and P.free(p, .4):
                k = 3 if look in (0, 1) and rnd("broken", *key, i) < .06 else look
                n["stops"] += put(P, "wheel_stop", p + fr * (d / 2 - .55), -fr, (*key, "s", i), k, place="parking_lot")
            if len(b) > 13 and i % 9 == 4 and row == b[min(len(b) - 1, i + 1)][5]:
                n["lamps"] += put(P, "lot_lamp", p + fr * (d / 2 + .1) + r * w / 2, -fr, (*key, "l", i), int(3 * rnd("ll", *key)), clear=.35, place="parking_lot")
            if taken < l["full"]:                                                      # a car will stand here
                for t in (-1.5, 0, 1.5):
                    P.block(p + fr * t, 1.0)
        if not l["gate"]:
            continue
        g, inn = np.array(l["gate"][:2]), np.array(l["gate"][2:])
        s = np.array([inn[1], -inn[0]])                                                # to the right of who drives in
        private = l["access"] in ("private", "permit", "customers") or len(b) < 8
        n["gates"] += put(P, "lot_sign", g + inn * .5 + s * 3.5, -inn, (*key, "sign"), (3 if rnd("si", *key) < .6 else 4) if private else [0, 1, 2, 0, 1, 5][int(6 * rnd("si", *key))], clear=.4, place="parking_lot")
        if not private:
            if len(b) > 45 and rnd("booth", *key) < .4:
                n["gates"] += put(P, "lot_booth", g + inn * 3.2 - s * 4.0, -inn, (*key, "booth"), clear=1.0, place="parking_lot")
            n["gates"] += put(P, "pay_station", g + inn * 1.6 + s * 4.1, -s, (*key, "pay"), clear=.4, place="parking_lot")
        yard = all(items_ground.name(g + inn * 3 + s * e) in ("asphalt", "paved") for e in (-1.6, 0, 1.6))      # the gate of some lots is the middle of a street
        if yard and len(b) > 9 and rnd("arm", *key) < (.4 if private else .2):
            n["gates"] += put(P, "gate_arm", g + inn * 2.6 - s * 1.6, -inn, (*key, "arm"), 1 if rnd("up", *key) < .45 else 0, place="parking_lot")
        elif yard and rnd("bump", *key) < .3:
            n["gates"] += put(P, "speed_bump", g + inn * 3.0, -inn, (*key, "bump"), place="parking_lot")
        if rnd("pipes", *key) < .35:                                                   # where the water comes onto the lot
            n["gates"] += put(P, "backflow_cage", g + inn * (.9 + rnd("pi", *key)) - s * (4.6 + rnd("ps", *key)), -inn, (*key, "pipes"), clear=.7, place="parking_lot")
        for e in (-1, 1):
            if rnd("post", *key, e) < .55:
                n["gates"] += put(P, "pipe_bollard", g + inn * .4 + s * e * 3.0, -inn, (*key, "post", e), clear=.2, place="parking_lot")
    return n


def carts(P, near):
    """Lots of supermarkets: a pen for the carts on an empty bay, a few carts that nobody brought back, a row of them at the wall beside the door."""
    from buildings_attrs import shops
    f = WORK / "lots.json"
    lots = [l for l in json.loads(f.read_text()) if len(l["bays"]) >= 12] if f.exists() else []
    n, had = 0, set()
    rooms = [r for rows in json.loads((WORK / "shops.json").read_text()).values() for r in rows]
    for x, z, k, _ in shops():
        c = np.array([x, z])
        if k not in ("supermarket", "wholesale", "doityourself") or near and np.hypot(*(c - near[:2])) > near[2] + 60:
            continue
        d, i = min((min(np.hypot(b[0] - x, b[1] - z) for b in l["bays"]), i) for i, l in enumerate(lots))
        if d > 70 or i in had:
            continue
        had.add(i)
        l, key = lots[i], ("carts", lots[i]["osm"], lots[i]["part"])
        free = [b for b in l["bays"] if b[6] >= l["full"]]
        look = int(4 * rnd("cl", *key))
        for m, b in enumerate(sorted(free, key=lambda b: rnd("cb", *key, round(b[0]), round(b[1])))[:1 + len(l["bays"]) // 30]):
            p, fr = np.array(b[:2]), np.array([np.sin(b[2]), np.cos(b[2])])
            if put(P, "cart_corral", p + fr * .1, [fr[1], -fr[0]], (*key, "pen", m), look, clear=.9, place="parking_lot"):
                n += 1
                for q in (-1.6, 0, 1.6):
                    P.block(p + fr * q, 1.0)
        for m, b in enumerate(l["bays"][::11]):                                        # left between two cars
            if rnd("stray", *key, m) < .4:
                p, h = np.array(b[:2]), 6.28 * rnd("sh", *key, m)
                n += put(P, "shopping_cart", p + np.array([np.cos(b[2]), -np.sin(b[2])]) * b[3] / 2, [np.sin(h), np.cos(h)], (*key, "stray", m), 1 if rnd("st", *key, m) < .15 else [0, 3][look % 2], clear=.35, place="parking_lot")
        r = min(rooms, key=lambda r: np.hypot((r[2] + r[4]) / 2 - x, (r[3] + r[5]) / 2 - z))
        a, b = np.array(r[2:4]), np.array(r[4:6])
        if np.hypot(*((a + b) / 2 - c)) < 45 and np.hypot(*(b - a)) > 3:
            u = (b - a) / np.hypot(*(b - a))
            out = street(a, b)
            s = max(0, r[11]) + 2.9
            n += put(P, "cart_row", a + u * s + out * .5, out, (*key, "row"), look, clear=.5, place="parking_lot")
    return n


def roof_posts(ring):
    """The posts that building.ts (canopy) sets under a roof, in rows along its longest side, and the direction of the rows."""
    c = np.array(ring.exterior.coords)[:-1]
    d = np.roll(c, -1, 0) - c
    i = int(np.argmax(np.hypot(*d.T)))
    t = d[i] / np.hypot(*d[i])
    n = np.array([t[1], -t[0]])
    if ring.contains(shapely.Point(c[i] + d[i] / 2 + n * .05)):
        n = -n
    u, v = (c - c[i]) @ t, -(c - c[i]) @ n
    u0, lu, d1 = u.min(), np.ptp(u), v.max()
    e = min(1.8, lu * .18, d1 * .22)
    nu = max(1, int((lu - 2 * e) / 8 + .5))
    nd = 0 if d1 < 7 else max(1, int((d1 - 2 * e) / 8 + .5))
    at = lambda a, b: c[i] + t * a - n * b
    rows = [[at(u0 + e + (lu - 2 * e) * a / nu, e + (d1 - 2 * e) * b / nd if nd else d1 / 2) for a in range(nu + 1)] for b in range(nd + 1)]
    return [[p for p in r if ring.contains(shapely.Point(p))] for r in rows], t


def stations(P, near):
    """Petrol stations: the roofs are there already (buildings of the use `shed`); lamps and pumps under them, between the posts of the roof, the board with the prices at the street."""
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    roofs = []
    for f in (OUT / "buildings").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        for b in json.loads(f.read_text())["buildings"]:
            if b["use"] == "shed":
                roofs += [(shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + [i * 256, j * 256]).buffer(0), p["y0"]) for p in b["parts"]]
    tree, n = shapely.STRtree([r[0] for r in roofs]), 0
    done = set()
    for g, t in areas:
        if t.get("amenity") != "fuel" or near and np.hypot(*(np.array(g.representative_point().coords[0]) - near[:2])) > near[2] + 60:
            continue
        for i in tree.query(g, predicate="intersects"):
            roof, y0 = roofs[i]
            if i in done or roof.intersection(g).area < 30:
                continue
            done.add(i)
            key = ("fuel", t["osm"], int(i))
            c, ax, L, W = frame(roof)
            ac, firm = np.array([ax[1], -ax[0]]), int(3 * rnd("firm", t["osm"]))
            ground = float(np.mean(on_ground([c + ax * a * L * .7 for a in (-1, 0, 1)])))
            high = y0 - ground
            if not 3.2 < high < 6.5:
                continue
            pump = [0, 1, 2][firm]
            rows, along = roof_posts(roof)                                                # the roof stands on posts of its own (building.ts): the pumps go between them
            ac = np.array([along[1], -along[0]])
            for a, row in enumerate(rows):
                for p in row:
                    P.block(p, .5)
                for q in range(len(row) - 1):
                    if np.hypot(*(row[q + 1] - row[q])) < 3.4:
                        continue
                    p = (row[q] + row[q + 1]) / 2
                    n += put(P, "gas_pump", p, ac, (*key, "pump", a, q), 3 if rnd("off", *key, a, q) < .07 and firm == 0 else pump, clear=1.0, place="petrol")
                    if rnd("sq", *key, a, q) < .6:
                        n += put(P, "squeegee_stand", p + along * 1.35, ac, (*key, "sq", a, q), firm % 2, place="petrol")
                    for e in (-1.6, 1.6) if W > 4 else (0,):
                        if roof.contains(shapely.Point(p + ac * e)):
                            P.put("canopy_light", p + ac * e, y0 + .005, float(np.arctan2(*along)), (*key, "light", a, q, e), "petrol", .75)
                            n += 1
            best = None                                                               # the board: where the road is near, but not on the walk
            for a in np.arange(0, 2 * np.pi, .2):
                for r in np.arange(max(L, W) + 1.5, max(L, W) + 16, 1.0):
                    p = c + r * np.array([np.sin(a), np.cos(a)])
                    k = float(masks().curb(*p))
                    if -6.5 < k < -3.2 and items_ground.name(p) in ("asphalt", "paved", "lawn", "bed") and P.free(p, 1.2) and not masks().in_building(*p):
                        s = abs(k + 4) + .15 * r + rnd("ps", *key, round(a, 1))
                        if best is None or s < best[0]:
                            best = (s, p, a)
            if best and (t["osm"], "sign") not in done:
                done.add((t["osm"], "sign"))
                _, p, a = best
                h = np.arctan2(*ax) + (0 if abs(np.sin(a - np.arctan2(*ax))) < .7 else np.pi / 2)
                n += put(P, "price_sign", p, (np.sin(h), np.cos(h)), (*key, "sign"), firm, clear=1.0, place="petrol")
            for q in range(14):
                a = 6.28 * rnd("aw", *key, q)
                p = c + (max(L, W) + 3 + 6 * rnd("ar", *key, q)) * np.array([np.sin(a), np.cos(a)])
                if items_ground.name(p) in ("asphalt", "paved") and P.free(p, 1.0) and masks().curb(*p) < -2.5:
                    n += put(P, "air_water", p, (c - p) / np.hypot(*(c - p)), (*key, "air"), firm % 2, clear=.8, place="petrol")
                    break
    return n


def art(P, near):
    """Sculptures, statues, telescopes, maps and taps where OpenStreetMap has them; what they look like is invented."""
    import buildings_data
    n = {}
    for i, q in enumerate(buildings_data.osm()["pois"]):
        t, p = q["tags"], np.array(q["geom"].representative_point().coords[0])
        if near and np.hypot(*(p - near[:2])) > near[2] or t.get("indoor") == "yes" or t.get("covered") == "yes" or int(float(t.get("level", "0").split(";")[0] or 0) if t.get("level", "0").split(";")[0].lstrip("-").replace(".", "").isdigit() else 1) != 0:
            continue
        kind = t.get("artwork_type", "")
        what = None
        key = ("art", round(float(p[0]), 1), round(float(p[1]), 1))
        if t.get("tourism") == "artwork" and kind in ("sculpture", "statue", "installation", "", "stone", "bust") or t.get("historic") == "memorial" and kind in ("statue", "bust"):
            look = 4 if kind in ("statue", "bust") else None
            what = ("sculpture", look, .9) if kind in ("statue", "bust") or rnd("h", *key) > .16 else ("heart_sculpture", None, .8)
        elif t.get("tourism") == "viewpoint":
            what = ("telescope", None, .4)
        elif t.get("tourism") == "information" and t.get("information") in ("board", "map", "board;map", ""):
            what = ("park_sign", 4, .7) if items_ground.name(p) != "sidewalk" else None
        elif t.get("amenity") == "drinking_water":
            what = ("drinking_fountain", None, .4)
        if not what or what[0] not in P.cat:
            continue
        for a in range(17):                                                            # at the place itself, or as near to it as there is room
            r, h = (0, 0) if not a else (.8 + .8 * ((a - 1) // 8), (a - 1) % 8 * np.pi / 4)
            s = p + r * np.array([np.sin(h), np.cos(h)])
            if items_ground.name(s) not in OPEN | {"sidewalk"} or masks().curb(*s) > -.7 or masks().in_building(*s) or not P.free(s, what[2] + .3):
                continue
            to = 6.28 * rnd("to", *key)
            if put(P, what[0], s, (np.sin(to), np.cos(to)), key, what[1] if what[1] is not None else int(P.cat[what[0]]["looks"] * rnd("al", *key)), clear=what[2], place="art"):
                n[what[0]] = n.get(what[0], 0) + 1
                break
    # the name of a park where a path comes in from the walk
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    for g, t in areas:
        if t.get("leisure") not in ("park", "garden") or g.area < 500 or t.get("access") == "private" or near and np.hypot(*(np.array(g.representative_point().coords[0]) - near[:2])) > near[2] + 60:
            continue
        g = max(shapely.get_parts(g), key=lambda q: q.area)
        ring, key = g.exterior, ("parkname", t["osm"])
        spots = sorted(np.arange(0, ring.length, 4.0), key=lambda s: rnd("at", *key, round(s)))
        for m, (look, tries) in enumerate(((int(2 * rnd("pl", *key)), 60), (2, 60), (3, 60))):
            for s in spots[m * 60:m * 60 + tries]:
                p, p2 = np.array(ring.interpolate(s).coords[0]), np.array(ring.interpolate(s + .4).coords[0])
                inn = np.array([-(p2 - p)[1], (p2 - p)[0]]) * (1 if ring.is_ccw else -1) / max(1e-6, np.hypot(*(p2 - p)))
                q = p + inn * 1.2
                if -7.5 < masks().curb(*q) < -1.5 and items_ground.name(q) in ("park", "lawn", "bed", "soil", "path") and P.free(q, 1.0 if m == 0 else .4) and not masks().in_building(*q):
                    if put(P, "park_sign", q, -inn, (*key, m), look, clear=1.0 if m == 0 else .3, place="art"):
                        n["park names"] = n.get("park names", 0) + 1
                        break
    return n
