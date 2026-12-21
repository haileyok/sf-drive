"""What hangs over streets and stands above the roofs (docs/ITEMS.md): garlands from house to house, and on building sites the frames of new houses and the cranes beside them.

`garlands` is called by items_sites.run. `frames` is called by items_sites.sites for each site; its things are seen from all over town, so they don't go into the tiles but into
data/items/tall.json, with x and z of the map (src/world/itemBuild.ts, forms `tall` and `sky`). `water` puts ships, ferries, sails and the harbours' boats and docks there, too.
"""
import pickle

import numpy as np
import shapely
import shapely.ops

from common import CORE, OUT, WORK
from items_rnd import rnd
from streets_base import ground as on_ground

# street, part of it (x0, z0, x1, z1), metres from one to the next, chance, looks, height over the road
OVER = (("Grant Avenue", (700, 1330, 1000, 2135), 19, .92, (0, 0, 1), 7.2), ("Waverly Place", None, 24, .8, (0, 1), 6.8), ("Ross Alley", None, 15, .8, (0,), 5.0), ("Spofford Street", None, 26, .6, (0,), 5.2),
        ("Jackson Street", (600, 1700, 830, 2000), 26, .6, (0, 1), 7.4), ("Washington Street", (600, 1600, 830, 1950), 26, .6, (0, 1), 7.4),
        ("Belden Place", None, 7, 1, (4,), 5.0), ("Claude Lane", None, 9, .9, (4,), 5.0), ("Maiden Lane", (930, 1080, 1100, 1140), 13, .7, (4,), 5.6), ("Jack Kerouac Alley", None, 11, .9, (6, 0), 5.2),
        ("Clarion Alley", None, 21, .7, (2, 3), 5.4), ("Mission Street", (-420, -2300, 0, -1300), 34, .34, (2, 3), 8.7), ("Valencia Street", (-900, -2300, -350, -1500), 40, .25, (2, 5), 8.2), ("Linden Street", None, 16, .5, (4,), 5.6),
        ("Osaka Way", None, 12, .8, (6,), 5.6), ("Haight Street", (-2560, -1006, -1900, -500), 44, .4, (5, 6), 8.6), ("Castro Street", (-1900, -2304, -1500, -1400), 40, .4, (5,), 8.6), ("Green Street", (600, 2000, 950, 2300), 34, .4, (5, 4), 7.6))


def garlands(P, near, fronts, trees):
    if "street_garland" not in P.cat:
        return 0
    ways, _ = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    lines, tops = [], []
    for b, _, a, u, n, L, ya, yb, *_ in fronts:
        lines.append(shapely.LineString([a, a + u * L]))
        tops.append(max(p["y1"] for p in b["parts"]))
    tree, wood = shapely.STRtree(lines), shapely.STRtree([shapely.Point(p) for p, _ in trees])
    n = 0
    for name, box, step, chance, looks, high in OVER:
        done = []
        for g, t in ways:
            if t.get("name") != name or not t.get("highway") or t.get("tunnel") or t.get("highway") == "footway":
                continue
            for s in np.arange(step / 2, g.length, step):
                p, q = (np.array(g.interpolate(e).coords[0]) for e in (s, min(s + .5, g.length)))
                key = ("over", name, *np.round(p).astype(int).tolist())
                if box and not (box[0] < p[0] < box[2] and box[1] < p[1] < box[3]) or near and np.hypot(*(p - near[:2])) > near[2] or np.hypot(*(q - p)) < .1 or any(np.hypot(*(p - e)) < step * .7 for e in done) or rnd("on", *key) > chance:
                    continue
                d = (q - p) / np.hypot(*(q - p))
                v, ends = np.array([d[1], -d[0]]), []
                for side in (1, -1):                                                 # the walls on both sides
                    ray, best = shapely.LineString([p, p + v * side * 17]), None
                    for i in tree.query(ray, predicate="intersects"):
                        c = shapely.get_point(shapely.intersection(ray, lines[i]), 0) if shapely.intersection(ray, lines[i]).geom_type != "Point" else shapely.intersection(ray, lines[i])
                        if c is None or c.is_empty:
                            continue
                        e = float((np.array(c.coords[0]) - p) @ v) * side
                        if best is None or e < best[0]:
                            best = (e, tops[i])
                    ends.append(best)
                y = float(on_ground([p])[0]) + high
                if None in ends or any(e[1] < y + .5 for e in ends):
                    continue
                w, c = ends[0][0] + ends[1][0], p + v * (ends[0][0] - ends[1][0]) / 2
                if not 3 < w < 27 or len(wood.query(shapely.LineString([p + v * ends[0][0], p - v * ends[1][0]]).buffer(2.2), predicate="intersects")):
                    continue
                done.append(p)
                pick = looks[int(rnd("look", name, int(s // 200)) * len(looks))] if name != "Grant Avenue" else looks[len(done) % len(looks)]
                if w > 9.5:                                                          # one garland, or half as large ones in a row
                    P.put("street_garland", c, y, float(np.arctan2(-v[1], v[0])), key, "over", (pick + .5) / P.cat["street_garland"]["looks"], size=w / 16)
                else:
                    P.put("street_garland", c, y, float(np.arctan2(-v[1], v[0])), key, "over", (pick + .5) / P.cat["street_garland"]["looks"], size=w / 16 if w > 6.5 else .4)
                n += 1
    return n


def shoes(P, near):
    """Shoes that somebody threw over a telephone wire, in the middle of its sag and above a road: one pair or two for every second or third square of 256 m."""
    import items_ground
    import sfm
    n = 0
    for f in sorted((OUT / "wires").glob("*.sfm")) if "wire_shoes" in P.cat else ():
        i, j = map(int, f.stem.split("_"))
        if near and np.hypot((i + .5) * 256 - near[0], (j + .5) * 256 - near[1]) > near[2] + 190:
            continue
        for m in sfm.read(f):
            p, d, w = (np.asarray(m[k], float)[::2] for k in ("position", "dir", "uv"))
            c = np.flatnonzero((w[:, 1] > .0115) & (np.abs(d[:, 1]) < .02))
            for q in range(2):
                key = ("shoes", i, j, q)
                for t in range(12 if len(c) and rnd("is", *key) < .3 else 0):
                    e = c[int(rnd("at", *key, t) * len(c))]
                    a = p[e, [0, 2]] + (i * 256, j * 256)
                    if items_ground.name(a) == "road" and 6 < p[e, 1] - float(on_ground([a])[0]) < 10:
                        n += bool(P.put("wire_shoes", a, float(p[e, 1]), float(np.arctan2(-d[e, 2], d[e, 0])), key, "over"))
                        break
    return n


def tall(P, kind, look, p, y, heading, size=1.0):
    P.tall.append([kind, int(look), round(float(p[0]), 3), round(float(y), 3), round(float(p[1]), 3), round(float(heading), 4), round(float(size), 3)])
    P.n["tall"] = P.n.get("tall", 0) + 1


def frames(P, room, key):
    """New houses on a site, as many as there is room for (at most three), and a crane beside the first. room: where things may stand."""
    if "building_frame" not in P.cat or room.is_empty:
        return
    shapely.prepare(room)
    x0, z0, x1, z1 = room.bounds
    q = np.array(room.minimum_rotated_rectangle.exterior.coords)
    e = max(((q[1] - q[0]), (q[2] - q[1])), key=lambda v: np.hypot(*v))
    base, made = float(np.arctan2(-e[1], e[0])), []
    for i in range(3):
        best = None
        for m in range(160):
            p, h = np.array([x0 + (x1 - x0) * rnd("fx", *key, i, m), z0 + (z1 - z0) * rnd("fz", *key, i, m)]), base + (np.pi / 2 if m % 3 == 2 else 0)
            u, v = np.array([np.cos(h), -np.sin(h)]), np.array([np.sin(h), np.cos(h)])
            foot = shapely.Polygon([p + u * a + v * b for a, b in ((-10.7, -7.7), (12.2, -7.7), (12.2, 7.7), (-10.7, 7.7))])
            if not room.contains(foot) or any(foot.distance(f) < 6 for f, *_ in made):
                continue
            g = on_ground([p, *foot.exterior.coords[:4]])
            s = float(np.ptp(g)) * 8 + min(foot.distance(room.exterior if room.geom_type == "Polygon" else room.boundary), 6) * .4 + rnd("fs", *key, i, m)
            if np.ptp(g) < 1.6 and (best is None or s < best[0]):
                best = (s, p, h, foot, float(g.min()))
        if best is None or i and rnd("more", *key, i) < .35:
            break
        _, p, h, foot, y = best
        look = [0, 3, 2, 1, 4][int(rnd("frame", *key) * 5 + i) % 5]
        tall(P, "building_frame", look, p, y - .02, h)
        made.append((foot, p, h, look))
        c = np.array(foot.exterior.coords)[:4]
        for a in np.linspace(0, 1, 7):                                                # nothing else in there
            for b in np.linspace(0, 1, 5):
                P.block(c[0] + (c[1] - c[0]) * a + (c[3] - c[0]) * b, 2.4)
    if not made:
        return
    look = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}[made[0][3]]
    if rnd("crane", *key) < .75:
        for m in range(60):
            foot, p, h, _ = made[0]
            a = 6.28 * rnd("ca", *key, m)
            c = p + np.array([np.sin(a), np.cos(a)]) * (12 + 6 * rnd("cr", *key, m))
            f = shapely.Point(c).buffer(3.4)
            if room.contains(f) and all(f.distance(o) > .6 for o, *_ in made):
                y = float(np.min(on_ground([c + d for d in ((-2.8, -2.8), (2.8, -2.8), (-2.8, 2.8), (2.8, 2.8))])))
                tall(P, "tower_crane", look, c, y - .05, 6.28 * rnd("jib", *key))
                P.block(c, 4.2)
                break


def sea():
    """Height of the water at a place, None on land: the core's water lies at 0.15 (surface.png, class 6), beyond it is that of the backdrop's mesh."""
    from PIL import Image

    import sfm
    s = np.asarray(Image.open(OUT / "surface.png")) == 6
    T = np.concatenate([m["position"][m["index"].reshape(-1, 3)] for m in sfm.read(next(f for f in (OUT / "far_land.sfm", OUT / "backdrop.sfm") if f.exists())) if m["material"] == "water"])

    def at(p):
        if CORE[0] <= p[0] < CORE[2] and CORE[1] <= p[1] < CORE[3]:
            return .15 if s[int(CORE[3] - p[1]), int(p[0] - CORE[0])] else None
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        d = lambda u, v: (v[:, 0] - u[:, 0]) * (p[1] - u[:, 2]) - (v[:, 2] - u[:, 2]) * (p[0] - u[:, 0])  # noqa: E731
        q = np.stack([d(a, b), d(b, c), d(c, a)])
        i = np.flatnonzero((q >= -1e-6).all(0) | (q <= 1e-6).all(0))
        return float(T[i[0], :, 1].mean()) if len(i) else None
    return at


HARBOURS = ((2495, 40, 2790, 440), (1640, -820, 1930, -540), (-2790, 2980, -2330, 3300), (-1600, 3020, -1430, 3110))    # South Beach, Mission Creek, Yacht Harbor, East Harbor
LONG = {"moored_sail": (9.5, 11, 8, 12.5, 10, 9, 11.6), "motor_yacht": (12, 9.5, 15, 10.5, 11.5, 7.5, 8.5)}
WIDE = {"moored_sail": (3.1, 3.5, 2.6, 3.8, 3.2, 2.9, 3.5), "motor_yacht": (3.9, 3.2, 4.5, 3.5, 3.9, 2.6, 2.9)}


def harbours(P, near, at):
    """The docks of the map, their fingers, piles, and boats on both sides of each finger; a berth here and there is empty."""
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    homes = shapely.unary_union([g.buffer(.8) for g, t in areas if t.get("building") == "houseboat"])
    n = 0
    for h, box in enumerate(HARBOURS):
        if near and not (box[0] < near[0] < box[2] and box[1] < near[1] < box[3]):
            continue
        lines = [g for g, t in ways if t.get("man_made") == "pier" and g.geom_type == "LineString" and not g.is_ring and shapely.box(*box).contains(g) and "Pier" not in (t.get("name") or "") and t.get("surface") != "concrete"]
        walks, fingers = [g for g in lines if g.length > 38], [g for g in lines if g.length <= 38]
        full = [homes] + [g.buffer(1.25) for g in walks]
        for i, g in enumerate(walks):
            for (ax, az), (bx, bz) in zip(g.coords[:-1], g.coords[1:]):
                a, b = np.array([ax, az]), np.array([bx, bz])
                L = float(np.hypot(*(b - a)))
                if L < 5:
                    continue
                u, m = (b - a) / L, max(1, round(L / 24))
                for q in range(m if L > 15 else 0):
                    c = a + u * (L * (q + .5) / m)
                    y = at(c)
                    if y is not None:
                        tall(P, "float_dock", int(rnd("box", h, i, q) < .5 and "shore_power" not in P.cat), c, y, float(np.arctan2(-u[1], u[0])), L / m / 24)
                        if rnd("pile", h, i, q) < .7:
                            tall(P, "float_dock", 3, c + np.array([-u[1], u[0]]) * 1.5, y, 0)
        halves = []
        for g in fingers:                                                              # a finger that crosses its dock is two
            c = [w for w in walks if w.distance(g) < 1.5]
            a, b = np.array(g.coords[0]), np.array(g.coords[-1])
            if not c:
                continue
            s = float(np.clip(g.project(shapely.ops.nearest_points(g, c[0])[0]), 0, g.length))
            r = a + (b - a) * s / g.length
            foot = np.array(c[0].interpolate(c[0].project(shapely.Point(r))).coords[0])
            halves += [(r, e) for e in (a, b) if np.hypot(*(e - r)) > 5]
            for m, e in enumerate((a, b)):                                             # a pedestal at the head of each pair of berths, on the walk beside the finger
                w, y = e - r, at(foot)
                if np.hypot(*w) > 5 and y is not None and "shore_power" in P.cat:
                    w = w / np.hypot(*w)
                    k = ("power", h, round(float(r[0]), 1), round(float(r[1]), 1), m)
                    if rnd("is", *k) < .86:
                        P.put("shore_power", foot + w * .92 + np.array([-w[1], w[0]]) * .95, y + .545, float(np.arctan2(*(-w))) + .06 * (rnd("t", *k) - .5), k, "waterfront", size=1)
        full += [shapely.LineString(f).buffer(.6) for f in halves]
        for i, (r, e) in enumerate(halves):
            L = float(np.hypot(*(e - r)))
            u = (e - r) / L
            v, m = np.array([-u[1], u[0]]), max(1, round((L - 1.2) / 12))
            y = at(e)
            if y is None:
                continue
            for q in range(m):
                tall(P, "float_dock", 2, r + u * (1.2 + (L - 1.2) * (q + .5) / m), y, float(np.arctan2(-u[1], u[0])), (L - 1.2) / m / 12)
            tall(P, "float_dock", 3, e + u * .5, y, 0)
            for s in (-1, 1):
                if rnd("berth", h, i, s) < .12:
                    continue
                for t in range(8):
                    kind = "moored_sail" if rnd("sort", h, i, s, t) < (.62 if h != 1 else .3) else "motor_yacht"
                    look = int(rnd("boat", h, i, s, t) * 7)
                    l, w = LONG[kind][look], WIDE[kind][look]
                    if l > L + 2.6 or l < L * .5 and t < 5:
                        continue
                    c = r + u * (1.6 + l / 2 + .8 * rnd("in", h, i, s, t)) + v * s * (.55 + w / 2 + .25)
                    d = -u if rnd("bow", h, i, s) < .66 else u
                    o = shapely.Polygon([c + u * a * l / 2 + v * b * w / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    if any(o.intersects(f) for f in full) or any(at(p) is None for p in o.exterior.coords[:4]):
                        continue
                    full.append(o)
                    tall(P, kind, look, c, y, float(np.arctan2(*d)) + .03 * (rnd("turn", h, i, s) - .5))
                    n += 1
                    break
    return n


GATES = ("Ferry Building Gate B", "Ferry Building Gate E", "Ferry Building Gate F", "Ferry Building Gate G", "Pier 48.5")    # the looks of ferry_gate


def bay(P, near, at):
    """Ships at anchor in the south bay, all with the bow into the same tide; sails north of the city; ferries at their gates and two on their way."""
    if near:
        return 0
    n = 0
    for i, (x, z, look, turn) in enumerate(((3650, -1250, 0, .10), (4550, -2350, 2, -.06), (3900, -3300, 1, .02), (5600, -1500, 3, .15), (5150, -4100, 0, -.12))):
        y = at((x, z))
        if y is not None:
            tall(P, "container_ship", look, (x, z), y, 2.75 + turn)
            n += 1
    for i in range(60):                                                                # sails: more of them near the Marina, all on about the same wind
        p = np.array([-3200 + 6000 * rnd("sail x", i), 3900 + 3600 * rnd("sail z", i) ** 1.5])
        if n >= 5 + 15 or rnd("sail", i) < .4 or any(at(p + d) is None for d in ((0, 0), (90, 0), (-90, 0), (0, 90), (0, -90))):
            continue
        tall(P, "sailboat", int(rnd("sail look", i) * 7), p, at(p), (.75 if rnd("tack", i) < .5 else 3.6) + .5 * (rnd("off", i) - .5), .95 + .15 * rnd("big", i))
        n += 1
    for p, look, h in (((3350, 2350), 0, 1.05), ((420, 4700), 1, -.55), ((3050, -150), 2, 2.9)):
        if at(p) is not None:
            tall(P, "ferry", look, p, at(p), h)
            n += 1
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    for g, t in areas:                                                                # the floats of the gates with their bridges to the quay, and who has come in
        name = t.get("name") or ""
        look = next((i for i, e in enumerate(GATES) if name.startswith(e)), None)
        if t.get("man_made") != "pier" or look is None:
            continue
        r = g.minimum_rotated_rectangle
        q, c = np.array(r.exterior.coords), np.array(r.centroid.coords[0])
        u = max((q[1] - q[0], q[2] - q[1]), key=lambda d: np.hypot(*d))
        u = u / np.hypot(*u)
        u = u if at(c + u * 75) is not None else -u                                     # away from the land
        tall(P, "ferry_gate", look, c, at(c), float(np.arctan2(-u[1], u[0])))
        v = np.array([-u[1], u[0]])
        for s in (-1, 1):
            if rnd("in port", name, s) < .45:
                p = c + v * s * (6.5 + 5.45 + .35) + u * 2.5
                tall(P, "ferry", int(rnd("ferry", name, s) * 3), p, at(p), float(np.arctan2(*(u if rnd("bow out", name, s) < .5 else -u))))
                n += 1
        n += 1
    return n


def buoys(P, near, at):
    """Lit buoys on both sides of the way in from the north and along the piers, cans and nuns before the harbours, balls to moor at in front of the beach at Aquatic Park, floats of crab pots off the wharves."""
    if near or "buoy" not in P.cat:
        return 0
    n, there = 0, []

    def put(look, x, z, room, apart):
        nonlocal n
        if at((x, z)) is None or any(at((x + room * a, z + room * b)) is None for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))) or any(np.hypot(x - a, z - b) < apart for a, b in there):
            return
        there.append((x, z))
        tall(P, "buoy", look, (x, z), at((x, z)), 6.28 * rnd("buoy", round(x), round(z)))
        n += 1

    for i in range(9):                                                                # red on the right for who comes in from the sea
        x = -3000 + 780 * i
        put(0 if i % 3 else 2, x, 4050 + 500 * np.sin(i * .6), 40, 200), put(1, x + 260, 4620 + 500 * np.sin(i * .6), 40, 200)
    for i in range(9):
        put(1 if i % 2 else 0, 3350 + 60 * (i % 3), 1900 - 560 * i, 40, 200)
    for box in HARBOURS[:1] + HARBOURS[2:]:                                           # before each harbour, where it is open water
        for look, a in ((3, -.35), (4, .35)):
            c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            d = np.array([1., 0]) if c[0] > 2000 else np.array([0, 1.])
            for t in range(100, 700, 20):
                x, z = c + d * t + np.array([d[1], d[0]]) * a * 90
                if all(at((x + 25 * p, z + 25 * q)) is not None for p, q in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))):
                    put(look, x, z, 25, 30)
                    break
    for i in range(400):                                                              # near the shore: x of the north side, z of the east side
        k = rnd("near", i)
        x, z = (-900 + 2600 * rnd("bx", i), 2700 + 900 * rnd("bz", i)) if k < .6 else (2450 + 500 * rnd("bx", i), -2600 + 3600 * rnd("bz", i))
        if n < 75 and at((x, z)) is not None and any(at((x + 130 * np.cos(a), z + 130 * np.sin(a))) is None for a in np.arange(6)):
            put(5 if rnd("bl", i) < .7 else 6, x, z, 16, 24)
    return n


# who ties up at which pier (a point near its middle): the looks of harbour_boat
WORKBOATS = ((1619, 2598, (0, 1)), (1564, 2665, (1, 5)), (1796, 2360, (3,)), (2468, 1356, (2,)), (2785, -901, (4, 6, 5)), (2684, -748, (6, 4)), (2635, -268, (0, 3)), (2605, 500, (6,)), (2780, -3456, (1, 0)), (1302, 3001, (4, 5)), (2805, -1657, (5,)))
BOAT = ((27, 9.2), (22, 7.8), (26, 7.0), (19, 5.4), (13.5, 4.5), (15.5, 5.0), (11.0, 3.7))      # length and width of each
OLD = {"Santa Rosa": ("old_ferry", 76.0), "San Francisco Belle": ("paddle_boat", 80.0)}


def fleet(P, near, at):
    """The two old ships at the Embarcadero, where the map has their outlines, and working boats along the sides of the piers."""
    if near or "harbour_boat" not in P.cat:
        return 0
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n, full = 0, []
    for g, t in areas:
        if t.get("building") == "ship" and t.get("name") in OLD:
            kind, L = OLD[t["name"]]
            q = np.array(g.minimum_rotated_rectangle.exterior.coords)
            u = max((q[1] - q[0], q[2] - q[1]), key=lambda d: np.hypot(*d))
            u, c = u / np.hypot(*u), np.array(g.minimum_rotated_rectangle.centroid.coords[0])
            u = u if u @ (.6, .8) > 0 else -u                                          # the bow towards the bay
            y = at(c)
            c = c + u * 4.25 if kind == "paddle_boat" else c                            # its wheel is behind the hull
            tall(P, kind, 0, c, .15 if y is None else y, float(np.arctan2(*u)), 1.0)
            full.append(g.buffer(5))
            n += 1
    piers = [g for g, t in areas if t.get("man_made") == "pier" and g.area > 1200]
    solid = shapely.unary_union(piers)
    for x, z, looks in WORKBOATS:
        near_ = [g for g in piers if g.centroid.distance(shapely.Point(x, z)) < 25]
        if not near_:
            continue
        q = np.array(near_[0].minimum_rotated_rectangle.exterior.coords)
        e = sorted((q[1] - q[0], q[2] - q[1]), key=lambda d: -np.hypot(*d))
        L, W, u, v, c = np.hypot(*e[0]), np.hypot(*e[1]), e[0] / np.hypot(*e[0]), e[1] / np.hypot(*e[1]), np.array(near_[0].minimum_rotated_rectangle.centroid.coords[0])
        for j, look in enumerate(looks):
            l, w = BOAT[look]
            spots = sorted(((s, a) for s in (-1, 1) for a in np.arange(-L / 2 + l * .6, L / 2 - l * .5, 7.0)), key=lambda q: rnd("berth", x, z, j, q[0], round(float(q[1]))))
            done = False
            for s, a in spots:
                for out in np.arange(-W / 2 + w, 16, 1.0) if not done else ():          # from the middle outwards until it is free of the pier: they are not all as straight as their frame
                    p = c + u * a + v * s * (W / 2 + w / 2 + out)
                    o = shapely.Polygon([p + u * i * l / 2 + v * k * w / 2 for i, k in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    d = o.distance(solid)
                    if d < .7:
                        continue
                    if d > 1.8 or any(o.intersects(f) for f in full) or any(at(p + u * i * l / 2 + v * k * w / 2) is None for i, k in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0), (-1.5, 0), (1.5, 0))):
                        break
                    full.append(o.buffer(3))
                    tall(P, "harbour_boat", look, p, at(p), float(np.arctan2(*(u if rnd("bow", x, z, j) < .5 else -u))), 1.0)
                    n, done = n + 1, True
                    break
                if done:
                    break
    return n


def water(P, near):
    if "container_ship" not in P.cat:
        return {}
    at = sea()
    return {"boats": harbours(P, near, at), "bay": bay(P, near, at), "buoys": buoys(P, near, at), "fleet": fleet(P, near, at)}


def write(P, folder):
    import json
    kinds, squares = sorted({r[0] for r in P.tall}), {}
    for r in P.tall:                                                                  # how far away a square is still worth drawing: boats at their docks for 2.4 km, the rest always
        at = int(r[2] // 256), int(r[4] // 256)
        squares[at] = max(squares.get(at, 0), 2400 if r[0] in (*LONG, "float_dock", "buoy") else 99999)
    f = folder / "tall.new"
    f.write_text(json.dumps({"kinds": kinds, "squares": sorted([*k, v] for k, v in squares.items()), "rows": [[kinds.index(r[0]), *r[1:]] for r in P.tall]}, separators=(",", ":")))
    f.replace(folder / "tall.json")
