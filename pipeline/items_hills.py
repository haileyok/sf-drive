"""Hills, trails, community gardens, schoolyards, the edge of the bay, Chinatown and what animals there are: the things of recipes_trail, recipes_fauna and recipes_quay.

items_sites.py calls `run(P, near, fronts, polys, rooms)` right after the addresses (items_poi.py), so that the random things of a park keep clear of what the map knows to be there:
boards, guideposts and grills stand where OpenStreetMap has them, rocks and trunks only where it says wood, scrub, grassland or bare rock, vegetables only in allotments and community gardens."""
import json
import pickle
from functools import lru_cache

import numpy as np
import shapely

import buildings_data
import items_ground
import items_over
from common import CORE, OUT, WORK
from items_courts import OPEN, frame
from items_poi import Fronts
from streets_base import base, masks, on_sidewalk, rnd
from streets_base import ground as on_ground
from streets_data import layer

SOFT = items_ground.SOFT
LOOSE = {"dirt", "unpaved", "ground", "gravel", "fine_gravel", "compacted", "woodchips", "grass", "sand", "wood", "rock"}      # what a trail is made of
SLOW = {"PAGE": (-960, -400), "SHOTWELL": (-2900, -900), "SANCHEZ": (-3300, -2000), "MINNESOTA": (-2850, -1700), "GOLDEN GATE": (-200, 60), "NOE": (-1900, -1000)}      # streets for people on foot, and from where to where (z)
CHINA, SAIGON = (640, 1300, 990, 2180), (-330, 470, -60, 980)


def within(p, box):
    return box[0] < p[0] < box[2] and box[1] < p[1] < box[3]


def turned(x):
    """Heading of a thing whose own x axis runs along x."""
    return float(np.arctan2(-x[1], x[0]))


def side_of(t):
    return np.array([t[1], -t[0]])


class Ways:
    """Where people walk outside of the streets."""

    def __init__(self, ways):
        self.w = [(g, t) for g, t in ways if t.get("highway") in ("footway", "path", "steps", "track", "pedestrian", "cycleway") and t.get("footway") not in ("sidewalk", "crossing") and not t.get("tunnel") and g.length > 3]
        self.tree = shapely.STRtree([g for g, _ in self.w])

    def at(self, p, far):
        """nearest one within `far`: (distance, its point, along it, tags)"""
        q = shapely.Point(p)
        best = None
        for i in self.tree.query(q.buffer(far), predicate="intersects"):
            g, t = self.w[i]
            s = g.project(q)
            f = np.array(g.interpolate(s).coords[0])
            d = float(np.hypot(*(np.asarray(p) - f)))
            if best is None or d < best[0]:
                a, b = np.array(g.interpolate(max(0, s - .4)).coords[0]), np.array(g.interpolate(min(g.length, s + .4)).coords[0])
                best = (d, f, (b - a) / max(1e-6, np.hypot(*(b - a))), t)
        return best

    def off(self, p, r):
        return not len(self.tree.query(shapely.Point(p).buffer(r), predicate="intersects"))


def stone(p):
    """The looks of `boulder` for the rock of this hill: red chert in the west (Corona Heights, Buena Vista, Twin Peaks), serpentine on Potrero Hill, sandstone in the north."""
    return (4, 5, 6, 16, 17) if p[0] > 600 and p[1] < -700 else (0, 1, 2, 3, 12, 13, 14, 15) if p[0] < -1200 and p[1] < 200 else (7, 8, 9)      # 12 to 17 are 0 to 5 again (AGAIN in itemkit.py)


class Set:
    def __init__(self, P, near):
        self.P, self.near, self.n = P, near, {}

    def here(self, p, more=0.0):
        return CORE[0] < p[0] < CORE[2] and CORE[1] < p[1] < CORE[3] and (not self.near or np.hypot(p[0] - self.near[0], p[1] - self.near[1]) < self.near[2] + more)

    def put(self, kind, p, heading, key, place, look=None, r=None, y=None, size=None, ground=None):
        """One thing; look: its number; r: it needs so much room; ground: only on this"""
        P = self.P
        if kind not in P.cat or not self.here(p) or (r and not P.free(p, r)) or (ground and items_ground.name(p) not in ground):
            return False
        c = P.cat[kind]
        if not P.put(kind, np.asarray(p, float), y, float(heading), key, place, None if look is None else (look % c["looks"] + .5) / c["looks"], size=size):
            return False
        if r:
            P.block(p, r)
        self.n[kind] = self.n.get(kind, 0) + 1
        return True


def boards(S, W, green, wild):
    """Boards, maps and guideposts of the parks, beside the path and facing it; grills and tables where people picnic."""
    P = S.P
    for q in buildings_data.osm()["pois"]:
        t = q["tags"]
        info, grill, picnic = t.get("information", "") if t.get("tourism") == "information" else "", t.get("amenity") == "bbq", t.get("tourism") == "picnic_site"
        if not (info or grill or picnic) or q["geom"].is_empty:
            continue
        p = np.array(q["geom"].centroid.coords[0])
        if not S.here(p) or not len(green.query(shapely.Point(p).buffer(25), predicate="intersects")):
            continue
        key = ("wild", "poi", round(p[0], 1), round(p[1], 1))
        if grill:
            for m in range(4):
                c = p + (rnd("gx", *key, m) - .5, rnd("gz", *key, m) - .5) if m else p
                if S.put("park_grill", c, 6.28 * rnd("h", *key), (*key, m), "park", r=.6, ground=OPEN):
                    a = 6.28 * rnd("t", *key)
                    S.put("picnic_table", c + 2.7 * np.array([np.sin(a), np.cos(a)]), a + (rnd("tt", *key) - .5) * .5, (*key, "t"), "park", r=1.3, ground=OPEN)
                    break
            continue
        if picnic:
            a, look = 6.28 * rnd("h", *key), None
            for m in range(2 + int(3 * rnd("n", *key))):
                c = p + side_of((np.sin(a), np.cos(a))) * (m - 1) * 3.3 + (rnd("cx", *key, m) - .5, rnd("cz", *key, m) - .5)
                S.put("picnic_table", c, a + (rnd("ch", *key, m) - .5) * .4, (*key, m), "park", look, r=1.3, ground=OPEN)
            continue
        w = W.at(p, 14)
        if not w:
            continue
        d, foot, u, _ = w
        post = info in ("guidepost", "route_marker")
        out = (p - foot) / d if d > .3 else side_of(u) * (1 if rnd("s", *key) < .5 else -1)
        for s in (1, -1):
            c = foot + out * s * max(d if s > 0 else 0, 1.25 if post else 1.9)
            if masks().curb(*c) > -.35 or masks().in_building(*c):
                continue
            hill = len(wild.query(shapely.Point(c).buffer(8), predicate="intersects")) > 0
            kind, look = ("trail_sign", (0, 1, 2, 6)[int(4 * rnd("l", *key))]) if post else ("trail_sign", 3) if hill and rnd("k", *key) < .45 else ("map_board", None)
            if S.put(kind, c, np.arctan2(*(-out * s)), key, "trail", look, r=.5 if post else .9, ground=OPEN):
                break


def trails(S, W, wild):
    """Signs where a trail begins, and rails of split wood along some of them."""
    for i, (g, t) in enumerate(W.w):
        if g.length < 14 or not (t.get("highway") in ("path", "track") or t.get("surface") in LOOSE or t.get("highway") == "steps") or t.get("bridge") or not len(wild.query(g, predicate="intersects")):
            continue
        key = ("trail", t.get("osm", i))
        for e in (0, 1):
            s = 1.5 if e == 0 else g.length - 1.5
            p, q = np.array(g.interpolate(s).coords[0]), np.array(g.interpolate(s + (1 if e == 0 else -1)).coords[0])
            u = (q - p) / max(1e-6, np.hypot(*(q - p)))
            if S.here(p) and rnd("sign", *key, e) < .3:
                for k in (1, -1):
                    c = p + side_of(u) * k * (1.15 if rnd("side", *key, e) < .5 else -1.15)
                    if W.off(c, .7) and S.put("trail_sign", c, np.arctan2(*-u) + (rnd("sh", *key, e) - .5) * .4, (*key, e), "trail", (0, 1, 2, 4, 5, 7, 8)[int(7 * rnd("sl", *key, e))], r=.4, ground=SOFT):
                        break
        if t.get("highway") == "steps" or g.length < 20 or rnd("rail", *key) > .38:
            continue
        look, k = int(5 * rnd("rl", *key)), 1 if rnd("rs", *key) < .5 else -1
        a = 2 + rnd("ra", *key) * g.length * .3
        for m in range(int(min(g.length - 2 - a, 60) // 3)):
            p, q = np.array(g.interpolate(a + m * 3).coords[0]), np.array(g.interpolate(a + m * 3 + 3).coords[0])
            L = np.hypot(*(q - p))
            if L < 2.6:
                continue
            u = (q - p) / L
            c = (p + q) / 2 + side_of(u) * k * 1.35
            if S.here(c) and W.off(c, 1.1) and S.P.free(c, .5) and masks().curb(*c) < -.5:
                S.put("split_rail", c, turned(u), (*key, m), "trail", look, ground=SOFT, size=L / 3)
                for e in (-1, 0, 1):
                    S.P.block(c + u * e, .4)


def lodged(p, r):
    """Height for a rock on a slope: its lower side sits in the soil, the upper one is buried. None: too steep, or a wall."""
    h = on_ground([np.asarray(p, float) + r * np.array(d) for d in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))])
    return float(h.min()) - .06 - .2 * float(h.max() - h.min()) if np.isfinite(h).all() and h.max() - h.min() < 1.9 * r else None


HILLS = {"Corona Heights Park", "Kite Hill Open Space", "Starr King Open Space", "Tank Hill", "Billy Goat Hill", "Bernal Heights Park"}      # bare hills that the map calls nothing but a park


def nature(S, W, ways, areas, trees):
    """Rock that looks out of the hills, trunks and stumps under the trees."""
    for i, (g, t) in enumerate(ways):
        if t.get("natural") == "cliff":
            for m in range(int(g.length / 5)):
                key = ("cliff", t.get("osm", i), m)
                p = np.array(g.interpolate(m * 5 + 5 * rnd("s", *key)).coords[0]) + ((rnd("x", *key) - .5) * 5, (rnd("z", *key) - .5) * 5)
                y = lodged(p, .9) if S.here(p) and W.off(p, 1.6) and items_ground.name(p) in SOFT and masks().curb(*p) < -1.2 else None
                looks = stone(p)
                if y is not None:
                    S.put("boulder", p, 6.28 * rnd("h", *key), key, "trail", looks[int(len(looks) * rnd("l", *key))], r=1.0, y=y - .1, size=.8 + .7 * rnd("b", *key))
    for g, t in areas:
        kind = "bare_rock" if t.get("name") in HILLS else t.get("natural") or ("wood" if t.get("landuse") == "forest" else "")
        if kind not in ("wood", "scrub", "grassland", "bare_rock", "cliff") or g.area < 250:
            continue
        shapely.prepare(g)
        x0, z0, x1, z1 = g.bounds
        c = np.array(g.representative_point().coords[0])
        if not S.here(c, max(x1 - x0, z1 - z0)):
            continue
        for i in range(min(90, 2 + int(g.area / (300 if kind == "bare_rock" else 420)))):
            key = ("nature", t["osm"], i)
            for q in range(8):
                p = np.array([x0 + (x1 - x0) * rnd("x", *key, q), z0 + (z1 - z0) * rnd("z", *key, q)])
                if shapely.contains_xy(g, *p) and S.here(p) and W.off(p, 1.7) and items_ground.name(p) in SOFT and masks().curb(*p) < -1.2:
                    break
            else:
                continue
            what, h = rnd("what", *key), 6.28 * rnd("h", *key)
            if kind == "wood" and what < .5:
                S.put(*("fallen_log", p, h) if what < .28 else ("tree_stump", p, h), key, "trail", r=1.5 if what < .28 else .7)
                continue
            looks = stone(p)
            look, y = looks[int(len(looks) * rnd("l", *key))], lodged(p, .9)
            if y is not None and S.put("boulder", p, h, key, "trail", look, r=1.3, y=y) and rnd("more", *key) < .5:                # rock comes in families
                for m in range(1 + int(3 * rnd("n", *key))):
                    a = 6.28 * rnd("a", *key, m)
                    q = p + (1.7 + 1.6 * rnd("d", *key, m)) * np.array([np.sin(a), np.cos(a)])
                    y = lodged(q, .5) if W.off(q, 1.2) and items_ground.name(q) in SOFT else None
                    if y is not None:
                        S.put("boulder", q, 6.28 * rnd("mh", *key, m), (*key, m), "trail", looks[int(len(looks) * rnd("ml", *key, m))], r=.8, y=y, size=.45 + .4 * rnd("ms", *key, m))
    for k, p in trees:      # a big old tree in a park: what fell from it, what stood beside it
        key = ("under", round(p[0], 1), round(p[1], 1))
        if rnd("is", *key) < .07 and S.here(p) and items_ground.name(p) in SOFT and masks().curb(*p) < -4:
            a = 6.28 * rnd("a", *key)
            q = p + (2.2 + 2 * rnd("d", *key)) * np.array([np.sin(a), np.cos(a)])
            if W.off(q, 1.6) and items_ground.name(q) in ("park", "soil"):
                S.put("fallen_log" if rnd("w", *key) < .5 else "tree_stump", q, 6.28 * rnd("h", *key), key, "trail", r=1.4)


BEDS = "raised_bed raised_bed raised_bed raised_bed raised_bed raised_bed raised_bed cold_frame compost_bin potting_bench cold_frame".split()


def gardens(S, areas):
    """Allotments and community gardens: beds in rows with a path between them, a shed and hives at the fence."""
    for g, t in areas:
        name = t.get("name") or ""
        if not (t.get("landuse") == "allotments" or (t.get("leisure") in ("garden", "park") and "Community Garden" in name)) or not 60 < g.area < 9000:
            continue
        c, ax, L, B = frame(g)
        if not S.here(c, L):
            continue
        key, ac = ("plots", t["osm"]), side_of(ax)
        inner, h = g.buffer(-1.1), turned(ax)
        if inner.is_empty:
            continue
        shapely.prepare(inner)
        for m, kind in enumerate(("garden_shed", "bee_hive", "potting_bench", "compost_bin", "compost_bin")[:2 + int(g.area > 250) * 3]):      # at the edge first
            for q in range(14):
                s = rnd("e", *key, m, q) * inner.exterior.length if inner.geom_type == "Polygon" else 0
                if not s:
                    break
                e, f = np.array(inner.exterior.interpolate(s).coords[0]), np.array(inner.exterior.interpolate(s + .5).coords[0])
                u = (f - e) / max(1e-6, np.hypot(*(f - e)))
                n = side_of(u)
                n = n if shapely.contains_xy(inner, *(e + n)) else -n
                deep = S.P.cat[kind]["size"][2] / 2 if kind in S.P.cat else 1
                if S.put(kind, e + n * deep, np.arctan2(*n), (*key, "e", m, q), "plots", r=1.5 if kind == "garden_shed" else .8, ground=OPEN - {"asphalt"}):
                    break
        k = 0
        for i in range(-int(L // 2.75), int(L // 2.75) + 1):
            for j in range(-int(B // 2.0), int(B // 2.0) + 1):
                p = c + ax * i * 2.75 + ac * j * 2.0
                if k > 90 or not all(shapely.contains_xy(inner, *(p + ax * a + ac * b)) for a in (-1, 1) for b in (-.5, .5)) or rnd("gone", *key, i, j) < .14:
                    continue
                kind = BEDS[int(len(BEDS) * rnd("k", *key, i, j))]
                k += S.put(kind, p, h + (np.pi if rnd("t", *key, i, j) < .5 else 0) + (rnd("tt", *key, i, j) - .5) * .06, (*key, i, j), "plots", r=.75, ground=OPEN - {"asphalt"})


def schools(S, areas, houses):
    """Games painted in the yard, long tables where children eat, ramps in the skate parks."""
    P = S.P
    pitches = [(g, t) for g, t in areas if t.get("leisure") == "pitch"]
    tree = shapely.STRtree([g for g, _ in pitches] or [shapely.Point(1e9, 0)])
    done = []
    for g, t in pitches:
        c, ax, L, W = frame(g)
        sport = t.get("sport") or ""
        if not S.here(c):
            continue
        key = ("game", t["osm"])
        if sport in ("four_square", "hopscotch"):
            what = 0 if sport == "four_square" else 1
            if what == 0 and any(np.hypot(*(c - d)) < 7 for d in done):      # five in a row: another game on some of them
                what = (0, 0, 5, 2, 0)[int(5 * rnd("w", *key))]
            d = ax if what != 1 else side_of(ax)
            if P.free(c, .8, True) and S.put("yard_games", c, turned(d), key, "school", what, size=float(np.clip(2 * W / 4.87, .75, 1.15)) if what == 0 else 1, ground=OPEN):
                P.block(c, 1.2)
                done.append(c)
        elif sport == "skateboard":
            inner = g.buffer(-1.6)
            for m in range(min(12, 3 + int(g.area / 90))):
                for q in range(16):
                    p = c + ax * (rnd("x", *key, m, q) - .5) * 2 * L + side_of(ax) * (rnd("z", *key, m, q) - .5) * 2 * W
                    if inner.contains(shapely.Point(p)) and S.put("skate_ramp", p, np.arctan2(*ax) + int(4 * rnd("t", *key, m)) * np.pi / 2, (*key, m), "school", int(7 * rnd("l", *key)) + m, r=1.9, ground=OPEN):
                        break
    f = WORK / "lots.json"
    cars = shapely.union_all([shapely.Point(b[:2]).buffer(4.2) for l in (json.loads(f.read_text()) if f.exists() else ()) for b in l["bays"]])
    for q in buildings_data.osm()["pois"]:
        t, g = q["tags"], q["geom"]
        if t.get("amenity") != "school" or g.is_empty or g.area < 900:
            continue
        c = np.array(g.centroid.coords[0])
        if not S.here(c, 80):
            continue
        key = ("school", round(c[0]), round(c[1]))
        yard = g.difference(shapely.union_all([h.buffer(1.2) for h in houses(g)])) if len(houses(g)) else g
        yard = yard.difference(cars) if not yard.is_empty else yard                      # nobody has lunch between the cars
        x0, z0, x1, z1 = yard.bounds if not yard.is_empty else (0, 0, 0, 0)
        shapely.prepare(yard)
        many, first = 1 + int(3.6 * rnd("n", *key)) if g.area > 2500 else 1, int(8 * rnd("f", *key))
        for m in range(many):
            for e in range(30):
                p = np.array([x0 + (x1 - x0) * rnd("x", *key, m, e), z0 + (z1 - z0) * rnd("z", *key, m, e)])
                if not shapely.contains_xy(yard, *p) or len(tree.query(shapely.Point(p).buffer(3.4), predicate="intersects")):
                    continue
                w = nearest_wall(houses, p)
                h = turned(w) if w is not None else 6.28 * rnd("h", *key)
                foot = [p + 2.6 * np.array([np.sin(a), np.cos(a)]) for a in np.arange(8) * np.pi / 4]
                if all(shapely.contains_xy(yard, *f) and items_ground.name(f) in ("asphalt", "paved", "path") for f in foot) and P.free(p, 2.4, True):
                    if S.put("yard_games", p, h, (*key, m), "school", 1 + (first + 3 * m) % 8, size=1):
                        P.block(p, 2.4)
                        break
        # tables for lunch: a row along a wall
        for e in range(24):
            p = np.array([x0 + (x1 - x0) * rnd("lx", *key, e), z0 + (z1 - z0) * rnd("lz", *key, e)])
            u = nearest_wall(houses, p) if shapely.contains_xy(yard, *p) else None
            if u is None or items_ground.name(p) not in ("asphalt", "paved", "path"):
                continue
            look = int(3 * rnd("ll", *key))
            row = [p + side_of(u) * (m - 1) * 2.1 for m in range(2 + int(3 * rnd("ln", *key)))]
            if all(shapely.contains_xy(yard, *c) and P.free(c, 1.2) and not len(tree.query(shapely.Point(c).buffer(1.4), predicate="intersects")) for c in row):
                for m, c in enumerate(row):
                    S.put("lunch_table", c, turned(u) + (rnd("lh", *key, m) - .5) * .08, (*key, "l", m), "school", look, r=1.0)
                break


def nearest_wall(houses, p, far=40):
    """Along the wall nearest to p."""
    best = None
    q = shapely.Point(p)
    for h in houses(q.buffer(far)):
        for r in [h.exterior]:
            C = np.array(r.coords)
            for a, b in zip(C, C[1:]):
                L = np.hypot(*(b - a))
                if L > 5:
                    s = np.clip((p - a) @ (b - a) / L, 0, L)
                    d = np.hypot(*(p - a - (b - a) / L * s))
                    if best is None or d < best[0]:
                        best = (d, (b - a) / L)
    return None if best is None else best[1]


def dogs(S, F):
    """Dogs that wait before a café or a shop, tied to a meter or a sign: their lead ends 0.62 m beside them (recipes_fauna.py)."""
    P, posts = S.P, []
    for f in (OUT / "props").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        D = json.loads(f.read_text())
        posts += [np.array([r[0] + i * 256, r[2] + j * 256]) for k in ("meter", "sign_post") for r in D.get(k, ())]
    if not posts:
        return
    posts = np.array(posts)
    n = 0
    for q in buildings_data.osm()["pois"]:
        t = q["tags"]
        chance = .20 if t.get("amenity") in ("cafe", "ice_cream") else .16 if t.get("shop") in ("bakery", "convenience", "deli", "greengrocer") else .05 if t.get("amenity") in ("bar", "pub", "restaurant", "fast_food") else .6 if t.get("shop") == "pet" else 0
        if not chance or q["geom"].is_empty:
            continue
        p = np.array(q["geom"].centroid.coords[0])
        key = ("dog", round(p[0], 1), round(p[1], 1))
        if rnd("is", *key) > chance or not S.here(p):
            continue
        d = np.hypot(*(posts - p).T)
        for i in np.argsort(d)[:5]:
            hit = F.at(posts[i], 10, lambda f: f[8] > 2.6) if d[i] < 18 else None
            if not hit or P.seen("dog", posts[i], 28):
                continue
            u = hit[0][3]
            done = False
            for s in ((1, -1) if rnd("s", *key) < .5 else (-1, 1)):      # it looks at the house or at the street
                c = posts[i] + u * s * .62
                if P.free(c, .19) and P.free(c + u * s * .3, .25) and S.put("dog", c, turned(u * s) + (rnd("h", *key) - .5) * .3, key, "animals", n * 5 + int(3 * rnd("l", *key)), size=1, ground={"sidewalk", "paved", "path"}):
                    P.block(c, .5)
                    n, done = n + 1, True
                    break
            if done:
                break


def streets(S):
    """Signs at the ends of the Slow Streets, and panels that tell a driver how fast it goes near a school."""
    g, _ = base()
    schools_ = shapely.STRtree([q["geom"] for q in buildings_data.osm()["pois"] if q["tags"].get("amenity") == "school"])
    for e in g.edges:
        L, name = e.line.len, (e.name or "").upper().rsplit(" ", 1)[0]
        if e.level or L < 40:
            continue
        mid = e.at(L / 2)
        if name in SLOW and SLOW[name][0] < mid[1] < SLOW[name][1] and (name != "GOLDEN GATE" or mid[0] < -1600) and (name != "PAGE" or -3400 < mid[0] < -400):
            look = int(5 * rnd("slow", name))
            for end in (0, 1):
                s = e.trim[0] + 2.6 if end == 0 else L - e.trim[1] - 2.6
                p, t = e.at(s, e.shift), e.line.tan(s)
                if S.here(p) and rnd("there", e.id, end) < .85:
                    S.put("slow_street", p, np.arctan2(*(-t if end == 0 else t)) + (rnd("sh", e.id, end) - .5) * .2, ("slow", e.id, end), "slow street", look + (rnd("sl", e.id, end) < .25), size=1)
        elif e.cls in ("secondary", "tertiary", "primary") and L > 60 and S.here(mid) and rnd("radar", e.id) < .3 and len(schools_.query(shapely.Point(mid).buffer(110), predicate="intersects")):
            s = L * (.35 + .3 * rnd("rs", e.id))
            p, ok = on_sidewalk([e.at(s, e.shift + e.width / 2 + .5)], .5)
            t = e.line.tan(s)
            if ok[0] and not any(np.hypot(*(p[0] - q)) < 260 for q in S.P.lone.get("radar_sign", ())) and S.put("radar_sign", p[0], np.arctan2(*-t), ("radar", e.id), "road", r=.35, size=1):
                S.P.lone.setdefault("radar_sign", []).append(p[0])


def chinatown(S, F, rooms):
    """Sacks and tubs before the shops, red altars beside the doors, lions and an urn where there is a temple."""
    P = S.P

    def lions(m, right, out, key, half=1.05, deep=.44):
        """a pair: the one with the ball stands to the right of who looks at the door"""
        look = 2 * int(2 * rnd("st", *key))
        a, b = m + right * half + out * deep, m - right * half + out * deep
        if P.free(a, .27, True) and P.free(b, .27, True) and items_ground.name(a) in ("sidewalk", "paved", "path") and items_ground.name(b) in ("sidewalk", "paved", "path"):
            return S.put("guardian_lion", a, np.arctan2(*out), (*key, 0), "temple", look, r=.4) and S.put("guardian_lion", b, np.arctan2(*out), (*key, 1), "temple", look + 1, r=.4)
        return False

    for q in buildings_data.osm()["pois"]:
        t = q["tags"]
        if t.get("amenity") != "place_of_worship" or t.get("religion") not in ("buddhist", "taoist") or q["geom"].is_empty:
            continue
        p = np.array(q["geom"].centroid.coords[0])
        hit = F.at(p, 30, lambda f: f[5] > 3.5 and f[8] > 2.2) if S.here(p) else None
        if hit:
            (_, _, a, u, out, L, _, _, d, _), s = hit
            key = ("temple", round(p[0]), round(p[1]))
            right = -side_of(out)
            for w in (s, L / 2, L * .3, L * .7):
                m = a + u * float(np.clip(w, 1.4, max(1.4, L - 1.4)))
                if lions(m, right, out, key):
                    break
            for w in (.5, .25, .75):
                if d > 2.8 and S.put("incense_urn", a + u * L * w + out * .62, 6.28 * rnd("uh", *key), (*key, "urn"), "temple", r=.45):
                    break
    for l in rooms.values():
        for r in l:
            m = r["m"]
            china, saigon = within(m, CHINA), within(m, SAIGON)
            if not (china or saigon) or not S.here(m):
                continue
            hit = F.at(m, 2.5, lambda f: f[8] > 2.2)
            if not hit:
                continue
            _, _, _, u, out, _, _, _, d, _ = hit[0]
            key, L = ("china", *r["key"]), r["L"]
            at = (r["door"] - m) @ u if r["door"] is not None else None
            if r["kind"] != 10 and at is not None and rnd("shrine", *key) < (.24 if china else .16):
                for s in ((1, -1) if rnd("ss", *key) < .5 else (-1, 1)):
                    if abs(at + s * .82) < L / 2 and S.put("street_shrine", m + u * (at + s * .82) + out * .16, np.arctan2(*out), (*key, "s"), "shrine", r=.24):
                        break
            if china and r["kind"] == 3 and at is not None and d > 2.6 and rnd("lions", *key) < .10:
                lions(m + u * at, -side_of(out), out, (*key, "l"))
            if china and r["kind"] in (0, 7) and d > 2.4 and rnd("dried", *key) < (.5 if r["name"] in (-1, 1, 81, 87) or r["kind"] == 7 else .25):
                look = int(7 * rnd("dl", *key))
                for k, s in enumerate(sorted(np.arange(-L / 2 + 1.0, L / 2 - .9, .95), key=lambda s: rnd("ds", *key, round(float(s), 2)))[:4]):
                    c = m + u * s + out * .47
                    if (at is None or abs(s - at) > 1.55) and all(P.free(c + u * e, .3) for e in (-.6, 0, .6)) and S.put("dried_goods", c, np.arctan2(*out), (*key, k), "sidewalk_shop", look + k, size=1):
                        for e in (-.7, 0, .7):
                            P.block(c + u * e, .45)
                        if L < 6 or rnd("two", *key) < .5:
                            break


@lru_cache(1)
def sea():
    return items_over.sea()


FLAT_PILES = {1: .062, 2: .062, 5: .062, 7: .062, 8: .062, 3: .242}      # looks of pile_cluster on which a bird can sit, and how high above the origin (1.6 m over the water)
FLAT_POSTS = {0: .53, 3: .73}                          # the same of dock_bollard, above its foot


def bird(S, p, y, h, key):
    kind = "pelican" if rnd("bird", *key) < .42 else "cormorant"
    return S.put(kind, p, h, (*key, "bird"), "animals", y=y)


def shore(S):
    """Along the quays: piles in the water with who sits on them, rods in a stand, and three floats full of sea lions."""
    P, at = S.P, sea()
    water = shapely.union_all([f[2] for f in pickle.loads((WORK / "surfaces.pkl").read_bytes())["faces"] if f[3] == "water"])
    shapely.prepare(water)
    lines = [q for g in shapely.get_parts(water) for q in (g.exterior, *g.interiors) if q.length > 40]
    edge = lambda p: min(p[0] - CORE[0], CORE[2] - p[0], p[1] - CORE[1], CORE[3] - p[1])  # noqa: E731
    floats = []
    for i, line in enumerate(lines):
        for m in range(int(line.length / 17)):
            key, s = ("shore", i, m), m * 17 + 14 * rnd("s", "shore", i, m)
            p, q = np.array(line.interpolate(s).coords[0]), np.array(line.interpolate(s + .8).coords[0])
            if edge(p) < 12 or not S.here(p) or np.hypot(*(q - p)) < .5:
                continue
            u = (q - p) / np.hypot(*(q - p))
            v = side_of(u)
            v = v if not shapely.contains_xy(water, *(p + v * 1.5)) else -v                 # towards the land
            quay = all(items_ground.name(p + v * e) in ("path", "paved", "asphalt", "sidewalk") for e in (.6, 1.9))
            if not quay:
                continue
            y = at(p - v * 1.6)
            if y is not None and rnd("pile", *key) < .24:
                look, c = int(9 * rnd("pl", *key)), p - v * (.75 + 1.1 * rnd("pd", *key))
                if shapely.contains_xy(water, *(c - v * .4)) and S.put("pile_cluster", c, 6.28 * rnd("ph", *key), key, "shore", look, r=.6, y=y + 1.6, size=1) and look in FLAT_PILES and rnd("sits", *key) < .5:
                    bird(S, c, y + 1.6 + FLAT_PILES[look] - .01, 6.28 * rnd("bh", *key), key)
            if rnd("rods", *key) < .085:
                for back in (.6, 1.4, 2.4, 3.4, 4.4):      # the ground falls away before many edges: the first level place behind it
                    h = on_ground([p + v * (back + e) + u * b for e in (0, .6, 1.2) for b in (-.8, .8)])
                    if np.isfinite(h).all() and np.ptp(h) < .12:
                        S.put("fishing_rods", p + v * back, np.arctan2(*v) + (rnd("rh", *key) - .5) * .2, key, "shore", r=.8, y=float(h.mean()) - .01)
                        break
            c = [p - v * 6.5 + u * a - v * b for a in (-13, 0, 13) for b in (-1.8, 1.8)]
            if y is not None and p[1] > 1400 and all(shapely.contains_xy(water, *e) and at(e) is not None for e in c):
                floats.append((rnd("float", *key), p - v * 6.5, u, y, key))
    made = []
    for _, c, u, y, key in sorted(floats, key=lambda e: e[0]):
        if len(made) == 3 or any(np.hypot(*(c - o)) < 420 for o in made) or any(np.hypot(c[0] - r[2], c[1] - r[4]) < 34 for r in P.tall):
            continue
        items_over.tall(P, "float_dock", 0, c, y, turned(u))
        made.append(c)
        a = -10.6
        k = 0
        while a < 10.8:
            b = (rnd("b", *key, k) - .5) * .9
            S.put("sea_lion", c + u * a + side_of(u) * b, 6.28 * rnd("h", *key, k), (*key, "lion", k), "animals", int(7 * rnd("l", *key)) + k * 3, y=y + .555)
            a += 1.35 + 1.1 * rnd("a", *key, k) + (2.2 if rnd("gap", *key, k) < .12 else 0)
            k += 1


def perch(S, p, y, look, key):
    """Now and then somebody sits on a bollard of the quay (items_sites.quays)."""
    if look in FLAT_POSTS and rnd("perch", *key) < .16:
        bird(S, p, y + FLAT_POSTS[look] - .005, 6.28 * rnd("ph", *key), key)


def posts(S):
    """Posts of plastic beside the lanes for bicycles that are kept apart from the cars (the city's class IV): in the hatched strip next to the parked cars, else on the line; none before driveways and at the corners.
    A street has one kind of them, here and there one is flattened, and not every block has any."""
    g, _ = base()
    apart = {str(q.get("cnn")) for q in layer("bike_network") if q.get("symbology") == "SEPARATED BIKEWAY"}
    f = WORK / "ground_ramps.pkl"
    cuts = pickle.loads(f.read_bytes())["ramps"] if f.exists() else []
    from scipy.spatial import cKDTree
    ct = cKDTree([c["p"] for c in cuts]) if cuts else None
    for e in g.edges:
        L = e.line.len
        if e.level or not e.onroad or L < 34 or not S.here(e.at(L / 2, 0.0)):
            continue
        for l, r in zip(e.lanes, e.lanes[1:]):
            k = {l.kind, r.kind}
            if "bike" not in k or len(k) < 2:
                continue
            bk, other = (l, r) if l.kind == "bike" else (r, l)
            side, sgn = 1 if bk.offset > e.shift else -1, 1 if l.kind == "bike" else -1
            track = e.bike.get(side) == "track"
            if not (track or e.cnn in apart and other.kind != "parking") or rnd("post", e.id, side) > .8:
                continue
            off = bk.offset + sgn * (bk.width / 2 - (.375 if other.kind == "parking" else .2))
            look = (0, 1, 0, 4, 1, 2)[int(6 * rnd("postk", e.name))]
            step = (7.2, 7.2, 9.6)[int(3 * rnd("posts", e.name))]
            for m, s in enumerate(np.arange(e.trim[0] + 7.5, L - e.trim[1] - 7.5, step)):
                p, t = e.at(s, off), e.line.tan(s)
                if ct is not None and any(abs((cuts[j]["p"] - p) @ t) < cuts[j]["w"] / 2 + 4.0 for j in ct.query_ball_point(p, 9)):
                    continue
                y = on_ground(np.array([p - t * 2.6, p, p + t * 2.6]), False)
                if not np.isfinite(y).all() or abs(y[0] + y[2] - 2 * y[1]) > .05 or items_ground.name(p) != "road" or not S.P.free(p, .1):
                    continue
                go = (y[2] - y[0]) / 5.2
                key = ("post", e.id, side, m)
                if S.P.put("flex_posts", p, float(y.mean()) - .004, turned(t), key, "road", ((3 if look in (0, 1) and rnd("flat", *key) < .12 else look) + .5) / S.P.cat["flex_posts"]["looks"], slope=t * go, size=1):
                    S.n["flex_posts"] = S.n.get("flex_posts", 0) + 1


def run(P, near, fronts, polys, rooms):
    S, F = Set(P, near), Fronts(fronts)
    ways, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    W = Ways(ways)
    tree = shapely.STRtree(polys)
    houses = lambda g: [polys[i] for i in tree.query(g, predicate="intersects")]  # noqa: E731
    green = shapely.STRtree([g for g, t in areas if t.get("leisure") in ("park", "garden", "dog_park", "nature_reserve", "common", "recreation_ground") or t.get("natural") in ("wood", "scrub", "grassland", "bare_rock", "beach", "cliff") or t.get("landuse") in ("forest", "recreation_ground")])
    wild = shapely.STRtree([g for g, t in areas if t.get("natural") in ("wood", "scrub", "grassland", "bare_rock", "cliff") or t.get("landuse") == "forest" or t.get("name") in HILLS])
    trees = []
    for f in (OUT / "props").glob("*.json"):
        i, j = map(int, f.stem.split("_"))
        for k, rows in json.loads(f.read_text()).items():
            if k in ("tree_pine", "tree_eucalyptus", "tree_cypress", "tree_redwood"):
                trees += [(k, np.array([r[0] + i * 256, r[2] + j * 256])) for r in rows]
    boards(S, W, green, wild)
    trails(S, W, wild)
    gardens(S, areas)
    schools(S, areas, houses)
    nature(S, W, ways, areas, trees)
    streets(S)
    posts(S)
    chinatown(S, F, rooms)
    dogs(S, F)
    shore(S)
    return S.n

