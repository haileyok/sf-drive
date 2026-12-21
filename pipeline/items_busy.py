"""Where the things of blender/items/recipes_shift.py and recipes_leisure.py stand: film crews, surveyors and trailers at the kerb, movers, those who sweep, collect and bring the post,
tacos in the evening, boxes for ballots, lockers for bicycles, barrels before bars, boards in the gutter before garages, music, nets and geese on the lawns, herons at the ponds, parrots on the wires.

items_sites.py calls `run` when the kinds are in the catalogue. Banners on side walls and owls on roofs: src/buildings/dev/fixtures.ts."""
import json
import pickle

import numpy as np
import shapely

import buildings_data
import items_corner
import items_ground
from common import OUT, WORK, ll_to_xz
from items_wheels import rest
from items_rnd import rnd
from streets_base import ground as on_ground
from streets_base import masks, tree_of

TACOS = {"Mission Street", "24th Street", "Valencia Street", "16th Street", "Geary Boulevard", "South Van Ness Avenue", "Folsom Street", "Harrison Street", "Bryant Street", "San Bruno Avenue", "Potrero Avenue", "11th Street", "Cesar Chavez Street"}
TOWED = {"tow_compressor": (1.55, .78), "reel_trailer": (2.2, .80), "wood_chipper": (3.5, 1.10)}
PARROTS = ((37.8020, -122.4060, 420), (37.7955, -122.3965, 350), (37.7600, -122.4275, 420), (37.7900, -122.4450, 300), (37.8040, -122.4210, 260))      # lat, lon, metres


BASE = {"film_light": 6, "film_set": 5, "cable_ramp": 4, "moving_pads": 4, "roll_cage": 6}                                # looks before the ones that are only painted anew (AGAIN in itemkit.py)


def one(P, kind, m, *key):
    """Look m of a kind, or the same painted anew."""
    n = P.cat[kind]["looks"]
    l = range(int(m), n, BASE[kind])
    return (l[int(rnd("paint", kind, *key) * len(l))] + .5) / n


def left(runs, cell, key, ok=lambda r: True):
    """One free piece of kerb for every square of `cell` metres, in a fixed order."""
    best = {}
    for r in runs:
        if ok(r):
            best.setdefault((int(r["c"][0] // cell), int(r["c"][1] // cell)), []).append(r)
    for c, l in sorted(best.items()):
        yield c, min(l, key=lambda r: rnd(key, *r["key"]))


def still(P, r, n=1.0):
    return all(P.free(r["c"] + r["go"] * e * r["L"], n) for e in (-.3, 0, .3))


def films(P, runs, Scene):
    """A crew for a day: lamps and carts in the parking lane between cones, chairs and the camera on the walk, a sill over the cables. A dozen in the city, far apart."""
    n, there = 0, []
    for r in sorted((r for r in runs if r["L"] > 17), key=lambda r: rnd("film", *r["key"])):
        if len(there) >= 13:
            break
        if any(np.hypot(*(r["c"] - q)) < 800 for q in there) or not still(P, r):
            continue
        key = ("film", *r["key"])
        S = Scene(P, r["c"], r["out"], key, "film")
        L, s, look = min(r["L"] - 1, 22), 1 if rnd("fs", *key) < .5 else -1, lambda k, i: one(P, k, i, *key)
        big = 0 if rnd("big", *key) < .5 else 5
        if not S.put("film_light", s * (-L / 2 + 3.2), -.15, np.pi + s * .5, look=look("film_light", big), jitter=.1):
            continue
        there.append(r["c"])
        n += 1
        u = -L / 2 + 6.2
        for i, (kind, m) in enumerate((("film_set", 3), ("film_set", 2), ("film_light", 4), ("film_set", 4), ("film_light", 3), ("film_set", 3))):
            w = max(P.cat[kind]["max"][0], .6)
            if u + 2 * w > L / 2 - .8:
                break
            n += S.put(kind, s * (u + w), -.25 - .2 * rnd("fv", *key, i), np.pi + .5 * (rnd("ft", *key, i) - .5), look=look(kind, m), jitter=.15)
            u += 2 * w + .5
        for i, e in enumerate((-L / 2 + .3, -L / 2 + .9, L / 2 - .3)):
            S.put("traffic_cone", s * e, .2 + .3 * (i == 1), look=1)
        for i in range(4):
            S.put("traffic_cone", s * (-L / 2 + 3 + i * (L - 6) / 3), min(r["road"], 1.1) - .15, look=1)
        v = -r["kerb"]
        n += S.put("cable_ramp", s * (L / 2 - 1.5), v - 1.75, np.pi / 2, look=look("cable_ramp", 0), jitter=.02)
        n += S.put("film_set", s * (-L / 2 + 5.0), v - .85, np.pi, look=look("film_set", 0))
        n += S.put("film_set", s * (-L / 2 + 7.3), v - .85, np.pi, look=look("film_set", 1), jitter=.2)
        S.put("film_light", s * (-L / 2 + 10.4), v - .75, np.pi, look=look("film_light", 1 if rnd("sf", *key) < .5 else 2), jitter=.1)
    return n


def surveys(P, runs, Scene):
    """The instrument on the walk near the kerb, the pole with the prism twelve metres on, both looking at each other."""
    n = 0
    for c, r in left(runs, 480, "sv"):
        if rnd("sv?", *c) > .36:
            continue
        S = Scene(P, r["c"], r["out"], ("survey", *r["key"]), "survey")
        v, k, w = -r["kerb"] - .62, 1 if rnd("sk", *c) < .5 else -1, rnd("sl", *c) < .7
        if S.put("survey_tripod", -6 * k, v, np.pi / 2 * k, look=.17 if w else .83):
            n += 1
            n += S.put("survey_tripod", 6 * k, v, -np.pi / 2 * k, look=.5) if w else 0
            S.put("traffic_cone", -7.3 * k, v + .1, look=1)
    return n


def towed(P, runs, Scene, trees):
    """At the kerb on one axle: a compressor, a drum of cable, and where there are trees the shredder of those who cut them."""
    n, tr = 0, tree_of([t[0] for t in trees])
    for c, r in left(runs, 290, "tw", lambda r: r["L"] > 9.5 and still(P, r)):
        q = rnd("tw?", *c)
        if q > .46:
            continue
        near = len(tr.query_ball_point(r["c"], 16))
        kind = "wood_chipper" if near >= 2 and q < .26 and r["L"] > 9.6 else "tow_compressor" if q < .32 else "reel_trailer"
        a, b = TOWED[kind]
        key = ("tow", *r["key"])
        if not rest(P, kind, r["c"] - r["out"] * (r["kerb"] - b - .24), r["go"], key, "left at the kerb", half=(a, b)):
            continue
        n += 1
        S = Scene(P, r["c"], r["out"], key, "street_work")
        k = np.sign(S.along @ r["go"]) or 1
        for i in range(3):
            S.put("traffic_cone", -k * (a + 1.4 + 1.1 * i), .55 - .55 * i, look=1)
        S.put("traffic_cone", k * (a + .9), .3, look=1)
        if kind == "tow_compressor":
            S.put("jackhammer", -k * .9, -r["kerb"] - .55, look=rnd("jh", *key))
        elif kind == "reel_trailer" and rnd("mh", *key) < .6:
            S.put("barricade", -k * (a + .75), -.3, np.pi / 2)
    return n


def movers(P, runs, Scene, away):
    n = 0
    for c, r in left(runs, 250, "mv", lambda r: away(r["c"])):
        if rnd("mv?", *c) > .32:
            continue
        key = ("move", *r["key"])
        S, k, i0 = Scene(P, r["c"], r["out"], key, "sidewalk_home"), 1 if rnd("mk", *c) < .5 else -1, int(4 * rnd("ml", *c))
        for i in range(2 + (rnd("mn", *c) < .5)):
            n += S.put("moving_pads", k * 1.75 * i, -r["kerb"] - .62 - .2 * rnd("my", *c, i), np.pi + .5 * (rnd("mt", *c, i) - .5), look=one(P, "moving_pads", (i0 + i) % 4, *c, i))
        if hasattr(P, "lorries"):                                                      # what they came with
            P.lorries.put(r, "box_truck:6,0,4" if rnd("mb", *c) < .7 else "box_truck:0,4", (*key, "van"), "lorries", False)
        S.put("hand_truck", k * -1.3, -r["kerb"] - .6, 6.28 * rnd("mh", *c))
        S.put("sofa" if "sofa" in P.cat else "wood_chair", k * 5.9, -r["kerb"] - .75, np.pi)
    return n


def rounds(P, runs, Scene, away, F, by):
    """Those who are on their round: they push along the walk, so they stand near the kerb and in its direction."""
    n = 0
    for what, cell, chance, ok in (("can_cart", 380, .55, lambda r: True), ("sweeper_cart", 390, .6, lambda r: not away(r["c"])), ("mail_cart", 330, .6, lambda r: True)):
        for c, r in left(runs, cell, what, ok):
            if rnd(what, *c) > chance:
                continue
            S = Scene(P, r["c"], r["out"], (what, *r["key"]), "sidewalk")
            for i in range(4):
                if S.put(what, (rnd("ru", *c, i) - .5) * (r["L"] - 2), -r["kerb"] - .72, (np.pi / 2 if rnd("rt", *c) < .5 else -np.pi / 2) + (rnd("rj", *c) - .5) * .5):
                    n += 1
                    break
    for kind, chance in (("supermarket", .6), ("greengrocer", .55), ("bakery", .4), ("alcohol", .3), ("convenience", .10)):       # the van has just been
        for p, t in by.get(kind, ()):
            key = ("cage", kind, round(p[0]), round(p[1]))
            hit = F.at(p, 26, lambda f: f[8] > 2.7) if rnd("is", *key) < chance else None
            if not hit:
                continue
            (_, _, a, u, out, L, _, _, d, _), s = hit
            S = Scene(P, a + u * s + out * (d - .55), -out, key, "at a shop")
            m = {"bakery": 3, "greengrocer": 2}.get(kind, int(6 * rnd("cl", *key)))
            for i in range(1 + int(2.6 * rnd("cn", *key))):
                n += S.put("roll_cage", (1.0 if rnd("cs", *key) < .5 else -1.0) * (.6 + i * 1.02), 0, .5 * (rnd("ct", *key, i) - .5), look=one(P, "roll_cage", m if i == 0 or kind == "bakery" else int(6 * rnd("cm", *key, i)), *key, i))
    return n


def tacos(P, runs, Scene):
    """Under a roof of canvas in the parking lane, open towards the walk; at least 330 m apart."""
    n, there = 0, []
    for r in sorted((r for r in runs if r["name"] in TACOS and r["L"] > 9), key=lambda r: rnd("taco", *r["key"])):
        if len(there) >= 18 or any(np.hypot(*(r["c"] - q)) < 330 for q in there) or not still(P, r):
            continue
        key = ("taco", *r["key"])
        S = Scene(P, r["c"], r["out"], key, "food trucks")
        k = P.cat["taco_stand"]["looks"]
        near = {m for q, m in there_looks(P, "taco_stand", r["c"], 1500)}
        m = next((m for m in np.argsort([rnd("tl", *key, e) for e in range(k)]) if m not in near), 0)
        if not S.put("taco_stand", 0, 1.32 - r["kerb"], np.pi, look=(int(m) + .5) / k, jitter=.02):
            continue
        there.append(r["c"])
        n += 1
        for i, (u, v) in enumerate(((-2.4, .5), (2.4, .5), (-2.3, -.4), (2.3, -.4))):
            S.put("traffic_cone", u, v, look=1)
        for i in range(3):
            S.put("monobloc_chair" if rnd("tc", *key) < .5 else "folding_chair", (3.3 + .75 * i) * (1 if rnd("ts", *key) < .5 else -1), -r["kerb"] - .45, .4 * (rnd("tt", *key, i) - .5), look=rnd("tw", *key))
        S.put("bin_black", -2.7, -r["kerb"] - .5, np.pi)
    return n


def there_looks(P, kind, p, far):
    """(place, look) of every one of a kind within `far` metres; for the few that are rare."""
    for (k, i, j), l in P.used.items():
        if k == kind:
            for x, z, m in l:
                if np.hypot(x - p[0], z - p[1]) < far:
                    yield (x, z), m


def at_wall(P, F, p, what, key, far=30, back=.04, look=None, deep=1.4, place="at an address"):
    """Its back against the front that belongs to an address, beside the door; the walk stays `deep` metres wide before it."""
    c = P.cat[what]
    w, d = (c["max"][0] - c["min"][0]) / 2, c["max"][2] - c["min"][2]
    hit = F.at(p, far, lambda f: f[5] > 2 * w + 1.2 and f[8] > d + deep)
    if not hit:
        return False
    (_, _, a, u, out, L, _, _, _, _), s = hit
    for e in (0, 1.6, -1.6, 2.6, -2.6, 3.8, -3.8, 5.2, -5.2, 7, -7):
        q = a + u * (s + e) + out * (back + d / 2)
        if w + .1 < s + e < L - w - .1 and all(P.free(q + u * w * t, max(.25, d / 2)) for t in (-.8, 0, .8)) and (deep < 1.8 or P.passage(a + u * (s + e), u, out, w, back + d)) and P.put(what, q, None, float(np.arctan2(*out)), (*key, e), place, look):
            for t in np.linspace(-w, w, max(2, int(2 * w / .8))):
                P.block(q + u * t, d / 2 + .05)
            return True
    return False


def addresses(P, F, by, Scene):
    n = dict(ballot=0, lockers=0, barrels=0, drums=0)
    seen = []
    for kind, chance in (("library", 1), ("townhall", 1), ("post_office", .35), ("community_centre", .45), ("fire_station", .4)):
        for p, t in by.get(kind, ()):
            key = ("ballot", round(p[0]), round(p[1]))
            if rnd("is", *key) < chance and not any(np.hypot(*(p - q)) < 350 for q in seen) and at_wall(P, F, p, "ballot_box", key, 40):
                seen.append(p)
                n["ballot"] += 1
    seen = []
    for p, t in sorted((*by.get("station", ()), *by.get("bus_station", ()), *by.get("ferry_terminal", ())), key=lambda q: tuple(q[0])):
        key = ("station", round(p[0]), round(p[1]))
        if any(np.hypot(*(p - q)) < 220 for q in seen):
            continue
        seen.append(p)
        if rnd("lk", *key) < .8 and at_wall(P, F, p, "bike_lockers", key, 90, look=rnd("ll", *key), deep=1.8):
            n["lockers"] += 1
        hit = F.at(p, 70, lambda f: f[8] > 4.2) if rnd("dr", *key) < .7 else None      # somebody plays for the people who come up
        if hit:
            (_, _, a, u, out, L, _, _, d, _), s = hit
            n["drums"] += Scene(P, a + u * s + out * (d - 1.35), -out, key, "busker").put("drum_set", 0, 0, look=rnd("dl", *key))
    for kind, chance in (("bar", .34), ("pub", .36), ("wine", .8), ("nightclub", .3)):
        for p, t in by.get(kind, ()):
            key = ("barrel", round(p[0]), round(p[1]))
            if rnd("is", *key) < chance:
                m = rnd("bl", *key)
                if at_wall(P, F, p, "barrel_table", key, 16, .10, m, 1.15, "restaurant"):
                    n["barrels"] += 1 + (rnd("two", *key) < .5 and at_wall(P, F, p, "barrel_table", (*key, 2), 16, .10, m, 1.15, "restaurant"))
    return n


def lawns(P, inside, Scene, on):
    """On the lawns of the parks: music, a net, geese; never on a slope one couldn't play on."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = {}
    for g, t in areas:
        if not (t.get("leisure") in ("park", "common") or t.get("landuse") == "recreation_ground") or g.area < 9000 or t.get("access") == "private" or t.get("name") in ("Twin Peaks", "Corona Heights Park", "Bernal Heights Park", "Glen Canyon Park"):
            continue
        shapely.prepare(g)
        x0, z0, x1, z1 = g.bounds
        for what, per, most, room in (("volleyball_net", 24000, 6, 5.5), ("dj_table", 60000, 2, 2.6), ("drum_set", 70000, 2, 1.8), ("geese", 26000 if g.area > 20000 else 1e9, 8, 2.0), ("small_birds", 9000, 14, 1.0)):
            many = min(most, g.area / per)
            for i in range(int(many) + (rnd("bm", what, t["osm"]) < many % 1)):
                key = ("busy", what, t["osm"], i)
                for q in range(16):
                    p = np.array([x0 + (x1 - x0) * rnd("x", *key, q), z0 + (z1 - z0) * rnd("z", *key, q)])
                    if not shapely.contains_xy(g, *p) or not inside(p) or not all(on("grass", p + room * np.array(d)) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                        continue
                    h = on_ground([p + room * np.array(d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))])
                    if np.ptp(h) > .10 * 2 * room:
                        continue
                    a = 6.28 * rnd("h", *key)
                    if Scene(P, p, (np.sin(a), np.cos(a)), key, "park").put(what, 0, 0):
                        n[what] = n.get(what, 0) + 1
                        break
    return n


def herons(P, inside):
    """At the edge of ponds and marshes, a step from the water and looking at it; one for 160 m of bank."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = 0
    for g, t in areas:
        if t.get("natural") not in ("water", "wetland") or not 500 < g.area < 90000 or t.get("water") in ("reservoir", "basin", "fountain"):
            continue
        shapely.prepare(g)
        for line in [p.exterior for p in shapely.get_parts(g) if p.geom_type == "Polygon"]:
            for i in range(int(line.length // 80) + 1):
                key = ("heron", t["osm"], round(line.length), i)
                if rnd("is", *key) > .5:
                    continue
                for q in range(8):
                    s = 80 * (i + rnd("s", *key, q))
                    p, p2 = np.array(line.interpolate(s).coords[0]), np.array(line.interpolate(s + .8).coords[0])
                    if np.hypot(*(p2 - p)) < .4 or not inside(p):
                        continue
                    u = (p2 - p) / np.hypot(*(p2 - p))
                    v = np.array([u[1], -u[0]])
                    v = v if not shapely.contains_xy(g, *(p + v)) else -v
                    e = p + v * (.45 + .7 * rnd("e", *key, q))
                    if items_ground.name(e) in ("house", "water", "road") or not P.free(e, .5):
                        continue
                    if P.put("heron", e, None, float(np.arctan2(*-v)) + 1.6 * (rnd("h", *key) - .5), key, "animals"):
                        P.block(e, .5)
                        n += 1
                        break
    return n


def parrots(P, near):
    """A row of them on a wire where it hangs level: often where the flocks live, seldom elsewhere."""
    import sfm
    home = [(np.array(ll_to_xz(b, a)), r) for a, b, r in PARROTS]
    n = 0
    for f in sorted((OUT / "wires").glob("*.sfm")):
        i, j = map(int, f.stem.split("_"))
        if near and np.hypot((i + .5) * 256 - near[0], (j + .5) * 256 - near[1]) > near[2] + 190:
            continue
        for m in sfm.read(f):
            p, d, w = (np.asarray(m[k], float)[::2] for k in ("position", "dir", "uv"))
            c = np.flatnonzero(np.abs(d[:, 1]) < .03)
            if not len(c):
                continue
            x = p[c][:, [0, 2]] + (i * 256, j * 256)
            wild = np.any([np.hypot(*(x - q).T) < r for q, r in home], 0)
            for q in range(3):
                key = ("parrots", i, j, q)
                l = c[wild] if wild.any() else c
                if rnd("is", *key) > (.40 if wild.any() else .02):
                    continue
                e = l[int(rnd("at", *key) * len(l))]
                a = p[e, [0, 2]] + (i * 256, j * 256)
                h = float(np.arctan2(d[e, 0], d[e, 2]))
                if P.put("parrots", a, float(p[e, 1]) + float(w[e, 1]) * .5, h, key, "over", slope=(d[e, 0] * d[e, 1], d[e, 2] * d[e, 1])):
                    n += 1
    return n


def gutters(P, inside):
    """Boards and wedges in the gutter before one garage in seven of those whose kerb nobody has lowered; nearly flat streets only."""
    f, g = WORK / "driveways.json", WORK / "ground_ramps.pkl"
    if not f.exists() or not g.exists():
        return 0
    cuts = tree_of([r["p"] for r in pickle.loads(g.read_bytes())["ramps"]])
    n, m = 0, masks()
    for x, z, w, h in json.loads(f.read_text()):
        p, key = np.array([x, z]), ("gutter", x, z)
        if rnd("is", *key) > .15 or not inside(p):
            continue
        out = np.array([np.sin(h), np.cos(h)])
        s = np.arange(.6, 9, .1)
        q = p + out * s[:, None]
        c = m.curb(q[:, 0], q[:, 1])
        i = int(np.argmax(c > 0))
        if c[i] <= 0 or i == 0 or c[i - 1] < -.4:
            continue
        k = q[i - 1] + out * (.1 * -c[i - 1] / max(1e-6, c[i] - c[i - 1]))                      # where the kerb is
        if cuts.query_ball_point(k, 2.6) or not all(P.free(k + out * .3 + np.array([out[1], -out[0]]) * e, .3, True) for e in (-1.1, 0, 1.1)):
            continue
        y = on_ground([k + out * .5, k - out * .5])
        if not .05 < y[1] - y[0] < .22:                                                       # there has to be a step
            continue
        if P.put("gutter_ramp", k + out * .05, None, float(np.arctan2(*out)), key, "road"):
            P.block(k + out * .25, .5)
            n += 1
    return n


def run(P, near, fronts, runs, F, Scene, trees):
    if "film_light" not in P.cat:
        return 0
    inside = lambda p: not near or np.hypot(p[0] - near[0], p[1] - near[1]) < near[2]  # noqa: E731
    by, away = {}, items_corner.quiet(P)
    for q in buildings_data.osm()["pois"]:
        t = q["tags"]
        if q["geom"].is_empty:
            continue
        p = np.array(q["geom"].centroid.coords[0])
        if inside(p):
            for k in ("amenity", "shop"):
                if k in t:
                    by.setdefault(t[k], []).append((p, t))
            if t.get("public_transport") == "station" or t.get("railway") == "station":
                by.setdefault("station", []).append((p, t))
    done = dict(films=films(P, runs, Scene))
    done["tacos"] = tacos(P, [r for r in runs if P.free(r["c"], 1.0)], Scene)
    done["towed"] = towed(P, [r for r in runs if P.free(r["c"], 1.0)], Scene, trees)
    done["surveys"] = surveys(P, runs, Scene)
    done["movers"] = movers(P, runs, Scene, away)
    done["rounds"] = rounds(P, runs, Scene, away, F, by)
    done["addresses"] = addresses(P, F, by, Scene)
    done["lawns"] = lawns(P, inside, Scene, P.on)
    done["herons"] = herons(P, inside)
    done["parrots"] = parrots(P, near)
    done["gutters"] = gutters(P, inside)
    return done
