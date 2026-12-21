"""Where the things of blender/items/recipes_city.py stand: rings of brick over the cisterns, alarm boxes at the corners and public toilets where OpenStreetMap has them, kiosks along the two
widest sidewalks, the carts and mowers of the parks, pedestals with power at the berths. Appliances at the kerb, trailers with cameras, compactors and farmers' tables are picked by weight like others.

items_sites.py calls `run`; the pedestals are set by items_over.harbours."""
import pickle
import re

import numpy as np
import osmium
import shapely

import items_ground
from common import RAW, WORK, ll_to_xz
from items_rnd import rnd
from streets_base import ground as on_ground
from streets_base import masks

RING, PIECES = 4.45, 24                                                                # as in recipes_city.py
SPIRAL = [np.zeros(2)] + [.32 * np.sqrt(q) * np.array([np.cos(2.4 * q), np.sin(2.4 * q)]) for q in range(1, 900)]


def nodes(inside):
    """[(x, z), tags] of what the city has set up itself"""
    keys = osmium.filter.KeyFilter("amenity", "emergency")
    out = []
    for o in osmium.FileProcessor(str(RAW / "osm" / "SanFrancisco.osm.pbf"), osmium.osm.NODE).with_filter(keys):
        p = np.array(ll_to_xz(o.lon, o.lat), float).ravel()[:2]
        if inside(p):
            out.append((p, dict(o.tags)))
    return out


def around(c, r, n):
    a = np.arange(n) * 2 * np.pi / n
    return c + r * np.column_stack([np.cos(a), np.sin(a)])


def kerb_side(p, back, reach=5.0):
    """The nearest point on the sidewalk `back` metres behind the kerb, and the way to the road; None: there is no such place."""
    curb = masks().curb
    for s in SPIRAL:
        q = p + s
        if np.hypot(*s) > reach:
            return None
        if abs(curb(*q) + back) < .09 and items_ground.name(q) == "sidewalk":
            e = .5
            g = np.array([curb(q[0] + e, q[1]) - curb(q[0] - e, q[1]), curb(q[0], q[1] + e) - curb(q[0], q[1] - e)])
            if np.hypot(*g) > .3:
                return q, g / np.hypot(*g)
    return None


def cisterns(P, there):
    """A ring of brick wherever a cistern lies under a crossing, all of it on the asphalt, with the iron lid in its middle."""
    n, done = 0, []
    for p, t in there:
        if t.get("emergency") != "cistern" and not (t.get("emergency") == "water_tank" and re.match("Cistern", t.get("name", ""))) or any(np.hypot(*(p - q)) < 14 for q in done):
            continue
        for s in SPIRAL[::3]:
            c = p + s
            rim = np.concatenate([around(c, RING + .35, 24), around(c, RING - .35, 12), [c]])
            if (items_ground.code(rim) == 1).all():
                break
        else:
            continue
        h = on_ground(rim)
        x = np.column_stack([rim - c, np.ones(len(rim))])
        if np.abs(h - x @ np.linalg.lstsq(x, h, rcond=None)[0]).max() > .12 or any(not P.free(q, .3, True) for q in rim[:24:3]):
            continue
        key = ("cistern", round(c[0], 1), round(c[1], 1))
        base, turn, k = [0, 0, 1, 1, 2, 4][int(6 * rnd("look", *key))], rnd("turn", *key), P.cat["cistern_ring"]["looks"]
        for i in range(PIECES):
            a = (i + turn) * 2 * np.pi / PIECES
            out, u = np.array([np.cos(a), np.sin(a)]), rnd("odd", *key, i)
            m = 3 if u < .05 else 5 if u < .13 else base
            q = c + out * RING
            P.put("cistern_ring", q, None, float(np.arctan2(*out)), (*key, i), "paving", (m + .5) / k, size=1)
        if P.free(c, .5, True):
            P.put("cistern_lid", c, None, 6.28 * turn, (*key, "lid"), "paving", None, size=1)
        P.block(c, .5)
        done.append(p)
        n += 1
    return n


def alarms(P, there):
    """Red boxes on posts behind the kerb; most in this city hang on a post of their own near a crossing."""
    n = 0
    for p, t in there:
        if t.get("emergency") != "fire_alarm_box":
            continue
        for back in (.55, .75, .4):
            at = kerb_side(p, back, 7)
            if at and P.free(at[0], .3):
                q, out = at
                key = ("alarm", round(q[0], 1), round(q[1], 1))
                if P.put("fire_alarm", q, None, float(np.arctan2(*(-out))) + (rnd("t", *key) - .5) * .1, key, "sidewalk"):
                    P.block(q, .3)
                    n += 1
                    break
    return n


def broad(p, r, on=("sidewalk", "paved")):
    """All of it on hard ground, nearly level, and not over the kerb"""
    rim = around(p, r, 10)
    return all(items_ground.name(q) in on for q in rim) and np.ptp(on_ground(rim)) < .16


def toilets(P, there):
    n = 0
    for p, t in there:
        if t.get("amenity") != "toilets" or t.get("access") in ("private", "customers", "employees", "key", "permit") or t.get("indoor") or t.get("level", "0") not in ("0", "1") or t.get("building") or items_ground.name(p) not in ("sidewalk", "paved", "road"):
            continue
        for back in (1.75, 2.1, 2.6):
            at = kerb_side(p, back, 9)
            if at and P.free(at[0], 1.5) and broad(at[0], 1.5):
                q, out = at
                key = ("toilet", round(q[0], 1), round(q[1], 1))
                if P.put("street_toilet", q, None, float(np.arctan2(*(-out))), key, "sidewalk"):
                    P.block(q, 1.7)
                    n += 1
                    break
    return n


# where the sidewalks are wide enough for a kiosk: from, to in lat/lon, metres from one to the next
WIDE = (((37.79370, -122.39590), (37.77560, -122.41880), 150), ((37.79520, -122.39420), (37.80790, -122.41600), 240), ((37.80800, -122.41750), (37.80640, -122.42330), 130))


def kiosks(P, inside):
    n = 0
    for i, (a, b, step) in enumerate(WIDE):
        a, b = (np.array(ll_to_xz(lo, la), float).ravel()[:2] for la, lo in (a, b))
        L = np.hypot(*(b - a))
        u = (b - a) / L
        v = np.array([u[1], -u[0]])
        for m in range(int(L / step)):
            key = ("kiosk", i, m)
            c = a + u * step * (m + .2 + .6 * rnd("s", *key))
            if not inside(c):
                continue
            for q in range(26):
                p = c + u * 2.5 * (q // 2) * (-1) ** (q // 4) + v * (1 if (q + (rnd("side", *key) < .5)) % 2 else -1) * 15
                at = next((at for back in (2.0, 2.4) if (at := kerb_side(p, back, 8)) and P.free(at[0], 1.7) and broad(at[0], 1.65) and items_ground.name(at[0] - at[1] * 3.6) in ("sidewalk", "paved")), None)
                if at and P.put("street_kiosk", at[0], None, float(np.arctan2(*(-at[1]))), key, "sidewalk"):
                    P.block(at[0], 1.9)
                    n += 1
                    break
    return n


def gardeners(P, inside):
    """A little truck beside a path of the larger parks, and a mower on the grass that has just been cut."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    n = dict(carts=0, mowers=0)
    for g, t in areas:
        if t.get("leisure") not in ("park", "golf_course", "recreation_ground", "nature_reserve", "pitch") or g.area < 9000 or t.get("access") == "private" and t["leisure"] != "golf_course":
            continue
        x0, z0, x1, z1 = g.bounds
        shapely.prepare(g)
        for what, name, on, r, share in (("utility_cart", "carts", ("path", "paved"), 1.1, .8), ("ride_mower", "mowers", ("lawn", "park"), 1.6, .5)):
            for i in range(1 + min(4, int(g.area // 90000))):
                if rnd(what, t["osm"], i) > share or what == "ride_mower" and t["leisure"] == "nature_reserve":
                    continue
                for q in range(140):
                    key = (what, t["osm"], i, q)
                    p = np.array([x0 + (x1 - x0) * rnd("x", *key), z0 + (z1 - z0) * rnd("z", *key)])
                    if not inside(p) or not shapely.contains_xy(g, *p) or not P.free(p, r) or not broad(p, r, on):
                        continue
                    if P.put(what, p, None, 6.28 * rnd("h", *key), key, "park"):
                        P.block(p, 1.5)
                        n[name] += 1
                        break
    return n


def run(P, near):
    if "cistern_ring" not in P.cat:
        return 0
    inside = lambda p: not near or np.hypot(p[0] - near[0], p[1] - near[1]) < near[2]  # noqa: E731
    there = nodes(inside)
    return dict(cisterns=cisterns(P, there), alarms=alarms(P, there), toilets=toilets(P, there), kiosks=kiosks(P, inside), **gardeners(P, inside))
