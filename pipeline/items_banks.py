"""Plants on the steep pieces and narrow strips of the lots (GROUND's WORK/ground_lot_banks.pkl: polygon, what grows there, 1 beside public stairs), and the tubs that the map knows of. Called by items_place.py.

mulch   the planting of a newer house: two shrubs in drifts and a low one in front, as far apart as they grow
ivy     ferns and weeds that come through, on a large bank a bramble or a toyon that nobody planted
weeds, meadow   tussocks and weeds as on untended ground (items_wild.py)
"""
import pickle

import numpy as np
import shapely

import items_ground
from common import WORK
from items_rnd import rnd
from items_ground import on_ground as ground
from streets_base import log

SHRUBS = "shrub_round shrub_round variegated_shrub nandina rockrose grevillea spreading_juniper hydrangea ceanothus breath_of_heaven camellia".split()
LOW = "lomandra agapanthus lavender_bush blue_fescue cranesbill lantana flax ground_cover sea_thrift".split()
THROUGH = {"ivy": (13.0, (("fern_clump", .34), ("dock_weeds", .24), ("sourgrass", .18), ("dandelions", .14), ("periwinkle_patch", .10))),
           "weeds": (6.5, (("bunch_grass", .38), ("dock_weeds", .22), ("wild_radish", .14), ("dandelions", .14), ("sourgrass", .12))),
           "meadow": (5.5, (("bunch_grass", .78), ("dock_weeds", .08), ("dandelions", .08), ("wild_radish", .06)))}
BUSH = {"ivy": ("blackberry", "toyon", "coffeeberry"), "weeds": ("fennel", "french_broom", "blackberry", "dead_brush"), "meadow": ("coyote_low", "sagebrush", "fennel")}


def scatter(g, step, key):
    """points on a loose grid inside g"""
    x0, z0, x1, z1 = g.bounds
    i, k = np.meshgrid(np.arange(int((x1 - x0) / step) + 1), np.arange(int((z1 - z0) / step) + 1))
    r = np.random.default_rng(abs(hash(tuple(int(round(v * 10)) for v in key))) % 2 ** 32)
    p = np.column_stack([x0 + (i.ravel() + .5 * (k.ravel() % 2) + .15 + .55 * r.random(i.size)) * step, z0 + (k.ravel() + .15 + .55 * r.random(i.size)) * step])
    return p[shapely.contains_xy(g, *p.T)]


def banks(P, cat, near=None):
    f, n = WORK / "ground_lot_banks.pkl", {}
    if not f.exists():
        return n
    for g, what, stairs in pickle.loads(f.read_bytes()):
        c = np.array(g.representative_point().coords[0])
        if near and np.hypot(*(c - near[:2])) > near[2] or what not in ("mulch", *THROUGH):
            continue
        g = g.buffer(-.45 if stairs else -.18)
        if g.is_empty or g.area < .4:
            continue
        shapely.prepare(g)
        o, key = g.boundary, ("bank", round(float(c[0]), 1), round(float(c[1]), 1))

        def put(kind, p, r, look=None, size=None, *k):
            y = float(ground(p[None])[0])
            if not np.isfinite(y) or P.indoors(p, y)[0] or items_ground.name(p) not in items_ground.SOFT or not P.free(p, r * .9):
                return
            e = .4
            h = ground(np.array([p + [e, 0], p - [e, 0], p + [0, e], p - [0, e]]))
            s = np.clip(np.nan_to_num(np.array([h[0] - h[1], h[2] - h[3]]) / (2 * e)), -.7, .7)
            q = (*key, round(float(p[0]), 2), round(float(p[1]), 2))
            if P.put(kind, p, y - .03, 6.28 * rnd("bh", *q), q, "bank", look, slope=s if cat[kind]["size"][1] < .75 else s * .25, size=size):
                P.block(p, r)
                n[what] = n.get(what, 0) + 1

        half = lambda k: .5 * np.sqrt(cat[k]["size"][0] * cat[k]["size"][2])  # noqa: E731
        if what == "mulch":
            some = lambda l, *k: (l := [q for q in l if q in cat])[int(rnd("bk", *key, *k) * len(l))]  # noqa: E731
            two, low = [some(SHRUBS, 0), some(SHRUBS, 1)], some(LOW, 2)
            looks = {k: rnd("bl", *key, k) for k in (*two, low)}
            for p in scatter(g, .8, (*c, 1)):
                side = float(o.distance(shapely.Point(p)))
                k = two[int(rnd("bd", *key, int(p[0] // 2.6), int(p[1] // 2.6)) * 2)] if side > .30 else low      # drifts of one kind
                r = half(k) * (.80 if k is not low else .72)
                if r > side + .25:
                    k, r = low, half(low) * .72
                if r <= side + .25 and rnd("bg", *key, round(float(p[0]), 1), round(float(p[1]), 1)) > .08:
                    put(k, p, r, (looks[k] + .3 * rnd("bq", *key, round(float(p[0]), 1))) % 1)
            continue
        room, mix = THROUGH[what]
        for p in scatter(g, 4.6, (*c, 2)) if g.area > 40 and not stairs else ():
            l = [k for k in BUSH[what] if k in cat]
            if l and rnd("bb", *key, round(float(p[0]), 1)) < .30:
                k = l[int(rnd("bs", *key, round(float(p[1]), 1)) * len(l))]
                if half(k) * .8 < o.distance(shapely.Point(p)):
                    put(k, p, half(k) * .7)
        for p in scatter(g, np.sqrt(room), (*c, 3)):
            u = rnd("bw", *key, round(float(p[0]), 1), round(float(p[1]), 1))
            for k, s in mix:
                u -= s
                if u <= 0:
                    break
            if k in cat:
                put(k, p, .3 * cat[k]["size"][0], None, round(.7 + .5 * rnd("bz", *key, round(float(p[0]), 1)), 3))
    log("plants on the banks of the lots", n)
    return n


def tubs(P, cat, near=None):
    """Tubs on squares that the map names (man_made=planter), up to 3 m2: a round or a square one with the same plant all along a row. Larger ones are beds."""
    _, areas = pickle.loads((WORK / "ground_osm.pkl").read_bytes())
    l = [(g, t) for g, t in areas if t.get("man_made") == "planter" and .3 < g.area < 3 and not int(t.get("layer", 0) or 0)]
    n = 0
    for g, t in l:
        c = np.array(g.centroid.coords[0])
        if near and np.hypot(*(c - near[:2])) > near[2]:
            continue
        q = np.array(g.minimum_rotated_rectangle.exterior.coords)
        a = (q[1] - q[0]) / max(1e-6, np.hypot(*(q[1] - q[0])))
        row = ("tub", int(c[0] // 45), int(c[1] // 45), round(g.area))                 # one sort for a square
        kinds = [k for k in (("half_barrel", "olive_pot", "citrus_pot") if g.area < 1.6 else ("half_barrel", "cypress_pot", "olive_pot")) if k in cat]
        k = kinds[int(rnd("tk", *row) * len(kinds))]
        side = np.sqrt(g.area)
        size = float(np.clip(side / max(cat[k]["size"][0] * .8, .3), .9, 1.3))
        if P.free(c, .3) and P.put(k, c, None, float(np.arctan2(a[0], a[1])), (*row, round(float(c[0]), 1), round(float(c[1]), 1)), "tub", rnd("tl", *row), size=size):
            P.block(c, side * .6)
            n += 1
    log("tubs that the map knows of", n, "of", len(l))
    return n
