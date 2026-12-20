"""What stands behind the panes of shops: WORK/shops.json (buildings_doors.py) says where a room is; this fills its window, and in cafes and restaurants the first row of tables.

items_place.py calls `run(P)`. Rows of things in a shop have a tenth number, the byte of the shop's light (src/buildings/shopLight.ts): src/world/itemBuild.ts makes them as dark by day
and as bright at night as the room around them. The painted room begins 3 m behind the glass, so nothing stands deeper than that; beyond 27 m the panes are pictures.
"""
import json
import os

import numpy as np
import shapely

from common import WORK
from streets_base import rnd

OPEN = os.environ.get("WINDOWS", "1") == "1"
# shop kinds of src/buildings/layers.ts (SHOP_ROOMS): what stands on the floor behind the glass, and what on a plinth
WINDOW = {0: ("lamp_group ceramics_shelf toy_shelf book_display table_setting globe_desk", "cake_stand book_display toy_shelf"), 1: ("mannequin mannequin mannequin dress_form jeans_table", "shoe_display bag_display hat_stand jewel_bust"),
          2: ("bar_stool elephant_ear calathea_clump", "cake_stand coffee_grinder"), 3: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank", "lucky_cat"), 4: ("shell_chairs laundry_cart washer", ""),
          5: ("shell_chairs elephant_ear", "lucky_cat"), 6: ("easel_painting easel_painting small_bronze ceramics_shelf", ""), 7: ("fruit_stand basket_stack can_pyramid chip_rack soda_stack tv_wall", "lucky_cat"),
          8: ("bar_stool bottle_shelf arcade_cabinet", ""), 9: ("guitar_stand record_bin book_cart globe_desk hifi_stack", "book_display")}
ROWS = {"bar_stool": .62, "washer": .95, "mannequin": .82, "guitar_stand": .6}      # these come side by side, metres apart, all of one kind
ONCE = {"lucky_cat", "coffee_grinder", "tv_wall", "roast_window", "bottle_shelf", "fish_tank", "steamer_stack", "globe_desk", "hifi_stack", "table_setting", "jeans_table", "chip_rack", "laundry_cart", "can_pyramid", "arcade_cabinet"}
TURNED = {"shell_chairs"}      # who sits here looks into the shop
# farther in, 2.2 to 2.8 m behind the glass: what stands there, how far apart, how likely in a shop, how much of the length it takes
BACK = {4: ("dryer_bank", .81, .95, .8), 5: ("barber_station", 1.5, .95, .9), 7: ("drink_fridge", .74, .8, .5), 8: ("jukebox arcade_cabinet", .95, .7, .45)}
LAMPS = {1: .25, 2: .75, 3: .7, 5: .4, 6: .5, 8: .8, 9: .3}
PAPER = {0: .12, 3: .22}      # lanterns of paper instead


def street(a, b):
    """The way out of a shop front as a unit vector: a is the left end for who stands before it. (Masks can't tell: the fronts stand up to 2 m before the footprints of the map.)"""
    u = (b - a) / np.hypot(*(b - a))
    return np.array([u[1], -u[0]])


def behind(rooms):
    """Fronts that stand inside the room of another front of the same house (about one in a hundred): nobody dresses those."""
    lines = [shapely.LineString([r[2:4], r[4:6]]) for r in rooms]
    tree, dirs = shapely.STRtree(lines), [street(np.array(r[2:4]), np.array(r[4:6])) if r[2:4] != r[4:6] else np.zeros(2) for r in rooms]
    hid = set()
    for i, r in enumerate(rooms):
        a, b = np.array(r[2:4]), np.array(r[4:6])
        seen = 0
        for t in (.12, .31, .5, .69, .88):
            p = a + (b - a) * t
            seen += any(j != i and dirs[j] @ dirs[i] > .7 for j in tree.query(shapely.LineString([p + dirs[i] * .3, p + dirs[i] * 5.5]), predicate="intersects"))
        if seen >= 3:
            hid.add(i)
    return hid


def run(P, near=None):
    f = WORK / "shops.json"
    if not OPEN or not f.exists():
        return 0
    n = {}

    def put(what, p, y, h, key, shop, look=None):
        if what in P.cat and P.put(what, p, y, h, key, "shop_window", look, shop=shop):
            n[what] = n.get(what, 0) + 1
            return True
        return False

    rooms = [r for rows in json.loads(f.read_text()).values() for r in rows]
    hidden = behind(rooms)
    n["left out, behind another front"] = len(hidden)
    for i_, r in enumerate(rooms):
        if i_ in hidden:
            continue
        key, kind = ("shop", r[0], round(r[2]), round(r[3])), r[1]
        a, b = np.array(r[2:4]), np.array(r[4:6])
        L = np.hypot(*(b - a))
        if kind not in WINDOW or L < 1.6 or near and np.hypot(*(a - near[:2])) > near[2]:
            continue
        u = (b - a) / L
        out = street(a, b)                                                         # the room lies on the other side
        floor, glass, light, high = r[6], r[9], r[14], r[13] - r[6]
        h, door = float(np.arctan2(*out)), r[11]
        free = lambda at, w, d: door < 0 or np.hypot(at - door, d) > 1.6 and abs(at - door) > .85 + w / 2  # noqa: E731, B023
        floor_, bed = WINDOW[kind]
        theme = floor_.split()[int(rnd("theme", *key) * len(floor_.split()))]
        if rnd("dressed", *key) < .9:
            x, i, had = .3 + .4 * rnd("x", *key), 0, set()
            while x < L - .4 and i < 14:
                k = (*key, i)
                i += 1
                on_bed = bool(bed) and rnd("bed", *k) < .42
                names = bed.split() if on_bed else floor_.split()
                what = theme if not on_bed and rnd("same", *k) < .6 else names[int(rnd("w", *k) * len(names))]
                if what in had:
                    what = next((q for q in names if q not in had), None)
                if what is None:
                    x += .9
                    continue
                if what in ONCE:
                    had.add(what)
                c = P.cat[what]
                w = max(c["max"][0] - c["min"][0], P.cat["window_plinth"]["size"][0] if on_bed else 0)
                look = rnd("rl", *key, what) if what in ROWS else rnd("rl", *key, what) * .4 if what == "bottle_shelf" else None    # bars and restaurants have the shelves with bottles, not those with jars
                for m in range(1 + int(3 * rnd("m", *k)) if what in ROWS and not on_bed else 1):
                    at, deep = x + w / 2, glass + .28 + c["max"][2] + (.18 * rnd("dp", *k, m) if what in ("mannequin", "dress_form") else 0)
                    if at + w / 2 > L - .15:
                        x = L
                        break
                    if not free(at, w, deep):
                        x += .3
                        break
                    p, y = a + u * at - out * deep, floor
                    if on_bed:
                        put("window_plinth", a + u * at - out * (glass + .26 + P.cat["window_plinth"]["max"][2]), y, h, (*k, "bed"), light, rnd("pl", *key))
                        y += P.cat["window_plinth"]["size"][1]
                    turn = np.pi if what in TURNED else 0
                    put(what, p, y, h + turn + (rnd("t", *k, m) - .5) * (.5 if what in ("mannequin", "bar_stool", "lucky_cat") else .12), (*k, m), light, look)
                    x = at + max(w / 2 + .10, ROWS.get(what, 0) - w / 2)
                x += .1 + .7 * rnd("gap", *k)
        if kind in BACK and rnd("back", *key) < BACK[kind][2]:
            names, step, _, part = BACK[kind]
            names, m = names.split(), max(1, int((L * part - .3) / step))
            x = .15 + step / 2 + rnd("bx", *key) * max(0, L - .3 - m * step)
            for i in range(m):
                what = names[int(rnd("bw", *key, i) * len(names))]
                d = glass + 2.75 - P.cat[what]["max"][2] if what in P.cat else 0
                put(what, a + u * (x + i * step) - out * d, floor, h, (*key, "back", i), light, rnd("bl", *key) if len(names) == 1 else None)
                if what == "barber_station":
                    put("barber_chair", a + u * (x + i * step) - out * (glass + 1.55), floor, h + np.pi + (rnd("bt", *key, i) - .5) * .9, (*key, "seat", i), light, rnd("bc", *key))
        if kind in (2, 3) and L > 2.6:                                              # tables along the window, two chairs at each
            lt, lc = rnd("lt", *key), rnd("lc", *key)
            for i in range(int((L - .6) / 1.7)):
                at = .3 + (i + .5) * (L - .6) / int((L - .6) / 1.7)
                d = glass + 1.75
                if door >= 0 and abs(at - door) < 1.35 or rnd("tb", *key, i) < .15:
                    continue
                p = a + u * at - out * d
                put("cafe_table", p, floor, 6.28 * rnd("th", *key, i), (*key, "tb", i), light, lt)
                for s in (-1, 1):
                    put("cafe_chair" if kind == 2 or rnd("ck", *key) < .5 else "wood_chair", p + u * s * (.52 + .12 * rnd("pu", *key, i, s)), floor, float(np.arctan2(*(-u * s))) + (rnd("ct", *key, i, s) - .5) * .5, (*key, "ch", i, s), light, lc)
        if rnd("paper", *key) < PAPER.get(kind, 0) and high > 2.9:
            look, m = rnd("pn", *key) * (.4 if kind == 3 else .6) + (0 if kind == 3 else .4), max(1, round(L / 1.6))
            for i in range(m):
                put("paper_lanterns", a + u * (L * (i + .5) / m) - out * (glass + 1.0 + .5 * (i % 2)), floor + high, h, (*key, "paper", i), light, look)
        elif rnd("lamps", *key) < LAMPS.get(kind, 0) and high > 2.9:                   # the lowest hangs 1.45 m below the ceiling
            look = rnd("ll", *key)
            m = max(1, round(L / 2.6))
            for i in range(m):
                put("pendant_lamps", a + u * (L * (i + .5) / m) - out * (glass + (1.75 if kind in (2, 3) else .75)), floor + high, h, (*key, "lamps", i), light, look)
    P.n["windows"] = sum(n.values())
    return n


if __name__ == "__main__":
    import items_place
    P = items_place.Place()
    print(run(P))
