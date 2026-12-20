"""What stands behind the panes of shops: WORK/shops.json (buildings_doors.py) says where a room is, this fills its window and, in cafes, the counter.

items_place.py calls `run(P)`. OPEN stays False until the glass lets things behind it through (BUILDINGS); before that they would only cost triangles.
"""
import json

import numpy as np

from common import WORK
from streets_base import masks, rnd

OPEN = False
# shop kinds of src/buildings/layers.ts (SHOP_ROOMS): what stands on the floor behind the glass, and what on a plinth
WINDOW = {0: ("lamp_group ceramics_shelf toy_shelf", "cake_stand book_display"), 1: ("mannequin mannequin dress_form", "shoe_display bag_display hat_stand jewel_bust"), 2: ("bar_stool pastry_case", "cake_stand coffee_grinder"),
          3: ("bar_stool roast_window bottle_shelf", "lucky_cat"), 4: ("washer", ""), 5: ("barber_chair barber_chair", "lucky_cat"), 6: ("ceramics_shelf lamp_group dress_form", "jewel_bust"),
          7: ("fruit_stand tv_wall basket_stack", "lucky_cat cake_stand"), 8: ("bar_stool bottle_shelf", ""), 9: ("guitar_stand record_bin book_cart", "book_display")}
ROWS = {"bar_stool": .62, "washer": .68, "mannequin": .8, "barber_chair": 1.25}           # these come side by side, metres apart


def run(P):
    f = WORK / "shops.json"
    if not OPEN or not f.exists():
        return 0
    n = 0
    for rows in json.loads(f.read_text()).values():
        for r in rows:
            key, kind = ("shop", r[0], round(r[2]), round(r[3])), r[1]
            floor_, bed = WINDOW.get(kind, ("", ""))
            if not floor_ or rnd("lit", *key) < .12:
                continue
            a, b = np.array(r[2:4]), np.array(r[4:6])
            L = np.hypot(*(b - a))
            u = (b - a) / L
            out = np.array([u[1], -u[0]])                                              # the room lies on the other side
            if masks().in_building(*(a + u * L / 2 + out * .6)):
                out = -out
            x = .35
            i = 0
            while x < L - .5:
                k = (*key, i)
                i += 1
                on_bed = bed and rnd("bed", *k) < .4
                names = (bed if on_bed else floor_).split()
                what = names[int(rnd("w", *k) * len(names))]
                c = P.cat[what]
                w = c["max"][0] - c["min"][0]
                for m in range(1 + int(3 * rnd("m", *k)) if what in ROWS else 1):
                    at = x + w / 2
                    if at + w / 2 > L - .2 or r[11] >= 0 and abs(at - r[11]) < 1.0 + w / 2:
                        x += .5
                        break
                    p = a + u * at - out * (r[9] + .22 + c["max"][2])
                    y = r[6]
                    if on_bed:
                        P.put("window_plinth", a + u * at - out * (r[9] + .2 + P.cat["window_plinth"]["max"][2]), y, np.arctan2(*out), (*k, "bed"), "shop_window", rnd("pl", *key))
                        y += .5
                    P.put(what, p, y, np.arctan2(*out) + (rnd("t", *k, m) - .5) * .3, (*k, m), "shop_window")
                    n += 1
                    x = at + max(w / 2 + .12, ROWS.get(what, 0) - w / 2)
                x += .3 + 1.1 * rnd("gap", *k)
    return n
