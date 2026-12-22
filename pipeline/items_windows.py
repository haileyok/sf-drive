"""What stands behind the panes of shops: WORK/shops.json (buildings_doors.py) says where a room is; this fills its window, and in cafes and restaurants the first row of tables.

items_place.py calls `run(P)`. Rows of things in a shop have a tenth number, the byte of the shop's light (src/buildings/shopLight.ts): src/world/itemBuild.ts makes them as dark by day
and as bright at night as the room around them. The painted room begins 3 m behind the glass, so nothing stands deeper than that; beyond 27 m the panes are pictures.
"""
import json
import os
from pathlib import Path

import numpy as np
import shapely

from common import REPO, WORK
from items_rnd import rnd

try:
    from buildings_furniture import Furniture
except ImportError:
    Furniture = None

OPEN = os.environ.get("WINDOWS", "1") == "1"
# shop kinds of src/buildings/layers.ts (SHOP_ROOMS): what stands on the floor behind the glass, and what on a plinth
WINDOW = {0: ("lamp_group ceramics_shelf toy_shelf book_display table_setting globe_desk", "cake_stand book_display toy_shelf"), 1: ("mannequin mannequin mannequin dress_form jeans_table", "shoe_display bag_display hat_stand jewel_bust"),
          2: ("bar_stool elephant_ear calathea_clump", "cake_stand coffee_grinder"), 3: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand", "lucky_cat"), 4: ("shell_chairs laundry_cart washer folding_table", ""),
          5: ("shell_chairs elephant_ear towel_tower", "lucky_cat"), 6: ("easel_painting easel_painting small_bronze ceramics_shelf", ""), 7: ("fruit_stand basket_stack can_pyramid chip_rack soda_stack tv_wall", "lucky_cat"),
          8: ("bar_stool bottle_shelf arcade_cabinet pool_table pinball", ""), 9: ("guitar_stand record_bin book_cart globe_desk hifi_stack reading_chair", "book_display")}
ROWS = {"bar_stool": .62, "washer": .95, "mannequin": .82, "guitar_stand": .6, "hood_dryer": .78, "pinball": .80, "pedicure_chair": 1.05}      # these come side by side, metres apart, all of one kind
ONCE = {"lucky_cat", "coffee_grinder", "tv_wall", "roast_window", "bottle_shelf", "fish_tank", "steamer_stack", "globe_desk", "hifi_stack", "table_setting", "jeans_table", "chip_rack", "laundry_cart", "can_pyramid", "arcade_cabinet",
        "show_globes", "herb_rail", "pot_rack", "train_set", "block_tower", "dolls_house", "rocking_horse", "key_board", "iron_safe", "nail_bins", "rope_reels", "thread_wall", "wedding_cake", "pasta_rack", "sake_barrels", "host_stand",
        "wig_heads", "towel_tower", "pool_table", "reading_chair", "coat_stand", "candle_table", "crystal_tray", "mask_stand", "pet_bed", "cigar_boxes", "folding_table",
        "pizza_oven", "soft_serve", "boba_counter", "meat_counter", "fish_ice", "rotisserie", "spice_sacks", "flower_cooler", "dental_chair", "potter_wheel", "sewing_table", "floor_loom", "strings_group", "grand_piano", "amp_stack", "glass_gardens", "house_models"}
TURNED = {"shell_chairs"}      # who sits here looks into the shop
# farther in, 2.2 to 2.8 m behind the glass: what stands there, how far apart, how likely in a shop, how much of the length it takes
BACK = {4: ("dryer_bank", .81, .95, .8), 5: ("barber_station", 1.5, .95, .9), 7: ("drink_fridge", .74, .8, .5), 8: ("jukebox arcade_cabinet", .95, .7, .45)}
# What the name on the sign promises (SIGNS in blender/facades/build_textures.py, 16th column of shops.json): on the floor, on a plinth, along the back. "kind:0,2-4" = only these looks.
SHOWS = {
    0: ("tool_board:0-2 shop_shelf:6 step_ladder tool_board:0-2 key_board nail_bins rope_reels", "paint_tins", "shop_shelf:6 tool_board:0-2"),
    1: ("tea_jars shop_shelf:0,1 tea_jars basket_group vase_group herb_rail herb_rail crystal_tray candle_table:1,3 spice_sacks spice_sacks glass_gardens", "orchid_pots", "shop_shelf:0,1"),
    2: ("fabric_bolts shop_shelf:4 old_machine:1 button_jars thread_wall wool_basket button_jars sewing_table sewing_table", "", "shop_shelf:4 fabric_bolts:3"),
    3: ("tool_board:3 shop_shelf:6 step_ladder stained_glass stained_glass", "paint_tins", "shop_shelf:6"), 4: ("lamp_group floor_lamp", "", ""),
    5: ("table_setting shop_shelf:5 ceramics_shelf pot_rack crockery pot_rack crockery basin_stack:1,3", "", "shop_shelf:5 ceramics_shelf"),
    6: ("book_display shop_shelf:9 globe_desk old_machine:0,5 paper_birds wrapping_rolls paper_birds paper_parasols:0,1 house_models", "book_display:0,2", "shop_shelf:9 magazine_rack"),
    7: ("toy_shelf shop_shelf:9 kids_bike kids_scooter train_set block_tower dolls_house rocking_horse plush_pile train_set ball_net:0,3 toy_tiers:0,3", "toy_shelf", "shop_shelf:9 toy_shelf"),
    8: ("shop_shelf:8,3 orchid_pots show_globes herb_rail", "", "shop_shelf:8,3"),
    9: ("table_setting shop_shelf:5 basket_group tea_jars pot_rack crockery candle_table wrapping_rolls", "cake_stand", "shop_shelf:5"),
    10: ("fabric_bolts basket_group shop_shelf:4 sock_rack thread_wall button_jars wool_basket floor_loom sewing_table", "", "fabric_bolts:3 shop_shelf:4"),
    11: ("shop_shelf:8,3 magazine_rack show_globes show_globes", "", "shop_shelf:8,3"),
    12: ("toy_shelf lamp_group luggage_stack shop_shelf:9 globe_desk kids_scooter basket_stack train_set plush_pile block_tower mask_stand candle_table wrapping_rolls toy_tiers paper_parasols:0,1,2 scarf_ladder:3,4 strings_group:2,4 amp_stack", "book_display toy_shelf", "shop_shelf:9"),
    13: ("tool_board:1,0 key_board iron_safe key_board iron_safe", "", "tool_board:1"), 14: ("pet_goods pet_bed pet_bed", "dog_bowl", "pet_goods:1,3 shop_shelf:8"),
    15: ("bookshelf step_ladder ceramics_shelf crockery", "", "ceramics_shelf"), 16: ("mannequin gown mannequin coat_stand mask_stand scarf_ladder:1,2 tote_rack:2", "hat_stand jewel_bust bag_display", "clothes_rail"),
    17: ("fabric_bolts dress_form old_machine:1 shop_shelf:4 thread_wall wool_basket button_jars wool_basket sewing_table floor_loom floor_loom", "", "fabric_bolts:3 shop_shelf:4"),
    18: ("shoe_display shoe_boxes:0 shop_shelf:7", "shoe_display", "shop_shelf:7"), 19: ("hat_stand mannequin coat_stand:1 cap_spinner:0-2", "hat_stand", "hat_stand"), 20: ("sock_rack shoe_display wool_basket", "", "sock_rack"),
    21: ("gown:0,1 gown:0-2", "jewel_bust shoe_display", ""),
    22: ("clothes_rail old_machine luggage_stack mannequin trophies lamp_group hifi_stack guitar_stand jeans_table coat_stand reading_chair crockery rocking_horse dolls_house mask_stand amp_stack strings_group:2,4 grand_piano", "hat_stand bag_display", "clothes_rail"),
    23: ("clothes_rail mannequin jeans_table luggage_stack coat_stand reading_chair tote_rack:2 scarf_ladder:0,2", "shoe_display bag_display", "clothes_rail"),
    24: ("dress_form old_machine:1 fabric_bolts dress_form thread_wall button_jars bagged_clothes:1 sewing_table sewing_table", "", "clothes_rail fabric_bolts:3"),
    25: ("clothes_rail bagged_clothes bagged_clothes bagged_clothes:0,3 thread_wall sewing_table", "", "clothes_rail"), 26: ("bar_stool elephant_ear coffee_sacks calathea_clump", "cake_stand coffee_grinder", ""),
    27: ("bread_table:0-3 donut_trays:1,2 bread_table:4 wedding_cake wedding_cake", "cake_stand", ""), 28: ("coffee_sacks bar_stool elephant_ear", "coffee_grinder cake_stand", ""),
    29: ("bread_table:0-3 bread_table:0,1 wedding_cake pizza_oven:1,2", "cake_stand", ""), 30: ("tea_jars tea_jars shop_shelf:0 vase_group crockery", "coffee_grinder", ""),
    31: ("gelato_case gelato_case bar_stool elephant_ear soft_serve soft_serve", "", ""), 32: ("donut_trays:0 donut_trays:0,1", "cake_stand", ""), 33: ("citrus_pot fruit_stand", "", ""),
    36: ("tea_jars shop_shelf:0 table_setting vase_group crockery crockery", "cake_stand", ""), 37: ("donut_trays:2 bread_table:4", "cake_stand", ""),
    39: ("cheese_table bread_table:0 bottle_shelf pasta_rack pasta_rack wine_crates:3,0 pizza_oven pizza_oven", "", ""), 40: ("food_models:0,2 food_models:0 fish_tank elephant_ear host_stand", "lucky_cat", ""),
    41: ("steamer_stack food_models:2 roast_window fish_tank tea_jars", "lucky_cat lucky_bamboo:0-2", ""), 42: ("food_models:1 sake_barrels sake_barrels food_models:1 calathea_clump host_stand", "lucky_cat", ""),
    44: ("food_models:0,2 steamer_stack food_models:0 host_stand", "lucky_cat", ""), 45: ("fish_tank crab_pots host_stand fish_ice fish_ice", "lucky_cat", ""),
    48: ("wine_crates firewood host_stand bottle_shelf elephant_ear pizza_oven rotisserie:0", "", ""), 49: ("food_models:0,2 sake_barrels food_models:0 host_stand", "lucky_cat", ""),
    53: ("steamer_stack food_models:2 fish_tank host_stand", "lucky_cat lucky_bamboo:0-2", ""), 54: ("cheese_table bottle_shelf elephant_ear pasta_rack wine_crates host_stand pizza_oven", "", ""), 55: ("firewood host_stand rotisserie rotisserie meat_counter:2", "", ""),
    57: ("fish_tank bottle_shelf wine_crates host_stand fish_ice fish_ice", "", ""), 63: ("shell_chairs towel_tower:2 elephant_ear shell_chairs", "", ""),
    64: ("polish_rack towel_tower polish_rack candle_table:0,3 elephant_ear pedicure_chair pedicure_chair", "lucky_cat lucky_bamboo:0-2", ""), 65: ("wig_heads hood_dryer shell_chairs hood_dryer elephant_ear", "", ""),
    66: ("shell_chairs towel_tower:2 coat_stand", "", ""), 67: ("wig_heads hood_dryer polish_rack wig_heads shell_chairs", "", ""),
    68: ("flash_board flash_board flash_board mask_stand shell_chairs dental_chair:0,2 dental_chair:0,2", "", ""), 69: ("towel_tower polish_rack crystal_tray elephant_ear pedicure_chair", "", ""),
    71: ("flower_buckets orchid_pots flower_buckets vase_group:0,1,3 flower_cooler flower_cooler", "orchid_pots", ""), 72: ("", "", ""), 73: ("easel_painting picture_stack wall_mirror stained_glass", "", ""),
    74: ("ceramics_shelf vase_group vase_group lamp_group crockery crockery potter_wheel potter_wheel", "", "ceramics_shelf"), 75: ("easel_painting small_bronze picture_stack paper_birds stained_glass mask_stand grand_piano house_models", "", ""),
    76: ("picture_stack easel_painting magazine_rack", "", ""), 77: ("elephant_ear calathea_clump snake_plant rubber_plant plant_stand cactus_pot orchid_pots lucky_bamboo:3 glass_gardens glass_gardens", "", ""),
    78: ("lamp_group floor_lamp stained_glass", "", ""), 79: ("bottle_shelf soda_stack can_pyramid wine_crates wine_crates", "", "bottle_shelf"), 81: ("fruit_stand basket_stack melon_bin", "", ""),
    82: ("bottle_shelf cheese_table can_pyramid wine_crates cigar_boxes meat_counter meat_counter", "", "bottle_shelf"), 86: ("magazine_rack old_machine:3 cigar_boxes cigar_boxes", "", "magazine_rack"),
    87: ("fruit_stand basket_stack melon_bin", "", ""), 88: ("bottle_shelf bar_stool wine_crates host_stand grand_piano", "", "bottle_shelf"),
    93: ("book_display old_machine:0 globe_desk book_cart reading_chair coat_stand", "book_display:0,2", "book_display:0,2"),
    94: ("book_display book_cart globe_desk luggage_stack reading_chair crockery", "book_display:0,2", "book_display:0,2"),
    34: ("bar_stool elephant_ear calathea_clump boba_counter boba_counter", "cake_stand coffee_grinder", ""),
    35: ("bar_stool elephant_ear calathea_clump soft_serve", "cake_stand coffee_grinder", ""),
    38: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand rotisserie:2", "lucky_cat", ""),
    46: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand soft_serve", "lucky_cat", ""),
    47: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand spice_sacks", "lucky_cat", ""),
    50: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand rotisserie:0,1", "lucky_cat", ""),
    51: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand soft_serve", "lucky_cat", ""),
    52: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand spice_sacks spice_sacks", "lucky_cat", ""),
    56: ("elephant_ear calathea_clump roast_window bottle_shelf steamer_stack fish_tank host_stand spice_sacks spice_sacks", "lucky_cat", ""),
    80: ("fruit_stand basket_stack can_pyramid chip_rack soda_stack tv_wall meat_counter spice_sacks", "lucky_cat", ""),
    84: ("fruit_stand basket_stack can_pyramid chip_rack soda_stack tv_wall spice_sacks", "lucky_cat", ""),
    85: ("fruit_stand basket_stack can_pyramid chip_rack soda_stack tv_wall meat_counter spice_sacks", "lucky_cat", ""),
    90: ("bar_stool bottle_shelf arcade_cabinet pool_table pinball amp_stack strings_group:1", "", ""),
    92: ("bar_stool bottle_shelf arcade_cabinet pool_table pinball grand_piano", "", "")}
BRIGHT = {4, 78}      # shops of lamps
BARE = {72}           # the room itself has the things right behind the pane: glasses on blocks
# kind 6 is four sorts of shop; where the row has no name, the byte of its light says which (from 138 on: pictures, flowers, ceramics and lamps, optician)
SORTS = ((8, 70), (13, 71), (18, 74), (99, 72))
# a till at the back: how likely
TILL = {0: .75, 1: .7, 6: .35, 7: .6, 9: .8}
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


class Corners:
    """At a corner two fronts look into the same few metres. The longer one furnishes them; and nothing may stand in the glass, or in the recess of the door, of any other front."""

    def __init__(self, rooms):
        self.r = []
        for r in rooms:
            a, b = np.array(r[2:4]), np.array(r[4:6])
            L = max(np.hypot(*(b - a)), 1e-6)
            self.r.append((a, (b - a) / L, L, -street(a, b) if L > .01 else np.zeros(2), r[9], r[11]))
        self.tree = shapely.STRtree([shapely.LineString([r[2:4], r[4:6]]) for r in rooms])

    def clash(self, i, c, p, h, size=1.0):
        """Does the thing `c` at p, turned by h, that belongs to front i, get into the way of another front?"""
        x, z = np.array([np.cos(h), -np.sin(h)]), np.array([np.sin(h), np.cos(h)])
        o = np.asarray(p, float) + (x * (c["max"][0] + c["min"][0]) + z * (c["max"][2] + c["min"][2])) / 2 * size
        hx, hz = (c["max"][0] - c["min"][0]) / 2 * size, (c["max"][2] - c["min"][2]) / 2 * size
        L0, n0 = self.r[i][2], self.r[i][3]
        for j in self.tree.query(shapely.Point(o).buffer(4.5), predicate="intersects"):
            a, u, L, n, glass, door = self.r[j]
            if j == i or n @ n0 > .9:      # itself, and neighbours in the same row
                continue
            s, t = (o - a) @ u, (o - a) @ n
            es, et = hx * abs(x @ u) + hz * abs(z @ u), hx * abs(x @ n) + hz * abs(z @ n)
            if s < -es or s > L + es or t < -1.5 or t - et > 3.2:
                continue
            if t - et < glass + .12 or door >= 0 and abs(s - door) < 1.0 + es and t - et < 1.6 or (L, -j) > (L0, -i):
                return True
        return False


def looks(token):
    """"kind:0,2-4" -> kind, [0, 2, 3, 4]"""
    kind, _, n = token.partition(":")
    return kind, [i for q in n.split(",") if q for i in range(int(q.split("-")[0]), int(q.split("-")[-1]) + 1)]


def paper(put, key, a, u, out, L, door, glass, foot, floor, h, light):
    """an empty shop: what sticks on the inside of its panes, and what was left behind"""
    style, n = int(rnd("style", *key) * 5), max(1, int((L - .1) / 1.5))
    main, one = ((1, (0, 3, 4)), (2, (2,)), (7, (7,)), (6, (5, 6)), (None, (5,)))[style]
    odd = int(rnd("odd", *key) * n)
    for i in range(n):
        at = L / 2 + (i - (n - 1) / 2) * 1.5
        look = one[int(rnd("one", *key) * len(one))] if i == odd else main
        if look is not None and (door < 0 or abs(at - door) > 1.25):
            put("window_paper", a + u * at - out * (glass + .055), foot - .06, h, (*key, "paper", i), light, (look + .5) / 8)
    for i, what in enumerate(("step_ladder", "paint_tins", "cardboard_bundle", "chair_stack")):
        at = .8 + rnd("left", *key, i) * max(0, L - 1.6)
        if rnd("is", *key, i) < .45 and (door < 0 or abs(at - door) > 1.2):
            put(what, a + u * at - out * (glass + .9 + .5 * i), floor, 6.28 * rnd("turn", *key, i), (*key, "left", i), light)


def run(P, near=None):
    f = Path(os.environ.get("SHOPS") or WORK / "shops.json")
    if not OPEN or not f.exists():
        return 0
    n = {}

    def put(what, p, y, h, key, shop, look=None, size=None):
        if what in P.cat and corners.clash(i_, P.cat[what], p, h):
            n["left out at corners"] = n.get("left out at corners", 0) + 1
            return False
        if stands and what in P.cat and stands.clash(i_, P.cat[what], p, y, h, size or 1):
            n["left out, furniture stands there"] = n.get("left out, furniture stands there", 0) + 1
            return False
        if what in P.cat and P.put(what, p, y, h, key, "shop_window", look, shop=shop, size=size):
            n[what] = n.get(what, 0) + 1
            return True
        return False

    rooms = [r for rows in json.loads(f.read_text()).values() for r in rows]
    hidden, corners = behind(rooms), Corners(rooms)
    f = Path(os.environ.get("FURNITURE") or REPO / "public/assets/facades/furniture.bin")
    stands = Furniture(rooms, f) if Furniture and f.exists() else None               # counters, shelves and tables that the rooms bring themselves
    n["furniture known"] = int(stands is not None)
    n["left out, behind another front"] = len(hidden)
    for i_, r in enumerate(rooms):
        if i_ in hidden:
            continue
        key, kind = ("shop", r[0], round(r[2]), round(r[3])), r[1]
        a, b = np.array(r[2:4]), np.array(r[4:6])
        L = np.hypot(*(b - a))
        if L < 1.6 or near and np.hypot(*(a - near[:2])) > near[2]:
            continue
        u = (b - a) / L
        out = street(a, b)                                                         # the room lies on the other side
        floor, glass, light, high = r[6], r[9], r[14], r[13] - r[6]
        h, door = float(np.arctan2(*out)), r[11]
        free = lambda at, w, d: door < 0 or np.hypot(at - door, d) > 1.6 and abs(at - door) > .85 + w / 2  # noqa: E731, B023
        if kind not in WINDOW:
            paper(put, key, a, u, out, L, door, glass, r[7], floor, h, light)
            continue
        name = r[15] if len(r) > 15 else next(q for v, q in SORTS if light - 138 < v) if kind == 6 else -1
        floor_, bed, back = ([t for t in q.split() if t.partition(":")[0] in P.cat] for q in SHOWS.get(name, (*WINDOW[kind], "")))
        floor_ = floor_ or WINDOW[kind][0].split()
        theme = floor_[int(rnd("theme", *key) * len(floor_))]
        if rnd("dressed", *key) < .9 and name not in BARE:
            x, i, had = .3 + .4 * rnd("x", *key), 0, set()
            while x < L - .4 and i < 14:
                k = (*key, i)
                i += 1
                on_bed = bool(bed) and rnd("bed", *k) < .42
                names = bed if on_bed else floor_
                what = theme if not on_bed and rnd("same", *k) < (.6 if name not in SHOWS else .35) else names[int(rnd("w", *k) * len(names))]
                if what in had:
                    what = next((q for q in names if q not in had), None)
                if what is None:
                    x += .9
                    continue
                if what.partition(":")[0] in ONCE:
                    had.add(what)
                what, only = looks(what)
                c = P.cat[what]
                w = max(c["max"][0] - c["min"][0], P.cat["window_plinth"]["size"][0] if on_bed else 0)
                look = (only[int(rnd("ro", *k) * len(only))] + .5) / c["looks"] if only else rnd("rl", *key, what) if what in ROWS else rnd("rl", *key, what) * .4 if what == "bottle_shelf" else None    # bars and restaurants have the shelves with bottles, not those with jars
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
        used = []                                                                    # what stands along the back, from and to
        if kind in TILL and "shop_counter" in P.cat and L > 2.9 and rnd("till", *key) < TILL[kind]:
            w = P.cat["shop_counter"]["size"][0]
            at = (.15 + w / 2) if door > L / 2 or door < 0 and rnd("ts", *key) < .5 else L - .15 - w / 2
            put("shop_counter", a + u * at - out * (glass + 2.9 - P.cat["shop_counter"]["max"][2]), floor, h, (*key, "till"), light)
            used.append((at - w / 2, at + w / 2))
        if kind == 2 and "cafe_counter" in P.cat and L > 3.3:
            w = P.cat["cafe_counter"]["size"][0]
            s_ = 1 if door > L / 2 or door < 0 and rnd("ts", *key) < .5 else -1
            at, d = (.15 + w / 2) if s_ > 0 else L - .15 - w / 2, glass + 2.92 - P.cat["cafe_counter"]["max"][2]
            put("cafe_counter", a + u * at - out * d, floor, h, (*key, "bar"), light, size=1)
            put("espresso_machine", a + u * (at - .62) - out * d, floor + 1.05, h + np.pi, (*key, "coffee"), light, size=1)
            if L > 5.2:
                put("pastry_case", a + u * (at + s_ * (w / 2 + .68)) - out * (d + .02), floor, h, (*key, "case"), light, size=1)
        if back and L > 2.4:
            x, i = .2 + .3 * rnd("bs", *key), 0
            while x < L - .7:
                what, only = looks(back[int(rnd("bk", *key, i) * len(back))])
                c, i = P.cat[what], i + 1
                w = c["max"][0] - c["min"][0]
                if x + w > L - .1:
                    break
                if any(x < e + .15 and x + w > b - .15 for b, e in used) or rnd("bg", *key, i) < .12:
                    x += .35
                    continue
                put(what, a + u * (x + w / 2) - out * (glass + 2.92 - c["max"][2]), floor, h, (*key, "along", i), light, (only[int(rnd("bo", *key, i) * len(only))] + .5) / c["looks"] if only else None, size=1)
                x += w + .04
        elif kind in BACK and rnd("back", *key) < BACK[kind][2]:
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
        elif rnd("lamps", *key) < (1 if name in BRIGHT else LAMPS.get(kind, 0)) and high > 2.9:                   # the lowest hangs 1.45 m below the ceiling
            look = rnd("ll", *key)
            m = max(1, round(L / (1.3 if name in BRIGHT else 2.6)))
            for i in range(m):
                put("pendant_lamps", a + u * (L * (i + .5) / m) - out * (glass + (1.75 if kind in (2, 3) else .75 + 1.1 * (i % 2) * (name in BRIGHT))), floor + high, h, (*key, "lamps", i), light, look if name not in BRIGHT else None)
    P.n["windows"] = sum(n.values())
    return n


if __name__ == "__main__":
    import items_place
    P = items_place.Place()
    print(run(P))
