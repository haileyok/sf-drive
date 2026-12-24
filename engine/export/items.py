"""Part `items` for the engine (engine/CONTRACT.md), first half: what the ITEMS track placed in and around the block, made ready for items.mjs.

Reads the placement (round7/data/items: tiles of rows [kind, look, x%256, y, z%256, heading, scale, slopeX, slopeZ, shop]), the built forms
(work/items/built/<kind>.npz, see blender/items/itemkit.py), the label sheets of the library and the surfaces packed at 2048
(SURF_SIZE=2048 SURF_OUT=... blender/items/surfaces.py). Writes a stage: stage.json, stage.bin (arrays at multiples of 16 bytes) and
the labels cut out of the sheets at their full size, one picture each.

  ring A (in the block or 25 m around it): the finest form (lod 0)        ring B (to 120 m): lod 1
  ring C (to 400 m): lod 2, nothing under half a metre unless it shines   beyond: nothing (no item is part of the skyline)

By tiles (--tile i,j: engine/CONTRACT.md, "Tiles of the city"): part items@i_j holds what has its origin in the 256 m square of tile (i, j), all in
the finest form as ring A, but for what stands on roofs (lod 1: nobody stands near it); part items@far (--tile far) what lies outside the 3 x 3 tiles,
as ring B to 120 m from them and ring C to 400 m.

What GROUND sets into the ground of ring A (lids, grates, boxes) is left out there; it stays in the other rings.
No baked occlusion: the fourth byte of `itint` is dropped. Lamps become lights with lumens, colour and hours; their lenses are `lit`.

  venv/bin/python -I engine/export/items.py [--placed DIR] [--dressed DIR] [--out DIR] [--tile i,j|far]
  node engine/export/items.mjs [stage DIR]
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import art as ART_  # noqa: E402

HOME = Path.home()
SF = HOME / "scratch-ref/sf-drive"
ORIGIN = np.array([830.0, 0.0, 2135.0])
LIB = SF / "work/items/lib"                 # what every tile shares, made once: the labels cut out of their sheets
BLOCK = (700.0, 960.0, 2010.0, 2260.0)
RINGS = (25.0, 120.0, 400.0)
TILE = 256.0
AREA = (446.0, 1214.0, 1751.0, 2519.0)      # the 3 x 3 tiles: x0, x1, z0, z1
ON_ROOFS = {"roof", "aerial"}               # groups of the catalogue that stand on roofs: lod 1 in a tile
TILE_TRIS = 4_000_000                       # unique triangles a tile may have (fine)
PLAIN_TRIS = 400_000                        # and plain (engine/CONTRACT.md, "The whole map"): each mesh counted once
HIGH = 4.5                                  # in a tile: what stands so many metres above the ground nearest it (roofs, upper floors) gets lod 1
HIGH_GREEN = 9.0                            # but window boxes and other plants on walls only above this: from the pavement below one sees
GREEN = {"plants", "flowers", "greens"}     # their leaves from a few metres, and the coarse forms' few big cards look like scraps of paper
WORDS = {"house number", "sign"}             # groups whose looks say different things
SAME_SIZE = .08                             # a look left out of a tile is drawn as another of its kind only if their boxes differ by less (metres, each way)
GROUND_OWNS = set()      # what GROUND would build itself in ring A: nothing now (it gives the ground a dip and a collar round the lids instead)
# lids set into the ground: in ring A lowered by their own thickness less 1 mm, so that their tops stand 1 mm proud and the ground hides their sides (agreed with GROUND)
SET_IN = {"manhole_lid", "water_box", "pull_box", "cleanout", "trench_drain", "tree_grate", "cistern_ring", "cistern_lid", "vault_lights"}
MADE_BYTES = 3_000_000_000   # meshes kept made in one process (a list of tiles) before they are made again
FAR_SMALL = 0.5          # ring C: what is smaller than this (and does not shine) is not seen from 120 m on
# Public art with a painted picture of its own (art.py), each one in the city another: the hearts (all looks: the painted ones are drawn as look 0,
# with a picture; one is the gilt look 5) and the bears of facets (sculpture look 7).
ART_KINDS = {"heart_sculpture": None, "sculpture": 7}
# The bushes of the hills (group scrub): their solid body inside (the picture scrub_mass_*), in the finest form drawn smaller and darker, so that
# it is the shade deep in the bush and no longer a smooth grey hull between the twigs. (lobe: share of its size, kept on the ground; tint)
SCRUB_BODY = (.8, .8)
# Forms built anew since the library (blender/items/build.py with ITEMS_BUILT): taken from here before --built, their meshes named with " e1"
# so that no tile made before mixes them up. cable_coil: every cable clipped to the wall or into it (no loose ends that read as legs).
NEW_FORMS = SF / "work/items/built_e1"
E2 = (SF / "work/items/built_e2/READY").exists()   # the second rework counts only once it is finished (its forms change while it is made)
FORMS_SINCE = [(SF / "work/items/built_e2", " e2")] * E2 + [(NEW_FORMS, " e1")]   # kinds made anew since stage18, newest first, and the tag their meshes' names carry
LIB_NOW = SF / ("work/items/stage_e2" if E2 else "work/items/stage_e1")   # the catalogue: stage18's and the kinds made since; stage18 stays as the running jobs read it
LIB_OLD = SF / "work/items/stage18"      # what the placement (round7) chose its looks from: looks added since are spread over it by place


def form_file(kind):
    """(npz of a kind made since stage18, its tag) or (None, '')"""
    for d, tag in FORMS_SINCE:
        if (d / f"{kind}.npz").exists():
            return d / f"{kind}.npz", tag
    return None, ""
MORE = os.environ.get("SF_MORE", "1") != "0"   # more.py: plants on the fronts, litter by district and street, the sites (SF_MORE=0: as before)
BOXES_OF = {}            # (kind, look): the box of its finest form, for more.py

# Surfaces that let light through (share of what comes through). Paper, cloth and film always; plastic only as an open sheet.
THIN = {"paper": .25, "canvas": .2, "film": .55, "fleece": .06, "quilt": .06, "leaf": .35, "blade": .3}
CLEAR = {"water_jugs"}        # kinds whose smooth plastic is clear: glass like smooth film
THIN_SHEET = {"plastic": .3, "plastic_grain": .25, "cardboard": .05}
LEAF_LABEL = .3          # a label with holes drawn on an open sheet: leaves and twigs

# Lamps: lumens, for each lens ('each') or for the whole item ('all'), when, and how the light leaves. 'glow:N' = no light, the lens
# shines with N cd/m² by itself (small screens and pilot lights: the engine lets them light their surroundings, slowly).
HOURS = {"shop": [7.0, 22.5], "evening": [17.5, 23.5], "night": "night", "always": "always"}
LAMP = {
    "pendant_lamps": (700, "each", "shop", "point"), "paper_lanterns": (150, "each", "evening", "point"), "lamp_group": (1200, "all", "shop", "point"),
    "porch_lamp": (800, "each", "night", "point"), "porch_lantern": (700, "each", "night", "point"), "porch_sconce": (800, "each", "night", "point"),
    "porch_globe": (800, "each", "night", "point"), "porch_shade": (800, "each", "night", "point"), "barn_lamp": (900, "each", "night", "point"),
    "floor_lantern": (300, "each", "evening", "point"), "flood_light": (2500, "each", "night", "spot:40:65"), "lot_lamp": (10000, "each", "night", "spot:55:80"),
    "light_tower": (20000, "all", "night", "spot:45:70"), "work_light": (2000, "each", "night", "spot:45:70"), "canopy_light": (4000, "each", "night", "spot:60:85"),
    "string_lights": (40, "each", "evening", "point"), "street_garland": (40, "each", "evening", "point"), "roof_deck": (40, "each", "evening", "point"),
    "pergola": (40, "each", "evening", "point"), "parklet": (40, "each", "evening", "point"), "rail_lights": (40, "each", "evening", "point"),
    "covered_walk": (600, "each", "night", "point"), "solar_light": (15, "each", "night", "point"), "light_block": (250, "each", "night", "point"),
    "exit_warning": (40, "all", "always", "point"), "atm": (60, "all", "always", "point"), "pay_station": (60, "all", "always", "point"),
    "parcel_locker": (80, "all", "always", "point"), "ticket_booth": (400, "all", "shop", "point"), "ev_charger": (60, "all", "always", "point"),
    "street_shrine": (12, "each", "evening", "point"), "candle_shrine": (12, "each", "evening", "point"), "candle_table": (12, "each", "evening", "point"),
    "incense_urn": (8, "each", "evening", "point"), "blade_box": (500, "all", "evening", "point"), "neon_shape": (150, "all", "shop", "point"),
    "open_sign": (150, "all", "shop", "point"), "barber_pole": (300, "all", "shop", "point"), "street_clock": (400, "all", "night", "point"),
    "dryer_bank": (80, "all", "shop", "point"), "drink_fridge": (700, "all", "always", "point"), "flower_cooler": (700, "all", "always", "point"),
    "vending_machine": (900, "all", "always", "point"), "claw_machine": (250, "all", "shop", "point"), "pinball": (250, "all", "shop", "point"),
    "jukebox": (250, "all", "shop", "point"), "arcade_cabinet": (250, "all", "shop", "point"), "pastry_case": (500, "all", "shop", "point"),
    "gelato_case": (500, "all", "shop", "point"), "meat_counter": (500, "all", "shop", "point"), "shop_counter": (400, "all", "shop", "point"),
    "cafe_counter": (500, "all", "shop", "point"), "boba_counter": (500, "all", "shop", "point"), "roast_window": (400, "all", "shop", "point"),
    "rotisserie": (400, "all", "shop", "point"), "sewing_table": (450, "all", "shop", "point"), "tarot_table": (200, "all", "evening", "point"),
    "reading_chair": (450, "all", "shop", "point"), "dental_chair": (900, "all", "shop", "point"), "barber_station": (700, "all", "shop", "point"),
    "tv_wall": (400, "all", "shop", "point"), "fish_tank": (300, "all", "always", "point"), "pizza_oven": (400, "all", "shop", "point"),
    "patio_heater": (600, "all", "evening", "point"), "green_cross": (500, "all", "night", "point"), "food_truck": (500, "all", "evening", "point"),
    "hotdog_cart": (300, "all", "evening", "point"), "candy_cart": (300, "all", "evening", "point"), "taco_stand": (400, "all", "evening", "point"),
    "crab_stand": (400, "all", "evening", "point"), "flower_stand": (300, "all", "evening", "point"), "street_kiosk": (400, "all", "shop", "point"),
    "street_toilet": (600, "all", "night", "point"), "arrow_board": (300, "all", "always", "point"), "radar_sign": (200, "all", "always", "point"),
    "message_board": (300, "all", "always", "point"), "traffic_drum": (30, "all", "night", "point"), "barrel_table": (100, "all", "evening", "point"),
    "menu_board": (300, "all", "shop", "point"), "price_sign": (500, "all", "always", "point"), "gas_pump": (200, "all", "always", "point"),
    "photo_booth": (300, "all", "always", "point"), "marquee": (3000, "all", "evening", "point"), "theatre_blade": (2000, "all", "evening", "point"),
    "small_stage": (800, "all", "evening", "point"), "lot_booth": (400, "all", "night", "point"), "site_trailer": (300, "all", "night", "point"),
    "camera_trailer": (2000, "all", "night", "spot:45:70"), "emergency_phone": (60, "all", "always", "point"),
    "camera": (0, "all", "always", "glow:400"), "espresso_machine": (0, "all", "shop", "glow:300"), "old_machine": (0, "all", "shop", "glow:200"),
    "hifi_stack": (0, "all", "shop", "glow:300"), "amp_stack": (0, "all", "shop", "glow:300"), "host_stand": (0, "all", "shop", "glow:200"),
    "device_table": (0, "all", "shop", "glow:300"), "fire_alarm": (0, "all", "always", "glow:500"), "robot_courier": (0, "all", "always", "glow:800"),
    "security_robot": (0, "all", "always", "glow:800"), "pedicab": (0, "all", "evening", "glow:2000"), "one_wheel": (0, "all", "evening", "glow:2000"),
    "gate_arm": (0, "all", "always", "glow:2000"), "k_rail": (0, "all", "night", "glow:2000"), "scoreboard": (0, "all", "evening", "glow:600"),
}
LAMP_DEFAULT = (300, "all", "evening", "point")
MOST_LIGHTS = 8          # an item with more lenses (a string of bulbs) gets at most this many lights, each for its neighbours
SPLIT_FAR = 500          # ring C: only lights of at least this many lumens
INSIDE_MERGE, INSIDE_LEAST = .7, 60.0   # behind a shop's glass the lamps of one thing nearer than this become one; less light than this is left to its glowing surface


def merged(lamps):
    """the lamps of one thing in a shop: neighbours as one (lumens summed, the middle of their light), the faint ones left out"""
    out, used = [], [False] * len(lamps)
    for i, (p, d, rad, lum, col) in enumerate(lamps):
        if used[i]:
            continue
        grp = [j for j in range(i, len(lamps)) if not used[j] and np.linalg.norm(np.asarray(lamps[j][0]) - np.asarray(p)) < INSIDE_MERGE]
        for j in grp:
            used[j] = True
        tot = sum(lamps[j][3] for j in grp)
        if tot < INSIDE_LEAST:
            continue
        w = [lamps[j][3] / tot for j in grp]
        b = max(grp, key=lambda j: lamps[j][3])
        out.append((sum(q * np.asarray(lamps[j][0], float) for q, j in zip(w, grp)), lamps[b][1], max(lamps[j][2] for j in grp), tot,
                    sum(q * np.asarray(lamps[j][4], float) for q, j in zip(w, grp))))
    return out


def ring(x, z, box=BLOCK):
    dx = np.maximum(np.maximum(box[0] - x, x - box[1]), 0)
    dz = np.maximum(np.maximum(box[2] - z, z - box[3]), 0)
    return np.searchsorted(RINGS, np.hypot(dx, dz), side="left")      # 0 = A, 1 = B, 2 = C, 3 = beyond


def tile_of(x, z):
    """the tile (i, j) whose square holds x, z (engine/CONTRACT.md: tile (i, j) has its middle at 830 + 256 i, 2135 + 256 j)"""
    return int(math.floor((x - ORIGIN[0] + TILE / 2) / TILE)), int(math.floor((z - ORIGIN[2] + TILE / 2) / TILE))


def in_area(x, z):
    return AREA[0] <= x < AREA[1] and AREA[2] <= z < AREA[3]


_T = Path(os.environ.get("SF_TREES_STAGE") or SF / "work/items/trees")                     # (a test's elsewhere: trees_city.py)
TREES = {"fine": _T / "stage", "plain": _T / "plain"}   # trees@i_j/rows.json: where the trees stand, their trunks
PARTS = {"fine": Path(os.environ.get("SF_PARTS") or SF / "engine/parts"), "plain": Path(os.environ.get("SF_PARTS") or SF / "engine/parts_plain")}


def ground_part(tile, what):
    """a file of GROUND's part of tile (i, j): of the fine part if there is one, else of the plain one; None if neither has it"""
    for base in dict.fromkeys([PARTS["fine"], SF / "engine/parts", PARTS["plain"], SF / "engine/parts_plain"]):   # (SF_PARTS first: a test's)
        f = base / f"ground@{tile[0]}_{tile[1]}" / what
        if f.exists():
            return f
    return None


def ground_cells(tile):
    """GROUND's heights of a tile: 1024 x 1024 cells of 25 cm from its south-west corner, rows along z, NaN where there is no ground (in a
    house). From ground.bin (the fine part: float32 heights, then u8 kinds) or ground.pak (the plain one, engine/src/groundpak.ts: gzip of a
    32 byte header SFG1, u32 n, f32 cell, x0, z0, base, step; n * n u8 kinds; the heights' steps as the residuals of the predictor left +
    below - below-left, zigzagged, low bytes then high bytes. The residuals summed along both ways give the steps back.) None without either"""
    f = ground_part(tile, "ground.bin")
    if f is not None:
        return np.fromfile(f, dtype=np.float32, count=1024 * 1024).reshape(1024, 1024)
    f = ground_part(tile, "ground.pak")
    if f is None:
        return None
    import gzip
    raw = gzip.decompress(f.read_bytes())
    if raw[:4] != b"SFG1":
        return None
    n = int(np.frombuffer(raw, np.uint32, 1, 4)[0])
    base, step = (float(v) for v in np.frombuffer(raw, np.float32, 2, 20))
    N = n * n
    k = np.frombuffer(raw, np.uint8, N, 32).reshape(n, n)
    z = np.frombuffer(raw, np.uint8, N, 32 + N).astype(np.int64) | (np.frombuffer(raw, np.uint8, N, 32 + 2 * N).astype(np.int64) << 8)
    r = np.where(z & 1, -((z + 1) >> 1), z >> 1).reshape(n, n)
    q = np.cumsum(np.cumsum(r, 0), 1) & 0xFFFF
    h = (base + step * q).astype(np.float32)
    h[k == 255] = np.nan
    return h


def fronts(rows, tile, cat):
    """What BUILDINGS hangs on its fronts (work/houses/rooms_for_items@i_j.json, windows): iron shutters, shut over the opening or open
    (swung square to the wall at the jambs, or folded flat on it beside the window), and balconies before windows. Behind shut shutters the
    goods on the sill go, and outside whatever stands in a leaf or in a balcony's room. -> (rows, Counter of what went)"""
    from scipy.spatial import cKDTree
    f = SF / f"work/houses/rooms_for_items@{tile[0]}_{tile[1]}.json"
    W = [w for w in json.loads(f.read_text())["windows"] if w.get("shutters") or w.get("balcony")] if f.exists() else []
    if not W:
        return rows, Counter()
    kw = cKDTree(np.array([[w["c"][0] + ORIGIN[0], w["c"][2] + ORIGIN[2]] for w in W]))
    gone, keep = Counter(), []
    for q in rows:
        kind, X, Y, Z = q[:4]
        sz = cat.get(kind, {}).get("size", [.3, .3, .3])
        half, why = max(sz[0], sz[2]) / 2, None
        for i in kw.query_ball_point([X, Z], 2.5):
            w = W[i]
            n = np.array(w["n"], float)
            d = np.array([X - w["c"][0] - ORIGIN[0], Z - w["c"][2] - ORIGIN[2]])
            a, o, hw = abs(d @ np.array([-n[1], n[0]])), d @ n, w["w"] / 2
            sh, ba = w.get("shutters"), w.get("balcony")
            if sh and sh["state"] == "shut":
                if o < 0 and a < hw and w["sill"] - .05 < Y < w["top"]:
                    why = "goods behind shut shutters"
                elif -.02 < o < .1 + half and a < hw + .05 and w["sill"] - .1 < Y < w["top"]:
                    why = "on shut shutters"
            elif sh and w["sill"] - .3 < Y < w["top"] + .1:
                if "square" in sh["sides"][0]:
                    if hw - half - .05 < a < hw + half + .05 and 0 < o < .6 + half:
                        why = "in an open shutter"
                elif hw - .02 < a < hw + .69 + half and 0 < o < .08 + half:
                    why = "on a shutter folded on the wall"
            if why is None and ba and a < hw + .6 + half and 0 < o < ba["depth"] + .05 + half and ba["floorTop"] - .35 < Y < ba["railTop"] + .3:
                why = "in a balcony"
            if why:
                break
        if why:
            gone[why] += 1
        else:
            keep.append(q)
    return keep, gone


GRATE_OPEN = {2: .20, 6: .28, 3: .30, 0: .20, 1: .20, 4: .32, 5: .36}      # tree_grate's looks: the radius of the opening (trees.py GRATES)


def grates(rows, tile, finish="fine"):
    """The iron grates round the street trees: where GROUND made wells (places.json of the tile) they lie on those, and the placement's grates
    near a well go (laid round round7's trunks before there were wells); where the trees' rows give a grate without a well (plain: a grate
    on the walk, trees_city.py pit()) it lies there and the placement's grate within 1.3 m of that tree goes; where they give a bordered bed
    (no grate's opening fits the trunk) a tree_border lies there instead. A placement's grate on a tree's bed whose opening is narrower than
    the trunk goes (the bed's soil stays), and so does a bordered bed round a trunk thicker than its plants leave room for. The trees' rows
    say which look, which way, and how far the tree is let down (trees.py grate()). -> (rows, [what was laid])"""
    from scipy.spatial import cKDTree
    W = []
    f = ground_part(tile, "places.json")
    if f is not None:
        W = json.loads(f.read_text()).get("wells", [])
    T, A = [], []
    f = TREES[finish] / f"trees@{tile[0]}_{tile[1]}/rows.json"
    if f.exists():
        A = [r for r in json.loads(f.read_text()) if tile_of(r["x"], r["z"]) == tile]
        T = [r for r in A if r.get("grate") or r.get("border")]
    at = [[w["x"], w["z"]] for w in W] + [[r["x"], r["z"]] for r in T]
    if at:
        kw = cKDTree(np.array(at))
        rows = [q for q in rows if q[0] not in ("tree_grate", "tree_border") or kw.query([q[1], q[3]])[0] > 1.3]
    if A:                                                    # what the placement laid round round7's trunks, for the trunks there now
        kt = cKDTree(np.array([[r["x"], r["z"]] for r in A]))
        keep = []
        for q in rows:
            if q[0] in ("tree_grate", "tree_border"):
                d, k = kt.query([q[1], q[3]])
                if d < .6:
                    if A[k].get("no_pit"):                        # too steep there (trees_city.py level_enough())
                        continue
                    tr = float(A[k].get("trunk", .1))
                    if q[0] == "tree_grate" and GRATE_OPEN.get(int(q[4][1]), .2) < tr + .02:
                        continue
                    if q[0] == "tree_border" and tr > .2:
                        continue
            keep.append(q)
        rows = keep
    laid = []
    kw = cKDTree(np.array([[w["x"], w["z"]] for w in W])) if W else None
    for r in T:
        X, Z = float(r["x"]), float(r["z"])
        if r.get("grate"):
            g = r["grate"]
            if g.get("on", "well") == "well" and kw is not None and not square_well(W, kw, X, Z):
                g = dict(g, on="walk")                       # the well GROUND made is not the square the grate was chosen for: it lies on the walk
            Y = float(g["y"])
            laid.append(dict(x=round(X, 3), z=round(Z, 3), y=round(Y, 3), look=g["look"], heading=g["heading"], tree=r["species"], sink=g["sink"],
                             on=g.get("on", "well")))
            # the row's 11th word: on a well (set into the ground as the lids are) or on the walk (lies on it)
            rows.append(("tree_grate", X, Y, Z, [None, g["look"], X % 256, Y, Z % 256, g["heading"], 1.0, *g.get("slope", (0.0, 0.0)), 0, g.get("on", "well")]))
        else:
            b = r["border"]
            Y = float(b["y"])
            look = int(hashed_place("border", X, Z) * 10)
            laid.append(dict(x=round(X, 3), z=round(Z, 3), y=round(Y, 3), look=look, heading=b["heading"], tree=r["species"], border=b["scale"]))
            rows.append(("tree_border", X, Y, Z, [None, look, X % 256, Y, Z % 256, b["heading"], b["scale"], *b.get("slope", (0.0, 0.0)), 0, "walk"]))
    return rows, laid


def square_well(W, kw, X, Z):
    """GROUND's well at x, z (its middle within 5 cm) is a square (trees.py grate(): sides within 8 cm, 97 % of its rectangle)"""
    import shapely
    d, k = kw.query([X, Z])
    if d > .05:
        return False
    g = shapely.Polygon(W[k]["ring"])
    m = g.minimum_rotated_rectangle
    c = np.asarray(m.exterior.coords)[:4]
    e = np.hypot(*(np.roll(c, -1, 0) - c).T)
    return bool(e.max() - e.min() <= .08 and g.area / m.area >= .97)


_OLD_LOOKS = {}


def added_looks(rows, cat):
    """kinds that have more looks now than when the placement chose its looks (LIB_OLD): a row takes one of the new ones with the share
    they have of all, chosen by the place (the same whichever tiles are made); kinds whose looks pair up (base) keep theirs -> rows, n"""
    if not _OLD_LOOKS:
        _OLD_LOOKS.update({k: v["looks"] for k, v in json.loads((LIB_OLD / "catalogue.json").read_text()).items()})
    out, n = [], 0
    for q in rows:
        kind, X, Y, Z, r = q
        old, new = _OLD_LOOKS.get(kind), cat.get(kind, {}).get("looks")
        if old and new and new > old and "base" not in cat[kind] and not (len(r) > 10 and r[10] == "more") and isinstance(r[1], int):
            u = hashed_place("looks added", kind, float(X), float(Z))
            share = (new - old) / new
            if u < share:
                r = list(r)
                r[1] = old + min(new - old - 1, int(u / share * (new - old)))
                q = (kind, X, Y, Z, r)
                n += 1
        out.append(q)
    return out, n


def hashed_place(*k):
    """a number in [0, 1) that stays the same for the same key (trees.py hashed)"""
    h = 2166136261
    for c in repr(tuple(round(v, 1) if isinstance(v, float) else v for v in k)).encode():
        h = ((h ^ c) * 16777619) % 2 ** 32
    return h / 2 ** 32


DOOR_FREE = 1.0          # metres before a door that stay clear (more where steps come out onto the walk)
_RAILS = {}


STEEP = .30                                  # pots and furniture keep off ground steeper than this (the wild banks of steep lots)
STEEP_GROUPS = {"plants", "planter", "furniture", "seating", "seat", "café", "table", "home", "household", "decoration", "yard sale",
                "electronics", "books", "shelf", "counter", "laundry", "fitness", "school", "give", "moving", "clothes", "for sale"}


def ground_kinds(tile):
    """GROUND's kind per 25 cm cell of the tile (0 other, 1 road, 2 kerb, 3 walk, 4 water, 255 none), from the same part as ground_cells"""
    f = ground_part(tile, "ground.bin")
    if f is not None:
        return np.fromfile(f, dtype=np.uint8, count=1024 * 1024, offset=1024 * 1024 * 4).reshape(1024, 1024)
    f = ground_part(tile, "ground.pak")
    if f is None:
        return None
    import gzip
    raw = gzip.decompress(f.read_bytes())
    if raw[:4] != b"SFG1":
        return None
    n = int(np.frombuffer(raw, np.uint32, 1, 4)[0])
    return np.frombuffer(raw, np.uint8, n * n, 32).reshape(n, n) if n == 1024 else None


def steep(rows, tile, G0, cat):
    """pots and furniture (STEEP_GROUPS) that stand on the ground of a yard or lot (kind 0) steeper than STEEP go: on the wild banks of
    steep lots a pot or a chair looks dropped. The slope is GROUND's, by central differences 75 cm (or the item's half size) either way
    along x and z. What stands on something (a stoop, a wall: more than 30 cm above the ground there), on pavements or where a sample has
    no ground stays. -> rows, Counter"""
    n = Counter()
    if G0 is None:
        return rows, n
    K = ground_kinds(tile)
    x0, z0 = ORIGIN[0] + TILE * (tile[0] - .5), ORIGIN[2] + TILE * (tile[1] - .5)

    def h(X, Z):
        c, r = int((X - x0) * 4), int((Z - z0) * 4)
        return float(G0[r, c]) if 0 <= c < 1024 and 0 <= r < 1024 else float("nan")

    out = []
    for q in rows:
        kind, X, Y, Z, r = q
        e = cat.get(kind, {})
        if e.get("group") not in STEEP_GROUPS or "mount" in e:
            out.append(q)
            continue
        c, rr = int((X - x0) * 4), int((Z - z0) * 4)
        g = h(X, Z)
        if math.isnan(g) or Y - g > .3 or (K is not None and K[rr, c] != 0):
            out.append(q)
            continue
        k = (r[6] if len(r) > 6 and r[6] else 1.0)
        d = max(.75, .5 * k * max(e["size"][0], e["size"][2]))
        a, b, cc, dd = h(X + d, Z), h(X - d, Z), h(X, Z + d), h(X, Z - d)
        if any(math.isnan(v) for v in (a, b, cc, dd)) or math.hypot(a - b, cc - dd) / (2 * d) <= STEEP:
            out.append(q)
            continue
        n[f"gone from slopes over {round(STEEP * 100)} %: {kind}"] += 1
    return out, n


def rail_band():
    """where streetcars and cable cars pass and people wait for them: OSM's tram and cable car tracks out of tunnels, 1.7 m each side of a
    track (a car is 2.7 m wide and sways), and the platforms within 6 m of them, 30 cm round; (union, STRtree of its pieces)"""
    if "band" not in _RAILS:
        import pickle
        import shapely
        O = pickle.load(open(SF / "work/streets/osm.pkl", "rb"))       # pipeline/streets_data.py: osm(), world metres
        tracks = [shapely.LineString(np.asarray(r["p"], float)) for r in O["rail"]
                  if r["t"].get("railway") in ("tram", "cable_car") and r["t"].get("tunnel") in (None, "no") and len(r["p"]) >= 2]
        plats = [shapely.Polygon(np.asarray(r["p"], float)) for r in O["other"] if r["t"].get("railway") == "platform" and len(r["p"]) >= 4]
        tree = shapely.STRtree(tracks)
        plats = [p for p in plats if p.is_valid and len(tree.query(p, predicate="dwithin", distance=6.0))]
        pieces = [t.buffer(1.7, cap_style="flat") for t in tracks] + [p.buffer(.3) for p in plats]
        _RAILS["band"] = (pieces, shapely.STRtree(pieces), tracks)
    return _RAILS["band"]


def rails(rows, tile, box, G0, cat):
    """what stands on streetcar tracks or their platforms (the market's tents by the Ferry Building on the F line) moves off them, the
    shortest way and up to 6 m, where it then stands clear of the tracks, of all else and on ground that is not road; else it goes.
    Flat things (12 cm or less: litter, lids), what is fixed to walls and what stands more than a metre above the ground (balconies,
    roofs) stay. -> rows, Counter"""
    import shapely
    pieces, tree, tracks = rail_band()
    x0, z0 = ORIGIN[0] + TILE * (tile[0] - .5), ORIGIN[2] + TILE * (tile[1] - .5)
    near = [pieces[k] for k in tree.query(shapely.box(x0 - 10, z0 - 10, x0 + TILE + 10, z0 + TILE + 10))]
    n = Counter()
    if not near:
        return rows, n
    band = shapely.union_all(near)

    def foot(q, dx=0.0, dz=0.0):
        kind, X, Y, Z, r = q
        lo, hi = box(kind, r[1])
        h, k = r[5], (r[6] if len(r) > 6 and r[6] else 1.0)
        c, s = math.cos(h), math.sin(h)
        return shapely.Polygon([(X + dx + (c * x + s * z) * k, Z + dz + (-s * x + c * z) * k) for x, z in ((lo[0], lo[2]), (hi[0], lo[2]), (hi[0], hi[2]), (lo[0], hi[2]))]), hi[1] - lo[1]

    def low(q):
        c, rr = int((q[1] - x0) * 4), int((q[3] - z0) * 4)
        return G0 is not None and 0 <= c < 1024 and 0 <= rr < 1024 and not np.isnan(G0[rr, c]) and q[2] - G0[rr, c] < 1.0

    F = [foot(q) for q in rows]
    hit = [i for i, (f, ht) in enumerate(F) if ht > .12 and "mount" not in cat.get(rows[i][0], {}) and f.intersects(band) and low(rows[i])]
    if not hit:
        return rows, n
    gone = set(hit)
    others = shapely.STRtree([F[i][0] for i in range(len(rows))])
    shifted, shifted_i = [], set()                          # footprints where moved ones stand now, and which they are
    K = None
    f = ground_part(tile, "ground.bin")
    if f is not None:
        K = np.fromfile(f, dtype=np.uint8, count=1024 * 1024, offset=1024 * 1024 * 4).reshape(1024, 1024)
    out = list(rows)
    for i in hit:
        q = rows[i]
        fp = F[i][0]
        if len(q[4]) > 10 and q[4][10] == "more":          # more.py's rows have their heights set: they go
            n[f"gone from streetcar tracks: {q[0]}"] += 1
            continue
        m = fp.centroid
        t = min(tracks, key=lambda L: L.distance(m))
        p = t.interpolate(t.project(m))
        v = np.array([m.x - p.x, m.y - p.y])
        v = v / max(np.linalg.norm(v), 1e-6)                # away from the nearest track; tries the other way too
        moved = False
        for w in (v, -v):
            for d in np.arange(.5, 6.01, .5):
                g, _ = foot(q, *(w * d))
                if g.intersects(band):
                    continue
                if any(j != i and j not in gone and j not in shifted_i and g.intersects(F[j][0]) for j in others.query(g)) or any(g.intersects(e) for e in shifted):
                    continue
                c, rr = int((m.x + w[0] * d - x0) * 4), int((m.y + w[1] * d - z0) * 4)
                if not (0 <= c < 1024 and 0 <= rr < 1024) or G0 is None or np.isnan(G0[rr, c]) or (K is not None and K[rr, c] in (1, 4)):
                    continue
                kind, X, Y, Z, r = q
                r = list(r)
                r[2], r[4] = r[2] + w[0] * d, r[4] + w[1] * d
                out[i] = (kind, X + w[0] * d, Y, Z + w[1] * d, r)
                shifted.append(g)
                shifted_i.add(i)
                gone.discard(i)
                n[f"moved off streetcar tracks: {kind}"] += 1
                moved = True
                break
            if moved:
                break
        if not moved:
            n[f"gone from streetcar tracks: {q[0]}"] += 1
    return [q for i, q in enumerate(out) if i not in gone], n


DOOR_OK = {"doormat", "door_sign", "door_wreath", "doorbell", "mail_slot", "house_number", "door_delivery"}   # what belongs at a door


def doors(rows, tile, cat):
    """Nothing stands within DOOR_FREE before a door (BUILDINGS' work/houses/doors@i_j.json: every street, shop and garage door of the tile;
    where there is none yet, the shops' doors of rooms_for_items@i_j.json). What hangs on the wall or above head height stays, and what
    belongs at a door (DOOR_OK). -> (rows, number gone, number of doors)"""
    from scipy.spatial import cKDTree
    D = []
    f = SF / f"work/houses/doors@{tile[0]}_{tile[1]}.json"
    if f.exists():
        for d in json.loads(f.read_text())["doors"]:
            D.append((np.array(d["from"], float), np.array(d["to"], float), np.array(d["n"], float), float(d.get("y", -1e9)), float(d.get("out") or 0)))
    else:
        g = SF / f"work/houses/rooms_for_items@{tile[0]}_{tile[1]}.json"
        if g.exists():
            for q in json.loads(g.read_text())["shops"]:
                d = q.get("door")
                if d:
                    D.append((np.array(d["from"], float), np.array(d["to"], float), np.array(q["normal"], float), float(q.get("floor", -1e9)), 0.0))
    if not D:
        return rows, 0, 0
    mid = np.array([(a + b) / 2 + ORIGIN[[0, 2]] for a, b, *_ in D])
    kd = cKDTree(mid)
    keep, gone = [], 0
    for q in rows:
        kind, X, Y, Z = q[:4]
        if kind in DOOR_OK:
            keep.append(q)
            continue
        sz = cat.get(kind, {}).get("size", [.3, .3, .3])
        half, hit = max(sz[0], sz[2]) / 2, False
        for i in kd.query_ball_point([X, Z], 4.0):
            a, b, n, y, out = D[i]
            u = b - a
            L = float(np.linalg.norm(u))
            if L < 1e-6:
                continue
            u /= L
            n = n / max(float(np.linalg.norm(n)), 1e-9)
            p = np.array([X, Z]) - ORIGIN[[0, 2]] - (a + b) / 2
            along, o = abs(float(p @ u)), float(p @ n)
            if along < L / 2 + half + .1 and -.3 < o < DOOR_FREE + out + half and Y < max(y, -1e8) + .6:
                hit = True
                break
        if hit:
            gone += 1
        else:
            keep.append(q)
    return keep, gone, len(D)


def lin(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def tri_area(V, T):
    return np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2


class Stage:
    def __init__(self, out):
        self.out = out
        (out / "tex/lab").mkdir(parents=True, exist_ok=True)
        self.bin = open(out / "stage.bin", "wb")
        self.at = 0
        self.meshes, self.instances, self.materials, self.lights = [], [], [], []
        self.mat_of = {}

    def put(self, a):
        a = np.ascontiguousarray(a)
        here = self.at
        self.bin.write(a.tobytes())
        pad = (-a.nbytes) % 16
        self.bin.write(b"\0" * pad)
        self.at += a.nbytes + pad
        return here

    def material(self, key, make):
        if key not in self.mat_of:
            self.mat_of[key] = len(self.materials)
            self.materials.append(make())
        return self.mat_of[key]


def zlib_place(x, z):
    """a number for a place, the same in every process"""
    import zlib
    return zlib.crc32(f"{round(x, 1)},{round(z, 1)}".encode())


class Labels:
    """The labels of the library, each cut out of its sheet once, at full size (4096 sheets: up to 0.3 mm a pixel), into LIB/lab: the same
    picture for every tile (the city keeps pictures by their content)."""

    def __init__(self, lib):
        j = json.loads((lib / "labels.json").read_text())
        self.lib = lib
        (LIB / "lab").mkdir(parents=True, exist_ok=True)
        self.names = list(j["labels"])
        L = [j["labels"][n] for n in self.names]
        self.rect = np.array([l["uv"] for l in L], float)          # in the models' uv (v up); the picture is read at (u, 1 - v)
        self.sheet = np.array([l["sheet"] for l in L])
        self.metres = np.array([l.get("m", [.3, .3]) for l in L], float)
        self.alpha = np.array([bool(l.get("alpha")) for l in L])
        self.sheets, self.cut, self.sizes = {}, {}, {}

    def size_of(self, s):
        """width and height of sheet s (read from its header: the sheet itself is opened only to cut what isn't cut yet)"""
        if s not in self.sizes:
            with Image.open(self.lib / ("labels.webp" if s == 0 else f"labels_{s}.webp")) as im:
                self.sizes[s] = im.size
        return self.sizes[s]

    def find(self, sheet, uv):
        """label number for each centre (u, v) of a triangle on that sheet"""
        out = np.full(len(uv), -1)
        for s in np.unique(sheet):
            on = np.nonzero(sheet == s)[0]
            cand = np.nonzero(self.sheet == s)[0]
            R = self.rect[cand]
            area = (R[:, 2] - R[:, 0]) * (R[:, 3] - R[:, 1])
            c = (R[:, :2] + R[:, 2:]) / 2
            for a in range(0, len(on), 512):
                q = uv[on[a:a + 512]]
                m = (R[None, :, 0] <= q[:, 0, None] + 1e-6) & (q[:, 0, None] <= R[None, :, 2] + 1e-6) & (R[None, :, 1] <= q[:, 1, None] + 1e-6) & (q[:, 1, None] <= R[None, :, 3] + 1e-6)
                best = np.where(m, area[None], np.inf).argmin(1)
                miss = ~m.any(1)
                if miss.any():   # outside every label by rounding: the nearest centre
                    best[miss] = ((q[miss, None] - c[None]) ** 2).sum(-1).argmin(1)
                out[on[a:a + 512]] = cand[best]
        return out

    def picture(self, n):
        """cuts label n out of its sheet with a margin of 2 pixels; -> (file, crop in picture uv: x0, y0, x1, y1 with y down)"""
        if n not in self.cut:
            s = int(self.sheet[n])
            name = f"{n}_" + re.sub(r"[^A-Za-z0-9_.-]", "_", self.names[n]) + ".png"
            f = LIB / "lab" / name
            if s not in self.sheets and not f.exists():
                self.sheets[s] = Image.open(self.lib / ("labels.webp" if s == 0 else f"labels_{s}.webp"))
                self.sheets[s].load()
            W, H = self.size_of(s)
            u0, v0, u1, v1 = self.rect[n]
            x0, x1 = max(0, math.floor(u0 * W) - 2), min(W, math.ceil(u1 * W) + 2)
            y0, y1 = max(0, math.floor((1 - v1) * H) - 2), min(H, math.ceil((1 - v0) * H) + 2)
            if not f.exists():
                crop = self.sheets[s].crop((x0, y0, x1, y1)).convert("RGBA" if self.alpha[n] else "RGB")
                crop.save(f.with_suffix(".tmp.png"), compress_level=3)
                f.with_suffix(".tmp.png").replace(f)               # whole or not at all: other processes cut too
            self.cut[n] = (str(f), (x0 / W, y0 / H, x1 / W, y1 / H))
        return self.cut[n]


def components(V, T):
    """connected pieces of a set of triangles (by shared corners, after merging corners closer than 0.1 mm)"""
    key = np.rint(V * 1e4).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    parent = np.arange(inv.max() + 1)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for t in inv[T]:
        a = root(t[0])
        parent[root(t[1])] = a
        parent[root(t[2])] = a
    r = np.array([root(i) for i in range(len(parent))])
    _, comp = np.unique(r[inv[T[:, 0]]], return_inverse=True)
    return comp.ravel()


def lamp_groups(V, T):
    """which lamp each lens triangle belongs to: pieces of glass closer than 12 cm are one lamp (a flood light's lens is often five pieces)"""
    comp = components(V, T)
    k = comp.max() + 1
    if k == 1:
        return comp, 1
    a = tri_area(V, T) + 1e-12
    cc = np.array([np.average(V[T[comp == j]].mean(1), axis=0, weights=a[comp == j]) for j in range(k)])
    lamp = fcluster(linkage(cc, "single"), .12, "distance") - 1
    _, lamp = np.unique(lamp, return_inverse=True)
    return lamp.ravel()[comp], lamp.max() + 1


def kmeans(P, w, k, seed=1):
    r = np.random.default_rng(seed)
    C = P[r.choice(len(P), k, replace=False)].copy()
    a = np.zeros(len(P), int)
    for _ in range(20):
        a = ((P[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                C[j] = np.average(P[a == j], axis=0, weights=w[a == j])
    return a


class Collector:
    """the materials of one mesh as it is made: keys and how to make each, numbered in the mesh's own order (Export.mesh puts them into a stage)"""

    def __init__(self):
        self.keys, self.makes, self.at = [], [], {}

    def material(self, key, make):
        if key not in self.at:
            self.at[key] = len(self.keys)
            self.keys.append(key)
            self.makes.append(make)
        return self.at[key]


class Export:
    def __init__(self, args):
        self.args = args
        self.lib = Path(args.lib)
        self.built = Path(args.built)
        self.cat = json.loads((self.lib / "catalogue.json").read_text())
        self.surf_dir = Path(args.surf)
        self.layers = json.loads((self.surf_dir / "layers.json").read_text())["layers"]
        self.metres = np.array([L["metres"] for L in self.layers])
        self.labels = Labels(self.lib)
        self.npz, self.made, self.made_bytes, self.placed = {}, {}, 0, {}
        self.finish = "plain" if os.environ.get("SF_FINISH") == "plain" else "fine"
        self.begin(Path(args.out))

    def begin(self, out):
        """a new stage (one part); what was made of the forms stays for the next"""
        self.st = Stage(out)
        self.more = None
        self.mesh_of, self.lamps_of = {}, {}
        self.n = Counter()

    # ------------------------------------------------------------ materials
    def layer_material(self, l, sheet):
        L = self.layers[l]
        nm = L["name"]
        through = THIN.get(nm, THIN_SHEET.get(nm, 0) if sheet else 0)

        def make():
            p = [through, L["metres"], L["metres"], 0, *L["under"], L["underMetal"], L["underRough"], *L["dirt"]]
            return dict(name=nm + (" sheet" if through and sheet else ""), family="items", flags=["thin"] if through else [],
                        color=str(self.surf_dir / f"{l}_c.webp"), detail=str(self.surf_dir / f"{l}_d.webp"), height=str(self.surf_dir / f"{l}_h.webp"),
                        base=[1, 1, 1], rough=1, metal=1, bump=1, emit=[0, 0, 0], p=[round(float(v), 4) for v in p])
        return self.col.material(("L", l, through), make)

    def glass_material(self):
        """drinking glasses, carafes, salt cellars: film that is smooth (rough under 0.1 in the recipe) is a real pane, one sheet"""
        return self.col.material(("G",), lambda: dict(name="glass items", family="pbr", flags=["glass"], base=[.94, .96, .95], rough=.03, metal=0, emit=[0, 0, 0]))

    def label_material(self, n, sheet):
        file, _ = self.labels.picture(n)
        holes = bool(self.labels.alpha[n])
        through = LEAF_LABEL if sheet and holes else 0
        mx, my = self.labels.metres[n]

        def make():
            p = [through, mx, my, 1, .6, .57, .52, 0, .95, .09, .078, .062]
            return dict(name=f"label {self.labels.names[n]}", family="items", flags=(["cutout"] if holes else []) + (["thin"] if through else []),
                        color=file, base=[1, 1, 1], rough=1, metal=1, bump=1, emit=[0, 0, 0], p=[round(float(v), 4) for v in p])
        return self.col.material(("B", n, through), make)

    def glow_material(self, label, n, kind, emit, when, lit):
        """a lens: of layer n or label n; emit in cd/m², at the hours `when` (as in the contract)"""
        emit = float(f"{emit:.3g}")

        def make():
            m = dict(name=f"{kind} lens", family="items", flags=["lit"] if lit else [], base=[1, 1, 1], rough=1, metal=1, bump=1, emit=[emit] * 3)
            if when != "always":
                m["when"] = when
            if not label:
                L = self.layers[n]
                m.update(color=str(self.surf_dir / f"{n}_c.webp"), detail=str(self.surf_dir / f"{n}_d.webp"), height=str(self.surf_dir / f"{n}_h.webp"))
                p = [0, L["metres"], L["metres"], 4, *L["under"], L["underMetal"], L["underRough"], *L["dirt"]]
            else:
                file, _ = self.labels.picture(n)
                mx, my = self.labels.metres[n]
                m.update(color=file)
                if self.labels.alpha[n]:
                    m["flags"] = m["flags"] + ["cutout"]
                p = [0, mx, my, 5, .6, .57, .52, 0, .95, .09, .078, .062]
            m["p"] = [round(float(v), 4) for v in p]
            return m
        return self.col.material(("G", label, n, kind, emit, str(when), lit), make)

    def scrub_body(self, V, tint, T, tri_label):
        """a bush's body (SCRUB_BODY): each lobe drawn towards its middle, its foot where it was; darker"""
        body = np.isin(tri_label, [i for i, nm in enumerate(self.labels.names) if nm.startswith("scrub_mass_")])
        if not body.any():
            return V, tint
        V, tint = V.copy(), tint.copy()
        Tb = T[body]
        comp = components(V.astype(np.float64), Tb)
        f, dark = SCRUB_BODY
        for c in range(comp.max() + 1):
            v = np.unique(Tb[comp == c])
            m = V[v].mean(0)
            foot = V[v, 1].min()
            V[v, 0] = m[0] + (V[v, 0] - m[0]) * f
            V[v, 2] = m[2] + (V[v, 2] - m[2]) * f
            V[v, 1] = foot + (V[v, 1] - foot) * f
        v = np.unique(Tb)
        tint[v, :3] = np.rint(tint[v, :3] * dark).astype(np.uint8)
        self.n["bush bodies drawn smaller"] += int(comp.max()) + 1
        return V, tint

    # ------------------------------------------------------------ public art with pictures of its own
    def art_of(self, kind, x, z):
        """the design of the piece of `kind` at world x, z: from the whole city's list (every piece its own as long as there are designs), or for one
        that isn't in it (placed by hand) by its place"""
        if not hasattr(self, "arts"):
            self.arts = {}
        if kind not in self.arts:
            pts = []
            look = ART_KINDS[kind]
            for f in sorted(Path(self.args.placed).glob("*_*.json")):
                if not re.fullmatch(r"-?\d+_-?\d+\.json", f.name) or f'"{kind}"'.encode() not in f.read_bytes():
                    continue
                D = json.loads(f.read_text())
                i, j = (int(v) for v in f.stem.split("_"))
                pts += [(i * 256 + r[2], j * 256 + r[4]) for r in D["rows"] if D["kinds"][r[0]] == kind and look in (None, int(r[1]))]
            names = ART_.PAINTED + [ART_.GOLD] if kind == "heart_sculpture" else ART_.BEAR
            self.arts[kind] = (np.array(pts, float).reshape(-1, 2), ART_.assign(pts, names, kind), names)
        P, got, names = self.arts[kind]
        if len(P):
            d = np.hypot(P[:, 0] - x, P[:, 1] - z)
            if d.min() < .5:
                return got[int(d.argmin())]
        return names[zlib_place(x, z) % len(names)]

    def art_picture(self, kind, art):
        """-> (file, metres wide, high) of design `art` on `kind`, made from the finest form so that every form reads it alike"""
        if kind == "heart_sculpture":
            V, n, T = self.painted_tris(kind, 0)
            return ART_.heart_picture(art, V, n, T), 4 * ART_.HALF, 2 * ART_.HALF
        return ART_.bear_picture(art), 2 * ART_.BEAR_HALF, 2 * ART_.BEAR_HALF

    def painted_tris(self, kind, look):
        """the finest form of a look: corners, normals and its painted triangles (layer paint)"""
        z = self.form(kind)
        pre = f"{look}.0.item."
        V, n, T, su = (z[pre + k] for k in ("position", "normal", "index", "isurf"))
        n = n[:, :3].astype(np.float32) / 127
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        T = T.astype(np.int64)
        return V.astype(np.float64), n, T[su[T[:, 0], 0] == self.paint_layer()]

    def paint_layer(self):
        return next(i for i, L in enumerate(self.layers) if L["name"] == "paint")

    def art_material(self, kind, art):
        file, mx, my = self.art_picture(kind, art)

        def make():
            p = [0, mx, my, 1, .58, .57, .54, 0, .7, .09, .078, .062]       # under the paint: the grey of a primed shell
            return dict(name=f"art {kind} {art}", family="items", flags=[], color=str(file), base=[1, 1, 1], rough=1, metal=1, bump=1,
                        emit=[0, 0, 0], p=[round(float(v), 4) for v in p])
        return self.col.material(("A", kind, art), make)

    def painted(self, kind, art, V, n, uv, tint, surf, T, tl, mats):
        """the painted triangles of a form take the picture of design `art`: their corners doubled where two sides of the picture meet, uv in the
        picture, the tint white (the picture has the colours); the rest stays"""
        pt = np.nonzero(tl == self.paint_layer())[0]
        if not len(pt):
            return V, n, uv, tint, surf, T
        if kind == "heart_sculpture":
            V0, n0, T0 = self.painted_tris(kind, 0)
            side, uvc = ART_.heart_uv(V.astype(np.float64), n, T[pt], ART_.heart_frame(V0, T0))
        else:
            side, uvc = ART_.bear_uv(V.astype(np.float64), T[pt])
        pair = np.stack([T[pt].ravel(), np.repeat(side, 3)], 1)
        upair, first, inv = np.unique(pair, axis=0, return_index=True, return_inverse=True)
        src = upair[:, 0]
        T = T.copy()
        T[pt] = (len(V) + inv.ravel()).reshape(-1, 3)
        white = tint[src].copy()
        white[:, :3] = 255
        V, n, surf = (np.concatenate([a, a[src]]) for a in (V, n, surf))
        tint = np.concatenate([tint, white])
        uv = np.concatenate([uv, uvc.reshape(-1, 2)[first]])
        mats[pt] = self.art_material(kind, art)
        self.n[f"painted triangles: {kind}"] += int(len(pt))
        return V, n, uv, tint, surf, T

    # ------------------------------------------------------------ forms
    def form(self, kind):
        if kind not in self.npz:
            if len(self.npz) > 40:
                self.npz.clear()
            f, _ = form_file(kind)
            z = np.load(f if f is not None else self.built / f"{kind}.npz", allow_pickle=True)
            self.npz[kind] = {k: z[k] for k in z.files}
        return self.npz[kind]

    def box(self, kind, look):
        """(min, max) of the finest form of a look, its own frame (x, y up, z front)"""
        key = (kind, int(look))
        if key not in BOXES_OF:
            z = self.form(kind)
            ps = [z[f"{look}.0.{part}.position"] for part in ("item", "item_cut", "glow") if f"{look}.0.{part}.position" in z and len(z[f"{look}.0.{part}.position"])]
            P = np.concatenate(ps).astype(np.float64) if ps else np.zeros((1, 3))
            BOXES_OF[key] = (P.min(0), P.max(0))
        return BOXES_OF[key]

    def thick(self, kind, look):
        """height of the finest form of a look, metres"""
        z = self.form(kind)
        ys = [z[f"{look}.0.{part}.position"][:, 1] for part in ("item", "item_cut", "glow") if f"{look}.0.{part}.position" in z and len(z[f"{look}.0.{part}.position"])]
        return float(max(y.max() for y in ys) - min(y.min() for y in ys)) if ys else 0.0

    def size_of(self, kind, look, lod=0):
        """(triangles, box size x y z) of a form"""
        z = self.form(kind)
        T, ps = 0, []
        for part in ("item", "item_cut", "glow"):
            pre = f"{look}.{lod}.{part}."
            if pre + "index" in z and len(z[pre + "index"]):
                T += len(z[pre + "index"])
                ps.append(z[pre + "position"])
        if not ps:
            return 0, None
        P = np.concatenate(ps).astype(np.float64)
        return T, P.max(0) - P.min(0)

    def budget(self, uses, most=TILE_TRIS):
        """uses: {(kind, look, lod): instances} of a tile. Keeps the most used look of each kind and lod, then more looks as long as the tile stays under
        TILE_TRIS, the most used first (by sqrt(uses) / rank / triangles). A look left out is drawn as a kept look of its kind that fits in its box
        (each way no more than SAME_SIZE larger, and not under 60 % of it along the ground), the nearest in size; a look that none fits stays, and the
        choice is made again with it. -> ({(kind, look, lod): look}, triangles with all looks, triangles kept)"""
        info = {k: self.size_of(*k) for k in uses}
        total = sum(info[k][0] for k in uses)
        if total <= most:
            return {}, total, total
        by = {}
        for (kind, look, lod), n in uses.items():
            by.setdefault((kind, lod), []).append((n, look))
        for L in by.values():
            L.sort(key=lambda x: (-x[0], x[1]))

        for slack, least in ((SAME_SIZE, .6), (2 * SAME_SIZE, .45)):      # if the looks that must stay are too many: a looser fit, once
            def fits(q, k):
                a, b = info[q][1], info[k][1]
                return a is not None and b is not None and bool(np.all(a <= b + slack)) and a[0] >= least * b[0] and a[2] >= least * b[2]

            must = {(kind, L[0][1], lod) for (kind, lod), L in by.items()}
            must |= {k for k in uses if self.cat[k[0]]["group"] in WORDS or k[0] in SET_IN}    # numbers and signs say something; GROUND fits its collars to the lids' looks
            for _ in range(60):                 # `must` only grows: this ends when every look left out has one that fits
                keep = set(must)
                tot = sum(info[k][0] for k in keep)
                extra = []
                for (kind, lod), L in by.items():
                    for r, (n, look) in enumerate(L[1:], 1):
                        if (kind, look, lod) not in keep:
                            extra.append((math.sqrt(n) / (r + 1) / max(info[(kind, look, lod)][0], 1), kind, look, lod))
                extra.sort(key=lambda e: (-e[0], e[1], e[2]))
                for sc, kind, look, lod in extra:
                    t = info[(kind, look, lod)][0]
                    if tot + t <= most:
                        keep.add((kind, look, lod))
                        tot += t
                remap, stuck = {}, set()
                for k in uses:
                    if k in keep:
                        continue
                    ok = [q for q in keep if q[0] == k[0] and q[2] == k[2] and fits(q, k)]
                    if ok:
                        remap[k] = min(ok, key=lambda q: (float(np.max(np.abs(info[q][1] - info[k][1]))), q[1]))[1]
                    else:
                        stuck.add(k)
                if not stuck:
                    break
                must |= stuck
            for k in stuck:
                tot += info[k][0]
            if tot <= most:
                break
        return remap, total, tot

    def mesh(self, kind, look, lod, art=None):
        """the mesh of a look in the stage: made once a process (made()), its materials numbered in the stage that takes it; `art`: the
        design of a painted picture (art.py) that takes the place of the paint"""
        key = (kind, look, lod, art)
        if key in self.mesh_of:
            return self.mesh_of[key]
        m = self.make(kind, look, lod, art)
        if m is None:
            self.mesh_of[key] = None
            return None
        st = self.st
        at = np.array([st.material(k, mk) for k, mk in zip(m["keys"], m["makes"])] or [0], np.uint16)
        tag = form_file(kind)[1] + (" b1" if lod == 0 and self.cat[kind]["group"] == "scrub" else "")
        e = dict(name=f"{kind} {look} l{lod}{tag}" + (f" {art}" if art else ""), verts=len(m["P"]), tris=len(m["IDX"]), pos=st.put(m["P"]), nrm=st.put(m["N"]), uv=st.put(m["UV"]),
                 col=st.put(m["COL"]), x=st.put(m["X"]), idx=st.put(m["IDX"]), mats=st.put(at[m["MATS"]]))
        self.mesh_of[key] = len(st.meshes)
        st.meshes.append(e)
        self.lamps_of[key[:3]] = m["lamps"]
        return self.mesh_of[key]

    def make(self, kind, look, lod, art=None):
        key = (kind, look, lod, art)
        if key in self.made:
            return self.made[key]
        if self.made_bytes > MADE_BYTES:                  # a long list of tiles: forget what was made, all at once
            self.made.clear()
            self.made_bytes = 0
        self.col = Collector()
        z = self.form(kind)
        lamp = LAMP.get(kind, LAMP_DEFAULT)
        P, N, UV, COL, X, IDX, MATS, glowT = [], [], [], [], [], [], [], []
        o = 0
        for part in ("item", "item_cut", "glow"):
            pre = f"{look}.{lod}.{part}."
            if pre + "index" not in z or not len(z[pre + "index"]):
                continue
            V, n, uv, tint, surf, T = (z[pre + k] for k in ("position", "normal", "uv", "itint", "isurf", "index"))
            T = T.astype(np.int64).copy()
            V = V.astype(np.float32)
            n = n[:, :3].astype(np.float32) / 127
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
            uv = uv.astype(np.float64).copy()
            tl = surf[T[:, 0], 0].astype(int)
            tri_label = np.full(len(T), -1)
            lt = np.nonzero(tl >= 251)[0]
            onl = surf[:, 0] < 251
            # layers: uv in metres -> in their pictures (v down)
            if onl.any():
                met = self.metres[np.minimum(surf[onl, 0], len(self.layers) - 1)]
                uv[onl] = np.stack([uv[onl, 0] / met, -uv[onl, 1] / met], 1)
            # labels: each triangle finds its label; a corner shared by two labels is doubled; uv -> in the label's own picture
            if len(lt):
                ln = self.labels.find(255 - tl[lt], uv[T[lt]].mean(1))
                tri_label[lt] = ln
                pair = np.stack([T[lt].ravel(), np.repeat(ln, 3)], 1)
                upair, inv = np.unique(pair, axis=0, return_inverse=True)
                src = upair[:, 0]
                u2 = uv[src].copy()
                for q in np.unique(upair[:, 1]):
                    on = upair[:, 1] == q
                    _, (x0, y0, x1, y1) = self.labels.picture(q)
                    u = u2[on]
                    u2[on] = np.stack([(u[:, 0] - x0) / (x1 - x0), ((1 - u[:, 1]) - y0) / (y1 - y0)], 1)
                T[lt] = (len(V) + inv.ravel()).reshape(-1, 3)
                V, n, tint, surf = (np.concatenate([a, a[src]]) for a in (V, n, tint, surf))
                uv = np.concatenate([uv, u2])
            mats = np.zeros(len(T), np.uint16)
            groups = set(zip(tl.tolist(), tri_label.tolist()))
            if part == "glow":
                lm, per, when, how = lamp
                A = max(float(tri_area(V.astype(float), T).sum()), 1e-5)
                if how.startswith("glow:"):
                    emit, lit = float(how[5:]), False
                else:
                    total = lm * (lamp_groups(V.astype(float), T)[1] if per == "each" else 1)
                    emit, lit = total / (math.pi * A), True        # a lens that sends its lumens out evenly to one side
                for l, q in groups:
                    on = (tl == l) & (tri_label == q)
                    mats[on] = self.glow_material(l >= 251, q if l >= 251 else l, kind, emit, HOURS[when], lit)
                if lit:
                    glowT.append(T + o)
            else:
                for l, q in groups:
                    on = (tl == l) & (tri_label == q)
                    mats[on] = self.label_material(q, part == "item_cut") if l >= 251 else self.layer_material(l, part == "item_cut")
                    if l < 251 and (self.layers[l]["name"] == "film" or self.layers[l]["name"] == "plastic" and kind in CLEAR):
                        smooth = on & (surf[T[:, 0], 2] < 26)
                        if smooth.any():
                            mats[smooth] = self.glass_material()
            if art and part != "glow":
                V, n, uv, tint, surf, T = self.painted(kind, art, V, n, uv, tint, surf, T, tl, mats)
            if lod == 0 and self.cat[kind]["group"] == "scrub" and len(lt):
                V, tint = self.scrub_body(V, tint, T, tri_label)
            # the vertex word: metal | roughness << 8 (on a label the metal byte marks a twig of a bush: 17 or 34)
            X.append(surf[:, 1].astype(np.uint32) | (surf[:, 2].astype(np.uint32) << 8))
            COL.append(np.column_stack([tint[:, :3], surf[:, 3]]).astype(np.uint8))      # a: 128 + dirt * 127, or 128 - wear * 128
            P.append(V)
            N.append(n)
            UV.append(uv.astype(np.float32))
            IDX.append(T + o)
            MATS.append(mats)
            o += len(V)
        if not P:
            self.made[key] = None
            return None
        P, N, UV, COL, X, IDX, MATS = (np.concatenate(a) for a in (P, N, UV, COL, X, IDX, MATS))
        used = np.zeros(len(P), bool)          # the corners that labels left behind
        used[IDX.ravel()] = True
        re_ = np.cumsum(used) - 1
        P, N, UV, COL, X = P[used], N[used], UV[used], COL[used], X[used]
        IDX = re_[IDX]
        glowT = [re_[g] for g in glowT]
        m = dict(P=np.ascontiguousarray(P, np.float32), N=np.ascontiguousarray(N, np.float32), UV=np.ascontiguousarray(UV, np.float32),
                 COL=np.ascontiguousarray(COL, np.uint8), X=np.ascontiguousarray(X, np.uint32), IDX=np.ascontiguousarray(IDX, np.uint32),
                 MATS=np.ascontiguousarray(MATS, np.uint16), keys=self.col.keys, makes=self.col.makes,
                 lamps=self.lamps(P, N, COL, np.concatenate(glowT) if glowT else None, lamp))
        self.made[key] = m
        self.made_bytes += sum(m[k].nbytes for k in ("P", "N", "UV", "COL", "X", "IDX", "MATS"))
        return m

    def lamps(self, P, N, COL, T, lamp):
        """the lights that stand for an item's lenses, in its own frame: [(pos, dir, radius, lumens, colour)]"""
        if T is None or not len(T):
            return []
        lm, per, when, how = lamp
        V = P.astype(float)
        comp, k = lamp_groups(V, T)
        a = tri_area(V, T) + 1e-9
        c = V[T].mean(1)
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        fn *= np.sign((fn * N[T].mean(1)).sum(1, keepdims=True) + 1e-12)        # the corners' normals say which side is out
        tint = lin(COL[T[:, 0], :3])
        total = lm * (k if per == "each" else 1)
        if k > MOST_LIGHTS:      # a string of many bulbs: a few lights, each for the bulbs around it (the lumens stay those of all of them)
            cc = np.array([np.average(c[comp == j], axis=0, weights=a[comp == j]) for j in range(k)])
            ca = np.array([a[comp == j].sum() for j in range(k)])
            comp = kmeans(cc, ca, MOST_LIGHTS)[comp]
            k = MOST_LIGHTS
        out, A = [], a.sum()
        for j in range(k):
            on = comp == j
            if not on.any():
                continue
            w = a[on]
            p = np.average(c[on], axis=0, weights=w)
            d = fn[on].sum(0)
            flat = np.linalg.norm(d) / max(np.linalg.norm(fn[on], axis=1).sum(), 1e-12)
            d = d / max(np.linalg.norm(d), 1e-12)
            if flat > .6:      # a flat lens: the light just in front of it, not inside the lamp; a globe: in its middle
                r = float(np.sqrt(w.sum() / math.pi))
                p = p + d * .02
            else:
                r = float(np.sqrt(w.sum() / (4 * math.pi)))
            col = np.average(tint[on], axis=0, weights=w)
            if total * w.sum() / A < 2:      # a speck of a screen: it glows, but lights nothing
                continue
            out.append((p, d if flat > .3 else np.array([0, -1.0, 0]), min(max(r, .005), .2), total * w.sum() / A, col / max(col.max(), 1e-6)))
        return out

    # ------------------------------------------------------------ placing
    def run(self):
        placed = Path(self.args.placed)
        dressed = Path(self.args.dressed) if self.args.dressed else None
        rows, took = [], 0
        tile = self.args.tile
        if tile is None:
            box, grow = BLOCK, RINGS[-1]
        elif tile == "far":
            box, grow = AREA, RINGS[-1]
        else:
            ti, tj = (int(v) for v in tile.split(","))
            box, grow = (ORIGIN[0] + TILE * (ti - .5), ORIGIN[0] + TILE * (ti + .5), ORIGIN[2] + TILE * (tj - .5), ORIGIN[2] + TILE * (tj + .5)), 0.0
        lo = np.floor((np.array([box[0], box[2]]) - grow) / 256).astype(int)
        hi = np.floor((np.array([box[1], box[3]]) + grow) / 256).astype(int)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                f = placed / f"{i}_{j}.json"
                R = self.args.dressed_r
                if f.exists():
                    if f not in self.placed:                     # round7's tiles are 256 m from the world's 0: each serves up to four of ours
                        if len(self.placed) > 64:
                            self.placed.clear()
                        self.placed[f] = json.loads(f.read_text())
                    D = self.placed[f]
                    mine = [(D["kinds"][r[0]], i * 256 + r[2], r[3], j * 256 + r[4], r) for r in D["rows"]]
                    if dressed and (dressed / f.name).exists():
                        # the block dressed by hand (pipeline/items_dress.py): within R of the middle what the run --near placed, beyond it the city's
                        # (a run --near places all only within its radius; farther out its tiles have little more than the walls' fixtures)
                        E = json.loads((dressed / f.name).read_text())
                        cx, cz = self.args.dressed_at
                        mine = [q for q in mine if math.hypot(q[1] - cx, q[3] - cz) >= R] + \
                               [q for q in ((E["kinds"][r[0]], i * 256 + r[2], r[3], j * 256 + r[4], r) for r in E["rows"]) if math.hypot(q[1] - cx, q[3] - cz) < R]
                        took += 1
                    rows += mine
        if tile is None:
            rg = ring(np.array([r[1] for r in rows]), np.array([r[3] for r in rows]))
        elif tile == "far":                      # outside the tiles: ring B and C round them
            rg = np.array([3 if in_area(r[1], r[3]) else max(1, int(g)) for r, g in zip(rows, ring(np.array([r[1] for r in rows]), np.array([r[3] for r in rows]), AREA))], int)
        else:                                    # in the tile: what has its origin in it
            rows = [q for q in rows if tile_of(q[1], q[3]) == (ti, tj)]
            rows, self.n["looks added since the placement, taken by place"] = added_looks(rows, self.cat)
            G0 = ground_cells((ti, tj))
            mo = None
            if MORE:
                from more import More
                mo = More((ti, tj), self.finish, self.cat, self.box, ground_part, G0, SET_IN)
                rows = mo.before(rows)            # litter by district and street (fine): sorted by fronts and doors as the placement's is
            rows, gone = fronts(rows, (ti, tj), self.cat)
            for k, v in gone.items():
                self.n[f"gone for BUILDINGS' fronts: {k}"] = v
            rows, gone, nd = doors(rows, (ti, tj), self.cat)
            self.n["doors kept clear"], self.n["gone from before doors"] = nd, gone
            before = sum(1 for q in rows if q[0] == "tree_grate")
            rows, laid = grates(rows, (ti, tj), self.finish)
            self.n["grates of the placement gone for GROUND's wells"] = before - sum(1 for q in rows if q[0] == "tree_grate") + len(laid)
            self.n["grates laid on GROUND's wells"] = len(laid)
            (self.st.out / "grates.json").write_text(json.dumps(laid))
            if mo is not None:
                t_more = time.time()
                rows = mo.after(rows)             # a site if the tile has one, plants on the fronts
                self.more = mo.report()
                self.more["seconds"] = round(time.time() - t_more, 1)
                (self.st.out / "more.json").write_text(json.dumps(self.more, indent=1))
                print(f"more ({self.more['version']}): {sum(mo.added.values())} rows in {self.more['seconds']} s; {', '.join(p['what'] for p in self.more['places']) or 'no site'}", flush=True)
            rows, moved = rails(rows, (ti, tj), self.box, G0, self.cat)     # off the streetcars' tracks and platforms
            self.n.update(moved)
            rows, gone = steep(rows, (ti, tj), G0, self.cat)                # pots and furniture off the wild banks
            self.n.update(gone)
            rg = np.array([0 if tile_of(r[1], r[3]) == (ti, tj) else 3 for r in rows], int)
        st = self.st
        seen = Counter()
        lods, remap = {}, {}
        if tile in (None, "far"):
            G0 = None
        else:
            # the ground of the tile (GROUND's ground.bin: 1024 x 1024 cells of 25 cm from the tile's corner, rows along z; none under houses)
            G = G0
            if G0 is not None:
                from scipy.ndimage import distance_transform_edt
                ii = distance_transform_edt(np.isnan(G0), return_distances=False, return_indices=True)
                G = G0[ii[0], ii[1]]

            def ground(X, Z):
                """GROUND's height under x, z (bilinear in its 25 cm cells), or None under a house"""
                fx, fz = (X - box[0]) * 4 - .5, (Z - box[2]) * 4 - .5
                c0, r0 = int(math.floor(fx)), int(math.floor(fz))
                if not (0 <= c0 < 1023 and 0 <= r0 < 1023):
                    return None
                q = G0[r0:r0 + 2, c0:c0 + 2]
                if np.isnan(q).any():
                    return None
                tx, tz = fx - c0, fz - r0
                return float((q[0, 0] * (1 - tx) + q[0, 1] * tx) * (1 - tz) + (q[1, 0] * (1 - tx) + q[1, 1] * tx) * tz)
            uses = Counter()
            for n_, ((kind, X, Y, Z, r), g) in enumerate(zip(rows, rg)):
                if g > 2 or kind not in self.cat:
                    continue
                e = self.cat[kind]
                high = G is not None and Y - G[min(1023, max(0, int((Z - box[2]) * 4))), min(1023, max(0, int((X - box[0]) * 4)))] > \
                    (HIGH_GREEN if "mount" in e and e["group"] in GREEN else HIGH)
                lods[n_] = (1 if self.cat[kind]["group"] in ON_ROOFS or high else 0) + (self.finish == "plain")
                self.n["a form coarser: on roofs or high up"] += int(bool(self.cat[kind]["group"] in ON_ROOFS or high))
                uses[(kind, int(r[1]), lods[n_])] += 1
            remap, before_, after_ = self.budget(uses, PLAIN_TRIS if self.finish == "plain" else TILE_TRIS)
            self.n["looks drawn as another of their kind"] = len(remap)
            print(f"tile {ti},{tj}: {before_ / 1e6:.2f} M unique triangles with all looks, {after_ / 1e6:.2f} M kept; {len(remap)} looks drawn as another of the same size")
        for n_, ((kind, X, Y, Z, r), g) in enumerate(zip(rows, rg)):
            if g > 2:
                continue
            if kind not in self.cat:
                self.n["unknown kind"] += 1
                continue
            lod = lods.get(n_, g)
            if g == 0 and kind in GROUND_OWNS:
                self.n["ground's, in ring A"] += 1
                continue
            C = self.cat[kind]
            k = r[6] if len(r) > 6 else 1.0
            if g == 2 and max(C["size"]) * k < FAR_SMALL and not C["lit"]:
                self.n["small, in ring C"] += 1
                continue
            look = remap.get((kind, int(r[1]), lod), int(r[1]))
            art = None
            if kind in ART_KINDS and ART_KINDS[kind] in (None, int(r[1])):
                art = self.art_of(kind, X, Z)
                if kind == "heart_sculpture":
                    look, art = (5, None) if art == ART_.GOLD else (0, art)
                elif look != ART_KINDS[kind]:          # drawn as another look of its kind (the budget): that one keeps its own paint
                    art = None
                self.n[f"painted pictures: {kind}"] += int(art is not None)
            mi = self.mesh(kind, look, lod, art)
            if mi is None:
                self.n["no form"] += 1
                continue
            h = r[5]
            sx = r[7] if len(r) > 7 else 0.0
            sz = r[8] if len(r) > 8 else 0.0
            s, c = math.sin(h), math.cos(h)
            if G0 is not None and kind not in SET_IN and not (len(r) > 10 and r[10] == "more"):   # standing on round7's ground: on GROUND's now (its slabs
                # lifted by roots, its kerbs); more.py's rows stand on GROUND's already, the flat ones lifted over the slabs' steps
                gy = ground(X, Z)
                if gy is not None and abs(Y - gy) < .12:
                    self.n["on GROUND's ground"] += 1
                    Y = gy
            t = np.array([X, Y, Z]) - ORIGIN
            if g == 0 and kind in SET_IN and not (len(r) > 10 and r[10] == "walk"):
                t[1] -= max(0.0, self.thick(kind, look) - .001) * k
                self.n["set into the ground, in ring A"] += 1
            M = np.array([[c * k, 0, s * k, t[0]],                                  # as itemBuild.ts: turned, scaled, and the foot follows the slope
                          [(c * sx - s * sz) * k, k, (s * sx + c * sz) * k, t[1]],
                          [-s * k, 0, c * k, t[2]]])
            ix = len(st.instances)
            st.instances.append(dict(mesh=mi, m=[round(float(v), 6) for v in M.ravel()], x=ix))
            self.n[f"ring {'ABC'[g]}"] += 1
            seen[(g, kind)] += 1
            when, how = LAMP.get(kind, LAMP_DEFAULT)[2:]
            shop = len(r) > 9 and r[9]
            if shop and (kind, look, lod, "in") not in self.lamps_of:
                self.lamps_of[(kind, look, lod, "in")] = merged(self.lamps_of[(kind, look, lod)])
            for p, d, rad, lum, col in self.lamps_of[(kind, look, lod, "in") if shop else (kind, look, lod)]:
                if g == 2 and lum < SPLIT_FAR:
                    continue
                D = M[:, :3] @ d
                l = dict(kind="point", pos=[round(float(v), 4) for v in M[:, :3] @ p + M[:, 3]], radius=round(rad * k, 4), lumens=round(float(lum), 1),
                         color=[round(float(v), 4) for v in col], when=HOURS[when], why=kind)
                if how.startswith("spot"):
                    _, a0, a1 = how.split(":")
                    l.update(kind="spot", dir=[round(float(v), 4) for v in D / max(np.linalg.norm(D), 1e-9)], angle=[float(a0), float(a1)])
                if shop:                                        # it stands in a shop (the row's light of the shop): behind glass
                    l["inside"] = True
                st.lights.append(l)
                self.n[f"lights {'ABC'[g]}"] += 1
        st.bin.close()
        tris = sum(m["tris"] for m in st.meshes)
        drawn = sum(st.meshes[i["mesh"]]["tris"] for i in st.instances)
        name = "items" if tile is None else f"items@{'far' if tile == 'far' else f'{ti}_{tj}'}"
        most = PLAIN_TRIS if self.finish == "plain" else TILE_TRIS
        if tile not in (None, "far") and tris > most:
            print(f"over the budget of a tile: {tris / 1e6:.2f} M unique triangles of {most / 1e6:.1f} M")
        info = dict(part=name, finish=self.finish, placed=str(placed), more=getattr(self, "more", None), dressed=f"{dressed}: {took} tiles" if dressed else None, counts=dict(self.n), meshes=len(st.meshes), tris=tris, drawn=drawn, lights=len(st.lights),
                    materials=len(st.materials), labels=sum(1 for m in st.materials if "/lab/" in str(m.get("color", ""))), bin_mb=round(st.at / 1e6),
                    kinds={R: sorted({k for (g, k) in seen if "ABC"[g] == R}) for R in "ABC"})
        (st.out / "stage.json").write_text(json.dumps(dict(part=name, bin="stage.bin", meshes=st.meshes, instances=st.instances, materials=st.materials,
                                                           textures=[dict(file=str(self.surf_dir / "0_h.webp"), use="height")], lights=st.lights, info=info)))
        print(json.dumps({k: v for k, v in info.items() if k != "kinds"}, indent=1))
        print("kinds in ring A:", len(info["kinds"]["A"]), " B:", len(info["kinds"]["B"]), " C:", len(info["kinds"]["C"]))


def main():
    """one part, or with SF_TILES="i,j i,j ..." (or SF_TILE) one part for each tile in one process, in the finish SF_FINISH (plain or fine):
    the stage in work/items/engine/[plain/]stage@i_j, the part written by items.mjs into parts/ or parts_plain/ (SF_PARTS stays in force)"""
    words = (os.environ.get("SF_TILES") or os.environ.get("SF_TILE") or "").split()
    tiles = [w for w in words if re.fullmatch(r"-?\d+,-?\d+", w)]
    if tiles and "--tile" not in sys.argv:
        return many(tiles)
    a = argparse.ArgumentParser()
    a.add_argument("--placed", default=str(SF / "round7/data/items"))
    a.add_argument("--dressed", help="placement of the part of the map round the block with DRESS set: its tiles take the place of the city's")
    a.add_argument("--dressed-r", type=float, default=225, help="what lies within so many metres of the origin comes from --dressed: the radius of its run --near, round the origin")
    a.add_argument("--dressed-at", type=lambda v: [float(t) for t in v.split(",")], default=[ORIGIN[0], ORIGIN[2]], help="x,z: the middle of the run --near, if not the origin")
    a.add_argument("--built", default=str(SF / "work/items/built"))
    a.add_argument("--lib", default=str(LIB_NOW))
    a.add_argument("--surf", default=str(SF / "work/items/engine/surf2k"))
    a.add_argument("--out", default=str(SF / "work/items/engine/stage"))
    a.add_argument("--tile", help="i,j: part items@i_j, what has its origin in that tile, all as ring A; far: part items@far, what lies outside the 3 x 3 tiles")
    Export(a.parse_args()).run()


def many(tiles):
    """the tiles one after the other in one process: what was loaded and made stays for the next; a tile that fails is said and skipped"""
    fin = "plain" if os.environ.get("SF_FINISH") == "plain" else "fine"
    work = Path(os.environ.get("SF_ITEMS_STAGE") or SF / "work/items/engine") / ("plain" if fin == "plain" else "")   # (a test's elsewhere)
    args = argparse.Namespace(placed=str(SF / "round7/data/items"), dressed=None, dressed_r=225.0, dressed_at=[ORIGIN[0], ORIGIN[2]], built=str(SF / "work/items/built"),
                              lib=str(LIB_NOW), surf=str(SF / "work/items/engine/surf2k"), out=str(work / f"stage@{tiles[0].replace(',', '_')}"), tile=tiles[0])
    if fin == "fine" and os.environ.get("SF_DRESSED", "1") != "0":   # the hand-dressed run round Columbus (pipeline/items_dress.py), as the nine tiles had it
        args.dressed, args.dressed_at, args.dressed_r = str(SF / "work/items/tl3"), [830.0, 2135.0], 560.0
    E, bad = None, []
    here = Path(__file__).resolve().parent
    for t in tiles:
        t0 = time.time()
        n = t.replace(",", "_")
        if fin == "fine" and max(abs(int(v)) for v in t.split(",")) <= 1 and not os.environ.get("SF_NINE"):
            print(f"items@{n} (fine): one of the nine tiles, made with --tile as before: left as it is; SF_NINE=1 makes it anew", flush=True)
            continue
        out = work / f"stage@{n}"
        args.out, args.tile = str(out), t
        try:
            if E is None:
                E = Export(args)
            else:
                E.args = args
                E.begin(out)
            E.run()
            t1 = time.time()
            r = subprocess.run(["node", str(here / "items.mjs"), str(out)], cwd=here.parent.parent, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"items.mjs: {r.stderr[-800:]}")
            if fin == "plain":
                (out / "stage.bin").unlink(missing_ok=True)       # the part holds it now
            print(f"items@{n} ({fin}): {t1 - t0:.1f} s stage, {time.time() - t1:.1f} s part; {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''}", flush=True)
        except Exception as e:            # noqa: BLE001
            bad.append(t)
            print(f"items@{n} ({fin}) failed: {type(e).__name__}: {e}", flush=True)
    if bad:
        print("failed:", " ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
