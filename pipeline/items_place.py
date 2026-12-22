"""Where the small things of docs/ITEMS.md lie.

  python items_place.py [--out folder [--near x,z,r]]     -> public/data/items/{tile}.json, or the folder (for a part of the map, to try things): {"kinds": [...], "rows": [[kind, look, x, y, z, heading, scale, (slope x, slope z)]]}

Every house front, shop front, tree bed and stretch of kerb is a place with its own chance of having something. A place that has something
gets a group: one kind picked by its weight for that place, then more of the same group. Nothing stands in the way of people walking.
Run after the buildings, the trees and whenever the catalogue has grown.
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import shapely

import items_banks
import items_ground
import items_lots
import items_numbers
import items_over
import items_sites
import items_solid
import items_stalls
import items_stories
import items_walls
import items_wild
import items_windows
import landmark_mask
import sfm
from common import CORE, OUT, WORK
from items_rnd import rnd
from ground_height import _tile, deck_y, ground_y
from items_ground import on_ground
from streets_base import log

CAT = json.loads((Path(os.environ.get("ITEMS_OUT") or OUT.parent / "assets/items") / "catalogue.json").read_text())      # ITEMS_OUT and FIXTURES: to try things that are not live yet
CELL_TRIS = 250_000
HOMES, SHOPS = {"flats", "apartments", "house"}, {"mixed", "retail"}


ALONE = {"small_stage": 700, "bounce_house": 450, "photo_booth": 260, "security_robot": 380, "emergency_phone": 110, "tarot_table": 130, "caricature_stand": 60, "bucket_drums": 220, "hotdog_cart": 70, "candy_cart": 110,
         "souvenir_cart": 60, "corn_cart": 60, "wrapped_piano": 900, "bottle_tree": 90, "swing_seat": 60, "camera_trailer": 420, "street_piano": 900, "ghost_bike": 1100, "community_fridge": 700, "shoeshine_stand": 420, "pedicab": 150, "claw_machine": 140, "kiddie_ride": 120, "atm": 70, "busker_kit": 110, "wheelchair": 170, "mobility_scooter": 150,
         "tree_swing": 110, "roofing_job": 240, "prayer_flags": 60, "tube_man": 35, "wire_shoes": 160, "delivery_bike": 14, "odd_planter": 34, "yard_art": 26}      # metres to the next one of its kind
SWAP = {"porch_lamp": [("porch_lamp", 6), ("porch_globe", 5), ("porch_lantern", 8), ("porch_shade", 4), ("porch_sconce", 6)]}      # fixtures.ts hangs up the first one, one of these takes its place
# two doors side by side share these: of a family only one thing within so many metres on the same wall
SHARED = {k: v for v in (("lamp", 1.35, "porch_lamp porch_globe porch_lantern porch_shade porch_sconce barn_lamp flood_light"), ("bell", 1.2, "doorbell intercom"), ("camera", .95, "camera"), ("inlet", 1.2, "fire_connection"),
                         ("gong", 1.2, "sprinkler_bell"), ("pipe", .95, "downspout"), ("blade", 1.1, "blade_board blade_box blade_round"), ("awning", .9, "awning_slope awning_dome")) for k in v[2].split()}
LIFT = {"picnic_blanket": .06, "yoga_mats": .05, "kite": .04}      # lies on the blades of the grass, not on the soil

# what lies under each kind of tree, and which of the looks of gutter_leaves (every eighth is alike) has the colour of it
FALL = {"tree_pine": ("pine_litter", 5), "tree_cypress": ("cypress_litter", 5), "tree_redwood": ("cypress_litter", 5), "tree_eucalyptus": ("gum_litter", 5), "tree_ginkgo": ("ginkgo_litter", 2), "tree_plane": ("plane_litter", 0),
        "tree_magnolia": ("magnolia_litter", 1), "tree_ficus": ("ficus_litter", 4), "tree_cherry": ("cherry_litter", 3), "tree_plum": ("plum_litter", 7), "tree_olive": ("olive_litter", 4), "tree_elm": ("elm_litter", 6),
        "tree_brisbane": ("brisbane_litter", 3), "tree_metrosideros": ("pohutukawa_litter", 1), "tree_pittosporum": ("pittosporum_litter", 2), "palm_fan": ("palm_boots", 1), "palm_canary": ("palm_boots", 1), "palm_queen": ("palm_boots", 1)}
ROOMY = {"koi_pond"}
SHELVED = {"dog", "coyote", "cat", "squirrel", "raccoon", "skunk", "heron", "parrots", "small_birds"}      # seen in the game from two or three metres they are toys (a coat of grained wood, no feathers) and never move: not placed until there are better ones
# places at a landmark where nothing of ours may stand (x, z): the way under the Fairmont's marquee with its four posts, and its drive
KEEP = [((450.42, 1568.19), (452.23, 1557.65), (459.13, 1558.83), (457.32, 1569.38)),
        ((448.9, 1577), (453.8, 1549.6), (460.3, 1550.7), (455.4, 1578)),                 # and the pavement before it
        ((445.9, 1580.8), (450.9, 1580.8), (450.9, 1585.8), (445.9, 1585.8)), ((451.8, 1546.4), (456.8, 1546.4), (456.8, 1551.4), (451.8, 1551.4)),       # its two lowered kerbs
        ((447.45, 1588.48), (452.83, 1590.22), (460.71, 1575.03), (461.62, 1571.53), (463.44, 1554.39), (460.54, 1544.66), (455.11, 1543.83)),
        # the steps of Mission Dolores; the paving at the foot of the stair from Geary up to the Peace Plaza
        ((-941, -1562), (-917, -1562), (-917, -1534), (-941, -1534)), ((-1201, 728), (-1190, 728), (-1190, 738), (-1201, 738))]
KEEP = [(np.array(q), (*(np.min(q, 0) - 4), *(np.max(q, 0) + 4))) for q in KEEP]


WEEDS = {"crack_weeds", "daisy_tuft", "dandelions", "sourgrass", "dock_weeds", "ground_cover", "bunch_grass", "grass_clump"}      # low ones may stay in the joint beside a flight
 
ART = {"heart_sculpture", "sculpture"}


class Steps:
    """The flights of steps out of doors as they are drawn (the meshes "stairs" of the ground): ground_y knows only what lies under them. Nothing stands on them or right before them."""

    def __init__(self):
        self.cells = None

    def __call__(self, kind, p, y, k):
        if self.cells is None:
            self.cells = set()
            for f in (OUT / "ground").glob("*_*.sfm"):
                if f.stem.endswith("_far"):
                    continue
                i, j = map(int, f.stem.split("_"))
                for m in sfm.read(f):
                    if m["name"] == "stairs":                                          # every cell a triangle reaches, not only its corners
                        t = np.asarray(m["position"], float).reshape(-1, 3)[np.asarray(m["index"]).reshape(-1, 3)][:, :, [0, 2]] + [i * 256, j * 256]
                        for (a, b), (c, d) in zip(np.floor(t.min(1) / 4).astype(int).tolist(), np.floor(t.max(1) / 4).astype(int).tolist()):
                            self.cells |= {(u, v) for u in range(a - 1, c + 2) for v in range(b - 1, d + 2)}
        if (int(p[0] // 4), int(p[1] // 4)) not in self.cells:
            return False
        w, h, d = CAT[kind]["size"]
        r = .08 if h * k < .15 and kind in WEEDS else .4 * min(w, d) * k + (.15 if kind in items_ground.GREEN or h * k < .12 else 2.6 if kind in ART else .55 if max(w, d) * k < 1.3 else 1.1)      # twigs may hang over the edge; before the first step one wants to walk; nobody puts a sculpture at the head of a flight
        a = np.arange(16) * np.pi / 8
        q = np.concatenate([[[0, 0]], *(f * r * np.column_stack([np.cos(a), np.sin(a)]) for f in ((.5, 1) if r < 1.4 else (.25, .5, .75, 1)))])
        x, z = p[0] + q[:, 0], p[1] + q[:, 1]
        i, j = int(p[0] // 256), int(p[1] // 256)
        s = np.concatenate([_tile(i + u, j + v, ("stairs",)).at(x - (i + u) * 256, z - (j + v) * 256)[0] for u in (-1, 0, 1) for v in (-1, 0, 1)])    # a flight may reach over the edge of its tile
        s = s[np.isfinite(s)]
        return bool(len(s)) and float(np.abs(s - y).min()) < 1.6


steps = Steps()


def _within(q, p):
    """is p inside the polygon q?"""
    a, b = q - p, np.roll(q, -1, 0) - p
    c = (a[:, 1] > 0) != (b[:, 1] > 0)
    return bool((c & (a[:, 0] - a[:, 1] * (b[:, 0] - a[:, 0]) / np.where(c, b[:, 1] - a[:, 1], 1) > 0)).sum() % 2)


# two cafes that stand alone on a square: nobody lives there
PAVILIONS = [(686, 1041, 713, 1069), (778, 1080, 806, 1108)]
AT_HOME = {"tv_antenna", "laundry_line", "flue_pipe", "chimney_brick", "chimney_stucco", "ride_mower", "car_tyre", "old_tub", "toilet", "kids_bike", "yard_games", "big_dish", "sat_dish"}
# clipped hedges along the back of a pavement, from here to there: beside the Fairmont's drive in Mason Street
# (the line of their middles, the height of the terrace they stand on or None: on the ground). On the wall at the corner of Sacramento Street, behind its top, round into Mason Street, and over the end of the walk;
# on the wall in California Street, its lower piece on the lawn as it slopes
HEDGES = [([(460.40, 1605.54), (453.19, 1605.23), (449.60, 1604.49), (448.11, 1603.93), (446.14, 1603.21), (445.55, 1602.78), (446.19, 1598.98)], 88.15), ([(446.19, 1598.98), (447.50, 1591.74)], None),
          ([(455.82, 1543.25), (458.21, 1529.25)], None), ([(461.33, 1521.90), (464.77, 1522.47)], None), ([(464.77, 1522.47), (473.74, 1523.95), (473.96, 1525.06)], 88.15)]
MODELS = [(x0, z0, x0 + m.shape[1] * landmark_mask.CELL, z0 + m.shape[0] * landmark_mask.CELL) for _, x0, z0, _, m, *_ in landmark_mask._load()]
BOUGHS = {"tree_plane", "tree_ficus", "tree_elm", "tree_magnolia", "tree_pine", "tree_cypress", "tree_eucalyptus", "tree_metrosideros"}      # strong enough for a swing
FROND = {"palm_fan": (0, 3), "palm_canary": (3, 6), "palm_queen": (6, 9)}               # looks of palm_frond


class Place:
    def __init__(self):
        self.cat, self.tiles, self.disc, self.door, self.used, self.n, self.trunks, self.beds = CAT, {}, {}, {}, {}, {}, {}, {}
        self.deny, self.on = (), lambda name, p, r=0: False                            # kinds that don't belong to this shop; what the ground is (items_sites.run)
        self.lone, self.rooms_, self.gone, self.lots = {}, None, None, None
        self.edges = items_walls.Walls(CAT)
        self.by, self.drop, self.tall = {}, {}, []                                                    # tall: what is seen from all over town (items_over.py)
        for k, c in CAT.items():
            for p, w in c["places"].items():
                if k in SHELVED or k == "sleeping_cat" and p not in ("window_sill", "balcony"):      # behind a pane it will do
                    continue
                if c.get("mount") and not p.startswith("wall"):      # it hangs on a wall whatever the place: items_fixtures.py
                    continue
                if p == "restaurant" and ("shop_window" in c["places"] or "cafe_inside" in c["places"]):      # these stand inside
                    continue
                self.by.setdefault(p, []).append((k, w * (.35 if c["group"] == "litter" else 1)))      # small rubbish has its own round along the kerbs
                self.drop.setdefault(p, []).append((k, w))

    def walls(self, parts):
        """parts: [(polygon, height of its foot, use of the house)]; what `indoors` looks at"""
        l = [(g.buffer(-.15), y) for g, y, use in parts if use != "shed"]                # the roof of a petrol station has no walls
        l = [(g, y) for g, y in l if not g.is_empty]
        self.rooms_ = shapely.STRtree([g for g, _ in l]), np.array([y for _, y in l], float)

    def indoors(self, X, y):
        """Which of these points lie in a house that reaches down to the ground there. The lidar and the map of surfaces still have a lawn or scrub where somebody has built since."""
        X, res = np.atleast_2d(np.asarray(X, float)), np.zeros(len(np.atleast_2d(X)), bool)
        if self.rooms_ is not None and len(X):
            i, j = self.rooms_[0].query(shapely.points(X), predicate="intersects")
            res[i[self.rooms_[1][j] < np.broadcast_to(np.asarray(y, float), len(X))[i] + 1.6]] = True
        return res

    def modelled(self, gone, rest):
        """gone: the plain blocks of houses that have a model of their own (landmarks.json), which aren't drawn; rest: all other houses"""
        self.gone = [shapely.STRtree(l) for l in (gone, rest)] + [[g.bounds for g in gone]] if gone else None

    def in_air(self, p, y):
        """On a wall, a ledge or the roof of a block that isn't drawn: the model there has other walls. On the plot of such a house: its steps, pots and bins are the model's."""
        if self.lots and self.lots.at(p) or any(x0 < p[0] < x1 and z0 < p[1] < z1 for x0, z0, x1, z1 in MODELS) and items_lots.porch(p):
            return True
        if self.gone is None or y is None or not any(a - 1.6 < p[0] < c + 1.6 and b - 1.6 < p[1] < d + 1.6 for a, b, c, d in self.gone[2]):
            return False
        p = shapely.Point(*p)
        d, e = (min((g.distance(p) for g in t.geometries[t.query(p.buffer(1.6))]), default=9) for t in self.gone[:2])
        return d < 1.6 and d < e

    def free(self, p, r, flat=False):
        """flat: it lies in the paving, so it may be in front of a door"""
        i, j = int(p[0] // 4), int(p[1] // 4)
        return all((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 > (q[2] + r) ** 2 for a in (-1, 0, 1) for b in (-1, 0, 1)
                   for q in (*self.disc.get((i + a, j + b), ()), *self.beds.get((i + a, j + b), ()), *(() if flat else self.door.get((i + a, j + b), ()))))

    def bed(self, p):
        """the tree there has an open bed of its own, with slabs that its roots have lifted (`treebed` in docs/PROPS.md): no border, no grate, nothing on it"""
        return any(abs(q[0] - p[0]) + abs(q[1] - p[1]) < .1 for a in (-1, 0, 1) for b in (-1, 0, 1) for q in self.beds.get((int(p[0] // 4) + a, int(p[1] // 4) + b), ()))

    def block(self, p, r):
        self.disc.setdefault((int(p[0] // 4), int(p[1] // 4)), []).append((p[0], p[1], r))

    def passage(self, p, u, n, half, front, want=1.75, keep=True):
        """People can walk past: nothing stands within `want` metres before something of this half width that reaches `front` metres out from p. keep: and nothing will"""
        c = p + n * (front + 1.0)
        i, j = int(c[0] // 4), int(c[1] // 4)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for x, z, r in self.disc.get((i + a, j + b), ()):
                    q = np.array([x, z]) - p
                    if abs(q @ u) < half + .1 + .6 * r and -.1 < q @ n - front - .6 * r < want:          # discs are larger than the pole or the trunk in them
                        return False
        if keep:
            for e in np.linspace(-half, half, max(1, int(half / .5) + 1)):
                q = p + u * e + n * (front + .95)
                self.door.setdefault((int(q[0] // 4), int(q[1] // 4)), []).append((q[0], q[1], .8))
        return True

    def seen(self, kind, p, far=30.0):
        """The looks of this kind that stand within `far` metres."""
        i, j = int(p[0] // 30), int(p[1] // 30)
        return [q[2] for a in (-1, 0, 1) for b in (-1, 0, 1) for q in self.used.get((kind, i + a, j + b), ()) if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < far ** 2]

    def pick(self, place, key, group=None, lean=True, at=None, strict=False):
        """A kind for this place by weight; lean: there is a wall for things that need one; at: not one that is there already within 30 m, if there are others
        (strict: none at all then)."""
        c = [(k, w) for k, w in (self.drop if group == "litter" else self.by).get(place, ()) if w and (group is None or CAT[k]["group"] == group) and (lean or not CAT[k]["back"]) and k not in self.deny]
        if at is not None:
            c = [(k, w) for k, w in c if k in OFTEN or not self.seen(k, at)] or ([] if strict else c)
        if not c:
            return None
        t = rnd("pick", place, *key) * sum(w for _, w in c)
        for k, w in c:
            t -= w
            if t <= 0:
                return k
        return c[-1][0]

    def stand(self, kind, p, heading, k=1.0):
        """How it stands on the ground there: height of its middle, slope along x and z. None: its foot would hang over an edge or stand in a step.
        What is taller than a man is upright with its lowest corner on the ground, everything else goes with the slope."""
        c = CAT[kind]
        a, b = max(.03, (c["max"][0] - c["min"][0]) * k * .42), max(.03, (c["max"][2] - c["min"][2]) * k * .42)
        s, t = np.sin(heading), np.cos(heading)
        x, z = np.array([t, -s]), np.array([s, t])
        o = np.asarray(p, float) + (x * (c["max"][0] + c["min"][0]) + z * (c["max"][2] + c["min"][2])) * k / 2      # the middle of its foot
        h = on_ground([o + x * a + z * b, o + x * a - z * b, o - x * a + z * b, o - x * a - z * b, o])
        lo, hi, mid = h.min(), h.max(), h[:4].mean()
        if c["max"][1] > 1.7:
            return None if hi - lo > .1 + .17 * 2 * max(a, b) else (lo, 0, 0)
        gx, gz = (h[0] + h[1] - h[2] - h[3]) / (4 * a), (h[0] - h[1] + h[2] - h[3]) / (4 * b)
        if max(abs(h[0] - h[1] - h[2] + h[3]) / 4, abs(h[4] - mid)) > .02 + .02 * (a + b) or np.hypot(gx, gz) > .36:
            return None
        sx, sz = x * gx + z * gz
        return (h[4] + mid) / 2 - (o - p) @ (sx, sz), sx, sz

    def landmark(self, kind, p, heading, k, y=None):
        """What the models of the landmarks (landmark_mask.py) say to a thing there: False, or how high it stands if that is on paving or a plinth of theirs, else None.
        False: in a wall or a room of theirs, over an edge of their steps, or it would reach up through a marquee."""
        if kind in AT_HOME and any(x0 < p[0] < x1 and z0 < p[1] < z1 for x0, z0, x1, z1 in PAVILIONS):
            return False
        near = [q for q, (x0, z0, x1, z1) in KEEP if x0 < p[0] < x1 and z0 < p[1] < z1]
        if not near and not any(x0 < p[0] < x1 and z0 < p[1] < z1 for x0, z0, x1, z1 in MODELS):
            return None
        c = CAT[kind]
        a, b = ((c["max"][i] - c["min"][i]) * k / 2 for i in (0, 2))
        s, t = np.sin(heading), np.cos(heading)
        x, z = np.array([t, -s]), np.array([s, t])
        o = np.asarray(p, float) + (x * (c["max"][0] + c["min"][0]) + z * (c["max"][2] + c["min"][2])) * k / 2
        if any(_within(q, o + x * a * i + z * b * j) for q in near for i, j in ((0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))):
            return False
        if landmark_mask.inside(*o, min(2.5, .8 * min(a, b))) or any(landmark_mask.inside(*(o + x * a * i + z * b * j)) for i, j in ((-.8, -.8), (.8, -.8), (-.8, .8), (.8, .8))):
            return False
        lid = landmark_mask.over(*o)
        if y is not None:                                                                  # at a wall that was there before the model: not under its paving either
            low = landmark_mask.floor(*o)
            return False if lid and y < lid < y + c["max"][1] * k or low and y < low - .04 else None
        f = [landmark_mask.floor(*(o + x * a * i + z * b * j)) for i, j in ((0, 0), (-.8, -.8), (.8, -.8), (-.8, .8), (.8, .8))]
        if not any(f):
            return False if lid and on_ground([o])[0] + c["max"][1] * k > lid else None
        return f[0] if all(f) and max(f) - min(f) < .03 and not (lid and f[0] + c["max"][1] * k > lid) else False

    def belongs(self, kind, p, place=None):
        """Not in water or where there is no ground, garden things not on paving, what rolls or is let into paving not on a lawn."""
        g = items_ground.name(p)
        if g in ("house", "water"):
            return False
        if kind in LIFT:       # a blanket with all of it on the grass
            r = max(CAT[kind]["size"][0], CAT[kind]["size"][2]) / 2 + .25
            return all(items_ground.name(np.asarray(p, float) + (r * np.cos(t), r * np.sin(t))) in ("lawn", "park") for t in np.arange(8) * np.pi / 4)
        if kind in ROOMY:       # let into the ground: level soil all round it, no wall of a raised bed and no trunk
            r = max(CAT[kind]["size"][0], CAT[kind]["size"][2]) / 2 + .3
            q = np.asarray(p, float) + r * np.column_stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)])
            if any(items_ground.name(e) not in items_ground.SOFT for e in q) or np.ptp(on_ground(q)) > .10 + .24 * r or any(np.hypot(*(p - e)) < r + .3 for a in (-1, 0, 1) for b in (-1, 0, 1) for e in self.trunks.get((int(p[0] // 8) + a, int(p[1] // 8) + b), ())):
                return False
        return g not in items_ground.SOFT if kind in items_ground.HARD else g in items_ground.SOFT or place in ("tree_bed", "litter") if kind in items_ground.GREEN else True

    def put(self, kind, p, y, heading, key, place, look=None, up=0.0, slope=None, size=None, shop=None):
        """y None: it stands on the ground (False if it can't there), up: so much above it. shop: it stands in a shop with this light.
        look: 0..1 of all there are, or a whole number: that look of the recipe or one of those that were made of it later (`base`)"""
        if kind in SHELVED:
            return False
        if kind in ALONE:
            if any(np.hypot(p[0] - q[0], p[1] - q[1]) < ALONE[kind] for q in self.lone.setdefault(kind, [])):
                return False
        c = CAT[kind]
        lo, hi = c.get("scale", [1, 1])
        k = size or lo + (hi - lo) * rnd("size", *key)
        own = self.landmark(kind, p, heading, k, y)
        if own is False or place not in ("lamp_post", "hedge") and self.in_air(p, y):      # the hedges were drawn by hand along the walls of the model
            self.n["in a landmark"] = self.n.get("in a landmark", 0) + 1
            return False
        if y is None:
            at = (own, 0, 0) if own else self.stand(kind, p, heading, k)
            if at is None or not self.belongs(kind, p, place):
                self.n["no foot" if at is None else "wrong ground"] = self.n.get("no foot" if at is None else "wrong ground", 0) + 1
                return False
            if not own and shop is None and (m := float(ground_y(p[0], p[1]))) < at[0] - .3 and not abs(float(deck_y(p[0], p[1])) - at[0]) < .5:      # the heights know nothing of the stairs down to a station: leaves hung over them
                self.n["over a hole"] = self.n.get("over a hole", 0) + 1
                return False
            if shop is None and self.indoors(p, at[0])[0]:
                self.n["in a house"] = self.n.get("in a house", 0) + 1
                return False
            if shop is None and self.edges.clash(kind, p, heading, k, place == "wall foot"):
                return False
            y, slope = at[0] + up + (LIFT.get(kind, 0) if items_ground.name(p) in items_ground.SOFT else 0), at[1:]
        elif place in ("yard_edge", "front_yard") and self.indoors(p, y)[0]:          # a yard as it was planned, and by now there is a house
            self.n["in a house"] = self.n.get("in a house", 0) + 1
            return False
        elif place in ("yard_edge", "front_yard", "wild", "bank", "trail", "park", "plots", "school") and self.edges.clash(kind, p, heading, k):
            return False
        if shop is None and not c.get("mount") and not kind.startswith("rail_") and steps(kind, p, y, k):
            self.n["on steps"] = self.n.get("on steps", 0) + 1
            return False
        if not np.isfinite([p[0], p[1], y, heading]).all():      # one NaN and the page can't read the tile
            self.n[f"no height: {kind}"] = self.n.get(f"no height: {kind}", 0) + 1
            return False
        if kind in ALONE:
            self.lone[kind].append(p)
        t = self.tiles.setdefault((int(p[0] // 256), int(p[1] // 256)), ([], []))
        if kind not in t[0]:
            t[0].append(kind)
        if isinstance(look, int):
            again = range(look, c["looks"], c.get("base", c["looks"]))
            n = again[int(rnd("again", *key) * len(again))]
        else:
            n = int((rnd("look", *key) if look is None else look) * c["looks"])
        if look is None:                                                              # another look than its neighbours
            there = self.seen(kind, p)
            n = next((m for m in ((n + q) % c["looks"] for q in range(c["looks"])) if m not in there), n)
        if kind == "granny_cart" and n == 3 and place != "sidewalk_shop":              # those have a price on them
            n = 1
        if kind == "wood_chair":                                                      # one has fallen over, one has a hole in its seat, one a note saying it is free: for the kerb
            n = (0, 4, 8)[n % 3] if place in ("shop_window", "cafe") else n - 3 if n in (3, 7) and place not in ("kerb_bulk", "alley") else n
        self.used.setdefault((kind, int(p[0] // 30), int(p[1] // 30)), []).append((p[0], p[1], n))
        t[1].append([t[0].index(kind), n, round(float(p[0] % 256), 3), round(float(y), 3), round(float(p[1] % 256), 3),
                     round(float(heading), 3), round(k, 3)])
        if slope is not None and max(abs(slope[0]), abs(slope[1])) > .004:
            t[1][-1] += [round(float(slope[0]), 3), round(float(slope[1]), 3)]
        if shop is not None:
            t[1][-1] += [0] * (9 - len(t[1][-1])) + [int(shop)]
        self.n[place] = self.n.get(place, 0) + 1
        return True

    def group(self, place, n, key, o, along, out, room, against, first=None, same=.75, only=()):
        """A few things side by side. o: middle of the spot, along/out: unit vectors, room: length there is, against: they stand at a wall.
        first: the kind to begin with, same: chance that the next thing is of the same group. only: nothing but these kinds (`kind:0,3`: nothing but these looks of it)."""
        deny = self.deny
        self.deny = {*deny, *(items_ground.HARD if items_ground.name(o + out * .5) in items_ground.SOFT else items_ground.GREEN)}
        try:
            self._group(place, n, key, o, along, out, room, against, first if first not in self.deny else None, same, [k for k in only if k.partition(":")[0] not in self.deny])
        finally:
            self.deny = deny

    def _group(self, place, n, key, o, along, out, room, against, first, same, only=()):
        first = first if first in CAT else only[int(rnd("only", *key) * len(only))] if only else self.pick(place, key, None, against, o)
        if not first:
            return
        at, stood = -room / 2, 0
        for i in range(2 * n + 2 if only else n):
            if stood == n:
                break
            k2 = (*key, i)
            fresh = [k for k in only if k in OFTEN or not self.seen(k.partition(":")[0], o)] or only
            kind = first if i == 0 else fresh[int(rnd("only", *k2) * len(fresh))] if only else ((rnd("same", *k2) < same and self.pick(place, k2, CAT[first]["group"], against, o, True)) or self.pick(place, k2, None, against, o))
            kind, _, look = kind.partition(":")
            if look:                             # one of those named, and not one that stands near already
                l = [int(q) for q in look.split(",")]
                l = [q for q in l if q not in self.seen(kind, o)] or l
                look = l[int(rnd("which", *k2) * len(l))]
            c = CAT[kind]
            w, d = c["max"][0] - c["min"][0], c["max"][2] - c["min"][2]
            at += (gap := w / 2 + .04 + .5 * rnd("gap", *k2) ** 2)
            if at + w / 2 > room / 2:
                if not only:
                    break
                at -= gap                    # something narrower may still have room
                continue
            turn = (rnd("turn", *k2) - .5) * (.12 if c["back"] else .7 if w / max(d, .01) > 1.6 or against else 6.28)
            deep = -c["min"][2] + .015 if against and c["back"] else d / 2 + .06 + .22 * rnd("deep", *k2) if against else (rnd("deep", *k2) - .5) * .35
            p = o + along * at + out * deep
            at += w / 2
            if self.free(p, min(w, d) * .5) and self.put(kind, p, None, np.arctan2(*out) + turn, k2, place, look if look != "" else None):
                self.block(p, max(w, d) * .5)
                stood += 1

    def tables(self, n, key, o, along, out, room):
        """Tables of one kind along a café's front, two chairs of one kind at each."""
        u = rnd("chair", *key)
        chair = "cafe_chair" if u < .75 or "folding_chair" not in CAT else "folding_chair" if u < .9 else "wood_chair"
        lt, lc = rnd("lt", *key), rnd("lc", *key)
        step = 1.95
        n = min(n, int(room / step))
        for i in range(n):
            k = (*key, i)
            p = o + along * ((i - (n - 1) / 2) * step) + out * (.5 + .06 * rnd("t", *k))
            if not self.free(p, .7) or not self.put("cafe_table", p, None, 6.28 * rnd("th", *k), k, "cafe", lt):
                continue
            for q, side in enumerate((-1, 1)):
                kk = (*k, q)
                if rnd("gone", *kk) < .06:
                    continue
                c = p + along * side * (.56 + .16 * rnd("pull", *kk)) + out * (rnd("off", *kk) - .5) * .14
                self.put(chair, c, None, np.arctan2(*(-along * side)) + (rnd("ct", *kk) - .5) * .7, kk, "cafe", lc)
            self.block(p, .85)

    def thin(self):
        """Near the camera a part of 16 m is drawn with the fine models: none may hold more than CELL_TRIS triangles. Plants go first, here and there."""
        gone = 0
        for tile, (kinds, rows) in self.tiles.items():
            cells = {}
            for m, r in enumerate(rows):
                cells.setdefault((int(r[2] // 16), int(r[4] // 16)), []).append(m)
            out = set()
            for cell, l in cells.items():
                n = sum(CAT[kinds[rows[m][0]]]["lods"][0] for m in l)
                if n <= CELL_TRIS:
                    continue
                plants = lambda m: CAT[kinds[rows[m][0]]]["group"] in ("greens", "flowers", "plants", "weeds", "hedge", "shrub", "scrub")  # noqa: E731
                for m in sorted(l, key=lambda m: (not plants(m), rnd("thin", *tile, *rows[m][2:5]))):
                    out.add(m)
                    n -= CAT[kinds[rows[m][0]]]["lods"][0]
                    if n <= CELL_TRIS:
                        break
            if out:
                rows[:] = [r for m, r in enumerate(rows) if m not in out]
                gone += len(out)
        return gone

    def write(self, out=None):
        d = Path(out) if out else OUT / "items"
        d.mkdir(exist_ok=True, parents=True)
        for (i, j), (kinds, rows) in self.tiles.items():      # each beside its place and then over it: the game may be reading
            t = d / f"{i}_{j}.new"
            t.write_text(json.dumps({"kinds": kinds, "rows": rows}, separators=(",", ":"), allow_nan=False))
            t.replace(d / f"{i}_{j}.json")
        items_over.write(self, d)
        for f in d.glob("*_*.json"):
            if tuple(map(int, f.stem.split("_"))) not in self.tiles:
                f.unlink()


# shop kinds (SHOP_ROOMS in src/buildings/layers.ts): 0 goods, 1 clothes, 2 cafe, 3 restaurant, 4 laundromat, 5 barber, 6 gallery, 7 corner store, 8 bar, 9 records and books, 10 empty
OWN = {"clothes_rail": {1}, "book_cart": {9}, "record_bin": {9}, "guitar_case": {9}, "postcard_rack": {0, 6, 9}, "cafe_table": set(), "cafe_chair": set(), "folding_chair": {4, 5}, "produce_crate": {7}, "banana_box": {3, 7},
       "fruit_stand": {7}, "basket_stack": {0, 7}, "melon_bin": {7}, "flower_buckets": {0, 7}, "ice_freezer": {7}, "propane_cage": {0, 7}, "gumball_machine": {0, 4, 7}, "vending_machine": {4, 7}, "rope_stanchion": {3, 8},
       "picture_stack": {0, 6}, "sandwich_board": set(), "food_cart": set(), "patio_umbrella": {2, 3}, "chair_stack": {2, 3, 8}, "shopping_cart": {4, 7}, "candle_shrine": {10}, "patio_heater": {2, 3, 8}, "valet_stand": {3}, "magazine_rack": {7, 9},
       "mop_bucket": {3, 4, 7, 8}, "clothes_heap": {4}, "pallet": {7, 10}, "cinder_block": {10}, "barricade": {10}, "sandbag": {10}, "picnic_table": set(), "roast_window": set(), "tv_wall": set(), "bottle_shelf": set(), "bar_stool": set()}
FIRST = {0: (.4, "sidewalk_shop", "flower_buckets flower_buckets basket_stack postcard_rack broom wood_trough gumball_machine"), 1: (.42, "sidewalk_shop", "clothes_rail clothes_rail clothes_rail rubber_plant"), 2: (.3, "cafe", ""), 3: (.5, "restaurant", ""),
         4: (.3, "sidewalk_shop", "shopping_cart monobloc_chair gumball_machine vending_machine folding_chair"), 5: (.3, "sidewalk_shop", "monobloc_chair snake_plant rubber_plant folding_chair"), 6: (.2, "sidewalk_shop", "picture_stack big_planter olive_pot"),
         7: (.7, "grocery", "produce_crate produce_crate fruit_stand fruit_stand ice_freezer banana_box vending_machine flower_buckets"), 8: (.3, "restaurant", "rope_stanchion half_barrel planter_barrier"),
         9: (.55, "sidewalk_shop", "book_cart book_cart book_cart record_bin postcard_rack"), 10: (.35, "sidewalk_shop", "flyers newspaper trash_bags pallet milk_crate")}
TABLES = {2: .62, 3: .42, 8: .16}
# Shops whose name says nothing: one of these lines each, so that what stands there belongs together.
GOODS = {0: (.45, ("flower_buckets basket_stack wood_trough lucky_bamboo", "basin_stack broom_barrel:0,2,4 basket_stack basin_stack", "postcard_rack toy_tiers:2,3 tote_rack:0 magnet_board", "phone_rack cap_spinner:3 luggage_stack tote_rack:1",
                   "ball_net trinket_bins:0,2 gumball_machine toy_tiers:1", "gumball_machine postcard_rack broom sale_table", "granny_cart:3 basin_stack trinket_bins:4,5 paper_parasols:3")),
         1: (.5, ("clothes_rail clothes_rail tee_wall:3,5 cap_spinner:1", "clothes_rail scarf_ladder:0,1,2 tote_rack:2", "clothes_rail rubber_plant", "shoe_boxes:0,1 clothes_rail cap_spinner:0,3", "tote_rack:2,3,4 scarf_ladder:1,2 clothes_rail"))}
# What a quarter is full of, whatever the shop is called: x0, z0, x1, z1, how likely, one of these lines each.
LOCAL = ((640, 1300, 990, 2180, .9, ("trinket_bins souvenir_tins souvenir_tins paper_parasols:0,1 toy_tiers:4 lucky_bamboo", "tee_wall:0,2,4 souvenir_tins souvenir_tins magnet_board cap_spinner toy_tiers:0,1,2,3", "trinket_bins:1,3,4 souvenir_tins souvenir_tins scarf_ladder:1,2 postcard_rack", "basin_stack:0,1,3 shoe_boxes:2 trinket_bins broom_barrel:3",
                                      "luggage_stack tote_rack:1,2 tee_wall:0,2 cap_spinner:0,3,4", "granny_cart:3 basin_stack trinket_bins:4,5 paper_parasols:3")),
         (480, 640, 1010, 1270, .5, ("tee_wall:0,2,4 magnet_board cap_spinner toy_tiers:0,1,2,3", "luggage_stack tote_rack:1,2 cap_spinner:3", "postcard_rack tee_wall:0,2,5 cap_spinner:0,1", "scarf_ladder:0,1 tote_rack:2 cap_spinner:1,2", "phone_rack cap_spinner:3 luggage_stack")),
         (-2560, -1006, -1850, -500, .75, ("tee_wall:1,3 cap_spinner:1,3 scarf_ladder:2,3", "scarf_ladder:1,3 tote_rack:3,4 clothes_rail trinket_bins:1", "clothes_rail tee_wall:1,5 shoe_boxes:1 sale_table", "tee_wall:1,3 postcard_rack magnet_board:1,3")),
         (-420, -2300, 60, -1250, .6, ("shoe_boxes tote_rack:1 cap_spinner:0", "basin_stack trinket_bins:0,2,5 broom_barrel granny_cart:3", "phone_rack cap_spinner:3 tote_rack:1 luggage_stack", "ball_net toy_tiers:2 trinket_bins:0", "clothes_rail clothes_rail tee_wall:3,5 shoe_boxes:1", "scarf_ladder:3,4 basin_stack tote_rack:3")),
         (100, 2200, 700, 2560, .5, ("tee_wall:0,2 magnet_board postcard_rack", "tote_rack:0,3 postcard_rack toy_tiers:2,3", "clothes_rail scarf_ladder:0,1 cap_spinner:2")))
VAGUE = {-1, 5, 6, 9, 10, 16, 17, 20}      # names that fit any of it
# What a shop puts out if its name says what it sells (the number of the name as in SHOWS of items_windows.py): how likely, and nothing but these kinds.
OUTSIDE = {0: (.85, "broom_barrel:0,1,2 broom_barrel:0,1 step_ladder broom bucket terracotta_stack wheelbarrow garden_hose hand_truck bucket"), 1: (.6, "herb_crate herb_crate lavender_pot rosemary_pot basket_stack"), 2: (.2, "sale_table"), 3: (.5, "paint_tins step_ladder bucket"),
           4: (0, ""), 5: (.6, "basin_stack:0,1,3 basin_stack:0,1,3 sale_table basket_stack broom_barrel:0,2"), 6: (.65, "postcard_rack magazine_rack trinket_bins:2 broom_barrel:3 paper_parasols:0,1"), 7: (.75, "kids_bike kids_scooter ball_net ball_net toy_tiers:0,3 trinket_bins:0 paper_parasols:2 sale_table"), 8: (0, ""), 9: (.6, "basin_stack:0,2,4 basin_stack:0,2,4 broom_barrel:0,2,4 trinket_bins:5 granny_cart:3"), 10: (.35, "tote_rack:0,3 scarf_ladder:0,3 basket_stack"), 11: (.3, "umbrella_stand gumball_machine cap_spinner:3 paper_parasols:3"),
           12: (.85, "bicycle bicycle kids_bike bicycle bike_stand"), 13: (0, ""), 14: (.5, "dog_bowl pet_carrier"), 15: (.25, "bookshelf wood_chair"), 16: (.4, "clothes_rail tote_rack:2 scarf_ladder:1,2"), 17: (.3, "scarf_ladder:0,2 tote_rack:4"), 18: (.65, "shoe_boxes shoe_boxes shoe_rack sale_table"), 19: (.55, "cap_spinner:0,1,2 cap_spinner:0,1,2 hat_stand"), 20: (.35, "sale_table shoe_boxes:2 cap_spinner:1"), 21: (.15, "olive_pot"),
           22: (.75, "clothes_rail tote_rack:2,4 shoe_boxes:1 nightstand wood_chair bookshelf floor_lamp picture_stack sale_table shoe_rack"), 23: (.65, "clothes_rail clothes_rail tee_wall:5 tote_rack:2 shoe_boxes:1 shoe_rack sale_table luggage_stack"), 24: (0, ""), 25: (0, ""),
           71: (.95, "flower_buckets flower_buckets flower_buckets hydrangea_pot lavender_pot wood_trough citrus_pot"), 72: (.15, "olive_pot big_planter"), 73: (.5, "picture_stack wall_mirror"), 74: (.4, "terracotta_stack sale_table"), 75: (.1, "rubber_plant"),
           77: (.95, "lucky_bamboo olive_pot rubber_plant cactus_pot fern_pot succulent_bowl plant_stand terracotta_stack agave_pot jade_pot citrus_pot"), 78: (0, ""), 79: (.5, "ice_freezer milk_crate vending_machine"), 82: (.5, "ice_freezer vending_machine milk_crate banana_box"),
           86: (.65, "cap_spinner:3,4 phone_rack:1 news_box magazine_rack gumball_machine postcard_rack vending_machine")}


def fitting(kind, shop, key):
    """A look of this kind that says something true about the shop, as `look` for put(); None if there is none."""
    c = CAT.get(kind)
    ok = [i for i in range(c["looks"]) if not (f := (c.get("fits") or {}).get(str(i))) or shop in f["for"]] if c else []
    return (ok[int(rnd("fit", *key) * len(ok))] + .5) / c["looks"] if ok else None


def shop_front(P, r, n, d):
    """What a shop puts out before its window (WORK/shops.json)."""
    kind, key, m, L = r["kind"], ("sf", *r["key"]), r["m"], r["L"]
    u = np.array([n[1], -n[0]])
    if P.on("grass", m + n * .8):
        return
    if r["door"] is not None:
        for t in (.1, .8, 1.5):
            q = r["door"] + n * t
            P.door.setdefault((int(q[0] // 4), int(q[1] // 4)), []).append((q[0], q[1], .72))
    P.deny = {k for k, v in OWN.items() if kind not in v}
    if items_stalls.front(P, r, m, u, n, L, d, key):
        P.deny = ()
        return
    tables = d > 2.8 and rnd("t", *key) < TABLES.get(kind, 0)
    if tables:
        num = 2 + int(rnd("nc", *key) * 4)
        P.tables(num, (*key, "c"), m + n * .1, u, n, L * .95)
        if d > 3.4 and rnd("heat", *key) < .4:
            for t in (-1, 1):
                q = m + u * t * (min(num, int(L * .95 / 1.95)) * 1.95 / 2 + .55) + n * .75
                if P.free(q, .4) and P.put("patio_heater", q, None, 0, (*key, "heat", t), "restaurant", rnd("hl", *key)):
                    P.block(q, .45)
    p, place, first = FIRST[kind]
    p, only = OUTSIDE.get(r["name"], (p, ""))
    p = items_stalls.often(p, m)
    if kind in (0, 1) and (r["name"] in VAGUE or r["name"] not in OUTSIDE):
        here = next((q for q in LOCAL if q[0] < m[0] < q[2] and q[1] < m[1] < q[3]), None) if d > 2.3 else None
        p, lines = here[4:] if here else GOODS[kind] if not only else (p, (only,))
        only = lines[int(rnd("line", *key) * len(lines))]
    if only := [k for k in only.split() if k.partition(":")[0] in CAT]:
        if rnd("what", *key) < p:
            deny, P.deny = P.deny, ()
            for i, (c, G) in enumerate(sorted(items_stalls.gaps(P, m, u, n, L), key=lambda q: -q[1])[:2 if p > .7 else 1]):          # not in the door: in the stretches beside it
                P.group(place, 2 + int(rnd("ng", *key, i) * (5 if p > .7 else 3)), (*key, "g", i), m + u * c + n * .04, u, n, G, True, only=only)
            P.deny = deny
    elif not tables and rnd("what", *key) < p:
        names = [k for k in first.split() if k in CAT]
        many = 3 + int(rnd("ng", *key) * 6) if kind == 7 else 1 + int(rnd("ng", *key) * 3)
        c, G = max(items_stalls.gaps(P, m, u, n, L) or [(0, 0)], key=lambda q: q[1])
        P.group(place, many, (*key, "g"), m + u * c + n * .04, u, n, min(G, L * (.95 if kind == 7 else .7)), True, names[int(rnd("fi", *key) * len(names))] if names else None, .85)
    if r["door"] is not None and rnd("pots", *key) < (.5 if kind == 6 else .2):          # a pot on each side of the door
        k = P.pick("sidewalk_shop", (*key, "f"), "plants", True, m)
        for t in (-1, 1):
            q = r["door"] + u * t * 1.02 + n * .36
            if k and P.free(q, .22) and P.put(k, q, None, 6.28 * rnd("ph", *key, t), (*key, t), "sidewalk_shop", rnd("pl", *key)):
                P.block(q, .3)
    if d > 3.2 and rnd("board", *key) < (.55 if kind in (2, 3, 8) else .35):
        look, q = fitting("sandwich_board", kind, key), m + u * (rnd("kp", *key) - .5) * L * .7 + n * (d - .75)
        if look is not None and P.free(q, .4) and P.passage(q, u, -n, .35, .35, keep=False) and P.put("sandwich_board", q, None, np.arctan2(*u) + (0 if rnd("bt", *key) < .7 else np.pi / 2) + (rnd("ba", *key) - .5) * .3, (*key, "board"), "sidewalk_shop", look):
            P.block(q, .5), P.passage(q, u, -n, .35, .35)
    if d > 3.0 and rnd("kerb", *key) < .12:                                                # locked to something at the kerb
        q = m + u * (rnd("kq", *key) - .5) * L * .8 + n * (d - .8)
        k = "bicycle bicycle news_box rental_scooter moped news_box bike_stand".split()[int(rnd("kk", *key) * 7)]
        if k in CAT and P.free(q, .6) and P.put(k, q, None, np.arctan2(*(n if k in ("news_box", "bike_stand") else u)) + (rnd("ka", *key) - .5) * .3, (*key, "kerb"), "sidewalk_shop"):
            P.block(q, .7)
    if kind == 3 and d > 3.8 and rnd("valet", *key) < .03:
        q = m + u * L * .3 + n * (d - .95)
        if P.free(q, .9) and P.put("valet_stand", q, None, np.arctan2(*n), (*key, "valet"), "restaurant"):
            P.block(q, .9)
    P.deny = ()


def covered(bare, r, o):
    """Something on a wall where a marquee or a canopy is now (items_poi.py): (middle, along, outwards, half its length, from, to)."""
    p = np.array([r[2], r[4]]) + o
    return any(y0 < r[3] < y1 and abs((p - m) @ u) < half and -.6 < (p - m) @ out < 2.6 for m, u, out, half, y0, y1 in bare)


def rears(b, o):
    """Rear walls of a building: (key, middle, along, outward normal, length, somebody lives there)."""
    out = []
    for m, p in enumerate(b["parts"]):
        r = np.array(p["ring"]).reshape(-1, 2) + o
        area = np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])
        for k, e in enumerate(p["edges"]):
            a, c = r[k], r[(k + 1) % len(r)]
            L = np.hypot(*(c - a))
            if e["k"] == "rear" and L > 2.4 and not b.get("landmark"):
                n = np.array([c[1] - a[1], a[0] - c[0]]) / L * (1 if area > 0 else -1)
                out.append(((b["id"], m, k), (a + c) / 2, np.array([n[1], -n[0]]), n, L, b["use"] in HOMES or b["use"] == "mixed"))
    return out


def fronts(b, o):
    """Street fronts of a building: (a, b, outward normal, walk heights, distance to the kerb)."""
    for p in b["parts"]:
        r = np.array(p["ring"]).reshape(-1, 2) + o
        area = np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])
        for k, e in enumerate(p["edges"]):
            if e["k"] != "street" or "wa" not in e or "d" not in e:
                continue
            a, c = r[k], r[(k + 1) % len(r)]
            L = np.hypot(*(c - a))
            if L < 2.2:
                continue
            u = (c - a) / L
            n = np.array([u[1], -u[0]]) * (1 if area > 0 else -1)
            yield a, c, u, n, L, e["wa"], e["wb"], e["d"]


# what stands in rows and heaps in reality, too
OFTEN = {"trash_bags", "bin_black", "bin_blue", "bin_green", "leaf_litter", "gutter_leaves", "cigarette_ends", "traffic_cone", "traffic_drum", "moving_box", "produce_crate", "milk_crate", "pallet", "soda_cans", "pigeons",
         "gulls", "coffee_cup", "manhole_lid", "water_box", "pull_box", "cleanout", "dock_weeds", "sourgrass", "dandelions", "bottles"}
# what a name says twice is twice as frequent
LOW = "ground_cover ground_cover gazania_patch periwinkle_patch succulent_bed succulent_bed nasturtium ice_plant blue_fescue aeonium aeonium poppies cranesbill cranesbill sea_thrift ground_mat ground_mat lantana"
MID = "lavender_bush lavender_bush grass_clump fern_clump flower_spikes agapanthus agapanthus calla_lily rose_bush rose_bush agave calathea_clump echium mexican_sage euphorbia protea dahlias artichoke yucca horsetail " \
    "monkeyflower douglas_iris douglas_iris kangaroo_paw kangaroo_paw lomandra lomandra hot_poker foxglove cosmos cosmos breath_of_heaven rockrose nandina nandina naked_ladies"
TALL = "hydrangea hydrangea shrub_round shrub_round flax flax cordyline canna elephant_ear fuchsia camellia camellia rhododendron ceanothus princess_flower angel_trumpet strelitzia strelitzia tree_fern lemon_tree " \
    "japanese_maple bamboo_clump banana_plant spreading_juniper column_cactus prickly_pear pompon_tree sunflowers pampas_grass hollyhock matilija_poppy grevillea grevillea variegated_shrub variegated_shrub rockrose"
WEEDS = "dandelions dock_weeds sourgrass"


def yards(P, near=None):
    """Plants in the soil of the front yards (ground_yards.py): a few kinds per yard in clumps, low ones towards the sidewalk, tall ones at the
    house, now and then a hedge along the front, and yards nobody looks after."""
    f = WORK / "ground_yards.pkl"
    if not f.exists() or "shrub_round" not in CAT:
        return
    Y = pickle.loads(f.read_bytes())
    beds = {}
    for q in Y["faces"]:
        if q["name"] == "lot" and q["kind"] in ("bed", "flush"):
            beds.setdefault(q["yard"], []).append(q)
    some = lambda names, *key: [k for k in names.split() if k in CAT][int(rnd("yk", *key) * len([k for k in names.split() if k in CAT]))]  # noqa: E731
    for i, faces in beds.items():
        y = Y["yards"][i]
        o, t, n, D, L = y["o"], y["t"], y["n"], float(y["D"]), float(y["len"])
        if near and np.hypot(*(o - near[:2])) > near[2]:
            continue
        s = y["seed"]
        kind = rnd("yard", s)
        if kind > .93:                                                                # only grass or bare soil
            continue
        wild = kind < .1
        low, mid, tall = [some(LOW, s, 0), some(LOW, s, 1)], [some(MID, s, a) for a in range(3)], [some(TALL, s, a) for a in range(2)]
        looks = {k: rnd("yl", s, k) for k in {*low, *mid, *tall}}
        hedge = None if wild or kind > .3 or D < 1.6 or L < 4 else "hedge_low" if rnd("hk", s) < .55 else "hedge_mid" if rnd("hk", s) < .85 else "hedge_tall"
        fence = "picket_fence" if not wild and not hedge and .3 < kind < .44 and D > 1.1 and L > 4.5 else None
        extra = [k for k in ("birdbath stone_lantern garden_fountain flamingo bird_feeder stepping_stones garden_gnome solar_light lawn_sign pinwheel yard_art odd_planter yard_art".split()) if k in CAT]
        extra = extra[int(rnd("ex", s) * len(extra))] if rnd("exc", s) < .24 and D > 1.3 and not wild else None
        full = .8 + .5 * rnd("yf", s)                                                 # how close together
        true = lambda p, y: abs(float(on_ground([p])[0]) - y) < .09 and items_ground.name(p) in items_ground.SOFT  # noqa: E731     the yard is there as it was planned
        for a, q in enumerate(faces):
            room = q["poly"].buffer(-.16)
            if room.is_empty:
                continue
            c = q["coef"]
            up = lambda u, d, c=c: float(c[0] + c[1] * u + c[2] * d + c[3] * u * d)  # noqa: E731
            slope = lambda u, d, c=c: t * (c[1] + c[3] * d) + n * (c[2] + c[3] * u)  # noqa: E731
            shapely.prepare(room)
            if hedge and q["k"] == 0:
                # one sort along a yard, but no two metres of it in a row alike: further looks are the same plant grown another way
                every, base = CAT[hedge]["looks"], CAT[hedge].get("base", CAT[hedge]["looks"])
                sort, turn = int(rnd("hl", s) * base), int(rnd("hn", s) * 97)
                for m in range(int(L)):
                    p = o + t * (m + .5 + (L - int(L)) / 2) + n * .42
                    if room.buffer(.1).contains(shapely.Point(p)) and P.free(p, .2) and true(p, up(m + .5 + (L - int(L)) / 2, .42)):
                        P.put(hedge, p, up(m + .5 + (L - int(L)) / 2, .42) - .02, np.arctan2(*-n) + (rnd("ht", s, m) - .5) * .08, (s, "h", m), "yard_edge", (sort + base * ((m + turn) % (every // base)) + .5) / every, slope=slope(m + .5, .42))
                        P.block(p, .42)
            if fence and q["k"] == 0:
                hold = q["poly"].buffer(.12)
                for m in range(int(L / 2)):
                    u = (m + .5) * 2 + (L - int(L / 2) * 2) / 2
                    p = o + t * u + n * .2
                    if all(hold.contains(shapely.Point(p + t * e)) for e in (-.95, .95)) and P.free(p, .1) and true(p, up(u, .2)):
                        P.put(fence, p, up(u, .2) - .01, np.arctan2(*-n), (s, "f", m), "yard_edge", looks.get(fence, rnd("fl", s)), slope=slope(u, .2))
                        P.block(p, .3), P.block(p + t * .7, .3), P.block(p - t * .7, .3)
            if extra and a == len(faces) - 1:
                for m in range(3 if extra in ("flamingo", "solar_light", "pinwheel") else 1):
                    for e in range(9):
                        p = np.array([(v0 := room.bounds)[0] + (v0[2] - v0[0]) * rnd("ox", s, m, e), v0[1] + (v0[3] - v0[1]) * rnd("oz", s, m, e)])
                        c_ = CAT[extra]["size"]
                        if room.buffer(-.1).contains(shapely.Point(p)) and P.free(p, .25) and room.buffer(.1).contains(shapely.Point(p).buffer(min(c_[0], c_[2]) * .4)) and true(p, up(float((p - o) @ t), float((p - o) @ n))) \
                                and P.put(extra, p, None, np.arctan2(*-n) + (rnd("oh", s, m) - .5) * .8, (s, "o", m), "front_yard"):
                            P.block(p, max(.25, min(c_[0], c_[2]) * .5))
                            break
            # places on a loose grid, the big plants first
            step = 1.15 if wild else .62 / full
            x0, z0, x1, z1 = room.bounds
            spots = []
            for ix in range(int((x1 - x0) / step) + 1):
                for iz in range(int((z1 - z0) / step) + 1):
                    k = (s, a, ix, iz)
                    p = np.array([x0 + (ix + rnd("yx", *k)) * step, z0 + (iz + rnd("yz", *k)) * step])
                    if shapely.contains_xy(room, *p):
                        spots.append((p, k))
            d_ = lambda p: float((p - o) @ n) / max(D, .5)  # noqa: E731
            if spots:
                y_ = on_ground([p for p, _ in spots])
                soil = items_ground.code([p for p, _ in spots])                       # some of it is paved by now: before shops, at the walls
                spots = [(p, k) for (p, k), g, c_ in zip(spots, y_, soil) if items_ground.NAMES[c_] in items_ground.SOFT and abs(g - up(float((p - o) @ t), float((p - o) @ n))) < .09]
            for p, k in sorted(spots, key=lambda e: -d_(e[0])):
                d, u, v = d_(p), float((p - o) @ t), rnd("yv", *k)
                clump = int(4 * rnd("yc", s, int(u // 1.7), int(d * 3)))              # the same kind stands together
                if wild:
                    if v > .75:
                        continue
                    who, r, look = some(WEEDS, *k), .16, rnd("yw", *k)
                else:
                    if d > .62 and v < .55 and D > 1.2:
                        who = tall[clump % 2]
                    elif d > .3 or D < 1.2:
                        who = mid[clump % 3] if v < .8 else low[clump % 2]
                    else:
                        who = low[clump % 2] if v < .72 else mid[clump % 3]
                    r = .5 * np.sqrt(CAT[who]["size"][0] * CAT[who]["size"][2]) * (.62 if who in low else .72)
                    side = q["poly"].exterior.distance(shapely.Point(p))              # it may hang over the edge a little, not stand on it
                    half = lambda w: .36 * min(CAT[w]["size"][0], CAT[w]["size"][2])  # noqa: E731
                    if half(who) > side:                                              # horsetail is so narrow that it would fit everywhere: only now and then
                        who = next((w for w in (*mid, *low) if half(w) <= side and (w != "horsetail" or rnd("ye", s, int(u // 1.7)) < .2)), None)
                        if not who:
                            continue
                        r = half(who)
                    look = (looks[who] + .25 * rnd("yq", *k)) % 1
                if P.free(p, r):
                    P.put(who, p, up(u, float((p - o) @ n)) - .015, 6.28 * rnd("yh", *k), k, "front_yard", look, slope=slope(u, float((p - o) @ n)) if CAT[who]["size"][1] < .7 else None)
                    P.block(p, r)


def forecourts(P, near=None):
    """The strips that are paved and level with the sidewalk before shops and offices (ground_yards_paved.pkl): a row of the same pots, a bench between two of them, a stand for bicycles, tables where it is deep."""
    f, g = WORK / "ground_yards.pkl", WORK / "ground_yards_paved.pkl"
    if not f.exists() or not g.exists():
        return 0
    Y, bare, n0 = pickle.loads(f.read_bytes()), pickle.loads(g.read_bytes()), P.n.get("forecourt", 0)
    has = lambda names: [k for k in names.split() if k in CAT]  # noqa: E731
    pots, benches = has("olive_pot cypress_pot bamboo_planter grass_pot topiary big_planter big_planter citrus_pot wood_trough"), has("stoop_bench garden_bench")
    for q in Y["faces"]:
        if q["yard"] not in bare or q["name"] != "lot" or q["kind"] != "flush":
            continue
        y = Y["yards"][q["yard"]]
        o, t, n, D, L, s = y["o"], y["t"], y["n"], float(y["D"]), float(y["len"]), y["seed"]
        if D < 1.1 or L < 3.5 or near and np.hypot(*(o - near[:2])) > near[2]:
            continue
        room, what = q["poly"].buffer(-.08), rnd("court", s)

        def put(kind, u, d, h, *key, look=None):
            p, r = o + t * u + n * d, .5 * max(CAT[kind]["size"][0], CAT[kind]["size"][2])
            ok = shapely.contains_xy(room, *p) and all(shapely.contains_xy(room, *(p + t * e)) for e in (-.8 * r, .8 * r)) and items_ground.name(p) == "paved" and P.free(p, .8 * r) and P.put(kind, p, None, float(np.arctan2(*-n)) + h, (s, "court", *key), "forecourt", look)
            if ok:
                P.block(p, .8 * r)
            return ok
        pot = pots[int(len(pots) * rnd("cp", s))]
        half, look = .5 * CAT[pot]["size"][2] + .12, rnd("cl", s)
        if what < .40:                                                                # along the sidewalk
            step = max(2.4, CAT[pot]["size"][0] + 1.2) * (1 + .4 * rnd("cs", s))
            m = int((L - .8) / step) + 1
            for i in range(m):
                put(pot, L / 2 + (i - (m - 1) / 2) * step, half, 0, i, look=look)
        elif what < .62 and D > 1.5:                                                  # people wait here
            u, b = L * (.25 + .5 * rnd("cu", s)), benches[int(len(benches) * rnd("cb", s))]
            if put(b, u, D - .5 * CAT[b]["size"][2] - .1, 0, "b"):
                for e in (-1, 1):
                    put(pot, u + e * (.5 * (CAT[b]["size"][0] + CAT[pot]["size"][0]) + .25), D - half, 0, "p", e, look=look)
        elif what < .72 and D > 1.3:
            put("bike_stand", L * (.2 + .6 * rnd("cu", s)), .6, 0, "s")
        elif D > 3.4:
            for i in range(int(L / 3.2)):
                if rnd("ct", s, i) < .55:
                    put("picnic_table" if rnd("ck", s) < .5 else "cafe_table", 1.6 + 3.2 * i, D * .5 + .5 * (rnd("cd", s, i) - .5), .3 * (rnd("ch", s, i) - .5), "t", i, look=look)
    return P.n.get("forecourt", 0) - n0


def gutter(P, p, n, u, key, tone, what="gutter_leaves"):
    """Leaves (tone: 0 to 7) or something else (tone: 0..1, which look) along the foot of the kerb. p: about where the kerb is, n: out into the road. Nothing where the kerb is lowered for a driveway."""
    t = np.arange(-.36, .60, .04)
    h = on_ground([p + n * e for e in t])
    k = int(np.argmin(np.diff(h)))
    if h[k] - h[k + 1] < .05 or h[k] - h[min(k + 3, len(h) - 1)] < .07:
        return
    q = p + n * (t[k + 1] + {"lamp_shards": .55, "tyre_shred": .4}.get(what, .17))        # the kerb is at +0.13 m in the model
    f = on_ground([q + u * .8, q - u * .8, q])
    if abs(f[0] + f[1] - 2 * f[2]) > .05 or f[2] - h[k + 1] > .06:
        return
    if what in CAT:
        c = CAT[what]["looks"]
        P.put(what, q, None, np.arctan2(*n), key, "litter", (tone + 8 * int(rnd("gl", *key) * (c // 8)) + .5) / c if what == "gutter_leaves" else tone, .002)


def hedges(P):
    """HEDGES: a metre each, all of one plant, turned about so that no two neighbours are alike; set before all else, for the rest keeps away from them"""
    n = 0
    for line, floor in HEDGES:
        Q = np.array(line, float)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        m = max(1, int(round(d[-1])))
        for i in range(m):                                                             # a metre each along the whole line, round its bends
            t = (i + .5) * d[-1] / m
            j = min(int(np.searchsorted(d, t, side="right")) - 1, len(Q) - 2)
            u = (Q[j + 1] - Q[j]) / (d[j + 1] - d[j])
            p = Q[j] + u * (t - d[j])
            how = np.arctan2(-u[1], u[0]) + np.pi * (rnd("ht", *Q[0], i) < .5), ("row", *Q[0], i), "hedge", 2.5 / CAT["hedge_low"]["looks"]
            if floor is not None:
                ok = P.put("hedge_low", p, max(float(ground_y(*p)), floor), *how, size=1.06)
            else:
                ok = items_ground.name(p) in items_ground.SOFT and (P.put("hedge_low", p, None, *how, size=1.06) or P.put("hedge_low", p, float(on_ground([p - u * .45, p, p + u * .45]).min()), *how, size=1.06))    # or over a step in the soil
            if ok:
                P.block(p, .5)
                n += 1
    return n


def run(near=None, to=None):
    P = Place()
    tiles = [(i, j) for i in range(int(CORE[0] // 256), int(CORE[2] // 256)) for j in range(int(CORE[1] // 256), int(CORE[3] // 256))]
    if near:
        tiles = [(i, j) for i, j in tiles if np.hypot((i + .5) * 256 - near[0], (j + .5) * 256 - near[1]) < near[2] + 190]
    trees, lamps, crowns, posts = [], [], {}, []
    for i, j in tiles:
        f = OUT / f"props/{i}_{j}.json"
        for k, rows in (json.loads(f.read_text()) if f.exists() else {}).items():
            for r in rows:
                p = np.array([r[0] + i * 256, r[2] + j * 256])
                tree = k.startswith(("tree", "palm"))
                if k == "parked_car":
                    f = np.array([np.sin(r[3]), np.cos(r[3])])
                    for t in (-1.6, 0, 1.6):
                        P.block(p + f * t, 1.0)
                else:
                    P.block(p, .32 if tree else 2.0 if k == "stadium_mast" else .4)
                    if tree and len(r) > 9:                                            # people walk over it, but nothing stands on it
                        P.beds.setdefault((int(p[0] // 4), int(p[1] // 4)), []).append((p[0], p[1], .62))
                    if k in ("bench", "bus_shelter", "bike_rack"):                    # longer than wide
                        for t in (-1, 1):
                            P.block(p + np.array([np.cos(r[3]), -np.sin(r[3])]) * t * (1.3 if k == "bus_shelter" else .6), .5)
                if tree:
                    trees.append((p, r[1], k))
                    P.trunks.setdefault((int(p[0] // 8), int(p[1] // 8)), []).append(p)
                    crowns.setdefault((int(p[0] // 8), int(p[1] // 8)), []).append((p, k))
                elif k in ("sign_post", "meter"):
                    posts.append((p, r[1], r[3], k))
                elif k.startswith("lamp") and "pole_banner" in CAT:
                    lamps.append((p, r[1], r[3]))
    garage = {}
    f = WORK / "doors.json"                                                           # nothing stands in a door, on its steps or in front of a garage
    for r in json.loads(f.read_text()) if f.exists() else ():
        p, n, w = np.array(r[2:4]), np.array(r[4:6]), r[6]
        if r[1] == "garage":
            garage.setdefault(r[0], []).append((p, n, w))
            if rnd("drain", *r[2:4]) < .07:
                P.put("trench_drain", p + n * .35, None, np.arctan2(*n), ("drain", *r[2:4]), "driveway", .5 * rnd("dl", *r[2:4]), .001)
        end = 4.4 if r[1] == "garage" else max(0, r[8] or 0) + .75
        for t in np.arange(min(w / 2 - .1, end - .1), end, .7):                       # a wide door without steps counts, too
            q = p + n * t
            P.door.setdefault((int(q[0] // 4), int(q[1] // 4)), []).append((q[0], q[1], w / 2))
    shops, front, polys, boxes, back, rooms, gone, rest, own = {}, [], [], [], [], {}, [], [], []
    f = Path(os.environ.get("SHOPS") or WORK / "shops.json")
    for l in json.loads(f.read_text()).values() if f.exists() else ():
        for r in l:
            a, b = np.array(r[2:4]), np.array(r[4:6])
            m, L = (a + b) / 2, float(np.hypot(*(b - a)))
            rooms.setdefault((int(m[0] // 24), int(m[1] // 24)), []).append(dict(kind=r[1], m=m, L=L, door=a + (b - a) / L * r[11] if r[11] >= 0 and L > .1 else None, sign=r[12], name=r[15] if len(r) > 15 else -1, key=(r[0], round(m[0], 1), round(m[1], 1))))
    for i, j in tiles:
        f = OUT / f"buildings/{i}_{j}.json"
        for b in items_lots.mark(json.loads(f.read_text())["buildings"]) if f.exists() else []:
            o = np.array([i * 256., j * 256.])
            if b.get("landmark"):
                own.append((b, o, list(fronts(b, o))))
            for q, (a, c, u, n, L, ya, yb, d) in enumerate(fronts(b, o)):
                front.append((b, (b["id"], q), a, u, n, L, ya, yb, d, any(m @ n > .9 and abs((p - (a + c) / 2) @ u) < L / 2 + 1 for p, m, _ in garage.get(b["id"], ()))))
            had = len(polys)
            boxes += [(q, p.get("y0", -99), b["use"]) for p in b["parts"] for q in shapely.get_parts(shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + o).buffer(0)) if q.geom_type == "Polygon" and not q.is_empty]
            polys += [q for p in b["parts"] for q in shapely.get_parts(shapely.Polygon(np.array(p["ring"]).reshape(-1, 2) + o).buffer(0)) if q.geom_type == "Polygon" and not q.is_empty]
            (gone if b.get("landmark") else rest).extend(polys[had:])
            back += rears(b, o)
    P.walls(boxes)
    P.modelled(gone, rest)
    P.lots = items_lots.Lots(own) if own else None
    log("hedges", hedges(P))
    log("around the houses", items_sites.run(P, near, front, polys, back, rooms, [t[:2] for t in trees]))
    items_banks.tubs(P, CAT, near)
    items_stories.run(P, near, front, trees, [q for q in posts if q[3] == "sign_post"], HOMES, items_sites.Scene, log)
    for b, key, a, u, n, L, ya, yb, d, drive in front:
        if d > 9 or d < 2.2:
            continue
        home, shop = b["use"] in HOMES, b["use"] in SHOPS
        if shop:
            shops[(int(a[0] // 48), int(a[1] // 48))] = 1
        s = lambda t, a=a, u=u, L=L: a + u * (L * t)  # noqa: E731
        beside = .2 if rnd("side", *key) < .5 else .8
        if not P.free(s(beside) + n * .45, .4) and P.free(s(1 - beside) + n * .45, .4):      # the door is there
            beside = 1 - beside
        if home:                                                              # who lives here shows beside the door
            who = rnd("who", b["id"])
            if who < .26:                                                     # likes plants
                P.group("stoop", 2 + int(rnd("ns", *key) * 5), (*key, "s"), s(beside) + n * .02, u, n, min(3.6, L * .5), True, P.pick("stoop", (*key, "f"), "plants"), .93)
            elif who < .36:                                                   # children
                P.group("stoop", 2 + int(rnd("ns", *key) * 3), (*key, "s"), s(beside) + n * .02, u, n, min(3.2, L * .5), True, "kids_bike" if rnd("kb", *key) < .5 else "rain_boots", .3)
            elif who < .70:
                P.group("stoop", 1 + int(rnd("ns", *key) * 3.2), (*key, "s"), s(beside) + n * .02, u, n, min(2.4, L * .4), True)
        if home and rnd("walk", *key) < .17:
            P.group("sidewalk_home", 1 + int(rnd("nw", *key) * 2.5), (*key, "w"), s(1 - beside) + n * .02, u, n, min(3, L * .5), True)
        if (home or shop) and rnd("bulk", *key) < .03:                        # moving day, or left for whoever wants it
            P.group("kerb_bulk", 3 + int(rnd("nb", *key) * 6), (*key, "b"), s(.5) + n * (d - .75), u, -n, min(4.5, L * .8), False)
        elif home and rnd("bags", *key) < .05:                                # rubbish out for the truck
            P.group("kerb_bulk", 1 + int(rnd("nb", *key) * 3), (*key, "b"), s(.3) + n * (d - .6), u, -n, min(2.5, L * .8), False, "trash_bags", .9)
        if shop:
            here = [r for i in (-1, 0, 1) for j in (-1, 0, 1) for r in rooms.get((int((a + u * L / 2)[0] // 24) + i, int((a + u * L / 2)[1] // 24) + j), ())
                    if abs((r["m"] - a) @ n) < 1.8 and 0 < (r["m"] - a) @ u < L]
            for r in here:
                shop_front(P, r, n, d)
            if not here and rnd("shop", *key) < .3:
                P.group("sidewalk_shop", 1 + int(rnd("np", *key) * 3), (*key, "p"), s(.25 + .5 * rnd("pp", *key)) + n * .05, u, n, min(3.2, L * .5), True)
        # lids and boxes of the utilities, square to the kerb
        for m in range(int(L // 4.5)):
            if d > 1.8 and rnd("lid", *key, m) < .34:
                k = P.pick("sidewalk_flat", (*key, "lid", m))
                if k in (None, "tree_grate", "trench_drain") or (k in ("cellar_door", "vault_lights") and not shop):
                    continue
                free = d - 1.3 if k == "cellar_door" else .45 + (d - 1.0) * rnd("ld", *key, m) ** .5
                p = s((m + .2 + .6 * rnd("lw", *key, m)) * 4.5 / L) + n * free
                turn = 0 if k != "spray_marks" else 6.28 * rnd("lt", *key, m)
                if P.free(p, .35, True) and P.put(k, p, None, np.arctan2(*n) + turn, (*key, "lid", m), "sidewalk_flat", None, .001):
                    P.block(p, .3)
        for m in range(int(L // 5)):                                          # what the wind and people leave: at the kerb or against the wall
            if rnd("lit", *key, m) < (.34 if shop else .2):
                out = d - .12 - .4 * rnd("ly", *key, m) ** 2 if rnd("lz", *key, m) < .6 else .12 + .3 * rnd("ly", *key, m)
                p = s((m + rnd("lx", *key, m)) * 5 / L) + n * out
                k = P.pick("sidewalk_shop" if shop else "sidewalk_home", (*key, "l", m), "litter", at=p)
                if k and P.free(p, .1, True):
                    P.put(k, p, None, 6.28 * rnd("lh", *key, m), (*key, "l", m), "litter")
            if "crack_weeds" in CAT and rnd("crack", *key, m) < .11:                            # green in the joint at the foot of the wall, or behind the kerb
                foot = rnd("ck", *key, m) < .7
                p = s((m + .1 + .8 * rnd("cx", *key, m)) * 5 / L) + n * (.04 if foot else d - .17)
                if P.free(p + n * .1, .28) and items_ground.name(p + n * .1) not in items_ground.SOFT and P.put("crack_weeds", p, None, np.arctan2(*n), (*key, "crack", m), "litter"):
                    P.block(p + n * .05, .2)
            if rnd("glass", *key, m) < .012 and "car_glass" in CAT:                    # a car stood here with a bag on its seat
                p = s((m + rnd("gx", *key, m)) * 5 / L) + n * (d + (-.22 if rnd("gs", *key, m) < .6 else .30))
                P.put("car_glass", p, None, np.arctan2(*n), (*key, "glass", m), "litter")
            if rnd("bump", *key, m) < .007:                                                  # and here one touched another
                i = rnd("bk", *key, m)
                gutter(P, s((m + rnd("bx", *key, m)) * 5 / L) + n * d, n, u, (*key, "bump", m), rnd("bl", *key, m), "lamp_shards" if i < .45 else "hubcap" if i < .82 else "tyre_shred")
            if "gutter_leaves" in CAT:                                                        # the gutter: leaves and grit, most of it under trees
                p = s((m + .5 + .5 * (rnd("ux", *key, m) - .5)) * 5 / L) + n * d
                i, j = int(p[0] // 8), int(p[1] // 8)
                over = min(((float(np.hypot(*(q - p))), k) for a_ in (-1, 0, 1) for b_ in (-1, 0, 1) for q, k in crowns.get((i + a_, j + b_), ())), default=(99, ""))
                if rnd("ut", *key, m) < (.5 if over[0] < 6 else .12):
                    gutter(P, p, n, u, (*key, "u", m), FALL.get(over[1], (0, int(rnd("uk", *key, m) * 8)))[1])
    yards(P, near)
    log("before shops", forecourts(P, near))
    items_banks.banks(P, CAT, near)
    items_wild.place(P, CAT, near)
    P.edges.fill(P, near)
    # banners of a neighbourhood's merchants: a few areas have them, there on every other lamp and all of one kind
    for p, y, h in lamps:
        area = (int(p[0] // 340), int(p[1] // 340))
        key = (round(float(p[0]), 1), round(float(p[1]), 1))
        if rnd("banner", *area) < .3 and rnd("bl", *key) < .55 and shops.get((int(p[0] // 48), int(p[1] // 48))):
            lo, hi = CAT["pole_banner"]["mount"]
            out = np.array([np.sin(h), np.cos(h)])                                    # the arm's side is the road
            P.put("pole_banner", p - out * .085, y + lo + (hi - lo) * .6, h + np.pi, key, "lamp_post", rnd("bk", *area))
    for p, y, kind in trees:
        key = (round(float(p[0]), 1), round(float(p[1]), 1))
        for m in range(3):                                                            # leaves under the tree, most of them in the gutter
            if rnd("leaf", *key, m) < .4 and "leaf_litter" in CAT:
                h = 6.28 * rnd("lh", *key, m)
                q = p + (.7 + 1.9 * rnd("ld", *key, m)) * np.array([np.sin(h), np.cos(h)])
                what = FALL.get(kind, ("leaf_litter",))[0]
                P.put(what if what in CAT else "leaf_litter", q, None, h, (*key, "leaf", m), "litter", None, .002)
        if kind in FROND and "palm_frond" in CAT and rnd("frond", *key) < .3:             # the wind has been: it lies where there is room for all of it
            a, b = FROND[kind]
            w = (a + int((b - a) * rnd("fw", *key)) + .5) / CAT["palm_frond"]["looks"]
            for m in range(8):
                h = 6.28 * rnd("fh", *key, m)
                x = np.array([np.cos(h), -np.sin(h)])
                q = p + (.9 + 1.5 * rnd("fd", *key, m)) * np.array([np.sin(h), np.cos(h)]) + x * .8 * (rnd("fx", *key, m) - .5)
                if all(P.free(q + x * e, .25) for e in (-1, -.35, .35, 1)) and P.put("palm_frond", q, None, h, (*key, "frond", m), "litter", w, .002):
                    break
        if kind in BOUGHS and "tree_swing" in CAT and rnd("swing", *key) < .013:           # someone has thrown a rope over a branch
            for m in range(8):
                h = 6.28 * rnd("sh", *key, m)
                q = p + 1.25 * np.array([np.sin(h), np.cos(h)])
                if items_ground.name(q) not in ("road", "water", "house") and P.free(q, .75):
                    if P.put("tree_swing", q, None, h + 1.57, (*key, "swing"), "tree_bed"):
                        P.block(q, .8)
                    break
        if rnd("bed", *key) < .22 and items_ground.name(p) != "path":                      # a tree on a paved square has an iron grate (ground_plazas.py)
            h = 6.28 * rnd("bh", *key)
            q = p + .55 * np.array([np.sin(h), np.cos(h)])
            k = P.pick("tree_bed", key)
            while k == "leaf_litter":
                key = (*key, 1)
                k = P.pick("tree_bed", key)
            if k and P.free(q, .1):
                P.put(k, q, None, h, key, "tree_bed", None, -.02)
                P.block(q, .3)
    f = Path(os.environ.get("FIXTURES") or WORK / "fixtures.json")
    walls = json.loads(f.read_text()) if f.exists() else {}                          # on walls and roofs
    number = items_numbers.figures(walls) if "digit" in CAT else lambda t, n, r: [r]
    for tile, rows in walls.items():
        o = np.array(list(map(int, tile.split("_")))) * 256.
        bare = [q for q in getattr(P, "bare", ()) if (np.abs(q[0] - o - 128) < 140).all()]
        rows = [q for n, r in enumerate(rows) if not bare or not covered(bare, r, o) for q in number(tile, n, r)]
        t = P.tiles.setdefault(tuple(map(int, tile.split("_"))), ([], []))
        at = {k: i for i, k in enumerate(t[0])}
        hung = {}
        for r in rows:
            if r[0] in SHARED:
                what, far, _ = SHARED[r[0]]
                l = hung.setdefault((what, round(r[2]) // 4, round(r[4]) // 4), [])
                if any(np.hypot(q[2] - r[2], q[4] - r[4]) < far and abs(q[3] - r[3]) < 1.0 and np.cos(q[5] - r[5]) > .9 for i in (-1, 0, 1) for j in (-1, 0, 1) for q in hung.get((what, round(r[2]) // 4 + i, round(r[4]) // 4 + j), ())):
                    P.n["shared"] = P.n.get("shared", 0) + 1
                    continue
                l.append(r)
            if r[0] in SWAP:
                l = [(k, w) for k, w in SWAP[r[0]] if k in CAT]
                key = ("swap", tile, round(r[2], 1), round(r[4], 1))
                q = rnd(*key) * sum(w for _, w in l)
                k = next((k for i, (k, w) in enumerate(l) if q < sum(v for _, v in l[:i + 1])), r[0])
                r = r if k == r[0] else [k, int(CAT[k]["looks"] * rnd("sl", *key)), *r[2:]]
            if r[0] not in CAT:
                continue
            if P.landmark(r[0], (r[2] + o[0], r[4] + o[1]), r[5], r[6] if len(r) > 6 else 1, r[3]) is False or P.in_air((r[2] + o[0], r[4] + o[1]), r[3]):      # the house there is a model now
                P.n["in a landmark"] = P.n.get("in a landmark", 0) + 1
                continue
            if r[0] not in at:
                at[r[0]] = len(t[0])
                t[0].append(r[0])
            t[1].append([at[r[0]], min(r[1], CAT[r[0]]["looks"] - 1), *r[2:]])
        P.n["fixtures"] = P.n.get("fixtures", 0) + len(rows)
    log("behind the panes", items_windows.run(P, near))
    gone = P.thin()
    P.write(to)
    items_solid.boxes(to or OUT / "items", log)
    log("items", sum(v for k, v in P.n.items() if k not in ("no foot", "wrong ground", "in a house", "in a landmark", "shared")), P.n, "thinned", gone, "tiles", len(P.tiles), "kinds", len(CAT))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--near", type=lambda s: [float(v) for v in s.split(",")])
    a.add_argument("--out")
    a = a.parse_args()
    assert a.out or not a.near, "a part of the map only into a folder of its own"
    run(a.near, a.out)
    assert CORE
