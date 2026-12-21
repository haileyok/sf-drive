"""The builder for items: parts, bends, wear and output (Blender 5.3, headless, CPU only). Recipes live in recipes_*.py.

Modelling frame: metres, Z up, the FRONT faces -Y, the ground is z = 0. `finish` centres a look on the origin and turns it into the
game's frame (x, y, z) = (-x, z, -y). A recipe is a function of one Look `k`; the same seed builds LOD0 and LOD1, so a recipe draws
its random numbers from `k.r` and never asks for the LOD unless it wants to leave something out.

    @kind("bucket", looks=3, places={"driveway": 2, "yard": 1}, group="cleaning")
    def bucket(k):
        m = Mat("plastic", k.pick("#d8662a #f1efe8 #2f5f9a"), wear=.4)
        k.lathe(fillet([(0, 0), (.13, 0), (.15, .36), (.146, .36), (.126, .004), (0, .004)], .004), m)

Parts     box, lathe, tube, prism, loft, grid (sheet, or shell with a thickness), pillow, decal, wrap, tape, scatter, cloth
Bends     with k.at(x, y, z, rx, ry, rz): ...      with k.warp(lambda P: ...): ...
Wear      each vertex gets occlusion, dirt (hollows, the first centimetres above the ground, tops) and wear (outer edges, k.touch)
"""
import json
import os
import math
import sys
import zlib
from contextlib import contextmanager
from pathlib import Path

import bmesh
import bpy
import farform
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCRATCH = Path.home() / "scratch-ref/sf-drive"
WORK = SCRATCH / "work/items"
OUT = Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")  # publish.sh copies it to public/assets/items
sys.path.append(str(SCRATCH / "tools/bpy-site"))

SURF = json.loads((OUT / "surf/layers.json").read_text())
LAYER = {l["name"]: i for i, l in enumerate(SURF["layers"])}
_lj = OUT / "labels.json"
LABELS = json.loads(_lj.read_text())["labels"] if _lj.exists() else {}
METALS = {"steel", "galv"}
SHEETS = {"leaf", "blade"}
SAME_INSIDE = {"plastic", "plastic_grain", "film", "rubber", "canvas", "fleece", "leather"}  # no coat: dark ones wear to dark
KINDS, USED = {}, {}
TAU = 2 * math.pi


# Kinds that grow: so many further looks, made by the same recipe with other random numbers and in other proportions (`build`). The first ones stay as they are.
# With a minus sign: kinds that must keep their size, because they are set end to end or stand in a box.
AGAIN = {"leaf_litter": 8, "succulent_bed": 8, "gazania_patch": 6, "periwinkle_patch": 6, "ground_cover": 8, "agave": 4, "lavender_bush": 4, "flower_spikes": 5, "rose_bush": 5, "fern_clump": 5, "elephant_ear": 3,
         "calathea_clump": 3, "hydrangea": 4, "canna": 3, "cordyline": 3, "calla_lily": 4, "shrub_round": 6, "grass_clump": 5, "agapanthus": 5, "flax": 3, "dandelions": 4, "dock_weeds": 5, "sourgrass": 4, "trash_bags": 4,
         "hedge_low": -8, "hedge_mid": -8, "hedge_tall": -6, "flower_box": -5, "raised_bed": -5, "olive_pot": -3, "citrus_pot": -3, "lavender_pot": -3, "rosemary_pot": -3, "fern_pot": -3, "geranium_pot": -4, "jade_pot": -3,
         "hydrangea_pot": -3, "succulent_bowl": -4, "cypress_pot": -3, "tomato_pot": -3, "wood_trough": -4, "half_barrel": -3, "herb_crate": -3, "bottles": -4, "soda_cans": -4, "flyers": -4,
         "horsetail": 5, "euphorbia": 5, "aeonium": 5, "blue_fescue": 5, "artichoke": 4, "ice_plant": 5, "poppies": 4, "dahlias": 4, "nasturtium": 4, "protea": 4, "yucca": 4, "sunflowers": 4, "column_cactus": 4,
         "mexican_sage": 4,
         "coyote_low": 7, "coyote_brush": 6, "coyote_tall": 5, "sagebrush": 5, "toyon": 5, "coffeeberry": 5, "french_broom": 4, "bush_lupine": 5, "poison_oak": 6, "blackberry": 5, "bunch_grass": 7, "dead_brush": 3,
         "cranesbill": 6, "cosmos": 6, "sea_thrift": 6, "wall_fern": 6, "ground_mat": 6, "foxglove": 5, "kangaroo_paw": 5, "douglas_iris": 5, "nandina": 5, "hanging_ivy": 4}
# Hard things: on top of that they are painted anew (`_repaint`). FREE ones come in any colour, the others only lighter, darker, more or less worn.
FREE = {"crawl_vent": -7, "chimney_stucco": 6, "downspout": -5, "alarm_box": 5, "barn_lamp": 5, "letter_box": 6, "pendant_lamps": 7, "cafe_chair": 8, "cafe_table": 6, "bar_stool": 5, "barber_chair": 5,
        "barber_station": -4, "window_plinth": -6, "hammock": 4, "bistro_set": 5, "adirondack": 7, "doormat": 4, "bicycle": 8, "motorbike": 4, "kids_bike": 5, "kids_scooter": 4, "play_ball": 4, "playhouse": 3, "stroller": 4,
        "mannequin": 6, "dress_form": 4, "lamp_group": 5, "toy_shelf": 4, "hat_stand": 3, "cooler_box": 4, "rain_boots": 5, "watering_can": 5, "garden_hose": 3, "laundry_line": -7, "folding_chair": 4,
        "monobloc_chair": 5, "sneakers": 5, "patio_umbrella": 5, "picket_fence": -4, "skateboard": 4, "surfboards": 4, "milk_crate": 4, "broom": 3, "bucket": 4, "book_display": 3, "ceramics_shelf": 4, "donation_bin": 3,
        "sale_table": -4, "clothes_rail": 4, "hand_truck": 3, "rocking_chair": 4, "shell_chairs": 4, "wood_chair": 5, "storage_tubs": 4, "plant_stand": 4, "terracotta_stack": 3, "easel_painting": -4,
        "stoop_bench": 5, "garden_shed": 4, "grocery_bag": 3, "shoe_display": 3, "bag_display": 4, "floor_lantern": 4, "glazed_animal": 4, "milk_can": 3, "bird_feeder": 3, "wind_chime": 2, "snake_plant": 4, "agave_pot": 4,
        "rubber_plant": 4, "cactus_pot": 4, "ivy_pot": 4, "grass_pot": 4, "box_ball": 4, "dead_plant": 3,
        "cafe_counter": -5, "espresso_machine": -4, "shop_counter": -6, "patio_sofa": -6, "patio_set": -5, "sun_lounger": 5, "deck_box": 4, "bar_cart": 4, "paddling_pool": 3, "cornhole": -4, "bee_hive": 3,
        "lunch_table": -3, "potting_bench": 3, "skate_ramp": -4, "dinghy": 4, "fish_tubs": 3, "net_heap": 3, "key_box": -4,
        "kerb_chairs": 4, "yoga_mats": -4, "kite": -4, "lawn_game": -2, "park_party": -3, "clothes_airer": -5, "drum_set": -3, "dj_table": -2, "taco_stand": -3, "bike_lockers": -3, "tow_compressor": -3, "barrel_table": -4}
PLANTS = set(AGAIN)
AGAIN |= FREE | {"dryer_bank": -4, "dumpster": 4, "garden_gnome": 4, "turbine_vent": 4, "chimney_brick": 6, "skylight": 4, "tv_antenna": 5, "flue_pipe": 5, "roof_pipes": 4, "roof_vent": 5, "condenser": 4, "roof_duct": 3, "air_handler": 3, "exhaust_fan": 3, "glass_lantern": 3,
                 "roof_hatch": 4, "mini_splits": 2, "pipes_on_blocks": 3, "cell_antenna": 3, "big_dish": 2, "roof_deck": 4, "doorbell": 6, "intercom": 5, "fire_connection": 5, "sprinkler_bell": 4, "camera": 4, "dryer_vent": 5,
                 "hose_tap": 4, "gas_meter": 3, "window_ac": -4, "phone_box": 5, "outdoor_socket": 3, "conduit_run": -4, "cable_coil": 4, "flood_light": 4, "mail_slot": -5, "drink_fridge": -3, "fire_pit": 4, "grill": 3,
                 "wheel_stop": -4, "birdbath": 3, "bed_edging": -4, "coffee_cup": 4, "pizza_box": 3, "lucky_cat": 4, "cake_stand": 4, "garden_fountain": 3, "stone_lantern": 2, "rain_barrel": 3, "compost_bin": 2, "hot_tub": 2,
                 "parcels": 4, "moving_box": 3, "cardboard_bundle": 3, "picnic_table": 3, "river_stones": 3, "firewood": 3, "nightstand": 3, "electric_meter": 3, "solar_light": 2, "water_tank": 3, "cooling_tower": 2,
                 "paper_lanterns": 4, "bottle_shelf": -4, "porch_lamp": 3, "porch_globe": 3, "porch_lantern": 3, "porch_sconce": 3, "porch_shade": 3, "pull_box": -3, "water_box": -3, "manhole_lid": -3, "cleanout": -3, "spray_marks": -4,
                 "solar_panels": -3, "radio_mast": 3, "gulls": 4, "pigeons": 4, "crows": 3, "cat": 5, "dog": -6, "squirrel": 3, "lattice_screen": 3, "boulder": 6, "fallen_log": 4, "tree_stump": 4, "cold_frame": 3, "garden_statue": 3, "pergola": -3,
                 "garden_arch": 3, "pelican": 2, "cormorant": 2, "sea_lion": 3, "pile_cluster": -3, "dried_goods": -4, "street_shrine": 3, "park_grill": 2, "dog_station": 2, "luggage_stack": 3,
                 "pine_litter": 4, "cypress_litter": 4, "gum_litter": 4, "ginkgo_litter": 3, "plane_litter": 4, "magnolia_litter": 4, "ficus_litter": 5, "cherry_litter": 5, "plum_litter": 4, "olive_litter": 5,
                 "elm_litter": 5, "brisbane_litter": 5, "pohutukawa_litter": 4, "pittosporum_litter": 6, "palm_boots": 3, "gutter_leaves": 8, "cigarette_ends": 4, "soda_cans": 4, "flyers": 3, "bottles": 3, "crisp_bags": 4, "napkins": 3, "plastic_bag": 4, "receipts": 3,
                 "lost_glove": 4, "hubcap": -4, "lamp_shards": 3, "tyre_shred": 3, "lost_ball": 3, "broken_pot": 4, "feathers": 3, "lost_shoe": 4, "dog_bag": 2, "iced_drink": 3, "takeaway_box": 3, "party_rubbish": 3,
                 "traffic_cone": -5, "patio_heater": -3, "tree_guard": -4, "tree_bag": -3, "yard_waste": 3, "leaf_pile": 4, "gardener_kit": -2, "tyre_rack": -2, "can_cart": 3, "roll_cage": -6, "moving_pads": -4, "reel_trailer": -2, "wood_chipper": -2, "grease_bin": -3,
                 "sweeper_cart": -2, "mail_cart": -2, "volleyball_net": -2, "gutter_ramp": -4, "small_birds": 5, "parrots": 2, "coyote": 2}


def kind(name, looks=4, places=None, group="", stack=False, lit=False, back=False, far=True, scale=(.97, 1.03), budget=6000, coarse=1300, mount=None, plain=False, fits=None, own=False, grown=False):
    """mount = (lowest, highest) height of the origin above the walk for things fixed to a wall: the wall is the plane y = 0 and nothing is centred.
    budget: triangles of the fine form at most; coarse: of the coarse form, for what stands about in hundreds; own: the coarse form stays as the recipe makes it (few, painted things); 2: the far one too, for which the recipe is called with lod 2;
    grown: the recipe itself makes the leaves of the coarse and the far form (lod 1 and 2), only what is solid gets simplified
    plain: the recipe is a function of (look, form) and gives the finished arrays itself; fits: {look: kinds of shops (WORK/shops.json, second column) it says something true about}, looks not named
    suit every shop; a look with an invented name on it has True as its last entry and hangs only where the shop has no sign board of its own"""
    def reg(fn):
        assert name not in KINDS, name
        KINDS[name] = dict(fn=fn, base=looks, looks=looks + abs(AGAIN.get(name, 0)), places=places or {}, group=group, stack=stack, lit=lit, back=back or bool(mount), far=far, scale=scale, budget=budget, coarse=coarse, mount=mount, plain=plain, fits=fits, own=own, grown=grown)
        return fn
    return reg


# ------------------------------------------------------------------ colour and noise
def lin(c):
    """'#rrggbb' (sRGB) or a linear triple -> linear triple"""
    if isinstance(c, str):
        c = c.lstrip("#")
        c = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        return np.array([x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c])
    return np.asarray(c, float)


def enc(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


HOUSE = "#e9e4d6 #d8cfb8 #c9b48e #b9c2bd #8fa09a #6f8288 #53646c #a4674e #8a4a3c #c98d5a #d7b765 #7d8a5f #56664a #3d5348 #a7a29a #7b7771 #4b4a49 #2c2d30 #b98f94 #8e7f98 #3c4a66 #c4c9cb #6a5340 #ddd9cf".split()
OBJECT = "#c8342c #e0662c #e8b52a #4f9a48 #1f6d58 #2a78b8 #23407e #6a4b8c #c8688c #e9e6de #b8bcbd #33363a #5ab0b0 #a3562f #d9c9a2 #7f8f3a #8c1f2c #f0d9c8".split()
CLOTH = "#e8e3d8 #cfc3ab #a8a49b #5d6064 #2b2f3a #37507a #7f9cb8 #8f2f33 #c4774f #d9a441 #6d7f56 #3f5a4a #b58a94 #7a5a78 #e3c7bc #85694c #c9d3d6 #a83f5a".split()


def _repaint(seed, free, plant):
    """Mat -> Mat for the further looks of hard things (AGAIN): one new colour for each colour of the recipe. What shines, prints, black rubber and living things stay as they are,
    and what a recipe calls `mat.but(fixed=True)`."""
    r, seen = np.random.default_rng(seed + 2), {}
    wear, dirt = r.uniform(.6, 1.7), r.uniform(.6, 1.6)

    def new(m):
        if m.label or m.glow or getattr(m, "fixed", False) or m.layer in ("leaf", "blade", "soil", "straw", "rug", "grime"):
            return m, 1
        if plant and m.layer != "terracotta" and m.tint[1] > 1.12 * max(m.tint[0], m.tint[2]):      # a cactus isn't a leaf
            return m, 1
        key = (m.layer, *np.round(m.tint, 4))
        if key not in seen:
            y = float(m.tint @ (.2126, .7152, .0722))
            t = m.tint * r.uniform(.72, 1.22) * r.uniform(.95, 1.05, 3)
            if y > .02 and free and r.random() < (.85 if np.ptp(m.tint) > .04 else .6):
                l = HOUSE if m.layer in ("paint", "foam", "wood_paint") else CLOTH if m.layer in ("canvas", "fleece", "leather", "quilt") else OBJECT + HOUSE if m.layer in ("plastic", "plastic_grain", "ceramic") else None
                t = lin(l[int(r.integers(len(l)))]) * r.uniform(.8, 1.15) if l else t
            seen[key] = np.clip(t, .004, .86) if y > .008 else m.tint
        return m.but(tint=seen[key], wear=min(1.0, m.wear * wear), dirt=min(1.0, m.dirt * dirt)), seen[key] / np.maximum(m.tint, 1e-3)
    return new


def _hash(i, seed):
    h = (i[..., 0] * 73856093 ^ i[..., 1] * 19349663 ^ i[..., 2] * 83492791 ^ (seed * 2654435761 % 2 ** 31)).astype(np.int64)
    h = (h ^ (h >> 13)) * 1274126177 % 2 ** 32
    return ((h ^ (h >> 16)) % 65536) / 65535.0


def vnoise(P, size, seed=0, octaves=2):
    """smooth noise at points, 0..1, features of about `size` metres"""
    P = np.asarray(P, float) / size
    out, amp, tot = 0, 1.0, 0
    for o in range(octaves):
        Q = P * 2 ** o + 31.7 * o
        i = np.floor(Q).astype(np.int64)
        f = Q - i
        f = f * f * (3 - 2 * f)
        v = 0
        for c in range(8):
            d = np.array([c & 1, c >> 1 & 1, c >> 2])
            v = v + _hash(i + d, seed + o * 101) * np.prod(np.where(d, f, 1 - f), -1)
        out, tot, amp = out + v * amp, tot + amp, amp * .5
    return out / tot


def vnoise3(P, size, seed=0, octaves=2):
    return np.stack([vnoise(P, size, seed + 7 * i, octaves) * 2 - 1 for i in range(3)], -1)


class Mat:
    """What a part is made of. tint = its average colour (sRGB hex or linear); wear, dirt 0..1; var = colour variation over the part;
    label = name on the label sheet (uv 0..1 over it); glow = lit at night (a mesh of its own); cut = drawn two-sided with alpha test (single sheets)."""

    def __init__(s, layer="plastic", tint=None, rough=None, metal=None, wear=.25, dirt=.3, var=.05, cut=None, scale=1.0, label=None, fade=0.0, dust=.25, glow=False):
        s.layer, s.tint = layer, lin(tint if tint is not None else "#ffffff" if label else "#808080")
        s.label = label
        info = SURF["layers"][LAYER[layer]] if not label else None
        s.rough = rough if rough is not None else (info["rough"] if info else .6)
        s.metal = metal if metal is not None else (1.0 if layer in METALS else .55 if layer == "rust" else 0.0)
        s.wear, s.dirt, s.var, s.scale, s.fade, s.dust, s.glow = wear, dirt, var, scale, fade, dust, glow
        s.cut = cut if cut is not None else (layer in SHEETS or bool(label and LABELS.get(label, {}).get("alpha")))

    def but(s, **kw):
        m = Mat.__new__(Mat)
        m.__dict__.update(s.__dict__)
        for a, v in kw.items():
            setattr(m, a, lin(v) if a == "tint" else v)
        if "layer" in kw and "rough" not in kw:
            m.rough = SURF["layers"][LAYER[kw["layer"]]]["rough"]
        return m


def label_uv(name):
    """[u0, v0, u1, v1] on its sheet, v up"""
    USED[name] = [LABELS[name].get("sheet", 0), *LABELS[name]["uv"]]  # build.py compares it later: a label that has moved spoils the kind
    return LABELS[name]["uv"]


# ------------------------------------------------------------------ small geometry helpers (points as arrays)
def fillet(pts, r, n=2, closed=False):
    """round the corners of a polyline (any dimension) with radius r (a number or one per point)"""
    P = [np.asarray(p, float) for p in pts]
    R = r if hasattr(r, "__len__") else [r] * len(P)
    out = []
    for i, p in enumerate(P):
        if not closed and i in (0, len(P) - 1):
            out.append(p)
            continue
        a, b = P[i - 1] - p, P[(i + 1) % len(P)] - p
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if la < 1e-9 or lb < 1e-9:
            continue
        a, b = a / la, b / lb
        c = float(np.clip(a @ b, -1, 1))
        if c < -.996 or R[i] <= 0:
            out.append(p)
            continue
        half = math.acos(c) / 2
        d = min(R[i] / math.tan(half), la * .49, lb * .49)
        rr = d * math.tan(half)
        m = (a + b) / np.linalg.norm(a + b)
        ctr = p + m * (rr / math.sin(half))
        s0, s1 = p + a * d - ctr, p + b * d - ctr
        for t in np.linspace(0, 1, n + 1):
            v = s0 * (1 - t) + s1 * t
            out.append(ctr + v / np.linalg.norm(v) * rr)
    return np.array(out)


def spline(pts, n=8, closed=False):
    """Catmull-Rom through points, n steps per span"""
    P = np.asarray(pts, float)
    m = len(P)
    out = []
    for i in range(m if closed else m - 1):
        a, b, c, d = (P[(i + j) % m] if closed else P[min(max(i + j, 0), m - 1)] for j in (-1, 0, 1, 2))
        for t in np.arange(n) / n:
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def rrect(w, h, r, n=3, cx=0, cy=0):
    """rounded rectangle, counter-clockwise from above; n = 0 leaves the corners sharp"""
    if not n:
        return np.array([(cx + x * w / 2, cy + y * h / 2) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    return np.array([(cx + sx * (w / 2 - r) + r * math.cos(math.radians(a + 90 * i / n)), cy + sy * (h / 2 - r) + r * math.sin(math.radians(a + 90 * i / n)))
                     for sx, sy, a in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for i in range(n + 1)])


def circle(r, n, z=0.0, cx=0, cy=0, ry=None, a0=0.0):
    t = np.arange(n) / n * TAU + a0
    return np.stack([cx + r * np.cos(t), cy + (ry or r) * np.sin(t), np.full(n, z)], -1)


def mat4(x=0, y=0, z=0, rx=0, ry=0, rz=0, s=1.0):
    e = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(rz), 4, "Z") @ Matrix.Rotation(math.radians(ry), 4, "Y") @ Matrix.Rotation(math.radians(rx), 4, "X")
    e = e @ Matrix.Diagonal((*(s if hasattr(s, "__len__") else (s,) * 3), 1))
    return np.array(e)


def face_normals(V, T):
    return np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])


# ------------------------------------------------------------------ one look of one kind
class Look:
    def __init__(s, name, n, lod=0, cache=None):
        s.name, s.n, s.lod = name, n, lod
        s.seed = zlib.crc32(f"{name}.{n}".encode()) % 2 ** 31
        s.r = np.random.default_rng(s.seed)
        s.ops, s.parts, s.touches, s.serial, s.round, s.mirrored, s.paint = [], [], [], 0, None, False, None
        s.cache = cache if cache is not None else {}
        s.stars = []  # the flowers as they are in the coarse form (recipes_flora.blooms)
        s.sheets = []  # prints laid so far: one that comes to lie on another goes on top of it
        s.centre = True
        s.ground, s.wall, s.flat = True, False, False  # flat: lies in the paving, keeps its height above it

    # -------------- random picks
    def pick(s, seq, p=None):
        seq = seq.split() if isinstance(seq, str) else list(seq)
        return seq[int(s.r.choice(len(seq), p=None if p is None else np.asarray(p) / sum(p)))]

    def each(s, seq):
        """look n takes entry n, so that the looks of a kind differ for certain"""
        seq = seq.split() if isinstance(seq, str) else list(seq)
        return seq[s.n % len(seq)]

    def u(s, a, b):
        return float(s.r.uniform(a, b))

    def chance(s, p):
        return bool(s.r.random() < p)

    def seg(s, n, least=5):
        """segments for a round thing: n near, about half far away"""
        return n if s.lod == 0 else max(least, int(n * .5))

    # -------------- transforms
    @contextmanager
    def at(s, x=0, y=0, z=0, rx=0, ry=0, rz=0, s_=1.0):
        s.ops.append(mat4(x, y, z, rx, ry, rz, s_))
        yield s
        s.ops.pop()

    @contextmanager
    def frame(s, m):
        """a 4x4 matrix instead of angles"""
        s.ops.append(np.asarray(m, float))
        yield s
        s.ops.pop()

    @contextmanager
    def warp(s, fn):
        s.ops.append(fn)
        yield s
        s.ops.pop()

    @contextmanager
    def mirror(s):
        """left for right (x = -x) for all in here; letters don't belong here"""
        s.ops.append(lambda V: V * [-1., 1., 1.])
        s.mirrored = not s.mirrored
        yield s
        s.mirrored = not s.mirrored
        s.ops.pop()

    @contextmanager
    def rounded(s, fn, amount=.6):
        """leaves in here are lit as if they lay on a full round body: fn(points in the item's frame) -> directions out of it, `amount` of them goes into the normals"""
        s.round, old = (fn, amount), s.round
        yield s
        s.round = old

    def place(s, V):
        V = np.asarray(V, float).reshape(-1, 3)
        for op in reversed(s.ops):
            V = op(V) if callable(op) else V @ op[:3, :3].T + op[:3, 3]
        return V

    def touch(s, p, r, amount=.8, dirt=False):
        """hands, feet and rubbing wear the surface around p (or soil it)"""
        s.touches.append((s.place([p])[0], r, amount, dirt))

    def letters(s, text, font, size, depth, mat, x=0, y=0, z=0, bev=0.0, width=None, detail=False, **kw):
        """raised lettering in the x-y plane, readable from +z, centred on x, y; size = height of a capital, width = squeeze it to this"""
        flat = depth <= .004      # painted on: only its face, with fewer points on the curves
        near = s.lod == 0 or s.lod == 1 and size >= .09      # large words are read from across the street
        key = (text, font, s.lod, flat, size < .05, near)
        if key not in s.cache and near and s.lod and not flat and len(text) > 5:
            near = False      # a long word has curves enough
        if key not in s.cache:
            c = bpy.data.curves.new("t", "FONT")
            f = next(d / f"{font}{e}.ttf" for d in (SCRATCH / "raw/items/fonts", SCRATCH / "raw/facades/fonts") for e in ("", "-Regular") if (d / f"{font}{e}.ttf").exists())
            c.font = bpy.data.fonts.load(str(f), check_existing=True)
            c.body, c.resolution_u, c.extrude, c.fill_mode = text, 1 if not near else 2 if s.lod or flat and size < .05 else 3, 0 if flat else .5, "BOTH"
            o = bpy.data.objects.new("t", c)
            bpy.context.scene.collection.objects.link(o)
            me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
            b = bmesh.new()
            b.from_mesh(me)
            if flat:
                w = np.ptp([v.co[:2] for v in b.verts], 0)
                bmesh.ops.remove_doubles(b, verts=b.verts, dist=w[1] * (.02 if not near else .01 if size < .05 else .010 if s.lod else .006))
                # the arms of a narrow Y leave its stem at 15 degrees: more than 12 here and it becomes a V
                bmesh.ops.dissolve_limit(b, angle_limit=math.radians((24, 32)[s.lod - 1] if not near else 12 if size < .05 or s.lod else 10), use_dissolve_boundaries=False, verts=b.verts, edges=b.edges)
                bmesh.ops.triangulate(b, faces=b.faces)
                b.normal_update()
                for q in b.faces:
                    if q.normal.z < 0:
                        q.normal_flip()
            b.verts.index_update()
            s.cache[key] = np.array([v.co[:] for v in b.verts], float), [[v.index for v in q.verts] for q in b.faces if not s.lod or flat or q.normal.z > -.9]      # nobody sees their backs from far away
            b.free()
            bpy.data.objects.remove(o)
        V, F = s.cache[key]
        lo, hi = V.min(0), V.max(0)
        k = size / (hi[1] - lo[1])
        q = min(1.0, width / ((hi[0] - lo[0]) * k)) if width else 1.0
        W = (V - (lo + hi) / 2) * [k * q, k, 0 if flat else depth] + [x, y, z + (depth if flat else depth / 2)]
        V2, F2 = _weld(W, F, 1e-6)
        F2 = [f for f in F2 if len(set(f)) == len(f)]
        m = len(s.parts)
        s.add(V2, F2, mat, detail=detail, sharp=35, **{"solid": not flat, **kw})
        for p in s.parts[m:]:
            p["text"] = float(size)

    # -------------- the one way in
    def add(s, V, F, mat, uv=None, sharp=42.0, detail=False, grain=None, rot=0.0, solid=True, tint=None):
        """V points, F faces (lists of indices or an (n, 3|4) array), uv per corner in metres (flat list in the order of the faces)"""
        s.serial += 1
        if detail and s.lod:
            return
        rng = np.random.default_rng((s.seed, s.serial))
        V = np.asarray(V, float).reshape(-1, 3)
        tot = np.array([len(f) for f in F]) if not isinstance(F, np.ndarray) else np.full(len(F), F.shape[1])
        L = np.concatenate([np.asarray(f, int) for f in F]) if not isinstance(F, np.ndarray) else F.reshape(-1).astype(int)
        st = np.concatenate([[0], np.cumsum(tot)[:-1]])
        if uv is None:
            uv = s._boxuv(V, L, st, tot, grain)
            free = True
        else:
            uv = np.asarray(uv, float).reshape(-1, 2)
            free = not mat.label and mat.layer not in ("leaf", "blade", "rug")
        if free:
            if rot:
                c, q = math.cos(math.radians(rot)), math.sin(math.radians(rot))
                uv = uv @ np.array([[c, q], [-q, c]])
            uv = uv / mat.scale
            uv = uv * min(1.0, 11 / max(float(np.ptp(uv, 0).max()), 1e-9)) + rng.uniform(0, 5, 2)      # a vertex on the card can say up to 16 m (REACH in itemBuild.ts)
        elif mat.label:
            a = label_uv(mat.label)
            uv = np.array(a[:2]) + uv * (np.array(a[2:]) - np.array(a[:2]))
        if callable(tint):  # a colour (linear) for every point, from its place in the part's own frame
            tint = np.asarray(tint(V), float)
        if s.paint:
            mat, q = s.paint(mat)
            tint = tint if tint is None or np.ndim(q) == 0 else np.clip(lin(tint) * q, 0, .9)
        V = s.place(V)
        T, Tl = _triangulate(V, L, st, tot)
        if not len(T):
            return
        if solid and not mat.cut:
            vol = np.einsum("ij,ij->i", V[T[:, 0]] - V.mean(0), face_normals(V, T)).sum()
            if vol < 0:
                T, Tl = T[:, ::-1], Tl[:, ::-1]
        elif s.mirrored:
            T, Tl = T[:, ::-1], Tl[:, ::-1]
        out = None
        if s.round and mat.cut:
            out = np.asarray(s.round[0](V), float)
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
            back = (face_normals(V, T) * out[T].mean(1)).sum(1) < 0
            T[back], Tl[back] = T[back][:, ::-1], Tl[back][:, ::-1]
        s.parts.append(dict(V=V, T=T, uv=uv[Tl], mat=mat, sharp=sharp, seed=int(rng.integers(1 << 30)), tint=tint,
                            jit=rng.normal(0, 1, 3), out=out, amount=s.round[1] if s.round else 0))

    def _boxuv(s, V, L, st, tot, grain):
        """project every face along its main axis; `grain` (0, 1, 2) = the axis that becomes v"""
        ext = np.ptp(V, 0) if len(V) else np.ones(3)
        g = int(np.argmax(ext)) if grain is None else grain
        order = [g] + [a for a in np.argsort(-ext) if a != g]
        uv = np.zeros((len(L), 2))
        A = V[L]
        nx = np.zeros((len(st), 3))
        rep = np.repeat(np.arange(len(st)), tot)
        i = np.arange(len(L))
        nxt = np.where(i + 1 - st[rep] < tot[rep], i + 1, st[rep])
        np.add.at(nx, rep, np.cross(A, A[nxt]))
        dom = np.argmax(np.abs(nx) + 1e-12 * np.arange(3), 1)[rep]
        for d in range(3):
            m = dom == d
            ax = [a for a in order if a != d]
            uv[m, 1], uv[m, 0] = A[m, ax[0]], A[m, ax[1]]
        return uv

    # -------------- parts
    def box(s, c, size, mat, bev=.002, div=None, inset=None, grain=None, taper=1.0, detail=False, rot=0.0, **kw):
        """bevelled box; div = cells per axis (for bending and stains), inset = distance of an extra line along every edge, where wear ends"""
        h = np.asarray(size, float) / 2
        h = h + np.random.default_rng((s.seed, s.serial, 7)).uniform(-1, 1, 3) * np.minimum(.0002, h * .04)  # so that two boxes never share a face
        b = min(bev, *(h * .9)) if s.lod == 0 else 0.0
        div = div or (1, 1, 1)
        if s.lod:
            div = [max(1, int(d * .5)) for d in div]
            inset = None
        if inset is None and s.lod == 0 and mat.wear > .15 and max(h) > .1:
            inset = min(.02, float(np.median(h)) * .4)
        lines = []
        for a in range(3):
            e = h[a] - b
            l = np.linspace(-e, e, div[a] + 1)
            if inset and h[a] > inset * 2.2:
                l = np.unique(np.round(np.concatenate([l, [-e + inset, e - inset]]), 5))
                if len(l) > 3:  # drop lines that nearly touch
                    keep = [0]
                    for i in range(1, len(l)):
                        if l[i] - l[keep[-1]] > inset * .45 or i == len(l) - 1:
                            keep.append(i)
                    l = l[keep]
            lines.append(l)
        V, F, base = [], [], {}
        for a in range(3):
            p, q = (a + 1) % 3, (a + 2) % 3
            for sg in (-1, 1):
                base[a, sg] = sum(map(len, V))
                U, W = np.meshgrid(lines[p], lines[q], indexing="ij")
                X = np.zeros((U.size, 3))
                X[:, p], X[:, q], X[:, a] = U.ravel(), W.ravel(), sg * h[a]
                V.append(X)
                m, n = len(lines[p]), len(lines[q])
                i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij")
                k = base[a, sg] + (i * n + j).ravel()
                F.append(np.stack([k, k + n, k + n + 1, k + 1], -1))
        V = np.concatenate(V)
        F = [list(f) for f in np.concatenate(F)]

        def row(a, sg, along, side_axis, side):
            """vertex ids of face (a, sg) along axis `along` at the end `side` of `side_axis`"""
            p, q = (a + 1) % 3, (a + 2) % 3
            m, n = len(lines[p]), len(lines[q])
            e = -1 if side > 0 else 0
            g = base[a, sg] + np.arange(m * n).reshape(m, n)
            return g[:, e] if along == p else g[e, :]
        if b > 0:
            for along in range(3):
                p, q = (along + 1) % 3, (along + 2) % 3
                for sp in (-1, 1):
                    for sq in (-1, 1):
                        A, B = row(p, sp, along, q, sq), row(q, sq, along, p, sp)
                        F += [[A[i], A[i + 1], B[i + 1], B[i]] for i in range(len(A) - 1)]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        F.append([row(0, sx, 1, 2, sz)[-1 if sy > 0 else 0], row(1, sy, 2, 0, sx)[-1 if sz > 0 else 0], row(2, sz, 0, 1, sy)[-1 if sx > 0 else 0]])
        ctr = np.array([V[f].mean(0) for f in F])
        nn = np.array([np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) for f in F])
        F = [f[::-1] if d < 0 else f for f, d in zip(F, (ctr * nn).sum(1))]
        if b <= 0:
            V, F = _weld(V, F)
        if taper != 1.0:
            t = np.asarray(taper if hasattr(taper, "__len__") else (taper, taper))
            V[:, :2] *= 1 + (V[:, 2:3] / (2 * h[2]) + .5) * (t - 1)
        s.add(V + np.asarray(c, float), F, mat, grain=grain, detail=detail, rot=rot, **kw)

    def lathe(s, prof, mat, seg=20, c=(0, 0, 0), uv01=False, sy=1.0, a0=0.0, a1=360.0, detail=False, sharp=42.0, least=6, **kw):
        """profile [(r, z)] round the z axis; go up on the outside and come back on the inside for open vessels. r = 0 closes it."""
        P = np.asarray(prof, float)
        R, flat = P[:, 0].max(), np.ptp(P[:, 1]) < .75 * P[:, 0].max()
        ring = s.lod and abs(a1 - a0) >= 359.9 and R >= .14 and flat
        if ring:            # a tyre, a rim, a round top: made with few corners from the start, for the collapse tears such rings to ribbons
            P = P[_rdp(np.column_stack([P, np.zeros(len(P))]), min(.012, .16 * np.ptp(P, 0).max()), False)]
            least = max(least, corners(R, s.lod)) if seg >= 12 else least
            seg = min(seg, 28)
        elif s.lod and len(P) > 9:  # thin out rounded corners far away
            keep = [0]
            for i in range(1, len(P) - 1):
                if np.linalg.norm(P[i] - P[keep[-1]]) > np.ptp(P, 0).max() * .06:
                    keep.append(i)
            P = P[keep + [len(P) - 1]]
        elif not s.lod and not detail and seg >= 20:  # rings on long sides, so that dirt fades out instead of running to the next corner
            Q = [P[:1]]
            for a, b in zip(P[:-1], P[1:]):
                m = int(min(6, np.linalg.norm(b - a) / .055)) if min(a[0], b[0]) > 1e-6 else 0
                Q.append(a + (b - a) * (np.arange(1, m + 2) / (m + 1))[:, None])
            P = np.concatenate(Q)
        seg = s.seg(seg, least)
        full = abs(a1 - a0) >= 359.9
        m, cols = len(P), seg if full else seg + 1
        t = np.radians(a0 + (a1 - a0) * np.arange(cols) / seg)
        V = np.stack([P[:, 0] * np.cos(t)[:, None] + c[0], P[:, 0] * np.sin(t)[:, None] * sy + c[1], np.broadcast_to(P[:, 1] + c[2], (cols, m))], -1).reshape(-1, 3)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        W = P[:, 0].max() * math.radians(a1 - a0)
        F, U = [], []
        for j in range(seg):
            j1 = (j + 1) % cols
            for i in range(m - 1):
                q = [(j, i, j), (j1, i, j + 1), (j1, i + 1, j + 1), (j, i + 1, j)]
                if P[i, 0] < 1e-7:
                    q = [q[0], q[2], q[3]]
                elif P[i + 1, 0] < 1e-7:
                    q = q[:3]
                F.append([a * m + b for a, b, _ in q])
                U += [(ju / seg, L[b] / L[-1]) if uv01 else (W * ju / seg, L[b]) for _, b, ju in q]
        V, F2 = _weld(V, F, 1e-7)
        o = len(s.parts)
        s.add(V, F2, mat, U, sharp=sharp, detail=detail, solid=full, **kw)
        for p in s.parts[o:] if ring else ():
            p["firm"] = True

    def tube(s, path, r, mat, seg=8, caps=True, detail=False, flat=1.0, closed=False, up=None, sharp=50.0, least=4, simplify=True, **kw):
        """round bar or pipe along a path; r = radius or one per point; flat < 1 squeezes it"""
        P = np.asarray(path, float)
        R = np.broadcast_to(np.asarray(r, float), (len(P),)).copy()
        if s.lod and len(P) > 4 and simplify:  # keep the bends
            k = _rdp(P, max(.004, R.max() * .6), closed)
            P, R = P[k], R[k]
        seg = s.seg(seg, least)
        n = len(P)
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.concatenate([[P[1] - P[0]], P[2:] - P[:-2], [P[-1] - P[-2]]])
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        ref = np.array(up if up is not None else ((0, 0, 1) if abs(T[0][2]) < .9 else (0, 1, 0)), float)
        N = ref - T[0] * (ref @ T[0])
        N /= np.linalg.norm(N)
        a = np.arange(seg) / seg * TAU
        V, L = [], [0.0]
        for i in range(n):
            if i:
                L.append(L[-1] + np.linalg.norm(P[i] - P[i - 1]))
                N = N - T[i] * (N @ T[i])
                N /= max(np.linalg.norm(N), 1e-9)
            B = np.cross(T[i], N)
            V.append(P[i] + (np.cos(a)[:, None] * N * flat + np.sin(a)[:, None] * B) * R[i])
        V = np.concatenate(V)
        F, U = [], []
        W = TAU * R.max()
        for i in range(n if closed else n - 1):
            i1 = (i + 1) % n
            l1 = L[i] + np.linalg.norm(P[i1] - P[i])
            for j in range(seg):
                j1 = (j + 1) % seg
                F.append([i * seg + j, i * seg + j1, i1 * seg + j1, i1 * seg + j])
                U += [(W * j / seg, L[i]), (W * (j + 1) / seg, L[i]), (W * (j + 1) / seg, l1), (W * j / seg, l1)]
        if caps and not closed:
            for ring, rr in ((list(range(seg))[::-1], R[0]), (list(range((n - 1) * seg, n * seg)), R[-1])):
                if rr > 1e-5:
                    F.append(ring)
                    U += [(R.max() * math.cos(q), R.max() * math.sin(q)) for q in a]
        o = len(s.parts)
        s.add(V, F, mat, U, sharp=sharp, detail=detail, **kw)
        if s.lod and closed and n >= 6 and np.min(np.sort(np.ptp(P, 0))[1:]) >= .24:
            for p in s.parts[o:]:
                p["firm"] = True

    def prism(s, pts, z0, z1, mat, bev=.0, holes=(), detail=False, grain=None, sharp=42.0, steps=1, **kw):
        """outline (x, y) with holes, extruded along z with bevelled rims, round ones with more steps; use k.at to turn it"""
        from mapbox_earcut import triangulate_float64
        rings = [np.asarray(pts, float)[:, :2]] + [np.asarray(h, float)[:, :2] for h in holes]
        area = lambda p: .5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        rings = [p if (area(p) > 0) == (i == 0) else p[::-1] for i, p in enumerate(rings)]
        b = 0 if s.lod > (steps > 1) else min(bev, (z1 - z0) * .45)
        steps = 1 if s.lod else steps
        V, F = [], []
        n = sum(map(len, rings))
        turn = [(b * (1 - math.cos(a)), b * (1 - math.sin(a))) for a in np.linspace(0, math.pi / 2, steps + 1)]
        levels = [(z0 + d, o) for d, o in turn] + [(z1 - d, o) for d, o in turn[::-1]] if b else [(z0, 0), (z1, 0)]
        ins = []
        for p in rings:
            d = np.roll(p, -1, 0) - p
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            nr = np.stack([-d[:, 1], d[:, 0]], -1)  # inward
            m = nr + np.roll(nr, 1, 0)
            m /= np.maximum((m * nr).sum(1, keepdims=True), .5)
            ins.append(m)
        for z, o in levels:
            for p, m in zip(rings, ins):
                q = p + m * o
                V.append(np.column_stack([q, np.full(len(q), z)]))
        V = np.concatenate(V)
        for l in range(len(levels) - 1):
            at = 0
            for p in rings:
                m = len(p)
                F += [[l * n + at + i, l * n + at + (i + 1) % m, (l + 1) * n + at + (i + 1) % m, (l + 1) * n + at + i] for i in range(m)]
                at += m
        ends = np.cumsum([len(p) for p in rings]).astype(np.uint32)
        tri = triangulate_float64(V[:n, :2].copy(), ends).reshape(-1, 3).astype(int)
        if len(tri):
            a = V[tri[:, 1], :2] - V[tri[:, 0], :2]
            c = V[tri[:, 2], :2] - V[tri[:, 0], :2]
            ccw = a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0] > 0
            tri = np.where(ccw[:, None], tri, tri[:, ::-1])
            F += [list(t[::-1]) for t in tri] + [list(t + (len(levels) - 1) * n) for t in tri]
        s.add(V, F, mat, grain=grain, detail=detail, sharp=sharp, **kw)

    def loft(s, rings, mat, caps=(True, True), uv01=False, detail=False, sharp=60.0, **kw):
        """skin over closed rings with the same number of points"""
        R = np.asarray(rings, float)
        if s.lod:
            if R.shape[1] >= 10:
                R = R[:, ::2]
            if R.shape[0] >= 6:
                R = np.concatenate([R[:-1:2], R[-1:]])
        m, n = R.shape[:2]
        V = R.reshape(-1, 3)
        lv = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=2).mean(1))])
        w = np.linalg.norm(R - np.roll(R, -1, 1), axis=2)
        lu = np.concatenate([[0], np.cumsum(w[np.argmax(w.sum(1))])])
        F, U = [], []
        for i in range(m - 1):
            for j in range(n):
                F.append([i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j])
                q = [(lu[j], lv[i]), (lu[j + 1], lv[i]), (lu[j + 1], lv[i + 1]), (lu[j], lv[i + 1])]
                U += [(a / lu[-1], b / lv[-1]) for a, b in q] if uv01 else q
        for on, ring, k in ((caps[0], list(range(n))[::-1], 0), (caps[1], list(range((m - 1) * n, m * n)), m - 1)):
            if on:
                F.append(ring)
                e = R[k] - R[k].mean(0)
                ax = np.argsort(-np.ptp(e, 0))[:2]
                U += [tuple(V[i][ax]) for i in ring]
        s.add(V, F, mat, U, sharp=sharp, detail=detail, **kw)

    def grid(s, fn, nu, nv, mat, thick=0.0, uv01=None, detail=False, sharp=60.0, uvfn=None, closed_u=False, keep=None, solid=False, **kw):
        """surface fn(u, v) -> points, u and v arrays in 0..1. thick > 0 makes a closed shell, otherwise it is a sheet.
        keep(u, v) -> bool leaves cells out (holes, torn edges)."""
        if s.lod:
            nu, nv = max(min(2, nu), int(nu * .5)), max(min(2, nv), int(nv * .5))
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        P = np.asarray(fn(u.ravel(), v.ravel()), float)
        P = P if P.shape[-1] == 3 and P.ndim == 2 else np.stack(np.broadcast_arrays(*P), -1)
        if callable(kw.get("tint")):  # a colour for every point, from (u, v)
            f, a, b = kw["tint"], u.ravel(), v.ravel()
            if not s.lod:
                t = np.asarray(f(a, b), float)
            elif mat.layer in ("leaf", "blade"):
                t = np.asarray(f(.5 + .6 * (a - .5), b), float)      # a coarse leaf has points at its margin only
            else:       # the mean of what is round each point: of four stripes half as many points would see two
                t = np.mean([np.asarray(f(np.clip(a + i / 3 / nu, 0, 1), np.clip(b + j / 3 / nv, 0, 1)), float) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
            kw["tint"] = np.concatenate([t, t]) if thick > 0 else t
        G = P.reshape(nv + 1, nu + 1, 3)
        uv01 = bool(mat.label or mat.layer in ("leaf", "blade", "rug")) if uv01 is None else uv01
        if uvfn:
            C = np.stack(uvfn(u, v), -1)
        elif uv01:
            C = np.stack([u, v], -1)
        else:
            lu = np.linalg.norm(np.diff(G, axis=1), axis=2)
            lv = np.linalg.norm(np.diff(G, axis=0), axis=2)
            C = np.stack([np.pad(np.cumsum(lu, 1), ((0, 0), (1, 0))) if not closed_u else u * lu.sum(1).max(),
                          np.pad(np.cumsum(lv, 0), ((1, 0), (0, 0)))], -1)
            C[..., 0] -= C[:, nu // 2, :1]
        i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
        a = (i * (nu + 1) + j).ravel()
        F = np.stack([a, a + 1, a + nu + 2, a + nu + 1], -1)
        if keep is not None:
            F = F[keep(((j + .5) / nu).ravel(), ((i + .5) / nv).ravel())]
        C = C.reshape(-1, 2)
        if closed_u:
            W = np.arange(len(P)).reshape(nv + 1, nu + 1)
            W[:, -1] = W[:, 0]
            wrap = W.ravel()
        else:
            wrap = np.arange(len(P))
        if thick <= 0:
            s.add(P, wrap[F], mat, C[F].reshape(-1, 2), sharp=min(180.0, sharp if solid else 180.0), detail=detail, solid=solid, **kw)
            return
        nn = np.zeros_like(P)
        for t in (F[:, [0, 1, 2]], F[:, [0, 2, 3]]):
            q = face_normals(P, t)
            for c in range(3):
                np.add.at(nn, wrap[t[:, c]], q)
        nn = nn[wrap]
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        n = len(P)
        V = np.concatenate([P + nn * thick / 2, P - nn * thick / 2])
        F1 = wrap[F]
        e = np.concatenate([F1[:, [k, (k + 1) % 4]] for k in range(4)])
        ec = np.concatenate([F[:, [k, (k + 1) % 4]] for k in range(4)])
        ky = np.sort(e, 1)
        _, inv, cnt = np.unique(ky, axis=0, return_inverse=True, return_counts=True)
        rim = cnt[inv.ravel()] == 1
        er, ec = e[rim], ec[rim]
        side = np.stack([er[:, 1], er[:, 0], er[:, 0] + n, er[:, 1] + n], -1)
        cu = C[ec]
        su = np.stack([cu[:, 1], cu[:, 0], cu[:, 0] + thick, cu[:, 1] + thick], 1)
        s.add(V, np.concatenate([F1, F1[:, ::-1] + n, side]), mat, np.concatenate([C[F].reshape(-1, 2), C[F[:, ::-1]].reshape(-1, 2), su.reshape(-1, 2)]),
              sharp=min(sharp, 60.0), detail=detail, solid=False, **kw)

    def pillow(s, c, size, mat, r=.06, n=(8, 6, 3), puff=.0, noise=0.0, **kw):
        """stuffed box: rounded edges, faces puffed outward; cushions, mattresses, sacks"""
        h = np.asarray(size, float) / 2
        r = min(r, *(h * .98))
        if s.lod:
            n = [max(2, int(a * .5)) for a in n]
        rows = 2 if s.lod == 0 else 1
        lines = []
        for a in range(3):
            q = np.sin(np.linspace(0, 1, rows + 1)[1:] * math.pi / 2)
            m = np.linspace(-(h[a] - r), h[a] - r, n[a] + 1) if h[a] > r * 1.02 else np.array([0.0])
            lines.append(np.concatenate([-(h[a] - r) - q[::-1] * r, m, h[a] - r + q * r]))
        V, F = [], []
        at = 0
        for a in range(3):
            p, q = (a + 1) % 3, (a + 2) % 3
            for sg in (-1, 1):
                U, W = np.meshgrid(lines[p], lines[q], indexing="ij")
                X = np.zeros((U.size, 3))
                X[:, p], X[:, q], X[:, a] = U.ravel(), W.ravel(), sg * h[a]
                m, w = U.shape
                i, j = np.meshgrid(np.arange(m - 1), np.arange(w - 1), indexing="ij")
                k = at + (i * w + j).ravel()
                f = np.stack([k, k + w, k + w + 1, k + 1], -1)
                F.append(f if sg > 0 else f[:, ::-1])
                V.append(X)
                at += len(X)
        V, F = np.concatenate(V), np.concatenate(F)
        V, F = _weld(V, [list(f) for f in F], 1e-6)
        I = np.clip(V, -(h - r), h - r)
        d = V - I
        V = I + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * r
        flat = np.linalg.norm(d, axis=1) < 1e-9
        V[flat] = I[flat]
        if puff:
            t = int(np.argmin(h))
            k = np.prod(np.delete(np.clip(1 - (V / h) ** 2, 0, 1), t, 1), 1)
            V[:, t] += np.sign(V[:, t]) * puff * np.sqrt(k) * (np.abs(V[:, t]) > h[t] * .5)
        if noise:
            V = V + vnoise3(V, max(.05, h.max() * .5), s.seed % 9973, 2) * noise
        s.add(V + np.asarray(c, float), F, mat, sharp=75.0, **kw)

    def beam(s, a, b, w, t, mat, up=(0, 0, 1), bev=.002, **kw):
        """a bar from a to b, w wide across `up` and t thick along it"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        l = np.linalg.norm(b - a)
        z = (b - a) / l
        y = np.asarray(up, float)
        if abs(y @ z) > .98 * np.linalg.norm(y):
            y = np.array([0, 1.0, 0])
        y = y - z * (y @ z)
        y /= np.linalg.norm(y)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(y, z), y, z, (a + b) / 2
        with s.frame(m):
            s.box((0, 0, 0), (w, t, l), mat, bev, grain=2, **kw)

    # -------------- printed things
    def solids(s):
        """everything closed that is built so far: points, normals, triangles"""
        V, N, T, o = [], [], [], 0
        for p in s.parts:
            if p["mat"].cut or p.get("thin"):
                continue
            v = np.zeros_like(p["V"])
            f = face_normals(p["V"], p["T"])
            for c in range(3):
                np.add.at(v, p["T"][:, c], f)
            V.append(p["V"]), N.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)), T.append(p["T"] + o)
            o += len(p["V"])
        return (np.concatenate(V), np.concatenate(N), np.concatenate(T)) if V else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), int))

    def decal(s, label, p, n, up=(0, 0, 1), w=None, h=None, rot=0.0, nu=1, nv=1, off=.0004, reach=.05, mat=None, detail=False, tint="#ffffff", rough=.6, wear=.12, dirt=.3,
              layer=None, curl=0.0, flat=False):
        """lay a printed thing (or, with `layer`, a patch of a surface) onto what is already built: it takes over the triangles below it, cut to
        its outline. p, n, up in the current frame. Where nothing is below (or flat=True) it is a sheet of nu x nv cells; curl lifts its ends."""
        info = LABELS.get(label, {}) if label else {}
        w = w or info["m"][0]
        h = h or w * (info["m"][1] / info["m"][0] if info else 1)
        m = mat or (Mat(label=label, tint=tint, rough=rough, wear=wear, dirt=dirt, var=.02) if label else Mat(layer, tint, rough, wear=wear, dirt=dirt))
        n = np.asarray(n, float) / np.linalg.norm(n)
        up = np.asarray(up, float)
        if abs(up @ n) > .95 * np.linalg.norm(up):
            up = np.array([0, 1.0, 0])
        up = up - n * (up @ n)
        up /= np.linalg.norm(up)
        a = math.radians(rot)
        side = np.cross(up, n)
        up, side = up * math.cos(a) - side * math.sin(a), side * math.cos(a) + up * math.sin(a)
        if s.lod:
            nu, nv, off = max(1, nu // 2), max(1, nv // 2), max(off * 6, .003)
        P = np.asarray(p, float)
        e = 1e-3
        O, X, Y, Z = s.place(np.stack([P, P + side * e, P + up * e, P + n * e]))
        X, Y, Z = ((q - O) / np.linalg.norm(q - O) for q in (X, Y, Z))
        g = np.array([(a, b) for a in (-.5, -.25, 0, .25, .5) for b in (-.5, -.25, 0, .25, .5)])
        Q = O + g[:, :1] * w * X + g[:, 1:] * h * Y
        below = 0
        for o_, x_, y_, z_, w_, h_, l_ in s.sheets:
            D = Q - o_
            if z_ @ Z > .9 and ((np.abs(D @ x_) < w_ / 2) & (np.abs(D @ y_) < h_ / 2) & (np.abs(D @ z_) < .02)).any():
                below = max(below, l_ + 1)
        s.sheets.append((O, X, Y, Z, w, h, below))
        off += min(below, 8) * (.0003 if not s.lod else .001)
        ops, s.ops = s.ops, []
        V, N, T = s.solids() if not flat else (np.zeros((0, 3)),) * 3
        pts, uvs, faces = [], [], []
        if len(T):
            L = np.stack([(V - O) @ X / w + .5, (V - O) @ Y / h + .5, (V - O) @ Z], -1)
            q = L[T]
            fn = face_normals(V, T)
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)
            c = np.nonzero((fn @ Z > .2) & (q[..., 0].max(1) > 0) & (q[..., 0].min(1) < 1) & (q[..., 1].max(1) > 0) & (q[..., 1].min(1) < 1) & (np.abs(q[..., 2]).min(1) < reach))[0]
            tree = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(int(i) for i in t) for t in T]) if len(c) else None
            for t in c:
                poly = [(L[i], V[i] + N[i] * 0, N[i]) for i in T[t]]
                poly = [np.concatenate([l, v, nn]) for l, v, nn in poly]
                for ax, lim, sg in ((0, 0, 1), (0, 1, -1), (1, 0, 1), (1, 1, -1)):
                    out = []
                    for i in range(len(poly)):
                        A, B = poly[i], poly[(i + 1) % len(poly)]
                        da, db = (A[ax] - lim) * sg, (B[ax] - lim) * sg
                        if da >= 0:
                            out.append(A)
                        if da * db < 0:
                            out.append(A + (B - A) * (da / (da - db)))
                    poly = out
                    if not poly:
                        break
                if len(poly) < 3:
                    continue
                poly = np.array(poly)
                mid = poly[:, 3:6].mean(0)
                if tree.ray_cast(Vector(mid + Z * 2e-3), Vector(Z), reach)[0] is not None:
                    continue
                k = len(pts)
                nn = poly[:, 6:9] / np.linalg.norm(poly[:, 6:9], axis=1, keepdims=True)
                nn = nn * .5 + Z * .5
                pts += list(poly[:, 3:6] + nn / np.linalg.norm(nn, axis=1, keepdims=True) * off)
                uvs += [poly[i, :2] for i in range(len(poly))]
                faces.append(list(range(k, k + len(poly))))
        if faces:
            pts, uvs = np.array(pts), np.clip(np.array(uvs), 0, 1)
            C = np.concatenate([uvs[f] for f in faces])
            pts, faces = _weld(pts, faces, 2e-5)
            s.add(pts, faces, m, C if label else C * [w, h], sharp=70, detail=detail, solid=False)
        elif label and label.startswith("splat_") and not (nu > 1 or curl):
            s._blot(O, X, Y, Z, w, h, int(label[6:]), Mat("ceramic", tint, rough, wear=0, dirt=dirt), detail)
        else:
            u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
            u, v = u.ravel(), v.ravel()
            W = O + ((u - .5) * w)[:, None] * X + ((v - .5) * h)[:, None] * Y + (off + curl * (np.abs(u - .5) * 2) ** 2 + curl * .5 * (np.abs(v - .5) * 2) ** 2)[:, None] * Z
            i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
            k = (i * (nu + 1) + j).ravel()
            F = np.stack([k, k + 1, k + nu + 2, k + nu + 1], -1)
            C = np.stack([u, v], -1) * (1 if label else [w, h])
            s.add(W, F, m, C[F].reshape(-1, 2), sharp=70, detail=detail, solid=False)
        s.ops = ops
        if s.parts:
            s.parts[-1]["thin"] = True

    def _blot(s, O, X, Y, Z, w, h, n, mat, detail):
        """something spilt on the ground, as a skin of its own: a sheet with a picture on it throws the shadow of the whole sheet"""
        g, big = np.random.default_rng((n, 7)), w > .14
        drops = [(0.0, 0.0, 1.0)] + [(1.02 * math.cos(a) * q, 1.02 * math.sin(a) * q, r) for a, q, r in zip(g.uniform(0, TAU, 5), g.uniform(.82, .98, 5), g.uniform(.05, .14, 5))][:5 if big and not s.lod else 0]
        for j, (cx, cy, r) in enumerate(drops):
            m = (32 if big else 12) // (2 if s.lod else 1) if j == 0 else 7
            a = np.linspace(0, TAU, m, endpoint=False)
            q = r * (.62 + .13 * np.sin(2 * a + g.uniform(0, 6)) + .10 * np.sin(3 * a + g.uniform(0, 6)) + .07 * np.sin(5 * a + g.uniform(0, 6)) * (m > 14)) if j == 0 else np.full(m, r)
            x, y = np.r_[q, q * .82, 0] * np.r_[np.cos(a), np.cos(a), 0] + cx, np.r_[q, q * .82, 0] * np.r_[np.sin(a), np.sin(a), 0] + cy
            z = np.r_[np.full(m, .0004), np.full(m, .0022), .0024] + (.002 if s.lod else 0)
            i = np.arange(m)
            k = (i + 1) % m
            F = [[b, c, c + m, b + m] for b, c in zip(i, k)] + [[b + m, c + m, 2 * m] for b, c in zip(i, k)]
            uv = np.column_stack([x * w / 2, y * h / 2])
            s.add(O + (x * w / 2)[:, None] * X + (y * h / 2)[:, None] * Y + z[:, None] * Z, F, mat, np.concatenate([uv[f] for f in F]), sharp=85, detail=detail, solid=False)

    def tape(s, path, normals, width, mat, off=.0006, detail=False, uv01=False, conform=True):
        """a strip along a path of points with the surface normal at each; conform lifts it onto what is below, bridging gaps"""
        P, N = s.place(path), np.asarray(normals, float)
        N = s.place(np.asarray(path, float) + N * 1e-3) - P
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        T = np.gradient(P, axis=0)
        B = np.cross(N, T)
        B /= np.linalg.norm(B, axis=1, keepdims=True)
        o = off * (4 if s.lod else 1)
        ops, s.ops = s.ops, []
        if conform:
            V, _, F = s.solids()
            if len(F):
                tree = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(int(i) for i in t) for t in F])
                for i in range(len(P)):
                    z = [h[3] for h in (tree.ray_cast(Vector(P[i] + N[i] * .04 + B[i] * width * q), Vector(-N[i]), .07) for q in (-.48, 0, .48)) if h[0] is not None]
                    if z:
                        P[i] = P[i] + N[i] * (.04 - min(z))
        V = np.concatenate([P + N * o - B * width / 2, P + N * o + B * width / 2])
        n = len(P)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        F = np.array([[i, i + n, i + n + 1, i + 1] for i in range(n - 1)])
        l = L / L[-1] if uv01 else L
        C = np.concatenate([np.column_stack([l, np.zeros(n)]), np.column_stack([l, np.full(n, 1.0 if uv01 else width)])])
        i = n // 2 - 1
        if (face_normals(V, F[i:i + 1, :3])[0] @ N[i]) < 0:
            F = F[:, ::-1]
        s.add(V, F, mat, C[F].reshape(-1, 2), solid=False, detail=detail, sharp=70)
        s.parts and s.parts[-1].update(thin=True)
        s.ops = ops

    def wrap(s, label, r, z0, z1, seg=20, a0=0.0, a1=360.0, c=(0, 0), off=.0004, r1=None, rough=.45, tint="#ffffff", wear=.25, dirt=.3, metal=0, mat=None, **kw):
        """a label round a can, cup or bottle, readable from outside"""
        m = mat or Mat(label=label, rough=rough, tint=tint, wear=wear, dirt=dirt, metal=metal)
        r1 = r if r1 is None else r1
        o = off * (3 if s.lod else 1)
        seg = s.seg(seg, 6)
        t = np.radians(np.linspace(a0, a1, seg + 1))
        V = np.concatenate([np.column_stack([c[0] + (q + o) * np.cos(t), c[1] + (q + o) * np.sin(t), np.full(seg + 1, z)]) for q, z in ((r, z0), (r1, z1))])
        F = np.array([[i, i + 1, i + seg + 2, i + seg + 1] for i in range(seg)])
        C = np.concatenate([np.column_stack([np.linspace(0, 1, seg + 1), np.full(seg + 1, v)]) for v in (0, 1)])
        s.add(V, F, m, C[F].reshape(-1, 2), solid=False, sharp=60, **kw)
        if s.parts:
            s.parts[-1]["thin"] = True

    # -------------- soft things
    def cloth(s, key, V, F, pin=(), collide=(), frames=60, mass=.3, tension=15.0, bend=.5, pressure=0.0, thickness=.004, ground=True, self_collide=True,
              shrink=0.0, gravity=1.0, volume=None, damping=5.0):
        """let a sheet or a bag fall: returns the points at rest. `collide` = [(V, F)], in the frame the recipe works in. Cached for the LODs."""
        if key in s.cache:
            return s.cache[key]
        sc = bpy.context.scene
        sc.gravity = (0, 0, -9.81 * gravity)
        made = []

        def obj(name, V, F):
            me = bpy.data.meshes.new(name)
            me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(int(i) for i in f) for f in F])
            me.update()
            o = bpy.data.objects.new(name, me)
            sc.collection.objects.link(o)
            made.append(o)
            return o
        for i, (cv, cf) in enumerate(collide):
            c = obj(f"c{i}", cv, cf)
            c.modifiers.new("col", "COLLISION")
            c.collision.thickness_outer = .004
            c.collision.cloth_friction = 12
        if ground:
            g = obj("g", [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)], [(0, 1, 2, 3)])
            g.modifiers.new("col", "COLLISION")
            g.collision.thickness_outer = .003
            g.collision.cloth_friction = 25
        o = obj("cloth", V, F)
        md = o.modifiers.new("cloth", "CLOTH")
        st = md.settings
        st.quality, st.mass = 6, mass
        st.tension_stiffness = st.compression_stiffness = tension
        st.shear_stiffness, st.bending_stiffness = tension * .5, bend
        st.tension_damping = st.compression_damping = st.shear_damping = damping
        st.air_damping = 2
        st.shrink_min = shrink
        if pressure:
            st.use_pressure, st.uniform_pressure_force = True, pressure
            if volume:
                st.use_pressure_volume, st.target_volume = True, volume
        if len(pin):
            vg = o.vertex_groups.new(name="pin")
            vg.add([int(i) for i in pin], 1.0, "REPLACE")
            st.vertex_group_mass = "pin"
        md.collision_settings.distance_min = thickness
        md.collision_settings.use_self_collision = self_collide
        md.collision_settings.self_distance_min = thickness
        md.point_cache.frame_start, md.point_cache.frame_end = 1, frames + 2
        for f in range(1, frames + 1):
            sc.frame_set(f)
        me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        P = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", P)
        for q in made:
            d = q.data
            bpy.data.objects.remove(q)
            bpy.data.meshes.remove(d)
        sc.frame_set(1)
        s.cache[key] = P.reshape(-1, 3).astype(float)
        return s.cache[key]

    def soft(s, V, F, mat, uv=None, target=None, thick=0.0, **kw):
        """add a simulated mesh, thinned out to `target` triangles (a fifth of that far away)"""
        F = np.asarray(F)
        n = len(F) * (F.shape[1] - 2)
        want = (target or n) * (.2 if s.lod else 1)
        if want < n * .95:
            V, F, uv = _decimate(V, F, uv, want / n)
        s.add(V, F, mat, uv, sharp=180 if mat.cut else 80, solid=not mat.cut, **kw)

    # ------------------------------------------------------------------ everything together
    def stand(s):
        """how far everything moves so that it stands on its origin; the coarse forms stand exactly where the fine one stands"""
        parts = s.parts
        lo = np.min([p["V"][p["T"]].min((0, 1)) for p in parts], 0)
        hi = np.max([p["V"][p["T"]].max((0, 1)) for p in parts], 0)
        shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2] if s.ground and not s.flat else 0.0]) if s.centre else np.zeros(3)
        if s.centre is not True and s.centre:
            shift[:2] = -np.asarray(s.centre)[:2]
        return s.cache.setdefault("shift", shift)

    def finish(s, budget=6000, form=0):
        """-> [(material, arrays)]: position, normal, uv, itint, isurf, index in the game's frame"""
        parts, shift = s.parts, s.stand()
        for p in parts:
            p["V"] = p["V"] + shift
        touches = [(c + shift, r, a, d) for c, r, a, d in s.touches]
        _face_out(parts, s.ground, s.wall, s.seed)
        total = sum(len(p["T"]) for p in parts)
        if form:
            parts = _coarser(parts, budget, s, form)
            _face_out(parts, s.ground, s.wall, s.seed)          # what is taken off and drawn together leaves open pieces
        elif total > (most := budget * (1.6 if budget <= 9000 else 1.3)):      # what is only a little over it stays whole: to save the rest the pots, posts and plinths would lose their roundness
            _thin(parts, most / total)
        _backs(parts, s.ground, s.wall, form)
        occ = _occlusion(parts, 40 if s.lod == 0 else 24, s.seed, s.ground, s.wall, s.lod > 0)
        out = {}
        airy = getattr(s, "airy", 0)      # cards count as closed sheets when the light is measured; where they stand so close that this makes them black, a recipe gives some of it back
        for p, ao in zip(parts, occ):
            m, V, T = p["mat"], p["V"], p["T"]
            if airy and p["out"] is not None and _leafy(p):
                ao = airy + (1 - airy) * ao
            nr = _smooth(V, T, p["sharp"])
            if p["out"] is not None:
                nr = nr * (1 - p["amount"]) + p["out"][T] * p["amount"]
                nr /= np.maximum(np.linalg.norm(nr, axis=2, keepdims=True), 1e-9)
            edge = _edges(V, T)
            vn = np.zeros_like(V)
            fn = face_normals(V, T)
            for c in range(3):
                np.add.at(vn, T[:, c], fn)
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
            sd = p["seed"] % 100003
            big, small = vnoise(V, .18, sd, 3), vnoise(V, .05, sd + 5, 2)
            z = np.maximum(V[:, 2], 0) if s.ground and not s.flat else np.full(len(V), 1.0 if s.wall else .06)
            dirt = m.dirt * (.75 * np.exp(-z / .05) + .55 * (1 - ao) ** 1.5 + m.dust * np.clip(vn[:, 2], 0, 1) + .12) * (.45 + 1.1 * big)
            wear = m.wear * edge * np.clip(small * 1.9 - .35, 0, 1.2) * (1 if not s.lod else .32)       # a coarse box has points at its edges only: with all their wear its whole face would lose its paint
            if m.layer in SAME_INSIDE and not m.label:
                wear = wear * np.clip(m.tint @ (.2126, .7152, .0722) / .18, .1, 1)
            for c, r, a, soil in touches:
                q = np.clip(1.3 * (1 - np.linalg.norm(V - c, axis=1) / r), 0, 1) * a * (.5 + small)
                if soil:
                    dirt = dirt + q
                else:
                    wear = wear + q * m.wear
            if s.ground and not s.flat:  # where it stands on the ground it is dirty, not worn
                wear = wear * np.clip(V[:, 2] / .07, 0, 1)
            dirt, wear = np.clip(dirt, 0, 1), np.clip(wear, 0, 1)
            sgn = np.where(wear > .08, -wear * 128, dirt * 127)
            tint = m.tint if p["tint"] is None else lin(p["tint"])
            tint = tint * (1 + m.var * .8 * p["jit"][0]) * (1 + m.var * .35 * p["jit"])
            col = tint * (1 + m.var * 2.2 * (big - .5))[:, None]
            if m.fade:
                f = (m.fade * np.clip(.4 + .6 * vn[:, 2], 0, 1) * (.6 + .8 * big))[:, None]
                g = col.mean(1, keepdims=True)
                col = col * (1 - f) + (g * .5 + col * .5 + .06) * 1.15 * f
            a = np.column_stack([enc(col), ao])
            layer = 255 - LABELS[m.label].get("sheet", 0) if m.label else LAYER[m.layer]
            q = np.column_stack([np.full(len(V), layer / 255), np.full(len(V), (2 if m.label.startswith("far_") else 1) / 15 if m.label and p["out"] is not None and _leafy(p) else m.metal),      # a fifteenth of metal on a label: a twig on a round bush (items.ts)
                                  np.full(len(V), m.rough), (128 + sgn) / 255])
            n = nr.reshape(-1, 3)
            i = T.reshape(-1)
            n = np.where(np.linalg.norm(n, axis=1, keepdims=True) < .5, vn[i] + (np.linalg.norm(vn[i], axis=1, keepdims=True) < .5) * np.array([0, 0, 1.0]), n)
            back = np.repeat(p["back"], 3) if "back" in p else np.zeros(len(i), bool)
            for on, name in ((~back, "glow" if m.glow else "item_cut" if m.cut else "item"), (back, "item_cut")):      # item_cut is drawn from both sides
                if not on.any():
                    continue
                o, j = out.setdefault(name, dict(position=[], normal=[], uv=[], itint=[], isurf=[])), i[on]
                o["position"].append(np.column_stack([-V[j, 0], V[j, 2], -V[j, 1]]))
                o["normal"].append(np.column_stack([-n[on, 0], n[on, 2], -n[on, 1]]))
                o["uv"].append(p["uv"].reshape(-1, 2)[on])
                o["itint"].append(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)[j])
                o["isurf"].append(np.rint(np.clip(q, 0, 1) * 255).astype(np.uint8)[j])
        res = []
        for name in sorted(out):
            a = {k: np.concatenate(v) for k, v in out[name].items()}
            a["normal"] = np.clip(np.rint(a["normal"] * 127), -127, 127).astype(np.int8)
            key = np.concatenate([np.rint(a["position"] * 2e4).astype(np.int64), a["normal"], np.rint(a["uv"] * 2e4).astype(np.int64), a["itint"], a["isurf"]], 1)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            order = np.argsort(first)
            rank = np.empty(len(order), int)
            rank[order] = np.arange(len(order))
            idx = rank[inv.ravel()].reshape(-1, 3)
            idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])]
            f = first[order]
            res.append((name, {"position": a["position"][f].astype(np.float32), "normal": a["normal"][f], "uv": a["uv"][f].astype(np.float32),
                               "itint": a["itint"][f], "isurf": a["isurf"][f], "index": idx.astype(np.uint32)}))
        return res


# ------------------------------------------------------------------ mesh work
def _triangulate(V, L, st, tot):
    """-> triangles as vertex ids, and as positions in L (for the uvs)"""
    out = []
    q = st[tot == 3]
    if len(q):
        out.append(np.stack([q, q + 1, q + 2], -1))
    q = st[tot == 4]
    if len(q):
        A = [V[L[q + i]] for i in range(4)]
        d = np.linalg.norm(A[0] - A[2], axis=1) <= np.linalg.norm(A[1] - A[3], axis=1) + 1e-9
        a, b = q[d], q[~d]
        out += [np.stack([a, a + 1, a + 2], -1), np.stack([a, a + 2, a + 3], -1), np.stack([b, b + 1, b + 3], -1), np.stack([b + 1, b + 2, b + 3], -1)]
    for i in np.nonzero(tot > 4)[0]:
        ring = [Vector(V[L[st[i] + j]]) for j in range(tot[i])]
        n = sum((ring[j].cross(ring[(j + 1) % len(ring)]) for j in range(len(ring))), Vector())
        t = np.array(tessellate_polygon([ring]), int).reshape(-1, 3)
        if len(t):
            fn = face_normals(np.array(ring), t) @ np.array(n)
            t = np.where((fn >= 0)[:, None], t, t[:, ::-1])
            out.append(st[i] + t)
    Tl = np.concatenate(out)
    T = L[Tl]
    ok = np.linalg.norm(face_normals(V, T), axis=1) > 1e-12
    return T[ok], Tl[ok]


def _weld(V, F, eps=1e-6):
    _, first, inv = np.unique(np.rint(V / max(eps, 1e-6)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return V[first].copy(), [list(inv[np.asarray(f, int)]) for f in F]


def corners(r, lod):
    """how many corners a ring of radius r needs in a coarse form so that its edge stays within half a pixel"""
    return min(24, math.ceil(math.pi / math.acos(1 - min(.3, (.005, .02)[lod - 1] / r))))


def _rdp(P, eps, closed):
    """indices that keep a path within eps"""
    if closed:
        return np.unique(np.linspace(0, len(P) - 1, max(6, len(P) // 2)).astype(int))
    keep = {0, len(P) - 1}
    todo = [(0, len(P) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = P[b] - P[a]
        l = np.linalg.norm(d)
        q = P[a + 1:b] - P[a]
        e = np.linalg.norm(np.cross(q, d / l), axis=1) if l > 1e-9 else np.linalg.norm(q, axis=1)
        i = int(np.argmax(e))
        if e[i] > eps:
            keep.add(a + 1 + i)
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return np.array(sorted(keep))


def _smooth(V, T, sharp):
    """corner normals: faces round a vertex within `sharp` degrees, weighted by area, so that flat sides stay flat beside a bevel"""
    fn = face_normals(V, T)
    area = np.linalg.norm(fn, axis=1)
    fu = fn / np.maximum(area[:, None], 1e-15)
    corner = T.reshape(-1)
    face = np.repeat(np.arange(len(T)), 3)
    o = np.argsort(corner, kind="stable")
    cv, cf = corner[o], face[o]
    start = np.searchsorted(cv, np.arange(len(V)))
    cnt = np.bincount(cv, minlength=len(V))
    rep = cnt[cv]
    i = np.repeat(np.arange(len(cv)), rep)
    j = start[cv[i]] + (np.arange(len(i)) - np.repeat(np.cumsum(rep) - rep, rep))
    ok = (fu[cf[i]] * fu[cf[j]]).sum(1) >= math.cos(math.radians(min(sharp, 179.9))) - 1e-6
    acc = np.zeros((len(cv), 3))
    for c in range(3):
        acc[:, c] = np.bincount(i[ok], fn[cf[j[ok]], c], len(cv))
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-15)
    out = np.empty_like(acc)
    out[o] = acc
    return out.reshape(-1, 3, 3)


def _edges(V, T):
    """0..1 per vertex: how much of an outer edge it lies on (radius under about 1 cm)"""
    fn = face_normals(V, T)
    area = np.linalg.norm(fn, axis=1)
    fu = fn / np.maximum(area[:, None], 1e-15)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    f = np.tile(np.arange(len(T)), 3)
    es = np.sort(e, 1)
    key = es[:, 0].astype(np.int64) * len(V) + es[:, 1]
    o = np.argsort(key, kind="stable")
    key, f, es = key[o], f[o], es[o]
    two = np.nonzero((key[:-1] == key[1:]))[0]
    a, b, ed = f[two], f[two + 1], es[two]
    ln = np.maximum(np.linalg.norm(V[ed[:, 0]] - V[ed[:, 1]], axis=1), 1e-9)
    c = np.clip((fu[a] * fu[b]).sum(1), -1, 1)
    ang = np.arccos(c)
    convex = ((V[T[b]].mean(1) - V[T[a]].mean(1)) * fu[a]).sum(1) < 0
    width = np.minimum(area[a], area[b]) / ln
    k = np.where(convex, np.where(ang > 1.0, 1.0, np.clip((ang / np.maximum(width, 1e-5) - 30) / 90, 0, 1) * np.clip(ang / .35, 0, 1)), 0)
    v = np.zeros(len(V))
    np.maximum.at(v, ed[:, 0], k)
    np.maximum.at(v, ed[:, 1], k)
    return v


def _occlusion(parts, rays, seed, ground, wall=False, coarse=False):
    """how much of the sky each point sees. coarse: a side with four corners, each in a joint, would be black all over; there the middles of the faces count for more than the corners"""
    V, T, o = [], [], 0
    for p in parts:
        if p.get("coat"):      # hair lies on a skin and has its light
            continue
        V.append(p["V"])
        T.append(p["T"] + o)
        o += len(p["V"])
    A, B = np.concatenate(V), np.concatenate(T)
    lo, hi = A.min(0) - 3, A.max(0) + 3
    P, F = [tuple(v) for v in A], [tuple(int(i) for i in t) for t in B]
    if ground:
        n = len(P)
        P += [(lo[0], lo[1], -.002), (hi[0], lo[1], -.002), (hi[0], hi[1], -.002), (lo[0], hi[1], -.002)]
        F += [(n, n + 1, n + 2, n + 3)]
    if wall:
        n = len(P)
        P += [(lo[0], .002, lo[2]), (hi[0], .002, lo[2]), (hi[0], .002, hi[2]), (lo[0], .002, hi[2])]
        F += [(n, n + 1, n + 2, n + 3)]
    tree = BVHTree.FromPolygons(P, F)
    nf = len(B)
    r = np.random.default_rng(seed)
    k = np.arange(rays) + .5
    ph = k * 2.399963
    ct = np.sqrt(1 - k / rays)
    hemi = np.column_stack([np.cos(ph) * np.sqrt(1 - ct ** 2), np.sin(ph) * np.sqrt(1 - ct ** 2), ct])
    out = []
    cast = tree.ray_cast
    for p in parts:
        W, t = p["V"], p["T"]
        vn = np.zeros_like(W)
        fn = face_normals(W, t)
        for c in range(3):
            np.add.at(vn, t[:, c], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        if p.get("coat"):
            W, vn = W + p["out"] * .008, p["out"]
        elif p["mat"].cut:
            vn = np.where(vn[:, 2:3] < 0, -vn, vn)
        corners = len(W)
        if mids := coarse and not p.get("coat") and not p["mat"].cut:
            big = np.linalg.norm(fn, axis=1)
            W, vn = np.concatenate([W, W[t].mean(1)]), np.concatenate([vn, fn / np.maximum(big[:, None], 1e-15)])
        ref = np.where(np.abs(vn[:, 2:3]) < .9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        x = np.cross(ref, vn)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        y = np.cross(vn, x)
        a = np.full(len(W), np.nan)
        turn = r.uniform(0, TAU, len(W))
        for i in range(len(W)):
            c, q = math.cos(turn[i]), math.sin(turn[i])
            D = (hemi[:, :1] * c - hemi[:, 1:2] * q) * x[i] + (hemi[:, :1] * q + hemi[:, 1:2] * c) * y[i] + hemi[:, 2:] * vn[i]
            org = Vector(W[i] + vn[i] * .0025)
            s, bad = 0.0, 0
            for d in D:
                hit = cast(org, Vector(d), 1.2)
                if hit[0] is None:
                    s += 1
                elif hit[2] < nf and hit[1].dot(Vector(d)) > 0 and not p["mat"].cut:
                    bad += 1  # the back of a face: this point is buried in another part
                else:
                    s += min(1.0, (hit[3] / 1.2) ** .8)
            if bad < rays * .4:
                a[i] = s / max(1, rays - bad)
        if mids:
            a, f = a[:corners], a[corners:]
            w = np.where(np.isnan(f), 0, big)
            m = np.bincount(t.ravel(), np.repeat(w * np.nan_to_num(f), 3), corners) / np.maximum(np.bincount(t.ravel(), np.repeat(w, 3), corners), 1e-15)
            some = np.bincount(t.ravel(), np.repeat(w, 3), corners) > 1e-12
            a = np.where(some, np.where(np.isnan(a), m, .35 * a + .65 * m), a)
        if np.isnan(a).any():  # buried points take the value of their neighbours, so that no dark smear runs out of a joint
            e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
            e = np.concatenate([e, e[:, ::-1]])
            for _ in range(4):
                m = np.isnan(a)
                if not m.any():
                    break
                g = ~np.isnan(a[e[:, 1]]) & m[e[:, 0]]
                sm, ct_ = np.bincount(e[g, 0], a[e[g, 1]], len(a)), np.bincount(e[g, 0], minlength=len(a))
                a = np.where(m & (ct_ > 0), sm / np.maximum(ct_, 1) * .8, a)
            a = np.nan_to_num(a, nan=.4)
        out.append(np.clip(a, .06, 1))
    return out


def _decimate(V, F, uv, ratio):
    me = bpy.data.meshes.new("d")
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(int(i) for i in f) for f in F])
    if uv is not None:
        l = me.uv_layers.new(name="u")
        l.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    o = bpy.data.objects.new("d", me)
    bpy.context.scene.collection.objects.link(o)
    md = o.modifiers.new("d", "DECIMATE")
    md.ratio = ratio
    md.use_collapse_triangulate = True
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    P = np.empty(len(e.vertices) * 3, np.float32)
    e.vertices.foreach_get("co", P)
    e.calc_loop_triangles()
    T = np.empty(len(e.loop_triangles) * 3, np.int32)
    e.loop_triangles.foreach_get("vertices", T)
    Tl = np.empty(len(e.loop_triangles) * 3, np.int32)
    e.loop_triangles.foreach_get("loops", Tl)
    C = None
    if uv is not None:
        q = np.empty(len(e.loops) * 2, np.float32)
        e.uv_layers[0].data.foreach_get("uv", q)
        C = q.reshape(-1, 2)[Tl]
    o.to_mesh_clear()
    bpy.data.objects.remove(o)
    bpy.data.meshes.remove(me)
    P, T = P.reshape(-1, 3).astype(float), T.reshape(-1, 3)
    ok = np.isfinite(P).all(1)
    if not ok.all():        # it can put a point nowhere
        t = ok[T].all(1)
        T, P[~ok] = T[t], 0
        C = None if C is None else C.reshape(-1, 3, 2)[t].reshape(-1, 2)
    return P, T, C


def _simpler(V, T, C, to, tol=.09, most=.03):
    """a piece with about `to` triangles, or more when it would lose its shape: no point may end further from the new surface than tol of its size, and never further than `most` (three pixels where the form comes in)"""
    far = min(most, tol * np.linalg.norm(np.ptp(V[T].reshape(-1, 3), axis=0)))
    lo, hi, n = V.min(0), V.max(0), len(T)
    pick, was = V[np.unique(T)][::max(1, len(V) // 150)], None
    while to < n * .9:
        P, F, c = _decimate(V, T, C.reshape(-1, 2), to / n)
        if len(F) >= 2:
            P = np.clip(P, lo, hi)
            near = BVHTree.FromPolygons([tuple(v) for v in P], [tuple(int(i) for i in t) for t in F]).find_nearest
            if max((near(Vector(v))[3] or 0) for v in pick) <= far:
                if was is None:
                    was = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(int(i) for i in t) for t in T]).find_nearest
                E = P[F]
                if max((was(Vector(v))[3] or 0) for v in np.concatenate([E.mean(1), (E + E[:, [1, 2, 0]]).reshape(-1, 3) / 2])) <= 1.5 * far:      # and nothing new where there was nothing: the handle of a basket became its lid
                    return P, F, c.reshape(-1, 3, 2)
        to = to * 1.35 + 1
    return V, T, C


def _lattice(parts, want):
    """what still has too many triangles (crates of wire, lattice masts, open baskets) melts: points that are close together become one"""
    free = [p for p in parts if not p["mat"].label and not _leafy(p) and not p.get("text")]
    room = max(want - sum(len(p["T"]) for p in parts if not p.get("text")) + sum(len(p["T"]) for p in free), want * .3)
    A = np.concatenate([p["V"] for p in free])
    lo = A.min(0)
    res, n = [], 0
    for f in np.geomspace(.02, .5, 24):
        g, was, res, n = f * np.max(np.ptp(A, axis=0)), res, [], 0
        for p in free:
            _, first, inv = np.unique(np.floor((p["V"] - lo) / g).astype(int), axis=0, return_index=True, return_inverse=True)
            inv = inv.ravel()
            V = np.stack([np.bincount(inv, p["V"][:, c]) for c in range(3)], 1) / np.bincount(inv)[:, None]
            T = inv[p["T"]]
            ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
            _, one = np.unique(np.sort(T[ok], 1), axis=0, return_index=True)
            t = np.flatnonzero(ok)[one]
            if len(t):
                res.append((p, first, V, T[t], p["uv"][t]))
                n += len(t)
        if was and n < 24:       # rather too many than a lump of three points
            res = was
            break
        if n <= room:
            break
    out = [p for p in parts if p["mat"].label or _leafy(p) or p.get("text")]
    for p, first, V, T, C in res:
        used, inv = np.unique(T, return_inverse=True)
        q = dict(p, V=V[used], T=inv.reshape(-1, 3), uv=C)
        q.update({k: p[k][first][used] for k in ("out", "tint") if isinstance(p[k], np.ndarray) and p[k].ndim == 2})
        out.append(q)
    return out


def _thin(parts, ratio):
    """over budget: collapse the parts with many triangles, leave the small ones alone (the heaviest alone if that is enough), and never letters"""
    n = np.array([len(p["T"]) for p in parts])
    want = n.sum() * ratio
    can = np.array([not p.get("text") and p["out"] is None and (p["tint"] is None or np.ndim(p["tint"]) == 1 or isinstance(p["tint"], str)) for p in parts])
    for small, least in ((500, .4), (250, .35), (120, .3), (60, 0)):
        big = can & (n > small)
        left = max(want - n[~big].sum(), n[big].sum() * .1)
        r = left / max(1, n[big].sum())
        if r >= least and big.any():
            break
    if r >= 1:
        return
    r = max(r, .3)                                                                         # five corners are no pot any more
    for p, b in zip(parts, big):
        if b:
            V, T, C = _decimate(p["V"], p["T"], p["uv"].reshape(-1, 2), r)
            if len(T) >= 4:
                p["V"], p["T"], p["uv"] = V, T, C.reshape(-1, 3, 2)


LEAVES = ("twig_", "litter_", "willow_", "leaf_", "fern_", "mat_leaf_", "umbel_", "scan_", "bloom_", "floret_", "ivyleaf_", "laurel_", "lavender_", "spike_", "bract_", "bigleaf_", "scrub_mass_", "far_")


def _leafy(p):
    m = p["mat"]
    return bool(m.label.startswith(LEAVES) if m.label else m.layer in ("leaf", "blade"))


def _carry(p, q, at=None):
    """light and colour that are given point by point: from the nearest point of the part that q was made of (at: where to look for it, if not at the points of q)"""
    keys = [k for k in ("out", "tint") if isinstance(p[k], np.ndarray) and p[k].ndim == 2]
    if keys:
        at = q["V"] if at is None else at
        n = np.concatenate([np.argmin(((c[:, None] - p["V"][None]) ** 2).sum(2), 1) for c in np.array_split(at, len(at) // 400 + 1)])
        q.update({k: p[k][n] for k in keys})
    return q


def _islands(T, n):
    """number of the connected piece of every triangle"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([T[:, :2], T[:, 1:]])
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1][T[:, 0]]
    return np.unique(lab, return_inverse=True)[1].ravel()


def _sheet(P, uv):
    """the flat rectangle that carries the same piece of the picture as a curved leaf or sheet -> 4 points, 4 uvs. uv: per corner of its triangles"""
    a, b, d = uv[0::3], uv[1::3], uv[2::3]
    box = np.ptp(uv, axis=0)
    full = np.abs(np.cross(b - a, d - a)).sum() / 2 / max(1e-12, box[0] * box[1])
    c = uv.mean(0)
    ax = np.eye(2) if full > .55 else np.linalg.eigh((uv - c).T @ (uv - c) + 1e-12 * np.eye(2))[1]      # a leaf that lies across its picture
    q = (uv - c) @ ax
    lo, hi = q.min(0), q.max(0)
    R = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    k = 1 / max(hi - lo)
    M = np.linalg.lstsq(np.column_stack([q * k, np.ones(len(q))]), P, rcond=1e-6)[0]
    return np.column_stack([R * k, np.ones(4)]) @ M, R @ ax.T + c


def _agree(p, W, isl, edge, n):
    """turns triangles so that neighbours lie the same way round, where a recipe has mixed them up -> the part's triangles"""
    T, m = p["T"], len(W)
    way = np.concatenate([W[:, 0] < W[:, 1], W[:, 1] < W[:, 2], W[:, 2] < W[:, 0]])
    k = np.nonzero(n[edge] == 2)[0]
    k = k[np.argsort(edge[k], kind="stable")]
    a, b = k[0::2], k[1::2]
    odd = way[a] == way[b]              # both run along their edge the same way: one of them is wrong
    sick = np.unique(isl[a[odd] % m])
    if not len(sick):
        return T
    near = {}
    for i, j, o in zip(a % m, b % m, odd):
        if isl[i] in sick:
            near.setdefault(i, []).append((j, o)), near.setdefault(j, []).append((i, o))
    turn = {}
    for i in near:
        if i in turn:
            continue
        turn[i], todo = False, [i]
        while todo:
            c = todo.pop()
            for j, o in near[c]:
                if j not in turn:
                    turn[j] = turn[c] ^ bool(o)
                    todo.append(j)
    t = np.array([i for i, v in turn.items() if v], int)
    p["T"], p["uv"] = T.copy(), p["uv"].copy()
    p["T"][t], p["uv"][t] = p["T"][t][:, ::-1], p["uv"][t][:, ::-1]
    return p["T"]


def _face_out(parts, ground, wall, seed):
    """Turns the pieces that lie with their back to the world. `add` turns what is closed by its volume; a dish, a disc, a sheet has none, and what it says there is by chance:
    from a few places on such a piece rays go out on both sides, and the side from which more of them get away is its front."""
    todo = []
    for p in parts:
        if p["mat"].cut or p.get("text") or p["out"] is not None:
            continue
        T = p["T"]
        _, W = np.unique(np.rint(p["V"] * 1e5).astype(np.int64), axis=0, return_inverse=True)
        W = W.ravel()[T]
        isl = _islands(W, int(W.max()) + 1)
        e = np.sort(np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1)
        q, inv, n = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        T = _agree(p, W, isl, inv.ravel(), n)
        rim = np.bincount(np.tile(isl, 3), weights=n[inv.ravel()] == 1, minlength=isl.max() + 1) > 0
        N = face_normals(p["V"], T)
        C = p["V"][T]
        mid = np.zeros((isl.max() + 1, 3))
        np.add.at(mid, isl, C.mean(1))
        mid /= np.maximum(np.bincount(isl), 1)[:, None]
        vol = np.bincount(isl, weights=((C[:, 0] - mid[isl]) * N).sum(1))
        for i in np.nonzero(rim | (vol < 0))[0]:
            todo.append((p, np.nonzero(isl == i)[0], N))
    if not todo:
        return
    off, P, F = 0, [], []
    for p in parts:
        P += [tuple(v) for v in p["V"]]
        F += [tuple(int(i) + off for i in t) for t in p["T"]]
        off += len(p["V"])
    A = np.array(P)
    lo, hi = A.min(0) - 3, A.max(0) + 3
    for on, q in ((ground, [(lo[0], lo[1], -.002), (hi[0], lo[1], -.002), (hi[0], hi[1], -.002), (lo[0], hi[1], -.002)]),
                  (wall, [(lo[0], .002, lo[2]), (hi[0], .002, lo[2]), (hi[0], .002, hi[2]), (lo[0], .002, hi[2])])):
        if on:
            F.append(tuple(range(len(P), len(P) + 4)))
            P += q
    cast, g = BVHTree.FromPolygons(P, F).ray_cast, np.random.default_rng((seed, 5))
    for p, t, N in todo:
        a = np.linalg.norm(N[t], axis=1)
        if a.sum() < 1e-12:
            continue
        got = np.zeros(2)
        for i in g.choice(t, 14, p=a / a.sum()):
            n = N[i] / np.linalg.norm(N[i])
            w = g.dirichlet((1, 1, 1))
            c = w @ p["V"][p["T"][i]]
            D = g.normal(0, 1, (7, 3))
            D = D / np.linalg.norm(D, axis=1, keepdims=True) + n
            for d in D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-6):
                for j, s in enumerate((1, -1)):
                    got[j] += cast(Vector(c + s * n * .0012), Vector(s * d))[0] is None
        if got[1] > 1.4 * got[0] + 2:
            p["T"], p["uv"] = p["T"].copy(), p["uv"].copy()
            p["T"][t], p["uv"][t] = p["T"][t][:, ::-1], p["uv"][t][:, ::-1]


def _backs(parts, ground, wall, form):
    """p["back"]: the triangles whose back somebody can see: cloth, paper, the inside of a cup, what the coarse forms have lost a side of. They are drawn from both sides"""
    P, F, todo = [], [], []
    for p in parts:
        o, T = len(P), p["T"]
        P += [tuple(v) for v in p["V"]]
        F += [tuple(int(i) + o for i in t) for t in T]
        if p["mat"].cut or not len(T):
            continue
        todo.append(p)
    if not todo:
        return
    A = np.array(P)
    lo, hi = A.min(0) - 3, A.max(0) + 3
    for on, q in ((ground, [(lo[0], lo[1], -.002), (hi[0], lo[1], -.002), (hi[0], hi[1], -.002), (lo[0], hi[1], -.002)]),
                  (wall, [(lo[0], .002, lo[2]), (hi[0], .002, lo[2]), (hi[0], .002, hi[2]), (lo[0], .002, hi[2])])):
        if on:
            F.append(tuple(range(len(P), len(P) + 4)))
            P += q
    cast = BVHTree.FromPolygons(P, F).ray_cast
    k = np.arange(17) + .5
    ct, ph = np.sqrt(1 - k / 17), k * 2.399963
    H = np.column_stack([np.cos(ph) * np.sqrt(1 - ct ** 2), np.sin(ph) * np.sqrt(1 - ct ** 2), ct])
    bary = lambda n: np.array([(1 - r, r * (1 - v), r * v) for r, v in ((math.sqrt((i + .5) / n), i * .618034 % 1) for i in range(n))])  # noqa: E731
    few, some, many = np.full((4, 3), .1) + np.vstack([np.full((1, 3), .7 / 3), np.eye(3) * .7]), bary(12), bary(40)
    for p in todo:
        p["back"] = np.zeros(len(p["T"]), bool)
        N = -face_normals(p["V"], p["T"])
        size = np.linalg.norm(N, axis=1)
        N /= np.maximum(size[:, None], 1e-15)
        for t in range(len(N)):
            n, C = N[t], p["V"][p["T"][t]]
            x = np.cross((0, 0, 1.0) if abs(n[2]) < .9 else (1.0, 0, 0), n)
            x /= max(np.linalg.norm(x), 1e-9)
            D, got = H @ np.stack([x, np.cross(n, x), n]), 0
            if ground:
                D = D[D[:, 2] > -.2]                                                       # eyes are above most things
            for q in few @ C if size[t] < .0004 or not form and size[t] < .002 else some @ C if size[t] < .02 else many @ C:
                o = Vector(q + n * .0003)
                got += sum(cast(o, Vector(d))[0] is None for d in D)
                if got > (not form):
                    p["back"][t] = True
                    break
        if p["mat"].glow:                                                                  # what shines has no form with two sides: a second one, turned round
            t = p.pop("back")
            p["T"], p["uv"] = np.concatenate([p["T"], p["T"][t][:, ::-1]]), np.concatenate([p["uv"], p["uv"][t][:, ::-1]])


def _seen(parts, ground, wall):
    """for every triangle of the solid parts: can it be seen from anywhere outside?"""
    off = np.cumsum([0, *(len(p["V"]) for p in parts)])
    A, B = np.concatenate([p["V"] for p in parts]), np.concatenate([p["T"] + o for p, o in zip(parts, off)])
    lo, hi = A.min(0) - 3, A.max(0) + 3
    P, F = [tuple(v) for v in A], [tuple(int(i) for i in t) for p, o in zip(parts, off) if not LABELS.get(p["mat"].label or "", {}).get("alpha") for t in p["T"] + o]      # a print that is cut out hides nothing: one sees what is under it round its edge
    for on, q in ((ground, [(lo[0], lo[1], -.002), (hi[0], lo[1], -.002), (hi[0], hi[1], -.002), (lo[0], hi[1], -.002)]),
                  (wall, [(lo[0], .002, lo[2]), (hi[0], .002, lo[2]), (hi[0], .002, hi[2]), (lo[0], .002, hi[2])])):
        if on:
            F.append(tuple(range(len(P), len(P) + 4)))
            P += q
    cast = BVHTree.FromPolygons(P, F).ray_cast
    n = face_normals(A, B)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    ref = np.where(np.abs(n[:, 2:3]) < .9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    x = np.cross(ref, n)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    y = np.cross(n, x)
    k = np.arange(13) + .5
    ct, ph = np.sqrt(1 - k / 13), k * 2.399963
    H = np.column_stack([np.cos(ph) * np.sqrt(1 - ct ** 2), np.sin(ph) * np.sqrt(1 - ct ** 2), ct])
    C = A[B]
    m, big = C.mean(1), np.linalg.norm(face_normals(A, B), axis=1)
    j = (np.arange(40)[:, None] * [.7548777, .5698403] + .5) % 1
    j = np.where(j.sum(1, keepdims=True) > 1, 1 - j, j)
    fine = np.column_stack([1 - j.sum(1), j])                                             # all over a large face, of which often only a rim or a gap shows
    ok, two = np.zeros(len(B), bool), np.repeat([bool(p["mat"].cut) for p in parts], [len(p["T"]) for p in parts])        # a cloth is drawn from both sides
    for i in range(len(B)):
        for j in (1, -1) if two[i] else (1,):
            D = H @ np.stack([x[i], y[i], n[i] * j])
            for q in (m[i], *(m[i] * .2 + C[i] * .8), *(m[i] * .03 + C[i] * .97), *(fine @ C[i] if big[i] > .02 else ())):
                o = Vector(q + n[i] * (j * .0015))
                if any(cast(o, Vector(d))[0] is None for d in D):
                    ok[i] = True
                    break
            if ok[i]:
                break
    return np.split(ok, np.cumsum([len(p["T"]) for p in parts])[:-1])


OFTEN = json.loads((Path(__file__).parent / "often.json").read_text())        # how many of a kind stand in the city, for those of which there are many (pipeline/items_place.py, rounded)
LOST = []         # (form, share of what one sees that has nothing left nearby, how much more than its budget it got)
CUTS = []         # how much of its rows of the same thing (mugs, slats) `_crush` left the thing it did last
COVER = []        # share of the leaf area that each coarse and far form still has; build.py lists the kinds that lose too much


def _strip(P, uv, rows):
    """a long bent leaf as a strip of quads: its two edges at a few places along it -> points (2 a row), uvs, points a third of the way in, which have the colour of the leaf and not of its margin;
    None if its picture doesn't run that way"""
    lo, hi = uv.min(0), uv.max(0)
    t = (uv - lo) / np.maximum(hi - lo, 1e-9)
    out, C, S = [], [], []
    for v in np.linspace(0, 1, rows + 1):
        b = np.abs(t[:, 1] - v)
        near = b <= b.min() + .08
        for u in (0, 1):
            a = np.abs(t[near, 0] - u)
            if b.min() > .25 or a.min() > .6 and .1 < v < .9:
                return None
            w = np.exp(-((a - a.min()) / .12) ** 2 - (b[near] / .1) ** 2)        # a blade ends in one point: that is both of its edges there, not the last place where it is still wide
            out.append((P[near] * w[:, None]).sum(0) / w.sum()), C.append(lo + (hi - lo) * (u, v))
            S.append(P[np.argmin(np.abs(t[:, 0] - .32 - .36 * u) + 4 * np.abs(t[:, 1] - v))])
    return np.array(out), np.array(C), np.array(S)


def _bloomy(p):
    """is this leaf a petal? by its picture, or by its colour where it has none"""
    if p["mat"].label:
        return p["mat"].label.startswith(("bloom_", "floret_", "bract_"))
    c = np.asarray(p["mat"].tint if p["tint"] is None else lin(p["tint"]), float).reshape(-1, 3).mean(0)
    return bool(c[0] > 1.25 * c[1] or c[2] > 1.05 * c[1] or c.max() > .35 and c.min() > .7 * c.max())


def _leaves(cards, room, rng, form, lo, hi):
    """of the leaves a part goes while the others grow by what is lost, so that the plant stays as dense and as large (lo, hi: its box).
    Short ones become flat cards, long ones strips that keep their bend."""
    at, rows, res = [], 3 if form == 1 else 2, []
    if stars := [p for p in cards if p.get("star")]:
        cards = [p for p in cards if not p.get("star")]
        res = _stars(stars, room if not cards else room * .5, rng, form)
        if not cards:
            return res
        room = max(room * .5, room - sum(len(p["T"]) for p in res))
    for i, p in enumerate(cards):
        isl = _islands(p["T"], len(p["V"]))
        for t in np.split(np.argsort(isl, kind="stable"), np.cumsum(np.bincount(isl))[:-1]):
            P, uv = p["V"][p["T"][t].reshape(-1)], p["uv"][t].reshape(-1, 2)
            q = None
            if not p["mat"].label and len(t) > 4:
                q = _strip(P, uv, rows)
            elif p["mat"].label and len(t) >= 40:        # a frond of a photographed plant: as a flat card it would be a sword
                a, b, d = uv[0::3], uv[1::3], uv[2::3]
                c, box = uv.mean(0), np.ptp(uv, axis=0)
                ax = np.eye(2) if np.abs(np.cross(b - a, d - a)).sum() / 2 > .55 * max(1e-12, box[0] * box[1]) else np.linalg.eigh((uv - c).T @ (uv - c) + 1e-12 * np.eye(2))[1]
                z = (uv - c) @ ax
                if np.ptp(z[:, 0]) > np.ptp(z[:, 1]):
                    ax, z = ax[:, ::-1], z[:, ::-1]
                if np.ptp(z[:, 1]) > 1.6 * np.ptp(z[:, 0]) and (q := _strip(P, z, rows)):
                    q = q[0], q[1] @ ax.T + c, q[2]
            n = face_normals(p["V"], p["T"][t]).sum(0)
            if q is None:
                P, C = _sheet(P, uv)
                S = P
                T, long = np.array([[0, 1, 2], [0, 2, 3]]), False
                area = np.linalg.norm(P[1] - P[0]) * np.linalg.norm(P[3] - P[0])
            else:
                P, C, S = q
                T = np.concatenate([[[a, a + 1, a + 3], [a, a + 3, a + 2]] for a in range(0, 2 * rows, 2)])
                T = T[np.linalg.norm(face_normals(P, T), axis=1) > 1e-9]
                if not len(T):
                    continue
                long, area = True, np.linalg.norm(face_normals(P, T), axis=1).sum() / 2
            if np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]]) @ n < 0:
                T = T[:, ::-1]
            if area > 1e-7:
                at.append((i, P, C, T, long, area, S))
    if not at:
        return res
    want = sum(a[5] for a in at)
    # what is large stays more often
    w = np.array([a[5] for a in at]) ** .3 * rng.uniform(.4, 1, len(at))
    order = np.argsort(-w)
    petal = [_bloomy(p) for p in cards]
    bloom = np.array([petal[at[k][0]] for k in order])
    if bloom.any() and not bloom.all():        # flowers are smaller than leaves, but they are what one sees: two of them for every leaf
        order = order[np.argsort(np.where(bloom, np.cumsum(bloom), 2 * np.cumsum(~bloom) + .5), kind="stable")]
    keep, n = [], 0
    for k in order:
        if keep and n + len(at[k][3]) > room:
            break
        keep.append(k)
        n += len(at[k][3])
    have = sum(at[k][5] for k in keep)
    for k in order[len(keep):]:        # a plant that would lose most of its leaves gets half as many again
        if have * (2.4, 3.6)[form - 1] > want * .9 or n > room * 1.5:
            break
        keep.append(k)
        n, have = n + len(at[k][3]), have + at[k][5]
    most, by, got = (2.4, 3.6)[form - 1], {}, 0.0
    big = np.max(hi - lo) * .45
    grow = {b: max(1.0, sum(a[5] for a in at if petal[a[0]] == b) / max(sum(at[k][5] for k in keep if petal[at[k][0]] == b), 1e-9)) for b in (False, True)}      # flowers and leaves each for themselves
    for k in keep:
        i, P, C, T, long, area, S = at[k]
        P, f = P.copy(), grow[petal[i]]
        if long:        # wider, not longer
            g = min(most, f)
            m = (P[0::2] + P[1::2]) / 2
            P[0::2], P[1::2] = m + (P[0::2] - m) * g, m + (P[1::2] - m) * g
            got += area * g
        else:
            g = max(1.0, min(most, math.sqrt(f), big / max(1e-6, np.linalg.norm(P[2] - P[0]))))
            m = P.mean(0)
            P = m + (P - m) * g
            a, b = P.min(0), P.max(0)
            P = np.clip(P + np.maximum(0, lo - a) - np.maximum(0, b - hi), lo - .02, hi + .02)
            got += area * g * g
        by.setdefault(i, []).append((P, T, C[T], S))
    COVER.append(got / want)
    for i, l in by.items():
        o = np.cumsum([0, *(len(q[0]) for q in l)])
        q = _carry(cards[i], dict(cards[i], V=np.concatenate([q[0] for q in l]), T=np.concatenate([q[1] + a for q, a in zip(l, o)]), uv=np.concatenate([q[2] for q in l])), np.concatenate([q[3] for q in l]))
        if q["out"] is None:
            q["sharp"] = 180
        res.append(q)
    return res


def _stars(parts, room, rng, form):
    """flowers as stars of five triangles round a middle (recipes_flora.blooms), far away of three without it: as many as there is room for out of every part, larger by what is lost"""
    n = [len(p["T"]) // 5 for p in parts]
    f, res = min(1, max(room, min((420, 60)[form - 1], sum(n) * (2.2, .5)[form - 1])) / (sum(n) * (5, 3)[form - 1])), []       # what blooms is what one sees of a bunch
    for p, m in zip(parts, n):
        q = np.sort(rng.permutation(m)[:max(1, min(3, m), round(m * f))])
        V, g = p["V"].reshape(m, 6, 3)[q], min((1.5, 2)[form - 1], math.sqrt(m / len(q)))
        V = V[:, :1] + (V - V[:, :1]) * g
        T, C = p["T"].reshape(m, 5, 3)[q] - (q * 6)[:, None, None], p["uv"].reshape(m, 5, 3, 2)[q]
        T = T + (np.arange(len(q)) * 6)[:, None, None]
        r = {k: p[k].reshape(m, 6, 3)[q].reshape(-1, 3) for k in ("out", "tint") if isinstance(p[k], np.ndarray) and p[k].ndim == 2}
        V, T, C = V.reshape(-1, 3), T.reshape(-1, 3), C.reshape(-1, 3, 2)
        if form == 2:
            o = np.arange(len(q))[:, None, None] * 6
            T = (np.array([[1, 2, 3], [1, 3, 4], [1, 4, 5]])[None] + o).reshape(-1, 3)
            C = np.broadcast_to(C.reshape(-1, 5, 3, 2)[:, 0, 1][:, None, None], (len(q), 3, 3, 2)).reshape(-1, 3, 2)
        res.append(dict(p, V=V, T=T, uv=C, **r))
    return res


def _coarser(parts, want, s, form):
    """`_crush` with as many triangles as the thing needs to keep its shape: it is measured how much of what one sees of it has nothing left nearby, and what loses too much gets more, the
    rarer it is in the city (often.json: how many of a kind stand in it) the more"""
    small, grown, memo, at = (.012, .03)[form - 1], getattr(s, "grown", False), {}, None
    rare = math.sqrt(6000 / max(1, OFTEN.get(s.name, 0)))
    most = min((2.6, 1.6)[form - 1], max(1.1, rare))
    for f in (1, 1.4, 2.0, 2.6):
        f = min(max(f, min(1.5, rare) if form == 1 else 0), most, max(1, (4600, 1250)[form - 1] / want))
        CUTS.clear()
        res = _crush(parts, want * f, small, np.random.default_rng((s.seed, 77)), s.ground, s.wall, form, grown, memo)
        if not memo.get("solid"):
            return res
        if at is None:
            solid, seen = memo["solid"], memo["seen"]
            C, w = np.concatenate([p["V"][p["T"]] for p in solid]), np.concatenate([np.where(q, np.linalg.norm(face_normals(p["V"], p["T"]), axis=1), 0) for p, q in zip(solid, seen)])
            if w.sum() < 1e-9:
                return res
            rng = np.random.default_rng((s.seed, 78))
            C = C[rng.choice(len(C), 700, p=w / w.sum())]
            at = (C * rng.dirichlet((1, 1, 1), len(C))[:, :, None]).sum(1)
            tol = (.018 + .009 * np.linalg.norm(np.ptp(at, axis=0))) * (1, 2.8)[form - 1]
        left = [p for p in res if not _leafy(p) and not p.get("text") and len(p["T"])]
        lost = 1.0
        if left:
            o = np.cumsum([0, *(len(p["V"]) for p in left)])
            near = BVHTree.FromPolygons([tuple(v) for p in left for v in p["V"]], [tuple(int(i) + a for i in t) for p, a in zip(left, o) for t in p["T"]]).find_nearest
            lost = np.mean([(near(Vector(v))[3] or 0) > tol for v in at])
        if lost <= (.04, .10)[form - 1] and (form == 2 or min(CUTS, default=1) > .5) or f >= min(most, max(1, (4600, 1250)[form - 1] / want)):
            break
    LOST.append((form, round(float(lost), 3), round(f, 1)))
    return res


def _plain(p):
    """letters far away: only their faces, two thirds of the triangles are the edges round them (unless they are as thick as a hand is long)"""
    a = np.linalg.eigh(np.cov(p["V"].T))[1][:, 0]
    n = face_normals(p["V"], p["T"])
    face = np.abs(n @ a) > .9 * np.linalg.norm(n, axis=1).clip(1e-12)
    if np.ptp(p["V"] @ a) > .12 or face.sum() < .2 * len(face):
        return p
    V, T, C = p["V"], p["T"][face], p["uv"][face]
    if len(T) > 260:            # rounded letters of a long line: points nearer together than a twentieth of their height become one
        _, one, inv = np.unique(np.rint(V / (p["text"] * .05)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        T = one[inv.ravel()[T]]
        ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
        old = face_normals(V, p["T"][face])[ok]
        T, C = T[ok], C[ok]
        ok = (face_normals(V, T) * old).sum(1) > 0
        T, C = T[ok], C[ok]
    return dict(p, T=T, uv=C)


def _crush(parts, want, small, rng, ground, wall, form, grown=False, memo=None):
    """the coarse and the far form, about `want` triangles for the whole thing. Leaves: `_leaves`. Of what is solid, faces that nobody can see go first;
    then every piece is made simpler by itself, the more the smaller it is; pieces that come in rows (louvres, slats) become fewer and thicker; what is
    small goes. small: pieces below this size in metres are left out."""
    if sum(len(p["T"]) for p in parts) <= want:
        return parts
    if all(p.get("text") for p in parts):          # the number of a house is nothing but letters: they are the thing itself
        parts = [{k: v for k, v in p.items() if k != "text"} for p in parts]
    cards, solid, whole = [p for p in parts if _leafy(p)], [], want
    # a line of letters stays whole or goes: nobody reads CAB E CAR. The larger ones first
    said, room = [], max((1000, 90)[form - 1], .5 * want) if form == 2 or want < 2200 else 3400
    for p in sorted((_plain(p) if form == 2 else p for p in parts if p.get("text")), key=lambda p: -p["text"]):
        if p["text"] >= (.026, .10)[form - 1] and len(p["T"]) <= (room if p["text"] < (.2, .15)[form - 1] else max(room, (3000, 700)[form - 1])):      # letters as high as a hand is long are the sign itself
            said.append(p)
            room -= len(p["T"])
    parts = [p for p in parts if not p.get("text")]
    if not parts:
        return said
    for p in parts:
        t = p["T"]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])       # the collapse crashes on a triangle that has a point twice
        if not _leafy(p) and ok.any():
            solid.append(dict(p, T=t[ok], uv=p["uv"][ok]))
    size = lambda p: np.linalg.norm(face_normals(p["V"], p["T"]), axis=1)  # noqa: E731
    res = []
    if cards:
        a, b = sum(size(p).sum() / 4 for p in cards), sum(size(p).sum() / 2 for p in solid)
        share = 1 if not solid else min(.85, max(.3, a / (a + b)))
        A = np.concatenate([p["V"] for p in cards])
        res = cards if grown else _leaves(cards, want * share, rng, form, A.min(0), A.max(0))
        want = max(want * (.2 if not grown else .3), want - sum(len(p["T"]) for p in res))
    res = said + res
    if not solid:
        return res
    # ---- the pieces
    P = []
    memo = {} if memo is None else memo
    if "solid" not in memo:
        memo["solid"], memo["seen"] = solid, _seen(solid, ground, wall)
    for i, (p, seen) in enumerate(zip(solid, memo["seen"])):
        isl, sz = _islands(p["T"], len(p["V"])), size(p)
        for t in np.split(np.argsort(isl, kind="stable"), np.cumsum(np.bincount(isl))[:-1]):
            C = p["V"][p["T"][t]]
            vol, area = abs(np.einsum("ij,ij->i", C[:, 0] - C[0, 0], np.cross(C[:, 1], C[:, 2])).sum()) / 6, sz[t].sum() / 2
            ext = np.ptp(C.reshape(-1, 3), axis=0)
            if seen[t].any() and np.linalg.norm(ext) >= small:
                v = t[seen[t]]
                P.append(dict(i=i, t=v, n=len(v), a=sz[v].sum() / 2, thick=vol / max(area, 1e-9), all=t, c=C.reshape(-1, 3).mean(0), grow=0.0, row=False, lo=C.min((0, 1)), hi=C.max((0, 1))))
    if not P:
        return res or parts
    least = lambda q: min(q["n"], 8 if q.get("heap") else 10 if q["n"] < 40 else 16)  # noqa: E731

    def cost():
        r = np.array([math.sqrt(q["a"]) for q in P])
        r /= r.sum()
        for q, w in zip(P, r):
            q["to"] = q["n"] if q["n"] <= 12 or form == 1 and solid[q["i"]].get("firm") else int(min(q["n"], max(least(q), want * w)))
        return sum(q["to"] for q in P)
    if form == 1 and cost() > want * 1.2:                   # fruit in a tray, pebbles, sweets: fewer and larger ones, spread over the same place, never an empty tray
        heaps = {}
        for q in P:
            m, e = solid[q["i"]]["mat"], q["hi"] - q["lo"]
            if q["n"] >= 3 and .02 < e.max() < .19 and e.max() < 2.4 * e.min() and q["thick"] > .06 * e.max():
                heaps.setdefault((m.layer, m.label), []).append(q)
        heaps = [l for l in heaps.values() if len(l) >= 12]
        every = P
        for f in (1, .7, .5, .36) if heaps else ():
            gone = set()
            for l in heaps:
                c, keep = np.array([q["c"] for q in l]), [0]
                d = np.linalg.norm(c - c[0], axis=1)
                while len(keep) < f * len(l):             # the one furthest from all that stay
                    keep.append(int(np.argmax(d)))
                    d = np.minimum(d, np.linalg.norm(c - c[keep[-1]], axis=1))
                for q in l:
                    q["heap"] = min(1.55, f ** -.5)
                gone |= {id(q) for j, q in enumerate(l) if j not in set(keep)}
            P = [q for q in every if id(q) not in gone]
            if cost() <= want * 1.5:
                break
    if cost() > want * (1.5 if form == 1 else 1.2):         # rows of the same thing
        rows = {}
        for q in P:
            if q.get("heap"):
                continue
            m = solid[q["i"]]["mat"]
            rows.setdefault((m.layer, m.label, tuple(np.round(m.tint, 2)), q["n"], round(1.5 * math.log2(max(q["a"], 1e-9)))), []).append(q)
        rows = [l for l in rows.values() if len(l) >= 6 and l[0]["n"] >= 4 and l[0]["thick"] < .012]
        for l in rows:
            c = np.array([q["c"] for q in l])
            l.sort(key=lambda q, a=np.argmax(np.ptp(c, axis=0)): q["c"][a])
        every = P
        for f in (.75, .55, .4, .3, .2):
            if not rows:
                break
            CUTS.append(f)
            gone = set()
            for l in rows:
                m = max(3, math.ceil(f * len(l)))
                keep = {int((j + .5) * len(l) / m) for j in range(m)}
                for j, q in enumerate(l):
                    q["grow"] = 0 if cards else min(.02, 1.5 * q["thick"] * (len(l) / m - 1))
                    q["row"] = True
                    if j not in keep:
                        gone.add(id(q))
            P = [q for q in every if id(q) not in gone]
            if cost() <= want * 1.2:
                break
    # what is small goes, all pieces of a kind together (no fence with half of its points); a print stays with the box that it is the front of
    P.sort(key=lambda q: -q["a"])
    for j, q in enumerate(P):
        q["w"] = q["a"]
        if q["n"] <= 8 and np.min(q["hi"] - q["lo"]) < .01:
            for h in P[:j]:
                if h["n"] > 2 and h["a"] < 9 * q["a"] and (h["lo"] < q["lo"] + .004).all() and (h["hi"] > q["hi"] - .004).all():
                    q["w"], q["host"] = h["w"], id(h)
                    break
    signs = [(p["V"].min(0), p["V"].max(0)) for p in said]
    kinds = {}
    for q in P:
        q["sign"] = any((q["lo"] < a + .01).all() and (q["hi"] > b - .01).all() for a, b in signs)       # what is written on stays as long as the writing
        m = solid[q["i"]]["mat"]
        q["kind"] = ("print", round(2 * math.log2(q["w"]))) if "host" in q else (m.layer, m.label if len(m.label or "") < 3 else m.label[:6], q["n"], round(2 * math.log2(max(q["a"], 1e-9))))
        kinds.setdefault(q["kind"], []).append(q)
    total, left = sum(q["a"] for q in P), 0.0
    for l in sorted(kinds.values(), key=lambda l: np.mean([q["w"] for q in l])):
        c, a = cost(), sum(q["a"] for q in l)
        if len(P) <= len(l) or c <= want * 1.2:
            break
        if l[0].get("heap") and c < want * 3 or any(q["sign"] for q in l):
            continue
        if not (left + a < .07 * total or left + a < .3 * total and max(q["a"] for q in l) < .06 * total and c > want * (2.2 if not l[0]["row"] else 3.2)):          # what is large never goes: no table without its cloth
            continue
        left += a
        gone = {id(q) for q in l}
        P = [q for q in P if id(q) not in gone and q.get("host") not in gone]
    # ---- made simpler and put together again
    by = {}
    for q in P:
        p = solid[q["i"]]
        used, inv = np.unique(p["T"][q["t"]], return_inverse=True)
        V, T, C = p["V"][used], inv.reshape(-1, 3), p["uv"][q["t"]]
        if q["grow"] > 0:
            vn = np.zeros_like(p["V"])
            for c in range(3):
                np.add.at(vn, p["T"][q["all"], c], face_normals(p["V"], p["T"][q["all"]]))
            vn = vn[used]
            V = V + vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12) * q["grow"]
        if q.get("heap", 1) > 1:
            m, e = (q["lo"] + q["hi"]) / 2, (q["hi"] - q["lo"]) / 2
            V = m + (V - m) * q["heap"] + [0, 0, e[2] * (q["heap"] - 1) * .6]
        if q["to"] < q["n"]:
            most, r = (.03, .08)[form - 1], 2 * q["thick"]
            if form == 1 and r > .006 and q["a"] < .3 * np.sum((q["hi"] - q["lo"]) ** 2):      # a rod or a handle: within three pixels it could become a strip that one doesn't see from the side
                most = max(.9 * r, .006)
            V, T, C = _simpler(V, T, C, q["to"], most=most)
        if len(T):
            by.setdefault(q["i"], []).append((V, T, C))
    for i, l in by.items():
        o = np.cumsum([0, *(len(V) for V, _, _ in l)])
        res.append(_carry(solid[i], dict(solid[i], V=np.concatenate([V for V, _, _ in l]), T=np.concatenate([T + a for (_, T, _), a in zip(l, o)]), uv=np.concatenate([C for _, _, C in l]))))
    if sum(len(p["T"]) for p in res if not p.get("text")) > whole * (1.8 if form == 1 else 1.6) and any(not p["mat"].label and not _leafy(p) and not p.get("text") for p in res):
        res = _lattice(res, whole * 1.3)
    return res


def build(name, n, lod, cache, kept=None):
    """kept: the fine form as it was built before [(material, arrays)]; then only what the coarse ones need of it is made again"""
    if KINDS[name]["plain"]:
        return KINDS[name]["fn"](n, lod)
    d = KINDS[name]
    if lod == 2 and (q := farform.photos(name)):          # a plant whose photographs farpics.py has taken
        k = Look(name, n, 2, cache)
        k.flat, k.grown, k.n = False, True, n % len(q)     # a look that has none yet wears another's until farpics.py has run
        farform.distant(k, q[k.n])
        return k.finish(1000, 2)
    k = Look(name, n, lod if d["own"] == 2 or d["grown"] and d["group"] != "scrub" else min(lod, 1), cache)
    if n >= d["base"]:
        k.n = n % d["base"]
        if AGAIN[name] > 0:
            w = np.random.default_rng(k.seed + 1).uniform((.84, .84, .82), (1.18, 1.18, 1.2))
            k.ops.append(lambda V: V * w)
        if name not in PLANTS:
            k.paint = cache.setdefault("paint", _repaint(k.seed, name in FREE, d["group"] == "plants"))      # one for all forms: it gives its colours in the order in which the parts come
    if d["mount"]:
        k.ground, k.wall, k.centre = False, True, (0, 0)
    k.flat, k.grown = "sidewalk_flat" in d["places"], d["grown"]
    cache["soft"] = d["group"] in SOFT
    d["fn"](k)
    alone = d["own"] if not isinstance(d["own"], (tuple, set)) else n % d["base"] in d["own"]      # (0, 3): only these looks
    if lod == 0:
        cache["leaves"] = [dict(p) for p in k.parts if _leafy(p) and not p.get("petal")] + k.stars
    elif cache["leaves"] and not d["grown"]:       # the coarse forms of a plant are made of the leaves of the fine one
        k.parts = [p for p in k.parts if not _leafy(p)] + [dict(p) for p in cache["leaves"]]
    if kept and lod == 0:
        k.stand()
        cache["tris"] = min(d["budget"], sum(len(a["index"]) for _, a in kept))
        cache["size"] = max(np.max([a["position"].max(0) for _, a in kept], 0) - np.min([a["position"].min(0) for _, a in kept], 0))
        return kept
    own = lod == 1 and alone or lod == 2 and alone == 2      # simplifying would take the painting off
    out = k.finish(d["budget"] if lod == 0 else (1600 if d["group"] == "skyline" else 640) if own and lod == 2 else d["coarse"] if own else max(min(budget(cache, lod), d["coarse"]), 0 if d["grown"] or d["group"] in SOFT else roomy(cache, lod)), 0 if own else lod)
    if lod == 0:
        cache["tris"] = min(d["budget"], sum(len(a["index"]) for _, a in out))
        cache["size"] = max(np.max([a["position"].max(0) for _, a in out], 0) - np.min([a["position"].min(0) for _, a in out], 0))
    return out


SOFT = {"skyline", "paint", "flowers", "greens", "plants", "bush", "scrub", "nature"}


def roomy(cache, lod):
    """what is as large as a lorry fills the picture from 14 m still, and few such things stand in the city"""
    return 0 if cache["size"] < 2.6 else min(620 * cache["size"], 5200, cache["tris"] * .32) if lod == 1 else min(125 * cache["size"], 1150, cache["tris"] * .075)


def budget(cache, lod):
    """triangles of the coarse form (14 to 45 m away: a metre is 100 to 30 pixels at 1440 lines) and of the far one (from 45 m on)"""
    if lod == 1:
        return min(max(110, (360 if not cache.get("soft") else 500) * cache["size"]), 1300, max(110, cache["tris"] * .3))
    return min(max(28, 76 * cache["size"]), 280, max(28, cache["tris"] * .09))
