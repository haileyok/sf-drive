"""Small stories on residential blocks: what the people of one side of a block leave and use on their pavement.

A `face` is one side of a block: all fronts of homes in one line. Each face has two leanings of its own (children, garden, giving away, sitting, mending, sport, moving). A third of them
have hardly anything; the others get a handful of stories, about one for 20 m, each only once and none that stands on another face within 300 m. A story is a few things that belong together; the first
of them has to find its place or the story is not told there. No look of a thing comes twice within 300 m either while there are others. Besides these: borders round the street trees, more of them where neighbours look after their trees; bins at the kerb in the quarters whose turn it is; posts with knitted sleeves on a face here and there.

A story stands at the wall (`w`) or at the kerb (`k`), never before a door, a garage or a stop, and 1.8 m of the pavement stay free before it.
"""
import json
import math
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import items_ground
from items_rnd import rnd
from items_ground import on_ground
from streets_base import masks

FREE, HIGH = 1.8, 9.0
# name: zone, tags, weight, parts. A part: kind[:looks][?chance] u v turn. u along the wall or kerb, v how far out: `w` its back touches the wall or the line of the kerb; turn in degrees, 0: it faces away from
# the wall, or from the road to the houses. `a|b`: one of them. `!` before the name: only where it is level; `~`: rare, only one in a wide circle
STORIES = """
fruit          w fg 3 | free_fruit 0 w 0; wood_chair?.25 .75 w 0
honesty        w fg 2 | honesty_stand 0 w 0; geranium_pot|lavender_pot|herb_crate?.6 .55 w 0
swap           w fg 2 | plant_swap 0 w 0; soil_bags?.2 1.3 w 0; watering_can?.4 -.75 w 0
toys           w c  2 | toy_share 0 w 0; kids_scooter|ride_on_car|folding_wagon .95 w 0; play_ball?.5 -.75 .45 0
school         w c  3 | school_bags 0 w 0; kids_scooter?.4 1.05 w 0; sneakers?.4 -.8 .35 0
hoops          w c  2 | play_hoops 0 w 0; chalk_bucket?.6 .45 .85 0
skates         w cp 2 | roller_skates 0 .35 0; skateboard?.5 .7 w 0; bottles?.3 -.6 w 0
books          w f  2 | free_box:0 0 w 0; book_pile?.7 .75 w 0; wood_chair?.3 -.65 w 0
free things    w fm 2 | free_box:1,2,3 0 w 0; picture_stack|floor_lamp|nightstand|suitcase?.7 .8 w 0; wood_chair:3?.3 -.7 w 0
yard sale      w f  2 | sale_table 0 .55 0; clothes_rail?.6 2.0 .5 0; free_box?.7 -1.45 w 0; book_pile?.4 -2.2 w 0; wall_mirror|floor_lamp?.4 -.2 w 0
blanket        k f  1 | vendor_blanket 0 .1 0; milk_crate?.5 1.4 .25 0
band           w s  1 | milk_crate 0 w 0; guitar_case .5 w 0; bottles?.6 -.45 w 0; speakers?.3 1.2 w 0
stoop          w s  3 | stoop_bench 0 w 0; coffee_cup?.4 .95 .35 0; geranium_pot|succulent_bowl|citrus_pot|fern_pot?.7 -.95 w 0
bistro         w s  2 | !bistro_set 0 w 0; lavender_pot|olive_pot|rosemary_pot?.6 1.15 w 0
rocking        w s  1 | rocking_chair 0 .1 8; milk_crate .6 .15 0; wool_basket|book_pile?.5 -.75 w 0
deck chairs    w s  1 | adirondack 0 w 6; cooler_box?.6 .85 w 0; bottles?.4 -.65 .3 0
airing         w h  2 | clothes_airer 0 w 0; storage_tubs?.4 1.15 w 0
cat            w ah 2 | cat_corner 0 w 0
dog bar        w af 3 | dog_bar 0 w 0; dog_bowl?.2 .75 w 0
pram           w ch 2 | stroller 0 w 0; grocery_bag?.7 .55 w 0; granny_cart?.3 -.65 w 0
parcels        w h  3 | parcels 0 w 0; grocery_drop?.5 .85 w 0; doormat?.0 0 0 0
garden day     w g  3 | yard_waste 0 w 0; garden_trug .95 .3 20; watering_can?.6 -.95 w 0; broom?.5 1.4 w 0; soil_bags?.3 2.4 w 0
hose           w g  1 | garden_hose 0 w 0; bucket?.6 .55 w 0; garden_trug?.5 -.6 w 0
painting       w m  2 | step_ladder 0 w 0; paint_tins .65 w 0; bucket?.6 -.55 .2 0; tarp_heap?.0 0 0 0
old windows    w m  1 | window_frames 0 w 0; old_door?.6 1.55 w 0; paint_tins?.4 -1.35 w 0
rubble bags    w m  1 | soil_bags 0 w 0; broom?.5 1.05 w 0; bucket?.7 -1.1 w 0; wheelbarrow?.4 2.1 w 0
surf           w p  2 | surfboards:0-6 0 w 0; sneakers?.5 1.05 .3 0; cooler_box?.3 -1.35 w 0
kayak          w p  1 | kayak 0 w 0
weights        w pf 1 | dumbbells 0 w 0; exercise_bike?.5 .9 .1 0; yoga_mats?.6 -.75 w 0
golf           w pf 1 | golf_bag 0 w 0; free_box?.5 1.1 w 0
old computers  w f  1 | monitor 0 w 0; printer?.7 .65 w 0; box_fan?.4 -.95 w 0; storage_tubs?.3 1.5 w 0
kitchen goes   w f  1 | microwave 0 w 0; crockery?.5 .8 w 0; moving_box?.6 -.85 w 0
pets move      w af 1 | cat_tree|bird_cage|aquarium|dog_crate 0 w 0; pet_carrier?.7 .85 w 0
moving in      w x  2 | moving_box 0 w 0; moving_box .8 w 5; rolled_rug?.5 -1.5 w 0; floor_lamp?.6 1.5 w 0; snake_plant|rubber_plant?.6 -.65 .5 0
bottles        w s  1 | recycling_crate 0 w 0; bottles?.8 .55 w 0; wine_crates?.4 -.7 w 0
rain           w ch 1 | rain_boots 0 w 0; umbrella_stand .55 w 0; umbrella?.4 -.6 w 0
boxes flat     w h  2 | cardboard_bundle 0 w 0; recycling_crate?.6 1.0 w 0
scooters       w c  2 | kids_scooter 0 w 0; kids_bike?.8 .9 .1 0; play_ball?.5 -.65 .3 0
firewood       w h  1 | firewood 0 w 0
bicycles       w pm 2 | bicycle 0 w 90
mending        k mp 2 | bike_repair 0 .1 0
cargo          k cp 1 | cargo_bike 0 w 0; kids_scooter?.4 1.5 .2 0
trailer        k cp 1 | bike_trailer 0 w 0; bicycle?.5 1.3 .1 0
car mended     k m  3 | garage_kit 0 w 0; car_tyre?.4 1.5 .15 0
car washed     k m  3 | car_wash_kit 0 w 0; garden_hose?.4 1.15 .2 0
slab           k m  2 | fresh_slab 0 .02 0; cement_bags?.4 1.9 .1 0
paving         k m  1 | paver_stack 0 w 0; wheelbarrow .1 1.0 5; traffic_cone -.95 .2 0; traffic_cone?.8 1.15 .8 0
garden soil    k gm 2 | bulk_bag 0 w 0; wheelbarrow 1.55 .1 0; broom?.0 0 0 0; soil_bags?.5 -1.5 .05 0
lemonade       w cf 2 | !lemonade_stand 0 .62 0; folding_chair 0 w 0; chalk_bucket?.5 1.0 .4 0
birthday       k cs 1 | !feast_table:0 0 .55 0; folding_chair -.42 .02 0; folding_chair .42 .02 0; folding_chair -.42 1.28 180; folding_chair .42 1.28 180; balloon_bunch?.8 1.25 .3 0
dinner         k s  1 | !feast_table:1 0 .55 0; wood_chair:0,1,2 -.62 .0 0; wood_chair:0,1,2 .05 .0 0; wood_chair:0,1,2 .68 .0 0; wood_chair:0,1,2 -.42 1.32 180; wood_chair:0,1,2 .42 1.32 180
puzzle         k s  1 | !feast_table:2,3 0 .30 0; folding_chair -.78 .35 90; folding_chair .78 .35 270
dolls' tea     w c  2 | !feast_table:4 0 .2 0; play_ball?.4 .95 .3 0
seed trays     w g  2 | !feast_table:5 0 w 0; soil_bags?.5 1.7 w 0; watering_can?.6 -1.0 w 0
coffee         w s  2 | !feast_table:6 0 .15 0; folding_chair -.72 .25 90; folding_chair .72 .25 270
paint day      k c  1 | !feast_table:7 0 .45 0; milk_crate -.35 .02 0; milk_crate .4 .05 0; bucket?.7 .95 .3 0
dominoes       k s  3 | !crate_corner 0 .02 0; cooler_box?.3 1.35 .2 0
water          k c  2 | !water_table 0 .1 0; bucket?.6 .85 .3 0; kids_scooter?.4 -1.05 .2 0
ramp           k cp 2 | play_ramp 0 .1 0; skateboard?.7 1.0 .4 60; traffic_cone?.5 -1.1 .2 0
slow           k c  3 | slow_sign 0 .02 180
painter        k s  2 | !painter_corner 0 w 0
stars          k s  1 | !star_telescope 0 .1 0
greenery       k g  6 | kerb_garden 0 w 0
bench          k gs 4 | planter_bench 0 w 0
kerb chairs    k s  1 | kerb_chairs 0 .02 0
wishes         k f  2 | wish_line 0 w 0
poem           k f  3 | poem_post 0 w 0
library        k f  1 | little_library 0 w 0
swap box       k f  3 | swap_cabinet 0 w 0
swap box, yard w f  1 | swap_cabinet 0 w 0; wood_chair?.3 .75 w 0
word of a day  k s  3 | day_board 0 .06 0
the big one    k f  2 | ~quake_box 0 w 0
poem, yard     w f  1 | poem_post 0 w 0; geranium_pot?.5 .5 w 0
stones         w a  2 | stone_stack 0 .1 0
tiny           w c  2 | tiny_scene 0 w 0
memory         w -  1 | ~candle_shrine 0 w 0
fridge         w f  1 | ~!community_fridge 0 w 0
piano          w s  1 | ~!street_piano 0 w 0
wagon          k c  1 | folding_wagon 0 .05 0; play_ball?.5 .85 .2 0
chalk          k c  3 | chalk_bucket 0 .12 0; =chalk_art .75 .55 0
pictures       w s  1 | easel_painting 0 w 0; bar_stool|wood_chair:0,1,2 .75 w 0; picture_stack?.7 -.85 w 0
bonsai         w g  1 | bonsai_bench 0 w 0; watering_can?.6 1.0 w 0
drums          w sp 1 | !drum_set 0 w 0; speakers?.4 1.4 w 0
records        w f  1 | record_bin 0 w 0; milk_crate?.7 .95 w 0
off to the sea w p  1 | wetsuit_rail 0 w 0; surfboards:0-6?.7 1.65 w 0; bucket?.5 -.95 .2 0
compost        w g  1 | compost_bin 0 w 0; yard_waste?.6 1.35 w 0
rain barrel    w g  1 | rain_barrel 0 w 0; watering_can?.7 .85 w 0; fern_pot?.5 -.85 w 0
outgrown       w cf 1 | crib|high_chair 0 w 0; bagged_clothes|free_box:1,2,3 1.05 w 0; rocking_horse?.4 -1.0 w 0
play kitchen   w cf 1 | play_kitchen 0 w 0; toy_shelf|dolls_house?.6 1.1 w 0
ironing        w f  1 | ironing_board 0 w 0; vacuum?.5 1.2 w 0; plastic_drawers?.5 -.9 w 0
office goes    k f  1 | desk 0 w 0; office_chair 1.2 .2 25; filing_cabinet?.5 -1.3 w 0
bathroom goes  k m  1 | old_tub 0 w 0; toilet 1.15 w 0; old_door?.4 -1.3 w 0
laundry goes   k m  1 | washer 0 w 0; mini_fridge?.5 1.1 w 0; plastic_drawers?.4 -.75 w 0
bedroom goes   k x  1 | mattress 0 w 0; bed_frame .1 .55 0; nightstand?.6 1.35 w 0
sofa goes      k xf 1 | sofa 0 w 0; floor_lamp?.6 1.35 w 0; bean_bag|coffee_table?.5 -1.6 w 0
carpenter      k m  1 | miter_saw 0 w 0; sawhorses?.6 2.5 w 0
timber         k m  1 | lumber_stack 0 w 0; traffic_cone?.7 1.9 w 0
plumber        w m  1 | drain_machine 0 w 0; bucket?.5 1.5 w 0
insulation     k m  1 | insulation_rolls 0 w 0; broom?.0 0 0 0; trash_bags?.6 1.9 w 0
washing down   w m  1 | pressure_washer 0 w 0; garden_hose?.6 .95 w 0
tools out      w m  1 | tool_chest 0 w 0; work_light?.4 1.4 w 0; paint_tins?.5 -1.1 w 0
leaves swept   k g  2 | leaf_pile:0-3 0 .02 0; broom?.7 1.6 w 0; yard_waste?.7 -1.9 w 0
paddling       k c  1 | !paddling_pool 0 .05 0; bucket?.5 1.45 .2 0
cornhole       w p  1 | cornhole 0 w 90; cooler_box?.6 1.7 w 0
kite           w cp 1 | kite 0 .05 0
crabbing       w p  1 | crab_pots 0 w 0; rope_coil?.6 1.9 .1 0; cooler_box?.5 -1.7 w 0
rods           w p  1 | fishing_rods 0 w 0
dressmaker     w m  1 | dress_form 0 w 0; mannequin?.4 .75 w 0; storage_tubs?.4 -.8 w 0
barbecue       k s  1 | grill|bbq_smoker 0 w 0; cooler_box 1.15 w 0; folding_chair?.6 -1.05 w 0
chimenea       w s  1 | chiminea 0 .25 0; adirondack?.6 1.05 w -20
statues        w g  1 | garden_statue 0 w 0; terracotta_stack?.6 .85 w 0
party          w cs 1 | balloon_bunch 0 .1 0; welcome_board .5 w 0
walker         w h  1 | walker|wheelchair 0 w 0; grocery_bag?.6 .6 w 0
mobility       w h  1 | mobility_scooter 0 w 90
moped          k m  2 | moped 0 w 0
wheels stored  w m  1 | tyre_rack 0 w 0; car_tyre?.4 1.7 w 0
trophies       w pf 1 | trophies 0 w 0; free_box:0?.6 .85 w 0
egg chair      w s  1 | egg_chair 0 w 0; bar_cart?.4 1.0 w 0
airport        w x  1 | suitcase 0 w 0; suitcase .65 w 10; luggage_stack?.4 -.9 w 0
snow           w p  1 | snow_gear 0 w 0; suitcase?.5 .75 w 0
baskets        w f  1 | basket_group 0 w 0; lamp_group?.4 1.15 w 0
hot pots       w g  1 | terracotta_stack 0 w 0; soil_bags?.5 1.25 w 0; garden_trug?.5 -.65 w 0
reel           w g  1 | hose_reel 0 w 0
gear fitness   k pf 1 | treadmill 0 .05 90; dumbbells?.6 1.35 w 0
stereo         w sf 1 | hifi_stack 0 w 0; record_bin?.3 1.5 w 0
globe          w f  1 | globe_desk 0 w 0; reading_chair?.4 1.25 w 0
chess          k s  1 | !chess_table 0 .1 0
ping pong      k p  1 | ~!pingpong_table 0 .1 0
pinball        w sf 1 | ~pinball 0 w 0
jukebox        w sf 1 | ~jukebox 0 w 0
dinghy         k p  1 | ~dinghy 0 .05 90
rubble         k m  1 | broken_slabs|cinder_block 0 w 0; wheelbarrow?.6 1.5 .05 0
"""
LEANS = "c g f s m p h".split()
KEEP = {"greenery": 3, "bench": 2}                                                         # so often may a face have it
GREEN = "garden_gnome pinwheel solar_light bed_sign glazed_animal wind_spinner garden_orb".split()


def parts(text, cat):
    res = []
    for q in text.split(";"):
        kind, u, v, turn = q.split()
        mark = kind[0] if kind[0] in "!~=" else ""
        while kind[0] in "!~=":
            kind = kind[1:]
        kind, _, p = kind.partition("?")
        kind, _, looks = kind.partition(":")
        l = [int(a) for a in looks.split(",")] if "," in looks or looks.isdigit() else list(range(int(looks.split("-")[0]), int(looks.split("-")[1]) + 1)) if looks else None
        names = [k for k in kind.split("|") if k in cat]
        if names and float(p or 1) > 0:
            res.append((names, l, float(p or 1), float(u), v, math.radians(float(turn)), mark == "="))
    return res


def book(cat):
    B = []
    for line in STORIES.strip().split("\n"):
        head, _, text = line.partition("|")
        *name, zone, tags, w = head.split()
        first = text.split()[0]
        l = parts(text, cat)
        if l and first.lstrip("!~=").partition("?")[0].partition(":")[0].split("|")[0] in cat:
            B.append(dict(name=" ".join(name), zone=zone, tags=tags, w=float(w), level="!" in first, rare="~" in first, parts=l))
    return B


def faces(front, homes):
    """the sides of blocks: [(key, [front, ...])] of fronts of homes that go on in one line, gaps up to 14 m"""
    F = [f for f in front if f[0]["use"] in homes and 2.4 <= f[8] <= HIGH and f[5] >= 2.2]
    if not F:
        return []
    M = np.array([f[2] + f[3] * f[5] / 2 for f in F])
    N, L = np.array([f[4] for f in F]), np.array([f[5] for f in F])
    Q = cKDTree(M).query_pairs(26, output_type="ndarray")
    d = M[Q[:, 1]] - M[Q[:, 0]]
    n = N[Q[:, 0]]
    along, off = np.abs(d[:, 0] * n[:, 1] - d[:, 1] * n[:, 0]), np.abs((d * n).sum(1))
    ok = ((n * N[Q[:, 1]]).sum(1) > .95) & (off < 4.5) & (along - (L[Q[:, 0]] + L[Q[:, 1]]) / 2 < 14)
    Q = Q[ok]
    c = connected_components(coo_matrix((np.ones(len(Q)), (Q[:, 0], Q[:, 1])), shape=(len(F), len(F))), directed=False)[1]
    G = {}
    for i in np.argsort(c, kind="stable"):
        G.setdefault(c[i], []).append(F[i])
    res = []
    for l in G.values():
        n = l[0][4]
        t = np.array([n[1], -n[0]])
        l.sort(key=lambda f: (f[2] + f[3] * f[5] / 2) @ t)
        m = np.mean([f[2] for f in l], 0)
        res.append(((round(float(m[0])), round(float(m[1]))), l))
    return sorted(res, key=lambda r: r[0])


class Teller:
    def __init__(self, P, Scene, B):
        self.P, self.Scene, self.B, self.told, self.m, self.worn, self.lines = P, Scene, B, {}, masks(), {}, {}

    def look(self, kind, p, looks, *key):
        """one of these looks that no story within 300 m has shown yet, or the one that is farthest away"""
        l = list(looks) if looks else list(range(self.P.cat[kind]["looks"]))
        had = self.worn.setdefault(kind, [])
        d = {q: 300.0 for q in l}
        for x, q in had:
            if q in d:
                d[q] = min(d[q], float(np.hypot(*(x - p))))
        far = max(d.values())
        l = [q for q in l if d[q] >= far - 1]
        q = l[int(rnd("new", *key) * len(l))]
        had.append((np.asarray(p, float), q))
        return q

    def kerb(self, f, s):
        """the line of the kerb before this place of a front (to a quarter of a metre): how far out it is, or None"""
        k = (id(f), round(s * 4))
        if k not in self.lines:
            self.lines[k] = self._kerb(f, round(s * 4) / 4)
        return self.lines[k]

    def _kerb(self, f, s):
        p, n, d = f[2] + f[3] * s, f[4], f[8]
        v = d - 1.6
        if self.m.curb(*(p + n * v)) >= 0:
            return None
        while v < d + 1.6:
            v += .08
            if self.m.curb(*(p + n * v)) > 0:
                return v
        return None

    def paved(self, p):
        return items_ground.name(p) in ("sidewalk", "paved")

    def spot(self, f, s, zone, half, deep):
        """-> origin and the direction away from wall or kerb, or None: it wouldn't fit there"""
        P, u, n = self.P, f[3], f[4]
        v = self.kerb(f, s)
        if v is None or v < deep + FREE + (.12 if zone == "w" else .30):
            return None
        a = f[2] + u * s
        o, out = (a + n * .02, n) if zone == "w" else (a + n * (v - .24), -n)
        E = np.linspace(-half, half, max(2, int(half * 2 / .55) + 1))
        for e in (-half, 0, half):
            if not self.paved(o + u * e + out * .25) or not self.paved(o + u * e + out * (deep + .9)):
                return None
        if zone == "k":
            if any(self.m.curb(*(o + u * e)) > -.05 for e in (-half - .2, half + .2)) or any((abs(q[0] - o[0]) < 6 and abs(q[1] - o[1]) < 6) for q in getattr(P, "halts", ())):
                return None
        r = min(.30, deep / 2)
        rows = np.arange(r, max(deep - r, r) + .01, .5)
        if not all(P.free(o + u * e + out * w, r) for e in E for w in rows):
            return None
        return (o, out) if P.passage(o, u, out, half, deep, FREE - .05, keep=False) else None

    def tell(self, story, f, s, key):
        P, cat = self.P, self.P.cat
        L = []
        for i, (names, looks, p, u, v, turn, flat) in enumerate(story["parts"]):
            if rnd("part", *key, i) < p:
                k = names[int(rnd("kind", *key, i) * len(names))]
                c = cat[k]
                side = abs(math.sin(turn)) > .7
                lo, hi = (min(-c["max"][0], c["min"][0]), c["max"][0]) if side else (c["min"][2], c["max"][2]) if math.cos(turn) > 0 else (-c["max"][2], -c["min"][2])
                w = (c["max"][2] - c["min"][2] if side else c["max"][0] - c["min"][0]) / 2
                at = -lo + .02 if v == "w" else float(v) - (lo if i == 0 or float(v) < .12 else 0)
                L.append((k, looks, u, at, turn, w, at + hi, flat, i))
        flip = -1 if rnd("flip", *key) < .5 else 1
        L = [(k, l, u * flip, *r) for k, l, u, *r in L]
        q = [a for a in L if not a[7]]
        lo, hi, deep = min(a[2] - a[5] for a in q), max(a[2] + a[5] for a in q), max(a[6] for a in q)
        half, mid = (hi - lo) / 2, (hi + lo) / 2
        if story["zone"] == "w" and not half - .1 < s < f[5] - half + .1:
            return False
        got = self.spot(f, s, story["zone"], half, deep)
        if got is None:
            return False
        o, out = got
        if story["level"]:
            h = on_ground([o - f[3] * .8, o + f[3] * .8, o + out * .2, o + out * 1.2])
            if abs(h[0] - h[1]) > .10 or abs(h[2] - h[3]) > .06:
                return False
        S = self.Scene(P, o, out, key, "story")
        sign = 1 if S.along @ f[3] > 0 else -1
        for k, looks, u, at, turn, w, d, flat, i in L:
            look = self.look(k, o, looks, *key, i)
            if flat:
                p = S.at(sign * (u - mid), at + 1.2)
                if P.free(p, 1.2, True):
                    P.put(k, p, None, S.head + (rnd("j", *key, i) - .5) * .5, (*key, i), "story", None, .001)
            elif not S.put(k, sign * (u - mid), at, turn, look, jitter=.05 if at < .7 else .12) and i == 0:
                return False
        P.passage(o, f[3], out, half, deep, FREE)
        return True


def quiet(key):
    """hardly anything stands on a third of all faces"""
    return rnd("quiet", *key) < .34


def handful(T, key, l):
    """the stories of one face"""
    P, n = T.P, 0
    total = sum(f[5] for f in l)
    if total < 9:
        return 0
    lean = [LEANS[int(rnd("lean", *key, i) * len(LEANS))] for i in range(2)]
    c = np.mean([f[2] for f in l], 0)
    deck = []
    for i, b in enumerate(T.B):
        w = b["w"] * (3.2 if lean[0] in b["tags"] else 1) * (2 if lean[1] in b["tags"] else 1) * (.06 if b["rare"] else 1)
        deck += [(-math.log(max(1e-9, rnd("deal", *key, i, q))) / w * (1 + q), i, q) for q in range(KEEP.get(b["name"], 1))]
    deck.sort()
    want = total / 19 * (.6 + .95 * rnd("much", *key))
    want = int(rnd("more", *key) < .4) if quiet(key) else int(want) + (rnd("more", *key) < want % 1) or 1
    cum = np.cumsum([f[5] for f in l])
    for _, i, q in deck:
        if n >= want:
            break
        b = T.B[i]
        far = 1500 if b["rare"] else 300
        for a in range(9):
            t = rnd("where", *key, i, q, a) * cum[-1]
            j = int(np.searchsorted(cum, t))
            f = l[min(j, len(l) - 1)]
            s = t - (cum[j - 1] if j else 0)
            if b["name"] not in KEEP and any(np.hypot(*(x - f[2])) < far for x in T.told.get(i, ())):
                continue
            if T.tell(b, f, float(np.clip(s, .2, f[5] - .2)), (*key, i, q, a)):
                T.told.setdefault(i, []).append(f[2] + f[3] * f[5] / 2)
                T.n[b["name"]] = T.n.get(b["name"], 0) + 1
                T.where.append([b["name"], b["zone"], round(float((f[2] + f[3] * s)[0]), 1), round(float((f[2] + f[3] * s)[1]), 1), [round(float(q), 3) for q in f[4]], round(float(f[8]), 2), list(key)])
                n += 1
                break
    return n


def bin_day(T, key, l):
    """The bins of every house stand at the kerb, their handles to the house."""
    P, n, seen = T.P, 0, set()
    for m, f in enumerate(l):
        if f[0]["id"] in seen or rnd("out", *key, m) > .80:
            continue
        for a in range(6):
            s = f[5] * rnd("at", *key, m, a)
            set_ = ["bin_black", "bin_blue", "bin_green"][: 3 if rnd("three", *key, m) < .8 else 2]
            half = len(set_) * .36
            got = T.spot(f, s, "k", half, .95)
            if not got:
                continue
            S = T.Scene(P, got[0], got[1], (*key, "bin", m), "bin day")
            if rnd("mix", *key, m) < .5:
                set_ = set_[::-1]
            for i, k in enumerate(set_):
                S.put(k, (i - (len(set_) - 1) / 2) * .70 + .05 * (rnd("g", *key, m, i) - .5), .50 + .06 * rnd("v", *key, m, i), math.pi, clear=False, jitter=.10)
                n += 1
            seen.add(f[0]["id"])
            e = rnd("extra", *key, m)
            if e < .30:
                S.put("cardboard_bundle" if e < .15 else "yard_waste" if e < .22 else "trash_bags", (half + .75) * (1 if rnd("es", *key, m) < .5 else -1), .5, math.pi)
            P.passage(got[0], f[3], got[1], half, .95, FREE)
            break
    return n


def borders(T, key, l, trees, at):
    """What people have made round the trees of their face."""
    P, n = T.P, 0
    care, same = (.10 + .62 * rnd("care", *key) ** 1.3) * (.2 if quiet(key) else 1), rnd("same", *key) < .22
    look0, done = int(rnd("bl", *key) * 10), set()
    for f in l:
        mid = f[2] + f[3] * f[5] / 2 + f[4] * f[8] / 2
        for i in at.query_ball_point(mid, f[5] / 2 + f[8]):
            p = trees[i][0]
            s, v = (p - f[2]) @ f[3], (p - f[2]) @ f[4]
            if i in done or not -.3 < s < f[5] + .3 or not .5 < v < f[8] + .4 or not T.paved(p + f[3] * 1.3):
                continue
            done.add(i)
            if P.bed(p):
                T.why["a bed of its own"] = T.why.get("a bed of its own", 0) + 1
                continue
            k = (*key, "tree", i if False else round(float(p[0]), 1), round(float(p[1]), 1))
            out = -f[4]
            if rnd("border", *k) >= care:
                e = rnd("foot", *k)
                what = "tiny_scene" if e < .05 else "stone_stack" if e < .075 else "painted_rocks" if e < .10 else None
                if what:
                    q = p + out * .62
                    if P.free(q, .22) and P.put(what, q, None, float(np.arctan2(*out)), k, "tree_bed", None, -.004):
                        P.block(q, .35)
                continue
            line = T.kerb(f, float(np.clip(s, 0, f[5])))
            if line is None:
                T.why["no kerb"] = T.why.get("no kerb", 0) + 1
                continue
            c = line - v                                                                    # from the trunk to the kerb
            shift = max(0, .80 - c)
            if shift > .32 or c > 2.2 or v - shift - .62 < FREE:
                w = "at the kerb" if shift > .32 else "far from it" if c > 2.2 else "narrow"
                T.why[w] = T.why.get(w, 0) + 1
                continue
            q, u = p + out * shift, f[3]
            if not all(P.free(q + u * a + out * b, .10) for a in (-.66, .66) for b in (-.5, 0, .5)) or not P.passage(q, u, out, .7, .6, FREE - .05, keep=False):
                T.why["in the way"] = T.why.get("in the way", 0) + 1
                continue
            look = look0 if same else T.look("tree_border", q, None, *k)
            if not P.put("tree_border", q, None, float(np.arctan2(*out)) + (0 if rnd("turn", *k) < .5 else math.pi), k, "tree_bed", look, -.012, size=.95 + .10 * rnd("bs", *k)):
                continue
            n += 1
            P.passage(q, u, out, .7, .6, FREE)
            if rnd("orn", *k) < .30:                                                        # something that somebody has put into it
                kind = GREEN[int(rnd("ok", *k) * len(GREEN))]
                e = q + u * (.36 if rnd("os", *k) < .5 else -.36) + out * (.10 + .2 * rnd("ov", *k))
                P.put(kind, e, None, float(np.arctan2(*out)) + rnd("ot", *k) - .5, (*k, "o"), "tree_bed", None, .07)
            for a in (-.38, .38):
                P.block(q + u * a, .42)
    return n


def cables(T, F):
    """A car is charged at the kerb and the house is on the other side of the pavement: a cable in a ramp of rubber."""
    P, n = T.P, 0
    if "ev_cable" not in P.cat:
        return 0
    m = P.cat["ev_cable"]["looks"]
    for key, l in F:
        for i, f in enumerate(l):
            if rnd("ev", *key, i) > .035:
                continue
            for a in range(5):
                s = f[5] * (.15 + .7 * rnd("evs", *key, i, a))
                v, o = T.kerb(f, s), f[2] + f[3] * s
                q = -1 if v is None else int((v - .10 - 2.4) / .44)
                if not 0 <= q < m or v > 2.4 + .44 * m + .3:
                    continue
                L = 2.4 + .44 * q
                if all(P.free(o + f[4] * d, .22) for d in np.arange(.25, L, .45)) and P.put("ev_cable", o + f[4] * (L / 2 + .01), None, float(np.arctan2(*f[4])), (*key, "ev", i), "story", q, .001):
                    P.block(o + f[4] * .2, .30), P.block(o + f[4] * (L - .2), .35)
                    n += 1
                    break
    return n


def sleeves(T, posts, F):
    """Somebody has knitted for the posts of a face: most of them wear something there, nowhere else any."""
    n = 0
    if not posts or "yarn_sleeve" not in T.P.cat:
        return 0
    at = cKDTree(np.array([p[0] for p in posts]))
    for key, l in F:
        if len(l) < 5 or rnd("yarn", *key) > .045:
            continue
        a, b = l[0][2], l[-1][2] + l[-1][3] * l[-1][5]
        for i in at.query_ball_point((a + b) / 2, np.hypot(*(b - a)) / 2 + 6):
            p, y, h, kind = posts[i]
            v = (p - a) @ l[0][4]
            if 0 < v < 7 and rnd("knit", *key, i) < .7:
                k = (*key, "knit", round(float(p[0]), 1), round(float(p[1]), 1))
                n += bool(T.P.put("yarn_sleeve", p, y, h, k, "story", int(rnd("yl", *k) * 4)))
    return n


def run(P, near, front, trees, posts, homes, Scene, log=print):
    """trees: [(place, height, kind)], posts: [(place, height, heading, kind)]"""
    F = faces(front, homes)
    if near:
        F = [f for f in F if np.hypot(f[0][0] - near[0], f[0][1] - near[1]) < near[2] + 60]
    T = Teller(P, Scene, book(P.cat))
    T.n, T.why, T.where = {}, {}, []
    at = cKDTree(np.array([t[0] for t in trees])) if trees else None
    n = dict(faces=len(F), stories=0, borders=0, bins=0)
    if at is not None:
        for key, l in F:
            n["borders"] += borders(T, key, l, trees, at)
    for key, l in F:
        if rnd("collection", int(key[0] // 260), int(key[1] // 260)) < .11:
            n["bins"] += bin_day(T, key, l)
    for key, l in F:
        n["stories"] += handful(T, key, l)
    n["sleeves"], n["cables"] = sleeves(T, posts, F), cables(T, F)
    log("stories", n, "trees without a border:", T.why, dict(sorted(T.n.items(), key=lambda q: -q[1])))
    if os.environ.get("STORIES"):                                                          # where they are, to look at them
        with open(os.environ["STORIES"], "w") as f:
            json.dump(T.where, f)
    return n
