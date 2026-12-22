"""What the ground is under a point, for the things of docs/ITEMS.md: name(p) with p (n, 2).

  python items_ground.py [folder with placements]      counts per kind and surface, and what stands where it doesn't belong

lawn and paved are the two sides of `lot` (src/world/lawn.ts: a lot has a lawn where the picture from the air is green), bed = soil or lawn of a front yard
(ground_yards.py; those before shops are paved, though: ground_yards_paved.pkl), soil also a steep piece or a strip of a lot where something grows (ground_lot_banks.pkl), asphalt = a car park or what ground_lots.py made one of, front yards too."""
import json
import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely

from common import CORE, OUT, WORK

NAMES = ["paved", "road", "sidewalk", "median", "park", "soil", "water", "path", "house", "asphalt", "lawn", "bed"]
SOFT = {"park", "soil", "lawn", "bed", "median"}


KIND = dict(lot=0, road=1, sidewalk=2, brick=2, tactile=2, curbtop=2, median=3, grass=4, dirt=5, rock=5, ivy=5, weeds=5, meadow=5, water=6, path=7, pitch=7, parking=9)


@lru_cache(1)
def base():
    """Trees of the ground's faces and of the front yards' beds, and how green the picture is."""
    from PIL import Image

    s = [f for f in pickle.loads((WORK / "surfaces.pkl").read_bytes())["faces"]]
    y = pickle.loads((WORK / "ground_yards.pkl").read_bytes())["faces"]
    q = WORK / "ground_yards_paved.pkl"
    bare = pickle.loads(q.read_bytes()) if q.exists() else ()
    a = np.asarray(Image.open(OUT / "aerial.jpg").convert("RGB"), np.float32)[::-1]
    n = a.shape[0] // 4
    a = (a.reshape(n, 4, n, 4, 3).mean((1, 3)) / 255) ** 2.2
    g = (2 * a[..., 1] - a[..., 0] - a[..., 2]) / np.maximum(a[..., 1], .02) * 2.2
    t = shapely.STRtree([f[2] for f in s])
    shapely.prepare(t.geometries[shapely.get_num_coordinates(t.geometries) > 30])
    return t, np.array([KIND[f[3]] for f in s]), shapely.STRtree([q["poly"] for q in y]), np.array([11 if q["name"] == "lot" and q["kind"] in ("bed", "flush") and q["yard"] not in bare else 0 for q in y]), g


@lru_cache(1)
def tarred():
    """The pieces of the lots that ground_mesh.py draws as asphalt."""
    f = WORK / "ground_lots.pkl"
    t = shapely.STRtree([p for p, what, *_ in (pickle.loads(f.read_bytes()) if f.exists() else ()) if what == "parking"])
    shapely.prepare(t.geometries)
    return t


@lru_cache(1)
def planted():
    """The banks of the lots that GROUND has planted."""
    f = WORK / "ground_lot_banks.pkl"
    t = shapely.STRtree([q[0] for q in (pickle.loads(f.read_bytes()) if f.exists() else ())])
    shapely.prepare(t.geometries)
    return t


def on_ground(p, walk=True):
    """Height of the ground under a point: streets_base.ground, but on a wild slope the mesh also where the coarse grid of heights is far off it (up to 5 m on a cliff, there plants hung in the air).
    On paving a large difference means a deck or a stair above or below, and there the grid is right. walk=False: the road, also under the pavement."""
    from ground_height import ground_y
    from streets_base import H, ground

    p = np.asarray(p, float).reshape(-1, 2)
    y = ground(p, walk)
    if not walk:
        return y
    m = ground_y(p[:, 0], p[:, 1])
    far = np.isfinite(m) & (np.abs(m - H.sample(p[:, 0], p[:, 1])) >= 1.5)
    k = np.flatnonzero(far & (np.abs(m - y) < 8))
    if len(k):
        k = k[np.isin(code(p[k]), [4, 5, 10, 11])]
        y[k] = m[k]
    return y


def code(p):
    p = np.asarray(p, float).reshape(-1, 2)
    t, kind, yt, yk, g = base()
    pt = shapely.points(p)
    c = np.full(len(p), 8, np.uint8)                       # in no face at all: a house, there is no ground
    a, b = t.query(pt, predicate="intersects")
    c[a] = kind[b]
    n = g.shape[0]
    u, v = (((p[:, k] - CORE[k]) / (CORE[2 + k] - CORE[k]) * n).astype(int).clip(0, n - 1) for k in (0, 1))
    lot = c == 0
    c[lot & (g[v, u] > .325)] = 10
    a, b = yt.query(pt, predicate="intersects")
    a, b = a[lot[a]], b[lot[a]]
    c[a] = yk[b]
    a, _ = tarred().query(pt, predicate="intersects")
    c[a[lot[a]]] = 9
    a, _ = planted().query(pt, predicate="intersects")
    c[a[lot[a]]] = 5
    return c


def name(p):
    """The same for one point, quicker."""
    t, kind, yt, yk, g = base()
    x, z = float(p[0]), float(p[1])
    pt = shapely.Point(x, z)
    c = 8
    for i in t.query(pt):
        if shapely.intersects_xy(t.geometries[i], x, z):
            c = kind[i]
            break
    if c == 0:
        for i in planted().query(pt):
            if shapely.intersects_xy(planted().geometries[i], x, z):
                return "soil"
        for i in tarred().query(pt):
            if shapely.intersects_xy(tarred().geometries[i], x, z):
                return "asphalt"
        for i in yt.query(pt):
            if shapely.intersects_xy(yt.geometries[i], x, z):
                return NAMES[yk[i]]
        n = g.shape[0]
        u, v = (min(n - 1, max(0, int((q - CORE[k]) / (CORE[2 + k] - CORE[k]) * n))) for k, q in ((0, x), (1, z)))
        c = 10 if g[v, u] > .325 else 0
    return NAMES[c]


# what only stands on soil or a lawn, and what never does
GREEN = set("mushrooms marker_flags lawn_sprinkler tiki_torches shepherd_hook wind_spinner garden_obelisk agapanthus agave calla_lily canna calathea_clump cordyline elephant_ear fern_clump flax grass_clump bunch_grass ground_cover flower_spikes gazania_patch hydrangea lavender_bush periwinkle_patch rose_bush succulent_bed shrub_round bed_edging "
            "echium nasturtium poppies fuchsia camellia rhododendron ceanothus mexican_sage princess_flower angel_trumpet dahlias sunflowers strelitzia tree_fern banana_plant pampas_grass bamboo_clump horsetail prickly_pear "
            "column_cactus yucca aeonium ice_plant blue_fescue euphorbia protea lemon_tree japanese_maple pompon_tree spreading_juniper artichoke stepping_stones river_stones lawn_mower lawn_sign flamingo pinwheel solar_light hedge_low hedge_mid hedge_tall picket_fence picnic_blanket chicken_coop koi_pond gopher_mounds cattails "
            "wild_radish naked_ladies monkeyflower douglas_iris matilija_poppy kangaroo_paw lomandra hot_poker foxglove hollyhock cosmos cranesbill sea_thrift ground_mat grevillea rockrose lantana nandina breath_of_heaven variegated_shrub".split())
HARD = set("ev_charger vending_machine ice_freezer propane_cage donation_bin parcel_locker news_box bike_stand motorbike moped trench_drain manhole_lid pull_box vault_lights cellar_door valet_stand mop_bucket cafe_table cafe_chair stock_cart keg_stack bread_trays old_appliance trash_compactor camera_trailer street_toilet street_kiosk fire_alarm cistern_ring cistern_lid".split())


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "items"
    cat = json.loads((Path(os.environ.get("ITEMS_OUT") or OUT.parent / "assets/items") / "catalogue.json").read_text())
    P, K = [], []
    fix = {}
    for t, rows in json.loads(Path(os.environ.get("FIXTURES") or WORK / "fixtures.json").read_text()).items():
        fix[t] = {(r[0], *r[2:5]) for r in rows}
    for f in d.glob("*_*.json"):
        i, j = map(int, f.stem.split("_"))
        t = json.loads(f.read_text())
        hung = fix.get(f.stem, ())
        for r in t["rows"]:
            k = t["kinds"][r[0]]
            if (k, *r[2:5]) in hung or cat.get(k, {}).get("mount"):
                continue
            P.append((r[2] + i * 256, r[4] + j * 256)), K.append(k)
    c, K = code(P), np.array(K)
    # the soil round a street tree is no face of its own
    trees = [(r[0] + i * 256, r[2] + j * 256) for f in (OUT / "props").glob("*.json") for i, j in [map(int, f.stem.split("_"))] for k, rows in json.loads(f.read_text()).items() if k.startswith(("tree", "palm")) for r in rows]
    at = shapely.STRtree(shapely.points(trees)).query_nearest(shapely.points(P), max_distance=1.2, return_distance=False, all_matches=False)[0]
    c[at[np.isin(K[at], list(GREEN))]] = 5
    names = sorted(set(K))
    tab = {k: np.bincount(c[K == k], minlength=len(NAMES)) for k in names}
    print(len(K), "things on the ground; all kinds:", dict(zip(NAMES, np.bincount(c, minlength=len(NAMES)).tolist())))
    for title, kinds, bad in (("green things on hard ground", GREEN, [n for n, s in enumerate(NAMES) if s not in SOFT]), ("hard things on soil or lawn", HARD, [n for n, s in enumerate(NAMES) if s in SOFT])):
        print("\n" + title)
        for k in names:
            if k in kinds and tab[k][bad].sum():
                print(f"  {k:18} {tab[k][bad].sum():6} of {tab[k].sum():6}   " + ", ".join(f"{NAMES[n]} {tab[k][n]}" for n in bad if tab[k][n]))
    print("\nin the road, in water or in a house")
    for n in (1, 6, 8):
        l = sorted(((tab[k][n], k) for k in names if tab[k][n]), reverse=True)
        print(" ", NAMES[n], sum(a for a, _ in l), ", ".join(f"{k} {a}" for a, k in l[:14]))
    print("\non asphalt off the street:", ", ".join(f"{k} {tab[k][9]}" for k in sorted(names, key=lambda k: -tab[k][9])[:40] if tab[k][9]))


if __name__ == "__main__":
    main()
