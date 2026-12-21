"""What gives way to nobody: a box for each thing on the ground that a car or somebody on foot runs into.

  python items_solid.py folder     -> folder/solid/{tile}.bin; items_place.py calls it at its end. ITEMS_OUT: the library whose sizes count.

Five whole numbers of 16 bits for each box: x and z in the tile and the length and width in centimetres, the heading of its length in 1/10000 (its length runs along sin h, cos h). src/world/items.ts reads them (`solids`).
Only what stands with its foot on the ground and is stiff and heavy enough: no plants, nothing soft, nothing that one can walk through or under (frames, tents, nets), nothing in houses, no litter.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

import items_ground
from common import OUT
from streets_base import ground as on_ground

GROUPS = {"art", "bikes", "bins", "building material", "bulk", "cabinet", "carts", "counter", "food", "food trucks", "furniture", "harbour", "household", "market", "ornament", "park", "parking", "petrol", "planter", "post", "roadwork",
          "rock", "seating", "shed", "shop front", "shop goods", "site", "stall", "store", "street", "trade", "transit", "trash", "trucks", "wheels", "wood", "work", "yard", "yard goods", "café", "playground", "sport", "electronics", "laundry",
          "church", "entrance", "deliveries", "garden", "music", "film", "play", "give", "table", "beds"}
NOT = {"market_tent", "patio_umbrella", "pergola", "garden_arch", "covered_walk", "scaffold", "caution_tape", "park_swing", "monkey_bars", "climbing_dome", "rope_pyramid", "play_tower", "balance_posts", "basketball_hoop", "court_hoop", "court_fence",
       "tennis_net", "volleyball_net", "soccer_goal", "backstop", "skate_ramp", "traffic_cone", "gate_arm", "height_bar", "lot_lamp", "canopy_post", "price_sign", "folding_chair", "monobloc_chair", "cafe_chair", "bar_stool", "hammock", "prayer_flags",
       "umbrella", "crew_break", "grade_stakes", "orange_net", "hand_truck", "grocery_bag", "bird_feeder", "bird_house", "flamingo", "yard_art", "tree_bag", "tree_guard", "koi_pond", "sod_pallet", "gardener_kit", "tarp_heap", "work_sign", "sandwich_board",
       "rope_stanchion", "moored_sail", "cormorant", "pelican", "sea_lion", "pile_cluster", "dinghy", "buoy", "fishing_rods", "life_ring", "disc_basket", "golf_bag", "wetsuit_rail", "crowd_barrier", "survey_tripod", "film_light", "manhole_work", "gutter_ramp",
       "bread_trays", "cardboard_bundle", "yard_waste", "dugout", "agility_set", "swing_seat", "xmas_tree", "paddling_pool", "parklet", "picnic_blanket", "spinner", "splice_tent", "play_hoops", "dog_bar", "tree_border", "kerb_garden"}


def boxes(folder, log=print):
    cat = json.loads((Path(os.environ.get("ITEMS_OUT") or OUT.parent / "assets/items") / "catalogue.json").read_text())
    ok = {k for k, c in cat.items() if c["group"] in GROUPS and k not in NOT and not c.get("mount") and c["size"][1] >= .5 and c["size"][0] * c["size"][2] >= .16 and min(c["size"][0], c["size"][2]) >= .2}
    d = Path(folder) / "solid"
    d.mkdir(exist_ok=True)
    n, there = 0, set()
    for f in sorted(Path(folder).glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        t = json.loads(f.read_text())
        R = [(t["kinds"][r[0]], r) for r in t["rows"] if t["kinds"][r[0]] in ok]
        out = np.zeros((0, 5))
        if R:
            c = [cat[k] for k, _ in R]
            s = np.array([r[6] if len(r) > 6 and np.isscalar(r[6]) else 1. for _, r in R])
            lo, hi = (np.array([q[e] for q in c], float) for e in ("min", "max"))
            half = np.array([q["half"][min(r[1], len(q["half"]) - 1)] if q.get("half") else (q["max"][0] - q["min"][0]) / 2 for q, (_, r) in zip(c, R)])      # of this look
            x, y, z, h = (np.array([r[e] for _, r in R], float) for e in (2, 3, 4, 5))
            mx, mz = (lo[:, 0] + hi[:, 0]) / 2 * s, (lo[:, 2] + hi[:, 2]) / 2 * s
            x, z = x + np.cos(h) * mx + np.sin(h) * mz, z - np.sin(h) * mx + np.cos(h) * mz
            P = np.column_stack([x + i * 256, z + j * 256])
            g = on_ground(P)
            top = hi[:, 1] * s
            keep = (np.abs(y - g) < .45) & (y + top > g + .42) & np.array([items_ground.name(p) not in ("house", "water") for p in P])
            L, W = 2 * half * s, (hi[:, 2] - lo[:, 2]) * s
            turn = L > W                                                              # the heading goes along the longer side
            h = np.where(turn, h + np.pi / 2, h)
            h = (h + np.pi) % (2 * np.pi) - np.pi
            L, W = np.where(turn, L, W), np.where(turn, W, L)
            out = np.column_stack([x * 100, z * 100, h * 1e4, L * 96, W * 94])[keep]       # corners are never quite full
        b = np.clip(np.round(out), -32767, 32767).astype("<i2")
        (d / f"{f.stem}.bin").write_bytes(b.tobytes())
        there.add(f.stem)
        n += len(b)
    for f in d.glob("*.bin"):
        if f.stem not in there:
            f.unlink()
    log("boxes to run into", n, "of", len(ok), "kinds")
    return n


if __name__ == "__main__":
    boxes(sys.argv[1])
