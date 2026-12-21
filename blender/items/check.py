"""Read every item file back and test it against docs/ITEMS.md.

  venv/bin/python blender/items/check.py [--live]       the staging folder, or what the game reads; exits 1 when something is wrong
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "pipeline"), str(Path(__file__).resolve().parent)]
import itemlib  # noqa: E402
import sfm  # noqa: E402

A = REPO / "public/assets/items" if "--live" in sys.argv else Path(os.environ.get("ITEMS_OUT") or Path.home() / "scratch-ref/sf-drive/work/items/stage")
WANT = {"position": (np.float32, 3), "normal": (np.int8, 4), "uv": (np.float32, 2), "itint": (np.uint8, 4), "isurf": (np.uint8, 4)}
PLACES = set("stoop sidewalk_home sidewalk_shop cafe restaurant grocery kerb_bulk alley construction street_work tree_bed bus_stop encampment park playground yard "
             "driveway roof fire_escape balcony window_sill loading_dock parking_lot waterfront market office_lobby car_interior wall_door wall_low wall_high wall_shop sidewalk_flat shop_awning shop_blade shop_fascia shop_window cafe_inside front_yard yard_edge wall_climb lamp_post car_repair".split())
WHOLE = {"school_bus", "tour_bus", "service_bus", "shuttle_coach", "backhoe", "mobile_crane", "pump_truck", "asphalt_paver", "box_truck", "dump_truck", "flat_truck", "refuse_truck", "fire_engine", "ambulance", "tow_truck", "bucket_truck", "mixer_truck", "tank_truck", "sweeper_truck", "armored_truck", "parking_cart", "parklet", "flower_stand", "market_tent", "cart_corral", "cart_row", "play_tower", "heart_sculpture", "price_sign", "street_garland", "food_truck", "semi_trailer", "tyre_rack", "can_cart", "dj_table", "drum_set", "geese", "parrots", "reel_trailer", "roll_cage", "taco_stand", "tow_compressor", "wood_chipper", "pinatas", "seedling_table", "skid_steer", "road_roller", "mahjong_table", "paleta_cart", "ducks", "garden_oven", "street_toilet", "street_kiosk", "utility_cart", "ride_mower", "farm_table", "trash_compactor", "camera_trailer"}      # a scene each, and only a few dozen of them in the city
OWN_ORIGIN = {"court_hoop", "dog", "fishing_rods", "flex_posts", "gate_arm", "lot_lamp", "gutter_ramp", "dried_goods", "pile_cluster", "parklet", "flower_stand", "court_fence", "tower_crane", "building_frame", "street_garland", "buoy", "wire_shoes", "wig_heads", "bulk_bag"} # built to the kerb or to a line: items_sites.py and items_courts.py know where
PAINTED = {"yard_games"}      # flat work on the ground: nothing to leave out of it, and there are few
LETTERED = {"blade_box", "marquee", "price_sign", "scoreboard", "theatre_blade", "rail_banner", "feather_flag", "house_flag", "shop_letters", "lot_sign", "seedling_table", "cargo_trailer"}      # large letters stay whole in the coarse forms
HANGS = {"pendant_lamps", "paper_lanterns", "canopy_light", "street_garland"}      # the origin is the ceiling
bad = []


def need(ok, *msg):
    if not ok:
        bad.append(" ".join(map(str, msg)))


def main():
    cat = json.loads((A / "catalogue.json").read_text())
    layers = json.loads((A / "surf/layers.json").read_text())["layers"]
    lab = json.loads((A / "labels.json").read_text())
    need(len(layers) <= 32, "more than 32 surfaces")
    need(lab["sheets"] <= 5, "more than 5 label sheets")
    for n in range(len(layers)):
        need(all((A / f"surf/{n}_{k}.webp").exists() for k in "cdh"), "surface files missing for", layers[n]["name"])
    seen, tris, vol = {}, [0, 0, 0], 0
    for pk in sorted({c["pack"] for c in cat.values()}):
        f = A / f"lib/{pk}.sfm"
        vol += f.stat().st_size
        bad.extend(itemlib.compare(A / "lib", ms := sfm.read(f)))
        for m in ms:
            nm, mt = m["name"], m["material"]
            kind, look, lod = nm.rsplit(".", 2)
            need((nm, mt) not in seen, "twice:", nm, mt)
            need(kind in cat, "not in the catalogue:", nm)
            need(mt in ("item", "item_cut", "glow"), nm, "material", mt)
            for k, (t, s) in WANT.items():
                need(k in m and m[k].dtype == t and m[k].shape[1] == s, nm, "attribute", k)
            p, i, q = m["position"], m["index"], m["isurf"]
            need(np.isfinite(p).all() and np.isfinite(m["uv"]).all(), nm, "not finite")
            need(i.max() < len(p), nm, "index out of range")
            l = q[i][:, :, 0]
            need((l[:, 0] == l[:, 1]).all() and (l[:, 0] == l[:, 2]).all(), nm, "a triangle mixes surfaces")
            need(((l < len(layers)) | (l > 255 - lab["sheets"])).all(), nm, "unknown surface", sorted(set(l.ravel())))
            n = m["normal"][:, :3].astype(float) / 127
            need((np.abs(np.linalg.norm(n, axis=1) - 1) < .05).all(), nm, "normals not of length 1")
            c = np.cross(p[i[:, 1]] - p[i[:, 0]], p[i[:, 2]] - p[i[:, 0]])
            d = (c * n[i].mean(1)).sum(1)
            if mt != "item_cut":  # winding as in the ground files: the cross product points inwards
                w = np.linalg.norm(c, axis=1)
                need(kind == "cat" or (w * (d > 0)).sum() < {"l0": .02, "l1": .10, "l2": .3}[lod] * w.sum(), nm, f"{(w * (d > 0)).sum() / w.sum():.0%} of the surface is wound the wrong way")
            seen[nm, mt] = (len(i), p.min(0), p.max(0))
            tris[int(lod[1])] += len(i)
    for k, c in cat.items():
        lo, hi = np.full(3, 9e9), np.full(3, -9e9)
        for n in range(c["looks"]):
            t = [0, 0, 0]
            a, b = np.full(3, 9e9), np.full(3, -9e9)
            for lod in (0, 1, 2):
                g = [seen[x] for x in ((f"{k}.v{n}.l{lod}", m) for m in ("item", "item_cut", "glow")) if x in seen]
                need(g, k, "look", n, "lod", lod, "missing")
                t[lod] = sum(x[0] for x in g)
                if lod == 0 and g:
                    a, b = np.min([x[1] for x in g], 0), np.max([x[2] for x in g], 0)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
            if c["group"] == "paint":      # flat, drawn for each form
                need(t[0] <= 8050 and t[1] <= 2250 and t[2] <= 950 and -.001 < a[2], k, n, "has", t, "triangles")
                continue
            tall = c["group"] == "skyline"      # a few of them in the city, seen from far away
            big = 24500 if k in WHOLE or tall or k == "produce_tiers" else 20500 if k in ("food_models", "trinket_bins", "plant_swap", "kerb_garden", "tree_border") else 14500      # finish() lets a thing keep up to 1.6 times its budget rather than cut its round parts to octagons
            need((10 if k in ("digit", "yard_plaque") else 60 if tall or "mount" in c or "sidewalk_flat" in c["places"] or k in HANGS else 40 if k == "gutter_ramp" else 140) <= t[0] <= big, k, n, "LOD0 has", t[0], "triangles")
            need(k == "digit" or t[1] >= min(12, t[0] * .3), k, n, "has a coarse form of", t[1], "triangles")
            huge = 2.55 < max(c["size"]) and not tall       # itemkit.roomy
            need(t[1] <= max(400, min(1700, t[0] * .65) if t[0] < 3000 else 0, min(7500 if max(c["size"]) > 5 else 5700, t[0] * (.46 if k == "marquee" else .42)) if huge else 0, 7500 if tall else 2200 if k in PAINTED else min(4200, max(t[0] * (.75 if k in LETTERED else .57), 900))), k, n, "the coarse form has", t[1], "of", t[0], "triangles")
            need(t[2] <= (4500 if tall else 5000 if max(c["size"]) > 5 else 2500 if k in LETTERED else 950 if k == "street_garland" else 1100 if k in ("boxed_tree", "tree_border") else max(120, min(2400 if max(c["size"]) > 5 else 1600 if huge else 850, t[0] * .25), min(500, t[0] * .33))) or c["size"][1] < .03, k, n, "the far form has", t[2], "of", t[0], "triangles")
            if "mount" in c:
                need((-1.2 if k == "swing_stage" else -.75 if k.startswith("hanging_") else -.2) < a[2] <= .03, k, n,      # its beams lie on the roof
                     f"is {a[2]:.3f} m away from its wall")
                continue
            if k.startswith("rail_"):          # over the rail of a fire escape, the origin is its top
                need(-1.05 < a[1] < -.05 and -.05 < b[1] < .75 and -.4 < a[2] and b[2] < .4, k, n, "does not hang on its rail", a.round(2), b.round(2))
                continue
            need(tall or k in ("pile_cluster", "buoy", "wire_shoes", "tree_swing") or (-.01 < b[1] < .01 if k in HANGS else -.04 < a[1] < .005), k, n, f"stands at y = {a[1]:.3f}")
            if "sidewalk_flat" in c["places"]:
                need(b[1] <= .0125, k, n, f"is {b[1]:.3f} m thick")
            need(k in OWN_ORIGIN or tall or abs(a[0] + b[0]) < .01 and abs(a[2] + b[2]) < .01, k, n, "is not centred on its origin")
        need(np.allclose(hi - lo, c["size"], atol=.004), k, "size does not match", (hi - lo).round(3), c["size"])
        need(set(c["places"]) <= PLACES | {"garage_top"}, k, "places", set(c["places"]) - PLACES)
        need(c["group"], k, "has no group")
    want = {f"{k}.l{n}.sfm" for k in cat for n in (1, 2)} | {f"{k}.v{n}.l0.sfm" for k, c in cat.items() for n in range(c["looks"])}
    have = {f.name: f.stat().st_size for f in (A / "lib").glob("*.l[012].sfm") if not f.name.startswith(("near_", "far_", "start_", "first_", "far.l2"))}      # those are bundle.py's
    need(want == set(have), "small files missing or left over:", sorted(want ^ set(have))[:8])
    looks = sum(c["looks"] for c in cat.values())
    print(f"{len(cat)} kinds, {looks} looks, triangles on average {tris[0] / looks:.0f} fine, {tris[1] / looks:.0f} coarse, {tris[2] / looks:.0f} far, lib {sum(have.values()) / 1e6:.1f} MB in {len(have)} files (packs {vol / 1e6:.1f} MB)")
    print("\n".join(bad[:60]) or "all good")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
