"""Measures modern landmark blocks for blocks.py: outline from OpenStreetMap, the pavement round it and the heights of its roofs from the lidar.

  SF_WORK=~/scratch-ref/sf-drive/work_west ~/scratch-ref/sf-drive/venv/bin/python blender/landmarks/blocks_survey.py
  -> blender/landmarks/blocks_data.json   {name: {ring, ground, levels: [{z, rings}], parts}}   world metres (x east, z north), heights above sea

A block's levels: the lidar's heights inside the outline on a 1 m grid, gathered into steps (peaks of their histogram at least 2.5 m apart);
each step's region is the cells at or above it, as polygons. Small things on the roofs (plant, rails) are left to the script.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as nd
from shapely.geometry import Polygon, box

WORK = Path(os.environ.get("SF_WORK", Path.home() / "scratch-ref/sf-drive/work_west"))
X0G, Z0G = -3884.0, -3628.0
OUT = Path(__file__).with_name("blocks_data.json")
# name: OpenStreetMap ids or names of the outline
BLOCKS = {
    "moscone_west": ["Moscone Convention Center West"],
    "metreon": ["Metreon"],
    "o_farrell_store": ["w32863633"],
    "city_of_paris": ["w332521036"],
    "post_powell_store": ["w32863589"],
    "main_library": ["San Francisco Public Library - Main Library"],
    "moscone_north": ["Moscone Convention Center North"],
    "moscone_south": ["Moscone Convention Center South", "George R Moscone Convention Center"],
    "moscone_ballroom": ["Moscone Convention Center Ballroom"],
    "yerba_buena_arts": ["Yerba Buena Center for the Arts"],
    "yerba_buena_galleries": ["Yerba Buena Center for the Arts Gallery"],
    "contemporary_jewish_museum": ["Contemporary Jewish Museum"],
    "st_patrick_church": ["Saint Patrick Catholic Church"],
    "federal_building": ["Phillip Burton Federal Building & United States Courthouse"],
    "earl_warren": ["Earl Warren Building"],
    "sf_federal_building": ["San Francisco Federal Building"],
    "sf_federal_annex": ["San Francisco Federal Building Annex"],
    "new_mint": ["San Francisco Mint"],
    "caltrain_depot": ["San Francisco 4th & King Street"],
    # towers of the skyline as seen from Twin Peaks and Corona Heights
    "345_california": ["w588355355"],
    "one_rincon_hill": ["w260320982"],
    "marriott_marquis": ["r6483285"],
    "1550_mission": ["w693627612"],
    "fox_plaza": ["w33790323"],
    "one_maritime_plaza": ["w28240176"],
    "50_fremont": ["w288716396"],
    "park_tower": ["w611390934"],
    "1455_market": ["w103538672"],
    "100_van_ness": ["w35174722"],
    "49_south_van_ness": ["w32945902"],
    "nema": ["w285840933"],
    "1275_market": ["w35176298"],
    "parc_55": ["w288512967"],
    "uc_law_tower": ["w256042681"],
    "44_montgomery": ["w32963370"],
    "one_sansome": ["w32963344"],
    "first_market_tower": ["w32946570"],
    "chevron_tower": ["w32963382"],
    "the_avery": ["w693629257"],
    "spear_tower": ["w132238423"],
    "one_front": ["w148710877"],
    "706_mission": ["w693632325"],
    "hilton_tower_2": ["w79375246"],
    "russ_building": ["w129142347"],
}


def main(names):
    osm = pickle.load(open(WORK / "bld_osm.pkl", "rb"))
    ds = np.load(WORK / "dsm05.npy", mmap_mode="r")
    gh = np.load(WORK / "ground_h.npy", mmap_mode="r")
    by = {}
    for q in osm["parts"]:                                  # a tower that OpenStreetMap draws as a part of a larger building, by its id
        by.setdefault(str(q["id"]), []).append(q)
    for q in osm["buildings"]:
        by.setdefault(str(q["id"]), []).append(q)
        if q["tags"].get("name"):
            by.setdefault(q["tags"]["name"], []).append(q)
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in names:
        qs = [q for k in BLOCKS[name] for q in by.get(k, [])]
        foot = shapely.union_all([q["poly"].buffer(0) for q in qs]).simplify(.25)
        x0, z0, x1, z1 = foot.bounds
        i0, i1 = int(np.floor(x0 - X0G)) - 2, int(np.ceil(x1 - X0G)) + 2
        k0, k1 = int(np.floor(z0 - Z0G)) - 2, int(np.ceil(z1 - Z0G)) + 2
        D = np.array(ds[2 * k0:2 * k1, 2 * i0:2 * i1], np.float32)
        D = np.nanmax(D.reshape(k1 - k0, 2, i1 - i0, 2), axis=(1, 3))          # 1 m cells, the highest return
        G = np.array(gh[k0:k1, i0:i1], np.float32)
        xs, zs = X0G + np.arange(i0, i1) + .5, Z0G + np.arange(k0, k1) + .5
        inside = shapely.contains_xy(foot, *np.meshgrid(xs, zs))
        D = nd.median_filter(np.nan_to_num(D, nan=0), 3)
        h = D[inside]
        h = h[h > np.median(G[inside]) + 3]
        hist, edges = np.histogram(h, bins=np.arange(h.min(), h.max() + 1, .5))
        sm = nd.gaussian_filter1d(hist.astype(float), 1.5)
        peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > .04 * sm.max()]
        lv = []
        for i in sorted(peaks, key=lambda i: -sm[i]):
            z = float(edges[i] + .25)
            if all(abs(z - o) > 2.5 for o in lv):
                lv.append(z)
        lv.sort()
        levels = []
        for z in lv:
            m = inside & (D >= z - 1.2)
            m = nd.binary_opening(m, iterations=1)
            cells = [box(xs[c] - .5, zs[r] - .5, xs[c] + .5, zs[r] + .5) for r, c in zip(*np.nonzero(m))]
            if not cells:
                continue
            g = shapely.union_all(cells).intersection(foot).simplify(.6)
            polys = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 25]
            if polys:
                levels.append(dict(z=round(z, 2), area=round(sum(p.area for p in polys)), rings=[[[round(a, 2), round(b, 2)] for a, b in list(p.exterior.coords)[:-1]] for p in polys]))
        ring = [[round(a, 2), round(b, 2)] for a, b in list((foot if foot.geom_type == "Polygon" else max(foot.geoms, key=lambda p: p.area)).exterior.coords)[:-1]]
        gnd = [round(float(gh[int(round(b - Z0G)), int(round(a - X0G))]), 2) for a, b in ring]
        c = foot.centroid
        old[name] = dict(ring=ring, ground=gnd, centre=[round(c.x, 2), round(c.y, 2)], levels=levels,
                         tags={k: v for q in qs for k, v in q["tags"].items() if k in ("height", "building:levels", "roof:shape", "building:material")})
        print(name, len(ring), "corners, ground", min(gnd), max(gnd), "levels", [(l["z"], l["area"]) for l in levels])
    OUT.write_text(json.dumps(old, indent=0))


if __name__ == "__main__":
    main(sys.argv[1:] or list(BLOCKS))
