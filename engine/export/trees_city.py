"""Part `trees@i_j` for any tile of the map (CONTRACT, "The whole map"), first half: the trees of one tile from a fixed library of looks
for the whole city (trees_library.json), ready for engine/export/trees.mjs.

  SF_FINISH=plain SF_TILES="0,0 -11,-14" python -I engine/export/trees_city.py          -> parts_plain/trees@i_j (SF_PARTS stays in force)
  SF_FINISH=fine SF_TILES="-10,-15" python -I engine/export/trees_city.py                 -> parts/trees@i_j (the nine tiles only with SF_NINE=1)
  SF_FINISH=plain python -I engine/export/trees_city.py --library                         grows every look of the library once (and its pictures)

Trees: round7's rows of every tree and palm kind whose origin lies in the tile (the city's street trees), and the trees of the green places
at the tops of the lidar's canopy within OpenStreetMap's outlines: Golden Gate Park's edge, the Panhandle, Buena Vista, Corona Heights, Twin
Peaks, Alamo Square, Dolores Park with its palms and the rest by what they are (park, garden, grass, wood); the redwood grove by the Pyramid.
Looks: the library's (species x heights, young trees, palms), each grown once from its seed in both finishes from the same skeleton, so that a
tree keeps its shape when its tile gets the fine finish. A tree takes a look of its species by its place (a hash of its world position) among
those within 0.8 to 1.25 of the height it should have, scaled to it; nothing depends on which other tiles are made.
Feet: on round7's ground as the plain ground draws it (engine/export/fine/tiles.py). Where GROUND's fine ground of the tile is made, a street
tree stands at the middle of its well (places.json), on its soil, under an iron grate or not. Fine, before GROUND's ground is made: a street
tree on the walk that no bed holds goes where the middle of the well GROUND will make for it lies (fine/build.py tree_wells: moved back from
the road by up to 1 m), so that nothing moves again. Otherwise a tree on paving that has no soil bed gets, by a street, an iron grate laid on
the walk, off the street a bordered bed (items.py lays both from rows.json). Its +x, pruned high, points to the road.
Writes stage.json, stage.bin and rows.json into work/items/trees/<plain|stage>/trees@i_j (GROUND's fine ground and items.py read rows.json
there; SF_TREES_STAGE puts a test's elsewhere) and runs trees.mjs on them.
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trees as T  # noqa: E402
import trees_grow as TG  # noqa: E402
import trees_tex as TT  # noqa: E402

SF, R7, WORK = T.SF, T.R7, T.WORK
REPO = Path(__file__).resolve().parents[2]
CITY = WORK / "city"                                           # the city's OpenStreetMap caches, by tile
TEX = WORK / "tex"
ORIGIN_X, ORIGIN_Z, TILE = 830.0, 2135.0, 256.0
MAP = (-17, 5, -21, 1)                                         # i0, i1, j0, j1
LIBRARY = [tuple(x) for x in json.loads(Path(__file__).with_name("trees_library.json").read_text())["looks"]]
PVERSION = "p4"                                                # of the plain looks in the cache and their meshes' names: change it when they change
PLAIN_TREE = 25_000                                            # triangles of a plain look, at most
PLAIN_TILE = 600_000                                           # of a tile's plain looks, counted once (CONTRACT, "The whole map")
SPEC_OF = {**T.SPEC_OF, "palm_fan": "palm_fan"}
MAXH = T.MAXH
FINISH = os.environ.get("SF_FINISH", "fine")
_T = Path(os.environ["SF_TREES_STAGE"]) if os.environ.get("SF_TREES_STAGE") else None      # a test's stages elsewhere
OUT = {"plain": _T / "plain" if _T else WORK / "plain", "fine": _T / "stage" if _T else WORK / "stage"}   # stages and rows: <OUT>/trees@i_j
# the plain cluster card of each species (trees_tex.cluster_sheet): length, width, branchlets a side, their angle, leaves' spacing (share of a leaf)
PLAIN_CARD = {
    "ficus": (.42, .34, 4, 52, .36), "metrosideros": (.42, .34, 4, 52, .36), "pittosporum": (.48, .38, 4, 50, .30), "brisbane": (.48, .38, 4, 50, .32),
    "plum": (.30, .24, 4, 52, .36), "cherry": (.45, .36, 3, 52, .36), "magnolia": (.65, .50, 3, 50, .38), "plane": (.80, .70, 2, 55, .40),
    "ginkgo": (.40, .32, 3, 55, .45), "eucalyptus": (.70, .50, 3, 40, .22), "poplar": (.40, .32, 4, 52, .40), "olive": (.50, .40, 4, 50, .22),
    "elm": (.55, .44, 4, 50, .25), "redwood": (.75, .42, 4, 62, .20), "cypress": (.60, .45, 4, 50, .22), "pine": (.70, .55, 3, 45, .30),
}

# the same for the cluster cards of the fine finish (cluster_species): more air between the leaves, for there one sees it
CLUSTER_CARD = {k: (*v[:4], round(v[4] * {"cypress": 1.7, "redwood": 1.55, "eucalyptus": 1.35, "pine": 1.35}.get(k, 1.5), 3)) for k, v in PLAIN_CARD.items()}


# the big park trees' crowns are denser than their fine looks have them (Monterey cypress above all): more leaf area for the plain cards
PLAIN_DENSE = {"cypress": 2.2, "pine": 1.7, "eucalyptus": 1.6, "redwood": 1.3}


def tile_of(x, z):
    return math.floor((x - ORIGIN_X + TILE / 2) / TILE), math.floor((z - ORIGIN_Z + TILE / 2) / TILE)


def tile_box(i, j, m=0.0):
    """world x0, z0, x1, z1 of tile i, j, m metres wider each way"""
    x0, z0 = ORIGIN_X + TILE * (i - .5), ORIGIN_Z + TILE * (j - .5)
    return (x0 - m, z0 - m, x0 + TILE + m, z0 + TILE + m)


def hashed(*k):
    return T.hashed(*k)


@contextmanager
def locked(name):
    """one process at a time does what a shared cache needs (ten tiles are made side by side)"""
    f = WORK / "locks" / f"{name}.lock"
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "w") as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(h, fcntl.LOCK_UN)


def write_atomic(f: Path, text: str):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, f)


# ------------------------------------------------------------------ OpenStreetMap: green places and what no trunk may stand on, by tile
GREEN = 20.0                                                   # metres round a tile whose places and paths it keeps


def city_osm():
    """Once for the whole map: the green places (parks, gardens, grass, woods, scrub) and the paths, rings and points no trunk may stand on,
    each kept in the tiles it reaches within GREEN m: work/items/trees/city/{parks,keepout}/i_j.json"""
    done = CITY / "done.json"
    if done.exists():
        return
    with locked("city_osm"):
        if done.exists():
            return
        import osmium
        from pyproj import Transformer
        fwd = Transformer.from_crs(4326, 26910, always_xy=True)
        X0, Z0, _, _ = tile_box(MAP[0], MAP[2])
        _, _, X1, Z1 = tile_box(MAP[1], MAP[3])
        box = (X0 - 200, Z0 - 200, X1 + 200, Z1 + 200)
        areas, lines, rings, points = [], [], [], []

        def xz(lon, lat):
            e, n = fwd.transform(lon, lat)
            return [round(e - 551424.0, 2), round(n - 4181376.0, 2)]

        def near(P):
            P = np.asarray(P)
            return P[:, 0].max() >= box[0] and P[:, 0].min() <= box[2] and P[:, 1].max() >= box[1] and P[:, 1].min() <= box[3]

        class H(osmium.SimpleHandler):
            def area(self, a):
                t = dict(a.tags)
                if t.get("leisure") in ("park", "garden") or t.get("landuse") in ("grass", "forest") or t.get("natural") in ("wood", "scrub"):
                    for ring in a.outer_rings():
                        e, n = fwd.transform([p.lon for p in ring], [p.lat for p in ring])
                        P = np.column_stack([np.array(e) - 551424.0, np.array(n) - 4181376.0])
                        if near(P):
                            areas.append(dict(name=t.get("name"), what=t.get("leisure") or ("wood" if t.get("landuse") == "forest" else t.get("landuse")) or t.get("natural"),
                                              ring=P.round(2).tolist()))

            def way(self, w):
                t = dict(w.tags)
                hw, ba = t.get("highway"), t.get("barrier")
                ring = t.get("amenity") in ("fountain", "bench") or t.get("leisure") in ("outdoor_seating", "playground", "pitch") or t.get("man_made") == "water_well"
                if not (hw in ("footway", "path", "steps", "pedestrian", "cycleway", "service", "track") or ba in ("fence", "wall") or ring):
                    return
                try:
                    P = [xz(n.lon, n.lat) for n in w.nodes]
                except osmium.InvalidLocationError:
                    return
                if len(P) and near(P):
                    (rings if ring else lines).append(P)

            def node(self, n):
                t = dict(n.tags)
                if t.get("amenity") in ("bench", "waste_basket", "drinking_water", "fountain", "bicycle_parking") or t.get("leisure") == "picnic_table":
                    P = xz(n.location.lon, n.location.lat)
                    if near([P]):
                        points.append(P)
        H().apply_file(str(SF / "raw/osm/SanFrancisco.osm.pbf"), locations=True)
        parks, keep = {}, {}

        def tiles_of(P):
            P = np.asarray(P, float)
            i0, j0 = tile_of(P[:, 0].min() - GREEN, P[:, 1].min() - GREEN)
            i1, j1 = tile_of(P[:, 0].max() + GREEN, P[:, 1].max() + GREEN)
            return [(i, j) for i in range(max(i0, MAP[0]), min(i1, MAP[1]) + 1) for j in range(max(j0, MAP[2]), min(j1, MAP[3]) + 1)]
        for a in areas:
            for k in tiles_of(a["ring"]):
                parks.setdefault(k, []).append(a)
        for what, L in (("lines", lines), ("rings", rings), ("points", [[p] for p in points])):
            for P in L:
                for k in tiles_of(P):
                    keep.setdefault(k, dict(lines=[], rings=[], points=[]))[what].append(P if what != "points" else P[0])
        for k, v in parks.items():
            write_atomic(CITY / "parks" / f"{k[0]}_{k[1]}.json", json.dumps(v))
        for k, v in keep.items():
            write_atomic(CITY / "keepout" / f"{k[0]}_{k[1]}.json", json.dumps(v))
        write_atomic(done, json.dumps(dict(areas=len(areas), lines=len(lines), rings=len(rings), points=len(points))))


def parks_of(i, j):
    f = CITY / "parks" / f"{i}_{j}.json"
    return json.loads(f.read_text()) if f.exists() else []


def keepout_of(i, j):
    f = CITY / "keepout" / f"{i}_{j}.json"
    return json.loads(f.read_text()) if f.exists() else dict(lines=[], rings=[], points=[])



# ------------------------------------------------------------------ the rows of a tile: street trees and the green places' trees
def street_rows(box):
    """round7's rows of every tree and palm kind within box (world x0, z0, x1, z1)"""
    man = _manifest()
    out = []
    for i in range(math.floor(box[0] / 256), math.floor(box[2] / 256) + 1):
        for j in range(math.floor(box[1] / 256), math.floor(box[3] / 256) + 1):
            f = R7 / "data/props" / f"{i}_{j}.json"
            if not f.exists():
                continue
            for kind, L in json.loads(f.read_text()).items():
                sp = SPEC_OF.get(kind) if kind.startswith(("tree_", "palm_")) else None
                if sp is None:
                    continue
                ref = man.get(f"{kind}.v0", {}).get("ref") or T.REF.get(sp, 7.0)
                for n in L:
                    x, z = n[0] + i * 256, n[2] + j * 256
                    if box[0] <= x < box[2] and box[1] <= z < box[3]:
                        out.append(dict(kind=kind, species=sp, x=round(x, 3), y=n[1], z=round(z, 3), heading=n[3], want=n[4] * ref))
    return out


_MAN = None


def _manifest():
    global _MAN
    if _MAN is None:
        _MAN = json.loads((R7 / "assets/props/manifest.json").read_text())["kinds"]
    return _MAN


def _mix(*shares):
    """pick(r) from (species, share) pairs"""
    tot = sum(w for _, w in shares)

    def f(r):
        a = 0.0
        for sp, w in shares:
            a += w / tot
            if r < a:
                return sp
        return shares[-1][0]
    return f


TALL = _mix(("eucalyptus", .4), ("cypress", .32), ("pine", .28))
MIDDLE = _mix(("cypress", .22), ("pine", .16), ("eucalyptus", .14), ("plane", .14), ("elm", .1), ("ficus", .09), ("metrosideros", .15))
SMALL = _mix(("pittosporum", .2), ("metrosideros", .15), ("olive", .1), ("magnolia", .1), ("plum", .1), ("cherry", .1), ("ficus", .1), ("brisbane", .15))
FOREST_MID = _mix(("cypress", .35), ("pine", .3), ("eucalyptus", .2), ("redwood", .15))
FOREST_LOW = _mix(("cypress", .25), ("pine", .15), ("pittosporum", .25), ("metrosideros", .15), ("magnolia", .1), ("plum", .1))


def by_height(tall, mid, low, t1=20, t2=11):
    return lambda h, r, edge: tall(r) if h > t1 else mid(r) if h > t2 else low(r)


# which trees stand in which green place, by their height in the lidar: spacing of its tops (m), least height (m), pick(height, r in [0, 1),
# metres from the edge) -> species, heights allowed. By OpenStreetMap's name, else by place (Twin Peaks has none there), else by what it is.
CITY_PARKS = {
    **{k: v for k, v in T.PARK_TREES.items() if k != "wood"},
    "Golden Gate Park": dict(spacing=6, least=7, pick=by_height(TALL, FOREST_MID, FOREST_LOW, 22, 12), height=(6, 42)),
    "Panhandle": dict(spacing=6, least=7, pick=by_height(TALL, FOREST_MID, MIDDLE, 22, 12), height=(6, 40)),
    "Buena Vista Park": dict(spacing=5, least=6, pick=by_height(_mix(("eucalyptus", .4), ("cypress", .3), ("pine", .15), ("redwood", .15)), FOREST_MID, FOREST_LOW),
                             height=(6, 40)),
    "Corona Heights Park": dict(spacing=6, least=5, pick=lambda h, r, edge: _mix(("eucalyptus", .5), ("cypress", .3), ("pine", .2))(r), height=(5, 30)),
    "Twin Peaks": dict(spacing=7, least=5, pick=lambda h, r, edge: _mix(("cypress", .5), ("eucalyptus", .3), ("pine", .2))(r), height=(5, 28)),
    "Alamo Square": dict(spacing=5, least=5, pick=by_height(_mix(("cypress", .45), ("pine", .4), ("eucalyptus", .15)),
                                                            _mix(("cypress", .4), ("pine", .3), ("metrosideros", .15), ("ficus", .15)),
                                                            _mix(("pittosporum", .3), ("metrosideros", .25), ("ficus", .2), ("plane", .1), ("cypress", .15)), 14, 9),
                         height=(4, 30)),
    "Mission Dolores Park": dict(spacing=5, least=4, pick=lambda h, r, edge: TALL(r) if h > 17 else _mix(("palm_canary", .3), ("palm_fan", .25), ("magnolia", .12),
                                                                                                         ("ficus", .1), ("metrosideros", .13), ("cypress", .1))(r),
                                 height=(4, 30)),
    "wood": dict(spacing=6, least=7, pick=lambda h, r, edge: "eucalyptus" if h > 18 and r < .7 else ("cypress" if r < .5 else "pine"), height=(7, 42)),
    "park": dict(spacing=6, least=5, pick=by_height(TALL, MIDDLE, SMALL), height=(4, 36)),
    "garden": dict(spacing=6, least=5, pick=by_height(TALL, MIDDLE, SMALL), height=(4, 30)),
    "grass": dict(spacing=7, least=5, pick=by_height(TALL, MIDDLE, SMALL), height=(4, 30)),
    "common": dict(spacing=7, least=5, pick=by_height(TALL, MIDDLE, SMALL), height=(4, 30)),
}
TWIN_PEAKS = (-2754.0, -2729.0, 700.0)                         # world x, z of the peaks and how far round them an unnamed park is theirs
PALMS_AT = {"Mission Dolores Park"}                            # where the palms stand also in the lidar's small tops


def park_key(a):
    if a["name"] in CITY_PARKS:
        return a["name"]
    P = np.asarray(a["ring"])
    c = P.mean(0)
    if a["name"] is None and a["what"] == "park" and math.hypot(c[0] - TWIN_PEAKS[0], c[1] - TWIN_PEAKS[1]) < TWIN_PEAKS[2]:
        return "Twin Peaks"
    return a["what"] if a["what"] in CITY_PARKS else None


def park_rows(i, j, street):
    """the trees of the green places reaching tile i, j at the tops of the lidar's canopy (the same tops whichever tile asks: the window
    reaches 12 m past the tile, more than the filters see), clear of paths and of the street trees"""
    from matplotlib.path import Path as MPath
    from scipy.ndimage import gaussian_filter, maximum_filter
    from scipy.spatial import cKDTree
    X0, Z0 = -3884, -3628
    C = np.load(SF / "work/canopy.npy", mmap_mode="r")
    st = cKDTree(np.array([[r["x"], r["z"]] for r in street])) if street else None
    keep = None
    box = tile_box(i, j)
    win = [int(math.floor(v)) for v in tile_box(i, j, 12)]
    A_all = gaussian_filter(np.array(C[win[1] - Z0:win[3] - Z0, win[0] - X0:win[2] - X0], np.float32), 1.0)
    out = []
    for a in parks_of(i, j):
        key = park_key(a)
        if key is None:
            continue
        cfg = CITY_PARKS[key]
        if cfg.get("grove"):                                   # the redwood grove by the Pyramid (LANDMARKS' crowns)
            if T.REDWOODS.exists() and not any(r["kind"] == f"park {key}" for r in out):
                out += [r for r in T.grove_rows(street, T.osm_keepout()) if box[0] <= r["x"] < box[2] and box[1] <= r["z"] < box[3]]
            continue
        P = np.array(a["ring"])
        top = (A_all == maximum_filter(A_all, cfg["spacing"])) & (A_all > cfg["least"])
        zz, xx = np.nonzero(top)
        X, Z, Hh = xx + win[0] + .5, zz + win[1] + .5, A_all[zz, xx]
        ins = (X >= box[0]) & (X < box[2]) & (Z >= box[1]) & (Z < box[3])
        X, Z, Hh = X[ins], Z[ins], Hh[ins]
        if not len(X):
            continue
        inside = MPath(P).contains_points(np.column_stack([X, Z]))
        X, Z, Hh = X[inside], Z[inside], Hh[inside]
        if keep is None and len(X):
            keep = keepout_of(i, j)
        for x, z, h in zip(X, Z, Hh):
            if st is not None and st.query([x, z])[0] < 3.5:
                continue
            if not T.clear_of((x, z), keep, line=1.8, ring=1.5, point=1.2):
                continue
            edge = float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - z)))
            r = hashed("park", round(float(x), 1), round(float(z), 1))
            sp = cfg["pick"](float(h), r, edge)
            out.append(dict(kind=f"park {key}", species=sp, x=round(float(x), 2), y=None, z=round(float(z), 2), heading=r * TG.TAU,
                            want=float(np.clip(h * (1.04 if sp == "redwood" else 1.0), *cfg["height"])), park=True))
    return out


YARD_TALL = _mix(("cypress", .35), ("pine", .28), ("eucalyptus", .2), ("redwood", .17))
YARD_MID = _mix(("cypress", .15), ("pine", .1), ("redwood", .08), ("plum", .1), ("magnolia", .1), ("metrosideros", .15), ("pittosporum", .15),
                ("ficus", .1), ("olive", .07))
YARD_LOW = _mix(("pittosporum", .2), ("plum", .15), ("cherry", .1), ("magnolia", .1), ("olive", .1), ("metrosideros", .14), ("brisbane", .09),
                ("palm_queen", .06), ("palm_fan", .06))
YARD = dict(spacing=4, least=2.5, most=400)                    # the lidar's tops (m apart at least, m high at least) and how many a tile at most


def yard_rows(i, j, have):
    """the trees behind the houses and in the lots, from the lidar's canopy where there is no park, no street tree and no park tree (3.5 m),
    standing on other ground (GROUND's cells: not a road, a kerb, a walk or a house, 0.6 m round), clear of the paths; one a crown (the
    tallest first, crowns kept a quarter of their height apart), at most YARD['most'] a tile, the tallest"""
    from matplotlib.path import Path as MPath
    from scipy.ndimage import gaussian_filter, maximum_filter
    from scipy.spatial import cKDTree
    cells = ground_cells(i, j)
    if cells is None:
        return []
    _, K = cells
    X0, Z0 = -3884, -3628
    C = np.load(SF / "work/canopy.npy", mmap_mode="r")
    box = tile_box(i, j)
    win = [int(math.floor(v)) for v in tile_box(i, j, 12)]
    A = gaussian_filter(np.array(C[win[1] - Z0:win[3] - Z0, win[0] - X0:win[2] - X0], np.float32), 1.0)
    top = (A == maximum_filter(A, YARD["spacing"])) & (A > YARD["least"])
    zz, xx = np.nonzero(top)
    X, Z, Hh = xx + win[0] + .5, zz + win[1] + .5, A[zz, xx]
    ins = (X >= box[0]) & (X < box[2]) & (Z >= box[1]) & (Z < box[3])
    X, Z, Hh = X[ins], Z[ins], Hh[ins]
    if not len(X):
        return []
    green = [MPath(np.array(a["ring"])) for a in parks_of(i, j)]
    out_park = ~np.any([P.contains_points(np.column_stack([X, Z]), radius=-2.0) for P in green], axis=0) if green else np.ones(len(X), bool)
    X, Z, Hh = X[out_park], Z[out_park], Hh[out_park]
    x0, z0 = box[0], box[1]

    def kind_ok(x, z):
        for dx, dz in ((0, 0), (.6, 0), (-.6, 0), (0, .6), (0, -.6)):
            c, r = int((x + dx - x0) * 4), int((z + dz - z0) * 4)
            if 0 <= c < 1024 and 0 <= r < 1024 and K[r, c] != 0:
                return False
        return True
    st = cKDTree(np.array([[r["x"], r["z"]] for r in have])) if have else None
    keep = keepout_of(i, j)
    took, out = [], []
    for n in np.argsort(-Hh):
        x, z, h = float(X[n]), float(Z[n]), float(Hh[n])
        if st is not None and st.query([x, z])[0] < 3.5:
            continue
        if any(math.hypot(x - a, z - b) < max(3.0, .25 * max(h, hb)) for a, b, hb in took):
            continue
        if not kind_ok(x, z) or not T.clear_of((x, z), keep, line=1.8, ring=1.5, point=1.2):
            continue
        took.append((x, z, h))
        r = hashed("yard", round(x, 1), round(z, 1))
        sp = YARD_TALL(r) if h > 18 else YARD_MID(r) if h > 9 else YARD_LOW(r)
        out.append(dict(kind="yard", species=sp, x=round(x, 2), y=None, z=round(z, 2), heading=r * TG.TAU, want=float(np.clip(h, 4, 36)),
                        park=False, yard=True))
        if len(out) >= YARD["most"]:
            break
    return out


def tile_rows(i, j):
    """every tree whose origin lies in tile i, j"""
    box = tile_box(i, j)
    s = street_rows(tile_box(i, j, 12))
    parks = parks_of(i, j)
    if T.REDWOODS.exists() and any(a["name"] == "Transamerica Redwood Park" for a in parks):
        # round7's rows in Redwood Park are small street trees the city's list puts there; the grove takes their place (trees.all_rows)
        from matplotlib.path import Path as MPath
        crowns = np.array([[c["x"], c["z"]] for c in json.loads(T.REDWOODS.read_text())["trees"] if c["height"] > 15])
        park = [MPath(np.array(a["ring"])) for a in parks if a["name"] == "Transamerica Redwood Park"]
        s = [r for r in s if not any(P.contains_point((r["x"], r["z"]), radius=-1.0) or P.contains_point((r["x"], r["z"]), radius=1.0) for P in park)
             and float(np.min(np.hypot(crowns[:, 0] - r["x"], crowns[:, 1] - r["z"]))) > 2.5]
    rows = s + park_rows(i, j, s)
    rows += yard_rows(i, j, rows)
    rows = [r for r in rows if box[0] <= r["x"] < box[2] and box[1] <= r["z"] < box[3]]
    # the city's list has trees in the parks too: no kerb to turn to there, no grate on a park's path
    from matplotlib.path import Path as MPath
    green = [MPath(np.array(a["ring"])) for a in parks if a["what"] in ("park", "garden", "wood", "common")]
    for r in rows:
        if not r.get("park") and any(P.contains_point((r["x"], r["z"])) for P in green):
            r["in_park"] = True
    return rows


# ------------------------------------------------------------------ the library's looks
def plain_species(name):
    """the cluster variant of species `name` for the plain finish, registered as trees_grow.SPECIES[name + '_plain'] (its sheet made once):
    as many cards at the species' usual height as carry the fine tree's leaf area"""
    key = f"{name}_plain"
    if key in TG.SPECIES:
        return TG.SPECIES[key]
    sp = TG.SPECIES[name]
    f, c = TEX / f"leaf_{name}_plain.json", TEX / f"leaf_{name}_plain_c.png"
    if not (f.exists() and c.exists() and json.loads(f.read_text()).get("card") == list(PLAIN_CARD[name])):
        with locked(f"sheet_{name}"):
            if not (f.exists() and c.exists() and json.loads(f.read_text()).get("card") == list(PLAIN_CARD[name])):
                TT.cluster_sheet(name, TEX, PLAIN_CARD[name])
    info = json.loads(f.read_text())
    L, W = PLAIN_CARD[name][:2]
    cards = sp.leaves * info["leaf_area"] / (info["cover"] * (L + .01) * W) * PLAIN_DENSE.get(name, 1.0)
    v = dataclasses.replace(sp, name=key, spray=1, compound=(), leaf_len=L, leaf_wid=W, petiole=.01, leaves=int(cards), per_shoot=(1, 2),
                            arrange="alt", fold=.08, droop=.15, yellow=sp.yellow * .5, brown=sp.brown * .4)    # a whole yellow card is a patch
    TG.SPECIES[key] = v
    return v


FINE_CLUSTER = {"redwood": 10.0, "pine": 10.0, "cypress": 10.0, "eucalyptus": 16.0, "poplar": 16.0}                                            # m: a wild tree this tall has cluster cards in the fine finish too (its crown out of reach)
CVERSION = "c1"                                                # of such looks (their cache and their meshes' names)
CLUSTER_SIZE = 2048                                            # px of their sheet (the plain one's 512)


def crown_scale(s, h):
    """how many more leaves a crown of height h has than the species' usual one: its surface, with the height squared (1 to 5)"""
    return float(np.clip((h / TG.SPECIES[s].ref) ** 2, 1.0, 5.0))


def cluster_species(name):
    """the cluster variant for a fine wild tree too tall to reach (FINE_CLUSTER): the plain one's cards on a sheet of CLUSTER_SIZE px,
    registered as trees_grow.SPECIES[name + '_cluster']"""
    key = f"{name}_cluster"
    if key in TG.SPECIES:
        return TG.SPECIES[key]
    f, c = TEX / f"leaf_{name}_cluster.json", TEX / f"leaf_{name}_cluster_c.png"
    ok = lambda: f.exists() and c.exists() and json.loads(f.read_text()).get("card") == list(CLUSTER_CARD[name])
    if not ok():
        with locked(f"sheet_{name}_cluster"):
            if not ok():
                TT.cluster_sheet(name, TEX, CLUSTER_CARD[name], size=CLUSTER_SIZE, tag="cluster")
    TG.SPECIES[key] = dataclasses.replace(plain_species(name), name=key)
    return TG.SPECIES[key]


# The crowns were thin: one saw every branch through them, where a street's evergreens are closed bowls of leaves. In among the leaves of a fine tree sit cards with a
# sprig on each, as many as carry this share of the tree's own leaf area once more (two triangles for some twenty leaves)
FILL_SIZE = .66
FILL = {"metrosideros": 1.0, "olive": 1.1, "pittosporum": .7, "ficus": .5, "brisbane": .7, "magnolia": .6, "plum": .7, "cherry": .6, "elm": .6, "plane": .45, "ginkgo": .4,
        "eucalyptus": 1.0, "pine": 1.7, "cypress": 1.7, "redwood": 1.5, "poplar": .5}


def fill_species(name):
    """the species of those cards: trees_grow.SPECIES[name + '_fill']"""
    key = f"{name}_fill"
    if key in TG.SPECIES:
        return TG.SPECIES[key]
    f, c = TEX / f"leaf_{name}_fill.json", TEX / f"leaf_{name}_fill_c.png"
    L, W, nb, ang, gap = PLAIN_CARD[name]                      # smaller than the plain finish's cards: a twig's end each
    L, W = round(L * FILL_SIZE, 3), round(W * FILL_SIZE, 3)
    card = (L, W, max(2, nb - 1), ang, round(gap * 1.75, 3))
    ok = lambda: f.exists() and c.exists() and json.loads(f.read_text()).get("card") == list(card)
    if not ok():
        with locked(f"sheet_{name}_fill"):
            if not ok():
                TT.cluster_sheet(name, TEX, card, size=1024, tag="fill")
    sp, info = TG.SPECIES[name], json.loads(f.read_text())
    TG.SPECIES[key] = dataclasses.replace(plain_species(name), name=key, leaf_len=L, leaf_wid=W, leaves=int(sp.leaves * info["leaf_area"] / (info["cover"] * (L + .01) * W) * PLAIN_DENSE.get(name, 1.0)),
                                          under_mix=sp.under_mix * .2, fold=.3, per_shoot=(2, 3))
    return TG.SPECIES[key]


def is_cluster(look):
    return look[2] in T.WILD and look[3] >= FINE_CLUSTER[look[2]] and not look[4]


FORKS = "k8"                                                   # added to all but palms since limbs taper at their forks (trees_grow.py forked())
FINE_TAG = {"palm_fan": "p2", "tree_young": "y2"}            # a species (or a key) whose fine looks changed after the nine tiles: its cache and meshes' names
                                                               # (y2: the young trees' stakes of weathered pine)


def fine_tag(look):
    """what tells a fine look's cache file and mesh from those it replaces ('' for the nine tiles' looks as they were)"""
    tag = CVERSION if is_cluster(look) else FINE_TAG.get(look[0], FINE_TAG.get(look[2], ""))
    return tag if TG.SPECIES[look[2]].palm else tag + FORKS


def _load(f):
    z = np.load(f)
    P = {}
    for k in z.files:
        m, a = k.split("/")
        P.setdefault(m, {})[a] = z[k]
    return P


def grown_plain(look):
    """one look of the library in the plain finish (cached): the fine look's skeleton (same seed, height, pruning), coarse limbs and
    cluster cards, at most PLAIN_TREE triangles"""
    key, v, s, h, young = look
    f = WORK / "plain" / "cache" / f"{PVERSION}_{key}_{v}.npz"
    if f.exists():
        return _load(f)
    with locked(f"look_{key}_{v}"):
        if f.exists():
            return _load(f)
        sp = TG.SPECIES[s]
        seed = 1000 + 37 * v + len(key)
        if sp.palm:
            if not (TEX / f"leaf_{s}_c.png").exists():
                TT.leaf_sheet(s, TEX)
            pieces = TG.Palm(sp, h, seed, plain=True).build()
        else:
            park = s in T.WILD
            t = TG.Tree(sp, h, seed, young=young, kerb=1e9 if park else .75, house=-1e9 if park else -2.9).grow()
            var = plain_species(s)
            k = 1.0
            for _ in range(5):
                m = TG.Mesher(t)
                m.plain, m.leaf_k, m.card_k = var, k, min(2.2, k ** -.5)   # fewer cards, each larger: the crown keeps its leaf area
                m.leaf_scale = crown_scale(s, h) if s in T.WILD else 1.0
                pieces = m.build()
                n = sum(len(d["idx"]) for d in pieces.values())
                lr = sum(len(d["idx"]) for mt, d in pieces.items() if mt.endswith("leaves"))
                if n <= PLAIN_TREE or not lr:
                    break
                k *= max(.2, (PLAIN_TREE * .97 - (n - lr)) / lr)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f".{f.stem}.{os.getpid()}.npz")
        np.savez(tmp, **{f"{m}/{a}": d[a] for m, d in pieces.items() for a in d})
        os.replace(tmp, f)
        return pieces


def grown_fine(look):
    """one look of the library in the fine finish: trees.py grown() (the same cache file, so the nine tiles' 69 looks are these), made under
    a lock and written whole, so that ten processes can grow the same look at once"""
    key, v, s, h, young = look
    if is_cluster(look):
        return grown_cluster(look)
    f = WORK / "cache" / f"{T.VERSION}{T.FAST[s][0] if s in T.FAST else ''}{fine_tag(look)}_{key}_{v}.npz"
    if f.exists():
        return _load(f)
    with locked(f"fine_{key}_{v}{fine_tag(look)}"):
        if f.exists():
            return _load(f)
        sp = TG.SPECIES[s]
        if not (TEX / f"leaf_{s}_c.png").exists():
            TT.leaf_sheet(s, TEX)
        if s in T.FAST and s not in TG.CELLS:
            with locked(f"cells_{s}"):
                TG.CELLS[s] = (TT.leaf_strips if sp.spray else TT.leaf_outlines)(s, TEX, T.FAST[s][1])
        k, seed, as_tpl = 1.0, 1000 + 37 * v + len(key), T.as_template(s)
        for _ in range(3):                                     # at most trees.py BUDGET triangles a tree (cards as the template's)
            tree, pieces = TG.grow(s, h, seed=seed, young=young, leaf_k=k, park=s in T.WILD)
            n = sum(len(d["idx"]) for d in pieces.values())
            lr = sum(len(d["idx"]) for mt, d in pieces.items() if mt.endswith("leaves"))
            if n - lr + lr * as_tpl <= T.BUDGET or not lr:
                break
            k *= max(.3, (T.BUDGET * .97 - (n - lr)) / (lr * as_tpl))
        if s in FILL and not young:
            m = TG.Mesher(tree)
            m.plain, m.leaf_k, m.leaf_scale = fill_species(s), FILL[s], crown_scale(s, h) if s in T.WILD else 1.0
            more = {mt: d for mt, d in m.build().items() if mt.endswith("_fill leaves")}
            for d in more.values():                                # a hand's breadth further in than the tree's own leaves: from near by one sees those before them
                c = np.array([0, sp.clear * h + .3 * (1 - sp.clear) * h, 0])
                v = d["pos"] - c
                far = np.linalg.norm(v, axis=1, keepdims=True)
                d["pos"] = (d["pos"] - v / np.maximum(far, 1e-6) * np.minimum(.2, .25 * far)).astype(d["pos"].dtype)
            pieces.update(more)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f".{f.stem}.{os.getpid()}.npz")
        np.savez(tmp, **{f"{m}/{a}": d[a] for m, d in pieces.items() for a in d})
        os.replace(tmp, f)
        return pieces


CLUSTER_BARK = 110_000                                         # triangles of bark of a fine wild tree with cluster cards, at most


def grown_cluster(look):
    """a fine wild tree too tall to reach: the fine look's skeleton and limbs (at most CLUSTER_BARK triangles of bark), and under its crown
    the cluster cards of the plain finish on a sheet of CLUSTER_SIZE px, as many as a crown of its size carries (crown_scale), within trees.py
    BUDGET by fewer and larger cards"""
    key, v, s, h, young = look
    f = WORK / "cache" / f"{T.VERSION}{fine_tag(look)}_{key}_{v}.npz"
    if f.exists():
        return _load(f)
    with locked(f"fine_{key}_{v}_{CVERSION}"):
        if f.exists():
            return _load(f)
        sp = TG.SPECIES[s]
        seed = 1000 + 37 * v + len(key)
        t = TG.Tree(sp, h, seed, young=young, kerb=1e9, house=-1e9).grow()
        var = cluster_species(s)
        k = 1.0
        for _ in range(6):
            m = TG.Mesher(t)
            m.plain, m.coarse, m.leaf_k, m.card_k, m.bark_budget = var, False, k, min(1.6, k ** -.5), CLUSTER_BARK
            m.leaf_scale = crown_scale(s, h) * FINE_DENSE.get(s, 1.0)
            pieces = m.build()
            n = sum(len(d["idx"]) for d in pieces.values())
            lr = sum(len(d["idx"]) for mt, d in pieces.items() if mt.endswith("leaves"))
            if n <= T.BUDGET or not lr:
                break
            k *= max(.2, (T.BUDGET * .97 - (n - lr)) / lr)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f".{f.stem}.{os.getpid()}.npz")
        np.savez(tmp, **{f"{m_}/{a}": d[a] for m_, d in pieces.items() for a in d})
        os.replace(tmp, f)
        return pieces


FINE_DENSE = {"cypress": 1.4, "pine": 1.9, "eucalyptus": 1.0, "redwood": 1.0, "poplar": 1.0}   # more cards than the plain finish's


def grown_look(look, finish):
    return grown_plain(look) if finish == "plain" else grown_fine(look)


def looks_of(species):
    if species == "young":
        return [L for L in LIBRARY if L[4]]
    return [L for L in LIBRARY if L[2] == species and not L[4]]


def pick_look(r):
    """the look of a tree by its place: one of its species' within 0.8 to 1.25 of its height (the nearer, the likelier), else the nearest"""
    L = looks_of(r["species"])
    want = min(r["want"], MAXH.get(r["species"], 1e9))
    off = np.array([abs(math.log(want / p[3])) for p in L])
    ok = np.nonzero(off <= math.log(1.25) + 1e-9)[0]
    if not len(ok):
        return L[int(np.argmin(off))]
    w = np.exp(-off[ok] / .12)
    u = hashed("look", round(r["x"], 1), round(r["z"], 1)) * w.sum()
    return L[int(ok[min(len(ok) - 1, int(np.searchsorted(np.cumsum(w), u)))])]


# ------------------------------------------------------------------ feet: heights, beds, pits, kerbs from round7's ground (as plain draws it)
SOFT = {"grass", "meadow", "dirt", "mulch", "ivy", "weeds", "terrain", "bed", "rock", "wild"}


class Ground:
    """round7's ground and soil beds round a tile (engine/export/fine/tiles.py): heights, what lies under a point, the way to the road"""

    def __init__(self, box):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fine"))
        import tiles
        G, B = [], []
        for i in range(math.floor(box[0] / 256), math.floor(box[2] / 256) + 1):
            for j in range(math.floor(box[1] / 256), math.floor(box[3] / 256) + 1):
                G += tiles.load(i, j, "ground")
                B += [m for m in tiles.load(i, j, "wear") if m.name == "bed"]
        self.n = len(G)
        self.HG, self.HB = tiles.Heights(G) if G else None, tiles.Heights(B) if B else None
        lab = []
        for m in G:                                          # the label of each upward triangle, as Heights keeps them
            A_, B_, C_ = m.V[m.F[:, 0]], m.V[m.F[:, 1]], m.V[m.F[:, 2]]
            ny = np.cross(B_ - A_, C_ - A_)
            k = np.abs(ny[:, 1]) / np.maximum(np.linalg.norm(ny, axis=1), 1e-12) > .2
            lab += [(m.name, m.material)] * int(k.sum())
        self.lab = lab
        from scipy.spatial import cKDTree
        K = []                                                 # the road's edge, every 0.5 m: its triangles' edges that only one of them has
        for m in G:
            if m.name != "road" or not len(m.F):
                continue
            E = np.sort(np.vstack([m.F[:, [0, 1]], m.F[:, [1, 2]], m.F[:, [2, 0]]]), axis=1)
            u, c = np.unique(E, axis=0, return_counts=True)
            E = u[c == 1]
            a, b = m.V[E[:, 0]][:, [0, 2]], m.V[E[:, 1]][:, [0, 2]]
            n = np.maximum(1, np.ceil(np.hypot(*(b - a).T) / .5)).astype(int)
            t = np.concatenate([np.arange(k) / k for k in n])
            K.append(np.repeat(a, n, 0) + (np.repeat(b - a, n, 0)) * t[:, None])
        self.roads = cKDTree(np.vstack(K)) if K else None
        self.far = None

    def far_height(self, x, z):
        """round7's height grid (data/height.bin, 2 m) where it has no near tile"""
        if self.far is None:
            h = json.loads((R7 / "data/height.json").read_text())
            q = np.fromfile(R7 / "data/height.bin", np.uint16)[:h["nx"] * h["nz"]].reshape(h["nz"], h["nx"])
            self.far = (h, q)
        h, q = self.far
        fx, fz = (x - h["x0"]) / h["step"], (z - h["z0"]) / h["step"]
        c, r = int(np.clip(fx, 0, h["nx"] - 2)), int(np.clip(fz, 0, h["nz"] - 2))
        tx, tz = float(np.clip(fx - c, 0, 1)), float(np.clip(fz - r, 0, 1))
        v = (q[r, c] * (1 - tx) + q[r, c + 1] * tx) * (1 - tz) + (q[r + 1, c] * (1 - tx) + q[r + 1, c + 1] * tx) * tz
        return h["base"] + float(v) * h["scale"]

    def stand(self, R):
        """each row's y (on its bed's soil, else the ground), what it stands on, and its way to the road"""
        if not R:
            return
        X, Z = np.array([r["x"] for r in R]), np.array([r["z"] for r in R])
        yb = self.HB(X, Z)[0] if self.HB else np.full(len(R), np.nan)
        yg, wg = self.HG(X, Z) if self.HG else (np.full(len(R), np.nan), np.full(len(R), -1))
        for n, r in enumerate(R):
            if np.isfinite(yb[n]):
                r["y"], r["on"] = round(float(yb[n]), 3), "bed"
            elif np.isfinite(yg[n]):
                name, mat = self.lab[wg[n]]
                r["y"], r["on"] = round(float(yg[n]), 3), (mat if name in ("lot", "yard", "stairs") else name)
            else:
                r["y"], r["on"] = round(r["y"] if r.get("y") is not None else self.far_height(r["x"], r["z"]), 3), "far"
            r["ground"], r["kerb"] = "tile", None
            if not (r.get("park") or r.get("in_park")) and self.roads is not None:
                d, k = self.roads.query([r["x"], r["z"]])
                if .05 < d < 6:
                    v = self.roads.data[k] - [r["x"], r["z"]]
                    r["kerb"] = [round(float(v[0] / d), 4), round(float(v[1] / d), 4)]


OPENINGS = sorted((o, look, side) for side, L in T.GRATES.items() for look, o in L)     # tree_grate: (opening's radius, look, side)


BORDER_MOST = .19                                              # m: the thickest trunk a tree_border's plants leave room for (at its scale 1.6)


def pit(r, trunk):
    """what keeps a tree on paving without a bed out of bare concrete: by a street a grate on the walk (the smallest opening that leaves the
    trunk 3 cm) or, where none fits, a bordered bed; off the street (a lot, a yard) a bordered bed, or a grate round a trunk too thick for its
    plants. items.py lays it. None on soil, in a bed, in a park"""
    if r.get("park") or r["on"] in SOFT or r["on"] == "far" or (r.get("in_park") and r["on"] != "sidewalk"):
        return None
    k = r.get("kerb") or [math.cos(r["heading"]), -math.sin(r["heading"])]
    heading = round(math.atan2(-k[1], k[0]), 4)
    if r.get("yard"):                                          # behind the houses: a planted bed round it, larger round a thick trunk
        k = r.get("kerb") or [math.cos(r["heading"]), -math.sin(r["heading"])]
        return dict(border=dict(heading=round(math.atan2(-k[1], k[0]), 4), y=r["y"], scale=round(float(np.clip(trunk / .12, 1.0, 2.0)), 3)))
    fit = [(o, look) for o, look, side in OPENINGS if trunk + .03 <= o <= trunk + .2]
    if fit and (r.get("kerb") or trunk > BORDER_MOST):        # off the street (no road within 6 m: a lot, a yard) a bed with plants where it fits
        o, look = fit[0]
        if look == 0:                                          # the two patterns of the first 1.2 m grate: the same along a street
            look = int(hashed("look", int(r["x"] // 150), int(r["z"] // 150)) * 2)
        return dict(grate=dict(look=look, heading=heading, y=r["y"], sink=0.0, on="walk"))
    return dict(border=dict(heading=heading, y=r["y"], scale=round(float(np.clip(trunk / .14, 1.0, 1.6)), 3)))


def walk_slope(G, x, z):
    """how the walk round a well slopes (dy/dx, dy/dz), from the ground a metre round it: its grate lies in that plane (level ones stood out of the walk on every hill)"""
    a = np.arange(12) / 12 * 2 * np.pi
    gx, gz = 1.05 * np.cos(a), 1.05 * np.sin(a)
    y = G.HG(x + gx, z + gz)[0] if G.HG is not None else np.full(12, np.nan)
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return [0.0, 0.0]
    for _ in range(2):                                          # without the points over the kerb
        A = np.column_stack([np.ones(ok.sum()), gx[ok], gz[ok]])
        c, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        e = np.abs(c[0] + c[1] * gx + c[2] * gz - y)
        keep = ok & (e < max(.05, 1.5 * float(np.median(e[ok]))))
        if keep.sum() < 7:
            break
        ok = keep
    if np.hypot(c[1], c[2]) > .4:
        return [0.0, 0.0]
    return [round(float(c[1]), 4), round(float(c[2]), 4)]


def bank_sink(G, r, trunk):
    """how much deeper (m, at most .8) a tree on a slope stands, so that the ground reaches its trunk all round (the big ones on the parks' banks stood on their upper edge)"""
    if G.HG is None:
        return 0.0
    a = np.arange(16) / 16 * 2 * np.pi
    y = G.HG(r["x"] + 1.5 * trunk * np.cos(a), r["z"] + 1.5 * trunk * np.sin(a))[0]
    y = y[np.isfinite(y)]
    return float(np.clip(r["y"] - y.min() - .06, 0, .8)) if len(y) > 8 else 0.0


def level_enough(G, r, extra, pits):
    """a grate or a planted border follows the slope of the ground round its tree; where that is uneven or a bank there is none (they were laid level and hung in the air)"""
    if not extra or G.HG is None:
        return extra
    k = next(iter(extra))
    h = .62 if k == "grate" else .7 * extra[k].get("scale", 1.0)
    gx, gz = (v.ravel() for v in np.meshgrid([-h, 0, h], [-h, 0, h]))
    y = G.HG(r["x"] + gx, r["z"] + gz)[0]
    if np.isfinite(y).all():
        A = np.column_stack([np.ones(9), gx, gz])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        off, steep = float(np.abs(A @ c - y).max()), float(np.hypot(c[1], c[2]))
        if off < (.08 if k == "grate" else .11) and steep < .55:
            extra[k].update(y=round(float(c[0]), 3), slope=[round(float(c[1]), 4), round(float(c[2]), 4)])
            return extra
    pits["none, too steep"] = pits.get("none, too steep", 0) + 1
    return dict(no_pit=True)


# ------------------------------------------------------------------ wells (fine)
SOIL = .045                                                    # GROUND's wells: their soil so far under the walk (fine/build.py)
WELL, ROOM, MOST = 1.2, .25, 2.5                               # fine/build.py: a new well's least side, soil round the trunk, largest side
DOWNTOWN = (250.0, -300.0)                                     # world x, z: east and north of it most wells have grates (the nine tiles: trees.py's rule)


def ground_cells(i, j):
    """GROUND's cells of tile i, j as the build will draw them (ground_grid): (heights, kinds: 0 other ground, 1 road, 2 kerb top, 3 walk,
    255 in a house) or None"""
    env = [Path(os.environ["SF_PARTS"])] if os.environ.get("SF_PARTS") else []
    for base in dict.fromkeys(env + [SF / "engine/parts"]):
        f = base / f"ground@{i}_{j}" / "ground.bin"
        if f.exists():
            raw = np.fromfile(f, dtype=np.uint8)
            return raw[:1024 * 1024 * 4].view(np.float32).reshape(1024, 1024).copy(), raw[1024 * 1024 * 4:1024 * 1024 * 5].reshape(1024, 1024).copy()
    for base in dict.fromkeys(env + [SF / "engine/parts_plain"]):
        f = base / f"ground@{i}_{j}" / "ground.pak"
        if f.exists():
            import gzip
            raw = gzip.decompress(f.read_bytes())
            if raw[:4] != b"SFG1":
                continue
            n = int(np.frombuffer(raw, np.uint32, 1, 4)[0])
            base_, step = (float(v) for v in np.frombuffer(raw, np.float32, 2, 20))
            N = n * n
            k = np.frombuffer(raw, np.uint8, N, 32).reshape(n, n).copy()
            z = np.frombuffer(raw, np.uint8, N, 32 + N).astype(np.int64) | (np.frombuffer(raw, np.uint8, N, 32 + 2 * N).astype(np.int64) << 8)
            q = np.cumsum(np.cumsum(np.where(z & 1, -((z + 1) >> 1), z >> 1).reshape(n, n), 0), 1) & 0xFFFF
            h = (base_ + step * q).astype(np.float32)
            h[k == 255] = np.nan
            return h, k
    return None


def ground_grid(i, j):
    """the heights of tile i, j as the build will draw its ground: GROUND's fine ground.bin where it is made, else its plain ground.pak
    (engine/src/groundpak.ts; the predictor's residuals summed along both ways give the steps back): 1024 x 1024 cells of 25 cm from the
    tile's south-west corner, rows along z, under houses the nearest cell's. -> function (x, z) -> y, or None without either"""
    from scipy.ndimage import distance_transform_edt
    got = ground_cells(i, j)
    h = None if got is None else got[0]
    if h is None or np.isnan(h).all():
        return None
    h = h[tuple(distance_transform_edt(np.isnan(h), return_distances=False, return_indices=True))]
    x0, z0 = T.ORIGIN_X + T.TILE * (i - .5), T.ORIGIN_Z + T.TILE * (j - .5)

    def at(x, z):
        fx, fz = (x - x0) * 4 - .5, (z - z0) * 4 - .5
        c, r = min(1022, max(0, int(math.floor(fx)))), min(1022, max(0, int(math.floor(fz))))
        tx, tz = min(1, max(0, fx - c)), min(1, max(0, fz - r))
        return float((h[r, c] * (1 - tx) + h[r, c + 1] * tx) * (1 - tz) + (h[r + 1, c] * (1 - tx) + h[r + 1, c + 1] * tx) * tz)
    return at


def ground_wells(i, j):
    """GROUND's wells round tile i, j (places.json of its fine ground parts, the tile and its eight neighbours), or None when the tile itself
    has no fine ground yet"""
    bases = list(dict.fromkeys(([Path(os.environ["SF_PARTS"])] if os.environ.get("SF_PARTS") else []) + [SF / "engine/parts"]))
    W, seen, own = [], set(), False
    for a in (i - 1, i, i + 1):
        for b in (j - 1, j, j + 1):
            for base in bases:
                f = base / f"ground@{a}_{b}" / "places.json"
                if f.exists():
                    own |= (a, b) == (i, j)
                    for w in json.loads(f.read_text()).get("wells", []):
                        if (k := (round(w["x"], 2), round(w["z"], 2))) not in seen:
                            seen.add(k)
                            W.append(w)
                    break
    return W if own else None


def into_wells(R, W):
    """each street tree into GROUND's well: the one made for it ("tree": where it stood, the well moved back from the kerb by up to 1 m)
    when they are each other's nearest, else one whose middle is within 0.6 m (trees.py main); the tree stands at the well's middle"""
    from scipy.spatial import cKDTree
    S = [r for r in R if not (r.get("park") or r.get("in_park"))]
    if not W or not S:
        return 0
    ks = cKDTree(np.array([[r["x"], r["z"]] for r in S]))
    took = set()
    made = [w for w in W if w.get("tree")]
    if made:
        kt = cKDTree(np.array([w["tree"] for w in made], float))
        for n, r in enumerate(S):
            d, k = kt.query([r["x"], r["z"]])
            if d < .6 and ks.query(made[k]["tree"])[1] == n:
                r["x"], r["z"], r["_well"] = float(made[k]["x"]), float(made[k]["z"]), made[k]
                took.add(n)
    kd = cKDTree(np.array([[w["x"], w["z"]] for w in W], float))
    for n, r in enumerate(S):
        if n not in took:
            d, k = kd.query([r["x"], r["z"]])
            if d < .6:
                r["x"], r["z"], r["_well"] = float(W[k]["x"]), float(W[k]["z"]), W[k]
    return sum(1 for r in S if r.get("_well"))


def bed_holds(G, r, trunk):
    """the tree stands in one of round7's beds with its trunk + 10 cm inside it (GROUND keeps such a bed as it is)"""
    if G.HB is None or r["on"] != "bed":
        return False
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    rr = trunk + .1
    return bool(np.isfinite(G.HB(r["x"] + rr * np.cos(a), r["z"] + rr * np.sin(a))[0]).all())


def coming_well(G, r, trunk, grid=None):
    """the well GROUND's fine ground will make for a street tree on the walk that no bed holds (fine/build.py tree_wells), for a tile whose
    ground is not made yet: a square of side 2 h along the kerb, moved back from the road by up to 1 m where the tree stands nearer to it than
    h + 35 cm. The tree goes to its middle, so that GROUND's well is made round it there and nothing moves again. None without a road near"""
    if G.roads is None:
        return None
    p = np.array([r["x"], r["z"]])
    d, k = G.roads.query(p)
    if not (.05 < d < 6):
        return None
    h = min(max(WELL / 2, trunk + ROOM), MOST / 2)
    n = (p - G.roads.data[k]) / d                              # away from the road
    e = np.array([-n[1], n[0]])                                # along the kerb
    c = p + min(max(0.0, .35 + h - d), 1.0) * n
    yw = grid(c[0], c[1]) if grid is not None else G.HG(np.array([c[0]]), np.array([c[1]]))[0][0] if G.HG else np.nan
    if not np.isfinite(yw):
        return None
    ring = [(c + h * (sa * e + sb * n)).round(3).tolist() for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return dict(ring=ring, x=round(float(c[0]), 3), z=round(float(c[1]), 3), y_walk=round(float(yw), 3), y_soil=round(float(yw) - SOIL, 3))


def well_grate(r, w, B, s):
    """the iron grate on the well w round street tree r, or None (trees.py grate(): a square well takes the grate of its size whose opening
    leaves the trunk 3 cm; the tree goes down into its bed, at most trees.SINK, so that no root shows over the grate). Most wells downtown
    have one, fewer elsewhere; in the nine tiles trees.py's own rule says where downtown is. -> dict(look, heading, y, sink)"""
    import shapely
    X, Z = r["x"], r["z"]
    if T.AREA[0] <= X < T.AREA[2] and T.AREA[1] <= Z < T.AREA[3]:
        return T.grate(r, w, B, s)
    busy = X > DOWNTOWN[0] and Z > DOWNTOWN[1]
    if T.hashed("grate", round(X, 1), round(Z, 1)) > (.85 if busy else .35):
        return None
    g = shapely.Polygon(w["ring"])
    m = g.minimum_rotated_rectangle
    c = np.asarray(m.exterior.coords)[:4]
    e = np.hypot(*(np.roll(c, -1, 0) - c).T)
    if e.max() - e.min() > .08 or g.area / m.area < .97:
        return None
    side = float(e.mean())
    size = max((q for q in T.GRATES if q - .02 <= side <= q + .12), default=None)
    fit = sorted((o, n) for n, o in T.GRATES.get(size, ()) if o >= r["trunk"] + .03)
    if not fit:
        return None
    P = B * s
    rad = np.hypot(P[:, 0], P[:, 2])
    yw = float(w["y_walk"])
    for o, look in fit:                                        # the smallest opening whose roots go under it
        out = (rad > o - .005) & (rad < side * .75) & (P[:, 1] < .6)
        sink = max(0.0, r["y"] + (float(P[out, 1].max()) if out.any() else -1) - (yw - T.GRATE_FOOT - .002))
        if sink <= T.SINK:
            break
    else:
        return None
    if look == 0:                                              # the two patterns of the first 1.2 m grate: the same along a street
        look = int(T.hashed("look", int(X // 150), int(Z // 150)) * 2)
    u = c[1] - c[0]
    return dict(look=look, heading=round(math.atan2(-u[1], u[0]), 4), y=round(yw, 3), sink=round(sink, 3))


# ------------------------------------------------------------------ one tile
class Stage(T.Stage):
    def material(self, name, sp):
        return super().material(name, TG.SPECIES[name.split(" ")[0]] if name.split(" ")[0] in TG.SPECIES else sp)


def bark_base():
    """the bark material's base for each species (trees_tex.bark_means, in memory: ten processes write no file at once)"""
    import trees_tex as TT_
    res = {}
    from PIL import Image
    for sp in TG.SPECIES.values():
        if sp.bark not in res:
            a = np.asarray(Image.open(TT_.RAW / sp.bark / f"{sp.bark}_diff_2k.jpg").convert("RGB").resize((256, 256)), np.float32) / 255
            res[sp.bark] = TT.s2lin(a).reshape(-1, 3).mean(0).round(5).tolist()
    for sp in TG.SPECIES.values():
        res[f"base {sp.name}"] = np.clip(TG.lin(sp.bark_tint) / np.array(res[sp.bark]), .2, 6).round(4).tolist()
    return res


def make_tile(i, j, finish, bark):
    """stage of trees@i_j (stage.json, stage.bin, rows.json) -> (stage folder or None when the tile has no trees, info)"""
    t0 = time.time()
    name = f"trees@{i}_{j}"
    out = OUT[finish] / f"trees@{i}_{j}"
    R = tile_rows(i, j)
    if not R:
        return None, dict(trees=0)
    G = Ground(tile_box(i, j, 2))
    G.stand(R)
    W = ground_wells(i, j)                                     # GROUND's wells where its fine ground of the tile is made (either finish stands on it then)
    in_wells = into_wells(R, W) if W else 0
    grid = ground_grid(i, j)                                   # and the heights the build will draw (round7's meshes where GROUND has made none)
    if grid is not None:
        for r in R:
            if r["on"] != "far":
                r["y"] = round(grid(r["x"], r["z"]), 3)
    for r in R:
        r["look"] = pick_look(r)
    # the tile's looks, counted once, within its budget: the least used go to their species' nearest look kept
    tris = {}

    def cost(p):                                           # fine: as the template's cards would have it (trees.py, the nine tiles' count)
        if p not in tris:
            P = grown_look(p, finish)
            lr = sum(len(d["idx"]) for m, d in P.items() if m.endswith("leaves") and not m.endswith("_fill leaves")) if finish == "fine" else 0
            tris[p] = sum(len(d["idx"]) for d in P.values()) + lr * ((1.0 if is_cluster(p) else T.as_template(p[2])) - 1)
        return tris[p]
    budget = PLAIN_TILE if finish == "plain" else T.TILE_TRIS
    use = {}
    for r in R:
        use.setdefault(r["look"], []).append(r)
    gone = 0
    while sum(cost(p) for p in use) > budget and len(use) > 1:
        many = {q[2] for q in use if sum(1 for o in use if o[2] == q[2] and o[4] == q[4]) > 1}
        p = min(use, key=lambda q: (q[2] not in many, len(use[q]), -cost(q)))     # a species keeps its last look while others have two
        kept = [q for q in use if q != p and (q[2] == p[2] and q[4] == p[4])]
        if not kept:
            kept = [q for q in use if q != p and q[4] == p[4] and (q[2] in T.WILD) == (p[2] in T.WILD)] or [q for q in use if q != p]
        for r in use.pop(p):
            q = min(kept, key=lambda q: abs(math.log(min(r["want"], MAXH.get(r["species"], 1e9)) / q[3])))
            r["look"] = q
            use[q].append(r)
            gone += 1
    for p in use:                                             # the cluster variants the leaf materials name
        if finish == "plain" and not TG.SPECIES[p[2]].palm:
            plain_species(p[2])
        elif finish == "fine" and is_cluster(p):
            cluster_species(p[2])
        elif finish == "fine" and p[2] in FILL and not p[4]:
            fill_species(p[2])
    st = Stage(out)
    st.tex = TEX
    st.bark = bark
    mesh_of, trunk, bark_of = {}, {}, {}
    info = dict(kinds={}, finish=finish)
    for p in sorted(use, key=lambda p: (p[0], p[1])):
        key, v, s, h, young = p
        pieces = grown_look(p, finish)
        if not (TEX / f"{TG.SPECIES[s].bark}_h.png").exists():
            with locked(f"bark_{TG.SPECIES[s].bark}"):
                TT.bark_height(TG.SPECIES[s].bark, TEX)
        tag = f" plain {PVERSION}" if finish == "plain" else f" {fine_tag(p)}" if fine_tag(p) else ""
        m = st.mesh(f"{key} {v}{tag} ({s} {h:.1f} m)", pieces, TG.SPECIES[s])
        mesh_of[p] = m
        B = np.vstack([d["pos"] for mt, d in pieces.items() if mt.endswith(" bark")])
        rr = np.hypot(B[:, 0], B[:, 2])[(np.abs(B[:, 1] - 1.0) < .2)]
        trunk[p] = float(np.percentile(rr[rr < 1.5], 90)) if (rr < 1.5).sum() > 8 else .1
        bark_of[p] = B
        info["kinds"][f"{key}.{v}"] = dict(species=s, height=round(h, 2), tris=st.meshes[m]["tris"], trees=len(use[p]))
    placed, pits = [], {"grate": 0, "border": 0, "well": 0, "coming well": 0}
    for r in sorted(R, key=lambda r: (r["x"], r["z"])):
        p = r["look"]
        want = min(r["want"], MAXH.get(r["species"], 1e9))
        sc = float(np.clip(want / p[3], .8, 1.25))
        tr = round(trunk[p] * sc, 3)
        w = None
        if not (r.get("park") or r.get("in_park")):
            if W is not None:
                w = r.get("_well")
            elif finish == "fine" and (r["on"] == "sidewalk" or (r["on"] == "bed" and not bed_holds(G, r, tr))):   # the wells to come
                w = coming_well(G, r, tr, grid)
                if w is not None:
                    r["x"], r["z"] = w["x"], w["z"]
                    pits["coming well"] += 1
        if w is not None:                                     # in a well of GROUND's: on its soil, under a grate or not
            r["y"], r["on"] = float(w["y_soil"]), "well"
            pits["well"] += 1
            gr = well_grate(dict(r, trunk=tr), w, bark_of[p], sc)
            if gr:
                gr["slope"] = walk_slope(G, r["x"], r["z"])
                r["y"] = round(r["y"] - gr["sink"], 3)
            extra = dict(grate=gr) if gr else {}
        else:
            extra = level_enough(G, r, pit(r, tr) or {}, pits)
            if not extra and tr >= .15:                         # on a bank the foot goes in as deep as it takes for its lower side to stand in the ground
                r["y"] = round(r["y"] - bank_sink(G, r, tr), 3)
        for k in extra:
            if k in pits:
                pits[k] += 1
        placed.append(dict(kind=r["kind"], species=r["species"], look=p[1], mesh=mesh_of[p], x=round(r["x"], 3), y=r["y"], z=round(r["z"], 3), heading=r["heading"],
                           scale=round(sc, 3), park=bool(r.get("park") or r.get("in_park")), ground="tile", kerb=r["kerb"], on=r["on"], trunk=tr, **extra))
    st.f.close()
    info.update(trees=len(placed), pits=pits, looks=len(use), remapped=gone, ground_wells=None if W is None else len(W), in_wells=in_wells, on=dict(sorted(__import__("collections").Counter(r["on"] for r in placed).items())))
    info["unique triangles"] = int(sum(m["tris"] for m in st.meshes))
    info["drawn triangles"] = int(sum(st.meshes[p["mesh"]]["tris"] for p in placed))
    info["seconds"] = round(time.time() - t0, 1)
    write_atomic(out / "rows.json", json.dumps(placed))
    write_atomic(out / "stage.json", json.dumps(dict(part=name, bin="stage.bin", meshes=st.meshes, materials=st.materials, info=info), indent=0))
    return out, info


def tiles_from_env():
    raw = (os.environ.get("SF_TILES") or os.environ.get("SF_TILE") or "").replace(";", " ").split()
    out = []
    for t in raw:
        a, b = t.split(",")
        out.append((int(a), int(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", action="store_true", help="grow every look of the library once, for SF_FINISH")
    ap.add_argument("--osm", action="store_true", help="make the city's OpenStreetMap caches")
    ap.add_argument("--keep-stage", action="store_true")
    a = ap.parse_args()
    finish = FINISH
    if finish not in OUT:
        sys.exit(f"SF_FINISH={finish}: plain or fine")
    city_osm()
    if a.osm:
        return
    if a.library:
        t0 = time.time()
        for p in LIBRARY:
            t = time.time()
            P = grown_look(p, finish)
            parts = ", ".join(f"{m} {len(d['idx'])}" for m, d in P.items())
            print(f"{p[0]}.{p[1]} {p[2]} {p[3]:.1f} m: {sum(len(d['idx']) for d in P.values())} triangles ({parts}) {time.time() - t:.1f} s", flush=True)
        print(f"library: {len(LIBRARY)} looks, {time.time() - t0:.0f} s")
        return
    tiles = tiles_from_env()
    if not tiles:
        sys.exit("SF_TILE=i,j or SF_TILES=\"i,j i,j ...\"")
    bark = bark_base()
    env = dict(os.environ, SF_FINISH=finish)
    bad = []
    for (i, j) in tiles:
        t0 = time.time()
        if finish == "fine" and max(abs(i), abs(j)) <= 1 and not os.environ.get("SF_NINE"):
            print(f"trees@{i}_{j} (fine): one of the nine tiles, whose trees trees.py made (GROUND's wells are made round them): left as they are; "
                  "SF_NINE=1 makes them anew from the library", flush=True)
            continue
        try:
            out, info = make_tile(i, j, finish, bark)
            if out is None:
                print(f"trees@{i}_{j} ({finish}): no trees, no part", flush=True)
                continue
            t1 = time.time()
            r = subprocess.run(["node", str(REPO / "engine/export/trees.mjs"), str(out)], cwd=REPO, env=env, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr[-2000:])
            if finish == "plain" and not a.keep_stage:
                (out / "stage.bin").unlink(missing_ok=True)
            print(f"trees@{i}_{j} ({finish}): {t1 - t0:.1f} s stage, {time.time() - t1:.1f} s part; {info['trees']} trees, {info['looks']} looks, "
                  f"{info['unique triangles'] / 1e6:.2f} M triangles ({info['drawn triangles'] / 1e6:.1f} M drawn), pits {info['pits']}, "
                  f"remapped {info['remapped']}; {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''}", flush=True)
        except Exception as e:                                 # noqa: BLE001
            import traceback
            traceback.print_exc()
            bad.append((i, j, repr(e)[:300]))
    if bad:
        print("failed:", bad)
        sys.exit(1)


if __name__ == "__main__":
    main()
