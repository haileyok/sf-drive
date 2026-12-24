"""More on the streets and fronts of a tile, from the data there is now; engine/export/items.py calls it for a tile (both finishes; litter in the
fine one only). What it lays:

  plants   window boxes by district (window_garden, flower_box) on street windows, vines over garage doors (garage_vine), climbers beside
           house doors and on blank walls by the walk (vine_column, jasmine_wall, ivy_wall, creeping_fig, bougainvillea, ...), pots of
           succulents on the treads and landings of raised entrances
  litter   by district and street: cans, cups, bags, bottles, flyers, cigarette ends at bars and cafes, cardboard at shops, gum trodden
           into busy pavements (gum_spots), puddles in front of shops that were hosed down, September's leaves under the street trees and
           along the kerbs near them
  sites    about 19 places of the whole map, chosen by hash from the parcels (the same whichever tiles are made), none near a landmark:
           scaffolding over a covered walk on a house front, a trench under steel plates in a traffic lane with its cones and boards, a
           tower crane on an open lot behind hoarding

Where walls are: BUILDINGS' windows (rooms_for_items@i_j.json) and doors (doors@i_j.json) say where, rays into the houses' part of the
tile (houses@i_j, the same finish if there is one) say how far out the wall stands (window glass is often set back 0.2 m, and bays stand
out). Every choice is a hash of a place (a house, a door, a window, a 2 m cell of the walk, a tile), never of what else was made.
Nothing goes where something of the placement already stands; a site clears what its pieces stand on."""
import json
import math
import pickle
import zlib
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

VERSION = "more2"
SF = Path.home() / "scratch-ref/sf-drive"
ORIGIN = np.array([830.0, 0.0, 2135.0])
TILE = 256.0
DEM_X0 = (-14 * 256.0 - 300.0, -13 * 256.0 - 300.0)     # pipeline/common.py: CORE less MARGIN
NINE = 1                      # the nine fine tiles (|i|, |j| <= 1): no site there
FLAT = {"gum_spots", "puddle"}
INSIDE = ("room", "in_", "office back", "pane", "blind", "ceiling", "shop", "behind", "roller shade")   # materials of the houses only seen through glass

# ------------------------------------------------------------------ how much, by district (SF's analysis neighbourhoods) and street
LITTER = {"Tenderloin": 1.0, "South of Market": .7, "Chinatown": .65, "Mission": .6, "Bayview Hunters Point": .5, "Financial District/South Beach": .45,
          "Haight Ashbury": .45, "North Beach": .45, "Western Addition": .4, "Hayes Valley": .35, "Nob Hill": .35, "Japantown": .3, "Castro/Upper Market": .3,
          "Inner Richmond": .3, "Inner Sunset": .3, "Mission Bay": .25, "Potrero Hill": .25, "Bernal Heights": .25, "Lone Mountain/USF": .2, "Russian Hill": .2,
          "Marina": .2, "Noe Valley": .18, "Glen Park": .18, "Golden Gate Park": .15, "Pacific Heights": .15, "West of Twin Peaks": .12, "Presidio Heights": .1,
          "Twin Peaks": .1, "Presidio": .08}
LITTER_ELSE = .25
BOXES = {"North Beach": .3, "Russian Hill": .28, "Marina": .25, "Noe Valley": .25, "Castro/Upper Market": .25, "Pacific Heights": .22, "Hayes Valley": .22,
         "Presidio Heights": .22, "Nob Hill": .2, "Haight Ashbury": .2, "Telegraph Hill": .3, "Mission": .15, "Bernal Heights": .15, "Potrero Hill": .15,
         "Inner Sunset": .14, "Inner Richmond": .14, "Lone Mountain/USF": .15, "Glen Park": .18, "Twin Peaks": .15, "Western Addition": .12, "Japantown": .1,
         "Chinatown": .12, "South of Market": .06, "Tenderloin": .06, "Bayview Hunters Point": .06, "Financial District/South Beach": .03, "Mission Bay": .03}
BOXES_ELSE = .12
CLIMB = {"Noe Valley": .22, "Castro/Upper Market": .2, "Bernal Heights": .2, "Potrero Hill": .2, "Glen Park": .2, "Twin Peaks": .18, "Haight Ashbury": .18,
         "Presidio Heights": .18, "Pacific Heights": .15, "Russian Hill": .15, "Marina": .14, "Mission": .14, "Inner Sunset": .14, "Lone Mountain/USF": .14,
         "Western Addition": .12, "Hayes Valley": .12, "Inner Richmond": .12, "West of Twin Peaks": .16, "North Beach": .1, "Nob Hill": .08, "Japantown": .06,
         "South of Market": .05, "Bayview Hunters Point": .08, "Chinatown": .03, "Tenderloin": .03, "Mission Bay": .03, "Financial District/South Beach": .02}
CLIMB_ELSE = .1
POTS = {"Mission": .35, "Noe Valley": .35, "Bernal Heights": .35, "Potrero Hill": .3, "Castro/Upper Market": .3, "Glen Park": .3, "Haight Ashbury": .25,
        "Twin Peaks": .25, "North Beach": .25, "Russian Hill": .2, "Pacific Heights": .18, "Marina": .2, "Presidio Heights": .15}
POTS_ELSE = .2
WARM = {"Mission", "Bernal Heights", "Potrero Hill", "Noe Valley", "Castro/Upper Market", "Bayview Hunters Point", "Glen Park", "Mission Bay", "Dogpatch"}
FOG = {"Inner Sunset", "Inner Richmond", "Lone Mountain/USF", "Haight Ashbury", "Twin Peaks", "West of Twin Peaks", "Presidio Heights", "Golden Gate Park"}
POSH = {"Pacific Heights", "Presidio Heights", "Russian Hill", "Marina", "Nob Hill"}
STREET = {"MARKET ST": 2.5, "06TH ST": 2.0, "MISSION ST": 1.8, "16TH ST": 1.5, "HAIGHT ST": 1.5, "GRANT AVE": 1.5, "STOCKTON ST": 1.5, "VALENCIA ST": 1.4,
          "POLK ST": 1.4, "BROADWAY": 1.4, "COLUMBUS AVE": 1.4, "24TH ST": 1.3, "CASTRO ST": 1.3, "TURK ST": 1.3, "EDDY ST": 1.3, "ELLIS ST": 1.3,
          "JONES ST": 1.3, "TAYLOR ST": 1.3, "LEAVENWORTH ST": 1.2, "HYDE ST": 1.2, "LARKIN ST": 1.2, "GOLDEN GATE AVE": 1.2, "O'FARRELL ST": 1.2,
          "POWELL ST": 1.3, "KEARNY ST": 1.2, "GEARY ST": 1.2, "GEARY BLVD": 1.2, "FILLMORE ST": 1.2, "DIVISADERO ST": 1.2, "CHESTNUT ST": 1.15,
          "UNION ST": 1.1, "CLEMENT ST": 1.2, "IRVING ST": 1.2, "03RD ST": 1.2, "HOWARD ST": 1.1, "FOLSOM ST": 1.1, "07TH ST": 1.3, "05TH ST": 1.3,
          "VAN NESS AVE": 1.1, "SOUTH VAN NESS AVE": 1.2, "24TH ST": 1.3, "18TH ST": 1.1, "HAYES ST": 1.1, "NORIEGA ST": 1.1, "9TH AVE": 1.1}
CLASS = {0: .5, 1: .3, 2: 1.1, 3: 1.2, 4: 1.0, 5: .6, 6: .3}
# litter of a 2 m cell of the walk where the density is 1: about one thing in 30 square metres
GENERAL = [("coffee_cup", .24), ("crisp_bags", .18), ("soda_cans", .16), ("cigarette_ends", .14), ("flyers", .12), ("bottles", .08)]
CARDBOARD = {"corner store": .3, "shelves": .25, "restaurant": .25, "cafe": .2, "bar": .2, "clothes": .18, "records and books": .18, "laundromat": .12,
             "gallery": .08, "barber": .06, None: .08, "empty": 0}
SMOKERS = {"bar": (3, 6), "restaurant": (1, 2), "cafe": (1, 3), "corner store": (1, 2), "laundromat": (0, 2)}
# September: how many patches of fallen leaves a street tree has (plane trees and elms drop early in a dry autumn), and which litter
SEPT = {"plane": (2.0, "plane_litter"), "elm": (1.6, "elm_litter"), "eucalyptus": (1.5, "gum_litter"), "cherry": (1.0, "cherry_litter"),
        "plum": (1.0, "plum_litter"), "magnolia": (.8, "magnolia_litter"), "brisbane": (.7, "brisbane_litter"), "olive": (.6, "olive_litter"),
        "ficus": (.5, "ficus_litter"), "pittosporum": (.5, "pittosporum_litter"), "metrosideros": (.5, "pohutukawa_litter"), "pine": (.5, "pine_litter"),
        "cypress": (.4, "cypress_litter"), "young": (.3, "leaf_litter"), "ginkgo": (.2, "ginkgo_litter"), "redwood": (.3, "leaf_litter")}
# window boxes: window_garden's eight sorts (looks 2b, 2b+1: cedar, white panels, hay rack with coir, clay, zinc, black boards, pots on an iron
# shelf, painted scallops) and flower_box's five (painted white, terracotta, painted green, brown plastic, black), by the district's taste
WG = [(1.00, .185), (1.06, .20), (.96, .17), (.82, .17), (.92, .165), (1.08, .22), (.92, .13), (.98, .19)]       # width, height of each sort's box
FB = [(.9, .19), (.7, .17), (1.1, .2), (.8, .18), (.6, .16)]
WG_MORE = {0: 16, 5: 17, 4: 18}  # looks made later of sorts 0, 5 and 4 (ivy geraniums, a box left to itself, white petunias): a third of such houses take them
TASTE = {"posh": [.5, 2.0, .3, .5, 1.5, 1.6, .6, 1.4, 1.0, .2, 1.2, .1, .6],
         "warm": [1.5, .5, 1.2, 1.5, .6, .4, 1.4, .8, .4, 1.2, .5, .6, .3],
         "dense": [.6, .4, .5, .8, .5, .3, 1.2, .4, .6, 1.2, .4, 1.4, .8],
         "else": [1.0, 1.0, .8, 1.0, .8, .7, 1.0, .8, .8, .8, .7, .6, .5]}
DENSE = {"North Beach", "Chinatown", "Tenderloin", "South of Market", "Nob Hill", "Financial District/South Beach", "Japantown"}
CLIMBERS = {"vine_column": 1.0, "jasmine_wall": 1.0, "ivy_wall": .8, "creeping_fig": .7, "bougainvillea": .6, "potato_vine": .5, "trumpet_vine": .4, "wisteria_wall": .3}
CRANE_HOODS = {"South of Market", "Mission Bay", "Financial District/South Beach", "Hayes Valley", "Mission", "Western Addition", "Tenderloin",
               "Potrero Hill", "Bayview Hunters Point", "Japantown"}
SITES = 19                    # tiles with a site, over the whole map
RAILS = {"MARKET ST", "CALIFORNIA ST", "POWELL ST", "MASON ST", "HYDE ST", "WASHINGTON ST", "JACKSON ST", "THE EMBARCADERO", "KING ST", "03RD ST",
         "CHURCH ST", "DUBOCE AVE", "JUDAH ST", "CARL ST", "TARAVAL ST", "OCEAN AVE", "WEST PORTAL AVE", "SAN JOSE AVE", "IRVING ST", "BEACH ST",
         "JEFFERSON ST", "STEUART ST", "FREMONT ST"}   # rails in the street (cable cars, streetcars, Muni Metro): no trench in their lanes
BUILD_ZONES = ("PDR", "UMU", "MB-", "P70", "MR-", "C-3", "C-2", "NCT", "RC-", "MUR", "MUO", "MUG", "SB-", "M-1", "M-2", "CMUO", "SALI", "SLI", "RED",
               "WMUG", "WMUO", "SPD", "RSD", "NC-3", "HP-RA", "TB DTR", "RH DTR", "CRNC", "SSO", "MUG")    # where big buildings go up
SIGHTS = 60.0                 # metres a site keeps from the landmarks' outlines


# ------------------------------------------------------------------ hashes: the same number for the same place, whatever else is made
def hashed(*k):
    """a number in [0, 1) for a key (floats to the centimetre)"""
    return zlib.crc32(repr(tuple(round(v, 2) if isinstance(v, float) else v for v in k)).encode()) / 2 ** 32


def u01(salt, *a):
    """numbers in [0, 1) for integer arrays a (cells of the world): splitmix of the salt's crc and the cells"""
    h = np.full(np.broadcast(*[np.asarray(v) for v in a]).shape if a else (1,), zlib.crc32(salt.encode()), np.uint64)
    with np.errstate(over="ignore"):
        for v in a:
            h = h ^ (np.asarray(v).astype(np.int64).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15))
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
    return np.atleast_1d((h >> np.uint64(11)).astype(np.float64) / 2.0 ** 53)


def pick(weights, u):
    """an index by weights for a number u in [0, 1)"""
    w = np.asarray(weights, float)
    return int(min(np.searchsorted(np.cumsum(w) / w.sum(), u, side="right"), len(w) - 1))


# ------------------------------------------------------------------ the city's data (once a process)
_CITY = {}


def city():
    """parcels (district, zoning), street centre lines sampled every 3 m, landmark outlines"""
    if _CITY:
        return _CITY
    from scipy.spatial import cKDTree
    import shapely
    P = pickle.load(open(SF / "work/bld_parcels.pkl", "rb"))
    V = list(P.values())
    cen = shapely.centroid(np.array([v["poly"] for v in V]))
    pts = np.column_stack([shapely.get_x(cen), shapely.get_y(cen)])
    _CITY["parcels"] = (cKDTree(pts), np.array([v["hood"] for v in V], object), np.array([v["zoning"] for v in V], object), pts)
    C = [s for s in pickle.load(open(SF / "work/bld_centerlines.pkl", "rb")) if s["layer"] in ("STREETS", "FREEWAYS", "STREETS_PEDESTRI", "UPROW")]
    sp, si = [], []
    for n, s in enumerate(C):
        L = s["line"].length
        for t in np.linspace(0, L, max(2, int(L / 3) + 1)):
            q = s["line"].interpolate(t)
            sp.append((q.x, q.y))
            si.append(n)
    _CITY["streets"] = (cKDTree(np.array(sp)), np.array(si), C)
    H = json.loads((SF / "work/houses/landmark_outlines.json").read_text())["hulls"]
    polys = [shapely.Polygon(h["h"]) for h in H if len(h["h"]) >= 3]
    _CITY["sights"] = (shapely.STRtree(polys), polys)
    return _CITY


def hood_of(X, Z):
    """districts (and zonings) at world points: of the nearest parcel"""
    kd, hood, zone, _ = city()["parcels"]
    _, k = kd.query(np.column_stack([np.atleast_1d(X), np.atleast_1d(Z)]))
    return hood[k], zone[k]


def street_of(X, Z, most=30.0):
    """(names, classes, distances) of the nearest street centre line at world points ('' and class 5 farther than most)"""
    kd, si, C = city()["streets"]
    d, k = kd.query(np.column_stack([np.atleast_1d(X), np.atleast_1d(Z)]), distance_upper_bound=most)
    ok = np.isfinite(d)
    names = np.array([C[si[q]]["streetname"] if o else "" for q, o in zip(np.minimum(k, len(si) - 1), ok)], object)
    cls = np.array([C[si[q]]["classcode"] if o else 5 for q, o in zip(np.minimum(k, len(si) - 1), ok)], int)
    return names, cls, d


def street_factor(X, Z):
    names, cls, _ = street_of(X, Z)
    return np.array([STREET.get(n, 1.0) * CLASS.get(int(c), .6) for n, c in zip(names, cls)])


def near_sight(X, Z, d=SIGHTS):
    import shapely
    tree, polys = city()["sights"]
    p = shapely.Point(X, Z)
    return len(tree.query(p.buffer(d), predicate="intersects")) > 0


def empty_lots():
    """parcels SF's land use counts as holding nothing (no homes, no floor space of any use, not open space, not a car park or garage, no
    special jurisdiction), 1000 to 15000 square metres, zoned for big buildings (BUILD_ZONES: not homes, not public land), not one of the
    commons of a block (...COM) nor the Port's (99...), where big buildings go up (CRANE_HOODS), clear of the landmarks, not a strip,
    wholly inside one tile, and flat enough on the bare earth -> [(id, polygon)]"""
    if "lots" in _CITY:
        return _CITY["lots"]
    import re
    import shapely
    P = pickle.load(open(SF / "work/bld_parcels.pkl", "rb"))
    dem = np.load(SF / "work/ground_h.npy", mmap_mode="r")      # USGS bare earth on whole metres, row k at z = DEM_X0[1] + k (pipeline/heightfield.py)
    J = json.loads((SF / "raw/sfgov/land_use.geojson").read_text())
    num = lambda v: float(v or 0)
    out = []
    for ft in J["features"]:
        q = ft["properties"]
        if q.get("residentia") not in (None, "None") or q.get("open_space") or q.get("parking_lo") or q.get("garage"):
            continue
        if any(num(q.get(k)) for k in ("total_comm", "retail", "pdr", "cie", "med", "visitor", "mips")) or q.get("special_jurisdiction") not in (None, "None"):
            continue
        ids = [i for i in re.findall(r"\w+", q.get("mapblklot") or "") if i in P]
        if not ids:
            continue
        v = P[ids[0]]
        poly = v["poly"]
        for i in ids[1:]:
            poly = poly.union(P[i]["poly"])
        z = str(v["zoning"])
        if not (1000 <= poly.area <= 15000) or not z.startswith(BUILD_ZONES) or ids[0].endswith("COM") or ids[0].startswith("99"):
            continue
        if v["hood"] not in CRANE_HOODS:
            continue
        c = poly.representative_point()
        if near_sight(c.x, c.y, SIGHTS + 20):
            continue
        if poly.buffer(-6).area < 150:      # a strip or a sliver: no room for a crane's foot and the stacks round it
            continue
        x0, z0, x1, z1 = poly.buffer(1).bounds
        t0 = math.floor((x0 - ORIGIN[0] + TILE / 2) / TILE), math.floor((z0 - ORIGIN[2] + TILE / 2) / TILE)
        t1 = math.floor((x1 - ORIGIN[0] + TILE / 2) / TILE), math.floor((z1 - ORIGIN[2] + TILE / 2) / TILE)
        if t0 != t1:                        # the whole lot in one tile, so one tile clears all of it
            continue
        gx, gz = np.meshgrid(np.arange(math.ceil(x0), math.floor(x1) + 1), np.arange(math.ceil(z0), math.floor(z1) + 1))
        on = shapely.contains_xy(poly, gx, gz)
        rk, ci = (gz[on] - DEM_X0[1]).astype(int), (gx[on] - DEM_X0[0]).astype(int)
        if len(rk) == 0 or rk.min() < 0 or ci.min() < 0 or rk.max() >= dem.shape[0] or ci.max() >= dem.shape[1]:
            continue                        # off the map
        hs = dem[rk, ci]
        if len(hs) < 400 or np.percentile(hs, 95) - np.percentile(hs, 5) > 5.0:     # site_crane's own test, on the bare earth
            continue
        out.append((ids[0], poly))
    out.sort(key=lambda e: e[0])
    _CITY["lots"] = out
    return out


def site_plan():
    """{tile: (what, lot)} for the whole map, from the city's data alone (the same whichever tiles are made): 4 tower cranes on empty lots
    (empty_lots, by hash, one a tile), then tiles with 8 parcels or more ranked by hash: road works (7) and scaffolds (8); none in the nine"""
    if "plan" in _CITY:
        return _CITY["plan"]
    _, hood, _, pts = city()["parcels"]
    tile = lambda x, z: (int(math.floor((x - ORIGIN[0] + TILE / 2) / TILE)), int(math.floor((z - ORIGIN[2] + TILE / 2) / TILE)))
    ok = lambda t: -17 <= t[0] <= 5 and -21 <= t[1] <= 1 and not (abs(t[0]) <= NINE and abs(t[1]) <= NINE)
    plan, n = {}, Counter()
    for lid, poly in sorted(empty_lots(), key=lambda e: hashed("crane", e[0])):
        c = poly.representative_point()
        t = tile(c.x, c.y)
        if ok(t) and t not in plan and n["crane"] < 4:
            plan[t] = ("crane", lid)
            n["crane"] += 1
    count = Counter(tile(x, z) for x, z in pts)
    for t in sorted((t for t in count if count[t] >= 8 and ok(t)), key=lambda t: hashed("site", *t)):
        if t in plan:
            continue
        if n["road"] < 7 and (hashed("road", *t) < .5 or n["scaffold"] >= 8):
            w = "road"
        elif n["scaffold"] < 8:
            w = "scaffold"
        else:
            break
        plan[t] = (w, None)
        n[w] += 1
    _CITY["plan"] = plan
    return plan


# ------------------------------------------------------------------ the houses' walls, for rays
class Walls:
    """the houses' part of a tile: its triangles (what is seen from outside) per house, for rays"""

    def __init__(self, tile, finish):
        self.src, self.meshes, self.cache = None, [], OrderedDict()
        bases = [SF / "engine/parts", SF / "engine/parts_plain"]
        for b in (bases if finish == "fine" else bases[::-1]):
            p = b / f"houses@{tile[0]}_{tile[1]}"
            if (p / "part.json").exists() and (p / "part.bin").exists():
                self.src = p
                break
        if self.src is None:
            return
        J = json.loads((self.src / "part.json").read_text())
        self.bin = np.memmap(self.src / "part.bin", np.uint8, "r")
        self.skip = np.array([any(m["name"].startswith(s) for s in INSIDE) for m in J["materials"]] + [False])
        self.meshes = J["meshes"]
        self.of_house = {m["name"].split(" ", 1)[1]: k for k, m in enumerate(self.meshes) if m["name"].startswith("house ")}
        B = []
        for m in self.meshes:
            V = np.frombuffer(self.bin, np.float32, m["verts"] * 3, m["pos"]).reshape(-1, 3)
            B.append([V[:, 0].min(), V[:, 0].max(), V[:, 2].min(), V[:, 2].max(), V[:, 1].min(), V[:, 1].max()] if len(V) else [1e9, -1e9, 1e9, -1e9, 0, 0])
        self.box = np.array(B)

    def near(self, x, z, r=3.0):
        """meshes whose box comes within r of scene x, z"""
        b = self.box
        return list(np.nonzero((b[:, 0] - r <= x) & (x <= b[:, 1] + r) & (b[:, 2] - r <= z) & (z <= b[:, 3] + r))[0]) if len(b) else []

    def tris(self, k):
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        m = self.meshes[k]
        V = np.frombuffer(self.bin, np.float32, m["verts"] * 3, m["pos"]).reshape(-1, 3)
        T = np.frombuffer(self.bin, np.uint32, m["tris"] * 3, m["idx"]).reshape(-1, 3)
        M = np.frombuffer(self.bin, np.uint16, m["tris"], m["mats"]) if "mats" in m else np.zeros(m["tris"], np.uint16)
        Tr = V[T[~self.skip[np.minimum(M, len(self.skip) - 1)]]]
        v0 = Tr[:, 0].astype(np.float32)
        self.cache[k] = (v0, (Tr[:, 1] - Tr[:, 0]).astype(np.float32), (Tr[:, 2] - Tr[:, 0]).astype(np.float32), Tr.min(1), Tr.max(1))
        while len(self.cache) > 48:
            self.cache.popitem(last=False)
        return self.cache[k]

    def cast(self, ks, O, D, far=3.0):
        """first hits of rays O + t D, 0 < t <= far, on meshes ks (scene coordinates) -> t, inf where none"""
        O, D = np.atleast_2d(np.asarray(O, float)), np.atleast_2d(np.asarray(D, float))
        D = np.broadcast_to(D, O.shape)
        out = np.full(len(O), np.inf)
        if self.src is None or not len(ks):
            return out
        lo = np.minimum(O, O + D * far).min(0) - .02
        hi = np.maximum(O, O + D * far).max(0) + .02
        parts = []
        for k in ks:
            v0, e1, e2, a, b = self.tris(k)
            m = (b[:, 0] >= lo[0]) & (a[:, 0] <= hi[0]) & (b[:, 2] >= lo[2]) & (a[:, 2] <= hi[2]) & (b[:, 1] >= lo[1]) & (a[:, 1] <= hi[1])
            if m.any():
                parts.append((v0[m], e1[m], e2[m]))
        if not parts:
            return out
        v0, e1, e2 = (np.concatenate([p[i] for p in parts]).astype(np.float64) for i in range(3))
        for s in range(0, len(O), 64):
            o, d = O[s:s + 64, None, :], D[s:s + 64, None, :]
            p = np.cross(d, e2[None])
            det = (e1[None] * p).sum(-1)
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            q0 = o - v0[None]
            u = (q0 * p).sum(-1) * inv
            q = np.cross(q0, e1[None])
            v = (q * d).sum(-1) * inv
            t = (e2[None] * q).sum(-1) * inv
            hit = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 1e-4) & (t <= far)
            out[s:s + 64] = np.where(hit, t, np.inf).min(1)
        return out

    def offsets(self, ks, P, n, start=1.5):
        """how far out the wall stands at scene points P (k, 3) along the horizontal normal n (2,): + in front of P, - behind; nan where no wall"""
        n3 = np.array([n[0], 0, n[1]], float)
        t = self.cast(ks, np.asarray(P, float) + n3 * start, -n3, start + 1.0)
        return np.where(np.isfinite(t), start - t, np.nan)

    def tops(self, ks, P, drop=3.0):
        """heights of what is under scene points P (k, 3) within drop below them; nan where nothing"""
        P = np.asarray(P, float)
        t = self.cast(ks, P, np.array([0, -1.0, 0]), drop)
        return np.where(np.isfinite(t), P[:, 1] - t, np.nan)


# ------------------------------------------------------------------ what stands, to keep things apart
class Free:
    """discs on the ground (x, z, radius, y0, y1, what) in cells of 2 m"""

    def __init__(self):
        self.cells = defaultdict(list)

    def add(self, x, z, r, y0, y1, what=""):
        e = (x, z, r, y0, y1, what)
        for cx in range(int(math.floor((x - r) / 2)), int(math.floor((x + r) / 2)) + 1):
            for cz in range(int(math.floor((z - r) / 2)), int(math.floor((z + r) / 2)) + 1):
                self.cells[(cx, cz)].append(e)

    def hits(self, x, z, r, y0, y1, but=(), small=0.0):
        """what of the others overlaps a disc (and a height); those narrower than small do not count"""
        seen = set()
        for cx in range(int(math.floor((x - r) / 2)), int(math.floor((x + r) / 2)) + 1):
            for cz in range(int(math.floor((z - r) / 2)), int(math.floor((z + r) / 2)) + 1):
                for e in self.cells.get((cx, cz), ()):
                    if id(e) in seen:
                        continue
                    seen.add(id(e))
                    if e[5] in but or e[2] < small:
                        continue
                    if (e[0] - x) ** 2 + (e[1] - z) ** 2 < (e[2] + r) ** 2 and e[3] < y1 and y0 < e[4]:
                        return e
        return None


# ------------------------------------------------------------------ one tile
class More:
    def __init__(self, tile, finish, cat, box_of, ground_part, G0, set_in=()):
        self.i, self.j = tile
        self.set_in = set(set_in)
        self.finish, self.cat, self.box_of = finish, cat, box_of
        self.x0, self.z0 = ORIGIN[0] + TILE * (self.i - .5), ORIGIN[2] + TILE * (self.j - .5)
        self.G0 = G0
        self.n, self.added = Counter(), Counter()
        self.rows, self.clear = [], []         # what goes, and the boxes a site clears (x, z, half along, half across, heading, y up to)
        self.clear_mask, self.clear_mask_top, self.placed_rows = None, 0.0, []     # and the cells of a lot it clears whole
        self.where = []                        # for the lead: places worth a picture
        self.on_road = []                      # footprints of a site's pieces that stand on the road: sites.json, for the cars
        self.K = None
        if G0 is not None:
            from scipy.ndimage import distance_transform_edt
            ii = distance_transform_edt(np.isnan(G0), return_distances=False, return_indices=True)
            self.G = G0[ii[0], ii[1]]
            f = ground_part(tile, "ground.bin")
            if f is not None:
                self.K = np.fromfile(f, dtype=np.uint8, count=1024 * 1024, offset=1024 * 1024 * 4).reshape(1024, 1024)
            else:
                f = ground_part(tile, "ground.pak")
                if f is not None:
                    import gzip
                    raw = gzip.decompress(f.read_bytes())
                    k = int(np.frombuffer(raw, np.uint32, 1, 4)[0])
                    if k == 1024:
                        self.K = np.frombuffer(raw, np.uint8, k * k, 32).reshape(k, k).copy()
        W = SF / f"work/houses/rooms_for_items@{self.i}_{self.j}.json"
        R = json.loads(W.read_text()) if W.exists() else {"windows": [], "shops": []}
        self.windows, self.shops = R.get("windows", []), R.get("shops", [])
        D = SF / f"work/houses/doors@{self.i}_{self.j}.json"
        self.doors = json.loads(D.read_text())["doors"] if D.exists() else []
        self.walls = None
        self.free = Free()
        self.trees = []

    # ---------------------------------------------------------- the ground
    def cell(self, X, Z):
        c, r = int((X - self.x0) * 4), int((Z - self.z0) * 4)
        return (r, c) if 0 <= c < 1024 and 0 <= r < 1024 else None

    def kind_at(self, X, Z):
        q = self.cell(X, Z)
        if q is None or self.K is None:
            return 255
        return int(self.K[q]) if not np.isnan(self.G0[q]) else 255

    def height(self, X, Z, filled=False):
        """GROUND's height (bilinear in its 25 cm cells, as items.py), None under a house unless filled"""
        G = self.G if filled else self.G0
        fx, fz = (X - self.x0) * 4 - .5, (Z - self.z0) * 4 - .5
        c0, r0 = int(math.floor(fx)), int(math.floor(fz))
        if not (0 <= c0 < 1023 and 0 <= r0 < 1023):
            return None
        q = G[r0:r0 + 2, c0:c0 + 2]
        if np.isnan(q).any():
            return None
        tx, tz = fx - c0, fz - r0
        return float((q[0, 0] * (1 - tx) + q[0, 1] * tx) * (1 - tz) + (q[1, 0] * (1 - tx) + q[1, 1] * tx) * tz)

    def slope(self, X, Z, d=.5):
        a, b, c, e = self.height(X + d, Z, True), self.height(X - d, Z, True), self.height(X, Z + d, True), self.height(X, Z - d, True)
        if None in (a, b, c, e):
            return 0.0, 0.0
        return (a - b) / (2 * d), (c - e) / (2 * d)

    def inside(self, X, Z, m=0.0):
        return self.x0 + m <= X < self.x0 + TILE - m and self.z0 + m <= Z < self.z0 + TILE - m

    def lies(self, X, Z, h, lo, hi, kinds, sx=None, sz=None):
        """the footprint of a thing (its box lo..hi in x and z, turned by h) lies on ground of these kinds -> heights at 9 points or None"""
        s, c = math.sin(h), math.cos(h)
        out = []
        for ax in (lo[0], (lo[0] + hi[0]) / 2, hi[0]):
            for az in (lo[2], (lo[2] + hi[2]) / 2, hi[2]):
                x, z = X + c * ax + s * az, Z - s * ax + c * az
                if self.kind_at(x, z) not in kinds:
                    return None
                y = self.height(x, z)
                if y is None:
                    return None
                out.append(y)
        return np.array(out)

    # ---------------------------------------------------------- rows
    def box(self, kind, look):
        return self.box_of(kind, look)

    def put(self, kind, look, X, Y, Z, h, k=1.0, sx=0.0, sz=0.0, why="", block=True):
        """a row as items.py has them, and its disc in Free"""
        look = int(look) % int(self.cat[kind]["looks"])
        r = [None, look, X % 256, Y, Z % 256, h, k, sx, sz, 0, "more"]
        self.rows.append((kind, X, Y, Z, r))
        self.n[f"{why or 'more'}: {kind}"] += 1
        self.added[kind] += 1
        if block:
            lo, hi = self.box(kind, look)
            rad = .5 * max(hi[0] - lo[0], hi[2] - lo[2]) * k
            cx, cz = (lo[0] + hi[0]) / 2 * k, (lo[2] + hi[2]) / 2 * k
            s, c = math.sin(h), math.cos(h)
            self.free.add(X + c * cx + s * cz, Z - s * cx + c * cz, rad, Y + lo[1] * k, Y + hi[1] * k, kind)

    def disc(self, kind, look, X, Z, h, k=1.0):
        lo, hi = self.box(kind, look)
        cx, cz = (lo[0] + hi[0]) / 2 * k, (lo[2] + hi[2]) / 2 * k
        s, c = math.sin(h), math.cos(h)
        return X + c * cx + s * cz, Z - s * cx + c * cz, .5 * max(hi[0] - lo[0], hi[2] - lo[2]) * k, lo[1] * k, hi[1] * k

    def fits(self, kind, look, X, Y, Z, h, k=1.0, but=(), slack=0.0, small=0.0):
        x, z, r, y0, y1 = self.disc(kind, look, X, Z, h, k)
        return self.free.hits(x, z, max(r - slack, .02), Y + y0, Y + y1, but, small) is None

    def know(self, rows):
        """what of the placement stands in the tile already, as discs"""
        for kind, X, Y, Z, r in rows:
            C = self.cat.get(kind)
            if C is None:
                continue
            k = r[6] if len(r) > 6 else 1.0
            sz, lo, hi = C["size"], C.get("min", [-.15, 0, -.15]), C.get("max", [.15, .3, .15])
            self.free.add(X, Z, min(.5 * max(sz[0], sz[2]) * k, 2.0), Y + lo[1] * k, Y + hi[1] * k, kind)
        f = None
        for base in (SF / "work/items/trees/stage", SF / "work/items/trees/plain") if self.finish == "fine" else (SF / "work/items/trees/plain", SF / "work/items/trees/stage"):
            if (base / f"trees@{self.i}_{self.j}/rows.json").exists():
                f = base / f"trees@{self.i}_{self.j}/rows.json"
                break
        if f is not None:
            self.trees = [t for t in json.loads(f.read_text()) if self.inside(t["x"], t["z"])]
            for t in self.trees:
                self.free.add(t["x"], t["z"], float(t.get("trunk", .15)) + .25, t["y"] - 1, t["y"] + 30, "tree")

    # ---------------------------------------------------------- what goes
    def before(self, rows):
        """the litter (fine), added to the placement's rows before fronts, doors and grates sort them"""
        self.know(rows)
        if self.finish != "fine" or self.K is None:
            return rows
        self.litter()
        self.leaves()
        out, self.rows = self.rows, []
        return rows + out

    def after(self, rows):
        """sites (clearing what they stand on), then plants on the fronts; -> rows"""
        if self.G0 is None or self.K is None:
            return rows
        self.walls = Walls((self.i, self.j), self.finish)
        self.n[f"houses' part for walls: {self.walls.src.name + ' ' + self.walls.src.parent.name if self.walls.src else 'none'}"] += 1
        self.free = Free()
        self.know(rows)
        self.placed_rows = rows
        self.site()
        if self.clear or self.clear_mask is not None:
            keep = []
            for q in rows:
                if self.cleared(q):
                    self.n["cleared for a site"] += 1
                else:
                    keep.append(q)
            rows = keep
            self.free = Free()
            self.know(rows)
            for kind, X, Y, Z, r in self.rows:
                if kind == "tower_crane":                  # its foot; the jib is high over all
                    self.free.add(X, Z, 3.6, Y, Y + 90, kind)
                    continue
                x, z, rad, y0, y1 = self.disc(kind, r[1], X, Z, r[5], r[6])
                self.free.add(x, z, rad, Y + y0, Y + y1, kind)
        if self.walls.src is not None:
            self.boxes()
            self.stoops()
        self.garages()
        self.climbers()
        if self.walls.src is not None:
            self.blank_walls()
        out, self.rows = self.rows, []
        return rows + out

    def cleared(self, q):
        kind, X, Y, Z, r = q
        if kind in self.set_in:
            return False
        if self.clear_mask is not None:
            c = self.cell(X, Z)
            if c is not None and self.clear_mask[c] and Y < self.clear_mask_top:
                return True
        for (x, z, ha, hc, h, ytop) in self.clear:
            s, c = math.sin(h), math.cos(h)
            dx, dz = X - x, Z - z
            a, b = dx * c - dz * s, dx * s + dz * c          # along the thing's x, along its z
            if abs(a) <= ha and abs(b) <= hc and Y <= ytop:
                return True
        return False

    # ---------------------------------------------------------- litter
    def density(self, X, Z):
        hood, _ = hood_of(X, Z)
        d = np.array([LITTER.get(h, LITTER_ELSE) for h in hood]) * street_factor(X, Z)
        if self.shop_kd is not None:
            near = np.array([len(v) for v in self.shop_kd.query_ball_point(np.column_stack([X, Z]), 12.0)])
            d = d * (1 + .5 * np.minimum(near, 2) / 2)
        return d

    def shop_points(self):
        """shops' doors: (world x, z, normal, half width, kind name)"""
        out = []
        for q in self.shops:
            d = q.get("door")
            if not d:
                continue
            a, b = np.array(d["from"], float), np.array(d["to"], float)
            m = (a + b) / 2 + ORIGIN[[0, 2]]
            out.append((m[0], m[1], np.array(q["normal"], float), float(np.linalg.norm(b - a)) / 2, q.get("kindName"), q.get("floor")))
        return out

    def litter(self):
        from scipy.spatial import cKDTree
        S = self.shop_points()
        self.shop_kd = cKDTree(np.array([[s[0], s[1]] for s in S])) if S else None
        K, G0 = self.K, self.G0
        walk = (K == 3) & ~np.isnan(G0)
        gx0, gz0 = int(math.floor(self.x0 / 2)), int(math.floor(self.z0 / 2))
        a, b = np.meshgrid(np.arange(129), np.arange(129))      # 2 m cells of the world: a along x, b along z (a tile's edge may cut them)
        A, B = (a + gx0).ravel(), (b + gz0).ravel()
        X = A * 2 + 2 * u01("litter x", A, B)
        Z = B * 2 + 2 * u01("litter z", A, B)
        c, r = np.floor((X - self.x0) * 4).astype(int), np.floor((Z - self.z0) * 4).astype(int)
        on = (c >= 0) & (c < 1024) & (r >= 0) & (r < 1024)
        on[on] = walk[r[on], c[on]]
        A, B, X, Z = A[on], B[on], X[on], Z[on]
        if not len(X):
            return
        d = self.density(X, Z)
        self.n["litter: walk cells of 2 m"] = int(len(X))
        self.n["litter: mean density"] = round(float(d.mean()), 3)
        lam = d * 4 / 30
        u1, u2 = u01("litter one", A, B), u01("litter two", A, B)
        kinds, w = zip(*GENERAL)
        for q in np.nonzero((u1 < lam) | (u2 < lam - 1))[0]:
            for m in range(1 + int(u2[q] < lam[q] - 1)):
                kd = kinds[pick(w, float(u01("litter kind", A[q], B[q], m)[0]))]
                self.lay(kd, X[q] + m * .7, Z[q] + m * .4, "litter")
        # gum where many people walk
        g = u01("gum", A, B)
        for q in np.nonzero((d > .35) & (g < np.minimum(.6, .3 * (d - .3))))[0]:
            self.lay("gum_spots", X[q], Z[q], "gum")
        # now and then a puddle where a drain pipe or an awning dripped
        p = u01("puddle", A, B)
        for q in np.nonzero(p < .006 * np.minimum(d, 1.5))[0]:
            self.lay("puddle", X[q], Z[q], "puddle")
        # at the shops: cardboard put out in the morning, puddles where the pavement was hosed, cigarette ends where people stand and smoke
        for (x, z, n, hw, what, fl) in S:
            u = np.array([-n[1], n[0]])
            key = (round(x, 1), round(z, 1))
            if hashed("cardboard", *key) < CARDBOARD.get(what, .15):
                kerb = self.to_kerb(x, z, n)
                side = 1 if hashed("cardboard side", *key) < .5 else -1
                if kerb is not None and hashed("cardboard where", *key) < .6:
                    o, a = kerb - .75, side * (hw + .6 + 1.5 * hashed("cardboard a", *key))
                else:
                    o, a = .55, side * (hw + .9 + .8 * hashed("cardboard a", *key))
                P = np.array([x, z]) + n * o + u * a
                self.lay("cardboard_bundle", P[0], P[1], "shops", h=math.atan2(n[0], n[1]) + (hashed("cardboard h", *key) - .5) * .5,
                         look=int(hashed("cardboard look", *key) * 8))
            if hashed("hosed", *key) < (.2 if what in ("restaurant", "cafe", "bar", "corner store") else .08):
                P = np.array([x, z]) + n * (1.3 + .8 * hashed("hosed o", *key)) + u * (hashed("hosed a", *key) - .5) * 2.5
                self.lay("puddle", P[0], P[1], "hosed", look=int(hashed("hosed look", *key) * 8))
            lo, hi = SMOKERS.get(what, (0, 1 if hashed("smoker", *key) < .3 else 0))
            for m in range(lo + int(hashed("smokers", *key) * (hi - lo + 1))):
                P = np.array([x, z]) + n * (.4 + 3.2 * hashed("smoke o", *key, m)) + u * (hashed("smoke a", *key, m) - .5) * (2 * hw + 4)
                self.lay("cigarette_ends", P[0], P[1], "smokers", look=int(hashed("smoke look", *key, m) * 7))
            if hashed("flyers", *key) < .25:
                P = np.array([x, z]) + n * (.3 + .6 * hashed("flyers o", *key)) + u * (hashed("flyers a", *key) - .5) * 2 * hw
                self.lay("flyers", P[0], P[1], "shops", look=int(hashed("flyers look", *key) * 7))

    def to_kerb(self, x, z, n, most=9.0):
        """metres from a door along n to the walk's edge (a kerb or road cell), None if none"""
        for t in np.arange(.5, most, .25):
            k = self.kind_at(x + n[0] * t, z + n[1] * t)
            if k in (1, 2):
                return float(t)
            if k not in (3, 0):
                return None
        return None

    def lay(self, kind, X, Z, why, h=None, look=None):
        """litter at world x, z: on the walk, on GROUND's ground, following its slope; flat ones only where the slabs are even. Its look and
        heading are hashes of its 25 cm cell unless given"""
        if kind not in self.cat or not self.inside(X, Z, .5):
            return False
        C = self.cat[kind]
        A, B = int(math.floor(X * 4)), int(math.floor(Z * 4))
        if look is None:
            look = int(u01(f"look {kind}", A, B)[0] * C["looks"])
        if h is None:
            h = float(u01(f"heading {kind}", A, B)[0] * 2 * math.pi)
        lo, hi = self.box(kind, look)
        H = self.lies(X, Z, h, lo, hi, (3,) if kind in FLAT or kind == "cardboard_bundle" else (3, 0))
        if H is None:
            self.n[f"litter off the walk: {kind}"] += 1
            return False
        sx, sz = self.slope(X, Z)
        Y = self.height(X, Z)
        # what the slope does not explain: the slabs' steps; a flat thing would sink into them
        s, c = math.sin(h), math.cos(h)
        P = [(c * ax + s * az, -s * ax + c * az) for ax in (lo[0], (lo[0] + hi[0]) / 2, hi[0]) for az in (lo[2], (lo[2] + hi[2]) / 2, hi[2])]
        res = H - (Y + np.array([sx * p[0] + sz * p[1] for p in P]))
        if kind in FLAT:
            if np.abs(res).max() > (.004 if kind == "gum_spots" else .012):
                self.n[f"litter on uneven slabs: {kind}"] += 1
                return False
            if kind == "puddle" and math.hypot(sx, sz) > .025:          # water runs off a slope
                self.n["puddles on a slope"] += 1
                return False
            Y += max(0.0, float(res.max())) + .0004
        else:
            Y += max(0.0, float(res.max()) * .5)
        but = ("tree_grate", "tree_border") + (() if kind in FLAT else tuple(FLAT))
        if not self.fits(kind, look, X, Y, Z, h, 1.0, but=but, slack=.03):
            self.n[f"litter where something stands: {kind}"] += 1
            return False
        self.put(kind, look, X, Y, Z, h, 1.0, sx, sz, why)
        return True

    def leaves(self):
        """September under the street trees: patches of their own leaves on the walk and in the gardens, strips in the gutter where a kerb is near"""
        for t in self.trees:
            sp = t.get("species", "young")
            rate, kind = SEPT.get(sp, (.3, "leaf_litter"))
            if kind not in self.cat:
                kind = "leaf_litter"
            X0, Z0 = float(t["x"]), float(t["z"])
            key = (round(X0, 1), round(Z0, 1))
            k = float(t.get("scale", 1.0))
            n = int(rate * k + hashed("leaves n", *key))
            crown = 2.2 + 1.6 * min(k, 1.6)
            for m in range(n):
                a = 2 * math.pi * hashed("leaves a", *key, m)
                rr = .75 + (crown - .75) * math.sqrt(hashed("leaves r", *key, m))
                self.lay(kind, X0 + math.cos(a) * rr, Z0 + math.sin(a) * rr, "september", h=2 * math.pi * hashed("leaves h", *key, m),
                         look=int(hashed("leaves look", *key, m) * self.cat[kind]["looks"]))
            if t.get("park"):
                continue
            g = self.gutter(X0, Z0, 4.0)
            for m, (x, z, away) in enumerate(g[:int(rate * .7 + hashed("gutter n", *key))]):
                h = math.atan2(away[0], away[1])
                look = int(hashed("gutter look", *key, m) * self.cat["gutter_leaves"]["looks"])
                Y = self.height(x, z)
                if Y is None or not self.fits("gutter_leaves", look, x, Y, z, h, 1.0, slack=.05):
                    continue
                sx, sz = self.slope(x, z)
                self.put("gutter_leaves", look, x, Y + .002, z, h, 1.0, sx, sz, "september")

    def gutter(self, X, Z, r):
        """places in the gutter within r of x, z: road cells next to a kerb, 2 m apart, the nearest first -> [(x, z, away from the kerb)]"""
        if not hasattr(self, "gut"):
            K = self.K
            kerb = np.pad(K == 2, 1)
            v = np.zeros((1024, 1024, 2))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    m = kerb[1 + dr:1025 + dr, 1 + dc:1025 + dc]
                    v[..., 0] += m * dc
                    v[..., 1] += m * dr
            self.gut = ((K == 1) & (np.abs(v).sum(-1) > 0), v)
        q = self.cell(X, Z)
        if q is None:
            return []
        R = int(r * 4)
        r0, r1, c0, c1 = max(0, q[0] - R), min(1024, q[0] + R + 1), max(0, q[1] - R), min(1024, q[1] + R + 1)
        mask, v = self.gut
        rr, cc = np.nonzero(mask[r0:r1, c0:c1])
        out = []
        for a, b in zip(rr + r0, cc + c0):
            x, z = self.x0 + (b + .5) / 4, self.z0 + (a + .5) / 4
            away = -v[a, b] / np.linalg.norm(v[a, b])
            out.append((math.hypot(x - X, z - Z), x + away[0] * .12, z + away[1] * .12, away))
        out.sort(key=lambda e: e[0])
        picked = []
        for d, x, z, away in out:
            if all(math.hypot(x - p_[0], z - p_[1]) > 2.0 for p_ in picked):
                picked.append((x, z, away))
            if len(picked) >= 4:
                break
        return picked

    # ---------------------------------------------------------- windows: boxes by district
    def street_ahead(self, x, z, n, most=12.0):
        for t in np.arange(1.0, most, 1.0):
            if self.kind_at(x + n[0] * t, z + n[1] * t) in (1, 2, 3):
                return True
        return False

    def boxes(self):
        W = self.windows
        by = defaultdict(list)
        for k, w in enumerate(W):
            by[w["house"]].append(k)
        for house, ks in by.items():
            c0 = W[ks[0]]["c"]
            hood, zone = hood_of(c0[0] + ORIGIN[0], c0[2] + ORIGIN[2])
            hood = hood[0]
            if hashed("boxes", house) >= BOXES.get(hood, BOXES_ELSE):
                continue
            taste = "posh" if hood in POSH else "warm" if hood in WARM else "dense" if hood in DENSE else "else"
            sort = pick(TASTE[taste], hashed("box sort", house))          # 0-7 window_garden's sorts, 8-12 flower_box's looks
            mesh = self.walls.of_house.get(house)
            ks_mesh = [mesh] if mesh is not None else None
            floors = sorted({round(W[k]["sill"] * 2) / 2 for k in ks})
            every = hashed("box floors", house) < .3
            which = floors[int(hashed("box floor", house) * len(floors))] if floors else None
            for k in ks:
                w = W[k]
                if w.get("balcony") or w.get("shutters") or w.get("cat"):
                    continue
                if not every and round(w["sill"] * 2) / 2 != which and hashed("box this floor", house, round(w["sill"], 1)) > .3:
                    continue
                if hashed("box window", house, k) > .8:
                    continue
                self.window_box(w, sort, ks_mesh or self.walls.near(w["c"][0], w["c"][2], 2.0), house)

    def window_box(self, w, sort, ks, house):
        n = np.array(w["n"], float)
        n /= max(np.linalg.norm(n), 1e-9)
        u = np.array([-n[1], n[0]])
        cx, cz = w["c"][0] + ORIGIN[0], w["c"][2] + ORIGIN[2]
        gy = self.height(cx + n[0] * 1.5, cz + n[1] * 1.5, True)
        if gy is None:
            return
        level = w["sill"] - gy
        if not (.9 <= level <= 14.0) or not self.street_ahead(cx, cz, n):
            self.n["window boxes: window not on a street, or too low or high"] += 1
            return
        ww = float(w["w"])
        if ww < .55:
            return
        if sort < 8:
            kind, (bw, bh) = "window_garden", WG[sort]
            looks = [2 * sort, 2 * sort + 1]
        else:
            kind, (bw, bh) = "flower_box", FB[sort - 8]
            looks = [sort - 8, sort - 8 + 5]
        if kind == "window_garden" and sort in WG_MORE and WG_MORE[sort] < int(self.cat[kind]["looks"]) and hashed("box later look", house) < 1 / 3:
            looks = [WG_MORE[sort]] * 2
        two = ww >= 1.75
        if two:
            k = float(np.clip((ww - .18) / 2 / bw, .8, 1.15))
            at = [-(ww / 4 + .02), ww / 4 + .02]
        else:
            k = float(np.clip((ww - .1) / bw, .8, 1.15))
            at = [0.0]
            looks = [looks[int(hashed("box look", house, round(cx, 1)) * 2)]]
        Y = w["sill"] - .03 - bh * k
        half = bw * k / 2
        P = []
        for a in at:
            for da in (-half + .04, 0, half - .04):
                for dy in (.05, .13, bh * k + .03):
                    q = np.array([cx, cz]) + u * (a + da) - ORIGIN[[0, 2]]
                    P.append([q[0], w["sill"] - dy, q[1]])
        off = self.walls.offsets(ks, np.array(P), n)
        if np.isnan(off).any() or off.max() - off.min() > .3 or off.max() > .6 or off.min() < -.15:
            self.n["window boxes: no even wall under the sill"] += 1
            return
        o = float(off.max()) + .006
        h = math.atan2(n[0], n[1])
        for a, look in zip(at, looks):
            X, Z = cx + u[0] * a + n[0] * o, cz + u[1] * a + n[1] * o
            if not self.inside(X, Z):
                return
            if not self.fits(kind, look, X, Y, Z, h, k, slack=.05):
                self.n["window boxes: something there already"] += 1
                return
        for a, look in zip(at, looks):
            self.put(kind, look, cx + u[0] * a + n[0] * o, Y, cz + u[1] * a + n[1] * o, h, k, why="window boxes")

    # ---------------------------------------------------------- doors: vines over garages, climbers beside doors, pots on the steps
    def door_list(self, kind):
        for d in self.doors:
            if d.get("kind") != kind:
                continue
            a, b = np.array(d["from"], float), np.array(d["to"], float)
            n = np.array(d["n"], float)
            n /= max(np.linalg.norm(n), 1e-9)
            L = float(np.linalg.norm(b - a))
            if L < .5:
                continue
            m = (a + b) / 2 + ORIGIN[[0, 2]]
            yield d, m, n, np.array([-n[1], n[0]]), L / 2, float(d.get("y", 0))

    def wall_fit(self, m, n, u, y, lo, hi, door_hw=None, door_head=None, steps=(5, 5), ks=None):
        """how far out from the door line (world m, normal n) a thing over the box lo..hi (along u: x, up: y) has to stand to clear the wall:
        the most any of it stands out (nothing may stand out more than 15 cm: a bay, a stair, a downpipe's shoe), or None where the wall is
        missing (more than one sample in ten finds nothing within a metre behind the line) or mostly set back (windows, openings: two in
        five). Samples in the door opening are left out. Without the houses' part: 0 (door lines lie on the walls within 10 cm)"""
        if self.walls.src is None:
            return 0.0
        P = []
        for a in np.linspace(lo[0] + .1, hi[0] - .1, steps[0]):
            for yy in np.linspace(max(lo[1], .3), hi[1] - .15, steps[1]):
                if door_hw is not None and abs(a) < door_hw - .05 and yy < door_head:
                    continue
                q = m + u * a - ORIGIN[[0, 2]]
                P.append([q[0], y + yy, q[1]])
        if not P:
            return 0.0
        if ks is None:
            q = m - ORIGIN[[0, 2]]
            ks = self.walls.near(q[0], q[1], 1.0 + max(abs(lo[0]), abs(hi[0])))
        off = self.walls.offsets(ks, np.array(P), n)
        bad = np.isnan(off)
        if bad.mean() > .1:
            return None
        off = off[~bad]
        if off.max() > .15 or (off < -.1).mean() > .4:
            return None
        return max(0.0, float(off.max()))

    def clear_of_doors(self, m, u, a0, a1, but):
        """no other door's opening along this wall between a0 and a1 (metres along u from world m)"""
        for d, m2, n2, u2, hw2, y2 in self.all_doors:
            if d is but:
                continue
            p = m2 - m
            if abs(p @ np.array([u[1], -u[0]])) > 1.2:
                continue
            t = p @ u
            if t + hw2 > a0 - .2 and t - hw2 < a1 + .2:
                return False
        return True

    def garages(self):
        self.all_doors = [x for k in ("house", "garage", "shop") for x in self.door_list(k)]
        for d, m, n, u, hw, y in self.door_list("garage"):
            if not self.inside(m[0], m[1]):
                continue
            hood = hood_of(m[0], m[1])[0][0]
            key = (round(m[0], 1), round(m[1], 1))
            if hashed("garage vine", *key) >= CLIMB.get(hood, CLIMB_ELSE) * 1.5:
                continue
            k = float(np.clip(hw / 1.32, .8, 1.3))
            h = math.atan2(n[0], n[1])
            for t in range(2):
                look = (int(hashed("garage look", *key) * 8) + t) % 8
                lo, hi = self.box("garage_vine", look)
                lo, hi = lo * k, hi * k
                # the form's x (along the wall) runs along (cos h, -sin h) = (n_z, -n_x) = -u
                a0, a1 = -hi[0], -lo[0]
                if not self.clear_of_doors(m, u, a0, a1, d):
                    continue
                out = self.wall_fit(m, n, u, y, (a0, lo[1]), (a1, hi[1]), door_hw=hw, door_head=2.25 * k)
                if out is None:
                    self.n["garage vines: wall not even"] += 1
                    continue
                X, Z = m[0] + n[0] * (out + .005), m[1] + n[1] * (out + .005)
                if not self.fits("garage_vine", look, X, y, Z, h, k, slack=.3, small=.2):
                    self.n["garage vines: something there already"] += 1
                    continue
                self.put("garage_vine", look, X, y, Z, h, k, why="garage vines")
                break

    def climber_kind(self, hood, key, blank=False):
        w = dict(CLIMBERS)
        if blank:
            w = {"ivy_wall": 1.0, "creeping_fig": 1.2, "jasmine_wall": .3, "potato_vine": .2, "bougainvillea": .2}
        if hood in WARM:
            for k, f in (("bougainvillea", 3.0), ("trumpet_vine", 1.5), ("potato_vine", 1.3)):
                if k in w:
                    w[k] *= f
        if hood in FOG:
            for k, f in (("ivy_wall", 1.5), ("creeping_fig", 1.3), ("bougainvillea", .3)):
                if k in w:
                    w[k] *= f
        if hood in POSH:
            for k, f in (("wisteria_wall", 3.0), ("jasmine_wall", 1.3), ("ivy_wall", 1.3)):
                if k in w:
                    w[k] *= f
        names = [k for k in w if k in self.cat]
        return names[pick([w[k] for k in names], hashed("climber kind", *key))]

    def climbers(self):
        """beside house doors, on the ground, where the wall is even and no window is near"""
        for d, m, n, u, hw, y in self.door_list("house"):
            if not self.inside(m[0], m[1]):
                continue
            hood = hood_of(m[0], m[1])[0][0]
            key = (round(m[0], 1), round(m[1], 1))
            f = CLIMB.get(hood, CLIMB_ELSE) * (1.8 if street_factor(m[0], m[1])[0] <= 1.0 else .9)
            if hashed("climber", *key) >= f:
                continue
            side0 = 1 if hashed("climber side", *key) < .5 else -1
            hw = max(hw, self.stair_half(m, n, u, hw, y))
            done = False
            for kind in dict.fromkeys([self.climber_kind(hood, key), self.climber_kind(hood, key + ("again",))]):
                for side in (side0, -side0):
                    for t in range(3):
                        look = (int(hashed("climber look", *key) * self.cat[kind]["looks"]) + t) % self.cat[kind]["looks"]
                        if self.climb(kind, look, m, n, u, hw, side, d, "climbers by doors", wall_y=None):
                            done = True
                            break
                    if done:
                        break
                if done:
                    break

    def climb(self, kind, look, m, n, u, hw, side, door, why, wall_y=None, gap=.25, lo_ok=(3, 0)):
        """a climber standing on the ground at the wall beside a door (or at a place on a wall, hw = 0): fits, even wall, ground -> placed"""
        lo, hi = self.box(kind, look)
        k = 1.0
        h = math.atan2(n[0], n[1])
        a0f, a1f = -hi[0], -lo[0]                       # the form's x along -u
        a = side * (hw + gap) + (-a0f if side > 0 else -a1f) if hw > 0 else 0.0
        F = m + u * a                                     # its foot on the wall line
        fx, fz = F[0] + n[0] * .3, F[1] + n[1] * .3
        if self.kind_at(fx, fz) not in lo_ok:
            return False
        gy = self.height(fx, fz)
        if gy is None:
            return False
        if wall_y is not None and abs(gy - wall_y) > 1.5:
            return False
        if door is not None and not self.clear_of_doors(m, u, a + a0f, a + a1f, door):
            return False
        out = self.wall_fit(F, n, u, gy, (a0f, lo[1]), (a1f, hi[1]), steps=(4, 5))
        if out is None:
            self.n[f"{why}: wall not even"] += 1
            return False
        X, Z = F[0] + n[0] * (out + .005), F[1] + n[1] * (out + .005)
        if not self.inside(X, Z) or not self.fits(kind, look, X, gy, Z, h, k, slack=.15, small=.2):
            self.n[f"{why}: something there already"] += 1
            return False
        self.put(kind, look, X, gy - .02, Z, h, k, why=why)
        return True

    def blank_walls(self):
        """ivy and creeping fig on walls by the walk with no window or door near: the edge of the houses every few metres, by hash"""
        G0, K = self.G0, self.K
        house = np.isnan(G0)
        walk = ((K == 3) | (K == 0)) & ~house                # the walk, or a front garden
        edge = walk.copy()
        edge[1:-1, 1:-1] &= house[:-2, 1:-1] | house[2:, 1:-1] | house[1:-1, :-2] | house[1:-1, 2:]
        edge[[0, -1], :] = False
        edge[:, [0, -1]] = False
        rr, cc = np.nonzero(edge)
        if not len(rr):
            return
        gx = np.floor(self.x0 * 4).astype(int) + cc
        gz = np.floor(self.z0 * 4).astype(int) + rr
        X, Z = self.x0 + (cc + .5) / 4, self.z0 + (rr + .5) / 4
        hood, _ = hood_of(X, Z)
        p = np.array([CLIMB.get(h, CLIMB_ELSE) for h in hood]) * .025
        q = np.nonzero(u01("blank wall", gx, gz) < p)[0]
        self.n["climbers on blank walls: places tried"] += int(len(q))
        W = self.windows
        from scipy.spatial import cKDTree
        wk = cKDTree(np.array([[w["c"][0] + ORIGIN[0], w["c"][2] + ORIGIN[2]] for w in W])) if W else None
        placed = []
        for i in q:
            r, c = rr[i], cc[i]
            v = np.array([0.0, 0.0])
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if house[r + dr, c + dc]:
                        v += [dc, dr]
            if not v.any():
                continue
            n = -v / np.linalg.norm(v)
            x, z = X[i], Z[i]
            if any(math.hypot(x - a, z - b) < 6 for a, b in placed):
                continue
            # the wall's own normal: three rays at 1 m height
            gy = self.height(x, z)
            if gy is None:
                continue
            uu = np.array([-n[1], n[0]])
            P = np.array([[x + uu[0] * s - ORIGIN[0], gy + 1.0, z + uu[1] * s - ORIGIN[2]] for s in (-.6, 0, .6)])
            ks = self.walls.near(x - ORIGIN[0], z - ORIGIN[2], 2.0)
            off = self.walls.offsets(ks, P, n, start=1.0)
            if np.isnan(off).any() or abs(off[2] - off[0]) > .3:
                self.n["climbers on blank walls: no plain wall"] += 1
                continue
            wu = uu * 1.2 + n * (off[2] - off[0])
            wu /= np.linalg.norm(wu)
            nn = np.array([wu[1], -wu[0]])
            if nn @ n < 0:
                nn = -nn
            F = np.array([x, z]) + n * off[1]
            if wk is not None and any(W[k]["sill"] < gy + 4.5 and abs((np.array([W[k]["c"][0], W[k]["c"][2]]) + ORIGIN[[0, 2]] - F) @ np.array([-nn[1], nn[0]])) < 2.2
                                      for k in wk.query_ball_point(F, 3.5)):
                self.n["climbers on blank walls: a window near"] += 1
                continue
            if any(np.linalg.norm(m2 - F) < hw2 + 2.0 for d2, m2, n2, u2, hw2, y2 in self.all_doors):
                self.n["climbers on blank walls: a door near"] += 1
                continue
            hd = hood[i]
            key = (round(x, 1), round(z, 1))
            kind = self.climber_kind(hd, key, blank=True)
            look = int(hashed("blank look", *key) * self.cat[kind]["looks"])
            if not self.street_ahead(F[0], F[1], nn, 10.0):
                self.n["climbers on blank walls: not seen from a street"] += 1
                continue
            if self.climb(kind, look, F, nn, np.array([-nn[1], nn[0]]), 0.0, 1, None, "climbers on blank walls", lo_ok=(3, 0)):
                placed.append((x, z))

    def stair_half(self, m, n, u, hw, y):
        """how far to the sides of a door's middle its stairs reach (0 if it has none): down-rays a metre out"""
        if self.walls.src is None:
            return 0.0
        g = self.height(m[0] + n[0] * 3.5, m[1] + n[1] * 3.5, True)
        if g is None or y - g < .3:
            return 0.0
        q = m - ORIGIN[[0, 2]]
        A = np.arange(-hw - 2.0, hw + 2.01, .1)
        P = np.array([[q[0] + u[0] * a + n[0] * .8, y + .5, q[1] + u[1] * a + n[1] * .8] for a in A])
        T = self.walls.tops(self.walls.near(q[0], q[1], 4.0), P, y + .5 - g + .3)
        on = np.isfinite(T) & (T > g + .08)
        return float(np.abs(A[on]).max()) if on.any() else 0.0

    def stoops(self):
        """raised entrances: pots of succulents at the ends of the treads, against the riser above, and on the top landing beside the door.
        The treads are found with rays down the stairs' middle (BUILDINGS' stairs run out from the door, often from a porch set into the front)"""
        for d, m, n, u, hw, y in self.door_list("house"):
            if not self.inside(m[0], m[1]):
                continue
            hood = hood_of(m[0], m[1])[0][0]
            key = (round(m[0], 1), round(m[1], 1))
            if hashed("pots", *key) >= POTS.get(hood, POTS_ELSE):
                continue
            g = self.height(m[0] + n[0] * 4.0, m[1] + n[1] * 4.0, True)
            if g is None or y - g < .45:
                continue
            q = m - ORIGIN[[0, 2]]
            ks = self.walls.near(q[0], q[1], 5.0)
            O = np.arange(-1.2, 5.0, .04)
            P = np.array([[q[0] + n[0] * o, y + .6, q[1] + n[1] * o] for o in O])
            H = self.walls.tops(ks, P, y + .6 - g + .4)
            treads, s_ = [], 0
            while s_ < len(O):
                e = s_
                while e + 1 < len(O) and np.isfinite(H[s_]) and np.isfinite(H[e + 1]) and abs(H[e + 1] - H[s_]) < .012:
                    e += 1
                if np.isfinite(H[s_]) and O[e] - O[s_] >= .18 and g + .12 < H[s_] < y + .05:
                    treads.append((O[s_], O[e], float(np.median(H[s_:e + 1]))))
                s_ = e + 1
            if not treads:
                self.n["pots: no treads found"] += 1
                continue
            spots = []
            for t_, (o0, o1, ht) in enumerate(treads):
                om = (o0 + o1) / 2
                A = np.arange(-hw - 1.6, hw + 1.61, .04)
                Pa = np.array([[q[0] + u[0] * a + n[0] * om, ht + .4, q[1] + u[1] * a + n[1] * om] for a in A])
                T = self.walls.tops(ks, Pa, .8)
                on = np.isfinite(T) & (np.abs(T - ht) < .012)
                i0 = int(np.argmin(np.abs(A)))
                if not on[i0]:
                    continue
                l0, l1 = i0, i0
                while l0 > 0 and on[l0 - 1]:
                    l0 -= 1
                while l1 < len(A) - 1 and on[l1 + 1]:
                    l1 += 1
                e0, e1 = A[l0], A[l1]
                landing = abs(ht - y) < .05
                for side, edge in ((-1, e0), (1, e1)):
                    if landing and abs(edge) < hw + .45:
                        continue                                  # on the landing only beside the door, not before it
                    spots.append((t_, side, edge, o0, o1, ht, e1 - e0))
            placed = 0
            for (t_, side, edge, o0, o1, ht, width) in spots:
                if placed >= 4 or hashed("pot here", *key, t_, side) > .55:
                    continue
                depth = o1 - o0
                kinds = ["succulent_bowl", "jade_pot", "cactus_pot", "agave_pot"]
                kind = kinds[pick([6, 1.5, 1, 1.2], hashed("pot kind", *key, t_, side))]
                look = int(hashed("pot look", *key, t_, side) * self.cat[kind]["looks"])
                lo, hi = self.box(kind, look)
                if max(hi[2] - lo[2], hi[0] - lo[0]) > depth + .05:
                    kind, look = "succulent_bowl", look % self.cat["succulent_bowl"]["looks"]
                    lo, hi = self.box(kind, look)
                r_ = .5 * max(hi[2] - lo[2], hi[0] - lo[0])
                if 2 * r_ > depth + .05 or width - 2 * (2 * r_ + .03) < .9:
                    continue
                a = edge - side * (r_ + .03)
                o = o0 + r_ + .02
                X = m[0] + u[0] * a + n[0] * o
                Z = m[1] + u[1] * a + n[1] * o
                h = 2 * math.pi * hashed("pot h", *key, t_, side)
                if not self.inside(X, Z) or not self.fits(kind, look, X, ht, Z, h, slack=.03):
                    continue
                self.put(kind, look, X, ht + .002, Z, h, why="pots on steps")
                placed += 1

    # ---------------------------------------------------------- sites
    def site(self):
        what, lot = site_plan().get((self.i, self.j), (None, None))
        if what is None:
            return
        order = {"crane": ["crane", "scaffold", "road"], "scaffold": ["scaffold", "road"], "road": ["road", "scaffold"]}[what]
        for w in order:
            if w == "scaffold" and self.walls.src is None:
                continue
            got = self.site_crane(lot) if w == "crane" else getattr(self, f"site_{w}")()
            if got:
                self.n[f"site: {w}" + ("" if w == what else f" (instead of {what})")] += 1
                return
        self.n[f"site: none fitted ({what})"] += 1

    def site_put(self, kind, look, X, Y, Z, h, k=1.0, sx=0.0, sz=0.0, clear_up=4.0, pad=.15):
        """a piece of a site, and the box it clears"""
        lo, hi = self.box(kind, look)
        cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
        s, c = math.sin(h), math.cos(h)
        mx, mz = X + c * cx + s * cz, Z - s * cx + c * cz
        self.clear.append((mx, mz, (hi[0] - lo[0]) / 2 + pad, (hi[2] - lo[2]) / 2 + pad, h, Y + clear_up))
        if self.kind_at(mx, mz) == 1:
            a, b = (hi[0] - lo[0]) / 2 * k, (hi[2] - lo[2]) / 2 * k     # local +x is world (cos h, -sin h), +z is (sin h, cos h)
            self.on_road.append([(mx + c * ea * a + s * eb * b, mz - s * ea * a + c * eb * b) for ea, eb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        self.put(kind, look, X, Y, Z, h, k, sx, sz, why="site")

    def site_scaffold(self):
        """a house front with four or more street windows: a covered walk along it, scaffolding stacked above to the top windows, a debris
        box at the kerb, signs, a portable toilet"""
        W = self.windows
        by = defaultdict(list)
        for k, w in enumerate(W):
            by[w["house"]].append(k)
        cands = sorted(by, key=lambda h: hashed("scaffold house", h))
        for house in cands[:400]:
            faces = defaultdict(list)
            for k in by[house]:
                n = np.array(W[k]["n"], float)
                faces[int(round(math.degrees(math.atan2(n[0], n[1])) / 10)) % 36].append(k)
            ks = max(faces.values(), key=len)
            if len(ks) < 4:
                continue
            n = np.mean([W[k]["n"] for k in ks], 0)
            n /= np.linalg.norm(n)
            u = np.array([-n[1], n[0]])
            C = np.array([[W[k]["c"][0] + ORIGIN[0], W[k]["c"][2] + ORIGIN[2]] for k in ks])
            c0 = C.mean(0)
            if not self.inside(c0[0], c0[1], 14) or near_sight(c0[0], c0[1]):
                continue
            a = (C - c0) @ u
            a0, a1 = a.min() - max(W[k]["w"] for k in ks) / 2 - .6, a.max() + max(W[k]["w"] for k in ks) / 2 + .6
            span = a1 - a0
            if not (6.0 <= span <= 26.0):
                continue
            g = self.height(c0[0] + n[0] * 3, c0[1] + n[1] * 3, True)
            if g is None or not self.street_ahead(c0[0], c0[1], n, 8):
                continue
            top = max(W[k]["top"] for k in ks)
            if not (5.0 <= top - g <= 19.0):
                continue
            mesh = self.walls.of_house.get(house)
            kss = [mesh] if mesh is not None else self.walls.near(c0[0] - ORIGIN[0], c0[1] - ORIGIN[2], 3.0)
            P = []
            for t in np.linspace(a0 + .3, a1 - .3, max(4, int(span))):
                for yy in np.arange(g + .8, top + .5, 1.3):
                    q = c0 + u * t - ORIGIN[[0, 2]]
                    P.append([q[0], yy, q[1]])
            off = self.walls.offsets(kss, np.array(P), n, start=3.0)
            off = off[np.isfinite(off)]
            if len(off) < len(P) * .6:
                continue
            front = float(off.max())
            if front - float(np.median(off)) > 1.0:
                continue
            # the walk in front: 2.6 m of it at least, from the front
            ok = True
            for t in np.linspace(a0, a1, 7):
                for o in (front + .3, front + 1.2, front + 2.1, front + 2.6):
                    p = c0 + u * t + n * o
                    if self.kind_at(p[0], p[1]) != 3:
                        ok = False
            if not ok:
                continue
            h = math.atan2(n[0], n[1])
            cw = int(hashed("scaffold walk look", house) * 4)
            sl = int(hashed("scaffold look", house) * 3)
            nb = max(2, int(round(span / 2.44)))
            st = (a0 + a1) / 2 - (nb - 1) * 2.44 / 2
            lift = 3.86 if sl < 2 else 5.79
            for b in range(nb):
                t = st + b * 2.44
                p = c0 + u * t + n * (front + .975)
                y = self.height(p[0], p[1])
                if y is None:
                    continue
                self.site_put("covered_walk", cw, p[0], y, p[1], h, clear_up=3.3)
            ns = max(2, int(round(span / 2.13)))
            st2 = (a0 + a1) / 2 - (ns - 1) * 2.13 / 2
            for b in range(ns):
                t = st2 + b * 2.13
                p = c0 + u * t + n * (front + .62)
                y = self.height(c0[0] + u[0] * t + n[0] * (front + 1.5), c0[1] + u[1] * t + n[1] * (front + 1.5))
                if y is None:
                    continue
                for lv in range(max(1, int(round((top + 1.2 - (y + 3.12)) / lift)))):
                    self.site_put("scaffold", sl, p[0], y + 3.12 + lv * lift, p[1], h, clear_up=lift + .3, pad=.3)
            # signs at the ends of the walk, the toilet beyond one end, a debris box at the kerb
            kerb = self.to_kerb(c0[0] + n[0] * front, c0[1] + n[1] * front, n, 9)
            for e, side in enumerate((-1, 1)):
                p = c0 + u * ((a0 if side < 0 else a1) + side * .7) + n * (front + .35)
                y = self.height(p[0], p[1])
                if y is not None and self.kind_at(p[0], p[1]) == 3:
                    self.site_put("site_sign", int(hashed("scaffold sign", house, e) * 9), p[0], y, p[1], math.atan2(side * u[0], side * u[1]))
            if kerb is not None:
                p = c0 + u * (a1 + 1.6) + n * (front + kerb - .9)
                y = self.height(p[0], p[1])
                if y is not None and self.lies(p[0], p[1], h, *self.box("portable_toilet", 0), (3,)) is not None and \
                        self.fits("portable_toilet", 0, p[0], y, p[1], h, slack=.1):
                    self.site_put("portable_toilet", int(hashed("scaffold toilet", house) * 3), p[0], y, p[1], math.atan2(-n[0], -n[1]))
                p = c0 + n * (front + kerb + 1.3)
                lo, hi = self.box("debris_box", 0)
                if self.lies(p[0], p[1], h, lo, hi, (1,)) is not None:
                    y = self.height(p[0], p[1])
                    sx, sz = self.slope(p[0], p[1])
                    self.site_put("debris_box", int(hashed("scaffold box", house) * 3), p[0], y, p[1], h, sx=sx, sz=sz)
                    for e, side in enumerate((-1, 1)):
                        q = p + u * side * 2.7 + n * .2
                        yq = self.height(q[0], q[1])
                        if yq is not None and self.kind_at(q[0], q[1]) == 1:
                            self.site_put("traffic_cone", int(hashed("scaffold cone", house, e) * 9), q[0], yq, q[1], 0.0)
            eye = c0 + n * (front + 6)          # for a picture: from across the street and a little aside, where that is open ground
            for d_, a_ in ((14, 7), (14, -7), (11, 5), (11, -5), (8, 4), (8, -4)):
                q = c0 + n * (front + d_) + u * a_
                if self.kind_at(q[0], q[1]) in (1, 2, 3) and self.height(q[0], q[1]) is not None:
                    eye = q
                    break
            self.where.append(dict(what="scaffold", x=round(float(eye[0]), 1), z=round(float(eye[1]), 1),
                                   look_at=[round(float(c0[0]), 1), round(float(top / 2 + g / 2), 1), round(float(c0[1]), 1)],
                                   bays=nb, stacks=ns, top=round(float(top - g), 1)))
            return True
        return False

    def site_road(self):
        """a trench under steel plates in the traffic lane beside the parking lane: plates end to end, barricades at their ends, a taper of
        cones and an arrow board upstream, a sign on the walk, the digger, a heap, a light tower and its generator"""
        kd, si, C = city()["streets"]
        cands = []
        for n_, s in enumerate(C):
            if s["layer"] != "STREETS" or int(s["classcode"]) not in (3, 4, 5) or s["streetname"] in RAILS:
                continue
            L = s["line"].length
            if L < 40:
                continue
            for t in np.arange(20, L - 20, 10.0):
                q = s["line"].interpolate(t)
                if self.inside(q.x, q.y, 25):
                    cands.append((hashed("road works", n_, round(t)), n_, t))
        cands.sort()
        for _, n_, t in cands[:300]:
            s = C[n_]
            p0, p1 = s["line"].interpolate(t - 1), s["line"].interpolate(t + 1)
            uu = np.array([p1.x - p0.x, p1.y - p0.y])
            uu /= np.linalg.norm(uu)
            if hashed("road works way", n_, round(t)) < .5:
                uu = -uu
            right = np.array([uu[1], -uu[0]])
            q = s["line"].interpolate(t)
            m = np.array([q.x, q.y])
            if near_sight(m[0], m[1]):
                continue
            # no other street within 25 m (away from crossings)
            d, k = kd.query(m, 40)
            if any(C[si[kk]]["streetname"] != s["streetname"] and dd < 22 for dd, kk in zip(d, k) if np.isfinite(dd)):
                continue
            wr = 0.0
            while wr < 12 and self.kind_at(*(m + right * (wr + .25))) == 1:
                wr += .25
            if wr < 4.5:
                continue
            o = float(np.clip(wr - 2.4 - 1.6, 1.6, wr - 1.6))
            hx = math.atan2(-uu[1], uu[0])             # the plates' long side (their x) along the street
            plates = 3 + int(hashed("road plates", n_, round(t)) * 3)
            looks = [int(hashed("road plate", n_, round(t), i) * 3) for i in range(plates)]
            lens = [self.box("steel_plate", lk)[1][0] - self.box("steel_plate", lk)[0][0] for lk in looks]
            run = sum(lens) - .06 * (plates - 1)
            P, at = [], -run / 2
            for lk, L_ in zip(looks, lens):
                lo, hi = self.box("steel_plate", lk)
                P.append((lk, m + right * o + uu * (at + L_ / 2 - (lo[0] + hi[0]) / 2), lo, hi))
                at += L_ - .06
            if any(self.lies(p[0], p[1], hx, lo, hi, (1,)) is None for lk, p, lo, hi in P):
                continue
            st = m + right * o - uu * (run / 2 + .3)
            en = m + right * o + uu * (run / 2 + .3)
            if not (self.inside(*(st - uu * 30), 2) and self.inside(*(en + uu * 10), 2)):
                continue
            # the whole scene away from crossings: no other street within 16 m of its line, from the sign upstream to the heap downstream
            near = set()
            for f_ in np.arange(0, 1.0001, .1):
                pt = (st - uu * 30) * (1 - f_) + (en + uu * 10) * f_
                near |= {C[si[kk]]["streetname"] for kk in kd.query_ball_point(pt, 16.0)}
            if near - {s["streetname"]}:
                continue
            for i, (lk, p, lo, hi) in enumerate(P):
                y = self.height(p[0], p[1])
                sx, sz = self.slope(p[0], p[1])
                self.site_put("steel_plate", lk, p[0], y + .002, p[1], hx, sx=sx, sz=sz, clear_up=1.0)
            face_up = math.atan2(-uu[0], -uu[1])         # facing traffic coming along +uu
            for e, p in enumerate((st, en)):
                for w_ in (-.8, .8):
                    b = p + right * w_
                    y = self.height(b[0], b[1])
                    if y is not None and self.kind_at(b[0], b[1]) == 1:
                        self.site_put("barricade", int(hashed("road barricade", n_, round(t), e, w_) * 4), b[0], y, b[1], face_up)
            # the taper: cones from the lane's left edge back to the parking lane, upstream
            for c_ in range(8):
                f = c_ / 7
                b = st - uu * (2 + 13 * f) + right * (-1.7 + 3.2 * f)
                y = self.height(b[0], b[1])
                if y is not None and self.kind_at(b[0], b[1]) == 1:
                    self.site_put("traffic_cone", int(hashed("road cone", n_, round(t), c_) * 9), b[0], y, b[1], 0.0, clear_up=1.2, pad=.05)
            for c_ in range(plates * 2):
                b = st + uu * (c_ * 3.28 / 2 + 1) + right * -1.7
                y = self.height(b[0], b[1])
                if y is not None and self.kind_at(b[0], b[1]) == 1:
                    if int(s["classcode"]) == 3 and c_ % 2 == 0 and c_ + 1 < plates * 2:
                        b2 = b + uu * 1.64
                        y2 = self.height(b2[0], b2[1])
                        if y2 is not None:
                            self.site_put("k_rail", int(hashed("road rail", n_, round(t), c_) * 5), b2[0], y2, b2[1], hx, clear_up=2.6)
                    elif int(s["classcode"]) != 3:
                        self.site_put("traffic_cone", int(hashed("road cone side", n_, round(t), c_) * 9), b[0], y, b[1], 0.0, clear_up=1.2, pad=.05)
            la = int(hashed("road arrow", n_, round(t)) * 2)
            for dist, lat in ((17, 0), (17, .6), (13, 0), (13, .6), (20, .6), (10, .6)):
                b = st - uu * dist + right * lat
                y = self.height(b[0], b[1])
                if y is not None and self.lies(b[0], b[1], face_up, *self.box("arrow_board", la), (1,)) is not None:
                    self.site_put("arrow_board", la, b[0], y, b[1], face_up, clear_up=2.8)
                    break
            done = False
            for dist in (26, 30, 22, 34, 18):
                for lat in (.6, 1.0, 1.5, 2.0):
                    b = st - uu * dist + right * (wr + lat)
                    if self.kind_at(b[0], b[1]) == 3 and self.height(b[0], b[1]) is not None:
                        ls = int(hashed("road sign", n_, round(t)) * 9)
                        if self.fits("site_sign", ls, b[0], self.height(b[0], b[1]), b[1], face_up, slack=.1):
                            self.site_put("site_sign", ls, b[0], self.height(b[0], b[1]), b[1], face_up)
                            done = True
                            break
                if done:
                    break
            # downstream of the plates: the open end of the trench's work, the digger, a heap, the jackhammer and compactor; in the parking lane
            # the light tower and its generator
            kit = [("mini_digger", en + uu * 2.4, hx), ("asphalt_heap" if hashed("road heap", n_, round(t)) < .5 else "spoil_heap", en + uu * 5.6, hx),
                   ("plate_compactor", en + uu * 1.0 + right * 1.1, hx), ("jackhammer", en + uu * .8 - right * .9, hx),
                   ("light_tower", m + right * (wr - 1.2) - uu * 2.5, hx), ("generator", m + right * (wr - 1.1) + uu * 2.0, hx),
                   ("orange_net", en + uu * 7.8, face_up)]
            for e, (kind, b, hh) in enumerate(kit):
                if kind not in self.cat:
                    continue
                look = int(hashed("road kit", n_, round(t), e) * self.cat[kind]["looks"])
                lo, hi = self.box(kind, look)
                if self.lies(b[0], b[1], hh, lo, hi, (1,)) is None:
                    continue
                y = self.height(b[0], b[1])
                sx, sz = self.slope(b[0], b[1])
                self.site_put(kind, look, b[0], y, b[1], hh, sx=sx * .5, sz=sz * .5, clear_up=max(2.5, hi[1] + .3))
            look_from = st - uu * 30 + right * (o - 1.5)
            self.where.append(dict(what="road works", street=s["streetname"], x=round(float(look_from[0]), 1), z=round(float(look_from[1]), 1),
                                   look_at=[round(float(m[0] + right[0] * o), 1), round(float(self.height(*m, True) or 0), 1), round(float(m[1] + right[1] * o), 1)],
                                   plates=plates))
            return True
        return False

    def site_crane(self, lot_id):
        """the empty lot site_plan chose (empty_lots): a tower crane where the lot has most room, its weights, stacks of timber, rebar and
        sheets, diggers, toilets, a light tower, and hoarding along the walk with a gate left open"""
        import shapely
        from scipy.ndimage import binary_dilation, distance_transform_edt
        poly = dict(empty_lots()).get(lot_id)
        if poly is None:
            return False
        K, G0 = self.K, self.G0
        cc_, rr_ = np.meshgrid(np.arange(1024), np.arange(1024))
        x0, z0, x1, z1 = poly.bounds
        box_ = (self.x0 + (cc_ + .5) / 4 >= x0 - 1) & (self.x0 + (cc_ + .5) / 4 <= x1 + 1) & (self.z0 + (rr_ + .5) / 4 >= z0 - 1) & (self.z0 + (rr_ + .5) / 4 <= z1 + 1)
        inside = np.zeros((1024, 1024), bool)
        inside[box_] = shapely.contains_xy(poly, self.x0 + (cc_[box_] + .5) / 4, self.z0 + (rr_[box_] + .5) / 4)
        comp = inside & ~np.isnan(G0) & (K != 1) & (K != 2) & (K != 4)
        if comp.sum() < 400 * 16:
            self.n["crane: the lot is built on or not open"] += 1
            return False
        e = distance_transform_edt(comp) / 4
        if e.max() < 4.0:
            return False
        hs = G0[comp]
        if np.percentile(hs, 95) - np.percentile(hs, 5) > 5.0:
            self.n["crane: the lot is too steep"] += 1
            return False
        r, c = np.unravel_index(int(np.argmax(e)), e.shape)
        front = comp & binary_dilation(K == 3, iterations=3)
        if front.sum() < 20:
            self.n["crane: the lot has no walk along it"] += 1
            return False
        X, Z = self.x0 + (c + .5) / 4, self.z0 + (r + .5) / 4
        fr, fc = np.nonzero(front)
        FX, FZ = self.x0 + (fc + .5) / 4, self.z0 + (fr + .5) / 4
        to_walk = np.array([FX.mean() - X, FZ.mean() - Z])
        to_walk /= max(np.linalg.norm(to_walk), 1e-9)
        y = self.height(X, Z)
        if y is None:
            return False
        on_lot = lambda x, z: (lambda q: q is not None and comp[q])(self.cell(x, z))
        look = int(hashed("crane look", self.i, self.j) * 4)
        h = math.atan2(-to_walk[0], -to_walk[1])        # the jib over the lot, away from the street
        self.clear_mask, self.clear_mask_top = comp, float(np.nanmax(hs)) + 6.0     # a site is cleared to the hoarding
        self.free = Free()
        self.know([q for q in self.placed_rows if not self.cleared(q)])
        self.put("tower_crane", look, X, y, Z, h, why="site", block=False)
        self.free.add(X, Z, 3.6, y, y + 90, "tower_crane")
        # hoarding along the frontage, each side of it (a corner lot has two) its own line: a panel every 2.44 m, a gate left open on the longest
        _, (wr_, wc_) = distance_transform_edt(K != 3, return_indices=True)
        dv = np.column_stack([wc_[fr, fc] - fc, wr_[fr, fc] - fr]).astype(float)
        ang = np.round(np.degrees(np.arctan2(dv[:, 0], dv[:, 1])) / 20).astype(int) % 18
        hl = int(hashed("crane hoarding", self.i, self.j) * 12)
        put_, sides = 0, sorted(Counter(ang).items(), key=lambda kv: -kv[1])
        for side_n, (a_, cnt) in enumerate(sides[:2]):
            if cnt < 32:
                continue
            sel = np.abs(((ang - a_ + 9) % 18) - 9) <= 1
            P = np.column_stack([FX[sel], FZ[sel]])
            mean = P.mean(0)
            w_, v_ = np.linalg.eigh(np.cov((P - mean).T))
            along = v_[:, 1]
            tw = dv[sel].mean(0)
            tw /= max(np.linalg.norm(tw), 1e-9)
            t = (P - mean) @ along
            ha = math.atan2(-along[1], along[0])          # the panels' length (their x) along the side, their street side (+z) to the walk
            if -along[1] * tw[0] + along[0] * tw[1] < 0:
                ha += math.pi
            nz = np.array([math.sin(ha), math.cos(ha)])
            off = float(np.median((P - mean) @ nz))
            tm = float((np.array([X, Z]) - mean) @ along)
            ts = np.arange(max(t.min() + 1.3, tm - 20), min(t.max() - 1.2, tm + 20) + .01, 2.44)
            mid = len(ts) // 2 + int(hashed("crane gate", self.i, self.j) * 3) - 1 if side_n == 0 else -9
            for s_, tt in enumerate(ts):
                if s_ in (mid, mid + 1) and len(ts) > 5:
                    continue
                p = mean + along * tt + nz * (off - .4)
                if not on_lot(p[0], p[1]):
                    continue
                yy = self.height(p[0], p[1])
                if yy is None:
                    continue
                self.site_put("hoarding", (hl + (s_ % 4 == 0)) % 12, p[0], yy, p[1], ha, clear_up=2.8)
                put_ += 1
        u = np.array([-to_walk[1], to_walk[0]])
        kit = [("crane_weights", 4.2, 0, 0), ("crane_weights", -4.2, 0, 0), ("lumber_stack", 2.5, -7, 1), ("rebar_bundle", -3, -6.5, 1),
               ("sheet_stack", 6, -4, 0), ("excavator", -7, -3, 1), ("mini_digger", 7.5, 3, 1), ("portable_toilet", -6, 5.5, 0),
               ("portable_toilet", -7.4, 5.5, 0), ("light_tower", 5, 6, 0), ("generator", 7.5, 6, 0), ("mixer", -2, -10, 0), ("pipe_stack", 3, -10, 1),
               ("cement_bags", 9, -1, 0), ("wheelbarrow", 1.5, 4.5, 1), ("paver_stack", -9.5, 1, 0), ("tool_chest", 4, 3.2, 0)]
        for e_, (kind, a, b, turn) in enumerate(kit):
            if kind not in self.cat:
                continue
            p = np.array([X, Z]) + u * a - to_walk * b
            hh = h + (math.pi / 2 if turn else 0) + (hashed("crane kit h", self.i, self.j, e_) - .5) * .3
            lk = int(hashed("crane kit", self.i, self.j, e_) * self.cat[kind]["looks"])
            lo, hi = self.box(kind, lk)
            if self.lies(p[0], p[1], hh, lo, hi, (0, 3)) is None or not on_lot(p[0], p[1]):
                continue
            yy = self.height(p[0], p[1])
            if not self.fits(kind, lk, p[0], yy, p[1], hh, slack=.2):
                continue
            sx, sz = self.slope(p[0], p[1])
            self.site_put(kind, lk, p[0], yy, p[1], hh, sx=sx * .5, sz=sz * .5, clear_up=max(2.5, hi[1] + .3))
        mean = np.array([FX.mean(), FZ.mean()])
        self.where.append(dict(what="tower crane", x=round(float(mean[0] + to_walk[0] * 12), 1), z=round(float(mean[1] + to_walk[1] * 12), 1),
                               look_at=[round(float(X), 1), round(float(y + 40), 1), round(float(Z), 1)], mast=[round(float(X), 1), round(float(Z), 1)],
                               hoarding=put_))
        return True

    def road_outline(self):
        """the outline of what a site puts on the road (its pieces' footprints, their hull, 30 cm round): for the cars; None if nothing"""
        if not self.on_road:
            return None
        import shapely
        from shapely.geometry.polygon import orient
        hull = orient(shapely.MultiPoint([q for r in self.on_road for q in r]).convex_hull.buffer(.3, join_style="mitre").simplify(.05), 1.0)
        w = self.where[-1] if self.where else {}
        return dict(tile=[self.i, self.j], what=w.get("what", "site"), street=w.get("street", ""), pieces=len(self.on_road),
                    area=round(hull.area, 1), polygon=[[round(x, 2), round(z, 2)] for x, z in list(hull.exterior.coords)[:-1]])

    def sites_only(self):
        """only the tile's site, with nothing of the placement round it (the pieces on the road need none of it): for sites.json"""
        if self.G0 is None or self.K is None:
            return None
        self.walls = Walls((self.i, self.j), self.finish)
        self.free = Free()
        self.placed_rows = []
        self.site()
        return self.road_outline()

    def report(self):
        return dict(version=VERSION, counts=dict(sorted(self.n.items())), added=dict(sorted(self.added.items())), places=self.where,
                    road=self.road_outline())
