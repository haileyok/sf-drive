"""Part `trees@i_j` (CONTRACT, Tiles of the city), first half: every tree of one tile grown anew (trees_grow.py), ready for engine/export/trees.mjs.

  python -I engine/export/trees.py --tile i,j        (or SF_TILE=i,j; --tile far: the park trees outside the 3 x 3 tiles)

Trees: round7's rows of every tree and palm kind whose origin lies in the tile, and the trees of the green places (the Transamerica redwoods,
Washington Square, Marini Plaza, Woh Hei Yuen, the hill's wood) at the tops of the lidar's canopy within OpenStreetMap's outlines.
Looks: per species 4 heights at the quarters of the heights wanted over all 3 x 3 tiles (young: 4 staked species), fixed in the cache
(work/items/trees/cache, by VERSION) so that a look is the same mesh in every tile. A tile takes one look a species and then more while its
3 M triangles allow; a tree takes the nearest in height that its neighbours within 15 m do not have, scaled 0.8 to 1.25.
Pictures: leaf sheets (trees_tex.py) and the bark sets (Poly Haven, CC0), in work/items/trees/tex. Writes stage.json, stage.bin and rows.json;
trees.mjs sets them onto GROUND's surface and turns street trees so that their pruned side (+x of the look) faces the kerb.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

TAU = 2 * math.pi

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trees_grow as TG  # noqa: E402
import trees_tex as TT  # noqa: E402

SF = Path.home() / "scratch-ref/sf-drive"
R7 = SF / "round7"
BLOCK, REACH = (700, 2010, 960, 2260), (25, 120)
KINDS = {f"tree_{k}": k for k in ("ficus", "pittosporum", "olive", "young", "cherry", "elm", "brisbane", "magnolia", "plane", "ginkgo", "plum", "metrosideros")}
REF = {"ginkgo": 9.0, "plum": 6.0, "cypress": 14.0, "pine": 16.0}   # round7's manifest has no height for these; its others are the species' ref
MAXH = {"plum": 7.5}                                      # a purple-leaf plum stays small, whatever the row asks
BUDGET = 350_000                                           # triangles of one tree


def ring(x, z):
    d = math.hypot(max(BLOCK[0] - x, 0, x - BLOCK[2]), max(BLOCK[1] - z, 0, z - BLOCK[3]))
    return 0 if d <= REACH[0] else 1 if d <= REACH[1] else 2


def rows():
    man = json.loads((R7 / "assets/props/manifest.json").read_text())["kinds"]
    out = []
    for f in sorted((R7 / "data/props").glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        if (i + 1) * 256 < BLOCK[0] - 130 or i * 256 > BLOCK[2] + 130 or (j + 1) * 256 < BLOCK[1] - 130 or j * 256 > BLOCK[3] + 130:
            continue
        for kind, L in json.loads(f.read_text()).items():
            if kind not in KINDS:
                continue
            ref = man.get(f"{kind}.v0", {}).get("ref") or REF.get(KINDS[kind], 7.0)
            for n in L:
                x, z = n[0] + i * 256, n[2] + j * 256
                if ring(x, z) <= 1:
                    out.append(dict(kind=kind, species=KINDS[kind], x=x, y=n[1], z=z, heading=n[3], want=n[4] * ref, ring=ring(x, z)))
    return out


class Stage:
    def __init__(self, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.f = open(out / "stage.bin", "wb")
        self.at = 0
        self.meshes, self.materials, self.mat_of = [], [], {}

    def put(self, a):
        b = np.ascontiguousarray(a).tobytes()
        here = self.at
        self.f.write(b)
        pad = (-len(b)) % 16
        self.f.write(b"\0" * pad)
        self.at += len(b) + pad
        return here

    def material(self, name, sp):
        if name in self.mat_of:
            return self.mat_of[name]
        tex = self.tex
        if name.endswith(" leaves"):
            top, under = TG.leaf_top(sp), TG.lin(sp.leaf_under)
            c, d = tex / f"leaf_{sp.name}_c.png", tex / f"leaf_{sp.name}_d.png"
            if not sp.spray and sp.leaf_len <= .08:            # a leaf of 8 cm in a cell of 128 px: 1600 px a metre, more than the screen has at 1 m
                c, d = TT.smaller(c, tex), TT.smaller(d, tex)
            m = dict(name=f"trees/{name}", family="tree", flags=["cutout", "thin"], color=str(c), detail=str(d), rough=1, metal=0, bump=.6,
                     p=[sp.through, sp.gloss, min(1, sp.gloss + .3), sp.coat, *under.round(4).tolist(), sp.under_mix,
                        round(float(top @ np.array([.2126, .7152, .0722])), 5), 0, 0, 0])
        elif name.endswith(" bark"):
            b = sp.bark
            raw = TT.RAW / b
            m = dict(name=f"trees/{name}", color=str(raw / f"{b}_diff_2k.jpg"),
                     detail=dict(normal=str(raw / f"{b}_nor_gl_2k.jpg"), gl=True, rough=[str(raw / f"{b}_rough_2k.jpg"), 0]),
                     height=str(tex / f"{b}_h.png"), base=self.bark[f"base {sp.name}"], rough=1, metal=0, bump=1)
        elif name.endswith(" twig") or name.endswith(" frond"):
            m = dict(name=f"trees/{name}", flags=["thin"], rough=.75, metal=0)       # thin lets the far levels thin twigs as leaves and needs no cut-out test on each hit
        elif name.endswith(" cut"):
            m = dict(name=f"trees/{name}", rough=.85, metal=0)
        elif name.endswith(" fruit"):
            m = dict(name=f"trees/{name}", rough=.45, metal=0, p=[0, .2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        elif name == "stake":
            m = dict(name="trees/stake", rough=.8, metal=0)
        elif name == "stake w":                                # fine: weathered pine (trees_tex.stake_pictures, from moss_wood's grain)
            c, h = TT.stake_pictures(tex)
            raw = TT.RAW / "moss_wood"
            m = dict(name="trees/stake w", color=str(c), detail=dict(normal=str(raw / "moss_wood_nor_gl_2k.jpg"), gl=True, rough=[str(raw / "moss_wood_rough_2k.jpg"), 0]),
                     height=str(h), base=TT.STAKE_BASE, rough=1, metal=0, bump=1)
        else:  # tie
            m = dict(name="trees/tie", rough=.6, metal=0)
        m.setdefault("family", "pbr")
        m.setdefault("flags", [])
        m.setdefault("p", [0] * 12)
        self.materials.append(m)
        self.mat_of[name] = len(self.materials) - 1
        return self.mat_of[name]

    def mesh(self, name, pieces, sp):
        P, N, UV, C, I, M = [], [], [], [], [], []
        n = 0
        for mat, d in pieces.items():
            k = self.material(mat, sp)
            P.append(d["pos"]), N.append(d["nrm"]), UV.append(d["uv"]), C.append(d["col"])
            I.append(d["idx"].astype(np.int64).reshape(-1, 3) + n)
            M.append(np.full(len(d["idx"]) // 3 if d["idx"].ndim == 1 else len(d["idx"]), k, np.uint16))
            n += len(d["pos"])
        pos = np.concatenate(P).astype(np.float32)
        idx = np.concatenate(I).astype(np.uint32)
        mats = np.concatenate(M)
        assert len(mats) == len(idx)
        e = dict(name=name, verts=len(pos), tris=len(idx), pos=self.put(pos), nrm=self.put(np.concatenate(N).astype(np.float32)),
                 uv=self.put(np.concatenate(UV).astype(np.float32)), col=self.put(np.concatenate(C).astype(np.uint8)),
                 x=self.put(np.zeros(len(pos), np.uint32)), idx=self.put(idx), mats=self.put(mats),
                 lo=pos.min(0).round(3).tolist(), hi=pos.max(0).round(3).tolist())
        self.meshes.append(e)
        return len(self.meshes) - 1


TILE, ORIGIN_X, ORIGIN_Z = 256.0, 830.0, 2135.0
AREA = (446.0, 1751.0, 1214.0, 2519.0)                      # the first 3 x 3 tiles: world x0, z0, x1, z1
TILE_TRIS = 3_000_000                                      # triangles of trees a tile, before slimming (CONTRACT, Tiles of the city)
VERSION = "t2"                                             # of the looks in the cache: change it when the trees change
# species made for speed (rays through a crown): the card of each leaf drawn tight round it with k corners, k - 2 triangles against the
# template's (fewer, larger leaves where that has more; as many where it has fewer); a spray's card (elm, olive) cut along its twiglet into
# k pieces of 4 corners, 2 k triangles. Their looks are cached under VERSION + the tag. (Twigs of every species are solid, without a
# cut-out test; leaves of 8 cm or less have pictures of 512 px.)
FAST = {"ficus": ("f1", 5), "pittosporum": ("f1", 5), "brisbane": ("f1", 5), "plum": ("f1", 5), "metrosideros": ("f1", 5), "cherry": ("f3", 5),
        "magnolia": ("f3", 5), "eucalyptus": ("f3", 5), "poplar": ("f3", 5), "plane": ("f1", 6), "ginkgo": ("f1", 6), "elm": ("f2", 3),
        "olive": ("f2", 3)}
WORK = SF / "work/items/trees"
SPEC_OF = {**{f"tree_{k}": k for k in TG.SPECIES if not TG.SPECIES[k].palm}, "tree_young": "young", "palm_queen": "palm_queen",
           "palm_canary": "palm_canary"}
WILD = {"redwood", "cypress", "pine", "eucalyptus", "poplar"}   # grown as they stand in a park, unpruned, wherever they are


def tile_of(x, z):
    return math.floor((x - ORIGIN_X + TILE / 2) / TILE), math.floor((z - ORIGIN_Z + TILE / 2) / TILE)


def street_rows():
    """round7's rows of every tree and palm kind in the 3 x 3 tiles"""
    man = json.loads((R7 / "assets/props/manifest.json").read_text())["kinds"]
    out = []
    for f in sorted((R7 / "data/props").glob("*_*.json")):
        i, j = map(int, f.stem.split("_"))
        if (i + 1) * 256 < AREA[0] or i * 256 > AREA[2] or (j + 1) * 256 < AREA[1] or j * 256 > AREA[3]:
            continue
        for kind, L in json.loads(f.read_text()).items():
            if not (kind.startswith("tree_") or kind.startswith("palm_")):
                continue
            sp = SPEC_OF.get(kind, "ficus")
            ref = man.get(f"{kind}.v0", {}).get("ref") or REF.get(sp, 7.0)
            for n in L:
                x, z = n[0] + i * 256, n[2] + j * 256
                if AREA[0] <= x < AREA[2] and AREA[1] <= z < AREA[3]:
                    out.append(dict(kind=kind, species=sp, x=x, y=n[1], z=z, heading=n[3], want=n[4] * ref))
    return out


def osm_parks():
    """parks, gardens and woods round the 3 x 3 tiles from OpenStreetMap (cached in work/items/trees/parks.json)"""
    f = WORK / "parks.json"
    if f.exists():
        return json.loads(f.read_text())
    import osmium
    from pyproj import Transformer
    fwd = Transformer.from_crs(4326, 26910, always_xy=True)
    box = (AREA[0] - 60, AREA[1] - 60, AREA[2] + 60, AREA[3] + 60)
    areas = []

    class H(osmium.SimpleHandler):
        def area(self, a):
            t = dict(a.tags)
            if t.get("leisure") in ("park", "garden") or t.get("landuse") == "grass" or t.get("natural") in ("wood", "scrub"):
                for ring in a.outer_rings():
                    e, n = fwd.transform([p.lon for p in ring], [p.lat for p in ring])
                    P = np.column_stack([np.array(e) - 551424.0, np.array(n) - 4181376.0])
                    if P[:, 0].max() >= box[0] and P[:, 0].min() <= box[2] and P[:, 1].max() >= box[1] and P[:, 1].min() <= box[3]:
                        areas.append(dict(name=t.get("name"), what=t.get("leisure") or t.get("landuse") or t.get("natural"), ring=P.round(2).tolist()))
    H().apply_file(str(SF / "raw/osm/SanFrancisco.osm.pbf"), locations=True)
    f.write_text(json.dumps(areas))
    return areas


def osm_keepout():
    """where no trunk may stand in a park: paths and steps (lines), fountains and seating (rings), benches and bins (points); cached in keepout.json"""
    f = WORK / "keepout.json"
    if f.exists():
        return json.loads(f.read_text())
    import osmium
    from pyproj import Transformer
    fwd = Transformer.from_crs(4326, 26910, always_xy=True)
    box = (AREA[0] - 60, AREA[1] - 60, AREA[2] + 60, AREA[3] + 60)
    out = dict(lines=[], rings=[], points=[])

    def xz(lon, lat):
        e, n = fwd.transform(lon, lat)
        return [round(e - 551424.0, 2), round(n - 4181376.0, 2)]

    def near(P):
        return any(box[0] <= x <= box[2] and box[1] <= z <= box[3] for x, z in P)

    class H(osmium.SimpleHandler):
        def way(self, w):
            t = dict(w.tags)
            try:
                P = [xz(n.lon, n.lat) for n in w.nodes]
            except osmium.InvalidLocationError:
                return
            if not near(P):
                return
            if t.get("highway") in ("footway", "path", "steps", "pedestrian", "cycleway", "service") or t.get("barrier") in ("fence", "wall"):
                out["lines"].append(P)
            elif t.get("amenity") in ("fountain", "bench") or t.get("leisure") in ("outdoor_seating", "playground", "pitch") or t.get("man_made") == "water_well":
                out["rings"].append(P)

        def node(self, n):
            t = dict(n.tags)
            if t.get("amenity") in ("bench", "waste_basket", "drinking_water", "fountain", "bicycle_parking") or t.get("leisure") == "picnic_table":
                P = xz(n.location.lon, n.location.lat)
                if near([P]):
                    out["points"].append(P)
    H().apply_file(str(SF / "raw/osm/SanFrancisco.osm.pbf"), locations=True)
    f.write_text(json.dumps(out))
    return out


def clear_of(p, keep, line=2.0, ring=1.5, point=1.5):
    """True when p stands clear of the paths, rings and points in keep"""
    from matplotlib.path import Path as MPath
    x, z = float(p[0]), float(p[1])
    for P in keep["lines"]:
        A = np.array(P)
        if len(A) < 2:
            continue
        a, b = A[:-1], A[1:]
        ab = b - a
        t = np.clip(((x - a[:, 0]) * ab[:, 0] + (z - a[:, 1]) * ab[:, 1]) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
        if np.min(np.hypot(a[:, 0] + t * ab[:, 0] - x, a[:, 1] + t * ab[:, 1] - z)) < line:
            return False
    for P in keep["rings"]:
        A = np.array(P)
        if len(A) >= 3 and (MPath(A).contains_point((x, z)) or np.min(np.hypot(A[:, 0] - x, A[:, 1] - z)) < ring):
            return False
    return all(math.hypot(q[0] - x, q[1] - z) >= point for q in keep["points"])


# which trees stand in which green place, by their height in the lidar (metres): [(least height, species or shares)]
PARK_TREES = {
    "Transamerica Redwood Park": dict(spacing=4, least=12, pick=lambda h, r, edge: "redwood", height=(24, 32), grove=3.6),
    "Washington Square Park": dict(spacing=5, least=6, pick=lambda h, r, edge: ("cypress" if r < .6 else "pine") if h > 15 else ("poplar" if edge < 14 else "pine"),
                                   height=(8, 24)),
    "Marini Plaza": dict(spacing=6, least=6, pick=lambda h, r, edge: "cypress" if h > 12 else "olive", height=(5, 18)),
    "Woh Hei Yuen Recreation Center": dict(spacing=6, least=5, pick=lambda h, r, edge: "brisbane" if r < .5 else "ficus", height=(5, 14)),
    "wood": dict(spacing=7, least=7, pick=lambda h, r, edge: "eucalyptus" if h > 18 else ("cypress" if r < .5 else "pine"), height=(8, 34)),
}


REDWOODS = SF / "work/landmarks/pyr/redwoods.json"      # LANDMARKS: the grove's crowns from the 2023 lidar (0.5 m)
# the two round planters on the Clay side (OSM areas 1443168340/1, LANDMARKS): the crowns leaning out over Clay Street are theirs, one trunk each
GROVE_PLANTERS = [(1164.59, 1849.84), (1172.00, 1851.10)]


def grove_rows(street, keep):
    """Transamerica Redwood Park from LANDMARKS' crowns: coast redwoods planted in 1974 stand in clumps, 2 to 4 trunks to one crown of the lidar,
    on a ring of 1.0 to 1.8 m round it; the tallest as high as the crown's top, the others lower. None on a path, none where a street tree stands."""
    from scipy.spatial import cKDTree
    st = cKDTree(np.array([[r["x"], r["z"]] for r in street])) if street else None
    out, have = [], []
    crowns = json.loads(REDWOODS.read_text())["trees"]
    planted = {}
    for px, pz in GROVE_PLANTERS:
        i = min(range(len(crowns)), key=lambda i: math.hypot(crowns[i]["x"] - px, crowns[i]["z"] - pz))
        if math.hypot(crowns[i]["x"] - px, crowns[i]["z"] - pz) < 9:
            planted[i] = (px, pz)
    for ci, c in enumerate(crowns):
        x, z, h, R = c["x"], c["z"], c["height"], c["crown_r"]
        if ci in planted:
            q = np.array(planted[ci])
            have.append(q)
            out.append(dict(kind="park Transamerica Redwood Park", species="redwood", x=round(float(q[0]), 2), y=None, z=round(float(q[1]), 2),
                            heading=((math.sin(x * 12.9898 + z * 78.233) * 43758.5453) % 1.0) * TAU, want=float(np.clip(h, 16, 37)), park=True, crown=[round(x, 2), round(z, 2)]))
            continue
        if st is not None and st.query([x, z])[0] < 3.0:
            continue
        hsh = lambda *a: (math.sin(sum(v * k for v, k in zip(a, (12.9898, 78.233, 37.719, 4.581)))) * 43758.5453) % 1.0  # noqa: E731
        n = min(4, 2 + int(R > 5.5) + int(hsh(x, z, 1) < .6))
        a0 = hsh(x, z, 2) * TAU
        for k in range(n):
            if k == 0 and hsh(x, z, 3) < .3:
                q = np.array([x, z])                           # one trunk at the crown's middle now and then
            else:
                a = a0 + TAU * k / n + (hsh(x, z, k, 4) - .5) * .8
                rr = 1.0 + .8 * hsh(x, z, k, 5)
                q = np.array([x + rr * math.sin(a), z + rr * math.cos(a)])
            if any(float(np.hypot(*(q - p))) < 1.1 for p in have) or not clear_of(q, keep, line=1.6, ring=1.2, point=1.2):
                continue
            have.append(q)
            want = h * (1.0 if k == 0 else .78 + .17 * hsh(x, z, k, 6))
            out.append(dict(kind="park Transamerica Redwood Park", species="redwood", x=round(float(q[0]), 2), y=None, z=round(float(q[1]), 2),
                            heading=hsh(x, z, k, 7) * TAU, want=float(np.clip(want, 16, 37)), park=True, crown=[round(x, 2), round(z, 2)]))
    return out


def park_rows(street):
    """trees in the parks and the hill's wood from the tops in the lidar's canopy, where round7's rows have none"""
    from matplotlib.path import Path as MPath
    from scipy.ndimage import gaussian_filter, maximum_filter
    from scipy.spatial import cKDTree
    X0, Z0 = -3884, -3628                                  # the canopy grid (map pipeline: work/canopy.npy, 1 m)
    C = np.load(SF / "work/canopy.npy", mmap_mode="r")
    st = cKDTree(np.array([[r["x"], r["z"]] for r in street])) if street else None
    out = []
    for a in osm_parks():
        key = a["name"] if a["name"] in PARK_TREES else a["what"] if a["what"] in PARK_TREES else None
        if key is None:
            continue
        cfg = PARK_TREES[key]
        if cfg.get("grove") and REDWOODS.exists():
            if not any(r["kind"] == f"park {key}" for r in out):
                out += grove_rows(street, osm_keepout())
            continue
        P = np.array(a["ring"])
        x0, z0 = np.floor(P.min(0)).astype(int) - 3
        x1, z1 = np.ceil(P.max(0)).astype(int) + 3
        x0, z0, x1, z1 = max(x0, int(AREA[0]) - 60), max(z0, int(AREA[1]) - 60), min(x1, int(AREA[2]) + 60), min(z1, int(AREA[3]) + 60)    # and 60 m round the tiles: trees@far
        if x1 <= x0 or z1 <= z0:
            continue
        A = gaussian_filter(np.array(C[z0 - Z0:z1 - Z0, x0 - X0:x1 - X0], np.float32), 1.0)
        top = (A == maximum_filter(A, cfg["spacing"])) & (A > cfg["least"])
        zz, xx = np.nonzero(top)
        X, Z, Hh = xx + x0 + .5, zz + z0 + .5, A[zz, xx]
        poly = MPath(P)
        inside = poly.contains_points(np.column_stack([X, Z]))
        X, Z, Hh = X[inside], Z[inside], Hh[inside]
        if cfg.get("grove"):
            # a grove stands closer than the lidar's tops tell: fill the canopy with trunks in clumps, blue noise at grove metres
            gz, gx = np.nonzero(A > cfg["least"] * .8)
            G = np.column_stack([gx + x0 + .5, gz + z0 + .5])
            keep = poly.contains_points(G)
            G, gh = G[keep], A[gz[keep], gx[keep]]
            keep = osm_keepout()
            have = [p for p in np.column_stack([X, Z])]
            o = np.argsort([(math.sin(a * 91.7 + b * 47.3) * 43758.5) % 1 for a, b in G])
            for i in o:
                p = G[i]
                d = min((float(np.hypot(*(p - q))) for q in have), default=1e9)
                if d >= cfg["grove"] and float(np.min(np.hypot(P[:, 0] - p[0], P[:, 1] - p[1]))) > 1.5 and clear_of(p, keep):
                    have.append(p)
                    X, Z, Hh = np.append(X, p[0]), np.append(Z, p[1]), np.append(Hh, max(gh[i], cfg["height"][0] - 1 + 6 * ((p[0] * 7.13 + p[1] * 3.71) % 1)))
        for x, z, h in zip(X, Z, Hh):
            if st is not None and st.query([x, z])[0] < 3.5:
                continue
            edge = float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - z)))
            r = (math.sin(x * 12.9898 + z * 78.233) * 43758.5453) % 1.0
            sp = cfg["pick"](h, r, edge)
            out.append(dict(kind=f"park {key}", species=sp, x=round(float(x), 2), y=None, z=round(float(z), 2), heading=r * TAU,
                            want=float(np.clip(h * (1.04 if sp == "redwood" else 1.0), *cfg["height"])), park=True))
    return out


def all_rows():
    s = street_rows()
    if REDWOODS.exists():
        # round7's rows in Redwood Park are small street trees the city's list puts there, and its tall ones are the redwoods under other names:
        # the grove (grove_rows) takes their place, and that of those on Clay Street under a crown of the lidar
        from matplotlib.path import Path as MPath
        crowns = np.array([[c["x"], c["z"]] for c in json.loads(REDWOODS.read_text())["trees"] if c["height"] > 15])
        park = [MPath(np.array(a["ring"])) for a in osm_parks() if a["name"] == "Transamerica Redwood Park"]
        s = [r for r in s if not any(P.contains_point((r["x"], r["z"]), radius=-1.0) or P.contains_point((r["x"], r["z"]), radius=1.0) for P in park)
             and float(np.min(np.hypot(crowns[:, 0] - r["x"], crowns[:, 1] - r["z"]))) > 2.5]
    return s + park_rows(s)


def look_plan(rows, looks=4):
    """the looks of every species over the 3 x 3 tiles: [(key, v, species, height, young)]; fixed once in the cache (looks.json)"""
    f = WORK / "cache" / f"looks_{VERSION}.json"
    plan = [tuple(x) for x in json.loads(f.read_text())] if f.exists() else []
    have = {"young" if x[4] else x[2] for x in plan}
    by = {}
    for r in rows:
        by.setdefault(r["species"], []).append(r["want"])
    if not set(by) - have:
        return plan
    for spn in sorted(set(by) - have):                  # a species the plan lacks gets its looks added; those there stay as they are
        want = np.array(by[spn])
        key = "tree_young" if spn == "young" else spn if spn.startswith("palm") else f"tree_{spn}"
        if spn == "young":
            plan += [(key, v, s, float(np.clip(np.median(want) * k, 3.2, 4.8)), True) for v, (s, k) in enumerate(zip(TG.YOUNG, (1.0, .92, 1.08, .97)))]
            continue
        n = looks if len(want) > 6 else 2 if len(want) > 1 else 1
        q = np.quantile(want, [.12, .4, .65, .9][:n] if n == 4 else [.3, .75][:n] if n == 2 else [.5])
        top = MAXH.get(spn, 34 if spn in WILD else 15)
        plan += [(key, v, spn, float(np.clip(h, 3.4, top)), False) for v, h in enumerate(q)]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan))
    return plan


def as_template(s):
    """how many times as many triangles the leaves of a look of species s would have on the template's cards (a tight card with fewer
    triangles than the template's and as many leaves: Mesher.fewer). The budgets of a tree and of a tile count leaves so, so that a tree
    held to its budget keeps the leaves it had, a tile keeps the looks it had, and what the tight cards save is saved"""
    sp = TG.SPECIES.get(s)
    own = TG.outlined(sp) if sp is not None else None
    return 1.0 if own is None else max(1.0, len(TG.template(sp)["tris"]) / len(own[1]))


def grown(key, v, s, h, young):
    """one look, from the cache if it is there (the same look must be the same in every tile)"""
    f = WORK / "cache" / f"{VERSION}{FAST[s][0] if s in FAST else ''}_{key}_{v}.npz"
    if s in FAST and s not in TG.CELLS:
        TG.CELLS[s] = (TT.leaf_strips if TG.SPECIES[s].spray else TT.leaf_outlines)(s, WORK / "tex", FAST[s][1])
    if f.exists():
        z = np.load(f)
        P = {}
        for k in z.files:
            m, a = k.split("/")
            P.setdefault(m, {})[a] = z[k]
        return P
    k = 1.0
    seed = 1000 + 37 * v + len(key)
    as_tpl = as_template(s)
    for _ in range(3):                                     # at most BUDGET triangles a tree: fewer leaves if need be
        tree, pieces = TG.grow(s, h, seed=seed, young=young, leaf_k=k, park=s in WILD)
        n = sum(len(d["idx"]) for d in pieces.values())
        lr = sum(len(d["idx"]) for mt, d in pieces.items() if mt.endswith("leaves"))
        lv = lr * as_tpl
        if n - lr + lv <= BUDGET or not lv:
            break
        k *= max(.3, (BUDGET * .97 - (n - lr)) / lv)
    np.savez(f, **{f"{m}/{a}": d[a] for m, d in pieces.items() for a in d})
    return pieces


def wells():
    """GROUND's wells round the trees (places.json of its tiles ground@i_j, over the nine tiles; the region's older file beyond them)"""
    import re
    W, seen = [], set()
    for f in sorted((SF / "engine/parts").glob("ground@*/places.json")):
        if re.fullmatch(r"ground@-?\d+_-?\d+", f.parent.name):
            for w in json.loads(f.read_text())["wells"]:
                if (k := (round(w["x"], 2), round(w["z"], 2))) not in seen:
                    seen.add(k)
                    W.append(w)
    f = SF / "engine/cache/tiles_r2/places.json"
    if f.exists():
        W += [w for w in json.loads(f.read_text())["wells"] if not (AREA[0] <= w["x"] < AREA[2] and AREA[1] <= w["z"] < AREA[3])]
    return W


def stand(R, ti, tj):
    """Each tree of tile ti, tj on GROUND's ground (ground.bin: 1024 x 1024 heights of 25 cm cells from the tile's corner, rows along z, none
    under houses; then a kind a cell: 1 road): in a well on its soil, else on the ground there; a street tree's look turned so that its +x,
    pruned high, points to the nearest road within 6 m. Without the tile's ground the trees keep round7's heights (trees.mjs)."""
    gb = SF / f"engine/parts/ground@{ti}_{tj}/ground.bin"
    if not gb.exists():
        return
    from scipy.ndimage import distance_transform_edt
    x0, z0 = ORIGIN_X + TILE * (ti - .5), ORIGIN_Z + TILE * (tj - .5)
    raw = np.fromfile(gb, dtype=np.uint8)
    G = raw[:1024 * 1024 * 4].view(np.float32).reshape(1024, 1024)
    K = raw[1024 * 1024 * 4:1024 * 1024 * 5].reshape(1024, 1024)
    G = G[tuple(distance_transform_edt(np.isnan(G), return_distances=False, return_indices=True))]
    ry, rx = np.nonzero(K == 1)
    roads = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(np.column_stack([x0 + (rx + .5) / 4, z0 + (ry + .5) / 4])) if len(rx) else None
    for r in R:
        w = r.pop("well", None)
        if w is not None and math.hypot(w["x"] - r["x"], w["z"] - r["z"]) < .01:
            y = float(w["y_soil"])
            r["_well"] = w
        else:
            fx, fz = (r["x"] - x0) * 4 - .5, (r["z"] - z0) * 4 - .5
            c, q = min(1022, max(0, int(math.floor(fx)))), min(1022, max(0, int(math.floor(fz))))
            tx, tz = min(1, max(0, fx - c)), min(1, max(0, fz - q))
            y = float((G[q, c] * (1 - tx) + G[q, c + 1] * tx) * (1 - tz) + (G[q + 1, c] * (1 - tx) + G[q + 1, c + 1] * tx) * tz)
        r["y"], r["ground"], r["kerb"] = round(y, 3), "tile", None
        if not r.get("park") and roads is not None:
            d, i = roads.query([r["x"], r["z"]])
            if .05 < d < 6:
                v = roads.data[i] - [r["x"], r["z"]]
                r["kerb"] = [round(float(v[0] / d), 4), round(float(v[1] / d), 4)]


GRATES = {.9: ((2, .20), (6, .28)), 1.0: ((3, .30),), 1.2: ((0, .20), (4, .32)), 1.4: ((5, .36),)}   # ITEMS' tree_grate: side -> (look, radius of its opening)
GRATE_FOOT = .0112          # how far under the walk items.py sets a grate's foot (its height less 1 mm); its slab of soil is 1.5 mm thick
SINK = .12                  # at most so deep a tree goes into its bed so that its roots stay under the grate


def hashed(*k):
    """a number in [0, 1) that stays the same for the same key"""
    h = 2166136261
    for c in repr(k).encode():
        h = ((h ^ c) * 16777619) % 2 ** 32
    return h / 2 ** 32


def grate(r, w, B, s):
    """The iron grate on GROUND's well w round the street tree r (B: the bark of its look, s: its scale), or None: a square well takes the
    grate of its size (0.9, 1.0, 1.2 or 1.4 m, when the well is as large or up to 12 cm larger) whose opening leaves the trunk 3 cm, most of
    them downtown and in Chinatown, fewer elsewhere; the tree goes down into its bed (at most SINK) so that no root shows over the grate.
    -> dict(look, heading, y: the walk's height there, sink); items.py lays it."""
    import shapely
    g = shapely.Polygon(w["ring"])
    m = g.minimum_rotated_rectangle
    c = np.asarray(m.exterior.coords)[:4]
    e = np.hypot(*(np.roll(c, -1, 0) - c).T)
    if e.max() - e.min() > .08 or g.area / m.area < .97:
        return None
    side = float(e.mean())
    size = max((q for q in GRATES if q - .02 <= side <= q + .12), default=None)
    fit = sorted((o, n) for n, o in GRATES.get(size, ()) if o >= r["trunk"] + .03)
    X, Z = r["x"], r["z"]
    busy = X > 960 or (X < 990 and Z < 2150)                     # downtown and Jackson Square; Chinatown (south of Broadway)
    if not fit or hashed("grate", round(X, 1), round(Z, 1)) > (.85 if busy else .35):
        return None
    P = B * s
    rad = np.hypot(P[:, 0], P[:, 2])
    yw = float(w["y_walk"])
    for o, look in fit:                                         # the smallest opening whose roots go under it
        out = (rad > o - .005) & (rad < side * .75) & (P[:, 1] < .6)
        sink = max(0.0, r["y"] + (float(P[out, 1].max()) if out.any() else -1) - (yw - GRATE_FOOT - .002))
        if sink <= SINK:
            break
    else:
        return None
    if look == 0:                                                # the two patterns of the first 1.2 m grate: the same along a street
        look = int(hashed("look", int(X // 150), int(Z // 150)) * 2)
    u = c[1] - c[0]
    return dict(look=look, heading=round(math.atan2(-u[1], u[0]), 4), y=round(yw, 3), sink=round(sink, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", default=__import__("os").environ.get("SF_TILE"), help="i,j")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    far = a.tile == "far"
    ti, tj = (None, None) if far else map(int, a.tile.split(","))
    name = "trees@far" if far else f"trees@{ti}_{tj}"
    out = Path(a.out or WORK / "stage" / name)
    st = Stage(out)
    st.tex = WORK / "tex"
    st.bark = TT.bark_means(st.tex)
    rows = all_rows()
    plan = look_plan(rows)
    W = wells()                                           # GROUND's wells round the street trees: a trunk within 0.6 m of a well's middle stands in it
    if W:
        from scipy.spatial import cKDTree
        S = [r for r in rows if not r.get("park")]
        made = [w for w in W if w.get("tree")]            # wells GROUND made or widened for a tree, moved back from the kerb by up to 1 m:
        took = set()                                      # the tree stands in the middle, even past 0.6 m ("tree" is where it stood)
        if made and S:
            kt = cKDTree(np.array([w["tree"] for w in made], float))
            ks = cKDTree(np.array([[r["x"], r["z"]] for r in S]))
            for n, r in enumerate(S):
                d, k = kt.query([r["x"], r["z"]])
                if d < .6 and ks.query(made[k]["tree"])[1] == n:
                    r["x"], r["z"], r["well"] = round(float(made[k]["x"]), 3), round(float(made[k]["z"]), 3), made[k]
                    took.add(n)
        WP = np.array([[w["x"], w["z"]] for w in W], float)
        kd = cKDTree(WP)
        for n, r in enumerate(S):
            if n in took:
                continue
            d, i = kd.query([r["x"], r["z"]])
            if d < .6:
                r["x"], r["z"], r["well"] = round(float(WP[i][0]), 3), round(float(WP[i][1]), 3), W[i]
        print(f"wells: {len(W)}, {len(took)} trees moved into wells made for them, {sum(1 for r in S if r.get('well')) - len(took)} more in a well", flush=True)
    if far:
        R = [r for r in rows if r.get("park") and not (AREA[0] <= r["x"] < AREA[2] and AREA[1] <= r["z"] < AREA[3])]
    else:
        R = [r for r in rows if tile_of(r["x"], r["z"]) == (ti, tj)]
    if not far:
        stand(R, ti, tj)
    print(f"{name}: {len(R)} trees", dict(sorted(__import__('collections').Counter(r['species'] for r in R).items())), flush=True)
    # the looks this tile can afford: one a species to start with (nearest its middle height), then more while there is room
    looks = {}
    for (key, v, s, h, young) in plan:
        looks.setdefault("young" if young else s, []).append((key, v, s, h, young))
    need = {}
    for r in R:
        need.setdefault(r["species"], []).append(r["want"])
    tris = {}

    def cost(p):                                           # as the template's cards would have it (as_template)
        if p not in tris:
            P = grown(*p)
            lr = sum(len(d["idx"]) for m, d in P.items() if m.endswith("leaves"))
            tris[p] = sum(len(d["idx"]) for d in P.values()) + lr * (as_template(p[2]) - 1)
        return tris[p]
    chosen = {}
    for spn, w in need.items():
        L = looks[spn]
        med = np.median(w)
        chosen[spn] = [min(L, key=lambda p: abs(math.log(p[3] / med)))]
    total = sum(cost(p) for c in chosen.values() for p in c)
    while True:                                            # add the look that helps most for its triangles
        best, gain = None, 0
        for spn, w in need.items():
            for p in looks[spn]:
                if p in chosen[spn] or len(chosen[spn]) >= len(w) or total + cost(p) > TILE_TRIS:
                    continue
                now = sum(min(abs(math.log(x / q[3])) for q in chosen[spn]) for x in w)
                then = sum(min(abs(math.log(x / q[3])) for q in chosen[spn] + [p]) for x in w)
                g = (now - then + .15 * len(w) / (len(chosen[spn]) + 1)) / cost(p)   # nearer heights, and neighbours that differ
                if g > gain:
                    best, gain = (spn, p), g
        if best is None:
            break
        chosen[best[0]].append(best[1])
        total += cost(best[1])
    mesh_of, trunk, bark_of = {}, {}, {}
    info = dict(kinds={})
    for spn, L in sorted(chosen.items()):
        for p in sorted(L, key=lambda p: p[1]):
            key, v, s, h, young = p
            pieces = grown(*p)
            if not (st.tex / f"leaf_{s}_c.png").exists():
                TT.leaf_sheet(s, st.tex)
            if not (st.tex / f"{TG.SPECIES[s].bark}_h.png").exists():
                TT.bark_height(TG.SPECIES[s].bark, st.tex)
            m = st.mesh(f"{key} {v} ({s} {h:.1f} m)", pieces, TG.SPECIES[s])
            mesh_of[p] = m
            B = np.vstack([d["pos"] for mt, d in pieces.items() if mt.endswith(" bark")])
            r = np.hypot(B[:, 0], B[:, 2])[(np.abs(B[:, 1] - 1.0) < .12)]
            trunk[p] = float(np.percentile(r[r < 1.5], 90)) if (r < 1.5).sum() > 8 else .1
            bark_of[p] = B
            info["kinds"][f"{key}.{v}"] = dict(species=s, height=round(h, 2), tris=st.meshes[m]["tris"])
            print(f"  {key}.{v} {s} {h:.1f} m: {st.meshes[m]['tris']} triangles", flush=True)
    placed = []
    grates = 0
    rng = np.random.default_rng((7 + (0 if far else 1000 * ti + tj)) % 2 ** 32)        # the west tiles: the same number, kept positive
    for r in sorted(R, key=lambda r: (r["x"], r["z"])):
        L = chosen[r["species"]]
        near = {p["look"] for p in placed if p["species"] == r["species"] and math.hypot(p["x"] - r["x"], p["z"] - r["z"]) < 15}
        c = []
        for p in L:
            off = abs(math.log(r["want"] / p[3]))
            c.append((off > .223) * (off - .223) * 20 + off * 2 + (p[1] in near) * 1.0 + rng.random() * .3)
        p = L[int(np.argmin(c))]
        sc = float(np.clip(r["want"] / p[3], .8, 1.25))
        gr = None
        if r.get("_well") is not None and not r.get("park"):
            gr = grate(dict(r, trunk=trunk[p] * sc), r["_well"], bark_of[p], sc)
            if gr:
                r["y"] -= gr["sink"]
                grates += 1
        placed.append(dict(kind=r["kind"], species=r["species"], look=p[1], mesh=mesh_of[p], x=round(r["x"], 3), y=None if r["y"] is None else round(r["y"], 3),
                           z=round(r["z"], 3), heading=r["heading"], scale=round(sc, 3), park=bool(r.get("park")), **({"ground": r["ground"], "kerb": r["kerb"]} if r.get("ground") else {}),
                           trunk=round(trunk[p] * sc, 3), **({"grate": gr} if gr else {})))
    st.f.close()
    info["trees"] = len(placed)
    info["grates"] = grates
    info["unique triangles"] = int(sum(m["tris"] for m in st.meshes))
    info["drawn triangles"] = int(sum(st.meshes[p["mesh"]]["tris"] for p in placed))
    (out / "rows.json").write_text(json.dumps(placed))
    (out / "stage.json").write_text(json.dumps(dict(part=name, bin="stage.bin", meshes=st.meshes, materials=st.materials, info=info), indent=0))
    print(json.dumps({k: v for k, v in info.items() if k != "kinds"}), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
