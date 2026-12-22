"""Ground meshes per tile: public/data/ground/{id}.sfm

  python ground_mesh.py [i_j ...]

Every tile is one constrained Delaunay triangulation of the partition's edges plus interior points from a
quadtree on the surface's curvature. Edges are subdivided by a rule that depends only on the edge and the
height functions, so both sides of an edge (and both tiles at a border) get the same vertices.
Heights and normals of roads, kerbs and paving are ground_profile.py's functions, not samples of a grid.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import shapely
import triangle as trilib

import ground_decks
import ground_drops
import ground_extras
import ground_plazas
import ground_lawn
import ground_levels as gl
import ground_lots
import ground_profile as gp
import ground_sites
import ground_ways
import ground_yards
import sfm
from common import CORE, OUT, TILE, WORK, tile_id
from ground_io import put, tile_file
from ground_surface import CURB_H, shore
from heightfield import NX, NZ, X0, Z0

PROCS = int(os.environ.get("SF_PROCS", 18))
MAT = dict(road="asphalt", curbtop="curb", sidewalk="sidewalk", brick="sidewalk_brick", median="sidewalk", tactile="tactile", ramp="path",
           lot="lot", grass="grass", meadow="grass", dirt="dirt", rock="rock", ivy="path", weeds="path", mulch="path", path="path", pitch="path", parking="path", water="water")
SIGN = dict(mulch=2, ivy=3, weeds=5)                         # the shader's number for what grows there (yardSurf in groundMaterial.ts)
LOTS = ("lot", "grass", "meadow", "dirt", "rock", "ivy", "weeds", "mulch", "path", "pitch", "parking")
PAVED = ("curbtop", "sidewalk", "brick", "median", "tactile")
GROWS = ("lot", "grass", "meadow", "weeds", "ivy", "mulch")          # kinds of ground with plants on them
ROAD, PAVE, LOT = 0, 1, 2      # kinds of surface; a vertex belongs to a group 3 * level + kind, or 6 + number of a front yard's face
# largest vertical error of the mesh against the height functions, metres
TOL = dict(road=0.004, curbtop=0.005, sidewalk=0.008, brick=0.008, median=0.008, tactile=0.008, lot=0.07, grass=0.045, dirt=0.05, rock=0.07,
           path=0.03, pitch=0.03, parking=0.03, meadow=0.05, ivy=0.05, weeds=0.05, mulch=0.05, water=9.0)
MINSTEP = dict(rock=1, dirt=2, grass=2, meadow=2, ivy=2, weeds=2)
SEA = 0.0
STAIRS = 2.72, 8.72          # the opening of a subway entrance, metres
RIM = 0.4                    # ground left under a house along its outline, metres: it closes the foot of the wall
ROOM = 0.05, 6.0             # behind a shop's window front there is none at all, metres from the wall
_g = {}


def _init(far=False):
    """far: the coarse tiles, whose holes and tunnels nobody sees."""
    _g["H"] = {k: np.load(WORK / f"ground_h_{k}.npy", mmap_mode="c") for k in ("street", "road", "lot", "lower", "upper", "deck")}
    # the bay has the height 0: a quay's edge between two cells would hang down to it like a row of teeth
    to, of = np.load(WORK / "ground_shore.npy")
    for k in ("street", "road", "lot"):
        _g["H"][k].ravel()[to] = _g["H"][k].ravel()[of]
    _g["windows"] = [shapely.box(*b).buffer(4) for b, _ in gl.windows()]
    _g["bld"] = np.load(WORK / "surface_class.npy", mmap_mode="r")
    S = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    _g["sides"], _g["blocks"] = S["sides"], S["blocks"]
    _g["kerbs"] = {k: gp.Kerbs(v) for k, v in S["kerbs"].items()}
    _g["H"] |= {k: gp.two(_g["H"][k]) for k in ("street", "road")}
    _g["crown"] = np.load(WORK / "ground_crown.npy", mmap_mode="r")
    _g["ramps"] = gp.load_ramps()
    P, kind, look = pickle.load(open(WORK / "ground_trails.pkl", "rb"))
    _g["trails"] = shapely.STRtree(P), np.array(kind), np.array(look)
    _g["c0"] = np.load(WORK / "ground_class0.npy", mmap_mode="r")
    _g["fw"] = ground_decks.footprint().buffer(0.05)
    shapely.prepare(_g["fw"])
    # the ground beside a freeway is nobody's lawn: blocks that lie mostly within 20 m of one
    near = _g["fw"].buffer(20)
    shapely.prepare(near)
    a = {}
    for f in S["faces"]:
        if f[3] in ("lot", "grass", "path") and f[5] >= 0:
            q = a.setdefault(f[5], [0.0, 0.0])
            q[0] += f[2].area
            q[1] += f[2].area * shapely.contains_xy(near, f[2].centroid.x, f[2].centroid.y)
    _g["verge"] = np.array([b for b, q in a.items() if q[1] > 0.5 * q[0]], int)
    t, d = {}, {}
    for f, lv in zip(S["faces"], S["level"]):
        t.setdefault(f[:2], []).append((*f[2:], int(lv)))
    for f in S["decks"]:
        d.setdefault(f[:2], []).append((*f[2:], 0))
    W = pickle.load(open(WORK / "ground_wells.pkl", "rb"))
    _g["houses"] = pickle.load(open(WORK / "ground_houses.pkl", "rb"))
    _g["plazas"] = ground_plazas.split(t, list({g.wkb: g for a, _ in _g["houses"].values() for g in a}.values()))
    _g["slabs"], _g["asphalt"] = ground_lots.split(t)
    open_up(t, W if not far else dict(cut=[], under=W["under"]))
    _g["tiles"], _g["decks"] = t, d
    _g["green"] = greenness()
    import ground_walls
    D = pickle.load(open(WORK / "ground_drops.pkl", "rb"))
    _g["near"] = np.load(WORK / "ground_drops_near.npy", mmap_mode="r")
    _g["drops"] = ground_drops.Lines(D, np.array(_g["H"]["lot"], np.float32)) if not far else None
    rim = []
    if not far:
        lot = _g["H"]["lot"]
        rim, gaps = ground_plazas.edges(lambda p: ground_walls.bil(lot, p) + CURB_H, [f[2] for f in S["faces"] if f[3] in ("path", "sidewalk") and f[2].area > 4])
        put(WORK / "play_edges.json", json.dumps(gaps))
    _g["walls"] = ground_walls.tiles(ground_ways.clip(pickle.load(open(WORK / "ground_walls.pkl", "rb")), D["ways"])[0] + D["runs"] + rim)
    _g["gaps"] = shapely.STRtree(D["gaps"])
    _g["ways"] = np.array([w["corridor"] for w in D["ways"]], dtype=object)
    # nothing grows under the public stairs: what lies there is paving
    _g["treads"] = shapely.STRtree(ground_extras.footprints(np.load(WORK / "ground_h_final.npy", mmap_mode="r")) if not far else [])
    _g["yards"] = pickle.load(open(WORK / "ground_yards.pkl", "rb")) | dict(paved=pickle.load(open(WORK / "ground_yards_paved.pkl", "rb")))
    r = WORK / "ground_structures.pkl"
    _g["extra"] = pickle.load(open(r, "rb")) if r.exists() else {}
    _g["portals"] = shapely.union_all(W["portals"]) if W["portals"] and not far else None
    for ij, l in W["meshes"].items():
        _g["extra"][ij] = _g["extra"].get(ij, []) + l


def open_up(tiles, wells):
    """Holes where stairs go down to the trains: the sunken places (ground_wells.py) and the entrances (blender/props/kerb/subway.py) as the props'
    last run set them."""
    for hole in wells["cut"]:
        cut(tiles, hole)
    for f in (OUT / "props").glob("*.json"):
        for x, _, z, h, *_ in json.loads(f.read_text()).get("subway_entrance", []):
            i, j = map(int, f.stem.split("_"))
            c, a, b = np.array([x + i * TILE, z + j * TILE]), np.array([np.cos(h), -np.sin(h)]) * STAIRS[0] / 2, np.array([np.sin(h), np.cos(h)]) * STAIRS[1] / 2
            hole = shapely.Polygon([c - a - b, c + a - b, c + a + b, c - a + b])
            if not any(hole.intersects(u) for u in wells["under"]):
                cut(tiles, hole)


def cut(tiles, hole):
    x0, z0, x1, z1 = (int(np.floor(v / TILE)) for v in hole.bounds)
    for i in range(x0, x1 + 1):
        for j in range(z0, z1 + 1):
            tiles[i, j] = [(q, *g[1:]) for g in tiles.get((i, j), []) for q in ([g[0]] if not g[0].intersects(hole) else shapely.get_parts(g[0].difference(hole)))
                           if q.geom_type == "Polygon" and q.area > 1e-4]


def trails():
    """The paths, piece by piece as they hang together, with what each is made of from end to end (the shader's sign in uv.x): 0 concrete, also
    round a square, 1 asphalt, as in two of three parks, 5 trodden earth, where the ground is mostly steeper than any paving and the map doesn't say that it is paved;
    on hills nobody tends most trails are."""
    from heightfield import H

    S = pickle.load(open(WORK / "surfaces.pkl", "rb"))
    green, wild, by = {}, {}, {}
    for f in S["faces"]:
        if f[3] in ("grass", "meadow", "weeds") and f[5] >= 0:
            green[f[5]] = green.get(f[5], 0) + f[2].area
            wild[f[5]] = wild.get(f[5], 0) + f[2].area * (f[3] != "grass")
        elif f[3] == "path":
            by.setdefault(f[5], []).append(f[2])
    hills = {b for b, a in green.items() if a > 1500 and wild[b] > 0.5 * a}
    parks = hills | {b for b, a in green.items() if a > 1500 and (int(a) * 2654435761 >> 7) % 100 < 65}
    ways, _ = pickle.load(open(WORK / "ground_osm.pkl", "rb"))
    paved = shapely.union_all([g.buffer(2.0) for g, t in ways if t.get("highway") in ("footway", "path", "steps", "pedestrian", "cycleway")
                               and t.get("surface", "").startswith(("asphalt", "concrete", "pav", "brick", "sett"))])
    shapely.prepare(paved)
    squares = shapely.union_all([p for p, *_ in ground_plazas.load()], grid_size=0.001)
    shapely.prepare(squares)
    P, kind = [], []
    for b, l in by.items():
        for g in shapely.get_parts(shapely.union_all(l, grid_size=0.001)):
            k = 0
            if b in parks and not (squares.intersects(g) and squares.intersection(g).area > 0.15 * g.area):
                x, z = (v.ravel() for v in np.meshgrid(*(np.arange(g.bounds[a], g.bounds[a + 2] + 1.5, 1.5) for a in (0, 1))))
                q = shapely.contains_xy(g, x, z)
                k = 1
                if q.sum() > 3 and not shapely.contains_xy(paved, x[q], z[q]).mean() > 0.4:
                    x, z = x[q], z[q]
                    k = 5 if (np.hypot(H.sample(x + 1, z) - H.sample(x - 1, z), H.sample(x, z + 1) - H.sample(x, z - 1)) / 2 > (0.12 if b in hills else 0.3)).mean() > 0.5 else 1
            P.append(g)
            kind.append(k)
    # concrete lies in slabs along the walk's or the yard's own borders
    look = sorted({v for g, k in zip(P, kind) if k == 0 for v in [ground_lots.slabs(g)] if v})
    at = {v: 1000 + i for i, v in enumerate(look)}
    return P, [at.get(ground_lots.slabs(g), 0) if k == 0 else k for g, k in zip(P, kind)], look


def trail(p):
    """What the path at the points p is made of (see trails), 1000 + which slabs on concrete that has some."""
    tree, kind, _ = _g["trails"]
    return kind[tree.nearest(shapely.points(p))]


SQUARE = 10 ** 6         # far above the slabs of trails(), which count from 1000


def paving(p):
    """The same with the squares (ground_plazas.py): SQUARE + which one."""
    k = trail(p)
    a, b = _g["plazas"][0].query(shapely.points(p), predicate="intersects")
    k[a] = SQUARE + b
    return k


def numbers(k):
    """A path's two numbers for the shader."""
    two, look = np.column_stack([k, np.zeros(len(k))]), _g["plazas"][1]
    m = k >= SQUARE
    two[m] = look[k[m] - SQUARE]
    m = (k >= 1000) & (k < SQUARE)
    two[m] = np.column_stack([np.zeros(m.sum()), _g["trails"][2][k[m] - 1000]])
    return two


def under_houses():
    """Where no one sees the ground, or shops have their floors: {(i, j): (areas inside the houses, those of them that are shops)}, as the last run
    of the buildings set them (public/data/buildings, WORK/shops.json). Landmarks keep their ground, and so does what hangs over a street."""
    P, S = [], []
    gone = ground_sites.replaced()
    models = {n: ground_sites.covered({n}).buffer(0.4) for n in sorted(set(gone.values()))}
    for f in sorted((OUT / "buildings").glob("*.json")):
        if len(f.stem.split("_")) != 2:
            continue
        o = np.array([int(k) for k in f.stem.split("_")]) * TILE
        for b in json.loads(f.read_text())["buildings"]:
            if not b.get("landmark"):
                Q = [shapely.Polygon(np.reshape(p["ring"], (-1, 2)) + o, [np.reshape(h, (-1, 2)) + o for h in p.get("holes", [])])
                     for p in b["parts"] if p["y0"] <= b["base"] + 0.5]
                n = gone.get(str(b["id"]))
                if n and Q:                            # a landmark stands there: open is what its own floors and walls cover, and the ground goes on where they don't
                    left = shapely.union_all(shapely.make_valid(np.array(Q, dtype=object))).difference(models[n]).buffer(-0.5).buffer(0.9)
                    left = left.union(ground_sites.keep(n))
                    Q = [g for q in Q for g in shapely.get_parts(shapely.make_valid(q).difference(left)) if g.geom_type == "Polygon"]
                P += Q
    P += [g for n, r in ground_sites.FLOORS.items() for g in shapely.get_parts(shapely.Polygon(r).buffer(RIM, join_style="mitre").difference(ground_sites.keep(n)))]      # these have no rim of ground inside
    for rows in json.loads((WORK / "shops.json").read_text()).values():
        for _, _, x0, z0, x1, z1, *_ in rows:
            a, b = np.array([x0, z0]), np.array([x1, z1])
            d = (b - a) / max(np.hypot(*(b - a)), 0.01)
            S.append((a, b, np.array([-d[1], d[0]])))
    # a neighbour's slope that runs under the wall would come up inside a door set back in it: no ground there either. A door has a floor of its own, a garage has the ground
    lot, n = np.load(WORK / "ground_h_lot.npy", mmap_mode="r"), len(S)
    from ground_yards import bil
    for d in json.loads((WORK / "doors.json").read_text()):
        c, out, w = np.array(d[2:4]), np.array(d[4:6]), d[6] / 2
        t = np.array([-out[1], out[0]])
        if d[1] != "garage" and (bil(lot, np.array([c - out * 0.3 + t * w * k for k in (-1, 0, 1)])) + CURB_H).max() > d[7] + 0.05:
            S.append((c - t * w, c + t * w, t[[1, 0]] * [-1, 1]))
    print(len(S) - n, "doors with the ground above their sill")
    # neighbours count as one house: their walls stand on each other's ground
    U = shapely.union_all(shapely.make_valid(np.array(P, dtype=object)), grid_size=0.001)
    inner = shapely.simplify(shapely.buffer(U, -RIM, join_style="mitre", mitre_limit=2), 0.05)
    shapely.prepare(U)
    mid = np.array([(a + b) / 2 + n for a, b, n in S]).reshape(-1, 2)
    way = np.where(shapely.contains_xy(U, *mid.T), 1, -1)          # the side the house is on
    room = shapely.intersection(shapely.union_all([shapely.Polygon([a + n * w * ROOM[0], b + n * w * ROOM[0], b + n * w * ROOM[1], a + n * w * ROOM[1]])
                                                   for (a, b, n), w in zip(S, way)]), U)
    got = {}
    for k, u in enumerate((shapely.union_all([inner, room], grid_size=0.001), room)):
        for g in shapely.get_parts(u):
            if g.geom_type != "Polygon" or g.area < 1:
                continue
            g = shapely.Polygon(g.exterior, [r for r in g.interiors if shapely.Polygon(r).area > 0.5])
            x0, z0, x1, z1 = np.floor(np.array(g.bounds) / TILE).astype(int)
            for i in range(x0, x1 + 1):
                for j in range(z0, z1 + 1):
                    got.setdefault((i, j), ([], []))[k].append(g)
    return got


def treads(box, F):
    """The tile's areas under public stairs where something would grow, without slivers beside the paths that lie there already."""
    T = _g["treads"].geometries[_g["treads"].query(box, predicate="intersects")]
    if not len(T):
        return []
    G = [f[0] for f in F if f[1] in GROWS]
    out = []
    for f in (G[k] for k in np.unique(shapely.STRtree(G).query(T, predicate="intersects")[1])) if G else ():
        q = shapely.intersection(f, shapely.union_all(T))
        q = q.buffer(-0.07, join_style="mitre").buffer(0.07, join_style="mitre")
        out += [a for a in shapely.get_parts(shapely.set_precision(q, 0.001)) if a.geom_type == "Polygon" and a.area > 0.05]
    return out


def empty(i, j, F):
    """The tile's faces and retaining walls without what is inside the houses. Streets stay but for the shops, and so does what passes below."""
    walls, got, drops = _g["walls"].get((i, j)), _g["houses"].get((i, j)), [g for _, g in _g["drops"].tiles.get((i, j), [])]
    box = shapely.box(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE)
    gaps = _g["gaps"].geometries[_g["gaps"].query(box, predicate="intersects")]            # front yards that a public stair goes through
    under = treads(box, F)
    if not got and not drops and not len(gaps) and not under:
        return F, walls, None
    hole, room = (shapely.union_all(np.array(g, dtype=object)) for g in got or ([], []))
    # one arrangement with common corners for all; the faces have theirs on the millimetre grid already
    lines = [f[0].boundary for f in F] + [h.boundary.intersection(box) for h in (hole, room, *gaps, *under) if not h.is_empty] + drops
    net = shapely.get_parts(shapely.union_all(np.array(lines, dtype=object), grid_size=0.001))
    cells = shapely.get_parts(shapely.polygonize(net))
    cells = cells[shapely.area(cells) > 1e-5]
    rep = shapely.point_on_surface(cells)
    out = [shapely.contains_xy(h, *shapely.get_coordinates(rep).T) for h in (hole, room)]
    a, b = shapely.STRtree([f[0] for f in F]).query(rep, predicate="within")
    way = np.zeros(len(cells), bool)
    way[shapely.STRtree(rep).query(_g["ways"], predicate="dwithin", distance=0.06)[1]] = True             # slivers beside them as well
    at = dict(zip(a, b))
    step = {c for c in np.unique(shapely.STRtree(rep).query(under, predicate="contains")[1]).tolist() if c in at and F[at[c]][1] in GROWS} if under else ()
    F = [(cells[c], "path", *F[k][2:]) if c in step and not (way[c] and F[k][3] <= -10) else (cells[c], *(("path", -1, 0, F[k][4]) if way[c] and F[k][3] <= -10 else F[k][1:]))
         for c, k in at.items() if F[k][4] or F[k][1] == "water" or not out[F[k][1] == "road"][c]]
    if walls:
        t = walls["index"]
        s = ~shapely.contains_xy(hole, *(walls["position"][:, [0, 2]] + [i * TILE, j * TILE]).T)[t].all(1)
        u, ix = np.unique(t[s], return_inverse=True)
        walls = {**walls, "index": ix.reshape(-1, 3), **{k: walls[k][u] for k in ("position", "normal", "uv")}} if s.any() else None
    if not drops:
        return F, walls, None
    # which of the net's lines are walls inside a lot
    c, own = shapely.get_coordinates(net, return_index=True)
    s = np.nonzero(own[1:] == own[:-1])[0]
    s = s[np.isin(own[s], shapely.STRtree(net).query(np.array(drops, dtype=object), predicate="dwithin", distance=0.002)[1])]
    a, b = c[s], c[s + 1]
    tree = shapely.STRtree(drops)
    p, q = tree.query(shapely.points(a), predicate="dwithin", distance=0.0025)
    r, t = tree.query(shapely.points(b), predicate="dwithin", distance=0.0025)
    s = np.unique(np.intersect1d(p * len(drops) + q, r * len(drops) + t) // len(drops))
    return F, walls, np.round(np.column_stack([a[s], b[s]]) * 1000).astype(np.int64)


def greenness():
    """How green the picture from the air is as the shader sees it on a lot (src/world/lawn.ts), 1024 x 1024, row 0 = south; the most of 3 x 3."""
    from PIL import Image
    from scipy.ndimage import maximum_filter

    a = np.asarray(Image.open(OUT / "aerial.jpg").convert("RGB"), np.float32)[::-1]
    n = a.shape[0] // 4
    a = (a.reshape(n, 4, n, 4, 3).mean((1, 3)) / 255) ** 2.2
    return maximum_filter((2 * a[..., 1] - a[..., 0] - a[..., 2]) / np.maximum(a[..., 1], 0.02) * 2.2, 3)


def leafy(t):
    """Triangles (n, 3, 2) that may have some lawn on them by the rule of src/world/lawn.ts, whatever its noise says."""
    g = _g["green"]
    w = np.array([(a, b, 6 - a - b) for a in range(7) for b in range(7 - a)]) / 6
    p = (w @ t - [CORE[0], CORE[1]]) / [CORE[2] - CORE[0], CORE[3] - CORE[1]] * g.shape[0]
    i, k = np.clip(p.astype(int), 0, g.shape[0] - 1).transpose(2, 0, 1)
    return g[k, i].max(1) > 0.16


def height(p, lev):
    """Bilinear road level at world points (n, 2)."""
    return gp.bil(_g["H"][lev], p)


def road(p, lev, kerbs):
    d, g = kerbs.near(p, block=False)
    return gp.road(p, d, g, _g["H"][lev], None if lev == "deck" else _g["crown"])


def paved(p, lev, kerbs):
    """(height, gradient without the ramps' part, share of the ramps' gradient, ramp code) of paving."""
    o, g = kerbs.near(p, block=True)
    y, s, k, c = gp.paving(o, p, _g["ramps"] if lev != "deck" else gp.Ramps([]))
    b, q = gp.plane(p, o, g, _g["H"][lev], gp.cross(p, o, g, _g["c0"]))
    return b + y, q + g * s[:, None], k, c


def split_edges(a, b, tol, minlen, kind, levs, kerbs, maxlen=24.0):
    """Bisect edges until linear interpolation meets tol. kind: 0 measured on the height fields levs, 1 on the road, 2 on both.
    Returns the pieces in order per edge."""
    owner = np.arange(len(a))
    t = np.linspace(0, 1, 11)[1:-1]
    done = []
    par = np.column_stack([np.zeros(len(a)), np.ones(len(a))])

    def errors(a, b, f):
        ha, hb = f(a), f(b)
        e = np.zeros(len(a))
        for s in t:
            e = np.maximum(e, np.abs(f(a + (b - a) * s) - (ha + (hb - ha) * s)))
        return e

    while len(a):
        L = np.hypot(*(b - a).T)
        err = np.zeros(len(a))
        k = kind[owner]
        long = L > 2 * minlen[owner]
        m = np.nonzero((k != 1) & long)[0]
        for lev in levs:
            err[m] = np.maximum(err[m], errors(a[m], b[m], lambda p: height(p, lev)))
        m = np.nonzero((k != 0) & long)[0]
        if len(m):
            err[m] = np.maximum(err[m], errors(a[m], b[m], lambda p: road(p, levs[0], kerbs)[0]))
        sp = ((err > tol[owner]) & long) | (L > (maxlen if np.isscalar(maxlen) else maxlen[owner]))
        done.append((owner[~sp], par[~sp], a[~sp], b[~sp]))
        m = np.round((a[sp] + b[sp]) / 2, 4)
        pm = par[sp].mean(1)
        a, b = np.concatenate([a[sp], m]), np.concatenate([m, b[sp]])
        par = np.concatenate([np.column_stack([par[sp][:, 0], pm]), np.column_stack([pm, par[sp][:, 1]])])
        owner = np.concatenate([owner[sp], owner[sp]])
    own = np.concatenate([d[0] for d in done])
    pr = np.concatenate([d[1] for d in done])
    A, B = np.concatenate([d[2] for d in done]), np.concatenate([d[3] for d in done])
    o = np.lexsort((pr[:, 0], own))
    return own[o], A[o], B[o]


def interior(i, j, names, faces, lev, TOL=TOL, MINSTEP=MINSTEP, least=2):
    """Quadtree corners where the surface bends, as world points with their cell size."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    n = int(TILE)
    x0, z0 = int(i * TILE - X0), int(j * TILE - Z0)
    s = np.s_[z0:z0 + n + 1, x0:x0 + n + 1]
    h = np.array(_g["H"][lev][s], float)
    T = Affine(1, 0, i * TILE - 0.5, 0, 1, j * TILE - 0.5)
    tolv = np.array([TOL[c] for c in names])
    mins = np.array([MINSTEP.get(c, least) for c in names])
    ids = rasterize([(f, k + 1) for k, f in enumerate(faces)], (n + 1, n + 1), transform=T, dtype=np.int32)
    tol = np.concatenate([[9.0], tolv])[ids]
    mn = np.concatenate([[64], mins])[ids]
    if lev == "road":                 # beside a wall inside a lot there are two levels, each of them smooth
        open_ = np.concatenate([[False], np.isin(names, LOTS)])[ids] & (np.array(_g["near"][s]) > 0)
        h[open_] = np.array(_g["H"]["lot"][s])[open_]
        tol[open_ & (np.array(_g["near"][s]) == 2)] = 9.0
    if lev != "deck":
        tol[np.array(_g["bld"][s]) == 8] = 9.0
    pts = {}
    active = np.ones((8, 8), bool)      # cells of 32 m
    s = 32
    while s >= 1 and active.any():
        m = n // s
        c = h[::s, ::s]
        # bilinear upsample of the corners
        w = np.arange(s) / s
        rows = (c[:-1, None, :] * (1 - w)[None, :, None] + c[1:, None, :] * w[None, :, None]).reshape(n, m + 1)
        up = (rows[:, :-1, None] * (1 - w)[None, None, :] + rows[:, 1:, None] * w[None, None, :]).reshape(n, n)
        if s > 1:
            bad = (np.abs(up - h[:-1, :-1]) > tol[:-1, :-1]) & (mn[:-1, :-1] <= s // 2)
            bad = bad.reshape(m, s, m, s).any((1, 3))
        else:
            bad = np.zeros((m, m), bool)
        for k, q in zip(*np.nonzero(active & ~bad)):
            for dk in (0, 1):
                for dq in (0, 1):
                    key = ((q + dq) * s, (k + dk) * s)
                    pts[key] = min(pts.get(key, 99), s)
        active = np.repeat(np.repeat(active & bad, 2, 0), 2, 1)
        s //= 2
    keys = [(k, v) for k, v in pts.items() if 0 < k[0] < n and 0 < k[1] < n]
    if not keys:
        return np.zeros((0, 2)), np.zeros(0)
    return np.array([k for k, _ in keys], float) + [i * TILE, j * TILE], np.array([v for _, v in keys], float)


def tile(ij):
    i, j = ij
    F = _g["tiles"].get((i, j))
    if not F:
        return None
    F, walls, cuts = empty(i, j, F)
    two = any(w.intersects(shapely.box(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE)) for w in _g["windows"])
    # streets, lots behind their walls, and the lower level where there is one
    meshes, lost, extra = layer(i, j, F, ("upper", "lot", "lower") if two else ("street", "lot"), "road", cuts)
    D = _g["decks"].get((i, j))
    if D:
        more, *_ = layer(i, j, D, ("deck",), "deck")
        meshes += more
    if walls:
        meshes.append(walls)
    meshes += _g["extra"].get((i, j), [])
    path = tile_file(f"{tile_id(i, j)}.sfm")
    tmp = path.with_suffix(".tmp")
    sfm.write(tmp, meshes)
    tmp.replace(path)
    cnt = {}
    for q in meshes:
        cnt[q["name"]] = cnt.get(q["name"], 0) + len(q["index"])
    return tile_id(i, j), sum(len(q["index"]) for q in meshes), path.stat().st_size, lost, extra, cnt


def layer(i, j, F, levs, quad, cuts=None):
    """Meshes of the faces F. levs: the height fields of streets, lots (and level 1); quad: the one the interior points come from.
    cuts: walls inside the lots (ground_drops.py) as pieces of the faces' net, millimetres (n, 4): the ground has two heights along them."""
    org = np.array([i * TILE, j * TILE])
    polys, names = [f[0] for f in F], [f[1] for f in F]
    side, block, level = np.array([f[2] for f in F]), np.array([f[3] for f in F]), np.array([f[4] for f in F])
    deck = levs[0] == "deck"
    kerbs = [_g["kerbs"]["deck"]] if deck else [_g["kerbs"][0], _g["kerbs"][1]]
    knd = np.array([ROAD if c in ("road", "water") else PAVE if c in PAVED else LOT for c in names])
    # unique edges in canonical order, on the millimetre grid
    segs, own = [], []
    for k, f in enumerate(polys):
        for r in [f.exterior] + list(f.interiors):
            c = np.round(np.asarray(r.coords) * 1000).astype(np.int64)
            segs.append(np.concatenate([c[:-1], c[1:]], 1))
            own.append(np.full(len(c) - 1, k))
    segs, own = np.concatenate(segs), np.concatenate(own)
    flip = (segs[:, 0] > segs[:, 2]) | ((segs[:, 0] == segs[:, 2]) & (segs[:, 1] > segs[:, 3]))
    segs[flip] = segs[flip][:, [2, 3, 0, 1]]
    ok = (segs[:, :2] != segs[:, 2:]).any(1)
    segs, own = segs[ok], own[ok]
    if cuts is None or deck:
        cuts = np.zeros((0, 4), np.int64)
    flip = (cuts[:, 0] > cuts[:, 2]) | ((cuts[:, 0] == cuts[:, 2]) & (cuts[:, 1] > cuts[:, 3]))
    cuts[flip] = cuts[flip][:, [2, 3, 0, 1]]
    ue, inv = np.unique(np.concatenate([segs, cuts]), axis=0, return_inverse=True)
    inv, incut = inv.ravel(), np.zeros(len(ue), bool)
    incut[inv[len(segs):]] = True
    inv = inv[:len(segs)]
    yard = np.where(block <= -10, -10 - block, -1)          # these are planes and need no more points
    tol = np.full(len(ue), 9.0)
    np.minimum.at(tol, inv, np.where(yard >= 0, 9.0, [TOL[c] for c in names])[own])
    ml = np.full(len(ue), 9.0)
    np.minimum.at(ml, inv, np.array([0.6 if c == "rock" else 1.0 for c in names])[own])
    kind = np.ones(len(ue), int)
    np.minimum.at(kind, inv, np.array([c == "road" for c in names], int)[own])
    a, b = ue[:, :2] / 1000.0, ue[:, 2:] / 1000.0
    border = ((a == b) & ((a == org) | (a == org + TILE))).any(1)
    tol[border] = 0.005                       # a rule the neighbour can repeat without knowing our classes
    ml[border] = 1.0
    kind[border] = 2
    incut &= ~border
    tol[incut], ml[incut], kind[incut] = 9.0, 1.0, 0
    of, A, B = split_edges(a, b, tol, ml, kind, levs, kerbs[0], np.where(incut, 3.0, 24.0))
    key, vinv = np.unique(np.round(np.concatenate([A, B]) * 10000).astype(np.int64), axis=0, return_inverse=True)
    vinv = vinv.ravel()
    V = key / 10000.0
    E = np.column_stack([vinv[:len(A)], vinv[len(A):]])
    # interior points, not too close to an edge
    q, qs = interior(i, j, ["water" if y >= 0 else c for c, y in zip(names, yard)], polys, quad)
    if len(q):
        st = shapely.STRtree(shapely.linestrings(np.stack([V[E[:, 0]], V[E[:, 1]]], 1)))
        idx, d = st.query_nearest(shapely.points(q), return_distance=True, all_matches=False)
        dist = np.zeros(len(q))
        dist[idx[0]] = d
        q = q[dist > np.clip(0.3 * qs, 0.35, 1.6)]
    q = np.concatenate([q] + [ground_yards.knots(polys[k], _g["yards"]["faces"][yard[k]], _g["yards"]["yards"]) for k in np.nonzero(yard >= 0)[0]])
    pts = np.concatenate([V, q]) - org
    rep = shapely.get_coordinates(shapely.point_on_surface(np.array(polys, dtype=object))) - org
    reg = np.column_stack([rep, np.arange(len(polys)) + 1.0, np.zeros(len(polys))])
    t = trilib.triangulate(dict(vertices=pts, segments=E, regions=reg), "pA")
    T, W = t["triangles"].astype(np.int64), t["vertices"] + org
    fid = t["triangle_attributes"].ravel().astype(int) - 1
    extra = len(W) - len(pts)
    # a face pinched in two by the rounding to millimetres has its mark in one half only
    out = np.nonzero(fid < 0)[0]
    a, b = shapely.STRtree(polys).query(shapely.points(W[T[out]].mean(1)), predicate="within")
    fid[out[a]] = b
    lost = len(np.unique(a))
    T, fid = T[fid >= 0], fid[fid >= 0]
    cls = np.array(names, dtype=object)[fid]
    plant = np.array([ground_yards.plant(_g["yards"], y) if y >= 0 else 0 for y in yard])[fid]
    # counter-clockwise from above is Babylon's front face
    p0, p1, p2 = W[T[:, 0]], W[T[:, 1]], W[T[:, 2]]
    ar = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    T[ar < 0] = T[ar < 0][:, [0, 2, 1]]
    # every group has heights of its own; where two agree they are welded, elsewhere a wall joins them
    grp = 3 * (0 if deck else level[fid]) + knd[fid]
    # along a wall inside a lot the lot's own corners are there twice, once above and once below
    T, W, base, double = sectors(T, W, (grp == LOT) & (yard[fid] < 0), E[incut[of]])
    nw = len(W)
    yids, y = np.unique(yard[fid], return_inverse=True)
    grp = np.where(yard[fid] >= 0, 6 + y, grp)
    ng = 6 + len(yids)
    used = np.zeros((ng, nw), bool)
    for q in np.unique(grp):
        used[q, T[grp == q].ravel()] = True
    H, G, share, dip = np.zeros((ng, nw)), np.zeros((ng, nw, 2)), np.zeros(nw), np.zeros(nw, bool)
    for q in np.unique(grp):
        u = np.nonzero(used[q])[0]
        if q >= 6:
            f = _g["yards"]["faces"][yids[q - 6]]
            H[q, u], G[q, u] = ground_yards.height(f, _g["yards"]["yards"][f["yard"]], W[u])
            if _g["yards"]["yards"][f["yard"]]["bank"] and f["kind"] == "bed":
                m = u[(u >= len(V)) & (u < len(pts))]
                y, g = ground_yards.lumps(W[m])
                H[q, m] += y
                G[q, m] += g
            continue
        lv, k = q // 3, q % 3
        lev = levs[0] if lv == 0 else levs[2]
        if k == ROAD:
            H[q, u], G[q, u] = road(W[u], lev, kerbs[lv])
            s = used[q + PAVE, u] | used[q + LOT, u] | used[6:, u].any(0)
            H[q, u[s]] = height(W[u[s]], lev)
        elif k == PAVE:
            H[q, u], G[q, u], share[u], c = paved(W[u], lev, kerbs[lv])
            dip[u] |= c >= 0
        else:
            lev = levs[1] if lv == 0 and not deck else lev
            H[q, u], G[q, u] = height(W[u], lev) + CURB_H, gp.slope(_g["H"][lev], W[u])
            if q == LOT and _g["drops"] is not None and not deck:
                beside(u, W, H[q], G[q], double)
    for v, w in zip(range(len(base) - 1, -1, -1), base[::-1]):          # what else meets at a doubled corner
        if v == w:
            break
        for q in np.nonzero(used[:, w])[0]:
            if q != LOT:
                used[q, v], H[q, v], G[q, v], dip[v] = True, H[q, w], G[q, w], dip[w]
    for q in (0, 3):                          # one height for the foot of the kerb
        m = used[q + ROAD] & used[q + PAVE]
        H[q + ROAD, m] = H[q + PAVE, m]
    # the paving stays as it is, lots give way; then the lower level gives way to the street
    for hi, lo, gap in ((LOT, PAVE, 0.10), (LOT, ROAD, 0.10), (3, 0, 0.12), (4, 1, 0.12), (5, 2, 0.12), (5, 4, 0.12), (5, 3, 0.12)):
        dy = CURB_H if lo % 3 == ROAD and hi % 3 == LOT else 0.0
        if (hi, lo) == (LOT, PAVE):
            gap = np.where(dip, CURB_H + 0.08, gap)       # a square or a lawn that reaches a kerb ramp goes down with it
        m = used[hi] & used[lo] & (np.abs(H[hi] - H[lo] - dy) < gap)
        H[hi, m], G[hi, m] = H[lo, m] + dy, G[lo, m]
    # turf stands above everything else, from its rim on
    lean = lawns(W, T, cls, grp, H) if (cls == "grass").any() else np.zeros((nw, 2))
    for q in range(6, ng):                    # yards that run flush with the sidewalk
        for lo in (PAVE, *range(6, q)):
            m = used[q] & used[lo]
            if m.any():
                m &= np.abs(H[q] - H[lo]) < 0.06
                H[q, m] = H[lo, m]
    meshes = []
    looks = np.array([1] * 6 + [ground_yards.wall_look(_g["yards"], k) if k >= 0 else 1 for k in yids])
    steps(meshes, W, T, grp, cls, H, org, base, looks)
    code = np.full(len(T), -1)
    m = (grp == PAVE) & (not deck)
    if m.any():
        cen = W[T[m]].mean(1)
        code[m] = _g["ramps"].height(cen)[2]

    def normals(g):
        n = np.column_stack([-g[:, 0], np.ones(len(g)), -g[:, 1]])
        return n / np.linalg.norm(n, axis=1)[:, None]

    # how near a lawn is on the paving: 1 at its edge, 0 from SPILL on
    # a sliver left over between two outlines is no lawn: nothing drew a line for its soil on the paving, which would run across whole triangles
    turf = [p for p, c in zip(polys, names) if c == "grass" and p.area > 0.3 and 2 * p.area > 0.06 * p.length]
    turf = shapely.STRtree(turf) if turf and not deck else None

    def emit(name, s, attr=None, uv=None, mat=None):
        """Triangles s with a vertex for every combination of (plan vertex, group, ramp plane, attr)."""
        t = T[s]
        c = [t.ravel(), np.repeat(grp[s], 3), np.repeat(code[s], 3)] + ([np.repeat(attr[s], 3)] if attr is not None else [])
        k, ix = np.unique(np.column_stack(c), axis=0, return_inverse=True)
        v, gr, cd = k[:, 0], k[:, 1], k[:, 2]
        g = G[gr, v] + share[v][:, None] * _g["ramps"].grad(cd) + (lean[v] if name == "grass" else 0)
        m = dict(name=name, material=mat or MAT[name], index=ix.reshape(-1, 3), normal=normals(g),
                 position=np.column_stack([W[v, 0] - org[0], H[gr, v], W[v, 1] - org[1]]))
        if uv is not None:
            m["uv"] = uv(v, k[:, 3] if attr is not None else cd)
        if turf is not None and (name in PAVED or name in ("path", "ramp")):
            e = np.zeros(len(v))
            a, d = turf.query_nearest(shapely.points(W[v]), max_distance=ground_lawn.SPILL, return_distance=True, all_matches=False)
            e[a[0]] = 1 - d / ground_lawn.SPILL
            if (e > 0.02).any():
                m["edge"] = e
        meshes.append(m)

    verge = np.isin(block[fid], _g["verge"]) & (yard[fid] < 0)
    for c in dict.fromkeys(names):
        s = cls == c
        if not s.any() or c in PAVED:
            continue
        if c == "water":
            u, ix = np.unique(T[s], return_inverse=True)
            meshes.append(dict(name="water", material="water", index=ix.reshape(-1, 3), normal=np.tile([0.0, 1, 0], (len(u), 1)),
                               position=np.column_stack([W[u, 0] - org[0], np.full(len(u), SEA), W[u, 1] - org[1]])))
        elif c == "road":                    # 1 + metres to the kerb
            def gutter(v, lv):
                d = np.zeros(len(v))
                for q in np.unique(lv):
                    d[lv == q] = np.minimum(kerbs[q].near(W[v[lv == q]], block=False)[0], 5)
                return np.column_stack([np.zeros(len(v)), 1 + d])
            emit(c, s, grp // 3, gutter)
        elif c == "path":
            mid = W[T].mean(1)
            kind = np.zeros(len(T), int)
            kind[s] = paving(mid[s])
            kind[(kind == 0) & shapely.contains_xy(_g["fw"], *mid.T)] = 1
            emit(c, s, kind, lambda v, k: numbers(k))
        elif c in SIGN:
            emit("yard", s, np.full(len(T), SIGN[c]), lambda v, k: np.column_stack([k, np.zeros(len(v))]), "path")
        elif c == "parking":
            m = np.nonzero(s)[0]
            field, tree = np.zeros(len(T), int), _g["asphalt"]
            fields, field[m] = np.unique(tree[1][tree[0].nearest(shapely.points(W[T[m]].mean(1)))], return_inverse=True)
            emit("path", s, field, lambda v, k: np.column_stack([np.ones(len(v)), fields[k]]))
        elif c in ("lot", "grass") and (s & verge).any():
            emit("yard", s & verge, np.where(block[fid] * 7919 % 10 < 4, 3, 5), lambda v, k: np.column_stack([k, np.zeros(len(v))]), "path")
            if (s & ~verge).any():
                emit(c, s & ~verge)
        elif c == "lot":                     # front yards say what grows there; their lawns are lawns for the blades of grass as well
            # no blades (tile.worker.ts looks for the name) where the shader draws no lawn either
            bare = (plant == 0) & ~leafy(W[T])
            fields, field = [0.0], np.zeros(len(T), int)
            if len(_g["slabs"][1]):
                m = np.nonzero(s & (yard[fid] < 0))[0]
                a, b = _g["slabs"][0].query(shapely.points(W[T[m]].mean(1)), predicate="within")
                fields, ix = np.unique(np.append(_g["slabs"][1][b], 0.0), return_inverse=True)
                field[:] = ix[-1]
                field[m[a]] = ix[:-1]
            for name, q, mat in ((c, (plant == 0) & ~bare, "lot"), ("yard", bare, "lot"), (c, plant == 1, "grass"), ("yard", plant > 1, "path")):
                if (s & q).any():
                    if mat == "lot":         # its paving lies in slabs
                        emit(name, s & q, field, lambda v, k: np.column_stack([np.zeros(len(v)), fields[k]]), mat)
                    else:
                        emit(name, s & q, plant, lambda v, k: np.column_stack([k, np.zeros(len(v))]) if mat == "path" else np.zeros((len(v), 2)), mat)
        else:
            emit(c, s)

    # scored concrete and brick: one kerb frame per block side, starting anywhere in the shader's pattern (eight slabs long)
    def frame(v, sd):
        S = _g["sides"][np.maximum(sd, 0)]
        rel = W[v] - S[:, :2]
        uv = np.column_stack([(rel * S[:, 2:]).sum(1), rel[:, 1] * S[:, 2] - rel[:, 0] * S[:, 3]])
        uv[:, 0] += 8 * 0.914 * (np.maximum(sd, 0) * 37 % 101)
        uv[sd < 0] = (W[v] - org)[sd < 0]
        return uv

    for c in ("sidewalk", "brick", "median"):
        s = (cls == c) & (code < 0)
        if s.any():
            emit(c, s, side[fid], frame)

    # ramps and their plates: metres across and up the ramp, from the middle of its foot
    def ramp(v, cd):
        uv = W[v] - org
        for k in np.unique(cd[cd >= 0] // 4):
            m = (cd >= 0) & (cd // 4 == k)
            a, b = _g["ramps"].frame(k, W[v[m]])
            uv[m] = np.column_stack([a, b])
        return uv

    s = np.isin(cls, ("sidewalk", "brick", "median")) & (code >= 0)
    if s.any():
        emit("ramp", s, None, ramp)
    s = cls == "tactile"
    if s.any():
        def plate(v, cd):
            uv = ramp(v, cd)
            k = np.maximum(cd // 4, 0)
            return uv + np.column_stack([_g["ramps"].w[k] / 2, np.full(len(v), -gp.CURB_W)])
        emit("tactile", s, None, plate)
    # kerbs: metres along the ring, metres up the face and over the top
    s = cls == "curbtop"
    if s.any():
        U, bk = np.zeros((len(T), 3)), block[fid]
        for b in np.unique(bk[s]):
            m = s & (bk == b)
            u, _, L = ring_uv(b, W[T[m]].reshape(-1, 2))
            u = u.reshape(-1, 3)
            U[m] = u + np.where(((u.max(1) - u.min(1)) > L / 2)[:, None] & (u < L / 2), L, 0)
        t = T[s]
        k, ix = np.unique(np.column_stack([t.ravel(), np.repeat(grp[s], 3), np.repeat(code[s], 3), np.round(U[s].ravel() * 1000)]), axis=0, return_inverse=True)
        k = k.astype(np.int64)
        v, gr, cd = k[:, 0], k[:, 1], k[:, 2]
        g = G[gr, v] + share[v][:, None] * _g["ramps"].grad(cd)
        o = np.zeros(len(v))
        for lv in np.unique(gr // 3):
            m = gr // 3 == lv
            o[m] = kerbs[lv].near(W[v[m]], block=True)[0]
        meshes.append(dict(name="curb", material="curb", index=ix.reshape(-1, 3), normal=normals(g), uv=np.column_stack([k[:, 3] / 1000, gp.kerb(o)[2]]),
                           position=np.column_stack([W[v, 0] - org[0], H[gr, v], W[v, 1] - org[1]])))
    return meshes, lost, extra


def sectors(T, W, lot, E):
    """The mesh with a vertex of its own for every side of the walls E (pairs of vertices) that the lots' triangles have around it.
    -> T, W, the vertex each one was, and for the vertices on walls [(vertex, a direction into its side, walls' other ends that bound the side)]"""
    nw = len(W)
    base = np.arange(nw)
    if not len(E):
        return T, W, base, []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    wall = np.unique(np.concatenate([E[:, 0] * nw + E[:, 1], E[:, 1] * nw + E[:, 0]]))
    t = np.nonzero(lot)[0]
    c = np.concatenate([t * 3, t * 3 + 1, t * 3 + 2])                       # corners: 3 * triangle + place; the edge from there to the next
    f = T.ravel()
    nxt = (c // 3) * 3 + (c % 3 + 1) % 3
    code, rev = f[c] * nw + f[nxt], f[nxt] * nw + f[c]
    o = np.argsort(code)
    k = np.clip(np.searchsorted(code[o], rev), 0, len(o) - 1)
    hit = code[o][k] == rev
    # a wall counts only with lots on both sides
    ok = hit & ~np.isin(code, wall)
    c0, c1 = c[ok], c[o][k][ok]                                              # c0: v -> u here, c1: u -> v there
    n0, n1 = (c0 // 3) * 3 + (c0 % 3 + 1) % 3, (c1 // 3) * 3 + (c1 % 3 + 1) % 3
    a, b = np.concatenate([c0, n0]), np.concatenate([n1, c1])
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(3 * len(T), 3 * len(T))), directed=False)
    on = np.isin(f[c], np.unique(E))
    c = c[on]
    key, ix = np.unique(np.column_stack([f[c], lab[c]]), axis=0, return_inverse=True)
    ix = ix.ravel()
    first = np.r_[True, key[1:, 0] != key[:-1, 0]]
    new = key[:, 0].copy()
    new[~first] = nw + np.arange((~first).sum())
    many = np.bincount(key[:, 0], minlength=nw)[key[:, 0]] > 1
    # a direction into each side: the mean over its triangles, by their angle at the corner
    p, q, r = W[f[c]], W[f[(c // 3) * 3 + (c % 3 + 1) % 3]], W[f[(c // 3) * 3 + (c % 3 + 2) % 3]]
    u, v = q - p, r - p
    u, v = u / np.maximum(np.hypot(*u.T), 1e-9)[:, None], v / np.maximum(np.hypot(*v.T), 1e-9)[:, None]
    ang = np.arccos(np.clip((u * v).sum(1), -1, 1))
    d = np.zeros((len(key), 2))
    np.add.at(d, ix, (u + v) / np.maximum(np.hypot(*(u + v).T), 1e-9)[:, None] * ang[:, None])
    # and the walls along its two borders
    rim = [[] for _ in key]
    for m, far in ((np.isin(f[c] * nw + f[(c // 3) * 3 + (c % 3 + 1) % 3], wall), 1), (np.isin(f[c] * nw + f[(c // 3) * 3 + (c % 3 + 2) % 3], wall), 2)):
        for e in np.nonzero(m)[0]:
            rim[ix[e]].append(int(f[(c[e] // 3) * 3 + (c[e] % 3 + far) % 3]))
    T = T.copy()
    T.ravel()[c] = new[ix]
    base = np.concatenate([base, key[~first, 0]])
    return T, np.concatenate([W, W[key[~first, 0]]]), base, [(int(new[k]), d[k], rim[k], bool(many[k])) for k in range(len(key))]


def beside(u, W, H, G, double):
    """Heights of the lots' vertices u near walls: as they are seen from there, and on a wall by its side."""
    L = _g["drops"]
    n = np.rint(W[u] - [X0, Z0]).astype(int)
    u = u[_g["near"][np.clip(n[:, 1], 0, NZ - 1), np.clip(n[:, 0], 0, NX - 1)] == 2]
    if not len(u):
        return
    at, two = {int(v): k for k, v in enumerate(u)}, [q for q in double if q[3]]
    p = W[u].copy()
    for v, d, _, _ in two:
        if v in at:
            p[at[v]] += d / max(np.hypot(*d), 1e-9) * 0.05
    r = L.ground(p)
    ok = np.isfinite(r[:, 0])
    H[u[ok]], G[u[ok]] = r[ok, 0] + CURB_H, r[ok, 1:]
    # the walls' own levels, which their tops go by
    if not two:
        return
    box = W[u].min(0) - 1, W[u].max(0) + 1
    k = [q for q, w in enumerate(L.W) if (np.minimum(w["a"], w["b"]) < box[1]).all() and (np.maximum(w["a"], w["b"]) > box[0]).all()]
    tree = shapely.STRtree([shapely.LineString([L.W[q]["a"], L.W[q]["b"]]) for q in k])
    for v, d, rim, _ in two:
        got = []
        rim = list(dict.fromkeys(rim))
        # where three walls miss each other by a hand's breadth the stub between them is none of the side's walls
        rim = [o for o in rim if np.hypot(*(W[o] - W[v])) > 0.2] or rim
        for o in rim:
            mid = (W[v] + W[o]) / 2
            for q in tree.query(shapely.Point(mid), predicate="dwithin", distance=0.004):
                w = L.W[k[q]]
                e = mid - W[v]
                side = 1 if w["n"] @ d > 0 else -1
                # an end says more than a place along the way, where another wall comes in
                end = min(np.hypot(*(W[v] - w["a"])), np.hypot(*(W[v] - w["b"]))) < 0.01
                if abs(e @ w["n"]) < 0.01:
                    got.append((end, side, L.beside(k[q], W[v][None], side)[0]))
        if got:
            got = [g for g in got if g[0]] or got
            # never above the top of a wall it lies behind, nor below the foot of one it lies before
            hi, lo = [y for _, s, y in got if s > 0], [y for _, s, y in got if s < 0]
            H[v] = min(hi + ([max(lo)] if lo else [])) + CURB_H


def lawns(W, T, cls, grp, H):
    """Lift the turf in H. Returns the slope of its lip at the outline (n, 2)."""
    nw = len(W)
    t = T[cls == "grass"]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    rest = T[cls != "grass"]
    r = np.concatenate([rest[:, [1, 0]], rest[:, [2, 1]], rest[:, [0, 2]]])
    e = e[np.isin(e[:, 0] * nw + e[:, 1], r[:, 0] * nw + r[:, 1])]            # turf on its left, something else on its right
    d = W[e[:, 1]] - W[e[:, 0]]
    n = np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    lean = np.zeros((nw, 2))
    for k in (0, 1):
        np.add.at(lean, e[:, k], n)
    lean /= np.maximum(np.hypot(*lean.T), 1e-9)[:, None]
    on = np.zeros(nw, bool)
    on[e.ravel()] = True
    u = np.unique(t)
    u = u[~on[u]]
    for q in np.unique(grp[cls == "grass"]):
        H[q, u] += ground_lawn.lift(W[u])
    return -0.7 * lean


def steps(meshes, W, T, grp, cls, H, org, base=None, looks=None):
    """Vertical faces where two groups meet at different heights, and down into the water. base: which vertices are one and the same in the plan;
    looks: what each group's faces are made of (ground_walls.mesh), plain concrete without."""
    nw = len(W)
    base = np.arange(nw) if base is None else base
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    tid = np.tile(np.arange(len(T)), 3)
    f = base[e]
    code, rev = f[:, 0] * nw + f[:, 1], f[:, 1] * nw + f[:, 0]
    o = np.argsort(code)
    k = np.clip(np.searchsorted(code[o], rev), 0, len(o) - 1)
    hit = code[o][k] == rev
    t0, t1 = tid, np.where(hit, tid[o][k], 0)
    there = e[o[k]][:, ::-1]                     # the same edge as the neighbour has it
    wet = cls == "water"

    def quads(name, mat, a, b, la, lb, ta, tb, look=1):
        # a -> b has the upper ground on its left, the face looks to the right
        d = W[b] - W[a]
        ln = np.maximum(np.hypot(*d.T), 1e-6)
        nn = np.column_stack([d[:, 1] / ln, np.zeros(len(a)), -d[:, 0] / ln])
        P, Q, z0, u = W[a] - org, W[b] - org, np.zeros(len(a)), along(a, b, d / ln[:, None], ln, W)
        pos = np.stack([np.column_stack(c) for c in ((P[:, 0], la, P[:, 1]), (Q[:, 0], lb, Q[:, 1]), (Q[:, 0], tb, Q[:, 1]), (P[:, 0], ta, P[:, 1]))], 1)
        # as on ground_walls.py's walls
        h = lambda y: np.minimum(y, 7.4) + 16 * look
        uv = np.stack([np.column_stack(c) for c in ((u, h(z0)), (u + ln, h(z0)), (u + ln, h(tb - lb)), (u, h(ta - la)))], 1)
        ix = (np.arange(len(a))[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
        meshes.append(dict(name=name, material=mat, position=pos.reshape(-1, 3), normal=np.repeat(nn, 4, 0), uv=uv.reshape(-1, 2), index=ix))

    s = hit & ~wet[t0] & wet[t1]
    if s.any():
        a, b, g = e[s, 0], e[s, 1], grp[t0[s]]
        sea = np.full(s.sum(), -3.0)
        quads("seawall", "structure", a, b, sea, sea, H[g, a], H[g, b])
    s = hit & ~wet[t0] & ~wet[t1] & (grp[t0] != grp[t1])
    a, b, g, h = f[s, 0], f[s, 1], grp[t0[s]], grp[t1[s]]
    ya, yb, za, zb = H[g, e[s, 0]], H[g, e[s, 1]], H[h, there[s, 0]], H[h, there[s, 1]]
    m = (np.maximum(ya - za, yb - zb) > np.where((g >= 6) | (h >= 6), 0.003, 0.02)) & ((ya - za + yb - zb > 0) | (g >= 6) | (h >= 6))
    if _g["portals"] is not None:                 # ground_wells.py builds the walls over tunnels
        m &= (shapely.distance(shapely.points(W[a]), _g["portals"]) > 0.05) | (shapely.distance(shapely.points(W[b]), _g["portals"]) > 0.05)
    if m.any():
        a, b, za, zb = a[m], b[m], za[m], zb[m]
        ya, yb = np.maximum(ya[m], za), np.maximum(yb[m], zb)
        g, h, look = g[m], h[m], np.ones(m.sum(), int)
        if looks is not None:                     # the higher side's owner built it, or else the lower one's
            look = np.where(g >= 6, looks[g], looks[h])
        low = (h < 6) & (h % 3 == ROAD) & (np.maximum(ya - za, yb - zb) < 0.25)          # a lot right at the street
        for q, name, mat in ((low, "kerb", "curb"), (~low, "retaining", "structure")):
            if q.any():
                quads(name, mat, a[q], b[q], za[q], zb[q], ya[q], yb[q], look[q])


def along(a, b, d, ln, W):
    """Metres along upright faces that go on from one edge (a -> b) to the next: many are only a hand long, and each would start the picture anew."""
    first = {}
    for k, v in enumerate(a.tolist()):
        first.setdefault(v, []).append(k)
    nxt, led = np.full(len(a), -1), np.zeros(len(a), bool)
    for k, v in enumerate(b.tolist()):
        q = [j for j in first.get(v, ()) if not led[j] and j != k and d[j] @ d[k] > 0.94]
        if q:
            j = max(q, key=lambda j: d[j] @ d[k])
            nxt[k], led[j] = j, True
    u, done = np.zeros(len(a)), np.zeros(len(a), bool)
    for k in np.concatenate([np.nonzero(~led)[0], np.arange(len(a))]).tolist():
        at = float(np.abs(W[a[k]] @ [0.37, 0.71]) % 24.0)
        while k >= 0 and not done[k]:
            u[k], done[k] = at, True
            at += ln[k]
            k = nxt[k]
    return u


_rings = {}


def ring_uv(b, p):
    """Arc length along block b's nearest ring and distance from it."""
    if b not in _rings:
        g = _g["blocks"][b]
        _rings[b] = [shapely.LineString(r.coords) for r in [g.exterior] + list(g.interiors)]
        for r in _rings[b]:
            shapely.prepare(r)
    rs, pt = _rings[b], shapely.points(p)
    if len(rs) == 1:
        return shapely.line_locate_point(rs[0], pt), shapely.distance(rs[0], pt), rs[0].length
    D = np.stack([shapely.distance(r, pt) for r in rs])
    u = np.stack([shapely.line_locate_point(r, pt) for r in rs])[D.argmin(0), np.arange(len(p))]
    return u, D.min(0), max(r.length for r in rs)


def main(only=None):
    from common import tiles

    jobs = [t for t in tiles() if not only or tile_id(*t) in only]
    tile_file("").mkdir(parents=True, exist_ok=True)
    put(WORK / "ground_houses.pkl", under_houses())
    put(WORK / "ground_trails.pkl", trails())
    put(WORK / "ground_lots.pkl", ground_lots.plan())
    put(WORK / "ground_lot_banks.pkl", ground_lots.banks())
    put(WORK / "ground_shore.npy", shore())
    put(WORK / "ground_yards_paved.pkl", ground_yards.paved())
    with Pool(min(PROCS, len(jobs)), _init) as pool:
        res = [r for r in pool.imap_unordered(tile, jobs, chunksize=2) if r]
    n = np.array([r[1] for r in res])
    print(f"{len(res)} tiles, {n.sum() / 1e6:.2f} M triangles, per tile median {np.median(n):.0f}, p90 {np.percentile(n, 90):.0f}, max {n.max()}"
          f" ({res[int(n.argmax())][0]}); {sum(r[2] for r in res) / 1e6:.0f} MB; pinched off {sum(r[3] for r in res)}, added vertices {sum(r[4] for r in res)}")
    tot = {}
    for r in res:
        for k, v in r[5].items():
            tot[k] = tot.get(k, 0) + v
    print(dict(sorted(tot.items(), key=lambda t: -t[1])))


if __name__ == "__main__":
    main(set(sys.argv[1:]))
