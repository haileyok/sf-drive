"""Planar partition of the core into surface classes, noded so that neighbours share every vertex.

  python ground_classes.py   # WORK/surfaces.pkl, WORK/road_polygons.pkl, public/data/surface.png

WORK/surfaces.pkl: dict
  faces   list of (tile_i, tile_j, polygon in world x/z, class name, side index or -1, block index or -1)
  level   per face: 1 where it is the lower of two streets (ground_levels.py), else 0
  decks   faces of the bridges above those, same tuples
  sides   list of (ox, oz, dx, dz): kerb frame, d along the kerb, block on the left of d
  rings   list of kerb rings (LinearRing, block on the left), index = block index
Class names: road, curbtop, sidewalk, brick, median, lot, grass, dirt, rock, path, pitch, water.
"""
from __future__ import annotations

import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import LineString, Polygon, box

import ground_levels as gl
from common import CORE, I0, I1, J0, J1, OUT, TILE, WORK
from ground_curbs import buildings, centerlines, clean, parcels, parts
from ground_io import put
from ground_osm import load as load_osm

PROCS = int(os.environ.get("SF_PROCS", 18))
CURB_W = 0.15
G = 0.01                       # snapping grid of the partition
CLASS_ID = dict(lot=0, road=1, sidewalk=2, brick=2, curbtop=2, median=3, grass=4, dirt=5, rock=5, water=6, path=7, pitch=7,
                building=8)
PRIO = ["rock", "dirt", "pitch", "path", "grass"]   # overlays inside blocks, first wins
_g = {}


# ---- kerb frames ---------------------------------------------------------------------------------------------------

def ring_sides(ring: np.ndarray):
    """Split a closed ring (counter-clockwise, no repeated end) into straight sides.

    Returns [(first point, direction, start s, end s)], cut points on the ring and inward directions there."""
    s = shapely.LinearRing(ring).simplify(0.25)
    p = np.asarray(s.coords)[:-1]
    d = np.roll(p, -1, 0) - p
    ln = np.hypot(*d.T)
    ang = np.arctan2(d[:, 1], d[:, 0])
    cum = np.concatenate([[0], np.cumsum(ln)])
    n = len(p)
    long_ = [i for i in range(n) if ln[i] >= 6.0]
    if not long_:
        i = int(np.argmax(ln))
        return [(p[i], d[i] / ln[i])], []
    # merge neighbours that point the same way
    groups = [[long_[0]]]
    for i in long_[1:]:
        g = groups[-1]
        a = _wrap(ang[i] - _mean_ang(ang, ln, g))
        gap = cum[i] - cum[g[-1] + 1]
        if abs(a) < 0.10 and gap < 12:
            g.append(i)
        else:
            groups.append([i])
    if len(groups) > 1 and abs(_wrap(_mean_ang(ang, ln, groups[0]) - _mean_ang(ang, ln, groups[-1]))) < 0.10 \
            and (cum[-1] - cum[groups[-1][-1] + 1] + cum[groups[0][0]]) < 12:
        groups[0] = groups.pop() + groups[0]
    sides, cuts = [], []
    total = cum[-1]
    lr = shapely.LineString(np.vstack([p, p[:1]]))
    for k, g in enumerate(groups):
        a = _mean_ang(ang, ln, g)
        dr = np.array([np.cos(a), np.sin(a)])
        sides.append((p[g[0]], dr))
        if len(groups) == 1:
            continue
        h = groups[(k + 1) % len(groups)]
        b = _mean_ang(ang, ln, h)
        e, st = cum[g[-1] + 1], cum[h[0]]
        if st < e - 1e-6:
            st += total
        q = lr.interpolate(((e + st) / 2) % total)
        mid = _wrap(b - a) / 2 + a + np.pi / 2
        cuts.append((np.array([q.x, q.y]), np.array([np.cos(mid), np.sin(mid)])))
    return sides, cuts


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _mean_ang(ang, ln, idx):
    return float(np.arctan2((np.sin(ang[idx]) * ln[idx]).sum(), (np.cos(ang[idx]) * ln[idx]).sum()))


# ---- overlays from OSM ---------------------------------------------------------------------------------------------

def overlays():
    ways, areas = load_osm()
    bl = [g for g, _ in buildings()]
    bst = shapely.STRtree(bl)
    out = {k: [] for k in PRIO}

    def on_roof(g):
        hit = bst.query(g, predicate="intersects")
        return len(hit) > 0 and sum(bl[i].intersection(g).area for i in hit) > 0.5 * g.area

    for g, t in areas:
        if t.get("layer", "0") not in ("0", "-1") or t.get("level", "0") not in ("0",) or t.get("indoor", "no") != "no":
            continue
        le, lu, na, su, hw = (t.get(k) for k in ("leisure", "landuse", "natural", "surface", "highway"))
        c = None
        if le == "pitch":
            c = "grass" if su in ("grass", "artificial_turf") or (su is None and t.get("sport", "") in ("soccer", "baseball", "softball", "american_football", "rugby")) else "pitch"
        elif le in ("park", "garden", "dog_park", "common", "bowling_alley") or lu in ("grass", "flowerbed", "recreation_ground", "forest", "allotments", "garden") \
                or na in ("wood", "scrub", "shrubbery", "grassland", "grass"):
            c = "grass" if su not in ("concrete", "asphalt", "paved", "paving_stones", "brick", "bricks") else "path"
        elif na in ("sand", "beach") or lu in ("brownfield",):
            c = "dirt"
        elif na == "bare_rock":
            c = "rock"
        elif le in ("playground", "fitness_station", "track", "bleachers") or t.get("place") == "square":
            c = "path"
        elif hw in ("pedestrian", "footway") and t.get("footway") != "sidewalk":
            c = "path"
        if c and g.area > 6 and not on_roof(g):
            out[c].append((g, t))
    # paths: only where there is green around them, and plazas' own areas come from the polygons above
    green = shapely.unary_union([g for g, _ in out["grass"]]).buffer(1.0)
    shapely.prepare(green)
    for g, t in ways:
        hw = t.get("highway")
        if hw not in ("footway", "path", "steps", "pedestrian", "cycleway", "service") or t.get("footway") in ("sidewalk", "crossing", "traffic_island") \
                or t.get("bridge", "no") != "no" or t.get("tunnel", "no") != "no" or t.get("indoor") or t.get("layer", "0") != "0":
            continue
        if not green.intersects(g):
            continue
        try:
            w = float(str(t.get("width", "")).split()[0])
        except (ValueError, IndexError):
            w = {"service": 3.6, "pedestrian": 4.0, "cycleway": 2.6, "steps": 2.0, "path": 1.4}.get(hw, 2.2)
        c = "dirt" if t.get("surface") in ("dirt", "ground", "unpaved", "compacted", "gravel", "fine_gravel", "earth") or hw == "path" and not t.get("surface") else "path"
        out[c].append((g.simplify(0.15).buffer(min(w, 6) / 2, quad_segs=2, cap_style="flat").intersection(green), t))
    return out


def rock_polys():
    """Bare, steep ground on Corona Heights, from slope, tree height and colour."""
    import rasterio.features
    from rasterio.transform import Affine
    from scipy.ndimage import binary_closing, binary_opening, gaussian_filter

    from heightfield import X0, Z0

    x0, z0, x1, z1 = -2230, -1700, -1800, -1280
    sl = np.s_[int(z0 - Z0):int(z1 - Z0), int(x0 - X0):int(x1 - X0)]
    h = np.load(WORK / "ground_h.npy", mmap_mode="r")[sl].astype(float)
    gz, gx = np.gradient(gaussian_filter(h, 1.0))
    slope = np.hypot(gx, gz)
    m = slope > 0.62
    if (WORK / "dsm.npy").exists():
        dsm = np.load(WORK / "dsm.npy", mmap_mode="r")
        if dsm.shape == (np.load(WORK / "ground_h.npy", mmap_mode="r").shape):
            m &= ~(gaussian_filter(np.nan_to_num(dsm[sl].astype(float) - h), 1.0) > 2.5)
    m = binary_closing(binary_opening(m, np.ones((2, 2))), np.ones((4, 4)))
    ps = [shapely.geometry.shape(s) for s, v in rasterio.features.shapes(
        m.astype(np.uint8), mask=m, transform=Affine(1, 0, x0 - 0.5, 0, 1, z0 - 0.5)) if v]
    ps = [p.buffer(1.2).buffer(-1.2).simplify(0.7) for p in ps if p.area > 25]
    return [Polygon(q.exterior, [r for r in q.interiors if Polygon(r).area > 15]) for p in ps for q in parts(p)]


# ---- one block -----------------------------------------------------------------------------------------------------

def both(a, b):
    """Intersection; on a millimetre grid where GEOS gives up on nearly coincident edges."""
    try:
        return a.intersection(b)
    except shapely.errors.GEOSException:
        return shapely.intersection(shapely.make_valid(a), shapely.make_valid(b), grid_size=0.001)


def _block(k):
    """Split block k. Returns [(polygon, class, side)], sides (local list)."""
    B, kind, kerb = _g["blocks"][k]
    out, sides = [], []
    inner = B.buffer(-CURB_W, join_style="mitre", mitre_limit=2)
    # a kerb only where the block meets a road; elsewhere (water) the surface runs to the edge
    if kerb is not None:
        top = B.difference(inner)
        if not kerb.covers(B.boundary):
            top = top.intersection(kerb.buffer(CURB_W * 1.5, cap_style="flat"))
            inner = B.difference(top)
        out += [(p, "curbtop", -1) for p in parts(top)]
    else:
        inner = B
    for r in [B.exterior] + list(B.interiors):
        rr = np.asarray(shapely.LinearRing(r.coords).coords)[:-1]
        if not shapely.LinearRing(rr).is_ccw:
            rr = rr[::-1]
        if r is not B.exterior:
            rr = rr[::-1]                        # the block stays on the left
        if len(rr) >= 3:
            s, c = ring_sides(rr)
            sides.append((s, c))
    rest = inner
    if kind == "island":
        g = _g["green"](B)
        out += [(p, "grass" if g else "median", -2) for p in parts(rest)]
    else:
        for c in PRIO:
            st, geo = _g["ov"][c]
            hit = [geo[i] for i in st.query(rest, predicate="intersects")]
            if not hit:
                continue
            u = shapely.unary_union(hit)
            if c in ("grass",):
                # the strip in front of a park is still a sidewalk where the curb is the park's edge
                u = u.difference(B.exterior.buffer(_g["park_walk"], quad_segs=2))
            got = clean(rest.intersection(u), 0.1).intersection(rest)
            out += [(p, c, -1) for p in parts(got) if p.area > 0.5]
            rest = rest.difference(shapely.unary_union([p for p in parts(got) if p.area > 0.5]))
        st, geo = _g["par"]
        hit = [geo[i] for i in st.query(rest, predicate="intersects")]
        lots = both(clean(both(rest, shapely.unary_union(hit)), 0.25), rest) if hit else None
        if lots is not None:
            lp = [Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area > 12]).intersection(rest) for p in parts(lots) if p.area > 6]
            lots = shapely.unary_union(lp) if lp else None
        if lots is not None and not lots.is_empty:
            out += [(p, "lot", -1) for p in parts(lots)]
            rest = rest.difference(lots)
        # what is left between kerb and parcels: sidewalk, cut at the block's corners
        cuts = []
        for s, cs in sides:
            for q, n in cs:
                cuts.append(LineString([q - n * 0.5, q + n * 9.0]))
        for p in parts(rest):
            near = [c for c in cuts if c.intersects(p)]
            ps = [p]
            if near:
                ps = parts(shapely.polygonize(parts(shapely.unary_union([p.boundary] + near), "LineString")))
                ps = [q for q in ps if p.contains(q.representative_point())]
            brick = _g["brick"]
            for q in ps:
                a = q.intersection(brick) if q.intersects(brick) else None
                if a is not None and a.area > 0.3 * q.area:
                    out.append((q, "brick", -2))
                else:
                    out.append((q, "sidewalk", -2))
    # nearest side for the pieces that need a frame
    flat = [(o, d) for s, _ in sides for o, d in s]
    ends = [LineString([o, o + d * 400]) for o, d in flat]
    res = []
    for p, c, sd in out:
        if sd == -2 and flat:
            q = p.representative_point()
            r = shapely.shortest_line(q, B.boundary)
            v = np.array(r.coords[1])
            dist = []
            for i, (o, d) in enumerate(flat):
                n = np.array([-d[1], d[0]])
                w = v - o
                dist.append(abs(w @ n) + 0.02 * max(0, -(w @ d)) + 3 * (1 - 1) + (0 if ((np.array([q.x, q.y]) - o) @ n) > 0 else 5))
            sd = int(np.argmin(dist))
        elif sd == -2:
            sd = -1
        res.append((shapely.to_wkb(p), c, sd))
    return k, res, [(float(o[0]), float(o[1]), float(d[0]), float(d[1])) for o, d in flat]


# ---- everything ----------------------------------------------------------------------------------------------------

def green_test():
    a = np.load(WORK / "aerial_core.npy", mmap_mode="r")
    s = (CORE[2] - CORE[0]) / a.shape[0]

    def f(p):
        if p.area < 12 or 2 * p.area / p.length < 0.9:
            return False
        q = p.buffer(-0.5)
        if q.is_empty:
            return False
        x0, z0, x1, z1 = q.bounds
        xs, zs = np.meshgrid(np.arange(x0, x1, 0.6), np.arange(z0, z1, 0.6))
        m = shapely.contains_xy(q, xs.ravel(), zs.ravel())
        x, z = xs.ravel()[m], zs.ravel()[m]
        i, k = ((x - CORE[0]) / s).astype(int), ((z - CORE[1]) / s).astype(int)
        ok = (i >= 0) & (k >= 0) & (i < a.shape[1]) & (k < a.shape[0])
        if ok.sum() < 8:
            return False
        c = a[k[ok], i[ok]].astype(float)
        return float(((2 * c[:, 1] - c[:, 0] - c[:, 2]) > 8).mean()) > 0.45
    return f


def build():
    D = pickle.load(open(WORK / "ground_faces.pkl", "rb"))
    faces, lab = D["faces"], D["label"]
    core = box(*CORE)
    dom = box(*(np.array(CORE) + [-20, -20, 20, 20]))
    sel = {k: [f for f, l in zip(faces, lab) if l == k] for k in set(lab)}
    # blocks that touch become one, so that no kerb runs between them; slivers join them
    solid = shapely.unary_union(sel.get("block", []) + sel.get("sliver", []))
    solid = clean(solid, 0.1)
    islands = parts(clean(shapely.unary_union(sel.get("island", [])).difference(solid), 0.08))
    water = shapely.unary_union(sel.get("water", []))
    # where one street runs above another, the kerb map shows the upper one: say what is below
    under_path = []
    for n, lst in gl.UNDER.items():
        done = shapely.Polygon()
        for kind, g in lst:
            g = (gl.zone_poly(n) if g is None else gl.deck_poly(n) if g == "deck" else g).intersection(gl.zone_poly(n)).difference(done)
            done = done.union(g)
            medians = [p for p in islands if p.intersection(g).area > 0.9 * p.area] if kind == "road" else []
            solid = solid.union(g) if kind in ("sidewalk", "path") else solid.difference(g)
            islands = [q for p in islands if not any(p is m for m in medians) for q in parts(p.difference(g))] + medians
            water = water.union(g) if kind == "water" else water.difference(g)
            if kind == "path":
                under_path.append(g)
    road = dom.difference(shapely.unary_union([solid, water] + islands))
    road_b = road.buffer(0.02)
    blocks = []
    for kind, ps in (("block", parts(solid)), ("island", islands)):
        for p in ps:
            if p.area < 0.3 or not p.intersects(dom):
                continue
            p = shapely.set_precision(p, G)
            for q in parts(p):
                q = Polygon(q.exterior, [r for r in q.interiors if Polygon(r).area > 1.0])
                blocks.append((q, kind))
    wb = water.buffer(0.05)
    shapely.prepare(wb)
    bl = []
    bst = shapely.STRtree([q for q, _ in blocks])
    for n, (q, kind) in enumerate(blocks):
        kerb = q.boundary
        if wb.intersects(q):
            kerb = kerb.difference(wb.buffer(0.3))
        # nor is there one where an island leans on a block
        beside = [blocks[i][0] for i in bst.query(q, predicate="dwithin", distance=0.03) if i != n]
        if beside:
            kerb = kerb.difference(shapely.unary_union(beside).buffer(0.05))
        bl.append((q, kind, None if kerb.is_empty else kerb))
    _g["blocks"] = bl
    ov = overlays()
    ov["rock"] += [(p, {}) for p in rock_polys()]
    ov["path"] += [(p, {}) for p in under_path]
    _g["ov"] = {}
    for c in PRIO:
        geo = [q for g, _ in ov[c] for q in parts(g.simplify(0.12))]
        _g["ov"][c] = (shapely.STRtree(geo), geo)
        print(f"overlay {c}: {len(geo)}")
    par = parts(shapely.unary_union([g for g, _ in parcels()]).buffer(0.4, join_style="mitre").buffer(-0.4, join_style="mitre").simplify(0.15))
    _g["par"] = (shapely.STRtree(par), par)
    _g["park_walk"] = 2.4
    _g["green"] = green_test()
    mk = shapely.unary_union([g for g, t in centerlines() if (t["streetname"] or "").strip() == "MARKET ST"])
    # red brick: Steuart Street to Octavia Boulevard
    _g["brick"] = mk.intersection(box(-560, -760, 2400, 2400)).buffer(18.9).union(Polygon([(640, 640), (640, 702), (742, 716), (742, 660)]))
    t = []
    with Pool(PROCS) as pool:
        res = pool.map(_block, range(len(bl)), chunksize=8)
    sides, items = [], []
    for k, ps, sd in sorted(res, key=lambda r: r[0]):
        off = len(sides)
        sides += sd
        items += [(shapely.from_wkb(w), c, s + off if s >= 0 else -1, k) for w, c, s in ps]
    print(f"{len(bl)} blocks, {len(items)} pieces, {len(sides)} kerb sides")
    # one arrangement for all, with the tile grid in it
    grid = [LineString([(i * TILE, CORE[1] - 20), (i * TILE, CORE[3] + 20)]) for i in range(I0, I1 + 1)] + \
           [LineString([(CORE[0] - 20, j * TILE), (CORE[2] + 20, j * TILE)]) for j in range(J0, J1 + 1)]

    def arrange(lines):
        u = shapely.unary_union(shapely.set_precision(np.array(lines + grid, dtype=object), G), grid_size=G)
        fc = [f for f in parts(shapely.polygonize(parts(u, "LineString"))) if core.contains(f.representative_point())]
        return u, fc, shapely.point_on_surface(np.array(fc, dtype=object))

    zones = gl.zones_union()
    u, fc, rep = arrange([p.boundary for p, *_ in items] + [water.boundary.intersection(dom)] + [gl.zone_poly(n).boundary for n in gl.ZONES])
    st = shapely.STRtree([p for p, *_ in items])
    a, b = st.query(rep, predicate="intersects")
    owner = np.full(len(fc), -1)
    owner[a] = b
    shapely.prepare(water)
    wet = shapely.contains(water, rep)
    print(f"{len(fc)} faces, {u.length / 1000:.0f} km of edges, {shapely.get_num_coordinates(u)} vertices")
    dbl = len(a) - len(np.unique(a))
    out = []
    small = 0
    for i, f in enumerate(fc):
        if owner[i] >= 0:
            _, c, s, k = items[owner[i]]
        else:
            c, s, k = ("water" if wet[i] else "road"), -1, -1
        if f.area < 0.004:
            small += 1
        out.append((int(np.floor(rep[i].x / TILE)), int(np.floor(rep[i].y / TILE)), f, c, s, k))
    print(f"faces owned twice: {dbl}, tiny: {small}; area sum / core = {sum(f.area for f in fc) / core.area:.6f}")
    rings = [b[0] for b in bl]
    level = shapely.contains(zones, rep).astype(np.uint8)
    # the bridges' own tops
    ditems = []
    for n in gl.DECKS:
        fs, sd = gl.deck_faces(n)
        for k in range(len(sd)):
            rings.append(max(parts(shapely.unary_union([p for p, _, q in fs if q == k]).buffer(0.01)), key=lambda p: p.area))
        ditems += [(p, c, len(sides) + k if k >= 0 else -1, len(rings) - len(sd) + k if k >= 0 else -1) for p, c, k in fs]
        sides += sd
    _, dfc, drep = arrange([p.boundary for p, *_ in ditems])
    a, b = shapely.STRtree([p for p, *_ in ditems]).query(drep, predicate="intersects")
    decks = [(int(np.floor(drep[i].x / TILE)), int(np.floor(drep[i].y / TILE)), dfc[i], *ditems[k][1:]) for i, k in dict(zip(a, b)).items()]
    print(f"{level.sum()} faces on a lower level, {len(decks)} on bridges")
    put(WORK / "surfaces.pkl", dict(faces=out, level=level, decks=decks, sides=np.array(sides), blocks=rings))
    roads = shapely.unary_union([f for _, _, f, c, _, _ in out if c == "road"])
    put(WORK / "road_polygons.pkl", parts(roads))
    raster(out)
    tot = {}
    for _, _, f, c, _, _ in out:
        tot[c] = tot.get(c, 0) + f.area
    print({c: f"{v / core.area:.3%}" for c, v in sorted(tot.items(), key=lambda t: -t[1])})


def raster(out):
    from ground_surface import rasterize
    from heightfield import X0, Z0

    ps = [f for _, _, f, *_ in out]
    cl = rasterize(ps, np.uint8, [CLASS_ID[c] for _, _, _, c, _, _ in out])
    b = rasterize([g for g, _ in buildings()])
    cl = np.where((b > 0) & ((cl == 0) | (cl == 7) | (cl == 4)), 8, cl)
    put(WORK / "surface_class.npy", cl.astype(np.uint8))
    # the image: pixel (c, r) covers x in [x0 + c, x0 + c + 1), z in (z1 - r - 1, z1 - r]
    from rasterio.features import rasterize as rz
    from rasterio.transform import Affine

    n = int(CORE[2] - CORE[0])
    t = Affine(1, 0, CORE[0], 0, -1, CORE[3])
    im = rz([(f, CLASS_ID[c]) for _, _, f, c, _, _ in out], (n, n), transform=t, dtype=np.uint8)
    bm = rz([(g, 1) for g, _ in buildings()], (n, n), transform=t, dtype=np.uint8) > 0
    im[bm & np.isin(im, (0, 4, 7))] = 8
    put(OUT / "surface.png", Image.fromarray(im, "L"), optimize=True)


if __name__ == "__main__":
    build()
    print("surface.png", (OUT / "surface.png").stat().st_size // 1024, "kB", file=sys.stderr)
