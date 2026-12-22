"""Planar partition of the core into surface classes, noded so that neighbours share every vertex.

  python ground_classes.py   # WORK/surfaces.pkl, WORK/road_polygons.pkl, public/data/surface.png

WORK/surfaces.pkl: dict
  faces   list of (tile_i, tile_j, polygon in world x/z, class name, side index or -1, block index or -1)
  level   per face: 1 where it is the lower of two streets (ground_levels.py), else 0
  decks   faces of the bridges above those, same tuples
  sides   list of (ox, oz, dx, dz): kerb frame, d along the kerb, block on the left of d
  blocks  the blocks' polygons, index = block index
  kerbs   {0, 1: kerb segments (n, 4) of that level, "deck": of the bridges}, block on the left
Class names: road, curbtop, sidewalk, brick, median, tactile, lot, grass, dirt, rock, path, pitch, parking, water; on untended ground (ground_wild.py)
meadow (dry grass and scrub: grass without a lawn's edge), ivy and weeds (floor of a wood).
`parking` is asphalt on private ground: car parks, alleys, service ways.
Kerb, gutter and ramps are cut into strips where their cross-section bends (ground_profile.py).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import LineString, Polygon, box

import ground_banks
import ground_decks
import ground_lawn
import ground_levels as gl
import ground_plazas
import ground_sites
import ground_profile as gp
import ground_ramps
import ground_wild
from common import CORE, I0, I1, J0, J1, OUT, TILE, WORK
from ground_curbs import buildings, centerlines, clean, parcels, parts
from ground_io import put
from ground_osm import load as load_osm
from heightfield import NX, NZ, X0, Z0

PROCS = int(os.environ.get("SF_PROCS", 18))
CURB_W = gp.CURB_W
G = 0.001                      # snapping grid of the partition
GUTTER = (0.25, 0.5)           # lines beside the kerb on the road
CLASS_ID = dict(lot=0, road=1, sidewalk=2, brick=2, curbtop=2, tactile=2, median=3, grass=4, meadow=4, dirt=5, rock=5, ivy=5, weeds=5, water=6, path=7, pitch=7, parking=7,
                building=8)
PRIO = ["rock", "dirt", "pitch", "path", "parking", "ivy", "weeds", "meadow", "grass"]   # overlays inside blocks, first wins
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

def parcel_polys():
    return parts(shapely.unary_union([g for g, _ in parcels()]).buffer(0.4, join_style="mitre").buffer(-0.4, join_style="mitre").simplify(0.15))


def pond(g):
    """Level of a pool or lake above the sea, None for the bay. Its bed is concrete; ground_extras.py lays the water on it."""
    from heightfield import X0, Z0

    h = np.load(WORK / "ground_h.npy", mmap_mode="r")
    x, z = shapely.get_coordinates(shapely.segmentize(g.buffer(-0.5), 2.0)).round().astype(int).T
    ok = (x > X0) & (z > Z0) & (x - X0 < h.shape[1]) & (z - Z0 < h.shape[0])
    y = float(np.percentile(h[z[ok] - int(Z0), x[ok] - int(X0)], 20)) if ok.any() else 0.0
    return y if y > 2.0 else None


def overlays():
    ways, areas = load_osm()
    bl = [g for g, _ in buildings()]
    bst = shapely.STRtree(bl)
    out = {k: [] for k in PRIO}

    def on_roof(g):
        hit = bst.query(g, predicate="intersects")
        return len(hit) > 0 and sum(bl[i].intersection(g).area for i in hit) > 0.5 * g.area

    paved = [q for q in (ground_plazas.paved_park(g, t) for g, t in areas) if q is not None]
    for g, t in areas:
        if t.get("layer", "0") not in ("0", "-1") or t.get("level", "0") not in ("0",) or t.get("indoor", "no") != "no":
            continue
        le, lu, na, su, hw = (t.get(k) for k in ("leisure", "landuse", "natural", "surface", "highway"))
        c = None
        if le == "pitch":
            c = "grass" if su in ("grass", "artificial_turf") or (su is None and t.get("sport", "") in ("soccer", "baseball", "softball", "american_football", "rugby")) else "pitch"
        elif le in ("park", "garden", "dog_park", "common", "bowling_alley") or lu in ("grass", "flowerbed", "recreation_ground", "forest", "allotments", "garden") \
                or na in ("wood", "scrub", "shrubbery", "grassland", "grass"):
            c = "grass" if su not in ground_plazas.HARD else "path"
            if c == "grass" and any(q.intersection(g).area > 0.5 * g.area for q in paved):
                continue                                                    # a row of trees on a square
        elif na in ("sand", "beach") or lu in ("brownfield",):
            c = "dirt"
        elif na == "bare_rock":
            c = "rock"
        elif na == "water" and g.area > 20 and pond(g) is not None:
            c = "pitch"
        elif le in ("playground", "fitness_station", "track", "bleachers") or t.get("place") == "square":
            c = "path"
        elif hw in ("pedestrian", "footway") and t.get("footway") != "sidewalk":
            c = "path"
        cover = ground_plazas.lid(g, t)
        if cover:
            c = "path"
        if c and g.area > 6 and (cover or not on_roof(g)):
            out[c].append((g, t))
    for g, c in ground_sites.AREAS:
        out[c].append((g, {}))
    out["parking"] = [(g, {}) for g in drives()["parking"]]
    # paths: only where there is green around them, and plazas' own areas come from the polygons above
    green = shapely.unary_union([g for g, _ in out["grass"]]).buffer(1.0)
    wide = green.buffer(5.0, quad_segs=3)
    shapely.prepare(green)
    # from the green on they run through the park's own parcel, up to the sidewalk
    lots = parcel_polys()
    lst = shapely.STRtree(lots)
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
        g = g.simplify(0.15).buffer(min(w, 6) / 2, quad_segs=2, cap_style="flat").intersection(wide)
        out[c].append((shapely.unary_union([g.intersection(green)] + [g.intersection(lots[i]) for i in lst.query(g, predicate="intersects")]), t))
    # what is set by hand goes before all that lies there on the map
    own, there = [g for g, _ in ground_sites.AREAS], shapely.union_all([g for g, _ in ground_sites.AREAS])
    for c, l in out.items():
        out[c] = [(g if any(g is q for q in own) or not g.intersects(there) else g.difference(there), t) for g, t in l]
    return out


def drives():
    """Where cars stand and drive off the streets: {class: polygons}, asphalt unless the map says concrete."""
    ways, areas = load_osm()
    out = dict(parking=[], path=[])
    flat = lambda t: t.get("layer", "0") == "0" and t.get("level", "0") == "0" and not any(t.get(k, "no") != "no" for k in ("tunnel", "bridge", "indoor", "covered"))
    hard = lambda t: "path" if t.get("surface", "").startswith(("concrete", "paving", "sett", "brick", "bricks")) else "parking"
    for g, t in areas:
        if t.get("amenity") == "parking" and t.get("parking", "surface") in ("surface", "street_side", "lane") and "building" not in t and flat(t):
            out[hard(t)].append(g)
    for g, t in ways:
        if t.get("highway") == "service" and flat(t) and t.get("surface") not in ("dirt", "ground", "unpaved", "gravel", "grass"):
            out[hard(t)].append(g.buffer({"alley": 3.6, "driveway": 1.6}.get(t.get("service"), 2.6), quad_segs=2, cap_style="flat"))
    return out


def aprons():
    """The strip from a shop's front to the sidewalk (WORK/shops.json, the buildings' last run): people walk there, nobody mows it."""
    f, out = WORK / "shops.json", []
    for rows in json.loads(f.read_text()).values() if f.exists() else []:
        for _, _, x0, z0, x1, z1, *_ in rows:
            if np.hypot(x1 - x0, z1 - z0) > 0.5:
                out.append(LineString([(x0, z0), (x1, z1)]).buffer(6.0, cap_style="flat").buffer(0.4, join_style="mitre"))
    return out


# ---- one block -----------------------------------------------------------------------------------------------------

def _sound(g):
    return shapely.unary_union(parts(shapely.make_valid(g)))


def both(a, b):
    """Intersection; on a millimetre grid where GEOS gives up on nearly coincident edges."""
    try:
        return a.intersection(b)
    except shapely.errors.GEOSException:
        return shapely.intersection(_sound(a), _sound(b), grid_size=0.001)


def less(a, b):
    """Difference, with the same way out."""
    try:
        return a.difference(b)
    except shapely.errors.GEOSException:
        return shapely.difference(_sound(a), _sound(b), grid_size=0.001)


def lawn(got, rest, out, lines):
    """Turf and bare strips for the grass areas `got` inside of `rest`. The turf may lap over the paths that `out` holds already."""
    ps = [p for p in parts(got) if p.area > 0.5]
    if not ps:
        return [], shapely.Polygon()
    old = shapely.unary_union(ps)
    paths = [i for i, q in enumerate(out) if q[1] == "path"]
    room = shapely.unary_union([rest] + [out[i][0] for i in paths]) if paths else rest
    t = both(shapely.unary_union([ground_lawn.turf(p) for p in ps]), room)
    t = shapely.unary_union([p for p in parts(t) if p.area > 0.3])
    bare = [p for p in parts(less(old, t)) if p.area > 0.004]
    for i in paths:
        if out[i][0].intersects(t):
            q = sorted(parts(less(out[i][0], t)), key=lambda a: -a.area)
            out[i] = (q[0] if q else shapely.Polygon(), *out[i][1:])
            out += [(a, "path", -1) for a in q[1:] if a.area > 0.004]
    rim = t.buffer(-ground_lawn.RIM, join_style="mitre", mitre_limit=2).boundary
    if not rim.is_empty:
        lines.append(rim)
    lines.append(t.simplify(0.05).buffer(ground_lawn.SPILL + 0.01, join_style="mitre", mitre_limit=2).boundary)
    return [(p, "grass", -1) for p in parts(t)] + [(p, "dirt", -1) for p in bare], shapely.unary_union([t, old])


def flares(got, rest, out, own, front):
    """Where paths meet each other and the sidewalk, people round the corner: pavement in the angle, and bare soil beyond it. Returns what is left
    of the grass `got` and of `rest`; the new pieces go to `out`. own: the parcels; front: the strip along the kerb, where soil has no soft edge (lawn.ts)."""
    P = shapely.unary_union([q[0] for q in out if q[1] == "path"])
    if P.is_empty or got.is_empty:
        return got, rest
    A = P.union(both(less(rest, shapely.unary_union([got, own])), P.buffer(8)))
    for r, name, most in ((1.1, "path", 9.0), (2.0, "dirt", 7.0)):
        new = [q for q in parts(both(less(A.buffer(r, quad_segs=4).buffer(-r, quad_segs=4), A), got)) if 0.04 < q.area < most]
        if name == "dirt":
            new = [q for q in new if ground_lawn.noise(np.array([[q.centroid.x, q.centroid.y]]), 5.0, 6)[0] > 0.35 and not q.intersects(front)]
        if not new:
            continue
        out += [(q, name, -1) for q in new]
        u = shapely.unary_union(new)
        A, got, rest = A.union(u), less(got, u), less(rest, u)
    return got, rest


def bank(p, k):
    """Public ground on a slope behind the sidewalk, beside a flight of stairs, below a wall: nobody paves it (ground_banks.py). (polygon, class)"""
    st, geo = _g["banks"]
    hit = [geo[i] for i in st.query(p, predicate="intersects")]
    if not hit:
        return []
    return [(q, _g["planted"](q)) for q in parts(both(shapely.unary_union(hit), p)) if q.area > 3]


SOFT = ("rock", "dirt", "pitch", "ivy", "weeds", "meadow", "grass")


def trodden(rest, mine, all_soft):
    """What people and cars come up on is paved, whatever grows around it: kerb ramps, and the way over a verge to a garage. [(polygon, class)]"""
    R, geo = _g["ramps"], []
    for r in mine:
        o = R.outline(r, 0.0).buffer(0.08, join_style="mitre")
        if R.items[r].get("drive"):
            h = R.w[r] / 2 + 0.1
            geo.append((o, Polygon(R.at(r, np.array([-h, -h, h, h]), np.array([0.0, 3.2, 3.2, 0.0])))))
        else:
            geo.append((o, None))
    zone = shapely.unary_union([g for a in geo for g in a if g is not None])
    soft = rest if all_soft else shapely.unary_union([q for c in SOFT for st, ge in [_g["ov"][c]] for q in ge[st.query(zone, predicate="intersects")]])
    if soft.is_empty:
        return []
    took = [o for o, _ in geo] + [w for _, w in geo if w is not None and w.intersection(soft).area < 0.85 * w.area]      # no stub that ends in the lawn
    got = [p for p in parts(both(both(shapely.unary_union(took), soft), rest)) if p.area > 0.03]
    return [(p, "brick" if p.intersects(_g["brick"]) else "sidewalk") for p in got]


def _block(k):
    """Split block k. Returns [(polygon, class, side)], sides (local list)."""
    B, kind, kerb = _g["blocks"][k]
    out, sides = [], []
    inner = B.buffer(-CURB_W, join_style="mitre", mitre_limit=2)
    lines = []
    # a kerb only where the block meets a road; elsewhere (water) the surface runs to the edge
    if kerb is not None:
        whole = kerb.covers(B.boundary)
        near = None if whole else kerb.buffer(CURB_W * 1.5, cap_style="flat")
        a, top = B, []
        for o in gp.OFFSETS:
            b = B.buffer(-o, join_style="mitre", mitre_limit=2)
            t = less(a, b)
            top.append(t if whole else both(t, near))
            a = b
        if not whole:
            inner = less(B, shapely.unary_union(top))
        out += [(p, "curbtop", -1) for t in top for p in parts(t)]
        for o in GUTTER:
            g = B.buffer(o, join_style="mitre", mitre_limit=2).boundary
            lines.append(g if whole else g.intersection(kerb.buffer(o * 1.6, cap_style="flat")))
    else:
        inner = B
    mine = _g["at"].get(k, [])
    R = _g["ramps"]
    plates = both(shapely.unary_union([R.plate(r) for r in mine if R.items[r]["plate"]]), inner) if mine else None
    if mine:
        clip = B.buffer(0.04)
        lines += [l.intersection(clip) for r in mine for l in R.lines(r) + _g["valleys"].get(r, [])]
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
    if plates is not None and not plates.is_empty:
        out += [(p, "tactile", -1) for p in parts(plates)]
        rest = less(rest, plates)
    paved = trodden(rest, mine, kind == "bank" or kind == "island" and _g["green"](B) is not None) if mine else []
    if paved:
        out += [(p, c, -2) for p, c in paved]
        rest = less(rest, shapely.unary_union([p for p, _ in paved]))
    if kind == "bank":
        g = _g["planted"](B)
        out += [(p, g, -1) for p in parts(rest)]
    elif kind == "island":
        g = _g["green"](B)
        # some are hillsides that nobody tends
        whole = B.area
        for c in ("rock", "dirt", "ivy", "weeds", "meadow") if g and whole > 150 else ():
            st, geo = _g["ov"][c]
            hit = [geo[i] for i in st.query(rest, predicate="intersects")]
            got = [p for p in parts(both(clean(both(rest, shapely.unary_union(hit)), 0.1), rest)) if p.area > 0.5] if hit else []
            if got:
                out += [(p, c, -1) for p in got]
                rest = less(rest, shapely.unary_union(got))
        if g and rest.area < 0.5 * whole:
            out += [(p, "meadow", -1) for p in parts(rest)]
        elif g == "grass":
            out += lawn(rest, rest, out, lines)[0]
        else:
            out += [(p, g or "median", -2) for p in parts(rest)]
    else:
        for g in ground_sites.PAVED:
            if g.intersects(rest):
                out += [(p, "sidewalk", -2) for p in parts(both(rest, g)) if p.area > 0.01]
                rest = less(rest, g)
        # below a freeway: car parks and bare ground, no gardens. The sidewalk runs on.
        fw = [_g["fw"][i] for i in _g["fwt"].query(rest, predicate="intersects")]
        if fw:
            u = both(less(shapely.unary_union(fw), B.exterior.buffer(3.0, quad_segs=2)), rest)
            got = [p for p in parts(clean(u, 0.2)) if p.area > 3]
            if got:
                out += [(p, "path", -1) for p in got]
                rest = less(rest, shapely.unary_union(got))
        for c in PRIO:
            st, geo = _g["ov"][c]
            hit = [geo[i] for i in st.query(rest, predicate="intersects")]
            if not hit:
                continue
            u = shapely.unary_union(hit)
            if c == "parking":                       # here only those in a park, the others give way to the yards
                st, geo = _g["ov"]["grass"]
                u = both(u, shapely.unary_union([geo[i] for i in st.query(rest, predicate="intersects")]))
            if c in ("grass",):
                # the strip in front of a park is still a sidewalk where the curb is the park's edge
                pst, pgeo = _g["par"]
                own = [pgeo[i] for i in pst.query(rest, predicate="intersects")]
                # but the park goes to the end of its own ground
                for q in own:
                    if q.intersection(u).area > 0.6 * q.area:
                        left = less(q, u)
                        u = u.union(less(left, left.buffer(-1.3).buffer(1.4)))
                own = shapely.unary_union(own)
                u = less(u, less(B.exterior.buffer(_g["park_walk"], quad_segs=2), own))
            got = both(clean(both(rest, u), 0.1), rest)
            if c == "grass":
                got, rest = flares(got, rest, out, own, B.exterior.buffer(3.6, quad_segs=2))
                new, all_ = lawn(got, rest, out, lines)
                out += new
                rest = less(rest, all_)
                continue
            out += [(p, c, -1) for p in parts(got) if p.area > 0.5]
            rest = less(rest, shapely.unary_union([p for p in parts(got) if p.area > 0.5]))
        st, geo = _g["par"]
        hit = [geo[i] for i in st.query(rest, predicate="intersects")]
        lots = both(clean(both(rest, shapely.unary_union(hit)), 0.25), rest) if hit else None
        if lots is not None:
            lp = [both(Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area > 12]), rest) for p in parts(lots) if p.area > 6]
            lots = shapely.unary_union(lp) if lp else None
        if lots is not None and not lots.is_empty:
            st, geo, name = _g["yards"]
            whole = lots
            mine_ = st.query(lots, predicate="intersects") if len(geo) else []
            for i in mine_:
                q = both(geo[i], lots)
                out += [(p, name[i], -10 - int(i)) for p in parts(q) if p.area > 0.01]
                lots = less(lots, geo[i])
            if len(mine_):
                # narrow channels between the yards go to the nearest of their faces
                wide = both(lots.buffer(-0.15, join_style="mitre").buffer(0.16, join_style="mitre"), lots)
                thin = less(lots, wide)
                lots = wide
                near = shapely.STRtree(geo[mine_])
                for r in (0.1, 0.2, 0.35):
                    took = []
                    for p in parts(thin):
                        for i in mine_[near.query(p, predicate="dwithin", distance=r)]:
                            q = both(geo[i].buffer(r, join_style="mitre", mitre_limit=2), p)
                            out += [(a, name[i], -10 - int(i)) for a in parts(q) if a.area > 1e-4]
                            took.append(q)
                            p = less(p, q)
                    if took:
                        thin = less(thin, shapely.unary_union(took))
                out += [(p, "lot", -1) for p in parts(thin)]
            for name, (st, geo) in _g["drives"]:
                hit = st.query(lots, predicate="intersects")
                if len(hit):
                    q = both(clean(both(lots, shapely.unary_union(geo[hit])), 0.15), lots)
                    out += [(p, name, -1) for p in parts(q) if p.area > 0.5]
                    lots = less(lots, shapely.unary_union([p for p in parts(q) if p.area > 0.5]))
            out += [(p, "lot", -1) for p in parts(lots)]
            lots = whole
            rest = less(rest, lots)
        # what is left between kerb and parcels: sidewalk, cut at the block's corners
        cuts = []
        for s, cs in sides:
            for q, n in cs:
                cuts.append(LineString([q - n * 0.5, q + n * 9.0]))
        got = [g for p in parts(rest) for g in bank(p, k)]
        if got:
            out += [(p, c, -1) for p, c in got]
            rest = less(rest, shapely.unary_union([p for p, _ in got]))
        # crumbs between the pieces of open ground are no paving
        crumbs = [p for p in parts(rest) if (p.area < 1.5 or p.buffer(-0.35).is_empty) and p.distance(B.exterior) > CURB_W + 0.3]
        if crumbs:
            land = [(q, c) for q, c, _ in out if c in PRIO or c == "lot"]
            st, took = shapely.STRtree([q for q, _ in land]), []
            for p in crumbs:
                # to the neighbour that has most of its outline
                by = st.query(shapely.points(shapely.get_coordinates(shapely.segmentize(p.exterior, 0.2))), predicate="dwithin", distance=0.02)[1]
                if len(by):
                    out.append((p, land[np.bincount(by).argmax()][1], -1))
                    took.append(p)
            rest = less(rest, shapely.unary_union(took)) if took else rest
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
        if p.is_empty:
            continue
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
    return k, res, [(float(o[0]), float(o[1]), float(d[0]), float(d[1])) for o, d in flat], [shapely.to_wkb(l) for l in lines if not l.is_empty]


# ---- everything ----------------------------------------------------------------------------------------------------

def green_test():
    """What an island is made of: None for paving, grass where the photo is green, dirt on the bare banks beside the freeways."""
    from heightfield import X0, Z0

    a = np.load(WORK / "aerial_core.npy", mmap_mode="r")
    lid = np.load(WORK / "ground_h.npy", mmap_mode="r")
    s = (CORE[2] - CORE[0]) / a.shape[0]

    def f(p):
        if p.area < 12 or 2 * p.area / p.length < 0.9:
            return None
        q = p.buffer(-0.5)
        if q.is_empty:
            return None
        x0, z0, x1, z1 = q.bounds
        xs, zs = np.meshgrid(np.arange(x0, x1, 0.6), np.arange(z0, z1, 0.6))
        m = shapely.contains_xy(q, xs.ravel(), zs.ravel())
        x, z = xs.ravel()[m], zs.ravel()[m]
        i, k = ((x - CORE[0]) / s).astype(int), ((z - CORE[1]) / s).astype(int)
        ok = (i >= 0) & (k >= 0) & (i < a.shape[1]) & (k < a.shape[0])
        if ok.sum() < 8:
            return None
        c = a[k[ok], i[ok]].astype(float)
        green = float(((2 * c[:, 1] - c[:, 0] - c[:, 2]) > 8).mean())
        i, k = (x - X0).round().astype(int), (z - Z0).round().astype(int)
        steep = float(np.median(np.hypot(lid[k, i + 1] - lid[k, i - 1], lid[k + 1, i] - lid[k - 1, i]))) / 2 > 0.3
        return "grass" if green > (0.15 if steep else 0.45) else "dirt" if steep else None

    def planted(p):
        """What grows on a bank: ivy where the photo is green, or in shadow, dry grass and weeds where it is pale."""
        x0, z0, x1, z1 = p.bounds
        xs, zs = np.meshgrid(np.arange(x0, x1, 0.6), np.arange(z0, z1, 0.6))
        m = shapely.contains_xy(p, xs.ravel(), zs.ravel())
        i, k = ((xs.ravel()[m] - CORE[0]) / s).astype(int), ((zs.ravel()[m] - CORE[1]) / s).astype(int)
        ok = (i >= 0) & (k >= 0) & (i < a.shape[1]) & (k < a.shape[0])
        if ok.sum() < 4:
            return "ivy"
        c = a[k[ok], i[ok]].astype(float)
        leaf = float((((2 * c[:, 1] - c[:, 0] - c[:, 2]) > 6) | (c.mean(1) < 60)).mean())
        return "ivy" if leaf > 0.35 else "weeds" if p.area < 25 and int(p.area) % 2 else "meadow"      # weeds are half bare soil
    return f, planted


def crevices(solid):
    """Where the outline goes in between two round corners, as where a widened sidewalk ends at a square, or where a corner of three pieces doesn't
    quite close: no kerb is built that way."""
    P = np.array([Polygon(p.exterior) for p in parts(solid)], dtype=object)
    out = []
    for r, least, most in ((0.8, 0.17, 3.0), (0.25, 0.016, 0.17)):
        G = shapely.difference(shapely.buffer(shapely.buffer(P, r, quad_segs=6), -r, quad_segs=6), solid)
        out += [g.buffer(0.02, join_style="mitre") for q in G for g in parts(q) if least < g.area < most]
    return out


def build():
    D = pickle.load(open(WORK / "ground_faces.pkl", "rb"))
    faces, lab = D["faces"], D["label"]
    core = box(*CORE)
    dom = box(*(np.array(CORE) + [-20, -20, 20, 20]))
    sel = {k: [f for f, l in zip(faces, lab) if l == k] for k in set(lab)}
    # blocks that touch become one, so that no kerb runs between them; slivers join them
    solid = shapely.unary_union(sel.get("block", []) + sel.get("sliver", []))
    solid = clean(solid, 0.1)
    solid = clean(shapely.unary_union([solid] + crevices(solid)), 0.05)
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
    # where the terrain steps up inside the kerb lines there is planted ground
    banks, _g["banks"], islands = ground_banks.strips(road, solid, water, islands)
    blocks = []
    for kind, ps in (("block", parts(solid)), ("island", islands), ("bank", banks)):
        for p in ps:
            if p.area < 0.3 or not p.intersects(dom):
                continue
            for q in parts(p):
                blocks.append((Polygon(q.exterior, [r for r in q.interiors if Polygon(r).area > 1.0]), kind))
    wb = water.buffer(0.05)
    shapely.prepare(wb)
    blocks = rounded(blocks, shapely.unary_union([wb] + [gl.zone_poly(n).boundary for n in gl.ZONES]))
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
    _g["ramps"] = gp.Ramps(ground_ramps.place(bl))
    _g["at"], _g["valleys"] = {}, {}
    for r, l in _g["ramps"].valleys():
        _g["valleys"].setdefault(r, []).append(l)
    for i, r in enumerate(_g["ramps"].items):
        _g["at"].setdefault(r["block"], []).append(i)
    _g["h"] = np.load(WORK / "ground_h.npy", mmap_mode="r")
    ov = overlays()
    for c, ps in ground_wild.polygons().items():
        if c in ov:
            ov[c] += [(p, {}) for p in ps]
    ov["path"] += [(p, {}) for p in under_path]
    _g["ov"] = {}
    for c in PRIO:
        geo = [q for g, _ in ov[c] for q in parts(g.simplify(0.12))]
        _g["ov"][c] = (shapely.STRtree(geo), np.array(geo, dtype=object))
        print(f"overlay {c}: {len(geo)}")
    d = drives()
    _g["drives"] = [(n, (shapely.STRtree(g), g)) for n, g in ((n, np.array(g, dtype=object)) for n, g in (*d.items(), ("path", aprons())))]
    par = parcel_polys()
    _g["par"] = (shapely.STRtree(par), par)
    _g["park_walk"] = 2.4
    _g["fw"] = np.array(parts(ground_decks.footprint()), dtype=object)
    _g["fwt"] = shapely.STRtree(_g["fw"])
    _g["green"], _g["planted"] = green_test()
    geo = np.array(_g["banks"], dtype=object)
    _g["banks"] = (shapely.STRtree(geo), geo)
    f = WORK / "ground_yards_plan.pkl"
    ya = pickle.load(open(f, "rb"))["faces"] if f.exists() else []
    geo = shapely.set_precision(np.array([y["poly"] for y in ya], dtype=object), G)
    _g["yards"] = (shapely.STRtree(geo), geo, [y["name"] for y in ya])
    mk = shapely.unary_union([g for g, t in centerlines() if (t["streetname"] or "").strip() == "MARKET ST"])
    # red brick: Steuart Street to Octavia Boulevard
    _g["brick"] = mk.intersection(box(-560, -760, 2400, 2400)).buffer(18.9).union(Polygon([(640, 640), (640, 702), (742, 716), (742, 660)]))
    t = []
    with Pool(PROCS) as pool:
        res = pool.map(_block, range(len(bl)), chunksize=8)
    sides, items, extra = [], [], []
    for k, ps, sd, ln in sorted(res, key=lambda r: r[0]):
        extra += parts(shapely.from_wkb(np.array(ln, dtype=object)), "LineString") if ln else []
        off = len(sides)
        sides += sd
        items += [(shapely.from_wkb(w), c, s + off if s >= 0 else -1, k if s > -10 else s) for w, c, s in ps]
    print(f"{len(bl)} blocks, {len(items)} pieces, {len(sides)} kerb sides")
    # one arrangement for all, with the tile grid in it
    grid = [LineString([(i * TILE, CORE[1] - 20), (i * TILE, CORE[3] + 20)]) for i in range(I0, I1 + 1)] + \
           [LineString([(CORE[0] - 20, j * TILE), (CORE[2] + 20, j * TILE)]) for j in range(J0, J1 + 1)]

    def arrange(lines):
        u = shapely.unary_union(shapely.set_precision(np.array(lines + grid, dtype=object), G), grid_size=G)
        fc = [f for f in parts(shapely.polygonize(parts(u, "LineString"))) if core.contains(f.representative_point())]
        return u, fc, shapely.point_on_surface(np.array(fc, dtype=object))

    zones = gl.zones_union()
    u, fc, rep = arrange([p.boundary for p, *_ in items] + extra + [water.boundary.intersection(dom)] + [gl.zone_poly(n).boundary for n in gl.ZONES])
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
        if f.area < 1e-5:
            small += 1
        out.append((int(np.floor(rep[i].x / TILE)), int(np.floor(rep[i].y / TILE)), f, c, s, k))
    out, thin = slivers(out, owner >= 0)
    print(f"faces owned twice: {dbl}, tiny: {small}, slivers given to a neighbour: {thin}; area sum / core = {sum(f.area for f in fc) / core.area:.6f}")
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
    kerbs = {lv: kerb_segments([f for f, l in zip(out, level) if l == lv]) for lv in (0, 1)}
    kerbs["deck"] = kerb_segments(decks)
    print(f"kerb lines: {sum(np.hypot(*(s[:, 2:] - s[:, :2]).T).sum() for s in kerbs.values()) / 1000:.0f} km in {sum(map(len, kerbs.values()))} segments")
    put(WORK / "surfaces.pkl", dict(faces=out, level=level, decks=decks, sides=np.array(sides), blocks=rings, kerbs=kerbs,
                                 banks=[q for q, kind, _ in bl if kind == "bank"]))
    # without the gutter's lines in it
    roads = shapely.unary_union([f for _, _, f, c, _, _ in out if c == "road"]).simplify(0.004)
    put(WORK / "road_polygons.pkl", parts(roads))
    raster(out)
    tot = {}
    for _, _, f, c, _, _ in out:
        tot[c] = tot.get(c, 0) + f.area
    print({c: f"{v / core.area:.3%}" for c, v in sorted(tot.items(), key=lambda t: -t[1])})


PAVED = ("curbtop", "sidewalk", "brick", "median", "tactile")


def directed(faces):
    """Every face's edges as millimetres, the face on their left."""
    seg = []
    for f in faces:
        g = shapely.geometry.polygon.orient(f[2])
        for r in [g.exterior] + list(g.interiors):
            c = np.rint(np.asarray(r.coords) * 1000).astype(np.int64)
            seg.append(np.concatenate([c[:-1], c[1:]], 1))
    return np.concatenate(seg) if seg else np.zeros((0, 4), np.int64)


def slivers(out, owned):
    """Faces a millimetre or two wide that nobody owns (two lines that should be one) get the class of their longest neighbour."""
    F = np.array([f[2] for f in out], dtype=object)
    w = 2 * shapely.area(F) / shapely.length(F)
    todo = ~owned & (w < 0.012)
    # what is left of a lot beside its front yard
    yard = np.array([f[5] <= -10 for f in out])
    q = np.nonzero(np.array([f[3] == "lot" for f in out]) & ~yard & (w < 0.05))[0]
    if yard.any() and len(q):
        todo[q[np.unique(shapely.STRtree(F[yard]).query(F[q], predicate="dwithin", distance=0.005)[0])]] = True
    n = int(todo.sum())
    v = lambda q: np.ascontiguousarray(q).view([("", np.int64)] * 4).ravel()
    near = np.nonzero(todo)[0]
    near = np.unique(np.concatenate([near, shapely.STRtree(F).query(F[near], predicate="intersects")[1]])) if n else near
    seg = [directed([out[i]]) for i in near]
    who = np.repeat(near, [len(q) for q in seg])
    seg = np.concatenate(seg) if n else np.zeros((0, 4), np.int64)
    o = np.argsort(v(seg))
    key, rev = v(seg)[o], v(seg[:, [2, 3, 0, 1]])
    k = np.clip(np.searchsorted(key, rev), 0, max(len(o) - 1, 0))
    hit = key[k] == rev if n else np.zeros(0, bool)
    a, b, ln = who[hit], who[o][k[hit]], np.hypot(*(seg[hit][:, 2:] - seg[hit][:, :2]).T)
    out = list(out)
    for _ in range(4):
        m = todo[a] & ~todo[b]
        if not m.any():
            break
        best = {}
        for i, j, l in zip(a[m], b[m], ln[m]):
            best.setdefault(i, {}).setdefault(out[j][3:], [0, j])[0] += l
        for i, c in best.items():
            out[i] = (*out[i][:3], *max(c.items(), key=lambda t: t[1][0])[0])
            todo[i] = False
    return out, n


def facing(a, b):
    """Those directed edges of a that b has the other way round."""
    if not len(a) or not len(b):
        return a[:0]
    v = lambda q: np.ascontiguousarray(q).view([("", np.int64)] * 4).ravel()
    return a[np.isin(v(a), v(b[:, [2, 3, 0, 1]]))]


def kerb_segments(faces):
    """Where paving meets the road, paving on the left, metres."""
    lots = ("lot", "grass", "dirt", "rock", "path", "pitch", "parking")
    return facing(directed([f for f in faces if f[3] in PAVED + lots]), directed([f for f in faces if f[3] == "road"])) / 1000.0


def rounded(blocks, fixed):
    """Corner returns as curves. Blocks that lean on each other are rounded as one, so that no gap opens between them."""
    geo = [q for q, _ in blocks]
    st = shapely.STRtree(geo)
    a, b = st.query(geo, predicate="dwithin", distance=0.03)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(geo),) * 2), directed=False)
    order = np.argsort(lab, kind="stable")
    out = []
    for ids in np.split(order, np.cumsum(np.bincount(lab))[:-1]):
        if len(ids) == 1:
            q, kind = blocks[ids[0]]
            out += [(p, kind) for p in parts(gp.smooth_polygon(q, fixed if fixed.intersects(q) else None))]
            continue
        ids = sorted(ids, key=lambda i: -geo[i].area)
        u = clean(shapely.unary_union([geo[i] for i in ids]).buffer(0.02, join_style="mitre").buffer(-0.02, join_style="mitre"), 0.05)
        rest = shapely.unary_union([gp.smooth_polygon(p, fixed if fixed.intersects(p) else None) for p in parts(u)])
        rest = clean(shapely.unary_union([rest] + [g for g in crevices(rest) if not fixed.intersects(g)]), 0.0)
        got, bits = [], []
        for i in ids[1:]:
            q = both(geo[i].buffer(0.05, join_style="mitre"), rest)
            rest = rest.difference(q)
            for p in parts(q):
                (got if p.area > 0.3 else bits).append([p, blocks[i][1]])
        for p in parts(rest):
            (got if p.area > 0.3 else bits).append([p, blocks[ids[0]][1]])
        for p, _ in bits:                                   # crumbs go to the neighbour with the longest common border
            if p.area > 0.002 and got:
                g = p.buffer(0.01)
                n = max(got, key=lambda e: e[0].intersection(g).area)
                if n[0].intersects(g):
                    n[0] = max(parts(shapely.unary_union([n[0], p.buffer(0.005, join_style="mitre")])), key=lambda e: e.area)
        out += [tuple(e) for e in got]
    return [(q, kind) for p, kind in out for q in parts(shapely.set_precision(p, G)) if q.area > 0.3]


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
