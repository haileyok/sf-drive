"""Curb lines -> closed blocks, islands and the road surface.

  python ground_curbs.py     # WORK/ground_blocks.pkl, WORK/road_polygons.pkl

The city's curb layer is a set of LineStrings: most blocks are one closed ring, the others are cut into
pieces or miss a side. Here the pieces are joined, missing sides are drawn at the sidewalk's width in
front of the parcels, and the plane is split into faces that are block, island, road or water.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, box

from common import CORE, RAW, WORK, geom_to_xz
from ground_osm import load as load_osm

PAD = 150.0
DOM = box(CORE[0] - PAD, CORE[1] - PAD, CORE[2] + PAD, CORE[3] + PAD)
DRIVE = {"residential", "primary", "secondary", "tertiary", "unclassified", "living_street", "primary_link",
         "secondary_link", "tertiary_link", "trunk", "busway"}


# Kerbs that the city's layer leaves out, drawn by eye on the aerial image. Ends snap to a loose end within 4 m.
PATCHES = [
    [(646.9, -1228.2), (667.0, -1253.6)],                                  # Potrero Center, truck court
    [(398.4, 1754.0), (358.6, 1745.9), (357.8, 1742.9)],                   # alley south of Broadway & Hyde
    [(817.7, -362.3), (830.1, -371.6)],                                    # under I-80 between 8th and 9th
    [(970.7, -424.4), (979.8, -433.4)],                                    # its ramp mouth at 8th & Bryant
    [(1489.7, -943.9), (1351.6, -1082.0), (1336.8, -1070.6), (1325.5, -1065.6)],   # yard south of Townsend & 7th
    [(-315.8, -856.1), (-313.3, -864.4), (-310.6, -873.9), (-304.4, -882.2), (-296.0, -890.7)],   # Mission & Duboce
    [(2006.0, 1103.2), (2005.0, 1110.6)],                                  # alley at Folsom & Beale
    [(-1081.0, -1633.5), (-912.8, -1597.0)],                               # north side of Chula Lane
    [(2202.7, -57.8), (2206.0, -62.5), (2228.0, -86.3), (2255.5, -114.0), (2272.0, -106.0)],   # 3rd Street at the ballpark
    [(2330.0, 90.0), (2330.0, -85.0)],                                     # and its far side, outside the core
    [(692.4, -510.3), (681.5, -497.5)],                                    # ramp mouth at 9th & Bryant
    [(492.5, -1005.9), (530.0, -1005.0), (588.0, -1000.0), (656.5, -994.8)],   # under the freeway, 11th & Division
    [(669.3, 684.5), (666.4, 700.6)],                                      # Hallidie Plaza's brick paving: Cyril Magnin side,
    [(725.6, 710.4), (737.6, 712.6)],                                      # Powell Street's end,
    [(733.9, 689.0), (741.8, 709.4)],                                      # and Market Street's side of the turntable
]

# Ground that is no street although the kerb map leaves it open.
SOLID = [
    [(-167.0, 2015.5), (-151.9, 2020.6), (-116.3, 2026.9), (-113.8, 2010.0), (-150.6, 2002.5), (-164.0, 1998.0)],   # over Broadway's tunnel
]


# Faces that the rules below get wrong: a point inside, and what it is.
FORCE = [
    ((2262.0, -50.0), "block"),                                            # ballpark plaza, no parcel there
    ((2192.0, -828.0), "block"),                                           # Koret quad, Mission Bay
    ((700.0, 698.0), "block"),                                             # Hallidie Plaza
    ((-140.0, 2015.0), "block"),                                           # the garden over Broadway's tunnel
    ((-1492.0, 660.0), "road"), ((-1494.0, 671.0), "road"),                # Fillmore's bridge over Geary: see ground_levels.py
]


def cached(name, fn):
    f = WORK / f"ground_cache_{name}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    v = fn()
    pickle.dump(v, open(f, "wb"))
    return v


def _layer(name, keep=(), poly=False, pad=0):
    out = []
    dom = DOM.buffer(pad)
    for f in json.load(open(RAW / f"sfgov/{name}.geojson"))["features"]:
        if not f["geometry"]:
            continue
        g = geom_to_xz(shapely.geometry.shape(f["geometry"]))
        if poly:
            g = shapely.make_valid(g)
        if g.intersects(dom):
            out.append((g, {k: f["properties"].get(k) for k in keep}))
    return out


def curbs():
    return cached("curbs", lambda: [(g.simplify(0.03), t) for g, t in _layer("curbs", ("layer",))])


def parcels():
    return cached("parcels", lambda: _layer("parcels", ("mapblklot",), True))


def buildings():
    return cached("buildings", lambda: _layer("buildings", ("sf16_bldgid", "hgt_median_m"), True))


def centerlines():
    return cached("centerlines", lambda: _layer("centerlines", ("layer", "streetname", "classcode")))


def parts(g, kind="Polygon"):
    if g is None:
        return []
    ps = shapely.get_parts(shapely.get_parts(np.atleast_1d(np.asarray(g, dtype=object))))
    return [p for p in ps if p.geom_type == kind and not p.is_empty]


def union_lines(ls, grid=0.01):
    return shapely.unary_union(shapely.set_precision(np.array(ls, dtype=object), grid))


def loose_ends(u):
    ps = parts(u, "LineString")
    e = np.array([[p.coords[0], p.coords[-1]] for p in ps]).reshape(-1, 2)
    k = np.round(e * 100).astype(np.int64)
    _, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    m = cnt[inv.ravel()] == 1
    return ps, e[m], np.repeat(np.arange(len(ps)), 2)[m]


def close_ends(ls, radii, to_line=3.0, last=5.0):
    """Join loose ends to each other (nearest pairs first) and to lines they almost touch."""
    u = union_lines(ls)
    n = 0
    for r in radii:
        ps, e, own = loose_ends(u)
        tree = cKDTree(e)
        used, add = set(), []
        for d, a, b in sorted((np.hypot(*(e[a] - e[b])), a, b) for a, b in tree.query_pairs(r)):
            if a in used or b in used:
                continue
            used |= {a, b}
            add.append(LineString([e[a], e[b]]))
        st = shapely.STRtree(ps)
        for i in range(len(e)):
            if i in used:
                continue
            p, rr = Point(e[i]), min(r, to_line)
            near = [(ps[j].distance(p), j) for j in st.query(p.buffer(rr)) if j != own[i]]
            near = [t for t in near if 0 < t[0] < rr]
            if near:
                d, j = min(near)
                q = ps[j].interpolate(ps[j].project(p))
                v = np.array([q.x, q.y]) - e[i]
                add.append(LineString([e[i], e[i] + v / d * (d + 0.03)]))
        n += len(add)
        u = union_lines(ps + add)
    for _ in range(2):
        ps, e, own = loose_ends(u)
        st, add = shapely.STRtree(ps), []
        for i in range(len(e)):
            p = Point(e[i])
            # not back onto the line's own end; anything else within reach will do
            near = [(ps[j].distance(p), j) for j in st.query(p.buffer(last)) if j != own[i]]
            near = [t for t in near if 0 < t[0] < last]
            if near:
                d, j = min(near)
                q = ps[j].interpolate(ps[j].project(p))
                v = np.array([q.x, q.y]) - e[i]
                add.append(LineString([e[i], e[i] + v / d * (d + 0.03)]))
        n += len(add)
        u = union_lines(ps + add)
    return parts(u, "LineString"), n


def snap_patches(ls):
    _, e, _ = loose_ends(union_lines(ls))
    t, out = cKDTree(e), []
    for p in PATCHES:
        p = [np.array(q, float) for q in p]
        for k in (0, -1):
            d, i = t.query(p[k])
            if d < 4:
                p[k] = e[i]
        out.append(LineString(p))
    return out


def land_polygon(ways):
    """Land from the OSM coastline: land lies to the left of the line."""
    big = DOM.buffer(60, join_style="mitre")
    coast = [g for g, t in ways if t.get("natural") == "coastline"]
    m = shapely.line_merge(shapely.unary_union(coast))
    u = union_lines([p for p in parts(m, "LineString")] + [big.exterior], 0.001)
    land = []
    for f in parts(shapely.polygonize(parts(u, "LineString"))):
        # vote with points just left of the coast segments on this face's border
        vote = 0
        for c in coast:
            a = np.asarray(c.coords)
            mid, d = (a[1:] + a[:-1]) / 2, np.diff(a, axis=0)
            ln = np.hypot(*d.T)
            nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(ln, 1e-9)[:, None]
            left = shapely.contains_xy(f, *(mid + nrm * 0.05).T)
            right = shapely.contains_xy(f, *(mid - nrm * 0.05).T)
            vote += (left * ln).sum() - (right * ln).sum()
        if vote > 0:
            land.append(f)
    return shapely.unary_union(land)


def clean(g, r=0.12):
    """Drop slivers and pinholes thinner than 2 r."""
    return g.buffer(r, join_style="mitre").buffer(-2 * r, join_style="mitre").buffer(r, join_style="mitre")


def sample_lines(ls, step):
    out = []
    for g in ls:
        for p in parts(shapely.multilinestrings([g]) if g.geom_type == "LineString" else g, "LineString"):
            n = max(int(p.length / step), 1)
            out.append(shapely.get_coordinates(shapely.line_interpolate_point(p, (np.arange(n) + 0.5) * p.length / n)))
    return np.concatenate(out)


def fallback_road(par_u, land, ways):
    """Where the road would run if only the parcels were known: the street space minus a sidewalk."""
    space = DOM.intersection(land).difference(par_u)
    space = space.buffer(-0.4).buffer(0.4)
    wide = space.buffer(-5.5).buffer(5.6)
    narrow = space.difference(wide).buffer(4).intersection(space.buffer(-1.2))
    road = shapely.unary_union([wide.buffer(-3.0), narrow])
    pts = sample_lines([g for g, t in ways if t.get("highway") in DRIVE and t.get("tunnel") != "yes"], 4.0)
    keep = []
    for p in parts(road):
        # a stretch of road needs a real street in it
        shapely.prepare(p)
        if shapely.contains_xy(p, *pts.T).sum() * 4.0 > 0.25 * p.length / 2:
            keep.append(p)
    return shapely.unary_union(keep)


def freeways(ways):
    """Freeways and ramps where they run on the ground: the lanes and shoulders as one shape."""
    out = []
    for g, t in ways:
        if t.get("highway") not in ("motorway", "motorway_link") or t.get("bridge", "no") != "no" or t.get("tunnel") == "yes":
            continue
        try:
            n = int(t.get("lanes", ""))
        except ValueError:
            n = 4 if t["highway"] == "motorway" else 1
        out.append(g.buffer(n * 3.65 / 2 + (2.6 if t["highway"] == "motorway" else 1.9), cap_style="flat", quad_segs=3))
    u = shapely.unary_union(out).buffer(3.0, join_style="mitre", mitre_limit=2).buffer(-3.0, join_style="mitre", mitre_limit=2)
    return u.buffer(-0.5).buffer(0.5, quad_segs=2).simplify(0.12)


def classify(faces, land, isl, par_u):
    from ground_surface import rasterize

    ids = rasterize(faces, np.int32, list(range(1, len(faces) + 1)))
    par = rasterize(parts(par_u)) > 0
    n = np.bincount(ids.ravel(), minlength=len(faces) + 1)[1:]
    npar = np.bincount(ids[par], minlength=len(faces) + 1)[1:]
    cl = [g for g, t in centerlines() if t["layer"] in ("STREETS", "PRIVATE")]
    osm = [g for g, t in load_osm()[0] if t.get("highway") in DRIVE and t.get("tunnel") != "yes" and t.get("bridge") != "yes"]
    pts = np.concatenate([sample_lines(cl, 2.0), sample_lines(osm, 2.0)])
    st = shapely.STRtree(faces)
    hit = st.query(shapely.points(pts), predicate="within")[1]
    cen = np.bincount(hit, minlength=len(faces)) * 2.0
    rep = shapely.point_on_surface(np.array(faces, dtype=object))
    shapely.prepare(land)
    dry = shapely.contains_properly(land, rep)
    shapely.prepare(par_u)
    rep_par = shapely.contains_properly(par_u, rep)
    isl_near = shapely.unary_union(shapely.buffer(np.array(isl, dtype=object), 0.1, quad_segs=1))
    lab = []
    for k, f in enumerate(faces):
        a, ex = f.area, f.exterior
        pc = npar[k] / n[k] if n[k] > 20 else float(rep_par[k])
        if not dry[k]:
            lab.append("water")
        elif a < 5000 and ex.intersection(isl_near).length > 0.7 * ex.length:
            lab.append("island")
        elif pc > 0.3:
            lab.append("block")
        elif cen[k] > 0.3 * f.length or (cen[k] > 15 and a > 3000 and pc < 0.05):
            lab.append("road")
        elif a > 40 or pc > 0.02:
            lab.append("block")
        else:
            lab.append("island" if 2 * a / f.length > 0.3 else "sliver")
    for (x, z), c in FORCE:
        for k in st.query(Point(x, z), predicate="intersects"):
            if faces[k].area > 2e5:
                print(f"WARNING: ({x}, {z}) lies in an open face, not relabelled")
            else:
                lab[k] = c
    return lab


def build():
    ways, areas = load_osm()
    land = land_polygon(ways)
    cur = curbs()
    ring_lines = [g for g, t in cur]
    isl = [g for g, t in cur if t["layer"] == "ISLANDS"]
    par_u = shapely.unary_union([g for g, _ in parcels()]).buffer(0.3, join_style="mitre").buffer(-0.3, join_style="mitre")

    ls, n1 = close_ends([shapely.intersection(g, DOM) for g in ring_lines], [0.5, 2, 6, 12, 20], 3.0)
    ls = parts(union_lines(ls + snap_patches(ls)), "LineString")
    true_near = shapely.unary_union(shapely.buffer(shapely.simplify(np.array(ring_lines, dtype=object), 0.3), 4.5, quad_segs=2))
    fb = fallback_road(par_u, land, ways)
    fb_lines = [p for p in parts(shapely.line_merge(shapely.unary_union(
        [r.simplify(0.1).boundary for r in parts(fb)]).difference(true_near)), "LineString") if p.length > 8]
    # drop fallback lines inside blocks that are already closed
    faces0 = [f for f in parts(shapely.polygonize(ls))]
    inner = np.array([shapely.Polygon(f.exterior).buffer(-1.0) for f in faces0 if f.area > 30], dtype=object)
    st, keep = shapely.STRtree(inner), []
    for p in fb_lines:
        for i in st.query(p, predicate="intersects"):
            p = p.difference(inner[i])
        keep += [q for q in parts(p, "LineString") if q.length > 8]
    fb_lines = keep
    pn = shapely.unary_union([LineString(p) for p in PATCHES]).buffer(16)
    # a kerb cannot cross the axis of a big street
    axes = shapely.unary_union([g for g, t in ways if t.get("highway") in ("primary", "secondary", "trunk") and t.get("tunnel") != "yes"
                                and t.get("bridge") != "yes"])
    hits = [q for p in fb_lines for q in shapely.get_parts(p.intersection(axes)) if q.geom_type == "Point"]
    pn = shapely.unary_union([pn] + [q.buffer(9) for q in hits])
    fb_lines = [q for p in fb_lines for q in parts(p.difference(pn), "LineString") if q.length > 8]
    ls2, n2 = close_ends(ls + fb_lines, [6, 9], 9.0)
    fw = freeways(ways).intersection(DOM)
    # kerbs end where a freeway begins; a little inside it, so that the lines surely cross and the rings stay closed
    fwi = fw.buffer(-0.06)
    ls2 = [q for p in ls2 for q in parts(p.difference(fwi), "LineString")] + parts(fw.boundary, "LineString") \
        + [shapely.LinearRing(p) for p in SOLID]
    ls2 = parts(union_lines(ls2 + [DOM.exterior] + parts(land.boundary.intersection(DOM), "LineString")), "LineString")
    faces = [f for f in parts(shapely.polygonize(ls2))]
    print(f"curbs: {len(ring_lines)} lines, {n1} joins, {len(fb_lines)} fallback lines, {n2} joins, {len(faces)} faces")

    lab = classify(faces, land, isl, par_u)
    shapely.prepare(fw)
    on = shapely.contains(fw, shapely.point_on_surface(np.array(faces, dtype=object)))
    lab = ["road" if o and l != "water" else l for l, o in zip(lab, on)]
    out = dict(faces=faces, label=np.array(lab), land=land, fb=fb, fb_lines=fb_lines, lines=ls2, loose=loose_ends(union_lines(ls2))[1])
    pickle.dump(out, open(WORK / "ground_faces.pkl", "wb"))
    return out


if __name__ == "__main__":
    build()
