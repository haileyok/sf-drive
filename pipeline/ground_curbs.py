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
from shapely.geometry import LineString, Point, Polygon, box

from common import CORE, RAW, WORK, geom_to_xz
from ground_io import put
from ground_osm import load as load_osm

PAD = 150.0
PARK = 2e4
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


# Raised paving that neither the kerb map nor OSM knows, drawn on the aerial.
ISLANDS = [
    # the promenade in front of the Ferry Building, up to the bike path's edge
    [(1839.0, 2046.0), (1853.0, 2026.0), (1872.5, 2001.0), (1880.0, 1990.0), (1888.5, 1979.0), (1893.6, 1972.6), (1910.4, 1952.0),
     (1929.3, 1927.6), (1935.5, 1916.0), (1955.5, 1887.5), (1963.0, 1880.5), (1979.3, 1860.0), (2001.0, 1834.0), (2004.0, 1828.0),
     (2016.0, 1813.0), (2024.6, 1805.0), (2042.6, 1784.0), (2058.0, 1765.0), (2068.0, 1749.5), (2087.0, 1729.5), (2093.5, 1721.5),
     (2125.0, 1750.0), (2090.0, 1800.0), (1960.0, 1960.0), (1870.0, 2060.0)],
    # the tram tracks in the middle of the Embarcadero: south-east of the plaza up to Mission Street, and on to Howard Street
    [(1992.0, 1793.0), (2000.0, 1794.0), (2007.0, 1796.5), (2013.5, 1800.0), (2017.5, 1795.0), (2026.5, 1784.5), (2035.0, 1774.0),
     (2043.5, 1763.5), (2053.0, 1752.0), (2057.0, 1745.5), (2050.0, 1741.0), (2043.5, 1741.0), (2022.0, 1764.5), (2003.0, 1783.0),
     (1994.0, 1789.0)],
    [(2067.5, 1717.0), (2072.0, 1722.5), (2078.0, 1726.0), (2087.0, 1714.5), (2104.5, 1695.3), (2122.0, 1675.5), (2142.0, 1654.5),
     (2160.0, 1636.5), (2169.0, 1628.5), (2178.0, 1617.0), (2186.0, 1607.5), (2183.0, 1598.0), (2161.0, 1620.0), (2145.0, 1635.0),
     (2128.6, 1651.5), (2115.7, 1663.0), (2095.7, 1681.5), (2082.0, 1696.0), (2075.0, 1705.0), (2069.0, 1711.0)],
    # the trees beside Embarcadero Plaza
    [(1833.0, 1975.0), (1839.0, 1971.0), (1846.0, 1962.0), (1850.5, 1949.0), (1854.5, 1935.5), (1858.5, 1927.0), (1862.0, 1919.5),
     (1866.0, 1912.0), (1870.5, 1904.0), (1874.5, 1895.5), (1879.0, 1888.5), (1884.0, 1881.5), (1892.0, 1873.0), (1906.0, 1859.0),
     (1880.0, 1860.0), (1855.0, 1885.0), (1840.0, 1920.0), (1830.0, 1960.0)],
]

# Faces that the rules below get wrong: a point inside, and what it is.
FORCE = [
    ((2262.0, -50.0), "block"),                                            # ballpark plaza, no parcel there
    ((2192.0, -828.0), "block"),                                           # Koret quad, Mission Bay
    ((700.0, 698.0), "block"),                                             # Hallidie Plaza
    ((-1492.0, 660.0), "road"), ((-1494.0, 671.0), "road"),                # Fillmore's bridge over Geary: see ground_levels.py
]


def cached(name, fn):
    f = WORK / f"ground_cache_{name}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    v = fn()
    put(f, v)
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


STREET = DRIVE | {"trunk_link", "motorway", "motorway_link"}


def axes_of(ways):
    """Centre lines that cars and buses use on the ground: (line, lanes, kind)."""
    out = []
    for g, t in ways:
        hw = t.get("highway")
        if hw not in STREET or t.get("tunnel", "no") != "no" or t.get("bridge", "no") != "no" or t.get("layer", "0").startswith("-") \
                or t.get("access") == "private" and hw == "service":
            continue
        try:
            n = int(t.get("lanes", ""))
        except ValueError:
            n = 1 if hw == "busway" or t.get("oneway") == "yes" and hw in ("residential", "living_street", "unclassified") else 2
        for p in parts(g.intersection(DOM), "LineString"):
            if p.length > 1:
                out.append((p, n, hw))
    return out


def report(road, ways, fw, par_u, say=True):
    """The two numbers that tell whether the road is right: private land in it, and streets that miss it (core only)."""
    core = box(*CORE)
    ax = axes_of(ways)
    lines = shapely.unary_union([g for g, _, _ in ax if g.intersects(core)]).intersection(core)
    lines = lines.difference(shapely.unary_union([Polygon(r).buffer(0.5) for r in ISLANDS + SOLID]))    # trams on the Embarcadero, the tunnel
    shapely.prepare(road)
    miss = [p for p in parts(shapely.line_merge(lines.difference(road.union(fw).buffer(0.3))), "LineString") if p.length > 6]
    on = par_u.intersection(road.intersection(core)).difference(fw)
    on = [p for p in parts(on.buffer(-1.5).buffer(1.5)) if p.area > 150]
    # land that has a street's axis in it is a street, whoever owns it
    st = shapely.STRtree([g for g, _, _ in ax])
    bad = []
    for p in on:
        ln = sum(ax[i][0].intersection(p).length for i in st.query(p, predicate="intersects"))
        if ln * 14 < p.area:
            bad.append(p)
    if say:
        print(f"CHECK parcel land in the road: {sum(p.area for p in bad):.0f} m2 in {len(bad)} pieces ({sum(p.area for p in on):.0f} m2 with streets on"
              f" parcels); streets outside the road: {sum(p.length for p in miss):.0f} m in {len(miss)} pieces of {lines.length / 1000:.0f} km")
        for p in sorted(bad, key=lambda p: -p.area)[:12]:
            print(f"   parcel in road {p.area:6.0f} m2 at ({p.representative_point().x:.0f}, {p.representative_point().y:.0f})")
        for p in sorted(miss, key=lambda p: -p.length)[:12]:
            c = p.interpolate(0.5, normalized=True)
            print(f"   street outside {p.length:6.0f} m at ({c.x:.0f}, {c.y:.0f})")
    return bad, miss


def strip(line, n, tree, lots, others):
    """Kerb to kerb along an axis: out to the lots on both sides less a sidewalk, but at least the lanes."""
    m = max(int(line.length / 4), 2)
    s = np.linspace(0, line.length, m + 1)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    nl = np.column_stack([-d[:, 1], d[:, 0]])
    least = n * 3.2 / 2
    off = []
    for side in (1, -1):
        a, b = p + nl * side * (least + 1.0), p + nl * side * 19.0
        rays = shapely.linestrings(np.stack([a, b], 1))
        dist = np.full(len(p), np.nan)
        i, j = tree.query(rays, predicate="intersects")
        for q, k in zip(i, j):
            h = rays[q].intersection(lots[k])
            if not h.is_empty:
                x = shapely.get_coordinates(h)
                v = np.hypot(*(x - p[q]).T).min()
                dist[q] = np.fmin(dist[q], v)
        w = np.nanmedian(dist) - 3.2 if np.isfinite(dist).mean() > 0.4 else least + 0.4
        # half way to the next axis of the same street
        near = others(LineString(p[1:-1] if len(p) > 3 else p), nl[len(p) // 2] * side)
        if near is not None:
            w = min(w, max(least, near - least - 0.4))
        off.append(float(np.clip(w, least, 10.5)))
    return Polygon(np.vstack([p + nl * off[0], (p - nl * off[1])[::-1]])).buffer(0)


def add_streets(faces, lab, ways, fw, land):
    """Streets that the kerb map does not know (Mission Bay, Octavia Boulevard, the bus lanes on Van Ness): carve them."""
    from shapely.ops import substring

    ax = axes_of(ways)
    road = shapely.unary_union([f for f, l in zip(faces, lab) if l == "road"]).union(fw)
    lots = [l for g, _ in parcels() for l in parts(shapely.segmentize(g.boundary, 40.0), "LineString")]
    # short pieces make the ray casting local
    cut = [LineString(c[k:k + 8]) for l in lots for c in [np.asarray(l.coords)] for k in range(0, len(c) - 1, 7)]
    tree, atree = shapely.STRtree(cut), shapely.STRtree([a[0] for a in ax])
    rb = road.buffer(0.3)
    shapely.prepare(rb)
    out = []
    for q, (g, n, hw) in enumerate(ax):
        if rb.covers(g):
            continue

        def others(line, side):
            best, mid = None, np.array(line.interpolate(0.5, normalized=True).coords[0])
            for i in atree.query(LineString([mid, mid + side * 24]), predicate="intersects"):
                if i == q:
                    continue
                x = LineString([mid + side * 0.5, mid + side * 24]).intersection(ax[i][0])
                if x.is_empty:
                    continue
                v = np.hypot(*(shapely.get_coordinates(x) - mid).T).min()
                best = v if best is None else min(best, v)
            return best

        for p in parts(g.difference(rb), "LineString"):
            if p.length < 4:
                continue
            a, b = sorted((g.project(Point(p.coords[0])), g.project(Point(p.coords[-1]))))
            line = substring(g, max(a - 2.5, 0), min(b + 2.5, g.length))
            if line.length > 1:
                out.append(strip(line, n, tree, cut, others))
                # turns: the ends of consecutive pieces overlap in a disc
                for e in (line.coords[0], line.coords[-1]):
                    out.append(Point(e).buffer(n * 3.2 / 2, quad_segs=4))
    if not out:
        return faces, lab
    new = shapely.unary_union(out)
    lanes_ = shapely.unary_union([g.buffer(1.7, cap_style="flat") for g, _, _ in ax]).intersection(new)
    bst = [g for g, _ in buildings()]
    t = shapely.STRtree(bst)
    hit = t.query(new, predicate="intersects")
    new = new.difference(shapely.unary_union([bst[i] for i in hit]).buffer(0.5)).union(lanes_).intersection(land)
    # no medians thinner than 1.2 m, and round corners
    area = new.buffer(9)
    rest = area.difference(road.union(new))
    keep = []
    for p in parts(rest.buffer(-0.6, join_style="mitre").buffer(0.6, join_style="mitre")):
        r = p.buffer(-4.0).buffer(4.0, quad_segs=4)
        small = [c for c in parts(p.difference(r)) if c.area < 7 and c.intersects(new.buffer(0.05))]
        keep.append(p.difference(shapely.unary_union(small)) if small else p)
    new = area.intersection(new.buffer(4.5)).difference(shapely.unary_union(keep)).difference(road)
    new = shapely.unary_union([p for p in parts(new) if p.area > 2.0]).simplify(0.05)
    print(f"streets missing from the kerb map: {new.area:.0f} m2 added")
    return overlay(faces, lab, new, "road", only=("block", "island", "sliver"))


def open_space(areas, ways, road):
    """Plazas, lawns, beds and kerbed islands that OSM maps where the kerb map has only street. No car goes there."""
    out, land = [], []
    for g, t in areas:
        le, lu, na = t.get("leisure"), t.get("landuse"), t.get("natural")
        if not (t.get("highway") in ("pedestrian", "footway") or le in ("park", "garden", "playground", "dog_park")
                or lu in ("grass", "forest", "recreation_ground", "flowerbed") or na in ("wood", "scrub", "grassland")
                or t.get("place") == "square" or t.get("barrier") == "kerb") or t.get("building") \
                or t.get("bridge", "no") != "no" or t.get("tunnel", "no") != "no" or t.get("layer", "0") != "0" \
                or t.get("name") in ("Salesforce Park",) or not g.intersects(road):
            continue
        (land if g.area > 2000 and t.get("barrier") != "kerb" and "highway" not in t else out).append(g.buffer(0))
    side = [g.buffer(2.3, cap_style="flat") for g, t in ways if t.get("highway") == "service" and t.get("bridge", "no") == "no"
            and t.get("tunnel", "no") == "no" and t.get("service") not in ("parking_aisle", "driveway", "drive-through")]
    cars = shapely.unary_union([g.buffer(n * 1.6 + 0.3, cap_style="flat") for g, n, _ in axes_of(ways)] + side)
    u = shapely.unary_union(out).intersection(road).difference(cars)
    keep = [p for p in parts(u.buffer(-0.75).buffer(0.75, quad_segs=3)) if p.area > 12]
    # a park's outline runs over its roads: what it leaves of them beside the lanes is the road's own width
    u = shapely.unary_union(land).intersection(road).difference(cars)
    keep += [p for p in parts(u.buffer(-1.9).buffer(1.9, quad_segs=3)) if p.area > 25]
    print(f"open space that the kerb map has as street: {sum(p.area for p in keep):.0f} m2 in {len(keep)} pieces")
    return shapely.unary_union(keep).simplify(0.05)


def paper_streets(ways, road):
    """Street land without a street: stairs, alleys for walking, gardens. Tram and bike tracks stay road."""
    cars = [(g, t) for g, t in ways if (t.get("highway") in STREET or t.get("highway") in ("service", "track")) and t.get("tunnel", "no") == "no"]
    keep = [g.buffer(6) for g, t in ways if t.get("railway") in ("tram", "light_rail") or t.get("highway") == "cycleway"]
    far = road.difference(shapely.unary_union([g.buffer(13) for g, _ in cars])).intersection(box(*CORE))
    far = shapely.unary_union([p for p in parts(far.buffer(-1.5).buffer(1.5)) if p.area > 60])
    room = road.difference(shapely.unary_union([g.buffer(5.5 if t.get("highway") != "service" else 3.0, cap_style="flat") for g, t in cars] + keep))
    got = far.difference(shapely.unary_union(keep)).buffer(7, join_style="mitre", mitre_limit=2).intersection(room)
    got = [p for p in parts(got.buffer(-1.0).buffer(1.0, quad_segs=3)) if p.area > 60 and p.intersection(far).area > 40]
    print(f"street land without a street: {sum(p.area for p in got):.0f} m2 in {len(got)} pieces")
    return shapely.unary_union(got).simplify(0.05)


def piers(areas):
    """Piers one can walk or drive on: part of the land. Floating gates stay out."""
    return [g.buffer(0) for g, t in areas if t.get("man_made") == "pier" and g.area > 700 and g.intersects(DOM)
            and "Gate" not in t.get("name", "") and t.get("floating", "no") == "no"]


def overlay(faces, lab, g, name, only=None):
    """Give the part of the map under g another label."""
    F, L = [], []
    shapely.prepare(g)
    for f, l in zip(faces, lab):
        if l == name or l == "water" or only and l not in only or not g.intersects(f):
            F.append(f)
            L.append(l)
            continue
        i, d = f.intersection(g), f.difference(g)
        F += [p for p in parts(i) if p.area > 1e-3]
        L += [name] * (len(F) - len(L))
        F += [p for p in parts(d) if p.area > 1e-3]
        L += [l] * (len(F) - len(L))
    return F, L


def close_blocks(faces, lab, ways, fw, par_u):
    """Private land that is still road although no street runs there: its lots plus a sidewalk become a block."""
    road = shapely.unary_union([f for f, l in zip(faces, lab) if l == "road"])
    bad, _ = report(road, ways, fw, par_u, say=False)
    if not bad:
        return faces, lab
    lanes_ = shapely.unary_union([g.buffer(n * 1.6 + 0.5, cap_style="flat") for g, n, _ in axes_of(ways)] + [fw])
    g = shapely.unary_union(bad).buffer(3.0, join_style="mitre", mitre_limit=1.5).difference(lanes_)
    g = g.buffer(-1.0).buffer(1.0, quad_segs=3)
    print(f"blocks closed by their lots: {g.area:.0f} m2 in {len(parts(g))} pieces")
    return overlay(faces, lab, g, "block", only=("road",))


def build():
    ways, areas = load_osm()
    land = shapely.unary_union([land_polygon(ways)] + [p.intersection(DOM) for p in piers(areas)])
    land = shapely.make_valid(land.buffer(0.2, join_style="mitre").buffer(-0.2, join_style="mitre"))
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
    ls2 = [q for p in ls2 for q in parts(p.difference(fwi), "LineString")] + parts(fw.boundary, "LineString") 
    ls2 = parts(union_lines(ls2 + [DOM.exterior] + parts(land.boundary.intersection(DOM), "LineString")), "LineString")
    faces = [f for f in parts(shapely.polygonize(ls2))]
    print(f"curbs: {len(ring_lines)} lines, {n1} joins, {len(fb_lines)} fallback lines, {n2} joins, {len(faces)} faces")

    lab = classify(faces, land, isl, par_u)
    shapely.prepare(fw)
    on = shapely.contains(fw, shapely.point_on_surface(np.array(faces, dtype=object)))
    lab = ["road" if o and l != "water" else l for l, o in zip(lab, on)]
    faces, lab = add_streets(faces, lab, ways, fw, land)
    for ring in SOLID:
        faces, lab = overlay(faces, lab, Polygon(ring), "block")
    for ring in ISLANDS:
        faces, lab = overlay(faces, lab, Polygon(ring), "island", only=("road",))
    road = shapely.unary_union([f for f, l in zip(faces, lab) if l == "road"])
    more = open_space(areas, ways, road)
    # a whole park with paths, pitches and houses in it is a block, not an island of lawn
    big = shapely.unary_union([p for p in parts(more) if p.area > PARK])
    faces, lab = overlay(faces, lab, big, "block", only=("road",))
    faces, lab = overlay(faces, lab, more.difference(big), "island", only=("road",))
    faces, lab = overlay(faces, lab, paper_streets(ways, road.difference(more)), "island", only=("road",))
    faces, lab = close_blocks(faces, lab, ways, fw, par_u)
    report(shapely.unary_union([f for f, l in zip(faces, lab) if l == "road"]), ways, fw, par_u)
    out = dict(faces=faces, label=np.array(lab), land=land, fb=fb, fb_lines=fb_lines, lines=ls2, loose=loose_ends(union_lines(ls2))[1])
    put(WORK / "ground_faces.pkl", out)
    return out


if __name__ == "__main__":
    build()
