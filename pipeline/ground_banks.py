"""Ground inside the kerb lines that nobody drives or walks on: the step between two carriageways at different heights, the slope beside a road
in the hills, the bank behind a sidewalk.

The kerb survey only knows streets and blocks, so all of that would be asphalt or slabs, bent by the fit of the street into a ramp. The terrain
says better: where it climbs by more than STEEP no street was ever built.

  strips(road, solid, water, islands)   called by ground_classes.py: (areas in the road: they become islands of planted ground, areas in the blocks, other islands)
  sides(cls)                   called by ground_surface.py: which cells lie above and which below a bank, so that each street is fitted by itself
  shelf(street, side)          the planted ground's own height where the step is too steep for soil: level behind a retaining wall
"""
from __future__ import annotations

import pickle

import numpy as np
import shapely
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt, find_objects, gaussian_filter, grey_erosion, label

from common import CORE, WORK
from heightfield import NX, NZ, X0, Z0

STEEP = 0.42                   # no street climbs like this (Filbert Street does 0.315)
LEAST = 0.8                    # metres that a step has at least
EDGE = 1.2                     # the survey's grid blurs a wall's foot and top by about this
NARROW = 2.9                   # an island is as wide as this: on a grid of 1 m the two streets' edges would bend otherwise
LANE = 2.4                     # half of what a driven line keeps clear
WALK = 1.6                     # and the sidewalk
REACH = 14.0                   # how far one level stays out of the other one's fit: more than the fit's own reach
SOIL = 0.65                    # soil lies no steeper than this between two streets; the rest of the step is a wall
WALL = 0.45                    # nor is a lower wall built
DRIVEN = {"primary", "secondary", "tertiary", "unclassified", "residential", "primary_link", "secondary_link", "tertiary_link", "motorway_link",
          "motorway", "trunk", "trunk_link", "busway"}
SLOW = {"service", "living_street", "pedestrian", "footway", "cycleway"}


def outline(m, soft=0.8):
    """The mask's cells as smooth polygons."""
    from contourpy import FillType, contour_generator

    k, i = np.nonzero(m)
    if not len(k):
        return []
    a, b = np.s_[max(k.min() - 4, 0):k.max() + 5], np.s_[max(i.min() - 4, 0):i.max() + 5]
    z = gaussian_filter(m[a, b].astype(float), soft)
    x, y = np.arange(z.shape[1]) + b.start + X0, np.arange(z.shape[0]) + a.start + Z0
    pts, off = contour_generator(x, y, z, fill_type=FillType.OuterOffset).filled(0.45, 9.0)
    out = []
    for p, o in zip(pts, off):
        r = [p[u:v] for u, v in zip(o[:-1], o[1:])]
        g = shapely.make_valid(shapely.Polygon(r[0], r[1:])).simplify(0.12)
        out += [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 1]
    return out


def survey(cls):
    import ground_wells
    from ground_surface import fill_shafts

    return gaussian_filter(np.asarray(fill_shafts(ground_wells.shut(np.load(WORK / "ground_h.npy")), cls), np.float32), 0.8)


def steep(h):
    a, b = np.gradient(h)
    return np.hypot(a, b)


def places(m, h, least):
    """The connected pieces of a mask with an area of `least` at least and a step in them."""
    lab, _ = label(m, np.ones((3, 3)))
    for q, sl in enumerate(find_objects(lab), 1):
        w = lab[sl] == q
        if w.sum() < least:
            continue
        v = h[sl][w]
        if np.percentile(v, 95) - np.percentile(v, 5) >= LEAST:
            yield sl, w


def clear(kinds=DRIVEN | SLOW):
    """What the lines on the map keep free of banks: the lanes, as long as they climb like a street themselves."""
    from ground_osm import load

    h = gaussian_filter(np.load(WORK / "ground_h.npy"), 1.5)
    out = []
    for g, t in load()[0]:
        kind = t.get("highway")
        if kind not in kinds or t.get("bridge", "no") != "no" or t.get("tunnel", "no") != "no" or g.length < 4:
            continue
        p = shapely.get_coordinates(shapely.line_interpolate_point(g, np.arange(0, g.length + 0.5, 1.0)))
        k, i = np.clip(np.rint(p[:, 1] - Z0).astype(int), 0, NZ - 1), np.clip(np.rint(p[:, 0] - X0).astype(int), 0, NX - 1)
        y = h[k, i]
        up = np.abs(y[np.minimum(np.arange(len(p)) + 2, len(p) - 1)] - y[np.maximum(np.arange(len(p)) - 2, 0)]) / 4
        on = np.r_[0, (up < 0.36).astype(int), 0]
        for a, b in zip(np.flatnonzero(np.diff(on) > 0), np.flatnonzero(np.diff(on) < 0)):
            if b - a >= 4:
                out.append(shapely.LineString(p[a:b]).buffer(LANE if kind in DRIVEN else 1.3, cap_style="flat"))
    return shapely.union_all(out)


def pieces(g, kind="Polygon"):
    return [q for q in shapely.get_parts(shapely.get_parts(g)) if q.geom_type == kind and not q.is_empty]   # twice: a collection may hold several


def strips(road, solid, water, islands):
    """road, solid, water, islands: the kerb survey's areas. Returns three lists of polygons: banks in the road, those in the blocks outside of the
    lots, and the islands that are left."""
    import ground_decks
    import ground_levels as gl
    from ground_curbs import buildings, parcels
    from ground_surface import rasterize

    r = rasterize(pieces(road)) > 0
    lots, bld = rasterize([g for g, _ in parcels()]) > 0, rasterize([g for g, _ in buildings()]) > 0
    s = (rasterize(pieces(solid)) > 0)
    walk = s & ~lots & ~bld
    h = survey(np.where(r, 1, np.where(walk, 2, 0)).astype(np.uint8))
    # nothing beside the water, where the survey falls off quays, nor beside bridges and places in ground_levels.py
    sea = rasterize(pieces(water)) > 0
    free = distance_transform_edt(~sea) > 5
    free &= rasterize([gl.zones_union().buffer(12)] + pieces(ground_decks.footprint().buffer(3))) == 0
    core = np.zeros(r.shape, bool)
    core[int(CORE[1] - Z0):int(CORE[3] - Z0) + 1, int(CORE[0] - X0):int(CORE[2] - X0) + 1] = True
    hot = (steep(h) > STEEP) & free & core
    lanes = clear()
    shapely.prepare(lanes)
    street = []
    for sl, w in places(binary_closing(hot & (r | walk), np.ones((3, 3))) & r, h, 12):
        big = np.zeros(tuple(q.stop - q.start + 12 for q in sl), bool)
        big[6:-6, 6:-6] = w
        big = distance_transform_edt(~big) <= EDGE
        for g in outline_at(big, sl[0].start - 6, sl[1].start - 6):
            street.append(g)
    # a narrow one along a kerb is the blurred foot or top of a wall behind it
    edge = shapely.union_all([solid, water]).buffer(0.8)
    shapely.prepare(edge)
    street = [g for q in street for g in pieces(q.intersection(road)) if not (width(g) < 2.4 and g.intersection(edge).area > 0.3 * g.area or
                                                                             width(g) < 3.5 and one_level(g, h, r) and g.boundary.intersection(edge).length > 0.35 * g.length)]
    street = shapely.union_all([widened(g) for g in street])
    street = street.intersection(road).difference(lanes)
    # what is left between a bank and the block behind it, or another bank, is no road either if no car gets through
    rest = road.difference(street)
    near = street.buffer(6)
    thin = rest.intersection(near)
    thin = thin.difference(thin.buffer(-1.3).buffer(1.35)).difference(lanes)
    take = [g for g in pieces(thin) if g.area > 0.05 and g.distance(street) < 0.02 and g.area < 60]
    street = shapely.union_all([street] + [g.buffer(0.02, join_style="mitre") for g in take]).intersection(road)
    street = street.buffer(-0.6).buffer(0.6).buffer(0.4).buffer(-0.4)
    street = fair(street, 3.0, shapely.boundary(road)).buffer(-0.5).buffer(0.5).intersection(road)
    # an island that leans on a bank is a part of it: the step runs to the kerb of the lower street, and there its wall stands
    near = street.buffer(0.4)
    shapely.prepare(near)
    lean = [near.intersects(g) and g.area < 900 and width(g) < 7 and g.boundary.intersection(near).length > 0.25 * g.length for g in islands]
    print(f"banks: {sum(lean)} islands lean on one")
    street = shapely.union_all([street] + [g for g, l in zip(islands, lean) if l])
    islands = [g for g, l in zip(islands, lean) if not l]
    street = street.union(street.buffer(0.45, join_style="mitre").buffer(-0.45, join_style="mitre").difference(lanes)).difference(shapely.union_all([solid, water] + islands))
    # a piece of road that they cut off from all others
    free = road.difference(street)
    drive = clear(DRIVEN)
    kept = [g for g in pieces(free.buffer(-1.3)) if g.area > 400 or g.distance(street) > 1.4 or g.intersection(drive).area > 0.25 * g.area]
    cut = [g for g in pieces(free.difference(shapely.union_all([g.buffer(1.4) for g in kept] + [drive]))) if g.area < 500 and g.distance(street) < 0.05]
    print(f"banks: {sum(g.area > 3 for g in cut)} cut off pieces of road, {sum(g.area for g in cut):.0f} m2")
    street = shapely.union_all([street] + [g.buffer(0.05, join_style="mitre") for g in cut]).buffer(0.3).buffer(-0.6).buffer(0.3)
    street = street.difference(shapely.union_all([solid, water] + islands))
    street = [g for g in pieces(street) if g.area > 14]
    # behind the sidewalk
    d = distance_transform_edt(~r)
    m = hot & walk & (d > WALK)
    m = binary_opening(m | (s & ~walk & binary_dilation(m, iterations=2)), np.ones((2, 2))) & m
    back = []
    for sl, w in places(m, h, 10):
        big = np.zeros(tuple(q.stop - q.start + 8 for q in sl), bool)
        big[4:-4, 4:-4] = w
        big = distance_transform_edt(~big) <= 1.0
        back += outline_at(big, sl[0].start - 4, sl[1].start - 4)
    back = shapely.union_all(back).difference(road.buffer(WALK))
    # a ribbon of slabs between the bank and the lots leads nowhere
    own = shapely.union_all([g for g, _ in parcels()])
    left = solid.difference(shapely.union_all([own, back, road.buffer(WALK + 0.2)])).intersection(back.buffer(3))
    left = left.difference(left.buffer(-0.7).buffer(0.75))
    back = shapely.union_all([back] + [g.buffer(0.02) for g in pieces(left) if g.distance(back) < 0.03 and g.area < 40]).buffer(-0.3).buffer(0.3)
    back = fair(back, 1.5, most=0.8).difference(road.buffer(WALK))
    back = [g for g in pieces(back) if g.area > 8]
    print(f"banks: {len(street)} in streets, {sum(g.area for g in street):.0f} m2; {len(back)} behind sidewalks, {sum(g.area for g in back):.0f} m2")
    return street, back, islands


def outline_at(m, k0, i0):
    return [shapely.transform(g, lambda c: c + [i0, k0]) for g in outline(m)]


def fair(g, soft, fixed=None, most=1.3):
    """Long even lines instead of the grid's waves: each outline smoothed along itself, except where it follows `fixed`."""
    from scipy.ndimage import gaussian_filter1d

    def ring(c):
        l = shapely.LinearRing(c)
        n = int(l.length / 0.75)
        if n < 16:
            return c
        p = shapely.get_coordinates(shapely.line_interpolate_point(l, np.arange(n) * l.length / n))
        w = np.ones(n)
        if fixed is not None:
            w = np.clip((shapely.distance(shapely.points(p), fixed) - 0.1) / 0.5, 0, 1)
            w = gaussian_filter1d(np.minimum.reduce([np.roll(w, q) for q in range(-3, 4)]), 1.5, mode="wrap") * w
        d = gaussian_filter1d(p, soft / 0.75, axis=0, mode="wrap") - p
        l = np.hypot(*d.T)[:, None]
        d *= np.minimum(1, most / np.maximum(l, 1e-9)) * w[:, None]
        q = p + d
        return q if fixed is not None else gaussian_filter1d(q, 1.0, axis=0, mode="wrap")

    out = []
    for p in pieces(g):
        q = shapely.make_valid(shapely.Polygon(ring(shapely.get_coordinates(p.exterior)), [ring(shapely.get_coordinates(h)) for h in p.interiors])).simplify(0.04)
        out += pieces(q)
    return shapely.union_all(out)


def width(g):
    return 2 * g.area / max(g.length, 1e-6)


def one_level(g, h, r):
    """Is the road beside it on the same level all round, as beside a wall that holds the street itself?"""
    a, b, c, d = g.buffer(5).bounds
    w = np.s_[int(b - Z0):int(d - Z0) + 2, int(a - X0):int(c - X0) + 2]
    k, i = np.mgrid[w]
    e = shapely.distance(g, shapely.points(i + X0, k + Z0))
    on, by = h[w][e < 0.5], h[w][(e > 0.7) & (e < 4) & r[w]]
    if len(by) < 6 or not len(on):
        return True
    up = (by > (np.percentile(on, 5) + np.percentile(on, 95)) / 2).mean()
    return up > 0.9 or up < 0.1


def widened(g):
    """A step between two streets needs some room."""
    w = width(g)
    return g.buffer((NARROW - w) / 2, quad_segs=4) if w < NARROW else g


# ---- heights -------------------------------------------------------------------------------------------------------

def disk(r):
    k, i = np.mgrid[-r:r + 1, -r:r + 1]
    return k * k + i * i <= r * r + 1


def load():
    from ground_surface import rasterize

    P = [g for g in pickle.load(open(WORK / "surfaces.pkl", "rb")).get("banks", [])]
    return rasterize(P) > 0 if P else np.zeros((NZ, NX), bool)


def sides(cls, h):
    """1: above the nearest bank, 2: below it, 0: neither, or too far away."""
    m = load()
    out = np.zeros(m.shape, np.uint8)
    if not m.any():
        return out
    d, near = distance_transform_edt(~m, return_indices=True)
    hard = (cls >= 1) & (cls <= 3) & ~m & (d <= REACH)
    # which way is up, averaged along the bank
    a, b = np.gradient(gaussian_filter(np.asarray(h, np.float32), 1.2))
    w = gaussian_filter(m.astype(np.float32), 2.5) + 1e-6
    a, b = gaussian_filter(a * m, 2.5) / w, gaussian_filter(b * m, 2.5) / w
    k, i = np.nonzero(hard)
    q, j = near[0][k, i], near[1][k, i]
    v = ((k - q) * a[q, j] + (i - j) * b[q, j]) / np.maximum(np.hypot(a[q, j], b[q, j]) * d[k, i], 1e-6)
    out[k, i] = np.where(v > 0.3, 1, np.where(v < -0.3, 2, 0))
    return out


def shelf(street, side):
    """Road level of the planted ground between two streets where a wall holds it, NaN elsewhere. A trench has its floor as low as the survey finds it in
    the middle, up to its walls."""
    m = load()
    h = np.load(WORK / "ground_h_in.npy", mmap_mode="r")
    F = np.full(street.shape, np.nan, np.float32)
    lab, _ = label(m, np.ones((3, 3)))
    R = 16
    for q, sl in enumerate(find_objects(lab), 1):
        w = np.s_[max(sl[0].start - R, 0):sl[0].stop + R, max(sl[1].start - R, 0):sl[1].stop + R]
        on, sd, y = lab[w] == q, side[w], street[w]
        rim = ~on & (distance_transform_edt(~on) <= 2)
        if (sd[rim] == 1).mean() > 0.7 and not (sd[rim] == 2).any():
            f = np.array(h[w], float) - 0.15
            f = gaussian_filter(np.where(on, grey_erosion(f, footprint=disk(5)), f), 0.7)
            iu = distance_transform_edt(sd != 1, return_indices=True)[1]
            ok = on & (y[iu[0], iu[1]] - f > WALL)
            F[w][ok] = f[ok]
            continue
        if not (sd == 1).any() or not (sd == 2).any():
            continue
        (du, iu), (dl, il) = (distance_transform_edt(sd != s, return_indices=True) for s in (1, 2))
        k, i = np.nonzero(on)
        u, l = y[iu[0][k, i], iu[1][k, i]], y[il[0][k, i], il[1][k, i]]
        a, b = dl[k, i], du[k, i]
        ok = (a < REACH) & (b < REACH) & (u - l > WALL)
        if not ok.any():
            continue
        wide = np.maximum(a + b - 1, 1.0)
        rise = np.where(wide < 3.4, 0.0, np.minimum(u - l, SOIL * (wide - 1.0)))
        wall = u - l - rise
        x = np.clip((a - 0.8) / np.maximum(wide - 1.0, 1), 0, 1)
        v = l + wall + rise * x * x * (3 - 2 * x)
        ok &= wall >= WALL
        F[w][k[ok], i[ok]] = v[ok]
    print(f"banks: {np.isfinite(F).sum()} of {m.sum()} m2 held by a wall")
    return F
