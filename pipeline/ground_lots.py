"""What the open ground of the plots is paved with. OpenStreetMap often draws a car park smaller than its plot: a plot that is mostly car park is asphalt as a
whole, and so is what runs on into the next plot without a fence, in front of a shop. Other yards that open on a street are asphalt where the city's land use
map has a workshop, a warehouse, a shop with ground around it or nothing at all, and concrete in slabs along the plot's borders where people live, study or have
their offices. The picture from the air can't tell the two apart (car parks 0.31, sidewalks 0.32), only that something is green.

  python ground_lots.py              # WORK/ground_lots.pkl
  from ground_lots import split, slabs

Nothing here moves the ground: only ground_mesh.py and ground_far.py ask. A slab's number for the shader (groundMaterial.ts, slabs()): direction in radians,
0 .. pi / 2, + 4 * size: 1 five feet, 2 ten, 3 thirteen, 4 sixteen feet. The number of asphalt: direction + 4 (lotWear()).
"""
from __future__ import annotations

import pickle

import numpy as np
import shapely

from common import CORE, WORK

SHARE = 0.4               # of a plot's open ground that has to be car park
WIDE = 2.5                # m from the edge to the middle of a yard that counts as one
LARGE = 120               # m2 from which on a yard for trucks and cars is asphalt
BAY = 5.5                 # m, how long a parked car's place is
STEEP = 0.28              # no one paves a slope like this
BANK = 25                 # degrees from which on a piece of a lot is a planted bank, never paving
BEDS = ("ivy", "weeds", "mulch", "meadow")
STRIP = 3.0               # m, what is narrower between public stairs and the next house is a bed as well


def lie(g):
    """Direction of most of the outline (0 .. pi / 2, corners being square) and how much of it agrees, 0 .. 1."""
    z = 0
    for r in [q for p in shapely.get_parts(g) for q in (p.exterior, *p.interiors)]:
        d = np.diff(np.asarray(r.coords), axis=0)
        z += (np.hypot(*d.T) * np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))).sum()
    return float(np.angle(z) / 4 % (np.pi / 2)), float(abs(z) / max(g.length, 1e-6))


def slabs(g, seed=0):
    """The number for a piece of concrete: small slabs on walks, larger ones on yards, none where nothing gives them a direction."""
    a, sure = lie(g)
    wide = 2 * g.area / max(g.length, 1e-6)
    if sure < (0.6 if wide < 4 else 0.12):
        return 0.0
    v = 1 if wide < 3.2 else 2 if wide < 7 else 2 + int(seed) * 2654435761 % 3
    return round(a, 3) + 4.0 * v


class Air:
    """The picture from the air on a grid of half metres to a metre: brightness and how green it is, as src/world/lawn.ts sees it."""

    def __init__(self):
        a = np.load(WORK / "aerial_core.npy", mmap_mode="r")
        n = max(int(round(a.shape[1] / (CORE[2] - CORE[0]))), 1)
        h, w = a.shape[0] // n * n, a.shape[1] // n * n
        b = np.zeros((h // n, w // n, 3), np.float32)
        for i in range(n):
            for k in range(n):
                b += a[i:h:n, k:w:n]
        b = (b / n / n / 255) ** 2.2
        self.s = (CORE[2] - CORE[0]) / a.shape[1] * n
        self.lum = b @ np.array([0.3, 0.6, 0.1], np.float32)
        self.green = (2 * b[..., 1] - b[..., 0] - b[..., 2]) / np.maximum(b[..., 1], 0.02) * 2.2

    def of(self, g):
        """-> median brightness of what isn't green, share of green."""
        x0, z0, x1, z1 = g.bounds
        x, z = (v.ravel() for v in np.meshgrid(np.arange(x0, x1 + self.s, self.s), np.arange(z0, z1 + self.s, self.s)))
        q = shapely.contains_xy(g, x, z)
        i, k = ((x[q] - CORE[0]) / self.s).astype(int), ((z[q] - CORE[1]) / self.s).astype(int)
        ok = (i >= 0) & (k >= 0) & (i < self.lum.shape[1]) & (k < self.lum.shape[0])
        if not ok.any():
            return 0.2, 0.0
        l, e = self.lum[k[ok], i[ok]], self.green[k[ok], i[ok]] > 0.28
        return float(np.median(l[~e])) if (~e).any() else 0.2, float(e.mean())


def grown(X0, Z0, shape, road):
    """Where the shader draws a lawn on a lot, on the grid of one metre: lawnAt() in src/world/lawn.ts without its noise. It reads the coarse picture, and near
    the kerb it wants far more green than elsewhere: what looks green from the air is often drawn as paving."""
    from PIL import Image
    from scipy import ndimage as nd

    from common import OUT

    a = (np.asarray(Image.open(OUT / "aerial.jpg").convert("RGB"), np.float32)[::-1] / 255) ** 2.2
    g = (2 * a[..., 1] - a[..., 0] - a[..., 2]) / np.maximum(a[..., 1], 0.02) * 2.2
    px = (CORE[2] - CORE[0]) / a.shape[0]
    i, k = (((o + np.arange(n) - c) / px).astype(int) for o, n, c in ((Z0, shape[0], CORE[1]), (X0, shape[1], CORE[0])))
    ok = np.outer((i >= 0) & (i < a.shape[0]), (k >= 0) & (k < a.shape[1]))
    g = np.where(ok, g[np.clip(i, 0, a.shape[0] - 1)][:, np.clip(k, 0, a.shape[1] - 1)], 0)
    t = np.clip((6.3 - nd.distance_transform_edt(~road)) / 1.8, 0, 1)
    return g - 0.25 * t * t * (3 - 2 * t) > 0.325


def doors():
    """Ground in front of garages, gates and house doors, which has to stay clear: 2.5 m out and as wide as the opening."""
    import json

    out = []
    for d in json.loads((WORK / "doors.json").read_text()):
        _, kind, x, z, nx, nz, w = d[:7]
        w, out_ = max(float(w), 1.0) / 2 + 0.3, 6.0 if kind == "garage" else 2.5
        out.append(shapely.Polygon([(x - nz * a * w + nx * o, z + nx * a * w + nz * o) for a, o in ((-1, -0.3), (1, -0.3), (1, out_), (-1, out_))]))
    for l in json.loads((WORK / "lots.json").read_text()):
        if l.get("gate"):
            out.append(shapely.Point(l["gate"][:2]).buffer(4.0))
    return out


def growth(g, near, houses, years, shade, crown, at):
    """What grows on a bank: bare soil under trees, ivy where it is shady or the house is old, bark with shrubs beside newer houses, dry grass on open slopes."""
    k, i = at(g)
    if crown[k, i].mean() > 0.5:
        return "weeds"
    n = houses.query(g.buffer(9), predicate="intersects")
    if not len(n):
        return "meadow" if shade[k, i].mean() < 0.15 else "ivy"
    y = [years[a] for a in n if years[a] > 1800]
    if y and np.median(y) >= 1975:
        return "mulch"
    if shade[k, i].mean() > 0.0 or near:
        return "ivy"
    # sunny and old: by the place, the same for one plot
    h = int(abs(g.centroid.x) * 7 + abs(g.centroid.y) * 13) % 10
    return "ivy" if h < 3 else "weeds" if h < 6 else "mulch" if h < 8 else "meadow"


def banks(log=print):
    """[(polygon, what grows there (growth), 0 or 1 beside public stairs)]: the steep pieces of the lots, the narrow or steep strips beside public stairs, also where the
    map's footway is wider than the stairs, and sloping strips between a wall and the pavement. Left out is where the shader draws a lawn already."""
    from rasterio.features import shapes
    from rasterio.transform import Affine
    from scipy import ndimage as nd

    import ground_hand
    from ground_surface import rasterize
    from heightfield import X0, Z0

    F = pickle.load(open(WORK / "surfaces.pkl", "rb"))["faces"]
    H = list({g.wkb: g for a, _ in pickle.load(open(WORK / "ground_houses.pkl", "rb")).values() for g in a}.values())
    D = pickle.load(open(WORK / "ground_drops.pkl", "rb"))
    lot = (rasterize([f[2] for f in F if f[3] == "lot" and f[5] > -10]) > 0) & (rasterize(H) == 0)
    # the grid smears the step at a wall over the cells beside it: that is no bank
    wall = rasterize([shapely.LineString([w["a"], w["b"]]).buffer(1.1) for w in D["walls"]]) > 0
    h = np.load(WORK / "ground_h_lot.npy").astype(np.float32)
    gz, gx = np.gradient(h)
    slope = np.degrees(np.arctan(np.hypot(gx, gz)))
    way = rasterize([w["corridor"] for w in D["ways"]] + ground_hand.ways()) > 0
    house = rasterize(H) > 0
    open_ = lot | (rasterize([f[2] for f in F if f[3] == "path"]) > 0) & ~house
    by = (rasterize([w["corridor"].buffer(6) for w in D["ways"]]) > 0) & ~way & open_
    thin = by & ~nd.binary_opening(open_ & ~way, np.ones((int(STRIP), int(STRIP))))
    # between a wall and the pavement, eight metres from one to the other at the most, and no house whose door may open on it
    far = lambda q: nd.distance_transform_edt(~q)
    walk = rasterize([f[2] for f in F if f[3] in ("sidewalk", "brick")]) > 0
    apron = nd.binary_opening(lot & ~way & (far(wall) + far(walk) < 8) & (far(house) > 1.5), np.ones((2, 2)))
    # its slope over eleven metres of its own ground: a long strip may be flat at one end and a bank at the other
    a = apron.astype(np.float32)
    apron &= nd.uniform_filter(slope * a, 11) > 9 * np.maximum(nd.uniform_filter(a, 11), 1e-3)
    k, n = nd.label(nd.binary_opening(apron, np.ones((3, 3))))
    apron = np.isin(k, 1 + np.nonzero(np.bincount(k.ravel(), minlength=n + 1)[1:] >= 15)[0])
    m = nd.binary_opening(lot & ~way & ~wall & (slope > BANK), np.ones((2, 2)))
    m = nd.binary_closing(m, np.ones((3, 3))) & lot & ~way | thin | by & (slope > BANK) | apron
    free = rasterize(doors()) > 0
    log("in front of doors, garages and gates:", int((m & free).sum()), "m2 left as they are")
    m = nd.binary_opening(m & ~free, np.ones((2, 2))) | thin & ~free
    # it never rains under a freeway
    m &= ~nd.binary_dilation(np.isfinite(np.load(WORK / "deck.npy", mmap_mode="r")), iterations=2)
    # how far a slope turns away from the sun, which stands in the south: 1 = straight to the north. +z is north
    shade = np.where(slope > 8, -gz / np.maximum(np.hypot(gx, gz), 1e-6), 0)
    crown = np.load(WORK / "canopy.npy", mmap_mode="r") > 3
    R = [b for b in pickle.load(open(WORK / "bld_final.pkl", "rb")) if b.get("poly") is not None]
    houses, years = shapely.STRtree([b["poly"] for b in R]), np.array([b.get("year") or 0 for b in R])

    def at(g):
        x0, z0, x1, z1 = g.bounds
        x, z = (v.ravel() for v in np.meshgrid(np.arange(np.floor(x0), x1 + 1), np.arange(np.floor(z0), z1 + 1)))
        q = shapely.contains_xy(g, x, z)
        x, z = (x[q], z[q]) if q.any() else (np.array([g.centroid.x]), np.array([g.centroid.y]))
        return np.clip((z - Z0 + 0.5).astype(int), 0, m.shape[0] - 1), np.clip((x - X0 + 0.5).astype(int), 0, m.shape[1] - 1)

    lawn = grown(X0, Z0, m.shape, rasterize([f[2] for f in F if f[3] == "road"]) > 0)
    out, n = [], dict(ivy=0.0, weeds=0.0, mulch=0.0, meadow=0.0, green=0.0, small=0.0)
    log("steep or narrow", int(m.sum()), "m2, of these drawn as paving so far", int((m & ~lawn).sum()))
    part, _ = nd.label(m)
    size = np.maximum(np.bincount(part.ravel()), 1)
    share = np.bincount(part.ravel(), lawn.ravel()) / size
    for g, _ in shapes(m.astype(np.uint8), mask=m, connectivity=4, transform=Affine(1, 0, X0 - 0.5, 0, 1, Z0 - 0.5)):
        g = shapely.geometry.shape(g)
        near = by[int(g.representative_point().y - Z0 + 0.5), int(g.representative_point().x - X0 + 0.5)]
        if g.area < (3 if near else 8):
            n["small"] += g.area
            continue
        q = g.representative_point()
        if not near and share[part[int(q.y - Z0 + 0.5), int(q.x - X0 + 0.5)]] > 0.6:
            n["green"] += g.area
            continue
        # the staircase of the cells becomes a soft line; up to a house or a wall it may reach a little under it, the lot's own border cuts it
        g = g.simplify(0.75).buffer(0.9, quad_segs=3).buffer(-0.5, quad_segs=3).simplify(0.12)
        c = growth(g, near, houses, years, shade, crown, at)
        for q in shapely.get_parts(g):
            if q.geom_type == "Polygon" and q.area > 3:
                out.append((q, c, float(near)))
                n[c] += q.area
    log("between a wall and the pavement:", int(apron.sum()), "m2; beside public stairs:", int((thin | by & (slope > BANK)).sum()), "m2")
    log("banks", len(out), {k: round(v) for k, v in n.items()}, "m2")
    return out


def split(tiles):
    """Cuts the lots of {tile: [(polygon, class, side, block, ...)]} along the pieces' borders. -> (tree over the pieces of concrete, their numbers for the shader),
    the same for asphalt"""
    b = WORK / "ground_lot_banks.pkl"
    P = pickle.load(open(WORK / "ground_lots.pkl", "rb"))
    P = (pickle.load(open(b, "rb")) if b.exists() else []) + P
    tree, parts, look = shapely.STRtree([p for p, *_ in P]), [], []
    for ij, F in tiles.items():
        new = []
        for f in F:
            todo = [f[0]]
            for k in sorted(tree.query(f[0], predicate="intersects")) if f[1] == "path" or f[1] == "lot" and f[3] > -10 else ():     # the banks come first              # a front yard (ground_yards.py) stays one
                p, c, v = P[k]
                if f[1] == "path" and (c not in BEDS or v == 0):               # of the paths only what lies beside public stairs
                    continue
                rest = []
                for q in todo:
                    a = q.intersection(p).area
                    if a < 0.3:
                        rest.append(q)
                        continue
                    whole = a > 0.97 * q.area or q.area - a < 0.3
                    for g, into in ((q, True),) if whole else ((q.intersection(p), True), (q.difference(p), False)):
                        for g in shapely.get_parts(shapely.get_parts(g)):
                            if g.geom_type != "Polygon" or g.area < 1e-4:
                                continue
                            if not into:
                                rest.append(g)
                                continue
                            new.append((g, c, *f[2:]))
                            if c == "lot":
                                parts.append(g)
                                look.append(v)
                todo = rest
            new += [(q, *f[1:]) for q in todo]
        tiles[ij] = new
    park = [(p, v) for p, c, v in P if c == "parking"]
    return (shapely.STRtree(parts), np.array(look)), (shapely.STRtree([p for p, _ in park]), np.array([v for _, v in park]))


def uses():
    """The city's land use map: tree over its plots and for each what the yard is for: 0 people, 1 trucks and cars, 2 a car park."""
    from ground_curbs import _layer

    num = lambda p, k: float(p.get(k) or 0)
    G, kind = [], []
    for g, p in _layer("land_use", ("resunits", "retail", "pdr", "mips", "cie", "visitor", "med", "parking_lo", "open_space"), True):
        homes, shops, work = num(p, "resunits"), num(p, "retail"), num(p, "pdr")
        rest = sum(num(p, k) for k in ("mips", "cie", "visitor", "med"))
        G.append(g)
        k = 2 if p.get("parking_lo") and homes == 0 else 0 if homes or p.get("open_space") else 1 if work >= max(shops, rest) or shops > rest and shops < 1.5 * G[-1].area * 10.76 else 0
        kind.append(k)
    return shapely.STRtree(G), np.array(kind)


def steep(g):
    """Share of the ground that is steeper than anyone paves."""
    from heightfield import H

    x0, z0, x1, z1 = g.bounds
    x, z = (v.ravel() for v in np.meshgrid(np.arange(x0, x1 + 1.5, 1.5), np.arange(z0, z1 + 1.5, 1.5)))
    q = shapely.contains_xy(g, x, z)
    if q.sum() < 4:
        return 0.0
    x, z = x[q], z[q]
    return float((np.hypot(H.sample(x + 1, z) - H.sample(x - 1, z), H.sample(x, z + 1) - H.sample(x, z - 1)) / 2 > STEEP).mean())


def union(l):
    return shapely.union_all(np.array(l, dtype=object), grid_size=0.001) if len(l) else shapely.Polygon()


def pieces():
    """[(polygon of the plot, its open ground, m2 of car park beside it, number of the plot)], one per plot that has both or a wide yard."""
    from ground_curbs import parcels

    F = pickle.load(open(WORK / "surfaces.pkl", "rb"))["faces"]
    H = list({g.wkb: g for a, _ in pickle.load(open(WORK / "ground_houses.pkl", "rb")).values() for g in a}.values())
    of = lambda *c: [f[2] for f in F if f[3] in c]                                 # front yards too: a lot reaches the pavement through them
    lot, park, walk = of("lot"), of("parking"), of("sidewalk", "brick", "curbtop", "road")
    lt, pt, ht = (shapely.STRtree(v) for v in (lot, park, H))
    P = list({(round(g.area, 1), *np.round(g.bounds, 1)): g for g, _ in parcels() if g.area > 60}.values())
    rows = []
    for n, g in enumerate(P):
        k = lt.query(g, predicate="intersects")
        if not len(k):
            continue
        L = union([lot[i].intersection(g) for i in k])
        if L.area < 30:
            continue
        L = L.difference(union([H[i] for i in ht.query(L, predicate="intersects")]))
        A = sum(park[i].intersection(g).area for i in pt.query(g, predicate="intersects"))
        L = union([p for p in shapely.get_parts(L) if p.geom_type == "Polygon" and p.area > 2])
        if A > 30 or L.area > 30 and not L.buffer(-WIDE).is_empty:
            rows.append((g, L, A, n))
    return rows, park, walk


def plan(log=print):
    """[(polygon, "parking" or "lot", number for the shader)]"""
    rows, park, walk = pieces()
    log(len(rows), "plots with a car park or a wide yard")
    air, st, pt = Air(), shapely.STRtree(walk), shapely.STRtree(park)
    where, use = uses()
    grow = lambda q, g: q.buffer(0.6, join_style="mitre", mitre_limit=2).intersection(g.buffer(0.25, join_style="mitre", mitre_limit=2))
    touch = lambda q, tree, geo, r=0.35: sum(q.boundary.intersection(geo[i].buffer(r)).length for i in tree.query(q.buffer(r), predicate="intersects"))
    A, rest, n = [], [], dict(whole=0, bays=0, on=0, trucks=0, slabs=0, steep=0)
    for g, L, a, k in rows:
        u = where.query(g.representative_point(), predicate="intersects")
        u = int(use[u].max()) if len(u) else 0
        if u == 2 or a > 100 and a > SHARE * (a + L.area):
            A += [grow(q, g) for q in shapely.get_parts(L) if q.area < 40 or air.of(q)[1] < 0.6]
            n["whole"] += 1
            continue
        if a > 30:
            # only the way between the cars is on the map: they stand on both sides of it, as deep as a bay
            way = union([park[i].intersection(g) for i in pt.query(g, predicate="intersects")])
            way = way.buffer(-2.4, join_style="mitre").buffer(2.4 + BAY, join_style="mitre", mitre_limit=2)
            # a strip that is left between them and a wall belongs to them
            bays = L.intersection(way).buffer(0.9, join_style="mitre").buffer(-0.9, join_style="mitre").intersection(L)
            bays = [q for q in shapely.get_parts(bays) if q.geom_type == "Polygon" and q.area > 12 and air.of(q)[1] < 0.4 and steep(q) < 0.3]
            if bays:
                A += bays
                L = L.difference(union(bays))
                n["bays"] += 1
        rest += [(q, g, k, u) for q in shapely.get_parts(L) if q.geom_type == "Polygon" and q.area > 25]
    # what an open car park runs on into, twice: into the next plot, and from there
    for turn in range(2):
        seen, left = park + A, []
        tree = shapely.STRtree(seen)
        for q, g, k, u in rest:
            if u and q.buffer(-1.5).area > 8 and touch(q, tree, seen) > 5 and touch(q, st, walk) > 3 and air.of(q)[1] < 0.3 and steep(q) < 0.3:
                A.append(grow(q, g))
                n["on"] += 1
            else:
                left.append((q, g, k, u))
        rest = left
    B = []
    for q, g, k, u in left:
        if q.buffer(-WIDE).area < 15 or touch(q, st, walk) < 3 or air.of(q)[1] > 0.4:
            continue
        if steep(q) > 0.3:
            n["steep"] += 1
        elif u and q.area > LARGE and air.of(q)[1] < 0.25:
            A.append(grow(q, g))
            n["trucks"] += 1
        else:
            B.append((grow(q, g), slabs(q, k)))
            n["slabs"] += 1
    # with the car parks of the map, so that a whole one has one direction
    U = union(A + park)
    out = [(p, "parking", round(lie(p)[0], 3) + 4.0) for p in shapely.get_parts(U) if p.geom_type == "Polygon" and p.area > 1]
    for q, v in B:
        out += [(p, "lot", v) for p in shapely.get_parts(q.difference(U)) if p.geom_type == "Polygon" and p.area > 1]
    log("asphalt", n, round(union(A).area), "m2; concrete", round(sum(p.area for p, c, _ in out if c == "lot")), "m2")
    return out


if __name__ == "__main__":
    from ground_io import put

    put(WORK / "ground_lots.pkl", plan())
    put(WORK / "ground_lot_banks.pkl", banks())
