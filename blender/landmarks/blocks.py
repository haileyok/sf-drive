"""Modern blocks that are landmarks by their size and place more than by ornament: outlines and steps of roof from blocks_survey.py
(blocks_data.json), fronts from a few kinds that each script picks per side.

A script: `D = block("name")` gives the outline and levels in the model's frame (heading 0: X = -(x - centre), Y = -(z - centre), Z above
the lowest pavement); `S = D.site`; then `D.volume(B, ring, z0, z1, front)` for each mass, where `front(i, w, u0, u1, z0, z1, g)` fills
side i (a Wall from its corner i to i + 1, g the pavement under it) and returns nothing. The kinds of front:
curtain   glass hung in a grid of aluminium, spandrels at each floor, a hall or offices behind
stone     punched windows in a stone wall with a base, string courses and a cornice
panels    metal panels with sunk joints and ribbon windows
checker   granite laid in diamonds of two colours (Union Square's corner store)
store     the ground floor: shop glass between stone piers, a canopy, doors
roof      flat roof with a parapet, coping and boxes of plant
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

DATA = json.loads((Path(__file__).with_name("blocks_data.json")).read_text())
GLASS_HALL = Lobby("blocks_rooms_windows", (12.0, 9.0, 14.0), ("white", "granite"), .9, .5)
OFFICE = Hall("blocks_office_windows", (6.0, 4.0, 9.0), (60, 64, 62, 66), 1.5, .5, 13, (0, 1, 2, 3))
SPAN = lambda: plain("blocks_spandrel", "#ffffff", .25, .6)
GLASS = lambda: plain("blocks_canopyglass", "#ffffff", .05, 0, double=True)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
LAMP = lambda: plain("blocks_can_glow", "#f4efe2", .3, 0, "#fff1d6", 6.0)


class Block:
    def __init__(self, name):
        d = DATA[name]
        self.name, self.d = name, d
        self.cx, self.cz = d["centre"]
        self.base = min(d["ground"])
        self.site = Site(name, self.cx, self.cz, 0.0, self.base, "OpenStreetMap outline, lidar 2023 (blocks_survey.py)")
        self.ring = self.model(d["ring"])
        self.g = [v - self.base for v in d["ground"]]
        self.levels = [(l["z"] - self.base, [self.model(r) for r in l["rings"]]) for l in d["levels"]]

    def model(self, ring):
        """world ring -> model ring, counter-clockwise"""
        r = [(-(x - self.cx), -(z - self.cz)) for x, z in ring]
        a = sum(r[i][0] * r[(i + 1) % len(r)][1] - r[(i + 1) % len(r)][0] * r[i][1] for i in range(len(r)))
        return r if a > 0 else r[::-1]

    def ground(self, p):
        """the pavement at a point of the model: from the nearest corners of the outline"""
        d = [math.hypot(p[0] - q[0], p[1] - q[1]) + .5 for q in self.ring]
        gs = self.g if len(self.g) == len(self.ring) else [0.0] * len(self.ring)
        w = [1 / v ** 2 for v in d]
        return sum(a * b for a, b in zip(w, gs)) / sum(w)

    def masses(self, B, parts, front, top, core=None, core_tint=None):
        """parts: [(shapely polygon in the model, height of its roof, kind)]. Each side of a part gets a wall down to what is next to it: the street
        (down to the pavement, 25 cm into it) or a lower part (down to that one's roof); front(kind, w, z0, z1, street) draws it, top(kind, ring, z) the roof.
        Behind it all a closed body (core_body()), so that what is far off stays whole when its panes are gone."""
        from shapely.geometry import Point
        from shapely.geometry.polygon import orient
        out = Polygon(self.ring)

        def height(q):
            if not out.buffer(-.05).contains(Point(q)):
                return None
            hs = [z for P, z, _ in parts if P.contains(Point(q))]
            return max(hs) if hs else 0.0
        for P, z, kind in parts:
            r = list(orient(P, 1).exterior.coords)[:-1]
            for i in range(len(r)):
                a, b = r[i], r[(i + 1) % len(r)]
                if math.hypot(b[0] - a[0], b[1] - a[1]) < .25:
                    continue
                w = Wall(B, a, b)
                m = w.P(w.L / 2, 0, .3)
                h = height((m[0], m[1]))
                if h is None:
                    z0 = min(self.ground(a), self.ground(b), self.ground(w.P(w.L / 2, 0)[:2])) - .25
                    with B.paint(col("#8d8a84"), .03):
                        w.rect(0, w.L, z0 - 1.6, z0 + .02, M.smooth, .02)       # a plinth, should the street be lower than the survey's corners say
                elif h < z - .1:
                    z0 = h
                else:
                    continue
                front(kind, w, z0, z, h is None)
            top(kind, r, z)
        core = self.core if core is None else core
        if core:
            core_body(B, [(P, z) for P, z, _ in parts], core, core_tint or self.core_tint, hollow=self.hollow)

    hollow = None                       # (height, inset) of the core behind display windows
    core, core_tint = .65, None         # a script may set D.core = 0 (none) or another inset, D.core_tint the wall's colour


CORE = lambda: plain("lm_core", "#ffffff", .85, 0)
SHADE = raw("#59646f")          # glass in shade, linear (0.10, 0.13, 0.16)


def core_body(B, parts, inset=.65, tint=None, low=-.25, mat=None, hollow=None):
    """the closed body behind the fronts: a prism per setback, `inset` behind the outer face (30 cm behind the deepest glass), closed on top just under
    each roof. Near by nothing sees it; from 400 m on, when the panes are gone, it is what stays (lumps.ts makes far shapes coarse)"""
    from shapely.ops import unary_union
    from shapely.geometry.polygon import orient
    mat = mat or CORE()
    hs = sorted({round(z, 2) for _, z in parts})
    if hollow and hollow[0] < hs[0] - .5:                 # (height, inset): up to there further in, behind the boxes of the display windows (vitrines.py)
        hs = [hollow[0]] + hs
    below, usual = low, inset
    with B.paint(tint or SHADE, 0):
        for h in hs:
            inset = hollow[1] if hollow and h == hollow[0] else usual
            R = unary_union([P.buffer(.02, join_style=2) for P, z in parts if z >= h - .01])
            Q = R.buffer(-inset - .02, join_style=2).simplify(.15)
            top = h - .12
            for g in polys(Q, 2.0):
                g = orient(g, 1)
                rings = [list(g.exterior.coords)[:-1]] + [list(q.coords)[:-1] for q in g.interiors]
                for r in rings:
                    for i in range(len(r)):
                        a, b = r[i], r[(i + 1) % len(r)]
                        if math.hypot(b[0] - a[0], b[1] - a[1]) > .02:
                            Wall(B, a, b).rect(0, math.hypot(b[0] - a[0], b[1] - a[1]), below, top, mat)
                B.flat(rings, top, mat)
            below = top - .05


def block(name):
    return Block(name)


# ------------------------------------------------------------------ fronts
def floors(z0, z1, h):
    n = max(1, round((z1 - z0) / h))
    return [z0 + (z1 - z0) * k / n for k in range(n + 1)]


def curtain(B, w, u0, u1, z0, z1, mull=1.5, storey=4.5, tint=col("#b9bcbd"), hall=None, span=.9, deep=.22, glass_tint=None, sub=1):
    """glass in an aluminium grid; at each floor an opaque band `span` high, `sub` lites one over the other in a storey"""
    hall = hall or OFFICE
    n = max(1, round((u1 - u0) / mull))
    p = (u1 - u0) / n
    zs = floors(z0, z1, storey)
    t, B.tint = B.tint, (1, 1, 1)
    for a, b in zip(zs, zs[1:]):
        for j in range(n):
            q0, q1 = u0 + p * j, u0 + p * (j + 1)
            hall.pane(B, w, q0, q1, a + span, b, 0.0, (int(a), j // 4), (q0 + q1) / 2, a + span)
        with B.paint(glass_tint or raw("#3b4448"), 0):
            w.rect(u0, u1, a, a + span, SPAN(), 0.0)
    B.tint = t
    with B.paint(tint, 0):
        for j in range(n + 1):
            u = u0 + p * j
            w.slab(max(u0, u - .04), min(u1, u + .04), z0, z1, 0.0, deep, M.alu, "FLR")
        for z in zs:
            w.slab(u0, u1, z - .05, z + .05, 0.0, deep * .8, M.alu, "FTB")
        for a, b in zip(zs, zs[1:]):
            for k in range(1, sub):
                z = a + span + (b - a - span) * k / sub
                w.slab(u0, u1, z - .03, z + .03, 0.0, deep * .5, M.alu, "FTB")


def stone(B, w, u0, u1, z0, z1, bay=3.2, storey=3.9, win=(1.6, 2.2), mat=None, tint=col("#d8d1c2"), base=1.2, cornice=True, deep=.28, hall=None):
    """punched windows in a stone wall"""
    mat = mat or M.ashlar
    hall = hall or OFFICE
    n = max(1, round((u1 - u0) / bay))
    p = (u1 - u0) / n
    zs = floors(z0 + base, z1 - (1.2 if cornice else .4), storey)
    with B.paint(tint, .03):
        us = [u0]
        holes = []
        for j in range(n):
            c = u0 + p * (j + .5)
            us += [c - win[0] / 2, c + win[0] / 2]
        us.append(u1)
        zz = [z0]
        for a in zs[:-1]:
            m = a + (zs[1] - zs[0] - win[1]) * .55
            zz += [m, m + win[1]]
        zz.append(z1)
        for i in range(len(us) - 1):
            for k in range(len(zz) - 1):
                is_hole = i % 2 == 1 and k % 2 == 1
                if is_hole:
                    holes.append((us[i], us[i + 1], zz[k], zz[k + 1]))
                else:
                    w.rect(us[i], us[i + 1], zz[k], zz[k + 1], mat, 0.0)
        for a, b, c, d in holes:
            w.reveal(a, b, c, d, 0.0, -deep, mat)
    t, B.tint = B.tint, (1, 1, 1)
    for a, b, c, d in holes:
        hall.pane(B, w, a, b, c, d, -deep, (int(c), int(a // 6)), (a + b) / 2, c)
    B.tint = t
    with B.paint(col("#4a4c4c"), 0):
        for a, b, c, d in holes:
            w.slab(a, b, c - .02, c + .06, -deep, -deep + .08, M.metal, "FT")
            w.slab((a + b) / 2 - .03, (a + b) / 2 + .03, c, d, -deep, -deep + .05, M.metal, "FLR")
    with B.paint(tint, 0):
        w.slab(u0, u1, z0, z0 + base, 0.0, .08, M.granite, "FT")
        if cornice:
            w.slab(u0, u1, z1 - 1.2, z1 - .9, 0.0, .25, mat, "FTB")
            w.slab(u0, u1, z1 - .9, z1, 0.0, .45, mat, "FTB")


def panels(B, w, u0, u1, z0, z1, ribbons=(), du=3.0, dz=1.2, tint=col("#c4c6c6"), hall=None, pw=1.5, mat=None):
    """metal panels with open joints over a dark backing, ribbons of glass set back in the bands `ribbons` [(z0, z1)]"""
    hall = hall or OFFICE
    mat = mat or M.alu
    cuts = [z0] + [v for r in sorted(ribbons) for v in r if z0 < v < z1] + [z1]
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        band = any(abs(a - r[0]) < 1e-6 and abs(b - r[1]) < 1e-6 for r in ribbons)
        if not band:
            with B.paint(tint, .04):
                slabs(B, w, u0, u1, a, b, du, max(.6, min(dz, b - a)), mat, gap=.014, joint="#2a2c2d")
            continue
        t, B.tint = B.tint, (1, 1, 1)
        n = max(1, round((u1 - u0) / pw))
        p = (u1 - u0) / n
        for j in range(n):
            hall.pane(B, w, u0 + p * j, u0 + p * (j + 1), a, b, -.15, (int(a), j // 4), u0 + p * (j + .5), a)
        B.tint = t
        with B.paint(col("#3a3c3d"), 0):
            for j in range(n + 1):
                u = u0 + p * j
                w.slab(max(u0, u - .03), min(u1, u + .03), a, b, -.15, -.08, M.metal, "FLR")
        with B.paint(tint, 0):
            w.reveal(u0, u1, a, b, 0.0, -.15, mat, "TBLR")
            w.slab(u0, u1, a - .06, a, 0.0, .05, mat, "FTB")


def docks(B, w, u0, u1, z0, z1, every=16.0, tint=col("#a9a7a1")):
    """a service front: concrete, roll-up doors in deep recesses, a steel door beside each"""
    n = max(1, int((u1 - u0) / every))
    holes = []
    for j in range(n):
        c = u0 + (u1 - u0) * (j + .5) / n
        if u1 - u0 > 9:
            holes.append((c - 2.4, c + 2.4, z0 + .25, min(z1 - .5, z0 + 5.2), True))
            if c + 5.2 < u1:
                holes.append((c + 3.6, c + 4.6, z0 + .25, min(z1 - .5, z0 + 2.4), False))
    with B.paint(tint, .03):
        us = sorted({u0, u1, *[h[0] for h in holes], *[h[1] for h in holes]})
        for a, b in zip(us, us[1:]):
            h = next((h for h in holes if h[0] <= a and b <= h[1]), None)
            if h is None:
                w.rect(a, b, z0, z1, M.smooth, 0.0)
            else:
                w.rect(a, b, h[3], z1, M.smooth, 0.0)
                w.rect(a, b, z0, h[2], M.smooth, 0.0)
        for a, b, c, d, big in holes:
            w.reveal(a, b, c, d, 0.0, -.6 if big else -.15, M.smooth, "LRT")
    for a, b, c, d, big in holes:
        with B.paint(col("#7d8082") if big else col("#5a5f62"), .02):
            if big:
                k = max(1, round((d - c) / .15))
                for i in range(k):
                    e = c + (d - c) * i / k
                    w.rect(a, b, e, e + (d - c) / k * .82, M.metal, -.6)
                    w.rect(a, b, e + (d - c) / k * .82, e + (d - c) / k, M.metal, -.62)
            else:
                w.rect(a, b, c, d, M.metal, -.15)
    with B.paint(col("#d9b23c"), 0):
        for a, b, c, d, big in holes:
            if big:
                for u in (a - .25, b + .05):
                    w.slab(u, u + .2, z0, z0 + 1.1, 0.0, .2, M.metal, "FLRT")


def checker(B, w, u0, u1, z0, z1, cell=1.6, tints=(col("#c9a99a"), col("#e8e2d8")), hall=None, windows=()):
    """granite in diamonds of two colours, a few deep windows"""
    hall = hall or OFFICE
    n = max(1, round((u1 - u0) / cell))
    p = (u1 - u0) / n
    m = max(1, round((z1 - z0) / cell))
    q = (z1 - z0) / m
    for j in range(n):
        for k in range(m):
            a, b, c, d = u0 + p * j, u0 + p * (j + 1), z0 + q * k, z0 + q * (k + 1)
            if any(wa <= a and b <= wb and wc <= c and d <= wd for wa, wb, wc, wd in windows):
                continue
            cu, cz = (a + b) / 2, (c + d) / 2
            for tri, kk in (([(a, c), (b, c), (cu, cz)], 0), ([(b, c), (b, d), (cu, cz)], 1), ([(b, d), (a, d), (cu, cz)], 0), ([(a, d), (a, c), (cu, cz)], 1)):
                with B.paint(tints[(j + k + kk) % 2], .02):
                    V = [w.P(x, z, 0.0) for x, z in tri]
                    B.raw(V, [[0, 1, 2]], [[(x, z) for x, z in tri]], M.granite)
            with B.paint(col("#6d6660"), 0):
                w.slab(a, a + .015, c, d, -.01, .002, M.granite, "F")
                w.slab(a, b, c, c + .015, -.01, .002, M.granite, "F")
    t, B.tint = B.tint, (1, 1, 1)
    for wa, wb, wc, wd in windows:
        hall.pane(B, w, wa, wb, wc, wd, -.35, (int(wc), int(wa)), (wa + wb) / 2, wc)
    B.tint = t
    with B.paint(tints[1], 0):
        for wa, wb, wc, wd in windows:
            w.reveal(wa, wb, wc, wd, 0.0, -.35, M.granite)


def store(B, w, u0, u1, z0, z1, pier=.8, bay=6.0, tint=col("#8d8781"), hall=None, canopy=True):
    """the ground floor: shop glass between granite piers, a glass canopy"""
    hall = hall or GLASS_HALL
    n = max(1, round((u1 - u0) / bay))
    p = (u1 - u0) / n
    for j in range(n):
        a, b = u0 + p * j + pier / 2, u0 + p * (j + 1) - pier / 2
        if b - a < .5:
            continue
        k = max(1, round((b - a) / 1.6))
        glass_wall(B, w, hall, a, b, z0 + .35, z1 - .6, k, M.alu, col("#2f3233"), doors={k // 2} if j % 2 == 0 and k >= 2 else set(), rails=(z0 + 3.0,), key=j, d=-.35, bar=.06, deep=.12, L=b - a, fine=B.fine)
        with B.paint(tint, 0):
            w.reveal(a, b, z0 + .35, z1 - .6, 0.0, -.35, M.granite, "LRT")
    with B.paint(tint, .02):
        for j in range(n + 1):
            u = u0 + p * j
            w.slab(max(u0, u - pier / 2), min(u1, u + pier / 2), z0, z1, 0.0, .06, M.granite, "FLR")
        w.slab(u0, u1, z0, z0 + .35, 0.0, .06, M.granite, "FT")
        w.slab(u0, u1, z1 - .6, z1, 0.0, .08, M.granite, "FTB")
    if canopy:
        with B.paint(col("#4b4e50"), 0):
            w.slab(u0 + .3, u1 - .3, z1 - .5, z1 - .35, .08, 2.2, M.metal, "FTBLR")
        with B.paint((1, 1, 1), 0):
            for u in np.arange(u0 + 1.5, u1 - 1, 3.0):
                w.slab(u - .2, u + .2, z1 - .52, z1 - .5, 1.0, 1.4, LAMP(), "B")


def roof(B, ring, z, parapet=1.1, tint=col("#c9c5bc"), plant=True, seed=3):
    with B.paint(col("#8a8a86"), 0):
        B.flat([ring], z, M.roof)
    n = len(ring)
    with B.paint(tint, 0):
        for i in range(n if parapet > .05 else 0):
            a, b = ring[i], ring[(i + 1) % n]
            if math.hypot(b[0] - a[0], b[1] - a[1]) < .3:
                continue
            w = Wall(B, a, b)
            w.slab(0, w.L, z, z + parapet, -.3, 0.0, M.smooth, "FT")
            w.rect(0, w.L, z, z + parapet, M.smooth, -.3)
    if plant:
        from shapely.geometry import Polygon as SP, Point
        P = SP(ring)
        inner = P.buffer(-6)
        if inner.is_empty:
            return
        r = random.Random(seed)
        x0, y0, x1, y1 = inner.bounds
        k = int(P.area / 400) + 1
        with B.paint(col("#9a9a96"), .05):
            got = 0
            for _ in range(k * 6):
                if got >= k:
                    break
                c = (r.uniform(x0, x1), r.uniform(y0, y1))
                if not inner.contains(Point(c)):
                    continue
                sx, sy, sz = r.uniform(2, 6), r.uniform(2, 5), r.uniform(1.2, 2.8)
                B.box((c[0], c[1], z + sz / 2), (sx, sy, sz), M.metal, faces="xXyYZ")
                got += 1


# ------------------------------------------------------------------ parts from the lidar's steps of roof
def polys(g, least=1.0):
    """the polygons in a shapely result, whatever it is"""
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g] if g.area > least else []
    return [p for q in getattr(g, "geoms", []) for p in polys(q, least)]


def layered(D, snap=2.5, least=60.0, tol=1.4, names=None):
    """[(polygon, roof height, name of the level)] from D.levels: the lowest is the whole outline; each higher one, where it comes within `snap` of
    the outline, goes out to it; slivers narrower than 3 m and pieces under `least` m2 fall to the level below; a part is its level less the ones above"""
    from shapely.ops import unary_union
    from shapely.geometry import Polygon as SP
    out = SP(D.ring)
    regs = [out]
    for z, rings in D.levels[1:]:
        P = unary_union([SP(r).buffer(0) for r in rings]).simplify(tol).buffer(0)
        P = P.buffer(snap, join_style=2).intersection(out).buffer(-snap + .01, join_style=2).buffer(snap - .01, join_style=2).intersection(regs[-1])
        P = unary_union([p for g in polys(P, least) for p in polys(g.buffer(-1.5, join_style=2).buffer(1.5, join_style=2), least)]).intersection(regs[-1])
        regs.append(unary_union(polys(P.buffer(0), least)) if not P.is_empty else P)
    names = names or [f"level{k}" for k in range(len(regs))]
    parts = []
    for k, (z, _) in enumerate(D.levels):
        P = regs[k] if k + 1 == len(regs) or regs[k + 1].is_empty else regs[k].difference(regs[k + 1])
        P = P.buffer(-.1, join_style=2).buffer(.1, join_style=2)
        parts += [(p.simplify(.05), z, names[k]) for p in polys(P, least if k else 1.0)]
    return parts


def facing(w):
    """the outward normal of a wall in the world (x east, z north) when the site's heading is 0"""
    return (-w.n.x, -w.n.y)


def stone_front(B, w, z0, z1, street, tint, bay=3.6, storey=4.2, win=(1.7, 2.3), shop=6.0, mat=None, shop_tint=col("#6f6b67"), cornice=True, shopfront=None):
    """a stone block's side: on the street the shop floor with its canopy under punched windows (or shopfront(B, w, u0, u1, z0, z1)), above the
    street the same windows"""
    L = w.L
    if street and z1 - z0 > shop + 4:
        g = z0 + .25
        if shopfront:
            shopfront(B, w, 0, L, z0, g + shop)
        else:
            store(B, w, 0, L, z0, g + shop, bay=max(5.0, bay * 2), tint=shop_tint)
        z0 = g + shop
    if L > 2.5 and z1 - z0 > 3.0:
        stone(B, w, 0, L, z0, z1, bay=bay, storey=storey, win=win, mat=mat, tint=tint, base=.6 if z0 > 1 else 1.2, cornice=cornice)
    else:
        with B.paint(tint, .03):
            w.rect(0, L, z0, z1, mat or M.ashlar, 0.0)


def cap(B, w, z1, tint, d=.35):
    with B.paint(tint, .02):
        w.slab(-.02, w.L + .02, z1, z1 + .6, 0.0, d, M.ashlar, "FTBLR")


def simple_main(S, D, build, parts, eyes, to=260):
    """the end of a block's script: --count, --look, else publish"""
    from shapely.geometry.polygon import orient

    def far(B):
        F = far_mat()
        for P, z, _ in parts:
            r = list(orient(P, 1).exterior.coords)[:-1]
            for i in range(len(r)):
                a, b = r[i], r[(i + 1) % len(r)]
                if math.hypot(b[0] - a[0], b[1] - a[1]) > .05:
                    w = Wall(B, a, b)
                    w.rect(0, w.L, -.5, z, F)
            B.flat([r], z, F)
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f), [(round(P.area), round(z, 1), k) for P, z, k in parts])
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, eyes, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, [(-40, 25, 200, (0, 0, 12), 50), (140, 25, 200, (0, 0, 12), 50)], footprint=list(D.ring), extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=to)
