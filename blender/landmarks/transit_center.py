"""Salesforce Transit Center: the bus station four blocks long between Second and Beale, with its wavy white skin and the park on its roof.

  tools/b.sh transit_center.py [--look 0,3] [--fast] [--count]     otherwise it writes the forms
Plan from the city's outline (OpenStreetMap w542375290: 437 m by 55 m, the creases of the skin every 26 m, the bulges 2.9 m out), heights from the
lidar of 2023 (the park at 26.4 m, the pavement from 7.0 m at Second Street down to 4.0 m at Beale). First and Fremont Streets run under it.
The skin: white perforated aluminium in a Penrose tiling of rhombs (transit_sheets.py), one bay from crease to crease, its hem arched between the
creases over the arcade, white steel columns that branch under each crease. Behind it the dark bus deck; on the roof the park: lawns, beds, a long
water channel, the amphitheatre, the Light Column's glass oval over Fremont Street and a pavilion at the east end. The trees are not drawn here.
Model frame: X = -t (t along the axis, towards Beale), Y = -s (s across, towards Mission Street); the front (-Y) looks at Mission Street."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

C = (1679.1, 1211.1)                    # middle of the outline, world
AX = 45.13                              # the axis, degrees from east towards north
BASE = 5.0
S = Site("transit_center", C[0], C[1], -AX, BASE, "OpenStreetMap w542375290, lidar 2023; front = Mission Street")
PARK = 26.40 - BASE                     # the park's paving
T0, T1 = -214.0, 218.0                  # the ends along the axis
CAP_T, CAP_R = 194.0, 24.2              # the round east end
AMP = 2.9                               # how far a bay bulges out of the line of its creases
NORTH = [(170.0, 24.6), (140.5, 25.0), (117.7, 24.9), (93.1, 23.8), (64.5, 24.0), (35.7, 22.8), (8.9, 23.6), (-16.1, 24.2), (-42.7, 24.2), (-69.6, 24.0),
         (-94.3, 24.5), (-120.5, 24.8), (-146.5, 24.2), (-170.0, 24.3), (-193.5, 24.4)]                    # creases on Mission Street's side: t, s
SOUTH = [(-199.7, 24.1), (-175.1, 24.2), (-146.4, 24.9), (-121.4, 25.1), (-94.2, 25.4), (-68.2, 25.3), (-42.2, 25.3), (-16.4, 25.2), (8.9, 25.0), (36.5, 24.5),
         (64.6, 24.1), (92.5, 23.0), (117.2, 23.3), (142.5, 23.8), (170.5, 24.0)]                         # and on Natoma's, s < 0
STREETS = [(9.0, 12.5), (118.8, 12.5)]  # First and Fremont: middle, half width between the building lines
# pavement along the axis (lidar): t -> height above BASE, for Mission's side and Natoma's
_GT = [-220, -180, -140, -100, -60, -20, 20, 60, 100, 140, 180, 230]
_GN = [6.59, 6.33, 6.08, 5.85, 5.53, 5.27, 5.40, 5.25, 4.85, 3.98, 4.03, 3.98]
_GS = [7.14, 6.89, 6.67, 6.38, 6.03, 5.74, 5.51, 5.04, 4.66, 4.37, 4.38, 4.01]

WHITE = col("#e8e7e1")
STEEL = col("#e4e3de")
SOFF = col("#dcdbd5")
GLASSF = raw("#2a2d30")
DECK = col("#55585a")
PAVER = col("#bdb6aa")
LAWN = col("#4f6a35")
SOIL = col("#5a4a3a")
SHRUB = col("#3d5530")
WATER = raw("#1b2a2e")
SKIN = lambda: sheet_mat("transit_skin", 1.0, double=True)
SMOOTH = lambda: M.smooth
ALU = lambda: M.alu
GRAN = lambda: M.granite
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
GLASS = lambda: plain("transit_glass", "#ffffff", .05, 0, double=True)
GRASS = lambda: plain("transit_lawn", "#ffffff", .9, 0)
LEAVES = lambda: plain("transit_shrub", "#ffffff", .85, 0)
POOL = lambda: plain("transit_water", "#ffffff", .04, 0)
LAMP = lambda: plain("transit_lamp_glow", "#f4efe2", .3, 0, "#fff1d6", 6.0)
DOWN = lambda: plain("transit_can_glow", "#f4efe2", .3, 0, "#fff1d6", 6.0)
HALL = Lobby("transit_rooms_windows", (9.0, 7.0, 14.0), ("white", "museum", "granite"), power=1.8, day=.45, warm=(1,), seed=9)


def ground(t, s):
    return float(np.interp(t, _GT, _GN if s >= 0 else _GS)) - BASE


def X(t, s, z):
    return (-t, -s, z)


def street(t, pad=0.0):
    return next((m for m, h in STREETS if abs(t - m) < h + pad), None)


# ------------------------------------------------------------------ the loop of creases round the building, counter-clockwise in (t, s)
def loop():
    """[(t, s, kind)], kind: the bay that begins here is 'line' or 'cap' (on the round end)"""
    P = [(t, -s, "line") for t, s in SOUTH]
    P.append((CAP_T, -CAP_R, "cap"))
    for a in (-30, 30):
        P.append((CAP_T + CAP_R * math.cos(math.radians(a)), CAP_R * math.sin(math.radians(a)), "cap"))
    P.append((CAP_T, CAP_R, "line"))
    P += [(t, s, "line") for t, s in NORTH]
    P += [(T0, 23.0, "line"), (T0, 0.0, "line"), (T0, -23.0, "line")]
    return P


def along(a, b, u):
    """a point of the line of creases between a and b, and the outward normal there"""
    if a[2] == "cap":
        aa, bb = (math.atan2(p[1], p[0] - CAP_T) for p in (a, b))
        if bb < aa:
            bb += 2 * math.pi
        g = aa + (bb - aa) * u
        return (CAP_T + CAP_R * math.cos(g), CAP_R * math.sin(g)), (math.cos(g), math.sin(g))
    p = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
    d = (b[0] - a[0], b[1] - a[1])
    L = math.hypot(*d)
    return p, (d[1] / L, -d[0] / L)


def hem(a, b, u, g):
    """height of the skin's lower edge: arched between creases, higher over a street"""
    lift = 1.6 if street(a[0]) is not None and street(b[0]) is not None and abs(a[1]) > 5 else 0.0
    return g + 6.2 + lift + (2.6 + .4 * lift) * math.sin(math.pi * u)


# ------------------------------------------------------------------ the skin
def skin(B, F=None):
    P = loop()
    m = F or SKIN()
    nu, nw = (18, 12) if B.fine and not F else (8, 5) if not F else (3, 2)
    with B.paint(WHITE, 0):
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            end = a[0] == T0 and b[0] == T0
            amp = AMP * (.6 if end else 1.0)
            V, Fc, U = [], [], []
            for j in range(nw + 1):
                w = j / nw
                for k in range(nu + 1):
                    u = k / nu
                    (t, s), (nx, ny) = along(a, b, u)
                    g = ground(t, s)
                    zh = hem(a, b, u, g)
                    z = zh + (PARK - zh) * (w ** .9)
                    bulge = amp * math.sin(math.pi * u) * (1 - .82 * w ** 1.4)
                    lip = .55 * max(0.0, 1 - w / .12) ** 2 * math.sin(math.pi * u)        # the hem curls out
                    o = bulge + lip
                    V.append(X(t + nx * o, s + ny * o, z))
                    U.append((u, (z - zh) / 13.0))
            W1 = nu + 1
            for j in range(nw):
                for k in range(nu):
                    q = [j * W1 + k, j * W1 + k + 1, (j + 1) * W1 + k + 1, (j + 1) * W1 + k]
                    Fc.append(q)                           # u along the loop, w up: outward (the model frame is the plan turned by 180 degrees)
            B.raw(V, Fc, [[U[q] for q in f] for f in Fc], m)


def ribs(B):
    """a white steel rib up each crease, from the column's head to the parapet"""
    P = loop()
    with B.paint(STEEL, 0):
        for i, a in enumerate(P):
            t, s = a[0], a[1]
            prev = P[i - 1]
            g = ground(t, s)
            z0 = hem(prev, a, 1.0, g) - .2
            (_, _), (nx, ny) = along(a, P[(i + 1) % len(P)], 0.0)
            path = [X(t + nx * .25, s + ny * .25, z0), X(t + nx * .25, s + ny * .25, PARK - .1)]
            B.tube(path, .22, ALU(), seg=8 if B.fine else 5)


def columns(B):
    """white columns under the creases: a tapered shaft and two arms that reach along the hem"""
    P = loop()
    seg = 12 if B.fine else 6
    with B.paint(STEEL, 0):
        for i, a in enumerate(P):
            t, s = a[0], a[1]
            if a[0] == T0 or street(t) is not None:
                continue
            (_, _), (nx, ny) = along(a, P[(i + 1) % len(P)], 0.0)
            tx, ty = -ny, nx
            g = ground(t, s)
            zt = hem(P[i - 1], a, 1.0, g) - .2
            bx, by = t - nx * .9, s - ny * .9
            B.tube([X(bx, by, g - .05), X(bx, by, g + 3.6), X(bx + nx * .4, by + ny * .4, zt - 1.2)], .34, ALU(), seg=seg)
            for k in (-1, 1):
                B.tube([X(bx + nx * .4, by + ny * .4, zt - 1.6), X(t + tx * k * 3.2 + nx * .3, s + ty * k * 3.2 + ny * .3, zt + .5)], .16, ALU(), seg=max(5, seg // 2))
            with B.paint(col("#8c8a84"), 0):
                B.box(X(bx, by, g + .12)[:2] + (g + .12,), (1.1, 1.1, .24), GRAN(), faces="xXyYZ")


# ------------------------------------------------------------------ ground floor: glass behind the arcade, soffit under the hem, open over the streets
def ground_floor(B):
    P = loop()
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        if a[2] == "cap":
            pts = [along(a, b, u) for u in np.linspace(0, 1, 5)]
        else:
            pts = [along(a, b, 0.0), along(a, b, 1.0)]
        for (p, n), (q, m) in zip(pts, pts[1:]):
            inset = 3.0
            pa = (p[0] - n[0] * inset, p[1] - n[1] * inset)
            pb = (q[0] - m[0] * inset, q[1] - m[1] * inset)
            front(B, pa, pb)
    # soffits from the glass out to the hem, and the underside over the streets
    with B.paint(SOFF, 0):
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            nu = 10 if B.fine else 5
            V, F, U = [], [], []
            for k in range(nu + 1):
                u = k / nu
                (t, s), (nx, ny) = along(a, b, u)
                g = ground(t, s)
                zh = hem(a, b, u, g)
                zg = g + 6.0 + (1.6 if street(t) is not None else 0)
                V += [X(t - nx * 3.0, s - ny * 3.0, zg), X(t + nx * .55 * math.sin(math.pi * u), s + ny * .55 * math.sin(math.pi * u), zh)]
                U += [(u * 26, 0), (u * 26, 3.5)]
            for k in range(nu):
                F.append([2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1])
            B.raw(V, F, [[U[q] for q in f] for f in F], SMOOTH())
        for m0, h in STREETS:                       # the bridge's belly over the street, under the bus deck
            for s0, s1 in ((-21.2, 21.2),):
                ta, tb = m0 - h, m0 + h
                z = max(ground(ta, 1), ground(tb, 1)) + 7.6
                B.raw([X(ta, s1, z), X(tb, s1, z), X(tb, s0, z), X(ta, s0, z)], [[0, 1, 2, 3]], [[(0, 42), (2 * h, 42), (2 * h, 0), (0, 0)]], SMOOTH())
                with B.paint(col("#b8b6b0"), 0):
                    for tt in np.arange(ta + 1.5, tb, 3.0):
                        B.box(X(tt, 0, z - .45), (.5, 42.4, .9), SMOOTH(), faces="xXZ")
    lamps(B)


def front(B, pa, pb):
    """glass from pa to pb (t, s), the building's line at the ground; open where a street runs through"""
    ta, tb = pa[0], pb[0]
    L = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    w = Wall(B, (-pa[0], -pa[1]), (-pb[0], -pb[1]))
    g = ground((ta + tb) / 2, (pa[1] + pb[1]) / 2)
    cuts = [(0.0, L)]
    for m0, h in STREETS:
        if abs(pa[1]) > 5 and min(ta, tb) < m0 + h and max(ta, tb) > m0 - h:
            # the part of this piece that lies over the street goes; t runs along u (sign by direction)
            sg = 1 if tb > ta else -1
            ua, ub = sorted(((m0 - h - ta) * sg * L / abs(tb - ta), (m0 + h - ta) * sg * L / abs(tb - ta)))
            cuts = [(max(c0, 0), min(c1, ua)) for c0, c1 in cuts if c0 < ua] + [(max(c0, ub), c1) for c0, c1 in cuts if c1 > ub]
    for u0, u1 in cuts:
        if u1 - u0 < 1.5:
            continue
        n = max(1, round((u1 - u0) / 1.6))
        doors = {n // 2} if u1 - u0 > 12 else set()
        with B.paint(SOFF, 0):
            w.slab(u0, u1, g - .02, g + .45, 0, .25, GRAN(), "FTLR")
        glass_wall(B, w, HALL, u0, u1, g + .45, g + 6.0, n, ALU(), STEEL, doors=doors, rails=(g + 3.4,), key=int(ta), d=0.0, bar=.07, deep=.18, L=u1 - u0, fine=B.fine)


def lamps(B):
    """downlights in the soffit, two to a bay"""
    P = loop()
    with B.paint((1, 1, 1), 0):
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            for u in (.3, .7):
                (t, s), (nx, ny) = along(a, b, u)
                g = ground(t, s)
                z = g + 6.0 + (1.6 if street(t) is not None else 0) + .02
                c = X(t - nx * 1.6, s - ny * 1.6, z)
                B.box((c[0], c[1], z - .03), (.35, .35, .04), DOWN(), faces="z")


# ------------------------------------------------------------------ behind the skin: the bus deck; on top: the park
def deck(B):
    P = loop()
    with B.paint(DECK, 0):
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            us = np.linspace(0, 1, 5 if a[2] == "cap" else 2)
            for u0, u1 in zip(us, us[1:]):
                (p, n), (q, m) = along(a, b, u0), along(a, b, u1)
                pa = (p[0] - n[0] * 2.4, p[1] - n[1] * 2.4)
                pb = (q[0] - m[0] * 2.4, q[1] - m[1] * 2.4)
                g = ground((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
                z0 = g + 6.0 + (1.6 if street(pa[0]) is not None else 0)
                B.quad(X(pa[0], pa[1], z0), X(pb[0], pb[1], z0), X(pb[0], pb[1], PARK - .4), X(pa[0], pa[1], PARK - .4), DARK())
    # the bus deck's lit band seen through the holes at night
    with B.paint((1, 1, 1), 0):
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            if a[2] == "cap" or a[0] == T0:
                continue
            (p, n) = along(a, b, .5)
            g = ground(p[0], p[1])
            c = X(p[0] - n[0] * 2.35, p[1] - n[1] * 2.35, 0)
            for z in (g + 11.6, g + 15.8):
                B.box((c[0], c[1], z), (1.2, 1.2, .1), DOWN(), faces="z")


def outline_top(n_cap=8):
    """the park's edge: the creases' line a little out (where the skin meets the parapet)"""
    P = loop()
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        for u in np.linspace(0, 1, n_cap if a[2] == "cap" else 4)[:-1]:
            (t, s), (nx, ny) = along(a, b, u)
            o = AMP * .18 * math.sin(math.pi * u) - .05
            out.append((t + nx * o, s + ny * o))
    return out


def park(B):
    edge = outline_top()
    ring = [(-t, -s) for t, s in edge]
    with B.paint(PAVER, 0):
        B.flat([ring], PARK, M.stone)
    # the parapet: a low white upstand and glass rail with a cap
    n = len(ring)
    with B.paint(STEEL, 0):
        for i in range(n):
            a, b = ring[i], ring[(i + 1) % n]
            w = Wall(B, a, b)
            w.slab(0, w.L, PARK - .3, PARK + .25, -.25, 0.0, SMOOTH(), "FT")
            w.rect(0, w.L, PARK + .25, PARK + 1.15, GLASS(), -.12)
            w.slab(0, w.L, PARK + 1.15, PARK + 1.21, -.16, -.08, ALU(), "FTB")
    garden(B, edge)
    amphitheatre(B, -79.0)
    light_column(B, 118.8)
    pavilion(B, 186.0)
    with B.paint((1, 1, 1), 0):             # bollard lights along the paths
        for t in np.arange(-205, 210, 9.0):
            for s in (-2.6, 2.6, -17.8, 17.8):
                if abs(t - 118.8) < 18 or (-90 < t < -68 and abs(s) < 10):
                    continue
                with B.paint(col("#5b5d5e"), 0):
                    B.box(X(t, s, PARK + .45), (.18, .18, .9), ALU(), faces="xXyYZ")
                B.box(X(t, s, PARK + .86), (.19, .19, .08), LAMP(), faces="xXyY")


PLAZAS = [(-79.0, -3.0, 15.0), (118.8, 0.0, 21.0), (186.0, 0.0, 15.0), (-205.0, 0.0, 9.0)]       # t, s, radius: amphitheatre, Light Column, pavilion, west stair


def garden(B, edge):
    """the park's ground: a path along the parapet, one that meanders along the axis, plazas round the buildings on it, and the rest
    lawn and raised beds of low planting (the trees are left to whoever plants trees)"""
    from shapely.geometry import Point, LineString
    from shapely.geometry import Polygon as SP
    whole = SP(edge).buffer(0)
    inner = whole.buffer(-3.6, join_style=2)
    ts = np.linspace(T0 + 8, T1 - 12, 220)
    walk = LineString([(t, 6.0 * math.sin(t / 37.0) + 2.0 * math.sin(t / 11.0)) for t in ts]).buffer(2.4)
    plaza = unary_union([Point(t, s0).buffer(r) for t, s0, r in PLAZAS])
    water = LineString([(-96.0, 0.0), (18.0, 0.0)]).buffer(1.1, cap_style=2)
    rng = random.Random(11)
    blobs = []
    for i in range(260):
        p = Point(rng.uniform(T0 + 6, T1 - 6), rng.uniform(-20, 20))
        blobs.append(p.buffer(rng.uniform(2.2, 5.5), quad_segs=6))
    free = inner.difference(walk).difference(plaza).difference(water.buffer(1.6))
    beds = unary_union(blobs).intersection(free).buffer(-.3).buffer(.3)
    lawn = free.difference(beds.buffer(.35))
    hard = whole.difference(lawn).difference(beds).difference(water)

    def put(g, z, mat, tint):
        with B.paint(tint, 0):
            for p in getattr(g, "geoms", [g]):
                if p.geom_type != "Polygon" or p.area < .5:
                    continue
                p = p.simplify(.08)
                rings = [[(-x, -y) for x, y in list(p.exterior.coords)[:-1]]] + [[(-x, -y) for x, y in list(r.coords)[:-1]] for r in p.interiors]
                B.flat(rings, z, mat)
    put(hard, PARK, M.stone, PAVER)
    put(lawn, PARK + .05, GRASS(), LAWN)
    put(water, PARK + .04, POOL(), WATER)
    with B.paint(col("#a9a39a"), 0):
        for s0 in (-1.1, 1.1):
            B.box(X((-96 + 18) / 2, s0 + (.15 if s0 > 0 else -.15), PARK + .12), (114, .3, .24), GRAN(), faces="xXyYZ")
    # the beds: a granite kerb 45 cm high, soil, and shrubs as low domes
    for p in getattr(beds, "geoms", [beds]):
        if p.geom_type != "Polygon" or p.area < 2:
            continue
        p = p.simplify(.15)
        ring = [(-x, -y) for x, y in list(p.exterior.coords)[:-1]]
        n = len(ring)
        with B.paint(col("#b3aea5"), 0):
            for i in range(n):
                a_, b_ = ring[i], ring[(i + 1) % n]
                B.quad((a_[0], a_[1], PARK), (b_[0], b_[1], PARK), (b_[0], b_[1], PARK + .45), (a_[0], a_[1], PARK + .45), GRAN())
        with B.paint(SOIL, 0):
            B.flat([ring], PARK + .42, GRASS())
        with B.paint(SHRUB, .18):
            k = max(1, int(p.area / 3.2))
            x0, y0, x1, y1 = p.bounds
            got = 0
            for _ in range(k * 4):
                if got >= k:
                    break
                q = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
                if not p.buffer(-.5).contains(q):
                    continue
                r = rng.uniform(.45, 1.1)
                h = r * rng.uniform(.7, 1.3)
                prof = [(r * .9, 0), (r, h * .35), (r * .8, h * .75), (r * .35, h), (0.0, h * 1.02)]
                B.lathe(prof, LEAVES(), seg=7 if B.fine else 5, c=X(q.x, q.y, PARK + .4), phase=rng.uniform(0, 50))
                got += 1


def amphitheatre(B, t0):
    """steps in a half ring facing the axis"""
    with B.paint(col("#c4beb3"), 0):
        for k in range(5):
            r0, r1 = 6.0 + k * 1.1, 6.0 + (k + 1) * 1.1
            z = PARK + .45 * (k + 1)
            for j in range(12):
                a0, a1 = math.pi * j / 12, math.pi * (j + 1) / 12
                p = lambda a, r: X(t0 + r * math.cos(a), -r * math.sin(a) - 3.0, z)
                q = lambda a, r: X(t0 + r * math.cos(a), -r * math.sin(a) - 3.0, z - .45)
                B.quad(p(a0, r0), p(a1, r0), p(a1, r1), p(a0, r1), GRAN())
                B.quad(q(a0, r0), q(a1, r0), p(a1, r0), p(a0, r0), GRAN())


def light_column(B, t0):
    """the glass oval over the Light Column, a white lattice dome on a low ring"""
    a, b, h = 16.0, 8.0, 3.4
    n, m = (36, 8) if B.fine else (18, 4)
    with B.paint(STEEL, 0):
        for i in range(n):
            g0, g1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            p = lambda g, z, k=1.0: X(t0 + a * k * math.cos(g), b * k * math.sin(g), z)
            B.quad(p(g0, PARK), p(g1, PARK), p(g1, PARK + .7), p(g0, PARK + .7), SMOOTH())
    with B.paint((1, 1, 1), 0):
        V, F, U = [], [], []
        for j in range(m + 1):
            v = j / m
            k = math.cos(v * math.pi / 2)
            z = PARK + .7 + h * math.sin(v * math.pi / 2)
            for i in range(n + 1):
                g = 2 * math.pi * i / n
                V.append(X(t0 + a * k * math.cos(g), b * k * math.sin(g), z))
                U.append((i / n * 60, v * 8))
        for j in range(m):
            for i in range(n):
                F.append([j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i])
        B.raw(V, F, [[U[q] for q in f] for f in F], GLASS())
    with B.paint(STEEL, 0):
        for i in range(0, n, 2):
            g = 2 * math.pi * i / n
            path = [X(t0 + a * math.cos(v * math.pi / 2) * math.cos(g), b * math.cos(v * math.pi / 2) * math.sin(g), PARK + .7 + h * math.sin(v * math.pi / 2) + .03) for v in np.linspace(0, 1, m + 1)]
            B.tube(path, .07, ALU(), seg=5)


def pavilion(B, t0):
    """the café at the east end: a flat white roof on thin posts, glass all round"""
    w, d, h = 20.0, 9.0, 4.6
    with B.paint(STEEL, 0):
        B.box(X(t0, 0, PARK + h + .2), (w + 2.4, d + 2.4, .4), SMOOTH(), faces="xXyYzZ")
        for tt in (-w / 2, -w / 4, 0, w / 4, w / 2):
            for ss in (-d / 2, d / 2):
                B.box(X(t0 + tt, ss, PARK + h / 2), (.16, .16, h), ALU(), faces="xXyY")
    for (ta, sa), (tb, sb) in (((t0 - w / 2, -d / 2), (t0 + w / 2, -d / 2)), ((t0 + w / 2, -d / 2), (t0 + w / 2, d / 2)), ((t0 + w / 2, d / 2), (t0 - w / 2, d / 2)), ((t0 - w / 2, d / 2), (t0 - w / 2, -d / 2))):
        wl = Wall(B, (-ta, -sa), (-tb, -sb))
        n = max(1, round(wl.L / 2.0))
        glass_wall(B, wl, HALL, 0, wl.L, PARK, PARK + h, n, ALU(), STEEL, doors={n // 2}, key=int(ta * 10), bar=.06, deep=.12, L=wl.L, fine=B.fine)


def build(B):
    skin(B)
    ribs(B)
    columns(B)
    ground_floor(B)
    deck(B)
    park(B)


def far(B):
    F = far_mat()
    skin(B, F)
    edge = outline_top(6)
    B.flat([[(-t, -s) for t, s in edge]], PARK, F)


def night():
    L = []
    P = loop()
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        (t, s), (nx, ny) = along(a, b, .5)
        g = ground(t, s)
        L.append(dict(at=X(t - nx * 1.6, s - ny * 1.6, g + 5.9), to=X(t - nx * 1.6, s - ny * 1.6, g), area=(1.0, 1.0), lm=2400, color="#fff0d8"))
    return dict(lamps=L)


V = [(-60, 20, 300, (0, 0, 12), 50), (120, 25, 300, (0, 0, 12), 50)]
EYES = [((-60, -60, 1.7), (-20, -24, 12), 70, 0), ((10, -38, 1.7), (-9, -24, 8), 80, 0), ((-120, -24, 23.5), (-60, 0, 22), 70, 0), ((-250, -150, 120), (0, 0, 10), 40, 0),
        ((-60, -60, 1.7), (-20, -24, 12), 70, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        b = CM("x")
        b.fine = True
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-t, -s) for t, s in outline_top(6)], extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=0, to=520)
