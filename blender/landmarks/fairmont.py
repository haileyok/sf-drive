"""Fairmont Hotel on Nob Hill, 1907: seven storeys of pale terracotta over a ground floor of banded stone, six great columns over a granite porch; behind it the terrace over Powell Street and the
slab of 1961.

Walls, levels, terrace and tower from the lidar of 2023; axes of the windows and storeys measured on photographs of 2012 and 2022 (straight on, 0.019 m to a pixel).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
import st_francis as SF
from shapely.geometry import Polygon as Poly, box as sbox
from embarcadero import PRE

S = Site("fairmont", 520.71, 1573.65, 260.27, 66.5, "lidar 2023, photographs; front = Mason Street", lots=[210])
A = lambda: M.ashlar
PAL = [col(h) for h in ("#d3cab9", "#ccc2b0", "#d8cfbf", "#c9bfae", "#d4c9bb", "#cfc7b8")]          # glazed terracotta, each block its own
TC, TC2, TC3 = col("#d2c8b6"), col("#dad1c1"), col("#c0b5a2")
GR, GR2, GR3 = col("#8f8b82"), col("#9b978d"), col("#7b7770")                                             # granite of the porch
FRAME = raw("#1f1e1c")
CON, CON2 = col("#a7a498"), col("#8f8c82")
BRK = col("#9a6f58")
SF.PAL, SF.ST, SF.ST2, SF.ST3, SF.FRAME, SF.C = PAL, TC, TC2, TC3, FRAME, .444
SF.RM = Rooms(61, .38, .85)
RT = Rooms(67, .34, .7)
RM = SF.RM
TIN, IRON, CLOTH, BRASS, GLOBE = SF.TIN, SF.IRON, SF.CLOTH, SF.BRASS, SF.GLOBE
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
LR = (-1, 1)
G = 21.4                                    # the forecourt
Z1, Z2, Z3, ZC, ZE, ZT, ZR = 28.75, 29.9, 33.3, 46.35, 47.9, 51.9, 50.4         # ground floor, its cornice, second floor, capitals, entablature, cornice, roof
SILL = (30.05, 33.9, 37.3, 40.85, 44.35)
HH, HW = 1.95, .74
OV = 1.35                                   # reach of the cornice
P = [(-42.15, -53.75), (-25.4, -53.75), (-25.4, -51.65), (-11.25, -51.65), (-11.25, -54.35), (9.55, -54.35), (9.55, -51.65), (23.65, -51.65), (23.65, -53.75), (40.35, -53.75), (40.35, -36.9), (38.9, -36.9), (38.9, -5.95), (40.35, -5.95),
     (40.35, 10.55), (24.0, 10.55), (24.0, 8.3), (15.6, 8.3), (15.6, 10.55), (-17.1, 10.55), (-17.1, 8.3), (-25.4, 8.3), (-25.4, 10.55), (-42.15, 10.55), (-42.15, -6.0), (-40.45, -6.0), (-40.45, -37.0), (-42.15, -37.0)]
KIND = "pav x rec x ctr x rec x pav pav x rec x pav pav x rec2 x mid x rec2 x pav pav x rec x pav".split()
CX = -.85
YW = -53.0                                  # wall behind the columns
TW = (-43.0, 16.9, -21.3, 55.5)             # the tower
CORE = (-21.6, -33.3, 19.9, -9.8)           # the court
PX, PY = 41.7, 56.3                         # the terrace


def street(x, y):
    """pavement at the foot of the walls"""
    if y > 50:
        return float(np.interp(x, [-43, -20, 0, 20, 43], [0, 2.05, 4.1, 5.4, 6.8]))
    if x > 30:
        return float(np.interp(y, [-58, -30, 0, 30, 57], [19.6, 16.3, 12.9, 9.5, 6.8]))
    if x < -30:
        return float(np.interp(y, [-56, -30, 0, 30, 57], [18.6, 14.3, 9.2, 4.1, 0]))
    return G


def grown(R, e):
    """the ring R (counter-clockwise) moved outwards by e"""
    Q = []
    for i, (x, y) in enumerate(R):
        n = []
        for a, b in ((R[i - 1], R[i]), (R[i], R[(i + 1) % len(R)])):
            l = math.dist(a, b)
            n.append(((b[1] - a[1]) / l, (a[0] - b[0]) / l))
        Q.append((x + e * (n[0][0] + n[1][0]), y + e * (n[0][1] + n[1][1])))       # right angles only
    return Q


def band_(B, prof, tint, mat=None, vary=.03, path=None, closed=True):
    with B.paint(tint, vary):
        B.band(path or P, prof, mat or A(), closed=closed)


# ------------------------------------------------------------------ windows

def frame_(B, w, c, z, d=0.0, big=False, key=True, sill=True, hood=False, high=False, h=HH, hw=HW):
    """moulded frame, keystone, sill on two blocks, dark sashes"""
    f = B.fine
    with B.paint(TC2, .04):
        b = .24
        if f:
            w.slab(c - hw - b, c - hw, z, z + h + b, d - .02, d + .075, A(), "FLR")
            w.slab(c + hw, c + hw + b, z, z + h + b, d - .02, d + .075, A(), "FLR")
            w.slab(c - hw, c + hw, z + h, z + h + b, d - .02, d + .075, A(), "FTB")
        else:
            for q in ((c - hw - b, c - hw, z, z + h + b), (c + hw, c + hw + b, z, z + h + b), (c - hw, c + hw, z + h, z + h + b)):
                w.rect(*q, A(), d + .06)
        if key:
            SF.poly(B, w, [(c - .16, z + h - .03), (c + .16, z + h - .03), (c + .24, z + h + .52), (c - .24, z + h + .52)], d, d + .15, under=not f or high)
            if f:
                w.slab(c - .28, c + .28, z + h + .50, z + h + .58, d, d + .17, A(), "FLRB")
        if sill:
            w.slab(c - hw - .32, c + hw + .32, z - .16, z, d - .02, d + .17, A(), "FLRTB" if f else "FB")
            if f:
                for s in LR:
                    w.slab(c + s * (hw + .12) - .10, c + s * (hw + .12) + .10, z - .34, z - .16, d - .02, d + .10, A(), "FLRB")
        if hood:
            zz = z + h + .58
            w.slab(c - hw - .30, c + hw + .30, zz, zz + .10, d, d + .13, A(), "FLRB" if f else "F")
            w.slab(c - hw - .42, c + hw + .42, zz + .10, zz + .24, d, d + .26, A(), "FLRTB" if f else "FTB")
    SF.window(B, w, c, z, h, hw, d, True, False, False)


def aedicule(B, w, c, z, d=0.0):
    """small columns, a pediment open at the foot with a shield in it"""
    f = B.fine
    h = HH + .10
    with B.paint(TC2, .04):
        for s in LR:
            x = c + s * (HW + .30)
            w.slab(x - .20, x + .20, z - .16, z + .16, d, d + .30, A(), "FLRT")
            if f:
                q = w.P(x, 0, d + .17)
                B.lathe([(.135, z + .16), (.14, z + .22), (.115, z + .27), (.112, z + .9), (.10, z + h - .18), (.13, z + h - .15), (.15, z + h - .02)], A(), 8, (q[0], q[1], 0))
            else:
                w.slab(x - .11, x + .11, z + .16, z + h, d, d + .26, A(), "FLR")
            w.slab(x - .20, x + .20, z + h, z + h + .30, d, d + .32, A(), "FLRB")
        w.slab(c - HW - .10, c + HW + .10, z + h, z + h + .30, d, d + .12, A(), "FB")
        w.slab(c - HW - .62, c + HW + .62, z + h + .30, z + h + .42, d, d + .44, A(), "FLRTB" if f else "FTB")
        W, zz, t = HW + .62, z + h + .42, .62
        if f:
            solid(B, w, Poly([(c - W + .15, zz), (c + W - .15, zz), (c, zz + t)]), d, d + .10, A(), A())
            for s in LR:
                q = [(c + s * W, zz), (c + s * W, zz + .13), (c, zz + t + .15), (c, zz + t)]
                SF.poly(B, w, q if s < 0 else q[::-1], d, d + .44) if False else SF.poly(B, w, q[::-1] if s < 0 else q, d, d + .44)
            B.carve(w, "cs_cart_lo", c, zz - .05, 1.5, d + .10, .8, height=.62, mat=M.relief)
        else:
            SF.poly(B, w, [(c - W, zz), (c + W, zz), (c, zz + t + .14)], d, d + .36, under=True)
        w.slab(c - HW - .32, c + HW + .32, z - .16, z, d - .02, d + .17, A(), "FTB")
    SF.window(B, w, c, z, HH, HW, d, True, False, False)


def field(B, w, holes, z0=33.75, z1=47.9, u0=0.0, u1=None, d=0.0):
    SF.courses(B, w, u0, w.L if u1 is None else u1, z0, z1, holes, .444 if B.fine else .9, d, .03, .02, 1.35, high=True, fill=True)


def holes_(us, zs, hw=HW, h=HH):
    return [(u - hw, u + hw, z, z + h, 1) for u in us for z in zs]


def second(B, w, us, small=(), d=0.0):
    """the storey over the ground floor: sunk bands"""
    H = holes_(us, SILL[:1]) + holes_(small, SILL[:1], .33, 1.3)
    SF.courses(B, w, 0, w.L, Z2, Z3, H, .56 if B.fine else 1.1, d, .09, .05, 9.0, high=not B.fine, fill=True)
    for u in us:
        SF.window(B, w, u, SILL[0], HH, HW, d, True, False, False)
        with B.paint(TC2, .04):
            SF.poly(B, w, [(u - .18, SILL[0] + HH - .02), (u + .18, SILL[0] + HH - .02), (u + .30, Z3 - .02), (u - .30, Z3 - .02)], d, d + .14, under=not B.fine)
    for u in small:
        tiny(B, w, u, SILL[0], d)


def tiny(B, w, u, z, d=0.0):
    with B.paint(TC2, .04):
        w.slab(u - .45, u + .45, z - .12, z, d - .02, d + .10, A(), "FTB")
        w.slab(u - .45, u + .45, z + 1.3, z + 1.45, d - .02, d + .06, A(), "FB")
    with B.paint(TC3, .04):
        w.reveal(u - .33, u + .33, z, z + 1.3, d, d - .34, A())
    B.window(w, u - .33, u + .33, z, z + 1.3, d - .34, RM(None, w=.4), TIN(), FRAME, (), (.6,), .06, .06, None, .05)


def pilaster(B, w, c, d=0.0, W=1.42):
    """flat shaft on a pedestal, leafy capital"""
    f = B.fine
    with B.paint(TC2, .04):
        for z0, z1, e, o in ((33.75, 34.55, .10, .34), (34.55, 34.70, .16, .40), (34.70, 34.95, .05, .30)):
            w.slab(c - W / 2 - e, c + W / 2 + e, z0, z1, d, d + o, A(), "FLRT" if f else "FLR")
        w.slab(c - W / 2 - .03, c + W / 2 + .03, ZC - .10, ZC, d, d + .29, A(), "FLRTB")
    v = Wall2(w, c - W / 2, d + .24)
    with B.paint(TC2, .02):
        SF.courses(B, v, 0, W, 34.95, ZC - .10, (), .88, 0, .03, .02, 9, high=True)
        for s in LR:
            w.slab(c + s * W / 2 - .001, c + s * W / 2 + .001, 34.95, ZC - .10, d, d + .24, A(), "R" if s > 0 else "L")
    capital(B, w, c, d, W)


class Wall2(Wall):
    """a piece of a wall from u on, d in front of it"""

    def __init__(self, w, u, d):
        self.B, self.w, self.u, self.d, self.uo, self.n, self.t, self.L = w.B, w, u, d, 0.0, w.n, w.t, w.L

    def P(self, a, b, d=0.0):
        return self.w.P(self.u + a, b, self.d + d)


def capital(B, w, c, d, W):
    f = B.fine
    h = ZE - ZC
    with B.paint(TC2, .05):
        w.slab(c - W / 2 + .02, c + W / 2 - .02, ZC, ZE - .16, d, d + .22, A(), "FLR")
        w.slab(c - W / 2 - .22, c + W / 2 + .22, ZE - .16, ZE, d, d + .46, A(), "FLRB")
        if not f:
            w.slab(c - W / 2 - .12, c + W / 2 + .12, ZC + .55, ZE - .16, d, d + .36, A(), "FLRB")
            return
        for row, (z0, hh, o, n) in enumerate(((ZC, .62, .17, 4), (ZC + .40, .72, .25, 3))):
            for i in range(n):
                u = c + (i - (n - 1) / 2) * W / (4 if row == 0 else 3.4)
                k = W / 4 * .46
                Q = [(u - k, z0, .23), (u + k, z0, .23), (u - k * 1.05, z0 + hh * .55, .27), (u + k * 1.05, z0 + hh * .55, .27), (u - k * .8, z0 + hh * .9, .23 + o), (u + k * .8, z0 + hh * .9, .23 + o), (u, z0 + hh * .72, .24 + o)]
                B.raw([w.P(a, b, d + e) for a, b, e in Q], [[0, 1, 3, 2], [2, 3, 5, 4], [4, 5, 6]], [[(Q[j][0], Q[j][1]) for j in g] for g in ([0, 1, 3, 2], [2, 3, 5, 4], [4, 5, 6])], A())
        for s in LR:                                # scrolls at the corners
            q = w.P(c + s * (W / 2 + .02), ZE - .36, d + .32)
            t = Vector((w.t.x, w.t.y, 0)) * s
            nrm = Vector((w.n.x, w.n.y, 0))
            e = (t + nrm).normalized()
            m = Vector((-e.y, e.x, 0))
            B.cyl(tuple(Vector(q) - m * .11), tuple(Vector(q) + m * .11), .19, .19, A(), 8, True, True)
        B.sphere(w.P(c, ZE - .10, d + .44), .13, A(), 6, 4)


# ------------------------------------------------------------------ the parts of a front, over the ground floor

def pavilion(B, w):
    L = w.L
    cs = [.80, .80 + (L - 1.6) / 3, .80 + (L - 1.6) * 2 / 3, L - .80]
    us = [(a + b) / 2 for a, b in zip(cs, cs[1:])]
    second(B, w, us)
    H = holes_(us, SILL[1:])
    if B.fine:
        H += [(a + .72 if i else 0, a - .72 if False else b, 0, 0) for i, (a, b) in enumerate(())]
    field(B, w, H)
    for c in cs:
        pilaster(B, w, c)
    for u in us:
        aedicule(B, w, u, SILL[1])
        for i in (2, 3, 4):
            frame_(B, w, u, SILL[i], hood=i < 4, high=True)


def recess(B, w, mirror=False):
    """plain wall between two pavilions: rows of windows, narrow ones in the corners"""
    L = w.L
    if L < 20:                                      # front: from the porch block on, 12.9, 17.05, 21.2 from its axis
        us, sm = [2.35, 6.5, 10.65], [.45 + .4]
        if mirror:
            us, sm = [L - u for u in us][::-1], [L - u for u in sm]
    else:
        n = 6
        us, sm = [2.95 + (L - 5.9) * i / (n - 1) for i in range(n)], [.85, L - .85]
    second(B, w, us, sm)
    H = holes_(us, SILL[1:]) + holes_(sm, SILL[1:], .33, 1.3)
    field(B, w, H)
    for i in (1, 2, 3, 4):
        for u in us:
            frame_(B, w, u, SILL[i], hood=i == 1, high=True)
        for u in sm:
            tiny(B, w, u, SILL[i])


def centre(B, w):
    """six columns before the wall, three windows between them"""
    f = B.fine
    v = Wall(B, (P[4][0], YW), (P[5][0], YW))
    L = v.L
    c = L / 2
    us = [c - 4.72, c, c + 4.72]
    second(B, w, us)
    with B.paint(TC2, .03):
        B.flat([[(P[4][0], P[4][1]), (P[5][0], P[5][1]), (P[5][0], YW), (P[4][0], YW)]], 33.75, A())
        w.slab(0, w.L, 33.3, 33.75, 0, .12, A(), "F")
    field(B, v, holes_(us, SILL[1:]))
    with B.paint(TC3, .03):
        B.raw([(P[4][0], P[4][1] + .02, ZE), (P[4][0], YW, ZE), (P[5][0], YW, ZE), (P[5][0], P[4][1] + .02, ZE)], [[0, 1, 2, 3]], [[(0, 0), (1.4, 0), (1.4, 20), (0, 20)]], A())
    for u in us:
        aedicule(B, v, u, SILL[1])
        for i in (2, 3, 4):
            frame_(B, v, u, SILL[i], hood=i < 4, high=True)
    r = .68
    for x in (-9.25, -7.2, -2.36, 2.36, 7.2, 9.25):
        X, Y = CX + x, -53.58
        with B.paint(TC2, .03):
            B.box((X, Y, 34.0), (r * 2.7, r * 2.2, .5), A(), faces="xXyZ")
            B.lathe([(r * 1.36, 34.25), (r * 1.40, 34.36), (r * 1.32, 34.48), (r * 1.14, 34.52), (r * 1.12, 34.62), (r * 1.22, 34.70), (r * 1.04, 34.80)] if f else [(r * 1.36, 34.25), (r * 1.04, 34.8)], A(), 20 if f else 10, (X, Y, 0), 180, 360)
        n = 13 if f else 3
        for i in range(n):                           # drums, each of its own tone
            z0, z1 = 34.8 + (ZC - 34.8) * i / n, 34.8 + (ZC - 34.8) * (i + 1) / n
            k = lambda z: r * (1 - .13 * ((z - 34.8) / (ZC - 34.8)) ** 1.6)
            with B.paint(B.rng.choice(PAL), .03):
                B.lathe([(k(z0), z0 + .015), (k(z1), z1 - .015)] + ([(k(z1) - .015, z1)] if f else []), A(), 20 if f else 10, (X, Y, 0), 180, 360)
        with B.paint(TC2, .03):
            B.corinthian(X, Y, ZC, ZE - ZC, r * .87, A(), 180, 360, n=8)


# ------------------------------------------------------------------ the ground floor: cushions of stone and flat arches

def cushions(B, w, u0, u1, z0, z1, n, d=0.0, out=.17, ends=(True, True), tint=TC, mat=None):
    """courses with round edges; every other one is a little shorter"""
    f = B.fine
    H = (z1 - z0) / n
    for i in range(n):
        a, b = z0 + H * i, z0 + H * (i + 1)
        q = .10 if i % 2 else 0
        x0, x1 = u0 + (q if ends[0] else 0), u1 - (q if ends[1] else 0)
        r = [w.P(x0, 0, d - .5), w.P(x0, 0, d), w.P(x1, 0, d), w.P(x1, 0, d - .5)]
        r = [p[:2] for p in r]
        if not ends[0]:
            r = r[1:]
        if not ends[1]:
            r = r[:-1]
        e = out if i % 2 == 0 else out * .8
        pr = [(-.03, a + .02), (e * .62, a + .05), (e, a + .16), (e, b - .16), (e * .62, b - .05), (-.03, b - .02)] if f else [(0, a), (e, a + .1), (e, b - .1), (0, b)]
        k = B.rng.uniform(.94, 1.04)
        with B.paint(tuple(v * k for v in tint), .02):
            B.band(r, pr, mat or A(), closed=False)


def arches(B, w, us, lit=.8, z0=G + .5, low=False):
    """tall openings under round heads, a fan of long stones over each"""
    f = B.fine
    h, zs = .98, 25.75
    edge = [0, *[(a + b) / 2 for a, b in zip(us, us[1:])], w.L]
    m = SF.HALL
    for i, u in enumerate(us):
        a, b = edge[i], edge[i + 1]
        with B.paint(TC3, .03):
            w.arch(u - h, u + h, z0, zs, A(), .62, None, a, b, Z1, n=10 if f else 6, sill=False)
            w.rect(a, b, G - .05, z0, A())
        for p, q, e in ((a, u - h, (False, True)), (u + h, b, (True, False))):
            if q - p > .15:
                cushions(B, w, p if p > .01 else p, q, z0, zs + .30, 7 if f else 3, 0, .17, e)
        if f:
            with B.paint(TC2, .05):
                B.wedges(w, u, h + .02, zs, 1.02, 7, A(), 0, .14, .24, 1.22, .05)
        else:
            with B.paint(TC2, .05):
                B.wedges(w, u, h + .02, zs, 1.02, 7, A(), 0, .14)
        # glass: a hall with lamps behind it
        g = [(u - h, z0), (u + h, z0), (u + h, zs)] + arc(u, zs, h, 0, 180, 10 if f else 6)[1:-1] + [(u - h, zs)]
        uv = RM(None if low else .75, w=1.3)
        x0, x1 = min(q[0] for q in uv), max(q[0] for q in uv)
        y0, y1 = min(q[1] for q in uv), max(q[1] for q in uv)
        with B.paint((1, 1, 1), 0):
            B.raw([w.P(x, z, -.60) for x, z in g], [list(range(len(g)))], [[(x0 + (x - u + h) / (2 * h) * (x1 - x0), y0 + (z - z0) / (zs + h - z0) * (y1 - y0)) for x, z in g]], rooms_mat())
        with B.paint(FRAME, 0):
            for x in (u - h + .04, u, u + h - .04):
                w.slab(x - .04, x + .04, z0, zs + (h if x == u else 0), -.60, -.50, TIN(), "FLR" if f else "F")
            for z in ((z0 + .05, z0 + 1.0, zs) if f else (zs,)):
                w.slab(u - h, u + h, z - .045, z + .045, -.60, -.51, TIN(), "FTB" if f else "F")


def openings(k, L):
    """where the tall openings of a piece of the ground floor are, along it"""
    if k == "pav":
        return [L * t for t in (.17, .5, .83)]
    n = (7 if L > 20 else 3) if k == "rec" else max(1, round(L / 5.0))
    return [L * (j + .5) / n for j in range(n)]


def groundfloor(B):
    for i, k in enumerate(KIND):
        a, b = P[i], P[(i + 1) % len(P)]
        w = Wall(B, a, b)
        L = w.L
        if i == 4:                                   # behind the porch
            with B.paint(TC3, .03):
                w.rect(0, L, G - .5, Z1, A())
            continue
        if k == "x":
            with B.paint(TC, .03):
                w.rect(0, L, G - .1, Z1, A())
            cushions(B, w, 0, L, G + .5, 26.05, 7 if B.fine else 3, 0, .17, (False, False))
            continue
        back = 14 <= i <= 22
        arches(B, w, openings(k, L), low=back)
    f = B.fine
    band_(B, [(.02, G - .45), (.24, G - .40), (.28, G - .30), (.28, G + .30), (.20, G + .42), (0, G + .5)] if f else [(.0, G - .45), (.26, G - .35), (.26, G + .3), (0, G + .5)], TC2)
    band_(B, [(0, 28.15), (.06, 28.2), (.06, 28.62), (.12, 28.68), (.12, 28.95), (.20, 29.0), (.32, 29.12), (.52, 29.2), (.54, 29.42), (.62, 29.55), (.62, 29.62), (.10, 29.82), (0, 29.9)] if f else [(0, 28.2), (.12, 28.6), (.12, 29.0), (.56, 29.2), (.62, 29.6), (0, 29.88)], TC2)


def courses(B, w, lo, H, h=.62, gap=.045):
    """the wall under the ground floor in courses of stone, open joints between them; H: openings (u0, u1, z0, z1)"""
    top = G - .46
    n = math.ceil((top - lo) / h)
    for j in range(n):
        z1 = top - j * h
        z0 = max(lo, z1 - h + gap)
        cut = sorted((max(0, a - .06), min(w.L, b + .06)) for a, b, c, d in H if c - .13 < z1 and d + .02 > z0)
        u = 0
        for a, b in [*cut, (w.L, w.L)]:
            if a - u > .12:
                with B.paint(TC, .05):
                    w.slab(u, a, z0, z1, 0, .06, A(), ("F" if j else "FT") + "TB" * (j > 0) + ("L" if u > 0 else "") + ("R" if a < w.L else ""))
            u = max(u, b)


def base(B):
    """under it, where the streets fall away: courses of stone, small windows, doors to the pavement"""
    f = B.fine
    Q = grown(P, .10)
    for i, k in enumerate(KIND):
        if 14 <= i <= 22 or 0 < i < 8:
            continue
        a, b = Q[i], Q[(i + 1) % len(P)]
        w = Wall(B, a, b)
        g0, g1 = (street(*a), street(*b)) if i > 8 else (17.4, 17.4)      # the forecourt falls to the street at both corners of the front
        lo = min(g0, g1)
        H = []
        g = lambda u: g0 + (g1 - g0) * u / w.L
        if k != "x" and i > 8:
            n = max(1, round(w.L / 5.2))
            for j in range(n):
                u = w.L * (j + .5) / n
                s = g(u)
                door = (j % 3 == 1) and G - s > 3.6
                if door:
                    H.append((u - 1.25, u + 1.25, s + .02, s + 2.75, "door"))
                for z in (18.9, 15.5, 12.1):
                    if z > s + (3.1 if door else 1.25):
                        H.append((u - .72, u + .72, z, z + 1.7 if z < 18 else z + 1.55, "win"))
        with B.paint(col("#d0ccc2"), .02):
            B.opening(w, (0, w.L), (lo - 1 - (i > 8), G - .4), [q[:4] for q in H], M.stucco if f else A(), 0, .3)
        if f:
            courses(B, w, lo - 1, [q[:4] for q in H])
        for q in H:
            if q[4] == "win":
                B.window(w, *q[:4], -.28, RM(None), TIN(), FRAME, (.5,), (.55,), .06, .06, None, .05)
                with B.paint(col("#c4c0b5"), .02):
                    w.slab(q[0] - .1, q[1] + .1, q[2] - .12, q[2], 0, .08, M.stucco, "FTB")
            else:
                with B.paint(FRAME, 0):
                    w.rect(*q[:4], DARK(), -.28)
                    if f:
                        for t in (0, .5):
                            w.slab(q[0] + 2.5 * t + .08, q[0] + 2.5 * t + 1.17, q[2] + .06, q[3] - .5, -.28, -.22, TIN(), "FLRT")
                B.window(w, q[0] + .15, q[1] - .15, q[2] + .9, q[3] - .6, -.21, RM(.9), TIN(), FRAME, (.5,), (), .06, .03)
                with B.paint(raw("#23211f"), 0):
                    w.slab(q[0] - .3, q[1] + .3, q[3] + .18, q[3] + .34, 0, 1.15, TIN(), "FLRTB")


# ------------------------------------------------------------------ cornice and roofs

def crown(B):
    f = B.fine
    band_(B, [(-.07, Z1), (-.07, 48.0)], TC3)            # behind the joints: no light through the corners
    band_(B, [(0, 33.3), (.08, 33.34), (.10, 33.52), (.20, 33.58), (.20, 33.70), (0, 33.78)] if f else [(0, 33.3), (.18, 33.5), (.18, 33.72), (0, 33.78)], TC2)
    band_(B, [(0, 47.9), (.05, 47.92), (.05, 48.22), (.09, 48.25), (.09, 48.56), (.15, 48.6), (.17, 48.76), (.02, 48.82), (.02, 49.62), (.08, 49.66), (.12, 49.80), (.12, 50.12), (.32, 50.20), (.36, 50.40), (.40, 50.46), (.40, 50.92)] if f else [(0, 47.9), (.1, 48.0), (.15, 48.75), (.02, 48.85), (.02, 49.62), (.14, 49.9), (.36, 50.4), (.40, 50.92)], TC2)
    band_(B, [(.40, 50.92), (1.16, 50.96), (1.16, 51.22), (1.22, 51.28), (1.24, 51.42), (OV, 51.70), (OV, ZT), (1.18, ZT + .04), (-.35, ZT + .22), (-.45, ZT + .22), (-.45, ZR)] if f else [(.40, 50.92), (1.16, 50.96), (1.18, 51.3), (OV, 51.7), (OV, ZT), (-.35, ZT + .22), (-.45, ZR)], TC3)
    n0 = len(P)
    for i in range(n0):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n0]
        e = P[(i + 2) % n0]
        w = Wall(B, b, c)
        turn = lambda p, q, r: (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0]) > 0
        t0, t1 = turn(a, b, c), turn(b, c, e)                      # outer corners
        u0, u1 = (-1.0 if t0 else 1.0), w.L + (1.0 if t1 else -1.0)
        back = 14 <= i <= 22
        if u1 - u0 > .9:
            n = max(1, round((u1 - u0) / (.98 if f else 1.9)))
            with B.paint(TC2, .06):
                for j in range(n):                                       # brackets
                    u = u0 + (u1 - u0) * (j + .5) / n
                    w.slab(u - .15, u + .15, 50.50, 50.94, .38, 1.06, A(), "FLRB")
        if f and w.L > 1:
            q0, q1 = (-.1 if t0 else .12), w.L + (.1 if t1 else -.12)
            n = round((q1 - q0) / .44)
            with B.paint(TC2, .05):
                w.repeat(q0, q1, n, .25, 49.84, 50.10, .10, .24, A(), "FLRB")
        o0, o1 = (-1.2 if t0 else 1.45), w.L + (1.2 if t1 else -1.45)
        if o1 - o0 > .3:                                              # palmettes along the edge
            n = max(1, round((o1 - o0) / 1.42))
            for j in range(n + 1):
                u = o0 + (o1 - o0) * j / n
                big = (j == 0 and t0) or (j == n and t1)
                if j == n and t1 and not big:
                    continue
                k = 1.35 if big else 1.0
                if not f:
                    with B.paint(TC2, .06):
                        q = [(u - .26 * k, ZT), (u + .26 * k, ZT), (u + .2 * k, ZT + .55 * k), (u, ZT + .98 * k), (u - .2 * k, ZT + .55 * k)]
                        B.raw([w.P(x, z, 1.22) for x, z in q], [list(range(5))], [q], A())
                        B.raw([w.P(x, z, 1.18) for x, z in q[::-1]], [list(range(5))], [q[::-1]], A())
                    continue
                q = [(u - .20 * k, ZT), (u - .34 * k, ZT + .22 * k), (u - .22 * k, ZT + .42 * k), (u - .27 * k, ZT + .62 * k), (u, ZT + 1.04 * k), (u + .27 * k, ZT + .62 * k), (u + .22 * k, ZT + .42 * k), (u + .34 * k, ZT + .22 * k), (u + .20 * k, ZT)]
                m = w.P(u, ZT + .45 * k, 1.36)
                with B.paint(TC2, .08):
                    V = [w.P(x, z, 1.20) for x, z in q] + [m]
                    B.raw(V, [[x + 1, x, 9] for x in range(8)] , [[(q[x + 1]), q[x], (u, ZT + .45)] for x in range(8)], A())
                    B.raw([w.P(x, z, 1.12) for x, z in q], [list(range(9))], [q], A())


ROOMS_UP = [(20.0, -20.0, 37.8, -8.3, 58.9), (24.0, -8.3, 37.8, 9.0, 59.6), (-8.0, -.6, 15.3, 9.0, 59.4), (-3.5, -8.0, 15.0, -.6, 58.6), (28.8, -39.7, 35.9, -31.5, 59.0), (24.0, -51.0, 38.0, -23.0, 53.8), (-23.5, -39.6, -19.5, -33.0, 58.6),
            (-39.0, -20.0, -26.0, -13.4, 55.4), (-33.0, -34.0, -28.0, -22.0, 53.9), (-24.0, -6.5, -15.0, -.5, 57.0)]


def roofs(B, F=None):
    m = F or M.roof
    f = B.fine and not F
    x0, y0, x1, y1 = CORE
    with B.paint(col("#8f8b83"), .03):
        top = Poly(P).buffer(-.4, join_style=2).difference(sbox(*CORE))
        r = list(top.exterior.coords)[:-1]
        g = sorted({x0, x1, *[p[0] for p in r]})
        for a, b in zip(g, g[1:]):
            q = top.intersection(sbox(a, -70, b, 30))
            for h in getattr(q, "geoms", [q]):
                if h.geom_type == "Polygon" and h.area > .01:
                    B.flat([[(x, y) for x, y in orient_(h)]], ZR, m)
        B.flat([rect_ring(*CORE)], 26.8, m)
        B.box((-.8, -21.5, 27.9), (18, 11, 2.4), m, faces="xXyYZ")
    wt = col("#d8d3c8")
    for a, b, c, d, z in ROOMS_UP:
        with B.paint(wt, .03):
            q = [(a, b), (c, b), (c, d), (a, d)]
            if F:
                B.band(q, [(0, ZR), (0, z)], F)
                B.flat([q], z, F)
                continue
            B.band(q, [(0, ZR), (0, z - .3), (.10, z - .25), (.10, z), (-.2, z)], M.stucco)
            B.flat([q], z - .1, M.roof)
        if z > 57 and c - a > 6 and not F:
            for i in range(4):
                w = Wall(B, q[i], q[(i + 1) % 4])
                n = int(w.L / 3.4)
                for zz in ((52.2, 55.6) if z - ZR > 8 else (52.2,)):
                    for j in range(n):
                        u = w.L * (j + .5) / n
                        B.window(w, u - .6, u + .6, zz + .5, zz + 2.2, .02, RM(None), TIN(), FRAME, (), (.5,), .07, .04, None, .05)
    with B.paint(wt, .02):
        B.lathe([(4.3, ZR), (4.3, 61.8), (4.45, 61.9), (4.45, 62.2), (2.4, 63.0), (0, 63.4)], F or M.stucco, 20 if f else 10, (19.5, -1.5, 0))
    # walls of the court
    q = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
    for i in range(4):
        w = Wall(B, q[i], q[(i + 1) % 4])
        with B.paint(wt, .03):
            w.rect(0, w.L, 26.8, ZR + .7, F or M.stucco)
        if not F:
            n = round(w.L / 3.6)
            for z in SILL[(1 if f else 2):]:
                for j in range(n):
                    u = w.L * (j + .5) / n
                    w.rect(u - .6, u + .6, z, z + 1.8, rooms_mat(), .02, RM(None))
                    with B.paint(FRAME, 0):
                        w.rect(u - .6, u + .6, z + .86, z + .94, TIN(), .04)
    if F:
        return
    for x, y, h, st in ((-10.6, -47.5, 11.5, 0), (8.6, -47.5, 14.0, 1)):
        with B.paint(raw("#d2cfc6"), 0):
            B.cyl((x, y, ZR), (x, y, ZR + h), .085, .05, TIN(), 6)
            B.sphere((x, y, ZR + h + .08), .12, BRASS(), 6, 4)
        SF.flag_(B, (x, y), ZR + h - 2.6, ZR + h - .1)


def orient_(h):
    from shapely.geometry.polygon import orient
    return list(orient(h).exterior.coords)[:-1]


# ------------------------------------------------------------------ the porch

XC = -1.15
YF = -61.1
YP = -60.35                                 # wall between the piers
ZF, ZA = 22.45, 28.8                        # its floor, top of the columns


def ionic(B, x, y, z0, z1, r, q=1.0):
    """granite column with scrolls, on a pedestal"""
    f = B.fine
    with B.paint(GR2, .03):
        B.box((x, y, (z0 + G) / 2), (r * 3.0, r * 3.0, z0 - G), M.granite, faces="xXyY")
        B.box((x, y, z0 - .06), (r * 3.25, r * 3.25, .14), M.granite, faces="xXyYzZ")
        B.box((x, y, G + .14), (r * 3.25, r * 3.25, .30), M.granite, faces="xXyYZ")
        zc = z1 - .85 * q
        B.box((x, y, z0 + .09), (r * 2.8, r * 2.8, .18), M.granite, faces="xXyYZ")
        B.lathe([(r * 1.36, z0 + .18), (r * 1.40, z0 + .26), (r * 1.3, z0 + .34), (r * 1.14, z0 + .37), (r * 1.13, z0 + .43), (r * 1.2, z0 + .48), (r * 1.03, z0 + .55), (r, z0 + .62), (r, z0 + (zc - z0) * .36), (r * .87, zc - .10), (r * .93, zc - .08), (r * .93, zc - .03), (r * .86, zc), (r * .86, zc + .28), (r * 1.12, zc + .42), (r * 1.0, zc + .55)] if f
                else [(r * 1.4, z0 + .18), (r, z0 + .6), (r * .86, zc), (r * 1.05, z1 - .2)], M.granite, 20 if f else 10, (x, y, 0))
        B.box((x, y, z1 - .11), (r * 2.55, r * 2.55, .22), M.granite, faces="xXyYz")
        if f:
            for sx in LR:
                for sy in LR:
                    e = (sx * .7071, sy * .7071)
                    SF.volute(B, (x + e[0] * r * 1.42, y + e[1] * r * 1.42, z1 - .50 * q), e, .27 * q, .20, M.granite)
        else:
            B.box((x, y, z1 - .45), (r * 2.9, r * 2.5, .42), M.granite, faces="xXyYz")


def drums(B, x0, x1, y0, y1, z0, z1, n, holes=None, faces=("front",)):
    """a pier of round-edged courses, all the way round"""
    f = B.fine
    H = (z1 - z0) / n
    for i in range(n):
        a, b = z0 + H * i, z0 + H * (i + 1)
        q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        k = B.rng.uniform(.93, 1.05)
        with B.paint(tuple(v * k for v in GR), .02):
            B.band(q, [(-.10, a), (-.08, a + .05), (.06, a + .09), (.13, a + .2), (.13, b - .2), (.06, b - .09), (-.08, b - .05), (-.10, b)] if f else [(-.05, a), (.12, a + .15), (.12, b - .15), (-.05, b)], M.granite)


def porch(B):
    f = B.fine
    m = M.granite
    X = lambda x: XC + x
    hw = 10.2
    w = Wall(B, (X(-hw), YP), (X(hw), YP))
    c = hw
    zd = 25.05
    RI, ZS = 1.85, 25.2
    # wall with the arch and two doorways
    from shapely.geometry.polygon import orient
    g = sbox(c - 7.6, G, c + 7.6, ZA + .05).difference(Poly([(c - RI, G - 1), (c + RI, G - 1), (c + RI, ZS)] + arc(c, ZS, RI, 0, 180, 20 if f else 10)[1:-1] + [(c - RI, ZS)]))
    for s in LR:
        g = g.difference(sbox(c + s * 5.72 - .98, G - 1, c + s * 5.72 + .98, zd))
    with B.paint(GR, .03):
        for h in getattr(g, "geoms", [g]):
            h = orient(h)
            shape(B, w, [list(r.coords)[:-1] for r in (h.exterior, *h.interiors)], m, 0, step=1.3)
        for s in LR:
            w.reveal(c + s * 5.72 - .98, c + s * 5.72 + .98, G, zd, 0, -.9, m, "LRB")
    with B.paint(GR2, .03):
        rim(B, w, [(c - RI, ZS)] + arc(c, ZS, RI, 180, 0, 24 if f else 10)[1:-1] + [(c + RI, ZS)], [(0, -.9), (0, .10), (.10, .16), (.30, .16), (.34, .24), (.44, .24), (.46, 0)] if f else [(0, -.9), (0, .14), (.45, .2), (.46, 0)], m)
        rim(B, w, [(c - RI, G), (c - RI, ZS)], [(0, -.9), (0, .10), (.40, .10), (.40, 0)], m)
        rim(B, w, [(c + RI, ZS), (c + RI, G)], [(0, -.9), (0, .10), (.40, .10), (.40, 0)], m)
        for s in LR:
            w.slab(c + s * (RI + .15) - .38, c + s * (RI + .15) + .38, ZS - .22, ZS + .02, -.3, .26, m, "FLRTB")
        SF.poly(B, w, [(c - .26, ZS + RI - .05), (c + .26, ZS + RI - .05), (c + .42, ZA), (c - .42, ZA)], 0, .42)
        if f:
            B.carve(w, "console", c, ZS + RI + .02, .55, .42, .7, height=1.55, mat=M.relief)
            for s in LR:
                B.sphere(w.P(c + s * 2.05, 28.0, .02), .26, m, 10, 6)
        for s in LR:                                    # over the side doors: a lintel, a mask among leaves
            u = c + s * 5.72
            w.slab(u - 1.22, u - .98, G, zd + .24, 0, .12, m, "FLR"), w.slab(u + .98, u + 1.22, G, zd + .24, 0, .12, m, "FLR"), w.slab(u - .98, u + .98, zd, zd + .24, 0, .12, m, "FB")
            w.slab(u - 1.34, u + 1.34, zd + .55, zd + .78, 0, .30, m, "FLRTB")
            w.slab(u - 1.25, u + 1.25, zd + .24, zd + .55, 0, .08, m, "FLR")
            for q in ((u - 1.28, u - 1.18, 26.05, 28.45), (u + 1.18, u + 1.28, 26.05, 28.45), (u - 1.18, u + 1.18, 28.35, 28.45), (u - 1.18, u + 1.18, 26.05, 26.15)):
                w.slab(*q, 0, .10, m, "FLRTB")
            if f:
                B.carve(w, "cs_orn", u, 26.1, 2.25, .02, 1.5, height=2.25, mat=M.relief)
                B.carve(w, "mask_m", u, 27.0, .95, .16, 1.6, height=1.15, mat=M.relief)
            else:
                B.carve(w, "cs_orn", u, 26.1, 2.25, .02, 1.5, height=2.25, mat=M.relief)
    # the hall behind the doors
    hall = SF.HALL
    v = Wall(B, (X(-7.6), YP + .85), (X(7.6), YP + .85))
    glass_wall(B, v, hall, 7.6 - RI, 7.6 + RI, ZF, ZS + RI, 4, TIN(), FRAME, doors=(1, 2), rails=(25.2,), fine=f, dh=2.5)
    for s in LR:
        u = 7.6 + s * 5.72
        glass_wall(B, v, hall, u - .98, u + .98, ZF, zd, 2, TIN(), FRAME, rails=(24.6,), fine=f, key=1)
    with B.paint(GR2, .03):                          # steps up to the doors, between the pedestals
        for a, b in ((-3.5, 3.5), (-6.8, -5.0), (5.0, 6.8)):
            n = 6
            for i in range(n):
                z = G + (ZF - G) * (i + 1) / n
                y = YP - 1.55 + .32 * i
                q = Wall(B, (X(a), y), (X(b), y))
                q.rect(0, q.L, z - (ZF - G) / n - (.5 if i == 0 else 0), z, m)
                B.flat([rect_ring(X(a), y, X(b), YP + .9 if i == n - 1 else y + .34)], z, m)
    # piers
    for s in LR:
        a, b = sorted((X(s * 7.55), X(s * 10.2)))
        with B.paint(GR2, .03):
            B.box(((a + b) / 2, YF + 1.35, G + .5), (2.65 + .5, 2.7 + .5, 1.6), m, faces="xXyYZ")
            B.box(((a + b) / 2, YF + 1.35, 28.9), (2.65, 2.7, 1.4), m, faces="xXyY")
        drums(B, a, b, YF, YF + 2.7, G + 1.3, 28.2, 7)
        # side of the porch: an arch
        sx = X(s * 10.05)
        q = Wall(B, (sx, YF + 2.7), (sx, P[4][1])) if s > 0 else Wall(B, (sx, P[4][1]), (sx, YF + 2.7))
        L = q.L
        with B.paint(GR, .03):
            q.arch(L / 2 - 1.15, L / 2 + 1.15, G + .1, 25.6, m, .6, None, 0, L, 29.0, n=12 if f else 6)
            B.wedges(q, L / 2, 1.17, 25.6, .8, 9, m, 0, .10, .16)
            q.rect(L / 2 - 1.15, L / 2 + 1.15, G, 26.8, DARK(), -.6)
        with B.paint(FRAME, 0):
            q.rect(L / 2 - 1.15, L / 2 + 1.15, G, 26.8, DARK(), -.58)
        B.window(q, L / 2 - 1.15, L / 2 + 1.15, G + .9, 26.7, -.55, RM(.9), TIN(), FRAME, (.33, .67), (.3, .7), .08, .05)
    # columns
    for s in LR:
        ionic(B, X(s * 7.12), YP - .30, 22.95, ZA, .40, .9)
        ionic(B, X(s * 4.28), YF - .62, 22.95, ZA, .50)
        ionic(B, X(s * 2.86), YP - .30, 22.95, ZA, .40, .9)
    # entablature: forward over the piers and over the middle
    y1, y2, y3 = YF, YP - .55, YF - 1.10
    yb = P[4][1]
    E = [(-10.2, yb), (-10.2, y1), (-7.55, y1), (-7.55, y2), (-5.0, y2), (-5.0, y3), (5.0, y3), (5.0, y2), (7.55, y2), (7.55, y1), (10.2, y1), (10.2, yb)]
    E = [(X(a), b) for a, b in E]
    with B.paint(GR2, .03):
        B.band(E, [(-.45, ZA), (0, ZA), (.0, ZA + .28), (.05, ZA + .30), (.05, ZA + .52), (.10, ZA + .56), (.02, ZA + .62), (.02, ZA + .98), (.12, ZA + 1.04), (.12, ZA + 1.30), (.30, ZA + 1.36), (.34, ZA + 1.44), (.62, ZA + 1.48), (.62, ZA + 1.72), (.72, ZA + 1.80), (.74, ZA + 1.96), (.70, ZA + 2.02), (0, ZA + 2.10), (-.2, ZA + 2.10)] if f
               else [(-.45, ZA), (0, ZA), (.05, ZA + .5), (.02, ZA + .98), (.32, ZA + 1.4), (.62, ZA + 1.48), (.74, ZA + 1.96), (0, ZA + 2.10), (-.2, ZA + 2.1)], m, closed=False)
        for a, b in zip(E, E[1:]):
            q = Wall(B, a, b)
            if q.L > 1.5 and f:
                q.repeat(.15, q.L - .15, max(1, round(q.L / .52)), .26, ZA + 1.10, ZA + 1.44, .08, .46, m, "FLRB")
        r = [(x, y) for x, y in E]
        B.raw([(x, y, ZA) for x, y in ((X(-10.2), y1 + .1), (X(-10.2), yb), (X(10.2), yb), (X(10.2), y1 + .1))], [[0, 1, 2, 3]], [[(0, 0), (4, 0), (4, 12), (0, 12)]], m)
        B.raw([(X(a), b, ZA) for a, b in ((-5.0, y3 + .1), (-5.0, y1 + .1), (5.0, y1 + .1), (5.0, y3 + .1))], [[0, 1, 2, 3]], [[(0, 0), (2, 0), (2, 10), (0, 10)]], m)
        B.flat([r], ZA + 2.08, m)
        # parapet: blocks over the piers, balusters between them
        zt = 32.5
        for a, b, y in ((-10.35, -7.45, y1 - .05), (7.45, 10.35, y1 - .05), (-5.25, -2.75, y3 + .75), (2.75, 5.25, y3 + .75)):
            for z0, z1, e in ((ZA + 2.08, 31.15, .10), (31.15, zt - .22, 0), (zt - .22, zt, .12)):
                B.box((X((a + b) / 2), y + .4, (z0 + z1) / 2), (b - a + 2 * e, .8 + 2 * e, z1 - z0), m, faces="xXyYzZ")
        for a, b, y in ((-7.45, -5.25, y2 + .55), (-2.75, 2.75, y3 + 1.15), (5.25, 7.45, y2 + .55)):
            q = Wall(B, (X(a), y), (X(b), y))
            B.balustrade(q, 0, q.L, ZA + 2.08, zt - ZA - 2.2, m, r=.13, posts=(.12, .12), seg=6, t=.36, rail=.2)
        for s in LR:
            q = Wall(B, (X(s * 10.0), y1 + .8), (X(s * 10.0), yb)) if s > 0 else Wall(B, (X(s * 10.0), yb), (X(s * 10.0), y1 + .8))
            B.balustrade(q, 0, q.L, ZA + 2.08, zt - ZA - 2.2, m, r=.13, posts=(.3, .3), seg=6, t=.36, rail=.2)
    marquee(B)
    flags(B, y3, y1)


def flags(B, y3, y1):
    """a row of poles leaning out over the parapet, a flag on each"""
    m = CLOTH()
    f = B.fine
    C = dict(r="#a3262e", w="#d8d4c9", b="#25356f", g="#1f6b43", y="#d3a52c", k="#1f1d1c", o="#c8682a", l="#6f9ccb")
    T = ["|bwr", "|gwr", "-kry", "|gwo", "|kyr", "-rwb", "-rwr", "-wbr", "|rwr", "-yby", "|byr", "-gyr", "-wrw", "-lwl", "-ryr", "|gwg", "-ybr", "-wgr", "|rwb", "-bwb", "-rgb", "|gyr", "-wwr", "-bly", "|gyg", "-kwr"]
    n = 26 if f else 13
    for i in range(n):
        t = (i + .5) / n * 2 - 1
        x = XC + 10.0 * t
        y = (y3 + 1.0) if abs(t) < .5 else (y1 + .4)
        a = Vector((x, y, 32.35))
        d = Vector((t * .20, -.62, 1.0)).normalized()
        L = 3.7
        with B.paint(raw("#cfccc4"), 0):
            B.cyl(tuple(a), tuple(a + d * L), .032, .024, TIN(), 5 if f else 3)
        if f:
            with B.paint((1, 1, 1), 0):
                B.sphere(tuple(a + d * (L + .04)), .055, BRASS(), 5, 3)
        c = T[i * 26 // n]
        k = 5 if f else 2
        r = B.rng.uniform(0, 6)
        s = Vector((1, -.12, -.18)).normalized()
        H, W = 1.05, 1.62
        top = a + d * (L - .10)
        def pt(u, v):
            q = top - d * H * v + s * W * u
            return q + Vector((0, -1, 0)) * (.13 * math.sin(r + 6.5 * u + v) * u) + Vector((0, 0, -1)) * (.34 * u * u)
        for g in range(3):
            with B.paint(raw(C[c[1 + g]]), 0):
                for j in range(k):
                    if c[0] == "-":
                        u0, u1, v0, v1 = j / k, (j + 1) / k, g / 3, (g + 1) / 3
                    else:
                        if j >= (2 if f else 1):
                            continue
                        e = 2 if f else 1
                        u0, u1, v0, v1 = (g + j / e) / 3, (g + (j + 1) / e) / 3, 0, 1
                    B.raw([pt(u0, v1), pt(u1, v1), pt(u1, v0), pt(u0, v0)], [[0, 1, 2, 3]], [[(u0, v1), (u1, v1), (u1, v0), (u0, v0)]], m)


def marquee(B):
    """black canvas in a wave from the doors to the kerb of the drive, with the name of the house"""
    f = B.fine
    m = CLOTH()
    W, y0, y1 = 4.15, YP - .1, -68.7
    n = 22 if f else 8
    lo = lambda t: 24.85 + .95 * (.5 + .5 * math.cos(math.pi * t))
    hi = lambda t: lo(t) + 1.12
    ts = [-1 + 2 * i / n for i in range(n + 1)]
    BL, CR = raw("#161514"), raw("#d8d3c6")
    X = lambda t: XC + W * t
    def ribbon(y, z0, z1, tint, flip=False):
        with B.paint(tint, 0):
            V = [(X(t), y, z0(t)) for t in ts] + [(X(t), y, z1(t)) for t in ts]
            F = [[i, i + 1, i + n + 2, i + n + 1] for i in range(n)]
            B.raw(V, F if not flip else [q[::-1] for q in F], [[(0, 0), (1, 0), (1, 1), (0, 1)]] * n, m)
    ribbon(y1, lo, hi, BL)
    ribbon(y1 - .012, lambda t: lo(t) + .05, lambda t: lo(t) + .13, CR)
    ribbon(y1 - .012, lambda t: hi(t) - .13, lambda t: hi(t) - .05, CR)
    with B.paint(BL, 0):
        V = [(X(t), y, hi(t)) for y in (y1, y0) for t in ts]
        B.raw(V, [[i, i + 1, i + n + 2, i + n + 1] for i in range(n)], [[(0, 0), (1, 0), (1, 1), (0, 1)]] * n, m)
        # the lining hangs a little between eight bows; pieces so small that they have their light in the corners, long strips had each its own and showed as stripes
        k = 16 if f else 1
        V = [(X(t), y1 + (y0 - y1) * j / k, lo(t) + .28 - .03 * (j % 2)) for j in range(k + 1) for t in ts]
        F = [[a + i, a + i + n + 1, a + i + n + 2, a + i + 1] for a in range(0, k * (n + 1), n + 1) for i in range(n)]
        with B.paint(raw("#9b958a"), 0):
            B.raw(V, F, [[(0, 0), (0, 1), (1, 1), (1, 0)]] * len(F), m)
        for s in LR:
            q = Wall(B, (X(s), y1), (X(s), y0)) if s > 0 else Wall(B, (X(s), y0), (X(s), y1))
            q.rect(0, q.L, lo(1), hi(1), m)
            with B.paint(CR, 0):
                for a, b in ((.05, .13), (.99, 1.07)):
                    q.rect(0, q.L, lo(1) + a, lo(1) + b, m, .012)
            if f:
                with B.paint(CR, 0):
                    u = 2.6 if s < 0 else q.L - 2.6
                    letters(B, q, "FAIRMONT", q.L / 2 - 1.3, lo(1) + .40, .36, .012, .016, m, m, width=2.6, back=False, serif=True)
    if f:
        w = Wall(B, (X(-1), y1), (X(1), y1))
        with B.paint(CR, 0):
            letters(B, w, "FAIRMONT", W - 1.2, 26.14, .42, .012, .018, m, m, width=2.4, back=False, serif=True)
    for s in LR:                                       # posts with gilt spear heads
        for y in (y1 + .10, -64.6):
            x = X(s) - s * .06
            with B.paint(raw("#1b1a19"), 0):
                B.cyl((x, y, G - .4), (x, y, 26.4), .075, .065, IRON(), 8 if f else 5)
                B.lathe([(.16, G - .3), (.16, G + .25), (.11, G + .32), (.11, G + .8), (.08, G + .86)], IRON(), 8 if f else 5, (x, y, 0))
            if f and y < -66:
                with B.paint(raw("#a8843c"), 0):
                    B.lathe([(.09, 26.36), (.13, 26.42), (.09, 26.5), (.14, 26.62), (.15, 26.72), (.08, 26.86), (.03, 27.05), (.0, 27.35)], BRASS(), 8, (x, y, 0))
    with B.paint((1, 1, 1), 0):
        for t in (-.62, 0, .62):
            for y in (-62.6, -65.0, -67.4):
                z = lo(t) + .265
                B.raw([(X(t) + a, y + b, z) for a, b in ((-.17, .17), (.17, .17), (.17, -.17), (-.17, -.17))], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GLOBE())
    if f:                                              # lamps on the pedestals of the piers
        for s in LR:
            x, y = XC + s * 9.0, YF - .62
            with B.paint(raw("#2a2620"), 0):
                B.lathe([(.22, G + 1.3), (.20, G + 1.45), (.08, G + 1.6), (.06, G + 2.5), (.16, G + 2.62)], IRON(), 8, (x, y, 0))
                B.box((x, y, G + .65), (.62, .62, 1.3), M.granite, faces="xXyYZ") if False else None
            with B.paint((1, 1, 1), 0):
                B.sphere((x, y, G + 2.86), .27, GLOBE(), 10, 7)


# ------------------------------------------------------------------ the tower of 1961 and the terrace

def slab_side(B, a, b, z0, floors, z1, foot):
    """fins from the ground to the roof, glass and grey panels between them"""
    f = B.fine
    w = Wall(B, a, b)
    n = 20
    p = w.L / n
    m = PRE()
    with B.paint(CON2, .02):
        w.rect(0, w.L, foot, z0, m)
        w.rect(0, w.L, z0 + 3.0 * floors, z1, m)
    with B.paint(CON, .03):
        for i in range(n + 1):
            u = min(max(p * i, .24), w.L - .24)
            w.slab(u - .20, u + .20, foot, z1 - .8, -.2, .42, m, "FLR" if f else "F" + ("L" if i > n / 2 else "R"))
        w.slab(0, w.L, z1 - .8, z1, -.2, .50, m, "FB")
    for k in range(floors):
        z = z0 + 3.0 * k
        with B.paint(col("#8a887f"), .02):
            w.rect(0, w.L, z, z + 1.0, m, -.10)
        with B.paint(CON, .02):
            w.slab(0, w.L, z + 1.0, z + 1.12, -.2, .06, m, "FTB" if f else "F")
            w.rect(0, w.L, z + 2.72, z + 3.0, m, -.10)
        for i in range(n):
            u0, u1 = p * i + .20, p * (i + 1) - .20
            w.rect(u0, u1, z + 1.12, z + 2.72, rooms_mat(), -.18, RT(None))
            with B.paint(FRAME, 0):
                w.rect((u0 + u1) / 2 - .03, (u0 + u1) / 2 + .03, z + 1.12, z + 2.72, TIN(), -.14)
                if f:
                    w.rect(u0, u1, z + 1.60, z + 1.65, TIN(), -.14)


def tower(B):
    f = B.fine
    x0, y0, x1, y1 = TW
    slab_side(B, (x0, y1), (x0, y0), 8.0, 29, 95.9, -1.3)
    slab_side(B, (x1, y0), (x1, y1), 23.0, 24, 95.9, 17.0)
    m = PRE()
    ZP = 102.0
    # blind ends: joints of the slabs, a row of small windows, a balcony at the top
    for a, b, lo in (((x0, y0), (x1, y0), 28.0), ((x1, y1), (x0, y1), -1.0)):
        w = Wall(B, a, b)
        zt = ZP if a[1] == y0 else 95.9
        n = int((zt - lo) / 6)
        front = a[1] == y0
        c = w.L * .74
        H = [(c - .85, c + .85, z, z + 1.35, 1) for z in [32.0 + 3.0 * i for i in range(20)]] if front else []
        with B.paint(CON, .02):
            B.opening(w, (0, w.L), (lo, zt), [q[:4] for q in H], m, 0, .25)
            for i in range(1, n + 1 if f else 1):
                w.slab(0, w.L, lo + 6.0 * i, lo + 6.0 * i + .05, -.05, .015, m, "F")
        for q in H:
            B.window(w, *q[:4], -.22, RT(None), TIN(), raw("#c9c6bd"), (.5,), (), .07, .06)
        if front:
            with B.paint(CON2, .02):
                w.slab(c - 2.2, c + 2.2, 94.6, 94.85, 0, 1.4, m, "FLRTB")
                for u in np.linspace(c - 2.15, c + 2.15, 15 if f else 3):
                    w.slab(u - .02, u + .02, 94.85, 95.8, 1.34, 1.38, TIN(), "FLR")
                w.slab(c - 2.2, c + 2.2, 95.8, 95.87, 1.32, 1.40, TIN(), "FTB")
            B.window(w, c - 1.4, c + 1.4, 94.9, 97.2, .02, RT(.9), TIN(), FRAME, (.5,), (), .08, .05)
    # the room on the roof
    ym = 31.6
    with B.paint(CON, .02):
        for a, b in (((x1, y0), (x1, ym)), ((x1, ym), (x0, ym)), ((x0, ym), (x0, y0))):
            w = Wall(B, a, b)
            w.rect(0, w.L, 95.8, 97.0, m), w.rect(0, w.L, 100.2, ZP, m)
            n = 6
            for i in range(n):
                B.window(w, w.L * i / n + .12, w.L * (i + 1) / n - .12, 97.0, 100.2, -.1, RT(.7), TIN(), FRAME, (.5,), (), .10, .08)
                w.slab(w.L * i / n - .12, w.L * i / n + .12, 97.0, 100.2, -.1, .1, m, "FLR")
        B.flat([rect_ring(x0, y0, x1, ym)], ZP - .3, M.roof)
        B.flat([rect_ring(x0, ym, x1, y1)], 95.2, M.roof)
        B.band([(x0, y0), (x1, y0), (x1, ym), (x0, ym)], [(0, ZP - .1), (.12, ZP - .1), (.12, ZP + .15), (-.3, ZP + .15), (-.3, ZP - .3)], m)
        B.band([(x1, ym), (x1, y1), (x0, y1), (x0, ym)], [(0, 95.8), (.05, 95.9), (-.3, 95.9), (-.3, 95.2)], m, closed=False)
    if f:
        with B.paint(raw("#cfccc4"), 0):
            q = [(x0 + .3, y0 + .3), (x1 - .3, y0 + .3), (x1 - .3, ym - .3), (x0 + .3, ym - .3), (x0 + .3, y0 + .3)]
            for z in (ZP + .6, ZP + 1.1):
                B.tube([(x, y, z) for x, y in q], .03, TIN(), 3)
            for a, b in zip(q, q[1:]):
                n = int(math.dist(a, b) / 1.6)
                for i in range(n):
                    x, y = a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n
                    B.tube([(x, y, ZP), (x, y, ZP + 1.1)], .025, TIN(), 3)
    with B.paint(CON2, .03):                           # link to the old house
        B.band([(-25.5, 10.4), (-25.5, 17.0), (-41.6, 17.0), (-41.6, 10.4)], [(0, 2), (0, 30.1), (-.3, 30.1), (-.3, 29.6)], M.stucco, closed=False)
        w = Wall(B, (x0, y0), (-41.3, y0))
        w.rect(0, w.L, 2, 28.4, m)
        B.flat([rect_ring(-41.6, 10.4, -25.5, 17.0)], 29.7, M.roof)


def terrace(B):
    """garden over the garage: brown brick to Powell and California, stone at the top"""
    f = B.fine
    x0 = TW[2]
    path = [(PX, 10.4), (PX, PY), (x0, PY)]
    zt = [(0, 29.6, 22.9), (29.6, 45.9, 27.9)], [(0, 19.4, 27.9), (19.4, 63.0, 23.2)]
    bm = M.brick
    st = col("#b9ad98")
    for k in range(2):
        w = Wall(B, path[k], path[k + 1])
        for a, b, z in zt[k]:
            g = lambda u: street(*w.P(u, 0)[:2])
            n = max(1, round((b - a) / 6.4))
            p = (b - a) / n
            H = []
            for i in range(n):
                u, s = a + p * (i + .5), g(a + p * (i + .5))
                if k == 1 and z < 25 and i in (1, 2):
                    H.append((u - 2.6, u + 2.6, g(u + (2.6 if k else -2.6)) - .1, s + 3.6, "gate"))
                elif i % 2 == (1 if k == 0 else 0):
                    H.append((u - 1.3, u + 1.3, s + .05, s + 2.9, "door"))
                if z > 25:
                    H.append((u - 1.0, u + 1.0, 23.9, 25.9, "win"))
            lo = min(g(a), g(b)) - 1
            with B.paint(BRK, .03):
                B.opening(w, (a, b), (lo, z - .7), [q[:4] for q in H], bm, 0, .45)
                for i in range(n + 1):
                    u = min(max(a + p * i, a + .45), b - .45)
                    w.slab(u - .42, u + .42, lo, z - .7, 0, .16, bm, "FLR")
            with B.paint(st, .03):
                p0, p1 = (.22 if k and a == 0 else 0), (.22 if not k and b > 40 else 0)
                w.slab(a - p0 * .6, b + p1 * .6, z - 1.25, z - .75, 0, .14, M.stone, "FTB")
                w.slab(a - p0, b + p1, z - .7, z, -.35, .22, M.stone, "FTBLR")
                for i in range(n):
                    u = a + p * (i + .5)
                    w.slab(a + p * i, a + p * (i + 1), g(u) + 3.95, g(u) + 4.2, 0, .12, M.stone, "FTB")
                    if f and (i + k) % 2 == 0 and z - g(u) > 11:
                        B.carve(w, "oval", u, g(u) + 6.2, 2.5, .02, 1.2, height=3.5, mat=M.relief)
            for q in H:
                if q[4] == "win":
                    B.window(w, *q[:4], -.40, RM(None), TIN(), FRAME, (.5,), (.6,), .07, .06)
                elif q[4] == "door":
                    B.window(w, q[0], q[1], q[2], q[3], -.40, RM(.8), TIN(), FRAME, (.33, .67), (.75,), .08, .07)
                    with B.paint(raw("#23211f"), 0):
                        w.slab(q[0] - .3, q[1] + .3, q[3] + .12, q[3] + .3, 0, 1.2, TIN(), "FLRTB")
                else:                                  # way into the garage: a lit cave
                    with B.paint(col("#6f6b62"), .02):
                        d = -6.0
                        B.raw([w.P(q[0], q[2], -.45), w.P(q[0], q[2], d), w.P(q[0], q[3], d), w.P(q[0], q[3], -.45)], [[0, 1, 2, 3]], [[(0, 0), (6, 0), (6, 3), (0, 3)]], M.stucco)
                        B.raw([w.P(q[1], q[2], -.45), w.P(q[1], q[2], d), w.P(q[1], q[3], d), w.P(q[1], q[3], -.45)][::-1], [[0, 1, 2, 3]], [[(0, 0), (6, 0), (6, 3), (0, 3)]], M.stucco)
                        w.rect(q[0], q[1], q[2], q[3], M.stucco, d)
                        B.raw([w.P(q[0], q[3], -.45), w.P(q[1], q[3], -.45), w.P(q[1], q[3], d), w.P(q[0], q[3], d)][::-1], [[0, 1, 2, 3]], [[(0, 0), (5, 0), (5, 6), (0, 6)]], M.stucco)
                        B.raw([w.P(q[0], q[2] + .12, 0), w.P(q[1], q[2] + .12, 0), w.P(q[1], q[2] + .12, d), w.P(q[0], q[2] + .12, d)], [[0, 1, 2, 3]], [[(0, 0), (5, 0), (5, 6), (0, 6)]], M.stucco)
                    with B.paint((1, 1, 1), 0):
                        for e in (-1.6, -4.0):
                            B.raw([w.P((q[0] + q[1]) / 2 + s, q[3] - .02, e + t) for s, t in ((-1.1, .12), (-1.1, -.12), (1.1, -.12), (1.1, .12))], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], GLOBE())
    with B.paint(BRK, .03):                           # short returns to the old house and to the tower
        for a, b, lo, hi in (((40.2, 10.4), (PX, 10.4), 10.4, 22.9), ((x0, PY), (x0, PY - 1.0), .5, 23.2)):
            Wall(B, a, b).rect(0, math.dist(a, b), lo, hi, bm)
    # its top
    with B.paint(col("#a39a8c"), .03):
        B.flat([rect_ring(x0, 8.0, 22.3, PY)], 22.2, M.stone)
        B.flat([rect_ring(22.3, 8.0, PX, 40.0)], 22.0, M.roof)
        B.flat([rect_ring(22.3, 40.0, PX, PY)], 27.1, M.roof)
        for a, b in (((22.3, 40.0), (PX, 40.0)), ((22.3, PY), (22.3, 40.0))):
            w = Wall(B, a, b)
            w.rect(0, w.L, 22, 27.8, bm)
        B.box((26.4, 26, 23.4), (4.4, 28, 2.8), M.stucco, faces="xXyYZ")
    green = lambda: plain("lm_green", "#ffffff", .95, 0)
    for a, b, c, d in ((-17, 14, -3, 27), (1, 14, 17, 27), (-17, 32, -3, 50), (1, 32, 17, 50)):
        with B.paint(col("#a39a8c"), .02):
            B.band(rect_ring(a, b, c, d), [(0, 22.1), (0, 22.6), (-.25, 22.6), (-.25, 22.4)], M.stone)
        with B.paint(col("#4c5a30"), .06):
            B.flat([rect_ring(a + .2, b + .2, c - .2, d - .2)], 22.45, green())
        with B.paint(col("#39482a"), .08):
            for x, y, sx, sy in ((a + .9, (b + d) / 2, 1.0, d - b - 2), (c - .9, (b + d) / 2, 1.0, d - b - 2), ((a + c) / 2, b + .9, c - a - 2, 1.0), ((a + c) / 2, d - .9, c - a - 2, 1.0)):
                B.box((x, y, 23.0), (sx, sy, 1.2), green(), faces="xXyYZ")


def build(B):
    groundfloor(B)
    base(B)
    for i, k in enumerate(KIND):
        a, b = P[i], P[(i + 1) % len(P)]
        w = Wall(B, a, b)
        if k == "pav":
            pavilion(B, w)
        elif k == "ctr":
            centre(B, w)
        elif k in ("rec", "rec2", "mid"):
            if k == "rec":
                recess(B, w, i == 2)
            else:
                n = 2 if k == "rec2" else 7
                us = [w.L * (j + .5) / n for j in range(n)]
                second(B, w, us)
                field(B, w, holes_(us, SILL[1:]))
                for z in range(1, 5):
                    for u in us:
                        frame_(B, w, u, SILL[z], high=True, hood=False, key=False)
        else:
            second(B, w, [])
            if i in (3, 5):                         # sides of the block with the columns
                v = Wall(B, (a[0], YW), b) if i == 5 else Wall(B, a, (b[0], YW))
                field(B, v, [])
            else:
                field(B, w, [])
    log("fronts")
    crown(B)
    roofs(B)
    porch(B)
    tower(B)
    terrace(B)


def far(B):
    F = far_mat()
    B.band(P, [(.1, 0), (.1, G), (.15, G + .5), (.10, 28.3), (.55, 29.2), (.55, 29.6), (0, 29.9), (0, 48), (.1, 49.6), (.4, 50.4), (.4, 50.9), (OV, 51.3), (OV, ZT), (1.2, ZT + .7), (-.4, ZT + .1), (-.4, ZR)], F)
    roofs(B, F)
    w = Wall(B, (XC - 10.2, YF), (XC + 10.2, YF))
    B.band([(XC - 10.2, P[4][1]), (XC - 10.2, YF), (XC + 10.2, YF), (XC + 10.2, P[4][1])], [(0, G - 1), (0, 29), (.7, 30.3), (.7, 30.9), (0, 31), (0, 32.5), (-.4, 32.5), (-.4, 30.9)], F, closed=False)
    B.flat([rect_ring(XC - 10.2, YF, XC + 10.2, P[4][1])], 30.9, F)
    B.box((XC, -64.7, 25.6), (8.3, 8.0, 1.4), F, faces="xXyzZ")
    x0, y0, x1, y1 = TW
    q = rect_ring(*TW)
    B.band(q, [(.3, -1), (.3, 95.9), (-.2, 95.9), (-.2, 95.2)], F)
    B.flat([q], 95.3, F)
    q = rect_ring(x0, y0, x1, 31.6)
    B.band(q, [(.02, 95), (.02, 102.1)], F)
    B.flat([q], 102.0, F)
    for a, b, z in (((PX, 10.4), (PX, 40.0), 22.9), ((PX, 40.0), (PX, PY), 27.9), ((PX, PY), (22.3, PY), 27.9), ((22.3, PY), (x1, PY), 23.2), ((22.3, 40.0), (PX, 40.0), 27.9), ((22.3, PY), (22.3, 40.0), 27.9)):
        Wall(B, a, b).rect(0, math.dist(a, b), 0, z, F)
    B.flat([rect_ring(x1, 8.0, 22.3, PY)], 22.4, F)
    B.flat([rect_ring(22.3, 8.0, PX, 40.0)], 22.4, F)
    B.flat([rect_ring(22.3, 40.0, PX, PY)], 27.6, F)
    B.band([(-25.5, 10.4), (-25.5, 17.0), (-41.6, 17.0), (-41.6, 10.4)], [(0, 2), (0, 30.1)], F, closed=False)
    B.flat([rect_ring(-41.6, 10.4, -25.5, 17.0)], 30.1, F)


def night():
    """warm floods on the cornice of the ground floor, light in the porch and under the canopy"""
    L = []
    for i, k in enumerate(KIND):
        if k == "x" or 14 <= i <= 22:
            continue
        a, b = P[i], P[(i + 1) % len(P)]
        w = Wall(None, a, b)
        if i != 4:                                     # what comes out of the lit halls: on the reveals, on the ground, and from there back at the stone between the openings
            for u in openings(k, w.L):
                L.append(dict(at=w.P(u, 24.2, -.46), to=w.P(u, 23.6, 5), lm=2600, area=(1.8, 4.2), color="#ffe2b8"))
        if k == "pav":
            for c in (.8, .8 + (w.L - 1.6) / 3, .8 + (w.L - 1.6) * 2 / 3, w.L - .8):
                L.append(dict(at=w.P(c, 30.05, .95), to=w.P(c, 42, .1), cd=3600, cone=60, blend=1.0, size=.08, color="#ffdcae"))
        elif k == "ctr":
            for x in (-9.25, -7.2, -4.7, -2.36, 0, 2.36, 4.7, 7.2, 9.25):
                L.append(dict(at=(CX + x, -56.4, 31.4), to=(CX + x, -53.4, 41), cd=4200, cone=70, blend=1.0, size=.08, color="#ffdcae"))
        else:
            n = max(2, round(w.L / 4.4))
            for j in range(n):
                u = w.L * (j + .5) / n
                L.append(dict(at=w.P(u, 30.05, .95), to=w.P(u, 41, .1), cd=2600, cone=76, blend=1.0, size=.08, color="#ffdcae"))
    for x in (-5.7, 0, 5.7):
        L.append(dict(at=(XC + x, YP + .4, 24.8), to=(XC + x, YP - 2, G), lm=1800, size=.3, color="#ffd49a"))
    for t in (-.62, 0, .62):
        for y in (-62.6, -65.0, -67.4):
            L.append(dict(at=(XC + 4.15 * t, y, 24.95), to=(XC + 4.15 * t, y, 20), cd=780, cone=112, blend=1.0, size=.12, color="#ffd9a4"))   # 150 to 200 lux on the drive
    for s in LR:
        L.append(dict(at=(XC + s * 9.0, YF - .75, G + 2.86), to=(XC + s * 9.0, YF, G + 3), lm=900, size=.27, color="#ffdcae", cone=170))
        L.append(dict(at=(XC + s * 5.7, YF - 2.6, G + .5), to=(XC + s * 5.7, YP, 28), cd=1300, cone=90, blend=1.0, size=.1, color="#ffdcae"))
    return dict(lamps=L, floor=[(XC - 7.5, -70.4, XC + 7.5, -63.5, G - .01), (-42.1, -63.4, XC - 10.3, -51.7, G - .06), (XC + 10.3, -63.4, 40.3, -51.7, G - .06)])


def heed(p):
    import weather as WE
    street_ = p["n"][1] < -.7 or abs(p["n"][0]) > .7
    return WE.street(p, G + 9, .30) * (1.0 if street_ else .30)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.7, repairs=.35, q=62))
V = [(-28, 12, 210, (0, 0, 45), 46), (40, 8, 150, (10, -10, 32), 50), (150, 32, 230, (0, 5, 40), 46)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((62, -82, 1.7), (14, -40, 32), 66, 0), ((-2, -90, 1.7), (-1, -55, 33), 66, 0), ((9.5, -72, 1.7), (-3, -60, 26), 78, 0), ((44.8, -26, 1.7), (40, -40, 25), 82, 0), ((-70, -84, 1.7), (-24, -10, 48), 74, 0), ((66, 74, 1.7), (10, 30, 30), 74, 0),
        ((62, -82, 1.7), (14, -40, 32), 66, 1), ((9.5, -72, 1.7), (-3, -60, 26), 78, 1), ((-110, 110, 100), (0, 0, 40), 46, 0), ((14, -74, 40), (0, -54, 41), 60, 0), ((-16, -76, 1.7), (-29, -52, 27), 66, 1), ((-56, -66, 1.7), (-41, -46, 21), 70, 0), ((52, -62, 1.7), (40, -46, 21), 70, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    wear = dict(**WEAR, floods=dict(night(), size=1024))
    if flag("count"):
        seen = counted(["groundfloor", "arches", "cushions", "base", "pavilion", "recess", "centre", "second", "field", "aedicule", "frame_", "tiny", "pilaster", "capital", "crown", "roofs", "porch", "ionic", "drums", "flags", "marquee", "tower", "slab_side", "terrace", "ground"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a_, b_) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a_, b_)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else wear)
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)), sun=(-32, 38))
        sys.exit()
    publish(S, build, far, V, footprint=[(-43.4, -54.5), (XC - 10.6, -54.5), (XC - 10.6, -62.4), (XC + 10.6, -62.4), (XC + 10.6, -54.5), (41.7, -54.5), (42.0, PY), (-43.4, PY)], extrude=1.4, reach=6.3, far_size=2048, size=(900, 700), mid=110, to=600, wear=wear)
