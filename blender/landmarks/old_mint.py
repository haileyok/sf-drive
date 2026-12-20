"""Old Mint, 1874, Fifth Street: granite base, sandstone above, a Doric portico of six columns on a high flight of steps, pilasters on the corner blocks, two brick stacks.

  tools/b.sh old_mint.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Outline, eaves, ridge, court, stacks and steps from the lidar of 2023; bays, storeys and entablature measured on one straight-on and one corner photograph."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("old_mint", 773.55, 497.94, math.degrees(.7826), 8.95, "lidar 2023; front = Fifth Street")
AX = .7                                 # the middle of the house in the frame of the site
A = lambda: M.ashlar
SAND, SAND2, SAND3 = col("#9d937f"), col("#a59b87"), col("#8f856f")
GRAN = col("#8b8475")
FR = raw("#34393a")                     # sashes
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
LAMP = lambda: plain("mint_lamp_glow", "#f2efe6", .25, 0, "#fff0d8", 9.0)
RM = Rooms(74, .30, .75)
HALL = Rooms(75, 1.0, -1)
ZB, ZA, ZF, ZC, ZK, ZT = 4.6, 14.2, 14.76, 15.75, 16.35, 16.65   # base, foot of the architrave, frieze, bed mould, corona, top of the gutter
MD = 1.23                               # from mutule to mutule
R = .335                                # slope of the central roof
RZ = 20.2
W3 = ((1.95, 3.85), (5.4, 8.4), (10.75, 13.5))
#   the walls of one half, front to back; p = with pilasters, r = plain
PT = [(9.3, -23.5), (9.3, -20.15), (21.7, -20.15), (21.7, -24.0), (33.7, -24.0), (33.7, -11.8), (30.2, -11.8), (30.2, 14.1), (33.7, 14.1), (33.7, 26.1), (21.7, 26.1), (21.7, 25.6), (9.5, 25.6), (9.5, 29.8), (0, 29.8)]
KD = "r r p p p p r p p p p r p p".split()
WIN = [[1.6], [2.1, 6.2, 10.3], [1.45], [2.41, 6.0, 9.59], [2.45, 6.1, 9.75], [2.2], [25.9 * (i + .5) / 7 for i in range(7)], [1.3], [2.41, 6.0, 9.59], [2.41, 6.0, 9.59], [], [1.9, 6.1, 10.3], [2.1], [2.3, 5.9]]


def out(k):
    """the line of walls moved out: k = {kind: metres}; all corners are square"""
    V = [Vector(p) for p in PT]
    n = [Vector(((b - a).normalized().y, -(b - a).normalized().x)) * k[q] for (a, b), q in zip(zip(V, V[1:]), KD)]
    o = [V[0] + n[0]]
    for i in range(1, len(V) - 1):
        o.append(V[i] + n[i - 1] + n[i])
    o.append(V[-1] + n[-1])
    return [(p.x, p.y) for p in o]


PE = [(0, -27.5), (9.6, -27.5)] + [(9.6, -20.15)] + out(dict(p=.25, r=0))[2:]
PB = [(10.35, -27.95), (10.35, -20.27)] + out(dict(p=.42, r=.12))[2:]
FLAT = (2, 7, 12)                       # sides of PE without triglyphs


# ------------------------------------------------------------------ parts

PIL = [(.16, 4.60), (.16, 4.80), (.12, 4.84), (.15, 4.90), (.14, 4.96), (.06, 5.0), (.09, 5.08), (0, 5.16), (0, 9.4), (0, 13.36), (.035, 13.38), (.035, 13.45), (0, 13.47), (0, 13.68), (.05, 13.71), (.15, 13.86), (.17, 13.92), (.21, 13.94), (.21, 14.09), (.25, 14.12), (.25, 14.2), (-.05, 14.2)]


def pilaster(B, pts):
    """pts: its outline from the wall round to the wall, seen from above"""
    B.band(pts, PIL, A(), closed=False)


def flat_pil(B, w, c, b, d=.25):
    pilaster(B, [w.P(u, 0, e)[:2] for u, e in ((c - b / 2, -.02), (c - b / 2, d), (c + b / 2, d), (c + b / 2, -.02))])


def corner_pil(B, w1, w2, b=1.22, d=.25):
    p, q = w1.P(w1.L, 0, d), w2.P(0, 0, d)
    c = (p[0] + q[0] - w1.b.x, p[1] + q[1] - w1.b.y)
    pilaster(B, [w1.P(w1.L - b, 0, -.02)[:2], w1.P(w1.L - b, 0, d)[:2], c, w2.P(b, 0, d)[:2], w2.P(b, 0, -.02)[:2]])


def sash(B, w, c, b, z0, z1, d=0.0, lit=None, deep=.42, bars=True):
    """two sashes, the upper one in front, two panes each"""
    zm = z0 + (z1 - z0) * .5
    cell = RM(lit)
    B.window(w, c - b / 2, c + b / 2, z0, z1, d - deep, cell, TIN(), FR, (.5,), (), .075, .09, None, .035)
    with B.paint(FR, 0):
        if B.fine:
            w.slab(c - b / 2 + .07, c + b / 2 - .07, zm - .035, zm + .04, d - deep, d - deep + .12, TIN(), "FTB")
            w.slab(c - b / 2 + .07, c - b / 2 + .12, zm, z1 - .07, d - deep + .01, d - deep + .11, TIN(), "FR")
            w.slab(c + b / 2 - .12, c + b / 2 - .07, zm, z1 - .07, d - deep + .01, d - deep + .11, TIN(), "FL")
        else:
            w.rect(c - b / 2 + .07, c + b / 2 - .07, zm - .04, zm + .04, TIN(), d - deep + .035)


def sill(B, w, c, b, z, d=0.0):
    w.slab(c - b / 2 - .12, c + b / 2 + .12, z - .17, z + .01, d - (.3 if B.fine else 0), d + .11, A(), "FLRTB" if B.fine else "FTB")


def triglyph(B, w, c, d=0.0):
    b = .50
    if not B.fine:
        w.slab(c - b / 2, c + b / 2, ZF, ZC, d, d + .06, A(), "FLR")
        return
    w.rect(c - b / 2, c + b / 2, ZF, ZC - .1, A(), d + .02)
    for k in (-1, 0, 1):
        w.slab(c + k * .175 - .058, c + k * .175 + .058, ZF, ZC - .1, d + .02, d + .075, A(), "FLR")
    w.slab(c - b / 2 - .01, c + b / 2 + .01, ZC - .1, ZC, d, d + .09, A(), "FLRB")


def guttae(B, w, c, d=0.0):
    w.slab(c - .25, c + .25, ZF - .17, ZF - .10, d, d + .07, A(), "FLRB")
    if B.fine:
        for k in range(6):
            u = c + (k - 2.5) * .083
            w.slab(u - .024, u + .024, ZF - .225, ZF - .17, d + .01, d + .06, A(), "FLRB")


def mutule(B, w, c, d=0.0, b=.52):
    w.slab(c - b / 2, c + b / 2, ZC + .13, ZC + .31, d + .1, d + .74, A(), "FLRB")
    if B.fine:
        w.slab(c - b / 2 - .025, c + b / 2 + .025, ZC + .25, ZC + .31, d + .1, d + .77, A(), "FLRB")


def stations(L, a=.26, b=.26):
    n = max(1, round((L - a - b) / MD))
    return [a + (L - a - b) * i / n for i in range(n + 1)]


def spread(w, us, tone=.05):
    """each its own shade of stone"""
    for u in us:
        t = w.B.tint
        w.B.tint = tuple(v * (1 + w.B.rng.uniform(-tone, tone)) for v in t)
        yield u
        w.B.tint = t


def candelabra(B, x, y, z, h=3.2):
    """cast iron post with four globes round one"""
    ir = IRON()
    with B.paint(raw("#1c1e1d"), 0):
        B.lathe([(.36, 0), (.36, .10), (.30, .16), (.33, .30), (.22, .44), (.15, .52), (.19, .60), (.13, .70), (.12, 1.3), (.10, h - .95), (.15, h - .90), (.15, h - .82), (.10, h - .76), (.07, h - .42), (.12, h - .38), (.12, h - .33)], ir, 10, (x, y, z))
        for k in range(4):
            a = math.radians(45 + 90 * k)
            c, s = math.cos(a), math.sin(a)
            q = [(.08, h - .84), (.20, h - .92), (.33, h - .86), (.36, h - .74)]
            B.tube([(x + r * c, y + r * s, z + t) for r, t in q], .028, ir, 5)
            B.lathe([(.03, -.06), (.09, 0), (.09, .03)], ir, 6, (x + .36 * c, y + .36 * s, z + h - .74))
    m = LAMP()
    with B.paint((1, 1, 1), 0):
        for dx, dy, dz in [(0, 0, h - .16)] + [(.36 * math.cos(math.radians(45 + 90 * k)), .36 * math.sin(math.radians(45 + 90 * k)), h - .54) for k in range(4)]:
            B.sphere((x + dx, y + dy, z + dz), .18, m, 10 if B.fine else 6, 6 if B.fine else 4)


def globe(B, w, u, z, d=0.0):
    with B.paint(raw("#1c1e1d"), 0):
        w.slab(u - .07, u + .07, z - .5, z - .1, d, d + .04, IRON(), "FLRTB")
        B.tube([w.P(u, z - .42, d + .03), w.P(u, z - .46, d + .2), w.P(u, z - .24, d + .26)], .02, IRON(), 5)
    with B.paint((1, 1, 1), 0):
        B.sphere(w.P(u, z, d + .26), .16, LAMP(), 10 if B.fine else 6, 6 if B.fine else 4)


def pipe(B, pts, r=.024):
    with B.paint(raw("#3a2f29"), 0):
        B.tube(pts, r, IRON(), 6)


# ------------------------------------------------------------------ one half

def walls(B):
    m = A()
    pb = PB
    # base of granite
    for i in range(len(pb) - 1):
        w = Wall(B, pb[i], pb[i + 1])
        if i == 0:
            with B.paint(GRAN, .04):
                w.rect(0, w.L, -.6, ZB - .5, m)
            continue
        w0 = Wall(B, PT[i], PT[i + 1])
        sh = (Vector(PT[i]) - Vector(pb[i])).dot(w0.t)
        H = [(u + sh - .62, u + sh + .62, *W3[0]) for u in WIN[i] if not (i == 1 and u < 2.5)]
        if i == len(pb) - 2:
            H = [h for h in H if h[1] < w.L]
        with B.paint(GRAN, .04):
            B.opening(w, (0, w.L), (-.6, ZB - .5), H, m, 0, .38)
            for h in spread(w, H, .04):
                sill(B, w, (h[0] + h[1]) / 2, 1.24, h[2])
        for h in H:
            sash(B, w, (h[0] + h[1]) / 2, 1.24, h[2], h[3], 0, RM.r.random() < .5, .36)
    with B.paint(GRAN, .04):
        B.band(pb, [(.09, -.6), (.09, 1.18), (.03, 1.25), (0, 1.25)], m, closed=False)
        B.band(pb, [(0, ZB - .5), (.05, ZB - .46), (.05, ZB - .40), (.20, ZB - .34), (.20, ZB - .12), (.14, ZB - .06), (.0, ZB), (-.55, ZB + .01)], m, closed=False)
    # sandstone above
    for i in range(len(PT) - 1):
        w = Wall(B, PT[i], PT[i + 1])
        b = 1.0 if w.L < 4.2 else 1.3
        L = w.L
        H = [(u - b / 2, u + b / 2, *z) for u in WIN[i] for z in W3[1:] if u + b / 2 < L]
        with B.paint(SAND, .03):
            B.opening(w, (0, L), (ZB, ZA + .1), H, m, 0, .42)
        with B.paint(SAND2, .05):
            for h in spread(w, H):
                sill(B, w, (h[0] + h[1]) / 2, b, h[2])
        for h in H:
            sash(B, w, (h[0] + h[1]) / 2, b, h[2], h[3])
        if KD[i] == "r" and i:
            with B.paint(SAND2, .03):   # thin moulding below the plain frieze
                w.slab(0, L, 13.98, 14.08, 0, .06, m, "FTB")
    ws = [Wall(B, a, b) for a, b in zip(PT, PT[1:])]
    with B.paint(SAND2, .04):
        for i in (2, 3, 4, 7, 8, 9, 12):
            corner_pil(B, ws[i], ws[i + 1])
        for i, us in ((3, (4.2, 7.8)), (4, (4.27, 7.93)), (8, (4.2, 7.8)), (9, (4.2, 7.8)), (13, (4.1, 7.7))):
            for u in us:
                flat_pil(B, ws[i], u, 1.1)
        flat_pil(B, ws[5], 3.5 - .3, .6)
        flat_pil(B, ws[7], .3, .6)
        # the corner of the wall behind the columns
        pilaster(B, [(8.4, -23.48), (8.4, -23.75), (9.55, -23.75), (9.55, -22.5), (9.28, -22.5)])


def entablature(B):
    m = A()
    n = len(PE)
    with B.paint(SAND2, .04):
        B.band(PE, [(-1.0, ZA), (0, ZA), (0, ZF - .10), (.07, ZF - .09), (.07, ZF), (.0, ZF)], m, closed=False)
    with B.paint(SAND, .05):
        B.band(PE, [(0, ZF), (0, ZC)], m, closed=False)
    with B.paint(SAND2, .04):
        B.band(PE, [(0, ZC), (.05, ZC + .02), (.10, ZC + .12), (.10, ZC + .31), (.90, ZC + .28), (.90, ZK - .02), (.94, ZK), (0, ZK + .05)], m, closed=False)
        q = [(9.6, -28.45), *PE[2:-1], (9.75, 31.0)]
        B.band(q, [(.93, ZK), (.95, ZK + .06), (1.0, ZK + .16), (1.06, ZK + .22), (1.06, ZT), (.98, ZT + .01), (-.3, ZT + .04)], m, closed=False)
        for i in range(n - 1):
            w = Wall(B, PE[i], PE[i + 1])
            us = stations(w.L)
            if i in (0, n - 2):         # the middle ones are drawn by themselves
                us = [MD * (k + .5) + (0 if i else 0) for k in range(8)]
                us = [w.L - u if i else u for u in us]
                us = [min(max(u, .25), w.L - .25) for u in us]
            fl = i in FLAT
            for u in spread(w, us):
                if not fl and w.L > 1:
                    triglyph(B, w, u)
                    guttae(B, w, u)
                if w.L > 1:
                    mutule(B, w, u if not fl else min(max(u, 1.3), w.L - 1.3) if u in (us[0], us[-1]) else u)
    # blocking course over the gutter, low gables over the corner blocks
    with B.paint(SAND, .04):
        for i in range(1, n - 1):
            a, b = Vector(PE[i]), Vector(PE[i + 1])
            w = Wall(B, a, b)
            e0, e1 = (.12 if i > 1 else -1.0), .12
            L = w.L
            pav = i in (4, 5, 9, 10)
            z1 = 17.72
            tops = [(0, 17.5), (L * .27, 18.15), (L * .73, 18.15), (L, 17.5)] if pav else [(0, z1), (L, z1)]
            if i in (3, 6, 8, 11, 13):
                tops = [(0, z1), (L, 17.5 if i != 13 else z1)] if i in (3, 8, 13) else [(0, 17.5), (L, z1)]
            if i == 1:
                tops = [(2.2, z1), (L, z1)]
            d = -.12
            ends = [tops[0][0] + (0 if i == 1 else 0), tops[-1][0]]
            # corners: moved in with the setback
            f = lambda u, k: (u - d * 0 if 0 < u < L else (u + (-d if turn(i, k) else d)))
            T = [(f(u, 0 if j == 0 else 1), z) for j, (u, z) in enumerate(tops)]
            for (ua, za), (ub, zb) in zip(T, T[1:]):
                P = w.P
                B.raw([P(ua, ZT, d), P(ub, ZT, d), P(ub, zb - .14, d), P(ua, za - .14, d)], [[0, 1, 2, 3]], [[(ua, 0), (ub, 0), (ub, zb - ZT), (ua, za - ZT)]], m)
                g, h = d + .05, d - .42
                B.raw([P(ua, za - .14, d), P(ub, zb - .14, d), P(ub, zb - .14, g), P(ua, za - .14, g)], [[0, 1, 2, 3]], [[(ua, 0), (ub, 0), (ub, .1), (ua, .1)]], m)
                B.raw([P(ua, za - .14, g), P(ub, zb - .14, g), P(ub, zb, g), P(ua, za, g)], [[0, 1, 2, 3]], [[(ua, 0), (ub, 0), (ub, .14), (ua, .14)]], m)
                B.raw([P(ua, za, g), P(ub, zb, g), P(ub, zb, h), P(ua, za, h)], [[0, 1, 2, 3]], [[(ua, 0), (ub, 0), (ub, .4), (ua, .4)]], m)
                B.raw([P(ub, 16, h), P(ua, 16, h), P(ua, za, h), P(ub, zb, h)], [[0, 1, 2, 3]], [[(ub, 0), (ua, 0), (ua, 1.6), (ub, 1.6)]], m)


def turn(i, end):
    """True: the wall i of PE goes on to the outside of the corner at that end"""
    a = i if end == 0 else i + 1
    if a == 0 or a >= len(PE) - 1:
        return True
    p, q, r = (Vector(PE[a + k]) for k in (-1, 0, 1))
    return (q - p).cross(r - q) > 0


def lift(z, base=16.15):
    return z


def zroof(x):
    return 16.15 + max(0, abs(x) - 9.0) * .042


def roofpoly(B, rings, m, zf=zroof):
    from mathutils.geometry import tessellate_polygon
    rings = [[Vector((p[0], p[1], 0)) for p in r] for r in rings]
    pts = [p for r in rings for p in r]
    F = []
    for t in tessellate_polygon(rings):
        a, b, c = (pts[i] for i in t)
        s = (b - a).cross(c - a).z
        if abs(s) > 1e-9:
            F.append(list(t) if s > 0 else list(t)[::-1])
    B.raw([(p.x, p.y, zf(p.x)) for p in pts], F, [[(pts[i].x, pts[i].y) for i in f] for f in F], m)


CX, C0, C1 = 14.9, 2.5, 13.9            # court


def roofs(B, F=None):
    g = F or M.roof
    a = F or A()
    with B.paint(raw("#8f8d86") if F else col("#a09e97"), .02):
        ring = [(9.55, -20.3), (21.3, -20.3), (21.3, -24.1), (33.8, -24.1), (33.8, -11.7), (30.05, -11.7), (30.05, 14.0), (33.8, 14.0), (33.8, 26.2), (21.6, 26.2), (21.6, 25.6), (9.55, 25.6), (9.55, C1), (CX, C1), (CX, C0), (9.55, C0)]
        roofpoly(B, [ring], g)
        # the gabled middle: from the front to the court and behind it
        for y0, y1 in ((-27.9, C0), (C1, 30.4)):
            B.quad((0, y0, RZ - .12), (9.6, y0, RZ - .12 - 9.6 * R), (9.6, y1, RZ - .12 - 9.6 * R), (0, y1, RZ - .12), g)
            B.quad((9.6, y0, 15.9), (9.6, y1, 15.9), (9.6, y1, RZ - .12 - 9.6 * R), (9.6, y0, RZ - .12 - 9.6 * R), a)
    with B.paint(SAND3, .04):           # walls of the court
        for p, q, gab in (((CX, C0), (0, C0), 1), ((CX, C1), (CX, C0), 0), ((0, C1), (CX, C1), 1)):
            w = Wall(B, p, q)
            H = [] if F else [(u - .6, u + .6, z0, z1) for u in [w.L * (k + .5) / 4 for k in range(4)] for z0, z1 in W3[1:]]
            B.opening(w, (0, w.L), (4.6, 16.15), H, a, 0, .3)
            for h in H:
                w.rect(*h, rooms_mat(), -.3, RM())
            if gab:
                y = p[1]
                v = [(9.6, y, 16.1), (0, y, 16.1), (0, y, RZ - .1), (9.6, y, RZ - .12 - 9.6 * R)]
                B.poly(v if y == C0 else v[::-1], a)
        B.flat([[(0, C0), (CX, C0), (CX, C1), (0, C1)]], 4.6, g)
    # brick stack
    x0, x1, y0, y1 = 3.9, 8.5, 18.2, 22.8
    b = F or M.brick
    with B.paint(raw("#6b3429") if F else col("#7d4437"), .03):
        B.box(((x0 + x1) / 2, (y0 + y1) / 2, 23.7), (x1 - x0, y1 - y0, 16.0), b, faces="xXyY")
        ln = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        if not F:
            for z in (20.2, 23.0, 25.8, 28.6):
                B.band(ln, [(0, z), (.05, z + .02), (.05, z + .2), (0, z + .22)], b)
            for p, q in zip(ln, ln[1:] + ln[:1]):
                w = Wall(B, p, q)
                with B.paint(raw("#1a1512"), 0):
                    for z in (21.3, 24.1, 26.9):
                        w.rect(w.L / 2 - .15, w.L / 2 + .15, z, z + 1.2, DARK(), .015)
    with B.paint(SAND2, .02):
        B.band(ln, [(0, 30.9), (.12, 31.0), (.2, 31.15), (.2, 31.35), (.02, 31.4), (.02, 32.2), (.16, 32.3), (.16, 32.65), (-.9, 32.7), (-.9, 32.0)] if not F else [(0, 30.9), (.2, 31.2), (0, 31.4), (.1, 32.3), (.1, 32.65), (-2.3, 32.7)], a)
        if not F:
            with B.paint(raw("#151311"), 0):
                B.flat([[(x0 + .9, y0 + .9), (x1 - .9, y0 + .9), (x1 - .9, y1 - .9), (x0 + .9, y1 - .9)]], 32.05, DARK())
            B.box(((x0 + x1) / 2, (y0 + y1) / 2, 32.4), (.35, y1 - y0 - 1.7, .5), a, faces="xXZ")


def garden(B):
    """low wall of granite with an iron fence before the wings"""
    q = [(11.3, -31.5), (33.6, -31.5), (33.6, -25.0)]
    with B.paint(GRAN, .05):
        B.band(q, [(0, -.6), (0, 1.32), (-.03, 1.36), (-.38, 1.36), (-.38, .4)], A(), closed=False)
        B.box((11.12, -31.68 + .19 + .02, .5), (.36, .46, 2.0), A(), faces="xXyYZ")
    with B.paint(raw("#191b1b"), 0):
        ir = IRON()
        for (x0, y0), (x1, y1) in zip(q, q[1:]):
            w = Wall(B, (x0, y0), (x1, y1))
            e = -.19
            for z in ((1.50, 2.28) if B.fine else (2.28,)):
                w.slab(.1, w.L - .1, z - .02, z + .02, e - .015, e + .015, ir, "FTB")
            n = round(w.L / 2.3)
            for i in range(n + 1):
                u = .1 + (w.L - .2) * i / n
                B.lathe([(.035, 1.36), (.035, 2.38), (.06, 2.42), (.05, 2.5), (0, 2.58)], ir, 6, w.P(u, 0, e))
            if B.fine:
                k = round(w.L / .15)
                for i in range(1, k):
                    p = w.P(w.L * i / k, 0, e)
                    B.raw([(p[0] + .011 * math.cos(t), p[1] + .011 * math.sin(t), z) for z in (1.44, 2.40) for t in (0, 2.09, 4.19)] + [(p[0], p[1], 2.5)],
                          [[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5], [3, 4, 6], [4, 5, 6], [5, 3, 6]], [[(0, 0)] * 4] * 3 + [[(0, 0)] * 3] * 3, ir)
    candelabra(B, 32.6, -30.6, 1.0, 3.3)


def half(B):
    walls(B)
    entablature(B)
    roofs(B)
    garden(B)
    ws = [Wall(B, a, b) for a, b in zip(PB, PB[1:])]
    globe(B, ws[2], ws[2].L - .5, 3.75)
    globe(B, ws[4], .5, 3.75)
    globe(B, ws[4], ws[4].L - .5, 3.75)


# ------------------------------------------------------------------ in the middle, once

def middle(B):
    m = A()
    w = Wall(B, (-9.3, -23.5), (9.3, -23.5))
    c = 9.3
    H = [(c + s * x - .65, c + s * x + .65, *z) for x in (3.6, 7.2) for s in (-1, 1) for z in W3[1:]] + [(c - .65, c + .65, *W3[2]), (c - .95, c + .95, ZB, 8.4)]
    with B.paint(SAND, .03):
        B.opening(w, (0, w.L), (ZB, ZA + .3), H, m, 0, .45)
    with B.paint(SAND2, .05):
        for h in spread(w, H[:-1]):
            sill(B, w, (h[0] + h[1]) / 2, 1.3, h[2])
        for x in (-5.4, -1.8, 1.8, 5.4):
            flat_pil(B, w, c + x, .95)
        B.surround(w, c - .95, c + .95, ZB, 8.4, m, b=.24, out=.08, sill=0)
    for h in H[:-1]:
        sash(B, w, (h[0] + h[1]) / 2, 1.3, h[2], h[3], 0, h[2] < 6 or None)
    # door: two leaves of oak with three panels, light above
    d = -.5
    wood = plain("lm_wood", "#ffffff", .5, 0)
    w.rect(c - .95, c + .95, 7.42, 8.4, rooms_mat(), d, HALL(1.0))
    with B.paint(raw("#3b2817"), 0):
        w.slab(c - .95, c + .95, 7.32, 7.46, d, d + .1, wood, "FTB")
        for a, b in ((c - .95, c - .87), (c + .87, c + .95)):
            w.slab(a, b, ZB, 8.4, d, d + .1, wood, "FLR")
        w.slab(c - .03, c + .03, 7.4, 8.4, d, d + .08, wood, "FLR")
        w.rect(c - .87, c + .87, ZB, 7.32, wood, d + .02)
        for s in (-1, 1):
            u0, u1 = (c - .86, c - .01) if s < 0 else (c + .01, c + .86)
            for a, b in ((u0, u0 + .13), (u1 - .13, u1)):
                w.slab(a, b, ZB + .02, 7.3, d + .02, d + .08, wood, "FLR")
            for a, b in ((ZB + .02, ZB + .3), (5.55, 5.72), (6.45, 6.58), (7.14, 7.3)):
                w.slab(u0 + .13, u1 - .13, a, b, d + .02, d + .08, wood, "FTB")
            if B.fine:
                for a, b in ((ZB + .38, 5.47), (5.8, 6.37), (6.66, 7.06)):
                    w.slab(u0 + .22, u1 - .22, a, b, d + .02, d + .055, wood, "FLRTB")
        with B.paint(raw("#a98a4c"), 0):
            for s in (-1, 1):
                B.sphere(w.P(c + s * .1, 5.64, d + .13), .035, plain("grace_brass", "#ffffff", .35, .8), 8, 5)
    # columns
    with B.paint(SAND2, .03):
        for i in range(6):
            x = -9.0 + 3.6 * i
            t = B.tint
            B.tint = tuple(v * (1 + B.rng.uniform(-.04, .04)) for v in t)
            B.doric(x, -26.95, ZB, ZA - ZB, .66, m, fine=True, k=.80, fl=20, seg=24)
            B.tint = t
        # ceiling and the beam behind the columns
        w2 = Wall(B, (8.6, -26.5), (-8.6, -26.5))
        w2.rect(0, w2.L, ZA, ZA + .3, m)
        for s in (-1, 1):
            a = [(s * 8.6, -23.5), (s * 8.6, -26.5)]
            Wall(B, *(a if s > 0 else a[::-1])).rect(0, 3.0, ZA, ZA + .3, m)
    with B.paint(SAND, .03):
        B.flat([[(-8.62, -26.52), (8.62, -26.52), (8.62, -23.45), (-8.62, -23.45)]], ZA + .3, m, up=False)
    with B.paint(GRAN, .04):
        B.flat([[(-10.0, -27.95), (10.0, -27.95), (10.0, -20.3), (-10.0, -20.3)]], ZB, m)
    # window in the middle of the back
    w = Wall(B, (.8, 29.8), (-.8, 29.8))
    # pediments
    for y, s in ((-27.5, 1), (30.05, -1)):
        pediment(B, y, s, 9.6 if s > 0 else 9.75)
    # pole
    with B.paint(raw("#c9c4b6"), 0):
        B.cyl((0, -25.6, 19.8), (0, -25.6, 33.0), .10, .045, plain("lm_enamel", "#ffffff", .16, 0), 8 if B.fine else 4)
        B.sphere((0, -25.6, 33.05), .13, plain("lm_gilt_ball", "#c9a24a", .3, .9), 8, 5)
    # things on the roof
    with B.paint(raw("#b5b3ab"), .05):
        for x, y, a, b, h in ((-20, -3.5, 1.9, 2.6, 1.9), (-19, .8, 2.0, 2.6, 1.9), (19.4, 16.3, 2.0, 3.6, 2.0), (20.5, 23.0, 2.6, 2.0, 1.4), (12.6, 24.4, 1.2, 1.2, .9), (-28.5, -16, 1.0, 1.0, .9), (26, -8, 1.0, 1.4, 1.1), (-24.0, 20, 1.6, 1.6, 1.2)):
            z = zroof(x)
            B.box((x, y, z + .15 + h / 2), (a, b, h), M.stucco, faces="xXyYZ")
    with B.paint(col("#8a4a3c"), .06):
        for x, y in ((-15.8, 3.6), (-15.8, 5.6), (-15.8, 7.6), (15.8, 9.0), (15.8, 11.0), (-12.5, 1.6), (12.0, 15.0), (-28, -4)):
            B.box((x, y, zroof(x) + .55), (.7, .9, 1.1), M.brick, faces="xXyYZ")


def back_window(B):
    """the bay on the axis of the back"""
    w = Wall(B, (2.0, 29.8), (-2.0, 29.8))
    for z in W3[1:]:
        with B.paint(SAND2, .05):
            sill(B, w, 2.0, 1.3, z[0])
        sash(B, w, 2.0, 1.3, z[0], z[1])
    w = Wall(B, (2.0, 29.8 + .42), (-2.0, 29.8 + .42))
    with B.paint(GRAN, .05):
        sill(B, w, 2.0, 1.24, W3[0][0])
    sash(B, w, 2.0, 1.24, *W3[0], 0, None, .36)


def pediment(B, y, s, X, F=None):
    """gable over the cornice; s = 1: to the front. Seen from outside, x runs to the right"""
    m = F or A()
    top = lambda x: RZ - R * abs(x)
    P = lambda x, d, z: (x * s, y - d * s, z)
    prof = [(0, -.86), (.05, -.82), (.10, -.72), (.10, -.55), (.90, -.56), (.90, -.32), (.94, -.30), (.96, -.24), (1.0, -.14), (1.06, -.08), (1.06, 0), (.9, .02), (-.6, .02)] if not F else [(0, -.7), (.95, -.55), (1.05, 0), (-.6, .02)]
    zl = lambda x: top(x)
    with B.paint(SAND, .04):
        n = 1 if F else 4
        xs = [-X + .0 + 2 * X * i / (2 * n) for i in range(2 * n + 1)]
        for a, b in zip(xs, xs[1:]):
            za, zb = max(ZK, zl(a) - .8), max(ZK, zl(b) - .8)
            v = [P(a, 0, ZK - .02), P(b, 0, ZK - .02), P(b, 0, zb), P(a, 0, za)]
            B.raw(v, [[0, 1, 2, 3]], [[(a, 0), (b, 0), (b, zb - ZK), (a, za - ZK)]], m)
    with B.paint(SAND2, .04):
        for a in (-1, 1):
            V, Q, U = [], [], []
            st = [-1.0, -.66, -.33, 0.0] if a < 0 else [0.0, .33, .66, 1.0]
            for t in st:
                for d, h in prof:
                    x = t * (X + d)
                    V.append(P(x, d, zl(x) + h))
            k = len(prof)
            for i in range(len(st) - 1):
                for j in range(k - 1):
                    Q.append([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1])
                    x0, x1 = st[i] * X, st[i + 1] * X
                    e0, e1 = prof[j][1] + prof[j][0], prof[j + 1][1] + prof[j + 1][0]
                    U.append([(x0, e0), (x1, e0), (x1, e1), (x0, e1)])
            B.raw(V, Q, U, m)
    if F:
        return
    with B.paint(SAND2, .05):
        for i in range(-7, 8):
            x = MD * i
            b = .26
            for d0, d1, lo, hi, e in ((.10, .74, -.74, -.545, 0), *(((.10, .77, -.62, -.545, .02),) if B.fine else ())):
                q = [-b - e, b + e] if i else [-b - e, 0, b + e]
                for g, h in zip(q, q[1:]):
                    g, h = x + g, x + h
                    B.raw([P(g, d1, zl(g) + lo), P(h, d1, zl(h) + lo), P(h, d1, zl(h) + hi), P(g, d1, zl(g) + hi)], [[0, 1, 2, 3]], [[(g, 0), (h, 0), (h, .2), (g, .2)]], m)
                    B.raw([P(g, d0, zl(g) + lo), P(h, d0, zl(h) + lo), P(h, d1, zl(h) + lo), P(g, d1, zl(g) + lo)], [[0, 1, 2, 3]], [[(g, 0), (h, 0), (h, .6), (g, .6)]], m)
                for g, k in ((x - b - e, 0), (x + b + e, 1)):
                    v = [P(g, d0, zl(g) + lo), P(g, d1, zl(g) + lo), P(g, d1, zl(g) + hi), P(g, d0, zl(g) + hi)]
                    B.raw(v if not k else v[::-1], [[0, 1, 2, 3]], [[(0, 0), (.6, 0), (.6, .2), (0, .2)]], m)


def stairs(B):
    """a flight between two blocks with lamps, the lower half as wide as the portico"""
    m = A()
    w = Wall(B, (-10.4, -27.95), (10.4, -27.95))
    c = 10.4
    r, h, n1, n2 = .295, .175, 12, 10
    with B.paint(col("#807a6d"), .03):
        B.steps(w, c - 3.55, c + 3.55, ZB - h * n1, ZB, 0, r, n1, m, side=False)
        z = ZB - h * n1
        B.steps(w, 0, 2 * c, z - h * n2, z, r * n1, r, n2, m)
    D = r * n1
    with B.paint(GRAN, .05):
        for a, b in ((0, c - 3.55), (c + 3.55, 2 * c)):
            for i in range(3):          # blocks of the front
                z0, z1 = z - .1 + (ZB - .5 - z + .1) * i / 3, z - .1 + (ZB - .5 - z + .1) * (i + 1) / 3
                k = 4
                for j in range(k):
                    t = B.tint
                    B.tint = tuple(v * (1 + B.rng.uniform(-.06, .05)) for v in t)
                    w.rect(a + (b - a) * j / k, a + (b - a) * (j + 1) / k, z0, z1, m, D)
                    B.tint = t
            for u, s in ((a, "L"), (b, "R")):
                w.slab(a, b, -.6, ZB - .5, -.1, D, m, s)
            p = [w.P(a, 0, -.1)[:2], w.P(a, 0, D)[:2], w.P(b, 0, D)[:2], w.P(b, 0, -.1)[:2]]
            B.band(p, [(0, ZB - .5), (.04, ZB - .46), (.04, ZB - .40), (.16, ZB - .34), (.16, ZB - .12), (.12, ZB - .06), (0, ZB), (-.3, ZB + .01)], m, closed=False)
            B.flat([[w.P(a + .25, 0, -.1)[:2], w.P(a + .25, 0, D - .25)[:2], w.P(b - .25, 0, D - .25)[:2], w.P(b - .25, 0, -.1)[:2]]], ZB + .01, m)
            B.box((*w.P((a + b) / 2, 0, D - 1.5)[:2], ZB + .08), (1.0, 1.0, .16), m, faces="xXyYZ")
    for s in (-1, 1):
        candelabra(B, s * 6.97, -27.95 - D + 1.5, ZB + .15, 3.1)
    # hand rails: one on the axis, one along each block
    Z = lambda d: ZB - d / r * h
    e = r * (n1 + n2)
    if B.fine:
        q = [(-.35, 0), *[(k * 1.24, 0) for k in range(6)], (e + .1, 0)]
        pipe(B, [w.P(c, ZB + .95, -.5), w.P(c, ZB + .95, -.05), w.P(c, Z(e) + .92, e), w.P(c, Z(e) + .92, e + .3)])
        for d in (-.4, 1.2, 2.7, 4.2, 5.6, e + .1):
            z0 = max(Z(max(0, math.ceil(d / r) * r)), Z(e))
            pipe(B, [w.P(c, z0 - .02, d), w.P(c, Z(min(max(d, 0), e)) + .93, d)], .021)
        for s in (-1, 1):
            u = c + s * 3.42
            pipe(B, [w.P(u, ZB + .9, .1), w.P(u, Z(D) + .9, D), w.P(u + s * .25, Z(D) + .72, D + .35), w.P(c + s * 6.2, Z(e) + .85, e - .5)] if 0 else [w.P(u, ZB + .9, .1), w.P(u, Z(D - .1) + .9, D - .1)])
            for d in (.5, 2.0, 3.3):
                pipe(B, [w.P(u, Z(d) + .87, d), w.P(u + s * .12, Z(d) + .8, d)], .014)
            u = c + s * 4.6
            pipe(B, [w.P(u - s * 1.0, Z(D) + .92, D + .15), w.P(u - s * .2, Z(D + .8) + .92, D + .8), w.P(u + s * 1.6, Z(e) + .92, e), w.P(u + s * 1.6, Z(e) + .02, e + .02)])
            pipe(B, [w.P(u - s * 1.0, Z(D) - .1, D + .15), w.P(u - s * 1.0, Z(D) + .92, D + .15)], .021)


def both(B, fn, *a):
    for s in (False, True):
        with B.put(flip=s):
            fn(B, *a)


def build(B):
    with B.put(AX, 0):
        both(B, half)
        note("halves")
        middle(B)
        back_window(B)
        stairs(B)
        note("middle")


def far(B):
    F = far_mat()

    def h(B):
        B.band(PB, [(.1, -1.5), (0, 4.0), (.2, 4.3), (0, 4.6)], F, closed=False)
        B.band(PE, [(-.2, 4.6), (-.2, ZA), (0, ZA), (0, ZC), (.9, ZC + .3), (1.0, ZT), (-.12, ZT + .03), (-.12, 17.7), (-.6, 17.72)], F, closed=False)
        roofs(B, F)
        B.box((6.97, -29.7, 2), (6.9, 3.5, 5.2), F, faces="xXyZ")
    with B.put(AX, 0):
        both(B, h)
        for y, s in ((-27.5, 1), (30.05, -1)):
            pediment(B, y, s, 9.6 if s > 0 else 9.75, F)
        w = Wall(B, (-10.4, -27.95), (10.4, -27.95))
        w.B.quad(w.P(0, .7, 6.4), w.P(20.8, .7, 6.4), w.P(20.8, 4.6, -.1), w.P(0, 4.6, -.1), F)


def note(s):
    log(s)


def night():
    """white globes, a little light from the ground up the front and between the columns"""
    L = []
    P = lambda x, y, z: (x + AX, y, z)
    for s in (-1, 1):
        L.append(dict(at=P(s * 6.97, -29.95, ZB + 2.75), to=P(s * 6.97, -23, ZB + 2.2), cd=420, cone=178, blend=.4, size=.6, color="#fff0d8"))
        L.append(dict(at=P(s * 6.97, -29.95, ZB + 2.75), to=P(s * 4.4, -33.2, 1.5), cd=420, cone=176, blend=.6, size=.6, color="#fff0d8"))
        L.append(dict(at=P(s * 32.6, -30.6, 3.9), to=P(s * 32.6, -24, 3.6), cd=420, cone=178, blend=.4, size=.6, color="#fff0d8"))
        for x, y, tx, ty in ((20.9, -23.5, 21.6, -23.2), (34.5, -23.9, 33.8, -23.6), (34.5, -12.0, 33.8, -12.2)):
            L.append(dict(at=P(s * x, y, 3.8), to=P(s * tx, ty, 3.4), cd=120, cone=178, blend=.5, size=.32, color="#fff0d8"))
        for x in (24.1, 27.7, 31.3):    # from the garden
            L.append(dict(at=P(s * x, -27.0, 1.5), to=P(s * x, -24.0, 10), cd=1500, cone=84, blend=1.0, size=.15, color="#ffe9c8"))
        for x in (12.0, 16.0, 19.6):
            L.append(dict(at=P(s * x, -23.4, 1.5), to=P(s * x, -20.2, 10), cd=1100, cone=84, blend=1.0, size=.15, color="#ffe9c8"))
    for x in (-7.2, -3.6, 0, 3.6, 7.2):
        L.append(dict(at=P(x, -24.8, ZA + .05), to=P(x, -24.6, 5), area=(.5, .5), lm=1500, color="#ffdfae"))
    for x in (-7.2, -3.6, 3.6, 7.2):
        L.append(dict(at=P(x, -28.6, ZB + .3), to=P(x, -27.2, 17), cd=1700, cone=80, blend=1.0, size=.15, color="#ffe9c8"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 12, .45) * (1.0 if p["n"][1] < -.7 else .75)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=1.25, repairs=.9, blocks=(1.5, .62, .10), q=62))
V = [(-60, 20, 90, (0, 0, 9), 50), (-20, 6, 70, (0, -24, 9), 55), (90, 60, 110, (0, 0, 10), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((14, -62, 1.7), (2, -26, 9), 66, 0), ((-3.4, -37.5, 1.7), (.8, -26, 6.4), 84, 0), ((2.8, -28.6, 5.4), (-2, -23, 7.5), 90, 0), ((-46, -40, 1.7), (-14, -20, 8.5), 70, 0), ((58, -30, 1.7), (30, -8, 8), 66, 0),
        ((14, -62, 1.7), (2, -26, 9), 66, 1), ((-3.4, -37.5, 1.7), (.8, -26, 6.4), 84, 1), ((55, -70, 60), (0, -4, 8), 52, 0), ((-45, 75, 55), (0, 6, 10), 50, 0), ((18, -34.5, 1.7), (25, -24, 6), 80, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["walls", "entablature", "roofs", "garden", "middle", "stairs", "pediment", "candelabra", "sash", "sill", "triglyph", "guttae", "mutule", "pilaster"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else dict(**WEAR, floods=dict(night(), size=1024)))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    R_ = [(x + AX, y) for x, y in PE[1:]]
    publish(S, build, far, V, footprint=[(-(x - AX) + AX, y) for x, y in R_[::-1]] + R_, extrude=1.6, reach=4.0, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
