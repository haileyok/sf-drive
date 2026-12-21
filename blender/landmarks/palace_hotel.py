"""Palace Hotel, 1909, at Market and New Montgomery Streets: buff brick on a white base, two ornamented storeys under a crest of palmettes, the glass roof of the Garden Court.

  tools/b.sh palace_hotel.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Outline, courts and all roof levels from the lidar of 2023; storeys, windows and ornament measured on a straight-on photograph (229 px to a bay, 57 px to a metre)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from shapely import affinity
from ferry_building import shop

S = Site("palace_hotel", 1236.75, 1080.58, math.degrees(5.4935), 6.17, "lidar 2023; front = Market Street")
X, YF, YB = 40.6, -52.46, 52.46
RC = 2.7                                # rounding of the two street corners
BR = lambda: M.brick
A = lambda: M.ashlar
C1, C2, C3 = col("#8d775b"), col("#836d52"), col("#776249")      # buff brick
TC, TC2 = col("#b0a08f"), col("#a39380")                         # terra cotta
W1, W2 = col("#bdb8ab"), col("#b0ab9e")                          # white base
CREAM = raw("#cfc6ab")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
BRASS = lambda: plain("grace_brass", "#ffffff", .35, .8)
SKY = lambda: plain("palace_skylight_windows", "#93a3a0", .16, 0, "#ffd9a0", .9)
LAMP = lambda: plain("palace_lamp_glow", "#e8e0cc", .3, 0, "#ffd9a0", 7.0)
SIGN = lambda: plain("palace_sign_glow", "#a5322a", .4, 0, "#ff2a18", 7.0)
NAME = lambda: plain("palace_name_glow", "#d9c48a", .35, .6, "#ffe2a8", 2.2)  # the letters on the marquee, lit from within
RM = Rooms(11, .42, .72)
BLACK = raw("#26282a")
Z = dict(base=13.05, sills=(13.35, 17.25, 21.0, 24.72, 28.4), b2=(31.3, 32.2), s7=32.2, b1=(34.5, 35.42), s8=35.42, top=39.05)
HW = .79                                # half width of a window


def ground(x, y):
    """the sidewalk before the walls"""
    return 5.7 + .0222 * x if y < -50 else 4.75 - (y + 50) * .0235 if x < 0 else 4.95 - .034 * y


def around(k=0.0):
    """the outline the street sees, from the back corner on New Montgomery round Market Street to the alley"""
    r = RC
    a = [(-X + r + (r + k) * math.cos(math.radians(t)), YF + r + (r + k) * math.sin(math.radians(t))) for t in np.linspace(180, 270, 8 if k == 0 or True else 4)]
    b = [(X - r + (r + k) * math.cos(math.radians(t)), YF + r + (r + k) * math.sin(math.radians(t))) for t in np.linspace(270, 360, 8)]
    return [(-X - k, YB)] + a + b + [(X + k, 7.3)]


# ------------------------------------------------------------------ one window and what belongs to it

def grid(B, w, a, b, z, h=.52, d=-.02):
    """iron rail before a window: bars, rings and leaves between two rods"""
    if B.fine and w.L > 40 and w.P(0, 0)[0] > X - .1 and w.P(w.L, 0)[0] > X - .1:  # none over the alley
        return
    m = IRON()
    with B.paint(BLACK, 0):
        for q, t in ((z + .05, .035), (z + h, .045)):
            w.slab(a, b, q, q + t, d - .02, d + .025, m, "FT" if B.fine else "F")
        if not B.fine:
            w.rect(a, b, z + .16, z + h - .13, m, d)
            return
        n = 3
        for i in range(n + 1):
            u = a + (b - a) * i / n
            w.rect(max(a, u - .013), min(b, u + .013), z + .05, z + h, m, d + .012)
        for i in range(n):
            u, r = a + (b - a) * (i + .5) / n, .14
            zc = z + h / 2 + .03
            q = [(math.cos(math.pi * k / 3), math.sin(math.pi * k / 3)) for k in range(6)]
            for (xa, ya), (xb, yb) in zip(q, q[1:] + q[:1]):
                B.quad(w.P(u + xa * r, zc + ya * r, d + .01), w.P(u + xb * r, zc + yb * r, d + .01), w.P(u + xb * r * .72, zc + yb * r * .72, d + .01), w.P(u + xa * r * .72, zc + ya * r * .72, d + .01), m)
            for s in (-1, 1):
                B.raw([w.P(u - .05, zc, d + .012), w.P(u, zc + s * .20, d + .012), w.P(u + .05, zc, d + .012)][::-s], [[0, 1, 2]], [[(0, 0), (.1, 0), (.05, .1)]], m)


def pane(B, w, c, z0, z1, d=-.34, h=HW):
    B.window(w, c - h, c + h, z0, z1, d, RM(w=.92), TIN(), CREAM, (), (.5,), .075, .07, None, .06)


def lintel(B, w, c, z, h=HW):
    """flat arch of standing bricks"""
    q = [(c - h - .02, z), (c + h + .02, z), (c + h + .30, z + .55), (c - h - .30, z + .55)]
    with B.paint(C2, .05):
        B.raw([w.P(x, y, .012) for x, y in q], [[0, 1, 2, 3]], [[(y, x) for x, y in q]], BR())


def rows(B, w, us, u0, u1, lions=True):
    """the five storeys of brick with their windows at us"""
    zs = Z["sills"]
    H = [2.55, 2.15, 2.15, 2.15, 2.15]
    with B.paint(C1, .02):
        holes = [(c - HW, c + HW, z, z + h) for c in us for z, h in zip(zs, H)]
        cuts = [Z["base"], 19.6, 27.0, Z["b2"][0]]
        for a, b in zip(cuts, cuts[1:]):
            B.opening(w, (u0, u1), (a, b), [q for q in holes if a <= q[2] < b], BR(), 0, .30)
    for c in us:
        for i, (z, h) in enumerate(zip(zs, H)):
            pane(B, w, c, z, z + h)
            if i:
                with B.paint(TC2, .04):
                    w.slab(c - HW - .12, c + HW + .12, z - .16, z, -.05, .12, A(), "FLRTB" if B.fine else "F")
                grid(B, w, c - HW, c + HW, z)
            lintel(B, w, c, z + h)
        z = zs[4] + H[4]
        with B.paint(TC, .04):
            B.carve(w, "mask_m", c, z - .06, .60, .05, 1.2, height=.92)


def upper(B, w, us, u0, u1):
    """the storey of terra cotta and the one of brick with round heads, above it"""
    z7, z8 = Z["s7"], Z["s8"]
    mid = [(a + b) / 2 for a, b in zip([u0 - 1.2] + us, us + [u1 + 1.2])]
    with B.paint(TC, .02):
        B.opening(w, (u0, u1), (z7, Z["b1"][0]), [(c - HW, c + HW, z7 + .02, z7 + 2.02) for c in us], A(), 0, .34)
    for c in us:
        pane(B, w, c, z7 + .02, z7 + 2.02, -.36)
        grid(B, w, c - HW, c + HW, z7 + .02, .42)
    for a, b in zip([u0] + us, us + [u1]):  # framed panels between the windows
        p, q = a + (HW + .62 if a != u0 else .45), b - (HW + .62 if b != u1 else .45)
        if q - p < .7:
            continue
        with B.paint(TC2, .03):
            rim(B, w, [(p, z7 + .22), (q, z7 + .22), (q, z7 + 1.95), (p, z7 + 1.95)], [(0, 0), (.02, .055), (.15, .055), (.19, .01)] if B.fine else [(0, .02), (.17, .02)], M.relief if False else A(), True)
            if B.fine:
                n = max(2, round((q - p) / .31))
                for i in range(n):  # leaves round the frame
                    u = p + (q - p) * (i + .5) / n
                    for zz in (z7 + .235, z7 + 1.80):
                        w.slab(u - .055, u + .055, zz, zz + .10, .055, .085, A(), "FT")
                for i in range(0, 8, 1):
                    zz = z7 + .42 + 1.33 * i / 7
                    for u in (p + .085, q - .085):
                        w.slab(u - .055, u + .055, zz - .05, zz + .05, .055, .085, A(), "FT")
    # round heads
    zs = z8 + 1.98
    mid[0], mid[-1] = u0, u1
    for c, a, b in zip(us, mid, mid[1:]):
        with B.paint(C1, .02):
            hh = .80
            glass = (rooms_mat(), RM(w=.9))
            w.rect(a, b, z8, z8 + .38, BR())
            w.arch(c - hh, c + hh, z8 + .38, zs, BR(), .36, glass, a, b, Z["top"], n=10 if B.fine else 5)
        with B.paint(C2, .05):
            if B.fine:
                t = 14
                for i in range(t):
                    p0, p1 = math.pi * i / t, math.pi * (i + 1) / t
                    q = [(c - r * math.cos(p), zs + r * math.sin(p)) for r, p in ((hh + .01, p0), (hh + .43, p0), (hh + .43, p1), (hh + .01, p1))]
                    B.raw([w.P(x, y, .014) for x, y in q[::-1]], [[0, 1, 2, 3]], [[(0, hh * p0), (.43, hh * p0), (.43, hh * p1), (0, hh * p1)][::-1]], BR())
        with B.paint(CREAM, 0):
            fr = TIN()
            if B.fine:
                rim(B, w, [(c - hh, z8 + .38), (c - hh, zs)] + arc(c, zs, hh, 180, 0, 10)[1:-1] + [(c + hh, zs), (c + hh, z8 + .38)], [(0, -.30), (-.09, -.29), (-.09, -.35)], fr)
            w.slab(c - hh + .05, c + hh - .05, z8 + 1.45, z8 + 1.52, -.36, -.29, fr, "FTB" if B.fine else "F")
        with B.paint(TC2, .04):
            w.slab(c - hh - .16, c + hh + .16, z8 + .20, z8 + .38, -.05, .13, A(), "FLRTB" if B.fine else "F")
            if B.fine:  # scrolled keystone
                k = [(.05, 0), (.20, .10), (.16, .30), (.26, .52), (.30, .70), (.05, .74)]
                zz = zs + hh - .10
                for (d0, a0), (d1, a1) in zip(k, k[1:]):
                    B.raw([w.P(c - .19, zz + a0, d0), w.P(c + .19, zz + a0, d0), w.P(c + .23, zz + a1, d1), w.P(c - .23, zz + a1, d1)], [[0, 1, 2, 3]], [[(0, a0), (.4, a0), (.4, a1), (0, a1)]], A())
                    for s in (-1, 1):
                        q = [w.P(c + s * .19, zz + a0, 0), w.P(c + s * .19, zz + a0, d0), w.P(c + s * .23, zz + a1, d1), w.P(c + s * .23, zz + a1, 0)]
                        B.raw(q if s < 0 else q[::-1], [[0, 1, 2, 3]], [[(0, 0), (.2, 0), (.2, .2), (0, .2)]], A())
            else:
                w.rect(c - .2, c + .2, zs + hh - .1, zs + hh + .62, A(), .2)
        grid(B, w, c - hh, c + hh, z8 + .38, .44)


def quoins(B, w, u0, u1):
    """strip of courses that stand out, with a pattern of small blocks in them"""
    z, zt = Z["base"], Z["b2"][0]
    w.slab  # noqa
    with B.paint(C3, .02):
        w.rect(u0, u1, z, zt, BR())
    n = 38 if B.fine else 0
    h = (zt - z) / 38
    with B.paint(TC, .05):
        if not n:
            for i in range(0, 38, 2):
                w.rect(u0 + .1, u1 - .1, z + h * i, z + h * i + h * 1.5, A(), .04)
        for i in range(n):
            w.slab(u0 + .06, u1 - .06, z + h * i + .05, z + h * (i + 1) - .05, 0, .065, A(), "FLRT")


# ------------------------------------------------------------------ bands that run round the house

BASE = [(0, 11.20), (.05, 11.22), (.08, 11.34), (.05, 11.42), (.05, 12.02), (.10, 12.08), (.16, 12.20), (.42, 12.30), (.46, 12.36), (.46, 12.56), (.52, 12.66), (.55, 12.80), (.10, 12.95), (.10, 13.05), (0, 13.06)]
BAND2 = [(0, 31.28), (.05, 31.30), (.07, 31.40), (.06, 31.44), (.06, 32.0), (.13, 32.06), (.18, 32.16), (.18, 32.22), (0, 32.26)]
BAND1 = [(0, 34.42), (.05, 34.45), (.07, 34.56), (.06, 34.60), (.10, 35.0), (.22, 35.14), (.36, 35.24), (.38, 35.40), (0, 35.48)]
TOPS = [(0, 39.02), (.05, 39.05), (.09, 39.14), (.05, 39.22), (.05, 39.92), (.10, 39.96), (.12, 40.24), (.26, 40.30), (.62, 40.44), (.68, 40.52), (.68, 40.72), (.74, 40.80), (.74, 40.86), (.34, 40.92), (.34, 41.42), (.40, 41.46), (.40, 41.55), (-.25, 41.56), (-.25, 40.95)]


def bands(B):
    P = around()
    a = A()
    for prof, c in ((BASE, W1), (BAND2, TC), (BAND1, TC), (TOPS, TC)):
        with B.paint(c, .03):
            B.band(P, prof, a, closed=False)
    w1 = Wall(B, (-X, YB), (-X, YF + RC))
    w2 = Wall(B, (-X + RC, YF), (X - RC, YF))
    w3 = Wall(B, (X, YF + RC), (X, 7.3))
    f = B.fine
    for w in (w1, w2, w3):
        L = w.L
        with B.paint(TC2, .04):
            if f and w is w3:
                w.repeat(.1, L - .1, round(L / .8), .4, 40.0, 40.22, .1, .24, a, "FB")
            elif f:
                w.repeat(.1, L - .1, round(L / .44), .21, 40.0, 40.22, .1, .24, a, "FLRB")            # dentils
                w.repeat(.05, L - .05, round(L / .5), .27, 39.28, 39.88, .05, .10, a, "FLR")           # flutes of the frieze
                w.repeat(0, L, round(L / .8), .34, 35.0, 35.2, .1, .30, a, "FLRB")
                w.repeat(.1, L - .1, round(L / .58), .28, 12.06, 12.24, .08, .32, a, "FLRB")
            n = round(L / 4.0)
            for i in range(n):
                for z, h in ((31.44, .56), (34.60, .42)):
                    if f and w is not w3:
                        w.B.carve(w, "cs_frieze_lo", L * (i + .5) / n, z, L / n * .99, .062, 1.0, height=h)
        with B.paint(TC, .05):
            n = round(L / 1.7)
            if n % 2 == 0:
                n -= 1
            for i in range(n):  # palmettes and small vases by turns, scrolls between them
                crest(B, w, L * (i + .5) / n, L / n, i % 2 == 0)
    for cx, a0 in ((-X + RC, 180), (X - RC, 270)):  # the same on the round corners
        o = Round(B, cx, YF + RC, RC, a0, a0 + 90, .6)
        with B.paint(TC, .05):
            if f:
                n = round(o.L / .44)
                for i in range(n):
                    u = o.L * (i + .5) / n
                    Wall.slab(o, u - .085, u + .085, 39.28, 39.88, .05, .10, a, "FLR")
                    Wall.slab(o, u - .075, u + .075, 40.0, 40.22, .1, .24, a, "FLRB")
            for i in range(3):
                t = Wall(B, o.P(o.L * i / 3, 0)[:2], o.P(o.L * (i + 1) / 3, 0)[:2])
                crest(B, t, t.L / 2, t.L * .98, i == 1)


def crest(B, w, c, L, big):
    """one piece of the crest on the cornice"""
    a, d, z = A(), .30, 41.5
    if big:
        q = [(-.30, 0), (-.26, .16), (-.40, .30), (-.56, .52), (-.50, .72), (-.36, .70), (-.36, .98), (-.20, .96), (-.12, 1.22), (0, 1.36), (.12, 1.22), (.20, .96), (.36, .98), (.36, .70), (.50, .72), (.56, .52), (.40, .30), (.26, .16), (.30, 0)]
        if not B.fine:
            q = [(-.30, 0), (-.56, .55), (-.36, .98), (0, 1.36), (.36, .98), (.56, .55), (.30, 0)]
    else:
        q = [(-.16, 0), (-.13, .30), (-.22, .42), (-.16, .62), (-.20, .74), (0, 1.0), (.20, .74), (.16, .62), (.22, .42), (.13, .30), (.16, 0)]
        if not B.fine:
            q = [(-.16, 0), (-.20, .74), (0, 1.0), (.20, .74), (.16, 0)]
    solid(B, w, Polygon([(c + x, z + y) for x, y in q]), d - .22, d, a, a)
    if B.fine:
        if big:  # ribs of the palmette
            for t in (-52, -26, 0, 26, 52):
                r = math.radians(t)
                l = 1.18 - .010 * abs(t) - .1
                p0, p1 = (c + .06 * math.sin(r), z + .18), (c + l * math.sin(r) * .62, z + .16 + (l - .14) * math.cos(r))
                n = (math.cos(r) * .045, -math.sin(r) * .045)
                B.raw([w.P(p0[0] - n[0] * .4, p0[1] - n[1] * .4, d + .005), w.P(p0[0] + n[0] * .4, p0[1] + n[1] * .4, d + .005), w.P(p1[0] + n[0], p1[1] + n[1], d + .05), w.P(p1[0] - n[0], p1[1] - n[1], d + .05)], [[0, 1, 2, 3]], [[(0, 0), (.1, 0), (.1, 1), (0, 1)]], a)
        else:
            B.sphere(w.P(c, z + .52, d + .02), .11, a, 5, 3)
    # scroll down to the next one
    s = 1 if big else -1
    for k in (-1, 1):
        x0, x1 = c + k * (.26 if big else .12), c + k * L / 2
        y0, y1 = (.34, .22) if big else (.12, .22)
        g = Polygon([(x0, z), (x1, z), (x1, z + y1 + .05), ((x0 + x1) / 2, z + (y0 + y1) / 2 - .02 * s), (x0, z + y0 + .06)])
        solid(B, w, g, d - .16, d - .03, a, a)


# ------------------------------------------------------------------ the white base with its shops

def pier(B, w, u0, u1, z0, zt=11.2):
    """white pier: plinth, two tall sunk fields, a cap with a chain of rings"""
    a = A()
    with B.paint(W1, .03):
        w.slab(u0, u1, z0, z0 + .55, -.5, .10, a, "FLRT")
        n = max(1, round((u1 - u0) / 1.7)) if B.fine else 1
        zz = [z0 + .55 + (10.55 - z0 - .55) * i / 4 for i in range(5)] if B.fine else [z0 + .55, 10.55]
        for i, (p, q) in enumerate(zip(zz, zz[1:])):
            for j in range(n):
                x0, x1 = u0 + (u1 - u0) * j / n, u0 + (u1 - u0) * (j + 1) / n
                w.rect(x0 + (.006 if j else 0), x1, p + .006, q, a)
        w.reveal(u0, u1, z0, zt, 0, -.6, a, "") if False else None
        w.slab(u0, u1, 10.55, zt, -.6, .07, a, "FLRB")
    if B.fine:
        with B.paint(W2, .03):
            w.slab(u0, u1, 10.55, 10.63, .07, .12, a, "FTB")
            n = max(1, round((u1 - u0) / .44))
            for i in range(n):
                c = u0 + (u1 - u0) * (i + .5) / n
                rim(B, w, arc(c, 10.90, .17, 0, 360, 10)[:-1], [(-.03, .07), (0, .10), (.035, .07)], a, True)


def storefront(B, w, u0, u1, z0, kind=0, sign=None):
    """black steel front between two piers, sunk .55 m"""
    a = A()
    d, zt = -.55, 11.2
    z0 += .02
    with B.paint(W1, .02):
        for u, s in ((u0, 1), (u1, 0)):
            e = [w.P(u, z0 - .2, 0), w.P(u, z0 - .2, d), w.P(u, zt, d), w.P(u, zt, 0)]
            B.raw(e if s else e[::-1], [[0, 1, 2, 3]], [[(0, z0), (.55, z0), (.55, zt), (0, zt)][:: 1 if s else -1]], a)
        w.reveal(u0, u1, z0, zt, 0, d, a, "T")
    with B.paint(raw("#3a3734"), 0):
        w.slab(u0, u1, z0 - .4, z0 + .42, d - .02, d + .12, M.granite, "FT")
        B.raw([w.P(u0, z0 - .01, 0), w.P(u1, z0 - .01, 0), w.P(u1, z0 - .01, d), w.P(u0, z0 - .01, d)], [[0, 1, 2, 3]], [[(u0, 0), (u1, 0), (u1, .5), (u0, .5)]], M.granite)
    zf = 9.35
    r = Rooms(int(abs(u0 * 7 + z0 * 13)) + 3, .92, -1)
    n = max(1, round((u1 - u0) / 2.9))
    for i in range(n):
        a0, a1 = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        k = kind and i == n // 2
        shop(B, w, (a0 + a1) / 2, (a1 - a0) / 2 - .11, z0 + (.05 if k else .42), 8.35, d + .02, Store((w.L, u0), (u0 + u1) / 2, z0, sign and sign[0]), 1 if k else 0)
        B.window(w, a0 + .1, a1 - .1, zf - .05, zt - .15, d + .02, r(.8, top=.02, bottom=.5), TIN(), BLACK, (.25, .5, .75), (), .06, .07, None, .04)
    m = TIN()
    with B.paint(BLACK, 0):
        w.slab(u0, u1, 8.35, zf - .05, d, d + .16, m, "FTB")
        for q in (8.42, zf - .16):
            w.slab(u0, u1, q, q + .05, d + .16, d + .20, m, "FTB" if B.fine else "F")
        w.slab(u0, u1, zt - .15, zt, d, d + .14, m, "FB")
        for i in range(n + 1):
            u = u0 + (u1 - u0) * i / n
            w.slab(max(u0, u - .12), min(u1, u + .12), z0, zt, d, d + .17, m, "FLR")
    if sign and B.fine:
        t, c_ = sign
        wd = min((u1 - u0) * .7, .235 * len(t))
        with B.paint(raw("#d8cba4"), 0):
            letters(B, w, t, (u0 + u1) / 2 - wd / 2, 8.68, .30, d + .165, d + .19, m, m, width=wd, back=False, serif=c_)


def lantern(B, w, u, z):
    """six-sided gilt lantern on a pier"""
    x, y, _ = w.P(u, 0, .34)
    with B.paint(raw("#8a6d33"), 0):
        m = BRASS()
        w.slab(u - .06, u + .06, z - .1, z + .5, 0, .05, m, "FLRTB")
        B.cyl(w.P(u, z + .62, 0), w.P(u, z + .62, .34), .018, .018, m, 5)
        B.lathe([(.03, -.24), (.05, -.20), (.03, -.15), (.15, -.02), (.16, 0)], m, 6, (x, y, z))
        B.lathe([(.23, .52), (.20, .56), (.13, .66), (.04, .70), (.03, .78)], m, 6, (x, y, z))
        for i in range(6):
            a = math.pi / 3 * i
            B.cyl((x + .15 * math.cos(a), y + .15 * math.sin(a), z), (x + .22 * math.cos(a), y + .22 * math.sin(a), z + .53), .012, .012, m, 4)
    with B.paint((1, 1, 1), 0):
        B.lathe([(.14, .01), (.205, .52)], LAMP(), 6, (x, y, z))


LOBBY = Hall("palace_lobby_rooms_windows", (9.4, 4.0, 9.0), (74, 86), 1.7, 1.0, 43, (0,))   # one behind the left and the middle arch, one behind the right


def marquee(B, w, c, z0):
    """the entrance in New Montgomery Street: three arches, doors, a canopy of iron and glass, flags"""
    a = A()
    h, zs = 1.62, 8.55
    for i in (-1, 0, 1):
        m = c + i * 4.7
        with B.paint(W1, .02):
            w.arch(m - h, m + h, z0, zs, a, 1.2, None, m - 2.35, m + 2.35, 11.2, n=12 if B.fine else 6, sill=False)
        r = Rooms(40 + i, 1.0, -1)
        for s in (-1, 1):
            shop(B, w, m + s * h / 2, h / 2 - .03, z0 + .05, 7.6, -1.16, Store("lobby", c - 2.35, z0, hall=LOBBY), 1)
        with B.paint(raw("#6d5a34"), 0):
            t = arc(m, zs, h - .04, 0, 180, 12 if B.fine else 6)
            ring = [(m - h + .04, 7.75), (m + h - .04, 7.75)] + t
            uv = r(1.0, top=.0, bottom=.5)
            g = lambda x, y: (uv[0][0] + (uv[1][0] - uv[0][0]) * (x - m + h) / (2 * h), uv[0][1] + (uv[2][1] - uv[0][1]) * (y - 7.75) / 2.5)
            shape(B, w, ring, rooms_mat(), -1.14, g)
            w.slab(m - h, m + h, 7.6, 7.78, -1.16, -1.02, BRASS(), "FTB")
            if B.fine:
                for k in (30, 60, 90, 120, 150):
                    q = math.radians(k)
                    B.cyl(w.P(m, 7.8 + .55, -1.10), w.P(m + (h - .05) * math.cos(q), zs + (h - .05) * math.sin(q), -1.10), .02, .02, BRASS(), 4)
        if B.fine:
            with B.paint(W2, .03):
                rim(B, w, arc(m, zs, h, 0, 180, 12), [(-.30, 0), (-.28, .06), (-.20, .07), (-.06, .05), (0, .05)][::-1], a)
                w.slab(m - .2, m + .2, zs + h - .02, zs + h + .62, 0, .16, a, "FLRTB")
        with B.paint(raw("#5b5348"), 0):
            B.raw([w.P(m - h, z0, 0), w.P(m + h, z0, 0), w.P(m + h, z0, -1.2), w.P(m - h, z0, -1.2)], [[0, 1, 2, 3]], [[(0, 0), (3, 0), (3, 1), (0, 1)]], M.granite)
    # canopy
    L, D = 7.4, 3.1
    with B.paint(BLACK, 0):
        m = TIN()
        w.slab(c - L, c + L, 7.55, 8.25, D - .06, D, m, "FTB")
        for s in (-1, 1):
            w.slab(c + s * L - (.06 if s > 0 else 0), c + s * L + (.06 if s < 0 else 0), 7.55, 8.25, 0, D, m, "LRTB")
        w.slab(c - L, c + L, 7.98, 8.06, 0, D - .06, m, "TB")
        if B.fine:
            w.repeat(c - L, c + L, 7, .10, 7.80, 7.98, .05, D - .08, m, "LRB")
            for q in (7.50, 8.22):
                w.slab(c - L - .05, c + L + .05, q, q + .08, D - .08, D + .06, m, "FTB")
            for s in (-1, 1):  # rods to the wall
                for u in (c + s * 6.9, c + s * 2.4):
                    B.cyl(w.P(u, 8.2, D - .15), w.P(u, 11.0, .05), .025, .025, m, 5)
            n = 36
            for i in range(n):  # fringe of small leaves along the edge
                u = c - L + 2 * L * (i + .5) / n
                w.B.raw([w.P(u - .13, 7.52, D - .02), w.P(u, 7.34, D - .02), w.P(u + .13, 7.52, D - .02)], [[0, 1, 2]], [[(0, 0), (.1, .1), (.2, 0)]], m)
    if B.fine:
        with B.paint(raw("#cdb878"), 0):
            letters(B, w, "PALACE HOTEL", c - 2.6, 7.70, .42, D, D + .03, NAME(), BRASS(), width=5.2, back=False, serif=True)
    with B.paint((1, 1, 1), 0):
        for i in range(6):
            w.slab(c - L + 2 * L * (i + .5) / 6 - .2, c - L + 2 * L * (i + .5) / 6 + .2, 7.93, 7.98, D * .45, D * .45 + .4, LAMP(), "B")
    if B.fine:
        for i, q in enumerate(("#8c2a26", "#2d4468", "#c9b98f")):
            u = c - 4.7 + 4.7 * i
            p0, p1 = w.P(u, 9.1, D - .3), w.P(u, 11.3, D + 1.7)
            with B.paint(raw("#d2cdbf"), 0):
                B.cyl(p0, p1, .035, .025, IRON(), 6)
                B.sphere(p1, .07, BRASS(), 6, 4)
            with B.paint(raw(q), 0):
                n = 6
                V, U = [], []
                for k in range(n + 1):
                    t = k / n
                    x = w.P(u + .10 * math.sin(5 * t + i), 11.25 - 1.35 * t - .15 * t * (1 - t), D + 1.65 - .12 * t)
                    y = w.P(u + .10 * math.sin(5 * t + 1.4 + i), 10.15 - 1.25 * t, D + .65 - .06 * t)
                    V += [x, y]
                    U += [(0, t), (1, t)]
                B.raw(V, [[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(n)], [[U[j] for j in (2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2)] for k in range(n)], plain("lm_cloth", "#ffffff", .82, 0, double=True))
        for u in (c - 7.6, c + 7.6):
            lantern(B, w, u, 7.6)


# ------------------------------------------------------------------ the street fronts

END = 16.4            # corner part: strip, three windows, strip


def cornerpart(B, w, s, z0, names):
    """the part of a front beside a round corner. s = +1: the corner is at u = 0; -1: at its far end"""
    u = (lambda a, b: (a, b)) if s > 0 else (lambda a, b: (w.L - b, w.L - a))
    quoins(B, w, *u(.35, 2.65))
    quoins(B, w, *u(13.05, 15.35))
    with B.paint(C1, .02):
        w.rect(*u(0, .35), Z["base"], Z["b2"][0], BR())
        w.rect(*u(15.35, END), Z["base"], Z["b2"][0], BR())
    us = sorted(sum(u(c, c)) / 2 for c in (4.45, 7.85, 11.25))
    rows(B, w, us, *u(2.65, 13.05))
    upper(B, w, us, *u(0, END))
    pier(B, w, *u(0, 2.9), z0(sum(u(0, 2.9)) / 2))
    a, b = u(2.9, 12.8)
    storefront(B, w, a, b, z0((a + b) / 2), 1, names)
    pier(B, w, *u(12.8, END), z0(sum(u(12.8, END)) / 2))


def front(B, w, z0, plan, names, door=None):
    """a whole street front between its round corners. plan: window positions of the long middle, from its left end"""
    L = w.L - 2 * END
    B.vary = .02
    rows(B, w, [END + v for v in plan], END, w.L - END)
    upper(B, w, [END + v for v in plan], END, w.L - END)
    n = round(L / 7.8)
    p = L / n
    i = 0
    if door is not None:
        door = round((door - END) / p - .5)
    while i < n:
        a, b = END + p * i, END + p * (i + 1)
        if door is not None and i == door - 1:  # two bays and a bit: the entrance
            b = END + p * (i + 3)
            c = (a + b) / 2
            zz = z0(c)
            pier(B, w, a, c - 7.05, zz)
            marquee(B, w, c, zz)
            pier(B, w, c + 7.05, b, zz)
            i += 3
            continue
        pier(B, w, a, a + 1.05, z0(a))
        pier(B, w, b - 1.05, b, z0(b))
        storefront(B, w, a + 1.05, b - 1.05, z0((a + b) / 2), i % 2, names[i % len(names)])
        i += 1


def corner_(B, cx, a0, z0, sign):
    """round corner: one window to a storey, the door below"""
    o = Round(B, cx, YF + RC, RC, a0, a0 + 90, .55)
    m = o.L / 2
    rows(B, o, [m], 0, o.L)
    z7, z8 = Z["s7"], Z["s8"]
    with B.paint(TC, .02):
        B.opening(o, (0, o.L), (z7, Z["b1"][0]), [(m - HW, m + HW, z7 + .02, z7 + 2.02)], A(), 0, .34)
    pane(B, o, m, z7 + .02, z7 + 2.02, -.36)
    grid(B, o, m - HW, m + HW, z7 + .02, .42)
    t = Wall(B, o.P(m - .86, 0)[:2], o.P(m + .86, 0)[:2])
    with B.paint(C1, .02):
        o.rect(0, m - .86, z8, Z["top"], BR())
        o.rect(m + .86, o.L, z8, Z["top"], BR())
    upper(B, t, [t.L / 2], 0, t.L) if False else None
    with B.paint(C1, .02):
        t.rect(0, t.L, z8, z8 + .38, BR())
        t.arch(t.L / 2 - .78, t.L / 2 + .78, z8 + .38, z8 + 1.98, BR(), .36, (rooms_mat(), RM(w=.9)), 0, t.L, Z["top"], n=10 if B.fine else 5)
    grid(B, t, t.L / 2 - .78, t.L / 2 + .78, z8 + .38, .44)
    a = A()
    with B.paint(W1, .02):
        zd = 8.9
        B.opening(o, (0, o.L), (z0, 11.2), [(m - 1.05, m + 1.05, z0 + .02, zd)], a, 0, .5)
        o.slab(0, o.L, z0 - .5, z0 + .5, -.1, .08, a, "FT") if False else None
        o.slab(0, o.L, 10.55, 11.2, 0, .07, a, "FB")
    shop(B, t, t.L / 2, .98, z0 + .06, zd - .02, -.52, Rooms(77, 1.0, -1), 1)
    if sign and B.fine:
        with B.paint(BLACK, 0):
            t.slab(t.L / 2 - 1.0, t.L / 2 + 1.0, 9.1, 9.75, .02, .22, TIN(), "FLRTB")
        with B.paint(raw("#d8cba4"), 0):
            letters(B, t, sign, t.L / 2 - .82, 9.29, .26, .22, .245, TIN(), TIN(), width=1.64, back=False, serif=True)


def streets(B):
    w = Wall(B, (-X + RC, YF), (X - RC, YF))
    g = lambda u: ground(w.P(u, 0)[0], YF)
    L = w.L - 2 * END
    n = 6
    p = L / n
    plan = [p * i + p / 2 + s * 1.32 for i in range(n) for s in (-1, 1)]
    cornerpart(B, w, 1, g, ("GOLDEN GATE SWEETS", True))
    cornerpart(B, w, -1, g, ("BAY BRIDGE LUGGAGE", True))
    front(B, w, g, plan, [("COURT FLORIST", True), ("UNION PENS", True), None, ("THE SMALL TEA ROOM", True)])
    w = Wall(B, (-X, YB), (-X, YF + RC))
    h = lambda u: ground(-X, w.P(u, 0)[1])
    L = w.L - 2 * END
    n = 9
    p = L / n
    plan = []
    for i in range(n):
        plan += [p * i + p / 2 + s * 1.32 for s in (-1, 1)] if i % 2 else [p * i + p / 2 + s * 2.0 for s in (-1, 1)]
    cornerpart(B, w, -1, h, ("GOLDEN GATE SWEETS", True))
    cornerpart(B, w, 1, h, None)
    front(B, w, h, plan, [None, ("GARDEN COURT", True), ("LANTERN BAR", True), None], door=w.L / 2 + 2)
    corner_(B, -X + RC, 180, ground(-X, YF), "SWEETS")
    corner_(B, X - RC, 270, ground(X, YF), None)
    # the alley: brick to the ground, the ornament goes on above
    w = Wall(B, (X, YF + RC), (X, 7.3))
    us = [2.4 + 3.95 * i + 1.2 for i in range(14)]
    rows(B, w, us, 0, w.L)
    upper(B, w, us, 0, w.L)
    with B.paint(W2, .03):
        w.rect(0, w.L, 2.5, 5.6, A())
        us2 = [q for q in us[1::2]]
        B.opening(w, (0, w.L), (5.6, 11.2), [(q - 1.1, q + 1.1, 7.3, 10.2) for q in us2], A(), 0, .35)
        for q in us2:
            B.window(w, q - 1.1, q + 1.1, 7.3, 10.2, -.35, Rooms(3, .4)(w=.9), TIN(), BLACK, (.5,), (.7,), .07, .07)


# ------------------------------------------------------------------ courts, roofs, the wings behind

def plainwall(B, a, b, z0, z1, m0=1.6, step=3.9, lo=None):
    """brick towards a court: windows without depth"""
    w = Wall(B, a, b)
    with B.paint(C2, .03):
        w.rect(0, w.L, z0, z1, BR())
    n = max(1, round((w.L - 2 * m0) / step))
    zz = [z for z in (13.35, 17.25, 21.0, 24.72, 28.4, 32.2, 35.8) if z > (lo or z0) + .4 and z + 2.2 < z1]
    for i in range(n):
        c = m0 + (w.L - 2 * m0) * (i + .5) / n
        for z in zz:
            w.rect(c - .75, c + .75, z, z + 1.95, rooms_mat(), .012, RM(w=.9))
            if B.fine:
                with B.paint(TC2, 0):
                    w.slab(c - .85, c + .85, z - .14, z, 0, .08, A(), "FT")


def roofs(B, F=None):
    m = F or M.roof
    R = 41.0
    a = F or BR()
    P = [(-X + .25, YB), (-X + .25, YF + 1.2), (-X + 1.2, YF + .25), (X - 1.2, YF + .25), (X - .25, YF + 1.2), (X - .25, 7.3), (22.7, 7.3), (22.7, -13), (-22.6, -13), (-22.6, YB)]
    court = rect_ring(-22.6, -39.6, 22.7, -30.4)
    with B.paint(raw("#8b857a"), 0):
        B.flat([P, court], R, m)
        for x0, y0, x1, y1, z in ((-22.6, 12, 22.7, 38.2, 17.0), (-22.6, 38.2, 22.7, 52.3, 20.6), (22.7, 7.3, X, 25, 25.2), (22.7, 25, X, 52.3, 28.9), (-22.6, -39.6, 22.7, -30.4, 12.0), (-22.6, -13, 22.7, 12, 13.2)):
            B.flat([rect_ring(x0, y0, x1, y1)], z, m)
    if F:
        w = lambda p, q, z0, z1: Wall(B, p, q).rect(0, math.dist(p, q), z0, z1, F)
    else:
        w = lambda p, q, z0, z1: plainwall(B, p, q, z0, z1)
    w((-22.6, -30.4), (22.7, -30.4), 12, R) if False else None
    w((22.7, -39.6), (-22.6, -39.6), 12, R)      # looks to the back into the first court
    w((-22.6, -30.4), (22.7, -30.4), 12, R)
    w((-22.6, -39.6), (-22.6, -30.4), 12, R)
    w((22.7, -30.4), (22.7, -39.6), 12, R)
    w((22.7, -13), (-22.6, -13), 13.2, R)        # to the Garden Court
    w((22.7, 7.3), (22.7, -13), 13.2, R)
    w((-22.6, -13), (-22.6, 52.4), 13.2, R)
    w((X, 7.3), (22.7, 7.3), 25.2, R)
    w((22.7, 25), (22.7, 7.3), 13.2, 25.2)
    w((22.7, 52.3), (22.7, 25), 17, 28.9)
    w((X, 7.3), (X, 25), 1.0, 25.2)
    w((X, 25), (X, YB), 1.0, 28.9)
    w((X, YB), (22.7, YB), 1.0, 28.9)
    w((22.7, YB), (-22.6, YB), 1.0, 20.6)
    w((-22.6, YB), (-X, YB), 1.0, 41.5)
    w((22.7, 25), (X, 25), 25.2, 28.9)
    w((-22.6, 38.2), (22.7, 38.2), 17.0, 20.6)
    if not F:
        with B.paint(TC2, .03):
            for p, z in (([(22.7, 52.35), (22.7, 25.1), (X, 25.1), (X, 52.35)], 28.9), ([(X, 7.3), (X, 25)], 25.2), ([(X, YB), (-22.6, YB)], 20.6)):
                B.band(p, [(0, z - .1), (.08, z - .05), (.08, z + .55), (-.3, z + .6), (-.3, z)], A(), closed=False) if len(p) == 2 else None
            B.band([(22.7, 7.0), (22.7, -13), (-22.6, -13), (-22.6, 52.2)][::-1], [(0, R - .1), (.10, R - .05), (.10, R + .5), (-.3, R + .55), (-.3, R)], A(), closed=False) if False else None
            B.band([(22.7, 7.3), (22.7, -13), (-22.6, -13), (-22.6, YB)], [(0, R - .1), (.08, R), (.08, R + .5), (-.3, R + .52), (-.3, R)], A(), closed=False)
            B.band([(-22.6, -39.6), (-22.6, -30.4), (22.7, -30.4), (22.7, -39.6)], [(0, R - .1), (.08, R), (.08, R + .5), (-.3, R + .52), (-.3, R)], A())
    # houses on the roof
    g = F or M.stucco
    with B.paint(raw("#a39a8a"), 0):
        for x0, y0, x1, y1, z in ((-31.6, -24.2, -23, -13.4, 50.6), (22.9, -28.6, 29.2, -14.2, 50.2), (14.8, -27.2, 22.9, -22.8, 49.6), (-31, 13.2, -22.8, 40, 45.6), (24, -7, 29.5, -3, 46.6), (-20, -24, -8, -17, 44.2)):
            B.box(((x0 + x1) / 2, (y0 + y1) / 2, (R + z) / 2), (x1 - x0, y1 - y0, z - R), g, faces="xXyYZ")
    if not F and B.fine:
        r = random.Random(9)
        with B.paint(raw("#8f9192"), .05):
            for _ in range(26):  # fans and boxes
                x, y = r.choice(((r.uniform(-38, -33), r.uniform(-46, 48)), (r.uniform(31, 38), r.uniform(-46, 4)), (r.uniform(-20, 20), r.uniform(-49, -42)), (r.uniform(-20, 20), r.uniform(14, 26))))
                z = R if abs(x) > 23 or y < 0 else 17.0
                s = r.uniform(.7, 2.0)
                B.box((x, y, z + s * .4), (s, s * r.uniform(.7, 1.6), s * .8), M.metal, faces="xXyYZ")
    # the glass roof of the Garden Court, and the smaller one over the pool
    G = F or SKY()
    for x0, y0, x1, y1, z0, z1, e in ((-20, -12.0, 20, 11.2, 13.2, 20.4, 6.0), (-18, 27, 18, 37, 17.0, 20.8, 3.2)):
        n = 5 if not F else 2
        lv = []
        for i in range(n + 1):
            t = math.pi / 2 * i / n
            k = e * (1 - math.cos(t))
            lv.append((k, z0 + .6 + (z1 - z0 - .6) * math.sin(t)))
        rg = lambda k: rect_ring(x0 + k, y0 + k, x1 - k, y1 - k)
        with B.paint(raw("#b9b6aa"), 0):
            B.band(rg(0), [(0, z0), (0, z0 + .6)], F or A())
        for (k0, za), (k1, zb) in zip(lv, lv[1:]):
            p, q = rg(k0), rg(k1)
            for j in range(4):
                o, u = p[j], p[(j + 1) % 4]
                o2, u2 = q[j], q[(j + 1) % 4]
                B.raw([(*o, za), (*u, za), (*u2, zb), (*o2, zb)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], G)
        B.flat([rg(e)], z1, G)
        if not F and B.fine:
            with B.paint(raw("#7d8781"), 0):
                t_ = TIN()
                for j in range(2):  # ribs over the length
                    n = 13
                    for i in range(1, n):
                        x = x0 + (x1 - x0) * i / n
                        k = [(y0 + a if j == 0 else y1 - a, z) for a, z in lv]
                        ok = min(x - x0, x1 - x)
                        P_ = [(x, y, z + .05) for (y, z), (a, _) in zip(k, lv) if a <= ok]
                        if len(P_) > 1:
                            B.tube(P_, .06, t_, 4)
                        if ok > e and j == 0:
                            B.cyl((x, y0 + e, z1 + .05), (x, y1 - e, z1 + .05), .06, .06, t_, 4)
                    n = 7
                    for i in range(1, n):
                        y = y0 + (y1 - y0) * i / n
                        ok = min(y - y0, y1 - y)
                        P_ = [(x0 + a if j == 0 else x1 - a, y, z + .05) for a, z in lv if a <= ok]
                        if len(P_) > 1:
                            B.tube(P_, .06, t_, 4)
                for a, z in lv[1:-1]:
                    r_ = [(*p, z + .04) for p in rg(a)]
                    B.tube(r_ + r_[:1], .05, t_, 4)


def signs(B, F=None):
    """the red letters on their scaffold over New Montgomery Street, and the small one at the corner"""
    for (xa, ya), (xb, yb), z0, z1, T in (((-38.2, -12.4), (-29.4, 9.2), 44.2, 55.4, ("PALACE", "HOTEL")), ((27.0, -53.6 + 1.6), (39.0, -46.4), 43.8, 50.6, ("PALACE",))):
        w = Wall(B, (xb, yb), (xa, ya)) if xa < 0 else Wall(B, (xa, ya), (xb, yb))
        L = w.L
        if F:
            w.rect(0, L, z0 + 1.6, z1, F)
            r = Wall(B, w.P(L, 0)[:2], w.P(0, 0)[:2])
            r.rect(0, L, z0 + 1.6, z1, F, .02)
            continue
        m = IRON()
        with B.paint(raw("#4b4a47"), 0):
            n = max(3, round(L / 3.2))
            for i in range(n + 1):
                u = L * i / n
                beam(B, w.P(u, 41, -.35), w.P(u, z1, -.35), .10, .10, m, chamfer=0)
                if B.fine:
                    beam(B, w.P(u, 41, -2.4), w.P(u, z0 + (z1 - z0) * .7, -.4), .07, .07, m, chamfer=0)
            k = 6 if B.fine else 3
            for i in range(k):
                z = z0 + (z1 - z0) * i / (k - 1)
                beam(B, w.P(0, z, -.35), w.P(L, z, -.35), .08, .08, m, chamfer=0)
            if B.fine:
                for i in range(n):
                    a, b = L * i / n, L * (i + 1) / n
                    beam(B, w.P(a, z0, -.38), w.P(b, z1, -.38), .05, .05, m, chamfer=0)
        h = (z1 - z0 - .6 * (len(T) - 1)) / len(T) * .9
        for i, t in enumerate(T):
            z = z1 - (i + 1) * h - i * .6
            with B.paint((1, 1, 1), 0):
                letters(B, w, t, L * .04, z, h, -.22, -.05, SIGN(), SIGN(), width=L * .92, back=True, stroke=.17)


def note(s):
    log(s)


def build(B):
    streets(B)
    note("street fronts")
    bands(B)
    note("bands")
    roofs(B)
    signs(B)
    note("roofs")


def far(B):
    F = far_mat()
    P = [(-X, YB), (-X, YF + 1.2), (-X + 1.2, YF), (X - 1.2, YF), (X, YF + 1.2), (X, 7.3)]
    B.band(P, [(0, 1.0), (0, 12.2), (.45, 12.5), (0, 13.1), (0, 40.2), (.7, 40.6), (.35, 41.0), (.3, 42.3), (-.1, 42.3), (-.1, 41.0)], F, closed=False)
    roofs(B, F)
    signs(B, F)
    w = Wall(B, (-X, YB), (-X, YF))
    w.slab(YB + 0 - 4.5, YB + 11.5, 7.5, 8.3, 0, 3.1, F, "FLRTB")


def night():
    """lamps on the cornice of the base that wash the strips, shop light on the sidewalk side, the canopy"""
    L = []
    for w, n in ((Wall(B_, (-X + RC, YF), (X - RC, YF)), 1), (Wall(B_, (-X, YB), (-X, YF + RC)), 2)):
        for u in (1.5, 14.2, w.L - 14.2, w.L - 1.5):
            L.append(dict(at=w.P(u, 13.3, .55), to=w.P(u, 24, .1), cd=5200, cone=60, blend=1.0, size=.08, color="#ffd49a"))
        k = round(w.L / 8)
        for i in range(k):
            u = w.L * (i + .5) / k
            L.append(dict(at=w.P(u, 8.2, -.25), to=w.P(u, 4, 1.0), area=(4.0, .25), lm=1500, color="#ffdcae"))
            L.append(dict(at=w.P(u, 41.0, .85), to=w.P(u, 36, -.2), area=(6.0, .12), lm=900, color="#ffd49a"))
    w = Wall(B_, (-X, YB), (-X, YF + RC))
    c = 51
    L.append(dict(at=w.P(c, 7.45, 1.5), to=w.P(c, 0, 1.2), area=(13, 1.6), lm=9500, color="#ffd49a"))
    for x, y, lx in ((-34.5, -1.5, 5200),):
        L.append(dict(at=(x - 1.5, y + .7, 50), to=(x - 6, y + 2.6, 46), area=(1, 8), lm=lx, color="#ff2e1c"))
    return dict(lamps=L)


class _B:
    at = None


B_ = None


def heed(p):
    import weather as WE
    return WE.street(p, 11, .42) * (1.0 if p["n"][1] < -.7 or p["n"][0] < -.7 else .35)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.9, repairs=.8, q=62))
V = [(-25, 10, 150, (0, 0, 24), 50), (-45, 6, 70, (-30, -40, 20), 60), (160, 40, 190, (0, 0, 24), 46)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-66, -84, 1.7), (-28, -30, 22), 70, 0), ((-46, -38, 1.7), (-40.6, -44, 6.6), 78, 0), ((-52, 8, 1.7), (-41, 0, 8.4), 74, 0), ((-10, -80, 22), (-10, -52, 27), 60, 0), ((-34, -57.5, 1.7), (-28, -52, 8), 80, 0),
        ((-66, -84, 1.7), (-28, -30, 22), 70, 1), ((-52, 8, 1.7), (-41, 0, 8.4), 74, 1), ((90, 110, 95), (0, 0, 20), 50, 0), ((-20, -66, 32), (-14, -52, 36), 40, 0), ((-49, -26, 1.7), (-40.6, -29, 4.2), 74, 0), ((90, 110, 95), (0, 0, 20), 50, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    B_ = CM("night")
    if flag("count"):
        seen = counted(["grid", "pane", "lintel", "rows", "upper", "quoins", "bands", "crest", "pier", "storefront", "marquee", "lantern", "plainwall", "roofs", "signs", "corner_", "letters"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log('all', sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else dict(**WEAR, floods=dict(night(), size=1024)))
        k = flag("look")
        look(ob, "palace_hotel", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-X, YF), (X, YF), (X, 7.3), (X, YB), (-X, YB)], extrude=2.2, reach=4.5, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
