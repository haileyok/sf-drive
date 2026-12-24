"""Bill Graham Civic Auditorium, the Exposition Auditorium of 1915, 99 Grove Street: grey stone, three great arches between pairs of Tuscan columns, two pavilions with cartouches, the long
flat marquee, and behind it all the eight-sided roof of the hall.

  tools/b.sh bill_graham.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms      (auditorium_sheet.py first)
Outline, depths of the front, heights, flagpoles, fire stairs and roofs from the lidar of 2023; what lies between them measured on photographs of 2006 to 2018. The programme on the boards, the
posters and the flags are invented; the colours behind the arches are those of an evening in 2018."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from opera_house import slope

S = Site("bill_graham", -112.30, -24.40, 350.6, 18.75, "lidar 2023; front = Grove Street", lots=[76, "ow1288520645"])
A = lambda: M.ashlar
ST, ST2, ST3 = col("#9d9b94"), col("#a5a39b"), col("#8c8a82")
BRICK = raw("#b3a184")                  # buff brick of the sides
GREEN = raw("#4a5a52")                  # bronze gone green, of the great windows
MARQ = raw("#58665d")
FIELD = raw("#36403a")                  # soot between the crosses of its edge
DKBR = raw("#4a4236")
WHITE = raw("#d8d6cc")
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
BR = lambda: sheet_mat("lm_whitebrick", 1.28, base="whitebrick")
ARCH = lambda: sheet_mat("bgarch_windows", 1.0, emissive=True, base="bgarch", strength=1.25)
BULB = lambda: plain("bg_bulb_glow", "#f2efe4", .3, 0, "#fff1d6", 5.0)
BOARD = lambda: plain("bg_board_glow", "#efeee8", .35, 0, "#fbf7ea", 1.3)
RM = Rooms(76, .22, .35)
HALL = Lobby("bg_rooms_windows", (9.0, 5.0, 11.5), ("foyer",), 1.1, .35)
#   floor 0 = the pavement of Grove Street; plinth, string course, foot of the shafts' plinths, foot and head of the order, cornice, top of the attic over the wings and in the middle
ZP, ZS, ZT, ZO, ZH, ZC, ZW, ZM = 1.45, 8.95, 9.35, 10.65, 18.40, 20.75, 22.05, 24.95
LOW = -1.7
XA = (-16.5, 0.0, 16.5)                 # the arches
XQ = (-24.75, -8.25, 8.25, 24.75)       # the pairs of columns between them
XV = 35.15                              # middle of a pavilion
YF, YV, YW = -36.9, -40.0, -35.65       # front of the middle, of the pavilions, of the wings
XE, XS = 61.4, 60.2                     # corner blocks, sides behind them
HALF = [(28.6, YF), (28.6, -38.3), (30.0, -38.3), (30.0, YV), (40.3, YV), (40.3, -38.3), (41.6, -38.3), (41.6, YW), (XE, YW), (XE, -22.6), (XS, -22.6)]
OUT = [(-x, y) for x, y in reversed(HALF)] + HALF
#   the entablature steps forward over the pairs of columns
MID = [p for c in XQ for p in ((c - 2.2, YF), (c - 2.2, YF - .65), (c + 2.2, YF - .65), (c + 2.2, YF))]
ENT = [(-x, y) for x, y in reversed(HALF)] + MID + HALF


def note(s):
    log(s)


def rusticated(B, w, u0, u1, z0, z1, holes=(), d=0.0, n=None):
    """courses of 62 cm with deep joints; the reveals of what is cut into them come from the caller"""
    n = n or round((z1 - z0) / .625)
    if B.fine:
        B.rustic(w, u0, u1, z0, z1, A(), holes, n, .075, .07, d)
    else:
        hs = [(max(h[0], u0), min(h[1], u1), max(h[2], z0), min(h[3], z1)) for h in holes if h[1] > u0 and h[0] < u1 and h[3] > z0 and h[2] < z1]
        B.opening(w, (u0, u1), (z0, z1), hs, A(), d, .40)


def base_wall(B, w, holes=(), low=LOW):
    """plinth, eleven or twelve courses, up to the string course"""
    L = w.L
    with B.paint(ST3, .03):
        o = d_(L)                       # at a corner it goes on as far as it stands out, to meet its neighbour
        x = -o
        for a, b in sorted((h[0], h[1]) for h in holes if h[2] < ZP - .2) + [(L + o, L + o)]:
            if a - x > .02:
                B.plinth(w, x, a, low, [-.55, .45, ZP] if B.fine else [ZP], o, A(), 2.2, .20, ("L" if x > 0 else "") + ("R" if a < L else ""))
            x = b
    with B.paint(ST, .04):
        if L > 1.0:
            rusticated(B, w, 0, L, ZP, ZS, holes)
        elif B.fine:
            w.rect(0, L, ZP, ZS, A(), -.07)
            for i in range(12):
                w.slab(0, L, ZP + .625 * i + .04, ZP + .625 * i + .585, -.07, 0, A(), "FTB")
        else:
            w.rect(0, L, ZP, ZS, A())
        w.rect(0, L, ZS, ZT, A())


def d_(L):
    return .10 if L > .8 else .08


def sash(B, w, c, h, z0, z1, d, deep=.35, rail=.5, uv=None, tint=WHITE, bars=(.5,)):
    """a window in its reveal"""
    B.window(w, c - h, c + h, z0, z1, d - deep, uv or RM(), TIN(), tint, bars, (rail,) if rail else (), .07, .06, None, .05)


def frame(B, w, c, h, z0, z1, d=0.0, t=.24, out=.09, sill=True):
    m = A()
    with B.paint(ST2, .03):
        if B.fine:
            rim(B, w, [(c - h, z0), (c - h, z1), (c + h, z1), (c + h, z0)], [(0, d - .02), (0, d + out * .5), (t * .45, d + out * .55), (t * .5, d + out * .9), (t, d + out), (t, d)], m)
        else:
            B.surround(w, c - h, c + h, z0, z1, m, t, out, 0, d)
        if sill:
            w.slab(c - h - t - .08, c + h + t + .08, z0 - .16, z0, d - .02, d + .17, m, "FLRTB")


def hooded(B, w, c, d=0.0, h=.78, z0=9.55, z1=12.85):
    """window of the main floor: moulded frame, frieze, segmental hood on two scrolled brackets"""
    f, m = B.fine, A()
    sash(B, w, c, h, z0, z1, d, .42, .70, RM(lit=.35, w=.9))
    frame(B, w, c, h, z0, z1, d, .30, .11, False)
    with B.paint(ST2, .03):
        w.slab(c - h - .28, c + h + .28, z1 + .30, z1 + .74, d, d + .08, m, "FLRB")
        for s in (-1, 1):
            q = c + s * (h + .20)
            bracket(B, w, q, z1 - .30, z1 + .76, .26, m, .42)
        R, a = 1.72, 47.5                               # the hood: an arc over a flat moulding
        y = z1 + 1.52 - R
        e = h + .47
        w.slab(c - e, c + e, z1 + .74, z1 + .90, d, d + .46, m, "FLRTB")
        p = arc(c, y, R, 90 + a, 90 - a, 12 if f else 5)
        rim(B, w, p, [(-.02, d + .02), (-.02, d + .36), (.05, d + .40), (.07, d + .47), (.14, d + .52), (.17, d + .52), (.20, d)] if f else [(-.02, d + .02), (-.02, d + .4), (.17, d + .52), (.20, d)], m)
        fan = [w.P(u, z - .01, d + .16) for u, z in p]
        B.raw(fan, [list(range(len(fan)))], [[(u, z) for u, z in p]], m)


def attic_window(B, w, c, d=0.0, h=.60, z0=15.70, z1=17.45, slats=False):
    B.window(w, c - h, c + h, z0, z1, d - .40, RM(lit=.12), TIN(), DKBR if slats else WHITE, (), tuple(k / 9 for k in range(1, 9)) if slats and B.fine else (.52,), .06, .05, None, .045)
    frame(B, w, c, h, z0, z1, d, .20, .06)


def mezzanine(B, w, c, d=0.0, h=.62, z0=6.45, z1=7.70, two=False):
    for q in ((c - .62, c + .62) if two else (c,)):
        sash(B, w, q, .48 if two else h, z0, z1, d, .38, .45, RM(lit=.3))
    if two:
        with B.paint(ST2, .02):
            w.slab(c - .14, c + .14, z0, z1, d - .38, d - .03, A(), "FLR")
    with B.paint(ST2, .02):
        e = 1.10 if two else h
        w.slab(c - e - .10, c + e + .10, z0 - .20, z0, d - .10, d + .10, A(), "FLRTB")


def balcony(B, w, c, h, out, cs, d=0.0):
    """slab on scrolled consoles, balusters between posts"""
    f, m = B.fine, A()
    z = ZT
    with B.paint(ST2, .03):
        for u in cs:
            bracket(B, w, c + u, 6.75, z - .42, .42, m, out * .92)
        w.slab(c - h, c + h, z - .42, z - .28, d, d + out - .10, m, "FLRB")
        w.slab(c - h - .06, c + h + .06, z - .28, z, d, d + out, m, "FLRTB")
        t = .30
        z1 = z + 1.02
        for s in (-1, 1):
            u = c + s * (h - .28)
            w.slab(u - .30, u + .30, z, z1, d + out - .46, d + out - .06, m, "FLRB")
            w.slab(u - .34, u + .34, z1 - .12, z1, d + out - .50, d + out - .01, m, "FLRTB")
            a, b = sorted((c + s * (h - .10), c + s * (h - .38)))
            w.slab(a, b, z, z1 - .12, d, d + out - .46, m, "LRB")
            w.slab(a - .03, b + .03, z1 - .12, z1, d, d + out - .46, m, "LRTB")
        v = Wall(B, w.P(c - h + .55, 0, d + out - .26)[:2], w.P(c + h - .55, 0, d + out - .26)[:2])
        B.balustrade(v, 0, v.L, z, 1.0, m, n=max(3, round(v.L / (.30 if f else .75))), r=.085, d=0, posts=(0, 0), seg=6 if f else 3, t=t)


def portal(B, w, c, h=1.05, z1=3.41, d=0.0, deep=1.25, key="wing"):
    """deep doorway in a flat moulded frame"""
    f, m, t = B.fine, A(), TIN()
    dd = d - deep
    zt = 2.45
    w.rect(c - h, c + h, .02, z1, HALL.mat(), dd, HALL.front((c - h, c + h), (.02, z1), key, 0))
    with B.paint(DKBR, 0):
        for a, b in ((c - h, c - h + .10), (c + h - .10, c + h)):
            w.slab(a, b, .02, z1, dd, dd + .12, t, "FLR")
        w.slab(c - h, c + h, z1 - .10, z1, dd, dd + .12, t, "FB")
        w.slab(c - h, c + h, zt, zt + .11, dd, dd + .12, t, "FTB")
        for a, b in ((c - h + .10, c - .01), (c + .01, c + h - .10)):
            for q in ((a, a + .09, .04, zt), (b - .09, b, .04, zt), (a + .09, b - .09, .04, .27), (a + .09, b - .09, zt - .10, zt)):
                w.slab(*q, dd, dd + .08, t, "FLRTB" if f else "F")
            if f:
                w.slab(a + .09, b - .09, 1.02, 1.08, dd + .10, dd + .14, t, "FTB")
    with B.paint(ST2, .03):
        w.reveal(c - h, c + h, 0, z1, d, dd, m, "LRT")
        B.raw([w.P(c - h, .02, d), w.P(c + h, .02, d), w.P(c + h, .02, dd), w.P(c - h, .02, dd)], [[0, 1, 2, 3]], [[(0, 0), (2 * h, 0), (2 * h, deep), (0, deep)]], M.granite)
        pr = [(0, d - .1), (0, d + .05), (.16, d + .06), (.19, d + .12), (.40, d + .13), (.44, d + .19), (.56, d + .19), (.56, d)] if f else [(0, d - .1), (0, d + .1), (.56, d + .19), (.56, d)]
        rim(B, w, [(c - h, 0), (c - h, z1), (c + h, z1), (c + h, 0)], pr, m)
        w.slab(c - h - .60, c + h + .60, z1 + .56, z1 + .72, d, d + .27, m, "FLRTB")


def tuscan(B, x, y, z0, h, r):
    f, m = B.fine, A()
    s = 24 if f else 9
    k = .86
    B.box((x, y, z0 + r * .17), (r * 2.7, r * 2.7, r * .34), m, faces="xXyYZ")
    pr = [(1.30, .34), (1.35, .46), (1.35, .60), (1.28, .70), (1.10, .74), (1.10, .82), (1.0, .95)]
    P = [(r * a, r * b) for a, b in pr] if f else [(r * 1.33, r * .34), (r, r * .95)]
    P += [(r * .998, h * .30), (r * .955, h * .62)] if f else []
    n = h - r * 1.42
    P += [(r * k, n), (r * k * 1.07, n + .03), (r * k * 1.07, n + .10), (r * k, n + .13), (r * k, h - r * .86), (r * k * 1.04, h - r * .82), (r * k * 1.04, h - r * .76), (r * k * 1.28, h - r * .40), (r * k * 1.28, h - r * .34)] if f \
        else [(r * k, h - r * .86), (r * k * 1.28, h - r * .36)]
    B.lathe(P, m, s, (x, y, z0))
    B.box((x, y, z0 + h - r * .17), (r * 2.62, r * 2.62, r * .34), m, faces="xXyYz")


# ------------------------------------------------------------------ the middle: three arches over the marquee

def great_window(B, w, c, k):
    """glass in green bronze, 1.1 m behind the wall; the splay between them one broad smooth ring"""
    f, m = B.fine, A()
    zs, r0, r1, zb = 12.70, 3.60, 4.60, 5.55
    n = 24 if f else 10
    with B.paint(ST, .03):
        w.arch(c - r1, c + r1, zb, zs, m, .02, None, c - 6.05, c + 6.05, ZH, n=n, sill=False)
    path = [(c - r0, zb), (c - r0, zs), *arc(c, zs, r0, 180, 0, n)[1:-1], (c + r0, zs), (c + r0, zb)]
    with B.paint(ST2, .02):
        rim(B, w, path, [(0, -1.45), (0, -.92), (.05, -.90), (.05, -.80), (.93, -.10), (.93, -.05), (1.0, -.05), (1.0, 0)] if f else [(0, -1.45), (0, -.9), (1.0, 0)], m)
        ring = arc(c, zs, 5.55, 176, 4, n)
        rim(B, w, ring, [(0, 0), (.0, .05), (.06, .07), (.09, .12), (.17, .13), (.20, .08), (.20, 0)] if f else [(0, 0), (.0, .1), (.20, .1), (.20, 0)], m)
    # what is behind the glass
    e, d = 3.45, -1.44
    u0, u1 = k / 3 + .004, (k + 1) / 3 - .004
    w.rect(c - r0, c + r0, 5.9, 16.3, ARCH(), d, [(u0, .002), (u1, .002), (u1, .998), (u0, .998)])
    t = TIN()
    top = lambda u, r: zs + math.sqrt(max(0, r * r - u * u))
    with B.paint(GREEN, .02):
        rim(B, w, path, [(0, -1.40), (0, -1.02), (-.10, -1.0), (-.12, -1.06), (-.24, -1.08), (-.24, -1.40)] if f else [(0, -1.02), (-.24, -1.05), (-.24, -1.4)], t)
        q = r0 - .22
        for u in (-1.15, 1.15):
            w.slab(c + u - .11, c + u + .11, 5.9, top(u, q), d, -1.04, t, "FLR")
            if f:
                w.slab(c + u - .045, c + u + .045, 5.9, top(u, q), -1.04, -.98, t, "FLR")
        w.slab(c - q, c + q, 8.55, 9.05, d, -1.0, t, "FTB")
        if f:
            w.slab(c - q, c + q, 8.96, 9.10, -1.0, -.90, t, "FTB")
            w.slab(c - q, c + q, 8.50, 8.60, -1.0, -.93, t, "FTB")
        for u in (-2.62, -1.89, -.38, .38, 1.89, 2.62):
            w.slab(c + u - .035, c + u + .035, 5.9, top(u, q), d, -1.18, t, "FLR" if f else "F")
        for i in range(5):
            z = 9.05 + 1.42 * (i + 1)
            h = q if z < zs else math.sqrt(max(0, q * q - (z - zs) ** 2))
            if h > .5:
                w.slab(c - h, c + h, z - .035, z + .035, d, -1.17, t, "FTB" if f else "F")


def pair(B, w, c):
    """two columns on a stepped base, a panel between them; in the base a small window behind the edge of the marquee"""
    f, m = B.fine, A()
    x = c - w.L / 2
    d = 1.20
    with B.paint(ST, .03):
        hs = [(c - .55, c + .55, 6.62, 7.74)]
        w.slab(c - 2.70, c + 2.70, 5.5, ZS, 0, d - .001, m, "LR")
        rusticated(B, w, c - 2.70, c + 2.70, 5.5, 8.30, hs, d, 5)
        sash(B, w, c, .55, 6.62, 7.74, d, .5, None, RM(lit=.1), DKBR, ())
        w.reveal(*hs[0], d, d - .5, m, "LRTB")
        w.rect(c - 2.70, c + 2.70, 8.30, ZS, m, d)
        for s in (-1, 1):
            u = c + s * 2.05
            w.slab(u - .34, u + .34, 5.5, 8.10, d, d + .13, m, "FLR")
            w.slab(u - .40, u + .40, 8.10, 8.30, d, d + .20, m, "FLRTB")
        B.ledge(w, c - 2.70, c + 2.70, 8.62, [(0, 0), (.05, .02), (.09, .12), (.22, .17), (.24, .33), (.02, .38), (-.2, .38)], m, d)
        w.slab(c - 2.56, c + 2.56, ZS + .05, 9.78, 0, d - .13, m, "FLRT")
        w.slab(c - 2.42, c + 2.42, 9.78, ZO, 0, d - .25, m, "FLRT")
        # the wall behind the columns, a shallow pier with its panel
        w.rect(c - 2.25, c + 2.25, ZO, ZH, m)
        w.slab(c - .98, c + .98, ZO, ZH, 0, .16, m, "FLR")
        if f:
            rim(B, w, [(c - .70, ZO + .75), (c + .70, ZO + .75), (c + .70, ZH - .80), (c - .70, ZH - .80)], [(0, .16), (0, .20), (.05, .22), (.10, .19), (.13, .16)], m, True)
        w.slab(c - 1.02, c + 1.02, ZH - .42, ZH - .22, 0, .22, m, "FLRTB")
    with B.paint(ST2, .03):
        for s in (-1, 1):
            tuscan(B, x + s * 1.65, YF - .36, ZO, ZH - ZO, .56)


def lobby_front(B, w):
    """under the marquee: three groups of eight doors between rusticated piers, two posters"""
    f, m, t = B.fine, A(), TIN()
    L, H = w.L, w.L / 2
    dp = 1.20                           # the piers stand as far out as the bases above them
    e = 3.55
    x = 0
    edges = [H + c + s * e for c in XA for s in (-1, 1)]
    for i in range(0, len(edges) + 1, 2):
        a = edges[i - 1] if i else 0
        b = edges[i] if i < len(edges) else L
        c = (a + b) / 2
        poster = 0 < i < len(edges)
        with B.paint(ST3, .03):
            B.plinth(w, a, b, LOW, [ZP] if not f else [.55, ZP], dp + .08, m, 2.2, .20, "LR")
        hs = [(c - .72, c + .72, 1.45, 3.475)] if poster else []
        with B.paint(ST, .04):
            rusticated(B, w, a, b, ZP, 5.5, hs, dp, 6)
            w.slab(a, b, LOW, 5.5, -.6, dp - .01, m, "LR")
        if poster:
            show(B, w, c, 1.45, 3.475, dp - .02, i)
    for k, c0 in enumerate(XA):
        c = H + c0
        dd = -.35
        zt, zz = 2.42, 4.75
        w.rect(c - e, c + e, .02, zz, HALL.mat(), dd, HALL.front((c - e, c + e), (.02, zz), f"lobby{k}", 0))
        with B.paint(raw("#8d8a80"), .02):
            B.raw([w.P(c - e, .02, dp + .05), w.P(c + e, .02, dp + .05), w.P(c + e, .02, dd), w.P(c - e, .02, dd)], [[0, 1, 2, 3]], [[(0, 0), (2 * e, 0), (2 * e, 1.6), (0, 1.6)]], M.granite)
        with B.paint(raw("#6e6a5c"), .02):
            w.slab(c - e, c + e, zt, zt + .20, dd, dd + .16, t, "FTB")
            w.slab(c - e, c + e, zz - .3, 5.5, dd, dd + .16, t, "FB")
            for i in range(5):
                u = c - e + (2 * e) * i / 4
                w.slab(max(c - e, u - .09), min(c + e, u + .09), .02, zz, dd, dd + .14, t, "FLR")
            for i in range(8):
                a = c - e + .09 + (2 * e - .18) * i / 8 + (.05 if i % 2 == 0 else 0)
                b = c - e + .09 + (2 * e - .18) * (i + 1) / 8 - (.05 if i % 2 else 0)
                q = ((a, a + .07, .04, zt), (b - .07, b, .04, zt), (a + .07, b - .07, .04, .28), (a + .07, b - .07, zt - .09, zt)) if f else ((b - .06, b + .02, .04, zt), (a, b, .04, .28))
                for v in q:
                    w.slab(*v, dd, dd + .07, t, "FLRTB" if f else "F")
                if f:
                    w.slab(a + .07, b - .07, 1.0, 1.07, dd + .09, dd + .13, t, "FTB")


POST = [("#1d2f4d", "#e07b3a", "#f3e3bd", "THE TIDEWATER BAND", "SATURDAY 8 PM"), ("#5a1a22", "#e8b23c", "#f7ead0", "NORTH BEACH SWING", "ORCHESTRA BALL")]


def show(B, w, c, z0, z1, d, i):
    """a poster behind glass in a bronze frame"""
    f = B.fine
    a, b, p, t0, t1 = POST[(i // 2) % 2]
    h = .72
    cl = CLOTH()
    with B.paint(DKBR, 0):
        rim(B, w, [(c - h, z0), (c + h, z0), (c + h, z1), (c - h, z1)], [(0, d + .06), (-.07, d + .06), (-.07, d - .04)], TIN(), True)
        w.reveal(c - h, c + h, z0, z1, d, d - .08, TIN(), "LRTB")
    with B.paint(raw(a), 0):
        w.rect(c - h, c + h, z0, z1, cl, d - .06)
    if not f:
        with B.paint(raw(b), 0):
            w.rect(c - h * .6, c + h * .6, z0 + .75, z1 - .35, cl, d - .055)
        return
    with B.paint(raw(b), 0):
        if i == 2:
            pts = arc(c, z0 + 1.12, .42, 0, 360, 24)[:-1]
            B.raw([w.P(x, z, d - .052) for x, z in pts], [list(range(len(pts)))], [pts], cl)
            for k in range(5):
                w.rect(c - .56, c + .56, z0 + .62 - .045 * k, z0 + .645 - .045 * k, cl, d - .05)
        else:
            for k in range(9):
                t = math.radians(20 * k + 10)
                q = [(c + .10 * math.cos(t - .5), z0 + .74 + .10 * math.sin(t - .5)), (c + .56 * math.cos(t - .10), z0 + .74 + .56 * math.sin(t - .10)), (c + .56 * math.cos(t + .10), z0 + .74 + .56 * math.sin(t + .10))]
                B.raw([w.P(x, z, d - .052) for x, z in q], [[0, 1, 2]], [q], cl)
    with B.paint(raw(p), 0):
        letters(B, w, t0, c - .58, z1 - .30, .13, d - .056, d - .050, cl, cl, width=1.16, back=False)
        letters(B, w, t1, c - .44, z0 + .22, .10, d - .056, d - .050, cl, cl, width=.88, back=False)


def marquee(B):
    f, t = B.fine, TIN()
    x0, x1, y0, y1, zb, zt = -27.0, 27.0, -44.75, YF + .01, 4.78, 5.84
    path = [(x0, y1), (x0, y0), (x1, y0), (x1, y1)]
    with B.paint(MARQ, .02):
        B.band(path, [(-.14, zb), (.02, zb), (.02, zb + .10), (.05, zb + .12), (.05, zb + .17), (0, zb + .19), (0, zt - .22), (.05, zt - .20), (.07, zt - .10), (.14, zt - .04), (.14, zt + .04), (-.5, zt + .04), (-.5, zt - .10)] if f else
               [(-.14, zb), (.02, zb), (0, zb + .19), (.14, zt), (-.5, zt)], t, closed=False)
        for a, b in zip(path, path[1:]):        # crosses in squares along the edge
            w = Wall(B, a, b)
            n = round(w.L / .98)
            p = w.L / n
            z0, z1 = zb + .21, zt - .24
            zm, hz = (z0 + z1) / 2, (z1 - z0) / 2
            with B.paint(FIELD if f else raw("#475249"), 0):
                w.rect(0, w.L, z0, z1, t, .004)
            for i in range(n):
                c = p * (i + .5)
                k = .045
                if f:
                    w.slab(p * i - .03, p * i + .03, z0, z1, 0, .03, t, "FLR")
                    for s in (-1, 1):
                        v = [(c - s * .40 - k * 1.2, zm - hz), (c - s * .40 + k * 1.2, zm - hz), (c + s * .40 + k * 1.2, zm + hz), (c + s * .40 - k * 1.2, zm + hz)]
                        o = .052 + .006 * s
                        B.raw([w.P(u, z, o) for u, z in v] + [w.P(u, z, 0) for u, z in v], [[0, 1, 2, 3], [0, 3, 7, 4], [1, 5, 6, 2]], [v, v, v], t)
                    q = [(c - .15, zm), (c, zm - .11), (c + .15, zm), (c, zm + .11)]
                    B.raw([w.P(u, z, .082) for u, z in q] + [w.P(u, z, 0) for u, z in q], [[0, 1, 2, 3], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]], [q] * 5, t)
                elif i % 2 == 0:
                    v = [(c - .4, zm), (c, zm - hz), (c + .4, zm), (c, zm + hz)]
                    B.raw([w.P(u, z, .03) for u, z in v], [[0, 1, 2, 3]], [v], t)
    with B.paint(raw("#6f716c"), .03):
        B.flat([[(x0 + .5, y0 + .5), (x1 - .5, y0 + .5), (x1 - .5, y1), (x0 + .5, y1)]], zt - .10, M.roof)
    with B.paint(raw("#d9d6cc"), .02):
        B.flat([[(x0 + .13, y0 + .13), (x1 - .13, y0 + .13), (x1 - .13, YF - 1.2), (x0 + .13, YF - 1.2)]], zb + .02, M.stucco, up=False)
        for c in XA:
            B.flat([[(c - 3.55, YF - 1.2), (c + 3.55, YF - 1.2), (c + 3.55, YF + .3), (c - 3.55, YF + .3)]], zb + .02, M.stucco, up=False)
        if f:                                    # seams of the ceiling's plates
            with B.paint(raw("#a9a69c"), 0):
                for i in range(1, 27):
                    x = x0 + 2.0 * i
                    B.box((x, (y0 + YF - 1.2) / 2, zb + .012), (.02, YF - 1.2 - y0 - .3, .012), t, faces="xXz")
    lit = BULB()
    s = 1 if f else 2
    for i in range(0, 48, s):
        for j in range(0, 6, s):
            x, y = x0 + 1.05 + 1.105 * i * 1.0, y0 + .62 + 1.02 * j
            if x > x1 - .6:
                continue
            r = .11 if f else .15
            p = ngon(8 if f else 4, r, x, y)
            B.raw([(a, b, zb + .012) for a, b in reversed(p)], [list(range(len(p)))], [[(0, 0)] * len(p)], lit)
    # the boards with the programme
    for c, h, z0, z1, lines in ((0, 5.3, 3.62, 4.74, ("THE TIDEWATER BAND", "SAT 8 PM     DOORS OPEN AT 7")), (-22.2, 2.9, 3.86, 4.74, ("CIVIC AUDITORIUM",)), (22.2, 2.9, 3.86, 4.74, ("CIVIC AUDITORIUM",))):
        w = Wall(B, (c - h, y0 + .55), (c + h, y0 + .55))
        with B.paint(raw("#23211e"), 0):
            rim(B, w, [(0, z0), (w.L, z0), (w.L, z1), (0, z1)], [(0, -.24), (0, .03), (.07, .03), (.07, -.01)], t, True)
            B.box((c, y0 + .74, (z0 + z1) / 2), (w.L, .24, z1 - z0), t, faces="xXYz")
        w.rect(.05, w.L - .05, z0 + .05, z1 - .05, BOARD(), -.01)
        if f:
            H = z1 - z0
            hh = .33 if len(lines) > 1 else .30
            with B.paint(raw("#1c1a18"), 0):
                for q, l in enumerate(lines):
                    wd = min(w.L - .9, len(l) * hh * (.86 if q == 0 else .5))
                    hq = hh if q == 0 else .22
                    letters(B, w, l, w.L / 2 - wd / 2, z1 - .18 - hh - (.42 * q) + (0 if q == 0 else .05) if len(lines) > 1 else z0 + (H - hh) / 2, hq, -.008, .0, t, t, width=wd, back=False)


# ------------------------------------------------------------------ pavilions, wings, sides

def pavilion(B, x, s):
    """front of a pavilion above and below: s = -1 left, 1 right"""
    f, m = B.fine, A()
    w = Wall(B, (x - 5.15, YV), (x + 5.15, YV))
    L, c = w.L, w.L / 2
    h = (c - 1.85, c + 1.85, .02, 3.95)
    hs = [h, (c - 1.10, c + 1.10, 6.45, 7.70)]
    base_wall(B, w, hs)
    portal(B, w, c, 1.35, 3.41, 0, .45, f"pav{s}")
    mezzanine(B, w, c, two=True)
    if f:
        w.reveal(*hs[1], 0, -.38, m, "LRTB")
    balcony(B, w, c, 1.92, 1.25, (-1.50, 1.50))
    v = Wall(B, (x - 5.15, -38.3), (x + 5.15, -38.3))
    with B.paint(ST, .03):
        hs = [(c - .78, c + .78, 9.55, 12.85), (c - .60, c + .60, 15.70, 17.45)]
        B.opening(v, (0, L), (ZT, ZH), hs, m, 0, .42)
        B.flat([[(x - 5.15, YV), (x + 5.15, YV), (x + 5.15, -38.3), (x - 5.15, -38.3)]], ZT, m)
        B.flat([[(x - 5.15, YV), (x + 5.15, YV), (x + 5.15, -38.3), (x - 5.15, -38.3)]], ZH, m, up=False)
    hooded(B, v, c)
    attic_window(B, v, c, slats=True)
    with B.paint(ST2, .03):
        for q in (-1, 1):
            u = c + q * 3.62
            w.slab(u - 1.52, u + 1.52, ZT, ZO, -1.7, -.06, m, "FLRT")
            w.slab(u - 1.52, u + 1.52, ZT, ZT + .20, -1.7, .0, m, "FLRT")
            w.slab(u - 1.56, u + 1.56, ZO - .16, ZO, -1.7, -.0, m, "FLRTB")
            v.slab(u - 1.50, u + 1.50, ZO, ZH, 0, .12, m, "FLR")
            for k in (-1, 1):
                tuscan(B, x + q * 3.62 + k * .81, YV + .62, ZO, ZH - ZO, .53)
    # attic with the great shield, two urns on either side
    y = -39.15
    a = Wall(B, (x - 5.15, y), (x + 5.15, y))
    with B.paint(ST, .03):
        a.rect(0, L, ZC, 24.55, m)
        for q in (0, L):
            pass
        B.ledge(a, 0, L, 24.45, [(0, 0), (.06, .02), (.10, .10), (.20, .16), (.20, .30), (.02, .38), (-1.2, .38)], m)
        for q in (-1, 1):
            z = Wall(B, (x + q * 5.15, y), (x + q * 5.15, y + 1.4)) if q > 0 else Wall(B, (x - 5.15, y + 1.4), (x - 5.15, y))
            z.rect(0, z.L, ZC, 24.83, m)
            u = c + q * 3.95
            a.slab(u - 1.32, u + 1.32, ZC, 22.55, 0, .82, m, "FLRT")
            a.slab(u - 1.36, u + 1.36, ZC, 21.15, 0, .90, m, "FLRT")
            a.slab(u - 1.38, u + 1.38, 22.35, 22.62, 0, .92, m, "FLRTB")
            for k in (-1, 1):
                a.slab(u + k * .78 - .38, u + k * .78 + .38, 22.62, 22.95, 0, .80, m, "FLRT")
                urn(B, x + q * 3.95 + k * .78, y - .42, 22.95)
        a.slab(c - 1.9, c + 1.9, ZC, 21.55, 0, .55, m, "FLRT")
        n, k = (28, 5) if f else (10, 1)
        E_ = lambda t, q: (c + 1.22 * q * math.cos(t), 24.05 + 1.95 * q * math.sin(t))
        ring = [[a.P(*E_(2 * math.pi * i / n, (j + 1) / k), .34 + .42 * (1 - ((j + 1) / k) ** 2)) for i in range(n)] for j in range(k)]
        V = [a.P(c, 24.05, .76)] + [v for q in ring for v in q] + [a.P(*E_(2 * math.pi * i / n, 1), -.1) for i in range(n)]
        F_ = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
        for j in range(k):
            F_ += [[1 + j * n + i, 1 + (j + 1) * n + i, 1 + (j + 1) * n + (i + 1) % n, 1 + j * n + (i + 1) % n] for i in range(n)]
        F_.append([1 + k * n + i for i in reversed(range(n))])
        B.raw(V, F_, [[(.3 * V[q][0], .3 * V[q][2]) for q in o] for o in F_], m)
        if f:
            B.carve(a, "oval", c, 21.55, 3.05, .30, 1.15, 5.0)
            for q in (-1, 1):
                B.carve(a, "festoon", c + q * 1.98, 22.10, 1.50, .02, 1.0, 1.35)
        else:
            B.plate(a, "oval", c, 21.55, 3.05, .55, 5.0)


def urn(B, x, y, z):
    p = [(.24, 0), (.24, .10), (.13, .16), (.10, .30), (.16, .36), (.30, .62), (.37, .95), (.36, 1.22), (.25, 1.36), (.22, 1.44), (.30, 1.50), (.30, 1.58), (.16, 1.72), (.12, 1.90), (.16, 1.98), (.13, 2.10), (.0, 2.22)]
    B.lathe(p if B.fine else [(.24, 0), (.1, .3), (.37, .95), (.22, 1.44), (.3, 1.55), (.1, 1.9), (0, 2.2)], A(), 14 if B.fine else 6, (x, y, z))


def wing(B, w, s):
    """three bays of a wing on Grove Street"""
    f, m = B.fine, A()
    L = w.L
    cs = [3.95, 9.30, 14.65]
    if s < 0:
        cs = [L - c for c in reversed(cs)]
    hs = [(c - 1.55, c + 1.55, .02, 3.95) for c in cs] + [(c - .62, c + .62, 6.45, 7.70) for c in cs]
    base_wall(B, w, hs)
    with B.paint(ST, .03):
        up = [(c - .78, c + .78, 9.55, 12.85) for c in cs] + [(c - .60, c + .60, 15.70, 17.45) for c in cs]
        B.opening(w, (0, L), (ZT, ZH), up, m, 0, .42)
    for c in cs:
        portal(B, w, c, key=f"w{s}{c:.0f}")
        mezzanine(B, w, c)
        if f:
            w.reveal(c - .62, c + .62, 6.45, 7.70, 0, -.38, m, "LRTB")
        hooded(B, w, c)
        attic_window(B, w, c)
        balcony(B, w, c, 1.72, 1.05, (-1.28, 1.28))


def corner(B, w):
    """the short side of a wing: one bay under a long balcony, flat pilasters in pairs at its corners"""
    f, m = B.fine, A()
    L, c = w.L, w.L / 2
    hs = [(c - 1.10, c + 1.10, 6.45, 7.70)] + [(c + q - .34, c + q + .34, 2.70, 3.95) for q in (-2.7, 0, 2.7)]
    base_wall(B, w, hs)
    mezzanine(B, w, c, two=True)
    for h in hs[1:]:
        u = (h[0] + h[1]) / 2
        sash(B, w, u, .34, 2.70, 3.95, 0, .38, None, RM(lit=.2), DKBR, ())
        if f:
            with B.paint(ST2, .02):
                w.slab(u - .20, u + .20, 3.95, 4.62, -.05, .10, m, "FLRTB")
    if f:
        for h in hs:
            w.reveal(*h, 0, -.38, m, "LRTB")
    with B.paint(ST, .03):
        up = [(c - .78, c + .78, 9.55, 12.85), (c - .60, c + .60, 15.70, 17.45)]
        B.opening(w, (0, L), (ZT, ZH), up, m, 0, .42)
    hooded(B, w, c)
    attic_window(B, w, c)
    balcony(B, w, c, 3.85, 1.25, (-3.35, -2.30, 2.30, 3.35))
    with B.paint(ST2, .02):
        for a in (.45, 1.95, L - 3.15, L - 1.65):
            w.slab(a, a + 1.2, ZT, ZH, 0, .14, m, "FLR")
            w.slab(a - .06, a + 1.26, ZT, ZT + .45, 0, .20, m, "FLRT")
            if f:
                w.slab(a - .04, a + 1.24, ZH - .55, ZH - .46, 0, .17, m, "FLRTB")
            w.slab(a - .06, a + 1.26, ZH - .24, ZH, 0, .22, m, "FLRB")


def side(B, w, s):
    """Polk and Larkin Street behind the corners: buff brick with blind panels"""
    f = B.fine
    m = BR()
    L = w.L
    mir = lambda u: u if s > 0 else L - u
    top = 21.45
    # fields in groups of three, clear of the fire stairs
    g = [u for a in (3.4, 34.2, 52.6) for u in (a, a + 2.1, a + 4.2)]
    hs = []
    for u in g:
        for z0, z1 in ((10.6, 13.6), (15.0, 17.9)):
            c = mir(u)
            hs.append((c - .62, c + .62, z0, z1))
    low = [(mir(u) - .5, mir(u) + .5, 5.7, 7.7) for u in (7.0, 8.7, 36.0, 38.6, 54.5, 57.0) if u < L - 1]
    low += [(mir(u) - .85, mir(u) + .85, -.75, 1.95) for u in (12.2, 40.6)]
    with B.paint(BRICK, .03):
        if f:
            B.opening(w, (0, L), (.55, top), [h for h in hs + low if h[2] > 0] + [(h[0], h[1], .55, h[3]) for h in low if h[2] < 0], m, 0, .16)
            for h in hs:
                w.rect(*h, m, -.16)
        else:
            w.rect(0, L, .55, top, m)
    with B.paint(raw("#8f887a"), .03):
        x = 0
        for a, b in sorted((h[0], h[1]) for h in low if h[2] < 0) + [(L, L)]:
            w.slab(x, a, LOW, .55, -.05, .08, M.stucco, "FLRT")
            x = b
        w.slab(0, L, 8.95, 9.30, 0, .12, M.stucco, "FTB")
        for z0, z1, d in ((19.2, 19.5, .10), (20.35, 20.62, .30), (20.62, 20.75, .42)):
            w.slab(0, L, z0, z1, 0, d, M.stucco, "FTB")
        w.slab(0, L, 21.25, 21.5, -.35, .06, M.stucco, "FTB")
    for h in low:
        u, q = (h[0] + h[1]) / 2, (h[1] - h[0]) / 2
        if h[2] > 0:
            sash(B, w, u, q, h[2], h[3], 0, .16, .5, RM(lit=.15), DKBR, ())
        else:
            with B.paint(raw("#4d5550"), 0):
                w.rect(*h, TIN(), -.16)
                if f:
                    w.slab(u - .03, u + .03, h[2], h[3], -.16, -.13, TIN(), "FLR")
                    for z in (.25, 1.15):
                        w.slab(h[0], h[1], z, z + .05, -.16, -.13, TIN(), "FTB")


def stairs(B, s, ya, yb):
    """fire stairs of concrete before the side: landings at both ends, four storeys, rails of steel"""
    f = B.fine
    x0, x1 = XS, XS + 3.35
    con, rail = M.stucco, IRON()
    g, r = raw("#8c887e"), raw("#7f8683")
    X = lambda x: s * x
    ln = 2.6                            # the landing at the storey; the other one takes what the flights leave
    q = 1 if yb > ya else -1            # a: the end of the full storeys
    def box(xa, xb, y0, y1, z0, z1, faces="xXyYzZ"):
        B.box((X((xa + xb) / 2), (y0 + y1) / 2, (z0 + z1) / 2), (xb - xa, abs(y1 - y0), z1 - z0), con, faces=faces)
    def flight(xa, xb, y0, z0, y1, z1):
        """from (y0, z0) up to (y1, z1): risers of about 18 cm, a waist of 20 cm under the inner corners"""
        t = .20
        n = max(1, round(abs(z1 - z0) / .182)) if f else 1
        h, g = (z1 - z0) / n, (y1 - y0) / n
        P = lambda x, y, z: (X(x), y, z)
        v, F, U = [], [], []
        def quad(p, uv):
            F.append(list(range(len(v), len(v) + 4)))
            v.extend(p)
            U.append(uv)
        for i in range(n):
            ya_, yb_, za_, zb_ = y0 + g * i, y0 + g * (i + 1), z0 + h * i, z0 + h * (i + 1)
            sa, sb = za_ - t, zb_ - t
            if f:
                quad([P(xa, ya_, za_), P(xb, ya_, za_), P(xb, ya_, zb_), P(xa, ya_, zb_)], [(xa, za_), (xb, za_), (xb, zb_), (xa, zb_)])       # riser
                quad([P(xa, ya_, zb_), P(xb, ya_, zb_), P(xb, yb_, zb_), P(xa, yb_, zb_)], [(xa, ya_), (xb, ya_), (xb, yb_), (xa, yb_)])       # tread
            else:
                quad([P(xa, ya_, za_), P(xb, ya_, za_), P(xb, yb_, zb_), P(xa, yb_, zb_)], [(xa, ya_), (xb, ya_), (xb, yb_), (xa, yb_)])
            top = zb_ if f else za_
            quad([P(xb, ya_, sa), P(xb, yb_, sb), P(xb, yb_, zb_), P(xb, ya_, top)], [(ya_, sa), (yb_, sb), (yb_, zb_), (ya_, top)])          # sides
            quad([P(xa, ya_, sa), P(xa, ya_, top), P(xa, yb_, zb_), P(xa, yb_, sb)], [(ya_, sa), (ya_, top), (yb_, zb_), (yb_, sb)])
        quad([P(xa, y0, z0 - t), P(xa, y1, z1 - t), P(xb, y1, z1 - t), P(xb, y0, z0 - t)], [(xa, y0), (xa, y1), (xb, y1), (xb, y0)])           # soffit
        quad([P(xa, y0, z0 - t), P(xb, y0, z0 - t), P(xb, y0, z0), P(xa, y0, z0)], [(xa, z0 - t), (xb, z0 - t), (xb, z0), (xa, z0)])
        if (s < 0) != (y1 < y0):
            F = [k[::-1] for k in F]
        B.raw(v, F, U, con)
    def bars(p, p1, h=1.05):
        """rail with its pickets from p to p1 (x, y, z)"""
        a, b = Vector((X(p[0]), p[1], p[2])), Vector((X(p1[0]), p1[1], p1[2]))
        up = Vector((0, 0, 1))
        for k in ((h, .10) if f else (h,)):
            B.cyl(a + up * k, b + up * k, .026, .026, rail, 4)
        n = max(1, round((b - a).length / (.30 if f else 2.4)))
        for i in range(n + 1):
            v = a.lerp(b, i / n)
            B.cyl(v, v + up * h, .014 if f else .02, .014 if f else .02, rail, 4)
    H = 2.575                           # each flight half a storey: fourteen risers
    run = 13 * .28
    ea = ya + q * ln                    # inner edge of the landing at the storey
    eb = ea + q * run                   # inner edge of the half landing, which reaches to yb
    xm = (x0 + x1) / 2
    z = -.95
    with B.paint(g, .05):
        lv = [(5.15 * k + .20, 5.15 * k + .20 - H) for k in range(1, 5)]
        for k, (za, zb) in enumerate(lv):
            box(x0, x1, ya, ea, za - .22, za)
            box(x0, x1, yb, eb, zb - .22, zb)
            flight(xm + .05, x1, eb, zb, ea, za)                    # outer flight up to the full storey
            if k:
                flight(x0, xm - .05, ea, lv[k - 1][0], eb, zb)      # inner one from the storey below
            else:                                                   # from the pavement: longer, it starts under the landing
                n0 = round((zb - z) / .182)
                flight(x0, xm - .05, eb - q * (n0 - 1) * .28, z, eb, zb)
        for y0, y1 in ((ya, ya + q * .25), (yb - q * .25, yb)):     # the walls that carry it
            box(x0, x0 + .9, min(y0, y1), max(y0, y1), z - .8, 20.6)
    with B.paint(r, 0):
        for k, (za, zb) in enumerate(lv):
            bars((x1 - .06, ya, za), (x1 - .06, ea, za))
            bars((x0, ya + q * .06, za), (x1 - .06, ya + q * .06, za))
            bars((x1 - .06, eb, zb), (x1 - .06, yb, zb))
            bars((x0, yb - q * .06, zb), (x1 - .06, yb - q * .06, zb))
            bars((x1 - .06, eb, zb), (x1 - .06, ea, za))            # both sides of the outer flight, the open one of the inner
            bars((xm + .09, eb, zb), (xm + .09, ea, za))
            if k:
                bars((xm - .09, ea, lv[k - 1][0]), (xm - .09, eb, zb))
            else:
                bars((xm - .09, eb - q * (n0 - 1) * .28, z), (xm - .09, eb, zb))
    if f:
        with B.paint(raw("#3f4643"), 0):
            w = Wall(B, (s * XS, 0), (s * XS, 1)) if s > 0 else Wall(B, (s * XS, 1), (s * XS, 0))
            for za, zb in lv:
                y = ya + q * ln / 2
                u = y if s > 0 else 1 - y
                w.slab(u - .5, u + .5, za, za + 2.1, 0, .05, TIN(), "FLRT")


def back(B):
    """the side to Hayes Street"""
    m = BR()
    p = [(XS, 36.7), (49.6, 36.7), (49.6, 40.3), (-49.6, 40.3), (-49.6, 36.7), (-XS, 36.7)]
    for a, b in zip(p, p[1:]):
        w = Wall(B, a, b)
        L = w.L
        big = L > 60
        hs = []
        if big:
            hs = [(L * k - 2.0, L * k + 2.0, -.95, 3.2) for k in (.12, .30, .70, .88)] + [(L * (k + .5) / 16 - .7, L * (k + .5) / 16 + .7, z, z + 2.2) for k in range(16) for z in (9.6, 14.6)]
        with B.paint(BRICK, .03):
            B.opening(w, (0, L), (LOW, 21.45), [(h[0], h[1], max(LOW, h[2]), h[3]) for h in hs], m, 0, .16)
        for h in hs:
            if h[2] > 0:
                with B.paint(BRICK, .03):
                    w.rect(*h, m, -.16)
            else:
                with B.paint(raw("#5b625e"), 0):
                    w.rect(*h, TIN(), -.16)
                    if B.fine:
                        for i in range(1, 9):
                            z = h[2] + (h[3] - h[2]) * i / 9
                            w.slab(h[0], h[1], z, z + .03, -.16, -.14, TIN(), "FTB")
        with B.paint(raw("#8f887a"), .03):
            w.slab(0, L, 8.0, 8.3, 0, .10, M.stucco, "FTB")
            for z0, z1, d in ((20.35, 20.62, .25), (20.62, 20.75, .36)):
                w.slab(0, L, z0, z1, 0, d, M.stucco, "FTB")
            w.slab(0, L, 21.25, 21.5, -.35, .06, M.stucco, "FTB")


def crown(B):
    """string course, entablature with triglyphs and mutules, attics"""
    f, m = B.fine, A()
    with B.paint(ST2, .03):
        pl = [(d_(2), ZP - .02), (.17, ZP + .02), (.20, ZP + .10), (.15, ZP + .20), (.05, ZP + .26), (0, ZP + .34)]
        if f:
            for a, b in zip(OUT, OUT[1:]):
                w = Wall(B, a, b)
                if a[1] == b[1] == YF or w.L < 1:
                    continue
                L, c = w.L, w.L / 2
                gaps = [(c - 1.95, c + 1.95)] if abs(a[1] - YV) < .01 == abs(b[1] - YV) < .01 and L > 9 else []
                if abs(a[1] - YW) < .01 and abs(b[1] - YW) < .01:
                    cs = [3.95, 9.30, 14.65] if a[0] > 0 else [L - q for q in (14.65, 9.30, 3.95)]
                    gaps = [(q - 1.63, q + 1.63) for q in cs]
                x = 0
                for g0, g1 in gaps + [(L, L)]:
                    B.ledge(w, x, g0, 0, pl, m)
                    x = g1
        left, right = OUT[:len(HALF)], OUT[len(HALF):]
        st = [(0, ZS - .10), (.05, ZS - .06), (.10, ZS + .02), (.24, ZS + .10), (.26, ZS + .24), (.20, ZS + .28), (.04, ZS + .34), (.04, ZT), (-.1, ZT)]
        for p in (left, right):
            B.band(p, st if f else [(0, ZS - .1), (.25, ZS + .1), (.25, ZS + .26), (-.1, ZT)], m, closed=False)
        B.band(ENT, [(-.55, ZH), (.02, ZH), (.02, ZH + .26), (.05, ZH + .28), (.05, ZH + .58), (.10, ZH + .62), (.10, ZH + .70), (.03, ZH + .72), (.03, ZH + 1.42), (.07, ZH + 1.46), (.10, ZH + 1.54), (.16, ZH + 1.60), (.16, ZH + 1.72),
                     (.82, ZH + 1.76), (.82, ZH + 2.02), (.86, ZH + 2.05), (.92, ZH + 2.14), (.98, ZH + 2.24), (.98, ZH + 2.30), (-.9, ZH + 2.40)], m, closed=False)
        for i, (a, b) in enumerate(zip(ENT, ENT[1:])):
            w = Wall(B, a, b)
            L = w.L
            if L < 1.2:
                continue
            p = 1.32
            n = max(1, round(L / p)) if L > 3 else 1
            for k in range(n):
                c = L * (k + .5) / n
                if f:
                    for u in (-.21, 0, .21):
                        w.slab(c + u - .075, c + u + .075, ZH + .74, ZH + 1.36, .03, .09, m, "FLR")
                    w.slab(c - .32, c + .32, ZH + 1.34, ZH + 1.42, .03, .10, m, "FLRB")
                    w.slab(c - .30, c + .30, ZH + .54, ZH + .60, .05, .10, m, "FLRB")
                else:
                    w.slab(c - .28, c + .28, ZH + .74, ZH + 1.40, .03, .09, m, "FLR")
                w.slab(c - .32, c + .32, ZH + 1.62, ZH + 1.755, .16, .74, m, "FLRB" if f else "FB")
    # attic of the middle: plain, with a stepped block over each pair of columns
    w = Wall(B, (-30.0, YF - .10), (30.0, YF - .10))
    H = w.L / 2
    with B.paint(ST, .03):
        w.rect(0, w.L, ZC, 24.45, m)
        w.slab(0, w.L, ZC, 21.25, 0, .12, m, "FT")
        B.ledge(w, 0, w.L, 24.40, [(0, 0), (.05, .02), (.08, .10), (.22, .17), (.24, .36), (.04, .50), (-.9, .55)], m)
        for c in XQ:
            u = H + c
            w.slab(u - 2.25, u + 2.25, ZC, 21.70, 0, .82, m, "FLRT")
            w.slab(u - 1.12, u + 1.12, 21.70, 24.55, 0, .52, m, "FLRT")
            for s in (-1, 1):
                w.slab(u + s * 1.70 - .46, u + s * 1.70 + .46, 21.70, 23.55, 0, .72, m, "FLRT")
                w.slab(u + s * 1.70 - .52, u + s * 1.70 + .52, 23.40, 23.62, 0, .80, m, "FLRTB")
            z = 23.15
            if f:
                rim(B, w, arc(u, z, .74, 360, 0, 28)[:-1], [(-.02, .52), (.0, .62), (.05, .68), (.10, .68), (.15, .63), (.20, .74), (.32, .78), (.40, .70), (.42, .52)], m, True)
                for k in range(20):                     # leaves of the wreath
                    t = 2 * math.pi * k / 20
                    with B.put():
                        B.sphere(w.P(u + 1.05 * math.cos(t), z + 1.05 * math.sin(t), .74), .105, m, 6, 4)
                p = arc(u, z, .75, 0, 360, 24)[:-1]
                B.raw([w.P(a, b, .60) for a, b in p], [list(range(len(p)))], [p], m)
            else:
                p = arc(u, z, 1.12, 0, 360, 10)[:-1]
                B.raw([w.P(a, b, .72) for a, b in p], [list(range(len(p)))], [p], m)
        q = Wall(B, (30.0, -36.05), (-30.0, -36.05))
        q.rect(0, q.L, 22.2, 24.95, M.stucco)
    if f:
        with B.paint(raw("#5b574e"), 0):
            g = sheet_mat("lm_engraved", .8, base="granite")
            letters(B, w, "EXPOSITION AUDITORIUM", H - 5.1, 22.35, .74, .003, .007, g, g, width=10.2, back=False, serif=True)
    # over the wings
    with B.paint(ST, .03):
        for s in (-1, 1):
            p = [(41.4, YW + .10), (XE - .10, YW + .10), (XE - .10, -22.7), (XE - 1.2, -22.7)]
            p = p if s > 0 else [(-x, y) for x, y in reversed(p)]
            B.band(p, [(0, ZC), (0, ZW - .30), (.08, ZW - .26), (.14, ZW - .14), (.14, ZW), (-.45, ZW), (-.45, 21.3)], m, closed=False)
            p = [(40.3, -38.2), (41.5, -38.2), (41.5, -26.0), (30.0, -26.0), (30.0, YF + .5)]
            p = p if s > 0 else [(-x, y) for x, y in reversed(p)]
            B.band(p, [(0, ZC - .3), (0, 24.45), (.06, 24.47), (.10, 24.55), (.20, 24.61), (.20, 24.75), (.02, 24.83), (-.5, 24.83)] if f else [(0, ZC - .3), (0, 24.45), (.2, 24.6), (.2, 24.8), (-.5, 24.83)], m, closed=False)


def poles(B, F=None):
    f = B.fine and not F
    t = F or plain("lm_enamel", "#ffffff", .16, 0)
    cols = ("#24407a", "#d8d4c4", "#c9962e", "#7a2030")
    k = 0
    for c in XQ:
        for s in (-1, 1):
            x, y = c + s * 1.70, YF - .55
            with B.paint(raw("#6d8a7c"), .03):
                m = F or TIN()
                B.lathe([(.36, 0), (.38, .10), (.24, .22), (.20, .60), (.30, .72), (.30, .82), (.17, 1.0), (.13, 1.9), (.19, 2.0), (.10, 2.12)] if f else [(.36, 0), (.2, .5), (.1, 2.1)], m, 10 if f else 4, (x, y, 23.60))
            with B.paint(raw("#d9d6cc"), 0):
                B.cyl((x, y, 25.6), (x, y, 36.1), .075, .04, t, 8 if f else 4)
                if f:
                    B.sphere((x, y, 36.2), .11, plain("lm_gilt_ball", "#c9a24a", .3, .9), 8, 5)
            if not F:
                with B.paint(raw(cols[k % 4]), 0):
                    n = 7 if f else 2
                    P = lambda i, z: (x + .06 + 1.9 * i / n * .93, y - .10 * math.sin(i / n * 7 + k) * (i / n), z - .35 * (i / n) ** 1.5)
                    for i in range(n):
                        B.raw([P(i, 34.7), P(i + 1, 34.7), P(i + 1, 35.9), P(i, 35.9)], [[0, 1, 2, 3]], [[(i / n * 1.5, 0), ((i + 1) / n * 1.5, 0), ((i + 1) / n * 1.5, 1), (i / n * 1.5, 1)]], CLOTH())
            k += 1


def roofs(B, F=None):
    r, m = F or M.roof, F or M.metal
    st = F or M.stucco
    with B.paint(raw("#8d8b84"), .03):
        hall = ngon(8, 1, 0, 0, math.pi / 8)
        cx, cy = .8, 6.0
        R = lambda q: [(cx + x * q / math.cos(math.pi / 8), cy + y * q / math.cos(math.pi / 8)) for x, y in hall]
        flat = [(-XS + .1, -23.0), (-XS + .1, 36.4), (-49.8, 36.4), (-49.8, 40.0), (49.8, 40.0), (49.8, 36.4), (XS - .1, 36.4), (XS - .1, -23.0), (XE - .5, -23.0), (XE - .5, YW + .5), (-XE + .5, YW + .5), (-XE + .5, -23.0)]
        B.flat([list(reversed(flat)), R(30.0)], 21.32, r)
        B.box((0, (YF - 25.5) / 2 + .1, 21.8), (60.0, 11.0, 1.1), r, faces="xXYZ")
        for s in (-1, 1):
            B.flat([[(s * 30.0, -39.0), (s * 41.6, -38.4), (s * 41.6, -26.0), (s * 30.0, -26.0)][::s]], 24.62, r)
            for x, y, a, b, h in ((44.2, -18.5, 4.0, 5.0, 25.0), (45.8, 27.0, 4.6, 5.6, 25.4), (53.6, -2.4, 9.0, 4.6, 24.9)):
                with B.paint(raw("#a09a8c"), .03):
                    B.box((s * x, y, (21.3 + h) / 2), (a, b, h - 21.3), st, faces="xXyYZ")
    with B.paint(raw("#8a8e90"), .02):
        a, b, c = R(30.0), R(9.6), R(9.6)
        slope(B, a + a[:1], b + b[:1], 23.0, 31.9, m)
        for p, q in zip(a, a[1:] + a[:1]):
            w = Wall(B, p, q)
            w.rect(0, w.L, 21.3, 23.05, st)
        for p, q in zip(b, b[1:] + b[:1]):              # the lantern: louvres under a low roof
            w = Wall(B, p, q)
            w.rect(0, w.L, 31.8, 33.4, st)
            if B.fine and not F:
                with B.paint(raw("#4f5452"), 0):
                    for i in range(3):
                        w.rect(w.L * (i + .15) / 3, w.L * (i + .85) / 3, 32.2, 33.1, TIN(), .02)
        e = R(10.2)
        B.raw([(*p, 33.4) for p in e] + [(cx, cy, 36.6)], [[i, (i + 1) % 8, 8] for i in range(8)], [[(0, 0), (8, 0), (4, 10)]] * 8, m)
        B.flat([list(reversed(e))], 33.4, m, up=False)
    if B.fine and not F:
        with B.paint(raw("#8c8a83"), .04):
            for x, y, a, b, h in ((-50, 12, 3.2, 4.6, 1.8), (-52, 22, 2.4, 2.4, 1.3), (51, 10, 3.0, 5.0, 1.9), (47, 16, 2.2, 2.4, 1.2), (-38, 33, 3.4, 2.2, 1.5), (30, 34, 4.0, 2.2, 1.6), (-12, -29, 3.6, 2.4, 1.4), (14, -30, 2.6, 2.2, 1.2)):
                z = 22.3 if y < -25 else 21.3
                B.box((x, y, z + h / 2), (a, b, h), m, faces="xXyYZ")


def faces(B):
    for i, (a, b) in enumerate(zip(OUT, OUT[1:])):
        w = Wall(B, a, b, uo=i * 1.7)
        L = w.L
        if abs(a[1] - YF) < .01 and abs(b[1] - YF) < .01:
            lobby_front(B, w)
            H = L / 2
            for k, c in enumerate(XA):
                great_window(B, w, H + c, k)
            for c in XQ:
                pair(B, w, H + c)
            with B.paint(ST, .03):
                for u0, u1 in ((0, H - 24.75 - 2.25), (H + 24.75 + 2.25, L)):
                    w.rect(u0, u1, 5.5, ZH, A())
        elif abs(a[1] - YV) < .01 and abs(b[1] - YV) < .01:
            pavilion(B, (a[0] + b[0]) / 2, 1 if a[0] > 0 else -1)
        elif abs(a[1] - YW) < .01 and abs(b[1] - YW) < .01:
            wing(B, w, 1 if a[0] > 0 else -1)
        elif a[0] == b[0] and abs(a[0]) == XE:
            corner(B, w)
        else:
            base_wall(B, w)
            inner = abs(a[0]) < 41 and abs(b[0]) < 41 and a[0] == b[0] and abs(a[1] - b[1]) > 1.5 and abs(a[0]) != 28.6
            with B.paint(ST, .03):
                if not inner:
                    w.rect(0, L, ZT, ZH, A())
        note(f"face {i}")


def foot_():
    return [(-XE, YW), (XE, YW), (XE, 36.7), (49.6, 40.3), (-49.6, 40.3), (-XE, 36.7)]


def build(B):
    faces(B)
    from shapely.geometry import box as sbox
    if B.fine:      # the old lot was larger: paving where the ground doesn't reach the walls
        k, o = sbox(-90, -30, -55, 60).union(sbox(55, -30, 90, 60)), classic.off_feet(S)
        classic.pave_foot(B, S.name, foot_(), keep=k if o is None else k.intersection(o))
    crown(B)
    note("crown")
    marquee(B)
    note("marquee")
    for s in (-1, 1):
        w = Wall(B, (XS, -22.6), (XS, 36.7)) if s > 0 else Wall(B, (-XS, 36.7), (-XS, -22.6))
        side(B, w, s)
        stairs(B, s, -8.2, 3.4)
        stairs(B, s, 18.9, 7.3)
    note("sides, stairs")
    back(B)
    poles(B)
    roofs(B)
    note("back, poles, roofs")


def far(B):
    F = far_mat()
    p = [(-XE, -22.6), (-XE, YW), (-41.6, YW), (-41.6, -38.3), (-40.3, YV), (-30.0, YV), (-28.6, -38.0), (28.6, -38.0), (30.0, YV), (40.3, YV), (41.6, -38.3), (41.6, YW), (XE, YW), (XE, -22.6)]
    b = [(XE, -22.6), (XS, -22.6), (XS, 36.7), (49.6, 36.7), (49.6, 40.3), (-49.6, 40.3), (-49.6, 36.7), (-XS, 36.7), (-XS, -22.6), (-XE, -22.6)]
    B.band(p, [(.1, LOW), (0, ZP), (0, 9.0), (.2, 9.3), (0, 9.4), (0, ZH), (.1, 19.9), (.95, 20.2), (.95, 20.75), (-.3, 20.8), (-.3, ZW), (-.9, ZW)], F, closed=False)
    B.band(b, [(0, LOW), (0, 20.3), (.4, 20.6), (0, 20.8), (0, 21.5), (-.5, 21.5)], F, closed=False)
    B.box((0, -33.2, 22.9), (60.0, 7.6, 4.1), F, faces="xXyYZ")
    for s in (-1, 1):
        B.box((s * 35.8, -32.6, 22.75), (11.6, 13.2, 4.3), F, faces="xXyYZ")
        B.box((s * XV, -39.6, 23.4), (3.0, .8, 5.6), F, faces="xXyYZ")
        B.box((s * (XS + 1.6), -2.4, 9.8), (3.2, 11.6, 21.5), F, faces="xXyYZ")
        B.box((s * (XS + 1.6), 13.1, 9.8), (3.2, 11.6, 21.5), F, faces="xXyYZ")
    B.box((0, -41.3, 5.3), (54.2, 7.0, 1.1), F, faces="xXyYzZ")
    roofs(B, F)


def night():
    """lamps in the ceiling of the marquee, floodlights at the feet of the columns, one behind each balcony"""
    L, C = [], "#fff0d8"
    for i in range(6):
        x = -22.5 + 9.0 * i
        L.append(dict(at=(x, -41.4, 4.70), to=(x, -41.4, 0), area=(8.6, 5.6), lm=9000, color=C))
    for c in XQ:
        for s in (-1, 1):
            L.append(dict(at=(c + s * 2.0, -40.6, 6.1), to=(c + s * 1.4, -37.0, 14.5), cd=5200, cone=62, blend=1.0, size=.3, color=C))
    for s in (-1, 1):
        for q in (-1, 1):
            L.append(dict(at=(s * XV + q * 2.0, -40.9, 9.7), to=(s * XV + q * 3.4, -38.6, 18.0), cd=2200, cone=95, blend=1.0, size=.2, color=C))
        for x in (45.35, 50.7, 56.05):
            L.append(dict(at=(s * x, YW - .9, 9.6), to=(s * x, YW, 17), cd=700, cone=120, blend=1.0, size=.2, color="#ffe2b8"))
            L.append(dict(at=(s * x, YW + .7, 3.4), to=(s * x, YW + .6, 0), area=(1.2, .5), lm=420, color="#ffdca8"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 10, .42) * (1.0 if p["n"][1] < -.7 or abs(p["n"][0]) > .7 else .6)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=1.0, repairs=.6, blocks=(1.5, .625, .04, 1.45), q=62))
V = [(-65, 20, 120, (0, 0, 14), 50), (0, 2, 62, (0, -38, 12), 56), (70, 40, 130, (0, 0, 12), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-34, -112, 1.7), (2, -38, 10), 60, 0), ((7, -56, 1.7), (-3, -38, 9), 84, 0), ((44, -48, 1.7), (33, -39, 11), 86, 0), ((78, -62, 1.7), (44, -30, 10), 66, 0), ((-34, -112, 1.7), (2, -38, 10), 60, 1), ((5, -47.5, 1.7), (-6, -38, 3.0), 84, 0),
        ((10, -64, 1.7), (0, -38, 9), 82, 1), ((80, 34, 1.7), (60, 2, 10), 74, 0), ((-90, -110, 80), (0, 0, 10), 50, 0), ((-46, -44, 1.7), (-55, -35, 7), 84, 0), ((60, 90, 60), (0, 0, 10), 55, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    wear = dict(**WEAR, floods=dict(night(), size=1024))
    if flag("count"):
        seen = counted(["rusticated", "base_wall", "sash", "frame", "hooded", "attic_window", "mezzanine", "balcony", "portal", "tuscan", "great_window", "pair", "lobby_front", "show", "marquee", "pavilion", "urn", "wing", "corner", "side", "stairs",
                        "back", "crown", "poles", "roofs", "rim", "letters", "bracket"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else wear)
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
    else:
        publish(S, build, far, V, footprint=foot_(), extrude=2.4, reach=5.0, far_size=1024, mid=85, to=350, wear=wear)
