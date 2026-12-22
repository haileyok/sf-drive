"""Louise M. Davies Symphony Hall, 1980, Van Ness Avenue at Grove Street: a quarter round of concrete rings and two storeys of glass under a metal roof.

  tools/b.sh davies_hall.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Plan (a circle of 38.3 m, fitted to the edge of the roof every 7.5 degrees, 0.4 m off at most), roof slope, terraces and back buildings from the lidar of 2023; heights of the
glass and of the rings from two photographs, tied to the edge of the roof at 24.3 m."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from ferry_building import shop

S = Site("davies_symphony_hall", -405.41, -71.85, math.degrees(1.4061), 17.98, "lidar 2023; front = Van Ness Avenue")
C, R = (-3.6, -14.4), 38.3
X0, X1, YF, YB = -29.4, C[0] + R, C[1] - R, 10.9
CON = lambda: M.smooth
K1, K2, K3 = col("#a19a8b"), col("#a9a294"), col("#8f8879")
ALU_ = raw("#3b3a36")
DOOR_, STEEL_ = raw("#8f8d87"), raw("#b4b2ac")        # the doors' frames anodised light, as on the photographs at Grove Street; brushed steel
GOLD = raw("#c79a45")
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
LET = lambda: plain("davies_letters_glow", "#c79a45", .3, .85, "#ffcf86", 1.6)
LAMP = lambda: plain("davies_lamp_glow", "#e8e0cc", .3, 0, "#ffd9a0", 6.0)
HALL = Rooms(61, .97, -2)
FOYER = Hall("davies_rooms_windows", (4 * 2.005, 3.42, 8.5), (74, 86, 72), 1.7, .97, 61, (0, 1))   # two storeys behind each of the two bands of glass
Z1, Z2, Z3, Z4, Z5 = 3.0, 9.8, 11.9, 18.7, 24.3                 # foot of the lower glass, its head, foot and head of the upper glass, edge of the roof
D1, D2 = -.62, -1.15                    # planes of the two glass walls
PIT = 2.005


def walls(B, r=0.0, step=None):
    """the three pieces of the front: Van Ness Avenue, the round, Grove Street"""
    s = step or (2.01 if B is None or B.fine else 4.02)
    return Wall(B, (X0, YF), (C[0], YF)), Round(B, *C, R, -90, 0, s), Wall(B, (X1, C[1]), (X1, YB))


def path(k=0.0, n=30):
    return [(X0, YF - k)] + [(C[0] + (R + k) * math.cos(math.radians(a)), C[1] + (R + k) * math.sin(math.radians(a))) for a in np.linspace(-90, 0, n + 1)] + [(X1 + k, YB)]


def bays_():
    """(piece, bay, from, to)"""
    out = []
    for i, w in enumerate(walls(None)):
        n = round(w.L / PIT)
        out += [(i, j, w.L * j / n, w.L * (j + 1) / n, n) for j in range(n)]
    return out


DOORS = {(1, k) for k in (13, 14, 15, 16)} | {(2, k) for k in (2, 3, 4, 7, 8, 9)} | {(0, k) for k in (6, 7)}
WORDS = ["SYMPHONY", "STRINGS", "CHORUS", "BRASS", "ORGAN", "WINDS", "CELLO"]
TINTS = ["#7a2530", "#1f4a5c", "#8a6418", "#3c3a63", "#2c5a45", "#7a4420", "#51283f"]


def foyer(B, w, i, j, a, b, n, z0, z1, d):
    """a pane before two storeys and the edge of the floor between them; one room behind four panes"""
    m, h = z0 + 3.3, FOYER.size[1]
    k = j // 4
    c = w.L * min(k * 4 + 2, n - 2) / n
    for q, (p, e) in enumerate(((z0, m), (m + .22, z1))):
        FOYER.pane(B, w, a, b, p, e, d, (i, k, z0, q), c, p - .02 if q else m + .12 - h)
    with B.paint(raw("#55514a"), 0):
        w.rect(a, b, m, m + .22, CON(), d)


def doors(B, w, a, b, z0, z1, d):
    """a pair of glass doors of 1980 in a bay: light anodised frames, a glazed transom, steel kick plates, long pulls at the meeting stiles; the lit lobby behind"""
    f, t, P = B.fine, TIN(), w.P
    zt = 2.24
    B.window(w, a + .02, b - .02, z0, z1, d, HALL(1.0, w=min(1, (b - a) / (z1 - z0) * 1.9), top=.03, bottom=.98), t, DOOR_, (.5,), ((zt - z0) / (z1 - z0),), .075, .08, None, .07)
    if not f:
        return
    m = (a + b) / 2
    with B.paint(STEEL_, 0):
        for u0, u1 in ((a + .095, m - .035), (m + .035, b - .095)):
            w.slab(u0, u1, z0 + .1, z0 + .34, d + .06, d + .075, t, "FTLR")
        for u in (m - .11, m + .11):
            B.cyl(P(u, z0 + .72, d + .135), P(u, z0 + 1.82, d + .135), .016, .016, t, 8, True, True)
            for z in (z0 + .82, z0 + 1.72):
                B.cyl(P(u, z, d + .06), P(u, z, d + .135), .011, .011, t, 6)


def front(B):
    f = B.fine
    W = walls(B)
    g = CON()
    t = TIN()
    k = 0
    for i, j, a, b, n in bays_():
        w = W[i]
        door = (i, j) in DOORS
        # street level: concrete in courses, posters in cases, doors
        if door:
            with B.paint(K3, .02):
                w.reveal(a, b, -.6, 2.72, -.12, -1.0, g, "T")
                w.rect(a, b, 2.72, Z1, g, -.12)
                for u, e, q in ((a, (i, j - 1) in DOORS, 1), (b, (i, j + 1) in DOORS, 0)):
                    if not e:
                        P = [w.P(u, -.6, -.12), w.P(u, -.6, -1.0), w.P(u, 2.72, -1.0), w.P(u, 2.72, -.12)]
                        B.raw(P if q else P[::-1], [[0, 1, 2, 3]], [[(0, 0), (.9, 0), (.9, 3), (0, 3)][:: 1 if q else -1]], g)
            doors(B, w, a, b, ground(w, a) + .03, 2.70, -.98)
            w.rect(a, b, ground(w, a) - .1, 2.72, DARK(), -1.01)
            with B.paint(raw("#5a5850"), 0):
                B.raw([w.P(a, ground(w, a) + .015, .3), w.P(b, ground(w, a) + .015, .3), w.P(b, ground(w, a) + .015, -1.0), w.P(a, ground(w, a) + .015, -1.0)], [[0, 1, 2, 3]], [[(a, 0), (b, 0), (b, 1), (a, 1)]], M.granite)
            if f:
                with B.paint((1, 1, 1), 0):
                    w.slab((a + b) / 2 - .16, (a + b) / 2 + .16, 2.68, 2.715, -.66, -.38, LAMP(), "B")
        else:
            with B.paint(K3, .03):
                w.rect(a, b, -1.6, Z1, g, -.12)
                if f:
                    for z in (.55, 1.35, 2.15):
                        w.slab(a, b, z + .03, z + .77, -.12, -.06, g, "FTB")
        # lower glass
        with B.paint(ALU_, 0):
            foyer(B, w, i, j, a, b, n, Z1, Z2, D1)
            q = "FLR" if f else "F"
            w.slab(a - (.045 if j else 0), a + .045, Z1, Z2, D1, D1 + .16, t, q)
            for z, h in ((Z1, .10), (5.75, .07), (Z2 - .08, .08)):
                w.slab(a, b, z, z + h, D1, D1 + .13, t, "FTB" if f else "F")
        # upper glass with its concrete fins
        with B.paint(ALU_, 0):
            foyer(B, w, i, j, a, b, n, Z3 + .05, Z4, D2)
            for z, h in ((Z3 + .05, .10), (13.6, .06), (Z4 - .08, .08)):
                w.slab(a, b, z, z + h, D2, D2 + .11, t, "FTB" if f else "F")
        if j or i:
            with B.paint(K2, .03):
                w.slab(a - .17, a + .17, 13.55, Z4 + .02, D2, -.10, g, "FLRB")
                if f:
                    w.slab(a - .03, a + .03, Z3 + .1, 13.55, D2, D2 + .11, t, "FLR")
        if k % 6 == 3 and f:  # banners between the fins
            m = (k // 6) % len(WORDS)
            banner(B, w, (a + b) / 2, raw(TINTS[m]), WORDS[m])
        elif k % 6 == 3:
            with B.paint(raw(TINTS[(k // 6) % len(WORDS)]), 0):
                w.rect((a + b) / 2 - .74, (a + b) / 2 + .74, 12.9, 18.1, CLOTH(), -.42)
        k += 1
    # ring above: a wall with a row of slots in the middle of the round
    slots = [(1, j) for j in range(4, 26)]
    with B.paint(K1, .02):
        for i, w in enumerate(W):
            n = round(w.L / PIT)
            holes = [(w.L * (j + .24) / n, w.L * (j + .76) / n, 20.7, 23.15) for q, j in slots if q == i]
            B.opening(w, (0, w.L), (Z4, Z5 - .25), holes, g, 0, .75)
            for h in holes:
                w.rect(h[0], h[1], h[2], h[3], rooms_mat(), -.74, HALL(.75, w=.4, top=.3, bottom=.8))
    # rings, one path over all three pieces
    P = path(0, 30 if f else 15)
    with B.paint(K2, .02):
        B.band(P, [(-1.3, Z2), (0, Z2), (.18, Z2 + .10), (.24, Z2 + .32), (.24, Z2 + 1.02), (.16, Z2 + 1.14), (.05, Z2 + 1.2), (.05, Z3 - .22), (.12, Z3 - .16), (.12, Z3), (-1.3, Z3 + .06)], g, closed=False)
        B.band(P, [(-1.3, Z4), (0, Z4), (.10, Z4 + .06), (.10, Z4 + .52), (.0, Z4 + .60)], g, closed=False)
        B.band(P, [(0, 19.98), (.05, 20.02), (.05, 20.14), (0, 20.18)], g, closed=False)
        B.band(P, [(-.12, Z1 - .02), (-.02, Z1 + .02), (-.02, Z1 + .12), (-.7, Z1 + .16)], g, closed=False)
        B.band(P, [(0, Z5 - .62), (.0, Z5 - .30), (.16, Z5 - .24), (.20, Z5 - .04), (.10, Z5 + .04), (-.7, Z5 + .08)], g, closed=False)


def ground(w, u):
    x, y, _ = w.P(u, 0)
    return .55 + max(0, min(.5, (x - 5) * .017)) - (.12 if y < -45 else 0)


def banner(B, w, c, tint, txt):
    z0, z1, d = 12.7, 18.2, -.40
    n, m = 4, 6
    X = lambda i: c - .74 + 1.48 * i / n
    D = lambda i, j: d + .04 * math.sin(i * 1.7 + c) * math.sin(j * 1.1 + c)
    with B.paint(tint, 0):
        B.raw([w.P(X(i), z0 + (z1 - z0) * j / m, D(i, j)) for j in range(m + 1) for i in range(n + 1)], [[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i] for j in range(m) for i in range(n)],
              [[(i / 4, j / 4), ((i + 1) / 4, j / 4), ((i + 1) / 4, (j + 1) / 4), (i / 4, (j + 1) / 4)] for j in range(m) for i in range(n)], CLOTH())
    with B.paint(raw("#d9d2bf"), 0):
        s = 4.9 / len(txt)
        for i, ch in enumerate(txt):
            h = min(.62, s * .80)
            letters(B, w, ch, c - h * .34, z1 - .30 - s * (i + .5) - h / 2, h, d + .05, d + .055, CLOTH(), CLOTH(), width=h * .68, back=False)


# ------------------------------------------------------------------ roof, terraces, the buildings behind

BACK = [(X1, YB), (-4.0, 11.0), (-19.8, 17.2), (-35.3, 2.4), (X0, -16.5), (X0, YF)]      # from Grove Street round the back to Van Ness Avenue


def roof(B, F=None):
    f = B.fine and not F
    m = F or M.metal
    g = F or CON()
    n = 30 if f else 10
    P, dr = path(-.7, n), 9.0
    prof = [(-.7, Z5 + .06), (-2.6, 25.75), (-4.6, 27.2), (-6.6, 28.75), (-8.4, 30.35), (-dr, 31.2)]
    with B.paint(raw("#6a706c"), .01):
        B.band(path(0, n), prof if f else [prof[0], prof[2], prof[-1]], m, closed=False)
    if f:  # standing seams
        with B.paint(raw("#626864"), 0):
            for w in walls(B, step=3):
                k = round(w.L / 1.0)
                for i in range(k):
                    u = w.L * (i + .5) / k
                    for (d0, z0), (d1, z1) in zip(prof[::2] + [prof[-1]], prof[2::2] + [prof[-1]]):
                        if d0 == d1:
                            continue
                        B.raw([w.P(u - .02, z0 + .07, d0), w.P(u + .02, z0 + .07, d0), w.P(u + .02, z1 + .07, d1), w.P(u - .02, z1 + .07, d1)], [[0, 1, 2, 3]], [[(0, 0), (.04, 0), (.04, 5), (0, 5)]], m)
                        for s in (-1, 1):
                            q = [w.P(u + s * .02, z0 - .02, d0), w.P(u + s * .02, z0 + .07, d0), w.P(u + s * .02, z1 + .07, d1), w.P(u + s * .02, z1 - .02, d1)]
                            B.raw(q if s < 0 else q[::-1], [[0, 1, 2, 3]], [[(0, 0), (.1, 0), (.1, 5), (0, 5)]], m)
    # ring at the top, the lower roof within it
    inner = path(-dr, n)[1:]
    inner = [(X0, YF + dr)] + inner[:-1] + [(X1 - dr, YB)]
    ring = inner + BACK[1:-1]
    e = [(X0, YF + dr)] + [p for p in inner[1:]]
    with B.paint(K3, .02):
        B.band(e, [(-dr * 0, 31.2), (0, 31.75), (-.5, 31.8), (-.5, 31.0)], g, closed=False)
        B.flat([ring[:]], 31.05, F or M.roof)
    hall = [(-3.2 + 26.3 * math.cos(math.radians(a)), -15.0 + 26.3 * math.sin(math.radians(a))) for a in np.linspace(-165, 62, 28 if f else 12)] + [(-3.0, 9.5), (-17.5, 13.0), (-31.8, -1.5)]
    with B.paint(raw("#8d8a80"), .01):
        B.flat([hall], 31.10, F or M.roof)
    # walls to the back, from the low roofs up
    with B.paint(K1, .02):
        for i, (a, b) in enumerate(zip(BACK, BACK[1:])):
            w = Wall(B, a, b)
            top = 31.75 if i not in (0, 4) else 24.35
            w.rect(0, w.L, -1.5, top, g)
            if i in (0, 4):  # gable of the sloping roof at both ends
                s = 1 if i == 0 else -1
                q = [(d * -1 if i == 0 else w.L + d, z) for d, z in prof]
                if i == 0:
                    v = [(0, 24.3)] + [(-d, z) for d, z in prof] + [(w.L, 31.2), (w.L, 24.3)]
                else:
                    v = [(0, 24.3), (0, 31.2)] + [(w.L + d, z) for d, z in prof[::-1]] + [(w.L, 24.3)]
                shape(B, w, v if i else v[::-1], g)
                w.rect(dr if i == 0 else 0, w.L if i == 0 else w.L - dr, 31.2, 31.75, g)
            if f and i in (0, 4):
                for z in (9.8, 11.9, 18.7):
                    w.slab(0, w.L, z, z + .12, 0, .05, g, "FTB")
    if not F and B.fine:
        for x, y, r, h in ((-20, -2, 1.1, 1.6), (6, 2, .8, 1.4), (-8, -30, .9, 1.5)):
            with B.paint(raw("#8f8d86"), .05):
                B.lathe([(r, 31), (r, 31 + h * .7), (r * 1.15, 31 + h * .75), (r * .2, 31 + h)], M.metal, 10, (x, y, 0))
        for x, y, sx, sy, sz in ((-14, -22, 5, 3, 2.2), (10, -8, 3, 4, 1.8), (-22, -36, 3.2, 2.4, 1.6)):
            with B.paint(raw("#9a978d"), .04):
                B.box((x, y, 31.1 + sz / 2), (sx, sy, sz), M.metal, faces="xXyYZ")
    # flagpole behind the round
    a = math.radians(-48)
    p = (C[0] + (R - 8) * math.cos(a), C[1] + (R - 8) * math.sin(a))
    with B.paint(raw("#d8d4c8"), 0):
        B.cyl((*p, 29.5), (*p, 41.5), .12, .05, F or plain("lm_enamel", "#ffffff", .16, 0), 8 if f else 4)
    if f:
        from flood_building import flag_
        flag_(B, p, 38.6, 41.0)


def terraces(B, F=None):
    """a round terrace like a saucer at each end of the upper ring"""
    f = B.fine and not F
    g = F or CON()
    for x, y in ((-23.0, -53.2), (35.2, 5.0)):
        with B.paint(K2, .02):
            B.lathe([(.9, 17.4), (1.4, 18.2), (3.6, 18.85), (5.7, 19.15), (6.1, 19.30), (6.2, 19.5), (6.2, 20.05), (6.05, 20.15), (5.9, 20.15), (5.9, 19.6), (0, 19.62)] if f else [(.9, 17.4), (5.8, 19.15), (6.2, 19.5), (6.2, 20.15), (0, 20.1)], g, 40 if f else 14, (x, y, 0))
            B.lathe([(1.25, -1.5), (1.05, 8), (.95, 17.6)], g, 14 if f else 7, (x, y, 0))
        if f:
            with B.paint(raw("#8f8a7d"), 0):
                for h in (20.55, 20.95):
                    pts = [(x + 6.0 * math.cos(math.radians(a)), y + 6.0 * math.sin(math.radians(a)), h) for a in np.linspace(0, 360, 41)]
                    B.tube(pts, .028, IRON(), 4)
                for a in np.arange(0, 360, 15):
                    q = math.radians(a)
                    B.cyl((x + 6.0 * math.cos(q), y + 6.0 * math.sin(q), 20.1), (x + 6.0 * math.cos(q), y + 6.0 * math.sin(q), 20.98), .022, .022, IRON(), 4)


def plainbox(B, ring, z1, F=None, rows=(), step=4.0, par=.9):
    """a building of flat concrete walls with strips of windows; ring counter-clockwise"""
    g = F or CON()
    f = B.fine and not F
    with B.paint(K1, .02):
        for a, b in zip(ring, ring[1:] + ring[:1]):
            w = Wall(B, a, b)
            w.rect(0, w.L, -1.5, z1 + par, g)
            if F or w.L < 5:
                continue
            for z0, h in rows:
                n = round((w.L - 2) / step)
                for i in range(n):
                    u = 1 + (w.L - 2) * (i + .5) / n
                    B.window(w, u - step * .36, u + step * .36, z0, z0 + h, .02, RM2(w=1), TIN(), ALU_, (.33, .67), (), .07, .06, None, .05)
                    if f:
                        with B.paint(K2, .02):
                            w.slab(u - step * .36 - .1, u + step * .36 + .1, z0 - .16, z0, 0, .16, g, "FLRTB")
                            w.slab(u - step * .36 - .1, u + step * .36 + .1, z0 + h, z0 + h + .14, 0, .22, g, "FLRTB")
            if f:
                for z in (2.6, 6.8, 11.0):
                    if z < z1:
                        w.slab(0, w.L, z, z + .10, 0, .045, g, "FTB")
        B.band(ring, [(0, z1 + par), (.06, z1 + par), (.06, z1 + par + .12), (-.35, z1 + par + .14), (-.35, z1)], g)
        B.flat([ring], z1, F or M.roof)


RM2 = Rooms(67, .3, .5)


def behind(B, F=None):
    plainbox(B, [(-41.8, -44.0), (X0 + .02, -44.0), (X0 + .02, 11.2), (26.0, 11.2), (26.0, 24.0), (-41.8, 24.0)], 12.2, F, ((3.6, 1.7), (7.8, 1.7)), 4.2)
    plainbox(B, [(-41.5, 22.2), (-8.2, 22.2), (-8.2, 59.4), (-41.5, 59.4)], 18.0, F, ((3.8, 1.8), (13.0, 2.2)), 4.6)
    if not F:
        with B.paint(raw("#8d8a80"), .02):
            for x, y, sx, sy, z, sz in ((-33.5, 45.5, 11, 4.5, 18, 2.4), (-21, 25.8, 13, 3.2, 18, 2.2), (7.5, 20, 7, 3.8, 12.2, 3.4), (-37, 8, 3, 5, 12.2, 1.8)):
                B.box((x, y, z + sz / 2), (sx, sy, sz), M.metal, faces="xXyYZ")


def name_(B):
    """the name in gilded letters along the edge of the roof"""
    w = Round(B, *C, R, -90, 0, 2.0)
    t = "LOUISE M DAVIES SYMPHONY HALL"
    L = 27.0
    u0 = w.L * .5 - L / 2
    with B.paint((1, 1, 1), 0):
        letters(B, w, t, u0, 24.75, 1.15, -.62, -.50, LET(), LET(), width=L, back=True, stroke=.15)
    if B.fine:
        with B.paint(raw("#55524a"), 0):
            for z in (24.62, 25.95):
                w.slab(u0 - .2, u0 + L + .2, z, z + .05, -.72, -.64, TIN(), "FTB")
            for i in range(20):
                u = u0 + L * i / 19
                w.slab(u - .02, u + .02, 24.3, 26.0, -.74, -.70, TIN(), "FLR")


def build(B):
    front(B)
    note("front")
    roof(B)
    terraces(B)
    behind(B)
    if B.fine:
        name_(B)
    note("roofs")


def far(B):
    F = far_mat()
    B.band(path(0, 12), [(0, -1.5), (0, 3), (-.6, 3.1), (-.6, 9.7), (.2, 9.9), (.1, 11.9), (-1.0, 12.0), (-1.0, 18.6), (.1, 18.8), (0, 24.3), (-.7, 24.4)], F, closed=False)
    roof(B, F)
    terraces(B, F)
    behind(B, F)


def note(s):
    log(s)


def night():
    """the light of the foyers on the fins, soffits and the sidewalk side; lamps along the foot of the ring"""
    L = []
    W = walls(None)
    for i, j, a, b, n in bays_():
        if j % 3 != 1:
            continue
        w = W[i]
        u = (a + b) / 2
        L.append(dict(at=w.P(u, 15.5, D2 + .16), to=w.P(u, 15.2, 2), area=(5.6, 4.5), lm=1500, color="#ffbf74"))
        L.append(dict(at=w.P(u, 6.2, D1 + .2), to=w.P(u, 5.8, 2), area=(5.6, 5.5), lm=1500, color="#ffbf74"))
        L.append(dict(at=w.P(u, 12.1, .3), to=w.P(u, 22, -.05), cd=420, cone=110, blend=1.0, size=.1, color="#ffd9a4"))
    for (i, j) in sorted(DOORS):
        w = W[i]
        n = round(w.L / PIT)
        L.append(dict(at=w.P(w.L * (j + .5) / n, 2.6, -.5), to=w.P(w.L * (j + .5) / n, 0, .4), area=(1.6, .5), lm=900, color="#ffd9a4"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 12, .6)


WEAR = dict(N=1024, weight=heed, dirt=dict(strength=1.0, repairs=.5, blocks=(4.02, 2.4, .03), q=68))
V = [(70, 25, 120, (0, 0, 16), 50), (40, 5, 85, (10, -30, 12), 60), (-80, 60, -100, (0, 0, 14), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((58, -78, 1.7), (12, -34, 13), 66, 0), ((33, -52, 1.7), (22, -42, 4.6), 82, 0), ((44, -12, 1.7), (33, -4, 5), 84, 0), ((-40, -86, 1.7), (-10, -40, 14), 66, 0), ((60, -70, 60), (0, -10, 18), 52, 0),
        ((58, -78, 1.7), (12, -34, 13), 66, 1), ((33, -52, 1.7), (22, -42, 4.6), 82, 1), ((-90, 80, 70), (0, 0, 14), 50, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["front", "roof", "terraces", "behind", "name_", "banner", "letters", "shop"], globals())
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
    publish(S, build, far, V, footprint=path(0, 10) + [(26.0, 11.2), (26.0, 24.0), (-8.2, 24.0), (-8.2, 59.4), (-41.8, 59.4), (-41.8, -44.0), (X0, -44.0)], extrude=2.2, reach=4.5, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
