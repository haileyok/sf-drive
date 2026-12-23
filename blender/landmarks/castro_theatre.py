"""Castro Theatre, 429 Castro Street: the stucco front with its big window, the marquee, the upright sign, the open lobby with the ticket booth, two shops.

  tools/b.sh castro_theatre.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Heights are the ones of the lidar (metres above the site's base), widths from there and from photographs. Front frame: u to the right, d out of the wall, d = 0 is the wall.
The front is symmetrical about u = -1.4 of the site; `half` draws what lies to the right of that line, twice. Sheets: castro_sheets.py, ornament: stucco.py."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("castro_theatre", -1633.24, -1816.58, math.degrees(4.6326), 41.11, "lidar 2023; front = Castro Street")
U0, V0 = -1.4, 22.2
CELLS = json.loads((Path(__file__).parent / "castro_atlas.json").read_text())
WHITE, TAN, COP, MAROON = (1.0, .935, .815), col("#d2c1a1"), col("#b59d78"), col("#6d2425")
WOOD, CREAM, OLIVE = raw("#3a2114"), col("#e6dcc2"), raw("#b7a57c")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
TIN = lambda: plain("castro_tin", "#ffffff", .38, 0)
CLOTH = lambda: plain("castro_cloth", "#ffffff", .82, 0, double=True)
SIGN = lambda: sheet_mat("lm_castro_sign_glow", 1.0, emissive=True, base="castro_sign", strength=6.0)
POST = lambda: sheet_mat("lm_castro_posters_glow", 1.0, emissive=True, base="castro_posters", strength=3.0)
RED_ = lambda: plain("castro_red_glow", "#d98a7c", .2, 0, "#ff2413", 14.0)
BLUE_ = lambda: plain("castro_blue_glow", "#a9b8d6", .2, 0, "#3f6bff", 13.0)
WHITE_ = lambda: plain("castro_white_glow", "#e6d9d6", .2, 0, "#ffd9cf", 15.0)
BULB = lambda: plain("castro_bulb_glow", "#e8cf9a", .2, 0, "#ffb765", 38.0)
GLOBE = lambda: plain("castro_globe_glow", "#dcb878", .25, 0, "#ffd08a", 9.0)
G = lambda x: 2.28 - .0565 * x  # sidewalk along the front, x from the axis

COLS = dict(red="#a3161b", gold="#d9a24a", blue="#4f86bd")


def cell(sheet, name, fx=(0, 1), fy=(0, 1)):
    x0, y0, x1, y1 = CELLS[sheet][name]
    a, b, c, d = x0 + (x1 - x0) * fx[0], x0 + (x1 - x0) * fx[1], y0 + (y1 - y0) * fy[0], y0 + (y1 - y0) * fy[1]
    return [(a, c), (b, c), (b, d), (a, d)]






def painted(B, w, u0, u1, z0, z1, tint, d=0.0, rain=1.5):
    """stucco, its upper part with soot and rain marks"""
    with B.paint(tint):
        h = min(rain, z1 - z0) if B.fine else 0
        w.rect(u0, u1, z0, z1 - h, M.stucco, d)
        if h > .05:
            o = round(B.rng.uniform(0, 3.2), 2)
            w.rect(u0, u1, z1 - h, z1, M.stucco_rain, d, [(u0 + o, 3.2 - 2 * h), (u1 + o, 3.2 - 2 * h), (u1 + o, 3.2), (u0 + o, 3.2)])


def orn(B, w, name, u, z, width=None, height=None, d=0.0, depth=1.0, flip=False, tint=None):
    """an ornament of stucco.py, the middle of its foot at (u, z)"""
    with B.paint(tint or WHITE, 0):
        B.carve(w, name, u, z, width, d, depth, height, flip, M.castro)


def tube(B, w, pts, mat, r=.013, d=0.0, closed=False):
    """a neon tube over the wall"""
    q = [w.P(a, b, d) for a, b in pts]
    if closed:
        q.append(q[0])
    if B.fine:
        B.tube(q, r, mat, 4)
    else:  # every corner counts here
        LM.tube(B, q, r * 1.15, mat, 3)



# outline of the gable, from the axis outwards
TOP = arc(0, 22.35, 1.85, 90, 43, 7) + [(1.50, 23.33), (1.95, 23.30), (1.97, 23.03), (2.20, 22.98), (2.42, 22.76), (2.50, 22.46), (2.56, 22.20), (2.88, 22.12), (2.98, 21.80)] + \
    arc(3.30, 21.28, .57, 112, -72, 10) + arc(4.9, 21.34, 1.54, 206, 270, 8)
COPING = [(-.34, 0), (-.34, .05), (-.27, .09), (-.24, .16), (-.12, .19), (-.09, .27), (-.02, .30), (0, .30), (.03, .24)]


# ------------------------------------------------------------------ the front above the shops, right half

def field(B, w):
    """the middle: one wall from the ledge to the gable, with the holes of the window and of the niche"""
    gate = [(2.88, 7.45), (2.88, 14.25), (2.17, 14.25)] + arc(0, 14.5, 2.17, 0, 90, 12 if B.fine else 6)
    niche = [(0, 20.80)] + arc(0, 19.9, .9, 90, 0, 8 if B.fine else 4)[1:] + [(.9, 18.25), (0, 18.25)]
    with B.paint(WHITE):
        shape(B, w, [(4.9, 7.45)] + [(4.9, 19.8)] + TOP[::-1][1:] + niche + gate[::-1], M.stucco)
    with B.paint(COP):
        rim(B, w, TOP, COPING, M.stucco)
    with B.paint(MAROON):
        rim(B, w, TOP, [(.03, .24), (.03, -1.7)], M.stucco)
        with B.put(0, 1.7, 180, flip=True):
            shape(B, Wall(B, (0, 0), (1, 0)), [(4.9, 18.6), (4.9, 19.8)] + TOP[::-1][1:] + [(0, 18.6)], M.stucco)
    # the horn at the top and the scroll at the shoulder
    with B.paint(COP):
        n = 14 if B.fine else 6
        sp = [(.30 + .27 * (1 - .8 * i / n) * math.cos(math.radians(100 - 500 * i / n)), 23.86 + .27 * (1 - .8 * i / n) * math.sin(math.radians(100 - 500 * i / n))) for i in range(n + 1)]
        B.tube([w.P(a, b, .26 + .10 * i / n) for i, (a, b) in enumerate(sp)], .055, M.stucco, 6, True, True)
    orn(B, w, "cs_leaf", 3.36, 20.98, .52, .60, .0)
    # long bands of fruit, shells and ovals
    for z in (8.40, 12.95):
        orn(B, w, "cs_band", 4.03, z, 1.45, 4.55, depth=1.6)
    orn(B, w, "cs_orn", 3.36, 18.10, 2.95, 3.40, depth=1.3, flip=True)
    with B.paint(WHITE):
        for u in (3.24, 4.79):
            w.slab(u - .035, u + .035, 7.45, 18.1, 0, .035, M.stucco, "FLR")
    window_big(B, w)
    hood(B, w)
    shrine(B, w)


def window_big(B, w):
    """arch with two side lights, d = -.32"""
    d, F = -.34, OLIVE
    f = TIN()
    # jamb: steps and rounds, straight up and then round the arch
    J = [(0, 0), (.02, .07), (.09, .09), (.14, .02), (.20, .0), (.26, -.05), (.33, -.05), (.36, -.12), (.44, -.14), (.50, -.20), (.53, d)]
    with B.paint(WHITE):
        pr = [(2.88 - a, b) for a, b in J]
        for (a, da), (b, db) in zip(B.thin(pr), B.thin(pr)[1:]):
            B.raw([w.P(b, 7.45, db), w.P(a, 7.45, da), w.P(a, 14.3, da), w.P(b, 14.3, db)], [[0, 1, 2, 3]], [[(b, 7.45), (a + .02, 7.45), (a + .02, 14.3), (b, 14.3)]], M.stucco)
        w.rect(2.55, 2.9, 14.2, 14.35, M.stucco, .02)
        A = arc(0, 14.5, 1.55, 0, 90, 16 if B.fine else 8)
        rim(B, w, A, [(0, d), (0, -.20), (-.0, -.20), (-.03, -.13), (-.13, -.10), (-.17, -.02), (-.27, .0), (-.30, .07), (-.42, .09), (-.48, .16), (-.60, .17), (-.64, .10), (-.64, 0)], M.stucco)
    # brackets that carry the arch
    with B.paint(WHITE):
        w.slab(1.62, 2.66, 14.62, 14.80, d, .30, M.stucco)
        w.slab(1.70, 2.58, 14.52, 14.62, d, .22, M.stucco)
        w.slab(1.72, 2.55, 13.70, 14.52, d, .02, M.stucco, "FLRB")
    orn(B, w, "cs_vol", 2.13, 13.55, .86, 1.0, .02, 1.25)
    # frames
    R = rooms_mat()
    seed = Rooms(7, 0)
    c = seed(col=4)
    top = 16.05
    q = lambda x, z: (c[0][0] + (c[1][0] - c[0][0]) * (x + 2.4) / 4.8, c[0][1] + (c[2][1] - c[0][1]) * (z - 7.45) / (top - 7.45))
    with B.paint((1, 1, 1), 0):
        shape(B, w, [(0, 7.45), (2.35, 7.45), (2.35, 14.4), (1.55, 14.5)] + arc(0, 14.5, 1.55, 0, 90, 10 if B.fine else 6)[1:], R, d, q)
    with B.paint(F, 0):
        e = d + (.16 if B.fine else .1)
        if B.fine:
            rim(B, w, arc(0, 14.5, 1.55, 0, 90, 16), [(0, e), (.09, e), (.09, d)], f)
        for a, b, z0, z1, k in ((1.47, 1.72, 7.45, 14.5, e + .012), (2.26, 2.36, 7.45, 13.75, e + .012), (0, 1.47, 14.34, 14.50, e), (0, 2.3, 9.46, 9.62, e), (0, 2.3, 8.52, 8.64, e)):
            w.slab(a, b, z0, z1, d, k, f, "FLRTB" if B.fine else "F")
        g = d + (.07 if B.fine else .05)
        side = "FLR" if B.fine else "F"
        for u in (.147, .441, .735, 1.029, 1.323, 1.98):
            t = 14.5 + math.sqrt(max(0, 1.5 ** 2 - u * u)) if u < 1.4 else 13.75
            w.slab(u - .017, u + .017, 9.6, t, d, g + .008, f, side)
        for i in range(12):
            z = 9.62 + (14.34 - 9.62) * (i + 1) / 13
            w.slab(0, 1.47, z - .017, z + .017, d, g, f, "FTB" if B.fine else "F")
            if i % 1 == 0 and z < 13.7:
                w.slab(1.72, 2.26, z - .017, z + .017, d, g, f, "FTB" if B.fine else "F")
        for z in (14.86, 15.22, 15.58):
            w.slab(0, math.sqrt(1.5 ** 2 - (z - 14.5) ** 2), z - .017, z + .017, d, g, f, "FTB" if B.fine else "F")
        for u in (.0, .49, .98):
            w.slab(u - .03, u + .03, 7.45, 9.46, d, g + .02, f, side)


def hood(B, w):
    """the frame over the arch, its tan field with leaves, and the mask on the keystone"""
    P = [(2.24, 15.50), (2.17, 15.95), (2.27, 16.40), (2.50, 16.80), (2.80, 17.05), (3.02, 17.22), (2.98, 17.42), (2.62, 17.50), (2.36, 17.66), (2.24, 17.90), (2.20, 18.10), (.70, 18.10)]
    P = corner(P, .22, 3 if B.fine else 1)
    inner = arc(0, 14.5, 2.18, 30, 84, 8 if B.fine else 4)
    with B.paint(TAN):
        shape(B, w, P[:1] + P[1:-1] + [(.2, 18.10)] + inner[::-1], M.stucco, .03)
    with B.paint(WHITE):
        rim(B, w, P[::-1], [(.10, 0), (.10, .09), (.06, .14), (0, .14), (-.03, .08), (-.05, .08), (-.05, .03)], M.stucco)
    orn(B, w, "cs_leaf", 1.98, 16.05, .78, 1.30, .03, 1.3)
    with B.paint(WHITE):  # corbel and pedestal under the column
        w.slab(1.17, 1.73, 17.62, 18.02, 0, .34, M.stucco, "FLRB")
        w.slab(1.27, 1.63, 17.30, 17.62, 0, .22, M.stucco, "FLRB")
        B.ledge(w, 1.02, 1.88, 18.02, [(.30, 0), (.38, .04), (.38, .10), (.46, .14), (.46, .20), (.30, .24)], M.stucco)
        w.slab(1.13, 1.77, 18.22, 18.62, 0, .32, M.stucco, "FLR")
        B.ledge(w, 1.10, 1.80, 18.60, [(.32, 0), (.38, .03), (.38, .09), (.30, .13), (0, .14)], M.stucco)
    orn(B, w, "cs_leaf", 1.45, 17.42, .42, .55, .34, 1.0)


def shrine(B, w):
    """columns, the niche with its shell, the oval above"""
    orn(B, w, "cs_col", 1.45, 18.70, .74, 3.30, .02, 1.15)
    with B.paint(WHITE):
        w.slab(1.22, 1.68, 18.72, 21.9, 0, .06, M.stucco, "FLR")
        B.ledge(w, 1.08, 1.82, 21.98, [(.18, 0), (.26, .05), (.26, .12), (.34, .17), (.34, .23), (0, .27)], M.stucco)
        B.lathe([(.05, 0), (.13, .02), (.06, .10), (.15, .22), (.19, .36), (.10, .46), (.05, .52), (.09, .58), (.03, .70), (0, .82)], M.stucco, 10 if B.fine else 6, w.P(1.45, 22.24, .16))
    # niche
    n = 7 if B.fine else 3
    r = .9
    with B.paint(TAN):
        B.grid(lambda a, b: w.P(r * math.sin(a * math.pi / 2), 18.25 + 1.65 * b, -.62 * math.cos(a * math.pi / 2)), n, 1, M.stucco, lambda a, b: (a * 1.4, 18.25 + 1.65 * b))
        B.raw([w.P(r * math.sin(math.pi / 2 * i / n), 18.25, -.62 * math.cos(math.pi / 2 * i / n)) for i in range(n + 1)] + [w.P(0, 18.25, 0)], [[i, n + 1, i + 1] for i in range(n)], [[(0, 0), (.1, 0), (0, .1)]] * n, M.stucco)
    with B.paint(WHITE):
        k = 20 if B.fine else 4  # ribs of the shell fan out from the middle of the foot
        m = 5 if B.fine else 2

        def rib(a, b):
            t = a * math.pi / 2
            q = b * math.pi / 2
            g = 1 - (.085 * abs(math.sin(t * 9 + math.pi / 2)) * math.sin(2 * q) if B.fine else 0)
            return w.P(r * g * math.sin(q) * math.sin(t), 19.9 + r * g * math.sin(q) * math.cos(t), -.62 * math.cos(q))
        B.grid(rib, k, m, M.stucco, lambda a, b: (a, b))
        rim(B, w, arc(0, 19.9, .9, 0, 90, 10 if B.fine else 5), [(0, 0), (0, .10), (-.05, .14), (-.12, .14), (-.15, .06), (-.17, 0)], M.stucco)
        # broken pediment over it and the frame of the oval
        Q = corner([(1.10, 20.82), (1.06, 21.16), (.74, 21.30), (.50, 20.98), (.26, 21.10), (.30, 21.36)], .17, 4 if B.fine else 1)
        rim(B, w, Q[::-1], [(-.05, 0), (-.05, .13), (.05, .16), (.10, .16), (.10, 0)], M.stucco)
        Q = corner([(0, 23.45), (.30, 23.42), (.46, 23.20), (.86, 23.05), (.92, 22.72), (.92, 22.30)], .12, 3 if B.fine else 1)
        rim(B, w, Q, [(-.05, 0), (-.05, .08), (.03, .12), (.09, .12), (.09, 0)], M.stucco)
        w.slab(0, .14, 23.30, 23.86, 0, .24, M.stucco, "FRTB")
        w.slab(0, .09, 23.36, 23.62, .24, .30, M.stucco, "FRTB")


def middle(B, w):
    """what stands on the axis and is not drawn twice"""
    orn(B, w, "cs_cart", 0, 16.62, 2.5, 1.55, .05, 1.2)
    orn(B, w, "cs_oval", 0, 21.42, 1.80, 1.62, .02, 1.0)
    orn(B, w, "cs_leaf", 0, 18.55, .42, .55, -.60, .6)


def pylon(B, w, c, h):
    """flat pier with a tan field, a hanging bunch of fruit, a tan tablet under the parapet and a cap"""
    a, b = c - h, c + h
    with B.paint(WHITE):
        for p, q in ((a, a + .17), (b - .17, b)):
            w.slab(p, q, 7.45, 17.9, 0, .20, M.stucco, "FLR")
        w.slab(a + .17, b - .17, 7.45, 7.95, 0, .20, M.stucco, "FT")
    painted(B, w, a + .17, b - .17, 7.95, 17.9, TAN, .13)
    orn(B, w, "cs_drop", c, 15.35, 2 * h - .22, 2.62, .13, 1.15)
    with B.paint(WHITE):
        B.ledge(w, a - .03, b + .03, 17.86, [(.20, 0), (.24, .03), (.24, .10), (.33, .14), (.36, .24), (.26, .30)], M.stucco)
        w.slab(a, b, 18.12, 19.42, 0, .26, M.stucco, "FLR")
        t = [(a + .30, 18.22), (b - .30, 18.22), (b - .17, 18.36), (b - .20, 18.6), (b - .17, 19.28), (a + .17, 19.28), (a + .20, 18.6), (a + .17, 18.36)]
        rim(B, w, t, [(-.06, .26), (-.06, .31), (-.02, .33), (.02, .33), (.03, .27)], M.stucco, True)
    with B.paint(TAN):
        shape(B, w, t, M.stucco, .268)
    if B.fine:
        for q in (a + .10, b - .10):
            orn(B, w, "cs_leaf", q, 18.78, .20, .46, .26, .7)
    parapet(B, w, a - .06, b + .06, .26)
    with B.paint(COP):  # flared cap
        s = 5 if B.fine else 2
        r = lambda t: .36 + (h * 1.06 - .36) * (1 - t) ** 2.4
        B.lathe([(r(i / s) * math.sqrt(2), 19.84 + .92 * i / s) for i in range(s + 1)] + [(.40 * math.sqrt(2), 20.78), (.40 * math.sqrt(2), 20.90), (0, 20.96)], M.stucco, 4, w.P(c, 0, -.42), phase=45)


def parapet(B, w, u0, u1, d=0.0):
    with B.paint(COP):
        B.ledge(w, u0, u1, 19.36, [(0, 0), (.03, 0), (.05, .05), (.11, .07), (.13, .16), (.22, .24), (.25, .27), (.25, .36), (.30, .40), (.30, .46), (-.50, .52)], M.stucco, d)
        if d:
            w.slab(u0, u1, 19.4, 19.86, -.9, d, M.stucco, "LRT")


def bay(B, w):
    """the wide panel with the waves and the small window under its crown"""
    a, b, z0, z1 = 7.47, 11.58, 7.92, 17.62
    f = .46
    C = 9.35
    zr = 16.0 if B.fine else z1 - f
    ho = (C - .65, C + .65, 7.45, 9.45)
    # white round the panel, then the panel
    with B.paint(WHITE):
        for p, q in ((4.9, 5.05), (6.35, a), (b, 11.6)):
            w.rect(p, q, 7.45, 19.8, M.stucco)
        B.opening(w, (a, b), (7.45, z0), [(ho[0], ho[1], 7.45, z0)], M.stucco, 0, 0)
        w.rect(a, b, z1, 19.8, M.stucco)
        for p, q, r, s in ((a, b, z1 - .07, z1), (a, a + .07, z0, z1 - .07), (b - .07, b, z0, z1 - .07)):
            w.slab(p, q, r, s, 0, .05, M.stucco)
        for p, q in ((a + .07, C - 1.35), (C + 1.35, b - .07)):
            w.slab(p, q, z0, z0 + .07, 0, .05, M.stucco)
        for p, q, r, s in ((a + .07, b - .07, z1 - f, z1 - .07), (a + .07, a + f, z0 + .07, z1 - f), (b - f, b - .07, z0 + .07, z1 - f), (a + f, C - 1.1, z0 + .07, z0 + f), (C + 1.1, b - f, z0 + .07, z0 + f)):
            w.rect(p, q, r, s, M.stucco, -.015)
    i0, i1 = a + f, b - f
    with B.paint(TAN):
        B.opening(w, (i0, i1), (z0, zr), [(ho[0], ho[1], z0, ho[3])], M.stucco, -.035, 0)
        for p, q, r, s in ((i0, i1, z1 - f, z1 - f),):
            pass
    painted(B, w, i0, i1, zr, z1 - f, TAN, -.035, z1 - f - zr)
    with B.paint(WHITE):
        rim(B, w, [(C - 1.1, z0 + f), (i0, z0 + f), (i0, z1 - f), (i1, z1 - f), (i1, z0 + f), (C + 1.1, z0 + f)], [(.05, -.015), (.05, .02), (.0, .02), (0, -.035)], M.stucco)
    for wl, L in ((Tilt(w, a + .265, z0 + .42, 90), z1 - z0 - .84), (Tilt(w, b - .265, z1 - .42, 270), z1 - z0 - .84), (Tilt(w, b - .42, z1 - .265, 180), b - a - .84)):
        n = round(L)
        for i in range(n):  # the cell runs upwards: turned by another quarter
            t = Tilt(wl, L * i / n, 0, -90)
            orn(B, t, "cs_wave", 0, 0, .30, L / n, -.013)
    for p, q in ((a + .42, C - 1.32), (C + 1.32, b - .42)):
        t = Tilt(w, p, z0 + .265, -90)
        orn(B, t, "cs_wave", 0, 0, .30, q - p, -.013)
    # small window
    d = -.42
    with B.paint(TAN):
        w.reveal(*ho, .16, d, M.stucco, "LRT")
        w.rect(ho[0], ho[1], 7.45, 7.46, M.stucco, 0)
        B.raw([w.P(ho[0], 7.45, .3), w.P(ho[1], 7.45, .3), w.P(ho[1], 7.45, d), w.P(ho[0], 7.45, d)], [[0, 1, 2, 3]], [[(0, 0), (1.3, 0), (1.3, .7), (0, .7)]], M.stucco)
    B.window(w, ho[0], ho[1], 7.45, ho[3], d, Rooms(int(w.P(C, 0)[0] * 7), .5)(w=.62, top=.0, bottom=.98), TIN(), OLIVE, (.25, .5, .75), (.24, .43, .62, .81), .06, .07, None, .03)
    with B.paint(OLIVE, 0):
        w.slab(C - .06, C + .06, 7.45, ho[3], d, d + .09, TIN(), "FLR" if B.fine else "F")
    with B.paint(WHITE):
        for q in (-1, 1):
            u = C + q * .90
            w.slab(u - .25, u + .25, 7.45, 10.12, -.035, .16, M.stucco, "FLR")
            w.slab(u - .30, u + .30, 7.45, 7.80, 0, .24, M.stucco, "FLRT")
            w.slab(u - .28, u + .28, 9.72, 9.80, 0, .22, M.stucco)
            B.ledge(w, u - .28, u + .28, 10.12, [(.16, 0), (.20, .03), (.22, .12), (.32, .18), (.32, .26), (.10, .30), (0, .31)], M.stucco)
            B.lathe([(.05, 0), (.12, .02), (.05, .08), (.10, .18), (.14, .30), (.06, .38), (.03, .46), (.06, .50), (0, .62)], M.stucco, 8 if B.fine else 5, w.P(u, 10.42, .14))
            orn(B, w, "cs_corn", u, 7.82, .30, 1.9, .16, 1.2)
            orn(B, w, "cs_leaf", u, 9.80, .42, .32, .16, .9)
        w.slab(ho[0], ho[1], 9.45, 9.95, -.035, .16, M.stucco, "F")
        B.ledge(w, C - .65, C + .65, 9.86, [(.16, 0), (.19, .04), (.22, .10), (.27, .12), (.27, .18), (.10, .22), (0, .23)], M.stucco)
    orn(B, w, "cs_aed", C, 10.10, 2.55, 1.78, .02, 1.25)
    with B.paint(OLIVE, 0):  # iron rail
        f = TIN()
        t = .30
        for z in (7.52, 8.32):
            w.slab(C - .74, C + .74, z, z + .035, t - .02, t + .02, f)
            for q in (-1, 1):
                w.slab(C + q * .74 - .015, C + q * .74 + .015, z, z + .035, 0, t, f, "LRTB")
        n = 13
        for i in range(n):
            u = C - .72 + 1.44 * i / (n - 1)
            w.slab(u - .009, u + .009, 7.54, 8.33, t - .009, t + .009, f, "FLR" if B.fine else "F")
    # string and frieze
    with B.paint(WHITE):
        for p, q in ((6.35, 11.6),):
            B.ledge(w, p, q, 17.90, [(0, 0), (.05, .02), (.07, .10), (.15, .15), (.17, .24), (.05, .29), (0, .30)], M.stucco)
    with B.paint(TAN):
        w.rect(8.0, 9.95, 18.46, 19.10, M.stucco, .012)
    orn(B, w, "cs_frieze", 8.98, 18.38, 4.4, .80, .004, 1.2)
    parapet(B, w, 6.4, 11.55)


def ends(B, w):
    """the set back strip at the end, and the side of the wall in front of it"""
    d = -.65
    a, b = 13.2, 15.3
    with B.paint(WHITE):
        B.raw([w.P(a, 6.9, 0), w.P(a, 6.9, d), w.P(a, 19.8, d), w.P(a, 19.8, 0)], [[0, 1, 2, 3]], [[(0, 6.9), (.65, 6.9), (.65, 19.8), (0, 19.8)]], M.stucco)
        for p, q in ((a, a + .35), (b - .35, b)):
            w.rect(p, q, 7.45, 17.9, M.stucco, d)
        w.rect(a + .35, b - .35, 7.45, 8.0, M.stucco, d)
        w.rect(a + .35, b - .35, 17.6, 17.9, M.stucco, d)
        for p, q in ((a, a + .3), (a + .3, b - .3), (b - .3, b)):  # points for the shade in the corners
            for y, z in ((17.9, 18.4), (18.4, 19.1), (19.1, 19.8)):
                w.rect(p, q, y, z, M.stucco, d)
        t = [(a + .35, 8.0), (b - .35, 8.0), (b - .35, 17.6), (a + .35, 17.6)]
        rim(B, w, t, [(-.05, d), (-.05, d + .05), (.02, d + .05), (.03, d - .02)], M.stucco, True)
        B.ledge(w, a, b, 17.90, [(0, 0), (.05, .02), (.07, .10), (.15, .15), (.17, .24), (.05, .29), (0, .30)], M.stucco, d)
    painted(B, w, a + .35, b - .35, 8.0, 17.6, TAN, d - .02)
    parapet(B, w, a - .02, b, d)
    with B.paint(COP):
        s = 4 if B.fine else 2
        B.lathe([((.34 + .62 * (1 - i / s) ** 2.4) * math.sqrt(2), 19.84 + .92 * i / s) for i in range(s + 1)] + [(0, 20.8)], M.stucco, 4, w.P(14.3, 0, d - .42), phase=45)


LEDGE = [(-.02, 6.90), (.05, 6.92), (.08, 7.02), (.20, 7.08), (.24, 7.20), (.38, 7.27), (.42, 7.31), (.42, 7.40), (.30, 7.44), (-.04, 7.47)]


def half(B):
    w = Wall(B, (0, 0), (1, 0))
    field(B, w)
    pylon(B, w, 5.70, .65)
    bay(B, w)
    pylon(B, w, 12.40, .80)
    ends(B, w)
    with B.paint(COP):
        B.band([w.P(u, 0, d)[:2] for u, d in ((0, 0), (13.2, 0), (13.2, -.65), (15.3, -.65))], LEDGE, M.stucco, closed=False)


# ------------------------------------------------------------------ at the ground

def tiled(B, w, name, u0, u1, z0, z1, d, W, H, off=0.0):
    """repeats a picture of W x H metres of the sheet `tiles` over a rectangle"""
    B.tint = (1, 1, 1)
    u = u0
    while u < u1 - 1e-4:
        s = min(W, u1 - u)
        z = z0
        while z < z1 - 1e-4:
            h = min(H, z1 - z)
            w.rect(u, u + s, z, z + h, M.tiles, d, cell("tiles", name, (0, s / W), (0, h / H)))
            z += h
        u += s


def dado(B, w, u0, u1, z0, z1, d=0.0, foot=None):
    """blue tiles with a painted row on top; stands .03 out of the wall"""
    t = B.tint
    with B.paint((1, 1, 1), 0):
        e = d + .03
        h = z1 - .15
        # rows are counted down from the top, so the lowest one is cut by the ground
        u = u0
        while u < u1 - 1e-4:
            s = min(1.0, u1 - u)
            z = h
            while z > z0 + 1e-4:
                q = min(.8, z - z0)
                w.rect(u, u + s, z - q, z, M.tiles, e, cell("tiles", "dado", (0, s), (1 - q / .8, 1)))
                z -= q
            u += s
        tiled(B, w, "stars", u0, u1, h, z1, e, 1.2, .15)
        c = [cell("tiles", "dado", (.01, .09), (.01, .11))] * 1
        for f in "LRT":
            q = {"L": [w.P(u0, z0, d), w.P(u0, z0, e), w.P(u0, z1, e), w.P(u0, z1, d)], "R": [w.P(u1, z0, e), w.P(u1, z0, d), w.P(u1, z1, d), w.P(u1, z1, e)],
                 "T": [w.P(u0, z1, e), w.P(u1, z1, e), w.P(u1, z1, d), w.P(u0, z1, d)]}[f]
            B.raw(q, [[0, 1, 2, 3]], c, M.tiles)
    B.tint = t


def vine(B, w, u0, u1, z, d=0.0):
    with B.paint((1, 1, 1), 0):
        tiled(B, w, "vine", u0, u1, z, z + .16, d + .02, 1.2, .16)
    with B.paint(TAN, 0):
        w.slab(u0, u1, z - .02, z, d, d + .03, M.stucco, "FTB")
        w.slab(u0, u1, z + .16, z + .18, d, d + .03, M.stucco, "FTB")


def poster(B, w, c, z0, W, H, k, head, d=0.0, frame=True):
    """a case with a lit poster: rope of tiles round it, dark metal, glass"""
    f = TIN()
    a, b, z1 = c - W / 2, c + W / 2, z0 + H
    with B.paint((1, 1, 1), 0):
        if frame:
            for wl, L in ((Tilt(w, a - .10, z0 - .10, 0), W + .20), (Tilt(w, b + .10, z0, 90), H), (Tilt(w, b + .10, z1 + .10, 180), W + .20), (Tilt(w, a - .10, z1, 270), H)):
                tiled(B, wl, "rope", 0, L, 0, .10, d + .03, 1.2, .10)
            for p in ((a - .10, b + .10, z0 - .10, z1 + .10),):
                q = cell("tiles", "rope", (.0, .01), (.0, .1))
                for P in ([w.P(p[0], p[2], d), w.P(p[0], p[2], d + .03), w.P(p[0], p[3], d + .03), w.P(p[0], p[3], d)], [w.P(p[1], p[2], d + .03), w.P(p[1], p[2], d), w.P(p[1], p[3], d), w.P(p[1], p[3], d + .03)],
                          [w.P(p[0], p[3], d + .03), w.P(p[1], p[3], d + .03), w.P(p[1], p[3], d), w.P(p[0], p[3], d)]):
                    B.raw(P, [[0, 1, 2, 3]], [q], M.tiles)
        P = POST()
    with B.paint(raw("#23211f"), 0):
        t = .045
        for q in ((a, a + t, z0, z1), (b - t, b, z0, z1), (a + t, b - t, z1 - t, z1), (a + t, b - t, z0, z0 + t)):
            w.slab(*q, d, d + .07, f, "FLRTB")
    with B.paint((1, 1, 1), 0):
        hh = (W - .09) * .16 / .90
        ph = min(H - .09 - hh - .06, (W - .20) * 1.04 / .69)
        pw = ph * .69 / 1.04
        w.rect(a + t, b - t, z1 - t - hh, z1 - t, P, d + .02, cell("posters", f"head{head}"))
        zc = (z0 + t + z1 - t - hh) / 2
        w.rect(a + t, b - t, z0 + t, z1 - t - hh, P, d + .015, cell("posters", "head0", (.004, .012), (.6, .7)))
        w.rect(c - pw / 2, c + pw / 2, zc - ph / 2, zc + ph / 2, P, d + .022, cell("posters", f"film{k}"))


def lobby(B):
    """open to the street: ruled floor, two walls of posters, five arches with doors, the booth"""
    zc, D = 5.32, 4.5
    A, C = 5.4, 4.65  # half widths at the front and at the back
    w = Wall(B, (0, 0), (1, 0))
    back = Wall(B, (-C, D), (C, D))
    zb = 2.50
    # floor
    n, m = 10, 5
    F = lambda i, j: ((-A + 2 * A * i / n) * (1 + (C / A - 1) * j / m), D * j / m)
    zf = lambda i, j: (G(-A + 2 * A * i / n) + .015) * (1 - j / m) + zb * j / m
    with B.paint((1, 1, 1), 0):
        q = CELLS["tiles"]["floor"]
        for i in range(n):  # one picture, .96 m, per field
            for j in range(m):
                P = [(*F(a, b), zf(a, b)) for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
                B.raw(P, [[0, 1, 2, 3]], [cell("tiles", "floor")], M.tiles)
        for i in range(n):
            a, b = F(i, 0), F(i + 1, 0)
            B.raw([(a[0], -.12, zf(i, 0) - .02), (b[0], -.12, zf(i + 1, 0) - .02), (b[0], 0, zf(i + 1, 0)), (a[0], 0, zf(i, 0))], [[0, 1, 2, 3]], [cell("tiles", "floor", (0, 1), (0, .12))], M.tiles)
    # ceiling
    with B.paint(CREAM):
        ring = [(-A, -.02), (A, -.02), (C, D), (-C, D)]
        B.flat([ring], zc, M.stucco, up=False)
    sides = [Wall(B, (-A, 0), (-C, D)), back, Wall(B, (C, D), (A, 0))]
    cor = [(0, zc - .36), (.03, zc - .35), (.05, zc - .25), (.13, zc - .21), (.15, zc - .13), (.23, zc - .08), (.27, zc)]
    with B.paint(CREAM):
        B.band([(-A, 0), (-C, D), (C, D), (A, 0)], cor, M.stucco, closed=False)
        if B.fine:
            for s in sides:
                B_ = max(1, int(s.L / .16))
                s.repeat(.1, s.L - .1, B_, .08, zc - .25, zc - .19, .05, .11, M.stucco, "FLRB")
    # side walls
    for k, s in enumerate((sides[0], sides[2])):
        g = [G(-A), G(A)][k]
        lo = min(g, zb) - .1
        with B.paint(MAROON):
            s.rect(0, s.L, lo, zc, M.stucco)
        dado(B, s, 0, s.L, lo, 3.10 if k == 0 else 2.95)
        for i, (c, f, h) in enumerate(((.85, 3, 2), (2.28, 0, 0), (3.71, 1, 1)) if k == 0 else ((.85, 2, 0), (2.28, 3, 2), (3.71, 2, 1))):
            poster(B, s, c, 3.22 if k == 0 else 3.06, .92, 1.42, f, h)
        half_round(B, s, s.L / 2, 4.62, .66 * .82, 1)
    # doors
    with B.paint(MAROON):
        back.rect(0, back.L, 4.455, zc, M.stucco)
    p = back.L / 5
    for i in range(5):
        c = p * (i + .5)
        with B.paint(raw("#1e1512"), 0):
            back.rect(c - p / 2, c - .68, 2.4, 4.5, TIN(), 0)
            back.rect(c + .68, c + p / 2, 2.4, 4.5, TIN(), 0)
        with B.paint((1, 1, 1), 0):
            for q in (-1, 1):
                t = Tilt(back, c + q * .80 + .075, 2.55, 90)
                tiled(B, t, "stars", 0, 1.9, 0, .15, .02, 1.2, .15)
        half_round(B, back, c, 4.52, .67, 0)
        doors(B, back, c, zb, 4.46, 1.36, 3 + i)
    booth(B)
    # lamps
    for x in (-3.35, 0, 3.35):
        with B.paint((1, 1, 1), 0):
            B.sphere((x, .75, zc - .46), .205, GLOBE(), 14 if B.fine else 7, 9 if B.fine else 4)
        with B.paint(GOLD, 0):
            B.lathe([(.03, -.27), (.12, -.26), (.10, -.20), (.05, -.16), (.06, -.10), (.20, -.02), (.21, 0)], IRON(), 10 if B.fine else 5, (x, .75, zc))


def half_round(B, w, c, z, r, k):
    """painted arch over a door, with a raised rim"""
    A = arc(c, z, r, 0, 180, 18 if B.fine else 8)
    q = cell("tiles", f"lunette{k}")
    s = r / .79
    uv = lambda x, y: (q[0][0] + (q[1][0] - q[0][0]) * (.5 + (x - c) / (1.6 * s)), q[0][1] + (q[2][1] - q[0][1]) * min(1, (.02 + (y - z) / s) / .82))
    with B.paint((1, 1, 1), 0):
        shape(B, w, A, M.tiles, .02, uv)
    if B.fine:
        with B.paint(raw("#7b5a2a"), 0):
            rim(B, w, A, [(.0, .02), (0, .06), (-.03, .07), (-.06, .05), (-.06, 0)], TIN())


def doors(B, w, c, z0, z1, W, seed):
    """a pair of wooden doors with panes, brass plates and bars; the lit foyer behind"""
    a, b, d = c - W / 2, c + W / 2, -.14
    r = Rooms(seed * 11, 1.0)
    with B.paint(WOOD, 0):
        w.reveal(a, b, z0, z1, 0, d, TIN(), "LRTB")
    with B.paint((1, 1, 1), 0):
        w.rect(a, b, z0 + .3, z1, rooms_mat(), d, r(w=.75, top=.12))
    q = cell("tiles", "wood")

    def wood(p, s, y, t, e, f="F", up=True):
        with B.paint((1, 1, 1), 0):
            L = max(s - p, t - y) / .9
            wl = Tilt(w, s, y, 90) if t - y > s - p else w
            if wl is w:
                w.rect(p, s, y, t, M.tiles, d + e, cell("tiles", "wood", (0, min(1, L)), (0, min(1, (t - y) / .5))))
            else:
                wl.rect(0, t - y, 0, s - p, M.tiles, d + e, cell("tiles", "wood", (0, min(1, (t - y) / 1.9)), (0, min(1, (s - p) / .5))))
        with B.paint(WOOD, 0):
            w.slab(p, s, y, t, d, d + e, TIN(), "LRTB" if B.fine else "")
    e = .05
    for p, s in ((a, c - .005), (c + .005, b)):
        k = .11
        wood(p, p + k, z0, z1, e)
        wood(s - k, s, z0, z1, e)
        wood(p + k, s - k, z0, z0 + .38, e)
        wood(p + k, s - k, z1 - .13, z1, e)
        wood(p + k, s - k, z0 + .95, z0 + 1.07, e)
        with B.paint(WOOD, 0):
            m = (p + s) / 2
            for x in (m,):
                w.slab(x - .012, x + .012, z0 + .38, z1 - .13, d, d + .035, TIN(), "FLR" if B.fine else "F")
            for z in (z0 + 1.45, z0 + 1.72):
                w.slab(p + k, s - k, z - .012, z + .012, d, d + .035, TIN(), "FTB" if B.fine else "F")
        with B.paint(raw("#b58a3c"), 0):
            w.rect(p + .03, s - .03, z0 + .04, z0 + .26, IRON(), d + e + .004)
            if B.fine:
                x = s - .055 if s < c + .1 else p + .055
                B.tube([w.P(x, z0 + .92, d + e), w.P(x, z0 + .92, d + e + .06), w.P(x, z0 + 1.32, d + e + .06), w.P(x, z0 + 1.32, d + e)], .012, IRON(), 6)


def booth(B):
    """eight sided box office on the axis"""
    cy, r = 1.75, 1.02
    zf = 2.36
    P = [(r * math.cos(math.radians(22.5 + 45 * i)), cy + r * math.sin(math.radians(22.5 + 45 * i))) for i in range(8)]
    rm = Rooms(5, 1.0)
    for i in range(8):
        w = Wall(B, P[i], P[(i + 1) % 8])
        L = w.L
        with B.paint((1, 1, 1), 0):
            w.rect(0, L, zf - .25, 3.44, M.tiles, 0, cell("tiles", "dado", (0, L), (0, 1)))
            w.rect(L / 2 - .31, L / 2 + .31, 2.60, 3.40, M.tiles, .012, cell("tiles", "booth"))
            w.rect(0, L, 3.50, 4.52, rooms_mat(), -.02, rm(w=.8, top=.35, bottom=.95))
        with B.paint(raw("#231713"), 0):
            f = TIN()
            for a, b, z0, z1 in ((0, .05, 3.5, 4.52), (L - .05, L, 3.5, 4.52), (.05, L - .05, 3.5, 3.56), (.05, L - .05, 4.46, 4.52)):
                w.slab(a, b, z0, z1, -.02, .03, f, "FLRTB" if B.fine else "F")
            for u in (L / 3, 2 * L / 3):
                w.slab(u - .010, u + .010, 3.56, 4.46, -.02, .012, f, "FLR" if B.fine else "F")
            for z in (3.86, 4.16):
                w.slab(.05, L - .05, z - .010, z + .010, -.02, .012, f, "FTB" if B.fine else "F")
        if B.fine:
            for x in (0.0, L):
                q = w.P(x, 0, .02)
                with B.paint(raw("#231713"), 0):
                    B.lathe([(.035, 3.5), (.03, 3.6), (.03, 4.42), (.04, 4.52)], TIN(), 6, (q[0], q[1], 0)) if x == 0 else None
    with B.paint(raw("#3a2114"), 0):
        B.band(P, [(-.02, 3.42), (.08, 3.43), (.10, 3.47), (.08, 3.50), (-.04, 3.51)], TIN())
        B.band(P, [(0, 4.50), (.05, 4.53), (.07, 4.60), (.14, 4.63), (.14, 4.68), (.02, 4.72), (-.5, 4.76), (-1.0, 4.77)], TIN())
    if B.fine:
        with B.paint(GOLD, 0):
            for i in range(16):
                a = math.radians(22.5 * i + 11)
                B.lathe([(.05, 0), (.02, .06), (.045, .12), (0, .19)], M.gilt, 5, (1.0 * math.cos(a), cy + 1.0 * math.sin(a), 4.69))
    with B.paint(GOLD, 0):
        B.lathe([(.10, 0), (.05, .05), (.14, .14), (.12, .24), (.03, .30), (0, .38)], M.gilt, 8, (0, cy, 4.76))


def pier(B, w, a, b, s):
    """between lobby and shop: poster case over blue tiles. s = -1 left, 1 right"""
    c = (a + b) / 2
    g = min(G(s * a), G(s * b)) - .12
    top = 3.12 if s < 0 else 2.72
    with B.paint(MAROON):
        w.rect(a, b, g, 6.95, M.stucco)
    dado(B, w, a + .002, b - .002, g, top)
    vine(B, w, a, c - .72, 4.40)
    vine(B, w, c + .72, b, 4.40)
    poster(B, w, c, top + .12, 1.16, 2.02 if s > 0 else 1.74, 0 if s < 0 else 1, 0 if s < 0 else 1)


def flipped(s, a, b):
    """from distances from the axis to u, on the left (s = -1) or right side"""
    return (a, b) if s > 0 else (-b, -a)


def cafe(B, w):
    """the shop on the left: white wooden front, blue awning"""
    a, b = -14.9, -7.6
    g = lambda u: G(u) - .1
    f = TIN()
    WH = raw("#dcdad2")
    # maroon wall round the shop, in front of the end strip too
    A, Z = -12.85, -7.75
    with B.paint(MAROON):
        w.rect(-13.2, Z, 5.12, 6.95, M.stucco)
        w.rect(-13.2, A, g(-13), 5.12, M.stucco)
        w.rect(Z, -7.6, g(-13), 6.95, M.stucco)
    d = -.18
    with B.paint(WH, 0):
        w.reveal(A, Z, g(-8), 5.12, 0, d, f, "LRT")
    # door on the left, then a long window
    e = -11.75
    zs = G(-10) + .75
    with B.paint((1, 1, 1), 0):
        r = Rooms(21, 1.0)
        n = 3
        for i in range(n):
            p, q = e + .1 + (Z - e - .1) * i / n, e + .1 + (Z - e - .1) * (i + 1) / n
            Store("blue", (e + Z) / 2, 2.8).panes(B, w, p, q, zs, 5.12, d - .06)
        Store("blue", (e + Z) / 2, 2.8).panes(B, w, A, e, G(-12.6) + .05, 5.12, d - .5)
    dado(B, w, e, Z, g(-8), zs - .12, d)
    with B.paint(WH, 0):
        w.slab(e, Z, zs - .12, zs, d - .06, .06, f)
        w.slab(e, e + .12, g(e), 5.12, d - .5, 0, f, "FLR")
        w.slab(A, A + .10, g(A), 5.12, d - .5, 0, f, "FLR")
        w.slab(Z - .10, Z, zs, 5.12, d, 0, f, "FL")
        for z in (4.42, 5.02):
            w.slab(e, Z, z, z + .10, d - .06, d + .06, f)
        n = 6
        for i in range(1, n):
            u = e + .12 + (Z - e - .22) * i / n
            w.slab(u - .035, u + .035, zs, 5.02, d - .06, d + .048, f, "FLR")
        for i in range(24 if B.fine else 0):
            u = e + .12 + (Z - e - .22) * (i + .5) / 24
            w.slab(u - .012, u + .012, 4.52, 5.02, d - .06, d + .02, f, "FLR")
        w.slab(e, Z, 3.92, 3.97, d - .06, d + .04, f, "FTB")
        # door leaf half open
        w.slab(A + .1, e, 4.55, 4.65, d - .5, d - .42, f, "FTB")
        w.slab(A + .1, e, 5.02, 5.12, d - .5, d - .42, f, "FTB")
    with B.paint(raw("#8d8779"), 0):
        P = [w.P(A, G(A) + .03, 0), w.P(e, G(e) + .03, 0), w.P(e, G(-12.6) + .05, d - .5), w.P(A, G(-12.6) + .05, d - .5)]
        B.raw(P, [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], DARK())
    awning(B, w, -14.75, -7.62, 6.72, 5.62, 1.15, "coffee", raw("#1c4f9c"), False)


def nails(B, w):
    """the shop on the right: dark metal front, round black awning"""
    a, b = 7.6, 13.2
    f = TIN()
    g = lambda u: G(u) - .1
    with B.paint(MAROON):
        w.rect(a, b, 5.05, 6.95, M.stucco)
        w.rect(a, a + .15, g(b), 5.05, M.stucco)
        w.rect(b - .35, b, g(b), 5.05, M.stucco)
    d = -.16
    A, Z = a + .15, b - .35
    MT = raw("#8f8d88")
    zs = G(8) + .62
    r = Rooms(33, 1.0)
    with B.paint(MT, 0):
        w.reveal(A, Z, g(b), 5.05, 0, d, f, "LRT")
    x0, x1 = 10.15, 11.15
    dado(B, w, A, x0, g(b), zs - .08, d)
    dado(B, w, x1, Z, g(b), zs - .20, d)
    with B.paint((1, 1, 1), 0):
        for p, q in ((A, (A + x0) / 2), ((A + x0) / 2, x0), (x1, (x1 + Z) / 2), ((x1 + Z) / 2, Z)):
            Store("grey", (A + Z) / 2, 1.65).panes(B, w, p, q, zs - .1, 5.05, d - .04)
        Store("grey", (A + Z) / 2, 1.65).panes(B, w, x0, x1, G(10.6) + .02, 5.05, d - .7)
    with B.paint(MT, 0):
        for u in (A, x0 - .07, x1, Z - .07, (A + x0) / 2 - .03, (x1 + Z) / 2 - .03):
            w.slab(u, u + .07, zs - .1, 5.05, d - .04, d + .062, f, "FLR")
        for p, q, s in ((A, x0, zs), (x1, Z, zs - .12)):
            w.slab(p, q, s - .08, s, d - .04, d + .07, f)
            w.slab(p, q, 4.30, 4.36, d - .04, d + .05, f, "FTB")
            w.slab(p, q, 4.98, 5.05, d - .04, d + .05, f, "FB")
        w.slab(x0, x1, 4.40, 4.47, d - .7, d + .05, f, "FTB")
        for u, k in ((x0, 1), (x1, 0)):  # the deep sides of the entrance
            q = [w.P(u, g(b), d), w.P(u, g(b), d - .7), w.P(u, 5.05, d - .7), w.P(u, 5.05, d)]
            B.raw(q if k else q[::-1], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], f)
        w.reveal(x0, x1, g(b), 5.05, d, d - .7, f, "T")
        t = d - .66
        for p, q, y, z in ((x0, x0 + .09, G(10.6), 4.4), (x1 - .09, x1, G(10.6), 4.4), (x0 + .09, x1 - .09, G(10.6) + .02, G(10.6) + .28), (x0 + .09, x1 - .09, 4.30, 4.4), (x0 + .09, x1 - .09, G(10.6) + 1.0, G(10.6) + 1.08)):
            w.slab(p, q, y, z, d - .7, t, f)
    with B.paint(raw("#77736a"), 0):
        B.raw([w.P(x0, G(x0) + .02, 0), w.P(x1, G(x1) + .02, 0), w.P(x1, G(10.6) + .03, d - .7), w.P(x0, G(10.6) + .03, d - .7)], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], DARK())
    awning(B, w, 7.62, 13.35, 6.62, 5.30, 1.05, "nails", raw("#141416"), True)


def awning(B, w, a, b, z1, z0, out, text, tint, round_):
    """cloth over a frame; the name stands on a printed strip"""
    n = 7 if round_ and B.fine else 3 if round_ else 1
    pr = [(out * math.sin(math.pi / 2 * i / n), z0 + .24 + (z1 - z0 - .24) * math.cos(math.pi / 2 * i / n)) for i in range(n + 1)] if round_ else [(.02, z1), (out, z0 + .26)]
    pr += [(out, z0)]
    c = CLOTH()
    m = max(2, round((b - a) / .9)) if B.fine else 1
    with B.paint(tint, .05):
        for j in range(m):
            p, q = a + (b - a) * j / m, a + (b - a) * (j + 1) / m
            for (d0, y0), (d1, y1) in zip(pr, pr[1:]):
                B.raw([w.P(p, y1, d1), w.P(q, y1, d1), w.P(q, y0, d0), w.P(p, y0, d0)], [[0, 1, 2, 3]], [[(p, y1), (q, y1), (q, y0), (p, y0)]], c)
        for u, k in ((a, 0), (b, 1)):
            P = [w.P(u, z0 + .24, 0)] + [w.P(u, y, d) for d, y in pr[::-1][1:]] + ([w.P(u, z1, 0)] if not round_ else [])
            B.raw(P if k else P[::-1], [list(range(len(P)))], [[(0, 0)] * len(P)], c)
    L = b - a - .5
    H = L * .097 / 2.6
    with B.paint((1, 1, 1), 0):
        P = sheet_mat("lm_castro_posters_glow", 1.0, emissive=True, base="castro_posters", strength=3.0)
        uv = cell("posters", text)
        if round_:
            w.rect(a + .25, b - .25, z0 + .01, z0 + .01 + H, P, out + .006, uv)
        else:
            (d0, y0), (d1, y1) = pr[0], pr[1]
            k0, k1 = .22, .22 + 1.5 * H / math.hypot(d1 - d0, y1 - y0)
            at = lambda k: (d1 + (d0 - d1) * k + .008, y1 + (y0 - y1) * k + .008)
            (da, ya), (db, yb) = at(k0), at(k1)
            B.raw([w.P(a + .25, ya, da), w.P(b - .25, ya, da), w.P(b - .25, yb, db), w.P(a + .25, yb, db)], [[0, 1, 2, 3]], [uv], P)
    if B.fine:
        with B.paint(raw("#6d6d6a"), 0):
            for u in (a + .04, (a + b) / 2, b - .04):
                B.tube([w.P(u, z0 + .24, .02), w.P(u, z0 + .24, out - .02), w.P(u, z0 + .02, out - .02)], .012, IRON(), 5)


def ground(B):
    w = Wall(B, (0, 0), (1, 0))
    with B.paint(MAROON):
        w.rect(-5.4, 5.4, 5.30, 6.95, M.stucco)
    pier(B, w, 5.4, 7.6, 1)
    with B.put(flip=False):
        c = [-7.6, -5.4]
        g = G(-5.4) - .12
        with B.paint(MAROON):
            w.rect(*c, g, 6.95, M.stucco)
        dado(B, w, -7.598, -5.402, g, 3.12)
        vine(B, w, -7.6, -7.22, 4.40)
        vine(B, w, -5.78, -5.4, 4.40)
        poster(B, w, -6.5, 3.24, 1.16, 1.74, 0, 0)
    cafe(B, w)
    nails(B, w)
    # set back ends
    for s in (-1, 1):
        a, b = flipped(s, 13.2, 15.3)
        lo = min(G(a), G(b)) - .15
        with B.paint(MAROON):
            w.rect(a, b, lo, 6.95, M.stucco, -.65)
            u = s * 13.2
            q = [w.P(u, lo, 0), w.P(u, lo, -.65), w.P(u, 6.95, -.65), w.P(u, 6.95, 0)]
            B.raw(q if s > 0 else q[::-1], [[0, 1, 2, 3]], [[(0, lo), (.65, lo), (.65, 6.95), (0, 6.95)]], M.stucco)
        dado(B, w, a, b, lo, max(G(a), G(b)) + .55, -.65)
        vine(B, w, a, b, 4.40, -.65)
        poster(B, w, s * 14.25, (3.6 if s < 0 else 2.3), .86, 1.30, 3, 2, -.65, frame=False)


# ------------------------------------------------------------------ neon letters


def glyph(ch, w, h):
    """middle lines of the wide letters of the sign"""
    r = .30 * min(w, h)
    c = lambda p: corner([(x * w, y * h) for x, y in p], r)
    return {"C": [c([(1, .70), (1, 1), (0, 1), (0, 0), (1, 0), (1, .30)])],
            "A": [c([(0, -.0), (0, 1), (1, 1), (1, -.0)]), [(0, .42 * h), (w, .42 * h)]],
            "S": [c([(1, .74), (1, 1), (0, 1), (0, .52), (1, .52), (1, 0), (0, 0), (0, .26)])],
            "T": [[(-.06 * w, h), (1.06 * w, h)], [(w / 2, h), (w / 2, 0)]],
            "R": [c([(0, 0), (0, 1), (1, 1), (1, .46), (0, .46)]), [(.52 * w, .46 * h), (w, 0)]],
            "O": [c([(.5, 1), (0, 1), (0, 0), (1, 0), (1, 1), (.5, 1)])]}[ch]


def neon_letter(B, w, ch, x, z, W, H, st, d, r=.013):
    """a plate and two tubes that follow the letter; (x, z) = lower left corner of the whole letter"""
    L = [[(x + st / 2 + p[0], z + st / 2 + p[1]) for p in q] for q in glyph(ch, W - st, H - st)]
    ends = 1  # flat ends go on by half a stroke where the letter stands on the line
    g = unary_union([LineString(q).buffer(st / 2, cap_style="square" if ch in "ATR" and i == 0 or ch == "T" else "flat", join_style="round", quad_segs=3) for i, q in enumerate(L)])
    with B.paint(raw("#e9e4da"), 0):
        solid(B, w, g, d, d + .045, TIN(), TIN())
    with B.paint((1, 1, 1), 0):
        for q in L:
            for o in (st * .21, -st * .21):
                c = LineString(q).offset_curve(o, join_style="round", quad_segs=2)
                c = c.simplify(.006 if B.fine else .03)
                for k in getattr(c, "geoms", [c]):
                    if len(k.coords) > 1:
                        tube(B, w, list(k.coords), WHITE_(), r, d + .075)


# ------------------------------------------------------------------ marquee

def bulbs(B, rows, z):
    b = BULB()
    with B.paint((1, 1, 1), 0):
        for x, y in rows:
            if B.fine:
                B.lathe([(.012, z - .060), (.030, z - .040), (.030, z - .018), (.016, z)], b, 5, (x, y, 0), cap0=True)
            else:
                B.raw([(x - .03, y - .03, z - .04), (x - .03, y + .03, z - .04), (x + .03, y + .03, z - .04), (x + .03, y - .03, z - .04)], [[0, 1, 2, 3]], [[(0, 0)] * 4], b)


def marquee(B):
    z0, zb, zr, zt = 5.35, 5.83, 6.78, 6.80
    Q = [(-6.5, -.02), (-4.6, -3.8), (4.6, -3.8), (6.5, -.02)]
    SG, f = SIGN(), TIN()
    RED, GO, BL, DR = (raw(COLS[k]) for k in ("red", "gold", "blue", "red"))
    faces = [(Wall(B, Q[0], Q[1]), "side", "read_l"), (Wall(B, Q[1], Q[2]), "head", "read"), (Wall(B, Q[2], Q[3]), "side", "read_r")]
    one = (1, 1, 1)
    for w, head, read in faces:
        L = w.L
        front = head == "head"
        with B.paint(one, 0):
            n = 2 if front else 1
            for i in range(n):
                w.rect(L * i / n, L * (i + 1) / n, z0, zb, SG, .05, cell("sign", "band", (0, 1 if front else L / 4.6)))
            w.rect(0, L, zb, zr, SG, -.03, cell("sign", read))
        with B.paint(GO, 0):
            w.slab(0, L, zb - .03, zb + .035, -.03, .09, f, "FTB")
            w.slab(0, L, zr - .035, zr + .035, -.03, .09, f, "FTB")
            w.slab(0, L, z0 - .03, z0 + .02, -.05, .08, f, "FTB")
        # header, cut along its painted edge
        if front:
            c = L / 2
            E = [(c + q * u, z) for q in (1,) for u, z in ()]
            k = 9
            zz = [(1.86 + 2.74 * i / (2 * k), .80 + (.17 if i % 2 else .02)) for i in range(2 * k + 1)][::-1]
            mid = [(1.80, .86), (1.62, .92), (1.25, 1.02), (.98, 1.20), (.60, 1.31), (.24, 1.54), (0, 1.61)]
            hr = zz + mid
            top = [(c + a, b) for a, b in hr] + [(c - a, b) for a, b in hr[::-1][1:]]
            H = 1.62
        else:
            k = 7
            top = [(L - L * i / (2 * k), .34 + (.60 if i % 2 else .0)) for i in range(2 * k + 1)]
            H = 1.02
        out = [(0, 0), (L, 0)] + top
        q = cell("sign", head)
        uv = lambda x, z: (q[0][0] + (q[1][0] - q[0][0]) * x / L, q[0][1] + (q[2][1] - q[0][1]) * (z - zr) / H)
        ring = [(x, zr + y) for x, y in out]
        with B.paint(one, 0):
            shape(B, w, ring, SG, .05, uv)
        with B.paint(raw("#7c1418"), 0):
            shape(B, Tilt2(w), [(L - x, z) for x, z in ring][::-1], f, .05)
            for (a, za), (b, zb_) in zip(ring[1:], ring[2:] + ring[:1]):
                B.quad(w.P(a, za, .05), w.P(a, za, -.05), w.P(b, zb_, -.05), w.P(b, zb_, .05), f)
        # tubes
        with B.paint(one, 0):
            e = .085
            R_, B_, W_ = RED_(), BLUE_(), WHITE_()
            up = lambda dz, pts: [(x, zr + y + dz) for x, y in pts]
            tube(B, w, up(-.045, top), R_, d=e)
            tube(B, w, up(-.105, top), R_, d=e)
            if front:
                tube(B, w, [(0, zr + .10), (L, zr + .10)], B_, d=e)
                for s in (-1, 1):
                    for i in range(5):
                        x, z = c + s * (2.10 + i * .52), zr + .52
                        for r in (.215, .13):
                            tube(B, w, [(x - r, z), (x, z - r * 1.1), (x + r, z), (x, z + r * 1.1)], R_ if r > .2 else B_, d=e, closed=True)
                    m = 16 if B.fine else 7
                    for x, z, r, a0, dr in ((c + s * 1.62, .70, .19, 90, -s), (c + s * .95, 1.02, .17, 270, s)):
                        tube(B, w, [(x + r * (1 - .8 * i / m) * math.cos(math.radians(a0 + dr * 500 * i / m)), zr + z + r * (1 - .8 * i / m) * math.sin(math.radians(a0 + dr * 500 * i / m))) for i in range(m + 1)], R_, d=e)
                    tube(B, w, [(c + s * u, zr + z) for u, z in ((1.30, .25), (1.46, .30), (1.38, .50), (1.48, .72), (1.30, .78), (1.20, .52))], B_, d=e, closed=True)
                word, W1, H1 = "CASTRO", .335, .44
                g = .075
                x = c - (6 * W1 + 5 * g) / 2
                for ch in word:
                    neon_letter(B, w, ch, x, zr + .28, W1, H1, .125, .05, .010)
                    x += W1 + g
            else:
                s = L / 7
                for i in range(7):
                    tube(B, w, [(s * i + .03, zr + .10), (s * (i + .25), zr + .46), (s * (i + .38), zr + .32), (s * (i + .5), zr + .54), (s * (i + .62), zr + .32), (s * (i + .75), zr + .46), (s * (i + 1) - .03, zr + .10)], B_, d=e)
    # posts
    for x, y, a in ((-4.6, -3.8, -31), (4.6, -3.8, 31), (-6.5, -.10, -62), (6.5, -.10, 62)):
        with B.put(x, y, a):
            w = Wall(B, (-.21, -.10), (.21, -.10))
            with B.paint(one, 0):
                w.rect(0, .42, z0 - .04, z0 + 2.31, SG, .06, cell("sign", "post"))
            with B.paint(RED, 0):
                w.slab(0, .42, z0 - .04, z0 + 2.31, -.2, .06, f, "LRTB")
                shape(B, w, [(.02, z0 + 2.31), (.40, z0 + 2.31), (.33, z0 + 2.46), (.21, z0 + 2.76), (.09, z0 + 2.46)], f, .05)
                shape(B, Tilt2(w), [(.42 - u, z) for u, z in [(.02, z0 + 2.31), (.40, z0 + 2.31), (.33, z0 + 2.46), (.21, z0 + 2.76), (.09, z0 + 2.46)]][::-1], f, -.02)
            with B.paint(one, 0):
                e = .09
                for o, m_ in ((.035, RED_()), (.075, RED_())):
                    tube(B, w, [(o, z0 + .40), (o, z0 + 2.30), (.21, z0 + 2.70 - o), (.42 - o, z0 + 2.30), (.42 - o, z0 + .40)], m_, d=e)
                n = 18 if B.fine else 8
                tube(B, w, [(.21 + .165 * (1 - .85 * i / n) * math.cos(math.radians(90 + 620 * i / n)), z0 + .17 + .165 * (1 - .85 * i / n) * math.sin(math.radians(90 + 620 * i / n))) for i in range(n + 1)], RED_(), d=e)
    # underside, bulbs in rows towards the street, roof
    with B.paint(CREAM, 0):
        B.flat([[(Q[0][0], .0), (Q[1][0] + .02, Q[1][1] + .03), (Q[2][0] - .02, Q[2][1] + .03), (Q[3][0], 0)]], z0, M.stucco, up=False)
    pts = []
    for i in range(34):
        x = -5.6 + 11.2 * i / 33
        for j in range(8):
            y = -3.55 + j * .28 + (.14 if i % 2 else 0)
            if abs(x) < 4.45 + (3.8 + y) * .5:
                pts.append((x, y))
    bulbs(B, pts, z0)
    with B.paint(raw("#5a5148"), 0):
        B.flat([Q], zt - .05, DARK())
    with B.paint(raw("#4b4742"), 0):  # rods up to the wall
        for x in (-4.4, 4.4):
            B.tube([(x, -3.3, 6.8), (x * 1.02, 0, 11.6)], .018, IRON(), 5)



# ------------------------------------------------------------------ the upright sign

def blade(B):
    x0, x1, y0, y1, z0, z1 = -6.70, -6.10, -2.70, -.50, 9.70, 21.80
    SG, f = SIGN(), TIN()
    O = [(0, .72), (.38, 0), (1.82, 0), (2.2, .72), (2.2, 11.25), (1.86, 11.80), (1.40, 11.86), (1.1, 12.1), (.80, 11.86), (.34, 11.80), (0, 11.25)]
    q = CELLS["sign"]["blade"]
    uv = lambda u, z: (q[0] + (q[2] - q[0]) * (z / 12.1), q[1] + (q[3] - q[1]) * (1 - u / 2.2))
    GO = raw("#cf9a48")
    one = (1, 1, 1)
    for w in (Wall(B, (x1, y0), (x1, y1)), Wall(B, (x0, y1), (x0, y0))):
        with B.paint(one, 0):
            shape(B, w, [(u, z0 + z) for u, z in O], SG, 0, lambda u, z: uv(u, z - z0))
        with B.paint(GO, 0):
            for (a, za), (b, zb) in zip(O, O[1:] + O[:1]):  # raised rim
                pass
            rim(B, w, [(u, z0 + z) for u, z in O], [(0, 0), (0, .05), (.07, .05), (.07, 0)], f, True)
        H = 1.30
        for i, ch in enumerate("CASTRO"):
            neon_letter(B, w, ch, .46, z0 + 9.62 - i * 1.62, 1.28, H, .29, .0, .015)
        with B.paint(one, 0):
            e = .07
            ins = lambda k: [(1.1 + (u - 1.1) * (1 - k / 1.1), z0 + 6.05 + (z - 6.05) * (1 - k / 6.05)) for u, z in O]
            tube(B, w, ins(.10), BLUE_(), .015, e, True)
            tube(B, w, ins(.17), RED_(), .015, e, True)
            m = 18 if B.fine else 7
            for s in (-1, 1):
                for z, k in ((11.02, 1), (.98, -1)):
                    a = Polygon([(u, z_) for u, z_ in O])
                    tube(B, w, [(1.1 + s * .60 + .21 * (1 - .8 * i / m) * math.cos(math.radians(90 * k + s * k * 560 * i / m)), z0 + z + .21 * (1 - .8 * i / m) * math.sin(math.radians(90 * k + s * k * 560 * i / m))) for i in range(m + 1)], BLUE_(), .014, e)
            tube(B, w, [(1.1, z0 + .42), (1.34, z0 + .68), (1.1, z0 + .94), (.86, z0 + .68)], RED_(), .014, e, True)
            tube(B, w, [(1.1, z0 + 11.50), (1.36, z0 + 11.25), (1.27, z0 + 10.94), (1.1, z0 + 10.82), (.93, z0 + 10.94), (.84, z0 + 11.25)], BLUE_(), .014, e, True)
    # the narrow sides, in sheets of tin with joints
    with B.paint(GO, .04):
        P = [((y0 + u), z0 + z) for u, z in O]
        for (a, za), (b, zb) in zip(P, P[1:] + P[:1]):
            L = abs(zb - za)
            n = max(1, round(L / 1.55))
            for i in range(n):
                g = .012 if n > 1 and B.fine else 0
                p, r = i / n, (i + 1) / n
                ya, yb, zc, zd = a + (b - a) * p, a + (b - a) * r, za + (zb - za) * p, za + (zb - za) * r
                B.quad((x1, ya, zc), (x0, ya, zc), (x0, yb, zd), (x1, yb, zd), f)
                if g and abs(a - y0) < .01 and abs(b - y0) < .01:
                    for zj in (zc,):
                        B.box(((x0 + x1) / 2, y0 - .008, zj), (x1 - x0 + .02, .02, .05), f, faces="xXyzZ")
    # brackets and stays
    with B.paint(raw("#6b6257"), 0):
        i = IRON()
        for z in (10.9, 13.9, 16.9, 20.4):
            B.box((-6.4, -.24, z), (.10, .52, .10), i, faces="xXzZ")
        for z, t in ((21.2, 19.0), (17.6, 16.9), (14.0, 13.6), (11.0, 11.6)):
            for x, e in ((x0, -10.6), (x1, -2.6)):
                if B.fine or z > 20:
                    B.tube([(x, y0 + .15, z), (e, 0, t if e < -7 else t + .8)], .008 if B.fine else .014, i, 3)
        if B.fine:
            for z in (10.4, 12.9, 15.4, 17.9, 20.6):  # rungs for the men who change the tubes
                B.tube([(x0 - .02, y0 - .02, z), (x0 - .24, y0 - .20, z + .03)], .010, i, 4)
                B.tube([(x1 + .02, y0 - .02, z), (x1 + .24, y0 - .20, z + .03)], .010, i, 4)


# ------------------------------------------------------------------ the house behind

def weathered(B, w, u0, u1, z0, z1, tint, seed, pipes=(), ghost=None, skip=()):
    """a bare side wall as it is after a hundred years: the pour lines of its concrete, patches of newer stucco in other creams, downpipes with
    their rainheads and the streaks under them, an old painted sign painted over (`ghost`: (u, z, letter height), its letters still show)"""
    if not B.fine:
        return
    r = random.Random(seed)
    L = u1 - u0
    free = lambda a, b: all(b < s0 or a > s1 for s0, s1 in skip)
    with B.paint(tint, 0):
        z = z0 + 1.35
        while z < z1 - 1.2:                                      # the lifts of the pour, a hair proud where the forms met
            w.slab(u0, u1, z - .012, z + .012, 0.0, .008, M.stucco, "FTB")
            z += 1.35
    for _ in range(int(L * (z1 - z0) / 14)):                     # patches of newer stucco
        a, h = r.uniform(.6, 2.8), r.uniform(.4, 1.9)
        u, zz = r.uniform(u0, u1 - a), r.uniform(z0 + 1.0, z1 - h - .4)
        if not free(u, u + a):
            continue
        k = r.choice((.9, .94, 1.05, 1.08))
        with B.paint(tuple(c * k * r.uniform(.98, 1.02) for c in tint), 0):
            w.rect(u, u + a, zz, zz + h, M.stucco, r.uniform(.004, .009))
    if ghost:                                                    # the old sign under a coat of paint, a little whiter than the wall
        gu, gz, H = ghost
        n, st = 6, H * .16
        Wl = H * .78
        gw = n * Wl + (n - 1) * H * .3
        with B.paint(tuple(c * 1.06 for c in tint), 0):
            w.rect(gu - .6, gu + gw + .6, gz - .5, gz + H + .5, M.stucco, .003)
        g = unary_union([LineString([(gu + i * (Wl + H * .3) + st / 2 + x, gz + st / 2 + y) for x, y in q]).buffer(st / 2, cap_style="flat", join_style="round", quad_segs=2)
                         for i, ch in enumerate("CASTRO") for q in glyph(ch, Wl - st, H - st)])
        with B.paint(tuple(c * .955 for c in tint), 0):
            solid(B, w, g, .003, .0045, M.stucco, M.stucco)
    for u in pipes:                                              # downpipes: a rainhead under the parapet, brackets every two metres
        top = z1 - .7
        with B.paint(raw("#8d897f"), .04):
            w.slab(u - .22, u + .22, top - .5, top, .02, .3, M.metal, "FLRTB")
            w.slab(u - .055, u + .055, z0, top - .5, .1, .21, M.metal, "FLR")
            for zz in np.arange(z0 + 1.0, top - .6, 2.0):
                w.slab(u - .09, u + .09, zz, zz + .05, 0.0, .23, M.metal, "FTB")
        hh = r.uniform(3.0, 6.5)                                 # what the overflow has left on the wall under it
        with B.paint(tint, 0):
            w.rect(u - .45, u + .45, top - hh, top, M.stucco_rain, .002, [(u - .45, 0.0), (u + .45, 0.0), (u + .45, 3.2), (u - .45, 3.2)])
    with B.paint(tint, 0):                                       # streaks from the parapet's cap, here and there
        for _ in range(int(L / 5)):
            a = r.uniform(.4, 1.2)
            u = r.uniform(u0, u1 - a)
            hh = r.uniform(1.6, 4.5)
            if free(u, u + a):
                w.rect(u, u + a, z1 - hh, z1 - .05, M.stucco_rain, .0015, [(u, 0.0), (u + a, 0.0), (u + a, 3.2), (u, 3.2)])


def house(B, F=None):
    """side walls, the hall with its low arched roof; F: the hull's material"""
    st = F or M.stucco
    p = (lambda t: B.paint(t)) if not F else (lambda t: B.paint((1, 1, 1)))
    SIDE = col("#cdbf9f")
    y = lambda v: V0 - v  # v of the site to the depth behind the front
    a, b = -15.3, 15.3
    with p(SIDE):
        for x, e in ((a, 0), (b, 1)):
            P = [(x, .65), (x, y(7.2))]
            w = Wall(B, *(P[::-1] if not e else P))
            if F:
                w.rect(0, w.L, -.3, 19.8, st)
            else:
                painted(B, w, 0, w.L, .8, 19.8, SIDE)
                weathered(B, w, 0, w.L, .8, 19.5, SIDE, 31 + e, pipes=(w.L - .5,) if e else (.5,))
        w = Wall(B, (b, y(7.2)), (a, y(7.2)))
        w.rect(0, w.L, -.3, 19.8, st)
    if not F:
        with p(COP):
            for x, e in ((a, 0), (b, 1)):
                P = [(x, .65), (x, y(7.2))]
                w = Wall(B, *(P[::-1] if not e else P))
                w.slab(0, w.L, 19.55, 19.86, -.35, .08, st)
    r = F or M.roof
    with p(raw("#8a857a") if not F else (1, 1, 1)):
        B.flat([[(a, .2), (b, .2), (b, y(7.2)), (a, y(7.2))][::1]], 18.75, r)
        for x0, x1 in ((a, b),):
            pass
    # hall
    a, b = -12.6, 14.8
    f, e = y(7.2), y(-22.6)
    with p(SIDE):
        for q in (Wall(B, (b, f), (b, e)), Wall(B, (b, e), (a, e)), Wall(B, (a, e), (a, f))):
            if F:
                q.rect(0, q.L, -.3, 17.2, st)
                continue
            painted(B, q, 0, q.L, .4, 17.2, SIDE)
            n = round(q.L / 4.8)
            side = q.n.x > .5 and abs(q.a.x - b) < .01            # the long wall to the south, seen over the lower house next door
            pil = [(q.L * i / n - .35, q.L * i / n + .35) for i in range(n + 1)]
            weathered(B, q, 0, q.L, .4, 16.9, SIDE, 37 + int(q.L), pipes=(q.L * 2 / n + .55, q.L * 5 / n + .55) if q.L > 20 else (),
                      ghost=(q.L * .5 - 7.4, 10.6, 2.4) if side else None, skip=pil)
            for i in range(n + 1):
                u = min(q.L - .3, max(.3, q.L * i / n))
                q.slab(u - .3, u + .3, .4, 16.6, 0, .25, st, "FLRT")
            q.slab(0, q.L, 16.9, 17.25, -.2, .2, st)
    n = 10 if B.fine and not F else 6
    c, h = (a + b) / 2, (b - a) / 2
    R = (h * h + 2.6 ** 2) / 5.2
    A = [(c + h * (1 - 2 * i / n), 17.2 - (R - 2.6) + math.sqrt(R * R - (h * (1 - 2 * i / n)) ** 2)) for i in range(n + 1)]
    with p(raw("#6d6a64")):
        V = [(x, f, z) for x, z in A] + [(x, e, z) for x, z in A]
        B.raw(V, [[i, i + 1, i + n + 2, i + n + 1][::-1] for i in range(n)], [[(i, 0), (i + 1, 0), (i + 1, 9), (i, 9)][::-1] for i in range(n)], r)
    with p(SIDE):
        for y_, s in ((e, 1), (f, 0)):
            P = [(x, y_, z) for x, z in A]
            P = P[::-1] if s else P
            B.raw(P, [list(range(len(P)))], [[(q[0], q[2]) for q in P]], st)
    if not F and B.fine:
        with p(raw("#9a968c")):
            for x, yy, s in ((-8, 6, 1.6), (6.5, 9, 2.2), (9.5, 4.5, 1.2)):
                B.box((x, yy, 18.75 + s * .35), (s, s * .8, s * .7), IRON(), faces="xXyYZ")


def build(B):
    n = len(B.f)

    def note(k):
        nonlocal n
        log(k, sum(len(f) - 2 for f in B.f[n:]))
        n = len(B.f)
    with B.put(U0, -V0):
        for f in (False, True):
            with B.put(flip=f):
                half(B)
        note("halves")
        middle(B, Wall(B, (0, 0), (1, 0)))
        ground(B)
        note("ground")
        lobby(B)
        note("lobby")
        marquee(B)
        note("marquee")
        blade(B)
        note("blade")
        house(B)
        note("house")


def far(B):
    F = far_mat()
    with B.put(U0, -V0):
        w = Wall(B, (0, 0), (1, 0))
        t = [p for i, p in enumerate(TOP) if i % 3 == 0 or i == len(TOP) - 1]
        shape(B, w, [(-13.2, -.3), (13.2, -.3), (13.2, 19.8)] + t[::-1] + [(-a, b) for a, b in t[1:]] + [(-13.2, 19.8)], F)
        with B.put(0, 1.7, 180):
            shape(B, w, [(-4.9, 18.7), (4.9, 18.7)] + t[::-1] + [(-a, b) for a, b in t[1:]], F)
        P = [(a, b) for a, b in t] 
        P = [(-a, b) for a, b in t[::-1]] + t[1:]
        for (a, za), (b, zb) in zip(P, P[1:]):
            B.quad((a, 0, za), (b, 0, zb), (b, 1.7, zb), (a, 1.7, za), F)
        for s in (-1, 1):
            a, b = flipped(s, 13.2, 15.3)
            w.rect(a, b, -.3, 19.8, F, -.65)
            q = [w.P(s * 13.2, -.3, 0), w.P(s * 13.2, -.3, -.65), w.P(s * 13.2, 19.8, -.65), w.P(s * 13.2, 19.8, 0)]
            B.quad(*(q if s > 0 else q[::-1]), F)
            for c, h in ((5.7, .7), (12.4, .85)):
                B.lathe([(h * 1.41, 19.8), (.4, 20.9)], F, 4, (s * c, .42, 0), phase=45, cap1=True)
                w.slab(s * c - h, s * c + h, 7.4, 19.8, 0, .25, F, "FLRT")
        w.slab(-13.2, 13.2, 6.95, 7.45, 0, .35, F, "FLRTB")
        Q = [(-6.5, 0), (-4.6, -3.8), (4.6, -3.8), (6.5, 0)]
        B.walls(Q, 5.35, 7.75, F, closed=False)
        B.flat([Q], 7.75, F)
        B.flat([Q], 5.35, F, up=False)
        B.box((-6.4, -1.6, 15.75), (.6, 2.2, 12.1), F, faces="xXyYzZ")
        house(B, F)


def night():
    """what lights the front after dark: lamps in the lobby and under the marquee, neon of sign and marquee, two floodlights on its roof"""
    X = U0 - 6.4
    L = [dict(at=(U0, -V0 + 2.1, 5.24), to=(U0, -V0 + 2.1, 0), area=(8.0, 3.2), lm=17000, color="#ffcf98"),
         dict(at=(U0, -V0 - 2.0, 5.26), to=(U0, -V0 - 2.0, 0), area=(9.0, 2.6), lm=9000, color="#ffc78a"),
         dict(at=(U0, -V0 - 1.9, 8.0), to=(U0, -V0 - 1.9, 20), area=(8.6, 2.0), lm=1700, color="#ff7a48")]
    for s, c, lm in ((1, "#ff2e1c", 2600), (-1, "#ff2e1c", 2600), (1, "#4468ff", 1700), (-1, "#4468ff", 1700)):
        x, y = X + s * .42, -V0 - (1.9 if c[1] == "f" else 1.2)
        L.append(dict(at=(x, y, 15.6), to=(x + s, y, 15.6), area=(.25, 10.8), lm=lm, color=c))
    for s in (-1, 1):
        L.append(dict(at=(U0 + s * 4.2, -V0 - 3.2, 8.1), to=(U0 + s * .8, -V0, 16.5), cd=3000, cone=120, blend=1.0, color="#ffe2b8"))
    # the boards with the programme (250 cd/m2) and the red tubes over them, front and sides: they light the pavement and half of the street
    for (x, y), (nx, ny), w, k in (((0, -3.86), (0, -1), 9.0, 1.0), ((-5.65, -2.0), (-.893, -.45), 4.0, .45), ((5.65, -2.0), (.893, -.45), 4.0, .45)):
        for z, h, lm, c in ((6.3, .9, 6800, "#fff0dc"), (7.5, .7, 4200, "#ff3a22")):
            L.append(dict(at=(U0 + x, -V0 + y, z), to=(U0 + x + 5 * nx, -V0 + y + 5 * ny, z - .6), area=(w, h), lm=lm * k, color=c))
    return dict(lamps=L)


WEAR = dict(dirt=dict(strength=1.0, repairs=2.5), weight=lambda p: 1.0 if p["n"][1] < -.4 and p["d"] > 15 else .5 if p["d"] > 15 and p["n"][1] < -.4 or p["u"][1] ** 2 > .9 and (p["hi"] - p["lo"])[0] < 7 else .26)
#   eye (x, y, above the ground), target, fov, night
EYES = [((-1.4, -46, 1.7), (-1.4, -22, 11.5), 62, 0), ((-4.6, -26.8, 1.7), (-9.5, -20.5, 4.3), 78, 0), ((9.5, -42, 1.7), (-3, -22, 11.5), 60, 0), ((-1.0, -24.4, 1.7), (-1.6, -18.2, 3.9), 84, 0),
        ((-1.4, -46, 1.7), (-1.4, -22, 11.5), 62, 1), ((12, -33, 1.7), (-3, -23, 6.6), 62, 1), ((-1.4, -40, 12), (-1.4, -22.2, 19.0), 34, 0), ((6.5, -28.5, 1.7), (8.2, -22, 8.2), 74, 0),
        ((-1.0, -24.4, 1.7), (-1.6, -18.2, 3.9), 84, 1), ((4.5, -25.6, 1.7), (10.5, -21.5, 3.6), 78, 0), ((60, -60, 45), (0, 0, 10), 50, 0), ((-12, -34, 1.7), (-7.5, -24, 14), 62, 0), ((2.5, -30, 11), (1.1, -22, 14.6), 24, 0), ((-1.4, -92, 40), (-1.4, -22, 11.5), 24, 0)]
#    az, el, dist, target, fov
V = [(20, 8, 60, (0, -12, 11), 46), (0, 2, 32, (-1.4, -22, 12), 62), (200, 25, 90, (0, 0, 9), 46)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["orn", "rim", "tube", "solid", "shape", "poster", "dado", "vine", "doors", "booth", "half_round", "bulbs", "neon_letter", "window_big", "hood", "shrine", "pylon", "bay", "ends", "awning", "cafe", "nails", "field", "band", "lathe"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, build, ao=not flag("fast"), fine=not flag("mid"), wear=dict(**WEAR, floods=night()))
        k = flag("look")
        look(ob, "castro_theatre", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(U0 - 15.3, -21.55), (U0 + 15.3, -21.55), (U0 + 15.3, 22.6), (U0 - 15.3, 22.6)], extrude=1.6, reach=3.5, far_size=1024, size=(900, 700), mid=70, to=350, wear=dict(**WEAR, floods=night()))
