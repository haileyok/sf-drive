"""Flood Building, 1904, between Market, Powell and Ellis Streets: twelve storeys of painted sandstone, a round corner with giant columns on the turntable of the cable cars.

  tools/b.sh flood_building.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Outline, round corner (circle fitted to the edge of the cornice, 11 cm off on average), court and roof levels from the lidar of 2023; the heights of all storeys read off a
photograph with upright verticals, 16.1 px to the metre over the 56.5 m to the parapet, which the lidar confirms."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from ferry_building import shop, awning

S = Site("flood_building", 749.22, 766.51, math.degrees(2.353), 11.6, "lidar 2023; front = Market Street")
C = (-31.79, -28.04)                    # middle of the round corner
R, RI = 7.5, 6.85                       # its wall, and the wall behind the giant columns
PO = .20                                # the end pavilions stand out so far
PW = 6.4                                # and are so wide
A = lambda: M.ashlar
ST, ST2, ST3 = col("#726c5d"), col("#7a7464"), col("#686252")
CREAM = raw("#4a4d49")                  # the sashes are dark
BLACK = raw("#26282a")
BRONZE = raw("#4d4438")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
ALU = lambda: plain("lm_enamel", "#ffffff", .16, 0)
LAMP = lambda: plain("flood_lamp_glow", "#e8e0cc", .3, 0, "#ffdcae", 7.0)
SIGN = lambda: plain("flood_sign_glow", "#e9e4d4", .4, 0, "#fff0d2", 2.6)
RM = Rooms(23, .40, .55)
HW, GAP = .76, 1.27                     # half a window, and from the middle of a bay to that of its windows
ROWS_B = ((13.0, 15.4), (16.85, 18.95))
ROWS_C = ((21.9, 24.1), (25.4, 27.6), (28.8, 30.95))
ROWS_D = ((33.55, 35.4), (36.75, 39.0), (40.4, 42.6))
BELT1 = [(-.6, 10.7), (.02, 10.7), (.07, 10.76), (.07, 11.2), (.11, 11.25), (.11, 11.36), (.04, 11.4), (.04, 11.95), (.14, 12.0), (.30, 12.12), (.32, 12.3), (.38, 12.4), (.38, 12.52), (0, 12.62)]
BALC = [(0, 20.0), (.06, 20.02), (.10, 20.2), (.62, 20.42), (.72, 20.5), (.72, 20.75), (.82, 20.85), (.82, 21.0), (-.75, 21.02)]
ENT = [(-.72, 31.3), (.05, 31.3), (.05, 31.62), (.10, 31.66), (.10, 31.98), (.04, 32.03), (.04, 32.46), (.14, 32.52), (.14, 32.72), (.52, 32.85), (.72, 32.95), (.72, 33.15), (.80, 33.25), (.80, 33.35), (-.1, 33.42)]
BELT2 = [(0, 43.2), (.05, 43.24), (.05, 43.5), (.12, 43.55), (.12, 43.74), (.30, 43.95), (.50, 44.08), (.52, 44.3), (.60, 44.42), (.60, 44.55), (0, 44.78)]
TOP = [(0, 51.1), (.06, 51.12), (.06, 51.36), (.11, 51.4), (.11, 51.52), (.03, 51.56), (.03, 52.3), (.10, 52.36), (.16, 52.44), (.16, 52.64), (.26, 52.7), (.30, 53.0), (.95, 53.06), (.95, 53.3), (1.05, 53.42), (1.05, 53.6), (.2, 53.78)]
PARA = [(.2, 53.7), (.2, 56.02), (.28, 56.08), (.30, 56.42), (-.35, 56.5), (-.35, 53.0)]


# ------------------------------------------------------------------ the plan

d_, e_ = np.array((.5869, .8097)), np.array((.8105, -.5857))    # along Powell Street, along Ellis Street
nP, nE = np.array((-.8097, .5869)), np.array((.5857, .8105))    # out of them
YM, XR = -34.85, 20.0                   # wall on Market Street, party wall
p0 = np.array((-35.32, -20.98)) - .10 * nP
q0 = np.array((6.0, 36.03)) + .50 * nE
_c = np.linalg.solve(np.column_stack((d_, -e_)), q0 - p0)
KE = p0 + d_ * _c[0]                    # corner of Powell and Ellis Streets
EE = np.array((39.31, 11.96)) + .50 * nE + .1 * e_


def _meet(dist):
    return math.degrees(math.acos(dist / R))


DP = float((np.array(C) - p0) @ nP) * -1 + PO
DM = -YM + C[1] + PO
AP, AM = 144.07 - _meet(DP), 270 + _meet(DM)                    # where the round corner meets the pavilions
TP = np.array((C[0] + R * math.cos(math.radians(AP)), C[1] + R * math.sin(math.radians(AP)))) - PO * nP
TM = np.array((C[0] + R * math.cos(math.radians(AM)), YM))
MID = (AP + AM) / 2


def fronts(B):
    """the three straight fronts, each from its left end as the street sees it"""
    return Wall(B, tuple(EE), tuple(KE)), Wall(B, tuple(KE), tuple(TP), uo=11), Wall(B, tuple(TM), (XR, YM), uo=5)


def ground(x, y):
    return .22 + .85 * min(1, max(0, (y + 36) / 70))


def around(n=20):
    """the line of the walls with the pavilions, counter-clockwise"""
    e, p, m = fronts(None)
    P = lambda w, u, d: w.P(u, 0, d)[:2]
    o = [P(e, 0, PO), P(e, PW, PO), P(e, PW, 0), P(e, e.L - PW, 0), P(e, e.L - PW, PO), tuple(KE + PO * (nE + nP))]
    o += [P(p, PW, PO), P(p, PW, 0), P(p, p.L - PW, 0), P(p, p.L - PW, PO)]
    o += [(C[0] + R * math.cos(math.radians(a)), C[1] + R * math.sin(math.radians(a))) for a in np.linspace(AP, AM, n + 1)]
    o += [P(m, PW, PO), P(m, PW, 0), P(m, m.L - PW, 0), P(m, m.L - PW, PO), P(m, m.L, PO)]
    return o


def pieces(B):
    """(wall, from, to, how far out) for what runs along the cornices"""
    out = [(Round(B, *C, R, AP, AM, .7), 0, None, 0.0)]
    for w in fronts(B):
        out += [(w, 0, PW, PO), (w, PW, w.L - PW, 0.0), (w, w.L - PW, w.L, PO)]
    return [(w, a, b or w.L, d) for w, a, b, d in out]


# ------------------------------------------------------------------ windows

def pane(B, w, c, z0, z1, h=HW, d=-.32):
    B.window(w, c - h, c + h, z0, z1, d, RM(w=.92), TIN(), CREAM, (), (.5,), .075, .07, None, .06)


def sash(B, w, c, z0, z1, h=HW, d=0.0, hood=True, sill=True):
    pane(B, w, c, z0, z1, h, d - .32)
    f = B.fine
    with B.paint(ST2, .04):
        if sill:
            w.slab(c - h - .10, c + h + .10, z0 - .15, z0, d - .05, d + .11, A(), "FLRB" if f else "F")
        if hood:
            w.slab(c - h - .20, c + h + .20, z1 + .20, z1 + .34, d, d + .24, A(), "FLRB" if f else "FB")
            if f and z0 < 33:
                w.slab(c - h - .12, c + h + .12, z1 + .06, z1 + .20, d, d + .11, A(), "FLRB")


def courses(B, w, u0, u1, z0, z1, n, holes, d=0.0, out=.055, gap=.06):
    """rustic work: courses standing out, with channels between them"""
    if not B.fine:
        out, gap = .055, .10
        n = n // 2
    h = (z1 - z0) / n
    for i in range(n):
        a, b = z0 + h * i + gap / 2, z0 + h * (i + 1) - gap / 2
        cut = sorted((q[0], q[1]) for q in holes if q[2] < b - .05 and q[3] > a + .05)
        x, runs = u0, []
        for p, q in cut:
            if p > x + .02:
                runs.append((x, p))
            x = max(x, q)
        if u1 > x + .02:
            runs.append((x, u1))
        t = B.tint
        for p, q in runs:
            B.tint = tuple(v * (1 + B.rng.uniform(-.06, .04)) for v in t)
            w.slab(p, q, a, b, d, d + out, A(), ("FBLR" if z0 > 3 else "FTBLR") if B.fine else "F")
        B.tint = t


def arch_top(B, w, c, z0, zs, h, ul, ur, zt, d=0.0, trim=.34):
    """window with a round head: wall, reveal, pane, frame, archivolt and keystone"""
    f = B.fine
    with B.paint(ST, .03):
        w.arch(c - h, c + h, z0, zs, A(), .34, (rooms_mat(), RM(w=.9)), ul, ur, zt, d=d, n=8 if f else 5)
    with B.paint(CREAM, 0):
        if f:
            rim(B, w, [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 8)[1:-1] + [(c + h, zs), (c + h, z0)], [(0, d - .28), (-.08, d - .27)], TIN())
        w.slab(c - h + .05, c + h - .05, zs - .09, zs - .02, d - .34, d - .27, TIN(), "FTB" if f else "F")
    if trim:
        with B.paint(ST2, .03):
            path = [(c - h, zs - .02)] + arc(c, zs, h, 180, 0, 8 if f else 6)[1:-1] + [(c + h, zs - .02)]
            rim(B, w, path, [(.0, d + .05), (trim * .55, d + .06), (trim * .62, d + .11), (trim, d + .11), (trim, d)], A())
            key(B, w, c, zs + h - .02, trim + .14, .17, d)


def key(B, w, c, z, h, k, d=0.0):
    """scrolled keystone"""
    pr = [(.05, 0), (.16, .14), (.25, .85), (.05, 1.0)] if B.fine else [(.18, 0), (.24, 1)]
    for (d0, a0), (d1, a1) in zip(pr, pr[1:]):
        t0, t1 = k * (.8 + .3 * a0), k * (.8 + .3 * a1)
        y0, y1 = z + a0 * h, z + a1 * h
        B.raw([w.P(c - t0, y0, d + d0), w.P(c + t0, y0, d + d0), w.P(c + t1, y1, d + d1), w.P(c - t1, y1, d + d1)], [[0, 1, 2, 3]], [[(0, y0), (.3, y0), (.3, y1), (0, y1)]], A())
        for s in (-1, 1):
            q = [w.P(c + s * t0, y0, d), w.P(c + s * t0, y0, d + d0), w.P(c + s * t1, y1, d + d1), w.P(c + s * t1, y1, d)]
            B.raw(q if s < 0 else q[::-1], [[0, 1, 2, 3]], [[(0, 0), (.2, 0), (.2, .2), (0, .2)]], A())


def medallion(B, w, c, z, d=0.0):
    """round shield in a wreath, a bow above it and a drop below"""
    with B.paint(ST2, .03):
        if not B.fine:
            w.rect(c - .42, c + .42, z - .45, z + .45, A(), d + .07)
            return
        rim(B, w, arcpts(c, z, .30, 0, 360, 12)[:12], [(0, d + .02), (-.05, d + .11), (-.16, d + .09), (-.22, d)], A(), True)
        B.carve(w, "sunflower", c, z - .27, .54, d + .01)
        B.carve(w, "cs_leaf_lo", c - .24, z + .38, .44, d, .7, height=.62)
        B.carve(w, "cs_leaf_lo", c + .24, z + .38, .44, d, .7, height=.62, flip=True)
        B.carve(w, "cs_drop_lo", c, z - 1.95, .42, d, .5, height=.92)


def pilaster(B, w, c, h, z0, z1, d=0.0, out=.11):
    """flat strip with a base and an ionic capital"""
    f = B.fine
    with B.paint(ST2, .03):
        w.slab(c - h, c + h, z0, z1 - .55, d, d + out, A(), "FLR")
        w.slab(c - h - .07, c + h + .07, z0, z0 + .34, d, d + out + .07, A(), "FLRT" if f else "F")
        w.slab(c - h - .02, c + h + .02, z1 - .55, z1 - .12, d, d + out + .02, A(), "FLR" if f else "F")
        w.slab(c - h - .14, c + h + .14, z1 - .14, z1, d, d + out + .15, A(), "FLRB")
        if f:
            w.slab(c - h - .04, c + h + .04, z1 - .62, z1 - .55, d, d + out + .05, A(), "FLRTB")
            for s in (-1, 1):
                u = c + s * (h - .02)
                B.cyl(w.P(u, z1 - .32, d + out), w.P(u, z1 - .32, d + out + .12), .17, .15, A(), 8)


def pair_d(B, w, c, d=0.0, sunk=True):
    """storeys 7 to 9 of a bay on the corner or in a pavilion: two windows to a storey in one moulded frame"""
    H = [(c + s * GAP - HW, c + s * GAP + HW, a, b) for a, b in ROWS_D for s in (-1, 1)]
    for a, b in ROWS_D:
        for s in (-1, 1):
            sash(B, w, c + s * GAP, a, b, d=d, hood=False)
    if B.fine:
        with B.paint(ST2, .03):
            rim(B, w, [(c - 2.32, 33.4), (c - 2.32, 42.95), (c + 2.32, 42.95), (c + 2.32, 33.4)], [(0, d), (.02, d + .07), (.10, d + .09), (.17, d + .09), (.20, d + .03), (.24, d)], A())
            for (a0, b0), (a1, b1) in zip(ROWS_D, ROWS_D[1:]):
                for s in (-1, 1):
                    u = c + s * GAP
                    rim(B, w, [(u - .66, b0 + .22), (u + .66, b0 + .22), (u + .66, a1 - .32), (u - .66, a1 - .32)], [(0, d), (.03, d + .035), (.09, d + .035), (.12, d)], A(), True)
    return H


def pair_e(B, w, c, ul, ur, d=0.0):
    """storeys 10 and 11 of a bay: windows below, round heads above"""
    for s in (-1, 1):
        u = c + s * GAP
        with B.paint(ST, .03):
            a, b = (ul, c) if s < 0 else (c, ur)
            B.opening(w, (a, b), (44.6, 47.6), [(u - HW, u + HW, 44.92, 46.6)], A(), d, .32)
        sash(B, w, u, 44.92, 46.6, d=d, hood=False)
        arch_top(B, w, u, 47.6, 49.35, HW, a, b, 51.12, d, .33)
        with B.paint(ST2, .03):
            w.slab(u - HW - .10, u + HW + .10, 47.44, 47.6, d - .05, d + .11, A(), "FLRTB" if B.fine else "F")
            if B.fine:
                rim(B, w, [(u - .66, 46.78), (u + .66, 46.78), (u + .66, 47.3), (u - .66, 47.3)], [(0, d), (.03, d + .035), (.09, d + .035), (.12, d)], A(), True)


def giant(B, w, c, d, r=.41):
    """column of storeys 5 to 7 on its pedestal"""
    x, y, _ = w.P(c, 0, d)
    face = math.degrees(math.atan2(w.P(c, 0, 1)[1] - w.P(c, 0, 0)[1], w.P(c, 0, 1)[0] - w.P(c, 0, 0)[0]))
    f = B.fine
    with B.paint(ST2, .03):
        w.slab(c - .56, c + .56, 21.0, 21.95, d - .6, d + .56, A(), "FLRT")
        if f:
            w.slab(c - .60, c + .60, 21.8, 21.95, d - .6, d + .60, A(), "FLRTB")
            w.slab(c - .60, c + .60, 21.0, 21.16, d - .6, d + .60, A(), "FLRT")
        z, t = 21.95, 29.75
        if f:
            B.lathe([(r * 1.32, 0), (r * 1.36, .10), (r * 1.13, .20), (r * 1.20, .31), (r, .44)], A(), 10, (x, y, z), face - 112, face + 112)
        # entasis: full to a third of the height
        n = 4 if f else 2
        B.lathe([(r * (1 - .15 * max(0, (k / n - .25) / .75) ** 1.7), z + .44 + (t - z - .44) * k / n) for k in range(n + 1)], A(), 10, (x, y, 0), face - 112, face + 112)
        B.corinthian(x, y, t, 31.3 - t, r * .88, A(), face - 105, face + 105, n=8, face=face)


def arcbay(B, w, c, ul, ur, d=0.0, hs=1.22):
    """storeys 5 to 7 behind the columns: window, arched window, three small ones under the entablature"""
    f = B.fine
    m = A()
    with B.paint(ST, .03):
        B.opening(w, (ul, ur), (21.0, 24.95), [(c - hs, c + hs, 22.05, 23.7)], m, d, .34)
        tri = [(c + k * .98 - .36, c + k * .98 + .36, 28.95, 30.75) for k in (-1, 0, 1)]
        B.opening(w, (ul, ur), (28.62, 31.32), tri, m, d, .34)
    B.window(w, c - hs, c + hs, 22.05, 23.7, d - .32, RM(w=1), TIN(), CREAM, (.5,), (.5,), .08, .07, None, .10)
    arch_top(B, w, c, 24.95, 26.15, hs, ul, ur, 28.62, d, 0)
    if f:
        with B.paint(CREAM, 0):
            w.slab(c - .06, c + .06, 24.95, 27.3, d - .34, d - .26, TIN(), "FLR")
    with B.paint(ST2, .03):
        w.slab(c - hs - .12, c + hs + .12, 21.9, 22.05, d - .05, d + .12, m, "FLRTB" if f else "F")
        w.slab(c - hs - .06, c + hs + .06, 24.80, 24.95, d - .05, d + .12, m, "FLRTB" if f else "F")
        path = [(c - hs - .05, 26.12)] + arc(c, 26.15, hs + .05, 180, 0, 16 if f else 6)[1:-1] + [(c + hs + .05, 26.12)]
        rim(B, w, path, [(-.05, d), (-.05, d + .10), (.12, d + .10), (.15, d + .06), (.42, d + .06), (.46, d + .14), (.62, d + .17), (.66, d + .06), (.66, d)], m)
        key(B, w, c, 27.32, 1.10, .24, d + .04)
        for s in (-1, 1):  # small piers with leaves under the arch
            u = c + s * (hs + .36)
            w.slab(u - .30, u + .30, 24.95, 25.78, d, d + .10, m, "FLR" if f else "F")
            w.slab(u - .36, u + .36, 25.98, 26.14, d, d + .20, m, "FLRTB" if f else "F")
            if f:
                B.carve(w, "cs_leaf_lo", u, 25.60, .62, d + .10, .8, height=.40)
        if f:
            rim(B, w, [(c - 1.1, 23.98), (c + 1.1, 23.98), (c + 1.1, 24.62), (c - 1.1, 24.62)], [(0, d), (.03, d + .04), (.10, d + .04), (.13, d)], m, True)
        w.slab(max(ul, c - 2.2), min(ur, c + 2.2), 28.55, 28.78, d, d + .14, m, "FLRTB" if f else "F")
    for a, b, z0, z1 in tri:
        pane(B, w, (a + b) / 2, z0, z1, .36, d - .32)


def low(B, w, c, d=0.0):
    """windows of storeys 3 and 4"""
    for a, b in ROWS_B:
        for s in (-1, 1):
            sash(B, w, c + s * GAP, a, b, d=d, hood=False)
            if B.fine:
                with B.paint(ST2, .03):
                    key(B, w, c + s * GAP, b + .02, .52, .20, d + .02)


HOLES_B = lambda c: [(c + s * GAP - HW, c + s * GAP + HW, a, b) for a, b in ROWS_B for s in (-1, 1)]


# ------------------------------------------------------------------ a pavilion and the bays between

def pavilion(B, w, u0, u1, z0, name, left):
    """one bay between two giant columns, an arch of rustic blocks at the street"""
    c, d = (u0 + u1) / 2, PO
    f = B.fine
    m = A()
    # street
    h, zs = 1.95, 6.9
    with B.paint(ST, .03):
        w.arch(c - h, c + h, z0 - .3, zs, m, .62, None, u0, u1, 10.72, d=d, n=14 if f else 7, sill=False)
        for a, b, s in ((u0, c - h, 0), (c + h, u1, 1)):
            courses(B, w, a, b, z0 + .75, zs, 9, (), d, .06)
            w.slab(a, b, z0 - .3, z0 + .75, d, d + .10, M.granite, "FLRT")
        B.wedges(w, c, h, zs, 1.05, 13, m, d, .06, .20, 1.22, .02)
        if f:
            for i in range(3):  # what is left of the courses beside the arch
                z = zs + 1.2 * i + .1
                for s in (-1, 1):
                    e = c + s * (math.sqrt(max(0, (h + 1.12) ** 2 - (z - zs) ** 2)) + .02 if z - zs < h + 1.1 else .45)
                    a, b = (u0, e) if s < 0 else (e, u1)
                    if b - a > .15:
                        w.slab(a, b, z, z + 1.12, d, d + .06, m, "FTBLR")
    with B.paint(ST2, .03):
        key(B, w, c, zs + h - .05, 1.5, .34, d + .10)
    dd = d - .60
    r = Rooms(int(abs(u0 * 7 + w.L)) + 5, .92, -1)
    shop(B, w, c, h - .02, z0 + .04, 4.0, dd, Store((w.L, c), c, z0, name), 1, tint=BRONZE)
    pts = arc(c, zs, h, 0, 180, 14 if f else 7)
    with B.paint(BLACK, 0):
        w.slab(c - h, c + h, 4.0, 4.75, dd, dd + .16, TIN(), "FTB")
        n = 3
        for i in range(1, n):
            u = c - h + 2 * h * i / n
            w.slab(u - .05, u + .05, 4.75, zs + math.sqrt(h * h - (u - c) ** 2), dd, dd + .09, TIN(), "FLR" if f else "F")
        w.slab(c - h, c + h, zs - .06, zs + .06, dd, dd + .10, TIN(), "FTB" if f else "F")
    g = r(.9, top=.02, bottom=.75)
    w.rect(c - h, c + h, 4.75, zs, rooms_mat(), dd, [g[0], g[1], (g[1][0], (g[0][1] + g[2][1]) / 2), (g[0][0], (g[0][1] + g[2][1]) / 2)])
    q = [(g[0][0] + (g[1][0] - g[0][0]) * (x - c + h) / (2 * h), (g[0][1] + g[2][1]) / 2 + (g[2][1] - g[0][1]) / 2 * (y - zs) / h) for x, y in pts]
    B.raw([w.P(x, y, dd) for x, y in pts], [list(range(len(pts)))], [q], rooms_mat())
    if name and f:
        with B.paint(raw("#e2dccb"), 0):
            letters(B, w, name, c - min(1.6, .12 * len(name)), 4.22, .32, dd + .165, dd + .19, SIGN(), TIN(), width=min(3.2, .24 * len(name)), back=False, serif=True)
    # storeys 3 and 4
    H = HOLES_B(c)
    with B.paint(ST, .03):
        B.opening(w, (u0, u1), (12.5, 20.05), H, m, d, .32)
        courses(B, w, u0, u1, 12.72, 19.9, 10, [(a - .02, b + .02, z - .16, y + .1) for a, b, z, y in H], d)
    low(B, w, c, d)
    for s in (-1, 1):
        with B.paint(ST2, .03):
            bracket(B, w, c + s * 2.62, 17.4, 20.0, .50, A())
    # storeys 5 to 7
    e = d - .55
    arcbay(B, w, c, u0, u1, e)
    with B.paint(ST, .03):
        for u, k in ((u0, 1), (u1, 0)):  # cheeks beside the columns
            w.slab(u - (.0 if k else .30), u + (.30 if k else 0), 21.0, 31.32, e, d, m, "FLR")
    for s in (-1, 1):
        giant(B, w, c + s * 2.42, d - .02, .39)
    with B.paint(ST2, .03):
        B.balustrade(w, c - 1.82, c + 1.82, 21.0, .92, m, n=9 if f else 5, r=.10, d=d + .22, posts=(.1, .1), seg=5)
    # storeys 8 to 10
    H = [(c + s * GAP - HW, c + s * GAP + HW, a, b) for a, b in ROWS_D for s in (-1, 1)]
    with B.paint(ST, .03):
        B.opening(w, (u0, u1), (33.3, 43.24), H, m, d, .32)
    pair_d(B, w, c, d)
    for s in (-1, 1):
        medallion(B, w, c + s * 2.86, 41.4, d)
    with B.paint(ST2, .03):
        B.balustrade(w, u0 + .1, u1 - .1, 33.35, 1.12, m, n=15 if f else 6, r=.115, d=d + .42, posts=(.75, .75), seg=5)
    # storeys 11 and 12
    pair_e(B, w, c, u0, u1, d)
    for s in (-1, 1):
        pilaster(B, w, c + s * 2.76, .30, 44.62, 51.1, d)


def middle(B, w, u0, u1, n, z0, names, door=None):
    f = B.fine
    m = A()
    p = (u1 - u0) / n
    cs = [u0 + p * (i + .5) for i in range(n)]
    us = [c + s * GAP for c in cs for s in (-1, 1)]
    with B.paint(ST, .03):
        H = [q for c in cs for q in HOLES_B(c)]
        B.opening(w, (u0, u1), (12.5, 20.05), H, m, 0, .32)
        courses(B, w, u0, u1, 12.72, 19.9, 10, [(a - .02, b + .02, z - .16, y + .1) for a, b, z, y in H])
        B.opening(w, (u0, u1), (21.0, 31.32), [(u - HW, u + HW, a, b) for u in us for a, b in ROWS_C], m, 0, .32)
        B.opening(w, (u0, u1), (33.3, 43.24), [(u - HW, u + HW, a, b) for u in us for a, b in ROWS_D], m, 0, .32)
    for i, c in enumerate(cs):
        low(B, w, c)
        for rows, k in ((ROWS_C, 1), (ROWS_D, 1)):
            for a, b in rows:
                for s in (-1, 1):
                    sash(B, w, c + s * GAP, a, b)
        pair_e(B, w, c, c - p / 2, c + p / 2)
        a, b = c - p / 2, c + p / 2
        if door == i:
            pavilion_street(B, w, a, b, z0((a + b) / 2))
        else:
            storefront(B, w, a, b, z0((a + b) / 2), i % 2, names[i % len(names)])
    for i in range(n + 1):  # strips on the piers of the top storeys
        for s in (-1, 1):
            u = u0 + p * i + s * .52
            if u0 < u < u1:
                pilaster(B, w, u, .33, 44.62, 51.1)


def storefront(B, w, a, b, z0, kind, name):
    """two storeys of shop glass between rustic piers, a red awning over the sidewalk"""
    f = B.fine
    m = A()
    pw = 1.02
    dd, zt = -.55, 10.35
    u0, u1 = a + pw, b - pw
    with B.paint(ST, .03):
        for p, q in ((a, u0), (u1, b)):
            w.rect(p, q, z0 - .3, 10.72, m)
            courses(B, w, p, q, z0 + .75, 10.45, 11, ())
            w.slab(p, q, z0 - .3, z0 + .75, 0, .10, M.granite, "FLRT")
        w.rect(u0, u1, zt, 10.72, m)
        w.reveal(u0, u1, z0 - .3, zt, 0, dd, m, "LRT")
        if f:
            w.slab(u0 - .16, u0, z0 + .75, zt + .16, 0, .09, m, "FLRT")
            w.slab(u1, u1 + .16, z0 + .75, zt + .16, 0, .09, m, "FLRT")
            w.slab(u0, u1, zt, zt + .16, 0, .09, m, "FTB")
    with B.paint(raw("#3a3734"), 0):
        w.slab(u0, u1, z0 - .4, z0 + .40, dd - .02, dd + .12, M.granite, "FT")
        B.raw([w.P(u0, z0 - .01, 0), w.P(u1, z0 - .01, 0), w.P(u1, z0 - .01, dd), w.P(u0, z0 - .01, dd)], [[0, 1, 2, 3]], [[(u0, 0), (u1, 0), (u1, .5), (u0, .5)]], M.granite)
    r = Rooms(int(abs(a * 7 + w.L * 13)) + 3, .92, -1)
    n = 2
    for i in range(n):
        p, q = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        k = kind == i
        shop(B, w, (p + q) / 2, (q - p) / 2 - .10, z0 + (.05 if k else .40), 3.95, dd + .02, Store((w.L, a), (u0 + u1) / 2, z0, name), 1 if k else 0, tint=BRONZE)
    t = TIN()
    n = 3
    for i in range(n):  # upper glass in green painted iron
        p, q = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
        B.window(w, p + .05, q - .05, 4.95, 7.35, dd + .02, Store((w.L, a, 1), (u0 + u1) / 2, 4.4, name, .75), t, BRONZE, (.5,), (.72,), .06, .07, None, .045)
        B.window(w, p + .05, q - .05, 7.95, zt - .05, dd + .02, Store((w.L, a, 2), (u0 + u1) / 2, 7.4, name, .55), t, BRONZE, (.5,), (.68,), .06, .07, None, .045)
    with B.paint(BRONZE, 0):
        w.slab(u0, u1, 3.95, 4.95, dd, dd + .16, t, "FTB")
        w.slab(u0, u1, 7.35, 7.95, dd, dd + .14, t, "FTB")
        if f:
            for z in (4.02, 4.82, 7.42, 7.84):
                w.slab(u0, u1, z, z + .05, dd + .13, dd + .20, t, "FTB")
        for i in range(1, n):
            u = u0 + (u1 - u0) * i / n
            w.slab(u - .08, u + .08, 4.95, zt, dd, dd + .17, t, "FLR" if f else "F")
        w.slab((u0 + u1) / 2 - .11, (u0 + u1) / 2 + .11, z0, 3.95, dd, dd + .17, t, "FLR")
        for u in (u0, u1 - .12):        # the glass stops 10 cm short of the stone
            w.slab(u, u + .12, z0, 3.95, dd, dd + .10, t, "FLR")
    if name:
        awning(B, w, u0 + .1, u1 - .1, 4.0, 3.02, 1.25, raw("#6a2024"), dd + .1)
        if f:
            with B.paint(raw("#e2dccb"), 0):
                wd = min((u1 - u0) * .7, .27 * len(name))
                letters(B, w, name, (u0 + u1) / 2 - wd / 2, 4.26, .34, dd + .165, dd + .19, SIGN(), t, width=wd, back=False, serif=True)


def pavilion_street(B, w, a, b, z0):
    """the entrance on Market Street: an arch with the name of the house over bronze doors"""
    f = B.fine
    m = A()
    c, h, zs = (a + b) / 2, 1.85, 6.9
    dd = -.75
    with B.paint(ST, .03):
        w.arch(c - h, c + h, z0 - .3, zs, m, .80, None, a, b, 10.72, n=14 if f else 7, sill=False)
        for p, q in ((a, c - h), (c + h, b)):
            courses(B, w, p, q, z0 + .75, zs, 9, (), 0, .06)
            w.slab(p, q, z0 - .3, z0 + .75, 0, .10, M.granite, "FLRT")
        B.wedges(w, c, h, zs, .95, 13, m, 0, .06, .20, 1.22, .02)
    with B.paint(ST2, .03):
        key(B, w, c, zs + h - .05, 1.5, .34, .10)
        w.slab(c - h, c + h, 4.35, 5.25, dd, dd + .30, m, "FTB")
        if f:
            w.slab(c - h, c + h, 5.25, 5.40, dd, dd + .40, m, "FTB")
            w.slab(c - h, c + h, 4.25, 4.35, dd, dd + .36, m, "FTB")
            for s in (-1, 1):
                B.carve(w, "spray", c + s * 2.7, 8.1, .9, .02, .9, flip=s > 0)
    if f:
        with B.paint(raw("#c9ab62"), 0):
            letters(B, w, "FLOOD BUILDING", c - 1.55, 4.58, .40, dd + .305, dd + .34, plain("flood_brass", "#ffffff", .3, .8), plain("flood_brass", "#ffffff", .3, .8), width=3.1, back=False, serif=True)
    r = Rooms(31, 1.0, -1)
    br = plain("lm_bronze", "#ffffff", .45, .6)
    with B.paint(BRONZE, 0):
        w.rect(c - h, c + h, z0 - .1, 4.4, DARK(), dd - .02)
    for i in range(3):
        p, q = c - h + 2 * h * i / 3 + .04, c - h + 2 * h * (i + 1) / 3 - .04
        B.window(w, p, q, z0 + .03, 4.25, dd, r(1, top=.05, bottom=.98, w=.6), br, raw("#6b5637"), (.5,), (.68, .22), .08, .08, None, .06)
    pts = arc(c, zs, h, 0, 180, 14 if f else 7)
    g = r(1)
    q = [(g[0][0] + (g[1][0] - g[0][0]) * (x - c + h) / (2 * h), g[0][1] + (g[2][1] - g[0][1]) * (y - 5.4) / 3.4) for x, y in pts + [(c - h, 5.4), (c + h, 5.4)]]
    B.raw([w.P(x, y, dd) for x, y in pts + [(c - h, 5.4), (c + h, 5.4)]], [list(range(len(pts) + 2))], [q], rooms_mat())
    with B.paint(raw("#6b5637"), 0):
        w.slab(c - h, c + h, zs - .05, zs + .05, dd, dd + .09, br, "FTB" if f else "F")
        for k in (-1, 0, 1):
            u = c + k * h * .5
            w.slab(u - .04, u + .04, 5.4, zs + math.sqrt(h * h - (u - c) ** 2), dd, dd + .08, br, "FLR" if f else "F")
    if f:
        for s in (-1, 1):  # lamps on the piers
            x, y, _ = w.P(c + s * 2.62, 0, .42)
            with B.paint(BLACK, 0):
                B.cyl(w.P(c + s * 2.62, 3.3, .05), w.P(c + s * 2.62, 3.3, .42), .03, .03, IRON(), 6)
                B.lathe([(.05, 3.25), (.15, 3.36), (.15, 3.40)], IRON(), 8, (x, y, 0))
                B.lathe([(.18, 3.98), (.06, 4.14), (.02, 4.25)], IRON(), 8, (x, y, 0))
            with B.paint((1, 1, 1), 0):
                B.lathe([(.12, 3.40), (.17, 3.98)], LAMP(), 8, (x, y, 0))


# ------------------------------------------------------------------ the round corner

def tower(B):
    f = B.fine
    m = A()
    step = .75 if f else 1.6
    o = Round(B, *C, R, AP, AM, step)
    U = lambda a, r=R: math.radians(a - AP) * r
    bays = [MID - 62, MID, MID + 62]
    # columns by pairs, half a pair at the ends
    co = [MID + s * 31 + t * 6.4 for s in (-1, 1) for t in (-1, 1)] + [MID - 86 + 3.4, MID + 86 - 3.4]
    L = o.L
    # the big shop
    with B.paint(BRONZE, 0):
        z0 = .10
        o.slab(0, L, z0 - .6, z0 + .42, -.30, -.16, M.granite, "FT")
        t = TIN()
        o.slab(0, L, 6.1, 6.98, -.34, .02, t, "FTB")
        o.slab(0, L, 3.7, 4.35, -.34, -.10, t, "FTB")
        for z in (6.14, 6.86):
            o.slab(0, L, z, z + .08, .02, .08, t, "FTB")
    r = [Store((L, k), L / 2, z, "LUGGAGE", q) for k, z, q in ((0, z0, 1), (1, 4.3, .8), (2, 6.95, .8))]   # one shop on three floors
    e = [0] + [U(MID + k) for k in (-61, -36, -13.5, 13.5, 36, 61)] + [L]
    for i, (a, b) in enumerate(zip(e, e[1:])):
        k = i in (1, 5)
        with B.paint(BRONZE, 0):
            if i:
                o.slab(a - .16, a + .16, -.4, 10.72, -.34, .05, t, "FLR")
        p, q = a + (.16 if i else 0), b - (.16 if i < len(e) - 2 else 0)
        n = max(1, round((q - p) / 1.55))
        for j in range(n):
            u, v = p + (q - p) * j / n, p + (q - p) * (j + 1) / n
            dr = i == 3 and 0 < j < n - 1
            B.window(o, u, v, z0 + (.03 if dr else .42), 3.7, -.30, r[0], t, BRONZE, (.5,) if dr else (), (.72, .30) if dr else (.80,), .06, .07, None, .045)
            B.window(o, u, v, 4.35, 6.1, -.30, r[1], t, BRONZE, (.5,), (), .05, .07, None, .04)
            B.window(o, u, v, 7.0, 10.72, -.30, r[2], t, BRONZE, (), (.30,), .06, .07, None, .045)
    with B.paint(raw("#c9c7bf"), 0):  # the light canopy over the sidewalk
        g = Round(B, *C, R, MID - 66, MID + 66, 1.1)
        g.slab(0, g.L, 3.86, 4.16, 0, 1.45, ALU(), "FTBLR")
        if f:
            g.slab(0, g.L, 4.16, 4.21, 0, 1.50, ALU(), "FTBLR")
    if f:
        with B.paint(BRONZE, 0):
            for k in range(9):
                u = g.L * (k + .5) / 9
                B.cyl(g.P(u, 4.18, 1.3), g.P(u, 6.4, .04), .018, .018, IRON(), 4)
        with B.paint((1, 1, 1), 0):
            for k in range(16):
                u = g.L * (k + .5) / 16
                g.slab(u - .10, u + .10, 3.84, 3.86, .75, .95, LAMP(), "B")
        with B.paint(raw("#e9e4d4"), 0):
            txt = "TURNTABLE OUTFITTERS"
            letters(B, o, txt, U(MID) - 3.4, 6.34, .44, .03, .075, SIGN(), TIN(), width=6.8, back=False, serif=True)
    # storeys 3 and 4
    H = [q for b in bays for q in HOLES_B(U(b))]
    with B.paint(ST, .03):
        B.opening(o, (0, L), (12.5, 20.05), H, m, 0, .32)
        courses(B, o, 0, L, 12.72, 19.9, 10, [(a - .02, b + .02, z - .16, y + .1) for a, b, z, y in H])
    for b in bays:
        low(B, o, U(b))
    for a in co:
        with B.paint(ST2, .03):
            bracket(B, o, min(L - .3, max(.3, U(a))), 17.4, 20.0, .50, A())
    # storeys 5 to 7
    i_ = Round(B, *C, RI, AP - 2, AM + 2, step)
    V = lambda a: math.radians(a - AP + 2) * RI
    cut = [0, V(MID - 31), V(MID + 31), i_.L]
    for b, u0, u1 in zip(bays, cut, cut[1:]):
        arcbay(B, i_, V(b), u0, u1, 0, 1.18)
    for a in co:
        giant(B, o, U(a), -.13, .40)
    with B.paint(ST2, .03):
        for b in bays:
            u = U(b)
            B.balustrade(o, max(.1, u - 2.05), min(L - .1, u + 2.05), 21.0, .92, m, n=10 if f else 5, r=.10, d=.12, posts=(.12, .12), seg=5)
    # storeys 8 to 10
    H = [(U(b) + s * GAP - HW, U(b) + s * GAP + HW, z, y) for b in bays for z, y in ROWS_D for s in (-1, 1)]
    with B.paint(ST, .03):
        B.opening(o, (0, L), (33.3, 43.24), H, m, 0, .32)
    for b in bays:
        pair_d(B, o, U(b))
    for s in (-1, 1):
        medallion(B, o, U(MID + s * 31), 41.4)
    with B.paint(ST2, .03):
        k = [0, U(MID - 38), U(MID - 24), U(MID + 24), U(MID + 38), L]
        for i, (a, b) in enumerate(zip(k, k[1:])):
            if i % 2:
                o.slab(a, b, 33.35, 34.47, .30, .74, m, "FTLR")
            else:
                B.balustrade(o, a, b, 33.35, 1.12, m, n=14 if f else 6, r=.115, d=.52, posts=(.5, .5), seg=5)
    # storeys 11 and 12
    cut = [0, U(MID - 31), U(MID + 31), L]
    for b, u0, u1 in zip(bays, cut, cut[1:]):
        pair_e(B, o, U(b), u0, u1)
    for s in (-1, 1):
        for t_ in (-1, 1):
            pilaster(B, o, U(MID + s * 31) + t_ * .52, .36, 44.62, 51.1)
        pilaster(B, o, U(MID + s * 62) + s * 2.42, .30, 44.62, 51.1)
    # what the parapet carries
    if f:
        with B.paint(ST2, .03):
            for a in (MID - 62, MID, MID + 62):
                rim(B, o, arcpts(U(a), 55.05, .60, 0, 360, 18)[:18], [(0, .20), (.04, .27), (-.10, .30), (-.18, .24), (-.20, .20)], m, True)
            for k in range(5):
                a = MID + (k - 2) * 31
                u, v = U(a) - 1.85, U(a) + 1.85
                if k % 2:
                    rim(B, o, [(u, 54.2), (v, 54.2), (v, 55.85), (u, 55.85)], [(0, .20), (.03, .25), (.10, .25), (.13, .20)], m, True)


# ------------------------------------------------------------------ cornices, roof, court

def bands(B):
    P = around(16 if B.fine else 12)
    m = A()
    for prof, c in ((BELT1, ST2), (BALC, ST2), (ENT, ST2), (BELT2, ST2), (TOP, ST2), (PARA, ST)):
        with B.paint(c, .03):
            B.band(P, prof, m, closed=False)
    f = B.fine
    with B.paint(ST2, .04):
        for w, a, b, d in pieces(B):
            L = b - a
            q = "FLRB" if f else "FB"
            w.repeat(a, b, max(2, round(L / (.95 if f else 1.9))), .30 if f else .6, 52.72, 53.05, d + .26, d + .90, m, q)
            if f:
                w.repeat(a, b, round(L / .56), .26, 52.44, 52.64, d + .15, d + .26, m, "FLRB")
                w.repeat(a, b, round(L / .85), .38, 43.56, 43.74, d + .11, d + .21, m, "FLRB")
                w.repeat(a, b, round(L / .85), .38, 32.53, 32.72, d + .13, d + .24, m, "FLRB")
                w.repeat(a, b, round(L / 1.25), .26, 20.18, 20.42, d + .08, d + .56, m, "FLRB")


COURT = [(-16.6, -20.0), (1.0, -20.0), (19.2, 6.6), (8.6, 14.0)]


def roofs(B, F=None):
    m = F or M.roof
    k = around(14)
    ins = [(C[0] + (R - .3) * math.cos(math.radians(a)), C[1] + (R - .3) * math.sin(math.radians(a))) for a in np.linspace(AP, AM, 13)]
    e = [tuple(EE - .35 * nE - .1 * e_), tuple(KE - .35 * nE - .35 * nP), tuple(TP - .35 * nP)] + ins + [(TM[0], YM + .35), (XR - .02, YM + .35), (XR - .02, -17.2), (19.41, -17.21), (27.4, -4.9)]
    with B.paint(raw("#8b857a"), 0):
        B.flat([e, COURT[::-1]], 53.0, m)
        B.flat([COURT], 13.0, m)
    # party walls and the court
    g = F or M.stucco
    W = [((XR, YM - PO), (XR, -17.2)), ((XR, -17.2), (19.41, -17.21)), ((19.41, -17.21), (27.4, -4.9)), ((27.4, -4.9), (39.42, 11.9)), ((39.42, 11.9), tuple(EE + PO * nE))]
    with B.paint(raw("#a79f8e"), .02):
        for a, b in W:
            w = Wall(B, a, b)
            w.rect(0, w.L, -1.0, 53.6, g)
            if not F and w.L > 6:
                n = round(w.L / 4.2)
                for i in range(n):
                    for z in np.arange(15.0, 51, 3.62):
                        u = w.L * (i + .5) / n
                        w.rect(u - .75, u + .75, z, z + 1.95, rooms_mat(), .014, RM(w=.9))
                        with B.paint(ST2, 0):
                            w.slab(u - .85, u + .85, z - .14, z, 0, .08, A(), "FT" if B.fine else "F")
        for a, b in zip(COURT, COURT[1:] + COURT[:1]):
            w = Wall(B, b, a)
            w.rect(0, w.L, 13.0, 53.0, g)
            if not F:
                n = round(w.L / 3.6)
                for i in range(n):
                    for z in np.arange(15.0, 51, 3.62):
                        u = w.L * (i + .5) / n
                        w.rect(u - .75, u + .75, z, z + 1.95, rooms_mat(), .014, RM(w=.9))
            w.slab(0, w.L, 53.0, 53.6, -.3, .05, g, "FT")
            Wall(B, a, b).rect(0, w.L, 53.0, 53.6, g, .3) if B.fine and not F else None
    for prof in (BELT1, BALC, ENT, BELT2, TOP, PARA) if not F else ():   # where the cornices end at the neighbours
        for o, out, to in ((np.array((XR + .01, YM)), np.array((0, -1.0)), np.array((1.0, 0))), (EE - .01 * e_, nE, -e_)):
            q = [(*(o + (PO + d) * out), z) for d, z in prof] + [(*(o - .1 * out), prof[-1][1]), (*(o - .1 * out), prof[0][1])]
            n = sum((Vector(a).cross(Vector(b)) for a, b in zip(q, q[1:] + q[:1])), Vector((0, 0, 0)))
            with B.paint(raw("#a79f8e"), .02):
                B.poly(q if n.x * to[0] + n.y * to[1] > 0 else q[::-1], M.stucco)
    ang = math.degrees(math.atan2(d_[1], d_[0]))
    with B.paint(raw("#a39a8a"), .02):  # houses on the roof, from the lidar
        with B.put(23.6, .4, ang):
            B.box((0, 0, 54.7), (22.0, 12.6, 3.4), g, faces="xXyYZ")
            B.box((-.5, 1.2, 58.3), (8.6, 7.0, 3.8), g, faces="xXyYZ")
            if not F and B.fine:
                for x in (-8, -4, 4, 8):
                    B.box((x, -6.36, 54.9), (1.6, .12, 1.7), TIN(), faces="xXyYzZ")
        with B.put(6.0, 28.4, ang):
            B.box((0, 0, 54.6), (3.4, 3.0, 3.2), g, faces="xXyYZ")
    if F:
        B.cyl((*C, 53), (*C, 68.3), .10, .05, F, 4)
        return
    with B.paint(raw("#93a3a0"), 0):  # the glass roof over the hall at the foot of the court
        c = np.mean(COURT, 0)
        q = [tuple(c + (np.array(p) - c) * .62) for p in COURT]
        for a, b in zip(q, q[1:] + q[:1]):
            B.raw([(*a, 13.05), (*b, 13.05), (*c, 15.6)], [[0, 1, 2]], [[(0, 0), (3, 0), (1.5, 3)]], plain("palace_skylight_windows", "#93a3a0", .16, 0, "#ffd9a0", .9))
    if B.fine:
        for x, y, r, h in ((-12, -30.2, 1.5, 3.2), (-24, -22, .7, 1.7), (3, 24, .8, 1.8), (30, 13.5, .7, 1.5), (-2, -27.8, .6, 1.4)):
            with B.paint(raw("#8f8d86"), .05):
                B.lathe([(r, 53), (r, 53 + h * .7), (r * 1.1, 53 + h * .72), (r * .2, 53 + h)], M.metal, 10, (x, y, 0))
    with B.paint(raw("#d8d4c8"), 0):  # flagpole
        B.cyl((*C, 52.9), (*C, 68.3), .11, .05, ALU(), 8 if B.fine else 4)
        B.sphere((*C, 68.4), .16, plain("lm_gilt_ball", "#c9a24a", .3, .9), 8 if B.fine else 5, 5 if B.fine else 3)
    if B.fine:
        flag_(B, C, 65.2, 67.9)


def flag_(B, p, z0, z1):
    """a flag in a light wind: stripes and a blue field"""
    c = plain("lm_cloth", "#ffffff", .82, 0, double=True)
    L, n = 4.4, 8
    X = lambda t: (p[0] + .12 + L * t * .92, p[1] + .30 * math.sin(t * 7) * t, -.5 * t * t)
    for i in range(n):
        a, b = X(i / n), X((i + 1) / n)
        for j in range(13):
            y0, y1 = z0 + (z1 - z0) * j / 13, z0 + (z1 - z0) * (j + 1) / 13
            blue = i < 3 and j > 5
            with B.paint(raw("#26305a") if blue else raw("#9c2a30") if j % 2 == 0 else raw("#d9d5ca"), 0):
                B.raw([(a[0], a[1], y0 + a[2]), (b[0], b[1], y0 + b[2]), (b[0], b[1], y1 + b[2]), (a[0], a[1], y1 + a[2])], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, 1), (0, 1)]], c)


def escape(B, w, u):
    """iron fire escape: a landing before each storey, stairs between them, a ladder to the roof"""
    f = B.fine
    m = IRON()
    a, b, D = u - 1.75, u + 1.75, 1.15
    Z = [15.7, 19.3, 24.4, 27.9, 31.4, 35.7, 39.3, 42.9, 46.9]
    with B.paint(raw("#6d695d"), 0):
        for i, z in enumerate(Z):
            d0 = .1 if z < 31 else .15
            w.slab(a, b, z, z + .06, d0, D, m, "FTBLR" if f else "FB")
            for q in (.55, 1.0):
                w.slab(a, b, z + q, z + q + .035, D - .03, D, m, "FT" if f else "F")
                if f:
                    for s in (a, b - .03):
                        w.slab(s, s + .03, z + q, z + q + .035, d0, D, m, "LRT")
            if f:
                for k in range(9):
                    v = a + (b - a) * k / 8
                    w.slab(v - .012, v + .012, z, z + 1.0, D - .02, D, m, "FLR" if k in (0, 8) else "F")
                for s in (a + .1, b - .1):
                    beam(B, w.P(s, z, D - .1), w.P(s, z - .85, .06), .05, .05, m)
            if i + 1 < len(Z):  # stair
                zz = Z[i + 1]
                s = 1 if i % 2 else -1
                p0, p1 = u - s * 1.2, u + s * 1.0
                for e in (.45, .98):
                    beam(B, w.P(p0, z + .05, e), w.P(p1, zz, e), .04, .16, m, faces=(0, 1, 2, 3) if f else (0, 2), chamfer=0)
                if f:
                    n = 11
                    for k in range(1, n):
                        t = k / n
                        v, y = p0 + (p1 - p0) * t, z + (zz - z) * t
                        w.slab(v - .11, v + .11, y, y + .025, .45, .98, m, "FTB")
                    beam(B, w.P(p0, z + 1.0, .98), w.P(p1, zz + .9, .98), .035, .035, m, chamfer=0)
        for s in (-.22, .22):
            beam(B, w.P(b - .5 + s, 46.9, 1.12), w.P(b - .5 + s, 57.2, 1.22), .035, .05, m, chamfer=0)
        if f:
            for z in np.arange(47.3, 57, .4):
                w.slab(b - .72, b - .28, z, z + .03, 1.13, 1.16, m, "FTB")


def build(B):
    e, p, m = fronts(B)
    g = lambda w: (lambda u: ground(*w.P(u, 0)[:2]))
    tower(B)
    note("tower")
    for w, n, names, door, pn in ((e, 4, ["OPTICIAN", None, "SHOEMAKER", "TEA ROOM"], None, (None, "STATIONERS")),
                                  (p, 8, ["LUGGAGE", "HATTER", None, "WATCHES", "RECORDS", None, "CABLE CAR CANDIES", "UMBRELLAS"], None, ("STATIONERS", None)),
                                  (m, 5, ["LEATHER GOODS", "PERFUMES", None, "TOY TRAINS", "CAMERAS"], 2, (None, "FLORIST"))):
        zz = g(w)
        pavilion(B, w, 0, PW, zz(PW / 2), pn[0], True)
        pavilion(B, w, w.L - PW, w.L, zz(w.L - PW / 2), pn[1], False)
        with B.paint(ST, .03):  # sides of the pavilions
            for u, k in ((PW, "R"), (w.L - PW, "L")):
                w.slab(u - (.02 if k == "R" else 0), u + (.02 if k == "L" else 0), -.3, 53, 0, PO, A(), k)
        middle(B, w, PW, w.L - PW, n, zz, names, door)
    escape(B, p, p.L - PW - 1.2 - 2.4)
    escape(B, e, 14.0)
    note("fronts")
    bands(B)
    roofs(B)
    note("roofs")


def far(B):
    F = far_mat()
    P = around(10)
    B.band(P, [(0, -.5), (0, 10.7), (.38, 12.4), (0, 12.7), (0, 20.1), (.82, 20.9), (0, 21.1), (0, 31.5), (.8, 33.2), (0, 33.5), (0, 43.3), (.6, 44.5), (0, 44.8), (0, 52.4), (1.05, 53.2), (1.05, 53.6), (.2, 53.8), (.28, 56.45), (-.35, 56.5), (-.35, 53)], F, closed=False)
    roofs(B, F)


def note(s):
    log(s)


def night():
    """light behind the giant columns, on the frieze under the cornice, under the canopy and the awnings"""
    L = []
    o = Round(None, *C, R, AP, AM, 1)
    U = lambda a, r=R: math.radians(a - AP) * r
    for a in (-62, 0, 62):
        L.append(dict(at=o.P(U(MID + a), 21.1, .1), to=o.P(U(MID + a), 30, -.5), area=(3.2, .2), lm=6240, color="#ffd9a4"))
        L.append(dict(at=o.P(U(MID + a), 44.75, .5), to=o.P(U(MID + a), 52, -.3), area=(4.0, .2), lm=6240, color="#ffd9a4"))
    for a in (-31, 31):
        L.append(dict(at=o.P(U(MID + a), 33.6, .75), to=o.P(U(MID + a), 43, -.1), cd=9240, cone=62, blend=1.0, size=.1, color="#ffd9a4"))
        L.append(dict(at=o.P(U(MID + a), 12.7, .4), to=o.P(U(MID + a), 20, -.1), cd=3300, cone=80, blend=1.0, size=.1, color="#ffd9a4"))
    for a in range(-60, 61, 20):
        L.append(dict(at=o.P(U(MID + a), 3.8, .8), to=o.P(U(MID + a), 0, .9), area=(1.5, .5), lm=1500, color="#ffe2bc"))
    for w, n in zip(fronts(None), (4, 8, 5)):
        for u in (PW / 2, w.L - PW / 2):
            L.append(dict(at=w.P(u, 21.1, .3), to=w.P(u, 30, -.4), area=(3.0, .2), lm=5520, color="#ffd9a4"))
            L.append(dict(at=w.P(u, 44.75, .7), to=w.P(u, 52, -.1), area=(4.0, .2), lm=5520, color="#ffd9a4"))
        p = (w.L - 2 * PW) / n
        for i in range(n):
            u = PW + p * (i + .5)
            L.append(dict(at=w.P(u, 3.6, .1), to=w.P(u, 0, 1.4), area=(4.2, .3), lm=1300, color="#ffe2bc"))
            L.append(dict(at=w.P(PW + p * i, 44.75, .5), to=w.P(PW + p * i, 52, -.2), cd=1540, cone=90, blend=1.0, size=.1, color="#ffd9a4"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 12, .42)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=1.25, repairs=.7, blocks=(1.5, .75, .035), q=62))
V = [(-70, 20, 110, (0, 0, 24), 50), (-60, 6, 62, (-30, -28, 24), 60), (120, 60, -130, (0, 0, 24), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-68, -78, 1.7), (-27, -24, 26), 64, 0), ((-43.5, -44, 1.7), (-33, -31, 5.0), 82, 0), ((14, -46, 1.7), (-3, -35, 6.5), 82, 0), ((-46, -52, 30), (-29, -29, 27), 62, 0), ((-52, -6, 1.7), (-24, -2, 22), 80, 0),
        ((-68, -78, 1.7), (-27, -24, 26), 64, 1), ((-43.5, -44, 1.7), (-33, -31, 5.0), 82, 1), ((90, 60, 95), (0, 0, 30), 50, 0), ((-2, -43, 1.7), (-4.4, -35, 4.4), 80, 0), ((-26, -44, 14), (-20, -35, 14), 74, 0), ((-80, 20, 110), (0, 0, 40), 46, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["pane", "sash", "courses", "arch_top", "key", "medallion", "pilaster", "giant", "arcbay", "console", "storefront", "tower", "pavilion", "middle", "bands", "roofs", "escape", "letters", "pavilion_street", "shop", "awning"], globals())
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
        look(ob, "flood_building", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[tuple(float(v) for v in p) for p in around(8)] + [(XR, -17.2), (19.41, -17.21), (27.4, -4.9)], extrude=2.2, reach=4.5, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
