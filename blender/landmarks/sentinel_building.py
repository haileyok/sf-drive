"""Sentinel Building (Columbus Tower), 1907, Columbus Avenue and Kearny Street: six storeys of copper bays on a wedge of cream brick, a round corner tower with a ribbed cupola.

  tools/b.sh sentinel_building.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Walls, bays, sills (every 3.4 m), cornices and cupola from the lidar of 2023; everything smaller from photographs. The side on Columbus Avenue is known from the lidar only.
The café on the ground floor has an invented name."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("sentinel_building", 958.2, 2030.55, 0.0, 9.8, "lidar 2023; front = the round tower, looking north", lots=(46496,))
CU = lambda: sheet_mat("lm_copper", 2.4, base="patina")
BR = lambda: sheet_mat("lm_whitebrick", 1.28, base="whitebrick")
WD = lambda: sheet_mat("lm_ladywood", 1.6, base="ladywood")
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
GILT = lambda: plain("lm_gilt_ball", "#c9a24a", .3, .9)
C0, C1, C2 = (1, 1, 1), (.86, .9, .88), (.62, .68, .66)        # copper: walls, mouldings, where no rain comes
CREAM, OAK, BLACK, RED = raw("#ece5d2"), raw("#94683a"), raw("#1b1d1f"), raw("#7f1a24")
RM = Rooms(97, .38, .55)
Z = [6.15, 9.55, 13.0, 16.35, 19.8, 23.1]       # sills
HH = 2.05                                       # height of the windows
Z0, ZC = 4.86, 25.95                            # foot of the copper, foot of the main cornice
C, RT = (5.93, -8.6), 1.88
R0, R1, L1, L0 = (6.632, -6.80), (4.08, 6.64), (-10.55, 4.374), (4.129, -8.254)      # wall on Kearny Street from the tower to the back, wall on Columbus Avenue from the back to the tower
A0, A1 = -191.0, 68.7                           # the tower between the two walls
AX = [-164, -112, -60, -8, 44]                  # its windows


# ------------------------------------------------------------------ copper

def belt(B, path, i, closed=False):
    """moulding, frieze and sill between two storeys; i = the storey over it, 0 = the foot of all"""
    s = Z[i]
    h = s - 1.35 if i else 0
    foot = [(-.30, Z0 - .02), (.04, Z0), (.15, Z0 + .07), (.20, Z0 + .18), (.17, Z0 + .29), (.06, Z0 + .36), (.04, Z0 + .40)]
    head = [(-.01, h - .02), (.05, h), (.05, h + .06), (.09, h + .10), (.16, h + .20), (.17, h + .27), (.10, h + .34), (.04, h + .37)]
    sill = [(.04, s - .24), (.09, s - .20), (.16, s - .11), (.19, s - .03), (.19, s + .02), (-.02, s + .06)]
    with B.paint(C1, .04):
        B.band(path, (head if i else foot) + sill, CU(), closed=closed)


def crown_bay(B, path):
    h = Z[4] + HH + .02
    with B.paint(C1, .04):
        B.band(path, [(-.01, h - .02), (.05, h), (.09, h + .08), (.17, h + .20), (.17, h + .28), (.06, h + .36), (.05, h + .62), (.12, h + .68), (.24, h + .86), (.30, h + .92), (.30, h + 1.04), (.06, h + 1.12)], CU(), closed=False)


OG = [(-.5, 0), (-.5, .46), (-.46, .60), (-.36, .74), (-.22, .83), (-.09, .90), (-.03, .96), (0, 1.03)]
OG += [(-x, y) for x, y in OG[-2::-1]]


def frieze(B, w, u0, u1, i):
    """between the mouldings: pointed arches in the upper storeys, small torches in the two lowest"""
    if not B.fine or u1 - u0 < .3:
        return
    lo = Z[i] - .96 if i else Z0 + .42
    H = Z[i] - .26 - lo
    m = CU()
    if i < 2:
        n = max(1, round((u1 - u0) / .50))
        with B.paint(C2, .05):
            for k in range(n):
                c = u0 + (u1 - u0) * (k + .5) / n
                w.slab(c - .025, c + .025, lo + .06, lo + H - .20, .04, .085, m, "FLRB")
                w.slab(c - .085, c + .085, lo + H - .24, lo + H - .18, .04, .10, m, "FLRTB")
                w.slab(c - .055, c + .055, lo + H - .18, lo + H - .05, .04, .11, m, "FLRTB")
                w.slab(c - .05, c + .05, lo + .18, lo + .24, .04, .10, m, "FLRTB")
        return
    n = max(1, round((u1 - u0) / .43))
    W = (u1 - u0) / n
    with B.paint(C1, .05):
        for k in range(n):
            c = u0 + W * (k + .5)
            rim(B, w, [(c + x * W * .92, lo + .01 + y * (H - .06)) for x, y in OG], [(0, .042), (.0, .09), (-.035, .09), (-.05, .042)], m)


def rib(B, w, u, i, b=.085, d=.085, z1=None):
    """a thin shaft beside a window, with foot and head"""
    z, m = Z[i], CU()
    q = "FLR" if B.fine else "F"
    t = z1 or z + HH + .02
    w.slab(u - b / 2, u + b / 2, z + .04, t, 0, d, m, q)
    if B.fine:
        w.slab(u - b * .85, u + b * .85, z + .04, z + .24, 0, d + .035, m, "FLRT")
        w.slab(u - b * .75, u + b * .75, t - .13, t, 0, d + .025, m, "FLRB")


def storey(B, w, i, wins, u0=0.0, u1=None, ribs=(), wide=()):
    """copper wall of one storey with its windows (middle, half width); ribs: places of single shafts; wide: (a, b) fluted piers"""
    u1 = w.L if u1 is None else u1
    m, z = CU(), Z[i]
    f = B.fine
    H = [(c - h, c + h, z + .05, z + HH) for c, h in wins]
    with B.paint(C0, .05):
        B.opening(w, (u0, u1), (z, z + HH + .04), H, m, 0, .13)
        for a, b in wide:
            w.slab(a, b, z + .04, z + HH, 0, .045, m, "FLR" if f else "F")
        for u in ribs:
            rib(B, w, u, i)
        for a, b in wide:
            if f:
                for k in range(1, 3):
                    u = a + (b - a) * k / 3
                    w.slab(u - .035, u + .035, z + .10, z + HH - .06, .045, .075, m, "FLR")
        if f:
            for a, b, z0, z1 in H:
                for s, e in ((a - .07, a), (b, b + .07)):
                    w.slab(s, e, z0, z1, 0, .05, m, "FLR")
                w.slab(a - .07, b + .07, z1 - .01, z1 + .05, 0, .06, m, "FLRB")
    for a, b, z0, z1 in H:
        B.window(w, a, b, z0, z1, -.12, RM(), TIN(), OAK, (), (.49,), .065, .06, None, .05)
    # wall under the window head, behind the mouldings
    with B.paint(C1, .04):
        zb = Z[i - 1] + HH + .04 if i else Z0
        w.rect(u0, u1, zb, z, m)


def tower(B):
    f = B.fine
    w = Round(B, *C, RT, A0, A1, step=.55 if f else 1.1)
    k = math.pi / 180 * RT
    ax = [(a - A0) * k for a in AX]
    h = .52
    path = arcpts(*C, RT, A0, A1, 24 if f else 12)
    ribs, wide = [], []
    ed = [0] + [x for a in ax for x in (a - h, a + h)] + [w.L]
    for a, b in zip(ed[::2], ed[1::2]):
        if b - a > .5:
            ribs += [a + .15, b - .15]
            wide.append((a + .27, b - .27))
    for i in range(6):
        storey(B, w, i, [(a, h) for a in ax], ribs=ribs, wide=wide)
        belt(B, path, i)
        for a in ax:
            frieze(B, w, a - h - .06, a + h + .06, i)
        for a, b in wide:                       # the piers run on through the frieze
            lo = Z[i] - .96 if i else Z0 + .42
            with B.paint(C1, .05):
                for u in (a - .08, a + .10, b - .10, b + .08):
                    w.slab(u - .04, u + .04, lo, Z[i] - .25, .04, .085, CU(), "FLR" if f else "F")
    n = 48 if f else 20
    with B.paint(C2, .03):
        B.lathe([(1.2, Z0 + .02), (RT - .25, Z0 - .02)][::-1], CU(), n, (*C, 0))
    # frieze with panels, main cornice
    h0 = Z[5] + HH + .02
    lip = [(3.12, 27.02), (3.16, 27.10), (3.16, 27.30), (3.24, 27.42), (3.24, 27.52), (2.4, 27.72), (1.95, 27.74)]
    with B.paint(C1, .03):
        B.lathe([(RT, h0 - .02), (RT + .05, h0), (RT + .10, h0 + .08), (RT + .15, h0 + .18), (RT + .10, h0 + .26), (RT + .03, h0 + .28), (RT + .03, 26.02), (RT + .09, 26.06), (RT + .14, 26.14), (RT + .14, 26.2)], CU(), n, (*C, 0))
    with B.paint(C2, .03):
        B.lathe([(RT + .14, 26.2), (RT + .30, 26.32), (RT + .52, 26.42), (RT + .60, 26.52), (RT + .60, 26.60), (RT + .95, 26.78), (3.02, 26.86), (3.05, 26.98)] + lip[:1], CU(), n, (*C, 0))
    with B.paint(C0, .03):
        B.lathe(lip, CU(), n, (*C, 0))
        if f:
            W = Round(B, *C, RT + .03, A0, A1, step=.55)
            kk = W.L / w.L
            for a in ax:
                rim(B, W, [(a * kk - .5, h0 + .36), (a * kk + .5, h0 + .36), (a * kk + .5, 25.94), (a * kk - .5, 25.94)], [(0, 0), (.01, .035), (.05, .035), (.06, 0)], CU(), True)
            g = Round(B, *C, 3.16, -200, 78, step=.6)
            g.repeat(0, g.L, 96, .07, 27.12, 27.28, 0, .03, CU(), "FLR")
    # drum with its little windows
    D = 1.93
    r = Round(B, *C, D, -180, 180, step=.4 if f else 1.2)
    p = r.L / 8
    hs = [(p * (j + .5) - .38, p * (j + .5) + .38, 28.02, 28.50) for j in range(8)]
    with B.paint(C0, .05):
        B.opening(r, (0, r.L), (27.7, 28.8), hs, CU(), 0, .14)
        for j in range(8):
            for s in (-.14, .14):
                u = p * j + s
                r.slab(max(0, u - .07), u + .07, 27.76, 28.74, 0, .08, CU(), "FLR" if f else "F") if u > .07 else None
            if f:
                rim(B, r, [(hs[j][0], 28.02), (hs[j][1], 28.02), (hs[j][1], 28.50), (hs[j][0], 28.50)], [(0, 0), (0, .05), (-.09, .05), (-.11, 0)], CU(), True)
    for a, b, c, d in hs:
        B.window(r, a, b, c, d, -.13, RM(w=.8), TIN(), OAK, (.33, .67), (), .05, .05, None, .035)
    with B.paint(C1, .03):
        B.lathe([(D, 28.74), (D + .05, 28.78), (D + .22, 28.88), (D + .30, 28.98), (D + .30, 29.10), (D + .38, 29.2), (D + .38, 29.26), (D - .02, 29.38)], CU(), n, (*C, 0))
    # cupola, two rings, gilt cap, needle
    dome = [(1.93, 29.36), (1.90, 29.60), (1.82, 29.95), (1.68, 30.30), (1.50, 30.62), (1.27, 30.94), (1.02, 31.22), (.86, 31.38)]
    with B.paint((1.12, 1.08, 1.10), .03):
        B.lathe(dome, CU(), n, (*C, 0))
    with B.paint(C1, .03):
        B.lathe([(.86, 31.38), (.80, 31.46), (.80, 31.62), (.90, 31.70), (1.08, 31.86), (1.15, 31.96), (1.15, 32.08), (1.06, 32.16), (.78, 32.26), (.70, 32.36), (.66, 32.62), (.72, 32.72), (.88, 32.86), (.92, 32.94), (.92, 33.04), (.84, 33.12), (.56, 33.22), (.52, 33.28)], CU(), n * 2 // 3, (*C, 0))
        for j in range(8):
            for s in (-1, 1):
                a = math.radians(45 * j + 22.5 + s * 5.5)
                q = [(C[0] + (r_ + .012) * math.cos(a + s * .10 * (1 - r_ / 1.93)), C[1] + (r_ + .012) * math.sin(a + s * .10 * (1 - r_ / 1.93)), z) for r_, z in dome]
                if f:
                    B.tube(q, .024, CU(), 5)
    B.lathe([(.52, 33.28), (.50, 33.46), (.42, 33.62), (.28, 33.74), (.18, 33.84), (.17, 34.02), (.26, 34.12), (.36, 34.20), (.38, 34.27), (.34, 34.34), (.16, 34.44), (.07, 34.50), (.05, 34.6)], GILT(), 20 if f else 8, (*C, 0))
    with B.paint(raw("#8d9088"), 0):
        B.cyl((*C, 34.55), (*C, 36.40), .035, .012, IRON(), 6 if f else 3)
        if f:
            B.sphere((*C, 36.43), .05, IRON(), 6, 4)
            for j in range(8):                  # floodlights round the cupola
                a = math.radians(45 * j)
                e = lambda r_, z: (C[0] + r_ * math.cos(a), C[1] + r_ * math.sin(a), z)
                B.tube([e(2.20, 29.24), e(2.42, 29.52)], .016, IRON(), 5)
                floodlight(B, Vector(e(2.42, 29.60)), (math.cos(a), math.sin(a), 0), .8)


def rect_bay(B, w, s0, s1, pr, rows=5):
    """box of copper: two windows in front, a narrow one in each side"""
    P = lambda u, d: w.P(u, 0, d)[:2]
    ring = [P(s0, 0), P(s0, pr), P(s1, pr), P(s1, 0)]
    path = [P(s0, -.05), *ring[1:3], P(s1, -.05)]
    a, g, b = (Wall(B, p, q) for p, q in zip(ring, ring[1:]))
    L, m = g.L, g.L / 2
    for i in range(rows):
        storey(B, g, i, [(m - .72, .46), (m + .72, .46)], ribs=(.12, m - 1.30, m, m + 1.30, L - .12))
        for q in (a, b):
            storey(B, q, i, [(pr / 2, .27)], ribs=(.12, pr - .12) if q is a else (.12, pr - .12))
            frieze(B, q, .06, pr - .06, i)
        belt(B, path, i)
        frieze(B, g, .08, m - .07, i)
        frieze(B, g, m + .07, L - .08, i)
        if B.fine:
            lo = Z[i] - .96 if i else Z0 + .42
            with B.paint(C1, .05):
                for u in (.04, m, L - .04):
                    g.slab(u - .04, u + .04, lo, Z[i] - .25, .04, .085, CU(), "FLR")
    crown_bay(B, path)
    with B.paint(C2, .02):
        B.flat([ring], Z0 - .01, CU(), up=False)
        B.flat([ring], Z[5] - .03, CU())
    return g


def round_bay(B, w, c, half, sag, rows=5):
    """bow of copper with three windows"""
    r = (half * half + sag * sag) / (2 * sag)
    o = Vector(w.P(c, 0, sag - r)[:2])
    a = math.degrees(math.asin(half / r))
    n = math.degrees(math.atan2(w.n.y, w.n.x))
    g = Round(B, o.x, o.y, r, n - a, n + a, step=.5 if B.fine else 1.2)
    path = arcpts(o.x, o.y, r, n - a, n + a, 14 if B.fine else 7)
    m = g.L / 2
    for i in range(rows):
        storey(B, g, i, [(m - 1.30, .42), (m, .50), (m + 1.30, .42)], ribs=(m - 1.92, m - .71, m + .71, m + 1.92))
        belt(B, path, i)
        for u, v in ((.08, m - .73), (m - .66, m + .66), (m + .73, g.L - .08)):
            frieze(B, g, u, v, i)
        if B.fine:
            lo = Z[i] - .96 if i else Z0 + .42
            with B.paint(C1, .05):
                for u in (m - .70, m + .70):
                    g.slab(u - .04, u + .04, lo, Z[i] - .25, .04, .085, CU(), "FLR")
    crown_bay(B, path)
    with B.paint(C2, .02):
        B.flat([path], Z0 - .01, CU(), up=False)
        B.flat([path], Z[5] - .03, CU())
    return g


# ------------------------------------------------------------------ brick

def pair(B, w, c):
    """two windows of the top storey in one frame with round shoulders"""
    z0, z1, h = 23.28, 25.16, 1.22
    m = CU()
    with B.paint(C0, .04):
        w.slab(c - .11, c + .11, z0, z1, -.1, .05, m, "FLR" if B.fine else "F")
        path = [(c - h, z0 - .15), (c - h, z1 - .34)] + arc(c - h + .34, z1 - .34, .34, 180, 90, 4)[1:] + arc(c + h - .34, z1 - .34, .34, 90, 0, 4) + [(c + h, z0 - .15)]
        rim(B, w, path, [(.12, 0), (.12, .07), (.04, .10), (-.05, .07), (-.16, .05), (-.16, -.1)], m)
        w.slab(c - h - .12, c + h + .12, z0 - .22, z0, 0, .10, m, "FLRTB" if B.fine else "F")
    for s in (-1, 1):
        a, b = sorted((c + s * .11, c + s * (h - .10)))
        B.window(w, a, b, z0, z1 - .1, -.10, RM(), TIN(), OAK, (), (.5,), .065, .06, None, .05)


def lunette(B, w, c, u0, u1, z0, z1):
    """round arch with three lights over a bow"""
    h, zs = 1.28, 23.92
    f = B.fine
    m = CU()
    with B.paint(CREAM, .02):
        w.arch(c - h, c + h, 23.12, zs, BR(), .2, (rooms_mat(), RM(w=1)), u0, u1, z1, n=14 if f else 7)
        w.rect(u0, u1, z0, 23.12, BR())
    with B.paint(C0, .04):
        rim(B, w, [(c - h, 23.1), (c - h, zs)] + arc(c, zs, h, 180, 0, 14 if f else 7)[1:-1] + [(c + h, zs), (c + h, 23.1)], [(.17, 0), (.17, .08), (.10, .11), (.04, .08), (-.05, .06), (-.05, -.18)], m)
        for s in (-1, 1):
            w.slab(c + s * .50 - .06, c + s * .50 + .06, 23.12, zs + math.sqrt(h * h - .25) - .02, -.19, .03, m, "FLR" if f else "F")
    with B.paint(OAK, 0):
        t = TIN()
        w.slab(c - h, c + h, 24.12, 24.18, -.19, -.13, t, "FTB" if f else "F")
        w.slab(c - h, c + h, 23.12, 23.22, -.19, -.11, t, "FT" if f else "F")
        for s in (-1, 1):
            w.slab(c + s * .44 - .03, c + s * .44 + .03, 23.12, zs + 1.15, -.19, -.13, t, "FLR" if f else "F")


def brick(B, w, u0, u1, z0, z1, holes=()):
    with B.paint(CREAM, .02):
        B.opening(w, (u0, u1), (z0, z1), holes, BR(), 0, .2)


def walls(B):
    f = B.fine
    k, l = Wall(B, R0, R1), Wall(B, L1, L0)
    top = ZC + .1
    P2 = lambda c: [(c - 1.12, c - .11, 23.28, 25.06), (c + .11, c + 1.12, 23.28, 25.06)]
    # Kearny Street: box, bow, box
    brick(B, k, 0, 4.4, 4.5, top, P2(1.8))
    lunette(B, k, 6.15, 4.4, 7.9, 4.5, top)
    brick(B, k, 7.9, k.L, 4.5, top, P2(10.05))
    pair(B, k, 1.8)
    pair(B, k, 10.05)
    rect_bay(B, k, .2, 3.4, 1.0)
    round_bay(B, k, 6.15, 1.8, 1.1)
    rect_bay(B, k, 8.45, 11.65, 1.0)
    # Columbus Avenue, from the back: bow, bow, box, and the wall with the windows of the fire escape
    one = [(17.2 - .5, 17.2 + .5, z + .1, z + 2.0) for z in Z]
    back = [(1.7 - .5, 1.7 + .5, z + .1, z + 2.0) for z in Z]
    brick(B, l, 0, 3.5, 4.5, top, back)
    lunette(B, l, 5.42, 3.5, 7.4, 4.5, top)
    lunette(B, l, 10.67, 7.4, 12.6, 4.5, top)
    brick(B, l, 12.6, l.L, 4.5, top, P2(14.47) + one)
    pair(B, l, 14.47)
    round_bay(B, l, 5.42, 1.9, .95)
    round_bay(B, l, 10.67, 1.9, 1.1)
    rect_bay(B, l, 12.87, 16.07, 1.0)
    for a, b, z0, z1 in one + back:
        B.window(l, a, b, z0, z1, -.13, RM(), TIN(), OAK, (), (.5,), .065, .06, None, .05)
        with B.paint(C0, .04):
            l.slab(a - .1, b + .1, z0 - .12, z0, 0, .10, CU(), "FLRTB" if f else "F")
            if f:
                rim(B, l, [(a, z0), (a, z1), (b, z1), (b, z0)], [(.09, 0), (.09, .05), (0, .05), (0, -.13)], CU())
    # party wall at the back
    r = Wall(B, R1, L1)
    hs = [(u - .45, u + .45, z + .1, z + 1.7) for u in (3.2, 7.4, 11.6) for z in (Z[4], Z[5])]
    brick(B, r, 0, r.L, 8.0, 27.9, hs)
    for h in hs:
        B.window(r, *h, -.15, RM(), TIN(), OAK, (), (.5,), .065, .06, None, .05)
    # main cornice
    prof = [(0, ZC - .02), (.05, ZC), (.05, ZC + .30), (.12, ZC + .36), (.16, ZC + .46), (.30, ZC + .52), (.34, ZC + .62), (.34, ZC + .68), (.92, ZC + .80), (.96, ZC + .86), (.96, ZC + 1.06), (1.04, ZC + 1.12), (1.10, ZC + 1.30), (1.10, ZC + 1.42), (.1, ZC + 1.72), (-.3, ZC + 1.75)]
    for w in (k, l):
        a, b = w.P(0, 0)[:2], w.P(w.L, 0)[:2]
        with B.paint(C2, .03):
            B.band([a, b], prof[:9], CU(), closed=False, caps=False)
        with B.paint(C0, .04):
            B.band([a, b], prof[8:], CU(), closed=False)
        for u, s in ((0, 1), (w.L, -1)):        # its ends
            pts = [w.P(u, z, d) for d, z in prof]
            B.poly(pts[::s], CU())
        if f:
            with B.paint(C1, .03):
                w.repeat(.3, w.L - .3, round(w.L / .16), .075, ZC + 1.14, ZC + 1.28, 1.06, 1.12, CU(), "FLR")
        with B.paint(C1, .03):                  # pedestals over the axes
            for c in ((1.9, 6.15, 10.05) if w is k else (5.42, 10.67, 14.47)):
                for a_, b_, z0, z1, d in ((-.85, .85, ZC + 1.5, 28.42, .55), (-.98, .98, 28.42, 28.52, .68), (-.92, .92, 28.52, 28.70, .62)):
                    w.slab(c + a_, c + b_, z0, z1, .55 - d, .05 + d, CU(), "FLRTB" if f else "FLRT")
    # roof
    O = [R0, R1, L1, L0]
    q = Vector((-.6, .3))
    I = [tuple(q + (Vector(p) - q) * s) for p, s in zip(O, (.42, .32, .36, .42))]
    with B.paint(raw("#6d6f6c"), .03):
        for (a, b), (c, d) in zip(zip(O, O[1:] + O[:1]), zip(I, I[1:] + I[:1])):
            B.poly([(*a, 27.68), (*b, 27.68), (*d, 30.4), (*c, 30.4)], M.roof)
        B.flat([I], 30.4, M.roof)
    with B.paint(CREAM, .03):
        B.box((-.1, 3.1, 31.4), (2.2, 2.6, 2.6), M.stucco, faces="xXyYZ")
        B.box((.1, 1.2, 31.9), (.8, .7, 3.6), M.stucco, faces="xXyYZ")
    # rain pipe at the end on Kearny Street
    with B.paint(CREAM, 0):
        x = 12.6
        B.tube([k.P(x, ZC + .3, .10), k.P(x, 5.0, .10)], .055, TIN(), 8 if f else 4)
        if f:
            k.slab(x - .13, x + .13, ZC - .15, ZC + .12, 0, .22, TIN(), "FLRTB")
            for z in np.arange(6.5, 25, 2.4):
                k.slab(x - .09, x + .09, z, z + .06, .0, .165, TIN(), "FLRTB")


# ------------------------------------------------------------------ iron

def escape(B):
    """fire escape before the box on Columbus Avenue"""
    f = B.fine
    w = Wall(B, L1, L0)
    a, b, d0, d1 = 12.5, 18.1, 1.06, 1.88
    m = IRON()
    bar = lambda p, q, t=.03, n=4: B.tube([p, q], t, m, n)
    with B.paint(raw("#1d2124"), 0):
        for i, z in enumerate(Z):
            y = z - .10
            if not f:
                w.slab(a, b, y - .08, y, d0, d1, m, "FBT")
                w.rect(a, b, y + .95, y + 1.0, m, d1)
                w.rect(a, b, y + .45, y + .49, m, d1)
                continue
            for d in np.linspace(d0, d1, 6):    # floor of flat bars
                w.slab(a, b, y - .05, y, d - .022, d + .022, m, "FTB")
            for u in np.linspace(a, b, 8):
                w.slab(u - .03, u + .03, y - .10, y - .05, 0 if u > 16.2 else d0 - .1, d1, m, "FLRB")
            for d in np.linspace(.1, d0 - .1, 5):
                w.slab(16.3, b, y - .05, y, d - .022, d + .022, m, "FTB")
            for h, t in ((1.0, .024), (.52, .014)):
                pts = [w.P(a, y + h, d0), w.P(a, y + h, d1), w.P(b, y + h, d1), w.P(b, y + h, .02)]
                B.tube(pts, t, m, 5)
            n = 26
            for k in range(n + 1):
                u = a + (b - a) * k / n
                w.slab(u - .009, u + .009, y, y + 1.0, d1 - .009, d1 + .009, m, "FLR")
            for k in range(5):
                d = d0 + (d1 - d0) * k / 5
                w.slab(a - .009, a + .009, y, y + 1.0, d - .009, d + .009, m, "FLR")
            for k in range(10):
                d = d1 * k / 10
                w.slab(b - .009, b + .009, y, y + 1.0, d - .009, d + .009, m, "FLR")
        # flights, by turns to the left and to the right
        for i in range(5):
            z0, z1 = Z[i] - .1, Z[i + 1] - .1
            u0, u1 = (13.4, 15.7) if i % 2 else (15.7, 13.4)
            for d in (1.25, 1.78):
                p, q = w.P(u0, z0, d), w.P(u1, z1, d)
                beam(B, p, q, .035, .12, m, chamfer=0) if f else B.tube([p, q], .05, m, 3)
                if f:
                    B.tube([w.P(u0, z0 + .85, d), w.P(u1, z1 + .85, d)], .016, m, 4)
            if f:
                n = 14
                for k in range(1, n):
                    u, z = u0 + (u1 - u0) * k / n, z0 + (z1 - z0) * k / n
                    w.slab(u - .09, u + .09, z - .012, z + .012, 1.25, 1.78, m, "FTB")
        # ladder with hoops up to the roof
        u = 17.6
        for s in (-.22, .22):
            bar(w.P(u + s, Z[5] - .1, 1.25), w.P(u + s, 28.3, 1.25), .02)
        if f:
            for z in np.arange(Z[5] + .3, 28.2, .3):
                bar(w.P(u - .22, z, 1.25), w.P(u + .22, z, 1.25), .011, 4)
            for z in np.arange(25.3, 28.4, .62):
                B.tube([w.P(u + .36 * math.cos(t), z, 1.28 + .55 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], .013, m, 4)
            for t in np.linspace(.3, math.pi - .3, 5):
                bar(w.P(u + .36 * math.cos(t), 25.3, 1.28 + .55 * math.sin(t)), w.P(u + .36 * math.cos(t), 28.3, 1.28 + .55 * math.sin(t)), .010, 4)


# ------------------------------------------------------------------ the café

def panel(B, w, u0, u1, z0, z1, d=0.0):
    """a sunk field in the black woodwork"""
    if B.fine:
        rim(B, w, [(u0, z0), (u1, z0), (u1, z1), (u0, z1)], [(0, d), (.0, d + .022), (.035, d + .022), (.055, d)], WD(), True)


ZH = 3.47


def front(B, w, u0, u1, z0, key, door=False):
    """one field of the front: pilaster, panelled foot, window, small panes over it"""
    f = B.fine
    m = WD()
    a, b = u0 + .13, u1 - .13
    zs, zh = z0 + .74, ZH         # the lintels lie level, the pavement falls to the back
    with B.paint(BLACK, .02):
        w.slab(u0 - .13, u0 + .13, z0 - .9, 4.5, 0, .10, m, "FLR" if f else "F")
        if f:
            w.slab(u0 - .16, u0 + .16, z0 - .9, z0 + .22, 0, .13, m, "FLRT")
            w.slab(u0 - .16, u0 + .16, ZH + .02, ZH + .12, 0, .14, m, "FLRTB")
        if door:
            w.rect(a, b, z0 - .9, z0, m)
        else:
            w.rect(a, b, z0 - .9, zs, m)
            w.slab(a, b, zs - .04, zs + .05, 0, .11, m, "FLRTB" if f else "F")
            for c in (a + (b - a) * .25, a + (b - a) * .75):
                panel(B, w, c - (b - a) * .21, c + (b - a) * .21, z0 + .16, zs - .14)
        w.slab(a, b, zh, zh + .13, -.1, .04, m, "FTB" if f else "F")
        w.rect(a, b, zh + .80, 4.55, m)
    st = Store(key, (a + b) / 2, z0, "TEA ROOM")
    if door:
        for s, (p, q) in enumerate(((a, (a + b) / 2), ((a + b) / 2, b))):
            B.window(w, p, q, z0 + .02, zh, -.08, st, m, BLACK, (), (.36,), .13, .07, None, .08)
            if f:
                with B.paint(raw("#b08a3c"), 0):
                    u = q - .19 if s == 0 else p + .19
                    B.tube([w.P(u, z0 + .85, .03), w.P(u, z0 + 1.25, .03)], .016, GILT(), 6)
        with B.paint(raw("#8b8780"), 0):
            w.slab(a - .1, b + .1, z0 - .9, z0 + .02, -.1, .32, M.granite, "FLRT")
    else:
        B.window(w, a, b, zs + .05, zh, -.09, st, m, BLACK, (.5,), (), .08, .07, None, .06)
    B.window(w, a, b, zh + .13, zh + .80, -.09, st, m, BLACK, (.2, .4, .6, .8), (), .05, .06, None, .035)
    if f:
        with B.paint(BLACK, .02):       # the frames stand back from the wood round them
            w.reveal(a, b, z0 if door else zs + .05, zh, 0, -.10, m, "LRT" if door else "LRTB")
            w.reveal(a, b, zh + .13, zh + .80, 0, -.10, m, "LRTB")


def board(B, w, c, z0):
    """framed menu beside the door"""
    m = WD()
    with B.paint(RED, 0):
        w.slab(c - .36, c + .36, z0 + .55, z0 + 2.10, 0, .05, m, "FLRTB")
    with B.paint(BLACK, 0):
        rim(B, w, [(c - .36, z0 + .55), (c + .36, z0 + .55), (c + .36, z0 + 2.10), (c - .36, z0 + 2.10)], [(0, .05), (0, .08), (-.05, .08), (-.05, 0)], m, True)
    if B.fine:
        with B.paint(raw("#d2ac5a"), 0):
            g = plain("lm_letters", "#ffffff", .4, .2)
            letters(B, w, "MENU", c - .20, z0 + 1.88, .11, .051, .056, g, g, width=.40, back=False)
            r = random.Random(int(c * 100))
            for k in range(12):
                z = z0 + 1.76 - .095 * k
                if k % 5 == 4:
                    continue
                h = .11 + .15 * r.random()
                w.rect(c - h, c + h, z, z + .022, g, .053)


def cafe(B):
    f = B.fine
    k, l = Wall(B, R0, R1), Wall(B, L1, L0)
    # the two sides
    us = np.linspace(.9, 13.3, 6)
    for i, (a, b) in enumerate(zip(us, us[1:])):
        front(B, k, a, b, 1.18 - .040 * (a + b) / 2, f"k{i}", i == 3)
    vs = np.linspace(1.0, 17.9, 8)
    for i, (a, b) in enumerate(zip(vs, vs[1:])):
        front(B, l, a, b, .05 + .0525 * (a + b) / 2, f"l{i}", i == 2)
    with B.paint(BLACK, .02):
        for w, u in ((k, 13.3), (l, 17.9)):
            w.slab(u - .13, u + .13, -.8, 4.5, 0, .10, WD(), "FLR")
        k.rect(0, .9, -.8, 4.55, WD())
        k.rect(13.3, k.L, -.8, 4.55, WD())
        l.rect(0, 1.0, -.8, 4.55, WD())
        l.rect(17.9, l.L, -.8, 4.55, WD())
    # foot of the tower: eight flat sides, the door in the middle
    n = 6
    v = [(C[0] + 1.86 * math.cos(math.radians(-60 + 45 * (j - 3))), C[1] + 1.86 * math.sin(math.radians(-60 + 45 * (j - 3)))) for j in range(n + 1)]
    W = [Wall(B, p, q) for p, q in zip(v, v[1:])]
    L = W[0].L
    for j, w in enumerate(W):
        with B.paint(BLACK, .02):
            w.slab(-.06, .17, -.8, 4.9, -.1, .06, WD(), "FLR")
            w.slab(w.L - .17, w.L + .06, -.8, 4.9, -.1, .06, WD(), "FLR")
        if j in (2, 3):
            front(B, w, .02, w.L - .02, 1.26, f"t{j}", True)
            with B.paint(BLACK, .02):
                w.rect(0, w.L, 4.5, 4.9, WD())
        else:
            with B.paint(BLACK, .02):
                w.rect(0, w.L, -.8, 4.9, WD())
                panel(B, w, .22, w.L - .22, 1.30, 1.66)
            board(B, w, w.L / 2, 1.22)
    awning(B, k, l)


def meet(p, n, q, m):
    """where two lines (point, normal) cross"""
    a, b = n.dot(p), m.dot(q)
    D = n.x * m.y - n.y * m.x
    return ((a * m.y - b * n.y) / D, (n.x * b - m.x * a) / D)


def awning(B, k, l):
    f = B.fine
    t = math.radians(-60)
    n = Vector((math.cos(t), math.sin(t)))
    c = Vector(C) + n * 1.95
    a, b = meet(Vector(L1), l.n, c, n), meet(c, n, Vector(R0), k.n)
    path = [l.P(3.4, 0)[:2], a, b, k.P(13.2, 0)[:2]]
    O, zt, zo, zv = 1.45, 4.74, 3.86, 3.42
    with B.paint(RED, .02):
        B.band(path, [(O, zv), (O, zo), (.06, zt)], CLOTH(), closed=False, caps=True)
    A = Wall(B, a, b)
    e = O * math.tan(math.radians(35.4))
    front_ = Wall(B, A.P(-e, 0, O)[:2], A.P(A.L + e, 0, O)[:2])
    if f:
        g = plain("lm_letters", "#ffffff", .4, .2)
        with B.paint(raw("#d9ab4a"), 0):
            wd = min(3.6, front_.L - .5)
            letters(B, front_, "CAFE SENTINEL", front_.L / 2 - wd / 2, 3.53, .24, .004, .008, g, g, width=wd, back=False)
            letters(B, k, "CAFE SENTINEL", 6.4, 3.53, .22, O + .004, O + .008, g, g, width=3.0, back=False)
            letters(B, l, "CAFE SENTINEL", 8.6, 3.53, .22, O + .004, O + .008, g, g, width=3.0, back=False)
        with B.paint(raw("#24272a"), 0):
            for w, u0, u1 in ((k, 1.6, 13.2), (l, 3.4, 16.2)):
                for u in np.arange(u0, u1 + .01, (u1 - u0) / 5):
                    B.tube([w.P(u, zo - .02, O - .02), w.P(u, zt - .05, .08)], .014, IRON(), 5)
                    B.tube([w.P(u, zo - .02, O - .02), w.P(u, 3.5, .06)], .014, IRON(), 5)
        # floodlights under the copper
        with B.paint(raw("#2b332f"), 0):
            for p, d in floods(k, l):
                q = Vector(p) + Vector(d) * .0
                r = Vector(p) - Vector((d[0], d[1], 0)) * .5
                B.tube([r, (p[0], p[1], p[2] - .05)], .014, IRON(), 5)
                floodlight(B, q, (d[0], d[1], 0))


def floodlight(B, q, out, k=1.0):
    """a round housing that looks up at the wall; `out` points away from the wall"""
    t = (Vector((0, 0, .92)) - Vector(out) * .40).normalized()
    s = 16 if B.fine else 5
    B.cyl(q - t * .10 * k, q + t * .06 * k, .062 * k, .082 * k, IRON(), s, True, True)
    if B.fine:
        B.cyl(q + t * .055 * k, q + t * .085 * k, .096 * k, .096 * k, IRON(), s, True, True)
        B.cyl(q - t * .135 * k, q - t * .10 * k, .034 * k, .050 * k, IRON(), 12, True, True)


def floods(k, l):
    """places of the lamps that shine up the copper: (point, direction away from the wall)"""
    o = []
    for w, us, d in ((k, (.5, 2.6, 5.0, 7.2, 8.9, 11.2), 1.42), (l, (4.2, 6.6, 9.4, 11.9, 13.4, 15.6), 1.42)):
        o += [(w.P(u, Z0 + .10, d), (w.n.x, w.n.y, 0)) for u in us]
    for a in (-138, -112, -86, -60, -34, -8, 18):
        n = (math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
        o.append(((C[0] + n[0] * 2.62, C[1] + n[1] * 2.62, Z0 + .10), n))
    return o


def foot_():
    return [R0, R1, L1, L0] + arcpts(*C, 1.9, -185, 62, 10)


def build(B):
    walls(B)
    if B.fine:      # the old lot was larger: paving where the ground doesn't reach the walls
        classic.pave_foot(B, S.name, foot_())
    log("walls")
    tower(B)
    log("tower")
    escape(B)
    cafe(B)
    log("cafe")


def far(B):
    F = far_mat()
    B.band([R0, R1, L1, L0], [(0, -.8), (0, 25.95), (1.0, 26.9), (1.1, 27.35), (0, 27.7)], F)
    O = [R0, R1, L1, L0]
    q = Vector((-.6, .3))
    I = [tuple(q + (Vector(p) - q) * .36) for p in O]
    for (a, b), (c, d) in zip(zip(O, O[1:] + O[:1]), zip(I, I[1:] + I[:1])):
        B.poly([(*a, 27.68), (*b, 27.68), (*d, 30.4), (*c, 30.4)], F)
    B.flat([I], 30.4, F)
    B.box((-.1, 3.1, 31.4), (2.2, 2.6, 2.6), F, faces="xXyYZ")
    k, l = Wall(B, R0, R1), Wall(B, L1, L0)
    for w, s0, s1, pr in ((k, .2, 3.4, 1.0), (k, 8.45, 11.65, 1.0), (l, 12.87, 16.07, 1.0)):
        w.slab(s0, s1, 4.86, 23.1, 0, pr + .06, F, "FLRTB")
    for w, c, h, s in ((k, 6.15, 1.8, 1.1), (l, 5.42, 1.9, .95), (l, 10.67, 1.9, 1.1)):
        r = (h * h + s * s) / (2 * s)
        o = Vector(w.P(c, 0, s - r)[:2])
        a, n = math.degrees(math.asin(h / r)), math.degrees(math.atan2(w.n.y, w.n.x))
        p = arcpts(o.x, o.y, r + .06, n - a, n + a, 6)
        B.band(p, [(0, 4.86), (0, 23.1)], F, closed=False)
        B.flat([p], 23.1, F)
        B.flat([p], 4.86, F, up=False)
    B.lathe([(1.7, -.8), (1.9, 4.86), (1.96, 5), (1.96, 26.2), (2.5, 26.6), (3.1, 26.95), (3.24, 27.45), (2.0, 27.75), (1.97, 28.8), (2.3, 29.0), (2.3, 29.25), (1.9, 29.6), (1.68, 30.3), (1.27, 30.94), (.82, 31.45), (1.15, 32.0), (.68, 32.4), (.92, 33.0), (.5, 33.3), (.18, 33.9), (.36, 34.25), (.04, 34.6), (.01, 36.4)], F, 14, (*C, 0))
    t = math.radians(-60)
    n = Vector((math.cos(t), math.sin(t)))
    c = Vector(C) + n * 1.95
    B.band([l.P(3.4, 0)[:2], meet(Vector(L1), l.n, c, n), meet(c, n, Vector(R0), k.n), k.P(13.2, 0)[:2]], [(0, 3.42), (1.45, 3.42), (1.45, 3.86), (.0, 4.74)], F, closed=False)
    w = l
    for z in Z:
        w.slab(12.5, 18.1, z - .2, z - .1, 1.0, 1.88, F, "FTB")


def night():
    """lamps under the copper and round the cupola, small ones on the crowns of the bays, warm light under the awning"""
    L = []
    B_ = None
    k, l = Wall(B_, R0, R1), Wall(B_, L1, L0)
    for p, d in floods(k, l):
        L.append(dict(at=p, to=(p[0] - d[0] * .55, p[1] - d[1] * .55, 15), cd=15000, cone=74, blend=1.0, size=.1, color="#f2fff4"))
    for j in range(8):
        a = math.radians(45 * j)
        L.append(dict(at=(C[0] + 2.52 * math.cos(a), C[1] + 2.52 * math.sin(a), 29.6), to=(C[0] + .7 * math.cos(a), C[1] + .7 * math.sin(a), 31.6), cd=3000, cone=120, blend=1.0, size=.1, color="#f4fff6"))
        L.append(dict(at=(C[0] + 2.9 * math.cos(a), C[1] + 2.9 * math.sin(a), 27.9), to=(C[0] + 1.9 * math.cos(a), C[1] + 1.9 * math.sin(a), 28.4), cd=700, cone=150, blend=1.0, size=.1, color="#f4fff6"))
    for w, us in ((k, (1.8, 6.15, 10.05)), (l, (5.42, 10.67, 14.47))):
        for u in us:
            for s in (-1.1, 1.1):
                L.append(dict(at=w.P(u + s, 23.4, .85), to=w.P(u + s * .8, 26, .3), cd=1500, cone=130, blend=1.0, size=.1, color="#fff6e4"))
    for w, us in ((k, np.linspace(2, 12.4, 5)), (l, np.linspace(4.6, 16, 5))):
        for u in us:
            L.append(dict(at=w.P(u, 3.75, .8), to=w.P(u, 0, .7), lm=900, size=.2, color="#ffcf94"))
    t = math.radians(-60)
    for a in (-100, -60, -20):
        t = math.radians(a)
        L.append(dict(at=(C[0] + 2.7 * math.cos(t), C[1] + 2.7 * math.sin(t), 3.75), to=(C[0] + 2.6 * math.cos(t), C[1] + 2.6 * math.sin(t), 0), lm=700, size=.2, color="#ffcf94"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 12, .5)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.8, repairs=.2, q=62))
V = [(-30, 15, 70, (0, 0, 16), 50), (20, 4, 55, (3, -4, 14), 50), (120, 30, 80, (0, 0, 16), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((19, -38, 1.7), (3.5, -4, 16.5), 62, 0), ((13.5, -19, 1.7), (6, -7, 7.5), 80, 0), ((17, 2, 1.7), (6.5, -1, 10), 84, 0), ((-22, -20, 1.7), (-2, -2, 14), 74, 0), ((12, -20, 27), (5.5, -7, 27), 50, 0),
        ((19, -38, 1.7), (3.5, -4, 16.5), 62, 1), ((13.5, -19, 1.7), (6, -7, 7.5), 80, 1), ((9.4, -14.6, 1.7), (6, -8, 2.9), 78, 0), ((-30, 40, 50), (0, 0, 20), 50, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    wear = dict(**WEAR, floods=dict(night(), size=1024))
    if flag("count"):
        seen = counted(["storey", "belt", "frieze", "rib", "tower", "rect_bay", "round_bay", "walls", "escape", "front", "board", "cafe", "awning", "letters", "rim"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for n, (a, c) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(n, a, c)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") or flag("fast") else wear)
        n = flag("look")
        look(ob, S.name, EYES, only=None if n is True else [int(v) for v in str(n).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=foot_(), extrude=2.0, reach=4.0, far_size=1024, size=(900, 700), mid=85, to=420, wear=wear)
