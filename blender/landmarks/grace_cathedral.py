"""Grace Cathedral on Nob Hill, 1928 to 1964: concrete that shows its boards, two towers, the rose window, the gilded doors, a fleche over the crossing.

  tools/b.sh grace_cathedral.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Plan, planes, levels and the rhythm of the buttresses from the lidar of 2023, the parts of the front from a photograph taken square to it (40 px a metre)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from gothic import *  # noqa
import classic
import gothic
import lkit

S = Site("grace_cathedral", 213.28, 1514.98, math.degrees(1.4028), 87.13, "lidar 2023; front = Taylor Street, across from the park")
AX = -9.4                                  # axis of the nave
C1, C2, C3 = col("#aca28c"), col("#a1977f"), col("#978c74")
BD = lambda: sheet_mat("lm_board", 2.4, base="board")
GL = lambda: sheet_mat("lm_stained_windows", 2.0, emissive=True, base="stained", strength=.9)
DOOR = lambda: sheet_mat("lm_grace_door", 1.0, base="grace_door")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
LEAD = lambda: plain("lm_tin", "#ffffff", .42, 0)
LAMP = lambda: plain("grace_lamp_glow", "#e8e0cc", .3, 0, "#ffd9a0", 7.0)
ROOF = raw("#6a625a")
FL = 7.2                                   # floor of the porch
BAYS = (29.1, 21.8, 14.5, 7.2, -.1)        # buttresses of the nave (v)
STR = [(0, 0), (.05, .02), (.07, .10), (.18, .17), (.20, .23), (.20, .30), (0, .44)]


def string(B, w, a, b, z, d=0.0, k=1.0):
    B.ledge(w, a, b, z, [(q * k, h * k) for q, h in STR], BD(), d)


# ------------------------------------------------------------------ towers

def blind(B, w, c, h, z0, zs, H, d=0.0, deep=.32):
    """blind pointed arch: the wall leaves it open, this is its back and its sides"""
    a = BD()
    w.reveal(c - h, c + h, z0, zs, d, d - deep, a, "LRB")
    top = pointed(c, zs, h, H, 7 if B.fine else 4)
    for (xa, ya), (xb, yb) in zip(top, top[1:]):
        B.raw([w.P(xb, yb, d), w.P(xb, yb, d - deep), w.P(xa, ya, d - deep), w.P(xa, ya, d)], [[0, 1, 2, 3]], [[(0, xb), (deep, xb), (deep, xa), (0, xa)]], a)
    shape(B, w, gate(c, h, z0, zs, H, 7 if B.fine else 4), a, d - deep)


def belfry(B, w, c, k=1):
    """the upper half of a tower wall, 5.6 m between its corners, from 27 m up; c = its middle"""
    a = BD()
    n = 7 if B.fine else 4
    u0, u1 = c - 2.8, c + 2.8
    two = (c - 1.42, c + 1.42)
    with B.paint(C1):
        shape(B, w, [[(u0, 27), (u1, 27), (u1, 34.9), (u0, 34.9)]] + [gate(m, 1.02, 27.3, 32.7, 1.35, n) for m in two], a, 0, None, 2.4)
        for m in two:
            blind(B, w, m, 1.02, 27.3, 32.7, 1.35)
        shape(B, w, [[(u0, 34.9), (u1, 34.9), (u1, 38.7), (u0, 38.7)]] + [gate(m, .5, 35.5, 37.3, .75, n) for m in two], a, -.12, None, 2.4)
        holes = [gate(m, 1.14, 38.9, 45.6, 1.95, n) for m in two]
        small = [foil(c + q, 48.35, .24, 4, 3).simplify(.01) for q in (-2.35, -.55, .55, 2.35)] if B.fine else []
        lace(B, w, [(u0, 38.7), (u1, 38.7), (u1, 49.8), (u0, 49.8)], [Polygon(h) for h in holes] + small, -.1, 0, a, step=2.4)
        for m in two:
            w.reveal(m - 1.14, m + 1.14, 38.9, 45.6, 0, -.95, a, "LRB")
            top = pointed(m, 45.6, 1.14, 1.95, n)
            for (xa, ya), (xb, yb) in zip(top, top[1:]):
                B.raw([w.P(xb, yb, 0), w.P(xb, yb, -.95), w.P(xa, ya, -.95), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (.9, xb), (.9, xa), (0, xa)]], a)
            blind(B, w, m, .5, 35.5, 37.3, .75, -.12, .5)
        # inner side of the wall
        r = Wall(B, w.P(u1 + .6, 0, -.95)[:2], w.P(u0 - .6, 0, -.95)[:2])
        shape(B, r, [[(0, 38.9), (r.L, 38.9), (r.L, 49.6), (0, 49.6)]] + [gate(r.L / 2 - (m - c), 1.14, 38.901, 45.6, 1.95, n) for m in two], a, 0)
    with B.paint(raw("#1d1b18"), 0):
        for m in two:
            w.rect(m - .5, m + .5, 35.5, 38.1, DARK(), -.6)
    with B.paint(C2):
        for m in two:  # hoods
            rim(B, w, pointed(m, 45.6, 1.14, 1.95, n), [(-.02, 0), (-.02, .10), (-.14, .14), (-.20, 0)], a)
            rim(B, w, pointed(m, 32.7, 1.02, 1.35, n), [(-.02, 0), (-.02, .08), (-.12, .10), (-.16, 0)], a)
        for q, s in ((-2.8, .22), (0, .30), (2.8, .22)):  # shafts between them
            w.slab(c + q - s / 2, c + q + s / 2, 27, 49.8, 0, .16, a, "FLR")
            if B.fine and k:
                for z in (43.0, 43.35, 43.7):
                    w.slab(c + q - .20, c + q + .20, z, z + .16, .0, .24, a, "FLRTB")
        string(B, w, u0, u1, 34.75)
        string(B, w, u0, u1, 38.55, 0, .6)
        string(B, w, u0, u1, 49.6, 0, 1.2)
        if B.fine:
            w.repeat(u0, u1, 16, .15, 49.36, 49.6, .0, .14, a)
        parapet(B, w, u0, u1, 50.1, 51.5, 10, a, -.12, .2, "slot", True)
        if B.fine:
            w.slab(c - .14, c + .14, 50.1, 51.9, -.2, .12, a)


def turret(B, x, y, z0):
    """eight-sided stair turret with a crown of tracery"""
    a = BD()
    r = 1.32
    k = 1 / math.cos(math.pi / 8)
    with B.paint(C1):
        B.lathe([(r * k, z0), (r * k, 34.7), (r * k * 1.05, 34.8), (r * k * 1.05, 35.0), (r * k * .98, 35.3), (r * k * .98, 42.3), (r * k * 1.03, 42.4), (r * k * 1.03, 42.6), (r * k * .94, 42.9), (r * k * .94, 48.9), (r * k * 1.0, 49.0), (r * k * 1.0, 49.2), (r * k * .92, 49.5), (r * k * .92, 51.4), (r * k * 1.02, 51.6), (r * k * 1.02, 51.9)], a, 8, (x, y, 0), phase=22.5)
        for i in range(8):
            with B.put(x, y, 45 * i):
                w = Wall(B, (-.5, -r * .93), (.5, -r * .93))
                if B.fine:
                    lace(B, w, [(0, 49.6), (1, 49.6), (1, 51.4), (0, 51.4)], [gate(.28, .13, 49.8, 50.9, .22, 3), gate(.72, .13, 49.8, 50.9, .22, 3)], .02, .09, a)
                w.slab(.02, .30, 51.9, 52.5, -.2, .02, a, "FLRTB")
                w.slab(.70, .98, 51.9, 52.5, -.2, .02, a, "FLRTB")
        B.flat([[(x + r * math.cos(math.pi / 4 * i), y + r * math.sin(math.pi / 4 * i)) for i in range(8)]], 51.9, a)
    with B.paint(raw("#1d1b18"), 0):
        w = Wall(B, (x - .1, y - r), (x + .1, y - r))
        for z in (28.5, 36.6, 45.0):
            w.rect(.0, .2, z, z + .75, DARK(), .02)


def tower(B):
    """the right one; local x = from the axis"""
    a = BD()
    X0, X1, Y0, Y1 = 7.25, 16.2, -45.3, -37.3
    f = Wall(B, (X0, Y0), (X1, Y0))            # front
    c = 12.07 - X0
    with B.paint(C1):
        shape(B, f, [[(0, 17.9), (X1 - X0, 17.9), (X1 - X0, 25.2), (0, 25.2)]], a, 0, None, 2.4)
        z = Polygon([(c - 1.15, 6.9), (c + 1.15, 6.9), (c + 1.15, 9.6)] + [(c + 1.15 * math.cos(math.pi * i / 8), 9.6 + .75 * math.sin(math.pi * i / 8)) for i in range(1, 8)] + [(c - 1.15, 9.6)])
        lace(B, f, [(0, 5.6), (X1 - X0, 5.6), (X1 - X0, 17.9), (0, 17.9)], [z], -1.0, 0, a, step=2.4)
        shape(B, f, [[(c - 2.8, 25.2), (c + 2.8, 25.2), (c + 2.8, 27), (c - 2.8, 27)]], a, -.05)
        side_door(B, f, c)
        for q0, q1 in ((0, c - 2.8), (c + 2.8, X1 - X0)):
            f.rect(q0, q1, 25.2, 49.9, a)
        string(B, f, c - 2.8, c + 2.8, 17.6, 0, .8)
        string(B, f, c - 2.85, c + 2.85, 24.95, 0, 1.3)
        parapet(B, f, c - 2.8, c + 2.8, 25.5, 26.75, 7, a, .32, .2, "foil", False)
        f.rect(c - 2.8, c + 2.8, 25.5, 25.52, a, .2)
    belfry(B, f, c)
    s = Wall(B, (X1, Y0), (X1, Y1))            # outer side
    m = s.L / 2
    with B.paint(C1):
        s.rect(0, s.L, 2, 12, a)
        shape(B, s, [[(0, 12), (s.L, 12), (s.L, 27), (0, 27)]], a, 0, None, 2.6)
        for q0, q1 in ((0, m - 2.8), (m + 2.8, s.L)):
            s.rect(q0, q1, 27, 49.9, a)
        for z in (12.0, 17.6, 24.95):
            string(B, s, 1.2, s.L - 1.2, z, 0, .8)
    belfry(B, s, m)
    b = Wall(B, (X1, Y1), (X0, Y1))            # back, over the roofs
    with B.paint(C1):
        b.rect(0, X1 - 14.0, 1.5, 24, a)       # where it stands out beside the aisle, down to the ground
        b.rect(0, b.L, 24, 27, a)
        for q0, q1 in ((0, b.L - c - 2.8), (b.L - c + 2.8, b.L)):
            b.rect(q0, q1, 27, 49.9, a)
    belfry(B, b, b.L - c, 0)
    i = Wall(B, (X0, Y1), (X0, Y0))            # towards the nave
    with B.paint(C1):
        i.rect(0, i.L, 24, 27, a)
        for q0, q1 in ((0, m - 2.8), (m + 2.8, i.L)):
            i.rect(q0, q1, 27, 49.9, a)
    belfry(B, i, i.L - m, 0)
    # buttresses
    P = [(1.55, 2), (1.55, 12.0), (1.42, 12.25), (1.42, 19.6), (1.12, 20.0), (1.12, 25.2), (.98, 25.4), (.98, 30.0), (.66, 30.4), (.66, 34.7), (.52, 34.95), (.52, 41.3), (.36, 41.6), (.36, 46.6), (.22, 46.9), (.22, 49.8)]
    with B.paint(C1):
        stepped(B, f, X1 - X0 - 1.35, X1 - X0 + .02, [(d, max(z, 5.6)) for d, z in P], a)
        stepped(B, s, -.02, 1.35, P, a)
        stepped(B, s, s.L - 1.35, s.L + .02, P, a)
        stepped(B, b, -.02, 1.35, [(d * .8, z) for d, z in P if z > 24], a)
        # the big one beside the nave carries the turret
        Q = [(1.62, 5.6), (1.62, 19.6), (1.25, 20.0), (1.25, 25.2), (1.05, 25.4), (1.05, 30.2)]
        stepped(B, f, .05, 1.72, Q, a, 0, 2.6)
        for w, u, z, d in ((f, X1 - X0 - 1.35, 19.6, 1.18), (f, X1 - X0 - 1.35, 30.0, .75), (s, -.02, 19.6, 1.18), (s, -.02, 30.0, .75), (s, s.L - 1.35, 19.6, 1.18), (s, s.L - 1.35, 30.0, .75)):
            gable(B, w, u, u + 1.37, z, 1.9, d + .12, -.05, a, .04)
        gable(B, f, .05, 1.72, 19.6, 2.1, 1.42, -.05, a, .04)
        for x, y in ((X1 - .45, Y0 + .45), (X1 - .45, Y1 - .45), (X0 + .45, Y1 - .45)):
            pinnacle(B, x, y, 49.8, .95, 1.75, .5, a, 0)
    turret(B, X0 + .35, Y0 - .15, 5.6)
    with B.paint(C2):
        B.flat([rect_ring(X0 + .9, Y0 + .9, X1 - .9, Y1 - .9)], 38.8, a)
        B.flat([rect_ring(X0 + .9, Y0 + .9, X1 - .9, Y1 - .9)], 49.6, a, up=False)
    with B.paint(ROOF, 0):
        B.flat([rect_ring(X0, Y0, X1, Y1)], 50.05, M.roof)
        x0, y0, x1, y1 = X0 + 1.4, Y0 + 1.4, X1 - 1.4, Y1 - 1.4
        r, t = rect_ring(x0, y0, x1, y1), rect_ring((x0 + x1) / 2 - .1, (y0 + y1) / 2 - .1, (x0 + x1) / 2 + .1, (y0 + y1) / 2 + .1)
        B.band(r, [(0, 50), (0, 52.9), (.25, 52.9), (.25, 53.15)], LEAD())
        for j in range(4):
            k = (j + 1) % 4
            B.raw([(*r[j], 53.15), (*r[k], 53.15), (*t[k], 54.5), (*t[j], 54.5)], [[0, 1, 2, 3]], [[(0, 0), (5, 0), (2.6, 3), (2.4, 3)]], M.roof)


def side_door(B, w, c):
    """door at the foot of a tower under two tiers of blind tracery"""
    a = BD()
    with B.paint(C2):
        cells = []
        n = 6
        for i in range(n):
            for s in (-1, 1):
                u = c + s * (.24 + .43 * i)
                if i * .43 + .45 > 1.3:
                    cells.append(gate(u, .155, 7.6, 9.55, .24, 3))
                    cells.append(gate(u, .155, 10.75, 12.75, .24, 3))
                elif i:
                    cells.append(gate(u, .155, 11.15, 12.75, .24, 3))
                cells.append(foil(u, 13.45, .165, 4, 2, math.pi / 4))
        door = [(c - 1.3, 6), (c + 1.3, 6), (c + 1.3, 9.75), (c + .9, 10.3), (c, 10.6), (c - .9, 10.3), (c - 1.3, 9.75)]
        lace(B, w, [(c - 2.75, 6.6), (c + 2.75, 6.6), (c + 2.75, 14.1), (c - 2.75, 14.1)], cells + [door], .0, .26, a, True, .008)
        for z in (9.95, 14.0):
            for s in (-1, 1):
                p, q = sorted((c + s * 1.32, c + s * 2.78)) if z < 12 else sorted((c, c + s * 2.78))
                w.slab(p, q, z, z + .16, .2, .40, a)
        if B.fine:
            for i in range(9):  # little gables along the top
                u = c - 2.75 + 5.5 * (i + .5) / 9
                if abs(u - c) > .5:
                    gable(B, w, u - .2, u + .2, 14.15, .42, .28, .1, a, .02)
        x, y, _ = w.P(c, 0, .30)
        w.slab(c - .36, c + .36, 10.7, 14.4, .1, .52, a)
        lace(B, w, [(c - .36, 10.9), (c + .36, 10.9), (c + .36, 14.0), (c - .36, 14.0)], [gate(c, .22, 11.0, 13.0, .4, 3)], .52, .60, a, True)
        pinnacle(B, x, y, 14.4, .62, .3, 2.4, a, 5)
    with B.paint(raw("#33291d"), 0):
        w.rect(c - 1.15, c + 1.15, 6.9, 10.4, DARK(), -1.0)
        for q in (-.02, -.60, .56):
            w.slab(c + q, c + q + .05, 7.2, 10.2, -1.0, -.94, IRON(), "FLR")
        for z in (7.25, 8.3, 9.3):
            w.slab(c - 1.1, c + 1.1, z, z + .08, -1.0, -.94, IRON(), "FTB")
    with B.paint((1, 1, 1), 0):
        x, y, _ = w.P(c, 0, -.4)
        B.box((x, y, 10.05), (.22, .22, .06), LAMP(), faces="z")


# ------------------------------------------------------------------ between the towers

def rose(B, w, c, z):
    a = BD()
    R = 4.35
    seg = 48 if B.fine else 24
    circle = lambda r, n=seg: arc(c, z, r, 0, 360, n)[:-1]
    with B.paint(C1):
        shape(B, w, [[(c - 4.8, 25.4), (c + 4.8, 25.4), (c + 4.8, 34.9), (c - 4.8, 34.9)], circle(R)], a, 0, None, 2.2)
    with B.paint(C2):
        rim(B, w, circle(R), [(-.24, 0), (-.24, .10), (-.05, .16), (0, .05), (.14, -.04), (.18, -.22), (.34, -.30), (.40, -.55), (.52, -.60)] if B.fine else [(-.24, 0), (-.05, .16), (.52, -.6)], a, True)
        for s in (-1, 1):  # shields in the corners
            for t in (-1, 1):
                if B.fine:
                    u, v = c + s * 4.05, z + t * 3.95
                    rim(B, w, arc(u, v, .62, 0, 360, 14)[:-1], [(0, 0), (0, .08), (.09, .08), (.10, 0)], a, True)
                    solid(B, w, Polygon([(u - .24, v + .26), (u - .24, v - .02), (u, v - .32), (u + .24, v - .02), (u + .24, v + .26)]), 0, .09, a, a)
    with B.paint((1, 1, 1), 0):
        shape(B, w, circle(3.86, 24), GL(), -.72)
    # a wheel of twelve petals round a small one, twelve three-lobed lights outside
    cells = [foil(c, z, .60, 8, 3)]
    n = 12
    for i in range(n):
        q = 2 * math.pi * i / n
        r0, r1, hw = .86, 2.42, math.pi / n
        P = [(r0, -hw * .55), (r0, hw * .55), (1.75, hw * .80), (2.12, hw * .74), (r1 - .06, hw * .40), (r1, 0), (r1 - .06, -hw * .40), (2.12, -hw * .74), (1.75, -hw * .80)]
        cells.append(Polygon([(c + r * math.cos(q + t), z + r * math.sin(q + t)) for r, t in P]))
        t = q + hw
        cells.append(foil(c + 3.10 * math.cos(t), z + 3.10 * math.sin(t), .60, 3 if i % 2 else 4, 3, t))
        for s in (-1, 1):
            cells.append(Polygon([(c + r * math.cos(t + s * k), z + r * math.sin(t + s * k)) for r, k in ((3.74, hw * .30), (3.74, hw * .62), (3.66, hw * .62))]))
        cells.append(Polygon([(c + r * math.cos(q + k), z + r * math.sin(q + k)) for r, k in ((2.54, 0), (2.80, hw * .22), (3.0, 0), (2.80, -hw * .22))]))
        cells.append(Polygon([(c + r * math.cos(q + k), z + r * math.sin(q + k)) for r, k in ((3.22, 0), (3.50, hw * .16), (3.72, hw * .10), (3.72, -hw * .10), (3.50, -hw * .16))]))
    with B.paint(C1):
        lace(B, w, circle(3.88, 24), cells, -.70, -.42, a, k=.012)


def middle(B):
    a = BD()
    w = Wall(B, (-7.4, -45.0), (7.4, -45.0))
    c = 7.4
    with B.paint(C1):
        shape(B, w, [[(0, 5.6), (2 * c, 5.6), (2 * c, 25.4), (0, 25.4)], [(c - 2.6, 5.7), (c - 2.6, 18), (c + 2.6, 18), (c + 2.6, 5.7)]], a, 0, None, 2.4)
        for s in (-1, 1):
            p, q = sorted((c + s * 4.8, c + s * 7.4))
            shape(B, w, [[(p, 25.4), (q, 25.4), (q, 39.4), (p, 39.4)]], a, 0, None, 2.4)
            p, q = sorted((c + s * 4.75, c + s * 6.0))
            stepped(B, w, p, q, [(1.0, 5.6), (1.0, 20.0), (.72, 20.4), (.72, 28.5), (.5, 28.9), (.5, 34.7), (.4, 34.9), (.4, 39.2)], a)
            gable(B, w, p, q, 20.0, 1.8, 1.02, 0, a, .04)
            gable(B, w, p, q, 28.5, 1.8, .74, 0, a, .04)
            x, y, _ = w.P((p + q) / 2, 0, .05)
            pinnacle(B, x, y, 39.2, .75, .5, 1.1, a, 3)
            p, q = sorted((c + s * 6.35, c + s * 6.75))
            w.slab(p, q, 5.6, 38.6, 0, .28, a, "FLR")
        string(B, w, c - 4.75, c + 4.75, 24.95, 0, 1.2)
        w.repeat(c - 4.7, c + 4.7, 34, .13, 24.75, 24.95, 0, .12, a) if B.fine else None
    rose(B, w, c, 30.1)
    # gallery under the gable: six arches and a canopy in the middle
    with B.paint(C1):
        cells = []
        for s in (-1, 1):
            for i in range(3):
                cells.append(gate(c + s * (1.45 + 1.28 * i), .50, 35.55, 37.9, .75, 5))
        lace(B, w, [(c - 4.8, 34.9), (c + 4.8, 34.9), (c + 4.8, 39.0), (c - 4.8, 39.0)], cells, -.8, 0, a)
        w.rect(c - 4.8, c + 4.8, 35, 39, a, -.72)
        string(B, w, c - 4.8, c + 4.8, 34.75, 0, 1.5)
        string(B, w, c - 4.8, c + 4.8, 38.9, 0, .8)
        if B.fine:
            for s in (-1, 1):
                for i in range(3):
                    u = c + s * (1.45 + 1.28 * i)
                    lace(B, w, Polygon(gate(u, .50, 36.7, 37.9, .75, 5)), [gate(u - .25, .19, 36.0, 37.3, .3, 3), gate(u + .25, .19, 36.0, 37.3, .3, 3), foil(u, 38.0, .19, 4, 2)], -.35, -.2, a, k=.01)
            for i in range(24):
                u = c - 4.7 + 9.4 * (i + .5) / 24
                if abs(u - c) > .5:
                    gable(B, w, u - .17, u + .17, 39.25, .36, .06, -.1, a, .0)
        w.slab(c - .42, c + .42, 35.0, 39.4, 0, .42, a)
        lace(B, w, [(c - .42, 35.2), (c + .42, 35.2), (c + .42, 39.2), (c - .42, 39.2)], [gate(c, .27, 35.5, 37.9, .45, 4)], .42, .52, a, True)
        x, y, _ = w.P(c, 0, .2)
        pinnacle(B, x, y, 39.4, .7, .2, 1.3, a, 3)
        # the gable of the nave behind it
        g = Wall(B, (-8.1, -44.2), (8.1, -44.2))
        shape(B, g, [(0, 34.8), (16.2, 34.8), (8.1, 45.35)], a, 0, None, 2.4)
        rim(B, g, [(16.4, 34.7), (8.1, 45.5), (-.2, 34.7)], [(.12, 0), (.12, .10), (-.10, .14), (-.10, -.5)], a)
        blind(B, g, 8.1, .32, 41.2, 42.6, .5, .12, .15)
        g.slab(7.55, 8.65, 40.8, 41.2, 0, .3, a)
    porch(B, c)


def porch(B, c):
    """gabled porch: a deep pointed arch between piers with open tracery"""
    a = BD()
    w = Wall(B, (-7.4, -49.7), (7.4, -49.7))
    A_ = gate(c, 2.8, 5.6, 14.9, 4.0, 9)
    n = 9 if B.fine else 5
    top = pointed(c, 14.9, 2.8, 4.0, n)
    with B.paint(C1):
        # gable over the arch
        G = Polygon([(c - 3.35, 14.6), (c + 3.35, 14.6), (c + 3.35, 15.2), (c, 22.3), (c - 3.35, 15.2)])
        q = Polygon(gate(c, 2.8, 14.5, 14.9, 4.0, n))
        extra = [foil(c, 19.95, .42, 4, 4, math.pi / 4), foil(c, 21.0, .15, 4, 2), foil(c - .85, 19.2, .13, 4, 2), foil(c + .85, 19.2, .13, 4, 2)]
        lace(B, w, G, [q] + extra, -.45, 0, a, k=.01)
        r = Wall(B, (7.4, -49.25), (-7.4, -49.25))
        lace(B, r, G, [q], 0, 0, a)
        for s in (-1, 1):  # roof of the gable, back to the wall
            P = [(s * 3.5, -49.85, 15.0), (s * 3.5, -45, 15.0), (0, -45, 22.45), (0, -49.85, 22.45)]
            B.raw(P if s > 0 else P[::-1], [[0, 1, 2, 3]], [[(0, 0), (4.8, 0), (4.8, 8), (0, 8)][::s]], a)
            B.raw([(s * 3.5, -49.85, 15.0), (0, -49.85, 22.45), (0, -49.7, 22.2), (s * 3.35, -49.7, 14.9)][::s], [[0, 1, 2, 3]], [[(0, 0), (8, 0), (8, .2), (0, .2)]], a)
            if B.fine:
                for i in range(1, 9):  # crockets up the gable
                    t = i / 9
                    B.box((s * 3.5 * (1 - t), -49.80, 15.05 + 7.45 * t), (.26, .20, .22), a, faces="xXyYZz")
    with B.paint(C2):
        for k, (d, o) in enumerate(((-.02, 0), (-.5, -.0))[:1]):
            rim(B, w, top, [(.24, -.40), (.22, -.12), (.10, -.10), (.06, 0), (.02, .02), (-.05, .12), (-.20, .14), (-.26, 0)] if B.fine else [(.24, -.4), (.02, .02), (-.2, .14), (-.26, 0)], a)
        if B.fine:  # cusps along the arch
            for i in range(2 * n):
                (xa, ya), (xb, yb) = top[i], top[i + 1]
                m, h = ((xa + xb) / 2, (ya + yb) / 2), math.hypot(xb - xa, yb - ya)
                T = Tilt(w, m[0], m[1], math.degrees(math.atan2(yb - ya, xb - xa)))
                lace(B, T, [(-h / 2, -.02), (-h / 2, .10), (-h * .22, .16), (0, .32), (h * .22, .16), (h / 2, .10), (h / 2, -.02)], [], -.18, -.04, a, True)
        x, y, _ = w.P(c, 0, -.1)
        pinnacle(B, x, y, 22.2, .42, .3, 1.4, a, 3)
    # vault and side walls inside
    with B.paint(C2):
        shape(B, w, gate(c, 3.0, 5.5, 14.9, 4.3, n), a, -6.3)  # behind everything: no sky through the joints
        for (xa, ya), (xb, yb) in zip(top, top[1:]):
            B.raw([w.P(xb, yb, 0), w.P(xb, yb, -4.7), w.P(xa, ya, -4.7), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (4.7, xb), (4.7, xa), (0, xa)]], a)
        if B.fine:
            for e in (-1.6, -3.1):
                rim(B, w, top, [(.0, e + .16), (.13, e + .10), (.13, e - .10), (0, e - .16)], a)
    # piers at the sides, slits through them in two tiers
    for s in (-1, 1):
        with B.paint(C1):
            p, q = sorted((c + s * 2.8, c + s * 5.75))
            m = (p + q) / 2
            cells = []
            for z0, zs in ((8.9, 11.2), (12.5, 13.9)):
                for t in (-.36, .36):
                    cells.append(gate(m + t, .27, z0, zs, .42, 3))
            f = Wall(B, w.P(p, 0)[:2], w.P(q, 0)[:2])
            sh = lambda c_: [(x - p, z) for x, z in c_]
            lace(B, f, [(0, 5.6), (q - p, 5.6), (q - p, 15.0), (0, 15.0)], [sh(c_) for c_ in cells], -.5, 0, a)
            y0, y1 = -49.7, -45.0
            for x, k in ((s * 2.8, -s), (s * 5.75, s)):  # inner and outer side of the pier
                g = Wall(B, (x, y0), (x, y1)) if k > 0 else Wall(B, (x, y1), (x, y0))
                e = [gate(2.35 + t, .3, 8.9, 13.4, .5, 3) for t in (-1.0, 0, 1.0)]
                lace(B, g, [(0, 5.6), (g.L, 5.6), (g.L, 15.0), (0, 15.0)], e, -.35, 0, a)
                string(B, g, 0, g.L, 14.75, 0, .8)
            B.flat([rect_ring(min(s * 2.8, s * 5.75), y0, max(s * 2.8, s * 5.75), y1)], 14.98, a)
            string(B, f, 0, q - p, 14.75, 0, .8)
            string(B, f, 0, q - p, 11.95, 0, .5)
            parapet(B, f, .6, q - p - .6, 15.2, 16.1, 3, a, -.15, .18, "slot", True)
            for t in (.0, q - p):  # corner piers with pinnacles
                f.slab(t - .30, t + .30, 5.6, 12.4, -.2, .34, a, "FLR")
                f.slab(t - .25, t + .25, 12.4, 15.6, -.2, .24, a, "FLRT")
                f.slab(t - .32, t + .32, 12.3, 12.5, -.2, .38, a)
                x, y, _ = f.P(t, 0, .0)
                pinnacle(B, x, y, 15.6, .55, .9, 2.4, a, 4)
        with B.paint(raw("#6a6458"), 0):  # dark stone behind the slits
            y0 = -49.7 + .6
            B.box((s * 4.27, -47.2, 10), (1.6, 3.6, 9.5), DARK(), faces="xXy")
    # the doors
    w = Wall(B, (-7.4, -45.0), (7.4, -45.0))
    with B.paint(C2):
        O = [(c - 1.62, 6.9), (c + 1.62, 6.9), (c + 1.62, 12.15), (c - 1.62, 12.15)]
        cells = [O]
        for i in range(8):
            u = c - 2.45 + 4.9 * (i + .5) / 8
            hi = 14.9 + 4.0 * (1 - (abs(u - c) / 2.8) ** 1.45) - .75
            cells.append(gate(u, .23, 12.75, hi - .4, .4, 3))
        for s in (-1, 1):
            for t in (1.95, 2.42):
                cells.append(gate(c + s * t, .17, 8.0, 11.6, .3, 3))
        lace(B, w, Polygon(gate(c, 2.8, 5.6, 14.9, 4.0, n)), cells, -.55, -.12, a, k=.01)
        w.rect(c - 2.7, c + 2.7, 12.2, 18.6, a, -.5)
        for s in (-1, 1):
            w.rect(*sorted((c + s * 1.75, c + s * 2.7)), 6.9, 12.2, a, -.5)
        w.slab(c - 1.62, c - 1.50, 6.9, 12.15, -.5, -.3, a, "FR")
        w.slab(c + 1.50, c + 1.62, 6.9, 12.15, -.5, -.3, a, "FL")
        string(B, w, c - 1.7, c + 1.7, 12.1, -.12, .8)
    with B.paint((1, 1, 1), 0):
        w.rect(c - 1.5, c + 1.5, 7.24, 12.1, DOOR(), -.48, [(0, 0), (1, 0), (1, 1), (0, 1)])
        if B.fine:                      # the ten reliefs stand out of the leaves; what the sheet shows of them lies behind
            for i in range(10):
                B.carve(w, f"grace_{i}", c - 1.5 + .24 + 1.5 * (i % 2) + .51, 7.24 + (.22 + (4 - i // 2) * .905) * 4.86 / 4.8, 1.02, -.476, 1.25, height=.80 * 4.86 / 4.8, mat=DOOR())
        B.box((0, -47.5, 17.2), (.34, .34, .5), LAMP(), faces="xXyYz")
    with B.paint(raw("#2a2620"), 0):
        B.cyl((0, -47.5, 17.45), (0, -47.5, 18.8), .02, .02, IRON(), 4)
        B.box((0, -47.5, 17.5), (.42, .42, .06), IRON())


# ------------------------------------------------------------------ nave, crossing, choir

def nave(B, left):
    """right half: aisle, clerestory, buttresses; local x from the axis"""
    a, g = BD(), GL()
    n = 7 if B.fine else 4
    v = [37.3] + list(BAYS) + [-7.4]
    w = Wall(B, (14.0, -37.3), (14.0, 7.4))
    k = Wall(B, (7.9, -37.3), (7.9, 7.4))
    zb = 1.5
    for p, q in zip(v, v[1:]):
        u0, u1 = 37.3 - p, 37.3 - q
        m = (u0 + u1) / 2
        with B.paint(C1):
            shape(B, w, [[(u0, zb), (u1, zb), (u1, 25.2), (u0, 25.2)], gate(m, 1.75, 12.6, 18.2, 3.1, n)], a, 0, None, 2.6)
            tracery(B, w, m, 1.75, 12.6, 18.2, 3.1, 3, a, g, 0, .62, hood=True)
            shape(B, k, [[(u0, 25.8), (u1, 25.8), (u1, 34.7), (u0, 34.7)], gate(m, 1.8, 28.0, 31.0, 2.8, n)], a, 0, None, 2.6)
            tracery(B, k, m, 1.8, 28.0, 31.0, 2.8, 3, a, g, 0, .5, hood=True)
            string(B, w, u0, u1, 11.9, 0, .8)
            parapet(B, w, u0 + .55, u1 - .55, 25.4, 26.3, max(4, round((u1 - u0) / 1.1)), a, .12, .2, "foil", True)
    with B.paint(C1):
        for p in BAYS:
            u = 37.3 - p
            stepped(B, w, u - .55, u + .55, [(1.95, zb), (1.95, 11.9), (1.72, 12.2), (1.72, 16.9), (1.35, 17.4), (1.35, 21.6), (1.0, 22.0), (1.0, 24.2)], a, 0, 1.5)
            stepped(B, k, u - .5, u + .5, [(1.0, 25.8), (1.0, 29.4), (.75, 29.8), (.75, 34.2)], a, 0, 1.5)
        string(B, w, 0, w.L, 25.05, 0, 1.0)
        string(B, k, 0, k.L, 34.45, 0, 1.2)
    with B.paint(ROOF, 0):
        B.raw([(14.0, -37.3, 25.5), (14.0, 7.4, 25.5), (7.9, 7.4, 26.9), (7.9, -37.3, 26.9)], [[0, 1, 2, 3]], [[(0, 0), (44, 0), (44, 6), (0, 6)]], M.roof)
    roof(B, -44.2, 39.5, 7.95, 34.95, 45.2)
    # choir
    e = [-18.8, -25.6, -32.1, -38.5, -44.2]
    k = Wall(B, (7.9, 18.8), (7.9, 44.2))
    for p, q in zip(e, e[1:]):
        u0, u1 = -18.8 - p, -18.8 - q
        m = (u0 + u1) / 2
        with B.paint(C1):
            shape(B, k, [[(u0, 16), (u1, 16), (u1, 34.7), (u0, 34.7)], gate(m, 1.7, 27.0, 30.9, 2.8, n)], a, 0, None, 3)
            tracery(B, k, m, 1.7, 27.0, 30.9, 2.8, 3, a, g, 0, .5, hood=True)
    with B.paint(C1):
        for p in e[1:4]:
            u = -18.8 - p
            stepped(B, k, u - .5, u + .5, [(1.35, 16), (1.35, 24.8), (1.0, 25.2), (1.0, 29.4), (.75, 29.8), (.75, 34.2)], a, 0, 1.5)
        string(B, k, 0, k.L, 34.45, 0, 1.2)
        # its end: three sides
        o = [(7.9, 44.2), (4.0, 48.2), (0, 48.2)]
        for i, (p, q) in enumerate(zip(o, o[1:])):
            t = Wall(B, p, q)
            m = t.L / 2 if i == 0 else t.L
            if i == 0:
                shape(B, t, [[(0, 5), (t.L, 5), (t.L, 34.7), (0, 34.7)], gate(m, 1.2, 25.5, 30.9, 2.2, n)], a, 0, None, 3)
                tracery(B, t, m, 1.2, 25.5, 30.9, 2.2, 2, a, g, 0, .5)
            else:
                shape(B, t, [[(0, 5), (t.L, 5), (t.L, 34.7), (0, 34.7)]], a, 0, None, 3)
            string(B, t, 0, t.L, 34.45, 0, 1.2)
            stepped(B, t, -.45, .45, [(1.3, 5), (1.3, 19), (1.0, 19.5), (1.0, 27), (.7, 27.5), (.7, 34.0)], a, 0, 1.4)


def roof(B, y0, y1, x, z0, z1, hip=True):
    """right slope with standing seams"""
    m = LEAD()
    s = math.hypot(x, z1 - z0)
    with B.paint(ROOF, .05):
        n = 8 if B.fine else 1
        for i in range(n):  # strips, so that the shade in the corner by the towers stays there
            a, b = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n
            B.raw([(x + .12, a, z0 - .1), (x + .12, b, z0 - .1), (0, b, z1), (0, a, z1)], [[0, 1, 2, 3]], [[(a, 0), (b, 0), (b, s), (a, s)]], m)
        if hip:
            B.raw([(x + .12, y1, z0 - .1), (x + .12, 44.3, z0 - .1), (0, y1, z1)], [[0, 1, 2]], [[(0, 0), (5, 0), (0, s)]], m)
            B.raw([(x + .12, 44.3, z0 - .1), (4.05, 48.4, z0 - .1), (0, y1, z1)], [[0, 1, 2]], [[(0, 0), (5, 0), (3, s)]], m)
            B.raw([(4.05, 48.4, z0 - .1), (0, 48.4, z0 - .1), (0, y1, z1)], [[0, 1, 2]], [[(0, 0), (4, 0), (4, s)]], m)
    if B.fine:
        with B.paint(raw("#7d756c"), 0):
            n = round((y1 - y0) / .8)
            nx, nz = (z1 - z0) / s * .05, x / s * .05
            for i in range(n):
                y = y0 + (y1 - y0) * (i + .5) / n
                B.raw([(x + nx + .1, y - .02, z0 + nz - .08), (x + nx + .1, y + .02, z0 + nz - .08), (nx, y + .02, z1 + nz), (nx, y - .02, z1 + nz)], [[0, 1, 2, 3]], [[(0, 0), (.04, 0), (.04, s), (0, s)]], m)


def transept(B):
    a, g = BD(), GL()
    n = 7 if B.fine else 4
    X, Y0, Y1 = 22.4, 7.6, 18.8
    w = Wall(B, (X, Y0), (X, Y1))
    c = w.L / 2
    with B.paint(C1):
        shape(B, w, [[(0, 4), (w.L, 4), (w.L, 34.8), (c, 42.9), (0, 34.8)], gate(c, 3.3, 20.4, 28.8, 4.6, n + 1), gate(c, 2.6, 4.1, 12.6, 3.9, n)], a, 0, None, 2.8)
        tracery(B, w, c, 3.3, 20.4, 28.8, 4.6, 5, a, g, 0, .8, .15, hood=True)
        blind(B, w, c, 2.6, 4.1, 12.6, 3.9, 0, 1.1)
        rim(B, w, pointed(c, 12.6, 2.6, 3.9, n), [(-.02, 0), (-.02, .14), (-.22, .20), (-.30, 0)], a)
        for z in (16.8, 18.3):
            string(B, w, 0, w.L, z, 0, 1.0)
        rim(B, w, [(w.L + .2, 34.7), (c, 43.1), (-.2, 34.7)], [(.12, 0), (.12, .12), (-.12, .16), (-.12, -.5)], a)
        blind(B, w, c, .3, 38.0, 39.6, .5, .12, .16)
        w.slab(c - .5, c + .5, 37.6, 38.0, 0, .28, a)
        lace(B, w, gate(c, 2.6, 9.2, 12.6, 3.9, n), lights(c, 2.6, 9.4, 12.6, 3.9, 4), -1.05, -.85, a, k=.012)
        w.slab(c - 2.6, c + 2.6, 9.0, 9.25, -1.1, -.7, a)
        for s, y in ((0, Y0), (1, Y1)):  # corner turrets
            for q in (0, 1):
                f = w if q == 0 else (Wall(B, (X - 1.5, Y0), (X, Y0)) if s == 0 else Wall(B, (X, Y1), (X - 1.5, Y1)))
                u = (w.L - 1.25 if s else 0) if q == 0 else (.2 if s == 0 else .05)
                P = [(1.5, 3), (1.5, 11.9), (1.25, 12.2), (1.25, 18.2), (.95, 18.6), (.95, 25), (.7, 25.4), (.7, 28.2), (.45, 28.6), (.45, 34.0)]
                stepped(B, f, u, u + 1.25, P, a)
                gable(B, f, u, u + 1.25, 18.2, 1.7, 1.0, 0, a, .04)
                gable(B, f, u, u + 1.25, 28.2, 1.7, .72, 0, a, .04)
            r = 1.35 / math.cos(math.pi / 8)
            y_ = y + (.55 if s == 0 else -.55)
            B.lathe([(r, 27), (r, 34.7), (r * 1.08, 34.9), (r * 1.08, 35.1), (r * .95, 35.4), (r * .95, 38.0), (r * 1.08, 38.2), (r * 1.08, 38.5), (r * .8, 38.6), (.08, 41.2)], a, 8, (X - .55, y_, 0), phase=22.5)
        # sides
        for y, k in ((Y0, 1), (Y1, -1)):
            t = Wall(B, (7.9, y), (X, y)) if k > 0 else Wall(B, (X, y), (7.9, y))
            m = 17.9 - 7.9 if k > 0 else X - 17.9
            shape(B, t, [[(0, 4), (t.L, 4), (t.L, 34.7), (0, 34.7)], gate(m, 1.7, 26.6, 31.0, 2.7, n)], a, 0, None, 3)
            tracery(B, t, m, 1.7, 26.6, 31.0, 2.7, 3, a, g, 0, .5, hood=True)
            string(B, t, 0, t.L, 34.45, 0, 1.2)
    with B.paint(raw("#33291d"), 0):
        w.rect(c - 1.5, c + 1.5, 4.1, 9.0, DARK(), -1.05)
    # roof across
    m = LEAD()
    ym = (Y0 + Y1) / 2
    s = math.hypot(Y1 - ym, 7.9)
    with B.paint(ROOF, .05):
        for y, k in ((Y0 - .12, 1), (Y1 + .12, -1)):
            P = [(0, y, 34.85), (X - .4, y, 34.85), (X - .4, ym, 42.8), (0, ym, 42.8)]
            B.raw(P if k > 0 else P[::-1], [[0, 1, 2, 3]], [[(0, 0), (X, 0), (X, s), (0, s)][::k]], m)
    if B.fine:
        with B.paint(raw("#7d756c"), 0):
            for i in range(18):
                x = 5 + (X - 5.6) * (i + .5) / 18
                for y, k in ((Y0 - .12, 1), (Y1 + .12, -1)):
                    P = [(x - .02, y - k * .04, 34.9), (x + .02, y - k * .04, 34.9), (x + .02, ym - k * .04, 42.85), (x - .02, ym - k * .04, 42.85)]
                    B.raw(P if k > 0 else P[::-1], [[0, 1, 2, 3]], [[(0, 0), (.04, 0), (.04, s), (0, s)][::k]], m)


def fleche(B):
    """lead over timber, dark, at the crossing"""
    m = LEAD()
    y = 13.1
    d1, d2, lt = raw("#39413d"), raw("#2c3230"), raw("#a9ab9f")
    c = 1 / math.cos(math.pi / 8)
    with B.paint(d1, .06):
        B.lathe([(2.35 * c, 40), (2.15 * c, 49.6), (2.45 * c, 49.8), (2.45 * c, 50.1), (1.95 * c, 50.2), (1.95 * c, 50.9), (2.05 * c, 51.0), (2.05 * c, 51.1), (.9, 51.15)], m, 8, (0, y, 0), phase=22.5)
        B.lathe([(.9, 51.1), (.9, 54.4)], m, 8, (0, y, 0), phase=22.5)
        B.lathe([(1.0, 54.3), (1.95 * c, 54.35), (2.1 * c, 54.5), (2.1 * c, 54.8), (1.75 * c, 54.9), (1.45 * c, 56.8), (1.5 * c, 56.9), (1.5 * c, 57.1), (1.12 * c, 57.4), (.70 * c, 65), (.28, 75.6), (.32, 75.7), (.32, 75.9), (.10, 76.6), (.06, 78.2)], m, 8, (0, y, 0), phase=22.5)
        for i in range(8):
            with B.put(0, y, 45 * i + 22.5):
                B.box((0, -1.92, 52.7), (.26, .26, 3.3), m, faces="xXyY")
                gable(B, Wall(B, (-.2, -2.05), (.2, -2.05)), 0, .4, 54.8, .9, .05, -.4, m, .02)
                if B.fine:
                    beam(B, (0, -2.0, 54.65), (0, -2.9, 54.9), .12, .16, m, chamfer=0)  # gargoyles
                    for j in range(9):  # crockets up the edges
                        t = j / 9
                        r = 1.22 * (1 - t) + .33 * t
                        B.box((0, -r - .03, 58 + 17 * t), (.12, .16, .13), m, faces="xXyYZ")
            with B.put(0, y, 45 * i):
                w = Wall(B, (-.8, -1.95), (.8, -1.95))
                if B.fine:
                    lace(B, w, [(0, 53.4), (1.6, 53.4), (1.6, 54.4), (0, 54.4)], [gate(.8, .58, 53.3, 53.5, .72, 4)], -.1, 0, m)
    if B.fine:
        with B.paint(lt, 0):  # pale lead pattern on the foot
            for i in range(8):
                with B.put(0, y, 45 * i):
                    for z in (46.2, 47.4, 48.6):
                        w = Wall(B, (-.5, -2.36 + (z - 44) * .022), (.5, -2.36 + (z - 44) * .022))
                        solid(B, w, Polygon([(.5, z - .5), (.85, z), (.5, z + .5), (.15, z)]).difference(Polygon([(.5, z - .32), (.72, z), (.5, z + .32), (.28, z)])), 0, .06, m, m)
    with B.paint(raw("#b98a3a"), 0):
        g = plain("grace_gilt", "#ffffff", .3, .8)
        B.box((0, y, 79.2), (.10, .10, 3.2), g)
        B.box((0, y, 79.7), (1.25, .10, .10), g)
        B.sphere((0, y, 77.7), .18, g, 8, 5)


def annexes(B):
    """vestries beside the choir, the passage to the close"""
    a, g = BD(), GL()
    n = 6 if B.fine else 4
    with B.paint(C1):
        # left (California Street): a hall with a hipped roof, a flat link
        for w, m_, k in ((Wall(B, (-21.6, 46.7), (-21.6, 25.0)), 5, .8), (Wall(B, (-11.6, 25.0), (-11.6, 46.7)), 0, 0), (Wall(B, (-11.6, 46.7), (-21.6, 46.7)), 2, .8), (Wall(B, (-21.6, 25.0), (-11.6, 25.0)), 0, 0)):
            H = [gate(w.L * (i + .5) / m_, k, 12, 16, 1.2, n) for i in range(m_)]
            shape(B, w, [[(0, 5), (w.L, 5), (w.L, 22.4), (0, 22.4)]] + H, a, 0, None, 3)
            for i in range(m_):
                tracery(B, w, w.L * (i + .5) / m_, k, 12, 16, 1.2, 2, a, g, 0, .4)
                if i:
                    u = w.L * i / m_
                    stepped(B, w, u - .4, u + .4, [(1.0, 5), (1.0, 16), (.7, 16.4), (.7, 19.6)], a, 0, 1.0)
            string(B, w, 0, w.L, 22.1, 0, 1.0)
        B.band([(-8, 19), (-21.6, 19), (-21.6, 25.1), (-11.6, 25.1), (-11.6, 46), (-8, 46)][::-1], [(0, 5), (0, 19.8), (.1, 19.85), (.1, 20.0)], a, closed=False)
        for w in (Wall(B, (-21.6, 25.0), (-21.6, 19.0)),):
            tracery(B, w, 3, 1.1, 9, 13, 1.7, 2, a, g, .03, .25)
        # right: flat roofs
        r = [(8, 19), (21, 19), (21, 46), (8, 46)]
        B.band(r, [(0, 5), (0, 20.2), (.12, 20.3), (.12, 20.5), (-.3, 20.6)], a)
        for i in range(4):
            w = Wall(B, (21, 19), (21, 46))
            tracery(B, w, 27 * (i + .5) / 4, .9, 11, 15, 1.3, 2, a, g, .03, .25)
        # passage to the close: five pointed arches on both sides
        for y, k in ((-5.0, 1), (-2.0, -1)):
            w = Wall(B, (15.9, y), (42.4, y)) if k > 0 else Wall(B, (42.4, y), (15.9, y))
            H = [gate(26.5 * (i + .5) / 7, 1.2, 6.6, 9.4, 1.6, n) for i in range(7)]
            shape(B, w, [[(0, 5.5), (26.5, 5.5), (26.5, 12.1), (0, 12.1)]] + H, a, 0, None, 3)
            for i in range(7):
                c = 26.5 * (i + .5) / 7
                w.reveal(c - 1.2, c + 1.2, 6.6, 9.4, 0, -.45, a, "LR")
                t = pointed(c, 9.4, 1.2, 1.6, n)
                for (xa, ya), (xb, yb) in zip(t, t[1:]):
                    B.raw([w.P(xb, yb, 0), w.P(xb, yb, -.45), w.P(xa, ya, -.45), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (.45, xb), (.45, xa), (0, xa)]], a)
                if i:
                    u = 26.5 * i / 7
                    stepped(B, w, u - .28, u + .28, [(.55, 5.5), (.55, 9), (.35, 9.4), (.35, 11.6)], a)
            string(B, w, 0, 26.5, 11.9, 0, .9)
    with B.paint(C3):
        B.raw([(15.9, -4.5, 12), (42.4, -4.5, 12), (42.4, -2.5, 12), (15.9, -2.5, 12)][::-1], [[0, 1, 2, 3]], [[(0, 0), (26, 0), (26, 3), (0, 3)]], a)
    with B.paint(ROOF, 0):
        B.flat([rect_ring(15.9, -5.1, 42.4, -1.9)], 12.35, M.roof)
        B.flat([[(-21.6, 19), (-8, 19), (-8, 46), (-11.6, 46), (-11.6, 25), (-21.6, 25)]], 19.7, M.roof)
        B.flat([r], 20.35, M.roof)
        x0, x1, y0, y1, z0, z1 = -21.8, -11.4, 24.8, 46.9, 22.4, 28.0
        xm = (x0 + x1) / 2
        for q in ([(x0, y0), (xm, y0 + 3.4), (xm, y1 - 3.4), (x0, y1)], [(x1, y1), (xm, y1 - 3.4), (xm, y0 + 3.4), (x1, y0)], [(x1, y0), (xm, y0 + 3.4), (x0, y0)], [(x0, y1), (xm, y1 - 3.4), (x1, y1)]):
            B.raw([(x, y, z1 if abs(x - xm) < .01 else z0) for x, y in q], [list(range(len(q)))], [[(x, y) for x, y in q]], LEAD())
        # low east end behind the choir
    with B.paint(C1):
        o = [(6.6, 45.5), (6.6, 49), (3, 51), (-3, 51), (-6.6, 49), (-6.6, 45.5)]
        B.band(o, [(0, 5), (0, 18.9), (.12, 19.0), (.12, 19.3), (-.3, 19.4)], a)
        B.flat([o], 19.2, M.roof)
        for p, q in (((8, 46), (6.5, 46)), ((-6.5, 46), (-8, 46))):    # between it and the vestries
            Wall(B, p, q).rect(0, 1.5, 5, 19.4, a)
            B.flat([rect_ring(min(p[0], q[0]), 45, max(p[0], q[0]), 46)], 19.4, M.roof)


def steps(B):
    """floor before the doors and the steps down to the forecourt"""
    a = M.ashlar
    w = Wall(B, (-14.2, -51.6), (14.2, -51.6))
    with B.paint(col("#b4b1a8")):
        B.flat([[(-14.2, -51.6), (14.2, -51.6), (14.2, -44.5), (-14.2, -44.5)]], FL, a)
        B.steps(w, 0, 28.4, 5.8, FL, 0, .38, 9, a)
        for u in (-.3, 28.4):
            w.slab(u, u + .3, 1.5, FL + .35, -6.5, 3.6, a, "FLRT") if B.fine else None
    if B.fine:
        with B.paint(raw("#8f7440"), 0):
            br = plain("grace_brass", "#ffffff", .35, .8)
            for u in (6.2, 10.8, 17.6, 22.2):  # brass rails
                p = [w.P(u, FL + .92, -.1), w.P(u, 5.95 + .92, 3.35)]
                B.cyl(p[0], p[1], .022, .022, br, 5)
                B.cyl(w.P(u, FL + .92, -.5), p[0], .022, .022, br, 5)
                for d, z in ((-.5, FL), (-.1, FL), (1.6, 6.55), (3.35, 5.95)):
                    B.cyl(w.P(u, z - .1, d), w.P(u, z + .92, d), .02, .02, br, 5)


def build(B):
    n = len(B.f)

    def note(k):
        nonlocal n
        log(k, sum(len(f) - 2 for f in B.f[n:]))
        n = len(B.f)
    with B.put(AX, 0):
        for left in (0, 1):
            with B.put(flip=bool(left)):
                tower(B)
                note("tower")
                nave(B, left)
                note("nave")
                transept(B)
                note("transept")
        middle(B)
        note("middle")
        fleche(B)
        annexes(B)
        steps(B)
        note("fleche, annexes, steps")


def far(B):
    F = far_mat()
    with B.put(AX, 0):
        for f in (False, True):
            with B.put(flip=f):
                r = rect_ring(7.25, -45.6, 16.4, -37.2)
                B.band(r, [(0, 2), (0, 38.8)], F)
                B.band(r, [(0, 47.4), (0, 49.8), (.2, 50), (.2, 51.6), (-1, 51.6), (-1.4, 53.1), (-4.1, 54.5)], F)
                for x, y in ((7.9, -45.0), (15.7, -45.0), (15.7, -37.9), (7.9, -37.9)):
                    B.box((x, y, 43.1), (1.4, 1.4, 8.6), F, faces="xXyY")
                for x, y, a, b in ((11.8, -45.2, .5, .8), (11.8, -37.7, .5, .8), (16.0, -41.4, .8, .5), (7.7, -41.4, .8, .5)):
                    B.box((x, y, 43.1), (a, b, 8.6), F, faces="xXyY")
                B.flat([r], 38.8, F)
                B.flat([r], 47.4, F, up=False)
                B.lathe([(1.45, 5), (1.45, 52.5), (0, 52.5)], F, 6, (7.6, -45.6, 0))
                B.box((8.1, -46.1, 17.8), (1.7, 1.6, 27), F, faces="xXyZ")
                B.box((15.9, -46.1, 16), (1.4, 1.6, 30), F, faces="xXyZ")
                B.box((17.0, -44.8, 16), (1.6, 1.4, 30), F, faces="xXyYZ")
                w = Wall(B, (14.0, -37.3), (14.0, 7.6))
                w.rect(0, w.L, 1.5, 26.3, F)
                for p in BAYS:
                    w.slab(37.3 - p - .55, 37.3 - p + .55, 1.5, 24.8, 0, 1.5, F, "FLRT")
                B.raw([(14.0, -37.3, 26), (14.0, 7.6, 26), (7.9, 7.6, 26.9), (7.9, -37.3, 26.9)], [[0, 1, 2, 3]], [[(0, 0)] * 4], F)
                Wall(B, (7.9, -37.3), (7.9, 44.2)).rect(0, 81.5, 18, 34.9, F)
                for p in (*BAYS, -25.6, -32.1, -38.5):
                    B.box((8.3, -p, 30), (.9, 1.0, 9.2), F, faces="xXyYZ")
                B.raw([(8.1, -44.2, 34.9), (8.1, 39.5, 34.9), (0, 39.5, 45.2), (0, -44.2, 45.2)], [[0, 1, 2, 3]], [[(0, 0)] * 4], F)
                B.raw([(8.1, 39.5, 34.9), (8.1, 44.3, 34.9), (4.05, 48.4, 34.9), (0, 48.4, 34.9), (0, 39.5, 45.2)], [[0, 1, 4], [1, 2, 4], [2, 3, 4]], [[(0, 0)] * 3] * 3, F)
                B.band([(7.9, 44.2), (4.0, 48.2), (0, 48.2)], [(0, 5), (0, 34.9)], F, closed=False)
                t = Wall(B, (22.4, 7.6), (22.4, 18.8))
                shape(B, t, [(0, 4), (11.2, 4), (11.2, 34.8), (5.6, 42.9), (0, 34.8)], F)
                for y in (7.8, 18.6):
                    B.lathe([(1.5, 25), (1.5, 38.3), (0, 41.2)], F, 6, (21.9, y, 0))
                    B.box((22.4, y, 16), (2.6, 2.6, 24), F, faces="xXyYZ")
                Wall(B, (7.9, 7.6), (22.4, 7.6)).rect(0, 14.5, 4, 34.9, F)
                Wall(B, (22.4, 18.8), (7.9, 18.8)).rect(0, 14.5, 4, 34.9, F)
                B.raw([(0, 7.5, 34.85), (22.2, 7.5, 34.85), (22.2, 13.2, 42.8), (0, 13.2, 42.8)], [[0, 1, 2, 3]], [[(0, 0)] * 4], F)
                B.raw([(0, 13.2, 42.8), (22.2, 13.2, 42.8), (22.2, 18.9, 34.85), (0, 18.9, 34.85)], [[0, 1, 2, 3]], [[(0, 0)] * 4], F)
        w = Wall(B, (-7.4, -45.2), (7.4, -45.2))
        w.rect(0, 14.8, 5.6, 39.3, F)
        w.slab(1.4, 2.6, 5.6, 40, 0, .8, F, "FLRT")
        w.slab(12.2, 13.4, 5.6, 40, 0, .8, F, "FLRT")
        B.raw([(-8.1, -44.3, 34.8), (8.1, -44.3, 34.8), (0, -44.3, 45.4)], [[0, 1, 2]], [[(0, 0)] * 3], F)
        B.flat([rect_ring(-7.4, -45.2, 7.4, -44.2)], 39.3, F)
        B.box((0, -47.4, 10.4), (11.6, 4.8, 9.4), F, faces="xXyZ")
        w = Wall(B, (-3.4, -49.8), (3.4, -49.8))
        gable(B, w, 0, 6.8, 15, 7.4, 0, -4.7, F, 0)
        B.lathe([(2.4, 40), (2.2, 50), (1.9, 51), (1.9, 54.5), (1.5, 56.5), (1.2, 57.4), (.3, 75.6), (.08, 81)], F, 6, (0, 13.1, 0))
        B.box((-16.6, 35.8, 13.7), (10.0, 21.8, 17.4), F, faces="xXyY")
        x0, x1, y0, y1, xm = -21.8, -11.4, 24.8, 46.9, -16.6
        B.raw([(x0, y0, 22.4), (x1, y0, 22.4), (x1, y1, 22.4), (x0, y1, 22.4), (xm, y0 + 3.4, 28), (xm, y1 - 3.4, 28)], [[0, 1, 4], [1, 2, 5, 4], [2, 3, 5], [3, 0, 4, 5]], [[(0, 0)] * 3, [(0, 0)] * 4, [(0, 0)] * 3, [(0, 0)] * 4], F)
        B.box((-14.8, 32.4, 12.4), (13.6, 27, 14.8), F, faces="xXyYZ")
        B.box((14.5, 32.5, 12.8), (13, 27, 15.4), F, faces="xXyYZ")
        B.box((29.2, -3.5, 9), (26.5, 3.2, 6.8), F, faces="xXyYZ")
        B.box((0, 47.8, 12), (12, 6, 14.6), F, faces="xXyYZ")


V = [(0, 8, 130, (0, 0, 26), 46), (40, 8, 110, (0, 0, 24), 52), (200, 14, 130, (0, 10, 24), 50)]
def night():
    """floodlights before the west front, lower ones along the sides, a warm lamp in the porch"""
    L, W = [], "#ffe8cb"
    for x in (-31, -20, -9.4, 1.5, 12):
        L.append(dict(at=(x, -57, 6.3), to=(AX + (x - AX) * .85, -46, 13), cd=19000, cone=104, blend=1.0, size=.4, color=W))
    for x in (-30, -14, -5, 11):  # narrow ones for the towers
        L.append(dict(at=(x, -61, 6.0), to=(AX + (12 if x > AX else -12), -44, 42), cd=42000, cone=52, blend=1.0, size=.4, color=W))
    for s in (-1, 1):
        for y in (-26, -2, 22):
            L.append(dict(at=(AX + s * 32, y, 8), to=(AX + s * 13, y, 23), cd=24000, cone=104, blend=1.0, size=.4, color=W))
    L.append(dict(at=(AX, 66, 12), to=(AX, 45, 22), cd=20000, cone=90, blend=1.0, size=.4, color=W))
    L.append(dict(at=(AX, -47.4, 16.2), to=(AX, -47.0, 7), area=(.7, .7), lm=6500, color="#ffc27a"))
    for s in (-1, 1):  # in the bells' chamber
        L.append(dict(at=(AX + s * 12.4, -41.5, 40.5), to=(AX + s * 12.4, -41.5, 60), area=(2.0, 2.0), lm=3600, color="#ffd9a6"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 13, .5) * (1.0 if p["n"][1] < -.7 or p["d"] < 0 and abs(p["n"][0]) > .7 else .7)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=1.1, ao=.55, repairs=2.0, blocks=(3.66, 1.22, .05), lifts=(1.22, .045), q=62))
EYES = [((-6, -92, 4), (-9.4, -40, 25), 78, 0), ((-3, -58, 1.7), (-9.8, -47, 13), 78, 0), ((-9.4, -53.0, 1.7), (-9.4, -45, 10.2), 70, 0), ((6, -51.5, 1.7), (2.2, -45, 10), 76, 0), ((-48, -28, 1.7), (-24, 0, 18), 76, 0), ((36, -70, 30), (-9, -10, 28), 56, 0),
        ((-6, -92, 4), (-9.4, -40, 25), 78, 1), ((-9.4, -70, 34), (-9.4, -40, 34), 48, 0), ((-60, 60, 26), (-10, 20, 28), 60, 0), ((-3, -58, 1.7), (-9.8, -47, 13), 78, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["belfry", "blind", "turret", "side_door", "rose", "porch", "lace", "tracery", "stepped", "gable", "pinnacle", "parapet", "string", "shape", "roof", "rim", "repeat"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else dict(**WEAR, floods=dict(night(), size=1024)))
        k = flag("look")
        look(ob, "grace_cathedral", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-31, -51), (5, -51), (5, -6), (33, -6), (33, -1), (14, -1), (14, 51), (-31, 51)], extrude=2.2, reach=4.5, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
