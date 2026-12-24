"""Saints Peter and Paul Church on Washington Square, 1924: white concrete, a gabled front with a rose window and three pointed portals between
two square towers, each with an open belfry, gablets and pinnacles and an octagonal spire with lucarnes, 58.8 m to the crosses.

From the lidar (2023), model frame with the towers' fronts at Y = 0: towers 7 x 9 m, their centres 20.5 m apart; corner buttresses to 29.4 m,
the towers' walls to 25.7 m, the belfries 6 m square, gablets to 37.6 m and pinnacles to 38.7 m, the spires from about 36 m; the front
between the towers to 23.2 m with its gable to 31.3 m; the nave 12.5 m wide with a flat roof at 23.2 m, the aisles at 21.2 m behind
parapets at 22.3 m, the church 29 m wide and 49.5 m deep. Neighbours stand against both sides up to 12 to 17 m.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from gothic import *  # noqa

S = Site("ss_peter_paul", 501.80, 2565.81, 170.5, 24.0, "lidar 2023: tower fronts and spires fitted; front = Filbert Street and Washington Square")
WHITE, WHITE2, WARM = col("#d8d3c7"), col("#cdc7ba"), col("#c9bfae")
STONE = lambda: M.smooth
GL = lambda: sheet_mat("lm_stained_windows", 2.0, emissive=True, base="stained", strength=.9)
WOOD = lambda: plain("lm_church_door", "#4a3526", .55, 0)
LOUVRE = lambda: plain("lm_louvre", "#3a3936", .7, 0)
GOLD = lambda: plain("lm_mosaic_gold", "#b8913f", .35, .6)
TX0, TX1, TY0, TY1 = 6.75, 13.75, 0.0, 9.0        # right tower; the left one is its mirror
TC = ((TX0 + TX1) / 2, (TY0 + TY1) / 2)
FLOOR = 1.6
NAVE, AISLE, PAR, WALL_T = 23.2, 21.2, 22.3, 25.7
DEEP, HALF = 49.5, 14.5


def string_course(B, w, u0, u1, z, d=0.0):
    B.ledge(w, u0, u1, z, [(0, 0), (.06, .03), (.12, .1), (.12, .2), (0, .3)], STONE(), d)


def round_reveal(B, w, pts, d0, d1, mat):
    """the sides of a round opening (pts counter-clockwise on the wall)"""
    for (xa, ya), (xb, yb) in zip(pts, pts[1:] + pts[:1]):
        B.raw([w.P(xa, ya, d0), w.P(xa, ya, d1), w.P(xb, yb, d1), w.P(xb, yb, d0)], [[0, 1, 2, 3]], [[(0, 0), (.4, 0), (.4, .3), (0, .3)]], mat)


def portal(B, w, c, h, zs, H, depth, orders=3):
    """a pointed portal: stepped orders going in, a tympanum and doors at the back, steps up to the floor"""
    a = STONE()
    k = 8
    for i in range(orders):
        d0, d1 = -depth * i / orders, -depth * (i + 1) / orders
        hh = h - .18 * i
        w.reveal(c - hh, c + hh, FLOOR - 1.6, zs, d0, d1, a, "LR")
        top = pointed(c, zs, hh, H - .12 * i, k)
        for (xa, ya), (xb, yb) in zip(top, top[1:]):
            B.raw([w.P(xb, yb, d0), w.P(xb, yb, d1), w.P(xa, ya, d1), w.P(xa, ya, d0)], [[0, 1, 2, 3]], [[(0, xb), (.3, xb), (.3, xa), (0, xa)]], a)
        if i + 1 < orders:                                     # the face of the next order back
            n = gate(c, hh, FLOOR - 1.6, zs, H - .12 * i, k)
            m = gate(c, h - .18 * (i + 1), FLOOR - 1.6, zs, H - .12 * (i + 1), k)
            lace(B, w, n, [m], d1, d1, a)
    hi, Hi = h - .18 * (orders - 1), H - .12 * (orders - 1)
    with B.paint(WARM, .02):                                   # tympanum over the doors
        shape(B, w, [(c - hi, zs - .5), (c + hi, zs - .5)] + pointed(c, zs, hi, Hi, k)[1:-1], GOLD(), -depth - .01)
    with B.paint((1, 1, 1), 0):
        w.rect(c - hi, c + hi, FLOOR, zs - .5, WOOD(), -depth - .02)
    with B.paint(WHITE2, .02):
        w.slab(c - hi, c + hi, zs - .62, zs - .5, -depth - .02, -depth + .25, a, "FTB")
        B.steps(w, c - hi, c + hi, FLOOR - 1.6, FLOOR, -depth + 1.2, .3, 4, a, side=False)


def tower(B):
    """the right tower; build() mirrors it for the left one"""
    a = STONE()
    x0, x1, y0, y1 = TX0, TX1, TY0, TY1
    cx, cy = TC
    with B.paint(WHITE, .03):
        # front: a side portal, a tall lancet, a round window, a pierced parapet
        w = Wall(B, (x0, y0), (x1, y0))
        L = w.L
        c = L / 2
        rose = arc(c, 21.4, .95, 0, 360, 20)[:-1]
        shape(B, w, [[(0, -3), (L, -3), (L, 24.6), (0, 24.6)], gate(c, 1.45, FLOOR - 1.6, 6.9, 1.6, 8), gate(c, .72, 11.0, 17.4, 1.0, 7), rose[::-1]], a, 0, None, 2.4)
        portal(B, w, c, 1.45, 6.9, 1.6, 1.2, 2)
        tracery(B, w, c, .72, 11.0, 17.4, 1.0, 2, a, GL(), 0, .55, .11, hood=True)
        rim(B, w, rose + rose[:1], [(-.02, 0), (-.02, .08), (-.14, .12), (-.18, 0)], a, True)
        round_reveal(B, w, rose, 0, -.4, a)
        with B.paint((1, 1, 1), 0):
            shape(B, w, rose, GL(), -.4)
        string_course(B, w, 0, L, 10.2)
        string_course(B, w, 0, L, 19.6)
        parapet(B, w, 0, L, 24.6, WALL_T, 4, a, .0, .3, "foil")
        # the outer side (seen over the neighbours), the back over the aisle's roof, the inner side over the front's roof
        for p, q, z0 in (((x1, y0), (x1, y1), -3), ((x1, y1), (x0, y1), AISLE - .4), ((x0, y1), (x0, y0), NAVE - .4)):
            s = Wall(B, p, q)
            if z0 < 0:
                shape(B, s, [[(0, z0), (s.L, z0), (s.L, 24.6), (0, 24.6)], gate(s.L / 2, .72, 11.0, 17.4, 1.0, 7)], a, 0, None, 2.4)
                tracery(B, s, s.L / 2, .72, 11.0, 17.4, 1.0, 2, a, GL(), 0, .55, .11, hood=True)
                string_course(B, s, 0, s.L, 10.2)
                string_course(B, s, 0, s.L, 19.6)
            else:
                s.rect(0, s.L, z0, 24.6, a)
            parapet(B, s, 0, s.L, 24.6, WALL_T, 4 if s.L > 8 else 3, a, .0, .3, "foil")
        B.flat([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], 24.6, M.roof)
    # corner buttresses, stepped, each with a pinnacle on top
    prof = [(.7, -3), (.7, 12.4), (.5, 12.9), (.5, 22.0), (.3, 22.4), (.3, 26.3)]
    with B.paint(WHITE2, .03):
        for u0, p, q in ((-.45, (x0, y0), (x1, y0)), (L - .45, (x0, y0), (x1, y0)), (-.45, (x1, y0), (x1, y1)), (9.0 - .45, (x1, y0), (x1, y1))):
            w = Wall(B, p, q)
            stepped(B, w, u0, u0 + .9, prof, a)
            B.flat([[w.P(u0, 0, 0)[:2], w.P(u0 + .9, 0, 0)[:2], w.P(u0 + .9, 0, .3)[:2], w.P(u0, 0, .3)[:2]]], 26.3, a)
        for px, py in ((x0, y0 - .15), (x1 + .15, y0 - .15), (x1 + .15, y1)):
            pinnacle(B, px, py, 26.3, .75, .8, 2.3, a, 3)
    belfry(B, cx, cy)
    spire(B, cx, cy)


def belfry(B, cx, cy):
    """the open stage over the roofs: on each side two tall pointed openings with louvres, a gablet, a pinnacle at each corner"""
    a = STONE()
    h = 3.0
    z0, z1 = 24.6, 35.6
    for k in range(4):
        with B.put(cx, cy, 90 * k), B.paint(WHITE, .03):
            w = Wall(B, (-h, -h), (h, -h))
            L = w.L
            ms = (L / 2 - 1.15, L / 2 + 1.15)
            shape(B, w, [[(0, z0), (L, z0), (L, z1), (0, z1)]] + [gate(m, .78, 27.0, 32.6, 1.15, 7) for m in ms], a, 0, None, 2.0)
            for m in ms:
                w.reveal(m - .78, m + .78, 27.0, 32.6, 0, -.6, a, "LRB")
                top = pointed(m, 32.6, .78, 1.15, 7)
                for (xa, ya), (xb, yb) in zip(top, top[1:]):
                    B.raw([w.P(xb, yb, 0), w.P(xb, yb, -.6), w.P(xa, ya, -.6), w.P(xa, ya, 0)], [[0, 1, 2, 3]], [[(0, xb), (.6, xb), (.6, xa), (0, xa)]], a)
                rim(B, w, top, [(-.02, 0), (-.02, .08), (-.12, .12), (-.16, 0)], a)
                with B.paint((1, 1, 1), 0):
                    for i in range(9):                         # louvres
                        zz = 27.3 + i * .6
                        B.raw([w.P(m - .78, zz, -.25), w.P(m + .78, zz, -.25), w.P(m + .78, zz + .32, -.45), w.P(m - .78, zz + .32, -.45)], [[0, 1, 2, 3]], [[(0, 0), (1.56, 0), (1.56, .3), (0, .3)]], LOUVRE())
                    shape(B, w, gate(m, .78, 27.0, 32.6, 1.15, 7), LOUVRE(), -.58)
            w.slab(L / 2 - .12, L / 2 + .12, 27.0, 33.4, -.1, .05, a, "FLR")     # a slim shaft between the openings
            string_course(B, w, 0, L, 26.7)
            string_course(B, w, 0, L, z1 - .3)
            gable(B, w, .35, L - .35, z1, 2.0, .15, -.6, a, .08)
            pinnacle(B, -h + .05, -h + .05, z1 - .3, .8, 1.0, 2.4, a, 3)
    with B.paint(WHITE2, 0):
        B.flat([[(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]], z1, M.roof)


def spire(B, cx, cy):
    """octagonal spire with lucarnes at its foot, crockets on its edges, a ball and a cross"""
    a = STONE()
    z0, z1, r0 = 35.6, 57.0, 2.95
    ring = lambda r, z: [(r * math.cos(math.radians(22.5 + 45 * i)), r * math.sin(math.radians(22.5 + 45 * i)), z) for i in range(8)]
    with B.put(cx, cy), B.paint(WHITE, .03):
        V = ring(r0, z0) + ring(r0 * .93, z0 + 1.4) + [(0, 0, z1)]
        F = [[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)] + [[8 + i, 8 + (i + 1) % 8, 16] for i in range(8)]
        B.raw(V, F, [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 8 + [[(0, 0), (2.3, 0), (1.15, 20)]] * 8, a)
        for k in range(4):                                     # lucarnes on four of the faces
            r = r0 * .93 * math.cos(math.radians(22.5)) - .55
            t = math.radians(90 * k)
            with B.put(math.cos(t) * r, math.sin(t) * r, 90 * k - 90):
                w = Wall(B, (-.55, 0), (.55, 0))
                w.slab(0, 1.1, 38.0, 40.2, -1.6, 0.0, a, "FLR")
                gable(B, w, 0, 1.1, 40.2, 1.0, 0.0, -1.6, a, .05)
                with B.paint((1, 1, 1), 0):
                    shape(B, w, gate(.55, .28, 38.3, 39.6, .35, 5), LOUVRE(), .01)
        for i in range(8):                                     # crockets up the edges
            q = math.radians(22.5 + 45 * i)
            for j in range(1, 8):
                t = j / 8.5
                r = r0 * .93 * (1 - t) + .06
                B.box((r * math.cos(q), r * math.sin(q), z0 + 1.4 + (z1 - z0 - 1.4) * t), (.22, .22, .26), a, faces="xXyYZ")
        B.sphere((0, 0, z1 + .15), .28, a, 10, 6)
        with B.paint(col("#d6c9a2"), 0):
            B.box((0, 0, z1 + 1.0), (.14, .14, 1.6), M.metal, faces="xXyYZ")
            B.box((0, 0, z1 + 1.25), (.75, .14, .14), M.metal, faces="xXyYzZ")


def front(B):
    """between the towers: the main portal, a frieze, the rose window, the gable with a blind arcade and a cross"""
    a = STONE()
    w = Wall(B, (-TX0, 0), (TX0, 0))
    L = w.L
    c = L / 2
    R, zr = 3.2, 16.6
    circle = arc(c, zr, R, 0, 360, 40)[:-1]
    with B.paint(WHITE, .03):
        shape(B, w, [[(0, -3), (L, -3), (L, NAVE), (c + 5.4, NAVE), (c, 31.3), (c - 5.4, NAVE), (0, NAVE)], gate(c, 2.3, FLOOR - 1.6, 7.9, 2.4, 8), circle[::-1]], a, 0, None, 2.4)
        portal(B, w, c, 2.3, 7.9, 2.4, 1.5, 3)
        for s in (-1, 1):                                       # colonnettes in the jambs
            for i in range(3):
                u = c + s * (2.3 - .18 * i + .05)
                B.cyl(w.P(u, FLOOR, -.25 - .5 * i), w.P(u, 7.9, -.25 - .5 * i), .09, .09, a, 8)
        rim(B, w, pointed(c, 7.9, 2.3, 2.4, 8), [(-.02, 0), (-.02, .1), (-.2, .16), (-.3, 0)], a)
        w.slab(c - 4.6, c + 4.6, 10.9, 12.0, 0, .12, a, "FTBLR")      # the frieze over the portal
        with B.paint((1, 1, 1), 0):
            w.rect(c - 4.3, c + 4.3, 11.1, 11.8, GOLD(), .125)
        string_course(B, w, 0, L, 10.2)
        string_course(B, w, 0, L, 22.4)
        round_reveal(B, w, circle, 0, -.6, a)
        rim(B, w, circle + circle[:1], [(-.24, 0), (-.24, .10), (-.05, .16), (0, .05), (.14, -.04), (.18, -.22), (.34, -.30), (.40, -.55)], a, True)
        with B.paint((1, 1, 1), 0):
            shape(B, w, arc(c, zr, R - .15, 0, 360, 32)[:-1], GL(), -.6)
        cells = [foil(c, zr, .55, 6, 3)]
        for i in range(12):                                     # twelve spokes round a six-lobed eye
            q, hw = 2 * math.pi * i / 12, math.pi / 12
            P = [(.78, -hw * .6), (.78, hw * .6), (2.2, hw * .78), (2.75, hw * .5), (2.95, 0), (2.75, -hw * .5), (2.2, -hw * .78)]
            cells.append(Polygon([(c + r * math.cos(q + t), zr + r * math.sin(q + t)) for r, t in P]))
        lace(B, w, arc(c, zr, R - .12, 0, 360, 32)[:-1], cells, -.58, -.38, a, k=.012)
        rim(B, w, [(c - 5.6, NAVE - .1), (c, 31.45), (c + 5.6, NAVE - .1)], [(0, 0), (0, .12), (.14, .2), (.3, .05), (.3, 0)], a)
        for i in range(-3, 4):                                  # blind arcade under the gable
            u = c + i * 1.15
            top = 30.0 - abs(i) * 1.62
            if top - 24.0 < 1.6:
                continue
            w.reveal(u - .38, u + .38, 24.0, top - .7, 0, -.18, a, "LRB")
            shape(B, w, gate(u, .38, 24.0, top - .7, .45, 4), a, -.18)
    with B.paint(col("#d6c9a2"), 0):
        B.box((0, -.1, 32.1), (.13, .13, 1.5), M.metal, faces="xXyYZ")
        B.box((0, -.1, 32.35), (.7, .13, .13), M.metal, faces="xXyYzZ")


def body(B):
    """the nave and aisles behind: side walls with lancets where they stand over the neighbours, the back, flat roofs behind parapets"""
    a = STONE()
    with B.paint(WHITE2, .03):
        for side in (-1, 1):
            p, q = ((HALF, TY1), (HALF, DEEP)) if side > 0 else ((-HALF, DEEP), (-HALF, TY1))
            w = Wall(B, p, q)
            L = w.L
            bays = [L * (i + .5) / 8 for i in range(8)]
            shape(B, w, [[(0, -3), (L, -3), (L, PAR - .4), (0, PAR - .4)]] + [gate(u, .62, 13.6, 18.8, .85, 6) for u in bays], a, 0, None, 2.4)
            for u in bays:
                tracery(B, w, u, .62, 13.6, 18.8, .85, 2, a, GL(), 0, .5, .1)
            for i in range(1, 8):
                stepped(B, w, L * i / 8 - .35, L * i / 8 + .35, [(.45, -3), (.45, 17.0), (.25, 17.6), (.25, 20.8)], a)
            string_course(B, w, 0, L, 12.8)
            parapet(B, w, 0, L, PAR - .4, PAR, 12, a, .0, .3, "slot")
        w = Wall(B, (HALF, DEEP), (-HALF, DEEP))
        L = w.L
        shape(B, w, [[(0, -3), (L, -3), (L, PAR - .4), (0, PAR - .4)], gate(L / 2, 1.6, 11.5, 18.6, 2.0, 7)], a, 0, None, 2.4)
        tracery(B, w, L / 2, 1.6, 11.5, 18.6, 2.0, 3, a, GL(), 0, .6, .13, hood=True)
        string_course(B, w, 0, L, 10.6)
        parapet(B, w, 0, L, PAR - .4, PAR, 12, a, .0, .3, "slot")
        for p, q in (((6.25, TY1), (6.25, DEEP)), ((-6.25, DEEP), (-6.25, TY1)), ((6.25, DEEP), (-6.25, DEEP))):     # the nave over the aisles
            s = Wall(B, p, q)
            s.rect(0, s.L, AISLE - .1, NAVE, a)
            B.ledge(s, 0, s.L, NAVE - .3, [(0, 0), (.1, .05), (.12, .3)], a)
    with B.paint(col("#8a857d"), .02):
        B.flat([[(-6.25, TY1), (6.25, TY1), (6.25, DEEP), (-6.25, DEEP)]], NAVE, M.roof)
        for s in (-1, 1):
            r = [(6.25, TY1), (HALF, TY1), (HALF, DEEP), (6.25, DEEP)]
            B.flat([r if s > 0 else [(-x, y) for x, y in r[::-1]]], AISLE, M.roof)
        B.flat([[(-TX0, 0), (TX0, 0), (TX0, TY1), (-TX0, TY1)]], NAVE, M.roof)


def build(B):
    with B.put(flip=True):
        tower(B)
    tower(B)
    front(B)
    body(B)
