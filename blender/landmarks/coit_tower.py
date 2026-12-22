"""Coit Tower on Telegraph Hill, 1933: a fluted shaft of concrete, eight tall loggias under eight open arches, on a low base with an eagle over the door.

  tools/b.sh coit_tower.py [--look 0,3] [--fast] [--count]     otherwise it writes the two forms
From the lidar of 2023: middle of the shaft, its radius (5.1 m), all levels, the outline of the base, the terraces; the front turns 14 degrees west of north.
It stands outside the streets one can drive (150 m to the nearest), so there is no form for close by: the finer one is made for 100 m and more."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("coit_tower", 883.04, 2678.62, -14.0, 85.6, "lidar 2023; front = the steps from the parking circle, 14 degrees west of north")
TOWER = lambda: sheet_mat("lm_coit", 1.0, base="coit")
A = lambda: M.ashlar
NICHE = lambda: plain("coit_niche_windows", "#ffffff", .85, 0, "#ffc98a", .25)
PANE = lambda: plain("coit_pane_windows", "#ffffff", .15, 0, "#ffd9a0", .8)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
C1, C2, C3 = col("#a19580"), col("#968a75"), col("#8b8069")
Z0, Z1 = 15.2, 57.8
FL = 6                           # corners across one flute
AP, HW = 4.72, 1.55              # faces of the loggias: distance from the middle, half width
CX, CZ0, CZS = .86, 53.85, 56.0   # arches of the crown: half width, sill, where the round head starts
polar = lambda r, a: (r * math.sin(math.radians(a)), -r * math.cos(math.radians(a)))


class Round(Wall):
    """wall on a circle round the origin: u = metres along it from the front, d outwards; inside=True looks inwards"""

    def __init__(self, B, r, inside=False):
        self.B, self.r, self.s, self.L, self.uo = B, r, -1 if inside else 1, 2 * math.pi * r, 0.0

    def P(self, u, z, d=0.0):
        a, r = self.s * u / self.r, self.r + self.s * d
        return (r * math.sin(a), -r * math.cos(a), z)


def around(B, mat, n0=0):
    """angle and height as the place on the sheet of the shaft"""
    mi = B._m(mat)
    for i in range(n0, len(B.f)):
        if B.mi[i] != mi:
            continue
        P = [B.v[k] for k in B.f[i]]
        x, y = sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P)
        m = math.atan2(x, -y)
        q = []
        for p in P:
            a = math.atan2(p[0], -p[1])
            a += 2 * math.pi * round((m - a) / (2 * math.pi))
            q.append((a / (2 * math.pi), (p[2] - Z0) / (Z1 - Z0)))
        B.uv[i] = q


def slot(B, w, c, h, z0, zs, d0, d1, mat, n=10):
    """sides, sill and soffit of an opening with a round head"""
    w.reveal(c - h, c + h, z0, zs, d0, d1, mat, "LRB")
    top = arc(c, zs, h, 0, 180, n)
    for (xa, ya), (xb, yb) in zip(top, top[1:]):
        B.raw([w.P(xb, yb, d0), w.P(xb, yb, d1), w.P(xa, ya, d1), w.P(xa, ya, d0)], [[0, 1, 2, 3]], [[(0, xb), (.5, xb), (.5, xa), (0, xa)]], mat)


hole = lambda c, h, z0, zs, n=12: [(c - h, z0)] + arc(c, zs, h, 180, 0, n) + [(c + h, z0)]


def shaft(B):
    T = TOWER()
    B.tint = C1
    B.lathe([(5.32, 14.2), (5.32, 15.75), (5.24, 15.88), (5.05, 15.92)], T, 48)
    pts = []
    for i in range(24):  # 24 flutes, 11 cm deep, with sharp arrises between them (they bend by 38 degrees, the flutes by 11 and less)
        a = 15 * i - 7.5
        pts += [polar(5.13 - .11 * math.sin(math.pi * t / FL) ** .6, a + 15 * t / FL) for t in range(FL)]
    zs = [15.9 + 1.76 * k for k in range(16)] + [43.2]
    prof = [(0, z) for z in (zs[0], 17, 26, 36, 43.2)]  # the joints between the lifts are on the sheet
    n = len(pts)
    for (d0, a), (d1, b) in zip(prof, prof[1:]):
        k0, k1 = 1 + d0 / 5.1, 1 + d1 / 5.1
        V = [(x * k0, y * k0, a) for x, y in pts] + [(x * k1, y * k1, b) for x, y in pts]
        F = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        B.raw(V, F, [[(0, 0)] * 4] * n, T)
    return pts


def loggia(B, shaft_ring):
    T, N = TOWER(), NICHE()
    ring = []
    for k in range(8):
        w = Wall(B, (-HW, -AP), (HW, -AP))
        with B.put(angle=45 * k):
            c = HW
            H = [hole(c, 1.15, 43.66, 49.15, 16)] + [hole(c + q, .25, 51.5, 52.55, 8) for q in (-.78, 0, .78)]
            with B.paint(C1):
                shape(B, w, [[(0, 43.2), (2 * c, 43.2), (2 * c, 53.75), (0, 53.75)]] + H, T, 0, None, 1.3)
                slot(B, w, c, 1.15, 43.66, 49.15, 0, -.75, T, 16)
                for q in (-.78, 0, .78):
                    slot(B, w, c + q, .25, 51.5, 52.55, 0, -.42, T, 8)
                p, q = polar(math.hypot(AP, HW), 45 - math.degrees(math.atan2(HW, AP))), (HW, -AP)
                m = polar(math.hypot(AP, HW) * math.cos(math.radians(22.5 - math.degrees(math.atan2(HW, AP)))) - .06, 22.5)
                for a, b in ((q, m), (m, p)):
                    r = Wall(B, a, b)
                    for z0, z1 in ((43.2, 46), (46, 49), (49, 51.4), (51.4, 53.75)):
                        r.rect(0, r.L, z0, z1, T)
                B.balustrade(w, c - 1.15, c + 1.15, 43.66, 1.05, T, 8, .07, -.28, (.05, .05), 4, .26, .15)
            with B.paint(raw("#23282a"), 0):
                for q in (-.78, 0, .78):
                    shape(B, w, hole(c + q, .25, 51.5, 52.55, 8), PANE(), -.42)
            # the space behind the arch
            with B.paint(raw("#a08f73"), 0):
                b = Wall(B, (-1.42, -3.3), (1.42, -3.3))
                shape(B, b, [[(0, 43.6), (b.L, 43.6), (b.L, 50.7), (0, 50.7)], arc(b.L / 2, 48.55, .5, 0, 360, 20)[:-1]], N)
                f = [(-1.42, -3.3), (1.42, -3.3), polar(4.75, 22.5), polar(4.75, -22.5)]
                B.flat([f], 43.66, N)
                B.flat([f], 50.65, N, up=False)
                for s in (-1, 1):  # walls between the bays, with a way through
                    a, e = polar(3.45, 22.5 * s), polar(4.8, 22.5 * s)
                    g = Wall(B, a, e) if s > 0 else Wall(B, e, a)
                    g = Wall(B, e, a) if s > 0 else Wall(B, a, e)
                    B.opening(g, (0, g.L), (43.6, 50.7), [(g.L / 2 - .42, g.L / 2 + .42, 43.66, 46.2)], N, .22, .1)
            with B.paint(raw("#a08f73"), 0):  # the round window's frame and its cross
                oc = arc(b.L / 2, 48.55, .5, 0, 360, 20)[:-1]
                rim(B, b, oc, [(-.11, 0), (-.09, .07), (.02, .07), (.02, -.15)], N, True)
                b.slab(b.L / 2 - .03, b.L / 2 + .03, 48.07, 49.03, -.15, -.06, N, "FLR")
                b.slab(b.L / 2 - .48, b.L / 2 + .48, 48.52, 48.58, -.15, -.06, N, "FTB")
            with B.paint(raw("#1c1a18"), 0):
                shape(B, b, arc(b.L / 2, 48.55, .5, 0, 360, 20)[:-1], DARK(), -.15)
                for s in (-1, 1):
                    a, e = polar(3.45, 22.5 * s), polar(4.8, 22.5 * s)
                    g = Wall(B, e, a) if s > 0 else Wall(B, a, e)
                    g.rect(g.L / 2 - .42, g.L / 2 + .42, 43.66, 46.2, DARK(), .10)
        for v in ((-HW, -AP), (HW, -AP)):
            a = math.radians(45 * k)
            ring.append((v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)))
        a = math.radians(45 * k)
        ring.append((m[0] * math.cos(a) - m[1] * math.sin(a), m[0] * math.sin(a) + m[1] * math.cos(a)))
    k = .93
    small = [(x * k, y * k) for x, y in ring]
    with B.paint(C2):
        B.flat([shaft_ring, ring], 43.2, T)
        B.flat([ring, small], 53.75, T)
        for (x0, y0), (x1, y1) in zip(small, small[1:] + small[:1]):
            B.raw([(x1, y1, 53.25), (x0, y0, 53.25), (x0, y0, 53.75), (x1, y1, 53.75)], [[0, 1, 2, 3]], [[(0, 0)] * 4], T)
        c = [polar(3.0, 15 * i) for i in range(24)]
        B.flat([small, c], 53.25, T)
        for (x0, y0), (x1, y1) in zip(c, c[1:] + c[:1]):
            B.raw([(x1, y1, 50.5), (x0, y0, 50.5), (x0, y0, 53.25), (x1, y1, 53.25)], [[0, 1, 2, 3]], [[(0, 0)] * 4], T)
        B.flat([c], 50.5, T)


def crown(B):
    """drum with eight tall open arches, the piers between them hardly wider than the arches; a cap with a drip on top"""
    T = TOWER()
    o, i = Round(B, 4.2), Round(B, 3.45, True)
    flat = hole(0, CX, CZ0, CZS, 16)
    on = lambda r, x, z: (x, -math.sqrt(r * r - x * x), z)
    for k in range(8):
        with B.put(angle=45 * k), B.paint(C1):
            for R, wall, top in ((4.2, o, 57.35), (3.45, i, 57.45)):
                q = R * math.pi / 8
                h = [(R * math.asin(x / R), z) for x, z in flat]
                shape(B, wall, [[(-q, 53.2), (q, 53.2), (q, top), (-q, top)], h], T, 0, None, .62)
            # reveals, sill and soffit: straight through the drum
            for (xa, za), (xb, zb) in zip(flat, flat[1:] + flat[:1]):
                V = [on(4.2, xb, zb), on(3.45, xb, zb), on(3.45, xa, za), on(4.2, xa, za)]
                e1 = [V[1][j] - V[0][j] for j in range(3)]
                e2 = [V[3][j] - V[0][j] for j in range(3)]
                n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
                m = [sum(v[j] for v in V) / 4 for j in range(3)]
                if n[0] * -m[0] + n[2] * (CZS - .4 - m[2]) < 0:
                    V = V[::-1]
                B.raw(V, [[0, 1, 2, 3]], [[(0, 0)] * 4], T)
    with B.paint(C1):
        B.lathe([(4.2, 57.10), (4.30, 57.15), (4.31, 57.30), (4.25, 57.36), (4.17, 57.52), (4.06, 57.6), (3.6, 57.62), (3.48, 57.56), (3.45, 57.44)], T, 48)
        B.lathe([(4.2, 53.85), (4.26, 53.85), (4.26, 53.75)], T, 48)  # the drum's foot on the loggias' roof


def outline(k=0.0):
    """edge of the base; k = how far inside it"""
    r = 11.05 - k
    a = math.degrees(math.asin((5.8 - k) / r))
    side = [(r * math.cos(math.radians(q)), r * math.sin(math.radians(q))) for q in np.linspace(-a, a, 13)]
    b = math.degrees(math.asin((5.55 - k) / r))
    back = [(r * math.sin(math.radians(q)), r * math.cos(math.radians(q))) for q in np.linspace(b, -b, 13)]
    h = [(5.4 - k, -10.95 + k), (5.4 - k, -8.75 + k), (8.7 - k, -8.75 + k), (8.7 - k, side[0][1])] + side + [(8.7 - k, side[-1][1]), (8.7 - k, 8.65 - k), (back[0][0], 8.65 - k)]
    return h + back + [(-x, y) for x, y in h[::-1]]


def base(B):
    a = A()
    o, i = outline(), outline(.36)
    with B.paint(C1):
        B.band(o, [(0, -8), (0, 5.4), (0, 8.2), (0, 11.12)], a)
        B.flat([o, i], 11.12, a)
        for (x0, y0), (x1, y1) in zip(i, i[1:] + i[:1]):
            Wall(B, (x1, y1), (x0, y0)).rect(0, math.dist((x0, y0), (x1, y1)), 9.98, 11.12, a)
        # the square block under the shaft
        s = 5.72
        r, t = rect_ring(-s, -s, s, s), rect_ring(-s + .3, -s + .3, s - .3, s - .3)
        B.band(r, [(0, 9.9), (0, 14.3)], a)
        B.flat([r, t], 14.3, a)
        B.band(t[::-1], [(0, 13.9), (0, 14.3)], a)
    with B.paint(C3, 0):
        B.flat([i, r], 9.98, M.roof)
        B.flat([t], 13.95, M.roof)
    for s in (-1, 1):  # tall windows of the halls with the murals
        for q in (-3.2, 0, 3.2):
            x = s * (math.sqrt(11.05 ** 2 - q * q) + .012)
            t = math.atan2(q, abs(x))
            w = Wall(B, (x + math.sin(t) * .34, q - .34 * math.cos(t)), (x - math.sin(t) * .34, q + .34 * math.cos(t))) if s > 0 else Wall(B, (x - math.sin(t) * .34, q + .34 * math.cos(t)), (x + math.sin(t) * .34, q - .34 * math.cos(t)))
            with B.paint(raw("#23282a"), 0):
                w.rect(0, w.L, 6.6, 9.4, PANE(), .01)
            with B.paint(C2):
                w.slab(-.12, 0, 6.45, 9.55, 0, .06, a, "FLR")
                w.slab(w.L, w.L + .12, 6.45, 9.55, 0, .06, a, "FLR")
                w.slab(-.12, w.L + .12, 9.4, 9.55, 0, .07, a, "FTB")


def door(B):
    a = A()
    w = Wall(B, (-3.1, -11.35), (3.1, -11.35))
    c = 3.1
    with B.paint(C1):
        B.opening(w, (0, 6.2), (5.3, 12.32), [(c - 1.8, c + 1.8, 6.15, 9.65)], a, 0, 1.5)
        for x, s in ((3.1, 1), (-3.1, -1)):
            g = Wall(B, (x, -11.35), (x, -8.6)) if s > 0 else Wall(B, (x, -8.6), (x, -11.35))
            g.rect(0, g.L, 5.3, 12.32, a)
        B.flat([rect_ring(-3.1, -11.35, 3.1, -8.6)], 12.32, a)
        B.band(rect_ring(-2.45, -10.66, 2.45, -5.7), [(0, 12.3), (0, 13.05)], a)
        r = rect_ring(-2.45, -10.66, 2.45, -5.7), rect_ring(-2.2, -10.41, 2.2, -5.7)
        B.flat(r, 13.05, a)
        B.band(r[1][::-1], [(0, 12.86), (0, 13.05)], a)
        B.flat([r[1]], 12.86, M.roof)
        for s in (-1, 1):  # piers with blunt corners between the leaves of the door
            x = s * 1.2
            p = [(x - .22, -11.2), (x + .22, -11.2), (x + .36, -11.06), (x + .36, -10.6), (x - .36, -10.6), (x - .36, -11.06)]
            B.band(p, [(0, 6.15), (0, 9.65)], a)
        w.rect(c - 1.8, c + 1.8, 6.15, 9.65, a, -1.5)
        w.slab(c - .84, c + .84, 9.1, 9.65, -1.2, -.6, a, "FB")
    with B.paint(raw("#2a2520"), 0):
        w.rect(c - .82, c + .82, 6.15, 9.1, PANE(), -1.42)
    with B.paint(raw("#6b5a34"), 0):
        for q in (-.84, -.03, .78):
            w.slab(c + q, c + q + .06, 6.15, 9.1, -1.42, -1.32, IRON(), "FLR")
        w.slab(c - .84, c + .84, 8.3, 8.38, -1.42, -1.33, IRON(), "FTB")
    # eagle in a ring, two bundles of rods
    with B.paint(C2):
        z = 11.05
        rim(B, w, arc(c, z, .74, 0, 360, 28)[:-1], [(0, 0), (0, .06), (.08, .07), (.09, 0)], a, True)
        half = [(0, -.60), (.10, -.48), (.16, -.20), (.34, -.42), (.50, -.38), (.62, -.12), (.64, .16), (.56, .30), (.36, .34), (.20, .22), (.12, .38), (.10, .52), (0, .60)]
        solid(B, w, Polygon([(c + x, z + y) for x, y in half] + [(c - x, z + y) for x, y in half[-2:0:-1]]), 0, .07, a, a)
        solid(B, w, Polygon([(c + x, z + y) for x, y in ((-.13, -.40), (.13, -.40), (.17, .05), (.09, .36), (-.09, .36), (-.17, .05))]), .06, .13, a, a)
        for s in (-1, 1):
            u = c + s * 1.32
            w.slab(u - .15, u + .15, 10.30, 11.80, 0, .05, a)
            for q in (-.10, 0, .10):
                w.slab(u + q - .035, u + q + .035, 10.34, 11.76, .05, .09, a, "FLR")
            for q in (10.55, 11.5):
                w.slab(u - .17, u + .17, q, q + .09, .05, .11, a)
    with B.paint(raw("#d9d9d5"), 0):
        B.cyl((0, -10.3, 12.9), (0, -10.3, 20.4), .06, .035, IRON(), 6)
        B.sphere((0, -10.3, 20.45), .09, IRON(), 6, 4)


def terraces(B):
    a = A()
    f = Wall(B, (0, -11.35), (1, -11.35))
    top = lambda x0, x1, y0, y1, z: (B.flat([rect_ring(x0, y0, x1, y1)], z, a), B.band(rect_ring(x0, y0, x1, y1), [(0, -9), (0, z)], a))
    with B.paint(C2):
        B.steps(f, -2.6, 2.6, 5.5, 6.15, .0, .42, 4, a)
        top(-5.35, 5.35, -15.35, -10.9, 5.5)
        B.steps(f, -2.9, 2.9, 4.28, 5.5, 4.0, .38, 8, a)
        top(-6.2, 6.2, -23.0, -15.35, 4.28)
        B.steps(f, -2.9, 2.0, 3.05, 4.28, 11.65, .40, 8, a)
        top(-6.2, 5.2, -30.9, -23.0, 3.05)
    with B.paint(C1):
        for s in (-1, 1):
            B.box((s * 3.15, -16.6, 4.4), (.5, 2.6, 4.2), a, faces="xXyYZ")
            B.box((s * 6.6, -15.6, 3.2), (1.9, 1.5, 11.4), a, faces="xXyYZ")
            B.box((s * 5.9, -23.6, 1.6), (1.6, 1.5, 9.1), a, faces="xXyYZ")
        B.box((0, -30.75, 2.1), (6.4, .32, 4.1), a, faces="xXyYZ")
        for s in (-1, 1):
            B.box((s * 3.3, -30.8, 2.1), (.5, .5, 4.3), a, faces="xXyYZ")
    with B.paint(raw("#30363a"), 0):
        B.box((0, -30.95, 2.9), (4.6, .08, .55), IRON(), faces="xXyZz")


def build(B):
    r = shaft(B)
    loggia(B, r)
    crown(B)
    around(B, TOWER())
    base(B)
    door(B)
    terraces(B)


def far(B):
    F = far_mat()
    B.lathe([(5.32, 14.2), (5.3, 15.9), (5.08, 15.92), (5.08, 43.2), (4.78, 43.25)], F, 20)
    for k in range(8):  # the loggias as shallow niches, the arches of the crown open
        with B.put(angle=45 * k):
            w = Wall(B, (-HW, -AP), (HW, -AP))
            H = [hole(HW, 1.15, 43.66, 49.15, 6)]
            shape(B, w, [[(0, 43.2), (2 * HW, 43.2), (2 * HW, 53.75), (0, 53.75)]] + H, F)
            shape(B, w, H[0], F, -1.1)
            for p, q in zip(H[0], H[0][1:]):
                B.raw([w.P(*q), w.P(*q, -1.1), w.P(*p, -1.1), w.P(*p)], [[0, 1, 2, 3]], [[(0, 0)] * 4], F)
            r = Wall(B, (HW, -AP), polar(math.hypot(AP, HW), 45 - math.degrees(math.atan2(HW, AP))))
            r.rect(0, r.L, 43.2, 53.75, F)
            for R, ins in ((4.25, False), (3.45, True)):
                o = Round(B, R, ins)
                q = R * math.pi / 8
                h = R * math.asin(CX / R)
                for x0, x1, z0, z1 in ((-q, -h, 53.2, 57.6), (h, q, 53.2, 57.6), (-h, h, 53.2, CZ0), (-h, h, CZS + CX * .8, 57.6)):
                    o.rect(x0, x1, z0, z1, F)
    B.flat([[polar(4.85, 45 * k + s) for k in range(8) for s in (-18, 18)], [polar(3.45, 22.5 * k) for k in range(16)]], 53.5, F)
    B.flat([[polar(4.25, 22.5 * k) for k in range(16)], [polar(3.45, 22.5 * k) for k in range(16)]], 57.6, F)
    B.flat([[polar(3.45, 22.5 * k) for k in range(16)]], 52.5, F)
    o = outline()
    o = [p for i, p in enumerate(o) if i % 3 == 0 or abs(abs(p[0]) - 8.7) < .01 or abs(abs(p[0]) - 5.4) < .01 or abs(p[1] - 8.65) < .01]
    B.band(o, [(0, -8), (0, 11.0)], F)
    B.flat([o], 11.0, F)
    s = 5.72
    B.band(rect_ring(-s, -s, s, s), [(0, 11.0), (0, 14.3)], F)
    B.flat([rect_ring(-s, -s, s, s)], 14.3, F)
    B.box((0, -8.5, 9.2), (6.2, 5.7, 6.2), F, faces="xXyZ")
    B.box((0, -8.2, 12.7), (4.9, 4.9, .7), F, faces="xXyZ")
    for x0, x1, y0, y1, z in ((-5.35, 5.35, -15.35, -10.9, 5.5), (-6.2, 6.2, -23, -15.35, 4.28), (-6.2, 5.2, -30.9, -23, 3.05)):
        B.box(((x0 + x1) / 2, (y0 + y1) / 2, (z - 9) / 2), (x1 - x0, y1 - y0, z + 9), F, faces="xXyZ")


def night():
    """white floodlights in four groups round the foot, small lamps in the loggias and in the open crown"""
    L = []
    for i in range(8):
        a = 22.5 + 45 * i
        x, y = polar(15.5, a)
        L.append(dict(at=(x, y, 11.6 if y > -9 else 9.0), to=(*polar(4.6, a), 37), cd=36000, cone=92, blend=1.0, size=.35))
        L.append(dict(at=(*polar(21, a), 10.0), to=(*polar(4.2, a), 56), cd=150000, cone=32, blend=1.0, size=.35))
    for i in range(8):
        a = 45 * i
        L.append(dict(at=(*polar(4.35, a), 43.95), to=(*polar(3.9, a), 50), area=(.9, .25), lm=700, color="#ffd9a8"))
        L.append(dict(at=(*polar(4.62, a + 22.5), 53.4), to=(*polar(4.2, a + 22.5), 57), area=(.5, .2), lm=600))
    L.append(dict(at=(0, 0, 53.4), to=(0, 0, 58), area=(2.4, 2.4), lm=5000, color="#ffe6c4"))
    for q in (-1, 1):
        L.append(dict(at=(q * 10, -27, 3.4), to=(q * 2, -11, 9.5), cd=14000, cone=80, blend=1.0))
    L.append(dict(at=(0, -11.7, 9.55), to=(0, -11.3, 6), area=(2.4, .3), lm=900, color="#ffcf98"))
    return dict(lamps=L)


WEAR = dict(dirt=dict(strength=1.0, ao=.6, repairs=1.0, lifts=(1.76, .03)))
V = [(0, 8, 90, (0, 0, 30), 46), (30, 4, 60, (0, -6, 12), 50), (200, 6, 90, (0, 0, 30), 46)]
EYES = [((20, -110, 12), (0, 0, 32), 40, 0), ((8, -40, 7), (0, -6, 12), 66, 0), ((26, -40, 46), (0, 0, 49), 30, 0), ((20, -110, 12), (0, 0, 32), 40, 1), ((26, -40, 46), (0, 0, 49), 30, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["shaft", "loggia", "crown", "base", "door", "terraces", "shape", "balustrade", "steps"], globals())
        b = CM("x")
        build(b)
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), wear=dict(**WEAR, floods=night()) if not flag("far") else None)
        k = flag("look")
        look(ob, "coit_tower", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-11, -31), (11, -31), (11, 11), (-11, 11)], extrude=.7, reach=2.2, far_size=512, size=(700, 700), to=600, wear=dict(**WEAR, floods=night()))
