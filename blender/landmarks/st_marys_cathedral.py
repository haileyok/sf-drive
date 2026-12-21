"""St. Mary's Cathedral, 1971, on Cathedral Hill: eight hyperbolic paraboloids of travertine that rise from a square to a cross, over a wide low hall of glass and stone.

  tools/b.sh st_marys_cathedral.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
From the lidar of 2023: the square of the roof slab and its slopes, the ends of the four arms (20.2 m from the middle, 69 m up), the terrace, the bridges to the sides, the
forecourt. The shell itself is what the four corners of each patch make of it; the lidar lies within .25 m of it. Under the slab all four sides are alike, only the front has
the wide bay with the bronze relief."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from shapely import affinity
from shapely.geometry import Point, box

S = Site("st_marys_cathedral", -823.92, 655.21, math.degrees(6.118), 57.06, "lidar 2023; front = Geary Boulevard")
CX, CY = .9, -.45                 # middle of the building
RS, RF = 35.85, 31.0              # half side of the slab; where its slope begins
RB, RA, HA = 18.4, 20.2, 1.65     # half side of the shell's foot, reach and half width of the arms
ZB, ZT = 26.2, 69.0
ZP, ZF = 9.6, 10.36               # terrace, floor
T1, T2, T3 = col("#bdb5a2"), col("#b2a995"), col("#a59c88")
ST = lambda: M.stone
A = lambda: M.ashlar
GL = lambda: sheet_mat("lm_stained_windows", 2.0, emissive=True, base="stained", strength=.9)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
BRONZE = lambda: plain("lm_bronze", "#ffffff", .45, .6)
SILVER = lambda: plain("lm_letters", "#ffffff", .4, .2)
NAVE = Lobby("st_marys_rooms_windows", (15.2, 10.8, 19), ("nave",), .62, .48)
GLOBE = lambda: plain("st_marys_globe_glow", "#e6e2d6", .25, 0, "#ffe0b0", 5.0)
FRAME = raw("#4a4336")


# ------------------------------------------------------------------ the shell

def patch(B, s):
    """right (s = 1) or left half of one side: a surface over four corners, straight lines both ways"""
    P00, P10 = Vector((HA, -RA, 25.35)), Vector((RB, -RB, 25.95))
    P01, P11 = Vector((HA, -RA, ZT)), Vector((HA, -HA, ZT))
    nu, nv = (18, 30) if B.fine else (6, 9)
    V, U = [], []
    for j in range(nv + 1):
        t = j / nv
        a, b = P00.lerp(P01, t), P10.lerp(P11, t)
        L = (b - a).length
        for i in range(nu + 1):
            p = a.lerp(b, (i / nu) ** 1.25)
            V.append((p.x * s, p.y, p.z))
            U.append((L * (i / nu) ** 1.25 / 1.5 + (0 if s > 0 else 7.2), p.z / 1.5))
    k = nu + 1
    F = [[j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i] for j in range(nv) for i in range(nu)]
    if s < 0:
        F = [f[::-1] for f in F]
    B.raw(V, F, [[U[q] for q in f] for f in F], ST())


def arm(B):
    """the end of an arm: two fins, the strip of coloured glass between them, sunk"""
    w = Wall(B, (-HA, -RA), (HA, -RA))
    zb, zt, f = 25.3, 68.1, .46
    n = 26 if B.fine else 6
    with B.paint(T1):
        for a, b in ((0, f), (2 * HA - f, 2 * HA)):
            for i in range(n):
                za, zz = zb + (ZT - zb) * i / n, zb + (ZT - zb) * (i + 1) / n
                w.rect(a, b, za, zz - (.02 if B.fine else 0), ST())
        w.reveal(f, 2 * HA - f, zb, zt, 0, -.85, ST(), "LRT")
        w.rect(f, 2 * HA - f, zt, ZT, ST())
    g0, g1 = f, 2 * HA - f
    n = 12 if B.fine else 1
    for i in range(n):
        za, zz = zb + .5 + (zt - zb - .5) * i / n, zb + .5 + (zt - zb - .5) * (i + 1) / n
        w.rect(g0, g1, za, zz, GL(), -.80, [(g0 + i * 1.7, za), (g1 + i * 1.7, za), (g1 + i * 1.7, zz), (g0 + i * 1.7, zz)])
    with B.paint(FRAME, 0):
        F = "FLR" if B.fine else "F"
        for q in (.30, .5, .70):
            u = g0 + (g1 - g0) * q
            w.slab(u - .035, u + .035, zb, zt, -.80, -.62, BRONZE(), F)
        n = 40 if B.fine else 14
        for i in range(n):
            z = zb + .5 + (zt - zb - .5) * i / n
            w.slab(g0, g1, z - .045, z + .045, -.80, -.66 + .05 * (i % 4 == 0), BRONZE(), "FTB" if B.fine else "F")
        if B.fine:  # short bars that break the squares up
            r = random.Random(4)
            for i in range(n):
                z = zb + .5 + (zt - zb - .5) * i / n
                h = (zt - zb - .5) / n
                for _ in range(2):
                    q = g0 + (g1 - g0) * r.choice((.10, .20, .40, .60, .80, .90))
                    w.slab(q - .02, q + .02, z, z + h, -.80, -.70, BRONZE(), "FLR")


def shell(B):
    with B.put(CX, CY):
        for k in range(4):
            with B.put(angle=90 * k):
                with B.paint(T1, .02):
                    patch(B, 1)
                    patch(B, -1)
                arm(B)
        x = [(-HA, -RA), (HA, -RA), (HA, -HA), (RA, -HA), (RA, HA), (HA, HA), (HA, RA), (-HA, RA), (-HA, HA), (-RA, HA), (-RA, -HA), (-HA, -HA)]
        i = [(p * (1 - .38 / max(abs(p), .38 + 1e-6)) if abs(p) > HA + .1 else math.copysign(HA - .38, p), q * (1 - .38 / max(abs(q), .38 + 1e-6)) if abs(q) > HA + .1 else math.copysign(HA - .38, q)) for p, q in x]
        with B.paint(T2):
            B.flat([x, i], ZT, A())
            B.band(i[::-1], [(0, ZT - .5), (0, ZT)], A())
        with B.paint(raw("#3c4247"), 0):
            B.flat([i], ZT - .45, M.roof)
        # the cross
        with B.paint(raw("#8f8468"), 0):
            m = BRONZE()
            B.lathe([(.75, ZT - .45), (.75, ZT + .5), (.55, ZT + .9), (.24, ZT + 1.1)], m, 8)
            B.cyl((0, 0, ZT + 1), (0, 0, 78.4), .17, .13, m, 6)
            B.box((0, 0, 81.7), (.24, .22, 7.0), m)
            B.box((0, 0, 82.4), (3.9, .22, .24), m)


# ------------------------------------------------------------------ the slab

def slab(B):
    sq = lambda r: rect_ring(-r, -r, r, r)
    with B.put(CX, CY):
        with B.paint(T1, .03):
            B.band(sq(RS), [(-.25, 21.28), (0, 21.30), (0, 22.55), (-.03, 22.6), (-.42, 22.6), (-.45, 21.75)], A())
            if B.fine:  # joints of the fascia
                pass
        with B.paint(T3):
            B.flat([sq(RS - .2)], 21.29, M.smooth, up=False)
        with B.paint(raw("#8a857b"), 0):
            B.flat([sq(RS - .45), sq(RF)], 21.78, M.roof)
        with B.paint(T2, .02):  # the slopes: slabs of travertine too
            n = 10 if B.fine else 1
            for k in range(4):
                with B.put(angle=90 * k):
                    for i in range(n):
                        a, b = i / n, (i + 1) / n
                        r0, r1 = RF + (RB - .1 - RF) * a, RF + (RB - .1 - RF) * b
                        z0, z1 = 21.75 + (ZB - 21.75) * a, 21.75 + (ZB - 21.75) * b
                        m = max(1, round(r0 / 4)) if B.fine else 1
                        for j in range(m):
                            p, q = -1 + 2 * j / m, -1 + 2 * (j + 1) / m
                            L = [(p * r0, -r0, z0), (q * r0, -r0, z0), (q * r1, -r1, z1), (p * r1, -r1, z1)]
                            B.raw(L, [[0, 1, 2, 3]], [[(v[0], (RF - r) * 1.06) for v, r in zip(L, (r0, r0, r1, r1))]], A())
        if B.fine:  # drains and hatches on the flat strip
            with B.paint(raw("#6f6b64"), 0):
                for x, y in ((-33, -20), (33, 12), (12, 33.2), (-9, 33.0)):
                    B.box((x, y, 22.0), (.9, .9, .5), IRON(), faces="xXyYZ")


# ------------------------------------------------------------------ under it

ROWS = [ZF + 1.26 * i for i in range(9)]


def courses(B, w, u0, u1, L=3.1, top=20.5, d=0.0):
    """wide courses of travertine with a narrow, rougher and sunk one between them"""
    n = 7
    h = (top - ZF) / n
    m = max(1, round((u1 - u0) / L))
    if not B.fine:
        for i in range(n):
            z = ZF + h * i
            with B.paint(T1):
                w.rect(u0, u1, z + .27, z + h, A(), d)
            with B.paint(T3):
                w.rect(u0, u1, z, z + .27, A(), d - .03)
        return
    for i in range(n):
        z = ZF + h * i
        with B.paint(T3, .05):
            w.rect(u0, u1, z, z + .27, ST(), d - .04)
        for j in range(m):
            a, b = u0 + (u1 - u0) * j / m, u0 + (u1 - u0) * (j + 1) / m
            with B.paint(T1, .055):
                e = .012
                w.slab(a + (e if j else 0), b - (e if j < m - 1 else 0), z + .27, z + h, d - .04, d, A(), "FLRTB")


def fin(B, u, out, half):
    """a thin wall that stands out beside a door"""
    w = Wall(B, (u - half, -out), (u + half, -out))
    with B.paint(T1, .03):
        n = 7 if B.fine else 1
        for i in range(n):
            za, zb = ZF + (21.3 - ZF) * i / n, ZF + (21.3 - ZF) * (i + 1) / n
            w.slab(0, 2 * half, za, zb - (.012 if B.fine else 0), -3.4, 0, A(), "FLR")


def glazing(B, a, b, y, z1=21.0):
    """glass wall from the floor to the slab, with bronze posts"""
    w = Wall(B, (a, -y), (b, -y))
    n = max(1, round(w.L / 1.52))
    for i in range(n) if B.fine else (0,):
        p, q = (w.L * i / n, w.L * (i + 1) / n) if B.fine else (0, w.L)
        w.rect(p, q, ZF, z1, NAVE.mat(), 0, NAVE.front((p, q), (ZF, z1), w.a[0], ZF, w.L))
    F = "FLR" if B.fine else "F"
    with B.paint(FRAME, 0):
        for i in range(n + 1):
            u = w.L * i / n
            w.slab(max(0, u - .05), min(w.L, u + .05), ZF, z1, 0, .16, BRONZE(), F)
        for z in (ZF + .0, ZF + 2.72, ZF + 6.6, z1 - .2):
            w.slab(0, w.L, z, z + (.12 if z > ZF else .22), 0, .11, BRONZE(), "FTB" if B.fine else "F")
    if B.fine:
        with B.paint(raw("#b9b1a0"), 0):  # curtains and the piers inside, seen through it
            pass


def doors(B, w, a, b, n, top):
    """bronze leaves with narrow panes"""
    lw = (b - a) / n
    w.rect(a, b, ZF, top, NAVE.mat(), -.06, NAVE.front((0, b - a), (ZF, top), "doors", ZF, b - a))
    with B.paint(raw("#6a5636"), .04):
        m = BRONZE()
        F = "FLRTB" if B.fine else "F"
        for i in range(n):
            u = a + lw * i
            for p, q in ((u + .015, u + .12), (u + lw - .12, u + lw - .015)):
                w.slab(p, q, ZF + .02, top, -.06, 0, m, F)
            for p, q in ((ZF + .02, ZF + .34), (ZF + 1.02, ZF + 1.12), (top - .14, top)):
                w.slab(u + .12, u + lw - .12, p, q, -.06, -.005, m, F)
            if B.fine:
                k = u + lw - .17 if i % 2 == 0 else u + .17
                x0, x1 = w.P(k, ZF + .85, .07), w.P(k, ZF + 1.35, .07)
                B.cyl(x0, x1, .016, .016, m, 6)
                for z in (ZF + .9, ZF + 1.3):
                    B.cyl(w.P(k, z, 0), w.P(k, z, .07), .010, .010, m, 5)


def grille(B, w, a, b, z0, z1, seed):
    """cast bronze above the side doors: upright bars, broken again and again"""
    r = random.Random(seed)
    with B.paint(raw("#3d3322"), 0):
        w.rect(a, b, z0, z1, DARK(), -.16)
    m = BRONZE()
    with B.paint(raw("#75603b"), .12):
        w.slab(a, b, z0 - .3, z0, -.2, .03, m, "FTB")
        n = 15 if B.fine else 6
        for i in range(n):
            u = a + (b - a) * (i + .5) / n
            z = z0
            while z < z1:
                h = r.uniform(.5, 1.6) if B.fine else 3.4
                e = min(z1, z + h)
                k = (b - a) / n * r.uniform(.30, .47)
                w.slab(u - k, u + k, z + .03, e - .03, -.16, r.uniform(-.09, .03), m, "FLRTB" if B.fine else "F")
                z = e


# ---- the relief over the main door

def folk(B, w, u, z, h, d, arms=None, seed=0, robe=.30, m=None):
    """a standing figure of height h before the wall: robe, head, arms (angles above the horizontal, left and right; None = hands before the chest)"""
    r = random.Random(seed)
    x, y, _ = w.P(u, 0, d)
    q = robe * h
    pr = [(q * .52, 0), (q * .50, .06 * h), (q * .36, .30 * h), (q * .30, .52 * h), (q * .34, .66 * h), (q * .40, .78 * h), (q * .30, .83 * h), (.032 * h, .86 * h), (.030 * h, .90 * h)]
    if not B.fine:
        pr = pr[::3] + pr[-1:]
    B.lathe(pr, m, 9 if B.fine else 5, (x, y, z))
    if B.fine:  # folds of the robe
        for i in range(5):
            a = (i - 2) * .22 * q
            tube_path(B, [w.P(u + a * 1.25, z + .02, d + .43 * q), w.P(u + a, z + .30 * h, d + .32 * q), w.P(u + a * .5, z + .62 * h, d + .27 * q)], .018 * h, m, 4)
    B.sphere(w.P(u + r.uniform(-.02, .02) * h, z + .955 * h, d + .02 * h), .062 * h, m, 8 if B.fine else 5, 6 if B.fine else 3)
    for k, s_ in enumerate((-1, 1)):
        p0 = (u + s_ * q * .34, z + .79 * h, d + .02)
        if arms is None:
            P = [p0, (u + s_ * q * .50, z + .62 * h, d + .10 * h), (u + s_ * q * .10, z + .68 * h, d + .17 * h)]
        else:
            a = math.radians(arms[k])
            P = [p0, (p0[0] + s_ * .19 * h * math.cos(a), p0[1] + .19 * h * math.sin(a), d + .05 * h), (p0[0] + s_ * (.19 * math.cos(a) + .19 * math.cos(a * .85)) * h, p0[1] + (.19 * math.sin(a) + .19 * math.sin(a * .85)) * h, d + .09 * h)]
        tube_path(B, [w.P(*p) for p in P], .030 * h, m, 6 if B.fine else 4)
        if arms is not None and arms[k] < 50 and B.fine:  # the sleeve hangs from the arm
            e = P[1]
            B.raw([w.P(p0[0], p0[1], d + .04), w.P(p0[0], p0[1] - .20 * h, d + .04), w.P(e[0], e[1] - .13 * h, e[2]), w.P(*e)][::1 if s_ < 0 else -1][::-1], [[0, 1, 2, 3]], [[(0, 0), (0, .2), (.2, .2), (.2, 0)]], m)


def angel(B, w, u, z, h, d, s, m):
    """flying toward the middle (s = +1: to the right), the wings raised behind it"""
    P = lambda x, y, e=0.0: w.P(u + s * x * h, z + y * h, d + e)
    if B.fine:
        n = 7
    else:
        n = 3
    for a0, L, e in ((118, .66, .05), (146, .60, -.02)):
        for i in range(n):  # feathers in a fan
            t = i / (n - 1)
            a, l = math.radians(a0 + 34 * t), L * (1 - .42 * t)
            x0, y0 = .10 - .10 * t, .42 - .02 * t
            x1, y1 = x0 + l * math.cos(a), y0 + l * math.sin(a)
            nx, ny = -math.sin(a) * .045, math.cos(a) * .045
            g = Polygon([(x0 - nx * .5, y0 - ny * .5), (x1 - nx, y1 - ny), (x1 + math.cos(a) * .05, y1 + math.sin(a) * .05), (x1 + nx, y1 + ny), (x0 + nx * .5, y0 + ny * .5)])
            g = affinity.translate(affinity.scale(g, s * h, h, origin=(0, 0)), u, z)
            solid(B, w, g, d + e - .10 + .012 * i, d + e - .05 + .012 * i, m, m)
    k = 7 if B.fine else 4
    tube_path(B, [P(.40, .46, .08), P(.24, .42, .10), P(.02, .32, .11)], .085 * h, m, k)
    tube_path(B, [P(.04, .33, .10), P(-.22, .20, .09), P(-.50, .10, .05)], .072 * h, m, k)
    tube_path(B, [P(-.18, .24, .13), P(-.44, .17, .10), P(-.62, .17, .06)], .035 * h, m, k)
    B.sphere(P(.50, .54, .12), .058 * h, m, 8 if B.fine else 5, 6 if B.fine else 3)
    tube_path(B, [P(.36, .46, .14), P(.52, .38, .20), P(.68, .42, .22)], .026 * h, m, k)
    tube_path(B, [P(.32, .40, .16), P(.44, .28, .22), P(.60, .28, .24)], .026 * h, m, k)


def relief(B, w, a, b, z0, z1):
    """Christ over the people, two angels, on a ground of broken bars"""
    r = random.Random(12)
    m, c, W, H = SILVER(), (a + b) / 2, b - a, z1 - z0
    with B.paint(raw("#2b2f33"), 0):
        w.rect(a, b, z0, z1, DARK(), -.42)
    with B.paint(raw("#8b857a"), .10):
        F = "FLRTB" if B.fine else "F"
        w.slab(a, b, z0 - .16, z0, -.45, .02, m, "FTB")
        w.slab(a, b, z1, z1 + .1, -.45, .0, m, "FB")
        q = 0
        z = z0 + .1
        while z < z1 - .05:  # level bars in the middle, like water and cloud
            h = r.uniform(.03, .085) if B.fine else .30
            half = W * (.30 + .14 * abs(math.sin(z * 1.3))) * (.62 + .3 * (z - z0) / H)
            x = c - half + r.uniform(-.3, .3)
            while x < c + half:
                l = r.uniform(.35, 1.9) if B.fine else 2 * half
                w.slab(x, min(c + half + .3, x + l - .05), z, z + h, -.42, -.36 + r.uniform(0, .14), m, F)
                x += l + r.choice((0, 0, .15, .4))
            z += h + (r.uniform(.03, .11) if B.fine else .18)
        for s in (-1, 1):  # upright ones at the sides, shorter towards the middle
            n = 16 if B.fine else 5
            for i in range(n):
                t = i / n
                u = c + s * (W / 2 - .08 - t * W * .29)
                z = z0 + .15 + r.uniform(0, .3)
                top = z1 - .25 - t * H * .30
                k = W * .29 / n * .36
                while z < top:
                    h = r.uniform(.3, 1.2) if B.fine else 3
                    e = min(top, z + h)
                    w.slab(u - k, u + k, z, e - .05, -.42, -.30 + r.uniform(0, .20), m, F)
                    z = e + r.choice((0, .06, .2))
    with B.paint(raw("#a19d92"), .05):
        folk(B, w, c, z0 + H - 3.75, 3.05, -.10, (3, 3), 1, .27, m)
        angel(B, w, c - 2.9, z0 + H - 2.35, 2.2, -.14, 1, m)
        angel(B, w, c + 2.9, z0 + H - 2.35, 2.2, -.14, -1, m)
        n = 9 if B.fine else 4
        for s in (-1, 1):
            for i in range(n):
                t = i / max(1, n - 1)
                x = s * (.95 + t * (W / 2 - 1.45)) + r.uniform(-.08, .08)
                h = 1.6 + .25 * r.random() - .25 * t
                folk(B, w, c + x, z0 + .30 + (1 - t) * .75 + r.uniform(-.1, .1), h, -.20 + r.uniform(-.08, .05), r.choice((None, None, (10, 62), (58, 15), (72, 76), (-55, 40), (-62, -50))), 7 * i + s, r.uniform(.27, .38), m)


def under(B):
    with B.put(CX, CY):
        for k in range(4):
            front = k == 0
            with B.put(angle=90 * k):
                f0, f1 = (4.9, 5.85) if front else (1.95, 2.6)
                w = Wall(B, (-40, -33.1), (40, -33.1))
                for s in (-1, 1):
                    p, q = sorted((40 + s * f1, 40 + s * 12.25))
                    courses(B, w, p, q, 3.2)
                    # the dark joint under the slab
                    with B.paint(raw("#4c4740"), 0):
                        w.rect(p, q, 20.5, 21.3, DARK(), -.55)
                    with B.paint(T2):
                        x = s * 12.25  # its end, back to the glass
                        e = Wall(B, (x, -33.1), (x, -30.3)) if s > 0 else Wall(B, (x, -30.3), (x, -33.1))
                        e.rect(0, e.L, ZF, 20.5, A())
                        B.flat([rect_ring(min(s * f1, x), -33.1, max(s * f1, x), -32.5)], 20.5, A())
                    # pier: a slanting block
                    P = [(s * 14.9, -33.75), (s * 18.45, -33.75), (s * 19.6, -30.3)]
                    I = (s * 13.6, -30.3)
                    e = Wall(B, *((P[0], P[1]) if s > 0 else (P[1], P[0])))
                    courses(B, e, 0, e.L, 3.6, 21.3)
                    for i, (u, v) in enumerate(((I, P[0]), (P[1], P[2]))):
                        e = Wall(B, *((u, v) if s > 0 else (v, u)))
                        courses(B, e, 0, e.L, 3.6, 21.3)
                    a, b = sorted((s * 12.25, s * 13.6))
                    glazing(B, a, b, 30.3)
                    a, b = sorted((s * 19.6, s * 30.38))
                    glazing(B, a, b, 30.3)
                    fin(B, s * (f0 + f1) / 2, 33.75, (f1 - f0) / 2)
                # the bay in the middle
                d = Wall(B, (-f0, -32.0), (f0, -32.0))
                if front:
                    with B.paint(T2):
                        d.slab(0, .9, ZF, 21.3, -.4, .06, A(), "FR")
                        d.slab(d.L - .9, d.L, ZF, 21.3, -.4, .06, A(), "FL")
                        d.slab(.9, d.L - .9, 13.15, 13.62, -.5, .10, A(), "FTB")
                    doors(B, d, .9, d.L - .9, 8, 13.15)
                    relief(B, d, .9, d.L - .9, 13.8, 20.6)
                    with B.paint(raw("#4c4740"), 0):
                        d.rect(0, d.L, 20.6, 21.3, DARK(), -.2)
                else:
                    doors(B, d, 0, d.L, 4, 13.2)
                    grille(B, d, 0, d.L, 13.5, 21.2, k)


# ------------------------------------------------------------------ terrace, bridges, forecourt

def lampost(B, x, y, z, h=5.0):
    """five globes on a post"""
    with B.paint(raw("#2c2b28"), 0):
        m = IRON()
        B.lathe([(.26, 0), (.26, .12), (.15, .22), (.085, .5), (.065, h - .5), (.09, h - .42), (.05, h - .3)], m, 8, (x, y, z))
        for i in range(4):
            a = math.pi / 2 * i + math.pi / 4
            c, s = math.cos(a), math.sin(a)
            if B.fine:
                tube_path(B, [(x, y, z + h - .62), (x + c * .30, y + s * .30, z + h - .66), (x + c * .52, y + s * .52, z + h - .52), (x + c * .55, y + s * .55, z + h - .38)], .028, m, 5)
            B.lathe([(.05, 0), (.10, .03), (.10, .07)], m, 7, (x + c * .55, y + s * .55, z + h - .42))
        B.lathe([(.05, 0), (.10, .03), (.10, .07)], m, 7, (x, y, z + h - .32))
    with B.paint((1, 1, 1), 0):
        for i in range(5):
            a = math.pi / 2 * i + math.pi / 4
            q = (x, y, z + h - .02) if i == 4 else (x + math.cos(a) * .55, y + math.sin(a) * .55, z + h - .12)
            B.sphere(q, .235, GLOBE(), 11 if B.fine else 6, 7 if B.fine else 4)


def handrail(B, w, u, z0, z1, d0, run):
    """a rail down a flight of steps"""
    if not B.fine:
        return
    with B.paint(raw("#33312d"), 0):
        m = IRON()
        for h in (.55, .92):
            tube_path(B, [w.P(u, z1 + h, d0 - .25), w.P(u, z1 + h, d0), w.P(u, z0 + h, d0 + run), w.P(u, z0 + h, d0 + run + .3)], .021, m, 6)
        for t in (0, .5, 1):
            z = z1 + (z0 - z1) * t
            B.cyl(w.P(u, z, d0 + run * t), w.P(u, z + .92, d0 + run * t), .02, .02, m, 6)


def terrace(B):
    pave = M.granite
    x0, x1, y0, y1 = -38.3, 39.7, -38.8, 38.0
    fx0, fx1, fy = -19.4, 20.7, -90.0       # forecourt
    bx, by0, by1 = 57.0, -8.7, 9.1          # bridges
    with B.paint(col("#a39a88"), 0):
        o = [(fx0, fy), (fx1, fy), (fx1, y0), (x1, y0), (x1, by0), (bx, by0), (bx, by1), (x1, by1), (x1, y1), (x0, y1), (x0, by1), (-bx, by1), (-bx, by0), (x0, by0), (x0, y0), (fx0, y0)]
        g = Polygon(o)
        cells = [g.intersection(box(-60 + 12 * i, -96 + 12 * j, -48 + 12 * i, -84 + 12 * j)) for i in range(10) for j in range(12)] if B.fine else [g]
        for q in cells:
            for p in getattr(q, "geoms", [q]):
                if p.geom_type == "Polygon" and p.area > .01:
                    B.flat([list(p.exterior.coords)[:-1]], ZP, pave)
    with B.paint(T3, .04):
        B.band(o, [(0, -1.5), (0, 3.0), (0, 6.0), (0, 9.42), (.05, 9.44), (.05, ZP)], A())
    # the floor under the slab, two and a half steps higher
    s = 35.3
    f = rect_ring(CX - s, CY - s, CX + s, CY + s)
    with B.paint(col("#9c9484"), 0):
        for i in range(3):
            for j in range(3):
                a = -s + 2 * s * i / 3
                b = -s + 2 * s * j / 3
                B.flat([rect_ring(CX + a, CY + b, CX + a + 2 * s / 3, CY + b + 2 * s / 3)], ZF, pave)
    with B.paint(T2, .03):
        n = 5 if B.fine else 2
        h = (ZF - ZP) / n
        for i in range(n):
            q = .36 * i if B.fine else .8 * i
            r = rect_ring(CX - s - q, CY - s - q, CX + s + q, CY + s + q)
            B.band(r, [(0, ZF - h * (i + 1)), (0, ZF - h * i - .04), (.02, ZF - h * i - .04), (.02, ZF - h * i)], A())
            if i:
                q -= .36 if B.fine else .8
                B.flat([r, rect_ring(CX - s - q, CY - s - q, CX + s + q, CY + s + q)], ZF - h * i, A())
    # parapets, wherever one could fall
    with B.paint(T1, .03):
        def wall_(p, q):
            w = Wall(B, p, q)
            n = max(1, round(w.L / 3.2)) if B.fine else 1
            for i in range(n):
                a, b = w.L * i / n, w.L * (i + 1) / n
                w.slab(a + (.008 if i else 0), b, ZP, 10.32, -.36, 0, A(), "FTB" + ("L" if i == 0 else "") + ("R" if i == n - 1 else ""))
                w2 = Wall(B, q, p)
                w2.rect(w.L - b, w.L - a, ZP, 10.32, A(), -.36)
            w.slab(-.03, w.L + .03, 10.32, 10.42, -.40, .04, A(), "FTBLR")
            w2.rect(-.03, w.L + .03, 10.32, 10.42, A(), -.40 + .72 - .32 + .04 - .36 - .04 + .04)
        for p, q in (((fx0, y0), (fx0, -67.5)), ((fx0, -60.5), (fx0, y0))) if False else ():
            wall_(p, q)
        wall_((x0, y0), (fx0, y0))
        wall_((fx1, y0), (x1, y0))
        wall_((x1, y0), (x1, by0))
        wall_((x1, by1), (x1, y1))
        wall_((x1, y1), (x0, y1))
        wall_((x0, y1), (x0, by1))
        wall_((x0, by0), (x0, y0))
        for s_ in (-1, 1):
            a, b = (s_ * x1 if s_ > 0 else x0), s_ * bx
            if s_ > 0:
                wall_((a, by0), (b, by0))
                wall_((b, by1), (a, by1))
            else:
                wall_((b, by0), (a, by0))
                wall_((a, by1), (b, by1))
        for x, k in ((fx0, -1), (fx1, 1)):  # beside the forecourt, open where the side stairs come up
            for p, q in ((y0, -60.8), (-67.4, fy)):
                P = ((x, q), (x, p)) if k > 0 else ((x, p), (x, q))
                wall_(*P)
    # flights of steps
    with B.paint(T2, .03):
        for s_ in (-1, 1):
            w = Wall(B, (bx, by0), (bx, by1)) if s_ > 0 else Wall(B, (-bx, by1), (-bx, by0))
            B.steps(w, .4, w.L - .4, 6.0, ZP, 0, .36, 22 if B.fine else 6, A()) if B.fine else B.steps(w, .4, w.L - .4, 6.0, ZP, 0, 1.32, 6, A())
            for u in (0, w.L - .4):
                w.slab(u, u + .4, 3.0, 10.0, -.2, 8.3, A(), "FLRT")
            for u in (w.L * .33, w.L * .67):
                handrail(B, w, u, 6.0, ZP, 0, 7.9)
            x = fx1 if s_ > 0 else fx0
            w = Wall(B, (x, -67.4), (x, -60.8)) if s_ > 0 else Wall(B, (x, -60.8), (x, -67.4))
            B.steps(w, .35, w.L - .35, 6.6, ZP, 0, .36 if B.fine else 1.2, 20 if B.fine else 6, A())
            for u in (0, w.L - .35):
                w.slab(u, u + .35, 3.0, 9.9, -.2, 7.4, A(), "FLRT")
            handrail(B, w, w.L / 2, 6.6, ZP, 0, 7.2)
    # the forecourt runs out into the sidewalk of the street
    with B.paint(col("#a39a88"), 0):
        yb = -95.2       # the kerb is at 95.8 (pipeline/landmark_roads.py)
        n = 8 if B.fine else 2
        lev = lambda x: 9.33 + (.35 * (x - 5) / 15 if x < 5 else 0)
        for i in range(n):
            a, b = fx0 + (fx1 - fx0) * i / n, fx0 + (fx1 - fx0) * (i + 1) / n
            B.raw([(a, yb, lev(a)), (b, yb, lev(b)), (b, fy, ZP), (a, fy, ZP)], [[0, 1, 2, 3]], [[(a, yb), (b, yb), (b, fy), (a, fy)]], pave)
    with B.paint(T3):
        w = Wall(B, (fx1, yb), (fx1, fy))
        w.rect(0, w.L, 4, 9.2, A())
        w = Wall(B, (fx0, fy), (fx0, yb))
        w.rect(0, w.L, 4, 8.7, A())
        B.raw([(fx0, fy, 8.7), (fx0, yb, 8.7), (fx0, yb, lev(fx0)), (fx0, fy, ZP)], [[0, 1, 2, 3]], [[(0, 0), (8, 0), (8, 1), (0, 1)]], A())
        B.raw([(fx1, yb, 9.2), (fx1, fy, 9.2), (fx1, fy, ZP), (fx1, yb, lev(fx1))], [[0, 1, 2, 3]], [[(0, 0), (8, 0), (8, 1), (0, 1)]], A())
    for s_ in (-1, 1):
        for x in (42, 55):
            for y in (-5.6, 6.0):
                lampost(B, s_ * x + .7, y, ZP)
    for y in (-51, -65, -79):
        for x in (-9.5, 11.5):
            lampost(B, x, y, ZP, 5.4)


def build(B):
    shell(B)
    slab(B)
    note("shell, slab")
    under(B)
    note("under the slab")
    terrace(B)
    note("terrace")


T0 = [0.0]


def note(s):
    log(s)


def far(B):
    F = far_mat()
    with B.put(CX, CY):
        for k in range(4):
            with B.put(angle=90 * k):
                for s in (1, -1):
                    P00, P10, P01, P11 = (HA, -RA, 25.3), (RB, -RB, 25.9), (HA, -RA, ZT), (HA, -HA, ZT)
                    n, V = 5, []
                    for j in range(n + 1):
                        for i in range(n):
                            t, u = j / n, i / (n - 1)
                            a, b = [P00[q] + (P01[q] - P00[q]) * t for q in range(3)], [P10[q] + (P11[q] - P10[q]) * t for q in range(3)]
                            V.append((s * (a[0] + (b[0] - a[0]) * u), a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u))
                    f = [[j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i] for j in range(n) for i in range(n - 1)]
                    f = f if s > 0 else [q[::-1] for q in f]
                    B.raw(V, f, [[(0, 0)] * 4] * len(f), F)
                w = Wall(B, (-HA, -RA), (HA, -RA))
                w.rect(0, 2 * HA, 25.3, ZT, F)
                f1 = 5.85 if k == 0 else 2.6
                for y, a, b in ((33.1, -12.25, 12.25), (30.3, -30.35, -19.6), (30.3, 19.6, 30.35)):
                    Wall(B, (a, -y), (b, -y)).rect(0, b - a, ZF, 21.3, F)
                for s in (-1, 1):
                    P = [(s * 13.6, -30.3), (s * 14.9, -33.75), (s * 18.45, -33.75), (s * 19.6, -30.3)][::s]
                    for a, b in zip(P, P[1:]):
                        g = Wall(B, a, b)
                        g.rect(0, g.L, ZF, 21.3, F)
                r0, r1 = RF, RB - .1
                B.raw([(-r0, -r0, 21.75), (r0, -r0, 21.75), (r1, -r1, ZB), (-r1, -r1, ZB)], [[0, 1, 2, 3]], [[(0, 0)] * 4], F)
        x = [(-HA, -RA), (HA, -RA), (HA, -HA), (RA, -HA), (RA, HA), (HA, HA), (HA, RA), (-HA, RA), (-HA, HA), (-RA, HA), (-RA, -HA), (-HA, -HA)]
        B.flat([x], ZT, F)
        sq = lambda r: rect_ring(-r, -r, r, r)
        B.band(sq(RS), [(0, 21.3), (0, 22.6)], F)
        B.flat([sq(RS), sq(RF)], 22.2, F)
        B.flat([sq(RS)], 21.3, F, up=False)
        B.cyl((0, 0, ZT), (0, 0, 85.2), .2, .16, F, 4)
        B.box((0, 0, 82.4), (3.9, .24, .26), F)
        B.flat([sq(35.3)], ZF, F)
    o = [(-19.4, -97), (20.7, -97), (20.7, -38.8), (39.7, -38.8), (39.7, -8.7), (57, -8.7), (57, 9.1), (39.7, 9.1), (39.7, 38), (-38.3, 38), (-38.3, 9.1), (-57, 9.1), (-57, -8.7), (-38.3, -8.7), (-38.3, -38.8), (-19.4, -38.8)]
    B.band(o, [(0, -1.5), (0, 9.5)], F)
    B.flat([o], 9.5, F)


def night():
    """white light on the shell from the edge of the slab, warm lamps under the slab, the globes of the lamp posts"""
    L = []
    for k in range(4):
        c, s = math.cos(math.radians(90 * k)), math.sin(math.radians(90 * k))
        p = lambda x, y, z: (CX + x * c - y * s, CY + x * s + y * c, z)
        for x in (-1, 1):
            # one low and near for the foot of each half shell, one narrower up its middle: 40 lux at the foot, 15 half way up, 2 at the top, the edges in half shade
            L.append(dict(at=p(x * 15, -34, 22.9), to=p(x * 9, -22, 30.5), cd=15000, cone=74, blend=1.0, size=.3, color="#fff1de"))
            L.append(dict(at=p(x * 12, -34, 22.9), to=p(x * 5, -8, 64), cd=30000, cone=54, blend=1.0, size=.3, color="#fff1de"))
            for u in (9, 16.7, 26):
                L.append(dict(at=p(x * u, -34.6, 21.2), to=p(x * u, -33.6, 10), area=(1.2, .3), lm=2600, color="#ffd7a2"))
        L.append(dict(at=p(0, -33.6, 21.2), to=p(0, -32.4, 14), area=(3.4 if k else 7.5, .3), lm=3400 if k else 7500, color="#ffd7a2"))
    for q in [(s * x + .7, y, 14.4) for s in (-1, 1) for x in (42, 55) for y in (-5.6, 6.0)] + [(x, y, 14.8) for y in (-51, -65, -79) for x in (-9.5, 11.5)]:
        L.append(dict(at=q, to=(q[0], q[1], 0), cd=230, cone=180, size=.5, color="#ffe0b0"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 14, .5) * (.8 if p["n"][2] > .5 else 1.0) * (1.6 if p["n"][2] > .5 and p["d"] < 11 else 1.0)


WEAR = dict(N=1024, weight=heed, dirt=dict(strength=.5, repairs=.35, blocks=(3.2, 1.55, .03), q=68))
V = [(0, 6, 150, (0, 0, 36), 46), (35, 8, 110, (0, -10, 30), 56), (200, 25, 170, (0, 0, 30), 46)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-14, -128, 1.7), (0, -20, 32), 60, 0), ((3.5, -44, 11.3), (.9, -32, 14.8), 66, 0), ((-14, -39.5, 11.3), (-8, -33, 13.6), 78, 0), ((74, -112, 1.7), (0, 0, 30), 56, 0), ((62, 4, 5), (30, 0, 18), 74, 0),
        ((-14, -128, 1.7), (0, -20, 32), 60, 1), ((3.5, -44, 11.3), (.9, -32, 14.8), 66, 1), ((-70, 80, 40), (0, 0, 34), 60, 0), ((12, -62, 11.3), (0, -34, 24), 80, 0), ((-26, -44, 11.3), (-20, -30, 14), 74, 1), ((1.6, -39, 11.3), (.9, -32, 17.2), 50, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["patch", "arm", "slab", "courses", "fin", "glazing", "doors", "grille", "relief", "lampost", "handrail", "terrace"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else dict(**WEAR, floods=night()))
        k = flag("look")
        look(ob, "st_marys_cathedral", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-38, -38), (39, -38), (39, 38), (-38, 38)], extrude=2.2, reach=4.5, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=night()))
