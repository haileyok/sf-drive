"""San Francisco Museum of Modern Art: the brick house of 1995 on Third Street with its striped drum, and the white rippled addition of 2016 behind it.

  tools/b.sh sfmoma.py [--look 0,3] [--fast] [--mid] [--count]     otherwise it writes the three forms
Blocks, drum, its slope, the bent front and the slopes at the back from the lidar of 2023; courses, columns, windows and lettering measured on three straight-on photographs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("sfmoma", 1356.23, 841.17, math.degrees(3.9393), 6.62, "lidar 2023; front = Third Street")
AX = -22.75                             # the axis of the old house
A = lambda: M.ashlar
BR = lambda: M.brick
BRK, BRK2, BRK3 = col("#74432e"), col("#6c3d2a"), col("#5e3425")
WHITE, BLACK = col("#b9b4aa"), raw("#38373a")
FRP = col("#d6d2c9")
CAP = raw("#141416")
FR = raw("#1d1f21")
TIN = lambda: plain("lm_tin", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
CLOTH = lambda: plain("lm_cloth", "#ffffff", .82, 0, double=True)
SKY = lambda: plain("sfmoma_light_glow", "#8b9c97", .12, 0, "#fff2d6", 1.6)
CEIL = lambda: plain("sfmoma_ceiling_glow", "#e9e2d2", .4, 0, "#ffe4b8", 7.0)
HALL = Hall("sfmoma_rooms_windows", (4.7, 4.6, 7.5), (86, 74, 92), 1.7, 1.0, 61, (1, 2, 3))    # gallery, foyer, the shop with the books
OFF = Rooms(62, .35, .3)
ZG, ZS, Z1, Z2, Z3 = 2.25, 6.8, 16.1, 26.2, 40.3   # pavement, soffit, tops of the three steps
HW = 31.4                               # half width
R, CY, SL = 9.55, -10.5, .955           # drum
zc = lambda y: 37.3 + SL * (y - CY)


def flush_joint(B, w, u, z0, z1, d=0.0, t=.03):
    with B.paint(raw("#2a1a14"), 0):
        w.rect(u - t / 2, u + t / 2, z0, z1, DARK(), d + .006)


def cap(B, path, z, closed=False):
    with B.paint(CAP, 0):
        B.band(path, [(0, z - .1), (.07, z - .1), (.07, z + .02), (-.35, z + .02), (-.35, z - .5)], TIN(), closed=closed)


def courses(B, w, u0, u1, z0, z1, pitch, d=0.0, joint=.07, deep=.05):
    """brick in lifts, a sunk joint under each"""
    n = round((z1 - z0) / pitch)
    h = (z1 - z0) / n
    m = BR()
    if not B.fine:
        w.rect(u0, u1, z0, z1, m, d)
        with B.paint(BRK3, 0):
            for i in range(n):
                w.rect(u0, u1, z0 + h * i, z0 + h * i + joint * 1.3, m, d + .02)
        return
    for i in range(n):
        a, b = z0 + h * i, z0 + h * (i + 1)
        w.slab(u0, u1, a + joint, b, d - deep, d, m, "FTB" if i < n - 1 else "FB")
        with B.paint(BRK3, 0):
            w.rect(u0, u1, a, a + joint, m, d - deep)


def teeth(B, w, u0, u1, z0, z1, d=0.0):
    """strip of bricks that stand back and forth"""
    m = BR()
    with B.paint(BRK3, .02):
        w.rect(u0, u1, z0, z1, m, d - .11)
        w.reveal(u0, u1, z0, z1, d, d - .11, m)
    if not B.fine:
        with B.paint(BRK2, .02):
            n = max(1, round((u1 - u0) / .8))
            w.repeat(u0, u1, n, (u1 - u0) / n * .45, z0, z1, d - .1, d - .02, m, "F")
        return
    n = max(1, round((u1 - u0) / .27))
    s = (u1 - u0) / n
    with B.paint(BRK2, .06):
        for i in range(n):
            a = u0 + s * (i + .27)
            w.slab(a, a + s * .46, z0, z1, d - .11, d - .015, m, "FLR")


def stripes(B, w, u0, u1, z0, z1, h=.32, d=0.0, first=0, m=None):
    n = max(1, round((z1 - z0) / h))
    for i in range(n):
        k = (i + first) % 2
        with B.paint(BLACK if k else WHITE, .04):
            w.rect(u0, u1, z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n, M.granite if k else A(), d)


def striped_round(B, x, y, r, z0, z1, h=.32, seg=None):
    """each course has its own shade, not each side of it, or the shaft looks like a prism"""
    n, seg, shade = round((z1 - z0) / h), seg or (40 if B.fine else 16), random.Random(int(x * 10) + 7)
    for i in range(n):
        k = i % 2
        with B.paint(tuple(c * shade.uniform(.93, 1.07) for c in (BLACK if k else WHITE)[:3]), 0):
            B.lathe([(r, z0 + (z1 - z0) * i / n), (r, z0 + (z1 - z0) * (i + 1) / n)], M.granite if k else A(), seg, (x, y, 0))


def shopfront(B, w, u0, u1, z0, z1, uv=1):
    """glass between slim black posts: wide panes below, narrow ones above"""
    zt = z0 + 2.65
    n = max(1, round((u1 - u0) / 1.55))
    s = (u1 - u0) / n
    k = 0
    while k < n:
        q = min(3, n - k)
        a, b = u0 + s * k, u0 + s * (k + q)
        B.window(w, a, b, z0 + .15, z1, 0, HALL.uv((w.a[0], w.a[1], w.b[0], k), a, b, z0 + .15, z1, (a + b) / 2, z0), TIN(), FR, [], (), .001, .001, HALL.mat(), .05)
        k += q
    with B.paint(FR, 0):
        for i in range(n + 1):
            u = u0 + s * i
            w.slab(max(u0, u - .035), min(u1, u + .035), z0, z1, 0, .11, TIN(), "FLR")
        for i in range(2 * n + 1):
            if i % 2:
                u = u0 + s * i / 2
                w.slab(u - .025, u + .025, zt, z1, 0, .08, TIN(), "FLR" if B.fine else "F")
        w.slab(u0, u1, zt - .04, zt + .04, 0, .10, TIN(), "FTB")
        w.slab(u0, u1, z0 - .1, z0 + .15, -.05, .13, TIN(), "FT")
        w.slab(u0, u1, z1 - .06, z1, 0, .10, TIN(), "FB")


# ------------------------------------------------------------------ the brick house, one half, x from its axis

def low(B):
    m = BR()
    y = -41.9
    w = Wall(B, (0, y), (HW, y))
    a = .47                              # half of the slot
    with B.paint(BRK, .03):
        w.rect(a, HW, 8.42, 14.98, m, 0) if not B.fine else None
        w.slab(a, HW + .02, 14.98, Z1, -.4, .02, m, "FL")
        w.slab(a, HW + .02, ZS, 8.42, -.4, .02, m, "FLT")
        w.rect(0, a, ZS, 8.2, m, 0)
        # eight lifts, each with its strip of standing bricks, stepping towards the slot from top to bottom
        h = (14.98 - 8.42) / 8
        for i in range(8):
            zt = 14.98 - h * i
            zb = zt - h
            t0, t1 = 7.25 - .836 * i, 23.6
            if B.fine:
                with B.paint(BRK3, 0):
                    w.rect(a, HW, zb, zb + .06, m, -.05)
                w.slab(a, HW, zb + .06, zt - .46, -.05, 0, m, "FTB")
                w.slab(a, t0, zt - .46, zt, -.05, 0, m, "FTL")
                w.slab(t1, HW, zt - .46, zt, -.05, 0, m, "FT")
            teeth(B, w, t0, t1, zt - .46, zt - .06)
            if B.fine:
                w.slab(t0, t1, zt - .06, zt, -.05, 0, m, "FT")
        # sides
        for p, q in (((HW, y), (HW, -33.1)),):
            v = Wall(B, p, q)
            stripes(B, v, 0, v.L, ZG - 1.5, ZS)
            v.rect(-.02, v.L, ZS, 8.42, m, .02)
            courses(B, v, 0, v.L, 8.42, 14.98, .82)
            v.rect(-.02, v.L, 14.98, Z1, m, .02)
    for u in (4.75, 14.3, 23.9):
        flush_joint(B, w, u, ZS, Z1, .02)
    if B.fine:                          # upright courses at the head and the foot
        with B.paint(raw("#3a241c"), 0):
            for z0, z1 in ((15.02, Z1 - .12), (ZS + .05, 8.38)):
                n = 104
                for i in range(1, n):
                    u = a + (HW - a) * i / n
                    w.rect(u - .008, u + .008, z0, z1, DARK(), .024)
    cap(B, [(a, -40), (a, y), (HW, y), (HW, -33)], Z1)
    # slot: black metal, a window below
    with B.paint(CAP, 0):
        for z0, z1, mm in ((8.2, 8.3, 1), (12.85, Z1, 1)):
            w.rect(0, a, z0, z1, TIN(), -.35)
        w.reveal(-a, a, 8.2, Z1, 0, -.35, TIN(), "RB")
        w.slab(a - .06, a, 8.2, Z1, -.35, .05, TIN(), "FL")
    w.rect(0, a, 8.3, 12.85, rooms_mat(), -.3, OFF(None))
    # soffit
    with B.paint(raw("#8a8178"), 0):
        B.flat([[(0, y), (HW, y), (HW, -38.0), (4.1, -38.0), (4.1, -34.0), (0, -34.0)]], ZS, M.stucco, up=False)
    with B.paint(CAP, 0):
        w.slab(0, HW, ZS - .07, ZS + .02, -.05, .05, TIN(), "FTB")
    # round columns
    for x in (4.6, 13.8):
        striped_round(B, x, -41.25, .53, ZG - .3, ZS)
    # striped wall at the end of the house
    v = Wall(B, (21.9, y), (HW, y))
    stripes(B, v, 0, v.L, ZG - 1.5 + .13, ZS)
    v = Wall(B, (21.9, -38.0), (21.9, y))
    stripes(B, v, 0, v.L, ZG - 1.5 + .13, ZS)
    # glass of the ground floor
    g = Wall(B, (5.1, -38.0), (21.9, -38.0))
    shopfront(B, g, 0, g.L, ZG + .02, ZS)
    # cheek of the entrance
    v = Wall(B, (4.1, -34.0), (4.1, -39.2))
    stripes(B, v, 0, v.L, ZG - .2, ZS)
    v = Wall(B, (4.1, -39.2), (5.1, -39.2))
    stripes(B, v, 0, v.L, ZG - .2, ZS)
    v = Wall(B, (5.1, -39.2), (5.1, -38.0))
    stripes(B, v, 0, v.L, ZG - .2, ZS)
    # lamps in the soffit
    with B.paint((1, 1, 1), 0):
        for x in [6.4 + 2.2 * i for i in range(7)]:
            B.flat([ngon(8, .11, x, -39.6)], ZS - .012, CEIL(), up=False)


def upper(B):
    m = BR()
    y = -33.1
    x0 = 3.35
    w = Wall(B, (x0, y), (HW + .05, y))
    v = Wall(B, (x0, -19.3), (x0, y))
    s = Wall(B, (HW + .05, y), (HW + .05, 3.3))
    for i, q in enumerate((w, v, s)):
        with B.paint(BRK, .03):
            courses(B, q, 0, q.L, 14.9, 25.15, .57)
            q.slab(0, q.L, 25.15, Z2, -.3, .02, m, "FB")
            if i == 2:
                q.rect(0, q.L, ZS, 14.9, m, 0)
                stripes(B, q, 0, q.L, ZG - 1.5, ZS)
    with B.paint(BRK, .03):              # the upper house stands 5 cm out at the sides
        k = Wall(B, (HW - .2, y), (HW + .05, y))
        k.rect(0, k.L, ZS, Z1, m, 0)
        stripes(B, k, 0, k.L, ZG - 1.5, ZS)
    for u in (9.4, 18.6):
        flush_joint(B, w, u, 16.0, Z2, .02)
    if B.fine:
        with B.paint(raw("#3a241c"), 0):
            n = 92
            for i in range(1, n):
                u = w.L * i / n
                w.rect(u - .009, u + .009, 25.2, Z2 - .12, DARK(), .024)
        # short strips at the outer corner
        for z in (18.3, 20.6, 22.9):
            teeth(B, w, w.L - 2.6, w.L - .1, z, z + .42)
    cap(B, [(x0, -19.3), (x0, y), (HW + .05, y), (HW + .05, 3.3)], Z2)
    # roofs
    with B.paint(col("#8d8a84"), .02):
        B.flat([[(0, -41.6), (HW - .2, -41.6), (HW - .2, -33.0), (x0, -33.0), (x0, -31.4), (0, -31.4)]], 15.2, M.roof)
        B.flat([[(x0, -33.0), (HW - .1, -33.0), (HW - .1, 3.2), (0, 3.2), (0, -10), (x0, -19)]], 25.5, M.roof)
        B.flat([[(0, -31.4), (x0, -31.4), (x0, -19.0), (0, -20)]], 17.95, M.roof)
    with B.paint(BRK, .03):
        Wall(B, (0, -31.4), (x0, -31.4)).rect(0, x0, 15.2, 18.05, m)


def shoulder(B):
    """the brick towers beside the drum and the black louvres between"""
    m = BR()
    x0, x1, y0, y1 = 12.4, 22.9, -7.2, 7.4
    P = [(x0, y1), (x0, y0), (x1, y0), (x1, y1)]
    zs = [25.5, 29.45, 32.15, 34.85, 37.55, Z3]
    for i, (p, q) in enumerate(zip(P, P[1:])):
        w = Wall(B, p, q)
        with B.paint(BRK, .03):
            for a, b in zip(zs, zs[1:]):
                w.slab(0, w.L, a + .05, b, -.06, 0, m, "FTB")
                with B.paint(BRK3, 0):
                    w.rect(0, w.L, a, a + .05, m, -.06)
        if B.fine and i == 1:
            with B.paint(raw("#1d120e"), 0):
                for a, b in zip(zs[:-1], zs[1:-1]):
                    for k in range(5):
                        u = w.L * (.18 + .155 * k)
                        for z in (a + .55, b - .55):
                            w.rect(u - .07, u + .07, z - .02, z + .10, DARK(), .006)
                for u0, u1 in ((.0, .55), (w.L - .55, w.L)):
                    n = 44
                    for k in range(n):
                        z = zs[0] + 1.0 + (zs[4] - zs[0] - 1.1) * k / n
                        w.rect(u0, u1, z, z + .1, DARK(), .006)
    cap(B, P, Z3)
    with B.paint(col("#8d8a84"), 0):
        B.flat([[(x0, y0 + .2), (x1 - .2, y0 + .2), (x1 - .2, y1), (x0, y1)]], 39.8, M.roof)
    w = Wall(B, (0, -6.2), (x0, -6.2))
    with B.paint(raw("#0f1012"), 0):
        w.rect(5.0, w.L, 25.5, 38.9, DARK(), 0)
        if B.fine:
            for k in range(26):
                z = 25.7 + .5 * k
                w.slab(6.0, w.L, z, z + .16, 0, .16, TIN(), "FTB")
        w.slab(5.0, w.L, 38.7, 38.95, -.4, .2, TIN(), "FTB")
        B.flat([[(0, -6.1), (x0, -6.1), (x0, 7.4), (0, 7.4)]], 38.9, DARK())


def drum(B):
    """a cylinder cut off at 44 degrees: flat stripes below, a collar with upright stripes, the ring, and the round skylight sunk in it"""
    half = 2.8
    n = 94 if B.fine else 46
    seg = [270 + half + (360 - 2 * half) * i / n for i in range(n + 1)]
    P = lambda a, r=R: (r * math.cos(math.radians(a)), CY + r * math.sin(math.radians(a)))
    H = 3.0
    hs = .44 if B.fine else .88
    g, a_ = M.granite, A()
    V = {0: [], 1: []}
    for a, b in zip(seg, seg[1:]):
        (xa, ya), (xb, yb) = P(a), P(b)
        ta, tb = zc(ya) - H, zc(yb) - H
        lo = 17.9 if abs(xa + xb) / 2 < 3.9 and ya < CY else 25.4
        k = math.floor((lo - 17.9) / hs)
        z = 17.9 + k * hs
        while z < max(ta, tb):
            q = [(xa, ya, max(z, lo)), (xb, yb, max(z, lo)), (xb, yb, max(lo, min(z + hs, tb))), (xa, ya, max(lo, min(z + hs, ta)))]
            c = 0 if k % 2 else 1
            if not B.fine:
                c = 2
            V.setdefault(c, []).append((q, (a, b)))
            z += hs
            k += 1
    for c, qs in V.items():
        for q, (a, b) in qs:
            u0, u1 = math.radians(a) * R, math.radians(b) * R
            f = lambda: B.raw(q, [[0, 1, 2, 3]], [[(u0, q[0][2]), (u1, q[1][2]), (u1, q[2][2]), (u0, q[3][2])]], g if c == 1 else a_)
            if c == 2:                  # the middle form: a white and a dark half in each lift
                (xa, ya, z0), (xb, yb, _), (_, _, zb), (_, _, za) = q
                with B.paint(WHITE, .03):
                    f()
                with B.paint(BLACK, .03):
                    zm = z0 + .44
                    if min(za, zb) > zm - .2:
                        o = 1.002
                        x = lambda v: v * o
                        y = lambda v: CY + (v - CY) * o
                        B.raw([(x(xa), y(ya), z0), (x(xb), y(yb), z0), (x(xb), y(yb), min(zm, zb)), (x(xa), y(ya), min(zm, za))], [[0, 1, 2, 3]], [[(u0, 0), (u1, 0), (u1, .4), (u0, .4)]], g)
            else:
                with B.paint(BLACK if c else WHITE, .03):
                    f()
    Ri = 7.25
    for i, (a, b) in enumerate(zip(seg, seg[1:])):
        c = i % 2
        m = g if c else a_
        (xa, ya), (xb, yb) = P(a), P(b)
        (pa, qa), (pb, qb) = P(a, Ri), P(b, Ri)
        with B.paint(BLACK if c else WHITE, .03):
            u0, u1 = math.radians(a) * R, math.radians(b) * R
            B.raw([(xa, ya, zc(ya) - H), (xb, yb, zc(yb) - H), (xb, yb, zc(yb)), (xa, ya, zc(ya))], [[0, 1, 2, 3]], [[(u0, 0), (u1, 0), (u1, H), (u0, H)]], m)
            B.raw([(xa, ya, zc(ya)), (xb, yb, zc(yb)), (pb, qb, zc(qb)), (pa, qa, zc(qa))], [[0, 1, 2, 3]], [[(u0, 0), (u1, 0), (u1, 2.9), (u0, 2.9)]], m)
            B.raw([(pb, qb, zc(qb) - 2.0), (pa, qa, zc(qa) - 2.0), (pa, qa, zc(qa)), (pb, qb, zc(qb))], [[0, 1, 2, 3]], [[(u1, 0), (u0, 0), (u0, 2), (u1, 2)]], m)
    # floor of the ditch, the skylight on it
    Z = lambda x, y, k: (x, y, zc(y) + k)
    N = 48 if B.fine else 24
    ring = lambda r, k: [Z(r * math.cos(2 * math.pi * i / N), CY + r * math.sin(2 * math.pi * i / N), k) for i in range(N)]
    with B.paint(raw("#101214"), 0):
        B.raw(ring(Ri + .05, -1.9), [list(range(N))], [[(0, 0)] * N], DARK())
        a, b = ring(6.62, -1.9), ring(6.62, -.72)
        c = ring(6.45, -.66)
        B.raw(a + b + c, [[i, (i + 1) % N, N + (i + 1) % N, N + i] for i in range(N)] + [[N + i, N + (i + 1) % N, 2 * N + (i + 1) % N, 2 * N + i] for i in range(N)], [[(0, 0)] * 4] * (2 * N), TIN())
    with B.paint((1, 1, 1), 0):
        B.raw(ring(6.46, -.72), [list(range(N))], [[(0, 0)] * N], SKY())
    ir = TIN()
    with B.paint(raw("#3c4547"), 0):
        r = 6.45
        t = .055 if B.fine else .07
        def bar(p, q, t=t, k=-.70):
            """flat bar on the slope from p to q (x, y)"""
            d = Vector((q[0] - p[0], q[1] - p[1])).normalized()
            n = Vector((-d.y, d.x)) * t
            lo = [Z(p[0] - n.x, p[1] - n.y, k), Z(q[0] - n.x, q[1] - n.y, k), Z(q[0] + n.x, q[1] + n.y, k), Z(p[0] + n.x, p[1] + n.y, k)]
            hi = [(x, y, z + .13) for x, y, z in lo]
            B.raw(lo + hi, [[4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6]] if B.fine else [[4, 5, 6, 7]], [[(0, 0)] * 4] * (3 if B.fine else 1), ir)
        for s in (-1, 1):
            bar((s * .38, CY - r + .02), (s * .38, CY + r - .02))
            y = -r * 2.6
            while y < r:
                # line x = s * (.38 + v), y = y + 1.25 v within the circle
                A_, B_, C_ = 1 + 1.25 ** 2, 2 * (.38 + 1.25 * y), .38 ** 2 + y * y - r * r
                D = B_ * B_ - 4 * A_ * C_
                if D > 0:
                    v0, v1 = (-B_ - math.sqrt(D)) / 2 / A_, (-B_ + math.sqrt(D)) / 2 / A_
                    v0 = max(0, v0)
                    if v1 > v0 + .2:
                        p, q = (s * (.38 + v0), CY + y + 1.25 * v0), (s * (.38 + v1), CY + y + 1.25 * v1)
                        bar(p, q) if s > 0 else bar(q, p)
                y += .93 if B.fine else 1.86
    # slot down its front, windows of the stair, the glazed box at its foot
    w = Wall(B, (-.47, CY - R + .02), (.47, CY - R + .02))
    zt = zc(CY - R)
    with B.paint(CAP, 0):
        w.rect(0, .94, 17.9, zt + .05, TIN(), -.12)
        w.slab(0, .10, 17.9, zt, -.12, .06, TIN(), "FLR")
        w.slab(.84, .94, 17.9, zt, -.12, .06, TIN(), "FLR")
        for k in range(8):
            z = 18.6 + 1.05 * k
            w.slab(.1, .84, z, z + .08, -.12, .02, TIN(), "FTB")
        v = [(-.47, CY - R, zt), (.47, CY - R, zt), (.47, CY - 6.6, zc(CY - 6.6)), (-.47, CY - 6.6, zc(CY - 6.6))]
        B.raw([(x, y, z - .25) for x, y, z in v], [[0, 1, 2, 3]], [[(0, 0)] * 4], TIN())
        for x in (-.47, .47):
            q = [(x, CY - R, zt), (x, CY - R + 2.3, zc(CY - R + 2.3))]
            B.raw([(x, y, z - (.3 if k > 1 else 0)) for k, (x, y, z) in enumerate(q + q[::-1])], [[0, 1, 2, 3] if x > 0 else [3, 2, 1, 0]], [[(0, 0)] * 4], TIN())
    for k in range(7):
        w.rect(.1, .84, 18.7 + 1.05 * k, 19.6 + 1.05 * k, rooms_mat(), -.06, OFF(k % 2 == 0))
    f = Wall(B, (-2.0, CY - R - .55), (2.0, CY - R - .55))
    B.window(f, 0, 4.0, 17.95, 19.5, 0, OFF(True), TIN(), FR, (.25, .5, .75), (.5,), .06, .05)
    with B.paint(FR, 0):
        f.slab(-.05, 4.05, 19.5, 19.62, -1.5, .1, TIN(), "FTBLR")
        for u, s in ((0, "L"), (4.0, "R")):
            f.slab(0, 4.0, 17.95, 19.5, -1.4, .0, TIN(), s)


def entrance(B):
    g = Wall(B, (-4.1, -34.0), (4.1, -34.0))
    L = g.L
    steel = plain("lm_tin", "#ffffff", .42, 0)
    zt = ZG + 2.7
    for a, b in ((0, 2.05), (2.05, 6.15), (6.15, L)):
        B.window(g, a, b, zt + .5, ZS, 0, HALL.uv("drum" if a == 2.05 else ("e", a > 4), a, b, zt + .5, ZS, L / 2 if a == 2.05 else L * (.25 + .5 * (a > 4)), ZG, look=1), steel, FR, (.5,), (), .05, .08, HALL.mat())
    for a, b in ((0, 1.5), (1.5, 2.95), (5.25, 6.7), (6.7, L)):
        B.window(g, a, b, ZG, zt, 0, HALL.uv(("e", a > 4), a, b, ZG, zt, L * (.25 + .5 * (a > 4)), ZG, look=1), steel, FR, (.5,), (), .06, .08, HALL.mat())
        with B.paint(raw("#b9b6ae"), 0):
            for s in (-.1, .1):
                u = (a + b) / 2 + s
                B.tube([g.P(u, ZG + .8, .13), g.P(u, ZG + 1.7, .13)], .018, steel, 6)
    with B.paint(raw("#a39a8c"), 0):
        g.slab(0, L, zt, zt + .5, 0, .16, steel, "FTB")
    # revolving door: a glass drum with four leaves
    c = (0, -34.4)
    with B.paint(FR, 0):
        B.lathe([(1.12, zt - .1), (1.16, zt - .1), (1.16, zt + .22), (0, zt + .24)], steel, 24, (*c, 0))
        B.lathe([(1.16, ZG - .02), (1.16, ZG + .03), (0, ZG + .031)], steel, 24, (*c, 0))
        for a in range(0, 360, 45):
            x, y = 1.12 * math.cos(math.radians(a + 22)), 1.12 * math.sin(math.radians(a + 22))
            B.tube([(x, y + c[1], ZG), (x, y + c[1], zt)], .028, steel, 6)
        for a in (20, 110):
            x, y = 1.05 * math.cos(math.radians(a)), 1.05 * math.sin(math.radians(a))
            for z in (ZG + .12, ZG + 1.05, zt - .16):
                B.tube([(x, y + c[1], z), (-x, -y + c[1], z)], .03, steel, 4)
    HALL.pane(B, g, 2.95, 5.25, ZG, zt, -.02, "drum", L / 2, ZG, look=1)
    # floor
    with B.paint(col("#8f8b83"), .03):
        B.flat([[(-21.9, -41.9), (21.9, -41.9), (21.9, -38.0), (4.1, -38.0), (4.1, -34.0), (-4.1, -34.0), (-4.1, -38.0), (-21.9, -38.0)]], ZG + .02, M.pavers if 0 else M.granite)
    # wooden ceiling with rows of light
    with B.paint(raw("#8a6a48"), 0):
        B.flat([[(-4.1, -39.2), (4.1, -39.2), (4.1, -34.0), (-4.1, -34.0)]], ZS - .03, plain("lm_wood", "#ffffff", .5, 0), up=False)
    with B.paint((1, 1, 1), 0):
        for x in (-3.0, -1.0, 1.0, 3.0):
            B.flat([[(x - .06, -38.9), (x + .06, -38.9), (x + .06, -34.3), (x - .06, -34.3)]], ZS - .045, CEIL(), up=False)
    # banners on the cheeks
    for s, c_, t in ((-1, "#27407c", "NEW WORK"), (1, "#a4392c", "OPEN LATE")):
        w = Wall(B, (s * 4.6 - .42, -39.25), (s * 4.6 + .42, -39.25))
        with B.paint(raw(c_), 0):
            w.rect(0, .84, 3.0, 6.3, CLOTH(), .03)
        with B.paint(raw("#e8e4da"), 0):
            if B.fine:
                t_ = Tilt(w, .56, 3.25, 90)
                letters(B, t_, t, 0, 0, .30, .035, .037, CLOTH(), CLOTH(), width=2.7, back=False)
    # the letters on the upper block
    w = Wall(B, (-HW, -33.1), (0, -33.1))
    e = plain("sfmoma_sign_glow", "#dfe4ea", .4, 0, "#dfe9ff", 1.2)
    with B.paint((1, 1, 1), 0):
        for t, u, z, k in (("SF", 2.2, 22.0, 2.6), ("MO", 5.2, 23.05, 3.85), ("MA", 7.7, 21.2, 3.9)):
            letters(B, w, t, u, z, 1.6, .06 if B.fine else .1, .2, e, TIN(), width=k, back=False)


def old_house(B):
    with B.put(AX, 0):
        for s in (False, True):
            with B.put(flip=s):
                low(B)
                upper(B)
                shoulder(B)
        drum(B)
        entrance(B)
    note("brick house")


# ------------------------------------------------------------------ the white house; x, y as in the site

FOLD = lambda z: 3.0 + (z - 47.7) * .35
XL = lambda z: -53.4 + max(0, z - 26) * .165


def interp(x, P):
    for (a, p), (b, q) in zip(P, P[1:]):
        if x <= b:
            t = max(0.0, (x - a) / (b - a))
            return p + (q - p) * t
    return P[-1][1]


TOP = [(-54, 55.6), (-48, 56.6), (-42, 57.5), (-21, 60.3), (0, 62.8), (8.7, 64.0), (54, 63.7)]
YT = [(-54, 7.6), (-44, 9.6), (-34, 11.2), (-27, 11.6), (-18, 10.6), (-6, 8.4), (3, 7.8), (54, 7.8)]
top = lambda x: interp(x, TOP)


def ripple(x, z, seed=0.0):
    """long flat waves with a crest, stronger here and weaker there"""
    p = z * 2 * math.pi / 2.7 + 1.5 * math.sin(x * .085 + seed) + 1.1 * math.sin(x * .19 + z * .22 + seed * 2) + .35 * math.sin(x * .47 + seed)
    s = math.sin(p)
    crest = max(0.0, s) ** 2.2 - .18
    e = .5 + .5 * math.sin(x * .13 + z * .31 + 2.1 + seed) * math.sin(z * .23 - x * .05 + seed)
    return .40 * crest * (.12 + .88 * e)


def yfront(x, z):
    t = min(1.0, max(0.0, (z - 47.7) / max(1, top(x) - 47.7)))
    e = min(1, max(0, (z - 47.7) / 1.2)) * min(1, max(0, (FOLD(z) - x) / 2.5))
    return 7.6 + (interp(x, YT) - 7.6) * t ** 1.2 - ripple(x, z) * e


def yback(x, z):
    b = 28.5 + (63.5 - z) * .262 if z > 27 else 38.1 - max(0, 14 - z) * .06
    b = min(b, 38.1)
    e = min(1, max(0, (z - 13) / 3)) * min(1, max(0, (63 - z) / 2))
    return b - 1.2 * (min(1, abs(x) / 54) ** 2) + ripple(x * .8, z * .85, 3.7) * e


BANDS = [(54.9, 57.4, -19.3, 5.6), (50.8, 53.1, -37.5, 1.0), (47.95, 48.95, -27.5, 1.2)]


def skin(B, F=None):
    m = F or M.smooth
    fine = B.fine and not F
    dx, dz = (.8, .32) if fine else (2.6, .85) if not F else (9.0, 5.0)
    nx = round(63 / dx)
    xs = [-54 + 63 * i / nx for i in range(nx + 1)]
    zs = [47.7]
    marks = sorted({v for b in BANDS for v in b[:2]} | {47.7, 64.2}) if not F else [47.7, 53, 58, 64.2]
    for a, b in zip(marks, marks[1:]):
        k = max(1, round((b - a) / dz))
        zs += [a + (b - a) * i / k for i in range(1, k + 1)]
    snap = lambda x: min(xs, key=lambda v: abs(v - x))
    bands = [] if F else [(a, b, snap(p), snap(q)) for a, b, p, q in BANDS]

    def pt(x, z):
        z = min(z, top(x))
        x = min(max(x, XL(z)), FOLD(z))
        return (x, yfront(x, z), z)
    with B.paint(FRP, 0):
        V = [pt(x, z) for z in zs for x in xs]
        k = len(xs)
        Q, U = [], []
        for j in range(len(zs) - 1):
            for i in range(k - 1):
                if any(a - .01 <= zs[j] and zs[j + 1] <= b + .01 and p - .01 <= xs[i] and xs[i + 1] <= q + .01 for a, b, p, q in bands):
                    continue
                f = [j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i]
                f = [v for n, v in enumerate(f) if (Vector(V[v]) - Vector(V[f[n - 1]])).length > 1e-3]
                if len(f) < 3:
                    continue
                Q.append(f)
                U.append([(V[v][0], V[v][2]) for v in f])
        B.raw(V, Q, U, m)
        # below the ripples, and the flat part to the right of the fold
        for (x0, x1), (z0, z1) in (((-53.4, 12.0), (1.0, 47.7)),):
            v = [(-53.4, 7.6, z0), (x1, 7.6, z0), (x1, 7.6, z1), (XL(z1), 7.6, z1), (-53.4, 7.6, 26)]
            B.poly(v, m)
        v = [(FOLD(47.7), 7.6, 47.7), (54, 7.6, 47.7), (54, 7.8, top(54)), (FOLD(64), 7.8, 64.0)]
        B.poly(v, m)
        B.poly([(12, 7.6, 1.0), (54, 7.6, 1.0), (54, 7.6, 47.7), (12, 7.6, 47.7)], m)
        # ends
        zz = [1.0, 14, 26, 36, 47.7, 52, 56] if not F else [1, 26, 47.7, 56]
        for z0, z1 in zip(zz, zz[1:]):
            q = [(XL(z0), yback(-53, z0), z0), (XL(z0), yfront(-53.9, z0) if z0 < 47.8 else 7.6 + (z0 - 47.7) * .08, z0), (XL(z1), 7.6 + max(0, z1 - 47.7) * .08, z1), (XL(z1), yback(-53, z1), z1)]
            B.raw(q, [[0, 1, 2, 3]], [[(-v[1], v[2]) for v in q]], m)
            q = [(54, 7.7, z0), (54, yback(54, z0), z0), (54, yback(54, z1), z1), (54, 7.7, z1)]
            B.raw(q, [[0, 1, 2, 3]], [[(v[1], v[2]) for v in q]], m)
        B.raw([(54, 7.8, 56), (54, yback(54, 56), 56), (54, yback(54, 63.3), 63.3), (54, 7.8, 63.7)], [[0, 1, 2, 3]], [[(8, 56), (30, 56), (28, 63), (8, 63)]], m)
        # back
        nx = 60 if fine else 20 if not F else 6
        xb = [-53.4 + 107.4 * i / nx for i in range(nx + 1)]
        zb = [1.0, 7, 13] + [13 + 50.4 * i / (84 if fine else 28) for i in range(1, (84 if fine else 28) + 1)] if not F else [1, 13, 27, 40, 52, 63.4]
        def pb(x, z):
            z = min(z, top(x) - .3)
            return (max(x, XL(z)), yback(x, z), z)
        V = [pb(x, z) for z in zb for x in xb]
        k = len(xb)
        win = [] if F else [(50.8, 53.0, 8, 38), (55.6, 57.8, 14, 40), (30.5, 33.6, 18, 27)]
        Q, U, G = [], [], []
        for j in range(len(zb) - 1):
            for i in range(k - 1):
                f = [j * k + i + 1, j * k + i, (j + 1) * k + i, (j + 1) * k + i + 1]
                f = [v for n, v in enumerate(f) if (Vector(V[v]) - Vector(V[f[n - 1]])).length > 1e-3]
                if len(f) < 3:
                    continue
                zm = (zb[j] + zb[j + 1]) / 2
                t = 45 / (k - 1)
                (G if any(a < zm < b and p <= (i + .5) * t <= q for a, b, p, q in win) or zm < 6.9 and 6 <= (i + .5) * t <= 40 else Q).append(f)
        uv = lambda fs: [[(-V[v][0], V[v][2]) for v in f] for f in fs]
        B.raw(V, Q, uv(Q), m)
        if G:
            with B.paint(raw("#2c3a40"), .1):
                B.raw(V, G, uv(G), plain("lm_glass", "#ffffff", .08, 0))
    # joints between the panels
    if fine:
        with B.paint(raw("#77746e"), 0):
            t = .017
            for x in [-52.6 + 1.8 * i for i in range(36)]:
                for a, b in zip(zs, zs[1:]):
                    za, zb_ = a, min(b, top(x))
                    if zb_ <= za or x < XL(b) or x > FOLD(a) or any(p <= a + .01 and b <= q + .01 and u0 < x < u1 for p, q, u0, u1 in bands):
                        continue
                    B.raw([(x - t, yfront(x - t, za) - .012, za), (x + t, yfront(x + t, za) - .012, za), (x + t, yfront(x + t, zb_) - .012, zb_), (x - t, yfront(x - t, zb_) - .012, zb_)], [[0, 1, 2, 3]], [[(0, 0)] * 4], DARK())
            w = Wall(B, (-53.4, 7.6), (54, 7.6))
            for u in [1.8 * i for i in range(1, 60)]:
                w.rect(u - t, u + t, 26.0, 47.7, DARK(), .01)
            for z in (30.6, 35.2, 39.6, 43.6, 47.7):
                w.rect(max(0, XL(z) + 53.4), w.L, z - t, z + t, DARK(), .01)
            w = Wall(B, (9.4, 7.72), (54, 7.72))
            for u in [1.8 * i for i in range(1, 25)]:
                w.rect(u - t, u + t, 47.7, 63.7, DARK(), .03)
            for z in (52.0, 56.2, 60.2):
                w.rect(0, w.L, z - t, z + t, DARK(), .03)
    # window bands
    for a, b, p, q in bands:
        n = max(1, round((q - p) / 1.62))
        for i in range(n):
            u0, u1 = p + (q - p) * i / n, p + (q - p) * (i + 1) / n
            ya, yb = yfront(u0, (a + b) / 2) + .35, yfront(u1, (a + b) / 2) + .35
            w = Wall(B, (u0, ya), (u1, yb))
            B.window(w, 0, w.L, a - .02, b + .02, 0, OFF(None), TIN(), raw("#2b3336"), (), (), .035, .06)
        # lining of the opening
        with B.paint(col("#bdb9b1"), 0):
            k = 24 if fine else 8
            for z, up in ((a, 1), (b, 0)):
                for i in range(k):
                    u0, u1 = p + (q - p) * i / k, p + (q - p) * (i + 1) / k
                    v = [(u0, yfront(u0, z), z), (u1, yfront(u1, z), z), (u1, yfront(u1, (a + b) / 2) + .4, z), (u0, yfront(u0, (a + b) / 2) + .4, z)]
                    B.raw(v if up else v[::-1], [[0, 1, 2, 3]], [[(u0, 0), (u1, 0), (u1, .4), (u0, .4)]] if up else [[(u0, .4), (u1, .4), (u1, 0), (u0, 0)]], m)
            for u, s in ((p, 1), (q, -1)):
                v = [(u, yfront(u, a), a), (u, yfront(u, (a + b) / 2) + .4, a), (u, yfront(u, (a + b) / 2) + .4, b), (u, yfront(u, b), b)]
                B.raw(v if s > 0 else v[::-1], [[0, 1, 2, 3]], [[(0, 0), (.4, 0), (.4, 2), (0, 2)]], m)
    # roof
    with B.paint(col("#9a9892") if not F else raw("#8c8a84"), .02):
        xr = [-48, -27, 0, 8.7, 54] if not F else [-48, 8.7, 54]
        for a, b in zip(xr, xr[1:]):
            q = [(a, yfront(a, 99) + .1, top(a) - .5), (b, yfront(b, 99) + .1, top(b) - .5), (b, yback(b, 63), top(b) - .5), (a, yback(a, 63), top(a) - .5)]
            B.raw(q, [[0, 1, 2, 3]], [[(v[0], v[1]) for v in q]], F or M.roof)
        for x0, x1, y0, y1, h in ((-38, -30, 15, 22, 2.4), (-18, -10, 17, 24, 2.0), (10, 31, 14.4, 17, 4.4), (34, 44, 19, 26, 1.6)):
            z = top((x0 + x1) / 2) - .8
            B.box(((x0 + x1) / 2, (y0 + y1) / 2, z + h / 2), (x1 - x0, y1 - y0, h), F or M.stucco, faces="xXyYZ")
    if not F:                           # what joins the two houses, and the ground floor to the south
        with B.paint(BRK, .03):
            B.box((-22.7, 5.55, 13.9), (62.6, 4.7, 24), BR(), faces="xXYZ")
        w = Wall(B, (54.02, 12), (54.02, 34))
        for i in range(5):
            B.window(w, .4 + 4.2 * i, 4.4 + 4.2 * i, 2.4, 9.4, .02, HALL.uv(("s", i), .4 + 4.2 * i, 4.4 + 4.2 * i, 2.4, 6.98, 2.4 + 4.2 * i, 2.4), TIN(), FR, (.333, .667), (.42,), .07, .08, HALL.mat())


def build(B):
    old_house(B)
    skin(B)
    note("white house")


def far(B):
    F = far_mat()
    with B.put(AX, 0):
        B.box((0, -37.5, 7.6), (62.8, 8.8, 17.0), F, faces="xXyZ")
        for s in (-1, 1):
            B.box((s * 17.4, -14.9, 12.6), (28.1, 36.4, 27.2), F, faces="xXyYZ")
            B.box((s * 17.65, .1, 32), (10.5, 14.6, 16.6), F, faces="xXyYZ")
        B.box((0, -20, 9), (7, 24, 17.9), F, faces="yZ")
        B.box((0, .6, 32), (25, 13.6, 13.8), F, faces="yYZ")
        n = 24
        P = lambda a, r, k=0: (r * math.cos(a), CY + r * math.sin(a), zc(CY + r * math.sin(a)) + k)
        for i in range(n):
            a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            p, q = P(a, R), P(b, R)
            B.quad((p[0], p[1], 17.9), (q[0], q[1], 17.9), q, p, F)
            B.quad(p, q, P(b, 7.0), P(a, 7.0), F)
            B.raw([P(a, 7.0), P(b, 7.0), (0, CY, zc(CY) - .6)], [[0, 1, 2]], [[(0, 0)] * 3], F)
    skin(B, F)


def note(s):
    log(s)


def night():
    """the ground floor shines on the pavement, the skylight glows, white light on the ripples"""
    L = []
    P = lambda x, y, z: (x + AX, y, z)
    for s in (-1, 1):
        for x in (7.5, 11.5, 15.5, 19.5):
            L.append(dict(at=P(s * x, -38.4, 4.6), to=P(s * x, -42, 2.8), area=(3.6, 3.2), lm=2600, color="#fff0d8"))
            L.append(dict(at=P(s * x, -39.6, ZS - .05), to=P(s * x, -39.7, 0), area=(1.4, .3), lm=1500, color="#ffe4b8"))
        for x in (6, 14, 22, 28):       # up the brick, from the edge of the lower roof
            L.append(dict(at=P(s * x, -36.5, 15.5), to=P(s * x, -33.1, 22), cd=950, cone=100, blend=1.0, size=.2, color="#ffd9a4"))
    for y in (-38.0, -35.4):
        L.append(dict(at=P(0, y, ZS - .08), to=P(0, y, 0), area=(6.0, .5), lm=5200, color="#ffe0ae"))
    for x in (-3, 3):
        L.append(dict(at=P(x, -34.6, 4.4), to=P(x, -40, 2.4), area=(2.0, 3.6), lm=3000, color="#ffecd0"))
    L.append(dict(at=P(-24, -35.6, 16.2), to=P(-24, -33.0, 23), cd=1500, cone=90, blend=1.0, size=.2, color="#f2f4ff"))
    for x in (-44, -37, -30, -16, -9, -2):  # the white front from the roof of the old house
        L.append(dict(at=(x, 2.6, 40.7), to=(x, 9.6, 58), cd=1700, cone=150, blend=1.0, size=.4, color="#eef2ff"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 12, .4) * (1.0 if p["n"][1] < -.7 else .6)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.7, repairs=.5, blocks=(1.8, .84, .03), q=58))
V = [(-70, 20, 130, (0, 0, 25), 50), (-22, 10, 95, (-22, -36, 14), 60), (90, 60, 140, (0, 10, 25), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-16, -92, 1.7), (-20, -30, 19), 66, 0), ((-28, -49, 1.7), (-20.5, -38, 5.0), 86, 0), ((-13, -46.5, 1.7), (-6, -40, 6.4), 86, 0), ((-22, -120, 28), (-22, 0, 32), 46, 0), ((-22, -34, 26), (-22, -8, 37), 74, 0),
        ((-16, -92, 1.7), (-20, -30, 19), 66, 1), ((-28, -49, 1.7), (-20.5, -38, 5.0), 86, 1), ((90, 95, 60), (0, 20, 32), 56, 0), ((-100, -70, 70), (-10, 0, 25), 48, 0), ((-22, -120, 28), (-22, 0, 32), 46, 1)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["low", "upper", "shoulder", "drum", "entrance", "skin", "teeth", "courses", "letters", "shopfront", "stripes"], globals())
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
    publish(S, build, far, V, footprint=[(-54.1, -41.9), (8.7, -41.9), (8.7, 7.4), (54, 7.4), (54, 38), (-53.4, 38), (-53.4, 3.3), (-54.1, 3.3)], extrude=2.0, reach=5.0, far_size=1024, size=(900, 700), mid=85, to=420, wear=dict(**WEAR, floods=dict(night(), size=1024)))
