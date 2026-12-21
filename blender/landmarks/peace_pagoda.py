"""The Peace Pagoda in Japantown, 1968: five round canopies of concrete on ten fins, copper roofs, a mast with nine rings, a flame and a ball; three hexagonal steps under it,
the round platform of the plaza with its steps, the fluted wall towards Geary Boulevard and the bed behind.

  tools/b.sh peace_pagoda.py [--look 0,3] [--fast] [--count [mid]]     otherwise it writes the forms
From the lidar of 2023: the middle, every roof's edge and slope to 5 cm, the heights of the spire, the platform and its steps; fins, beams and rings after photographs.
The ribs stand every 36 degrees, one of them on the axis of the street grid (9.5 degrees), which is the front here: towards the plaza."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("peace_pagoda", -1220.563, 745.65, 80.5, 46.9, "lidar 2023, photographs", lots=(52027,))
# canopies: edge (top of the roof), radius, slope at the edge, curve; radius of the fins under it
T = [(4.80, 7.15, .16, .026, 2.63), (8.40, 6.46, .16, .053, 2.44), (11.70, 5.99, .16, .065, 2.29), (14.94, 5.62, .16, .074, 2.14), (18.35, 5.36, .16, .044, 1.92)]
ZB = .98                         # top of the three steps
WHITE, BEIGE = "#ddd7c8", "#d2c8b5"
COPPER, GREEN = "#66695a", "#7f9688"
C = lambda: M.smooth
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
GOLD = lambda: plain("lm_goldleaf", "#d2a23e", .32, .8)
pol = lambda r, a, z: (r * math.sin(math.radians(a)), -r * math.cos(math.radians(a)), z)
roof = lambda i, r: T[i][0] + T[i][2] * (T[i][1] - r) + T[i][3] * (T[i][1] - r) ** 2
soffit = lambda i, r: roof(i, r) - .24 - .05 * max(0, T[i][1] - r)


def ring(B, prof, mat, n=60, a0=0.0, a1=360.0, tile=True):
    """a profile (radius, height) turned round the middle from a0 to a1, angles from the front"""
    k = max(1, round(n * (a1 - a0) / 360))
    L = [0]
    for p, q in zip(prof, prof[1:]):
        L.append(L[-1] + math.dist(p, q))
    for j in range(k):
        a, b = a0 + (a1 - a0) * j / k, a0 + (a1 - a0) * (j + 1) / k
        for (r, z), (s, t), u, v in zip(prof, prof[1:], L, L[1:]):
            m = max(r, s) * math.pi / 180
            B.raw([pol(r, a, z), pol(r, b, z), pol(s, b, t), pol(s, a, t)], [[0, 1, 2, 3]], [[(a * m, u), (b * m, u), (b * m, v), (a * m, v)]], mat)


def canopy(B, i):
    zE, R, _, _, rf = T[i]
    fine, m = B.fine, C()
    n = 60 if fine else 40
    neck = rf + .10
    # copper: panels between standing seams, five to a bay
    rr = [R + .03, R - .9, R - 2.0, (R - 2.0 + neck) / 2, neck] if i < 4 else [R + .03, R - .9, R - 2.0, 2.1, 1.0]
    k = 50 if fine else 20
    r_ = random.Random(i)
    for j in range(k):
        a, b = (j - .5) * 360 / k, (j + .5) * 360 / k
        with B.paint(col(COPPER, r_.uniform(.86, 1.14)), 0):
            for p, q in zip(rr, rr[1:]):
                w = p * math.pi / 180 * (b - a)
                B.raw([pol(p, a, roof(i, p)), pol(p, b, roof(i, p)), pol(q, b, roof(i, q)), pol(q, a, roof(i, q))], [[0, 1, 2, 3]], [[(j * .7, p), (j * .7 + w, p), (j * .7 + w * q / p, q), (j * .7, q)]], m)
        if fine:
            with B.paint(col(COPPER, .8), 0):
                for p, q in zip(rr, rr[1:]):
                    P = [Vector(pol(v, a, roof(i, v))) for v in (p, q)]
                    t = Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0)) * .014
                    u = Vector((0, 0, .045))
                    for x, y in ((P[0] - t, P[1] - t), ):
                        B.raw([P[0] - t, P[1] - t, P[1] - t + u, P[0] - t + u], [[3, 2, 1, 0]], [[(0, 0), (1, 0), (1, .05), (0, .05)]], m)
                        B.raw([P[0] + t, P[1] + t, P[1] + t + u, P[0] + t + u], [[0, 1, 2, 3]], [[(0, 0), (1, 0), (1, .05), (0, .05)]], m)
                        B.raw([P[0] - t + u, P[1] - t + u, P[1] + t + u, P[0] + t + u], [[3, 2, 1, 0]], [[(0, 0), (1, 0), (1, .05), (0, .05)]], m)
    # its edge, the white rim, the soffit
    with B.paint(col(COPPER, .75), 0):
        ring(B, [(R + .045, zE - .035), (R + .045, zE + .012), (R + .02, zE + .012)], m, n)
    with B.paint(col(WHITE), 0):
        ring(B, [(R - .30, soffit(i, R - .3)), (R - .30, zE - .27), (R - .02, zE - .25), (R + .01, zE - .03), (R + .045, zE - .035)] if fine else [(R - .30, zE - .27), (R - .02, zE - .25), (R + .01, zE - .03)], m, n)
        r1 = rf + 1.0
        ring(B, [(.12, soffit(i, r1) + .12), (r1 - .10, soffit(i, r1) + .12), (r1 - .10, soffit(i, r1) - .46), (r1 + .10, soffit(i, r1) - .46), (r1 + .10, soffit(i, r1 + .1))], m, n)
        q = (r1 + .1 + R - .3) / 2
        ring(B, [(r1 + .10, soffit(i, r1 + .1)), (q, soffit(i, q)), (R - .30, soffit(i, R - .3))], m, n)
    # curb round the fins of the next storey
    if i < 4:
        zc, f = roof(i, neck), T[i + 1][4]
        with B.paint(col(WHITE), 0):
            ring(B, [(neck + .02, zc - .06), (neck + .02, zc + .20), (neck - .03, zc + .24), (.4, zc + .24)], m, n)
    # fins, beams, the pair of blocks at the rim
    z0 = ZB - .02 if i == 0 else roof(i - 1, T[i - 1][4]) + .2
    ri, t = 1.55 if i < 3 else 1.25, .14
    lo = lambda r: soffit(i, r) - .56 if r < R - .4 else zE - .52
    zh = lo(r1) - .62
    for j in range(10):
        a = 36 * j
        d, s = Vector(pol(1, a, 0)), Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0))
        P = lambda r, z, w: d * r + s * w + Vector((0, 0, z))
        top = soffit(i, r1) + .14
        G = [(ri, z0), (rf, z0), (rf, zh), (r1 - .1, lo(r1)), (r1 - .1, top), (ri, top)]
        E_ = [(r1 - .1, lo(r1)), (R - .24, lo(R - .24) + .10), (R - .24, soffit(i, R - .24) + .02), (r1 - .1, soffit(i, r1 - .1) + .02)]
        for Q in (G, E_):
            for w, o in ((-t, 1), (t, -1)):
                with B.paint(col(BEIGE if Q is G else WHITE), 0):
                    V_ = [P(r, z, w) for r, z in Q]
                    B.raw(V_, [list(range(len(Q)))[::-o]], [[(r, z) for r, z in Q][::-o]], m)
        with B.paint(col(WHITE), 0):
            for (r, z), (u, v) in zip(((rf, z0), (rf, zh), (r1 - .1, lo(r1))), ((rf, zh), (r1 - .1, lo(r1)), (R - .24, lo(R - .24) + .10))):
                B.raw([P(r, z, -t), P(r, z, t), P(u, v, t), P(u, v, -t)], [[0, 1, 2, 3]], [[(0, z + r), (.3, z + r), (.3, v + u), (0, v + u)]], m)
            with B.paint(col(BEIGE, .8), 0):
                B.raw([P(ri, z0, -t), P(ri, z0, t), P(ri, top, t), P(ri, top, -t)], [[3, 2, 1, 0]], [[(0, z0), (.3, z0), (.3, top), (0, top)]], m)
            for c in (-.145, .145):
                for r0, r2, za, zb in ((R - .46, R + .10, zE - .46, zE - .05),):
                    h = .085
                    K = [P(r, z, c + w) for r, z in ((r0, za + .10), (r2 - .03, za), (r2, zb), (r0, zb)) for w in (-h, h)]
                    B.raw(K, [[0, 1, 3, 2], [2, 3, 5, 4], [0, 2, 4, 6], [3, 1, 7, 5]] + ([] if not fine else [[4, 5, 7, 6]]), [[(0, 0), (.17, 0), (.17, .5), (0, .5)]] * (5 if fine else 4), m)
        if i == 0 and j == 0:
            with B.paint(raw("#1b1a19"), 0):
                w = Wall(B, tuple(P(rf, 0, -t))[:2], tuple(P(rf, 0, t))[:2])
                w.slab(.02, .28, ZB + 1.55, ZB + 2.0, 0, .025, IRON(), "FLRTB")


def spire(B):
    m, fine = C(), B.fine
    n = 24 if fine else 12
    zt = roof(4, 1.0)
    P = lambda h, z: [(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)]

    def box4(h0, z0, h1, z1, cap=True):
        a, b = P(h0, z0), P(h1, z1)
        for i in range(4):
            j = (i + 1) % 4
            B.raw([a[i], a[j], b[j], b[i]], [[0, 1, 2, 3]], [[(0, z0), (2 * h0, z0), (2 * h1, z1), (0, z1)]], m)
        if cap:
            B.raw(b, [[0, 1, 2, 3]], [[(0, 0), (2, 0), (2, 2), (0, 2)]], m)
    with B.paint(col(GREEN), 0):
        box4(1.06, zt - .32, 1.04, zt + .52)
        box4(1.10, zt + .52, 1.10, zt + .60)
        B.lathe([(.90, zt + .60), (.92, zt + 1.05), (.88, zt + 1.32), (.76, zt + 1.52), (.55, zt + 1.62), (.42, zt + 1.64)], m, n)
        box4(.62, zt + 1.62, .66, zt + 1.86, False)
        box4(.66, zt + 1.86, .88, zt + 2.14)
        B.lathe([(.20, zt + 2.1), (.19, 27.9)], m, 10)
        for k in range(9):
            z, r = 22.42 + k * .632, .86 - .0145 * k
            if fine:
                B.lathe([(r - .10, z - .155), (r - .015, z - .15), (r + .01, z - .02), (r - .02, z + .10), (r - .12, z + .155), (r - .24, z + .11), (r - .30, z + .02), (r - .13, z - .03), (r - .10, z - .155)], m, 28)
                for j in range(8):
                    a = 45 * j + 22.5
                    d, s = Vector(pol(1, a, 0)), Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0)) * .025
                    for w in (-1, 1):
                        Q = [d * .18 + s * w + Vector((0, 0, z - .06)), d * (r - .14) + s * w + Vector((0, 0, z - .10)), d * (r - .14) + s * w + Vector((0, 0, z + .02)), d * .18 + s * w + Vector((0, 0, z + .06))]
                        B.raw(Q, [[0, 1, 2, 3][::w]], [[(0, 0), (.5, 0), (.5, .1), (0, .1)][::w]], m)
            else:
                B.lathe([(r - .10, z - .155), (r, z - .15), (r - .02, z + .10), (r - .12, z + .155), (r - .30, z + .02), (r - .10, z - .155)], m, 20)
    # the flame: two gilt plates crossing, stars and rounds cut out of them; the ball
    with B.paint((1, 1, 1), 0):
        z = 27.92
        O = [(.10, 0), (.40, .05), (.50, .30), (.52, 1.30), (.46, 1.16), (.42, 1.50), (.36, 1.32), (.30, 1.66), (.23, 1.46), (.17, 1.78), (.10, 1.56), (.05, 1.86)]
        out = [(x, z + y) for x, y in O] + [(-x, z + y) for x, y in reversed(O)]
        holes_ = []
        if fine:
            for sx in (-1, 1):
                star = [(sx * .29 + math.cos(math.radians(q * 45 + 90)) * (.095 if q % 2 == 0 else .035), z + 1.04 + math.sin(math.radians(q * 45 + 90)) * (.095 if q % 2 == 0 else .035)) for q in range(8)]
                star2 = [(x, y - .70) for x, y in star]
                rnd = [(sx * .29 + .10 * math.cos(q * math.pi / 6), z + .69 + .10 * math.sin(q * math.pi / 6)) for q in range(12)]
                holes_ += [star, star2, rnd]
        for a in (45, 135):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            for w, sg in ((Wall(B, (0, 0), (c, s)), 1), (Wall(B, (0, 0), (-c, -s)), -1)):
                rings = [[(x * sg, y) for x, y in q][::sg] for q in [out] + holes_]
                shape(B, w, rings, GOLD(), .02)
        B.lathe([(.05, z - .1), (.05, 30.25)], GOLD(), 8)
        B.lathe([(.13, 29.72), (.10, 29.80), (.04, 29.86)], GOLD(), 10)
        B.sphere((0, 0, 30.42), .20, GOLD(), 18 if fine else 8, 12 if fine else 6)
        B.lathe([(.02, 30.6), (.004, 30.95)], GOLD(), 5)


def ground(B):
    fine, m = B.fine, M.granite
    # three hexagonal steps of black stone
    dark = "#3c3b3d"
    hx = lambda r: [pol(r, 60 * k, 0)[:2] for k in range(6)]
    for k, (r, z) in enumerate(((5.45, .36), (4.85, .68), (4.25, ZB))):
        P = hx(r)
        z0 = -.3 if k == 0 else z - .34
        for a, b in zip(P, P[1:] + P[:1]):
            w = Wall(B, a, b)
            with B.paint(col(dark), .02):
                n = 4 if fine else 1
                for j in range(n):
                    w.rect(w.L * j / n, w.L * (j + 1) / n, z0, z - (.05 if fine else 0), m)
                if fine:
                    w.slab(0, w.L, z - .05, z, -.02, .03, m, "FB")
            if fine:
                with B.paint(raw("#cfcabd"), 0):
                    for j in range(4):
                        u = w.L * (j + .5) / 4
                        w.slab(u - .035, u + .035, z - .135, z - .075, 0, .008, IRON(), "FLRTB")
        with B.paint(col(dark, 1.25), 0):
            Q = hx(r + .03 if fine else r)
            I = hx((4.80, 4.20, 1.0)[k])
            for i in range(6):
                j = (i + 1) % 6
                B.raw([(*Q[i], z), (*Q[j], z), (*I[j], z), (*I[i], z)], [[0, 1, 2, 3]], [[Q[i], Q[j], I[j], I[i]]], m)
    # the round platform, three steps down to the plaza
    st = "#8b8478"
    with B.paint(col(st), .03):
        R = (4.6, 6.4, 8.2, 10.12)
        n = 32 if fine else 20
        for j in range(n):
            a, b = -112 + 208 * j / n, -112 + 208 * (j + 1) / n
            for i, (p, q) in enumerate(zip(R, R[1:])):
                if fine:
                    r_ = random.Random(j * 7 + i)
                    B.tint = col(st, r_.uniform(.88, 1.10))
                V_ = [pol(q, a, .10), pol(q, b, .10), pol(p, b, .10), pol(p, a, .10)]
                B.raw(V_, [[0, 1, 2, 3]], [[v[:2] for v in V_]], m)
    with B.paint(col("#7d766a"), .02):
        A0, A1 = -112, 96
        for r, z, r2 in ((10.12, .10, 10.52), (10.52, -.09, 10.94), (10.94, -.28, None)):
            pr = [(r2 or r + .02, z - .19), (r + .02, z - .19), (r + .02, z - .035), (r + .035, z - .03), (r + .03, z), (r - .02, z)] if fine else [(r2 or r, z - .19), (r, z - .19), (r, z)]
            if r2 is None:
                pr = [(r, z - .55)] + pr[1 if not fine else 2:]
            ring(B, pr, m, 96 if fine else 48, A0, A1)
        for a in (A0, A1):          # where they end: a cheek
            d, s = Vector(pol(1, a, 0)), Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0)) * .16
            sg = -1 if a < 0 else 1
            K = [d * r + s * w * sg + Vector((0, 0, z)) for r, z in ((10.0, .30), (11.3, .30), (11.3, -.8), (10.0, -.8)) for w in (0, 2)]
            for f in ((0, 2, 4, 6), (1, 7, 5, 3), (0, 1, 3, 2), (2, 3, 5, 4), (0, 6, 7, 1)):
                B.raw([K[q] for q in f], [[0, 1, 2, 3][::-sg]], [[(0, 0), (1.3, 0), (1.3, .9), (0, .9)][::-sg]], m)
    # the bed behind: a low wall of brown stone, earth and boulders
    A0, A1 = 98, 246
    with B.paint(col("#7a6552"), .04):
        ring(B, [(7.72, -.2), (7.72, .66), (7.26, .66), (7.26, .3)], m, 60, A0, A1)
        for a, sg in ((A0, -1), (A1, 1)):
            V_ = [pol(5.0, a, .1), pol(7.72, a, .1), pol(7.72, a, .66), pol(5.0, a, .66)]
            B.raw(V_, [[0, 1, 2, 3][::-sg]], [[(0, 0), (2.7, 0), (2.7, .6), (0, .6)][::-sg]], m)
            V_ = [pol(5.0, a - sg * 2.6, .1), pol(7.3, a - sg * 2.6, .1), pol(7.3, a - sg * 2.6, .66), pol(5.0, a - sg * 2.6, .66)]
            B.raw(V_, [[0, 1, 2, 3][::sg]], [[(0, 0), (2.7, 0), (2.7, .6), (0, .6)][::sg]], m)
            V_ = [pol(5.0, a, .66), pol(7.72, a, .66), pol(7.72, a - sg * 2.6, .66), pol(5.0, a - sg * 2.6, .66)]
            B.raw(V_, [[0, 1, 2, 3][::-sg]], [[(0, 0), (2.7, 0), (2.7, .3), (0, .3)][::-sg]], m)
    with B.paint(col("#4d443a"), .05):
        ring(B, [(7.3, .50), (6.2, .58), (4.5, .55)], M.stone, 40, A0, A1)
    if fine:
        for a, r, s, z in ((128, 6.3, .42, .60), (139, 6.75, .22, .55), (158, 6.2, .34, .58), (176, 6.6, .55, .60), (188, 6.0, .20, .60), (205, 6.5, .38, .6), (222, 6.1, .30, .58)):
            q = random.Random(a)
            x, y, _ = pol(r, a, 0)
            n0 = len(B.v)
            with B.paint(col("#77736b", q.uniform(.8, 1.1)), 0):
                B.sphere((x, y, z), s, M.stone, 9, 6, sz=.62)
            f = {}
            for i in range(n0, len(B.v)):
                v = Vector(B.v[i])
                k = tuple(round(c, 3) for c in v)
                h = f.setdefault(k, q.uniform(.80, 1.14))
                c = Vector((x, y, z))
                B.v[i] = tuple(c + (v - c) * h)
    # the fluted wall that keeps the platform above Geary Boulevard
    a0, a1, R = -132, -74, 13.0
    n = 150 if fine else 12
    with B.paint(col("#aca595"), .02):
        for j in range(n):
            a, b = a0 + (a1 - a0) * j / n, a0 + (a1 - a0) * (j + 1) / n
            g = (a + b) / 2
            for r, o in ((R, -1), (R + .28, 1)):
                if fine:
                    P = [(r, a), (r + o * .035, a + (b - a) * .3), (r + o * .035, a + (b - a) * .7), (r, b)]
                else:
                    P = [(r, a), (r, b)]
                for (p, x), (q, y) in zip(P, P[1:]):
                    V_ = [pol(p, x, -1.6), pol(q, y, -1.6), pol(q, y, 1.72), pol(p, x, 1.72)]
                    B.raw(V_, [[0, 1, 2, 3][::o]], [[(x * .22, 0), (y * .22, 0), (y * .22, 3.3), (x * .22, 3.3)][::o]], C())
    with B.paint(col("#b7b0a1"), .02):
        ring(B, [(R + .34, 1.70), (R + .34, 1.86), (R - .06, 1.86), (R - .06, 1.70)], C(), 90, a0, a1)
        for a, o in ((a0, -1), (a1, 1)):
            V_ = [pol(R - .06, a, -1.6), pol(R + .34, a, -1.6), pol(R + .34, a, 1.86), pol(R - .06, a, 1.86)]
            B.raw(V_, [[0, 1, 2, 3][::-o]], [[(0, 0), (.4, 0), (.4, 3.4), (0, 3.4)][::-o]], C())


def build(B):
    for i in range(5):
        canopy(B, i)
    with B.paint(raw("#1c1c1c"), 0):          # a mast and a ladder in the middle
        B.lathe([(.09, ZB), (.09, 19.4)], IRON(), 8)
        if B.fine:
            for x in (-.42, -.80):
                B.box((x, .2, 10.2), (.045, .045, 18.4), IRON(), faces="xXyY")
            for k in range(60):
                B.box((-.61, .2, 1.3 + .3 * k), (.36, .03, .03), IRON(), faces="yYzZ")
    spire(B)
    ground(B)


def far(B):
    F = far_mat()
    for i, (zE, R, _, _, rf) in enumerate(T):
        z0 = ZB if i == 0 else roof(i - 1, T[i - 1][4])
        ring(B, [(rf, z0), (rf, soffit(i, rf + 1) - .5), (rf + 1, soffit(i, rf + 1) - .1), (R, zE - .32), (R, zE), ((R + rf) / 2, roof(i, (R + rf) / 2)), ((rf + .1) if i < 4 else 1.0, roof(i, rf + .1 if i < 4 else 1.0))], F, 20)
    ring(B, [(1.05, 19.6), (.95, 21.2), (.86, 22.0), (.86, 22.3), (.74, 27.7), (.35, 27.9), (.45, 29.2), (.05, 29.8)], F, 8)
    B.sphere((0, 0, 30.42), .22, F, 6, 4)
    hx = lambda r: [pol(r, 60 * k, 0)[:2] for k in range(6)]
    B.walls(hx(5.2), -.3, .5, F)
    B.walls(hx(4.5), .5, ZB, F)
    ring(B, [(5.2, .5), (4.4, .5)], F, 6)
    ring(B, [(4.4, ZB), (2.2, ZB)], F, 6)
    ring(B, [(11.0, -.55), (10.4, .10), (4.6, .10)], F, 20)
    ring(B, [(13.3, -1.6), (13.3, 1.8), (12.95, 1.8), (12.95, -1.6)], F, 40, -132, -74)


def night():
    """a ring of lamps on every roof shines at the canopy above, more stand on the steps; the spire has four"""
    L = []
    for i in range(5):
        for j in range(10):
            a = 36 * j + 18
            r = T[i][4] + .85
            z = ZB + .12 if i == 0 else roof(i - 1, r) + .14
            L.append(dict(at=pol(r - .15, a, z + .1), to=pol(r, a, z + 3), cone=360, size=.12, lm=(3000, 1700, 1500, 1400, 1300)[i], color="#f3ecdf"))
        z = ZB + .3 if i == 0 else roof(i - 1, T[i - 1][4]) + .5
        L.append(dict(at=(.3, 0, z), to=(.3, 0, z + 3), cone=360, size=.15, lm=(4200, 2600, 2400, 2200, 2000)[i], color="#f3ecdf"))
    for a in (45, 135, 225, 315):
        L.append(dict(at=pol(2.9, a, roof(4, 2.9) + .25), to=(0, 0, 25.5), cd=5000, cone=70, blend=.8, color="#f3ecdf"))
    return dict(lamps=L)


WEAR = dict(dirt=dict(strength=1.0, ao=.3, repairs=.8), N=1024)
V = [(0, 8, 60, (0, 0, 15), 40), (30, 4, 40, (0, 0, 12), 60), (200, 14, 60, (0, 0, 15), 40)]
EYES = [((9.0, -22.5, 1.7), (.8, 0, 14.2), 74, 0), ((3, -9.0, 1.7), (0, 0, 5.2), 78, 0), ((-3, -30, 14), (0, 0, 15), 60, 0), ((9.0, -22.5, 1.7), (.8, 0, 14.2), 74, 1), ((-11, -14, 1.7), (0, 0, 3.2), 74, 0), ((26, 24, 9), (0, 0, 6), 62, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["canopy", "spire", "ground", "ring", "shape"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=dict(**WEAR, floods=night()) if not flag("far") else None)
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(-7.4, -7.4), (7.4, -7.4), (7.4, 7.4), (-7.4, 7.4)], extrude=.7, reach=2.2, far_size=512, size=(700, 700), mid=90, to=420, wear=dict(**WEAR, floods=night()))
