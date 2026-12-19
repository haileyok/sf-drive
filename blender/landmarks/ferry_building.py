"""Ferry Building, 1898, clock tower 73 m + flagpole.   blender -b -P blender/landmarks/ferry_building.py -- [--sheet]

From the lidar: 203 m long; wings 13.9 m to the cornice, 15.2 m to the parapet, bays of 4.5 m; portico of five bays 45 m wide and 9 m deep;
tower 14.5 m square up to 56 m, then 8.9 m to 66.5 m, a round temple of 7 m to 70.7 m and a small dome; the sign on the roof faces the bay.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa

S = Site("ferry_building", 1975.5, 1924.5, 233.4, 3.0, "lidar 2023 and OSM outline; front = The Embarcadero, end of Market Street")
X0, X1, YF, YB = -101.3, 101.6, -19.3, 29.6
PX0, PX1, PY = -22.0, 22.8, -28.0
TX, TY, TH = .45, -13.4, 7.25
W, W2, W3 = col("#c4c3b9"), col("#b7b6ad"), col("#a9a9a1")
BZ = lambda: plain("lm_bronze", "#ffffff", .45, .6)
DK = col("#3b4038")


def cornice(B, path, z, s=1.0, closed=True, mat=None, caps=False):
    """classic cornice whose top lies at z; s = height of 1.4 m scaled"""
    p = [(0, -1.4), (.1, -1.4), (.12, -1.1), (.3, -.95), (.3, -.75), (.85, -.7), (.85, -.35), (1.05, -.1), (1.05, 0), (0, .12)]
    B.band(path, [(a * s, z + b * s) for a, b in p], mat or M.smooth, closed, caps)


def pilaster(B, w, u, wd, z0, z1, d, mat, tint, cap=.7):
    B.tint = tint
    w.slab(u - wd / 2, u + wd / 2, z0 + .9, z1 - cap, 0, d, mat, "FLR")
    w.slab(u - wd / 2 - .1, u + wd / 2 + .1, z0, z0 + .9, 0, d + .1, mat, "FLRT")
    w.slab(u - wd / 2 - .08, u + wd / 2 + .08, z1 - cap, z1 - cap * .6, 0, d + .08, mat, "FLRTB")
    w.slab(u - wd / 2, u + wd / 2, z1 - cap * .6, z1 - cap * .3, 0, d, mat, "FLR")
    w.slab(u - wd / 2 - .16, u + wd / 2 + .16, z1 - cap * .3, z1, 0, d + .16, mat, "FLRB")


def bar_window(B, w, u0, u1, z0, zs, d, n=4, mat=None):
    """iron grille of an arched window: uprights, two rails and the archivolt bar"""
    c, r = (u0 + u1) / 2, (u1 - u0) / 2
    B.tint = DK
    m = mat or M.metal
    for i in range(1, n):
        x = u0 + (u1 - u0) * i / n
        top = zs + math.sqrt(max(0, r * r - (x - c) ** 2))
        w.slab(x - .05, x + .05, z0, top, d, d + .1, m, "FLR")
    for z in (zs, (z0 + zs) / 2):
        w.slab(u0, u1, z - .07, z + .07, d, d + .12, m, "FTB")


def wing_front(B, cells, a, b, n):
    w = Wall(B, a, b, uo=a[0])
    p = w.L / n
    S_, H = M.smooth, 1.62
    for i in range(n):
        u0, u1 = p * i, p * (i + 1)
        c = (u0 + u1) / 2
        B.tint = W
        B.vary = .02
        w.punched([(c - H, c + H)], [(0, 4.7)], S_, .9, lambda *_: (M.sash_windows, cells.door(2 + i % 2 if i % 5 else 4)), u0=u0, u1=u1, z0=-4, z1=5.3)
        w.arch(c - H, c + H, 6.6, 8.9, S_, .55, (M.sash_windows, cells.panes(2)), u0, u1, 12.4, n=10, trim=.32, trim_d=.12)
        w.rect(u0, u1, 5.3, 6.6, S_)
        bar_window(B, w, c - H, c + H, 6.6, 8.9, -.5, 4)
        B.tint = W2
        w.slab(c - .28, c + .28, 10.35, 11.15, .1, .3, S_, "FLRTB")  # keystone
        w.slab(u0, u1, 5.3, 5.55, 0, .22, S_, "FTB")
        w.slab(u0, u1, 6.2, 6.45, 0, .16, S_, "FTB")
        pilaster(B, w, u0, .8, 0, 12.4, .22, S_, W)
    pilaster(B, w, w.L - .4, .8, 0, 12.4, .22, S_, W)
    B.vary = 0


def back(B, cells):
    w = Wall(B, (X1, YB), (X0, YB))
    n = 20
    p = w.L / n
    for i in range(n):
        u0, u1 = p * i, p * (i + 1)
        c = (u0 + u1) / 2
        B.tint = W
        w.arch(c - 3.8, c + 3.8, 9.2, 9.25, M.smooth, .5, (M.sash_windows, cells.panes(4)), u0, u1, 13.9, n=12, trim=.3, trim_d=.1)
        bar_window(B, w, c - 3.8, c + 3.8, 9.2, 9.3, -.45, 8)
        w.rect(u0, u1, 8.6, 9.2, M.smooth)
        B.tint = W2
        w.slab(u0 - .35, u0 + .35, 0, 13.4, 0, .18, M.smooth, "FLR")
        for k in range(3):
            q = p / 3
            w.rect(u0 + q * k + .2, u0 + q * (k + 1) - .1, 5.6, 8.4, M.sash_windows, -.1, cells.panes(2))
            w.rect(u0 + q * k + .2, u0 + q * (k + 1) - .1, 0, 4.2, M.sash_windows, -.3, cells.door(3 if k % 2 else 2))
    B.tint = W3
    w.rect(0, w.L, 4.2, 5.6, M.smooth)
    w.rect(0, w.L, 8.35, 8.62, M.smooth, .02)
    w.slab(0, w.L, 0 - 4, .02, -.3, 0, M.granite, "FT")
    for k in range(3 * n):
        q = p / 3
        w.slab(q * k - .1, q * k + .2, 0, 8.6, -.3, 0, M.smooth, "FLR")
    B.tint = col("#8f938f")  # awning along the quay
    w.slab(.3, w.L - .3, 4.55, 4.75, 0, 2.6, M.metal, "FLRTB")
    B.tint = DK
    for i in range(n + 1):
        u = min(max(p * i, .5), w.L - .5)
        w.slab(u - .07, u + .07, -1, 4.55, 2.3, 2.45, M.metal, "FLR")
        w.slab(u - .07, u + .07, 4.4, 4.55, 0, 2.4, M.metal, "LRB")


def side(B, cells, a, b):
    w = Wall(B, a, b, uo=5)
    n = 6
    p = w.L / n
    for i in range(n):
        c = p * (i + .5)
        B.tint = W
        w.punched([(c - 2.6, c + 2.6)], [(0, 4.7)], M.smooth, .7, lambda *_: (M.sash_windows, cells.door(3)), u0=p * i, u1=p * (i + 1), z0=-4, z1=5.3)
        w.rect(p * i, p * (i + 1), 5.3, 6.6, M.smooth)
        w.arch(c - 2.6, c + 2.6, 6.6, 8.6, M.smooth, .55, (M.sash_windows, cells.panes(3)), p * i, p * (i + 1), 12.4, n=10, trim=.3, trim_d=.12)
        bar_window(B, w, c - 2.6, c + 2.6, 6.6, 8.6, -.5, 6)
        pilaster(B, w, max(.5, p * i), 1.0, 0, 12.4, .22, M.smooth, W)
        B.tint = W2
        w.slab(p * i, p * (i + 1), 5.3, 5.55, 0, .22, M.smooth, "FTB")
    pilaster(B, w, w.L - .5, 1.0, 0, 12.4, .22, M.smooth, W)


def portico(B, cells):
    """three great arches between paired half columns, one narrow bay at each end"""
    w = Wall(B, (PX0, PY), (PX1, PY))
    o = -PX0
    big = [(o - 8.85, 7.1), (o + .4, 7.1), (o + 9.65, 7.1)]
    S_ = M.smooth
    edges = [0, o - 13.5, o - 4.25, o + 5.0, o + 14.3, w.L]
    for i, (c, wd) in enumerate(big):
        a, b = edges[i + 1], edges[i + 2]
        B.tint = W
        w.punched([(c - 3.55, c + 3.55)], [(0, 4.9)], S_, 1.6, lambda *_: (M.sash_windows, cells.door(4)), u0=a, u1=b, z0=-4, z1=5.4)
        w.rect(a, b, 5.4, 6.3, S_)
        w.arch(c - 3.55, c + 3.55, 6.3, 7.6, S_, .8, (M.sash_windows, cells.panes(4)), a, b, 12.7, n=16, trim=.45, trim_d=.18)
        bar_window(B, w, c - 3.55, c + 3.55, 6.3, 7.6, -.72, 8)
        B.tint = W2
        w.slab(c - .42, c + .42, 11.1, 12.3, .1, .5, S_, "FLRTB")
        w.slab(a, b, 5.0, 5.4, 0, .35, S_, "FTB")
        w.slab(c - 3.9, c + 3.9, 6.05, 6.3, 0, .3, S_, "FLRTB")
    for a, b in ((edges[0], edges[1]), (edges[4], edges[5])):
        c = (a + b) / 2 + (.5 if a > 0 else -.0)
        B.tint = W
        w.punched([(c - 2.2, c + 2.2)], [(0, 4.6)], S_, 1.0, lambda *_: (M.sash_windows, cells.door(3)), u0=a, u1=b, z0=-4, z1=5.4)
        w.rect(a, b, 5.4, 5.9, S_)
        w.arch(c - 1.5, c + 1.5, 5.9, 6.3, S_, .5, (M.sash_windows, cells.panes(2)), a, b, 8.4, n=10, trim=.25)
        w.punched(bays(4.6, 3, .95), [(9.4, 11.4)], S_, .45, lambda *_: (M.sash_windows, cells.panes(.5)), u0=0, u1=0) if False else None
        us = [(c - 2.05 + 1.5 * k, c - .95 + 1.5 * k) for k in range(3)]
        w.punched(us, [(9.3, 11.3)], S_, .45, lambda *_: (M.sash_windows, cells.panes(.6)), u0=a, u1=b, z0=8.4, z1=12.7, sill=.14)
        B.tint = W2
        w.slab(a, b, 5.0, 5.4, 0, .35, S_, "FTB")
        w.slab(a, b, 8.45, 8.7, 0, .15, S_, "FTB")
    # paired columns on pedestals
    for e in (edges[0] + 1.0, edges[1], edges[2], edges[3], edges[4], edges[5] - 1.0):
        B.tint = W2
        w.slab(e - 1.42, e + 1.42, -4, 3.1, 0, .95, S_, "FLRT")
        w.slab(e - 1.52, e + 1.52, 2.75, 3.12, 0, 1.05, S_, "FLRTB")
        B.tint = W
        for s in (-.72, .72):
            x, y, _ = w.P(e + s, 0, .42)
            B.column(x, y, 3.1, 9.6, .5, S_, 14, "doric")
        w.slab(e - 1.42, e + 1.42, 12.7, 13.1, 0, 1.0, S_, "FLRTB")
    ring = [(PX0, YF), (PX0, PY), (PX1, PY), (PX1, YF)]
    B.tint = W
    B.band(ring, [(0, 12.7), (.05, 12.7), (.05, 13.2)], S_, False)
    cornice(B, ring, 14.6, 1.0, False)
    w.repeat(.2, w.L - .2, 52, .4, 13.45, 13.8, .1, .62, S_, "FLRB")
    B.band(ring, [(0, 14.6), (0, 16.2), (.18, 16.25), (.18, 16.55), (-.5, 16.55)], S_, False)
    B.tint = W2
    for k in range(5):  # panels of the parapet
        a, b = edges[k] + .8, edges[k + 1] - .8
        w.slab(a, b, 15.0, 15.9, 0, .06, S_, "FLRTB")
    for a, b in ((ring[0], ring[1]), (ring[2], ring[3])):
        v = Wall(B, a, b)
        B.tint = W
        v.punched([(2.4, 6.4)], [(0, 4.6)], S_, .6, lambda *_: (M.sash_windows, cells.door(3)), z0=-4, z1=5.4)
        v.arch(2.6, 6.2, 5.9, 8.2, S_, .5, (M.sash_windows, cells.panes(2)), 0, v.L, 12.7, n=10, trim=.3)
        v.rect(0, v.L, 5.4, 5.9, S_)
        pilaster(B, v, v.L - 1.0 if a == ring[0] else 1.0, 1.3, 0, 12.7, .25, S_, W)
    B.tint = col("#7d7c76")
    B.flat([rect_ring(PX0, PY, PX1, YF - .02)], 14.9, M.roof)
    B.tint = W3
    B.band([(PX1 - .5, YF), (PX1 - .5, PY + .5), (PX0 + .5, PY + .5), (PX0 + .5, YF)], [(0, 14.9), (0, 16.55)], S_, False)


def roofs(B, far=False):
    C = M.roof if not far else far_mat()
    F = M.smooth if not far else far_mat()
    ring = rect_ring(X0, YF, X1, YB)
    B.tint = col("#7d7c76")
    B.flat([ring], 14.3, C)
    B.tint = W3
    if not far:
        B.band(ring[::-1], [(0, 14.3), (0, 15.2)], F)
        B.band(ring, [(0, 15.2), (-.5, 15.2)], F)
    # nave: low gable with a glass ridge
    ya, yr0, yr1, yb = -11.5, -5.2, .3, 7.5
    B.tint = col("#77736c")
    gab = [(ya, 14.3), (ya, 15.3), (yr0, 18.2), (yr1, 18.2), (yb, 15.3), (yb, 14.3)]
    for (p, a), (q, b) in zip(gab, gab[1:]):
        B.quad((X0 + .6, p, a), (X1 - .6, p, a), (X1 - .6, q, b), (X0 + .6, q, b), C)
    for x, s in ((X0 + .6, -1), (X1 - .6, 1)):
        P = [(x, y, z) for y, z in gab]
        B.poly(P[::-1] if s < 0 else P, F) if False else B.poly(P if s < 0 else P[::-1], F)
    for a, b, h in ((-101 + .8, -74.5, 19.0), (-74, -48.5, 20.0), (-47.5, -13.2, 19.2), (-12.8, 14, 20.1), (14.4, 48, 19.2), (48.6, 74.8, 20.0), (75.4, 100.8, 19.0)):
        r = rect_ring(a, yr0 + .1, b, yr1 - .1)
        n = max(1, round((b - a) / 3))
        for i in range(4):
            w = Wall(B, r[i], r[(i + 1) % 4])
            if far or i % 2:
                B.tint = W3
                w.rect(0, w.L, 18.2, h, F)
                continue
            for k in range(n):
                B.tint = (.8, .85, .85)
                w.rect(w.L * k / n + .1, w.L * (k + 1) / n - .1, 18.25, h - .25, M.sash_windows, .02, Cells.uv(k % 14, k % 14 + 2, 5, 6, 16, 8))
            B.tint = W3
            w.rect(0, w.L, 18.2, h, F, 0)
        B.tint = col("#6e6b66")
        r2 = rect_ring(a - .4, yr0 - .3, b + .4, yr1 + .3)
        B.flat([r2], h + .15, C)
        if not far:
            B.walls(r2, h - .1, h + .15, F)
            B.flat([r2], h - .1, F, up=False)


def sign(B):
    """PORT OF SAN FRANCISCO on a steel frame, read from the bay"""
    red = plain("ferry_building_sign_glow", "#e8e6df", .5, 0, "#fff0dc", 1.2)
    H = 2.15
    for txt, x_left, x_right in (("PORT OF", 31.0, 14.4), ("SAN FRANCISCO", -13.2, -47.8)):
        w = Wall(B, (x_left, 5.2), (x_right, 5.2))
        B.tint = (1, 1, 1)
        letters(B, w, txt, 0, 19.8, H, -.12, .12, red, M.metal, width=w.L)
        B.tint = DK
        n = round(w.L / 2.6)
        for z in (19.9, 21.0, 21.9):
            w.slab(0, w.L, z - .05, z + .05, -.3, -.2, M.metal, "FTB")
            Wall(B, w.b, w.a).rect(0, w.L, z - .05, z + .05, M.metal, .3)
        for i in range(n + 1):
            x, y, _ = w.P(w.L * i / n, 0, -.3)
            beam(B, (x, y, 15), (x, y, 22), .12, .12, M.metal, chamfer=0)
            beam(B, (x, y - 2.0, 15.5), (x, y, 21.2), .1, .1, M.metal, chamfer=0)


NUM = [3, 1, 2, 3, 3, 1, 2, 3, 4, 3, 1, 2]


def clock(B, w, z=35.4):
    c = w.L / 2
    R = 3.35
    dial = plain("ferry_building_clock_glow", "#e9e6da", .35, 0, "#ffedc8", .9)
    n = 40
    P = lambda a, r, d: w.P(c + r * math.sin(a), z + r * math.cos(a), d)
    B.tint = (1, 1, 1)
    B.poly([P(-2 * math.pi * i / n, R, .12) for i in range(n)], dial)
    prof = [(R + 1.0, 0), (R + 1.0, .3), (R + .8, .42), (R + .25, .42), (R + .1, .3), (R, .3), (R, .12)]
    B.tint = W2
    for i in range(n):
        a, b = -2 * math.pi * i / n, -2 * math.pi * (i + 1) / n
        for (r0, d0), (r1, d1) in zip(prof, prof[1:]):
            B.quad(P(a, r0, d0), P(b, r0, d0), P(b, r1, d1), P(a, r1, d1), M.smooth, [(r0 * a, d0), (r0 * b, d0), (r0 * b, d0 + .5), (r0 * a, d0 + .5)])
    B.tint = col("#1c1d1c")
    bar = lambda a, r0, r1, wd, d: B.quad(*[w.P(c + r * math.sin(a) + s * wd / 2 * math.cos(a), z + r * math.cos(a) - s * wd / 2 * math.sin(a), d) for r, s in ((r0, -1), (r0, 1), (r1, 1), (r1, -1))], BZ())
    for h in range(12):
        k = NUM[h]
        for j in range(k):
            a = 2 * math.pi * h / 12 + (j - (k - 1) / 2) * .085
            bar(a, R - 1.0, R - .28, .11, .17)
    for i in range(60):
        if i % 5:
            bar(2 * math.pi * i / 60, R - .18, R - .06, .05, .17)
    for i in range(n):  # inner ring
        a, b = -2 * math.pi * i / n, -2 * math.pi * (i + 1) / n
        B.quad(P(a, R - 1.12, .17), P(b, R - 1.12, .17), P(b, R - 1.2, .17), P(a, R - 1.2, .17), BZ())
    for a, r, wd, d in ((math.radians(305), 2.0, .28, .24), (math.radians(60), 2.95, .2, .3)):
        q = [(-.6, -.5), (-.6, .5), (r * .75, 1), (r, 0), (r * .75, -1)]
        B.poly([w.P(c + t * math.sin(a) + s * wd / 2 * math.cos(a), z + t * math.cos(a) - s * wd / 2 * math.sin(a), d) for t, s in q], BZ())


def tower(B, cells):
    S_ = M.smooth
    sq = lambda h: rect_ring(TX - h, TY - h, TX + h, TY + h)
    B.vary = 0
    R = sq(TH)
    for i in range(4):
        w = Wall(B, R[i], R[(i + 1) % 4])
        L = w.L
        B.tint = W
        c = L / 2
        z0 = 14.3
        # shaft, with three slit windows and corner strips
        us = [(1.55 + .55, 1.55 + 1.35), (c - .4, c + .4), (L - 1.55 - 1.35, L - 1.55 - .55)]
        def win(a, b):
            if (b == 0 and a != 1) or (b == 1 and a == 1):
                return (M.sash_windows, cells.panes(.5))
            return None
        w.punched(us, [(23.2, 25.6), (27.8, 29.8)], S_, .5, win, u0=1.35, u1=L - 1.35, z0=z0, z1=41.5, d=-.3)
        for a, b in ((0, 1.35), (L - 1.35, L)):
            w.slab(a, b, z0, 41.5, -.3, 0, S_, "FLR")
        w.slab(1.35, L - 1.35, 40.7, 41.5, -.3, 0, S_, "FB")
        B.tint = W2
        w.slab(c - .7, c + .7, 27.4, 27.75, -.3, 0, S_, "FLRTB")
        clock(B, Wall(B, w.P(0, 0, -.3)[:2], w.P(L, 0, -.3)[:2]))
        # attic with a row of small windows
        B.tint = W
        w.punched(bays(L, 5, 1.15, 2.6), [(42.6, 43.9)], S_, .4, lambda *_: (M.sash_windows, cells.panes(.6)), z0=41.5, z1=45.0)
        # belfry: solid corners, six columns before a dark room
        for a, b in ((0, 2.2), (L - 2.2, L)):
            w.slab(a, b, 46.9, 52.2, -2.2, -.2, S_, "FLR")
            B.tint = W2
            w.slab(a + .5, b - .5, 47.6, 51.4, -.2, -.12, S_, "FLRTB")
            B.tint = W
        for k in range(6):
            x, y, _ = w.P(2.2 + (L - 4.4) * (k + .5) / 6, 0, -.85)
            B.column(x, y, 46.9, 5.3, .36, S_, 10, "doric")
        w.repeat(.2, L - .2, 18, .36, 53.6, 54.0, .1, .7, S_, "FLRB")
        w.repeat(.2, L - .2, 18, .32, 45.1, 45.45, .1, .5, S_, "FLRB")
        w.slab(2.2, L - 2.2, 46.9, 47.5, -.55, -.4, S_, "FT")
        w.rect(1.9, L - 1.9, 46.9, 52.2, M.sash_windows, -3.0, cells.door(7))
    B.tint = W2
    B.band(R, [(0, 41.4), (.25, 41.5), (.25, 41.8), (0, 41.9)], S_)
    B.tint = W
    cornice(B, R, 46.3, .95)
    B.band(R, [(0, 46.3), (0, 46.9)], S_)
    B.flat([R, sq(TH - 3.0)], 46.9, S_)
    B.flat([R, sq(TH - 3.0)], 52.2, S_, up=False)
    B.band(R, [(0, 52.2), (0, 53.4)], S_)
    cornice(B, R, 54.8, 1.0)
    B.band(R, [(0, 54.8), (0, 55.9)], S_)
    B.flat([R], 55.9, S_)
    # second stage
    r2 = 4.45
    B.band(sq(5.4), [(0, 55.9), (0, 57.4), (-.4, 57.5)], S_)
    B.band(sq(r2), [(.5, 57.5), (0, 57.6), (0, 58.6)], S_)
    B.flat([sq(5.4)], 57.5, S_)
    for i in range(4):
        w = Wall(B, sq(r2)[i], sq(r2)[(i + 1) % 4])
        for a, b in ((0, 1.6), (w.L - 1.6, w.L)):
            w.slab(a, b, 58.6, 62.4, -1.6, 0, S_, "FLR")
        for k in range(4):
            x, y, _ = w.P(1.6 + (w.L - 3.2) * (k + .5) / 4, 0, -.45)
            B.column(x, y, 58.6, 3.8, .27, S_, 8, "doric")
        w.rect(1.4, w.L - 1.4, 58.6, 62.4, M.sash_windows, -1.8, cells.door(7))
        w.repeat(.1, w.L - .1, 12, .28, 63.1, 63.4, .05, .5, S_, "FLRB")
        for s in (.7, w.L - .7):  # urns on the ledge
            x, y, _ = w.P(s, 0, .35)
            B.lathe([(.32, 0), (.32, .25), (.14, .35), (.36, .8), (.3, 1.1), (.08, 1.25), (.05, 1.6)], S_, 8, (x, y, 55.9 + 1.55))
    B.flat([sq(r2)], 58.6, S_)
    B.flat([sq(r2)], 62.4, S_, up=False)
    B.band(sq(r2), [(0, 62.4), (0, 63.0)], S_)
    cornice(B, sq(r2), 64.4, .85)
    B.band(sq(r2), [(-.1, 64.4), (-.1, 65.3)], S_)
    B.flat([sq(r2 - .1)], 65.3, S_)
    for sx in (-1, 1):
        for sy in (-1, 1):
            B.lathe([(.3, 0), (.3, .25), (.13, .32), (.33, .7), (.26, 1.0), (.05, 1.25)], S_, 8, (TX + sx * (r2 - .5), TY + sy * (r2 - .5), 65.3))
    # round temple, dome, flagpole
    o = (TX, TY, 0)
    B.lathe([(3.6, 65.3), (3.6, 66.0), (3.3, 66.1), (3.3, 66.5), (2.2, 66.5)], S_, 28, o)
    B.tint = (.4, .4, .4)
    B.lathe([(2.05, 66.5), (2.05, 69.3)], S_, 20, o)
    B.tint = W
    for k in range(10):
        a = 2 * math.pi * (k + .5) / 10
        B.column(TX + 2.9 * math.cos(a), TY + 2.9 * math.sin(a), 66.5, 2.8, .2, S_, 8, "doric")
    B.lathe([(2.0, 69.3), (3.15, 69.3), (3.15, 69.8), (3.6, 70.0), (3.6, 70.35), (3.1, 70.45), (3.1, 70.7), (1.6, 70.75), (1.6, 71.0)], S_, 28, o)
    B.tint = (.45, .45, .45)
    B.lathe([(1.1, 70.9), (1.1, 71.9)], S_, 14, o)
    B.tint = W
    for k in range(8):
        a = 2 * math.pi * k / 8
        B.cyl((TX + 1.4 * math.cos(a), TY + 1.4 * math.sin(a), 70.9), (TX + 1.4 * math.cos(a), TY + 1.4 * math.sin(a), 71.9), .13, mat=S_, seg=6)
    B.lathe([(1.0, 71.9), (1.75, 71.9), (1.75, 72.15)] + [(1.65 * math.cos(t), 72.15 + 1.3 * math.sin(t)) for t in np.linspace(0, 1.45, 7)] + [(.12, 73.6)], S_, 20, o)
    B.tint = col("#d8d8d4")
    B.cyl((TX, TY, 73.4), (TX, TY, 82.5), .1, .05, M.metal, 6)
    B.sphere((TX, TY, 82.6), .16, M.metal, 8, 6)


def build(B):
    cells = Cells(1898, .5)
    ya, yb = YF, YB
    wing_front(B, cells, (X0, YF), (PX0, YF), 17)
    wing_front(B, cells, (PX1, YF), (X1, YF), 17)
    side(B, cells, (X1, YF), (X1, YB))
    side(B, cells, (X0, YB), (X0, YF))
    back(B, cells)
    portico(B, cells)
    # cornice and parapet of the wings
    path = [(PX1, YF), (X1, YF), (X1, YB), (X0, YB), (X0, YF), (PX0, YF)]
    B.tint = W
    B.band(path, [(0, 12.4), (0, 12.8)], M.smooth, False)
    cornice(B, path, 13.95, .85, False)
    B.band(path, [(0, 13.95), (0, 15.2)], M.smooth, False)
    for a, b in ((path[0], path[1]), (path[4], path[5])):
        w = Wall(B, a, b)
        w.repeat(.2, w.L - .2, 90, .34, 13.0, 13.3, .1, .5, M.smooth, "FLRB")
        for k in range(18):
            u = w.L * k / 17
            w.slab(max(0, u - .4), min(w.L, u + .4), 13.95, 15.35, 0, .12, M.smooth, "FLRT")
    roofs(B)
    tower(B, cells)
    sign(B)
    # flagpoles on the wings, plant on the portico roof
    B.tint = col("#d8d8d4")
    for x in (-95.5, -69.7, -48, -26.4, 27.2, 53, 75, 96.5):
        B.cyl((x, YF + 1.6, 14.3), (x, YF + 1.6, 23.4), .07, .04, M.metal, 6)
    for x in (-17, 17.8):
        B.cyl((x, PY + 1.4, 14.9), (x, PY + 1.4, 24.4), .07, .04, M.metal, 6)


def far(B):
    C = far_mat()
    path = rect_ring(X0, YF, X1, YB)
    B.band(path, [(0, -4), (0, 13), (.7, 13.4), (.7, 13.95), (0, 14.0), (0, 15.2)], C)
    p2 = [(PX0, YF), (PX0, PY), (PX1, PY), (PX1, YF)]
    B.band(p2, [(0, -4), (0, 13.3), (.9, 13.8), (.9, 14.6), (0, 14.7), (0, 16.5)], C, False)
    B.flat([p2[::-1] if False else [p2[1], p2[2], p2[3], p2[0]]], 16.3, C)
    roofs(B, True)
    sq = lambda h: rect_ring(TX - h, TY - h, TX + h, TY + h)
    B.band(sq(TH), [(0, 14.3), (0, 45.2), (.9, 45.6), (.9, 46.3), (0, 46.4), (-.3, 46.9), (-.3, 52.2), (0, 52.4), (0, 53.4), (.95, 54), (.95, 54.8), (0, 55), (0, 55.9)], C)
    B.flat([sq(TH)], 55.9, C)
    B.band(sq(4.45), [(.95, 55.9), (.95, 57.4), (0, 57.5), (0, 62.8), (.8, 63.4), (.8, 64.4), (0, 64.5), (0, 65.3)], C)
    B.flat([sq(5.4)], 57.4, C)
    B.flat([sq(4.45)], 65.3, C)
    B.lathe([(3.3, 65.3), (3.1, 69.3), (3.6, 70), (3.6, 70.4), (1.7, 70.7), (1.7, 72.1), (1.2, 73), (.1, 73.6)], C, 10, (TX, TY, 0))
    B.cyl((TX, TY, 73.4), (TX, TY, 82.5), .12, .06, C, 3)


V = [(0, 8, 230, (0, 0, 24), 46), (22, 5, 85, (0, -20, 28), 62), (170, 14, 230, (0, 0, 20), 46), (15, -4, 40, (0, -14, 46), 55), (-40, 3, 30, (-40, -19, 7), 55), (0, 8, 230, (0, 0, 24), 46)]
if __name__ == "__main__":
    reset()
    publish(S, build, far, V, night=(5,), footprint=[(X0, YF), (PX0, YF), (PX0, PY), (PX1, PY), (PX1, YF), (X1, YF), (X1, YB), (X0, YB)], extrude=1.8, reach=5.0, far_size=1536)
