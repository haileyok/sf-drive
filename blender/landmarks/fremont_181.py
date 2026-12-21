"""181 Fremont, 2018, 56 floors, roof 214 m, spire 249 m.   blender -b -P blender/landmarks/fremont_181.py -- [--sheet]

From the lidar: four corner columns that lean in (tables below), a rear wing that leans against the shaft up to 145 m, a plant storey with
V-braces at 145..152 m, belts at 80, 145, 152 and 214 m, one diagonal per face between the belts; floors 3.83 m below, 3.55 m above.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa

S = Site("181_fremont", 1817.0, 1287.0, 224.6, 4.3, "lidar 2023: corner columns fitted on both elevations; front = Fremont Street")
T = lambda *p: (lambda z: float(np.interp(z, *zip(*p))))
XL, XR = T((0, -15), (80, -14.9), (150, -13.4), (230, -13.4)), T((0, 23), (80, 22.5), (150, 21), (213, 18.6), (230, 18.1))
YF, YB = T((0, -20), (80, -20), (150, -18.2), (230, -18)), T((0, 10.4), (150, 10.4), (213, 7.9), (230, 7.4))
YW, XW = T((0, 20), (30, 20), (80, 17.5), (105, 15), (145, 10.4)), T((0, 7.6), (75, 7.2), (145, 4))
FL_, FR_ = lambda z: (XL(z), YF(z)), lambda z: (XR(z), YF(z))
BR_, BL_ = lambda z: (XR(z), YB(z)), lambda z: (XL(z), YB(z))
W1, W2, W3 = lambda z: (XW(z), YB(z)), lambda z: (XW(z), YW(z)), lambda z: (XL(z), YW(z))
WH, GL = col("#cdd2d2"), (.72, .98, .92)
LOW = [10.2 + 3.88 * k for k in range(18)] + [80.0 + 3.83 * k for k in range(17)]
LOW = [z for z in LOW if z < 144] + [145.0]
HIGH = [152.3, 153.9] + [153.9 + 3.55 * k for k in range(1, 17)] + [214.3]


def at(f, g, s, z, d=0.0):
    a, b = V2(f(z)), V2(g(z))
    t = (b - a).normalized()
    p = a.lerp(b, s) + Vector((t.y, -t.x)) * d
    return (p.x, p.y, z)


def skin(B, f, g, zs, cells, rows, fold=.42, top=None):
    """accordion of glass between two corner lines"""
    w = math.dist(f(60), g(60)) if zs[0] < 100 else math.dist(f(180), g(180))
    n = max(2, 2 * round(w / 3.1))
    A = M.alu
    run = 0
    for k, (z0, z1) in enumerate(zip(zs, zs[1:])):
        row, c0 = rows[k]
        for i in range(n):
            s0, s1 = i / n, (i + 1) / n
            d0, d1 = (0, -fold) if i % 2 == 0 else (-fold, 0)
            t0 = top(s0) if top else 1e9
            zb = min(z0 + .62, z1)
            B.tint = WH
            B.vary = .02
            a = [at(f, g, s0, z0, d0), at(f, g, s1, z0, d1), at(f, g, s1, zb, d1), at(f, g, s0, zb, d0)]
            B.quad(*a, A, [(run, z0), (run + 1.5, z0), (run + 1.5, zb), (run, zb)])
            B.tint = tuple(min(1, c * (1.0 if i % 2 else .93)) for c in GL)
            B.vary = .05
            a = [at(f, g, s0, zb, d0), at(f, g, s1, zb, d1), at(f, g, s1, z1, d1), at(f, g, s0, z1, d0)]
            B.quad(*a, M.tower_windows, cells.office(row, (c0 + i) % 16, 1.0))
            run += 1.5
        B.vary = 0
    B.tint = WH  # vertical fins on the outer folds
    for i in range(2, n, 2):
        for z0, z1 in zip(zs[::6] + ([zs[-1]] if (len(zs) - 1) % 6 else []), (zs[::6] + ([zs[-1]] if (len(zs) - 1) % 6 else []))[1:]):
            e = .055 / w
            P = [at(f, g, i / n - e, z0, -.02), at(f, g, i / n, z0, .2), at(f, g, i / n + e, z0, -.02), at(f, g, i / n - e, z1, -.02), at(f, g, i / n, z1, .2), at(f, g, i / n + e, z1, -.02)]
            B.quad(P[0], P[1], P[4], P[3], A)
            B.quad(P[1], P[2], P[5], P[4], A)


def brace(B, f, g, s0, z0, s1, z1, w=1.15, h=.75, mat=None):
    beam(B, at(f, g, s0, z0, .12), at(f, g, s1, z1, .12), w, h, mat or M.alu, chamfer=.0 if mat else .12)


def corner(B, c, zs, r=1.05, mat=None):
    for a, b in zip(zs, zs[1:]):
        p, q = c(a), c(b)
        beam(B, (*p, a), (*q, b), 2 * r, 2 * r, mat or M.alu, chamfer=0 if mat else .3)


def frame(B, mat=None):
    B.tint = WH
    corner(B, FL_, (-4, 80, 150, 230), 1.1, mat)
    corner(B, FR_, (-4, 80, 150, 213, 216), 1.0, mat)
    corner(B, BR_, (-4, 150, 213, 225), 1.0, mat)
    corner(B, W3, (-4, 30, 80, 105, 145), 1.0, mat)
    corner(B, BL_, (144, 150, 213, 216), 1.0, mat)
    corner(B, W2, (-4, 30, 75, 105, 145), .6, mat)
    F, E, N, W = (FL_, FR_), (FR_, BR_), (BR_, BL_), (BL_, FL_)
    b = lambda *a, **k: brace(B, *a, mat=mat, **k)
    for f, g in (F, E, N, W):
        for z, h in ((145, 1.3), (152.3, 1.3), (214.2, 1.1)):
            b(f, g, 0, z, 1, z, w=h * .7, h=h)
        b(f, g, 0, 152, .5, 145.4, w=.9)
        b(f, g, 1, 152, .5, 145.4, w=.9)
    for f, g in (F, E, (W3, FL_)):
        b(f, g, 0, 80, 1, 80, w=.8, h=1.1)
    b(*F, 0, 228, 1, 153)
    b(*F, 1, 145, 0, 81)
    b(*F, 0, 79, 1, 6)
    b(*E, 1, 214, 0, 153)
    b(*E, 0, 145, 1, 81)
    b(*E, 1, 79, 0, 6)
    b(*N, 0, 222, 1, 153)
    b(BR_, W1, 1, 144, 0, 81)
    b(BR_, W1, 0, 79, 1, 12)
    b(W2, W3, 1, 80, 0, 14)
    b(W3, FL_, 1, 228, 0, 153) if False else b(BL_, FL_, 1, 228, 0, 153)
    b(W3, FL_, 0, 145, 1, 81)
    b(W3, FL_, 1, 79, 0, 12)


def crown(B, mat=None):
    """raked parapets from the two high corners down to the low ones, plant room, spire"""
    A = mat or M.alu
    z0 = 214.3
    for f, g, h0, h1 in ((FL_, FR_, 229.5, 215.5), (BL_, FL_, 215.5, 229.5), (FR_, BR_, 215.5, 224.5), (BR_, BL_, 224.5, 215.5)):
        n = 12 if not mat else 1
        for i in range(n):
            s0, s1 = i / n, (i + 1) / n
            t0, t1 = h0 + (h1 - h0) * s0, h0 + (h1 - h0) * s1
            for d, fl in ((-.25, 0), (-.45, 1)):
                P = [at(f, g, s0, z0, d), at(f, g, s1, z0, d), at(f, g, s1, t1, d), at(f, g, s0, t0, d)]
                U = [(s0 * 20, 0), (s1 * 20, 0), (s1 * 20, t1 - z0), (s0 * 20, t0 - z0)]
                B.tint = (.55, .72, .7)
                if mat or fl:
                    B.quad(*(P[::-1] if fl else P), A, U[::-1] if fl else U)
                else:
                    B.quad(*P, M.tower_windows, Cells.uv(i, i + 1, 13, 14, 16, 16))
        B.tint = WH
        beam(B, at(f, g, 0, h0, -.1), at(f, g, 1, h1, -.1), .55, .6, A, chamfer=0)
        if not mat:
            for i in range(1, 12):
                s = i / 12
                p = at(f, g, s, z0, -.1)
                q = at(f, g, s, h0 + (h1 - h0) * s, -.1)
                beam(B, p, q, .12, .3, A, chamfer=0)
    B.tint = col("#8b8d8c")
    ring = [FL_(214), FR_(214), BR_(214), BL_(214)]
    B.flat([ring], 214.6, M.roof if not mat else A)
    B.tint = col("#a2a7a8")
    B.box((2.5, -5, 219.6), (19, 13, 10), M.metal if not mat else A, faces="xXyYZ")
    if not mat:
        B.box((3, -4, 225.4), (9, 6, 2), M.metal, faces="xXyYZ")
        for x in (-5, 1, 7):
            B.lathe([(1.6, 0), (1.6, 1.1), (1.3, 1.1)], M.metal, 12, (x + 1.5, -8, 224.6))
    B.tint = WH
    x, y = FL_(230)
    B.cyl((x, y, 229.4), (x, y, 249), .95, .12, A, 8 if not mat else 4, cap1=True)
    if not mat:
        red_light(B, x, y, 248.8, .16, .3)
        red_light(B, *BR_(225), 225, .15, .8)


def build(B):
    cells = Cells(181, .42)
    rl, rh = [cells.floor() for _ in LOW], [cells.floor() for _ in HIGH]
    for f, g in ((FL_, FR_), (FR_, BR_), (BR_, W1), (W1, W2), (W2, W3), (W3, FL_)):
        skin(B, f, g, LOW, cells, rl)
    for f, g in ((FL_, FR_), (FR_, BR_), (BR_, BL_), (BL_, FL_)):
        skin(B, f, g, HIGH, cells, rh)
        # plant storey, set back
        a, b = at(f, g, 0, 145, -1.6), at(f, g, 1, 145, -1.6)
        w = Wall(B, a, b)
        for i in range(8):
            B.tint = (.5, .5, .5)
            w.rect(w.L * i / 8, w.L * (i + 1) / 8, 145, 152.4, M.sash_windows, 0, cells.door(5))
    B.tint = col("#5e605f")
    B.flat([[FL_(145), FR_(145), BR_(145), BL_(145)]], 145.35, M.metal)
    B.flat([[FL_(152), FR_(152), BR_(152), BL_(152)]], 152.0, M.metal, up=False)
    frame(B)
    crown(B)
    lobby(B, cells)


def lobby(B, cells):
    for f, g, nb in ((FL_, FR_, 8), (FR_, BR_, 6), (BR_, W1, 3), (W1, W2, 2), (W2, W3, 5), (W3, FL_, 8)):
        w = Wall(B, at(f, g, 0, 0, -.9), at(f, g, 1, 0, -.9))
        for i in range(nb):
            u0, u1 = w.L * i / nb, w.L * (i + 1) / nb
            B.tint = (.8, .95, .92)
            door = f is FL_ and i in (3, 4)
            w.rect(u0, u1, 0, 3.8, M.sash_windows, 0, cells.door(4 if door else 3))
            w.rect(u0, u1, 4.1, 9.8, M.sash_windows, 0, cells.hall(2, c=(i * 2) % 16))
            B.tint = WH
            w.rect(u0, u1, 3.8, 4.1, M.alu, .03)
            w.slab(u0 - .09, u0 + .09, 0, 9.8, 0, .3, M.alu, "FLR")
        B.tint = col("#8d8a84")
        w.rect(0, w.L, -5, 0, M.granite)
        B.tint = WH
        a, b = at(f, g, 0, 9.8, 0), at(f, g, 1, 9.8, 0)
        v = Wall(B, a, b)
        v.slab(-.3, v.L + .3, 9.6, 10.3, -1, .25, M.alu, "FTB")
    # the inner corner has no column: the two walls stop short of each other there
    p, q = at(BR_, W1, 1, 0, -.9), at(W1, W2, 0, 0, -.9)
    Wall(B, p, q).rect(0, (V2(q) - V2(p)).length, -5, 9.8, M.granite)
    B.tint = WH
    w = Wall(B, FL_(0), FR_(0))
    w.slab(12.5, 24.5, 4.6, 4.85, -.9, 3.2, M.alu, "FLRTB")
    lamp = plain("181_fremont_lamp_glow", "#fff4e4", .4, 0, "#ffe9cc", 3.0)
    for u in (14, 17, 20, 23):
        w.rect(u - .15, u + .15, 4.7, 4.8, lamp, 3.22)


def far(B):
    C = far_mat()
    for f, g, zs in ((FL_, FR_, (-4, 80, 145)), (FR_, BR_, (-4, 80, 145)), (BR_, W1, (-4, 75, 145)), (W1, W2, (-4, 30, 75, 105, 145)), (W2, W3, (-4, 30, 75, 105, 145)), (W3, FL_, (-4, 30, 80, 105, 145)),
                     (FL_, FR_, (145, 152, 214)), (FR_, BR_, (145, 152, 214)), (BR_, BL_, (145, 152, 214)), (BL_, FL_, (145, 152, 214))):
        for a, b in zip(zs, zs[1:]):
            B.quad(at(f, g, 0, a), at(f, g, 1, a), at(f, g, 1, b), at(f, g, 0, b), C)
    crown(B, C)
    for c, zs in ((FL_, (-4, 80, 150, 230)), (FR_, (-4, 80, 150, 215)), (BR_, (-4, 150, 225)), (W3, (-4, 80, 145)), (BL_, (145, 215))):
        corner(B, c, zs, 1.0, C)


V = [(-35, 5, 420, (0, 0, 118), 36), (20, 4, 60, (4, -20, 12), 70), (-40, 18, 130, (0, 0, 210), 42), (150, 8, 420, (0, 0, 118), 36), (-20, 6, 45, (0, -20, 70), 50), (-35, 5, 420, (0, 0, 118), 36)]
if __name__ == "__main__":
    reset()
    publish(S, build, far, V, night=(5,), footprint=[FL_(0), FR_(0), BR_(0), W1(0), W2(0), W3(0)], extrude=1.8, reach=5.0)
