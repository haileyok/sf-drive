"""Millennium Tower (301 Mission), 2009, 58 floors, 197 m.   blender -b -P blender/landmarks/millennium.py -- [--sheet]

From the lidar: two slabs slipped past each other (ring below), roof 184.5 m, two glass sails above it that fall from the corners to the
middle; floors 3.3 m; bright fins 1 m apart on the two slipped faces and on the long sides next to the corners.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa
from classic import Lobby, built, glass_wall, look

S = Site("millennium_tower", 1740.0, 1357.0, 315.3, 4.1, "lidar 2023: outline of the roof edges; front = Mission Street")
# (x, y) counter-clockwise from the front left; kind of the wall that starts there: f fins, g glass, r return
RING = [((-14.2, -22), "g"), ((-3, -22), "r"), ((-2, -23), "f"), ((14.2, -23), "f"), ((14, -11.7), "r"), ((16, -10.8), "g"), ((15.7, 9.7), "r"), ((14, 10.5), "g"), ((14, 20.9), "g"),
        ((2.4, 20.9), "r"), ((2.4, 21.7), "f"), ((-14.3, 21.7), "f"), ((-14.3, 10.5), "r"), ((-16, 9.5), "g"), ((-16, -11), "r"), ((-14.2, -11.8), "g")]
Z0, FL, NF, ZR = 12.6, 3.3, 52, 184.5
WH, GL, GL2, SP = col("#c6cdd3"), (.72, .92, 1.0), (.62, .84, 1.0), col("#7d93a6")
SAILS = [((14, -22.6), (-14, 10), -1), ((-14, 21.4), (14, -10.8), -1)]


def build(B):
    cells = Cells(301, .5)
    n = len(RING)
    run = 0
    for i in range(n):
        (a, k), (b, _) = RING[i], RING[(i + 1) % n]
        w = Wall(B, a, b, uo=run)
        m = max(1, round(w.L / (1.05 if k == "f" else 1.5)))
        for f in range(NF):
            z = Z0 + f * FL
            zt = z + FL if f < NF - 1 else ZR
            B.tint = SP
            w.rect(0, w.L, z, z + .72, M.alu)
            B.tint = WH
            if k != "f":
                w.slab(0, w.L, z - .06, z + .09, 0, .16, M.alu, "FTB")
            B.vary = .06
            B.tint = GL if (i + f // 9) % 2 else GL2
            G = [cells.home(w.L / m / 1.5, .3 if f < NF - 3 else .5) for _ in range(m // 3 + 1)]
            for j in range(m):
                w.rect(w.L * j / m, w.L * (j + 1) / m, z + .72, zt, M.tower_windows, 0, G[j // 3] if j % 3 == 0 else [(p[0] + (j % 3) * w.L / m / 24, p[1]) for p in G[j // 3]])
            B.vary = 0
        B.tint = WH
        for j in range(m + 1 if k == "f" else m):
            u = w.L * j / m
            if k == "f":
                w.slab(u - .05, u + .05, Z0, ZR + .9, 0, .42, M.alu, "FLR")
            else:
                w.slab(u - .035, u + .035, Z0, ZR, 0, .1, M.alu, "FLR")
        run += w.L
    ring = [p for p, _ in RING]
    base(B, cells, ring)
    top(B, ring)


HALL = Lobby("millennium_rooms_windows", (9.4, 5.1, 9), ("club",), .62, .7)


def base(B, cells, ring):
    """two louvred storeys over a stone and glass ground floor; low block on the left (lobby and garage)"""
    n = len(ring)
    for i in range(n):
        w = Wall(B, ring[i], ring[(i + 1) % n])
        if w.L < 3:
            B.tint = col("#9c9a94")
            w.rect(0, w.L, -5, Z0, M.stone)
            continue
        m = max(1, round(w.L / 5.4))
        f0 = .36 if i in (0, 2, 5) else 0  # the pavements of Mission and Fremont Street lie higher than the yards behind
        for j in range(m):
            if f0:
                B.tint = col("#a9a59c")
                w.slab(w.L * j / m + .5, w.L * (j + 1) / m - .5, -5, f0, -.4, -.02, M.stone, "FT")
            u0, u1 = w.L * j / m, w.L * (j + 1) / m
            B.tint = (.9, .95, 1)
            glass_wall(B, w, HALL, u0 + .5, u1 - .5, f0, 5.0, 3, M.metal, col("#8f9296"), doors=(1,) if i == 2 and j == 1 or i != 2 and j == m // 2 else (), rails=(3.1,), key=i, d=-.35, L=w.L, off=0, dh=2.6, bar=.07)
            B.tint = (.6, .62, .64)
            w.rect(u0 + .5, u1 - .5, 5.9, 11.9, M.sash_windows, -.2, cells.door(5))
        B.tint = col("#a9a59c")
        B.vary = .03
        for j in range(m + 1):
            u = w.L * j / m
            w.slab(max(0, u - .5), min(w.L, u + .5), -5, Z0, -.4, 0, M.stone, "FLR")
        for z0, z1 in ((5.0, 5.9), (11.9, Z0)):
            for j in range(m):
                w.slab(w.L * j / m + .5, w.L * (j + 1) / m - .5, z0, z1, -.4, -.03, M.stone, "FTB")
        B.vary = 0
        B.tint = WH
        w.slab(0, w.L, Z0 - .12, Z0 + .08, 0, .3, M.alu, "FTB")
    # low block (lobby link to the mid-rise), on the far side of the tower seen from Mission Street
    B.tint = col("#a9a59c")
    r = rect_ring(-21.5, -19, -16.02, 19.5)
    w = Wall(B, r[3], r[0])
    us = bays(w.L, 7, 4.2, .6)
    pane = lambda w, us, k: lambda i, j: (HALL.mat(), HALL.front(us[i], ((0, 4.4), (5.6, 9.2))[j], (k, j), (0, 5.6)[j], w.L))
    w.punched(us, [(0, 4.4), (5.6, 9.2)], M.stone, .4, pane(w, us, "low"), z0=-5, z1=11.2)
    for a, b in ((r[0], r[1]), (r[2], r[3])):
        w = Wall(B, a, b)
        w.punched([(.7, w.L - .7)], [(0, 4.4), (5.6, 9.2)], M.stone, .4, pane(w, [(.7, w.L - .7)], a), z0=-5, z1=11.2)
    B.tint = col("#7f7d78")
    B.flat([r], 10.6, M.roof)
    B.band(r[::-1], [(0, 10.6), (0, 11.2)], M.smooth)
    B.band(r, [(0, 11.2), (-.3, 11.2)], M.smooth)


def top(B, ring, far=False):
    A = M.alu if not far else far_mat()
    B.tint = col("#8b8d8e")
    B.flat([ring], ZR - .9, M.roof if not far else A)
    B.tint = WH
    if not far:
        B.band(ring, [(0, ZR), (0, ZR + .25), (-.35, ZR + .25), (-.35, ZR - .9)], A)
    B.tint = col("#9aa0a4")
    B.box((0, -1.5, ZR + 3.2), (9.6, 20, 7), M.metal if not far else A, faces="xXyYZ")
    # sails: glass walls along the diagonals, high at the corner
    for (p, q, s) in SAILS:
        a, b = V2(p), V2(q)
        n = 14 if not far else 1
        L = (b - a).length
        t = (b - a) / L
        nr = Vector((t.y, -t.x))
        H = lambda u: 195.6 - (195.6 - 187.2) * u
        for i in range(n):
            u0, u1 = i / n, (i + 1) / n
            for d, fl in ((.15, 0), (-.15, 1)):
                P = [(*(a.lerp(b, u0) + nr * d), ZR - .9), (*(a.lerp(b, u1) + nr * d), ZR - .9), (*(a.lerp(b, u1) + nr * d), H(u1)), (*(a.lerp(b, u0) + nr * d), H(u0))]
                U = Cells.uv(i, i + 1, 14 + fl, 15 + fl, 16, 16)
                B.tint = GL2
                B.quad(*(P[::-1] if fl else P), M.tower_windows if not far else A, U[::-1] if fl else U)
            if not far:
                B.tint = WH
                c = a.lerp(b, u0)
                beam(B, (*c, ZR - .9), (*c, H(u0) + .3), .1, .6, A, chamfer=0)
        B.tint = WH
        beam(B, (*a, H(0)), (*b, H(1)), .5, .3, A, chamfer=0)
        # sloping roof from the sail down to the outer walls (standing seam)
        o = (14, -23) if p[1] < 0 else (-14.3, 21.7)
        o2 = (-2, -23) if p[1] < 0 else (2.4, 21.7)
        B.tint = col("#b4bac0")
        tri = [(*o2, ZR + .3), (*a, 194.6), (*b, 186.6)]
        B.poly(tri if (Vector(tri[1]) - Vector(tri[0])).cross(Vector(tri[2]) - Vector(tri[0])).z > 0 else tri[::-1], A if far else M.metal)
        # corner walls carry on up to the tip
        k = 1 if p[1] < 0 else -1
        B.tint = GL2
        f = [(*o2, ZR), (*o, ZR), (o[0], o[1], 195.2)]
        B.poly(f if k > 0 else f, A if far else M.alu)
        g = [(*o, ZR), (o[0], o[1] + k * 11.2, ZR), (o[0], o[1], 195.2)]
        B.poly(g, A if far else M.alu)
    if not far:
        for x, y in ((14, -22.8), (-14.1, 21.5)):
            red_light(B, x, y, 195.4, .15, .8)


def far(B):
    C = far_mat()
    ring = [p for p, _ in RING]
    B.band(ring, [(0, -4), (0, Z0), (0, ZR)], C)
    top(B, ring, True)
    r = rect_ring(-21.5, -19, -16.02, 19.5)
    B.walls(r, -4, 11.2, C)
    B.flat([r], 11.0, C)


V = [(35, 5, 380, (0, 0, 98), 36), (20, 4, 60, (4, -22, 12), 70), (60, 22, 120, (0, 0, 180), 42), (-60, 8, 380, (0, 0, 98), 36), (20, 6, 45, (0, -20, 70), 50), (35, 5, 380, (0, 0, 98), 36)]
EYES = [((6, -31, 1.7), (1, -22, 4.5), 74, 0), ((25, -4, 1.7), (14, 2, 5), 74, 0), ((6, -31, 1.7), (1, -22, 4.5), 74, 1)]
if __name__ == "__main__":
    reset()
    if flag("look"):
        k = flag("look")
        look(built(S, build, ao=not flag("fast")), "millennium_tower", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, night=(5,), footprint=[p for p, _ in RING], extrude=1.6, reach=4.0, to=800, far_size=2048)
