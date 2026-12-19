"""101 California, 1982, 48 floors, 184 m.   blender -b -P blender/landmarks/california_101.py -- [--sheet]

From the lidar: a cylinder of 29 m radius whose skin is a stair of 72 teeth lined up with the two street grids, a quarter cut out at the
south-east of the plaza side, three small set-backs at 137, 156 and 171 m, a square plant room turned by 45 degrees, a low triangular
building of 28 m with a court; the tower stands on granite piers 27 m high round a glass lobby.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa

S = Site("101_california", 1572.0, 1636.0, 350.0, 3.7, "lidar 2023: circle and notch fitted to the roof edge; front = plaza on California Street")
CX, CY = -10.2, 10.5
SOF, ROOF, FL = 26.6, 183.6, 3.83
LEV = [(SOF, 29.0), (137.7, 28.0), (156.8, 27.0), (172.2, 26.0), (ROOF, 0)]
NT = 71
A0, A1 = math.radians(-45.4), math.radians(276.4)
K = [(.7071, .7071), (-.7071, .7071)]  # the two directions of the facets
STONE, STONE2, GL = col("#b8aca0"), col("#aca093"), (.80, .86, .92)
NOTCH = (5.0, -5.0)


def teeth(R, k=0.0):
    """outline from the right end of the notch counter-clockwise round to its left end; k = distance outside of the glass"""
    P = []
    pt = lambda a: ((R + k) * math.cos(a), (R + k) * math.sin(a))
    for i in range(NT):
        a, b = pt(A0 + (A1 - A0) * i / NT), pt(A0 + (A1 - A0) * (i + 1) / NT)
        (pa, qa), (pb, qb) = [((x * K[0][0] + y * K[0][1]), (x * K[1][0] + y * K[1][1])) for x, y in (a, b)]
        am = A0 + (A1 - A0) * (i + .5) / NT
        # outer corner of the step from a to b
        p = pa if abs(pa) > abs(pb) else pb
        q = qa if abs(qa) > abs(qb) else qb
        c = (p * K[0][0] + q * K[1][0], p * K[0][1] + q * K[1][1])
        P += [(CX + a[0], CY + a[1]), (CX + c[0], CY + c[1])]
    e = pt(A1)
    return P + [(CX + e[0], CY + e[1])]


def outline(R, k=0.0):
    return teeth(R, k) + [NOTCH]


def build(B):
    cells = Cells(101, .42)
    nf = round((ROOF - SOF) / FL)
    zs = [SOF + (ROOF - SOF) * i / nf for i in range(nf + 1)]
    A = M.alu
    for (z0, R), (z1, _) in zip(LEV, LEV[1:]):
        P = outline(R)
        n = len(P)
        for f in range(nf):
            if not (z0 - 1 < zs[f] < z1 - 1):
                continue
            row, c0 = cells.floor()
            za, zb = max(zs[f], z0), zs[f + 1]
            for i in range(n):
                a, b = P[i], P[(i + 1) % n]
                w = Wall(B, a, b)
                m = 1 if i < 2 * NT else max(1, round(w.L / 2.3))
                B.tint = col("#8f979e") if i % 2 else col("#a7aeb3")
                w.rect(0, w.L, za, za + .82, A)
                B.vary = .05
                B.tint = GL
                for j in range(m):
                    w.rect(w.L * j / m, w.L * (j + 1) / m, za + .82, zb, M.tower_windows, 0, cells.office(row, (c0 + i // 2 + j) % 16, max(.2, w.L / m / 1.7)))
                B.vary = 0
        B.tint = STONE  # granite strip on every outer corner
        G = [M.granite]
        for i in range(1, 2 * NT, 2):
            c, a, b = V2(P[i]), V2(P[i - 1]), V2(P[(i + 1) % n])
            la, lb = (a - c).length, (b - c).length
            if min(la, lb) < .3:
                pass
            u, v = (a - c) / max(la, .01), (b - c) / max(lb, .01)
            wa, wb = min(.34, la), min(.34, lb)
            d = .07
            o = -(u + v) * d if min(la, lb) > .05 else Vector((0, 0))
            q0, q1, q2 = c + u * wa - v * d, c + o, c + v * wb - u * d
            B.quad((*q0, z0), (*q1, z0), (*q1, z1), (*q0, z1), M.granite)
            B.quad((*q1, z0), (*q2, z0), (*q2, z1), (*q1, z1), M.granite)
        for i in (n - 1, n - 2, 0):
            c = P[i]
            B.box((*c, (z0 + z1) / 2), (.5, .5, z1 - z0), M.granite, faces="xXyY")
        if z1 < ROOF:  # terrace
            R2 = [r for z, r in LEV if z == z1][0]
            Q = outline(R2)
            B.tint = STONE2
            for i in range(n):
                j = (i + 1) % n
                q = [P[i], P[j]] + ([Q[j]] if j != n - 1 else []) + ([Q[i]] if i != n - 1 else [])
                B.poly([(*p, z1) for p in q], M.granite)
    P = outline(26.0)
    B.tint = col("#86847f")
    B.flat([P], ROOF - .9, M.roof)
    B.tint = STONE2
    B.band(P[::-1], [(0, ROOF - .9), (0, ROOF)], M.granite)
    B.band(P, [(0, ROOF - .01), (0, ROOF + .3), (-.4, ROOF + .3), (-.4, ROOF - .9)], M.granite)
    # plant room, turned by 45 degrees
    r = [(-10.5, -4), (4.5, 10.5), (-10, 25), (-24.5, 10.5)]
    B.tint = col("#99a0a4")
    for i in range(4):
        w = Wall(B, r[i], r[(i + 1) % 4])
        w.rect(0, w.L, ROOF - .9, 188, M.metal)
        for j in range(7):
            w.rect(w.L * (j + .1) / 7, w.L * (j + .9) / 7, ROOF, 187.2, M.sash_windows, .05, cells.door(5))
    B.flat([r], 187.4, M.roof)
    B.band(r[::-1], [(0, 187.4), (0, 188)], M.metal)
    B.box((-23, 21, ROOF + .8), (7, 5, 3.2), M.metal, faces="xXyYZ")
    for a in (0, 90, 180, 270):
        red_light(B, CX + 24 * math.cos(math.radians(a)), CY + 24 * math.sin(math.radians(a)), ROOF - .5, .15, 1.6)
    legs(B, cells)
    podium(B, cells)
    atrium(B, cells)


def legs(B, cells):
    P = outline(29.0)
    B.tint = STONE2
    B.flat([P], SOF, M.granite, up=False)
    B.tint = STONE
    B.vary = .04
    for i in range(1, NT, 3):  # piers
        a = A0 + (A1 - A0) * (i + .5) / NT
        u = Vector((math.cos(a), math.sin(a)))
        t = Vector((-u.y, u.x))
        c = Vector((CX, CY)) + u * 27.4
        q = [c + t * .85 - u * 1.3, c - t * .85 - u * 1.3, c - t * .85 + u * 1.3, c + t * .85 + u * 1.3]
        B.prism([tuple(p) for p in q][::-1], -4, SOF, M.granite, caps=(False, False), smooth=False)
    for p in ((5.6, -5.6), (-6.3, -17.0), (8.9, -8.9)):
        B.box((*p, SOF / 2 - 2), (1.9, 1.9, SOF + 4), M.granite, faces="xXyY")
    B.vary = 0
    # lobby: glass drum with a fine white grid
    n = 36
    R = ngon(n, 22.2, CX, CY)
    for i in range(n):
        w = Wall(B, R[i], R[(i + 1) % n])
        B.tint = (.85, .92, .95)
        w.rect(0, w.L, 0, 3.6, M.sash_windows, 0, cells.door(4 if i % 6 == 3 else 3))
        for z0, z1 in ((3.9, 11.4), (11.4, 18.9), (18.9, SOF)):
            w.rect(0, w.L, z0, z1, M.sash_windows, 0, cells.hall(1.5, c=i % 14))
        B.tint = col("#d9dbd8")
        w.rect(0, w.L, 3.6, 3.9, M.metal, .02)
        for z in (6.4, 8.9, 11.4, 13.9, 16.4, 18.9, 21.4, 23.9):
            w.slab(0, w.L, z - .05, z + .05, 0, .1, M.metal, "FTB")
        for u in (0, w.L / 2):
            w.slab(u - .05, u + .05, 0, SOF, 0, .12, M.metal, "FLR")
        B.tint = STONE2
        w.rect(0, w.L, -4, 0, M.granite)


POD = [(9.6, -9.6), (42, -43), (44.6, -25), (44.6, 39.6), (14.5, 39.6), (14.5, 27.0), (19.3, 18.4), (30.0, 18.4), (30.0, -2.0), (22.0, -2.0), (19.2, 5.0)]
PT = 28.2


def podium(B, cells, far=False):
    n = len(POD)
    G = M.granite
    B.vary = .03
    for i in range(n):
        w = Wall(B, POD[i], POD[(i + 1) % n], uo=i * 3.7)
        if i in (0, 1, 2, 3):
            k = max(1, round(w.L / 5.2))
            p = w.L / k
            # large windows in pairs, three storeys, small square ones at the top
            us, hs = [], []
            for j in range(k):
                us += [(p * j + .75, p * j + p / 2 - .22), (p * j + p / 2 + .22, p * (j + 1) - .75)]
            zs = [(0, 5.6), (7.0, 10.9), (12.3, 16.2), (17.6, 21.5), (23.7, 25.6)]
            B.tint = STONE
            small = [((a + b) / 2 - .95, (a + b) / 2 + .95) for a, b in us]
            w.punched(us, zs[:4], G, .75, lambda a, b: (M.sash_windows, cells.door(4 if (a % 6 == 2 and i == 0) else 3)) if b == 0 else (M.sash_windows, cells.hall(.7, .0, .9)), z0=-4, z1=22.6)
            w.punched(small, zs[4:], G, .75, lambda a, b: (M.sash_windows, cells.door(7)), z0=22.6, z1=PT)
            B.tint = STONE2
            for z in (6.2, 22.4):
                w.slab(0, w.L, z, z + .12, 0, .06, G, "FTB")
        else:
            B.tint = STONE2
            k = max(1, round(w.L / 3.2))
            w.punched(bays(w.L, k, min(2.2, w.L / k * .7)), [(z, z + 2.5) for z in (2, 6, 10, 14, 18, 22)], G, .3, lambda a, b: (M.sash_windows, cells.hall(.7)), z0=-4, z1=PT)
    B.vary = 0
    B.tint = col("#86847f")
    B.flat([POD], PT - .9, M.roof)
    B.tint = STONE2
    B.band(POD[::-1], [(0, PT - .9), (0, PT)], G)
    B.band(POD, [(0, PT), (-.45, PT)], G)
    B.tint = col("#9b9f9f")
    for c, s in (((38, 20, PT + 1), (9, 12, 3.6)), ((36, -14, PT + .8), (11, 9, 3.2)), ((25, 30, PT + .4), (8, 6, 2.4))):
        B.box(c, s, M.metal, faces="xXyYZ")
    B.tint = col("#86847f")
    B.flat([[(14, -3), (30.0, -2.0), (30.0, 18.4), (14, 19)]], 6.0, M.roof)
    # small triangle at the back
    t = [(-10, 39.9), (-39, 39.9), (-31, 31)]
    for i in range(2):
        w = Wall(B, t[i], t[i + 1])
        k = max(1, round(w.L / 5.2))
        B.tint = STONE
        w.punched(bays(w.L, k, 3.6), [(0, 5.6), (7, 10.9), (12.3, 16.2), (17.6, 21.5)], G, .6, lambda a, b: (M.sash_windows, cells.hall(1) if b else cells.door(3)), z0=-4, z1=26.4)


def atrium(B, cells):
    """glass slope between the tower and the low block, from 23 m at the notch down to the plaza"""
    a, b = Vector((10.2, -10.2)), Vector((-4.4, -16.5))
    c, d = Vector((22.5, -23.2)), Vector((9.0, -30.0))
    hi, lo = 21.5, 3.6
    N = 9
    B.tint = (.86, .94, .96)
    P = lambda s, t: (*(a.lerp(b, s).lerp(c.lerp(d, s), t)), hi + (lo - hi) * t)
    for i in range(N):
        for j in range(N):
            q = [P(i / N, (j + 1) / N), P((i + 1) / N, (j + 1) / N), P((i + 1) / N, j / N), P(i / N, j / N)]
            nn = (Vector(q[1]) - Vector(q[0])).cross(Vector(q[2]) - Vector(q[1]))
            u = cells.hall(1, .1, .6, c=(i * 2 + j) % 14)
            if nn.z < 0:
                q, u = q[::-1], u[::-1]
            B.tint = (.86, .94, .96)
            B.quad(*q, M.sash_windows, u)
    B.tint = col("#dcdedb")
    up = Vector((0, 0, .06))
    for i in range(N + 1):
        for A_, B_ in ((P(i / N, 0), P(i / N, 1)), (P(0, i / N), P(1, i / N))):
            beam(B, Vector(A_) + up, Vector(B_) + up, .16 if i in (0, N) else .1, .16, M.metal, chamfer=0)
    for p, q, s in ((d, c, 0), (b, d, 1)):  # front and open side
        w = Wall(B, p if s == 0 else b, q if s == 0 else d)
        n = max(2, round(w.L / 2.4))
        for i in range(n):
            u0, u1 = w.L * i / n, w.L * (i + 1) / n
            h0, h1 = (lo, lo) if s == 0 else (hi + (lo - hi) * i / n, hi + (lo - hi) * (i + 1) / n)
            B.tint = (.86, .94, .96)
            if s == 0:
                w.rect(u0, u1, 0, lo, M.sash_windows, 0, cells.door(4 if i in (2, 3) else 3))
            else:
                U = cells.hall(1, c=(i * 2) % 14)
                B.quad(w.P(u0, 0), w.P(u1, 0), w.P(u1, h1), w.P(u0, h0), M.sash_windows, U)
            B.tint = col("#dcdedb")
            w.slab(u0 - .05, u0 + .05, 0, h0, 0, .1, M.metal, "FLR")
            if s:
                for z in range(3, int(max(h0, h1)), 3):
                    w.slab(u0, u1, z - .05, z + .05, 0, .08, M.metal, "FTB")


def far(B):
    C = far_mat()
    n = 32
    for (z0, R), (z1, _) in zip(LEV, LEV[1:]):
        P = [(CX + (R + .3) * math.cos(A0 + (A1 - A0) * i / n), CY + (R + .3) * math.sin(A0 + (A1 - A0) * i / n)) for i in range(n + 1)] + [NOTCH]
        B.band(P, [(0, z0), (0, z1)], C)
        B.flat([P], z1 if z1 < ROOF else ROOF - .3, C)
    B.flat([[(CX + 29.3 * math.cos(A0 + (A1 - A0) * i / n), CY + 29.3 * math.sin(A0 + (A1 - A0) * i / n)) for i in range(n + 1)] + [NOTCH]], SOF, C, up=False)
    B.walls(ngon(16, 22.6, CX, CY), -4, SOF, C)
    r = [(-10.5, -4), (4.5, 10.5), (-10, 25), (-24.5, 10.5)]
    B.walls(r, ROOF - .5, 188, C)
    B.flat([r], 187.8, C)
    B.walls(POD, -4, PT, C)
    B.flat([POD], PT - .2, C)
    B.tint = STONE
    for i in range(1, NT, 3):
        a = A0 + (A1 - A0) * (i + .5) / NT
        c = (CX + 27.4 * math.cos(a), CY + 27.4 * math.sin(a))
        B.prism(ngon(4, 1.3, *c, a), -4, SOF, M.granite, caps=(False, False), smooth=False)
    a, b, c, d = (10.2, -10.2), (-4.4, -16.5), (22.5, -23.2), (9.0, -30.0)
    B.quad((*d, 3.6), (*c, 3.6), (*a, 21.5), (*b, 21.5), C)
    B.quad((*d, -4), (*c, -4), (*c, 3.6), (*d, 3.6), C)
    B.poly([(*b, 0), (*d, 0), (*d, 3.6), (*b, 21.5)], C)


V = [(-25, 5, 380, (0, 0, 92), 36), (-20, 4, 75, (2, -14, 14), 75), (-30, 30, 330, (0, 0, 80), 42), (40, 10, 90, (0, 0, 165), 50), (10, 6, 60, (0, -20, 60), 45), (-25, 5, 380, (0, 0, 92), 36)]
if __name__ == "__main__":
    reset()
    publish(S, build, far, V, night=(5,), footprint=POD[:4] + [(14.5, 39.6)] + outline(29.0)[NT // 2 * 2:], extrude=2.0, reach=5.0)
