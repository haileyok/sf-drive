"""555 California Street, 1969, 52 floors, 237 m: carnelian granite, bays folded like a screen on a 6.1 m grid.
blender -b -P blender/landmarks/california_555.py -- [--sheet]

From the lidar: folds 6.10 m wide and 2.10 m deep, 11 on the long sides and 6 on the short ones; the bays stop at 180, 188, 192 or 200 m
(per bay, see TOPS), the core goes to 226 m, the penthouse screen to 238 m. Floors 3.98 m, plant floors at 64 and 155 m.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa
from classic import Lobby, glass_wall, polished, slabs

S = Site("555_california", 1071.0, 1540.0, 350.5, 14.8, "lidar 2023: fold grid fitted to roof edges; front = plaza on California Street")
CX, CY, P, D = -1.0, .35, 6.1, 2.1
HX, HY = 37.15, 21.75
Y0 = -.8  # the lidar levels below were read from 14.0 m, the plaza lies at 14.8 m
ROOF, SCREEN = 226.4 + Y0, 238.0 + Y0
TOPS = {"f": [ROOF, 200, 200, 200, 200, 180, 180, 188, 188, 188, ROOF], "b": [ROOF, 200, 200, 200, 200, 180, 180, 188, 188, 188, ROOF],
        "l": [ROOF, 200, 192, 192, 200, ROOF], "r": [ROOF, 188, 180, 180, 188, ROOF]}
TOPS = {k: [t if t == ROOF else t + Y0 for t in v] for k, v in TOPS.items()}
GR, GR2, BR = col("#40302b"), col("#352824"), col("#2a2521")
HALL = Lobby("555_rooms_windows", (12.4, 10.0, 13), ("granite",), .62, .7)
GLASS = (.45, .38, .33)
# spandrel tops (sills) from the lidar; 16.2 is the soffit of the bays
SILLS = [20.75, 24.75, 28.75, 32.75, 36.75, 40.75, 44.5, 48.5, 52.5, 56.5, 60.5, 64.5, 72.25] + [72.25 + 3.965 * i for i in range(1, 22)] + \
        [163.5, 167.4, 171.4, 176.2, 180.1, 184.1, 188.1, 192.05, 196.05, 200, 204, 207.9, 211.8, 215.7, 219.7]
SILLS = [s + Y0 for s in SILLS]
SOFFIT = 17.0 + Y0


def full():
    """outer ring, counter-clockwise: [(x, y, top of the edge that starts here)]"""
    R = []
    A = lambda dx, dy, t: R.append((CX + dx, CY + dy, t))
    f, r, b, l = (TOPS[k] for k in "frbl")
    for k in range(11):
        A((k - 5) * P, -HY, f[k])
        if k < 10:
            A((k - 4.5) * P, -HY + D, f[k + 1])
    A(34.7, -18.85, r[0])
    for k in range(6):
        A(HX, (k - 2.5) * P, r[k])
        if k < 5:
            A(HX - D, (k - 2) * P, r[k + 1])
    A(34.7, 18.85, b[10])
    for k in range(10, -1, -1):
        A((k - 5) * P, HY, b[k])
        if k:
            A((k - 5.5) * P, HY - D, b[k - 1])
    A(-34.7, 18.85, l[5])
    for k in range(5, -1, -1):
        A(-HX, (k - 2.5) * P, l[k])
        if k:
            A(-HX + D, (k - 3) * P, l[k - 1])
    A(-34.7, -18.85, f[0])
    return R


def upper():
    """edges of the core above the bays: [(a, b, z start)]"""
    E = []
    for side, n, hx, hy in (("f", 11, HX, HY), ("r", 6, HY, HX), ("b", 11, HX, HY), ("l", 6, HY, HX)):
        t = TOPS[side]
        c = (n - 1) / 2
        T = {"f": lambda u, v: (CX + u, CY - v), "r": lambda u, v: (CX + v, CY + u), "b": lambda u, v: (CX + u, CY + v), "l": lambda u, v: (CX - v, CY + u)}[side]
        V = []
        for k in range(1, n - 1):
            u = (k - c) * P
            if k == 1:
                V.append((u - P / 2, hy - D, t[k]))
                V.append((u + P / 2, hy - 3 * D, t[k + 1]))
            elif k == n - 2:
                V.append((u + P / 2, hy - D, 0))
            else:
                V.append((u, hy - 2 * D, t[k]))
                V.append((u + P / 2, hy - 3 * D, t[k + 1]))
        for a, b in zip(V, V[1:]):
            p, q = T(a[0], a[1]), T(b[0], b[1])
            E.append((p, q, a[2]) if side in "fr" else (q, p, a[2]))
    return E


def terraces(B, C, cells=None, rows=None):
    """the roofs of the bays that stop below the core, and the side of the taller bay over a lower one: granite piers and windows like the
    rest when cells are given (else plain granite)"""
    for side, n, hx, hy in (("f", 11, HX, HY), ("r", 6, HY, HX), ("b", 11, HX, HY), ("l", 6, HY, HX)):
        t = TOPS[side]
        c = (n - 1) / 2
        T = {"f": lambda u, v: (CX + u, CY - v), "r": lambda u, v: (CX + v, CY + u), "b": lambda u, v: (CX + u, CY + v), "l": lambda u, v: (CX - v, CY + u)}[side]
        fl = side in "bl"
        for k in range(1, n - 1):
            u = (k - c) * P
            ring = [(u - P / 2, hy - D), (u, hy), (u + P / 2, hy - D)]
            ring += [(u + P / 2, hy - 3 * D)] if k == 1 else [(u - P / 2, hy - 3 * D)] if k == n - 2 else [(u + P / 2, hy - 3 * D), (u, hy - 2 * D), (u - P / 2, hy - 3 * D)]
            r = [T(*p) for p in ring]
            B.flat([r[::-1] if fl else r], t[k], C)
            if k < n - 2 and abs(t[k] - t[k + 1]) > .1:
                a, b = T(u + P / 2, hy - D), T(u + P / 2, hy - 3 * D)
                lo, hi = min(t[k], t[k + 1]), max(t[k], t[k + 1])
                if (t[k] > t[k + 1]) == (not fl):
                    pass
                else:
                    a, b = b, a
                tint = B.tint
                if cells is None:
                    B.tint = GR2
                    Wall(B, a, b).rect(0, 2 * D, lo, hi, M.granite)
                else:
                    skin(B, a, b, lo, hi, cells, rows, 200 + k + 20 * "frbl".index(side))
                B.tint = tint


def skin(B, a, b, z0, z1, cells, rows, seed):
    """one folded face: granite piers at both ends, a window and a spandrel per floor"""
    w = Wall(B, a, b, uo=seed * 1.7)
    L = w.L
    n = max(1, round(L / 3.703))
    pw = .78
    B.vary = .05
    B.tint = GR
    for i in range(n):
        u0, u1 = L * i / n, L * (i + 1) / n
        m0, m1 = u0 + pw * .62, u1 - pw * .62
        w.slab(u0 + .003, m0, z0, z1, -.4, 0, M.granite, "FR")
        w.slab(m1, u1 - .003, z0, z1, -.4, 0, M.granite, "FL")
        prev = z0
        for j, s in enumerate(SILLS):
            if s < z0 - .5:
                continue
            nx = SILLS[j + 1] if j + 1 < len(SILLS) else ROOF - 2.6
            if s > z1 - 1.5:
                break
            tall = nx - s > 6
            h = 2.25
            B.tint = GR2 if j % 2 else GR
            w.slab(m0, m1, prev, min(s, z1), -.4, -.07, M.granite, "FTB" if prev > z0 + .1 else "FT")
            top = min(s + h, z1)
            row, c = rows[j]
            B.tint = GLASS
            w.rect(m0, m1, s, top, M.tower_windows, -.36, cells.office(row, (c + seed) % 16, 1.5))
            prev = top
            if tall:  # plant floor: a band of louvres
                B.tint = BR
                w.rect(m0, m1, s + h + 1.5, nx - 1.2, M.sash_windows, -.3, cells.door(5))
                B.tint = GR2
                w.slab(m0, m1, s + h, s + h + 1.5, -.4, -.07, M.granite, "FTB")
                prev = nx - 1.2
        B.tint = GR
        if prev < z1 - .05:
            w.slab(m0, m1, prev, z1, -.4, -.07, M.granite, "FB")
    B.vary = 0


def build(B):
    cells = Cells(555, .42)
    rows = [cells.floor() for _ in SILLS]
    R = full()
    n = len(R)
    for i in range(n):
        a, b = R[i], R[(i + 1) % n]
        if a[2] > 0:
            skin(B, a[:2], b[:2], SOFFIT, a[2], cells, rows, i)
    for i, (a, b, z) in enumerate(upper()):
        skin(B, a, b, z, ROOF, cells, rows, 100 + i)
    B.tint = col("#8d8a84")
    terraces(B, M.roof, cells, rows)
    base(B, R)
    top(B)


def base(B, R, far=False):
    C = M.granite if not far else far_mat()
    ring = [p[:2] for p in R]
    B.tint = GR2
    # soffit, lobby glass behind it, a pier under every tip
    k = .86
    inner = rect_ring(CX - HX + 5.5, CY - HY + 5.5, CX + HX - 5.5, CY + HY - 5.5)
    B.flat([ring, inner], SOFFIT, M.smooth if not far else C, up=False)
    if not far:
        G, br, zl = polished("granite", .1), plain("lm_bronze", "#ffffff", .45, .6), 10.2
        for i in range(4):
            w = Wall(B, inner[i], inner[(i + 1) % 4])
            m = round(w.L / 3.05)
            glass_wall(B, w, HALL, 0, w.L, .02, zl, m, br, BR, doors=[j for j in range(m) if j % 5 == 2], rails=(4.4, 7.3), key=i, bar=.12, deep=.2, dh=3.0)
            B.tint, B.vary = GR2, .07
            slabs(B, w, 0, w.L, zl, SOFFIT, 3.05, 2.0, G)
            w.slab(0, w.L, zl - .12, zl, 0, .24, br, "FB")
            B.tint = GR2
            w.rect(0, w.L, -6, .02, C)
    B.tint = GR
    for p in ring:
        dx, dy = abs(p[0] - CX), abs(p[1] - CY)
        if dy > HY - .1 or dx > HX - .1:
            q = [(p[0], p[1] - .95), (p[0] + 1.3, p[1]), (p[0], p[1] + .95), (p[0] - 1.3, p[1])] if dy > HY - .1 else [(p[0], p[1] - 1.3), (p[0] + .95, p[1]), (p[0], p[1] + 1.3), (p[0] - .95, p[1])]
            s = -1 if dy > HY - .1 else 0
            ox = 0 if s else -math.copysign(.95, p[0] - CX)
            oy = -math.copysign(.95, p[1] - CY) if s else 0
            q = [(x + ox, y + oy) for x, y in q]
            if far:
                B.prism(q, -6, SOFFIT, C, caps=(False, False))
                continue
            for a, b in zip(q, q[1:] + q[:1]):      # polished slabs, one over the other, their joints open
                w = Wall(B, a, b)
                B.vary = .08
                slabs(B, w, 0, w.L, -.35, SOFFIT, w.L, 2.05, G)
                w.rect(0, w.L, -6, -.35, C)
    B.vary = 0


def top(B, far=False):
    C = M.granite if not far else far_mat()
    ring = [R[:2] for R in full()]
    up = [p for p in full() if p[2] == ROOF or True]
    # roof of the core with a low parapet; outline = corner tips and the inner folds
    E = upper()
    loop = []
    F = full()
    N = 11
    pts = []
    for p, q, z in E:
        pts.append(p)
        pts.append(q)
    keep = []
    for p in F:
        dx, dy = abs(p[0] - CX), abs(p[1] - CY)
        if (dy > HY - .1 and dx > 4.9 * P) or (dx > HX - .1 and dy > 2.4 * P) or (abs(dx - 34.7) < .1 and abs(dy - 18.85) < .1):
            keep.append(p[:2])
    allp = keep + [p for p in pts]
    # order all points of the outline by walking round the building
    ang = lambda p: math.atan2((p[1] - CY) * HX / HY, p[0] - CX)
    uniq = {(round(p[0], 2), round(p[1], 2)) for p in allp}
    out = sorted(uniq, key=ang)
    B.tint = col("#8d8a84")
    B.flat([out], ROOF - .55, M.roof if not far else C)
    B.tint = GR2
    if not far:
        B.band(out[::-1], [(0, ROOF - .55), (0, ROOF)], C)  # inside of the parapet
        B.band(out, [(0, ROOF), (-.35, ROOF)], C)
    # penthouse screen, folded like the shaft
    a, b = 25.95, 10.55
    pr = []
    for k in range(8):
        pr.append((CX + (k - 3.5) * P, CY - b))
        if k < 7:
            pr.append((CX + (k - 3) * P, CY - b + D))
    pr += [(CX + a - 2.4, CY - b + 2.6)]
    for k in range(3):
        pr.append((CX + a, CY + (k - 1) * P))
        if k < 2:
            pr.append((CX + a - D, CY + (k - .5) * P))
    pr += [(CX + a - 2.4, CY + b - 2.6)]
    pr += [(2 * CX - x, 2 * CY - y) for x, y in pr]
    n = len(pr)
    for i in range(n):
        w = Wall(B, pr[i], pr[(i + 1) % n])
        if far:
            w.rect(0, w.L, ROOF - .5, SCREEN, C)
            continue
        B.tint = GR2
        w.rect(0, w.L, ROOF - .5, ROOF + 1.4, C)
        w.rect(0, w.L, SCREEN - 1.2, SCREEN, C)
        w.slab(0, .5, ROOF + 1.4, SCREEN - 1.2, -.3, 0, C, "FR")
        w.slab(w.L - .5, w.L, ROOF + 1.4, SCREEN - 1.2, -.3, 0, C, "FL")
        B.tint = BR
        w.rect(.5, w.L - .5, ROOF + 1.4, SCREEN - 1.2, M.sash_windows, -.25, Cells.uv(10, 12, 7, 8, 16, 8))
    B.tint = col("#77746e")
    B.flat([pr], SCREEN - 1.6, M.roof if not far else C)
    if not far:
        B.band(pr[::-1], [(0, SCREEN - 1.6), (0, SCREEN)], C)
        B.tint = col("#9b9b98")
        for c, s in (((-14.5 + CX, -3.5, SCREEN - .6), (12, 7, 3.2)), ((12.5 + CX, -.6, SCREEN - 1), (18, 12, 1.6))):
            B.box(c, s, M.metal, faces="xXyYZ")
        for x in (-19.5, -15.2):
            B.lathe([(1.9, 0), (1.9, 2.6), (1.4, 2.6)], M.metal, 14, (CX + x, 5.5, SCREEN - 1.6))
        red = plain("aviation_glow", "#a01010", .3, 0, "#ff1808", 6.0)
        B.tint = (1, 1, 1)
        for x, y in ((-20, -7), (22, -7), (22, 7), (-20, 7)):
            B.cyl((CX + x, y, SCREEN - 1.6), (CX + x, y, SCREEN + 1.6), .05, mat=M.metal, seg=5)
            B.sphere((CX + x, y, SCREEN + 1.7), .15, red, 8, 5)


def far(B):
    C = far_mat()
    R = full()
    n = len(R)
    for i in range(n):
        a, b = R[i], R[(i + 1) % n]
        Wall(B, a[:2], b[:2]).rect(0, math.dist(a[:2], b[:2]), SOFFIT, a[2], C)
    for a, b, z in upper():
        Wall(B, a, b).rect(0, math.dist(a, b), z, ROOF, C)
    g = M.granite
    terr = LM("t")
    terraces(B, C)
    base(B, R, True)
    top(B, True)
    B.walls(rect_ring(CX - HX + 5.5, CY - HY + 5.5, CX + HX - 5.5, CY + HY - 5.5), -1, SOFFIT, C)


V = [(28, 6, 420, (0, 0, 115), 40), (20, -3, 60, (4, -14, 12), 70), (-40, 25, 330, (0, 0, 130), 45), (30, 10, 120, (0, 0, 195), 50), (15, 5, 50, (0, 0, 90), 40), (28, 6, 420, (0, 0, 115), 40)]
if __name__ == "__main__":
    reset()
    publish(S, build, far, V, night=(5,), footprint=[p[:2] for p in full()], extrude=1.6, reach=4.0, to=800, far_size=2048)
