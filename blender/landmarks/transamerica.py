"""Transamerica Pyramid, 1972, 48 floors, 260 m.   blender -b -P blender/landmarks/transamerica.py -- [--sheet]

Measured from the 2023 lidar: half width of the shaft 24.54 - 0.0894 z, floors 4.13 m apart with sills at 2.11 + 4.13 k, windows
1.475 m apart (the number per floor falls with the width), wings 7.4 m wide from 122 m to 203 m, 20 four-legged frames on an 8.8 m grid.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa

S = Site("transamerica", 1156.45, 1880.43, -99.5, 5.45, "lidar 2023, axis and centre fitted to slices at 20..250 m; front = Montgomery Street")
hw = lambda z: 24.54 - .0894 * z
hs = lambda z: 5.55 - .0885 * (z - 200.5)  # spire
FL, S0, BAY = 4.13, 2.11, 1.475
CONC, CONC2, DARK = col("#bfb8a9"), col("#b3ac9d"), col("#6f6a60")
Z_TOP, Z_SPIRE, Z_TIP = 198.6, 202.2, 258.6
DIR = [((1, 0), (0, -1)), ((0, 1), (1, 0)), ((-1, 0), (0, 1)), ((0, -1), (-1, 0))]  # u and outward direction: front, right hand, back, left hand
WING = {0: 13.55, 2: 13.9}  # front (west, stairs) and back (east, lifts): distance of the outer face
WW = 3.72
GRID = 8.8


def pt(k, u, z, d=0.0, h=hw):
    (ux, uy), (nx, ny) = DIR[k]
    r = h(z) + d
    return (ux * u + nx * r, uy * u + ny * r, z)


def q(B, k, pts, mat, h=hw, uv=None):
    P = [pt(k, *p, h=h) for p in pts]
    B.raw(P, [list(range(len(P)))], [uv or [(p[0] + 40 * k, p[1] + (p[2] if len(p) > 2 else 0) * .7) for p in pts]], mat)


def beam(B, a, b, w, h, mat, faces=(0, 1, 2, 3), chamfer=.12, ext=0.0):
    """bar of an eight-sided section w x h from a to b"""
    a, b = Vector(a), Vector(b)
    t = (b - a).normalized()
    a, b = a - t * ext, b + t * ext
    s = t.cross(Vector((0, 0, 1)))
    s = s.normalized() if s.length > .05 else Vector((1, 0, 0))
    n = s.cross(t)
    c = chamfer
    sec = [(-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c), (w / 2, h / 2 - c), (w / 2 - c, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)]
    if not c:
        sec = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    m = len(sec)
    V = [tuple(p + s * x + n * y) for p in (a, b) for x, y in sec]
    L = (b - a).length
    r = 0.0
    U, F = [], []
    for i in range(m):
        j = (i + 1) % m
        e = math.dist(sec[i], sec[j])
        F.append([i, i + m, j + m, j])
        U.append([(0, r), (L, r), (L, r + e), (0, r + e)])
        r += e
    B.raw(V, F, U, mat)


def tetrapods():
    """centres of the 20 frames of the base and their four feet"""
    out = []
    for i in range(6):
        for j in range(6):
            if i in (0, 5) or j in (0, 5):
                x, y = (i - 2.5) * GRID, (j - 2.5) * GRID
                out.append((x, y))
    return out


def base(B, far=False):
    C = M.smooth if not far else far_mat()
    ZB, H = 5.35, 1.35
    nodes = set()
    B.vary = .05
    B.tint = CONC
    for x, y in tetrapods():
        k = 22.35 / 22
        top = (x * k, y * k, 17.9)
        for sx in (-1, 1):
            for sy in (-1, 1):
                f = (x + sx * GRID / 2, y + sy * GRID / 2)
                nodes.add((round(f[0], 2), round(f[1], 2)))
                beam(B, (f[0], f[1], ZB + .2), top, 1.0, 1.15, C, chamfer=0 if far else .16)
        if not far:
            for s in (-1, 1):  # crossed beams over the arcade, with a cluster of lamps in the middle
                beam(B, (x - GRID / 2, y - s * GRID / 2, ZB), (x + GRID / 2, y + s * GRID / 2, ZB), .62, 1.0, C, chamfer=.08)
            B.tint = col("#2a2622")
            for a in range(4):
                p = (x + .42 * math.cos(a * 1.57 + .4), y + .42 * math.sin(a * 1.57 + .4))
                z = ZB - .9 + .18 * (a % 2)
                B.cyl((*p, z), (*p, z + 1.1), .16, mat=plain("lm_bronze", "#ffffff", .45, .6), seg=6, cap1=False)
                B.poly([(p[0] + .15 * math.cos(-t * math.pi / 3), p[1] + .15 * math.sin(-t * math.pi / 3), z + .03) for t in range(6)], plain("transamerica_lamp_glow", "#fff2dc", .4, 0, "#ffe2b8", 4.0))
            B.tint = CONC
    for x, y in sorted(nodes):
        outer = max(abs(x), abs(y)) > 25
        w = .82 if outer else .74
        if far:
            B.prism([(x - w, y - w), (x + w, y - w), (x + w, y + w), (x - w, y + w)], -3, ZB, C, caps=(False, False))
            continue
        c = .25
        ring = lambda r: [(x - r + c, y - r), (x + r - c, y - r), (x + r, y - r + c), (x + r, y + r - c), (x + r - c, y + r), (x - r + c, y + r), (x - r, y + r - c), (x - r, y - r + c)]
        lo, hi = ring(w), ring(w * .8)
        for i in range(8):
            j = (i + 1) % 8
            for (ra, za), (rb, zb) in (((ring(w * 1.12), -3), (lo, .0)), ((lo, .0), (hi, ZB))):
                B.quad((*ra[i], za), (*ra[j], za), (*rb[j], zb), (*rb[i], zb), C)
    # ring beams through the outer and the inner nodes
    for r in (3 * GRID, 2 * GRID):
        hh = .62 if r > 20 else .5
        if r > 20 or not far:
            B.band(rect_ring(-r, -r, r, r), [(-hh, ZB - H / 2), (hh, ZB - H / 2), (hh, ZB + H / 2 - .15), (hh - .15, ZB + H / 2), (-hh, ZB + H / 2), (-hh, ZB - H / 2)], C)
    # the two belts above the frames, with a dark strip between them
    a, b, c0, d0 = 17.35, 18.75, 20.35, S0 + 5 * FL
    sq = rect_ring(-1, -1, 1, 1)
    ring = lambda z, d=0.0: rect_ring(*([-hw(z) - d] * 2), *([hw(z) + d] * 2))
    for k in range(4):
        L = hw(a)
        q(B, k, [(-hw(a), a), (hw(a), a), (hw(b), b), (-hw(b), b)], C)
        q(B, k, [(-hw(c0), c0), (hw(c0), c0), (hw(d0), d0), (-hw(d0), d0)], C)
        if not far:
            q(B, k, [(-hw(b), b), (hw(b), b), (hw(b), b, -1.2), (-hw(b), b, -1.2)], C)
            q(B, k, [(-hw(c0), c0, -1.2), (hw(c0), c0, -1.2), (hw(c0), c0), (-hw(c0), c0)], C)
            q(B, k, [(-hw(b), b, -1.1), (hw(b), b, -1.1), (hw(c0), c0, -1.1), (-hw(c0), c0, -1.1)], M.tower_windows, uv=Cells.uv(0, 15, 13, 14, 16, 16))
            for i in range(6):  # posts above the tips of the frames
                u = (i - 2.5) * GRID
                w0, w1 = 1.15, .7
                q(B, k, [(u - w0, b), (u + w0, b), (u + w1, c0), (u - w1, c0)], C)
                for s in (-1, 1):
                    e = [(u + s * w0, b), (u + s * w0, b, -1.1), (u + s * w1, c0, -1.1), (u + s * w1, c0)]
                    q(B, k, e if s > 0 else e[::-1], C)
            for s in (-1, 1):  # joints of the belt
                pass
    # soffit between lobby and belt, lobby glass
    B.vary = 0
    R = 17.0
    B.tint = CONC2
    B.flat([rect_ring(-hw(a), -hw(a), hw(a), hw(a)), rect_ring(-R, -R, R, R)], a, C, up=False)
    if far:
        B.walls(rect_ring(-R, -R, R, R), -1, a, C)
        return
    B.tint = (1, 1, 1)
    r = random.Random(4)
    P = rect_ring(-R, -R, R, R)
    for i in range(4):
        w = Wall(B, P[i], P[(i + 1) % 4])
        n = 16
        for j in range(n):
            u0, u1 = w.L * j / n, w.L * (j + 1) / n
            c = Cells(j + i * 40)
            door = j in (7, 8) and i != 2
            w.rect(u0, u1, -.05, 3.4, M.sash_windows, 0, c.door(4 if door else 3) if j % 3 else c.door(4))
            for z0, z1, t in ((4.4, 8.4, 0), (8.9, 12.9, .1), (13.3, a, .0)):
                w.rect(u0, u1, z0, z1, M.tower_windows, 0, c.office(r.choice((0, 1, 3, 4)), j, 1))
        B.tint = col("#3a352f")
        br = plain("lm_bronze", "#ffffff", .45, .6)
        for z0, z1 in ((3.4, 4.4), (8.4, 8.9), (12.9, 13.3)):
            w.slab(0, w.L, z0, z1, 0, .12, br, "FTB")
        for j in range(n + 1):
            w.slab(w.L * j / n - .05, w.L * j / n + .05, 0, a, 0, .16, br, "FLR")
        w.rect(0, w.L, -3, -.05, C)
        B.tint = (1, 1, 1)


def build(B):
    C, G = M.smooth, M.tower_windows
    base(B)
    cells = Cells(1972, .5)
    F = int((Z_TOP - S0) // FL) - 1
    for f in range(5, 48):
        zs, zh, zn = S0 + f * FL, S0 + f * FL + 2.35, S0 + (f + 1) * FL
        row, c0 = cells.floor()
        for k in range(4):
            w = hw(zs)
            n = int((2 * w - 1.7) / BAY)
            e = n * BAY / 2
            wing = k in WING and hw(zs) < WING[k] + .3
            # glass: one strip per floor and side
            B.tint = (.75, .8, .82)
            u0 = -e
            q(B, k, [(-e, zs, -.55), (e, zs, -.55), (e, zh, -.55), (-e, zh, -.55)], G, uv=Cells.uv(c0 + k * 5, c0 + k * 5 + n, row, row + 1, 16, 16))
            B.tint = CONC2
            q(B, k, [(-e, zs, .04), (e, zs, .04), (e, zs, -.55), (-e, zs, -.55)], C)
            q(B, k, [(-e, zh, -.55), (e, zh, -.55), (e, zh, .04), (-e, zh, .04)], C)
            for i in range(n + 1):
                u = -e + i * BAY
                if wing and abs(u) < WW - .3:
                    continue
                B.tint = CONC
                B.vary = .06
                a, b = .13, .24
                q(B, k, [(u - a, zs), (u + a, zs), (u + a, zh), (u - a, zh)], C)
                q(B, k, [(u - b, zs, -.55), (u - a, zs), (u - a, zh), (u - b, zh, -.55)], C)
                q(B, k, [(u + a, zs), (u + b, zs, -.55), (u + b, zh, -.55), (u + a, zh)], C)
                if i < n:  # spandrel: the lower corners are cut off and fold back to the piers
                    m0, m1 = u + .015, u + BAY - .015
                    ca, cz = .44, .72
                    zt = zn if f < 47 else Z_SPIRE
                    q(B, k, [(m0 + ca, zh, .04), (m1 - ca, zh, .04), (m1, zh + cz, .04), (m1, zt, .04), (m0, zt, .04), (m0, zh + cz, .04)], C)
                    B.tint = CONC2
                    q(B, k, [(m0 - .02, zh, -.16), (m0 + ca, zh, .04), (m0, zh + cz, .04)], C)
                    q(B, k, [(m1 - ca, zh, .04), (m1 + .02, zh, -.16), (m1, zh + cz, .04)], C)
            # corner piece, and a dark backing for the joints between the panels
            zt = zn if f < 47 else Z_SPIRE
            B.tint = DARK
            q(B, k, [(-e - .13, zh, -.17), (e + .13, zh, -.17), (e + .13, zt, -.03), (-e - .13, zt, -.03)], C)
            B.tint = CONC
            for s in (-1, 1):
                p = [(s * (e + .13), zs, .04), (s * (hw(zs) + .04), zs, .04), (s * (hw(zt) + .04), zt, .04), (s * (e + .13), zt, .04)]
                q(B, k, p if s > 0 else p[::-1], C)
                p = [(s * (e + .13), zs, -.2), (s * (e + .13), zs, .04), (s * (e + .13), zt, .04), (s * (e + .13), zt, -.2)]
                q(B, k, p if s > 0 else p[::-1], C)
            B.vary = 0
    # cornice under the spire
    B.tint = CONC2
    r = hw(Z_SPIRE) + .04
    B.flat([rect_ring(-r, -r, r, r), rect_ring(-hs(Z_SPIRE) + .1, -hs(Z_SPIRE) + .1, hs(Z_SPIRE) - .1, hs(Z_SPIRE) - .1)], Z_SPIRE, C)
    wings(B)
    spire(B)


def wings(B, far=False):
    C = M.smooth if not far else far_mat()
    for k, D in WING.items():
        fl = lambda z: D
        z0 = (24.54 - D) / .0894
        zt, zr = 202.6, 205.6  # eaves, ridge against the spire
        levels = [z0 - 1.5]
        z = S0 + math.ceil((z0 - S0) / FL) * FL + .8
        while z < zt - 1:
            levels.append(z)
            z += FL
        levels.append(zt)
        if far:
            levels = [z0 - 1.5, zt]
        for a, b in zip(levels, levels[1:]):
            j = .07 if not far and b < zt else 0
            for z1, z2, t in ((a, b - j * 3, CONC), (b - j * 3, b - j * 2, DARK), (b - j * 2, b - j, CONC), (b - j, b, DARK)) if j else ((a, b, CONC),):
                B.vary = .03 if t == CONC else 0
                B.tint = t
                c = .35 if not far else 0  # chamfered corners
                q(B, k, [(-WW + c, z1), (WW - c, z1), (WW - c, z2), (-WW + c, z2)], C, fl)
                for s in (-1, 1):
                    if c:
                        p = [(s * (WW - c), z1), (s * WW, z1, -c), (s * WW, z2, -c), (s * (WW - c), z2)]
                        q(B, k, p if s > 0 else p[::-1], C, fl)
                    i1, i2 = min(-c, hw(z1) - D - .6), min(-c, hw(z2) - D - .6)
                    P = [pt(k, s * WW, z1, -c, fl), pt(k, s * WW, z1, i1, fl), pt(k, s * WW, z2, i2, fl), pt(k, s * WW, z2, -c, fl)]
                    U = [(-c, z1), (i1, z1), (i2, z2), (-c, z2)]
                    B.raw(P if s > 0 else P[::-1], [[0, 1, 2, 3]], [U if s > 0 else U[::-1]], C)
        B.tint = CONC2
        B.vary = 0
        ri = hs(zr) - .3
        a = [pt(k, -WW, zt, 0, fl), pt(k, WW, zt, 0, fl), pt(k, WW, zr, ri - D, fl), pt(k, -WW, zr, ri - D, fl)]
        B.quad(*a, C if far else M.alu)
        for s in (-1, 1):
            p = [pt(k, s * WW, zt, 0, fl), pt(k, s * WW, zt, ri - D, fl), pt(k, s * WW, zr, ri - D, fl)]
            B.poly(p if s > 0 else p[::-1], C)


def spire(B, far=False):
    C = M.smooth if not far else far_mat()
    P = plain("transamerica_spire_glow", "#aab4b8", .32, .75, "#ffe9c8", .22) if not far else C
    n = 22
    zs = [Z_SPIRE + (Z_TIP - Z_SPIRE) * i / n for i in range(n + 1)]
    for k in range(4):
        rib = lambda z: min(.62, hs(z) * .55)
        for a, b in zip(zs, zs[1:]) if not far else [(zs[0], zs[-1])]:
            B.tint = (.9, .93, .95) if not far else col("#b9c1c4")
            B.vary = .06
            wa, wb = hs(a) - rib(a), hs(b) - rib(b)
            if far:
                q(B, k, [(-hs(a), a), (hs(a), a), (hs(b), b), (-hs(b), b)], C, hs)
                continue
            q(B, k, [(-wa, a, -.18), (wa, a, -.18), (wb, b, -.18), (-wb, b, -.18)], P, hs)
            B.vary = 0
            B.tint = col("#a9b1b4")
            q(B, k, [(-wb, b - .16, -.02), (wb, b - .16, -.02), (wb, b, -.02), (-wb, b, -.02)], M.alu, hs)
            q(B, k, [(-wb, b, -.02), (wb, b, -.02), (wb, b, -.18), (-wb, b, -.18)], M.alu, hs)
            q(B, k, [(-wb, b - .16, -.18), (wb, b - .16, -.18), (wb, b - .16, -.02), (-wb, b - .16, -.02)], M.alu, hs)
            m = max(1, int(2 * wa / .55))
            for i in range(1, m):  # upright slats
                u = -wa + 2 * wa * i / m
                v = u * wb / wa
                q(B, k, [(u - .05, a, -.06), (u + .05, a, -.06), (v + .05, b - .1, -.06), (v - .05, b - .1, -.06)], M.alu, hs)
                q(B, k, [(u - .05, a, -.18), (u - .05, a, -.06), (v - .05, b - .1, -.06), (v - .05, b - .1, -.18)], M.alu, hs)
                q(B, k, [(u + .05, a, -.06), (u + .05, a, -.18), (v + .05, b - .1, -.18), (v + .05, b - .1, -.06)], M.alu, hs)
        if not far:  # corner ribs
            B.tint = col("#d6d3c8")
            a, b = zs[0], zs[-1]
            for s in (-1, 1):
                p = [(s * (hs(a) - rib(a)), a), (s * hs(a), a), (s * hs(b), b), (s * (hs(b) - rib(b)), b)]
                q(B, k, p if s > 0 else p[::-1], C, hs)
                p = [(s * (hs(a) - rib(a)), a, -.18), (s * (hs(a) - rib(a)), a), (s * (hs(b) - rib(b)), b), (s * (hs(b) - rib(b)), b, -.18)]
                q(B, k, p if s > 0 else p[::-1], C, hs)
    # lantern at the tip
    r = hs(Z_TIP)
    if far:
        B.flat([rect_ring(-r, -r, r, r)], Z_TIP + .8, C)
        B.walls(rect_ring(-r, -r, r, r), Z_TIP, Z_TIP + .8, C)
    else:
        B.tint = (1, 1, 1)
        g = plain("transamerica_beacon_glow", "#e8f0f4", .15, 0, "#ffffff", 14.0)
        B.walls(rect_ring(-r + .1, -r + .1, r - .1, r - .1), Z_TIP, Z_TIP + .75, g)
        B.tint = col("#c9c9c4")
        B.band(rect_ring(-r, -r, r, r), [(-.1, Z_TIP), (.0, Z_TIP), (.0, Z_TIP + .12), (-.1, Z_TIP + .12)], M.alu)
        B.band(rect_ring(-r, -r, r, r), [(-.1, Z_TIP + .72), (.05, Z_TIP + .72), (.05, Z_TIP + .85)], M.alu)
        B.flat([rect_ring(-r - .05, -r - .05, r + .05, r + .05)], Z_TIP + .85, M.alu)
        red = plain("transamerica_aviation_glow", "#a01010", .3, 0, "#ff1808", 6.0)
        for x, y in ((r, r), (-r, -r)):
            B.sphere((x, y, Z_TIP + 1.05), .14, red, 8, 5)


def far(B):
    F = far_mat()
    base(B, True)
    a, b = S0 + 5 * FL, Z_SPIRE
    n = 6
    for k in range(4):
        q(B, k, [(-hw(a), a), (hw(a), a), (hw(b), b), (-hw(b), b)], F)
    r = hw(b)
    B.flat([rect_ring(-r, -r, r, r)], b, F)
    wings(B, True)
    spire(B, True)


V = [(28, 6, 420, (0, 0, 125), 40), (0, 2, 60, (0, 0, 13), 60), (-50, 25, 330, (0, 0, 130), 45),
     (20, -4, 46, (4, -10, 16), 70), (35, 12, 60, (0, 0, 200), 60), (28, 6, 420, (0, 0, 125), 40), (15, 5, 40, (0, 0, 40), 50), (60, 20, 900, (0, 0, 120), 20), (10, -2, 34, (0, -14, 5), 75)]
if __name__ == "__main__":
    reset()
    R = hw(0) + 2.4
    publish(S, build, far, V, night=(5,), footprint=rect_ring(-27.2, -27.2, 27.2, 27.2), extrude=3.0, reach=7.0)
