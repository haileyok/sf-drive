"""The Broadway tunnel (1952) under Russian Hill: the east mouth on the cut below Mason Street, as one sees it down Broadway from North Beach, and both
bores right through to the west mouth, with their tiles, vaults and lamps.

  tools/b.sh broadway_tunnel.py [--look 0,1]
From the lidar of 2023: the east mouth's face at X 326 with the road at 40.4 m, the block over it to X 302 and 59 m, the cut 34 m wide between
retaining walls that fall eastwards; the west mouth's face at X -256 with the road at 55.4 m (the bores climb 2.6 % to the west, straight).
Photos (Commons): two round arches in a concrete front with a pier between them, a cornice over them and above it a plain attic pierced by
three rows of small square openings; inside, walls of yellow tiles, a pale vault, a lamp strip along its crown and a walkway behind a rail
on the south side of the south bore. Same frame as russian_hill: X along the street grid to the east, Y to the north, Z the height above
the sea. The road in the bores lies 8 cm under the map's road level, so that the map's own road wins where it is drawn."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit

S = Site("broadway_tunnel", 50.0, 2250.0, 170.2, 0.0, "lidar 2023; frame as russian_hill")
XE, XW, ZE, ZW = 326.0, -256.0, 40.4, 55.4          # the faces of the two mouths and the road there
BORES = ((-209.6, True), (-198.4, False))           # middle of each bore, walkway on its south side
HW, JAMB = 4.6, 3.2                                  # half the span, the height where the vault starts
TILE = lambda: plain("lm_tunnel_tiles", "#ffffff", .22, 0)
VAULT = lambda: M.smooth
ROAD = lambda: plain("lm_tunnel_road", "#ffffff", .85, 0)
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
LAMP = lambda: plain("lm_tunnel_lamp", "#ffffff", .3, 0, "#f4f1e8", 4.0)
CONC, YELLOW, PALE = col("#bdb8ac"), col("#c8b44e"), col("#cfccc2")
STEP = 12.0


def zr(x):
    """the road's height under X"""
    return ZE + (XE - x) * (ZW - ZE) / (XE - XW)


def face_to(B, V, q, mat, uv=None):
    """a quad whose front looks towards the point q"""
    e1 = [V[1][j] - V[0][j] for j in range(3)]
    e2 = [V[3][j] - V[0][j] for j in range(3)]
    n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
    m = [sum(v[j] for v in V) / 4 for j in range(3)]
    if sum(n[j] * (q[j] - m[j]) for j in range(3)) < 0:
        V = V[::-1]
        uv = uv[::-1] if uv else uv
    B.raw(V, [[0, 1, 2, 3]], [uv or [(0, 0)] * 4], mat)


def face_up(B, V, mat, uv=None):
    m = [sum(v[j] for v in V) / 4 for j in range(3)]
    face_to(B, V, (m[0], m[1], m[2] + 10), mat, uv)


def quad_in(B, V, axis, mat, uv=None):
    """a quad whose front looks towards `axis` (y, z) of the bore"""
    e1 = [V[1][j] - V[0][j] for j in range(3)]
    e2 = [V[3][j] - V[0][j] for j in range(3)]
    n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
    m = [sum(v[j] for v in V) / 4 for j in range(3)]
    if n[1] * (axis[0] - m[1]) + n[2] * (axis[1] - m[2]) < 0:
        V = V[::-1]
        uv = uv[::-1] if uv else uv
    B.raw(V, [[0, 1, 2, 3]], [uv or [(0, 0)] * 4], mat)


def profile(walk):
    """(y, z) round the inside of a bore from its south foot to its north foot, z above the road; the walkway's kerb on the south side"""
    a = [(-HW, 0.0), (-HW, JAMB)] + [(HW * math.cos(math.radians(180 - 180 * i / 16)), JAMB + HW * math.sin(math.radians(180 - 180 * i / 16))) for i in range(1, 16)]
    return a + [(HW, JAMB), (HW, 0.0)]


def bore(B, yc, walk):
    P = profile(walk)
    xs = [XE - i * STEP for i in range(int((XE - XW) / STEP) + 1)] + [XW]
    xs = sorted(set(xs), reverse=True)
    for x0, x1 in zip(xs, xs[1:]):
        z0, z1 = zr(x0), zr(x1)
        for (ya, za), (yb, zb) in zip(P, P[1:]):
            V = [(x0, yc + ya, z0 + za), (x1, yc + ya, z1 + za), (x1, yc + yb, z1 + zb), (x0, yc + yb, z0 + zb)]
            low = max(za, zb) <= JAMB + 1e-6
            uv = [(x0, za), (x1, za), (x1, zb), (x0, zb)]
            with B.paint(YELLOW if low else PALE, .04):
                quad_in(B, V, (yc, (z0 + z1) / 2 + JAMB), TILE() if low else VAULT(), uv)
        # the road, and the walkway: a kerb 25 cm high and 1.1 m wide along the south wall, a rail on posts
        y0 = yc - HW + (1.1 if walk else 0)
        with B.paint(col("#3b3c3d"), .03):
            face_up(B, [(x0, y0, z0 - .08), (x0, yc + HW, z0 - .08), (x1, yc + HW, z1 - .08), (x1, y0, z1 - .08)], ROAD(), [(x0, y0), (x0, yc + HW), (x1, yc + HW), (x1, y0)])
        if walk:
            with B.paint(CONC, .03):
                face_up(B, [(x0, yc - HW, z0 + .25), (x0, y0, z0 + .25), (x1, y0, z1 + .25), (x1, yc - HW, z1 + .25)], VAULT())
                quad_in(B, [(x0, y0, z0 - .08), (x1, y0, z1 - .08), (x1, y0, z1 + .25), (x0, y0, z0 + .25)], (yc, z0 + 3), VAULT())
            with B.paint(col("#5d6266"), 0):
                for x in (x0, ):
                    B.box((x, y0 - .08, zr(x) + .25 + .5), (.06, .06, 1.0), IRON(), faces="xXyY")
                B.raw([(x0, y0 - .08, z0 + 1.25), (x1, y0 - .08, z1 + 1.25), (x1, y0 - .08, z1 + 1.30), (x0, y0 - .08, z0 + 1.30)], [[0, 1, 2, 3], [3, 2, 1, 0]], [[(0, 0)] * 4] * 2, IRON())
        # the lamp strip along the crown
        with B.paint((1, 1, 1), 0):
            zc = JAMB + HW - .04
            B.raw([(x0, yc - .15, z0 + zc), (x1, yc - .15, z1 + zc), (x1, yc + .15, z1 + zc), (x0, yc + .15, z0 + zc)], [[0, 1, 2, 3]], [[(0, 0)] * 4], LAMP())


def arch_hole(c, h, z0, zs, n=20):
    return [(c - h, z0)] + arc(c, zs, h, 180, 0, n) + [(c + h, z0)]


def mouth(B):
    """the east mouth: the front with its two arches, the cornice, the attic with three rows of square openings, the block behind, the cut's walls"""
    a = VAULT()
    y0, y1 = -219.5, -185.5                              # the front runs from one wall of the cut to the other
    a0, a1 = -216.0, -192.0                              # the attic over the middle
    w = Wall(B, (XE, y0), (XE, y1))
    zt = ZE + 10.2
    holes = [arch_hole(yc - y0, HW, ZE, ZE + JAMB) for yc, _ in BORES]
    with B.paint(CONC, .04):
        shape(B, w, [[(0, ZE - .5), (w.L, ZE - .5), (w.L, zt), (0, zt)]] + holes, a, 0, None, 1.5)
        for yc, _ in BORES:                                   # a plain band round each arch
            rim(B, w, arc(yc - y0, ZE + JAMB, HW, 180, 0, 20), [(0, 0), (0, .10), (.55, .10), (.55, 0)], a)
            for s in (-1, 1):
                u = yc - y0 + s * HW
                w.slab(u - (.55 if s < 0 else 0), u + (.55 if s > 0 else 0), ZE, ZE + JAMB, 0, .10, a, "FLRT")
        w.slab(-.3, w.L + .3, zt - .6, zt, 0, .35, a, "FTB")       # cornice
        w.slab(-.3, w.L + .3, zt - .9, zt - .6, 0, .18, a, "FTB")
    # the attic, set back 0.6 m, with three rows of square openings
    g = Wall(B, (XE - .6, a0), (XE - .6, a1))
    za, zb = zt, ZE + 18.6
    cols, rows = 10, 3
    sq = .72
    us = [g.L * (i + .5) / cols for i in range(cols)]
    zs = [za + 2.6 + k * 1.9 for k in range(rows)]
    H = [(u - sq / 2, u + sq / 2, z, z + sq) for u in us for z in zs]
    with B.paint(CONC, .04):
        B.opening(g, (0, g.L), (za, zb), H, a, 0, .3)
        g.slab(-.15, g.L + .15, zb - .35, zb, 0, .15, a, "FTB")
    with B.paint(col("#1d1e1f"), 0):
        for u0, u1, z0, z1 in H:
            g.rect(u0, u1, z0, z1, a, -.3)
    with B.paint(CONC, .04):
        X0 = 302.0
        B.flat([[(X0, a0), (XE - .6, a0), (XE - .6, a1), (X0, a1)]], zb, M.roof)
        B.flat([[(XE - .6, y0), (XE, y0), (XE, y1), (XE - .6, y1)]], zt, a)
        Wall(B, (X0, a0), (XE - .6, a0)).rect(0, XE - .6 - X0, za, zb, a)
        Wall(B, (XE - .6, a1), (X0, a1)).rect(0, XE - .6 - X0, za, zb, a)
        Wall(B, (X0, y0), (XE, y0)).rect(0, XE - X0, ZE - .5, zt, a)
        Wall(B, (XE, y1), (X0, y1)).rect(0, XE - X0, ZE - .5, zt, a)
        B.flat([[(X0, y0), (XE - .6, y0), (XE - .6, a0), (X0, a0)]], zt, a)
        B.flat([[(X0, a1), (XE - .6, a1), (XE - .6, y1), (X0, y1)]], zt, a)
        # the cut's retaining walls, 0.6 m thick, their tops falling to the east, a face to the road and a top
        for y, x1, t0, t1, s in ((-219.5, 362.0, 53.0, 47.5, 1), (-185.5, 374.0, 53.0, 42.5, -1)):
            n = 8
            for i in range(n):
                xa, xb = XE + (x1 - XE) * i / n, XE + (x1 - XE) * (i + 1) / n
                ta, tb = t0 + (t1 - t0) * i / n, t0 + (t1 - t0) * (i + 1) / n
                face_to(B, [(xa, y, zr(xa) - .5), (xb, y, zr(xb) - .5), (xb, y, tb), (xa, y, ta)], ((xa + xb) / 2, -204, ta), a, [(xa, 0), (xb, 0), (xb, tb), (xa, ta)])
                face_up(B, [(xa, y, ta), (xb, y, tb), (xb, y - .6 * s, tb), (xa, y - .6 * s, ta)], a)
                face_to(B, [(xa, y - .6 * s, zr(xa) - .5), (xb, y - .6 * s, zr(xb) - .5), (xb, y - .6 * s, tb), (xa, y - .6 * s, ta)], ((xa + xb) / 2, -204 - 60 * s, ta), a)
            face_to(B, [(x1, y, zr(x1) - .5), (x1, y - .6 * s, zr(x1) - .5), (x1, y - .6 * s, t1), (x1, y, t1)], (x1 + 5, y, t1), a)


def build(B):
    for yc, walk in BORES:
        bore(B, yc, walk)
    mouth(B)


EYES = [((470, -204, 46), (326, -204, 47), 40, 0), ((380, -195, 43), (300, -205, 44), 60, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("look"):
        ob = built(S, build, ao=not flag("fast"))
        k = flag("look")
        look(ob, "broadway_tunnel", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
