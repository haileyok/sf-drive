"""The Broadway tunnel (1952) under Russian Hill: the east mouth on the cut below Mason Street, as one sees it down Broadway from North Beach, both
bores right through, with their tiles (dark from the wheels' spray at the foot), vaults and lamps, and the west mouth of the same kind, lower
(its front to 71 m, the block behind it to 73 m by the lidar). The cuts' retaining walls carry copings of cast stone in blocks.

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
GRIME = .9                                           # up to here the tiles are dark from the spray of the wheels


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
    a = [(-HW, 0.0), (-HW, GRIME), (-HW, JAMB)] + [(HW * math.cos(math.radians(180 - 180 * i / 16)), JAMB + HW * math.sin(math.radians(180 - 180 * i / 16))) for i in range(1, 16)]
    return a + [(HW, JAMB), (HW, GRIME), (HW, 0.0)]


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
            with B.paint((tuple(c * .62 for c in YELLOW) if max(za, zb) <= GRIME + 1e-6 else YELLOW) if low else PALE, .04):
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


MOUTHS = {   # face, road, which way it looks, the front from wall to wall, the attic, its top, the block's depth, the cut's walls (y, length, tops)
    "east": dict(x=XE, z=ZE, s=1, y=(-219.5, -185.5), a=(-216.0, -192.0), top=18.6, deep=24.0,
                 walls=((-219.5, 1, 36.0, 53.0, 47.5), (-185.5, -1, 48.0, 53.0, 42.5))),
    "west": dict(x=XW, z=ZW, s=-1, y=(-217.5, -190.5), a=(-214.5, -193.0), top=15.6, deep=16.0,      # lidar: front to 71, block to 73,
                 walls=((-217.5, 1, 40.0, 65.6, 64.6), (-190.5, -1, 40.0, 65.6, 64.4))),         # the cut's walls up to the cornice
}


def zcut(x):
    """the road in the cuts: falling on to the east, level beyond the west mouth"""
    return zr(x) if x > XW else ZW


def mouth(B, k):
    """one mouth: the front with its two arches, the cornice, the attic with three rows of square openings, the block behind, the cut's walls"""
    m = MOUTHS[k]
    a, XF, ZF, sd = VAULT(), m["x"], m["z"], m["s"]
    y0, y1 = m["y"]
    a0, a1 = m["a"]
    X = lambda d: XF - sd * d                              # d metres into the hill
    w = Wall(B, (XF, y0), (XF, y1)) if sd > 0 else Wall(B, (XF, y1), (XF, y0))
    U = (lambda y: y - y0) if sd > 0 else (lambda y: y1 - y)
    zt = ZF + 10.2
    holes = [arch_hole(U(yc), HW, ZF, ZF + JAMB) for yc, _ in BORES]
    with B.paint(CONC, .04):
        shape(B, w, [[(0, ZF - .5), (w.L, ZF - .5), (w.L, zt), (0, zt)]] + holes, a, 0, None, 1.5)
        for yc, _ in BORES:                                   # a plain band round each arch
            rim(B, w, arc(U(yc), ZF + JAMB, HW, 180, 0, 20), [(0, 0), (0, .10), (.55, .10), (.55, 0)], a)
            for s in (-1, 1):
                u = U(yc) + s * HW
                w.slab(u - (.55 if s < 0 else 0), u + (.55 if s > 0 else 0), ZF, ZF + JAMB, 0, .10, a, "FLRT")
        w.slab(-.3, w.L + .3, zt - .6, zt, 0, .35, a, "FTB")       # cornice
        w.slab(-.3, w.L + .3, zt - .9, zt - .6, 0, .18, a, "FTB")
    with B.paint(CONC, .03):                                  # soot and water under the cornice, down to the arches' bands
        rain_band(B, w, 0, w.L, zt - .9, .85, .004)
    # the attic, set back 0.6 m, with three rows of square openings
    g = Wall(B, (X(.6), a0), (X(.6), a1)) if sd > 0 else Wall(B, (X(.6), a1), (X(.6), a0))
    za, zb = zt, ZF + m["top"]
    cols = 10
    rows = 3 if m["top"] > 17 else 2
    sq = .72
    us = [g.L * (i + .5) / cols for i in range(cols)]
    zs = [za + 2.6 + j * 1.9 for j in range(rows)]
    H = [(u - sq / 2, u + sq / 2, z, z + sq) for u in us for z in zs]
    with B.paint(CONC, .04):
        B.opening(g, (0, g.L), (za, zb), H, a, 0, .3)
        g.slab(-.15, g.L + .15, zb - .35, zb, 0, .15, a, "FTB")
        h = min(1.2, zb - .35 - (zs[-1] + sq) - .04)            # under the coping, down to the top row of openings
        if h > .2:
            rain_band(B, g, 0, g.L, zb - .35, h, .004)
    with B.paint(col("#1d1e1f"), 0):
        for u0, u1, z0, z1 in H:
            g.rect(u0, u1, z0, z1, a, -.3)
    xl, xh = sorted((X(m["deep"]), X(.6)))                   # the block behind the attic
    fl, fh = sorted((X(.6), XF))                             # the strip between the front and the attic
    bl, bh = sorted((X(m["deep"]), XF))                      # the low block behind the front
    with B.paint(CONC, .04):
        B.flat([[(xl, a0), (xh, a0), (xh, a1), (xl, a1)]], zb, M.roof)
        B.flat([[(fl, y0), (fh, y0), (fh, y1), (fl, y1)]], zt, a)
        Wall(B, (xl, a0), (xh, a0)).rect(0, xh - xl, za, zb, a)
        Wall(B, (xh, a1), (xl, a1)).rect(0, xh - xl, za, zb, a)
        Wall(B, (bl, y0), (bh, y0)).rect(0, bh - bl, ZF - .5, zt, a)
        Wall(B, (bh, y1), (bl, y1)).rect(0, bh - bl, ZF - .5, zt, a)
        B.flat([[(xl, y0), (xh, y0), (xh, a0), (xl, a0)]], zt, a)
        B.flat([[(xl, a1), (xh, a1), (xh, y1), (xl, y1)]], zt, a)
        if sd < 0:                                            # the block's back, where it meets the hill
            Wall(B, (xh, a0), (xh, a1)).rect(0, a1 - a0, za, zb, a)
        # the cut's retaining walls, 0.6 m thick, a face to the road, a back, and a coping on top
        for y, s, ln, t0, t1 in m["walls"]:
            x1, n = XF + sd * ln, 8
            for i in range(n):
                xa, xb = XF + (x1 - XF) * i / n, XF + (x1 - XF) * (i + 1) / n
                ta, tb = t0 + (t1 - t0) * i / n, t0 + (t1 - t0) * (i + 1) / n
                face_to(B, [(xa, y, zcut(xa) - .5), (xb, y, zcut(xb) - .5), (xb, y, tb), (xa, y, ta)], ((xa + xb) / 2, -204, ta), a, [(xa, 0), (xb, 0), (xb, tb), (xa, ta)])
                face_to(B, [(xa, y - .6 * s, zcut(xa) - .5), (xb, y - .6 * s, zcut(xb) - .5), (xb, y - .6 * s, tb), (xa, y - .6 * s, ta)], ((xa + xb) / 2, -204 - 60 * s, ta), a)
            face_to(B, [(x1, y, zcut(x1) - .5), (x1, y - .6 * s, zcut(x1) - .5), (x1, y - .6 * s, t1), (x1, y, t1)], (x1 + 5 * sd, y, t1), a)
            coping(B, y, s, XF, x1, t0, t1)
            o = B.rng.uniform(0, 3.2)
            for i in range(n):                                 # water off the coping down the face to the road
                xa, xb = XF + (x1 - XF) * i / n, XF + (x1 - XF) * (i + 1) / n
                ta, tb = t0 + (t1 - t0) * i / n - .06, t0 + (t1 - t0) * (i + 1) / n - .06
                yy = y + .004 * s
                ua, ub = o + abs(xa - XF), o + abs(xb - XF)
                face_to(B, [(xa, yy, ta - 1.6), (xb, yy, tb - 1.6), (xb, yy, tb), (xa, yy, ta)], ((xa + xb) / 2, -204, ta), M.rain,
                        [(ua, 0), (ub, 0), (ub, 3.2), (ua, 3.2)])


def coping(B, y, s, xa, xb, ta, tb):
    """a coping of cast stone on a wall top: blocks of about 1.5 m with a joint between them, 7 cm over either face, a drip under the lip"""
    n = max(1, round(abs(xb - xa) / 1.5))
    yi, yo = y + .07 * s, y - .67 * s                       # over the road's face and over the back
    t = lambda x: ta + (tb - ta) * (x - xa) / (xb - xa)
    with B.paint(col("#c9c4b6"), .05):
        for i in range(n):
            x0 = xa + (xb - xa) * i / n + (.006 if i else 0) * (1 if xb > xa else -1)
            x1 = xa + (xb - xa) * (i + 1) / n - (.006 if i < n - 1 else 0) * (1 if xb > xa else -1)
            z0, z1 = t(x0), t(x1)
            lo, hi = -.06, .18
            face_up(B, [(x0, yi, z0 + hi), (x1, yi, z1 + hi), (x1, yo, z1 + hi + .02), (x0, yo, z0 + hi + .02)], M.smooth)    # a slight fall to the back
            face_to(B, [(x0, yi, z0 + lo), (x1, yi, z1 + lo), (x1, yi, z1 + hi), (x0, yi, z0 + hi)], ((x0 + x1) / 2, -204, z0), M.smooth)
            face_to(B, [(x0, yo, z0 + lo), (x1, yo, z1 + lo), (x1, yo, z1 + hi + .02), (x0, yo, z0 + hi + .02)], ((x0 + x1) / 2, -204 - 60 * s, z0), M.smooth)
            for yy in ((yi, y), (yo, y - .6 * s)):                         # the lips' undersides
                face_to(B, [(x0, yy[0], z0 + lo), (x1, yy[0], z1 + lo), (x1, yy[1], z1 + lo), (x0, yy[1], z0 + lo)], ((x0 + x1) / 2, y, z0 - 5), M.smooth)
            for x, z in ((x0, z0), (x1, z1)):                                # the joints' faces
                face_to(B, [(x, yi, z + lo), (x, yo, z + lo), (x, yo, z + hi + .02), (x, yi, z + hi)], (x + (x - (x0 + x1) / 2), y, z), M.smooth)

def build(B):
    for yc, walk in BORES:
        bore(B, yc, walk)
    for k in MOUTHS:
        mouth(B, k)


EYES = [((470, -204, 46), (326, -204, 47), 40, 0), ((380, -195, 43), (300, -205, 44), 60, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("look"):
        ob = built(S, build, ao=not flag("fast"))
        k = flag("look")
        look(ob, "broadway_tunnel", EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 32)))
