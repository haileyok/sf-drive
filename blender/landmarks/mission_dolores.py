"""Mission Dolores: the basilica of 1918 with its two unequal towers, and beside it the old church of 1791, the oldest house in the city.

From the lidar of 2023: outline, towers (cornices 20.4, belfries to 28.0, 33.0, 37.6 m; the low one to 26.4), gable 24.9, nave 14.3 to 17.5, side gables 18.6, dome eaves 20.6, top 24.7; the
old church turned by 3.7 degrees, ridge 11.0 in front and 10.0 behind, eaves 13 m apart. What stands on the fronts was measured on photographs of 2006 to 2025.
Frame of the basilica: x from its axis, y back from the street. The old church has its own.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from shapely.geometry import Polygon as Poly, box as sbox
from shapely.geometry.polygon import orient

S = Site("mission_dolores", -946.55, -1556.66, 85.39, 23.5, "lidar 2023; front = Dolores Street", lots=[1563, 5375])
AX = 7.6
OX, OY, OA = -12.72, -29.2, 3.7            # the old church: middle of its front, turned
W1, W2, OR, WH = col("#ded3bf"), col("#cec2ac"), col("#e6dcca"), col("#dedbd2")   # lime wash going grey, not cream
RED = col("#6d2f24")
HP = 1.70                                   # platform before the doors
FY0, FY1, FY2 = -25.8, -27.1, -25.3         # towers, lower and upper storey of the front
TX, TY, TH = 9.05, -22.65, 3.12             # towers
A, ST, R_ = lambda: sheet_mat("plaster", 3.0), lambda: M.stucco_rain, lambda: sheet_mat("lm_mission", 1.0, base="mission")
CLAY = lambda: sheet_mat("lm_clay", 1.0, base="clay")
IRON = lambda: plain("lm_iron", "#ffffff", .42, 0)
DARK = lambda: plain("lm_dark", "#ffffff", .8, 0)
GLAZE = lambda: plain("lm_glaze", "#ffffff", .22, 0)
GOLD = lambda: plain("lm_goldleaf", "#d2a23e", .32, .8)
GL = lambda: sheet_mat("lm_stained_windows", 2.0, emissive=True, base="stained", strength=.9)
LAMP = lambda: plain("lm_lantern_glow", "#d8c8a0", .4, 0, "#ffc983", 5.0)
LR = (-1, 1)


class Bow(Wall):
    """a wall bent round an arch: u along the arc from its left foot, z outwards from the radius r"""

    def __init__(self, w, c, zs, r):
        self.B, self.w, self.c, self.zs, self.r, self.uo, self.n, self.L = w.B, w, c, zs, r, 0.0, w.n, math.pi * r

    def P(self, u, z, d=0.0):
        t = math.pi - u / self.r
        return self.w.P(self.c + (self.r + z) * math.cos(t), self.zs + (self.r + z) * math.sin(t), d)


CNT = {}


def orn(B, w, cell, u, z, width=None, height=None, d=0.0, depth=1.0, flip=False, tint=None):
    q, n = B.at @ Vector(w.P(u, z)), B.at.to_3x3() @ (Vector((w.n.x, w.n.y, 0)) if hasattr(w, "n") else Vector((0, -1, 0)))
    if B.fine and (q.z > 26 or n.y > .5 or (q.z > 19.5 and n.y > -.5)) and f"{cell}_lo_v" in classic._rel:      # high up, or turned away from the street
        cell += "_lo"
    with B.paint(tint or OR, .02):
        t = len(B.f)
        flat = cell in ("md_strip", "md_corner", "md_frieze", "md_med", "md_dia") if not B.fine else q.z > 26 and n.y > -.5 and cell.startswith(("md_strip", "md_corner"))
        (B.plate(w, cell.removesuffix("_lo"), u, z, width, d, height, flip, R_()) if flat else B.carve(w, cell, u, z, width, d, depth, height, flip, R_()))
    CNT[cell] = CNT.get(cell, 0) + len(B.f) - t


def frieze(B, w, u0, u1, z, h, d=0.0, cell="md_frieze", depth=1.0):
    s = rel(cell)[3]
    n = max(1, round((u1 - u0) / (s[0] * h / s[1])))
    p = (u1 - u0) / n
    for i in range(n):
        orn(B, w, cell, u0 + p * (i + .5), z, p, h, d, depth)


def board(B, pts, mat=None, k=0, tint=None):
    """timber: a quad with the grain along its first side"""
    a, b, c, d = map(Vector, pts)
    L, H = (b - a).length, (d - a).length
    o = B.rng.random()
    u = .5 + .125 * B.rng.randrange(4)
    e = min(.125, H * .5)
    B.raw([a, b, c, d], [[0, 1, 2, 3]], [[(u, o), (u, o + L / 2.6), (u + e, o + L / 2.6), (u + e, o)]], CLAY())


def beam(B, a, b, w, h, tint):
    """a squared timber from a to b, w wide, h high"""
    a, b = Vector(a), Vector(b)
    t = (b - a).normalized()
    s = t.cross(Vector((0, 0, 1)))
    s = (s.normalized() if s.length > .05 else Vector((1, 0, 0))) * (w / 2)
    v = s.cross(t).normalized() * (h / 2)
    with B.paint(tint, .06):
        for p, q in ((s, v), (v, -s), (-s, -v), (-v, s)):
            board(B, [a + p - q, b + p - q, b + p + q, a + p + q])
        for e, k in ((a, -1), (b, 1)):
            c = [e + s + v, e - s + v, e - s - v, e + s - v]
            B.raw(c if k > 0 else c[::-1], [[0, 1, 2, 3]], [[(.55, 0), (.6, 0), (.6, .05), (.55, .05)]], CLAY())


def tiled(B, P, lo, hi, over=.0, tint=(1, 1, 1), step=.26, clip=None, high=False):
    """a slope of barrel tiles: P(u, t) -> point (t = metres up the slope, 0 at the eaves), d = height over it by the normal; u from lo to hi; clip(u) = how far up"""
    n = max(1, round((hi - lo) / step))
    s = (hi - lo) / n
    r = B.rng
    pr = [(-.5, 0), (-.36, .012), (-.20, .085), (0, .115), (.20, .085), (.36, .012), (.5, 0)] if B.fine else [(-.5, .04), (.5, .04)]
    if high and B.fine:                                 # roofs nobody comes near
        pr = [(-.5, 0), (-.24, .075), (0, .115), (.24, .075), (.5, 0)]
    m = CLAY()
    if not B.fine:
        n, s = max(1, n // 6), (hi - lo) / max(1, n // 6)
    with B.paint(tint, .05):
        for i in range(n):
            c = lo + s * (i + .5)
            L0, L1 = (clip(c - s / 2), clip(c + s / 2)) if clip else (P.L, P.L)
            if max(L0, L1) < .1:
                continue
            k = r.randrange(8) / 16
            wd = 1 / 16 if B.fine else 6 / 16
            if not B.fine:
                k = r.randrange(3) / 16
            o = r.random()
            V, F, U = [], [], []
            for q, h in pr:
                L = L0 + (L1 - L0) * (q + .5)
                V += [P(c + q * s, -over, h), P(c + q * s, L, h)]
            for j in range(len(pr) - 1):
                F.append([2 * j, 2 * j + 2, 2 * j + 3, 2 * j + 1])
                a, b = k + wd * (pr[j][0] + .5), k + wd * (pr[j + 1][0] + .5)
                U.append([(a, o), (b, o), (b, o + (L1 + over) / 4.16), (a, o + (L0 + over) / 4.16)])
            B.raw(V, F, U, m)
            if B.fine and not high:          # the open end of the tile at the eaves
                e = [P(c + q * s, -over, h) for q, h in pr[1:-1]]
                g = [P(c + q * s, -over, max(0, h - .02) * .8) for q, h in pr[1:-1]]
                B.raw(e + g, [[j, j + 5, j + 6, j + 1] for j in range(4)], [[(k, 0), (k, .01), (k + .02, .01), (k + .02, 0)]] * 4, m)


def ridge(B, pts, r):
    """a row of tiles over a ridge: half a pipe along the points"""
    f = B.fine
    n = 6 if f else 3
    for a, b in zip(pts, pts[1:]):
        a, b = Vector(a), Vector(b)
        t = (b - a).normalized()
        s = t.cross(Vector((0, 0, 1))).normalized()
        v = s.cross(t)
        k, o = B.rng.randrange(8) / 16, B.rng.random()
        L = (b - a).length
        q = [(math.cos(math.pi * i / n), math.sin(math.pi * i / n)) for i in range(n + 1)]
        V = [p + s * r * c + v * r * e for p in (a, b) for c, e in q]
        B.raw(V, [[i, i + n + 1, i + n + 2, i + 1] for i in range(n)], [[(k + i / n / 16, o), (k + i / n / 16, o + L / 4.16), (k + (i + 1) / n / 16, o + L / 4.16), (k + (i + 1) / n / 16, o)] for i in range(n)], CLAY())


class Slope:
    """plane from the eaves (a to b) up towards c, for tiled()"""

    def __init__(self, a, b, top):
        self.a, self.t = Vector(a), (Vector(b) - Vector(a))
        self.W = self.t.length
        self.t /= self.W
        u = Vector(top) - self.a
        u -= self.t * u.dot(self.t)
        self.L = u.length
        self.u = u / self.L
        self.n = self.t.cross(self.u)

    def __call__(self, u, t, d=0.0):
        return tuple(self.a + self.t * u + self.u * t + self.n * d)


# ------------------------------------------------------------------ parts of the basilica

def urn(B, x, y, z, k=1.0, seg=8):
    with B.paint(OR, .03):
        B.box((x, y, z + .10 * k), (.50 * k, .50 * k, .20 * k), A(), faces="xXyYZ")
        B.lathe([(.16 * k, .20 * k), (.12 * k, .28 * k), (.24 * k, .50 * k), (.25 * k, .62 * k), (.15 * k, .74 * k), (.18 * k, .80 * k), (.10 * k, .92 * k), (.12 * k, 1.0 * k), (.0, 1.22 * k)], A(), seg, (x, y, z))


def obelisk(B, x, y, z, k=1.0):
    with B.paint(OR, .03):
        for a, b, c in ((.60, 0, .14), (.46, .14, .30), (.54, .30, .40)):
            B.box((x, y, z + (b + c) / 2 * k), (a * k, a * k, (c - b) * k), A(), faces="xXyYzZ" if a > .5 else "xXyY")
        B.lathe([(.27 * k, .40 * k), (.13 * k, 1.05 * k), (.0, 1.12 * k)], A(), 4, (x, y, z), phase=45)


def strip(B, w, u, z0, z1, d, W=.56, base=True):
    """a pilaster with a strip of blocks and masks"""
    o = .16
    with B.paint(W2, .03):
        w.slab(u - W / 2, u + W / 2, z0, z1, d, d + o, A(), "FLR")
    with B.paint(OR, .03):
        if base:
            w.slab(u - W * .60, u + W * .60, z0, z0 + .26, d, d + o + .08, A(), "FLRT")
        w.slab(u - W * .60, u + W * .60, z1 - .14, z1, d, d + o + .10, A(), "FLRB")
    a, b = z0 + (.28 if base else 0), z1 - .16
    n = max(1, round((b - a) / (2.30 * W / .56)))
    for i in range(n):
        orn(B, w, "md_strip", u, a + (b - a) * i / n, W, (b - a) / n, d + o, .9)


def twisted(B, x, y, z0, z1, r):
    """column on a pedestal: a ring of carving below, the shaft wound like a rope, leaves on top"""
    f = B.fine
    hc = 2.3 * r
    zc, z3 = z1 - hc, z0 + (z1 - z0) * .27
    with B.paint(OR, .03):
        B.lathe([(r * 1.36, 0), (r * 1.40, .06), (r * 1.34, .12), (r * 1.14, .15), (r * 1.12, .19), (r * 1.24, .23), (r * 1.22, .28), (r * 1.05, .31)], A(), 16, (x, y, z0))
        B.lathe([(r * 1.04, z0 + .30), (r * 1.04, z3 - .05), (r * 1.18, z3 - .04), (r * 1.20, z3 + .03), (r * 1.0, z3 + .06)], A(), 16, (x, y, 0))
        if f:
            na, nz = 16, 18
            z4 = zc - .02

            def P(i, j):
                a, z = 2 * math.pi * i / na, z3 + .05 + (z4 - z3 - .05) * j / nz
                t = 5 * a - (z - z3) * 5.2 / (r * 2)
                q = r * (1.0 - .06 * j / nz) * (.98 + .075 * math.cos(t))
                return (x + q * math.cos(a), y + q * math.sin(a), z)
            B.grid(lambda u, v: P(round(u * na), round(v * nz)), na, nz, A(), lambda u, v: (u * 2 * math.pi * r, v * (z4 - z3)), closed_u=True)
        else:
            B.lathe([(r, z3 + .05), (r * .94, zc)], A(), 14, (x, y, 0))
        B.corinthian(x, y, zc, hc, r * .92, A(), n=6)
    if f:
        w = Round(B, x, y, r * 1.04, 180, 360, .3)
        frieze(B, w, 0, w.L, z0 + .34, z3 - z0 - .42, 0, "md_dia")


def niche(B, w, c, h, z0, zs, d, ul, ur, zt):
    """round niche with a shell in its head; the wall round it from ul to ur, z0 to zt"""
    f = B.fine
    with B.paint(W1, .03):
        w.arch(c - h, c + h, z0, zs, A(), .06, None, ul, ur, zt, d=d, n=12 if f else 6)
    n, k = (10, 5) if f else (5, 2)
    with B.paint(W2, .03):
        q = lambda i, r=1.0: (c - h * r * math.cos(math.pi * i / n), d - .06 - .72 * h * r * math.sin(math.pi * i / n))
        V = [w.P(u, z, e) for z in (z0, zs) for u, e in (q(i) for i in range(n + 1))]
        B.raw(V, [[i, i + 1, i + n + 2, i + n + 1] for i in range(n)], [[(i * h * 3 / n, z0), ((i + 1) * h * 3 / n, z0), ((i + 1) * h * 3 / n, zs), (i * h * 3 / n, zs)] for i in range(n)], A())
        V = []
        for j in range(k + 1):
            e = math.pi / 2 * j / k
            for i in range(n + 1):
                b = 1 - (.10 if i % 2 else 0) * math.cos(e) * (1 if 0 < i < n else 0)
                u, g = c - h * math.cos(math.pi * i / n) * math.cos(e) * b, d - .06 - .72 * h * math.sin(math.pi * i / n) * math.cos(e) * b
                V.append(w.P(u, zs + h * math.sin(e), g))
        B.raw(V, [[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i] for j in range(k) for i in range(n)], [[(0, 0), (.1, 0), (.1, .1), (0, .1)]] * (k * n), A())
        w.slab(c - h, c + h, z0 - .001, z0, d - .8 * h, d, A(), "T")
    with B.paint(OR, .03):
        rim(B, w, [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 12 if f else 6)[1:-1] + [(c + h, zs), (c + h, z0)], [(0, d - .02), (.0, d + .05), (.07, d + .07), (.10, d + .11), (.17, d + .11), (.18, d)], A())


def broken(xs, y, out, hw, x0, x1):
    """line of an entablature that steps forward over the columns at xs"""
    P = [(x0, y)]
    for x in xs:
        P += [(x - hw, y), (x - hw, y - out), (x + hw, y - out), (x + hw, y)]
    P.append((x1, y))
    return [p for i, p in enumerate(P) if i == 0 or math.dist(p, P[i - 1]) > 1e-3]


def entab(B, P, z, h, caps=False):
    """frieze and cornice, h high"""
    with B.paint(OR, .03):
        B.band(P, [(.0, z), (.06, z + .04), (.06, z + h * .16), (.0, z + h * .18), (.0, z + h * .56), (.06, z + h * .60), (.10, z + h * .66), (.26, z + h * .74), (.30, z + h * .86), (.38, z + h * .92), (.40, z + h), (-.3, z + h + .04)], A(), closed=False)


DOOR = col("#4e2a1c")


def leaves(B, w, c, h, z0, zs, d, kind):
    """a pair of doors of dark wood under a round head, with raised panels"""
    f = B.fine
    with B.paint(DOOR, .04):
        q = [w.P(c - h, z0, d), w.P(c + h, z0, d), w.P(c + h, zs, d), w.P(c - h, zs, d)]
        B.raw(q, [[0, 1, 2, 3]], [[(.5, 0), (1.0, 0), (1.0, (zs - z0) / 2.6), (.5, (zs - z0) / 2.6)]], CLAY())
        p = arc(c, zs, h, 0, 180, 14 if f else 7)
        B.raw([w.P(a, b, d) for a, b in p], [list(range(len(p)))], [[(.5 + (a - c + h) / (2 * h) * .5, (b - zs) / 2.6) for a, b in p]], CLAY())
        if not f:
            return
        pr = [(0, d), (.0, d + .035), (.035, d + .045), (.05, d + .02), (.075, d + .012)]
        g = lambda path: rim(B, w, path, pr, CLAY(), closed=True)
        w.slab(c - .025, c + .025, z0, zs + (h if kind else 0), d, d + .05, CLAY(), "FLR")
        w.slab(c - h, c + h, zs - .06, zs + .06, d, d + .06, CLAY(), "FTB")
        H = zs - z0 - .1
        for s in LR:
            X = lambda t: c + s * (.05 + t * (h - .10))
            Z = lambda t: z0 + .10 + t * (H - .16)
            path = lambda pts: g([(X(a), Z(b)) for a, b in (pts if s > 0 else pts[::-1])])
            if kind:                                    # side doors: eight-cornered stars between small squares
                for zz in (.02, .88):
                    for x in (.05, .54):
                        path([(x, zz), (x + .40, zz), (x + .40, zz + .10), (x, zz + .10)])
                for m in (.33, .68):
                    path([(.08, m - .16), (.36, m - .10), (.36, m + .10), (.08, m + .16)])
                    path([(.60, m - .09), (.94, m - .15), (.94, m + .15), (.60, m + .09), (.48, m)])
                    path([(.16, m - .185), (.86, m - .185), (.62, m - .125), (.40, m - .125)])
            else:                                       # main doors: quatrefoils
                for zz, k in ((.04, .15), (.30, .32), (.72, .24)):
                    m = zz + k / 2 + .02
                    path([(.50, m - k * .46), (.62, m - k * .28), (.78, m - k * .22), (.92, m), (.78, m + k * .22), (.62, m + k * .28), (.50, m + k * .46), (.38, m + k * .28), (.22, m + k * .22), (.08, m), (.22, m - k * .22), (.38, m - k * .28)])
                    path([(.03, m - k * .5), (.30, m - k * .5), (.03, m - k * .22)])
                    path([(.97, m + k * .5), (.70, m + k * .5), (.97, m + k * .22)])
                    path([(.03, m + k * .5), (.03, m + k * .22), (.30, m + k * .5)])
                    path([(.97, m - k * .5), (.97, m - k * .22), (.70, m - k * .5)])
        for i in range(6 if kind else 7):               # rays in the head
            n = 6 if kind else 7
            a0, a1 = 180 * (i + .12) / n, 180 * (i + .88) / n
            pp = arc(c, zs + .06, h * .86, a0, a1, 3) + arc(c, zs + .06, h * .46, a1, a0, 3)
            g(pp)
        for s in LR:
            B.sphere(w.P(c + s * .10, z0 + 1.05, d + .09), .035, IRON(), 8, 5)


# ------------------------------------------------------------------ the front between the towers

def lower(B):
    f = B.fine
    X = 5.65
    w = Wall(B, (-X, FY1), (X, FY1))
    c = X
    ZS, RI = 5.45, 1.25                                 # main door
    R1 = 2.32
    # the wall with the great arch, two niches
    with B.paint(W1, .03):
        A_ = w.arch(c - R1, c + R1, HP, ZS, A(), .10, None, c - 2.55, c + 2.55, 8.6, n=24 if f else 10, sill=False)
        for s in LR:
            a, b = (c + 2.55, 2 * X) if s > 0 else (0, c - 2.55)
            m = c + s * 3.85
            w.rect(a, b, HP, 4.9, A())
            w.rect(a, b, 7.6, 8.6, A())
            niche(B, w, m, .37, 4.9, 6.35, 0, a, b, 7.6)
            orn(B, w, "md_low", m, 3.62, 1.12, 1.12, .02)
            orn(B, w, "md_shell", m, 6.88, 1.0, .50, .06)
            with B.paint(OR, .03):
                w.slab(m - .62, m + .62, 6.74, 6.88, 0, .16, A(), "FLRTB")
                w.slab(m - .60, m + .60, 4.76, 4.90, 0, .14, A(), "FLRTB")
                rim(B, w, [(m - .64, 3.50), (m + .64, 3.50), (m + .64, 4.72), (m - .64, 4.72)], [(0, .0), (.0, .05), (.06, .05), (.09, .01)], A(), closed=True)
        for s in LR:                                    # returns to the towers
            Wall(B, (s * X, FY1) if s > 0 else (-X, FY2 + .1), (s * X, FY2 + .1) if s > 0 else (-X, FY1)).rect(0, abs(FY2 + .1 - FY1), HP - .2, 9.05, A())
    # orders of the arch
    path = [(c - RI, HP), (c - RI, ZS)] + arc(c, ZS, RI, 180, 0, 24 if f else 10)[1:-1] + [(c + RI, ZS), (c + RI, HP)]
    with B.paint(OR, .02):
        rim(B, w, path, [(0, -1.25), (0, -.98), (.05, -.93), (.10, -.96), (.13, -.86), (.42, -.80), (.45, -.70), (.52, -.66), (.58, -.72), (.62, -.60), (.66, -.40), (.78, -.32), (.84, -.38), (.90, -.20), (1.00, -.10), (1.04, .06), (1.12, .10), (1.20, .04), (1.22, -.02)], A())
    b = Bow(w, c, ZS, RI + .13)
    frieze(B, b, 0, b.L, .02, .26, -.83)
    for s in LR:
        t = Tilt(w, c + s * (RI + .275) - (-1 if s > 0 else 1) * 0 + .13, HP + .9, 90)
        frieze(B, t, 0, ZS - HP - .95, 0, .26, -.83)
        with B.paint(OR, .02):
            w.slab(c + s * (RI + .28) - .19, c + s * (RI + .28) + .19, HP, HP + .85, -.95, -.74, A(), "FLRT")
            w.slab(c + s * (RI + .28) - .19, c + s * (RI + .28) + .19, ZS - .10, ZS + .06, -.95, -.72, A(), "FLRTB")
    if f:
        n = 27                                          # a hem of small lobes inside
        for i in range(n):
            e = math.pi * (i + .5) / n
            B.sphere(w.P(c - (RI + .02) * math.cos(e), ZS + (RI + .02) * math.sin(e), -.95), .055, A(), 6, 4)
    leaves(B, w, c, RI, HP, ZS, -1.24, 0)
    # columns on pedestals
    XS = (-4.9, -2.8, 2.8, 4.9)
    for x in XS:
        with B.paint(OR, .03):
            y = FY1 - .30
            B.box((x, y + .15, (HP + 3.3) / 2), (.78, .92, 3.3 - HP), A(), faces="xXyZ")
            for z0, z1, e in ((HP, HP + .22, .12), (HP + .22, HP + .30, .06), (3.06, 3.14, .05), (3.14, 3.30, .11)):
                B.box((x, y + .15, (z0 + z1) / 2), (.78 + 2 * e, .92 + 2 * e, z1 - z0), A(), faces="xXyzZ")
            q = Wall(B, (x - .39, y - .31), (x + .39, y - .31))
            rim(B, q, [(.12, 2.12), (.66, 2.12), (.66, 2.96), (.12, 2.96)], [(0, 0), (0, .03), (.05, .03), (.08, -.0)], A(), closed=True)
        if f:
            with B.paint(col("#3a3a3a"), 0):
                for a, bb, z0, z1 in ((.365, .415, 2.38, 2.72), (.29, .49, 2.55, 2.61)):
                    q.rect(a, bb, z0, z1, DARK(), .006)
        twisted(B, x, FY1 - .30, 3.30, 7.72, .235)
    # entablature, broken in the middle by the hood
    for s in LR:
        xs = [q for q in XS if q * s > 0]
        P = broken(sorted(xs), FY1, .62, .36, *((2.0, X) if s > 0 else (-X, -2.0)))
        if s > 0:
            P.append((X, FY2))
        else:
            P.insert(0, (-X, FY2))
        entab(B, P, 7.72, 1.30)
        frieze(B, w, c + s * 3.85 - .62, c + s * 3.85 + .62, 8.02, .36, .02)
        for x in xs:
            q = Wall(B, (x - .36, FY1 - .62), (x + .36, FY1 - .62))
            orn(B, q, "md_med", .36, 8.0, .42, .42, 0)
            obelisk(B, x, FY1 - .22, 9.05 + .62, 1.0)
            with B.paint(OR, .03):
                B.box((x, FY1 - .22, 9.36), (.66, .66, .62), A(), faces="xXyY")
                B.box((x, FY1 - .22, 9.63), (.78, .78, .10), A(), faces="xXyYzZ")
        m = c + s * 3.85
        if f:
            solid(B, w, Poly([(m - .85, 9.0), (m + .85, 9.0), (m + .80, 9.55), (m + .52, 10.2), (m + .2, 10.55), (m - .2, 10.55), (m - .52, 10.2), (m - .80, 9.55)]), -.10, .12, A(), A())
        orn(B, w, "md_crest", m, 9.02, 1.72, 1.68, .12)
    # the hood over the arch, and the shrine on it
    y = .34
    H = [(0, 13.75), (.26, 13.7), (.34, 13.35), (.62, 13.15), (.74, 12.75), (.98, 12.5), (1.06, 12.12), (1.42, 11.86), (1.72, 11.78), (1.78, 11.45), (1.62, 11.3), (1.66, 9.9), (1.95, 9.75), (2.05, 9.35), (2.30, 8.95), (2.36, 8.45), (2.1, 8.1), (1.7, 7.6)]
    in_ = [(x, z) for x, z in arc(0, ZS, R1 - .02, 45, 90, 6)]
    g = orient(Poly(H + in_ + [(-x, z) for x, z in in_[::-1]] + [(-x, z) for x, z in H[::-1]]).buffer(0))
    from shapely import affinity
    g = affinity.translate(g, c, 0)
    hole = Poly([(c - .40, 10.0), (c + .40, 10.0), (c + .40, 11.1)] + arc(c, 11.1, .40, 0, 180, 10)[1:-1] + [(c - .40, 11.1)])
    with B.paint(W1, .03):
        solid(B, w, g.difference(sbox(c - .56, 9.9, c + .56, 11.8)), -.30, y, A(), A())
        niche(B, w, c, .40, 10.0, 11.1, y, c - .56, c + .56, 11.8)
        w.rect(c - .56, c + .56, 9.9, 10.0, A(), y)
        if f:
            v = Tilt2(w)                                 # its back, before the window
            shape(B, v, [(2 * X - a, b_) for a, b_ in list(g.exterior.coords)[:-1]], A(), .30)
    edge = [(c + x, z) for x, z in H]
    with B.paint(OR, .02):
        co = [(-.22, y), (-.22, y + .06), (-.14, y + .10), (-.10, y + .20), (.02, y + .26), (.05, y + .20), (.05, -.30)]
        rim(B, w, [(2 * c - x, z) for x, z in edge[::-1]] + edge[1:], [(a, d) for a, d in co], A())
        w.slab(c - .62, c + .62, 9.84, 10.0, y, y + .20, A(), "FLRTB")
    orn(B, w, "md_cart", c, 7.62, 1.75, 1.75, y + .06, 1.1)
    for s in LR:
        orn(B, w, "md_vol", c + s * 1.22, 8.72, .86, .86, y + .05, 1.3, s > 0)
        orn(B, w, "md_vol", c + s * 2.16, 7.86, 1.0, 1.0, y + .03, 1.5, s > 0)
        orn(B, w, "md_drop", c + s * 2.28, 6.55, .46, 1.35, .06, 1.2)
        strip(B, w, c + s * .84, 9.75, 11.85, y, .40)
        strip(B, w, c + s * 1.62, 9.7, 11.3, y, .30)
        orn(B, w, "md_panel", c + s * 1.24, 9.95, .40, 1.35, y + .01)
        orn(B, w, "md_vol", c + s * .48, 12.0, .52, .52, y + .05, 1.2, s > 0)
    orn(B, w, "md_shell", c, 12.55, 1.0, .72, y + .05, 1.2)
    urn(B, 0, FY1 - .05, 13.72, .85)


def window_(B, w, c, G, z0, d):
    """glass with leads and bars behind the outline G (from the left foot over the top to the right foot)"""
    u0, u1 = min(p[0] for p in G), max(p[0] for p in G)
    z1 = max(p[1] for p in G)
    B.raw([w.P(a, b, d) for a, b in G[::-1]], [list(range(len(G)))], [[((a - u0) / (u1 - u0) * .5, (b - z0) / (z1 - z0)) for a, b in G[::-1]]], GL())
    if not B.fine:
        return
    P = Poly(G)
    from shapely.geometry import LineString
    with B.paint(col("#4a4640"), 0):
        n = max(2, round((u1 - u0) / .30))
        for i in range(1, n):
            u = u0 + (u1 - u0) * i / n
            q = P.intersection(LineString([(u, z0 - 1), (u, z1 + 1)])).bounds
            if q:
                w.slab(u - .012, u + .012, q[1], q[3], d + .02, d + .05, DARK(), "FLR")
        n = max(2, round((z1 - z0) / .52))
        for i in range(1, n):
            z = z0 + (z1 - z0) * i / n
            q = P.intersection(LineString([(u0 - 1, z), (u1 + 1, z)])).bounds
            if q:
                w.slab(q[0], q[2], z - .014, z + .014, d + .02, d + .06, DARK(), "FTB")


def upper(B):
    f = B.fine
    X = 5.75
    w = Wall(B, (-X, FY2), (X, FY2))
    c = X
    # great window with a head of curves and corners
    G0 = [(1.12, 11.0), (1.12, 15.25), (1.10, 15.45), (.96, 15.62), (.84, 15.68), (.82, 15.90), (.74, 16.12), (.58, 16.34), (.34, 16.50), (0, 16.56)]
    if not f:
        G0 = [G0[i] for i in (0, 1, 4, 6, 9)]
    G = [(c - x, z) for x, z in G0] + [(c + x, z) for x, z in G0[-2::-1]]
    fr = [(1.72, 11.0), (1.72, 15.5), (1.5, 16.05), (1.25, 16.25), (1.12, 16.75), (.72, 17.12), (0, 17.25)]
    Fr = [(c - x, z) for x, z in fr] + [(c + x, z) for x, z in fr[-2::-1]]
    with B.paint(W1, .03):
        g = sbox(c - 2.3, 9.0, c + 2.3, 18.4).difference(Poly(Fr))
        shape(B, w, [list(r.coords)[:-1] for q in getattr(orient(g), "geoms", [orient(g)]) for r in (q.exterior, *q.interiors)], A(), 0)
        for s in LR:
            a, b = (c + 2.3, 2 * X) if s > 0 else (0, c - 2.3)
            m = c + s * 3.65
            w.rect(a, b, 8.6, 13.7, A())
            w.rect(a, b, 16.3, 18.4, A())
            niche(B, w, m, .46, 13.7, 15.15, 0, a, b, 16.3)
            orn(B, w, "md_apron", m, 12.35, 1.34, 1.40, .0, 1.5)
            orn(B, w, "md_low", m, 16.25, 1.45, .86, .02)
            orn(B, w, "md_med", m, 11.42, .82, .82, .02)
            for q in LR:
                orn(B, w, "md_corner", m + q * .52, 15.35, .46, .72, .02, 1.2, q > 0)
            frieze(B, w, m - .66, m + .66, 17.62, .36, .02)
    with B.paint(OR, .02):                              # splay and mouldings round the window
        n = len(G)
        dd = -.62
        V = [w.P(a, b, dd) for a, b in G] + [w.P(a, b, -.04) for a, b in Fr]
        # between the two outlines: triangles by nearest partner
        i = j = 0
        F = []
        m = len(Fr)
        while i < n - 1 or j < m - 1:
            if j == m - 1 or (i < n - 1 and math.dist(G[i + 1], Fr[j]) - .02 * (m - j) < math.dist(G[i], Fr[j + 1])):
                F.append([i, i + 1, n + j])
                i += 1
            else:
                F.append([i, n + j + 1, n + j])
                j += 1
        P2 = G + Fr
        F = [q if (P2[q[1]][0] - P2[q[0]][0]) * (P2[q[2]][1] - P2[q[0]][1]) - (P2[q[2]][0] - P2[q[0]][0]) * (P2[q[1]][1] - P2[q[0]][1]) > 0 else q[::-1] for q in F]
        B.raw(V, F, [[P2[k] for k in q] for q in F], A())
        rim(B, w, Fr, [(-.02, -.05), (.0, .05), (.07, .09), (.12, .06), (.20, .06), (.24, .12), (.32, .12), (.35, .0)], A())
        rim(B, w, G, [(0, dd - .10), (0, dd + .02), (.05, dd + .06), (.10, dd + .03)], A())
    window_(B, w, c, G, 11.0, dd - .06)
    # pedestals, twisted columns
    XS = (-4.72, -2.62, 2.62, 4.72)
    for x in XS:
        y = FY2 - .30
        with B.paint(OR, .03):
            B.box((x, y + .12, 11.95), (.74, .84, 1.5), A(), faces="xXyZ")
            for z0, z1, e in ((11.05, 11.30, .11), (12.42, 12.50, .05), (12.50, 12.70, .11)):
                B.box((x, y + .12, (z0 + z1) / 2), (.74 + 2 * e, .84 + 2 * e, z1 - z0), A(), faces="xXyzZ")
            q = Wall(B, (x - .37, y - .30), (x + .37, y - .30))
            rim(B, q, [(.12, 11.44), (.62, 11.44), (.62, 12.30), (.12, 12.30)], [(0, 0), (0, .03), (.05, .03), (.08, 0)], A(), closed=True)
        twisted(B, x, y, 12.70, 17.40, .215)
    with B.paint(OR, .03):
        for s in LR:
            m = c + s * 3.67
            w.slab(m - .72, m + .72, 12.42, 12.62, 0, .16, A(), "FLRTB")
        w.slab(0, 2 * X, 10.7, 11.05, 0, .34, A(), "FTB")
    for s in LR:
        xs = sorted(q for q in XS if q * s > 0)
        P = broken(xs, FY2, .60, .34, *((2.15, X) if s > 0 else (-X, -2.15)))
        entab(B, P, 17.40, 1.30)
        for x in xs:
            q = Wall(B, (x - .34, FY2 - .60), (x + .34, FY2 - .60))
            orn(B, q, "md_med", .34, 17.62, .42, .42, 0)
    # shield over the window, with volutes, under the saint
    orn(B, w, "md_cart", c, 17.55, 2.1, 2.2, .10, 1.3)
    for s in LR:
        orn(B, w, "md_vol", c + s * 1.22, 17.35, 1.0, 1.0, .10, 1.4, s > 0)
        orn(B, w, "md_vol", c + s * .78, 19.45, .56, .56, .12, 1.3, s < 0)
        orn(B, w, "md_drop", c + s * 1.92, 15.3, .55, 1.5, .02, 1.3)
        orn(B, w, "md_corner", c + s * 1.55, 16.3, 1.0, 1.1, .02, 1.2, s < 0)


GAB = [(0, 24.35), (.26, 24.3), (.34, 23.9), (.56, 23.72), (.80, 23.36), (.84, 23.0), (1.02, 22.72), (1.36, 22.60), (1.62, 22.28), (1.70, 21.92), (2.02, 21.72), (2.12, 21.58), (2.84, 21.52), (2.96, 21.26), (3.28, 21.12), (3.62, 20.86), (3.92, 20.36),
       (4.08, 19.86), (4.34, 19.62), (4.40, 19.36), (5.45, 19.30)]


def gable_(B):
    f = B.fine
    X = 5.75
    w = Wall(B, (-X, FY2 + .12), (X, FY2 + .12))
    c, T = X, .95
    H = GAB if f else [GAB[i] for i in (0, 2, 5, 9, 12, 16, 18, 20)]
    g = Poly([(c - x, z) for x, z in H] + [(c + x, z) for x, z in H[::-1]] + [(c + 5.45, 18.4), (c - 5.45, 18.4)]).buffer(0)
    g = orient(g).difference(sbox(c - .56, 19.9, c + .56, 22.35))
    with B.paint(W1, .03):
        shape(B, w, [list(r.coords)[:-1] for q in getattr(g, "geoms", [g]) for r in (q.exterior, *q.interiors)], A(), 0, step=1.2)
        v = Tilt2(w)
        shape(B, v, [(2 * X - a, b) for a, b in ([(c - x, z) for x, z in H] + [(c + x, z) for x, z in H[::-1]] + [(c + 5.45, 14.2), (c - 5.45, 14.2)])], A(), T)
        niche(B, w, c, .42, 19.95, 21.65, 0, c - .56, c + .56, 22.35)
    path = [(c - x, z) for x, z in H[::-1]] + [(c + x, z) for x, z in H[1:]]
    with B.paint(OR, .02):
        rim(B, w, path, [(-.26, 0), (-.26, .06), (-.17, .10), (-.13, .20), (.03, .27), (.07, .20), (.07, -T - .10), (-.10, -T - .10), (-.10, -T)], A())
        w.slab(c - .60, c + .60, 19.78, 19.95, 0, .30, A(), "FLRTB")
    orn(B, w, "md_saint", c, 19.95, .84, 2.02, -.16, 1.4)
    orn(B, w, "md_crown", c, 22.42, 1.15, 1.75, .04, 1.2)
    for s in LR:
        strip(B, w, c + s * 1.12, 19.45, 21.75, .0, .48)
        strip(B, w, c + s * 2.48, 18.75, 21.35, .0, .56)
        orn(B, w, "md_panel", c + s * 1.80, 19.25, .82, 1.75, .01, 1.2)
        orn(B, w, "md_corner", c + s * 3.45, 18.85, 1.25, 1.55, .01, 1.2, s < 0)
        orn(B, w, "md_vol", c + s * .92, 22.42, .72, .72, .05, 1.3, s < 0)
        orn(B, w, "md_vol", c + s * 1.55, 21.72, .62, .62, .05, 1.3, s < 0)
        orn(B, w, "md_vol", c + s * 4.12, 19.0, .60, .60, .05, 1.3, s < 0)
        x = s * 2.48
        with B.paint(OR, .03):
            B.box((x, FY2 - .02, 21.55), (.80, .62, .16), A(), faces="xXyYzZ")
        obelisk(B, x, FY2 - .02, 21.63, 1.15)
        urn(B, s * 4.72, FY2 - .22, 18.74, 1.45)
    urn(B, 0, FY2 + .30, 24.32, 1.0)


# ------------------------------------------------------------------ towers

def side_door(B, w, c):
    """small door at the foot of a tower between two smooth columns, a cherub over it"""
    f = B.fine
    h, zs = 1.05, 4.85
    with B.paint(W1, .03):
        w.arch(c - h - .42, c + h + .42, HP, zs, A(), .06, None, 0, w.L, 9.0, n=16 if f else 8, sill=False)
    path = [(c - h, HP), (c - h, zs)] + arc(c, zs, h, 180, 0, 16 if f else 8)[1:-1] + [(c + h, zs), (c + h, HP)]
    with B.paint(OR, .02):
        rim(B, w, path, [(0, -.75), (0, -.20), (.05, -.14), (.12, -.13), (.15, -.04), (.20, .05), (.30, .08), (.38, .05), (.43, -.02)], A())
        w.slab(c - .16, c + .16, zs + h - .02, zs + h + .52, -.05, .20, A(), "FLRB")
    leaves(B, w, c, h, HP, zs, -.70, 1)
    P = w.P
    for s in LR:
        q = P(c + s * 1.92, 0, .30)
        with B.paint(OR, .03):
            B.box((q[0], q[1], HP + .25), (.74, .74, .5), A(), faces="xXyYZ")
            B.lathe([(.34, HP + .5), (.36, HP + .58), (.30, HP + .66), (.31, HP + .72), (.265, HP + .78), (.26, 3.35), (.29, 3.37), (.29, 3.45), (.255, 3.47), (.235, 5.35), (.27, 5.38), (.27, 5.44), (.24, 5.46), (.25, 5.60), (.34, 5.74)], A(), 16, (q[0], q[1], 0))
            B.box((q[0], q[1], 5.80), (.70, .70, .12), A(), faces="xXyYzZ")
            B.box((q[0], q[1] + .08, 6.12), (.58, .62, .52), A(), faces="xXyY")
            for z0, z1, e in ((6.38, 6.46, .34), (6.46, 6.58, .42), (6.58, 6.72, .50)):
                B.box((q[0], q[1] + .06, (z0 + z1) / 2), (2 * e, 2 * e, z1 - z0), A(), faces="xXyYzZ")
        if f:
            r = Round(B, q[0], q[1], .255, 200, 340, .2)
            orn(B, r, "md_low", r.L / 2, 2.72, .62, .60, .0, .8)
            orn(B, r, "md_shell", r.L / 2, 5.0, .55, .34, .0, .7)
        obelisk(B, q[0], q[1] + .06, 6.72, .95)
        orn(B, w, "md_med", c + s * 1.32, 5.62, .52, .52, .01)
    with B.paint(OR, .02):
        w.slab(c - 1.62, c + 1.62, 6.38, 6.60, 0, .16, A(), "FTB")
    orn(B, w, "md_side", c, 6.46, 3.35, 2.25, .06, 1.4)


def shaft(B, s, north):
    """the plain foot of a tower"""
    f = B.fine
    h = TH
    P = [(-h, -h), (h, -h), (h, h), (-h, h)]
    for i in range(4):
        w = Wall(B, P[i], P[(i + 1) % 4])
        c = w.L / 2
        if i == 0:
            side_door(B, w, c)
            z = 9.0
        else:
            with B.paint(W1, .03):
                w.rect(0, w.L, -1, 9.0, A())
            z = 9.0
        with B.paint(W1, .03):
            zw = (10.9, 12.5) if i == 0 else None
            u = c + .1
            sl = [(c - .55, c - .25), (c + .25, c + .55)]
            if zw:
                w.rect(0, u - .40, z, 13.0, A()), w.rect(u + .40, w.L, z, 13.0, A()), w.rect(u - .40, u + .40, z, zw[0], A()), w.rect(u - .40, u + .40, zw[1], 13.0, A())
                w.reveal(u - .40, u + .40, *zw, 0, -.40, A())
                if north:
                    B.window(w, u - .40, u + .40, *zw, -.36, [(.1, .1), (.2, .1), (.2, .3), (.1, .3)], DARK(), col("#4a4640"), (.25, .5, .75), (.2, .4, .6, .8), .03, .04, GL(), .02)
                else:
                    w.rect(u - .40, u + .40, *zw, A(), -.36)
            else:
                w.rect(0, w.L, z, 13.0, A())
            for a, b in ((0, sl[0][0]), (sl[0][1], sl[1][0]), (sl[1][1], w.L)):
                w.rect(a, b, 16.5, 18.0, A())
            for a, b in sl:
                w.reveal(a, b, 16.5, 18.0, 0, -.40, A())
                w.rect(a, b, 16.5, 18.0, DARK(), -.40)
            w.rect(0, w.L, 13.0, 16.5, A())
            w.rect(0, w.L, 18.0, 18.6, A())
        if f and i != 3:
            with B.paint(W1):                           # soot and rain under the cornice
                o = B.rng.uniform(0, 3)
                w.rect(0, w.L, 18.6, 20.0, ST(), 0, [(o, .4), (o + w.L, .4), (o + w.L, 3.2), (o, 3.2)])
        else:
            with B.paint(W2):
                w.rect(0, w.L, 18.6, 20.0, A())
        orn(B, w, "md_cart", c, 18.05, 2.35, 2.35, .06, 1.4)
        with B.paint(OR, .02):
            for t in LR:                                # string course that turns down at its ends
                a, b = (c + 1.05, w.L - .55) if t > 0 else (.55, c - 1.05)
                w.slab(a, b, 19.10, 19.28, 0, .12, A(), "FLRTB")
                e = b if t > 0 else a
                w.slab(e - .12, e + .12, 18.62, 19.10, 0, .10, A(), "FLRB")
    with B.paint(OR, .02):
        B.band(P, [(0, 19.72), (.08, 19.76), (.10, 19.86), (.22, 19.94), (.30, 20.08), (.42, 20.14), (.45, 20.32), (-.4, 20.42)], A())
        B.flat([P], 20.40, A())
        B.band(P, [(.10, -1), (.10, HP + .28), (.03, HP + .36), (0, HP + .36)], A())


def stage(B, hw, z0, z1, h, sill, zs, k=1.0, strips=2, urns=True):
    """one storey of a belfry: an arch on every side between strips of carving, corners cut off and set back, a cornice that follows"""
    f = B.fine
    a, e, ch = .60 * hw, hw - .30 * k, .42 * k
    q = [(-a, -hw), (a, -hw), (a, -e), (e - ch, -e), (e, -(e - ch)), (e, -a)]
    P = []
    for i in range(4):
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[i]
        P += [(x * c - y * s, x * s + y * c) for x, y in q]
    zp, zc = z0 + .62 * k, z1 - .74 * k
    with B.paint(W1, .03):
        for i in range(len(P)):
            if i % 6 == 0:
                continue
            w = Wall(B, P[i], P[(i + 1) % len(P)])
            w.rect(0, w.L, z0, zc, A())
    with B.paint(OR, .02):
        B.band(P, [(.10, z0 - .02), (.10, z0 + .34 * k), (.05, z0 + .40 * k), (.07, zp - .08 * k), (.02, zp), (0, zp)], A())
        B.band(P, [(0, zc), (.05, zc + .03), (.06, zc + .16 * k), (.02, zc + .18 * k), (.02, zc + .36 * k), (.10, zc + .42 * k), (.24, zc + .50 * k), (.26, zc + .60 * k), (.33, zc + .64 * k), (.35, z1 - .02), (-.5 * k, z1 + .05)], A())
        B.flat([P], z1 + .02, A())
    for i in range(4):
        with B.put(angle=90 * i):
            w = Wall(B, (-a, -hw), (a, -hw))
            c = a
            with B.paint(W1, .03):
                w.rect(0, 2 * a, z0, sill, A())
                w.arch(c - h, c + h, sill, zs, A(), .55, None, 0, 2 * a, zc, n=12 if f else 6)
            with B.paint(OR, .02):
                rim(B, w, [(c - h, zs - .9 * k), (c - h, zs)] + arc(c, zs, h, 180, 0, 12 if f else 6)[1:-1] + [(c + h, zs), (c + h, zs - .9 * k)], [(0, 0), (.0, .06), (.07, .08), (.14, .05), (.16, 0)], A())
                w.slab(c - h - .20, c + h + .20, zs - 1.0 * k, zs - .88 * k, -.05, .09, A(), "FLRTB")
            with B.paint(RED, .05):                       # inside: painted red
                v = Wall(B, (a, -hw + .56), (-a, -hw + .56))
                v.rect(0, a - h, z0, zc, A()), v.rect(a + h, 2 * a, z0, zc, A()), v.rect(a - h, a + h, zs + h, zc, A())
                Wall(B, (e - .5, -a), (a, -e + .4)).rect(0, 1.0, z0, zc, A())
                t = [(0, 0, sill + .02), (-hw + .5, -hw + .5, sill + .02), (hw - .5, -hw + .5, sill + .02)]
                B.poly(t, A())
                t = [(0, 0, zc), (hw - .5, -hw + .5, zc), (-hw + .5, -hw + .5, zc)]
                B.poly(t, A())
            for s in LR:
                strip(B, w, c + s * (a - .30 * k), zp, zc, 0, .46 * k)
                orn(B, w, "md_corner", c + s * (h * .74 + .06), zs + h * .62, h * .80, (zc - zs - h * .62) * .92, .02, 1.3, s < 0)
            orn(B, w, "md_cart", c, zs + h - .10, .95 * k, min(1.0 * k, zc - zs - h + .25), .05, 1.2)
            if strips > 1:                                # on the corners, set back
                for g in (Wall(B, (a, -e), (e - ch, -e)), Wall(B, (-(e - ch), -e), (-a, -e))):
                    strip(B, g, g.L / 2, zp, zc, 0, min(.44 * k, g.L - .04))
            # balcony: a bowed slab, iron bars
            n = 13 if f else 5
            bow = [(c + (h + .12) * math.sin(math.radians(b)), .12 + .42 * math.cos(math.radians(b))) for b in np.linspace(-90, 90, n)]
            with B.paint(OR, .02):
                B.raw([w.P(u, sill + zz, d + .06) for zz in (-.22, 0) for u, d in bow], [[j, j + 1, j + 1 + n, j + n] for j in range(n - 1)], [[(0, 0), (.2, 0), (.2, .2), (0, .2)]] * (n - 1), A())
                B.raw([w.P(u, sill, d + .06) for u, d in bow], [list(range(n))[::1]], [[(u, d) for u, d in bow]], A())
            with B.paint(col("#cfc7b8"), 0):
                for zz in (.10, .92 * k):
                    B.tube([w.P(u, sill + zz, d) for u, d in bow], .018, IRON(), 3)
                if f:
                    for u, d in bow:
                        B.tube([w.P(u, sill, d), w.P(u, sill + .92 * k, d)], .011, IRON(), 3)
    if urns:
        for i in range(4):
            sx, sy = ((1, -1), (1, 1), (-1, 1), (-1, -1))[i]
            urn(B, sx * (e - .30), sy * (e - .30), z1, 1.15 * k, 6)


def dome_(B, z, r, k, cross):
    f = B.fine
    n = 24 if f else 12
    with B.paint(W1, .03):
        B.lathe([(r * 1.42, z - .02), (r * 1.42, z + .30 * k), (r * 1.30, z + .36 * k), (r * 1.22, z + .85 * k), (r * 1.30, z + .92 * k), (r * 1.28, z + 1.02 * k), (r * 1.04, z + 1.06 * k)], A(), n, (0, 0, 0))
        for i in range(8):                                # scallops round the foot
            a = 2 * math.pi * (i + .5) / 8
            B.sphere((r * 1.26 * math.cos(a), r * 1.26 * math.sin(a), z + 1.02 * k), .20 * k, A(), 8, 5)
    zd = z + 1.05 * k
    pr = [(r * math.cos(t) ** .92, zd + r * 1.22 * math.sin(t)) for t in np.linspace(0, math.pi / 2 - .16, 10 if f else 5)]
    m = GLAZE()
    for i, ((a, za), (b, zb)) in enumerate(zip(pr, pr[1:])):
        t = col("#8a6a34") if i == 0 else col("#4f9a86") if i % 2 else col("#58a58f")
        with B.paint(t, .10):
            B.lathe([(a, za), (b, zb)], m, n, (0, 0, 0))
    if f:                                                 # brown flowers set in the tiles
        for i in range(6):
            a = 2 * math.pi * i / 6
            e = Vector((math.cos(a) * math.cos(.55), math.sin(a) * math.cos(.55), math.sin(.55) * 1.1)).normalized()
            p = Vector((r * .87 * math.cos(a), r * .87 * math.sin(a), zd + r * 1.22 * .50))
            t = Vector((-math.sin(a), math.cos(a), 0))
            u = e.cross(t)
            for c0, q, h in (("#5d4326", .30, .015), ("#b98a3c", .14, .025)):
                with B.paint(col(c0), 0):
                    B.raw([p + e * h + (t * math.cos(j * math.pi / 4) + u * math.sin(j * math.pi / 4)) * r * q for j in range(8)], [list(range(8))], [[(0, 0)] * 8], m)
    zt = pr[-1][1]
    with B.paint(col("#4e8a72"), .06):
        B.lathe([(pr[-1][0] * 1.3, zt - .06), (pr[-1][0] * 1.1, zt + .12 * k), (.10 * k, zt + .30 * k), (.17 * k, zt + .48 * k), (.17 * k, zt + .60 * k), (.07 * k, zt + .78 * k), (.10 * k, zt + .92 * k), (.03 * k, zt + 1.15 * k), (0, zt + 1.5 * k)], M.metal, 10, (0, 0, 0))
        if cross:
            T = zt + 1.2 * k
            B.tube([(0, 0, T), (0, 0, T + 2.4)], .035, M.metal, 5)
            for z_, L in ((1.0, .32), (1.55, .62), (2.0, .32)):
                B.tube([(0, -L, T + z_), (0, L, T + z_)], .030, M.metal, 5)
            for q in LR:
                B.tube([(0, q * .10, T + 1.2), (0, q * .42, T + 1.95)], .02, M.metal, 4)
                B.tube([(0, q * .10, T + 1.9), (0, q * .42, T + 1.2)], .02, M.metal, 4)


def towers(B):
    for s in LR:
        with B.put(s * TX, TY):
            shaft(B, s, s > 0)
            if s > 0:
                stage(B, 3.02, 20.42, 28.0, .95, 21.35, 24.9, 1.0)
                stage(B, 2.66, 28.0, 33.0, .80, 28.85, 31.0, .84, 1)
                stage(B, 2.02, 33.0, 37.6, .56, 34.3, 35.9, .72, 1)
                dome_(B, 37.6, 1.18, .85, True)
            else:
                stage(B, 2.42, 20.42, 26.4, .80, 21.25, 23.9, .90)
                dome_(B, 26.4, 1.42, 1.0, False)


# ------------------------------------------------------------------ the long house

def arched(B, w, c, h, z0, zs, d=0.0, ul=None, ur=None, zt=None, za=None, blind=False, deep=.36):
    """arched window with leaded glass in a plain wall"""
    f = B.fine
    ul, ur, zt, za = ul if ul is not None else c - h, ur if ur is not None else c + h, zt or zs + h, za if za is not None else z0
    with B.paint(W1, .03):
        if za < z0:
            w.rect(ul, ur, za, z0, A(), d)
        w.arch(c - h, c + h, z0, zs, A(), deep, None, ul, ur, zt, d=d, n=10 if f else 6)
        G = [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 10 if f else 6)[1:-1] + [(c + h, zs), (c + h, z0)]
        if blind:
            B.raw([w.P(a, b, d - deep) for a, b in G[::-1]], [list(range(len(G)))], [G[::-1]], A())
    if not blind:
        window_(B, w, c, G, z0, d - deep + .02)
    with B.paint(OR, .02):
        w.slab(c - h - .12, c + h + .12, z0 - .14, z0, d, d + .10, A(), "FLRTB")


def spout(B, w, u, z):
    """waterspout under the parapet, on a bracket"""
    with B.paint(W1, .02):
        bracket(B, w, u, z - .62, z, .26, A(), .62)
        w.slab(u - .13, u + .13, z, z + .16, 0, .95, A(), "FLRTB")


CAP = lambda z: [(0, z - .52), (.05, z - .48), (.05, z - .36), (0, z - .32), (0, z - .14), (.09, z - .10), (.12, z - .02), (.12, z + .03), (-.36, z + .10), (-.36, z - .5)]


def portal(B, w, c):
    """door of a low block on the side street: carved piers, a hood with three niches"""
    f = B.fine
    h, zs = .95, 4.1
    z0 = 1.45
    with B.paint(W1, .03):
        w.arch(c - h, c + h, z0, zs, A(), .8, None, c - 2.35, c + 2.35, 7.2, d=.35, n=12 if f else 6, sill=False)
        for s in LR:
            w.slab(c + s * 2.345 - .005, c + s * 2.345 + .005, z0 - 1, 7.2, -.02, .35, A(), "R" if s > 0 else "L")
        T = [(2.35, 7.2), (2.35, 8.35), (1.75, 8.6), (1.62, 9.3), (1.15, 9.55), (.95, 10.1), (.5, 10.5), (0, 10.62)]
        g = Poly([(c + x, z) for x, z in T] + [(c - x, z) for x, z in T[::-1]])
        cut = [sbox(c + q - .36, 8.0, c + q + .36, zt) for q, zt in ((-1.05, 9.0), (0, 9.9), (1.05, 9.0))]
        for k in cut:
            g = g.difference(k)
        solid(B, w, orient(g) if g.geom_type == "Polygon" else g, -.4, .35, A(), A())
        for q, zz, zt in ((-1.05, 8.55, 9.0), (0, 9.4, 9.9), (1.05, 8.55, 9.0)):
            niche(B, w, c + q, .27, 8.0, zz, .35, c + q - .36, c + q + .36, zt)
    with B.paint(OR, .02):
        rim(B, w, [(c - x, z) for x, z in T[1:]] + [(c + x, z) for x, z in T[-2:0:-1]], [(-.20, .35), (-.20, .42), (-.08, .50), (.03, .52), (.05, .44), (.05, -.4)], A())
        rim(B, w, [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 12 if f else 6)[1:-1] + [(c + h, zs), (c + h, z0)], [(0, .30), (0, .42), (.10, .46), (.22, .42), (.26, .35)], A())
        w.slab(c - 1.0, c + 1.0, 7.85, 8.0, .35, .60, A(), "FLRTB")
    for s in LR:
        with B.paint(OR, .02):
            w.slab(c + s * 1.78 - .42, c + s * 1.78 + .42, z0 - 1, 6.7, .35, .66, A(), "FLRT")
        for i in range(4 if f else 2):
            hh = (6.6 - z0) / (4 if f else 2)
            orn(B, w, "md_apron_lo" if f else "md_apron", c + s * 1.78, z0 + hh * i, .82, hh, .66, .8)
        orn(B, w, "md_drop", c + s * 1.75, 6.7, .6, 1.1, .5, 1.2)
    orn(B, w, "md_cart", c, 6.2, 1.9, 1.75, .38, 1.2)
    leaves(B, w, c, h, z0, zs, -.40, 1)
    with B.paint(raw("#8f8b82"), .03):                   # threshold and a step: the pavement lies half a metre lower
        w.slab(c - 1.36, c + 1.36, z0 - 1.4, z0, -.75, .36, M.granite, "FT")
        w.slab(c - 1.36, c + 1.36, z0 - 1.4, z0 - .22, .36, .72, M.granite, "FT")


def nave(B):
    f = B.fine
    for s in LR:
        north = s > 0
        with B.put(flip=not north):
            # mirrored for the south side; walls run from front to back on the north
            g = lambda x0, y0, x1, y1: Wall(B, (x0, y0), (x1, y1))
            # aisle
            w = g(10.6, TY + TH, 10.6, -5.8)
            n = 3
            for i in range(n):
                p = w.L / n
                arched(B, w, p * (i + .5), .52, 4.2, 6.1, 0, p * i, p * (i + 1), 7.7, -1)
            # low blocks
            for y0, y1, door in ((-5.8, 3.6, -1.0), (17.2, 24.7, 20.9)):
                w = g(10.6 if y0 < 0 else 10.4, y0, 13.7, y0)
                if y0 < 0:
                    arched(B, w, w.L / 2, .5, 4.2, 6.1, 0, 0, w.L, 7.8, -1)
                w = g(13.7, y0, 13.7, y1)
                c = door - y0
                if north:
                    portal(B, w, c)
                    with B.paint(W1, .03):
                        w.rect(0, c - 2.35, -1, 7.8, A()), w.rect(c + 2.35, w.L, -1, 7.8, A()), w.rect(c - 2.35, c + 2.35, 7.2, 7.8, A())
                else:
                    arched(B, w, c, .8, 3.6, 6.0, 0, 0, w.L, 7.8, -1)
                if y0 > 0:
                    w = g(13.7, y1, 6.9, y1)
                    with B.paint(W1, .03):
                        w.rect(0, w.L, -1, 7.8, A())
            with B.paint(OR, .02):
                B.band([(10.6, TY + TH), (10.6, -5.8), (13.7, -5.8), (13.7, 3.6)], CAP(8.25), A(), closed=False)
                B.band([(13.7, 17.2), (13.7, 24.7), (6.9, 24.7)], CAP(8.25), A(), closed=False)
            with B.paint(col("#8d887e"), 0):
                B.flat([[(6.6, TY + TH), (10.6, TY + TH), (10.6, -5.8), (13.7, -5.8), (13.7, 3.6), (10.4, 3.6), (6.6, 0)]], 8.0, M.roof)
                B.flat([[(6.0, 17.2), (13.7, 17.2), (13.7, 24.7), (6.0, 24.7)]], 8.0, M.roof)
            # high walls: nave with three windows, the corner towers, the apse
            w = g(6.6, TY + TH - .4, 6.6, 0)
            n = 4
            for i in range(n):
                p = w.L / n
                arched(B, w, p * (i + .5), .80, 9.7, 11.6, 0, p * i, p * (i + 1), 13.8, 7.6)
                if f:
                    spout(B, w, p * i + .3, 13.2)
            w = g(6.6, 0, 10.4, 3.6)
            arched(B, w, w.L / 2, 1.0, 9.6, 11.6, 0, 0, w.L, 13.8, 7.6, blind=True)
            w = g(10.4, 3.6, 12.2, 3.6)
            with B.paint(W1, .03):
                w.rect(0, w.L, 7.6, 14.0, A())
            for a, b in (((12.2, 17.2), (10.4, 17.2)), ((10.4, 17.2), (10.4, 20.9)), ((10.4, 20.9), (6.7, 20.9))):
                w = g(*a, *b)
                with B.paint(W1, .03):
                    w.rect(0, w.L, 7.6, 13.8, A())
            with B.paint(OR, .02):
                B.band([(6.6, TY + TH - .4), (6.6, 0), (10.4, 3.6), (12.2, 3.6)], CAP(14.35), A(), closed=False)
                B.band([(12.2, 17.2), (10.4, 17.2), (10.4, 20.9), (6.7, 20.9)], CAP(14.35), A(), closed=False)
            transept(B, g)
            # apse: half of a round wall with windows
            r = Round(B, 0, 24.2, 6.7, -28, 90, .8 if f else 2.2)
            zt = 13.8
            n = 3
            for i in range(n):
                p = r.L / n
                c = p * (i + .5)
                q = [(c - .8, c + .8)]
                with B.paint(W1, .03):
                    r.rect(p * i, c - .8, -1, zt, A()), r.rect(c + .8, p * (i + 1), -1, zt, A())
                t0, t1 = r.P(c - .8, 0), r.P(c + .8, 0)
                w = Wall(B, t0[:2], t1[:2])
                arched(B, w, w.L / 2, .74, 9.9, 12.2, 0, 0, w.L, zt, -1)
            with B.paint(OR, .02):
                B.band([r.P(r.L * i / 10, 0)[:2] for i in range(11)], CAP(14.35), A(), closed=False)
    roofs(B)


def transept(B, g):
    """gable with a round top over a great window"""
    f = B.fine
    w = g(13.7, 3.6, 13.7, 17.2)
    c = w.L / 2
    h, z0, zs = 2.0, 5.4, 10.9
    top = [(0, 14.6), (1.35, 14.6), (1.35, 15.1)] + [(c - 5.45 * math.cos(math.radians(a)), 15.1 + 3.5 * math.sin(math.radians(a))) for a in np.linspace(12, 168, 15 if f else 7)] + [(w.L - 1.35, 15.1), (w.L - 1.35, 14.6), (w.L, 14.6)]
    G = [(c - h, z0), (c - h, zs)] + arc(c, zs, h, 180, 0, 16 if f else 8)[1:-1] + [(c + h, zs), (c + h, z0)]
    o = Poly([(0, -1), (w.L, -1)] + top[::-1]).difference(Poly(G))
    with B.paint(W1, .03):
        shape(B, w, [list(r.coords)[:-1] for r in (orient(o).exterior, *orient(o).interiors)], A(), 0, step=1.6)
        rim(B, w, G, [(0, -.45), (0, -.02), (.05, 0)], A())
        v = Tilt2(w)
        shape(B, v, [(w.L - a, b) for a, b in [(0, 12), (w.L, 12)] + top[::-1]], A(), 1.5)
        for a, b in (((13.7, 3.6), (12.2, 3.6)), ((12.2, 17.2), (13.7, 17.2))):
            q = g(*(b if a[0] > b[0] and a[1] < 5 else a), *(a if a[0] > b[0] and a[1] < 5 else b))
            q.rect(0, q.L, 7.6, 14.6, A())
        w.slab(c - h - .2, c + h + .2, z0 - .16, z0, 0, .12, A(), "FLRTB")
        rim(B, w, [(c - 3.1, 8.6), (c - 3.1, 11.6)] + arc(c, 11.6, 3.1, 180, 0, 18 if f else 8)[1:-1] + [(c + 3.1, 11.6), (c + 3.1, 8.6)], [(0, 0), (0, .06), (.10, .06), (.12, 0)], A())
    window_(B, w, c, G, z0, -.40)
    with B.paint(OR, .02):
        rim(B, w, top, [(-.30, 0), (-.30, .06), (-.18, .08), (-.16, .0), (-.10, .0), (-.08, .10), (.05, .15), (.10, .10), (.10, -1.6), (-.05, -1.6), (-.05, -1.5)], A())


def drum(B):
    """twelve sides with pierced openings, a roof of tiles, the gilt cross"""
    f = B.fine
    y0 = 10.4
    n = 12
    ring_ = lambda r: [(r * math.cos(2 * math.pi * (i + .5) / n), y0 + r * math.sin(2 * math.pi * (i + .5) / n)) for i in range(n)]
    P = ring_(6.75)
    for i in range(n):
        w = Wall(B, P[i], P[(i + 1) % n])
        c = w.L / 2
        q = [(c + (.62 + .17 * math.cos(4 * t)) * math.cos(t), 18.75 + (.62 + .17 * math.cos(4 * t)) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 25 if f else 9)[:-1]]
        o = sbox(0, 16.6, w.L, 20.3).difference(Poly(q))
        with B.paint(W1, .03):
            shape(B, w, [list(r.coords)[:-1] for r in (orient(o).exterior, *orient(o).interiors)], A())
            rim(B, w, q[::-1], [(0, -.45), (0, 0)], A(), closed=True)
            w.slab(-.16, .16, 17.4, 20.2, 0, .12, A(), "FLR")
        with B.paint(col("#2c2f30"), 0):
            B.raw([w.P(a, b, -.40) for a, b in q], [list(range(len(q)))], [[(0, 0)] * len(q)], DARK())
            if f:
                for z in np.arange(18.2, 19.4, .16):
                    x = math.sqrt(max(0, .62 - (z - 18.75) ** 2)) * .85
                    w.slab(c - x, c + x, z, z + .03, -.40, -.33, DARK(), "FB")
    cu = col("#557a68")
    with B.paint(cu, .05):
        B.band(ring_(7.22), [(-.5, 20.16), (-.02, 20.22), (.0, 20.30), (.08, 20.34), (.10, 20.62), (-.05, 20.66)], M.metal)
        with B.paint(W1, .03):
            B.band(ring_(8.2), [(0, 13.9), (0, 16.3)], A())
        B.band(ring_(8.75), [(-.1, 15.85), (.03, 15.9), (.03, 16.05), (-.08, 16.1)], M.metal)
    prof = [(7.24, 20.60), (6.0, 21.55), (4.4, 22.72), (2.6, 23.72), (1.0, 24.42)]
    for i in range(n):
        for (r0, z0), (r1, z1) in [*zip(prof, prof[1:]), ((8.72, 16.05), (6.7, 17.45))]:
            a, b = ring_(r0)[i], ring_(r0)[(i + 1) % n]
            p, q = ring_(r1)[i], ring_(r1)[(i + 1) % n]
            s = Slope((*a, z0), (*b, z0), ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, z1))
            d = (s.W - math.dist(p, q)) / 2
            tiled(B, s, 0, s.W, .10 if z0 in (20.60, 16.05) else .05, (1, 1, 1), .30, high=True, clip=lambda u, s=s, d=d: s.L * min(1, u / max(d, 1e-4), (s.W - u) / max(d, 1e-4)))
        if f:                                         # ridge tiles
            with B.paint((.95, .92, .9), .05):
                pts = [(*ring_(r)[i], z + .10) for r, z in prof]
                ridge(B, pts, .13)
    with B.paint(cu, .05):
        B.lathe([(1.25, 24.30), (1.30, 24.42), (1.0, 24.60), (.72, 24.72), (.68, 25.0), (.80, 25.08), (.80, 25.2), (.5, 25.32), (.36, 25.7), (.42, 25.8), (.2, 25.95)], M.metal, 16 if f else 8, (0, y0, 0))
        if f:
            for i in range(12):
                a = 2 * math.pi * i / 12
                B.sphere((1.35 * math.cos(a), y0 + 1.35 * math.sin(a), 24.42), .16, M.metal, 6, 4)
    with B.paint((1, 1, 1), 0):
        B.lathe([(.14, 25.9), (.26, 26.05), (.30, 26.25), (.2, 26.5), (.13, 26.6)], GOLD(), 10, (0, y0, 0))
        B.box((0, y0, 27.85), (.26, .26, 2.6), GOLD(), faces="xXyYZ")
        B.box((0, y0, 28.35), (1.35, .24, .26), GOLD(), faces="xXyYzZ")


def roofs(B):
    """tiles over nave and side arms, hidden behind the parapets for the most part"""
    zr, ze = 17.45, 14.2
    y0, y1 = FY2 + 1.0, 24.0
    for s in LR:
        a, b = ((6.35, y0, ze), (6.35, y1, ze)) if s > 0 else ((-6.35, y1, ze), (-6.35, y0, ze))
        t = Slope(a, b, (0, (y0 + y1) / 2, zr))
        lo, hi = 0, t.W
        # the drum stands in the middle
        for p, q in ((y0, 2.2), (18.6, y1)):
            u0, u1 = (p - y0, q - y0) if s > 0 else (y1 - q, y1 - p)
            tiled(B, t, u0, u1, 0, (1, 1, 1), .30, high=True)
        for q in LR:                                    # side arms
            yc, x0, x1 = 10.4, 6.4, 12.25
            a, b = (x0 * s, yc + q * 6.6, ze), (x1 * s, yc + q * 6.6, ze)
            if q * s < 0:
                pass
            else:
                a, b = b, a
            if q < 0:
                a, b = (min(a[0], b[0]), a[1], ze), (max(a[0], b[0]), a[1], ze)
            else:
                a, b = (max(a[0], b[0]), a[1], ze), (min(a[0], b[0]), a[1], ze)
            t2 = Slope(a, b, ((x0 + x1) / 2 * s, yc, zr))
            tiled(B, t2, 0, t2.W, 0, (1, 1, 1), .30, high=True)
    n = 10                                              # the apse
    for i in range(n):
        a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
        p, q = (6.4 * math.cos(a0), 24.0 + 6.4 * math.sin(a0), ze), (6.4 * math.cos(a1), 24.0 + 6.4 * math.sin(a1), ze)
        t = Slope(p, q, (0, 24.0, zr))
        tiled(B, t, 0, t.W, 0, (1, 1, 1), .30, high=True, clip=lambda u, t=t: t.L * min(1, 2 * u / t.W, 2 * (t.W - u) / t.W))
    with B.paint(col("#8d887e"), 0):
        for s in LR:
            B.flat([[(s * x, y) for x, y in ((6.3, 0), (10.4, 3.6), (10.4, 20.9), (6.3, 20.9))][::s]], 14.05, M.roof)


def steps_(B):
    """twelve broad steps, cheeks with stone balls, handrails"""
    f = B.fine
    w = Wall(B, (-13.3, -30.9), (10.9, -30.9))
    n = 10 if f else 4
    y1 = -28.35
    with B.paint(col("#b9a698"), .04):
        for i in range(n):
            y = -31.0 + (y1 + 31.0) * i / n
            z0, z1 = .02 + (HP - .02) * i / n, .02 + (HP - .02) * (i + 1) / n
            q = Wall(B, (-12.95, y), (10.55, y))
            q.rect(0, q.L, z0 - (.3 if i == 0 else 0), z1, M.stone)
            B.flat([[(-12.95, y), (10.55, y), (10.55, y + (y1 + 31.0) / n), (-12.95, y + (y1 + 31.0) / n)]], z1, M.stone)
        # the platform ends at the cheeks and goes on only inside the towers and the nave: nothing of it may stand out
        # over the pavement of 16th Street or the passage, where the ground is a metre lower
        xo, yf, yb, e = TX + TH, TY - TH, TY + TH, .05
        B.flat([[(-12.95, y1), (10.55, y1), (10.55, yf + e), (xo - e, yf + e), (xo - e, yb - e), (10.5, yb - e), (10.5, yb + .3),
                 (-10.5, yb + .3), (-10.5, yb - e), (-xo + e, yb - e), (-xo + e, yf + e), (-xo, yf + e), (-xo, -26.0), (-12.95, -26.0)]], HP, M.stone)
        Wall(B, (-xo, -26.0), (-12.95, -26.0)).rect(0, 12.95 - xo, -.5, HP, M.stone)       # the end of the platform beside the south tower
        Wall(B, (10.55, -26.0), (10.55, yf)).rect(0, yf + 26.0, -.5, HP, M.stone)          # behind the north cheek, under the gap to the tower
    for x0, x1 in ((-13.45, -12.95), (10.55, 11.05)):
        with B.paint(W1, .03):
            B.band([(x0, -31.0), (x1, -31.0), (x1, -26.0), (x0, -26.0)], [(0, -1), (0, HP + .75), (.08, HP + .78), (.10, HP + .92), (-.2, HP + .98)], A())
            B.flat([[(x0, -31), (x1, -31), (x1, -26), (x0, -26)]], HP + .96, A())
            B.band([(x0 - .15, -31.35), (x1 + .15, -31.35), (x1 + .15, -30.55), (x0 - .15, -30.55)], [(.06, -1), (.06, .5), (0, .56), (0, HP + .9), (.10, HP + .96), (.10, HP + 1.12), (-.3, HP + 1.2)], A())
            B.sphere(((x0 + x1) / 2, -30.95, HP + 1.52), .40, A(), 14 if f else 8, 9 if f else 5)       # painted like the cheeks, not white
    with B.paint(col("#d9d6cf"), 0):
        for x in (-1.75, 1.75):
            p = [(x, -30.9, 1.0), (x, -28.4, HP + .95), (x, -27.9, HP + .95)]
            B.tube(p, .025, IRON(), 6)
            for q, z in ((p[0], .1), ((x, -29.6, 1.0 + (HP - .05) * .52), HP * .55), (p[1], HP), (p[2], HP)):
                B.tube([(q[0], q[1], z), q], .022, IRON(), 5)


# ------------------------------------------------------------------ the church of 1791

TIM = col("#3a3029")
HW = 4.62


def rz(y):
    """how the roof sinks towards the back"""
    return -.022 * (y + 1.7)


def eaves(x, y):
    return 11.0 - .385 * abs(x) + rz(y)


def old(B):
    f = B.fine
    Lb, ov = 43.6, 1.70
    # roof: boards below, tiles above, rafters
    yf, yb = -ov, Lb + .6
    X = 6.45
    for s in LR:
        a, b = (s * X, yf, eaves(X, yf)), (s * X, yb, eaves(X, yb))
        if s < 0:
            a, b = b, a
        m = (yf + yb) / 2
        t = Slope(a, b, (0, m, eaves(0, m)))
        tiled(B, t, 0, t.W, .06, (.96, .94, .92))
        with B.paint(TIM, .06):                         # the boards, seen from below
            o = .16
            n = 14 if f else 2
            for i in range(n):
                x0, x1 = X * i / n, X * (i + 1) / n
                for y0, y1 in ((yf, 0), (0, yb)):
                    if y0 >= 0 and x1 < HW - .4:
                        continue
                    q = [(s * x0, y0, eaves(x0, y0) - o), (s * x0, y1, eaves(x0, y1) - o), (s * x1, y1, eaves(x1, y1) - o), (s * x1, y0, eaves(x1, y0) - o)]
                    board(B, q if s > 0 else [q[1], q[0], q[3], q[2]])
            p = [(s * X, yf, eaves(X, yf) - o), (s * X, yb, eaves(X, yb) - o), (s * X, yb, eaves(X, yb)), (s * X, yf, eaves(X, yf))]
            board(B, p if s > 0 else [p[1], p[0], p[3], p[2]])
            p = [(s * X, yf, eaves(X, yf) - o), (0, yf, eaves(0, yf) - o), (0, yf, eaves(0, yf) + .02), (s * X, yf, eaves(X, yf) + .02)]
            board(B, p if s < 0 else [p[1], p[0], p[3], p[2]])
        if f:
            for x in np.arange(.5, X, .74):             # purlins that carry the gable
                beam(B, (s * x, yf + .10, eaves(x, yf) - o - .09), (s * x, .1, eaves(x, 0) - o - .09), .15, .17, TIM)
            for y in np.arange(1.0, Lb, 1.2):           # rafters under the long eaves
                beam(B, (s * (HW - .1), y, eaves(HW, y) - o - .09), (s * (X - .08), y, eaves(X, y) - o - .09), .13, .16, TIM)
        for x in (.02, 3.1, 5.7) if s > 0 else (3.1, 5.7):    # brackets under the overhang
            beam(B, (s * x, .15, eaves(x, 0) - 1.05), (s * x, yf + .25, eaves(x, yf) - .34), .20, .24, TIM)
        with B.paint((.95, .92, .90), .06):             # tiles laid along the gable
            if f:
                n = 17
                for i in range(n):
                    x0, x1 = X * i / n, X * (i + 1.12) / n
                    ridge(B, [(s * x0, yf + .02, eaves(x0, yf) + .06), (s * x1, yf + .02, eaves(x1, yf) + .02)], .14)
    with B.paint((.95, .92, .90), .06):
        n = 60 if f else 1
        for i in range(n):
            y0, y1 = yf + (yb - yf) * i / n, yf + (yb - yf) * (i + 1.1) / n
            ridge(B, [(0, y0, eaves(0, y0) + .06), (0, min(y1, yb), eaves(0, y1) + .09)], .17)
    # walls: old plaster over adobe, thicker at the foot
    w = Wall(B, (-HW, 0), (HW, 0))
    c = HW
    top = lambda u: eaves(u - c, 0) - .16
    h, zs, z0 = 1.12, 3.60, 1.25
    bells = [(-1.86, .33, 8.15, 9.10), (1.86, .33, 8.15, 9.10)]
    o = Poly([(0, -.5), (2 * c, -.5), (2 * c, top(2 * c)), (c, top(c)), (0, top(0))])
    door = Poly([(c - h, -.6), (c + h, -.6), (c + h, zs)] + arc(c, zs, h, 0, 180, 12)[1:-1] + [(c - h, zs)])
    holes = [Poly([(c + x - q, a), (c + x + q, a), (c + x + q, b)] + arc(c + x, b, q, 0, 180, 8)[1:-1] + [(c + x - q, b)]) for x, q, a, b in bells] + [sbox(c - .33, 8.72, c + .33, 9.95)]
    for k in (door, *holes):
        o = o.difference(k)
    with B.paint(WH, .02):
        shape(B, w, [list(r.coords)[:-1] for r in (orient(o).exterior, *orient(o).interiors)], A(), 0, step=1.1)
        for k in holes:
            rim(B, w, list(orient(k, -1).exterior.coords)[:-1], [(0, -.62), (0, 0)], A(), closed=True)
        rim(B, w, [(c - h, z0 - .3), (c - h, zs)] + arc(c, zs, h, 180, 0, 14 if f else 7)[1:-1] + [(c + h, zs), (c + h, z0 - .3)], [(0, -.62), (0, .10), (.34, .12), (.36, 0)], A())
        for s in LR:                                    # imposts
            for a, b, e in ((3.36, 3.50, .10), (3.50, 3.62, .16)):
                w.slab(c + s * (h + .18) - .20 - e / 2, c + s * (h + .18) + .20 + e / 2, a, b, 0, .12 + e / 2, A(), "FLRTB")
    with B.paint(col("#22201d"), 0):
        for k in holes:
            q = list(orient(k).exterior.coords)[:-1]
            B.raw([w.P(a, b, -.60) for a, b in q], [list(range(len(q)))], [[(0, 0)] * len(q)], DARK())
    with B.paint(col("#4a5a4c"), .08):                  # the three bells
        for x, z, r in ((-1.86, 8.32, .27), (1.86, 8.32, .27), (0, 8.92, .23)):
            B.lathe([(r * 1.10, 0), (r * 1.0, r * .18), (r * .74, r * .75), (r * .62, r * 1.5), (r * .40, r * 1.85), (0, r * 1.95)], M.metal, 14 if f else 7, (x, .26, z))
            beam(B, (x - .32, .26, z + r * 2.15), (x + .32, .26, z + r * 2.15), .10, .13, TIM)
    # doors: old dark wood
    with B.paint(col("#4b423a"), .05):
        B.raw([w.P(a, b, -.55) for a, b in ((c - h, z0), (c + h, z0), (c + h, zs), (c - h, zs))], [[0, 1, 2, 3]], [[(.5, 0), (1, 0), (1, .95), (.5, .95)]], CLAY())
        p = arc(c, zs, h, 0, 180, 12)
        B.raw([w.P(a, b, -.55) for a, b in p], [list(range(len(p)))], [[(.5 + (a - c + h) / (2 * h) * .5, .95 + (b - zs) / 2.6) for a, b in p]], CLAY())
        if f:
            for s in LR:
                for i in range(4):
                    a, b = c + s * .10, c + s * (h - .10)
                    a, b = min(a, b), max(a, b)
                    zz = z0 + .10 + i * .76
                    m = (a + b) / 2
                    k = .16
                    rim(B, w, [(a + k, zz), (b - k, zz), (b, zz + k), (b, zz + .66 - k), (b - k, zz + .66), (a + k, zz + .66), (a, zz + .66 - k), (a, zz + k)], [(0, -.55), (.0, -.515), (.04, -.505), (.06, -.535)], CLAY(), closed=True)
            w.slab(c - .03, c + .03, z0, zs + h - .02, -.55, -.49, CLAY(), "FLR")
    if f:
        for s in LR:
            B.tube([w.P(c + s * .12, 2.35, -.50), w.P(c + s * .12, 2.35, -.43)], .05, IRON(), 8)
    # plinths beside the door, two columns on each
    prof = lambda e: [(.34 + e, -.6), (.32 + e, .30), (.22 + e, .78), (.10 + e, .95), (.02 + e, 1.0), (e, 1.06), (-.03 + e, 2.45), (.03 + e, 2.50), (.02 + e, 2.62), (-.3 + e, 2.70)]
    for s in LR:
        x0, x1 = (1.62, 5.02) if s > 0 else (-5.02, -1.62)
        with B.paint(WH, .02):
            r = [(x0, -1.02), (x1, -1.02), (x1, .5), (x0, .5)]
            B.band(r, prof(0), A())
            B.flat([[(x0 + .2, -.82), (x1 - .2, -.82), (x1 - .2, .02), (x0 + .2, .02)]], 2.69, A())
            for x in (2.62, 4.10):
                x *= s
                for a, z1, z2 in ((.62, 2.62, 2.95), (.54, 2.95, 3.28)):
                    B.box((x, -.46, (z1 + z2) / 2), (2 * a, min(2 * a, 1.02), z2 - z1), A(), faces="xXyZ")
                B.lathe([(.46, 3.28), (.47, 3.36), (.40, 3.42), (.395, 3.6), (.36, 5.2), (.335, 6.25), (.36, 6.28), (.36, 6.34), (.33, 6.37), (.34, 6.50), (.42, 6.60), (.44, 6.70)], A(), 20 if f else 10, (x, -.46, 0))
                B.box((x, -.46, 6.76), (.96, .96, .12), A(), faces="xXyYzZ")
    # field with a stepped foot under the balcony
    with B.paint(WH, .02):
        P = [(c - 1.55, 6.72), (c - 1.55, 6.42), (c - .95, 6.42), (c - .88, 6.10), (c - .52, 5.88), (c - .22, 5.52), (c + .22, 5.52), (c + .52, 5.88), (c + .88, 6.10), (c + .95, 6.42), (c + 1.55, 6.42), (c + 1.55, 6.72)]
        solid(B, w, Poly(P), 0, .07, A(), A())
        rim(B, w, P[1:-1], [(0, .07), (0, .13), (.07, .13), (.09, .07)], A())
        w.slab(0, 2 * c, 6.55, 6.72, 0, .16, A(), "FB")
    balcony(B, w, c)
    # six short columns with stepped capitals under the slope of the roof
    for x, r, zt in ((1.12, .29, 10.02), (2.62, .33, 9.42), (4.08, .33, 8.84)):
        for s in LR:
            with B.paint(WH, .02):
                y = -.10
                B.lathe([(r * 1.12, 6.95), (r * 1.10, 7.2), (r, 7.3), (r * .93, zt - .62), (r * 1.05, zt - .60), (r * 1.06, zt - .52), (r * .95, zt - .50), (r * 1.0, zt - .40)], A(), 14 if f else 8, (s * x, y, 0), 180, 360)
                for i, (e, a, b) in enumerate(((1.18, .42, .28), (1.36, .28, .14), (1.54, .14, 0), (1.2, 0, -.14), (.85, -.14, -.28))):
                    B.box((s * x, y, zt - (a + b) / 2), (2 * r * e, 2 * r * e, a - b), A(), faces="xXyzZ")
            if f and x > 1.5:
                pass
    # cross on the ridge
    beam(B, (0, yf + .55, 10.9), (0, yf + .55, 13.15), .17, .17, TIM)
    beam(B, (-.62, yf + .55, 12.45), (.62, yf + .55, 12.45), .17, .16, TIM)
    # the long sides: rough plaster, small windows high up
    for s in LR:
        g = Wall(B, (HW, 0), (HW, Lb)) if s > 0 else Wall(B, (-HW, Lb), (-HW, 0))
        n = 8
        with B.paint(WH, .03):
            for i in range(n):
                a, b = Lb * i / n, Lb * (i + 1) / n
                m = (a + b) / 2
                y = m if s > 0 else Lb - m
                zt = eaves(HW, y) - .10
                win = i % 2 == 1
                if win:
                    g.rect(a, m - .4, 2.2, zt, A()), g.rect(m + .4, b, 2.2, zt, A()), g.rect(m - .4, m + .4, 2.2, 5.6, A()), g.rect(m - .4, m + .4, 6.7, zt, A())
                    g.reveal(m - .4, m + .4, 5.6, 6.7, 0, -.7, A())
                else:
                    g.rect(a, b, 2.2, zt, A())
                g.rect(a, b, 1.2, 2.2, A(), 0)
                P = g.P
                B.raw([P(a, -1, .42), P(b, -1, .42), P(b, 1.2, .0), P(a, 1.2, .0)], [[0, 1, 2, 3]], [[(a, -1), (b, -1), (b, 1.2), (a, 1.2)]], A())
        with B.paint(col("#3a332c"), 0):
            for i in range(1, n, 2):
                m = Lb * (i + .5) / n
                B.window(g, m - .4, m + .4, 5.6, 6.7, -.6, [(.1, .1), (.15, .1), (.15, .25), (.1, .25)], DARK(), col("#3a332c"), (.33, .66), (.33, .66), .04, .05, GL(), .03)
    with B.paint(WH, .03):
        g = Wall(B, (HW, Lb), (-HW, Lb))
        shape(B, g, [(0, -1), (2 * HW, -1), (2 * HW, eaves(HW, Lb) - .1), (HW, eaves(0, Lb) - .1), (0, eaves(HW, Lb) - .1)], A())
    # brick steps
    with B.paint(col("#8d5142"), .08):
        n = 5
        for i in range(n):
            y = -1.75 + 1.25 * i / n
            z1 = z0 * (i + 1) / n
            q = Wall(B, (-1.60, y), (1.60, y))
            q.rect(0, q.L, z1 - z0 / n - (.4 if i == 0 else 0), z1, M.brick)
            B.flat([[(-1.60, y), (1.60, y), (1.60, y + (1.25 / n if i < n - 1 else 1.25 / n + .56)), (-1.60, y + (1.25 / n if i < n - 1 else 1.25 / n + .56))]], z1, M.brick)
    with B.paint(col("#2a2a2a"), 0):
        for s in LR:
            x = s * 1.42
            B.tube([(x, -1.62, 0), (x, -1.62, .95), (x, -1.55, 1.02), (x, -.55, z0 + .92), (x, -.40, z0 + .92)], .022, IRON(), 6)
            B.tube([(x, -.60, z0), (x, -.60, z0 + .90)], .020, IRON(), 5)
    wing(B)


def balcony(B, w, c):
    f = B.fine
    P = w.P
    d1 = 1.12
    z = 6.86
    for i in range(7 if f else 3):                       # beam ends
        u = c + 4.6 * (i / (6 if f else 2) * 2 - 1)
        beam(B, P(u, z + .07, -.1), P(u, z + .07, d1 + .16), .20, .18, TIM)
    beam(B, P(c - 4.98, z + .02, d1 - .04), P(c + 4.98, z + .02, d1 - .04), .20, .26, TIM)
    with B.paint(TIM, .06):
        n = 4 if f else 1
        for i in range(n):
            a, b = d1 * i / n, d1 * (i + 1) / n
            board(B, [P(c - 4.95, z + .20, b), P(c + 4.95, z + .20, b), P(c + 4.95, z + .20, a), P(c - 4.95, z + .20, a)])
            board(B, [P(c + 4.95, z + .14, b), P(c - 4.95, z + .14, b), P(c - 4.95, z + .14, a), P(c + 4.95, z + .14, a)])
    zr = z + 1.10
    beam(B, P(c - 4.95, zr, d1 - .02), P(c + 4.95, zr, d1 - .02), .10, .09, TIM)
    for s in LR:
        beam(B, P(c + s * 4.92, zr, 0), P(c + s * 4.92, zr, d1), .10, .09, TIM)
    if f:
        for i in range(37):
            u = c - 4.92 + 9.84 * i / 36
            beam(B, P(u, z + .20, d1 - .02), P(u + 1e-4, zr - .04, d1 - .02), .055 if i % 9 else .10, .055 if i % 9 else .10, TIM)
        for s in LR:
            for i in range(1, 4):
                d = d1 * i / 4
                beam(B, P(c + s * 4.92, z + .20, d), P(c + s * 4.92 + 1e-4, zr - .04, d), .055, .055, TIM)
    with B.paint(col("#2e2722"), .05):                   # small door to it
        w.rect(c - .45, c + .45, 7.05, 8.30, CLAY(), .02, [(.5, 0), (.72, 0), (.72, .5), (.5, .5)])
        if f:
            for i in range(1, 4):
                w.slab(c - .45 + .225 * i - .015, c - .45 + .225 * i + .015, 7.6, 8.25, .02, .05, CLAY(), "F")


def wing(B):
    """low house on the left with the way in to the garden and the graves"""
    f = B.fine
    x0, x1 = -9.6, -HW + .02
    y0 = .55
    w = Wall(B, (x0, y0), (x1, y0))
    top = lambda u: 3.05 + .43 * u
    d0, d1 = (1.05, 1.93), (3.20, 4.06)                 # two doors, the left one deeper
    zf = .95
    o = Poly([(0, -.6), (w.L, -.6), (w.L, top(w.L)), (0, top(0))])
    ds = [Poly([(a, -.7), (b, -.7), (b, zf + 1.95)] + [((a + b) / 2 + (b - a) / 2 * math.cos(t), zf + 1.95 + .20 * math.sin(t)) for t in np.linspace(0, math.pi, 7)[1:-1]] + [(a, zf + 1.95)]) for a, b in (d0, d1)]
    for q in ds:
        o = o.difference(q)
    with B.paint(WH, .03):
        shape(B, w, [list(r.coords)[:-1] for r in (orient(o).exterior, *orient(o).interiors)], A(), 0, step=1.2)
        for q in ds:
            rim(B, w, list(orient(q, -1).exterior.coords)[:-1], [(0, -.30), (0, 0)], A(), closed=True)
        g = Wall(B, (x0, y0 + 9.0), (x0, y0))
        g.rect(0, g.L, -1, 3.0, A())
        g = Wall(B, (x1, y0 + 9.0), (x0, y0 + 9.0))
        shape(B, g, [(0, -1), (g.L, -1), (g.L, 3.0), (0, top(w.L))], A())
    with B.paint(col("#3f3832"), .05):
        for q in ds:
            a, _, b, z1 = q.bounds
            w.rect(a, b, zf, z1, CLAY(), -.28, [(.5, 0), (.75, 0), (.75, .8), (.5, .8)])
            if f:
                for k in range(3):
                    m = (a + b) / 2
                    for s in LR:
                        e, g_ = sorted((m + s * .06, m + s * .36))
                        rim(B, w, [(e, zf + .12 + k * .62), (g_, zf + .12 + k * .62), (g_, zf + .62 + k * .62), (e, zf + .62 + k * .62)], [(0, -.28), (0, -.25), (.03, -.245), (.05, -.27)], CLAY(), closed=True)
    # notice board, lamp
    with B.paint(col("#2c2824"), 0):
        w.slab(2.10, 3.02, 2.15, 3.05, 0, .06, DARK(), "FLRTB")
    with B.paint(col("#a8987a"), 0):
        w.rect(2.18, 2.94, 2.23, 2.97, DARK(), .065)
        if f:
            with B.paint(col("#2c2824"), 0):
                from lkit import letters
                for i, (t, wd, hh) in enumerate((("MISSION", .36, .055), ("SAN FRANCISCO", .56, .06), ("DE ASIS", .34, .06), ("FOUNDED 1776", .5, .05))):
                    letters(B, w, t, 2.56 - wd / 2, 2.80 - .14 * i, hh, .064, .068, DARK(), DARK(), width=wd, back=False)
    s = Slope((x1 + .2, y0 - .55, top(w.L) + .30), (x0 - .35, y0 - .55, 0), (x0, y0 + 5, 0))
    a, b, e = Vector((x0 - .35, y0 - .55, top(0) - .02)), Vector((x0 - .35, y0 + 9.2, top(0) - .02)), Vector((x1, y0, top(w.L) + .18))
    t = Slope(tuple(b), tuple(a), tuple(e))              # falls to the south
    tiled(B, t, 0, t.W, .05, (.96, .94, .92))
    with B.paint(TIM, .05):
        q = [t(0, 0, -.05), t(t.W, 0, -.05), t(t.W, t.L, -.05), t(0, t.L, -.05)]
        board(B, q[::-1])
    if f:
        for k in np.linspace(.2, .95, 5):
            p = Vector(t(t.W, t.L * k, -.13))
            beam(B, p, p + Vector((0, .6, 0)), .12, .14, TIM)
    with B.paint(WH, .03):                               # wall of the garden
        g = Wall(B, (x0 - 6.4, y0 - .15), (x0, y0 - .15))
        g.slab(0, g.L, -1, 2.35, -.4, 0, A(), "FLT")
        g.slab(0, g.L, -1, .72, 0, .07, A(), "FT")
    t = Slope((x0 - 6.4, y0 - .42, 2.32), (x0, y0 - .42, 2.32), (x0 - 3, y0 + .05, 2.62))
    tiled(B, t, 0, t.W, .03, (.96, .94, .92))
    with B.paint(col("#8d5142"), .08):
        n = 5
        for i in range(n):
            y = y0 - 1.55 + 1.45 * i / n
            z1 = zf * (i + 1) / n
            q = Wall(B, (x0 + .35, y), (x1 - .12, y))
            q.rect(0, q.L, z1 - zf / n - (.4 if i == 0 else 0), z1, M.brick)
            B.flat([[(x0 + .35, y), (x1 - .12, y), (x1 - .12, y + (1.45 / n if i < n - 1 else .75)), (x0 + .35, y + (1.45 / n if i < n - 1 else .75))]], z1, M.brick)
    with B.paint(col("#2a2a2a"), 0):
        for x in (x0 + .45, x0 + 2.45, x1 - .25):
            B.tube([(x, y0 - 1.5, 0), (x, y0 - 1.5, .95), (x, y0 - .2, zf + .92), (x, y0 - .08, zf + .92)], .020, IRON(), 5)


# ------------------------------------------------------------------ all together

FOOT = [(-13.4, 29.9), (-13.4, 19.3), (-6.4, 19.3), (-6.4, -6.0), (-7.0, -31.0), (18.7, -31.0), (18.7, -26.0), (21.4, -6.0), (21.4, 30.0), (12.4, 30.2), (8.0, 32.4), (3.6, 32.4), (0.1, 30.0)]


def ground(B):
    """the city's ground reaches the outer walls; between the houses, in the passage south of the old church, it is open: paving there"""
    c, s = math.cos(math.radians(OA)), math.sin(math.radians(OA))
    o = Poly([(OX + x * c - y * s, OY + x * s + y * c) for x, y in ((-16.2, -.2), (-5.4, -1.8), (5.4, -1.8), (5.4, 44.4), (-9.8, 44.4), (-9.8, 10.2), (-16.2, 1.0))])
    g = ground_gaps("mission_dolores", Poly(FOOT).union(o).buffer(.3, join_style=2))
    if not g.is_empty and g.area > .05:
        log(f"paving between the houses: {g.area:.1f} m2")
        open_ground(B, "mission_dolores", g, step=6.0)


def build(B):
    if B.fine:
        ground(B)
    with B.put(AX):
        lower(B)
        upper(B)
        gable_(B)
        towers(B)
        nave(B)
        drum(B)
        steps_(B)
        with B.paint(col("#8d887e"), 0):                 # the sacristy behind
            B.box((-13.5, 24.6, 3.0), (14.0, 10.4, 8.4), A(), faces="xXyY")
            B.flat([[(-20.5, 19.4), (-6.5, 19.4), (-6.5, 29.8), (-20.5, 29.8)]], 7.1, M.roof)
    with B.put(OX, OY, OA):
        old(B)


def far(B):
    F = far_mat()
    with B.put(AX):
        for s, h1, h2 in ((-1, 2.42, 26.4), (1, 3.02, 28.0)):
            with B.put(s * TX, TY):
                q = lambda h: [(-h, -h), (h, -h), (h, h), (-h, h)]
                B.band(q(TH), [(.05, -1), (.0, 19.7), (.42, 20.1), (.42, 20.4)], F)
                B.flat([q(TH + .42)], 20.4, F)
                c8 = lambda h: [(-h * .62, -h), (h * .62, -h), (h * .92, -h * .74), (h * .92, h * .74), (h * .62, h), (-h * .62, h), (-h * .92, h * .74), (-h * .92, -h * .74)]
                st = [(h1, 20.4, h2)] + ([(2.66, 28.0, 33.0), (2.02, 33.0, 37.6)] if s > 0 else [])
                for h, a, b in st:
                    B.band(c8(h), [(.05, a), (0, a + .5), (0, b - .7), (.33, b - .2), (.33, b)], F)
                    B.flat([c8(h + .33)], b, F)
                r, z, k = (1.18, 37.6, .85) if s > 0 else (1.42, 26.4, 1.0)
                B.lathe([(r * 1.4, z), (r * 1.25, z + 1.0 * k), (r * 1.0, z + 1.1 * k), (r * .9, z + 1.1 * k + r * .55), (r * .5, z + 1.1 * k + r * 1.05), (.1, z + 1.1 * k + r * 1.3), (.05, z + 1.1 * k + r * 1.3 + 1.4)], F, 8, (0, 0, 0))
        w = Wall(B, (-5.9, FY1), (5.9, FY1))
        B.band([(-5.65, FY2), (-5.65, FY1 - .3), (5.65, FY1 - .3), (5.65, FY2)], [(0, -1), (0, 9.0), (-.9, 9.6)], F, closed=False)
        H = [(0, 13.7), (1.0, 12.4), (1.7, 11.6), (2.3, 9.0)]
        shape(B, w, [(5.9 + x, z) for x, z in H[::-1]] + [(5.9 - x, z) for x, z in H[1:]], F, .33)
        w = Wall(B, (-5.9, FY2), (5.9, FY2))
        w.rect(0, 11.8, 8.8, 18.8, F, .1)
        g = [(0, 24.4), (.8, 23.3), (1.7, 21.9), (2.9, 21.5), (3.9, 20.3), (4.4, 19.4), (5.5, 19.3)]
        P = [(5.9 - x, z) for x, z in g[::-1]] + [(5.9 + x, z) for x, z in g[1:]]
        shape(B, w, P + [(11.4, 18.8), (.4, 18.8)], F, .05)
        v = Wall(B, (5.9, FY2 + .9), (-5.9, FY2 + .9))
        shape(B, v, P + [(11.4, 14), (.4, 14)], F)
        B.flat([[(-12.9, -28.4), (10.6, -28.4), (10.6, -25.6), (-12.9, -25.6)]], HP, F)
        Wall(B, (-12.9, -28.4), (10.6, -28.4)).rect(0, 23.5, -.5, HP, F)
        for s in LR:
            with B.put(flip=s < 0):
                g = lambda *p: Wall(B, p[:2], p[2:])
                for a, b in zip(((10.6, -19.5), (10.6, -5.8), (13.7, -5.8)), ((10.6, -5.8), (13.7, -5.8), (13.7, 3.6))):
                    g(*a, *b).rect(0, math.dist(a, b), -1, 8.3, F)
                for a, b in (((13.7, 17.2), (13.7, 24.7)), ((13.7, 24.7), (6.7, 24.7))):
                    g(*a, *b).rect(0, math.dist(a, b), -1, 8.3, F)
                B.flat([[(6.6, -19.5), (10.6, -19.5), (10.6, -5.8), (13.7, -5.8), (13.7, 3.6), (6.6, 3.6)]], 8.3, F)
                B.flat([[(6.6, 17.2), (13.7, 17.2), (13.7, 24.7), (6.6, 24.7)]], 8.3, F)
                for a, b in (((6.6, -20), (6.6, 0)), ((6.6, 0), (10.4, 3.6)), ((10.4, 3.6), (13.7, 3.6)), ((13.7, 17.2), (10.4, 17.2)), ((10.4, 17.2), (10.4, 20.9)), ((10.4, 20.9), (6.7, 20.9))):
                    g(*a, *b).rect(0, math.dist(a, b), 8.3, 14.4, F)
                B.flat([[(6.3, 0), (10.4, 3.6), (10.4, 20.9), (6.3, 20.9)]], 14.3, F)
                w = g(13.7, 3.6, 13.7, 17.2)
                top = [(0, 14.8), (1.3, 14.8)] + [(6.8 - 5.5 * math.cos(math.radians(a)), 15.1 + 3.55 * math.sin(math.radians(a))) for a in (15, 40, 65, 90, 115, 140, 165)] + [(12.3, 14.8), (13.6, 14.8)]
                shape(B, w, [(0, -1), (13.6, -1)] + top[::-1], F)
                shape(B, Wall(B, (12.2, 17.2), (12.2, 3.6)), [(13.6 - a, b) for a, b in [(0, 14.2), (13.6, 14.2)] + top[::-1]], F)
                r = Round(B, 0, 24.2, 6.7, -28, 90, 2.4)
                r.rect(0, r.L, -1, 14.4, F)
                y0, y1 = FY2 + .9, 24.2
                B.quad((6.6, y0, 14.3), (6.6, y1, 14.3), (0, y1, 17.5), (0, y0, 17.5), F)
                for q in LR:
                    e = [(6.0, 10.4 + q * 6.7, 14.3), (13.0, 10.4 + q * 6.7, 14.3), (13.0, 10.4, 17.5), (0, 10.4, 17.5)]
                    B.quad(*(e if q < 0 else e[::-1]), F)
                for i in range(3):
                    a, b = math.pi / 2 * i / 3, math.pi / 2 * (i + 1) / 3
                    B.poly([(6.7 * math.cos(a), 24.2 + 6.7 * math.sin(a), 14.3), (6.7 * math.cos(b), 24.2 + 6.7 * math.sin(b), 14.3), (0, 24.2, 17.5)], F)
        n = 12
        P = [(7.0 * math.cos(2 * math.pi * (i + .5) / n), 10.4 + 7.0 * math.sin(2 * math.pi * (i + .5) / n)) for i in range(n)]
        B.band(P, [(1.8, 16.0), (-.2, 17.4), (-.2, 20.2), (.3, 20.5), (-1.0, 21.6), (-2.6, 22.8), (-4.4, 23.8), (-6.2, 24.6), (-6.6, 25.6), (-6.9, 26.0)], F)
        B.box((0, 10.4, 27.8), (.26, .26, 2.8), F, faces="xXyYZ")
        B.box((0, 10.4, 28.35), (1.35, .24, .26), F, faces="xXyYzZ")
        B.box((-13.5, 24.6, 3.0), (14.0, 10.4, 8.4), F, faces="xXyYZ")
    with B.put(OX, OY, OA):
        for s in LR:
            a = [(s * 6.45, -1.7, eaves(6.45, -1.7) + .06), (s * 6.45, 44.2, eaves(6.45, 44.2) + .06), (0, 44.2, eaves(0, 44.2) + .06), (0, -1.7, eaves(0, -1.7) + .06)]
            B.quad(*(a if s > 0 else a[::-1]), F)
            b = [(p[0], p[1], p[2] - .3) for p in a]
            B.quad(*(b[::-1] if s > 0 else b), F)
        q = [(-HW, 0), (HW, 0), (HW, 43.6), (-HW, 43.6)]
        for i in (1, 3):
            Wall(B, q[i], q[(i + 1) % 4]).rect(0, 43.6, -1, 8.3, F)
        for i in (0, 2):
            shape(B, Wall(B, q[i], q[(i + 1) % 4]), [(0, -1), (2 * HW, -1), (2 * HW, eaves(HW, 43.6 if i else 0) - .1), (HW, eaves(0, 43.6 if i else 0) - .1), (0, eaves(HW, 43.6 if i else 0) - .1)], F)
        for s in LR:
            B.box((s * 3.32, -.3, 1.0), (3.6, 1.6, 3.4), F, faces="xXyZ")
        B.box((0, -.56, 7.0), (9.9, 1.1, .34), F, faces="xXyzZ")
        B.quad((-9.95, .0, 3.0), (-HW, .0, 5.35), (-HW, 9.7, 5.35), (-9.95, 9.7, 3.0), F)
        shape(B, Wall(B, (-9.6, .55), (-HW, .55)), [(0, -1), (4.98, -1), (4.98, 5.2), (0, 3.0)], F)
        shape(B, Wall(B, (-HW, 9.5), (-9.6, 9.5)), [(0, -1), (4.98, -1), (4.98, 3.0), (0, 5.2)], F)
        Wall(B, (-9.6, 9.5), (-9.6, .55)).rect(0, 8.95, -1, 3.0, F)


def night():
    """warm light up both fronts and into the belfries, lamps at the doors"""
    L = []
    for x in (-9.4, -5.0, -1.6, 1.6, 5.0, 9.4):           # from the edge of the platform
        L.append(dict(at=(AX + x, -30.6, .7), to=(AX + x * .95, -26.0, 13.0), cd=3400 if abs(x) < 8 else 3000, cone=78, blend=1.0, size=.2, color="#ffdcae"))
    for x in (-4.0, -1.9, 1.9, 4.0):                      # from the lower cornice up the gable
        L.append(dict(at=(AX + x, -28.0, 9.35), to=(AX + x * .8, -25.3, 20), cd=2900, cone=100, blend=1.0, size=.2, color="#ffe2bc"))
    L.append(dict(at=(AX, FY1 - .1, 5.6), to=(AX, FY1 + 1.0, 2.0), cd=420, cone=150, blend=.8, size=.2, color="#ffd49a"))
    for s in LR:
        L.append(dict(at=(AX + s * TX, FY0 - .6, 5.6), to=(AX + s * TX, FY0 + .4, 2.0), cd=300, cone=150, blend=.8, size=.2, color="#ffd49a"))
    for s, zz in ((-1, (21.3,)), (1, (21.4, 28.9, 34.35))):
        for z in zz:
            L.append(dict(at=(AX + s * TX, TY, z + .15), to=(AX + s * TX, TY - .01, z + 4), cd=520, cone=150, blend=1.0, size=.3, color="#ffc27e"))
            for a in range(4):
                e = math.radians(90 * a - 45)
                L.append(dict(at=(AX + s * TX + 4.1 * math.cos(e), TY + 4.1 * math.sin(e), z - .8), to=(AX + s * TX + 1.4 * math.cos(e), TY + 1.4 * math.sin(e), z + 4.5), cd=640, cone=100, blend=1.0, size=.2, color="#ffdcae"))
    for i in range(6):                                    # round the drum
        a = 2 * math.pi * (i + .5) / 6
        L.append(dict(at=(AX + 8.6 * math.cos(a), 10.4 + 8.6 * math.sin(a), 16.6), to=(AX + 6.4 * math.cos(a), 10.4 + 6.4 * math.sin(a), 19.5), cd=380, cone=130, blend=1.0, size=.2, color="#ffdcae"))
    c, s_ = math.cos(math.radians(OA)), math.sin(math.radians(OA))
    G = lambda x, y, z: (OX + x * c - y * s_, OY + x * s_ + y * c, z)
    for x in (-3.4, 3.4):
        L.append(dict(at=G(x, -4.4, .3), to=G(x * .8, 0, 6.0), cd=1500, cone=95, blend=1.0, size=.2, color="#ffd7a4"))
    L.append(dict(at=G(0, -.95, 6.6), to=G(0, -.3, 0), cd=300, cone=140, blend=1.0, size=.15, color="#ffd49a"))
    L.append(dict(at=G(0, -.7, 7.3), to=G(0, -.2, 10.0), cd=170, cone=160, blend=1.0, size=.4, color="#ffd49a"))
    return dict(lamps=L)


def heed(p):
    import weather as WE
    return WE.street(p, 9, .45) * (1.0 if p["n"][1] < -.7 else .7)


WEAR = dict(N=2048, weight=heed, dirt=dict(strength=.62, repairs=.6, blocks=(3.0, 1.5, .02), splash=(.40, .45), q=62))
V = [(-60, 14, 110, (0, -5, 16), 45), (-20, 5, 70, (0, -28, 12), 55), (110, 40, 120, (0, 0, 14), 45)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((10, -66, 1.7), (3, -28, 15), 66, 0), ((9.5, -36.5, 1.7), (7.4, -27, 8.6), 84, 0), ((-16.5, -39, 1.7), (-12.2, -29, 5.4), 82, 0), ((22, -34, 1.7), (15, -26, 9), 80, 0), ((62, 10, 1.7), (16, 6, 11), 62, 0), ((26, -40, 34), (12, -23, 27), 56, 0),
        ((10, -66, 1.7), (3, -28, 15), 66, 1), ((-13.5, -35, 1.7), (-11, -29, 5), 84, 1), ((-40, -52, 26), (0, 0, 12), 50, 0), ((60, 60, 45), (5, 5, 10), 48, 0), ((7.6, -42, 12), (7.6, -26, 15), 74, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    wear = dict(**WEAR, floods=dict(night(), size=1024))
    if flag("count"):
        seen = counted(["lower", "upper", "gable_", "shaft", "stage", "dome_", "nave", "drum", "roofs", "transept", "portal", "steps_", "old", "wing", "balcony", "ground", "strip", "twisted", "niche", "leaves", "tiled", "beam", "orn", "urn", "obelisk", "arched", "window_"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log(sorted(CNT.items(), key=lambda q: -q[1])[:14])
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a_, b_) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a_, b_)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else wear)
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)), sun=(-32, 38))
        sys.exit()
    publish(S, build, far, V, footprint=[(-22.8, -31.0), (18.7, -31.0), (21.4, -6.0), (21.4, 30.0), (8, 32.4), (-13.4, 29.9), (-20.4, 15.0)], extrude=1.8, reach=4.6, far_size=1024, size=(900, 700), mid=80, to=420, wear=wear)
