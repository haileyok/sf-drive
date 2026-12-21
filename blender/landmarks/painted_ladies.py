"""The Painted Ladies, 710 to 722 Steiner Street at Alamo Square (1892 to 1896): six gabled houses in a row up the hill and the corner house with its turret.

Heights, roofs, bays and stairs after the survey of 2018 (110 points per square metre), ornament and colours after photographs of 2012 to 2022. Steiner Street is -Y, +X goes up the hill to
the south (710). Z is the height above sea level less 60 m. Every house is drawn with the porch on the left and the bay on the right, x from 0 to 7.085; 720 is mirrored.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from classic import *  # noqa
import classic
import lkit
from shapely.geometry import box, Polygon as Poly
from shapely import affinity

S = Site("painted_ladies", -1477.4, -232.19, -99.4975, 60.0, "lidar 2018, footprints of the city, photographs", lots=(105612, 93068, 112735, 112685, 109792, 110065, 52851))
_z = np.load(SCRATCH / "work/landmarks/lady.npz")
classic.rel("rail")
classic._rel.update({k: _z[k] for k in _z.files})

W = 7.085
G = lambda X, Y=0: 3.69 + .0925 * X          # the pavement along the houses
PAINT = lambda B: sheet_mat("lm_ladywood", 1.6, base="ladywood") if B.fine else plain("lm_ladypaint", "#e1e1e1", .55, 0)
LADY = lambda B: sheet_mat("lm_lady", 1.0, base="lady") if B.fine else sheet_mat("lm_lady0", 1.0, base="lady0")
DRAPE = lambda: sheet_mat("lm_ladyglass0_windows" if MID[0] else "lm_ladyglass_windows", 1.0, emissive=True, base="ladyglass0" if MID[0] else "ladyglass", strength=.62)
MID = [False]           # the middle form has one paint for all that is plain: fewer draws in the first picture
PLAIN = lambda name, rough: plain("lm_ladypaint", "#e1e1e1", .55, 0) if MID[0] else plain(name, "#ffffff", rough, 0)
IRON = lambda: PLAIN("lm_iron", .42)
DARK = lambda: PLAIN("lm_dark", .8)
LAMP = lambda: plain("lm_lantern_glow", "#d8c8a0", .4, 0, "#ffc983", 5.0)
ROOM = Hall("lm_lady_rooms_windows", (3.6, 3.1, 4.4), (0, 15, 25, 40), .70, .5, 17, (0, 1, 2))
STRIP = dict(siding=(0, 512, .8), scale=(512, 448, .7), roof=(960, 448, .7))        # rows of the sheet, height in metres
WHITE = "#e6e2d6"


# ------------------------------------------------------------------ surfaces

class Slope(Wall):
    """a plane: o its origin, a along, b up the slope, n out"""

    def __init__(self, B, o, a, b):
        self.B, self.o, self.a3, self.b3 = B, Vector(o), Vector(a).normalized(), Vector(b).normalized()
        self.n = self.a3.cross(self.b3)
        self.uo = 0.0

    def P(self, u, z, d=0.0):
        return tuple(self.o + self.a3 * u + self.b3 * z + self.n * d)


def clad(B, w, g, kind, d=0.0, z0=0.0, flat=False):
    """boards, scales or roof shingles on a shape of the wall w; the rows begin at z0"""
    y0, h, H = STRIP[kind]
    if not isinstance(g, (Poly,)) and not hasattr(g, "geoms"):
        g = box(g[0], g[2], g[1], g[3])
    a, b, c, e = g.bounds
    m = LADY(B)
    for i in range(math.floor((b - z0) / H + 1e-6), math.ceil((e - z0) / H - 1e-6)):
        zr = z0 + i * H
        o = random.Random(f"{kind}{i}{round(z0 * 7)}").random() * 3.2 + 40
        f = lambda u, z: ((u + o) / 3.2, 1 - (y0 + .7 + (1 - (z - zr) / H) * (h - 1.4)) / 2048)
        q = g.intersection(box(a - 1, zr, c + 1, zr + H))
        for p in getattr(q, "geoms", [q]):
            if p.geom_type == "Polygon" and p.area > 1e-5:
                k = 1 + B.rng.uniform(-.02, .02) if kind != "roof" else 1 + B.rng.uniform(-.05, .05)
                with B.paint(tuple(v * k for v in B.tint), 0):
                    shape(B, w, [list(r.coords)[:-1] for r in (p.exterior, *p.interiors)], m, d, uv=f)


def holes(u0, u1, z0, z1, hs):
    g = box(u0, z0, u1, z1)
    for a, b, c, d in hs:
        g = g.difference(box(a, c, b, d))
    return g


def path_band(B, pts, prof, t, mat=None):
    with B.paint(t, 0):
        B.band(pts, prof, mat or PAINT(B), closed=False)


def pbox(B, x0, x1, y0, y1, z0, z1, t, faces="xXyYzZ"):
    with B.paint(t, 0):
        B.box(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0), PAINT(B), faces=faces)


def panel(B, w, u0, u1, z0, z1, frame, field, d=0.0, b=.05, out=.03):
    """a framed panel standing out of the wall, its field a little deeper"""
    m = PAINT(B)
    if not B.fine:
        with B.paint(frame, 0):
            w.rect(u0, u1, z0, z1, m, d + .012)
        with B.paint(field, 0):
            w.rect(u0 + b, u1 - b, z0 + b, z1 - b, m, d + .022)
        return
    with B.paint(frame, 0):
        rim(B, w, [(u0, z0), (u1, z0), (u1, z1), (u0, z1)], [(0, d), (0, d + out), (b * .55, d + out), (b, d + .006)], m, closed=True)
    with B.paint(field, 0):
        w.rect(u0 + b, u1 - b, z0 + b, z1 - b, m, d + .006)


LIT = {0: (0, 1, 2), 1: (3, 4), 2: (5,), 3: (6,), 4: (6,), 5: (7,), 6: (8,), 7: (9,)}         # look -> cells of the sheet (lady_sheets.py), upper row; 0 lace, 1 voile, 2 half curtain,
UNLIT = {0: (0, 0, 8), 1: (1,), 2: (2,), 3: (3,), 4: (4,), 5: (5,), 6: (6,), 7: (7,)}         # 3 brown louvres, 4 walnut, 5 off-white slats, 6 half up, 7 a roller blind; lower row


def drape(i, lit, r=None, n=0):
    """corners of a cell: the n-th of those that show the look, so that no two windows of a bay are alike; r: one in two is turned round"""
    c = (LIT if lit else UNLIT)[i]
    c = c[n % len(c)] if r else c[-1]
    x0, x1, y0, y1 = c * 204 + 4, c * 204 + 200, 6, 432
    if r and r.random() < .5:
        x0, x1 = x1, x0
    o = 0 if lit else 512
    return [(x0 / 2048, 1 - (y1 + o) / 1024), (x1 / 2048, 1 - (y1 + o) / 1024), (x1 / 2048, 1 - (y0 + o) / 1024), (x0 / 2048, 1 - (y0 + o) / 1024)]


def leaded(i, lit):
    x0, x1, y0, y1 = (i + (0 if lit else 3)) * 341 + 1, (i + (0 if lit else 3)) * 341 + 340, 439, 509
    return [(x0 / 2048, 1 - y1 / 1024), (x1 / 2048, 1 - y1 / 1024), (x1 / 2048, 1 - y0 / 1024), (x0 / 2048, 1 - y0 / 1024)]


def sash(B, w, u0, u1, z0, z1, C, key, look=None, top=0.0, d=0.0, case=.10, sill=True, head=True, room=None, mid=.52, lit=None):
    """a window that slides up: casing, two sashes one behind the other, the pane. look: 0 to 4 a curtain, None the room; top: height of a leaded light over it. The hole is u0 to u1, z0 to z1"""
    m = PAINT(B)
    r = random.Random(f"{key}")
    lit = r.random() < .5 if lit is None else lit
    back = .11
    with B.paint(C["trim"], 0):
        w.reveal(u0, u1, z0, z1, d, d - back, m)
        if case:
            c = case
            if B.fine:
                for a, b in ((u0 - c, u0), (u1, u1 + c)):
                    w.slab(a, b, z0 - .02, z1 + c, d, d + .035, m, "FLR")
                    w.slab(a + .025, b - .025, z0 + .10, z1 - .02, d + .035, d + .047, m, "FLRTB")
                w.slab(u0, u1, z1, z1 + c, d, d + .035, m, "FB")
            else:
                for a, b, e, f in ((u0 - c, u0, z0, z1 + c), (u1, u1 + c, z0, z1 + c), (u0, u1, z1, z1 + c)):
                    w.rect(a, b, e, f, m, d + .03)
            if head:
                if B.fine:
                    B.ledge(w, u0 - c - .03, u1 + c + .03, z1 + c, [(.035, 0), (.05, .02), (.05, .05), (.11, .08), (.12, .11), (0, .125)], m, d)
                else:
                    w.slab(u0 - c - .06, u1 + c + .06, z1 + c, z1 + c + .11, d, d + .10, m, "FTB")
        if sill:
            w.slab(u0 - case - .04, u1 + case + .04, z0 - .07, z0, d - back, d + .09, m)
    s = PAINT(B)
    g0 = d - back
    zt = z1 - top
    zm = z0 + (zt - z0) * mid
    e = .05
    room = room or (key, (u0 + u1) / 2, z0 - .75)
    with B.paint(C["sash"], 0):
        if top:
            w.slab(u0, u1, zt - .03, zt + .03, g0 + .02, g0 + .07, s, "FTB")
        f = "FLRTB" if B.fine else "F"
        for a, b, o in ((zm - .02, zt - (.03 if top else 0), .045), (z0, zm + .025, .01)):      # the upper sash stands in front
            for q in ((u0, u0 + e, a, b), (u1 - e, u1, a, b)):
                w.slab(*q, g0 + o - .02, g0 + o + .025, s, "FLR" if B.fine else "F")
            for q in ((u0 + e, u1 - e, b - .045, b), (u0 + e, u1 - e, a, a + (.045 if o > .02 else .075))):
                w.slab(*q, g0 + o - .02, g0 + o + .025, s, "FTB" if B.fine else "F")
    with B.paint((1, 1, 1), 0):
        for a, b, o in ((zm, zt, .03), (z0, zm, -.008)):
            if look is None:
                w.rect(u0, u1, a, b, ROOM.mat(), g0 + o, ROOM.uv(room[0], u0, u1, a, b, room[1], room[2], lit))
            else:
                q = drape(look, lit, r, sum(int(v) for v in key if isinstance(v, (int, bool))) if isinstance(key, tuple) else 0)
                v = lambda z: q[0][1] + (q[2][1] - q[0][1]) * (z - z0) / (zt - z0)
                w.rect(u0, u1, a, b, DRAPE(), g0 + o, [(q[0][0], v(a)), (q[1][0], v(a)), (q[1][0], v(b)), (q[0][0], v(b))])
        if top:
            w.rect(u0, u1, zt, z1, DRAPE(), g0 + .02, leaded(r.randrange(3), lit))


def turned(B, x, y, z0, z1, r, t, seg=10, square=.0):
    """a turned post: block, vase, rings, a long taper, block"""
    H = z1 - z0
    p = [(.95, 0), (.95, .02), (.70, .03), (.98, .07), (1.0, .11), (.62, .16), (.60, .175), (.84, .185), (.84, .20), (.60, .21), (.74, .24), (.80, .45), (.66, .78), (.62, .80), (.82, .81), (.82, .825), (.58, .835), (.58, .88), (.95, .93), (.95, 1.0)]
    with B.paint(t, 0):
        B.lathe([(a * r, b * H) for a, b in p], PAINT(B), seg, (x, y, z0))


def finial(B, x, y, z, h, r, t, seg=8):
    p = [(1.0, 0), (1.0, .06), (.45, .10), (.40, .18), (.95, .28), (1.0, .34), (.55, .46), (.36, .52), (.60, .58), (.62, .62), (.34, .66), (.46, .74), (.44, .84), (.20, .95), (0, 1.0)]
    with B.paint(t, 0):
        B.lathe([(a * r, b * h) for a, b in p], PAINT(B), seg, (x, y, z))


def balusters(B, w, u0, u1, z0, z1, C, kind, d=0.0):
    """rail, foot and what stands between them"""
    m = PAINT(B)
    t = .07
    with B.paint(C["trim"], 0):
        w.slab(u0, u1, z0, z0 + .06, d - t, d + t * .8, m, "FTLRB" if B.fine else "FT")
        w.slab(u0, u1, z1 - .07, z1, d - t - .03, d + t + .03, m, "FTLRB" if B.fine else "FT")
    a, b = z0 + .06, z1 - .07
    L = u1 - u0
    if kind == "turned":
        n = max(1, round(L / .125))
        with B.paint(C.get("bal", C["trim"]), 0):
            for i in range(n):
                q = w.P(u0 + L * (i + .5) / n, 0, d)
                if B.fine:
                    B.lathe([(k * .042, a + (b - a) * h) for k, h in ((.95, 0), (.95, .10), (.55, .13), (1.0, .30), (1.0, .38), (.45, .62), (.42, .80), (.80, .86), (.95, .90), (.95, 1))], m, 6, (q[0], q[1], 0), phase=30)
                else:
                    B.lathe([(.034, a), (.034, b)], m, 5, (q[0], q[1], 0), phase=90)
    elif kind in ("rings", "fret"):         # sawn boards: 720 has rings, 718 a chequer of blocks
        n = max(1, round(L / (.30 if kind == "rings" else .17)))
        p = L / n
        g = box(u0, a, u1, b)
        for i in range(n):
            c, zc = u0 + p * (i + .5), (a + b) / 2
            if kind == "rings":
                k = affinity.scale(Poly(arc(0, 0, 1, 0, 360, 14 if B.fine else 6)[:-1]), p * .36, (b - a) * .40)
                g = g.difference(affinity.translate(k, c, zc))
                if B.fine:
                    g = g.union(affinity.translate(affinity.scale(k, .52, .52), c, zc))
                    g = g.union(box(c - .012, zc - (b - a) * .42, c + .012, zc + (b - a) * .42))
            else:
                for j in range(3):
                    z = a + (b - a) * (j + .5) / 3
                    if (i + j) % 2:
                        g = g.difference(box(c - p * .42, z - (b - a) * .135, c + p * .42, z + (b - a) * .135))
        with B.paint(C["trim"], 0):
            if B.fine:
                solid(B, w, g, d - .02, d + .02, m, m)
                solid(B, Tilt2(w), affinity.scale(g, -1, 1, origin=(w.L / 2, 0)), d - .021, d - .02, m, m)
            else:
                solid(B, w, g, d, d + .02, m, m) if kind != "fret" else shape(B, w, [[(u0, a), (u1, a), (u1, b), (u0, b)]], m, d + .02)
    elif kind == "arcs":            # 712: little columns under arches
        n = max(1, round(L / .19))
        p = L / n
        g = box(u0, a + (b - a) * .62, u1, b)
        for i in range(n):
            c = u0 + p * (i + .5)
            g = g.difference(Poly(arc(c, a + (b - a) * .62, p * .40, 0, 180, 8 if B.fine else 4) + [(c - p * .4, a), (c + p * .4, a)]))
        with B.paint(C["trim"], 0):
            solid(B, w, g, d - .025, d + .025, m, m) if B.fine else shape(B, w, [list(q.exterior.coords)[:-1] for q in [g if g.geom_type == "Polygon" else g.geoms[0]]], m, d + .025)
        with B.paint(C["acc2"], 0):
            for i in range(n + 1):
                c = min(u1 - .03, max(u0 + .03, u0 + p * i))
                w.slab(c - .026, c + .026, a, a + (b - a) * .62, d - .026, d + .026, m, "FLR" if B.fine else "F")
                if B.fine:
                    w.slab(c - .036, c + .036, a + (b - a) * .55, a + (b - a) * .62, d - .036, d + .036, m, "FLRTB")
                    w.slab(c - .038, c + .038, a, a + .07, d - .038, d + .038, m, "FLRT")


def pilaster(B, w, c, z0, z1, s, C, d=0.0, flute=3, cap=True, sides="LR"):
    """a flat fluted post on a wall, a leaf capital, a base"""
    m = PAINT(B)
    h = s / 2
    e = .05
    with B.paint(C["trim"], 0):
        if not B.fine:
            w.slab(c - h, c + h, z0, z1, d, d + e, m, "F" + sides)
            w.slab(c - h - .03, c + h + .03, z1 - .22, z1 - .06, d, d + e + .04, m, "FTB" + sides)
            return
        w.slab(c - h - .02, c + h + .02, z0, z0 + .16, d, d + e + .025, m, "FLRT")
        w.slab(c - h - .008, c + h + .008, z0 + .16, z0 + .20, d, d + e + .012, m, "FLRT")
        z2 = z1 - .30 if cap else z1 - .06
        q = s / (flute * 2 + 1)
        for i in range(flute * 2 + 1):              # ribs, and the grooves between them
            a = c - h + q * i
            w.rect(a, a + q, z0 + .20, z2, m, d + (e if i % 2 == 0 else e - .018))
            if i % 2 == 0:
                w.slab(a, a + q, z0 + .20, z2, d + e - .018, d + e, m, "LR")
        w.slab(c - h, c + h, z0 + .20, z2, d, d + e - .018, m, "LR")
    if cap:
        with B.paint(C["gold"], 0):
            w.slab(c - h - .012, c + h + .012, z2, z2 + .03, d, d + e + .014, m, "FLRTB")
        with B.paint(C["trim"], 0):
            w.slab(c - h, c + h, z2 + .03, z1 - .06, d, d + e, m, "FLR")
        with B.paint(C["cap"], 0):
            B.carve(w, "la_cap", c, z2 + .035, s * 1.18, d + e, 1.0, height=z1 - .065 - z2 - .035, mat=LADY(B))
    with B.paint(C["trim"], 0):
        w.slab(c - h - .035, c + h + .035, z1 - .06, z1, d, d + e + .04, m, "FLRTB")


def post(B, x, y, z0, z1, s, C, flute=True, cap=True):
    """the same standing free, seen from all sides"""
    for a, b in (((x - s / 2, y), (x + s / 2, y)), ((x, y - s / 2), (x, y + s / 2)), ((x + s / 2, y), (x - s / 2, y)), ((x, y + s / 2), (x, y - s / 2))):
        w = Wall(B, a, b)
        pilaster(B, w, s / 2, z0, z1, s, C, s / 2 - .05, 3 if flute else 1, cap, "")
    if not B.fine:
        return
    with B.paint(C["trim"], 0):
        B.box((x, y, z1 - .03), (s + .07, s + .07, .06), PAINT(B), faces="zZ")
        for k in (-1, 1):
            for j in (-1, 1):
                pass


def fan(B, w, u, z, C, side=1, k=1.0, d=0.0, t=.05, colour="fan"):
    """the quarter sun that hangs in the corner between post and beam; its corner at (u, z), it opens to +u (side 1) or -u"""
    A, H = .60 * k, .47 * k
    n = 7
    if B.fine:
        P = [(0, 0)]
        for i in range(n):
            for f in (.08, .5, .92):
                a = math.radians(90 * (i + f) / n)
                r = 1.0 - .07 * (1 - math.sin(f * math.pi))
                P.append((A * r * math.cos(a), -H * r * math.sin(a)))
    else:
        P = [(0, 0)] + [(A * math.cos(math.radians(q)), -H * math.sin(math.radians(q))) for q in (0, 45, 90)]
    P = [(u + side * x, z + y) for x, y in P]
    with B.paint(C["trim"], 0):
        solid(B, w, Poly(P), d - t, d, PAINT(B), PAINT(B))
        if B.fine:
            solid(B, Tilt2(w), affinity.scale(Poly(P), -1, 1, origin=(w.L / 2, 0)), t - .001 - d, t - d, PAINT(B), PAINT(B))
    if B.fine:
        with B.paint(C[colour] if colour in C else C["trim"], 0):
            B.carve(w, "la_fan", u + side * .31 * k, z - .50 * k, .62 * k, d, 1.0, flip=side < 0, mat=LADY(B))
    # the drop at its foot
    x, y, _ = w.P(u + side * .045, 0, d - t / 2)
    with B.paint(C["trim"], 0):
        B.lathe([(0, z - H - .13), (.028, z - H - .10), (.036, z - H - .07), (.018, z - H - .035), (.034, z - H - .02), (.034, z - H + .02)], PAINT(B), 6, (x, y, 0))


def spindles(B, w, u0, u1, z0, z1, C, kind, d=0.0):
    """the open frieze under a beam"""
    m = PAINT(B)
    with B.paint(C["trim"], 0):
        w.slab(u0, u1, z0, z0 + .035, d - .03, d + .03, m, "FTB" if B.fine else "F")
        a, b = z0 + .035, z1
        L = u1 - u0
        if kind == "knots":         # 718, 720: three rows of beads on bars
            n = max(2, round(L / (.125 if B.fine else .25)))
            for i in range(n):
                u = u0 + L * (i + .5) / n
                w.slab(u - .012, u + .012, a, b, d - .012, d + .012, m, "FLR" if B.fine else "F")
                for j in range(3 if B.fine else 0):
                    z = a + (b - a) * (j + .5) / 3
                    w.slab(u - .032, u + .032, z - .024, z + .024, d - .028, d + .028, m, "FLRTB")
            for j in (1, 2):
                z = a + (b - a) * j / 3
                w.slab(u0, u1, z - .012, z + .012, d - .012, d + .012, m, "FTB" if B.fine else "F")
        else:                       # turned bars close together
            n = max(2, round(L / (.095 if B.fine else .19)))
            for i in range(n):
                q = w.P(u0 + L * (i + .5) / n, 0, d)
                H = b - a
                B.lathe([(.013, a), (.013, a + .22 * H), (.026, a + .34 * H), (.013, a + .48 * H), (.013, a + .62 * H), (.024, a + .74 * H), (.013, a + .86 * H), (.013, b)] if B.fine else [(.024, a), (.024, b)], m, 5, (q[0], q[1], 0))


def lattice(B, w, g, p, bar, C, d0, d1, t):
    """crossing laths over a shape"""
    a, b, c, e = g.bounds
    m = PAINT(B)
    if not B.fine:
        p *= 2
        bar *= 2
    L = [box(a + p * (i + .5) - bar / 2, b, a + p * (i + .5) + bar / 2, e) for i in range(int((c - a) / p) + 1)] + [box(a, b + p * (i + .5) - bar / 2, c, b + p * (i + .5) + bar / 2) for i in range(int((e - b) / p) + 1)]
    q = unary_union(L).intersection(g)
    with B.paint(t, 0):
        solid(B, w, q, d0, d1, m, m) if B.fine else [shape(B, w, [list(r.coords)[:-1] for r in (k.exterior, *k.interiors)], m, d1) for k in getattr(q, "geoms", [q])]


def frieze(B, w, u0, u1, z0, z1, cell, C, d=0.0):
    """carved cells one after another"""
    s = classic.rel(cell)[3]
    n = max(1, round((u1 - u0) / (s[0] * (z1 - z0) / s[1])))
    p = (u1 - u0) / n
    with B.paint(C["carve"], 0):
        for i in range(n):
            B.carve(w, cell, u0 + p * (i + .5), z0, p, d, 1.0, height=z1 - z0, mat=LADY(B))


# ------------------------------------------------------------------ a house of the row

def shell(B, k, H, C):
    """side walls, back, roofs, slots between the houses, chimneys"""
    P_, F2, E, R, Rr = H["P"], H["F2"], H["E"], H["R"], H["Rr"]
    x0, x1, yw, ym, yb = H.get("x0", .14), W - .14, .90, 5.2, 15.6
    X0 = W * k
    g0 = min(G(X0), G(X0 + W)) - .6
    zr = H.get("back", g0)
    ty = LADY(B)
    with B.paint(C["side"], 0):
        for a, b, zt in (((x0, ym), (x0, yw), E - .3), ((x1, yw), (x1, ym), E - .3)):
            w = Wall(B, a, b)
            hs = []
            if k == -2 and a[0] < 3:
                pass
            clad(B, w, box(0, g0, w.L, zt), "siding", z0=P_)
        for a, b in (((x1, ym), (W, ym)), ((0, ym), (x0, ym))):         # the wide part begins
            w = Wall(B, a, b)
            clad(B, w, box(0, g0, w.L, E - .3), "siding", z0=P_)
        for a, b in (((W, ym), (W, yb)), ((0, yb), (0, ym))):
            w = Wall(B, a, b)
            clad(B, w, box(0, min(g0, zr), w.L, Rr - 3.62), "siding", z0=P_)
        w = Wall(B, (W, yb), (0, yb))
        hs = []
        for i, z in enumerate((P_, F2)):
            for u in (1.5, 5.3):
                hs.append((u - .48, u + .48, z + .85, z + 2.45))
        clad(B, w, holes(0, W, zr, Rr - 3.62, hs), "siding", z0=P_)
        clad(B, w, Poly([(0, Rr - 3.62), (W, Rr - 3.62), (W - 3.6, Rr - .03)]), "siding", z0=P_)
    for i, h in enumerate(hs):
        sash(B, w, *h, C, ("back", k, i), case=.09, head=False)
    # roofs: the front one, the higher one behind it with its hip
    rt = C["roof"]
    sl = math.sqrt(.5)
    o = .10
    with B.paint(rt, 0):
        yf, m = -.62, W / 2
        L = (m - o) / sl
        for a, x, s in (((0, -1, 0), o, 1), ((0, 1, 0), W - o, -1)):
            zed = R - (m - o)
            q = Slope(B, (x, 8.9 if s > 0 else yf, zed), a, (s, 0, 1))
            clad(B, q, box(0, 0, 8.9 - yf, L), "roof")
        ox = 3.6
        yr = 8.75
        for a, x, s, run in (((0, -1, 0), 0, 1, ox), ((0, 1, 0), W, -1, W - ox)):
            zed = Rr - run
            y1 = yb + .18
            L = run / sl
            u = lambda y: (y1 - y) if s > 0 else y - (yr - run)
            q = Slope(B, (x, y1 if s > 0 else yr - run, zed), a, (s, 0, 1))
            clad(B, q, Poly([(u(yr - run), 0), (u(y1), 0), (u(y1), L), (u(yr), L)] if s < 0 else [(u(y1), 0), (u(yr - run), 0), (u(yr), L), (u(y1), L)]), "roof")
        q = Slope(B, (0, yr - ox, Rr - ox), (1, 0, 0), (0, 1, 1))
        clad(B, q, Poly([(0, 0), (W, 0), (ox, ox / sl)]), "roof")
        if B.fine:      # ridge caps
            for a, b in (((m, yf, R), (m, yr - .3, R)), ((ox, yr, Rr), (ox, yb + .18, Rr)), ((ox, yr, Rr), (ox + 2.2, yr - 2.2, Rr - 2.2)), ((ox, yr, Rr), (ox - 2.2, yr - 2.2, Rr - 2.2))):
                beam(B, a, b, .26, .05, PAINT(B), chamfer=0)
    with B.paint(C["trim"], 0):       # gutters and what the roof stands on
        for x, s in ((0.02, -1), (W - .02, 1)):
            w = Wall(B, (x, yb + .1), (x, .3)) if s < 0 else Wall(B, (x, .3), (x, yb + .1))
            zg = R - m + .02
            u0, u1 = (yb + .1 - 5.3, yb - .2) if s < 0 else (0, 5.0)
            w.slab(u0, u1, zg - .16, zg + .06, -.14, .02, PAINT(B), "FTB")
    ch = H.get("chimney")
    if ch:
        x, y, zt, s, tint = ch
        with B.paint(col(tint), 0):
            zb = R - 3.6
            clad(B, Wall(B, (x - s / 2, y - s / 2), (x + s / 2, y - s / 2)), box(0, zb, s, zt), "roof") if False else B.box((x, y, (zb + zt) / 2), (s, s, zt - zb), PAINT(B), faces="xXyY")
            B.box((x, y, zt + .05), (s + .12, s + .12, .14), PAINT(B), faces="xXyYzZ")
        with B.paint(raw("#8b8d8e"), 0):
            for i, (r, h) in enumerate(H.get("flues", ((.10, .9),))):
                xx = x + (i - (len(H.get("flues", (1,))) - 1) / 2) * .26
                B.cyl((xx, y, zt + .1), (xx, y, zt + h), r, mat=IRON(), seg=9)
                B.lathe([(r * 1.7, zt + h - .02), (r * 1.7, zt + h + .06), (0, zt + h + .22)], IRON(), 9, (xx, y, 0))
    # what stands behind: low additions
    for a, b, y1, z1 in H.get("rear", ()):
        with B.paint(C["side"], 0):
            for p, q in (((b, yb), (b, y1)), ((b, y1), (a, y1)), ((a, y1), (a, yb))):
                w = Wall(B, p, q)
                clad(B, w, box(0, zr, w.L, z1), "siding", z0=P_)
        with B.paint(raw("#77736c", 1.2), 0):
            B.flat([[(a, yb), (b, yb), (b, y1), (a, y1)]], z1, PAINT(B))
    # the slot on the right: ground, a gate of boards
    gz = lambda x: G(X0 + x)
    a, b = x1, W + .14 if k < 3 else W + .02
    with B.paint(col("#77736a"), 0):
        B.quad((a, -.12, gz(a) + .012), (b, -.12, gz(b) + .012), (b, ym, gz(b) - .1), (a, ym, gz(a) - .1), PAINT(B))
    if k < 3:
        w = Wall(B, (a, .55), (b, .55))
        with B.paint(C["gate"], 0):
            w.rect(0, b - a, gz(a) - .1, gz(a) + 1.95, PAINT(B))
            w.slab(-.01, b - a + .01, gz(a) + 1.95, gz(a) + 2.03, -.04, .05, PAINT(B), "FTB")


def base(B, k, H, C):
    """stairs, the wall under the porch, the garage under the bay"""
    P_ = H["P"]
    X0, m = W * k, PAINT(B)
    flip = k == -2
    gz = lambda x: G(X0 + (W - x if flip else x))
    s0, s1 = .43, 2.10
    n = max(9, round((P_ - gz(1.2) - .02) / .178))
    run, y0 = .228, -.14
    yb = y0 - run * n
    zb = gz(1.2)
    w = Wall(B, (0, 0), (W, 0))
    # steps: tread, riser, a round nose
    with B.paint(C["steps"], 0):
        h = (P_ - zb) / n
        for i in range(n):
            z, d = P_ - h * i, -y0 + run * i
            f = d + run
            if B.fine:
                rim_ = [(z - h - (.12 if i == n - 1 else 0), f - .025), (z - .045, f - .025), (z - .04, f + .004), (z - .02, f + .012), (z - .003, f + .002), (z, f - .012), (z, d - .03)]
            else:
                rim_ = [(z - h, f), (z, f), (z, d - .03)]
            for (z1, d1), (z2, d2) in zip(rim_, rim_[1:]):
                B.raw([w.P(s0, z1, d1), w.P(s1, z1, d1), w.P(s1, z2, d2), w.P(s0, z2, d2)], [[0, 1, 2, 3]], [[(0, z1 - d1), (s1 - s0, z1 - d1), (s1 - s0, z2 - d2), (0, z2 - d2)]], m)
    # cheeks with a rounded cap, and the newel at the foot of each
    t = .20
    for c in (s0 - t / 2, s1 + t / 2):
        g = gz(c) - .15
        top = lambda y: P_ + .34 + (y - y0) * (P_ - zb) / (yb - y0) * -1 if False else P_ + .34 - (y0 - y) / (y0 - yb) * (P_ - zb)
        ye = yb - .10
        for x, s in ((c - t / 2, -1), (c + t / 2, 1)):
            q = Wall(B, (x, .0), (x, ye)) if s < 0 else Wall(B, (x, ye), (x, .0))
            Y = lambda y: (-y) if s < 0 else (y - ye)
            pts = [(Y(.0), g), (Y(ye), g), (Y(ye), top(ye)), (Y(y0), top(y0)), (Y(.0), top(y0))]
            with B.paint(C["cheek"], 0):
                shape(B, q, [pts if s < 0 else pts[::-1]], m, uv=lambda a, b: (a, b))
        with B.paint(C["cope"], 0):             # the cap follows the stairs
            A, D = Vector((c, .0, top(y0))), Vector((c, ye, top(ye)))
            K = [A, Vector((c, y0, top(y0))), D]
            for a, b in zip(K, K[1:]):
                beam(B, a + Vector((0, 0, .03)), b + Vector((0, 0, .03)), t + .09, .11, m, chamfer=.03 if B.fine else 0)
        yn, r = ye - .10, .17
        zg, zt = gz(c) - .12, max(top(ye) + .12, gz(c) + .92)
        with B.paint(C["cheek"], 0):
            if C.get("newel") == "round":
                B.lathe([(r + .02, zg), (r + .02, zg + .25), (r, zg + .28), (r, zt - .12), (r + .025, zt - .10), (r + .025, zt - .04), (r * .8, zt + .03), (r * .75, zt + .06), (r * .45, zt + .12), (0, zt + .14)], m, 14, (c, yn, 0))
            else:
                B.box((c, yn, (zg + zt) / 2), (r * 2, r * 2, zt - zg), m, faces="xXyY")
                B.box((c, yn, zt + .035), (r * 2 + .08, r * 2 + .08, .07), m, faces="xXyYzZ")
                if B.fine:
                    B.lathe([(r * .95, zt + .07), (r * .85, zt + .12), (r * .5, zt + .17), (0, zt + .19)], m, 12, (c, yn, 0))
        if B.fine or c > 1:                     # the iron rail
            with B.paint(C["rail"], 0):
                a, b = (c, y0 - .05, top(y0) + .50), (c, ye + .05, top(ye) + .50)
                q = [(c, y0 - .02, top(y0) + .62), a, b, (c, ye - .06, top(ye) + .43), (c, ye - .14, top(ye) + .36), (c, ye - .15, top(ye) + .29), (c, ye - .09, top(ye) + .27)] if B.fine else [a, b]
                B.tube(q, .019, IRON(), 6)
                for f in (.12, .52, .92) if B.fine else ():
                    y = a[1] + (b[1] - a[1]) * f
                    B.tube([(c, y, top(y) + .04), (c, y, top(y) + .49)], .013, IRON(), 5)
                    if C.get("scroll"):
                        for s in (-1, 1):
                            B.tube([(c, y + s * .16 * abs(math.cos(q)) * 1.0 * (1 - .5 * q / 5), top(y) + .30 + .10 * math.sin(q) - s * .10) for q in np.linspace(.2, 5.2, 9)], .007, IRON(), 4)
    with B.paint(C["base"], 0):     # behind the stairs nothing is open
        q = Wall(B, (H.get("x0", .14), .0), (s1 + t, .0))
        q.rect(0, q.L, zb - .4, P_ - .1, m)
    bed(B, s1 + t + .03, 2.86, -1.75, gz, C, k)
    small(B, k, H, C, gz, w, s1 + t / 2, top, y0)
    # the wall under the porch, right of the stairs; its little door
    zc = P_ - .16
    a, b = s1 + t, 2.95
    with B.paint(C["base"], 0):
        q = Wall(B, (a, -.02), (b, -.02))
        if C.get("rock"):           # blocks with a rough face, cast stone
            clad_rock(B, q, 0, b - a, gz(b) - .2, zc, C)
        else:
            clad(B, q, box(0, gz(b) - .2, b - a, zc), "siding", z0=P_)
        for x, s in ((b, 1),):      # side of the garage
            q = Wall(B, (x, -.02), (x, 1.5))
            clad(B, q, box(0, gz(b) - .5, 1.52, zc), "siding", z0=P_)
    if C.get("hatch"):
        q = Wall(B, (a, -.02), (b, -.02))
        with B.paint(C["trim"], 0):
            q.slab(.08, b - a - .08, gz(b) + .02, gz(b) + .92, 0, .03, m, "FLRT")
        with B.paint(C["base"], 0):
            for i in range(5):
                q.slab(.14 + i * .098, .14 + i * .098 + .092, gz(b) + .06, gz(b) + .86, .03, .045, m, "FLRT")
    # garage
    x0, x1, yg = b, W - .14, 1.5
    zg = gz(x0 + 1.7) - .30
    dr = lambda x, y: gz(x) + .012 + (zg - gz(x)) * max(0, (y + .25) / (yg + .25))
    with B.paint(col("#8d8a83"), 0):
        N = 4 if B.fine else 2
        for i in range(N):
            y1, y2 = -.25 + (yg + .25) * i / N, -.25 + (yg + .25) * (i + 1) / N
            f = lambda y: (y + .25) / (yg + .25)
            z = lambda x, y: gz(x) + .012 + (zg - gz(x)) * (f(y) ** 1.4)
            B.quad((x0, y1, z(x0, y1)), (x1, y1, z(x1, y1)), (x1, y2, z(x1, y2)), (x0, y2, z(x0, y2)), M.smooth if B.fine else m)
    with B.paint(C["base2"], 0):
        q = Wall(B, (x1, yg), (x1, .9))
        clad(B, q, box(0, zg - .3, .6, zc), "siding", z0=P_)
        q = Wall(B, (x0, yg), (x1, yg))
        d0, d1 = .30, 2.86
        zt = zc - .16
        clad(B, q, holes(0, x1 - x0, zg - .1, zc, [(d0, d1, zg - .11, zt)]), "siding", z0=P_)
    with B.paint(C["trim"], 0):
        q.reveal(d0, d1, zg - .1, zt, 0, -.12, m, "LRT")
        for a, b in ((d0 - .13, d0), (d1, d1 + .13)):
            q.slab(a, b, zg - .1, zt + .13, 0, .05, m, "FLR")
        q.slab(d0, d1, zt, zt + .13, 0, .05, m, "FB")
        # soffit under the bay
        B.flat([[(x0, .0), (x1, .0), (x1, yg), (x0, yg)]], zc, m, up=False)
    garage(B, q, d0, d1, zg + .01, zt, C, k)
    # the narrow door beside it
    a, b = d1 + .22, x1 - x0 - .06
    if b - a > .5:
        with B.paint(C["gate"], 0):
            q.slab(a, b, zg, zg + 1.95, 0, .035, m, "FLRT")
            for u in np.linspace(a + .1, b - .1, 5) if B.fine else ():
                q.slab(u - .012, u + .012, zg + .12, zg + 1.85, .035, .055, m, "FLR")
            if B.fine:
                for z in (.16, .95, 1.80):
                    q.slab(a + .06, b - .06, zg + z - .015, zg + z + .015, .035, .06, m, "FTB")


GREEN = ("#3f5a2a", "#4d6b33", "#35502a", "#5c7a3c")


def leaves(B, c, r, n, seed, size=.055, tones=GREEN, flat=.75):
    """a bush: a dark core and leaves that stand out of it, each drawn from both sides"""
    R = random.Random(seed)
    m = PLAIN("lm_leafage", .62)
    x, y, z = c
    if not B.fine:
        with B.paint(raw(tones[0], .9), .1):
            B.sphere((x, y, z + r * flat * .8), r * .92, m, 6, 4, sz=flat)
        return
    with B.paint(raw(tones[0], .35), .1):
        B.sphere((x, y, z + r * flat * .8), r * .72, m, 7, 5, sz=flat)
    for i in range(n):
        a, h = R.uniform(0, 2 * math.pi), R.uniform(-.55, 1)
        q = math.sqrt(max(0, 1 - h * h))
        k = r * R.uniform(.70, 1.06)
        d = Vector((q * math.cos(a), q * math.sin(a), h * flat))
        p = Vector((x, y, z + r * flat * .8)) + d * k
        t = (d + Vector((R.uniform(-.7, .7), R.uniform(-.7, .7), R.uniform(-.2, .8)))).normalized()
        s = t.cross(Vector((R.uniform(-1, 1), R.uniform(-1, 1), R.uniform(-1, 1)))).normalized()
        L = size * R.uniform(.8, 1.5)
        v = [p - t * L * .5, p + s * L * .32, p + t * L * .7, p - s * L * .32]
        with B.paint(raw(R.choice(tones), R.uniform(.75, 1.25)), 0):
            B.raw(v, [[0, 1, 2, 3], [3, 2, 1, 0]], [[(0, 0)] * 4] * 2, m)


def blades(B, c, r, n, seed, tones=GREEN):
    """a tuft of long leaves that bend over"""
    R = random.Random(seed)
    m = PLAIN("lm_leafage", .62)
    if not B.fine:
        n = 5
    for i in range(n):
        a = R.uniform(0, 2 * math.pi)
        L, w = r * R.uniform(.8, 1.5), .016 if B.fine else .05
        o = Vector((c[0] + .05 * math.cos(a), c[1] + .05 * math.sin(a), c[2]))
        e, s = Vector((math.cos(a), math.sin(a), 0)), Vector((-math.sin(a), math.cos(a), 0))
        P = [o + e * (L * .62 * t ** 1.6) + Vector((0, 0, L * (t - .42 * t * t))) for t in (0, .35, .7, 1)]
        V = [q for p, k in zip(P, (1, 1, .7, .08)) for q in (p - s * w * k, p + s * w * k)]
        F = [[2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2] for j in range(3)]
        with B.paint(raw(R.choice(tones), R.uniform(.8, 1.3)), 0):
            B.raw(V, F + [f[::-1] for f in F], [[(0, 0)] * 4] * 6, m)


def blooms(B, c, r, n, seed, tone, flat=.75, s=.035):
    if not B.fine:
        return
    R = random.Random(seed)
    m = PLAIN("lm_leafage", .62)
    for i in range(n):
        a, h = R.uniform(0, 2 * math.pi), R.uniform(-.1, 1)
        q = math.sqrt(1 - h * h) * r * 1.04
        with B.paint(raw(tone, R.uniform(.8, 1.15)), 0):
            B.sphere((c[0] + q * math.cos(a), c[1] + q * math.sin(a), c[2] + r * flat * .8 + h * r * flat * 1.06), s * R.uniform(.7, 1.2), m, 6, 4, sz=.7)


def bin_(B, x, y, z, tint, turn=0.0):
    """a cart on two wheels for the refuse"""
    m = PLAIN("lm_plastic", .5)
    with B.put(x, y, turn, z), B.paint(raw(tint), 0):
        a, b = .215, .27
        P = [(-a, -a), (a, -a), (a, a), (-a, a)]
        Q = [(-b, -b), (b, -b), (b, b), (-b, b)]
        for i in range(4):
            j = (i + 1) % 4
            B.quad((*P[i], .03), (*P[j], .03), (*Q[j], .92), (*Q[i], .92), m)
        B.box((0, -.01, .955), (.60, .60, .07), m, faces="xXyYzZ")
        if B.fine:
            B.box((0, .0, .90), (.585, .585, .045), m, faces="xXyYz")
            B.box((0, -.02, 1.0), (.42, .40, .03), m, faces="xXyYZ")
            B.cyl((-.25, .31, .93), (.25, .31, .93), .016, mat=m, seg=6, cap0=True, cap1=True)
            with B.paint(raw("#1a1a1b"), 0):
                for s in (-1, 1):
                    B.cyl((s * .20, .24, .10), (s * .26, .24, .10), .10, mat=m, seg=10, cap0=True, cap1=True)


def small(B, k, H, C, gz, w, cr, top, y0):
    """what people have put there: the number, the letter box, the bell, bins, pots. w: the wall y = 0; cr: middle of the right cheek"""
    P_, F2 = H["P"], H["F2"]
    no = {-2: "720", -1: "718", 0: "716", 1: "714", 2: "712", 3: "710"}[k]
    if B.fine:
        m = plain("lm_leaf", "#ffffff", .42, .85)
        c = 1.27
        q = Tilt2(Tilt2(w))
        with B.paint(raw("#c49a4a"), 0):
            if k == -2:         # this house is drawn as in a mirror; its number must not be
                with B.put(W, 0, flip=True):
                    letters(B, Wall(B, (0, 0), (W, 0)), no, W - c - .13, F2 - .46 - .098, .095, .14, .152, m, m, width=.26, back=False, serif=True)
            else:
                letters(B, w, no, c - .13, F2 - .46 - .098, .095, .14, .152, m, m, width=.26, back=False, serif=True)
        x0 = H.get("x0", .14) + .06
        d = Wall(B, (x0, 1.42), (BX0, 1.42))
        with B.paint(raw(("#1d1f20", "#3a3f3a", "#8b8d8e")[k % 3]), 0):         # letter box and bell beside the door
            a = (BX0 - x0) / 2 - .05 + .62 + .22
            d.slab(a, a + .24, P_ + 1.05, P_ + 1.40, 0, .10, IRON(), "FLRB")
            B.raw([d.P(a - .01, P_ + 1.38, .12), d.P(a + .25, P_ + 1.38, .12), d.P(a + .25, P_ + 1.45, 0), d.P(a - .01, P_ + 1.45, 0)], [[0, 1, 2, 3]], [[(0, 0), (.2, 0), (.2, .1), (0, .1)]], IRON())
            d.slab(a + .04, a + .20, P_ + 1.29, P_ + 1.31, .10, .108, IRON())
        with B.paint(raw("#c49a4a"), 0):
            d.slab(a + .02, a + .07, P_ + 1.52, P_ + 1.62, 0, .012, m)
            p = d.P(a + .045, P_ + 1.57, .014)
            B.sphere(p, .011, m, 6, 4)
    # pots on the porch and at the foot of the stairs
    r = random.Random(700 + k)
    for x, y, z, s in {-2: ((.62, .55, P_, 1.0),), -1: ((.62, .60, P_, 1.1), (1.98, .55, P_, .8)), 0: ((2.0, .62, P_, 1.0),), 1: ((.60, .62, P_, 1.15),), 2: ((.62, .66, P_, 1.2), (1.98, .70, P_, .9)), 3: ((1.98, .62, P_, 1.0),)}[k]:
        t = raw(r.choice(("#8f4f35", "#a3603f", "#4f5f66", "#d8d2c4")))
        with B.paint(t, 0):
            B.lathe([(.10 * s, z), (.15 * s, z + .24 * s), (.17 * s, z + .245 * s), (.17 * s, z + .29 * s), (.14 * s, z + .29 * s), (.13 * s, z + .25 * s), (0, z + .25 * s)], PLAIN("lm_plastic", .5), 12, (x, y, 0))
        if r.random() < .5:
            leaves(B, (x, y, z + .27 * s), .21 * s, 70, k * 10 + 1, .05)
            blooms(B, (x, y, z + .27 * s), .21 * s, 9, k, r.choice(("#c2314a", "#d9708a", "#e8e2d8")))
        else:
            blades(B, (x, y, z + .25 * s), .42 * s, 26, k * 10 + 2)
    # bins beside the drive
    for i, t in enumerate({-1: ("#1f2224", "#2a5a8c"), 1: ("#2a5a8c", "#3f6b3a"), 2: ("#1f2224",), 3: ("#1f2224", "#3f6b3a", "#2a5a8c")}.get(k, ())):
        x = 6.55 - .62 * i if k != 3 else 6.60
        y = -.42 if k != 3 else -.45 - .66 * i
        bin_(B, x, y, gz(x) + .02, t, r.uniform(-9, 9) + (0 if k != 3 else -90))


def bed(B, a, b, y0, gz, C, k):
    """a narrow bed between stairs and drive: a kerb, earth and plants"""
    m = PAINT(B)
    zt = gz(b) + .26
    with B.paint(C["kerb"], 0):
        for p, q in (((a, y0), (b, y0)), ((b, y0), (b, -.02))):
            w = Wall(B, p, q)
            w.slab(0, w.L, min(gz(a), gz(b)) - .15, zt, -.11, 0, m, "FT")
            if B.fine:
                w.rect(0, w.L, min(gz(a), gz(b)) - .15, zt, m, -.11) if False else None
    earth(B, a, b - .1, y0 + .10, -.02, zt - .06)
    r = random.Random(40 + k)
    x = (a + b - .1) / 2
    ys = (-.42, -.95, -1.40)
    for i, y in enumerate(ys):
        if (k + i) % 3 == 0:
            blades(B, (x + r.uniform(-.06, .06), y, zt - .07), r.uniform(.55, .75), 46, k * 7 + i)
        else:
            q = r.uniform(.26, .36)
            leaves(B, (x + r.uniform(-.05, .05), y, zt - .10), q, 110, k * 7 + i, .065)
            if (k + i) % 3 == 1:
                blooms(B, (x, y, zt - .10), q, 14, k * 5 + i, ("#d8dce8", "#c84a5c", "#8f6fb8", "#e8dfc8")[(k + i) % 4])


def earth(B, a, b, c, d, z):
    m = PAINT(B)
    with B.paint(col("#43372b"), 0):
        if not B.fine:
            return B.flat([[(a, c), (b, c), (b, d), (a, d)]], z, m)
        n, k = max(3, round((b - a) / .15)), max(3, round((d - c) / .15))
        r = random.Random(round(a * 100 + z * 10))
        V = [(a + (b - a) * i / n, c + (d - c) * j / k, z + (-.01 if i in (0, n) or j in (0, k) else r.uniform(-.02, .04))) for j in range(k + 1) for i in range(n + 1)]
        B.raw(V, [[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i] for j in range(k) for i in range(n)], [[(0, 0), (.15, 0), (.15, .15), (0, .15)]] * (n * k), m)


def clad_rock(B, w, u0, u1, z0, z1, C):
    """cast blocks with a face like broken stone"""
    m = PAINT(B)
    h, l = .30, .58
    if not B.fine:
        return w.rect(u0, u1, z0, z1, m)
    w.rect(u0, u1, z0, z1, m, -.012)
    r = random.Random(4)
    for j in range(int((z1 - z0) / h) + 1):
        z = z1 - h * (j + 1)
        u = u0 - (l / 2 if j % 2 else 0)
        while u < u1:
            a, b = max(u0, u + .008), min(u1, u + l - .008)
            if b - a > .05:
                n, k = max(2, round((b - a) / .10)), 3
                V = []
                for y in range(k + 1):
                    for x in range(n + 1):
                        e = x in (0, n) or y in (0, k)
                        V.append(w.P(a + (b - a) * x / n, z + .008 + (h - .016) * y / k, .0 if e else .018 + r.uniform(-.012, .022)))
                F = [[y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x] for y in range(k) for x in range(n)]
                B.raw(V, F, [[(u + (i % (n + 1)) * .1, z + (i // (n + 1)) * .1) for i in f] for f in F], m)
            u += l


def garage(B, w, u0, u1, z0, z1, C, k):
    """a lifting door: rows of panels, a row of panes"""
    m = PAINT(B)
    d = -.10
    with B.paint(C["garage"], 0):
        w.rect(u0, u1, z0, z1, m, d)
    rows, n = 4, 3 if k in (0, -1) else 4
    H, L = (z1 - z0) / rows, (u1 - u0) / n
    for j in range(rows):
        for i in range(n):
            a, b, c, e = u0 + L * i + .05, u0 + L * (i + 1) - .05, z0 + H * j + .05, z0 + H * (j + 1) - .05
            if j == rows - 2 and (i > 0 or k == 0):
                with B.paint(raw("#15181a"), 0):
                    w.rect(a + .04, b - .04, c + .06, e - .06, PLAIN("lm_pane", .08), d + .012)
                with B.paint(C["garage2"], 0):
                    if B.fine:
                        rim(B, w, [(a, c + .02), (b, c + .02), (b, e - .02), (a, e - .02)], [(0, d), (0, d + .025), (.045, d + .025), (.05, d + .010)], m, closed=True)
            elif B.fine:
                panel(B, w, a, b, c, e, C["garage2"], C["garage"], d, .045, .018)
    if B.fine:
        with B.paint(C["garage"], 0):
            for j in range(1, rows):
                w.slab(u0, u1, z0 + H * j - .008, z0 + H * j + .008, d - .01, d + .004, m, "TB")
        with B.paint(raw("#8f8f8c"), 0):
            q = [w.P((u0 + u1) / 2 - .07, z0 + H * .5 + .32, d + .01), w.P((u0 + u1) / 2 - .07, z0 + H * .5 + .32, d + .05), w.P((u0 + u1) / 2 + .07, z0 + H * .5 + .32, d + .05), w.P((u0 + u1) / 2 + .07, z0 + H * .5 + .32, d + .01)]
            B.tube(q, .008, IRON(), 5)


BX0, BX1, BC, YW = 3.05, 6.60, .72, .90
BAY = [(BX0, YW), (BX0 + BC, 0.0), (BX1 - BC, 0.0), (BX1, YW)]


def bay_floor(B, k, H, C, z0, z1, up):
    """one storey of the bay: dado with panels, sill, three windows between fluted posts. z1 = under the cornice"""
    m = PAINT(B)
    zs = z0 + (.70 if up else .62)
    st = C["leaded"] and (up or C["leaded"] > 1)
    path = [(BX0 - .0, YW), *BAY[1:3], (BX1, YW)]
    for i, (a, b) in enumerate(zip(BAY, BAY[1:])):
        w = Wall(B, a, b)
        L = w.L
        e = .20 if i == 1 else .17             # half width of what the posts take at each end
        wa, wb = (e + .02, L - e - .02) if i == 1 else (.23, L - .23)
        zt = z1 - .16
        with B.paint(C["body"], 0):
            w.rect(0, wa, zs, z1, m)
            w.rect(wb, L, zs, z1, m)
            w.rect(wa, wb, zt, z1, m)
            w.rect(wa, wb, zs, zs + .06, m)
        look = C["drapes"][(i + (3 if up else 0)) % len(C["drapes"])]
        sash(B, w, wa, wb, zs + .06, zt, C, (k, up, i), look, top=.34 if (st and i == 1) else 0, case=.0, sill=False, head=False, room=((k, up, i), L / 2, z0), mid=.5)
        with B.paint(C["dado"], 0):
            w.rect(0, L, z0 - .02, zs - .08, m)
        pn = C["panels"]
        if pn:
            n = {0: 1, 1: pn[0], 2: 1}[i] if up else {0: 1, 1: pn[1], 2: 1}[i]
            for q in range(n):
                p = (L - .20) / n
                panel(B, w, .10 + p * q + .03, .10 + p * (q + 1) - .03, z0 + .09, zs - .16, C["pframe"], C["pfield"], 0, .055 if n < 5 else .04, .03)
        hw = .15 if i == 1 else .13
        for c, s in ((hw / 2 + .015, 0), (L - hw / 2 - .015, 1)):
            pilaster(B, w, c, zs + .02, z1, hw, C, 0, 2)
    path_band(B, path, [(.0, zs - .09), (.03, zs - .075), (.035, zs - .045), (.09, zs - .03), (.10, zs + .012), (.02, zs + .03)], C["trim"])
    if not up:         # the bay swells out over the garage
        z = z0 - .16
        path_band(B, path, [(-.02, z), (.05, z), (.07, z + .03), (.05, z + .07), (.10, z + .10), (.10, z + .15), (.0, z + .19)], C["trim"])
    else:
        path_band(B, path, [(.06, z0 - .02), (.06, z0 + .03), (.0, z0 + .06)], C["trim"])


def lower(B, k, H, C):
    """the porch with its columns, the door, the lower half of the bay"""
    P_, F2 = H["P"], H["F2"]
    m = PAINT(B)
    x0, x1 = H.get("x0", .14), W - .14
    zc = F2 - .46              # ceiling of the porch, foot of the belt
    yd = 1.42
    bay_floor(B, k, H, C, P_, zc, False)
    with B.paint(C["body"], 0):
        w = Wall(B, (BX1, YW), (x1, YW))
        clad(B, w, box(0, P_ - .16, w.L, zc), "siding", z0=P_)
        w = Wall(B, (x0, 0.05), (x0, yd))                   # inside of the porch, left (faces +x)
        w = Wall(B, (x0 + .06, -.02), (x0 + .06, yd))
        clad(B, w, box(0, P_, w.L, zc), "siding", z0=P_)
        w = Wall(B, (x0, YW), (x0, -.02))                   # the same from the slot
        clad(B, w, box(0, P_ - 2.8, w.L, zc), "siding", z0=P_)
        w = Wall(B, (x0, -.02), (x0 + .06, -.02))
        w.rect(0, .06, P_ - .1, zc, m)
        w = Wall(B, (BX0, yd), (BX0, YW))                   # the bay's side in the porch
        clad(B, w, box(0, P_, w.L, zc), "siding", z0=P_)
    # floor and ceiling
    with B.paint(C["floor"], 0):
        B.flat([[(x0, -.16), (BX0 - .02, -.16), (BX0 - .02, yd), (x0, yd)]], P_ + .002, m)
        w = Wall(B, (x0, -.02), (BX0, -.02))
        w.slab(2.16 - x0, BX0 - x0, P_ - .16, P_, 0, .14, m, "FBL")
    with B.paint(C["ceil"], 0):
        B.flat([[(x0 - .02, -.10), (BX1 - BC + .06, -.10), (BX1 + .04, YW - .06), (x1 + .02, YW - .06), (x1 + .02, YW), (BX0, YW), (BX0, yd), (x0 - .02, yd)]], zc, m, up=False)
    door(B, k, H, C, x0 + .06, BX0, yd, P_, zc)
    # columns on their pedestals
    ys = .06
    zp = P_ + (.92 if C["porch"] != "plain" else .55)
    XS = (.33, 2.20)
    s = .23
    zh = zc - C["drop"]
    for x in (*XS, BX0 - .06):
        full = x < 2.5
        if full:
            pbox(B, x - .17, x + .17, ys - .17, ys + .17, P_ - (.1 if x > 1 else 0), zp - .07, C["ped"], "xXyY")
            if B.fine:
                for a, b in (((x - .17, ys - .17), (x + .17, ys - .17)), ((x + .17, ys - .17), (x + .17, ys + .17)), ((x - .17, ys + .17), (x - .17, ys - .17))):
                    panel(B, Wall(B, a, b), .07, .27, P_ + .18, zp - .17, C["pframe"], C["pfield"], 0, .035, .015)
                path_band(B, [(x - .17, ys + .171), (x - .17, ys - .17), (x + .17, ys - .17), (x + .17, ys + .171)], [(.03, P_ - .02), (.03, P_ + .10), (0, P_ + .13)], C["trim"])
            pbox(B, x - .21, x + .21, ys - .21, ys + .21, zp - .07, zp, C["trim"])
        if C["column"] == "turned":
            turned(B, x, ys, zp, zh, .105, C["trim"], 12)
        elif full:
            post(B, x, ys, zp, zh, s, C)
        else:
            w = Wall(B, (BX0 - .20, ys + .02), (BX0 + .02, ys + .02))
    a, b = XS[1] + .17, BX0 - .02
    w = Wall(B, (0, ys), (W, ys))
    balusters(B, w, a, b + .12, P_ + .06, zp, C, C["bal1"])
    with B.paint(C["trim"], 0):         # beam over the columns
        w.slab(x0, BX0 + .40, zc - .10, zc, -.14, .13, m, "FBL")
    p0, p1 = XS[0], XS[1]
    if C["porch"] == "arch":            # a round arch, its corners pierced or filled with a sun
        arches = [(p0 + .10, p1 - .10), (p1 + .10, BX0 + .02)]
        for u0, u1 in arches:
            r = (u1 - u0) / 2
            c = (u0 + u1) / 2
            zs = zc - .10 - min(r, .92)
            zz = max(zs - r * .15, zh - .4)
            ry = zc - .16 - zz
            N = (16 if B.fine else 8)
            A = [(c + r * .97 * math.cos(math.radians(q)), zz + ry * math.sin(math.radians(q))) for q in np.linspace(0, 180, N)]
            g = box(u0, zz, u1, zc - .10).difference(Poly(A))
            with B.paint(C["span"], 0):
                solid(B, w, g, .0, .05, m, m)
                if B.fine:
                    solid(B, Tilt2(w), affinity.scale(g, -1, 1, origin=(w.L / 2, 0)), -.001, 0, m, m)
            with B.paint(C["trim"], 0):
                rim(B, w, A, [(.0, .05), (.0, .085), (-.05, .085), (-.06, .05)], m)
                w.slab(c - .055, c + .055, zz + ry - .10, zc - .08, .05, .13, m, "FLRB")
            if B.fine and r > .5:
                with B.paint(C["carve"], 0):
                    for s_, q in ((-1, u0 + .11), (1, u1 - .11)):
                        B.carve(w, "la_ros", q, zc - .31, .15, .05, 1, mat=LADY(B))
    elif C["porch"] == "lattice":       # 716: laths with an arch cut out
        for u0, u1 in ((p0 + .08, p1 - .10), (p1 + .10, BX0 + .10)):
            c, r = (u0 + u1) / 2, (u1 - u0) / 2
            q = min(.55, r * .8)
            A = [(c + r * .98 * math.cos(math.radians(t)), zc - .22 - q + q * math.sin(math.radians(t))) for t in np.linspace(0, 180, 14 if B.fine else 7)]
            g = box(u0, zc - .22 - q, u1, zc - .10).difference(Poly(A))
            lattice(B, w, g, .115, .028, C, .0, .03, C["trim"])
            with B.paint(C["trim"], 0):
                rim(B, w, A, [(.0, .0), (.0, .055), (.045, .055), (.045, .0)], m)
        if B.fine:
            with B.paint(C["acc"], 0):
                for x in (x0 + .02, ):
                    B.carve(Wall(B, (0, -.09), (W, -.09)), "la_swag", x + .5, zc + .06, .8, 0, 1, mat=LADY(B))
    else:
        spindles(B, w, p0 + .1, p1 - .1, zc - .42, zc - .10, C, C["spin"], .02)
        spindles(B, w, p1 + .1, BX0 + .35, zc - .42, zc - .10, C, C["spin"], .02)
    # a lantern hangs in the porch
    x, y = (p0 + p1) / 2, .75
    with B.paint(raw("#22201c"), 0):
        B.cyl((x, y, zc), (x, y, zc - .30), .010, mat=IRON(), seg=4)
        B.lathe([(.02, zc - .30), (.10, zc - .36), (.10, zc - .375), (.075, zc - .38)], IRON(), 6, (x, y, 0))
        B.lathe([(0, zc - .64), (.05, zc - .625), (.06, zc - .60)], IRON(), 6, (x, y, 0))
    with B.paint((1, 1, 1), 0):
        B.lathe([(.055, zc - .605), (.080, zc - .38)], LAMP(), 6, (x, y, 0))


def door(B, k, H, C, x0, x1, y, z0, z1):
    """the front door: two leaves with glass and panels, a light over it, a frame with a cornice"""
    m = PAINT(B)
    w = Wall(B, (x0, y), (x1, y))
    L = x1 - x0
    c, h = L / 2 - .05, .62
    zd, zt = z0 + 2.10, min(z0 + 2.52, z1 - .22)
    with B.paint(C["body"], 0):
        clad(B, w, holes(0, L, z0, z1, [(c - h, c + h, z0 - .01, zt)]), "siding", z0=z0)
    with B.paint(C["trim"], 0):
        w.reveal(c - h, c + h, z0, zt, 0, -.12, m, "LRT")
        w.slab(c - h, c + h, zd - .03, zd + .04, -.12, -.03, m, "FTB")
        for s in (-1, 1):
            pilaster(B, w, c + s * (h + .09), z0, zt + .12, .15, C, 0, 2)
        B.ledge(w, c - h - .20, c + h + .20, zt + .12, [(.05, 0), (.07, .02), (.07, .06), (.14, .09), (.15, .13), (0, .15)], m)
    with B.paint((1, 1, 1), 0):
        w.rect(c - h, c + h, zd + .04, zt, DRAPE(), -.10, leaded(k % 3, True))
    with B.paint(C["door"], 0):
        for s in (0, 1):
            a, b = c - h + s * h + .008, c - .008 + s * h
            e, q = .10, -.10
            w.rect(a, b, z0 + .02, zd - .03, m, q)
            if B.fine:
                w.slab(a, b, z0 + .02, zd - .03, q - .04, q, m, "LR")
                for z2, z3 in ((.16, .50), (.58, .86)):
                    panel(B, w, a + e, b - e, z0 + z2, z0 + z3, C["door2"], C["door"], q, .035, .016)
        for s in (0, 1):
            a, b = c - h + s * h + .11, c + s * h - .11
            with B.paint((1, 1, 1), 0):
                w.rect(a, b, z0 + .98, z0 + 1.92, DRAPE(), q + .008, drape(0, k % 2 == 0))
            if B.fine:
                with B.paint(C["door2"], 0):
                    rim(B, w, [(a, z0 + .98), (b, z0 + .98), (b, z0 + 1.92), (a, z0 + 1.92)], [(-.035, q), (-.035, q + .03), (.012, q + .03), (.02, q + .01)], m, closed=True)
    if B.fine:
        with B.paint(col("#b98d3e"), 0):
            for s in (-1, 1):
                p = w.P(c + s * .06, z0 + .95, -.10)
                B.lathe([(.012, 0), (.012, .035), (.028, .045), (.030, .06), (0, .072)], m, 8, (0, 0, 0)) if False else B.sphere((p[0], p[1] - .055, p[2]), .027, m, 8, 5)
                B.cyl((p[0], p[1], p[2]), (p[0], p[1] - .05, p[2]), .010, mat=m, seg=6)
        with B.paint(col("#4b443c"), 0):         # mat
            B.box((x0 + c, y - .42, z0 + .012), (.80, .45, .02), m, faces="xXyYZ")


def belt(B, k, H, C):
    """the cornice between the storeys, the balcony and its rail"""
    F2 = H["F2"]
    m = PAINT(B)
    x0, x1 = H.get("x0", .14), W - .14
    yf = -.10
    z = F2 - .46
    P = [(x0 - .02, YW), (x0 - .02, yf), (BX1 - BC + .06, yf), (BX1 + .04, YW - .06), (x1 + .02, YW - .06)]
    if C["belt"] == "skirt":        # 710: no balcony, a little roof of shingles with a gable over the steps
        path_band(B, P, [(-.0, z), (.02, z), (.02, z + .10), (.05, z + .12), (.05, z + .22), (.14, z + .28), (.20, z + .33), (.21, z + .38), (.10, z + .40)], C["trim"])
        with B.paint(C["skirt"], 0):
            w = Wall(B, (x0, yf), (BX1 - BC + .06, yf))
            q = Slope(B, (x0 - .1, yf - .14, z + .40), (1, 0, 0), (0, .55, 1))
            clad(B, q, box(0, 0, BX1 - BC + .06 - x0 + .1, .62), "scale")
            d = Vector((BX1 + .04 - (BX1 - BC + .06), YW - .06 - yf, 0))
            q = Slope(B, (BX1 - BC + .06, yf - .14, z + .40), d, Vector((-d.y, d.x, 0)).normalized() * .55 + Vector((0, 0, 1)))
            clad(B, q, box(0, 0, d.length + .1, .62), "scale")
        w = Wall(B, (0, yf), (W, yf))
        u0, u1, zb = .20, 2.35, z + .40
        g = Poly([(u0, zb), (u1, zb), ((u0 + u1) / 2, zb + .62)])
        with B.paint(C["body2"], 0):
            solid(B, w, g, .0, .15, m, m)
        lattice(B, w, affinity.scale(g, .74, .74, origin=((u0 + u1) / 2, zb + .16)), .10, .03, C, .15, .175, C["trim"])
        with B.paint(C["trim"], 0):
            rim(B, w, [(u0 - .12, zb - .03), ((u0 + u1) / 2, zb + .69), (u1 + .12, zb - .03)], [(-.12, .13), (-.12, .19), (-.05, .24), (0, .26), (0, -.05)], m)
            rim(B, w, [(u0 - .10, zb), (u1 + .10, zb)], [(0, .15), (0, .24), (.06, .25), (.08, .15)], m)
        with B.paint(C["roof"], 0):
            for s in (0, 1):
                a, b = ((u0 - .12, zb - .03), ((u0 + u1) / 2, zb + .69)) if not s else (((u0 + u1) / 2, zb + .69), (u1 + .12, zb - .03))
                B.quad((a[0], yf - .26, a[1]), (b[0], yf - .26, b[1]), (b[0], YW, b[1]), (a[0], YW, a[1]), m)
        return
    path_band(B, P, [(-.0, z), (.02, z), (.02, z + .10), (.05, z + .12), (.05, z + .30), (.09, z + .32), (.16, z + .37), (.18, z + .40), (.19, z + .46), (-.05, z + .465)], C["trim"])
    w = Wall(B, (x0, yf), (BX1 - BC + .06, yf))
    if B.fine:
        with B.paint(C["dent"], 0):
            w.repeat(0, w.L, round(w.L / .13), .06, z + .225, z + .30, .05, .10, m, "FLRB")
    with B.paint(C["floor"], 0):
        B.flat([[(x0, yf - .02), (BX0 + BC, yf - .02), (BX0, YW), (x0, YW)]], F2 + .004, m)
    if C["bal2"]:
        zt = F2 + .82
        w = Wall(B, (0, .0), (W, .0))
        balusters(B, w, x0 + .20, BX0 + BC - .06, F2 + .04, zt, C, C["bal2"], .03)
        for x in (x0 + .10, 1.95 if C["bal2"] != "fret" else 2.05):
            pbox(B, x - .10, x + .10, -.13, .07, F2, zt + .02, C["trim"], "xXyY")
            pbox(B, x - .125, x + .125, -.155, .095, zt + .02, zt + .07, C["trim"])
            if B.fine:
                finial(B, x, -.03, zt + .07, .20, .062, C["trim"])
        w = Wall(B, (x0 + .10, YW), (x0 + .10, .0))
        balusters(B, w, 0, YW - .05, F2 + .04, zt, C, C["bal2"], .0)
    else:           # 716: a low wall of boards
        w = Wall(B, (x0, yf + .02), (BX0 + BC + .05, yf + .02))
        with B.paint(C["body"], 0):
            clad(B, w, box(0, F2, w.L, F2 + .36), "siding", z0=F2)
            B.quad((x0, yf + .02, F2 + .36), (BX0 + BC, yf + .02, F2 + .36), (BX0, YW, F2 + .42), (x0, YW, F2 + .42), m)


def upper(B, k, H, C):
    """the upper storey, the carved frieze, the gable"""
    F2, E, R = H["F2"], H["E"], H["R"]
    m = PAINT(B)
    x0, x1 = H.get("x0", .14), W - .14
    zs = E - .92               # under the beam
    yf = -.12
    bay_floor(B, k, H, C, F2, zs, True)
    w = Wall(B, (x0, YW), (BX0, YW))
    c, h = 1.28 - x0 + .1, .47
    z0, z1 = F2 + .72, zs - .20
    look = C["drapes"][5 % len(C["drapes"])]
    with B.paint(C["body"], 0):
        clad(B, w, holes(0, w.L, F2, zs, [(c - h, c + h, z0, z1)]), "siding", z0=F2)
        q = Wall(B, (BX1, YW), (x1, YW))
        clad(B, q, box(0, F2 - .1, q.L, zs), "siding", z0=F2)
    sash(B, w, c - h, c + h, z0, z1, C, (k, "b"), look, case=.13, head=True)
    with B.paint(C["ceil"], 0):
        B.flat([[(x0 - .02, yf), (x1 + .02, yf), (x1 + .02, YW), (x0 - .02, YW)]], zs, m, up=False)
    # posts at the left edge and by the bay, and what hangs between them
    ys = .0
    if C["upost"] == "turned":
        turned(B, x0 + .10, ys, F2 + (.88 if C["bal2"] else .36), zs, .085, C["trim"], 10)
    else:
        w0 = Wall(B, (0, ys), (W, ys))
        post(B, x0 + .10, ys - .02, F2 + (.88 if C["bal2"] else .36), zs, .15, C, True, True)
    w = Wall(B, (0, -.06), (W, -.06))
    if C["fans"]:
        kf = .92
        fan(B, w, x0 + .19, zs, C, 1, kf)
        fan(B, w, BX0 + BC - .06, zs, C, -1, kf)
        fan(B, w, BX1 - BC + .08, zs, C, 1, kf)
        spindles(B, w, x0 + .19 + .56, BX0 + BC - .06 - .56, zs - .30, zs, C, C["spin"], -.02)
        # brackets that carry the two ends of the cornice
        for x in (x0 + .0, x1 - .0):
            pass
    else:
        spindles(B, w, x0 + .2, BX0 + BC - .05, zs - .46, zs, C, C["spin"], -.02)
        with B.paint(C["trim"], 0):
            for u in (BX0 + BC + .06, BX1 - BC - .06):
                bracket(B, w, u, zs - .34, zs, .12, m, .26)
    # beam, frieze, brackets, cornice
    P = [(x0 - .05, YW), (x0 - .05, yf), (x1 + .05, yf), (x1 + .05, YW)]
    zf0, zf1 = zs + .20, E - .30
    path_band(B, P, [(-.02, zs), (.0, zs), (.0, zs + .08), (.02, zs + .09), (.02, zs + .15), (.05, zs + .17), (.05, zs + .19), (.0, zf0)], C["trim"])
    path_band(B, P, [(.0, zf0), (.0, zf1)], C["frz"])
    path_band(B, P, [(.0, zf1), (.04, zf1 + .015), (.05, zf1 + .05), (.05, zf1 + .13), (.30, zf1 + .14), (.30, zf1 + .19), (.34, zf1 + .21), (.40, zf1 + .26), (.41, E), (-.02, E + .05)], C["trim"])
    w = Wall(B, (x0 - .05, yf), (x1 + .05, yf))
    if C["frieze"]:
        frieze(B, w, .06, w.L - .06, zf0 + .02, zf1 - .01, C["frieze"], C)
    n = round(w.L / C["mod"])
    with B.paint(C["dent"], 0):
        w.repeat(.02, w.L - .02, n, C["mod"] * .46, zf1 + .035, zf1 + .135, .05, .26 if C["mod"] > .2 else .11, m, "FLRB" if B.fine else "FB")
    # blocks at the two ends with a knob, and a scroll under each
    if C["ends"]:
        for x in (x0 - .02, x1 + .02):
            pbox(B, x - .10, x + .10, yf - .44, yf - .22, E - .62, E + .30, C["trim"])
            if B.fine:
                pbox(B, x - .13, x + .13, yf - .47, yf - .19, E + .30, E + .35, C["trim"])
                finial(B, x, yf - .33, E + .35, .34, .085, C["knob"])
                with B.paint(C["trim"], 0):
                    q = Wall(B, (x - .5, yf), (x + .5, yf))
                    B.lathe([(0, E - .86), (.05, E - .82), (.065, E - .76), (.035, E - .70), (.07, E - .66), (.08, E - .62)], m, 8, (x, yf - .33, 0))
                    bracket(B, q, .5, E - .62 - .42, E - .55, .13, m, .36)
            else:
                finial(B, x, yf - .33, E + .30, .38, .08, C["knob"])
    gable(B, k, H, C)


def gable(B, k, H, C):
    E, R = H["E"], H["R"]
    m = PAINT(B)
    yg = -.12
    w = Wall(B, (0, yg), (W, yg))
    c = W / 2
    zw0, zw1 = E + C["gw"][0], E + C["gw"][0] + C["gw"][1]
    h = C["gw"][2] / 2
    # the field and its window
    T = Poly([(.10, E), (W - .10, E), (c, R - .06)])
    wins = [(c - h, c + h, zw0, zw1)] if not C["pair"] else [(c - h, c - .05, zw0, zw1), (c + .05, c + h, zw0, zw1)]
    g = T
    for a, b, p, q in wins:
        g = g.difference(box(a, p, b, q))
    with B.paint(C["gab"], 0):
        shape(B, w, [list(r.coords)[:-1] for r in (g.exterior, *g.interiors)], m, 0, step=.6)
    for i, (a, b, p, q) in enumerate(wins):
        sash(B, w, a, b, p, q, C, (k, "g", i), C["gl"], case=0, sill=False, head=False, room=((k, "g"), c, zw0 - 1.2))
    with B.paint(C["trim"], 0):
        for s in (-1, 1):
            q = Wall(B, (0, yg), (W, yg))
        w.slab(c - h - .20, c + h + .20, zw0 - .10, zw0 - .0, 0, .13, m)
        w.slab(c - h - .16, c + h + .16, zw0 - .34, zw0 - .10, 0, .05, m, "FLRB")
        if C["pair"]:
            w.slab(c - .05, c + .05, zw0, zw1, -.03, .05, m, "FLR")
    for s in (-1, 1):
        pilaster(B, w, c + s * (h + .085), zw0, zw1 + .07, .14, C, 0, 2)
    for i in (0, 1):
        panel(B, w, c - h - .10 + i * (h + .10) + .03, c + i * (h + .10) - .03, zw0 - .31, zw0 - .13, C["trim"], C["tri"], .05, .03, .015)
    with B.paint(C["trim"], 0):
        B.ledge(w, c - h - .22, c + h + .22, zw1 + .07, [(.05, 0), (.07, .03), (.07, .08), (.15, .11), (.17, .16), (0, .18)], m)
    # rakes: the board under the edge of the roof, its moulding, blocks or beads along it
    o = .04
    top = [(o - .05, E - .02), (c, R + .045 - .0), (W - o + .05, E - .02)]
    top[1] = (c, top[0][1] + (c - top[0][0]))
    bw = C["rake"]
    with B.paint(C["trim"], 0):
        rim(B, w, top, [(-.13, .28), (-.13, .44), (-.09, .47), (-.05, .48), (-.02, .52), (.0, .52), (.0, .30)], m)
        rim(B, w, top, [(-bw - .06, .0), (-bw - .06, .30), (-bw, .32), (-bw, .285)], m)
    with B.paint(C["rboard"], 0):
        rim(B, w, top, [(-bw, .285), (-.13, .285)], m)
    L = (c - top[0][0]) * math.sqrt(2)
    for s in (0, 1):
        t = Tilt(w, top[0][0], top[0][1], 45) if not s else Tilt(w, c, top[1][1], -45)
        if C["beads"] == "dent":
            n = int((L - .3) / .10)
            with B.paint(C["dent"], 0):
                t.repeat(.2 if not s else .1, L - (.1 if not s else .2), n if B.fine else n // 2, .05 if B.fine else .1, -.19, -.13, .285, .40, m, "FLRB" if B.fine else "F")
        else:                       # bosses in a row: 712 round, 710 square
            n = 11
            for i in range(n):
                a = L * (i + .75) / (n + .5)
                p = t.P(a, -(bw + .13) / 2, .285)
                if C["beads"] == "round":
                    with B.paint(C["knob"], 0):
                        B.sphere((p[0], p[1], p[2]), .055, m, 8 if B.fine else 5, 4 if B.fine else 3)
            if C["beads"] == "square":
                n = int(L / .19)
                for i in range(n):
                    a = L * (i + .5) / n
                    z = -(bw + .13) / 2
                    with B.paint(C["gold"], 0):
                        t.slab(a - .055, a + .055, z - .055, z + .055, .285, .325, m, "FLRTB" if B.fine else "F")
    # the inner triangle
    j = C["inner"]
    if j:
        q = [(j, E + .17), (W - j, E + .17), (c, E + .17 + c - j)]
        with B.paint(C["rtrim"], 0):
            rim(B, w, q, [(-.02, 0), (-.02, .05), (.03, .075), (.07, .05), (.07, .0)], m, closed=True)
    # panels beside the window, under the slope
    a, b = (j or .5) + .42, c - h - .32
    zb = zw0 - .28 + C.get("lift", 0)
    d = b - a
    for s in (-1, 1):
        f = lambda x: x if s < 0 else W - x
        zt = min(zb + d, E + .17 + (b - (j or .5)) - .30)
        t = [(f(b - (zt - zb)), zb), (f(b), zb), (f(b), zt)]
        t = t if s < 0 else t[::-1]
        g = Poly(t)
        if C["side_"] == "lattice":
            g = Poly([(f(b + .10 - 2.0), E + .42), (f(b + .10), E + .42), (f(b + .10), E + .42 + 1.85)]).intersection(T.buffer(-.55, join_style=2))
            lattice(B, w, g, .155, .045, C, .0, .035, C["trim"])
            if B.fine:
                with B.paint(C["gold"], 0):
                    aa, bb, cc, dd = g.bounds
                    for i in range(int((cc - aa) / .155) + 1):
                        for l in range(int((dd - bb) / .155) + 1):
                            u, z = aa + .155 * (i + 1), bb + .155 * (l + 1)
                            if (i + l) % 2 and g.buffer(-.06).contains(box(u - .01, z - .01, u + .01, z + .01)):
                                w.slab(u - .04, u + .04, z - .04, z + .04, .0, .045, m, "FLRTB")
        else:
            with B.paint(C["tri"], 0):
                shape(B, w, [list(g.exterior.coords)[:-1]], m, .012)
            with B.paint(C["rtrim"], 0):
                rim(B, w, list(Poly(t).exterior.coords)[:-1] if Poly(t).exterior.is_ccw else list(Poly(t).exterior.coords)[:-1][::-1], [(-.02, 0), (-.02, .03), (.02, .035), (.035, .012)], m, closed=True)
            if C["side_"] == "scroll":
                with B.paint(C["carve"], 0):
                    q = min(.60, d * .95)
                    B.carve(w, "la_tri", f(b - q / 2 - .02), zb + .03, q, .012, 1, height=q * .93, flip=s < 0, mat=LADY(B))
    # over the window: a small sun or laths
    z = zw1 + .27
    r = min(.62, (R - z - .75))
    g = Poly([(c - r * .98, z), (c + r * .98, z), (c, z + r * .98)])
    if C["topf"] == "lattice":
        lattice(B, w, g, .11, .030, C, .0, .03, C["trim"])
        with B.paint(C["acc2"], 0):
            shape(B, w, [list(g.exterior.coords)[:-1]], m, .004)
    elif C["topf"] == "sun":
        with B.paint(C["gold"], 0):
            B.carve(w, "la_sun", c, z - .04, 1.0, .02, 1.2, height=.52, mat=LADY(B))
        with B.paint(C["trim"], 0):
            A = arc(c, z - .04, .56, 0, 180, 16 if B.fine else 6, .98)
            rim(B, w, A, [(.0, .0), (.0, .09), (-.08, .10), (-.09, .0)], m)
    elif C["topf"] == "fan" and r > .25:
        with B.paint(C["knob"], 0):
            B.carve(w, "la_sun", c, z + .02, r * 1.2, .012, 1, height=r * .55, mat=LADY(B))
    # the king post with its drop and the finial
    if C["king"]:
        zt = top[1][1]
        pbox(B, c - .075, c + .075, yg - .62, yg - .46, zt - .98, zt + .10, C["trim"])
        if B.fine:
            for z in (zt - .20, zt - .55):
                pbox(B, c - .10, c + .10, yg - .645, yg - .45, z, z + .05, C["trim"])
        with B.paint(C["trim"], 0):
            B.lathe([(0, zt - 1.20), (.045, zt - 1.16), (.06, zt - 1.10), (.03, zt - 1.05), (.07, zt - 1.0), (.075, zt - .98)], m, 8, (c, yg - .54, 0))
        finial(B, c, yg - .54, zt + .10, .82, .10, C["knob"])


def lady(B, k, H, C):
    with B.put(W * (k + (1 if k == -2 else 0)), 0, flip=k == -2):
        base(B, k, H, C)
        lower(B, k, H, C)
        belt(B, k, H, C)
        upper(B, k, H, C)
    with B.put(W * k, 0):
        shell(B, k, H, C)


# ------------------------------------------------------------------ the seven

def colours(body, trim, **k):
    c = dict(body=body, trim=trim, sash=trim, acc="#8a4a40", acc2=trim, dado=body, side=body, gab=body, tri=body, fan=trim, cap=trim, gold=trim, knob=trim, carve=trim, frz=body, dent=trim, rboard=trim, rtrim=trim,
             pframe=trim, pfield=body, ped=body, span=trim, floor="#8b8880", ceil=trim, steps="#a39f95", cheek=body, cope=trim, rail="#2a2b2c", base=body, base2=body, gate=body, garage=body, garage2=trim, kerb="#98938a", door="#3b2a20",
             door2="#5a4231", roof="#6c665f", skirt=trim, body2=body)
    c.update({a: b for a, b in k.items() if isinstance(b, str) and b.startswith("#")})
    out = {a: (raw(b) if a == "rail" else col(b)) for a, b in c.items()}
    d = dict(drapes=(None, 0, None, 1, None, 2), panels=(1, 1), leaded=0, porch="spindle", column="square", bal1="turned", bal2="turned", spin="bars", drop=.42, belt="balcony", upost="square", fans=True, frieze=None, mod=.13,
             ends=True, gw=(.62, .92, 1.02), pair=False, gl=None, rake=.36, beads="dent", inner=.80, side_="plain", topf="fan", king=True)
    d.update({a: b for a, b in k.items() if a not in c or not isinstance(b, str) or not b.startswith("#")})
    return {**out, **d}


HOUSES = {
    -2: (dict(P=4.95, F2=8.35, E=11.72, R=15.15, Rr=15.50, back=0.0, chimney=(6.35, 5.9, 14.9, .55, "#8c5a48"), flues=((.12, 1.0),)),      # 720, olive
         colours("#b5a873", "#cfc290", sash="#4a4433", dado="#b0a26c", acc2="#8d8153", frz="#a4965f", ceil="#c3b47c", fan="#c9bb83", rtrim="#c2b47c", steps="#9d978a", cheek="#ada169", floor="#867f6b", drapes=(3, 6, 4, 4, 5, 3), porch="arch", spin="knots",
                 bal2="rings", bal1="turned", mod=.34, frieze=None, column="square", door="#4b3a26", door2="#6b5638", roof="#6d655b", ends=True, gl=4, inner=.78, hatch=True, garage="#a89c69", gate="#9a8e5e")),
    -1: (dict(P=5.45, F2=8.82, E=12.33, R=15.75, Rr=16.05, back=0.0, chimney=(.95, 9.6, 16.3, .5, "#7d7a74"), flues=((.13, .8), (.13, .8))),        # 718, sage
         colours("#a9ab8c", "#dddccb", sash="#33372f", acc2="#8e8b5c", frz="#5f6658", carve="#d5d5c2", dent="#dad9c6", ceil="#bdbda6", fan="#d2ceaa", steps="#aaa498", cheek="#a7a88c", floor="#8e8c80", drapes=(0, 0, 0, 1, 0, 0), porch="spindle",
                 spin="knots", bal2="fret", bal1="turned", mod=.12, frieze="la_arc", garage="#b9baa2", garage2="#cfcfbe", door="#2f3228", door2="#4a4d3e", roof="#6b655d", topf="lattice", inner=.78, panels=(1, 1))),
    0: (dict(P=6.05, F2=9.42, E=13.05, R=16.50, Rr=16.75, back=.5, chimney=(6.55, 3.0, 16.2, .62, "#7b4234"), flues=((.13, 1.5),)),                 # 716, yellow and red
        colours("#ebd48c", "#efeadd", sash="#efeadd", acc="#b8433a", tri="#b8433a", dado="#ebd48c", pfield="#b8433a", pframe="#efeadd", frz="#c9ad62", dent="#efeadd", ceil="#efe6cc", fan="#e9d79c", rboard="#e9d490", steps="#9b968e", cheek="#96352c",
                cope="#96352c", floor="#8d857a", drapes=(1, 2, 1, 0, 2, 2), porch="lattice", spin="knots", bal2=None, mod=.34, leaded=2, panels=(5, 1), garage="#ece3cc", garage2="#cfb768", gate="#e8dcb8", door="#8e2f28", door2="#b0483d", roof="#7a4636",
                base="#96352c", column="turned", knob="#efeadd", side_="plain", inner=.78, gl=0)),
    1: (dict(P=6.60, F2=10.06, E=13.66, R=17.10, Rr=17.35, back=2.5, chimney=(6.5, 3.1, 15.9, .5, "#8b8b88"), flues=((.16, .55), (.10, .8)), rear=((4.32, W, 17.07, 10.5),)),      # 714, rose and tan
        colours("#d9c2b2", "#dcc692", sash="#4d4438", acc="#7f3029", acc2="#7f3029", frz="#c2b6aa", carve="#d8cec0", rboard="#e4d3c4", rtrim="#8a3a31", dent="#8a3a31", ceil="#dcc692", fan="#dcc692", knob="#8e3b32", tri="#dcc49a", pframe="#8a3a31", bal="#9c5148",
                steps="#8f8a80", cheek="#cfc0b2", cope="#b9b0b4", floor="#8a8378", drapes=(None, None, 1, None, None, None), porch="spindle", spin="knots", bal2="turned", bal1="turned", mod=.12, frieze="la_gar", garage="#cdbcae", door="#5a2a22",
                door2="#7a4136", roof="#7b4737", base="#cfc6bb", rock=True, inner=.78, panels=(1, 2), scroll=True)),
    2: (dict(P=7.20, F2=10.72, E=14.22, R=17.65, Rr=17.85, back=3.8, chimney=(6.45, 3.4, 16.6, .55, "#3c3a39"), flues=((.12, 2.9),), rear=((0, W, 17.85, 10.6),)),     # 712, pale teal and white
        colours("#a4c6c4", "#ebe9e2", sash="#5b7486", acc="#a6b3cf", acc2="#a9b4d2", gold="#c59a4e", cap="#e4dfd0", frz="#8ea3a6", carve="#e6e4da", rboard="#a9b6d4", pframe="#55606c", pfield="#c7cfe2", dado="#a4c6c4", ceil="#e6e4dc", knob="#e9e7dd", tri="#5f7f8b",
                steps="#c3c1ba", cheek="#9cc2c6", cope="#9cc2c6", rail="#3b3936", floor="#93918a", drapes=(0, 0, 0, 0, 0, 0), porch="arch", spin="bars", bal2="arcs", bal1="arcs", mod=.12, frieze="la_vine", leaded=1, panels=(1, 3), garage="#a9c9cb",
                garage2="#bcd6d7", door="#3c5563", door2="#8fa9b4", roof="#55514d", pair=True, beads="round", side_="scroll", topf="lattice", newel="round", inner=.86, base="#a4c6c4", gw=(.66, .92, 1.22))),
    3: (dict(P=7.95, F2=11.40, E=14.68, R=18.10, Rr=18.20, back=3.9, chimney=(5.3, 5.4, 16.9, .6, "#8a4a3c"), flues=((.12, 2.5),), rear=((0, 3.0, 17.4, 11.5),)),      # 710, cream, brown boards
        colours("#a58e6c", "#f0ead4", sash="#f0ead4", acc="#b58a3a", acc2="#e6d9a8", gold="#b98d3d", cap="#b98d3d", carve="#efe6c8", frz="#efe7cd", gab="#8d7a5c", tri="#8d7a5c", dado="#a99474", ceil="#efe7cd", skirt="#e9d9a2", body2="#8d7a5c", rboard="#e9ddb8",
                fan="#efe6c8", steps="#8f5a3c", cheek="#a59a86", cope="#b5aa95", floor="#8d857a", drapes=(1, None, 1, 1, None, None), porch="spindle", spin="bars", bal2=None, bal1="turned", mod=.30, belt="skirt", fans=False, leaded=2, garage="#a3957c",
                garage2="#8f8168", door="#5c3a22", door2="#80563a", roof="#665e53", ends=False, king=False, pair=True, beads="square", side_="lattice", topf="sun", upost="turned", column="turned", inner=0, gw=(.60, .98, 1.16), base="#a58e6c", panels=(2, 2))),
}


# ------------------------------------------------------------------ 722, the corner

CC = colours("#56687f", "#d3cfc6", sash="#5b7f94", acc="#6b2230", acc2="#2c3547", dado="#56687f", pframe="#d3cfc6", pfield="#2c3547", frz="#262e3f", carve="#b9c0ca", door="#7d1f2c", door2="#a33343", roof="#7c6d59", base="#5a6677", steps="#b8b1a2", cheek="#59687c",
             cope="#6a7990", drapes=(None, 1, None, 1, 1, None), gold="#c2a15c", ceil="#d3cfc6")
TX, TY, TR = -17.45, 2.15, 1.92          # the turret
X0C, X1C, Y0C, Y1C = -23.62, -15.80, 1.15, 16.05


def octa(r, n0=-90, i0=-2, i1=2):
    return [(TX + r * math.cos(math.radians(n0 + 45 * i)), TY + r * math.sin(math.radians(n0 + 45 * i))) for i in range(i0, i1 + 1)]


def footing(B, w, z0, z1, C, wins=(), vents=(), d=0.0):
    """the plastered base under a bay: a water table with its joint, courses scored below it, small cellar windows behind bars (u, z, width, height), vents (u, z), rain marks under the sill"""
    L, m = w.L, PAINT(B)
    zw = z1 - 1.42
    if not B.fine:
        with B.paint(C["cheek"], 0):
            w.rect(0, L, z0, z1, m, d)
            w.rect(0, L, zw - .05, zw + .04, m, d + .05)
        with B.paint(raw("#1a1b1d"), 0):
            for u, z, ww, h in wins:
                w.rect(u - ww / 2, u + ww / 2, z, z + h, DARK(), d + .01)
        return
    H = [(u - ww / 2, u + ww / 2, z, z + h) for u, z, ww, h in wins] + [(u - .19, u + .19, z, z + .17) for u, z in vents]
    o = B.rng.uniform(0, 3)
    with B.paint(C["cheek"], 0):
        us = sorted({0, L, *[h[0] for h in H], *[h[1] for h in H]})
        for a, b in zip(us, us[1:]):
            z = zw
            for p in [h for h in H if h[0] < b - 1e-5 and h[1] > a + 1e-5] + [(0, 0, z1, z1)]:
                lo, hi = 3.2 - 2 * (z1 - z), 3.2 - 2 * (z1 - p[2])
                w.rect(a, b, z, p[2], M.stucco_rain, d, [(a + o, lo), (b + o, lo), (b + o, hi), (a + o, hi)])
                z = p[3]
        n = max(1, round((zw - z0) / .40))
        s_ = (zw - z0) / n
        for i in range(n):                      # scored to look like stone
            a, b = z0 + s_ * i, z0 + s_ * (i + 1)
            with B.paint(tuple(v * B.rng.uniform(.95, 1.02) for v in C["cheek"]), 0):
                w.rect(0, L, a + .012, b, M.stucco, d + .035)
                w.rect(0, L, a, a + .012, M.stucco, d + .022)
        k = Wall(B, w.a, w.b)
        path_band(B, [w.P(0, 0, d)[:2], w.P(L, 0, d)[:2]], [(.035, zw - .03), (.075, zw - .025), (.085, zw + .02), (.075, zw + .045), (0, zw + .085)], C["cheek"])
    for u, z, ww, h in wins:
        with B.paint(C["cheek"], 0):
            w.reveal(u - ww / 2, u + ww / 2, z, z + h, d, d - .16, M.stucco)
        with B.paint(C["trim"], 0):
            w.slab(u - ww / 2 - .06, u + ww / 2 + .06, z - .055, z, d - .16, d + .05, m)
            rim(B, w, [(u - ww / 2, z), (u - ww / 2, z + h), (u + ww / 2, z + h), (u + ww / 2, z)], [(0, d + .02), (-.055, d + .02), (-.06, d)], m)
        with B.paint(raw("#0d0e10"), 0):
            w.rect(u - ww / 2, u + ww / 2, z, z + h, ROOM.mat(), d - .15, ROOM.uv("cellar", u - ww / 2, u + ww / 2, z, z + h, u, z - 1.2, False))
        with B.paint(raw("#2a2b2c"), 0):
            n = max(2, round(ww / .105))
            for i in range(1, n):
                x = u - ww / 2 + ww * i / n
                B.cyl(w.P(x, z, d - .035), w.P(x, z + h, d - .035), .0085, .0085, IRON(), 5)
            for t in (.12, .88):
                w.slab(u - ww / 2, u + ww / 2, z + h * t - .009, z + h * t + .009, d - .044, d - .026, IRON(), "FTB")
    for u, z in vents:
        with B.paint(C["cheek"], 0):
            w.reveal(u - .19, u + .19, z, z + .17, d, d - .07, M.stucco)
        with B.paint(raw("#101113"), 0):
            w.rect(u - .19, u + .19, z, z + .17, DARK(), d - .06)
        with B.paint(C["trim"], 0):
            for i in range(5):
                zz = z + .17 * (i + .15) / 5
                B.raw([w.P(u - .19, zz, d + .002), w.P(u + .19, zz, d + .002), w.P(u + .19, zz + .034, d - .045), w.P(u - .19, zz + .034, d - .045)], [[0, 1, 2, 3]], [[(0, 0), (.3, 0), (.3, .04), (0, .04)]], m)
            rim(B, w, [(u - .19, z), (u - .19, z + .17), (u + .19, z + .17), (u + .19, z)], [(0, d + .014), (-.03, d + .014), (-.035, d)], m, True)


def corner_house(B):
    C, m = CC, PAINT(B)
    P_, F2, E, EV = 4.42, 8.42, 11.96, 12.05
    g = lambda x: G(x)
    x0, x1, y0, y1 = X0C, X1C, Y0C, Y1C
    low = lambda y: 1.45 - .13 * max(0, y)       # the street on the north side falls towards the back
    TP = octa(TR)
    FR = [(x0, y0), (TP[0][0], y0)]
    # ---- walls: boards below, scales above, a white belt between
    front = Wall(B, (x0, y0), (TP[0][0], y0))
    right = Wall(B, (x1 + .03, TP[4][1]), (x1 + .03, 6.9))
    north = Wall(B, (x0, y1), (x0, y0))
    back = Wall(B, (-14.17, y1), (x0, y1))
    south = Wall(B, (-14.17, 6.66), (-14.17, y1))
    ledge = Wall(B, (x1 + .03, 6.66), (-14.17, 6.66))
    L = front.L
    small = (4.05 - .24, 4.05 + .24, 5.75, 6.65)                             # the little window with coloured glass
    with B.paint(C["body"], 0):
        clad(B, front, holes(2.9, L, 1.2, F2 - .5, [small]), "siding", z0=P_)
        clad(B, front, holes(0, .30, -.6, F2 - .5, []), "siding", z0=P_)     # the strip beside the glazed porch
        up_ = (1.32, 2.20, F2 + .55, F2 + 2.62)
        clad(B, front, holes(0, L, F2 - .5, E - .4, [up_]), "scale", z0=F2)
        nl = [(3.9, 4.5, 5.6, 7.2), (6.6, 7.2, 5.6, 7.2), (9.3, 9.9, 6.1, 6.9), (11.3, 11.8, 5.6, 7.2), (6.2, 6.9, 2.0, 3.5), (3.2, 3.9, 1.7, 3.2)]
        nu = [(5.2, 5.9, 9.3, 10.9), (6.1, 6.8, 9.3, 10.9), (9.1, 9.7, 9.5, 10.8)]
        gd = (9.4, 11.4, -1.0, 3.1)
        clad(B, north, holes(0, north.L, -1.4, F2 - .5, nl + [gd]), "siding", z0=P_)
        clad(B, north, holes(0, north.L, F2 - .5, E - .4, nu), "scale", z0=F2)
        for w, zb in ((right, 1.4), (ledge, 1.4), (south, 1.0), (back, -1.4)):
            hs = [(u - .45, u + .45, z + .8, z + 2.4) for u in ((2.0,) if w is right else (2.5, 6.8) if w is back else ()) for z in (P_, F2)]
            clad(B, w, holes(0, w.L, zb, F2 - .5, [h for h in hs if h[2] < F2]), "siding", z0=P_)
            clad(B, w, holes(0, w.L, F2 - .5, E - .4, [h for h in hs if h[2] > F2]), "scale", z0=F2)
            for i, h in enumerate(hs):
                sash(B, w, *h, C, ("c", w.L, i), case=.10, head=False)
    for i, h in enumerate(nl + nu):
        sash(B, north, *h, C, ("n", i), None, case=.11, head=B.fine)
    with B.paint(raw("#16181b"), 0):         # the garage on the side street is open and dark
        north.reveal(*gd, 0, -.5, m, "LRT")
        north.rect(*gd, DARK(), -.5)
    with B.paint(C["trim"], 0):
        for a, b in ((gd[0] - .12, gd[0]), (gd[1], gd[1] + .12)):
            north.slab(a, b, -1.2, gd[3] + .12, 0, .04, m, "FLR")
        north.slab(gd[0], gd[1], gd[3], gd[3] + .12, 0, .04, m, "FB")
        north.slab(0, north.L, 3.72, 4.20, 0, .05, m, "FTB")
        for w in (north, front):
            for u in ((0, w.L) if w is north else (0,)):
                w.slab(u - (0 if u == 0 else .16), u + (.16 if u == 0 else 0), F2 - .5, E - .4, 0, .035, m, "FLR")
                w.slab(u - (0 if u == 0 else .16), u + (.16 if u == 0 else 0), 4.2 if w is north else F2 - .5, F2 - .5, 0, .035, m, "FLR")
        for u in (4.3, 7.9):
            north.slab(u - .05, u + .05, F2, E - .4, 0, .02, m, "FLR")
    # small window with a stained light in a square frame
    sash(B, front, *small, C, "small", None, case=.0, sill=False, head=False, lit=True)
    with B.paint((1, 1, 1), 0):
        q = leaded(1, True)
        a, b = q[0][0] + .065, q[1][0] - .065
        front.rect(small[0] + .05, small[1] - .05, small[2] + .05, small[3] - .05, DRAPE(), -.03, [(a, q[0][1]), (b, q[0][1]), (b, q[2][1]), (a, q[2][1])])
    with B.paint(C["trim"], 0):
        rim(B, front, [(small[0], small[2]), (small[1], small[2]), (small[1], small[3]), (small[0], small[3])], [(-.13, 0), (-.13, .05), (-.02, .06), (.0, .02)], m, closed=True)
    sash(B, front, *up_, C, "up", None, case=.13, head=False)
    # ---- the turret, two storeys on a dark base
    for up, z0, z1 in ((0, P_ + .1, F2 - .74), (1, F2 + .02, E - .42)):
        zs = z0 + (.62 if up else .70)
        for i, (a, b) in enumerate(zip(TP, TP[1:])):
            w = Wall(B, a, b)
            wa, wb = (.21, w.L - .21)
            zt = z1 - .10
            with B.paint(C["trim"], 0):
                w.rect(0, wa, zs, z1, m)
                w.rect(wb, w.L, zs, z1, m)
                w.rect(wa, wb, zt, z1, m)
                w.rect(wa, wb, zs, zs + .05, m)
            sash(B, w, wa, wb, zs + .05, zt, C, ("t", up, i), C["drapes"][(i + 2 * up) % 6], case=0, sill=False, head=False, room=(("t", up, i), w.L / 2, z0))
            with B.paint(C["body"], 0):
                w.rect(0, w.L, z0 - .05, zs - .07, m)
            panel(B, w, .12, w.L - .12, z0 + .08, zs - .15, C["pframe"], C["pfield"], 0, .06, .03)
            for c in (.105, w.L - .105):
                pilaster(B, w, c, zs + .02, z1, .15, C, 0, 1, cap=False)
                if B.fine:
                    with B.paint(C["trim"], 0):
                        bracket(B, w, c, z1 - .55, z1 - .30, .13, m, .13)
        path_band(B, TP, [(0, zs - .09), (.03, zs - .075), (.035, zs - .045), (.09, zs - .03), (.10, zs + .012), (.02, zs + .03)], C["trim"])
    for i, (a, b) in enumerate(zip(TP, TP[1:])):
        w = Wall(B, a, b)
        footing(B, w, 1.0, P_ - .32, C, [(w.L / 2, 3.06, .62, .42)] if i == 2 else (), [(w.L / 2, 3.1)] if i == 1 else (), -.12)
    path_band(B, TP, [(-.14, P_ - .34), (.02, P_ - .34), (.05, P_ - .28), (.05, P_ - .20), (.10, P_ - .14), (.10, P_ - .02), (0, P_ + .06)], C["trim"])
    # ---- the glazed porch
    qx0, qx1, qy = -23.35, -20.40, -.22
    PP = [(qx0, y0), (qx0, qy), (qx1, qy), (qx1, y0)]
    z1 = F2 - .74
    for i, (a, b) in enumerate(zip(PP, PP[1:])):
        w = Wall(B, a, b)
        footing(B, w, 1.0, P_ - .24, C, [(w.L * .36, 3.12, .74, .44)] if i == 1 else (), [(w.L * .80, 3.2)] if i == 1 else ())
        if i == 2:              # the door looks to the stairs
            d0, d1 = .30, w.L - .16
            with B.paint(C["trim"], 0):
                w.rect(0, d0, P_ - .1, z1, m)
                w.rect(d1, w.L, P_ - .1, z1, m)
                w.rect(d0, d1, P_ + 2.62, z1, m)
                w.reveal(d0, d1, P_, P_ + 2.62, 0, -.08, m, "LRT")
            with B.paint(C["pfield"], 0):
                w.rect(d0, d1, P_ + 2.10, P_ + 2.62, m, -.06)
            with B.paint(C["gold"], 0):
                B.carve(w, "la_ros", (d0 + d1) / 2, P_ + 2.21, .34, -.06, 1, height=.30, mat=LADY(B))
            with B.paint(C["door"], 0):
                w.rect(d0, d1, P_, P_ + 2.10, m, -.07)
                panel(B, w, d0 + .10, d1 - .10, P_ + .12, P_ + .72, C["door2"], C["door"], -.07, .04, .018)
            with B.paint((1, 1, 1), 0):
                w.rect(d0 + .13, d1 - .13, P_ + .84, P_ + 1.98, ROOM.mat(), -.055, ROOM.uv("hall", d0, d1, P_ + .84, P_ + 1.98, (d0 + d1) / 2, P_, True))
            with B.paint(C["door2"], 0):
                for u in (d0 + .11, d1 - .13, (d0 + d1) / 2 - .012):
                    w.slab(u, u + .025, P_ + .82, P_ + 2.0, -.07, -.035, m, "FLR")
                for z in (P_ + .82, P_ + 1.2, P_ + 1.6, P_ + 1.98):
                    w.slab(d0 + .11, d1 - .11, z - .012, z + .012, -.07, -.037, m, "FTB")
            continue
        n = w.L
        wa, wb = (.33, n - .33) if i == 1 else (.18, n - .2)
        zs, zt = P_ + .78, z1 - .12
        with B.paint(C["trim"], 0):
            w.rect(0, wa, zs, z1, m)
            w.rect(wb, n, zs, z1, m)
            w.rect(wa, wb, zt, z1, m)
            w.reveal(wa, wb, zs, zt, 0, -.10, m)
            if i == 1:
                w.slab(wa, wb, zt - .60, zt - .54, -.10, -.03, m, "FTB")
        with B.paint((1, 1, 1), 0):
            w.rect(wa, wb, zs, zt, ROOM.mat(), -.09, ROOM.uv("hall", wa, wb, zs, zt, n / 2, P_, True))
        with B.paint(C["body"], 0):
            w.rect(0, n, P_ - .05, zs - .07, m)
        if i == 1:              # a long panel with points towards the middle, a lozenge there
            panel(B, w, .35, n - .35, P_ + .14, zs - .15, C["pframe"], C["pfield"], 0, .06, .03)
            with B.paint(C["trim"], 0):
                c, z = n / 2, P_ + .42
                shape(B, w, [[(c - .20, z), (c, z - .13), (c + .20, z), (c, z + .13)]], m, .035)
            with B.paint(C["gold"], 0):
                shape(B, w, [[(c - .09, z), (c, z - .06), (c + .09, z), (c, z + .06)]], m, .042)
        for c in ((.17, n - .17) if i == 1 else (.12,)):
            pilaster(B, w, c, zs + .02, z1, .22 if i == 1 else .16, C, 0, 1, cap=False)
            if B.fine:
                with B.paint(C["trim"], 0):
                    bracket(B, w, c, z1 - .85, z1 - .55, .20, m, .14)
    path_band(B, PP, [(0, P_ + .69), (.03, P_ + .705), (.09, P_ + .73), (.10, P_ + .775), (.02, P_ + .80)], C["trim"])
    path_band(B, PP, [(0, P_ - .26), (.05, P_ - .24), (.05, P_ - .12), (.09, P_ - .08), (.09, P_ - .02), (0, P_ + .04)], C["trim"])
    # ---- the belt with the garlands goes round porch and turret and along the walls
    ring = [(x0, y1 - .0), (x0, y0), (qx0, y0), *PP[1:3], (qx1, y0), *TP[:-1], (TP[4][0], TP[4][1]), (x1 + .03, TP[4][1] + .3)]
    red = [(0, z1), (0, z1 + .30)]
    for P in ([PP[0], PP[1], PP[2], (qx1, y0)], TP):
        path_band(B, P, [(-.0, z1 - .02), (.03, z1 - .01), (.03, z1 + .03), (0, z1 + .04)], C["trim"])
        path_band(B, P, red, C["acc"])
        for a, b in zip(P, P[1:]):
            w = Wall(B, a, b)
            n = max(1, round(w.L / .92))
            with B.paint(col("#d8d3c8"), 0):
                for i in range(n):
                    p = w.L / n
                    if p > .5:
                        B.carve(w, "la_swag", p * (i + .5), z1 + .0, p * .98, 0, 1, height=.28, mat=LADY(B))
    path_band(B, [(x0, y1), (x0, y0), PP[0], PP[1], PP[2], PP[3], *TP], [(0, z1 + .29), (.04, z1 + .30), (.05, z1 + .36), (.05, z1 + .44), (.20, z1 + .46), (.21, z1 + .52), (.30, z1 + .58), (.31, z1 + .66), (.0, z1 + .74)], C["trim"])
    if B.fine:
        for P in (PP, TP):
            for a, b in zip(P, P[1:]):
                w = Wall(B, a, b)
                with B.paint(C["trim"], 0):
                    w.repeat(.03, w.L - .03, max(1, round(w.L / .12)), .055, z1 + .365, z1 + .435, .05, .11, m, "FLRB")
    # little gables over porch and turret
    for w, c in ((Wall(B, (qx0, qy), (qx1, qy)), (qx1 - qx0) / 2 - .35), (Wall(B, TP[1], TP[2]), 1.42)):
        z, h, r = z1 + .70, .40, .62
        with B.paint(C["gold"] if False else col("#8a7550"), 0):
            solid(B, w, Poly([(c - r, z), (c + r, z), (c, z + h)]), -.05, .18, m, m)
        with B.paint(C["trim"], 0):
            rim(B, w, [(c - r - .14, z - .02), (c, z + h + .08), (c + r + .14, z - .02)], [(-.09, .16), (-.09, .25), (-.03, .30), (0, .31), (0, -.02)], m)
        with B.paint(C["cope"], 0):
            for a, b in (((c - r - .14, z - .02), (c, z + h + .08)), ((c, z + h + .08), (c + r + .14, z - .02))):
                B.raw([w.P(*a, .31), w.P(*b, .31), w.P(*b, -1.0), w.P(*a, -1.0)], [[0, 1, 2, 3]], [[(0, 0), (.7, 0), (.7, 1.3), (0, 1.3)]], m)
        with B.paint(C["gold"], 0):
            B.carve(w, "la_sun", c, z + .03, .62, .18, 1, height=.22, mat=LADY(B))
    # balcony on the porch
    with B.paint(col("#7f7b74"), 0):
        B.flat([[(qx0 - .2, qy - .25), (qx1 + .2, qy - .25), (qx1 + .2, y0), (qx0 - .2, y0)]], F2 - .02, m)
    Q = [(qx0 + .1, y0), (qx0 + .1, qy + .10), (qx1 - .1, qy + .10), (qx1 - .1, y0)]
    for i, (a, b) in enumerate(zip(Q, Q[1:])):
        balusters(B, Wall(B, a, b), .12, math.dist(a, b) - .12, F2 + .04, F2 + .66, C, "turned")
    for x, y in (Q[1], Q[2], ((Q[1][0] + Q[2][0]) / 2, Q[1][1]), Q[0], Q[3]):
        pbox(B, x - .11, x + .11, y - .11, y + .11, F2, F2 + .68, C["body"], "xXyY")
        pbox(B, x - .145, x + .145, y - .145, y + .145, F2 + .68, F2 + .74, C["trim"])
        with B.paint(C["trim"], 0):
            B.lathe([(.05, F2 + .74), (.04, F2 + .79), (.10, F2 + .87), (.105, F2 + .93), (.06, F2 + 1.02), (.02, F2 + 1.07), (0, F2 + 1.08)], m, 8, (x, y, 0))
    # ---- the frieze of scrolls under the eaves
    ED = [(-14.17, y1), (x0, y1), (x0, y0), (TP[0][0] - .02, y0), *TP[1:4], (TP[4][0] + .02, TP[4][1]), (x1 + .03, 6.66), (-14.17, 6.66)]
    zf = E - .46
    path_band(B, ED, [(.0, zf - .02), (.03, zf), (.03, zf + .035), (.0, zf + .045)], C["trim"])
    path_band(B, ED, [(.0, zf + .04), (.0, E - .02)], C["frz"])
    path_band(B, ED, [(.0, E - .03), (.03, E - .02), (.05, E + .03), (.30, E + .035), (.32, E + .10), (.36, E + .12), (.36, E + .16), (.28, E + .17)], C["acc2"])
    for a, b in zip(ED[1:], ED[2:]):
        w = Wall(B, a, b)
        if w.L > .5:
            frieze(B, w, .03, w.L - .03, zf + .045, E - .035, "la_scroll", C)
    # ---- roofs
    corner_roof(B, C, E + .12)
    # ---- steps to the door, their iron, the bed with its wall and fence
    s0, s1 = qx1 + .16, -19.20
    n, run, yt = 14, .245, y0 - .05
    zb = G(-19.8) + .02
    h = (P_ - zb) / n
    w = Wall(B, (s0, 0), (s1, 0))
    land = .95          # a landing before the door
    with B.paint(C["steps"], 0):
        B.quad((s0 - .16, yt - land, P_), (s1, yt - land, P_), (s1, yt + .06, P_), (s0 - .16, yt + .06, P_), m)
        for i in range(n):
            z, d = P_ - h * i, -(yt - land) + run * i
            f = d + run
            for (za, da), (zc, dc) in zip(((z - h - .02, f - .02), (z - .04, f - .02), (z - .03, f + .01), (z, f + .004)), ((z - .04, f - .02), (z - .03, f + .01), (z, f + .004), (z, d - .03))) if B.fine else (((z - h, f), (z, f)), ((z, f), (z, d))):
                B.raw([w.P(0, za, da), w.P(s1 - s0, za, da), w.P(s1 - s0, zc, dc), w.P(0, zc, dc)], [[0, 1, 2, 3]], [[(0, za - da), (1, za - da), (1, zc - dc), (0, zc - dc)]], m)
    ye = yt - land - run * n
    top = lambda y: P_ + .16 - max(0, (yt - land) - y) / (run * n) * (P_ - zb)
    for c in (s0 - .08, s1 + .09):
        for x, s in ((c - .09, -1), (c + .09, 1)):
            q = Wall(B, (x, yt), (x, ye)) if s < 0 else Wall(B, (x, ye), (x, yt))
            Y = lambda y: (yt - y) if s < 0 else (y - ye)
            pts = [(Y(yt), zb - .2), (Y(ye), zb - .2), (Y(ye), top(ye)), (Y(yt - land), top(yt)), (Y(yt), top(yt))]
            with B.paint(C["cheek"], 0):
                shape(B, q, [pts if s < 0 else pts[::-1]], m)
        with B.paint(C["cope"], 0):
            K = [Vector((c, yt, top(yt) + .02)), Vector((c, yt - land, top(yt) + .02)), Vector((c, ye - .02, top(ye) + .02))]
            for a, b in zip(K, K[1:]):
                beam(B, a, b, .25, .09, m, chamfer=.02 if B.fine else 0)
        with B.paint(raw("#17181a"), 0):
            r = [(c, yt - (0 if c < -20 else .1), top(yt) + .80), (c, yt - land, top(yt) + .80), (c, ye + .1, top(ye) + .80)]
            B.tube(r, .018, IRON(), 6)
            for a, b in zip(r, r[1:]):
                L_ = math.dist(a, b)
                nn = max(1, round(L_ / (.21 if B.fine else .7)))
                for i in range(nn):
                    p = Vector(a).lerp(Vector(b), (i + .5) / nn)
                    B.tube([(c, p.y, p.z - .78), (c, p.y, p.z)], .009, IRON(), 4)
                    if B.fine and i % 2 == 0:
                        B.tube([(c, p.y + .055 * math.cos(q) * (1 - q / 9), p.z - .38 + .075 * math.sin(q) * (1 - q / 9)) for q in np.linspace(0, 7.4, 12)], .006, IRON(), 4)
            B.lathe([(.035, G(-19.8)), (.035, zb + 1.02), (.055, zb + 1.04), (.03, zb + 1.10), (.045, zb + 1.16), (0, zb + 1.26)], IRON(), 6, (c, ye + .02, 0))
    # the door lamp and the ones in the bays need no post
    with B.paint(raw("#1c1a17"), 0):
        x, y, z = qx1 + .16, qy + .10, P_ + 1.95
        B.box((x - .07, y, z), (.14, .03, .03), IRON())
        B.lathe([(.02, z + .16), (.09, z + .10), (.09, z + .08), (.07, z + .08)], IRON(), 6, (x, y, 0))
        B.lathe([(0, z - .17), (.05, z - .16), (.055, z - .14)], IRON(), 6, (x, y, 0))
    with B.paint((1, 1, 1), 0):
        B.lathe([(.05, z - .14), (.072, z + .08)], LAMP(), 6, (x, y, 0))
    # beds in front: low walls painted like the house, earth, the iron fence on them
    for a, b in ((X0C - .02, s0 - .30), (s1 + .30, X1C + .25)):
        yb = -2.05
        ga, gb = G(a), G(b)
        zt = max(ga, gb) + .42
        with B.paint(C["cheek"], 0):
            for p, q in (((a, yb), (b, yb)), ((b, yb), (b, .1)), ((a, .1), (a, yb))):
                w = Wall(B, p, q)
                w.slab(0, w.L, min(ga, gb) - .2, zt, -.16, 0, m, "FT")
                if B.fine:
                    w.slab(-.02, w.L + .02, zt, zt + .06, -.19, .03, m, "FTBLR")
        earth(B, a + .14, b - .14, yb + .14, 1.2, zt - .08)
        r = random.Random(round(a * 10))
        for i in range(round((b - a) / .55)):
            x, y = a + .42 + i * .55 + r.uniform(-.1, .1), yb + r.uniform(.45, 1.35)
            q = r.uniform(.24, .44)
            if i % 3 == 2:
                blades(B, (x, y, zt - .09), q * 1.9, 48, i * 3 + round(a))
            else:
                leaves(B, (x, y, zt - .12), q, 120, i * 3 + round(a), .065)
                blooms(B, (x, y, zt - .12), q, 22 if i % 3 == 0 else 10, i, "#efeae0" if i % 3 == 0 else "#b8407a", s=.045)
        with B.paint(raw("#17181a"), 0):
            w = Wall(B, (a, yb), (b, yb))
            z = zt + .06
            for d in (.10, .52):
                w.slab(0, w.L, z + d - .01, z + d + .01, -.09, -.07, IRON(), "FTB")
            nn = round(w.L / (.13 if B.fine else .5))
            for i in range(nn + 1):
                p = w.P(w.L * i / nn, 0, -.08)
                B.tube([(p[0], p[1], z), (p[0], p[1], z + .62)], .008, IRON(), 4)
                if B.fine:
                    B.lathe([(.016, z + .62), (.016, z + .64), (0, z + .72)], IRON(), 4, (p[0], p[1], 0))
    # paving under the slot beside 720
    with B.paint(col("#77736a"), 0):
        B.quad((X1C - .2, -.12, G(X1C) + .012), (-13.55, -.12, G(-13.55) + .012), (-13.55, 6.7, G(-13.55) - .25), (X1C - .2, 6.7, G(X1C) - .25), m)


def hipped(x0, x1, y0, y1, top=None):
    """the planes of a roof of 45 degrees over a rectangle, in plan: outline, a point of the eaves (z above them), along, inwards. top: cut off flat at that height"""
    h = min((x1 - x0) / 2, top or 99)
    R = [(Poly([(x0, y0), (x1, y0), (x1 - h, y0 + h), (x0 + h, y0 + h)]), (x0, y0, 0), (1, 0), (0, 1)),
         (Poly([(x1, y0), (x1, y1), (x1 - h, y1 - h), (x1 - h, y0 + h)]), (x1, y0, 0), (0, 1), (-1, 0)),
         (Poly([(x1, y1), (x0, y1), (x0 + h, y1 - h), (x1 - h, y1 - h)]), (x1, y1, 0), (-1, 0), (0, -1)),
         (Poly([(x0, y1), (x0, y0), (x0 + h, y0 + h), (x0 + h, y1 - h)]), (x0, y1, 0), (0, -1), (1, 0))]
    if h < (x1 - x0) / 2 - .01:
        R.append((box(x0 + h, y0 + h, x1 - h, y1 - h), (x0 + h, y0 + h, h), (1, 0), (0, 0)))
    return [(g.buffer(0), *q) for g, *q in R]


def corner_roof(B, C, e):
    """a hipped roof of two heights, a cone, two gables to the north"""
    m = PAINT(B)
    s2 = math.sqrt(2)
    xa, xb, xc = -24.0, -15.45, -13.95             # eaves: west, east in front, east behind
    ya, yb = .82, 6.3
    with B.paint(C["roof"], 0):
        # two hipped roofs one behind the other, the rear one wider, higher and flat on top; of each what stands above the other
        A, D = hipped(xa, xb, ya, 14.0), hipped(xa, xc, yb, 16.45, 4.325)
        for R, O, tie in ((A, D, -.01), (D, A, .01)):
            for g, o, u, d in R:
                for g2, o2, _, d2 in O:
                    n = (d2[0] - d[0], d2[1] - d[1])                    # the other one is higher where n . p > c
                    c = o2[0] * d2[0] + o2[1] * d2[1] - o[0] * d[0] - o[1] * d[1] + tie + (o2[2] - o[2]) * -1
                    m2 = n[0] ** 2 + n[1] ** 2
                    if m2 < 1e-9:
                        if -c > 0:
                            g = g.difference(g2)
                        continue
                    f0, t0, r0 = (n[0] * c / m2, n[1] * c / m2), (-n[1] / m2 ** .5, n[0] / m2 ** .5), (n[0] / m2 ** .5, n[1] / m2 ** .5)
                    half = Poly([(f0[0] + t0[0] * i + r0[0] * j, f0[1] + t0[1] * i + r0[1] * j) for i, j in ((-60, 0), (60, 0), (60, 60), (-60, 60))])
                    g = g.difference(g2.intersection(half))
                if g.area < .02:
                    continue
                k = s2 if d != (0, 0) else 1
                q = Slope(B, (o[0], o[1], e + o[2]), (*u, 0), (*d, 1)) if d != (0, 0) else Slope(B, (o[0], o[1], e + o[2]), (1, 0, 0), (0, 1, 0))
                v = d if d != (0, 0) else (0, 1)
                T = affinity.affine_transform(g, [u[0], u[1], v[0] * k, v[1] * k, -(o[0] * u[0] + o[1] * u[1]), -(o[0] * v[0] + o[1] * v[1]) * k])
                clad(B, q, T, "roof")
        # cone of the turret: eight sides
        tip = (TX, TY, 15.55)
        R_ = TR + .36
        for i in range(8):
            a, b = (math.radians(-90 + 45 * (i + j)) for j in (0, 1))
            p, q_ = Vector((TX + R_ * math.cos(a), TY + R_ * math.sin(a), e)), Vector((TX + R_ * math.cos(b), TY + R_ * math.sin(b), e))
            t = Vector(tip)
            mid = (p + q_) / 2
            q = Slope(B, p, q_ - p, t - mid)
            clad(B, q, Poly([(0, 0), ((q_ - p).length, 0), ((q_ - p).length / 2, (t - mid).length)]), "roof")
            if B.fine:
                beam(B, p, t, .13, .03, m, chamfer=0)
    with B.paint(col("#e4dfd2"), 0):
        B.lathe([(.16, 15.35), (.13, 15.52), (.09, 15.62), (.075, 15.70), (.10, 15.74), (.045, 15.82), (.04, 15.9), (.075, 16.15), (.07, 16.30), (.035, 16.42), (.05, 16.46), (0, 16.52)], m, 10, (TX, TY, 0))
    # gables on the north side
    N = Wall(B, (xa + .12, 30), (xa + .12, 0))
    for yc_, half, zt, d in ((6.45, 1.95, 15.05, -1.0), (14.35, 2.55, 14.95, .02)):
        w = Wall(B, (xa + .12 - d, 30), (xa + .12 - d, 0))
        u = 30 - yc_
        zb = zt - half
        g = Poly([(u - half + .15, zb + .15), (u + half - .15, zb + .15), (u, zt - .10)])
        hole = (u - .36, u + .36, zb + .42, zb + 1.18)
        with B.paint(C["body"], 0):
            clad(B, w, g.difference(box(hole[0], hole[2], hole[1], hole[3])), "scale", z0=zb)
        sash(B, w, *hole, C, ("ng", yc_), None, case=.09, head=False)
        with B.paint(C["trim"], 0):
            rim(B, w, [(u - half, zb), (u, zt + .02), (u + half, zb)], [(-.24, 0), (-.24, .22), (-.10, .24), (-.10, .32), (0, .36), (0, -.02)], m)
            w.slab(u - half, u + half, zb - .06, zb + .12, 0, .22, m, "FTBLR")
        with B.paint(C["roof"], 0):
            run = 4.0 if d < 0 else 4.6
            for a, b, sgn in ((yc_, half, 1), (yc_, half, -1)):
                q = Slope(B, (xa - .22 - d, yc_ - sgn * half, zb), (1, 0, 0) if sgn > 0 else (-1, 0, 0), (0, sgn, 1))
                g = Poly([(0, 0), (run, 0), (run, half * s2), (0, half * s2)])
                clad(B, q, g if sgn > 0 else affinity.translate(g, -run, 0), "roof")
        finial(B, xa - .1 - d, yc_, zt, .75, .07, col("#e4dfd2"))
    # bay under the rear gable
    for z0, z1_ in ((3.9, 7.7), (8.3, 11.6)):
        P = [(X0C, 15.9), (X0C - .62, 15.4), (X0C - .62, 13.2), (X0C, 12.7)]
        for i, (a, b) in enumerate(zip(P, P[1:])):
            w = Wall(B, a, b)
            wa, wb = (.14, w.L - .14) if i != 1 else (.2, w.L - .2)
            with B.paint(C["trim"], 0):
                w.rect(0, w.L, z0 + .0, z0 + .75, m)
                w.rect(0, wa, z0 + .75, z1_, m)
                w.rect(wb, w.L, z0 + .75, z1_, m)
                w.rect(wa, wb, z1_ - .25, z1_, m)
            if i == 1:
                h = (wa + wb) / 2
                sash(B, w, wa, h - .06, z0 + .75, z1_ - .25, C, ("nb", z0, 0), None, case=0, sill=False, head=False)
                sash(B, w, h + .06, wb, z0 + .75, z1_ - .25, C, ("nb", z0, 1), 1, case=0, sill=False, head=False)
                with B.paint(C["trim"], 0):
                    w.rect(h - .06, h + .06, z0 + .75, z1_ - .25, m)
            else:
                sash(B, w, wa, wb, z0 + .75, z1_ - .25, C, ("nb", z0, i + 2), None, case=0, sill=False, head=False)
            panel(B, w, .10, w.L - .10, z0 + .14, z0 + .60, C["pframe"], C["pfield"], 0, .05, .02)
        path_band(B, P, [(0, z0 - .25), (.06, z0 - .2), (.10, z0 - .1), (.10, z0), (0, z0 + .06)], C["trim"])
        path_band(B, P, [(0, z1_), (.05, z1_ + .02), (.05, z1_ + .25), (.22, z1_ + .32), (.24, z1_ + .42), (0, z1_ + .46)], C["trim"])
        with B.paint(C["trim"], 0):
            B.flat([P], z0 - .25, m, up=False)
    # chimneys: red brick in front of the turret's back, one behind
    for x, y, zt, sx in ((-16.25, 4.15, 14.75, .62), (-17.6, 14.2, 17.35, .7)):
        with B.paint(col("#8f4a38"), 0):
            B.box((x, y, (e + zt) / 2), (sx, .75, zt - e), M.brick if B.fine else m, faces="xXyY")
        with B.paint(col("#3f3a36"), 0):
            B.box((x, y, zt + .10), (sx + .14, .89, .34), m)
    if B.fine:          # sun panels on the south slope of the front roof
        q = Slope(B, (xb, 4.70, e), (0, 1, 0), (-1, 0, 1))
        with B.paint(raw("#0e1420"), 0):
            for i in range(2):
                for j in range(2):
                    q.slab(.1 + i * 1.02, 1.06 + i * 1.02, 1.6 + j * 1.68, 3.22 + j * 1.68, .05, .09, plain("lm_pane", "#ffffff", .08, 0), "FLRTB")


# ------------------------------------------------------------------ all

def yards(B):
    """behind the houses the ground of the city is open where the old outlines were: earth and paving up to their edge"""
    m = PAINT(B)
    X = (-26, -23, -17, -14, -11, -8, -5, -2, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31)
    Z = ((16.5, (-.73, -.60, .23, .41, .47, .53, .58, .69, 1.50, 3.03, 4.18, 4.42, 4.56, 4.70, 4.89, 5.19, 5.40, 5.66, 5.72)), (18.0, (-.94, -.82, .10, .24, .29, .34, .39, .50, 1.25, 2.89, 4.15, 4.39, 4.53, 4.70, 4.89, 5.19, 5.40, 5.63, 5.66)))
    g = lambda x, y: float(np.interp(x, X, Z[0][1])) + (float(np.interp(x, X, Z[1][1])) - float(np.interp(x, X, Z[0][1]))) * (y - Z[0][0]) / 1.5 - .015
    with B.paint(col("#6f675a"), 0):
        for a, b, y in ((-23.70, -18.3, 18.13), (-18.3, -14.1, 16.55), (-14.1, 0, 16.03), (0, 11.4, 15.93), (11.4, 14.2, 17.12), (14.2, 21.3, 17.92), (21.3, 26.4, 17.94), (26.4, 28.4, 15.95)):
            xs = [a, *[x for x in X if a + .2 < x < b - .2], b]
            for p, q in zip(xs, xs[1:]):
                B.quad((p, 15.3, g(p, 15.3)), (q, 15.3, g(q, 15.3)), (q, y, g(q, y)), (p, y, g(p, y)), m)


def build(B):
    MID[0] = not B.fine
    for k, (H, C) in HOUSES.items():
        lady(B, k, H, C)
    corner_house(B)
    yards(B)


def far(B):
    """the hull: walls, bays, gables"""
    F = far_mat()
    for k, (H, C) in HOUSES.items():
        E, R, P_ = H["E"], H["R"], H["P"]
        flip = k == -2
        with B.put(W * (k + (1 if flip else 0)), 0, flip=flip):
            B.walls([(0, YW), (BX0, YW), *BAY[1:3], (BX1, YW), (W, YW), (W, 15.7), (0, 15.7)], G(W * k) - .8, E, F)
            Wall(B, (.3, -.02), (2.4, -.02)).slab(0, 2.1, G(W * k) - .3, P_, -.9, 0, F, "FLRT")
            w = Wall(B, (0, 0), (W, 0))
            w.slab(0, W, E - .9, E, -.9, .12, F, "FLRB")
            w.slab(0, 4, H["F2"] - .46, H["F2"] + .5, -.9, .1, F, "FLRTB")
            w.slab(.2, .45, P_, E - .9, -.2, 0, F, "FLR")
            w.slab(2.1, 2.35, P_, H["F2"] - .4, -.2, 0, F, "FLR")
            for a, b, c in ((0, R, -.62),):
                m_ = W / 2
                B.poly([(0, -.5, E), (W, -.5, E), (m_, -.5, R)], F)
                B.quad((0, 9, R - m_), (0, -.62, R - m_), (m_, -.62, R), (m_, 9, R), F)
                B.quad((W, -.62, R - m_), (W, 9, R - m_), (m_, 9, R), (m_, -.62, R), F)
                Rr = H["Rr"]
                B.quad((0, 15.8, Rr - m_), (0, 5.4, Rr - m_), (m_, 8.8, Rr), (m_, 15.8, Rr), F)
                B.quad((W, 5.4, Rr - m_), (W, 15.8, Rr - m_), (m_, 15.8, Rr), (m_, 8.8, Rr), F)
                B.poly([(0, 5.4, Rr - m_), (W, 5.4, Rr - m_), (m_, 8.8, Rr)], F)
                B.poly([(W, 15.8, E), (0, 15.8, E), (m_, 15.8, Rr)], F)
    e = 12.08
    TP = octa(TR + .05)
    B.walls([(X0C, Y0C), *TP, (X1C, 6.66), (-14.17, 6.66), (-14.17, 16.1), (X0C, 16.1)], -1.4, e, F)
    B.walls([(-23.4, 1.1), (-23.4, -.25), (-20.4, -.25), (-20.4, 1.1)], 1.2, 9.0, F, closed=False)
    B.flat([[(-23.4, -.25), (-20.4, -.25), (-20.4, 1.15), (-23.4, 1.15)]], 9.0, F)
    B.quad((-24, .8, e), (-15.4, .8, e), (-19.3, 4.6, e + 3.8), (-19.7, 4.6, e + 3.8), F)
    B.quad((-24, 17.6, e), (-24, .8, e), (-19.7, 5.0, e + 4.2), (-19.3, 13.3, e + 4.3), F)
    B.quad((-14, .8, e), (-14, 17.6, e), (-19.3, 13.3, e + 4.3), (-19.7, 5.0, e + 4.2), F)
    B.poly([(-14, 17.6, e), (-24, 17.6, e), (-19.3, 13.3, e + 4.3)], F)
    B.lathe([(TR + .4, e), (0, 15.6)], F, 8, (TX, TY, 0), phase=0)


def heed(p):
    n = p["n"]
    z = (p["lo"][1] * p["v"] + p["d"] * p["n"])[2]
    y = (p["lo"][0] * p["u"] + p["d"] * p["n"])[1] if "u" in p else 0
    return (.10 if n[2] > .5 else .35 if n[2] < -.5 else 1.0 if z < 10 else .6) * (1.0 if n[1] < -.4 or z < 7 and y < 3 else .22)


def night():
    """the lanterns in the porches; a little light from the windows is left to the panes themselves"""
    L = []
    for k, (H, C) in HOUSES.items():
        x = W * k + (1.27 if k != -2 else W - 1.27)
        zc = H["F2"] - .46
        L.append(dict(at=(x, .75, zc - .50), to=(x, .75, 0), cone=360, size=.07, lm=520, color="#ffc887"))
    L.append(dict(at=(-20.12, -.12, 6.40), to=(-20.12, -.12, 0), cone=360, size=.07, lm=460, color="#ffc887"))
    return dict(lamps=L)


WEAR = dict(N=1024, weight=heed, dirt=dict(strength=.60, repairs=.25, q=52))
V = [(-35, 12, 60, (2, 0, 9), 50), (20, 8, 45, (0, 0, 9), 60), (-150, 30, 70, (0, 8, 8), 50)]
#   eye (x, y, above the ground), target, fov, night
EYES = [((-6, -80, 6.0), (2, 0, 9.0), 34, 0), ((-3.2, -9.5, 1.7), (-1.5, 0, 7.4), 74, 0), ((17.4, -6.4, 1.7), (15.6, 0, 8.2), 74, 0), ((-22.5, -11, 1.7), (-19, 0, 7.6), 74, 0), ((9.5, -14, 9), (9.5, 0, 12.2), 60, 0),
        ((3.0, -4.6, 1.7), (1.4, 0, 7.3), 70, 0), ((-3.2, -13.5, 1.7), (0, 0, 8.4), 78, 1), ((-40, 2, 14), (-14, 6, 9), 50, 0), ((24, -8, 1.7), (24.6, 0, 9.6), 78, 0), ((3.9, -84.4, 2.0), (2.2, 0, 10.6), 34, 0)]
if __name__ == "__main__":
    reset()
    lkit.LM = CM
    if flag("count"):
        seen = counted(["shell", "base", "lower", "belt", "upper", "gable", "corner_house", "sash", "pilaster", "carve", "clad", "balusters", "spindles", "lattice", "panel", "fan", "leaves", "blades", "blooms", "small", "bed"], globals())
        b = CM("x")
        b.fine = flag("count") != "mid"
        build(b)
        log("all", sum(len(q) - 2 for q in b.f))
        for k, (a, b) in sorted(seen.items(), key=lambda q: -q[1][1]):
            log(k, a, b)
        sys.exit()
    if flag("look"):
        ob = built(S, far if flag("far") else build, ao=not flag("fast"), fine=not flag("mid"), wear=None if flag("far") else dict(**WEAR, floods=dict(night(), size=1024)))
        k = flag("look")
        look(ob, S.name, EYES, only=None if k is True else [int(v) for v in str(k).split(",")], samples=int(flag("spp", 40)))
        sys.exit()
    publish(S, build, far, V, footprint=[(X0C, 0), (28.34, 0), (28.34, 16.1), (X0C, 16.1)], extrude=.9, reach=2.2, far_size=1024, size=(900, 700), mid=62, to=380, wear=dict(**WEAR, floods=dict(night(), size=1024)))
