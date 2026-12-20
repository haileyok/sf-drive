"""Sutro Tower, 1973, 297.8 m.   blender -b -P blender/landmarks/sutro_tower.py -- [--sheet]

From the lidar: three legs on the corners of a triangle, 44.9 m apart at the ground, 17.9 m at the waist (169 m up) and about 30.5 m at the
platform; closed box girders between them at 53 to 57.5 m, 112 to 116.5 m and 165.2 to 169.7 m, crossed rods in every bay. The survey's points end
at 200 m; the lattice girder at 198 m, the platform with its arms, the three masts and their stays are after photographs and the height on record.
Paint: eleven bands of equal height, red at both ends, as the rules for obstacles to aircraft ask for; photographs and the survey agree with that.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from lkit import *  # noqa

TOP = 297.8
S = Site("sutro_tower", -3224.2, -2577.0, 0.0, 254.9, "lidar 2023: axes of the legs; upper part after its height on record")
WAIST, DECK = 169.0, 230.0
R0, R1, R2 = 25.9, 10.35, 17.6              # radius of the legs' axes at the ground, the waist and the platform
ANG = [0.0, 120.0, 240.0]                   # legs: west, then the two towards the city; model X = west
LEGW, LEGD = 2.7, 2.3                       # across, and towards the middle
GIRDERS = [(53.2, 57.6), (112.0, 116.5), (165.2, 169.7)]
RED, WHITE, GREY = col("#a8452f"), col("#d9d4c8"), col("#7d7b76")
DARK = col("#3a3634")
P_ = lambda: plain("lm_paint", "#bfbfbf", .55, 0)  # noqa: E731


def radius(z):
    return R0 + (R1 - R0) * z / WAIST if z <= WAIST else R1 + (R2 - R1) * (z - WAIST) / (DECK - WAIST)


def leg(i, z, r=None):
    a = math.radians(ANG[i])
    r = radius(z) if r is None else r
    return Vector((math.cos(a) * r, math.sin(a) * r, z))


def paint(z):
    return RED if int(max(0, min(TOP - .01, z)) / (TOP / 11)) % 2 == 0 else WHITE


def cuts(z0, z1, more=()):
    """heights between z0 and z1 where the colour changes"""
    k = [z0, z1] + [TOP / 11 * n for n in range(1, 11) if z0 + .05 < TOP / 11 * n < z1 - .05] + [m for m in more if z0 + .05 < m < z1 - .05]
    return sorted(set(k))


def bar(B, a, b, w, h=None, vary=.05, chamfer=0.0):
    """member in the colour of its height; cut where the bands change"""
    a, b = Vector(a), Vector(b)
    h = h or w
    B.vary = vary
    if abs(b.z - a.z) < .5:
        B.tint = paint((a.z + b.z) / 2)
        beam(B, a, b, w, h, P_(), chamfer=chamfer)
        return
    if a.z > b.z:
        a, b = b, a
    z = cuts(a.z, b.z)
    for p, q in zip(z, z[1:]):
        B.tint = paint((p + q) / 2)
        beam(B, a.lerp(b, (p - a.z) / (b.z - a.z)), a.lerp(b, (q - a.z) / (b.z - a.z)), w, h, P_(), chamfer=chamfer)


def frame(i, z):
    """middle of a leg and its directions: outwards, across"""
    a = math.radians(ANG[i])
    return leg(i, z), Vector((math.cos(a), math.sin(a), 0)), Vector((-math.sin(a), math.cos(a), 0))


def shaft(B, i, far=False):
    """closed box of plates, 9 m long each, with flanges between them"""
    zs = cuts(-3.0, 227.0, [WAIST] + ([] if far else [k * 9.02 for k in range(1, 26)]))
    c = .22 if not far else 0
    hw, hd = LEGW / 2, LEGD / 2
    sec = [(hd, -hw + c), (hd, hw - c), (hd - c, hw), (-hd + c, hw), (-hd, hw - c), (-hd, -hw + c), (-hd + c, -hw), (hd - c, -hw)] if c else [(hd, -hw), (hd, hw), (-hd, hw), (-hd, -hw)]
    m = len(sec)
    for z0, z1 in zip(zs, zs[1:]):
        V = []
        for z in (z0, z1):
            p, o, t = frame(i, z)
            V += [tuple(p + o * x + t * y) for x, y in sec]
        F = [[k, (k + 1) % m, m + (k + 1) % m, m + k] for k in range(m)]
        U = [[(k, z0), (k + 1, z0), (k + 1, z1), (k, z1)] for k in range(m)]
        B.tint, B.vary = paint((z0 + z1) / 2), .06
        B.raw(V, F, U, P_())
        if not far and z1 < 226:
            p, o, t = frame(i, z1)
            ring = [tuple(p + o * x * 1.05 + t * y * 1.045) for x, y in sec]
            B.vary = 0
            B.raw([(x, y, z + dz) for dz in (-.09, .09) for x, y, z in ring], F + [list(range(m))[::-1], [m + k for k in range(m)]],
                  U + [[(0, 0)] * m] * 2, P_())
    if far:
        return
    # ladder in its cage on one side, cable tray with its pipes on the other
    for s, w in ((1, .62), (-1, .9)):
        for z0, z1 in zip(zs, zs[1:]):
            a, o, t = frame(i, max(z0, 1.5))
            b, *_ = frame(i, z1)
            q = t * s * (hw + .22)
            B.tint, B.vary = paint((z0 + z1) / 2) if s > 0 else GREY, .1
            for d in (-w / 2, w / 2):
                beam(B, a + q + o * d, b + q + o * d, .07, .1, P_(), chamfer=0)
            if s < 0:
                B.tint = DARK
                for d in (-.27, -.09, .12, .3):
                    beam(B, a + q + o * d, b + q + o * d, .11, .11, P_(), chamfer=0)
            n = max(1, round((b - a).length / (1.5 if s > 0 else 3.0)))
            for k in range(n):
                p = a.lerp(b, (k + .5) / n) + q
                beam(B, p - o * w / 2, p + o * w / 2, .05, .05, P_(), chamfer=0)
                if s > 0:
                    e = p + t * .55
                    beam(B, p - o * w / 2, e, .035, .05, P_(), chamfer=0)
                    beam(B, p + o * w / 2, e, .035, .05, P_(), chamfer=0)
    # foot
    p, o, t = frame(i, 0)
    B.tint, B.vary = col("#a39f96"), .03
    q = [p + o * x + t * y for x, y in ((3.2, -3.2), (3.2, 3.2), (-3.2, 3.2), (-3.2, -3.2))]
    B.prism([(v.x, v.y) for v in q], -6, 1.4, M.stone)


def pair(k):
    return (k, (k + 1) % 3)


def girder(B, k, z0, z1, far=False):
    """closed box girder with haunches where it meets the legs"""
    i, j = pair(k)
    zm = (z0 + z1) / 2
    a, b = leg(i, zm), leg(j, zm)
    L = (b - a).length
    t = (b - a) / L
    n = Vector((t.y, -t.x, 0))
    e = LEGW * .45
    hu, hd = (1.6, 3.6)
    ring = []                                # (u, z) counter-clockwise seen from outside
    q = 6 if not far else 2
    for s in range(q + 1):                   # lower left haunch
        x = math.pi / 2 * s / q
        ring.append((e + hd * (1 - math.cos(x)), z0 - hd + hd * math.sin(x)))
    for s in range(q + 1):
        x = math.pi / 2 * (1 - s / q)
        ring.append((L - e - hd * (1 - math.cos(x)), z0 - hd + hd * math.sin(x)))
    for s in range(q + 1):
        x = math.pi / 2 * s / q
        ring.append((L - e - hu * (1 - math.cos(x)) * 1.0, z1 + hu - hu * math.sin(x)))
    for s in range(q + 1):
        x = math.pi / 2 * (1 - s / q)
        ring.append((e + hu * (1 - math.cos(x)), z1 + hu - hu * math.sin(x)))
    B.tint, B.vary = paint(zm), .02
    w = 1.0
    for s in (1, -1):
        T = tessellate_polygon([[Vector((u, z, 0)) for u, z in ring]])
        V = [tuple(Vector((a.x, a.y, 0)) + t * u + n * (s * w) + Vector((0, 0, z))) for u, z in ring]
        F = []
        for f in T:
            p, q_, r = (Vector(V[x]) for x in f)
            F.append(list(f) if (q_ - p).cross(r - p).dot(n * s) > 0 else list(f)[::-1])
        B.raw(V, F, [[ring[x] for x in f] for f in F], P_())
    m = len(ring)
    V = [tuple(Vector((a.x, a.y, 0)) + t * u + n * (s * w) + Vector((0, 0, z))) for s in (1, -1) for u, z in ring]
    c = Vector((a.x, a.y, 0)) + t * L / 2 + Vector((0, 0, zm))
    F = []
    for x in range(m):
        y = (x + 1) % m
        f = [x, x + m, y + m, y]
        g = [Vector(V[v]) for v in f]
        if (g[1] - g[0]).cross(g[2] - g[0]).dot(sum(g, Vector()) / 4 - c) < 0:
            f = f[::-1]
        F.append(f)
    B.raw(V, F, [[(0, 0), (2, 0), (2, 1), (0, 1)]] * m, P_())
    if far:
        return
    # stiffeners, manholes, and the walk with its rail on top
    N = max(4, round((L - 2 * e) / 2.6))
    B.vary = .04
    for s in (1, -1):
        for x in range(1, N):
            u = e + (L - 2 * e) * x / N
            p = Vector((a.x, a.y, 0)) + t * u + n * s * (w + .05)
            beam(B, p + Vector((0, 0, z0 + .05)), p + Vector((0, 0, z1 - .05)), .1, .1, P_(), chamfer=0)
        B.tint = DARK
        for x in (N // 2 - 1, N // 2 + 1):
            u = e + (L - 2 * e) * (x + .5) / N
            p = Vector((a.x, a.y, z0 + .75)) + t * u + n * s * (w + .02) - Vector((0, 0, a.z if False else 0))
            p.z = z0 + .8
            beam(B, p - t * .6, p + t * .6, .04, .7, P_(), chamfer=0)
        B.tint = paint(zm)
        for h in (.55, 1.1):
            p = Vector((a.x, a.y, z1 + h)) + n * s * (w - .06)
            beam(B, p + t * (e + 1.2), p + t * (L - e - 1.2), .05, .05, P_(), chamfer=0)
        for x in range(N * 2 + 1):
            p = Vector((a.x, a.y, z1)) + n * s * (w - .06) + t * (e + 1.2 + (L - 2 * e - 2.4) * x / (N * 2))
            beam(B, p, p + Vector((0, 0, 1.1)), .05, .05, P_(), chamfer=0)


def truss(B, a, b, z0, z1, w, panel, chord, web, far=False, taper=(0, 0), ends=True):
    """box truss of four chords between two points in plan; taper: how much shorter the lower chords are at each end"""
    a, b = Vector((a[0], a[1], 0)), Vector((b[0], b[1], 0))
    L = (b - a).length
    t = (b - a) / L
    n = Vector((t.y, -t.x, 0))
    up = Vector((0, 0, 1))
    N = max(2, round(L / panel))
    P = lambda u, s, z: a + t * u + n * (s * w / 2) + up * z  # noqa: E731
    lo = lambda k: min(max(L * k / N, taper[0]), L - taper[1])  # noqa: E731
    for s in (1, -1):
        bar(B, P(0, s, z1), P(L, s, z1), chord)
        bar(B, P(taper[0], s, z0), P(L - taper[1], s, z0), chord)
        for k in range(N + 1):
            if k and k < N or ends:
                bar(B, P(lo(k), s, z0), P(L * k / N, s, z1), web)
            if k < N:
                bar(B, P(lo(k), s, z0) if k % 2 else P(L * k / N, s, z1), P(L * (k + 1) / N, s, z1) if k % 2 else P(lo(k + 1), s, z0), web)
    for z in (z0, z1):
        for k in range(N + 1):
            u = L * k / N if z == z1 else lo(k)
            if not far or k % 2 == 0:
                bar(B, P(u, -1, z), P(u, 1, z), web)
            if k < N and not far:
                v = L * (k + 1) / N if z == z1 else lo(k + 1)
                if v - u > .3:
                    bar(B, P(u, 1 if k % 2 else -1, z), P(v, -1 if k % 2 else 1, z), web * .8)
    return P, L


def rods(B, k, z0, z1, d):
    """the crossed pair in one bay"""
    i, j = pair(k)
    for a, b in ((leg(i, z0), leg(j, z1)), (leg(j, z0), leg(i, z1))):
        t = (b - a).normalized()
        B.tint, B.vary = GREY, 0
        beam(B, a + t * 1.2, b - t * 1.2, d, d, P_(), chamfer=0)


def arm(k, out):
    """ends of the platform's girder k, beyond both legs"""
    i, j = pair(k)
    a, b = leg(i, DECK), leg(j, DECK)
    t = (b - a).normalized()
    return a - t * out, b + t * out


OUT = 14.8


def lattice(B, i, z0, z1, w, far=False):
    """three-sided mast of tubes"""
    c, o, t = frame(i, DECK)
    P = lambda k, z: Vector((c.x, c.y, z)) + (o * math.cos(math.radians(120 * k)) + t * math.sin(math.radians(120 * k))) * w / 1.73  # noqa: E731
    n = max(2, round((z1 - z0) / (w * (1.0 if not far else 2.2))))
    for k in range(3):
        bar(B, P(k, z0), P(k, z1), .17 if not far else .3)
        for m in range(n):
            a, b = z0 + (z1 - z0) * m / n, z0 + (z1 - z0) * (m + 1) / n
            bar(B, P(k, a), P(k + 1, b) if m % 2 else P(k + 1, a), .09 if not far else .16)
            if not far:
                bar(B, P(k + 1, a) if m % 2 else P(k + 1, a), P(k, b), .09)


def pole(B, i, prof, far=False):
    """round mast; prof = [(z, radius)]"""
    c, *_ = frame(i, DECK)
    for (z0, r0), (z1, r1) in zip(prof, prof[1:]):
        z = cuts(z0, z1)
        for p, q in zip(z, z[1:]):
            B.tint, B.vary = paint((p + q) / 2), .03
            f = lambda v: r0 + (r1 - r0) * (v - z0) / max(z1 - z0, .01)  # noqa: E731
            B.cyl((c.x, c.y, p), (c.x, c.y, q), f(p), f(q), mat=P_(), seg=10 if not far else 5, cap1=q >= z1)


MASTS = [  # lattice from the platform to here, then the pole's profile
    (None, [(231, .62), (246, .6), (246.2, .5), (270, .48), (270.3, .62), (272.5, .62), (272.7, .33), (284, .33), (284.2, .2), (TOP, .16)]),
    (253.5, [(253.5, .55), (263, .55), (263.2, .42), (272, .42), (272.3, .55), (276, .55), (276.2, .28), (295.0, .24)]),
    (253.5, [(253.5, .6), (262, .75), (262.2, .42), (270, .42), (270.3, .55), (274, .55), (274.2, .28), (294.2, .24)]),
]


def stays(B, i, w):
    """from the masts down to the ends of the platform's arms"""
    c, *_ = frame(i, DECK)
    ends = [q for k in range(3) for q in arm(k, OUT - .6)]
    ends.sort(key=lambda q: (q - Vector((c.x, c.y, DECK))).length)
    B.tint, B.vary = GREY, 0
    for q in (ends[0], ends[1], ends[2]):
        for z in (258, 266, 274, 283):
            beam(B, (c.x, c.y, z), (q.x, q.y, DECK + 2.6), w, w, P_(), chamfer=0)


def dish(B, p, d, r, depth=.9):
    """drum aerial at p that looks along d"""
    p, d = Vector(p), Vector(d).normalized()
    B.tint, B.vary = col("#cfccc4"), .04
    B.cyl(p, p + d * depth, r, r, mat=P_(), seg=14, cap0=True, cap1=True)


def clutter(B):
    r = random.Random(7)
    up = Vector((0, 0, 1))
    for (z0, z1), n in zip(GIRDERS, (12, 7, 5)):
        for k in range(3):
            i, j = pair(k)
            a, b = leg(i, z1), leg(j, z1)
            t = (b - a).normalized()
            o = Vector((t.y, -t.x, 0))
            for m in range(n):
                u = r.uniform(.12, .88)
                p = a.lerp(b, u)
                p.z = z1
                s = 1 if r.random() < .8 else -1
                B.tint, B.vary = GREY, .1
                if r.random() < .55:
                    h = r.uniform(2.0, 4.8)
                    q = p + o * s * 1.02
                    beam(B, q - up * 1.0, q + up * h, .07, .07, P_(), chamfer=0)
                    if r.random() < .6:
                        B.tint = col("#d5d2ca")
                        beam(B, q + up * (h - 1.6), q + up * (h + r.uniform(.6, 2.2)), .16, .16, P_(), chamfer=0)
                else:
                    q = p + o * s * 1.15 + up * r.uniform(-2.6, .8)
                    beam(B, q - up * .7, q + up * .7, .09, .09, P_(), chamfer=0)
                    dish(B, q + o * s * .1, o * s + t * r.uniform(-.8, .8), r.choice((.45, .6, .9, 1.2)))
    # drum aerials one above the other on the northern leg
    for m in range(6):
        c, o, t = frame(2, 188 + 4.9 * m)
        q = c + o * 1.0 + t * 2.6
        B.tint = GREY
        beam(B, c + o * 1.0 + t * 1.2, q, .1, .1, P_(), chamfer=0)
        dish(B, q, o + t * .4, .75, 1.3)
    # line of the wave guides in the middle, from the waist down
    for a in range(3):
        d = Vector((math.cos(a * 2.094), math.sin(a * 2.094), 0)) * .55
        bar(B, Vector((0, 0, 114)) + d, Vector((0, 0, 167)) + d, .14)
        e = Vector((math.cos(a * 2.094 + 2.094), math.sin(a * 2.094 + 2.094), 0)) * .55
        for m in range(35):
            z = 114 + m * 1.5
            bar(B, Vector((0, 0, z)) + (d if m % 2 else e), Vector((0, 0, z + 1.5)) + (e if m % 2 else d), .06)
    for z in (114.5, 167.0):
        for i in range(3):
            q = leg(i, z)
            bar(B, (0, 0, z), (q.x, q.y, z), .22)
    # a whip on the lowest girder
    p = leg(1, 57.6).lerp(leg(2, 57.6), .42)
    for a, b, c in ((57.6, 66, RED), (66, 70, WHITE), (70, 75, RED)):
        B.tint = c
        B.cyl((p.x, p.y, a), (p.x, p.y, b), .14, .12, mat=P_(), seg=6)
    # gear and small aerials along the platform
    for k in range(3):
        a, b = arm(k, OUT)
        for m in range(26):
            q = a.lerp(b, r.random())
            t = (b - a).normalized()
            o = Vector((t.y, -t.x, 0)) * r.choice((-1.6, 1.6))
            q = q + o
            q.z = DECK + 2.6
            B.tint, B.vary = r.choice((RED, GREY, GREY)), .1
            beam(B, q, q + up * r.uniform(1.2, 3.6), .08, .08, P_(), chamfer=0)
        for q in (a, b):
            B.tint = RED
            beam(B, (q.x, q.y, DECK + 2.6), (q.x, q.y, DECK + (9.5 if k == 1 else 5.0)), .13, .13, P_(), chamfer=0)


def lights(B, far=False):
    r = .3 if not far else .55
    for z in (57.6 + 1.6, 116.5 + 1.6, 200.5):
        for i in range(3):
            c, o, t = frame(i, z)
            q = c + o * 1.6
            red_light(B, q.x, q.y, z, r, 0)
    for i, (z, _) in enumerate(((TOP, 0), (295.0, 0), (294.2, 0))):
        c, *_ = frame(i, DECK)
        red_light(B, c.x, c.y, z, r, 0)


def build(B, far=False):
    for i in range(3):
        shaft(B, i, far)
        zl, prof = MASTS[i]
        if zl:
            lattice(B, i, DECK + 2.4, zl, 1.9, far)
        pole(B, i, prof, far)
        if not far:
            stays(B, i, .05)
    for k in range(3):
        for z0, z1 in GIRDERS:
            girder(B, k, z0, z1, far)
        # the white lattice girder, and the platform that runs on past the legs
        i, j = pair(k)
        a, b = leg(i, 198), leg(j, 198)
        truss(B, a, b, 195.6, 200.0, 2.0, 2.3 if not far else 4.6, .32, .2 if not far else .3, far, ends=False)
        a, b = arm(k, OUT)
        truss(B, a, b, DECK - 2.6, DECK + 2.6, 3.2, 3.0 if not far else 6.0, .38, .22 if not far else .34, far, (3.4, 3.4))
        for z0, z1 in ((2, 51), (59.5, 110), (118.5, 163.5), (171.5, 194), (201.5, 226)):
            rods(B, k, z0, z1, .13 if not far else .2)
    if not far:
        clutter(B)
    lights(B, far)


def far(B):
    build(B, True)


V = [(20, 1, 760, (0, 0, 150), 26), (60, -4, 330, (0, 0, 236), 24), (200, 12, 210, (0, 0, 190), 40), (85, 2, 180, (0, 0, 60), 45), (30, -30, 90, (0, 0, 60), 60), (20, 1, 760, (0, 0, 150), 26)]
if __name__ == "__main__":
    reset()
    a = [leg(i, 0) for i in range(3)]
    publish(S, build, far, V, night=(5,), footprint=[(p.x, p.y) for p in a], bake=False, to=900, ao=4.0, ao_k=.5, size=(760, 1000))
