"""What hangs over streets and stands above roofs: lanterns and paper banners from house to house, tower cranes, buildings that are only a frame yet; and the large things of their yards."""
import math

import numpy as np
from itemkit import Mat, fillet, kind, lin

BLACK = Mat("paint", "#17181a", .45, wear=.4, dirt=.4)
GALV = Mat("galv", "#a5a8a8", .5, wear=.3, dirt=.45)
CONC = Mat("concrete", "#a39f97", .9, wear=.15, dirt=.35)
RUST = Mat("rust", "#6a3a22", .9)
STEEL = Mat("steel", "#b4b7b8", .3, wear=.2, dirt=.35)


def words(k, text, font, size, c, x, y, z, width=None, rough=.45):
    with k.at(x, y, z, rx=90):
        k.letters(text, font, size, .002, Mat("paint", c, rough, wear=.3, dirt=.3), width=width)


# ------------------------------------------------------------------ over the street
@kind("street_garland", 8, {}, "over the street", scale=(1, 1), budget=8000, coarse=1500, lit=True, own=2)
def street_garland(k):
    """hangs across a street from wall to wall, 16 m; the origin is the middle at the height of both ends. 0 red lanterns, 1 large red and gold ones, 2 cut paper in all colours, 3 cut paper white, pink and violet,
    4 bulbs, 5 pennants in all colours, 6 round paper lanterns, 7 pennants blue and gold"""
    k.ground, k.centre = False, (0, 0)
    L, dip = 16.0, k.each([.95, 1.1, .8, .8, .7, .9, .9, .75])
    f = lambda x: -dip * (1 - (2 * x / L) ** 2) - .004  # noqa: E731
    xs = np.linspace(-L / 2, L / 2, 33 if not k.lod else 13 if k.lod == 1 else 7)
    k.tube(np.column_stack([xs, 0 * xs, [f(x) for x in xs]]), .006 if k.lod < 2 else .012, Mat("rubber", "#1c1c1d", .7, dirt=.3), 5 if not k.lod else 4, simplify=False, least=3)
    far = k.lod == 2

    def lantern(x, r, c, sq, tail, gold="#b8862c"):
        z = f(x) - .10 - r * sq
        m = Mat("paper", lin(c) * .62, .7, wear=0, dirt=.12, glow=True)
        n = [17, 7, 3][k.lod]
        t = np.linspace(-1.3, 1.3, n)
        with k.at(x, 0, z, k.u(-5, 5), k.u(-9, 9), 0):
            k.lathe([(max(.3 * r, r * math.cos(a)) + (.006 if j % 2 and not k.lod else 0), r * math.sin(a) * sq) for j, a in enumerate(t)], m, [22, 16, 8][k.lod], sharp=70, least=4)
            h = r * math.sin(1.3) * sq
            if not far:
                for s in (-1, 1):
                    k.lathe([(0, -.014), (r * .32, -.014), (r * .32, .02), (0, .02)], Mat("paint", gold, .35, .5, wear=.2, dirt=.2), 14, c=(0, 0, s * h))
                k.tube([(0, 0, h), (0, 0, h + .11)], .004, BLACK, 4, detail=True)
            if tail:
                k.lathe([(0, 0), (.018, 0), (.018, -.03), (.026, -.045), (.036, -.30), (0, -.30)], Mat("fleece", c, .9, wear=0, dirt=.2), 8, c=(0, 0, -h - .02), least=4)

    if k.n in (0, 1, 6):
        n = {0: 14, 1: 9, 6: 12}[k.n]
        for i in range(n):
            x = (i - (n - 1) / 2) * L * .92 / n
            if k.n == 0:
                lantern(x, .215, "#d8281c", .80, True)
            elif k.n == 1:
                lantern(x, .33, "#d8281c" if i % 2 == 0 else "#e8b23c", .78, True)
            else:
                lantern(x, (.27, .19, .23)[i % 3], ("#fff0d8", "#f0a0b0", "#9ac8d8", "#f4d27a", "#b8d8a0")[i % 5], .97, False, "#d9d6cc")
    elif k.n in (2, 3):
        n = 30
        cols = ["#e0368a", "#2f9ad8", "#f0b41c", "#5ab04a", "#e8582c", "#7a4ab0"] if k.n == 2 else ["#f4f0ea", "#ee7ab0", "#f4f0ea", "#8a5ac0"]
        w, h = .47, .36
        for i in range(n):
            x = (i - (n - 1) / 2) * L * .96 / n
            sway = k.u(-16, 16)
            low = [(w / 2 - w * j / 8, -h + (.035 if j % 2 else 0)) for j in range(9)]
            rim = [(-w / 2, 0), (-w / 2, -h)] + low[::-1][1:-1] + [(w / 2, -h), (w / 2, 0)]
            holes = []
            if not k.lod:
                for a in range(6):  # a flower
                    b = a * math.pi / 3
                    q = np.array([(.030, 0), (.055, .014), (.088, 0), (.055, -.014)])
                    holes.append(q @ np.array([[math.cos(b), math.sin(b)], [-math.sin(b), math.cos(b)]]) + (0, -h * .47))
                for sx in (-1, 1):
                    for zz in (-.07, -h * .47, -h + .085):
                        holes.append(np.array([(.022, 0), (0, .022), (-.022, 0), (0, -.022)]) + (sx * w * .36, zz))
            with k.at(x, 0, f(x) - .004, sway, math.degrees(math.atan(-dip * 8 * x / L ** 2)) * -1, 0):
                with k.at(rx=90):
                    m = Mat("paper", cols[(i * 5 + i // 7) % len(cols)], .75, wear=0, dirt=.1, fade=.12)
                    if far:
                        k.add([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, -h, 0), (-w / 2, -h, 0)], [[0, 1, 2, 3], [3, 2, 1, 0]], m, solid=False)
                    else:
                        k.prism(rim if not k.lod else [(-w / 2, 0), (-w / 2, -h), (w / 2, -h), (w / 2, 0)], -.0008, .0008, m, 0, holes=holes, solid=False)
    elif k.n == 4:
        n = 26
        for i in range(n):
            x = (i - (n - 1) / 2) * L * .98 / n
            with k.at(x, 0, f(x)):
                k.lathe([(0, .0), (.016, 0), (.016, -.05), (0, -.05)][::-1], BLACK, 8, detail=True)
                k.lathe([(0, -.135), (.024, -.125), (.036, -.10), (.032, -.075), (.016, -.05), (0, -.05)] if not far else [(0, -.14), (.045, -.09), (0, -.05)], Mat("ceramic", lin("#ffdf9e") * .8, .1, wear=0, dirt=.1, glow=True), 12 if not k.lod else 6 if k.lod == 1 else 4, sharp=100, least=4)
    else:
        n = 40
        cols = ["#d8322c", "#f0b41c", "#2f7fc0", "#4a9a4a", "#f4f0ea", "#e8702c"] if k.n == 5 else ["#26407a", "#e8b43c"]
        for i in range(n):
            x = (i - (n - 1) / 2) * L * .98 / n
            m = Mat("canvas", cols[i % len(cols)], .85, wear=0, dirt=.2, fade=.15)
            with k.at(x, 0, f(x) - .002, k.u(-26, 26), 0, k.u(-8, 8)):
                a, b = .14, .32
                if far:
                    k.add([(-a, 0, 0), (a, 0, 0), (0, 0, -b)], [[0, 1, 2], [2, 1, 0]], m, solid=False)
                else:
                    t = k.u(-.03, .03)
                    P = np.array([(-a, 0, 0), (0, t * .4, 0), (a, 0, 0), (-a * .5, t, -b * .5), (a * .5, -t, -b * .5), (0, t * .5, -b)])
                    F = [[0, 3, 1], [1, 3, 4], [1, 4, 2], [3, 5, 4]]
                    k.add(P, F + [t[::-1] for t in F], m, solid=False, sharp=80)


# ------------------------------------------------------------------ cranes and frames
def lattice(k, a, b, w, m, up=(0, 0, 1), sides=4, n=None, r=.05, dr=.03, h=None):
    """a lattice girder from a to b, w wide (h high): sides 4 a square, 3 a triangle with its point along `up`"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    l = np.linalg.norm(b - a)
    t = (b - a) / l
    y = np.asarray(up, float)
    y = y - t * (y @ t)
    y /= np.linalg.norm(y)
    x = np.cross(y, t)
    h = h or w
    c = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)] if sides == 4 else [(-w / 2, 0), (w / 2, 0), (0, h)]
    n = n or max(1, round(l / w))
    if k.lod == 2:
        n = max(1, n // 2)
    P = lambda i, s: a + t * l * s + x * c[i % sides][0] + y * c[i % sides][1]  # noqa: E731
    for i in range(sides):
        k.beam(P(i, 0), P(i, 1), 2 * r, 2 * r, m, y, bev=0)
        for j in range(n):
            q = (j, j + 1) if (i + j) % 2 else (j + 1, j)
            k.tube([P(i, q[0] / n), P(i + 1, q[1] / n)], dr, m, 4, caps=False, least=3)
            if not k.lod:
                k.tube([P(i, (j + 1) / n), P(i + 1, (j + 1) / n)], dr * .8, m, 4, caps=False, least=3)


@kind("tower_crane", 4, {}, "skyline", scale=(1, 1), budget=12000, coarse=3600, lit=True, own=2)
def tower_crane(k):
    """a crane of a building site: 0 yellow, 1 white with a red tip, 2 red with a jib that lifts, 3 yellow and low. The jib points along -y"""
    k.centre = (0, 0)
    c = k.each(["#e0a81e", "#dcdad2", "#b8382a", "#d8981c"])
    m = Mat("paint", c, .5, wear=.25, dirt=.4, fade=.2)
    H, J, B = k.each([(46, 48, 14), (58, 54, 15), (52, 44, 8), (34, 42, 12)])
    luff = k.n == 2
    k.box((0, 0, .5), (5.6, 5.6, 1.0), CONC, .03, (4, 4, 1))
    lattice(k, (0, 0, 1), (0, 0, H), 1.9, m, (0, 1, 0), r=.085, dr=.045, n=round(H / 2.1))
    if not k.lod:  # the ladder inside
        for s in (-1, 1):
            k.tube([(s * .22, .55, 1), (s * .22, .55, H)], .02, GALV, 4)
    k.lathe([(0, H - .1), (1.35, H - .1), (1.35, H + .5), (0, H + .5)], BLACK, 18)
    z = H + .5
    with k.at(0, 0, z):
        k.box((0, 0, .7), (1.9, 1.9, 1.4), m, .02)
        with k.at(1.75, -.7, .1):  # the cab
            k.box((0, 0, 1.05), (1.4, 1.9, 2.1), Mat("paint", "#dcdad2", .4, wear=.2, dirt=.3), .03)
            k.box((0, -.96, 1.2), (1.2, .03, 1.5), Mat("ceramic", "#10161a", .08, wear=0, dirt=.2), .005), k.box((.71, -.2, 1.35), (.03, 1.3, 1.1), Mat("ceramic", "#10161a", .08, wear=0, dirt=.2), .005)
        if luff:
            a = math.radians(52)
            tip = np.array([0, -1 - J * math.cos(a), 1.2 + J * math.sin(a)])
            lattice(k, (0, -1, 1.2), tip, 1.4, m, (0, 0, 1), n=24, r=.06, dr=.035)
            lattice(k, (0, 1, 1.3), (0, B, 1.3), 1.8, m, h=.9, r=.07, dr=.04)
            mast = np.array([0, 2.5, 11.0])
            for s in (-1, 1):
                k.beam((s * .7, .6, 1.2), mast, .16, .16, m, (0, 1, 0), 0), k.beam((s * .7, B - 1, 1.2), mast, .12, .12, m, (0, 1, 0), 0)
                k.tube([mast + [s * .25, 0, 0], tip + [s * .4, .6, .7]], .03, BLACK, 4, least=3)
        else:
            tip = np.array([0, -J, 1.5])
            lattice(k, (0, -1, 1.5), tip, 1.4, m, sides=3, h=1.5, n=round(J / 1.9), r=.06, dr=.032)
            lattice(k, (0, 1, 1.3), (0, B, 1.3), 1.5, m, h=.7, r=.07, dr=.04)
            top = np.array([0, 0, 7.5 if k.n != 1 else 2.4])
            if k.n != 1:  # the point with its ties
                for s in (-1, 1):
                    for t in (-1, 1):
                        k.beam((s * .8, t * .8, 1.4), top + [s * .12, t * .12, 0], .14, .14, m, (0, 1, 0), 0)
                for e in (.36, .72):
                    k.tube([top, (0, -J * e, 3.0)], .035, BLACK, 4, least=3)
                for s in (-1, 1):
                    k.tube([top, (s * .6, B - 1.2, 1.7)], .035, BLACK, 4, least=3)
            if k.n == 1:
                lattice(k, tip + [0, 4, 0], tip, 1.44, Mat("paint", "#c22a20", .5, wear=.2, dirt=.3), sides=3, h=1.54, n=2, r=.065, dr=.036)
        for i in range(4 if not luff else 3):  # weights
            k.box((0, B - .6 - i * .72, .35), (1.7, .66, 2.3), CONC.but(tint="#8f8b84"), .02)
        # name, trolley, rope, hook and what hangs on it
        for s in (-1, 1):
            with k.at(0, B * .45, 1.25, rz=90 * s):
                k.box((0, -.86, 0), (4.4, .05, .85), Mat("paint", "#20303c" if k.n != 2 else "#e6e2d8", .5, wear=.1, dirt=.3), 0)
                words(k, k.each(["BRANNIGAN", "TALLIS CRANE", "HOLLIS LIFT", "BRANNIGAN"]), "ArchivoBlack", .5, "#e6e2d8" if k.n != 2 else "#b8382a", 0, -.89, 0, 4.0)
        q = tip + [0, 1.0, -.4] if luff else np.array([0, -J * k.each([.55, .72, 0, .4]), 1.3])
        if not luff:
            k.box(q, (1.3, 1.6, .3), BLACK, .01)
        drop = k.each([20, 31, 38, 12])
        for s in (-1, 1):
            k.tube([q + [s * .25, 0, 0], q + [s * .12, 0, -drop]], .022, BLACK, 4, least=3)
        with k.at(*(q + [0, 0, -drop])):
            k.box((0, 0, -.35), (.45, .3, .7), Mat("paint", "#e0a81e", .5, wear=.4, dirt=.4), .02), k.tube(fillet([(0, 0, -.7), (0, 0, -1.0), (.18, 0, -1.15), (.12, 0, -1.35), (-.1, 0, -1.3)], .08), .05, STEEL, 6)
            if k.n in (0, 3):  # a bundle of steel, a bucket for concrete
                for s in (-1, 1):
                    k.tube([(0, 0, -1.3), (s * 1.5, 0, -3.2)], .018, BLACK, 4, least=3)
                for i in range(5):
                    k.box((0, (i % 3 - 1) * .12, -3.3 - .12 * (i // 3)), (6.0, .1, .1), RUST, 0)
            elif k.n == 1:
                k.lathe([(0, -4.2), (.25, -4.2), (.85, -3.2), (.85, -2.2), (.80, -2.2), (.2, -4.0), (0, -4.0)], Mat("paint", "#d8611e", .6, wear=.5, dirt=.6), 16)
                for a in (0, 2.1, 4.2):
                    k.tube([(0, 0, -1.3), (.83 * math.cos(a), .83 * math.sin(a), -2.2)], .018, BLACK, 4, least=3)
        r = Mat("ceramic", lin("#ff3a24") * .8, .3, wear=0, dirt=0, glow=True)  # warning lights
        for p in (tip + [0, .3, 1.6 if not luff else .9], np.array([0, B - .4, 2.0]), (np.array([0, 2.5, 11.2]) if luff else top + [0, 0, .25])):
            k.lathe([(0, -.16), (.13, -.16), (.13, .10), (0, .18)], r, 8, c=tuple(p), least=4)


@kind("building_frame", 5, {}, "skyline", scale=(1, 1), budget=16000, coarse=3600, lit=True, own=2)
def building_frame(k):
    """a house that is only a frame yet, 20 x 14 m: 0 concrete, four floors, 1 concrete, six floors, 2 steel, five floors, 3 four floors of timber on one of concrete, 4 steel, three floors, half of it walled"""
    k.centre = (0, 0)
    W, D = 20.0, 14.0
    N, h = k.each([(4, 3.4), (6, 3.3), (5, 4.0), (5, 3.0), (3, 4.2)])
    steel, wood = k.n in (2, 4), k.n == 3
    prime = Mat("paint", "#7a3a2c" if k.n == 2 else "#8a8f92", .6, wear=.3, dirt=.4)
    pine = Mat("wood", "#c9a672", .8, wear=.05, dirt=.15, var=.12)
    orange = Mat("canvas", "#e8642c", .8, wear=0, dirt=.2)
    xs, ys = np.linspace(-W / 2 + .5, W / 2 - .5, 4 if k.n != 1 else 5), np.linspace(-D / 2 + .5, D / 2 - .5, 3)
    z = 0.0
    k.box((0, 0, .06), (W + 1.2, D + 1.2, .12), CONC, 0, (6, 4, 1))
    # lift shaft, one floor ahead of the rest
    core = (N + .75) * h
    if not wood:
        for s in (-1, 1):
            k.box((3.2 + s * 1.6, 1.0, core / 2), (.25, 4.2, core), CONC, 0, (1, 2, N)), k.box((3.2, 1.0 + s * 2.0, core / 2), (3.2, .25, core), CONC, 0, (2, 1, N))
        for i in range(12 if not k.lod else 0):
            k.tube([(1.7 + i * .27, -1.0, core), (1.7 + i * .27, -1.0, core + .9)], .012, RUST, 4, detail=True)
    for f in range(N):
        top, last = z + h, f == N - 1
        t = .24 if not steel else .15
        if wood and f:
            t = .30
        if wood and f:  # studs
            for y in (-D / 2 + .1, 0, D / 2 - .1):
                n = (30, 15, 10)[k.lod]
                for i in range(n):
                    k.box((-W / 2 + .1 + (W - .2) * i / (n - 1), y, z + (h - t) / 2), ((.05, .08, .12)[k.lod], .14, h - t), pine, 0, grain=2)
                k.box((0, y, z + .02), (W, .14, .04), pine, 0, grain=0), k.box((0, y, top - t - .04), (W, .14, .08), pine, 0, grain=0)
            for x in np.linspace(-W / 2 + .1, W / 2 - .1, 5):
                n = (18, 9, 5)[k.lod]
                for i in range(n):
                    k.box((x, -D / 2 + .2 + (D - .4) * i / (n - 1), z + (h - t) / 2), (.14, (.05, .08, .14)[k.lod], h - t), pine, 0, grain=2)
            if f < 3:  # sheathing on the lower floors, with holes for windows
                m = Mat("plywood", "#b9925c", .85, wear=0, dirt=.2, var=.1)
                for s in (-1, 1):
                    for i in range(8):
                        x = (i - 3.5) * W / 8
                        if i % 2:
                            k.box((x, s * (D / 2 + .01), z + h / 2), (W / 8, .02, h), m, 0, grain=2)
                        else:
                            k.box((x, s * (D / 2 + .01), z + .4), (W / 8, .02, .8), m, 0), k.box((x, s * (D / 2 + .01), top - .35), (W / 8, .02, .7), m, 0)
        else:
            c = CONC if not steel else prime
            for x in xs:
                for y in ys:
                    if steel:
                        k.box((x, y, z + h / 2), (.03, .26, h), c, 0)
                        for s in (-1, 1):
                            k.box((x + s * .14, y, z + h / 2), (.025, .28, h), c, 0)
                    else:
                        k.box((x, y, z + h / 2), (.5, .5, h), c, 0, (1, 1, 2))
            if steel:
                for y in ys:
                    k.box((0, y, top - t - .22), (W - .6, .02, .40), c, 0), k.box((0, y, top - t - .42), (W - .6, .2, .025), c, 0)
                for x in xs:
                    k.box((x, 0, top - t - .22), (.02, D - .6, .40), c, 0), k.box((x, 0, top - t - .42), (.2, D - .6, .025), c, 0)
                if not k.lod:
                    for x in np.linspace(xs[0], xs[-1], 13):
                        k.box((x, 0, top - t - .16), (.12, D - .6, .26), c, 0)
        # the floor above
        if not (steel and last):
            floor = CONC if not steel else GALV.but(tint="#b0b4b4")
            if wood and f:
                floor = Mat("plywood", "#b9925c", .85, wear=0, dirt=.3, var=.1)
            k.box((0, 0, top - t / 2), (W, D, t), floor, 0, (8, 6, 1))
        # shores under the newest slab, ropes and nets at the edges
        if not steel and not wood and f >= N - 2 and k.lod < 2:
            for i in range(9 if not k.lod else 6):
                for j in range(5 if not k.lod else 3):
                    k.tube([(-W / 2 + 1.5 + i * (17 / (8 if not k.lod else 5)), -D / 2 + 1.2 + j * (11.6 / (4 if not k.lod else 2)), z), (-W / 2 + 1.5 + i * (17 / (8 if not k.lod else 5)), -D / 2 + 1.2 + j * (11.6 / (4 if not k.lod else 2)), top - t)], .035,
                           Mat("paint", "#c8432c", .6, wear=.5, dirt=.5), 5, least=4)
        if f and not (wood and f < 3):
            for a, b in (((-W / 2, -D / 2), (W / 2, -D / 2)), ((W / 2, -D / 2), (W / 2, D / 2)), ((W / 2, D / 2), (-W / 2, D / 2)), ((-W / 2, D / 2), (-W / 2, -D / 2))):
                a, b = np.array(a), np.array(b)
                for q in (.55, 1.1)[k.lod // 2:]:
                    k.tube([(*a, z + q), (*b, z + q)], .012 if not k.lod else .02, Mat("steel", "#c9cccc", .3), 4, least=3)
                n = 7 if k.lod < 2 else 0
                for i in range(n):
                    p = a + (b - a) * i / n
                    k.box((*p, z + .58), (.05, .05, 1.16), Mat("paint", "#e0a81e", .6, wear=.4, dirt=.4), 0)
                if (f + int(a[0] > 0)) % 2 == 0:
                    e = np.abs(b - a) / np.linalg.norm(b - a)
                    for i in range(2):
                        p = a + (b - a) * (i + .5) / 2
                        g = .35 + .15 * i
                        k.box((*p, z + .55), (max(.012, e[0] * W * g), max(.012, e[1] * D * g), 1.0), orange, 0, (4, 4, 2))
        z = top
    if not steel and not wood:  # steel that waits for the next floor
        for x in xs:
            for y in ys:
                for s in (-1, 1):
                    for u in (-1, 1):
                        k.tube([(x + s * .17, y + u * .17, z), (x + s * .17 + k.u(-.03, .03), y + u * .17, z + 1.0)], .014, RUST, 4, detail=True)
        for i in range(3):  # tables of formwork
            with k.at(-7 + i * 3.4, -2.5 + i, z + .02, rz=k.u(-6, 6)):
                k.box((0, 0, .1 * (i + 1)), (2.4, 1.2, .2 * (i + 1)), Mat("plywood", "#a5834f", .85, dirt=.5), 0, grain=0)
    if steel and k.n == 4:  # panels go up on one side
        for f in range(N - 1):
            for i in range(9):
                if f == N - 2 and i > 4:
                    continue
                k.box((-W / 2 + 1.1 + i * 2.23, -D / 2 - .08, .15 + f * h + h / 2), (2.19, .1, h - .1), Mat("paint", "#c9c6bc" if i % 3 else "#5f7a86", .5, wear=0, dirt=.15), 0)
                if i % 2:
                    k.box((-W / 2 + 1.1 + i * 2.23, -D / 2 - .14, .15 + f * h + h * .55), (1.5, .03, 1.7), Mat("ceramic", "#12191d", .06, wear=0, dirt=.15), 0)
    # stairs of scaffold at one end
    n, x0 = N, W / 2 + .9
    m = Mat("galv", "#a9acac", .5, wear=.2, dirt=.4)
    for x in (x0 - .6, x0 + .6) if k.lod < 2 else ():
        for y in (-1.6, 1.6):
            k.tube([(x, y - 3, 0), (x, y - 3, n * h + 1.1)], .03, m, 5, least=4)
    for f in range(n):
        s = 1 if f % 2 else -1
        k.beam((x0, -3 - s * 1.5, f * h), (x0, -3 + s * 1.5, (f + 1) * h), .9, .06, m, (0, 0, 1), 0)
        k.box((x0, -3 + s * 1.55, (f + 1) * h), (1.2, .7, .05), m, 0)
        for x in (x0 - .6, x0 + .6) if k.lod < 2 else ():
            k.tube([(x, -3 - s * 1.5, f * h + 1), (x, -3 + s * 1.5, (f + 1) * h + 1)], .02, m, 4, least=3)
    # lamps under the floors
    for f in range(N):
        for i in range(3):
            with k.at(-6.5 + i * 5.2, -1.6 + (f % 2) * 2.4, (f + 1) * h - .42 - (.3 if steel else 0)):
                k.box((0, 0, 0), (.9, .09, .06), Mat("ceramic", lin("#fff2d8") * .8, .3, wear=0, dirt=0, glow=True), 0)


# ------------------------------------------------------------------ large things of a yard
@kind("excavator", 4, {"construction": 2}, "site", scale=(1, 1), budget=8000, coarse=900)
def excavator(k):
    """a 20 t excavator, its arm folded in front of it; along x, the bucket at -x"""
    c = k.each(["#e0a81e", "#d8611e", "#dcdad2", "#3f7a8a"])
    m, dk = Mat("paint", c, .42, .05, wear=.5, dirt=.65, fade=.15), Mat("paint", "#26282a", .55, .2, wear=.5, dirt=.65)
    glass = Mat("ceramic", "#10161a", .06, wear=0, dirt=.3)
    for s in (-1, 1):
        q = np.array(fillet([(-1.95, .04), (1.95, .04), (2.25, .42), (2.0, .86), (-2.0, .86), (-2.25, .42)], .3, 4, closed=True))
        with k.at(0, s * 1.1, 0, rx=90):
            k.prism(q, -.30, .30, Mat("rust", "#3f3631", .8, .3, wear=.5, dirt=.8), .01, holes=[q * [.9, .74] + [0, .115]])
            P = np.vstack([q, q[:1]])
            l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            for i in range(44):
                t = i / 44 * l[-1]
                p, e = np.array([np.interp(t, l, P[:, 0]), np.interp(t, l, P[:, 1])]), np.array([np.interp((t + .02) % l[-1], l, P[:, 0]), np.interp((t + .02) % l[-1], l, P[:, 1])])
                with k.at(*p, 0, rz=math.degrees(math.atan2(*(e - p)[::-1]))):
                    k.box((0, -.012, 0), (.10, .05, .60), Mat("rust", "#4a3d35", .8, .3, wear=.6, dirt=.8), 0, detail=True)
            k.box((0, .46, 0), (3.5, .34, .30), dk, .02)
            for x in (-1.85, 1.85):
                k.lathe(fillet([(0, -.24), (.30, -.24), (.30, .24), (0, .24)], .03), dk, 18, c=(x, .45, 0))
            for x in np.linspace(-1.3, 1.3, 5):
                k.lathe(fillet([(0, -.24), (.12, -.24), (.12, .24), (0, .24)], .02), dk, 10, c=(x, .20, 0))
    k.box((0, 0, .62), (1.9, 1.7, .4), dk, .03), k.lathe(fillet([(0, .8), (.62, .8), (.62, 1.02), (0, 1.02)], .02), dk, 26)
    with k.at(0, 0, 1.02, rz=k.each([0, 24, -14, 8])):
        k.prism(fillet([(-1.45, -1.28), (2.3, -1.28), (2.62, -.7), (2.62, .7), (2.3, 1.28), (-1.45, 1.28)], .12, 4, closed=True), 0, .24, dk, .02)
        k.prism(fillet([(-.35, .32), (-.35, 1.27), (2.2, 1.27), (2.58, .7), (2.58, -.7), (2.2, -1.27), (.25, -1.27), (.25, .32)], .1, 4, closed=True), .24, 1.20, m, .04)
        k.prism(fillet([(1.75, -1.2), (2.2, -1.2), (2.52, -.66), (2.52, .66), (2.2, 1.2), (1.75, 1.2)], .1, 4, closed=True), 1.18, 1.32, dk, .02)
        for i in range(7):
            k.box((.95, -1.275, .45 + i * .085), (1.0, .02, .035), dk, .002, detail=True), k.box((.95, 1.275, .45 + i * .085), (1.0, .02, .035), dk, .002, detail=True)
        k.tube(fillet([(1.5, .6, 1.15), (1.5, .6, 1.75), (1.66, .6, 1.85)], .08), .05, RUST, 10)
        # cab
        cab = np.array(fillet([(-1.42, .24), (.12, .24), (.12, 1.72), (-1.0, 1.72), (-1.44, .95)], .09, 3, closed=True))
        with k.at(0, -.78, 0, rx=90):
            k.prism(cab, -.48, .48, m, .03)
            for s in (-1, 1):
                k.prism(np.array([(-1.33, .98), (-.98, 1.60), (-.52, 1.60), (-.52, .62), (-1.33, .62)]), s * .485 - .004, s * .485 + .004, glass, 0), k.prism(np.array([(-.44, .86), (-.44, 1.60), (.03, 1.60), (.03, .86)]), s * .485 - .004, s * .485 + .004, glass, 0)
        k.beam((-1.452, -.78, .98), (-1.035, -.78, 1.62), .82, .012, glass, (1, 0, 0), 0), k.box((-1.442, -.78, .62), (.012, .82, .5), glass, 0)
        words(k, k.each(["MARL 210", "OXBOW", "KESTER 22", "MARL 225"]), "ArchivoBlack", .15, "#26282a" if k.n != 3 else "#e6e2d8", 1.0, -1.283, 1.07, 1.1)
        # boom, stick, bucket
        S, K, E, T = np.array([-1.1, .1, .5]), np.array([-2.9, .1, 3.15]), np.array([-5.4, .1, 2.75]), np.array([-4.6, .1, .55])
        for a, b, w, v in ((S, K, .52, .30), (K - [-.12, 0, .05], E, .46, .30), (E + [-.35, 0, .55], T, .40, .24)):
            k.beam(a, b, v, w, m, np.cross(b - a, (0, 1, 0)), .015)
        for p, r in ((S, .16), (E, .14), (T, .11)):
            with k.at(*p, rx=90):
                k.lathe(fillet([(0, -.24), (r, -.24), (r, .24), (0, .24)], .01), dk, 14)
        chrome = Mat("steel", "#c9cccc", .15, wear=0, dirt=.2)
        for a, b, o in ((S + [-.35, 0, -.25], K + [.05, 0, -.45], .22), (S + [-.35, 0, -.25], K + [.05, 0, -.45], -.22), (K + [.1, 0, .35], E + [-.30, 0, .62], 0), (E + [-.35, 0, .28], T + [-.38, 0, .25], 0)):
            a, b = a + [0, o, 0], b + [0, o, 0]
            j = a + (b - a) * .6
            k.tube([a, j], .075, dk, 10), k.tube([j, b], .042, chrome, 8)
        with k.at(*T, ry=k.each([-30, -20, -42, -34])):
            q = np.array([(.30, .05), (.08, .16), (-.38, .06), (-.70, -.30), (-.68, -.72), (-.36, -.98), (.12, -1.0), (.08, -.90), (-.34, -.88), (-.60, -.66), (-.62, -.32), (-.34, -.02), (.04, .06)])
            full = np.array([(.30, .05), (.08, .16), (-.38, .06), (-.70, -.30), (-.68, -.72), (-.36, -.98), (.12, -1.0)])
            iron = Mat("rust", "#4a4038", .6, .4, wear=.7, dirt=.6)
            with k.at(rx=90):
                k.prism(q, -.55, .55, iron, .006)
                for s in (-1, 1):
                    k.prism(full, s * .55 - .02, s * .55 + .02, iron, .004)
            for y in np.linspace(-.48, .48, 5):
                k.beam((.08, y, -.95), (.36, y, -.97), .10, .06, STEEL, (0, 0, 1), .008)
        for s in (-.12, .0, .12):  # hoses
            k.tube([S + [-.1, s, .4], K + [.25, s, .42], K + [-.4, s, .36], E + [.1, s, .42]], .025, Mat("rubber", "#1a1a1b", .7, dirt=.5), 6, detail=True)


@kind("shipping_container", 9, {"construction": 1}, "site", scale=(1, 1), budget=8000, coarse=900)
def shipping_container(k):
    """a 20 foot container, its doors at -x: 0 blue, 1 rust red, 2 green, 3 white with a cooler, 4 orange, 5 grey, 6 light blue, 7 open and full of tools, 8 two on top of each other"""
    cols = [("#2a5a8a", "TIDEWAY", "#e6e2d8"), ("#8a3a2a", "KORVO LINE", "#e6e2d8"), ("#3a6a4a", "GREYLAG", "#e6e2d8"), ("#d5d2c8", "POLARIS REEFER", "#2a4a6a"), ("#c8622a", "HALCYON", "#e6e2d8"), ("#7a7d7e", "TIDEWAY", "#e6e2d8"), ("#2f6a9a", "KORVO LINE", "#e6e2d8"), ("#a8842c", "SITE STORE", "#26282b"), ("#8a3a2a", "KORVO LINE", "#e6e2d8")]
    L, W, H = 6.058, 2.438, 2.591

    def one(i, z, seed):
        c, name, ink = cols[i]
        g = np.random.default_rng(seed)
        flat = (-1.7, 2.75, H * .58, H * .97)                                          # where the name stands the sheet is even
        m = Mat("paint", c, .55, .1, wear=.55, dirt=.55, fade=.25)
        fr = m.but(tint=m.tint * .9)
        with k.at(0, 0, z):
            for s in (-1, 1):  # frame
                for x in (-1, 1):
                    k.box((x * (L / 2 - .08), s * (W / 2 - .08), H / 2), (.16, .16, H), fr, .008)
                    for zz in (.06, H - .06):  # corner castings
                        k.box((x * (L / 2 - .088), s * (W / 2 - .08), zz), (.182, .168, .122), fr.but(tint=m.tint * .7), .01)
                k.box((0, s * (W / 2 - .05), .10), (L - .3, .10, .16), fr, .005), k.box((0, s * (W / 2 - .04), H - .06), (L - .3, .08, .08), fr, .005)
                n = 20 if not k.lod else 10  # folded sheet
                p, a = (L - .32) / n, .036
                k.box(((flat[0] + flat[1]) / 2, s * (W / 2 - .02), (flat[2] + flat[3]) / 2 - .02), (flat[1] - flat[0], .03, flat[3] - flat[2] - .02), m, 0, (3, 1, 1))
                xs = np.concatenate([[(j * p), (j + .22) * p, (j + .5) * p, (j + .72) * p] for j in range(n)] + [[n * p]]) - (L - .32) / 2
                ys = np.concatenate([[0, a, a, 0] for _ in range(n)] + [[0]])
                if k.lod == 2:
                    xs, ys = np.array([xs[0], xs[-1]]), np.array([a / 2, a / 2])
                V = np.concatenate([np.column_stack([xs, s * (W / 2 - .012 - ys), np.full(len(xs), zz)]) for zz in (.16, H - .10)])
                e = len(xs)
                k.add(V, [[j, j + 1, e + j + 1, e + j] if s < 0 else [j + 1, j, e + j, e + j + 1] for j in range(e - 1)], m, solid=False, sharp=20)
            k.box((0, 0, H - .035), (L - .1, W - .1, .03), m, 0, (4, 2, 1)), k.box((0, 0, .12), (L - .1, W - .1, .06), dkwood, 0)
            k.box((L / 2 - .05, 0, H / 2), (.04, W - .3, H - .2), m, 0, (1, 3, 3))
            if i == 3:  # the cooler
                k.box((L / 2 - .02, 0, H / 2 + .1), (.06, W - .4, H - .6), GALV, .01)
                for y in (-.5, .5):
                    with k.at(L / 2 + .012, y, H * .72, ry=90):
                        k.lathe([(0, 0), (.36, 0), (.36, .03), (.30, .035), (.28, .012), (0, .012)], BLACK, 20)
            # doors
            openw = 118 if i == 7 else 0
            for s in (-1, 1):
                with k.at(-L / 2 + .04, s * (W / 2 - .10), 0, rz=s * openw):
                    y = -s * (W / 4 - .06)
                    k.box((0, y, H / 2), (.045, W / 2 - .13, H - .26), m, .004, (1, 2, 3))
                    for zz in np.linspace(.4, H - .4, 5):
                        k.box((-.028, y, zz), (.02, W / 2 - .3, .16), m, .004, detail=True)
                    for q in (.25, .75):
                        yy = -s * (W / 2 - .12) * q
                        k.tube([(-.065, yy, .14), (-.065, yy, H - .14)], .018, GALV, 7, detail=False)
                        for zz in (.18, .9, H - .5, H - .18):
                            k.box((-.05, yy, zz), (.05, .09, .07), GALV, .004, detail=True)
                        k.beam((-.09, yy, 1.05), (-.09, yy - s * .30, 1.03), .035, .012, GALV, (1, 0, 0), .002, detail=True)
            if i == 7:  # what is inside
                k.box((-1.6, .7, .55), (1.6, .6, .8), Mat("wood", "#a5834f", .8), .01), k.box((-1.7, -.6, .75), (.9, .8, 1.2), Mat("paint", "#c8432c", .5, wear=.5, dirt=.5), .02), k.box((-.3, 0, 1.2), (.1, W - .3, H - .4), Mat("plywood", "#7a5f3c", .9, dirt=.4), 0)
            else:
                k.box((-L / 2 + .12, 0, H / 2), (.02, W - .3, H - .3), BLACK, 0)
            for s in (-1, 1):
                with k.at(0, 0, 0, rz=0 if s < 0 else 180):
                    words(k, name, "ArchivoBlack", .42, ink, .45, -W / 2 + .004, H * .71, 4.0, .6)
                    if not k.lod:
                        words(k, f"{name[:3]}U {g.integers(100000, 999999)} {g.integers(0, 9)}", "BarlowCondensed-Bold", .11, ink, 2.0, -W / 2 + .004, H * .90, 1.3, .6)

    dkwood = Mat("wood_grey", "#5a4e42", .9, dirt=.7)
    one(k.n, 0, 11 + k.n)
    if k.n == 8:
        with k.at(.06, -.03, 0):
            one(0, H, 5)


@kind("site_trailer", 4, {"construction": 1}, "site", scale=(1, 1), budget=8000, coarse=800, lit=True)
def site_trailer(k):
    """the office of a building site on wheels, door and steps at -y"""
    c, tr = k.each([("#d9d6cc", "#3a5f8a"), ("#c9c2b0", "#6a4a34"), ("#b9c0c0", "#8a2f28"), ("#d5d2c8", "#3f6a4a")])
    L, W, H, z0 = 7.4, 2.45, 2.55, .62
    m = Mat("paint", c, .55, wear=.2, dirt=.5, fade=.2)
    k.box((0, 0, z0 + H / 2), (L, W, H), m, .03, (6, 2, 3)), k.box((0, 0, z0 + H + .03), (L + .1, W + .12, .06), GALV, .01, (6, 2, 1)), k.box((0, 0, z0 - .08), (L - .2, W - .5, .16), BLACK, .01)
    for s in (-1, 1):
        k.box((0, s * (W / 2 + .004), z0 + .45), (L - .06, .008, .16), Mat("paint", tr, .5, wear=.2, dirt=.4), 0)
        for i in range(24 if not k.lod else 0):  # ribs
            k.box((-L / 2 + .16 + i * (L - .3) / 23, s * (W / 2 + .003), z0 + 1.5), (.02, .008, 1.9), m, 0, detail=True)
        for x in (-.45, .45):
            with k.at(x + 1.2, s * (W / 2 - .18), .36, rx=90):
                k.lathe(fillet([(0, -.1), (.34, -.1), (.35, .1), (0, .1)], .03), Mat("rubber", "#1c1c1d", .9, dirt=.7), 20), k.lathe([(0, -.115), (.18, -.112), (.18, .112), (0, .115)], GALV, 14)
        for x in (-3.2, -1.2, 3.2):
            k.box((x, s * .8, z0 / 2 - .08), (.4, .4, z0 - .1), CONC, .01)
    k.beam((-L / 2, 0, z0 - .06), (-L / 2 - 1.1, 0, .5), .12, .12, BLACK, (0, 0, 1), .004)
    w = Mat("ceramic", lin("#ffe9c4") * .16, .07, wear=0, dirt=.25, glow=True) if k.n % 2 == 0 else Mat("ceramic", "#141c20", .07, wear=0, dirt=.3)
    for x in (-2.5, .1, 2.6):
        k.box((x, -W / 2 - .012, z0 + 1.45), (1.0, .03, .9), Mat("steel", "#c9cccc", .4, wear=.1, dirt=.3), .004), k.box((x, -W / 2 - .028, z0 + 1.45), (.92, .006, .82), w, 0), k.box((x, -W / 2 - .032, z0 + 1.45), (.92, .006, .025), GALV, 0)
        for i in range(6):
            k.box((x - .4 + i * .16, -W / 2 - .06, z0 + 1.45), (.014, .014, .95), BLACK, 0, detail=True)
    x = -1.2
    k.box((x, -W / 2 - .02, z0 + 1.02), (.92, .05, 2.04), Mat("paint", tr, .5, wear=.3, dirt=.45), .006), k.box((x + .1, -W / 2 - .05, z0 + 1.6), (.3, .012, .5), Mat("ceramic", "#141c20", .07, wear=0, dirt=.3), 0)
    k.box((x + .36, -W / 2 - .07, z0 + 1.0), (.04, .06, .12), STEEL, .01)
    for i in range(3):  # steps
        k.box((x, -W / 2 - .30 - i * .28, z0 - .04 - i * .19), (1.1, .30, .04), GALV, .004)
    k.box((x, -W / 2 - .2, z0 - .02), (1.1, .4, .05), GALV, .004)
    for s in (-1, 1):
        k.tube(fillet([(x + s * .53, -W / 2 - .05, z0 + .95), (x + s * .53, -W / 2 - .35, z0 + .95), (x + s * .53, -W / 2 - .95, .45 + .5), (x + s * .53, -W / 2 - .95, 0)], .06), .02, GALV, 7), k.tube([(x + s * .53, -W / 2 - .35, 0), (x + s * .53, -W / 2 - .35, z0 + .95)], .02, GALV, 6)
    k.box((L / 2 + .22, 0, z0 + 1.75), (.42, .75, .62), Mat("paint", "#c9c6bc", .5, wear=.2, dirt=.5), .01)  # cooler
    for i in range(6):
        k.box((L / 2 + .435, 0, z0 + 1.52 + i * .085), (.01, .66, .03), BLACK, 0, detail=True)
    words(k, k.each(["SITE OFFICE", "HARROW & VANCE BUILDERS", "FIELD OFFICE 2", "DUNMORE CONSTRUCTION"]), "ArchivoBlack", .17, "#26282b", 1.35, -W / 2 - .008, z0 + 2.25, 2.4, .6)
