"""Boxes of plants under the windows of houses: eight sorts of box, each planted in two ways (looks 2 i and 2 i + 1 hang side by side on one house). The wall is y = 0; the foot of the box z = 0, about 0.3 m
under the sill."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise
from recipes_doorstep import BAR, DROP, IRON, SOIL, flowers, mounds, on, planting, rosettes, tufts
from recipes_flora import GLOSS, LEAF, ball, blooms, discs, fol, unit
from recipes_litter import OVAL, SPOON

HEART = lambda t: np.where(t < .15, .55 + t * 3, 1.05 * (1 - t) ** .8)  # noqa: E731


def trail(k, W, D, z, n, L, leaf, w, tints, per=14, seed=5, shape=OVAL, bloom=None, share=.35, spread=1.0, nt=2, mat=LEAF, curl=.25):
    """threads that creep over the front of a box and hang down, up to L; bloom: (radius, petals, colours, one of so many leaves, eye)"""
    g = np.random.default_rng((k.seed, seed))
    x = ((np.arange(n) + .5) / n - .5) * W * spread + g.normal(0, W / n * .35, n)
    x, l = np.clip(x, -W / 2 + .01, W / 2 - .01)[:, None], (g.uniform(.35, 1, n) * L)[:, None]
    s = np.linspace(.02, 1, per)[None]
    q = np.minimum(1, s * 4)
    X = x + g.normal(0, .045, (n, 1)) * s + .007 * np.sin(s * 9 + g.uniform(0, 6, (n, 1)))
    Y = -D * (.60 + .44 * q) - .012 - .022 * np.sin(np.clip(s, 0, 1) * 3) * g.uniform(.4, 1.5, (n, 1))
    Z = z + .035 * np.sin(q * math.pi) - l * np.clip(s - .18, 0, 1) / .82
    Q = np.stack([X, Y, Z + 0 * X], -1)
    if not k.lod:
        for a in Q:
            k.tube(a, .0011, Mat("straw", "#6d7f45", .8, wear=0, dirt=0), 3, detail=True)
    P = Q.reshape(-1, 3) + g.normal(0, .004, (n * per, 3))
    e = np.tile(np.where(np.arange(per) % 2, 1.0, -1.0), n)
    fol(k, P, np.column_stack([e * .8 + g.normal(0, .25, len(P)), -.55 + 0 * e, g.uniform(-.55, .15, len(P))]), leaf, w, tints, up=(0, -.8, .6), curl=curl, shape=shape, nt=nt, share=share, seed=seed + 1, mat=mat)
    if bloom:
        r, m, c, each, eye = bloom
        i = g.permutation(len(P))[: max(1, len(P) // each)]
        blooms(k, P[i] + [0, -.016, .004], np.column_stack([g.normal(0, .45, len(i)), -np.ones(len(i)), g.uniform(-.1, .7, len(i))]), r, m, c, cup=.30, wide=1.0, eye=eye, seed=seed + 2, share=.6)


def zonals(k, C, tints, R=.10, H=.15, balls=4, seed=70, leaf=("#5f8a3e", "#6f984a", "#547d38")):
    """balcony geraniums: round leaves and balls of flowers on bare stalks"""
    g = np.random.default_rng((k.seed, seed))
    m = 46
    d = np.concatenate([ball(m, -.05, g) for _ in C])
    B = np.repeat(C, m, 0)
    discs(k, B + d * [R, R, H], d * [.7, .7, .4] + [0, -.25, .8], .029, leaf, "#4c6a30", seed=seed + 1, share=.38)
    fol(k, B + d * [R * .6, R * .6, H * .55], d, .05, .5, ("#3f5a2c",), shape=DROP, nt=1, share=.3, seed=seed + 2)
    for j, p in enumerate(C):
        for i in range(balls):
            a = i * 2.39996 + j
            t = p + [math.cos(a) * R * .85, math.sin(a) * R * .7 - .025, H + g.uniform(.035, .10)]
            k.tube([p + [math.cos(a) * R * .4, math.sin(a) * R * .3, H * .6], t], .0019, Mat("straw", "#7f9a52", .8, wear=0, dirt=0), 3, detail=True)
            e = unit(ball(15, -.35, g))
            blooms(k, t + e * .023, e, .0150, 5, (tints[(i + j) % len(tints)],), cup=.15, wide=1.1, seed=seed + 5 + j * 9 + i, share=.45)


def petunias(k, C, tints, R=.11, H=.10, per=7, seed=80, eye="#f0e8c0", r=.029):
    """soft cushions with wide trumpets that look towards the street"""
    g = np.random.default_rng((k.seed, seed))
    mounds(k, C, R, H, ("#7f9f56", "#6f9048", "#8fac64"), 58, .040, .28, OVAL, seed, up=.35, nt=2, share=.32)
    n = len(C) * per
    d = unit(np.column_stack([g.normal(0, .8, n), g.normal(-.75, .5, n), g.uniform(.1, 1, n)]))
    c = np.repeat(np.arange(len(C)), per)
    for j, t in enumerate(tints):
        q = c % len(tints) == j
        if q.any():
            blooms(k, np.repeat(C, per, 0)[q] + d[q] * [R, R, H] * 1.12, d[q] + [0, -.25, .1], r, 5, (t,), cup=.32, wide=1.22, eye=eye, seed=seed + 3 + j, share=.75)


def lobelia(k, W, D, z, tints, n=26, L=.17, seed=90):
    trail(k, W, D, z, n, L, .017, .30, ("#7f9f4e", "#6f9044"), 9, seed, DROP, (.0085, 5, tints, 1, "#f2f0ea"), share=.3, nt=1)
    trail(k, W, D * .8, z + .03, n // 2, L * .4, .016, .3, ("#7f9f4e",), 7, seed + 4, DROP, (.0085, 5, tints, 1, "#f2f0ea"), share=.3, nt=1)


def irons(k, W, D, y=0.0):
    """two brackets of flat iron under a box"""
    for x in (-W * .34, W * .34):
        k.box((x, -.003, -.075), (.022, .005, .17), IRON, .001), k.box((x, -D / 2 - y, -.004), (.022, D + 2 * y, .006), IRON, .001)
        k.tube(spline([(x, -.006, -.145), (x, -D * .35, -.115), (x, -D * .80 - y, -.008)], 5), .0045, IRON, 6)


def soil(k, W, D, z):
    k.grid(lambda u, v: np.column_stack([(u - .5) * W, -D / 2 + (v - .5) * D, z + .012 * vnoise(np.column_stack([u * W, v * D, 0 * u]), .05, 4)]), 12, 3, SOIL, solid=True)


def shell(k, W, D, H, m, t=.016, rows=1, t2=.0):
    """four walls and a floor, open above"""
    for i in range(rows):
        h = H / rows
        z = (i + .5) * h
        for y in (-t / 2 - .004, -D + t / 2):
            k.box((0, y, z), (W, t, h - t2), m, .003, (4, 1, 1), grain=0)
        for s in (-1, 1):
            k.box((s * (W - t) / 2, -D / 2, z), (t, D - 2 * t - .002, h - t2), m, .003, grain=1)
    k.box((0, -D / 2, .010), (W - 2 * t, D - 2 * t, .012), m, 0)


@kind("window_garden", 16, {"wall_high": 6, "balcony": 3}, "plants", mount=(3.0, 8), scale=(.97, 1.03), budget=5400, coarse=900, grown=True)
def window_garden(k):
    """cedar, white panels, a hay rack with coir, clay, zinc, black boards, pots on an iron shelf, painted scallops; geraniums, petunias, succulents, herbs, grasses, ferns, cacti, nasturtiums"""
    n, b = k.n, k.n // 2
    k.ops.append(lambda V: np.column_stack([V[:, 0], np.where(V[:, 1] > .02, .02 + (V[:, 1] - .02) * .2, V[:, 1]), V[:, 2]]))      # leaves lean on the pane, none of them grows through it
    g = np.random.default_rng((k.seed, 3))
    W, D, H = [(1.00, .20, .185), (1.06, .21, .200), (.96, .20, .17), (.82, .19, .17), (.92, .18, .165), (1.08, .20, .22), (.92, .17, .13), (.98, .20, .19)][b]
    z = H - .028
    if b == 0:
        m = Mat("wood", ["#a5734a", "#96683f"][n % 2], .8, wear=.3, dirt=.6, var=.12)
        shell(k, W, D, H, m, .018, 2, .004), irons(k, W, D)
        for x in (-W / 2 + .03, W / 2 - .03):
            k.box((x, -D - .006, H / 2), (.034, .012, H + .004), m.but(tint=m.tint * .85), .002, grain=2)
    elif b == 1:
        m = Mat("wood_paint", ["#ece7da", "#dfe3df"][n % 2], .5, wear=.7, dirt=.45)
        shell(k, W, D, H, m, .018)
        for y, h in ((H - .010, .022), (.012, .026)):                                       # mouldings above and below, three panels between
            k.box((0, -D - .008, y), (W + .03, .020, h), m, .006, (4, 1, 1), grain=0)
            for s in (-1, 1):
                k.box((s * (W / 2 + .006), -D / 2, y), (.016, D, h), m, .005, grain=1)
        for i in range(3):
            x, w = (i - 1) * W * .322, W * .27
            for a, c, e, f in ((0, H / 2 + .048, w, .012), (0, H / 2 - .040, w, .012), (-w / 2, H / 2 + .004, .012, .098), (w / 2, H / 2 + .004, .012, .098)):
                k.box((x + a, -D - .005, c), (e, .012, f), m, .003, detail=True)
        for x in (-W * .36, W * .36):                                                       # corbels
            with k.at(x, 0, 0, ry=90):
                p = [(0, 0), (0, -D * .86), (.028, -D * .84), (.045, -D * .62), (.060, -D * .52), (.095, -D * .42), (.125, -D * .20), (.150, -D * .16), (.165, 0)]
                k.prism(p, -.022, .022, m, .003)
    elif b == 2:                                                                            # a basket of iron with a lining of coir
        t = np.linspace(0, 1, 9)
        cy, cz = -D * np.sin(t * math.pi / 2) ** .9, .0 + H * (1 - np.cos(t * math.pi / 2)) ** .95
        coir = Mat("straw", "#6f4f30", .98, wear=0, dirt=.2, cut=False)
        fn = lambda u, v: np.column_stack([(u - .5) * (W - .02), np.interp(v, t, cy) + .012 * (vnoise(np.column_stack([u * W, v * .3, 0 * u]), .05, 7) - .3), np.interp(v, t, cz) + .010 * (vnoise(np.column_stack([u * W, v * .3, 0 * u + 3]), .06, 9) - .3)])  # noqa: E731
        k.grid(fn, 26 if not k.lod else 9, 8 if not k.lod else 4, coir, thick=.012)
        for s in (-1, 1):
            q = np.column_stack([0 * t + s * (W / 2 - .012), cy, cz])
            k.grid(lambda u, v, q=q: np.column_stack([0 * u + q[0, 0], np.interp(u, t, cy) * v, H + (np.interp(u, t, cz) - H) * (.3 + .7 * v)]), 8, 3, coir, thick=.008)
        for i in range(13):
            x = -W / 2 + W * i / 12
            k.tube(np.column_stack([0 * t + x, cy - .010, cz - .004]), .0036, IRON, 5)
        for a, c in ((-D - .010, H - .002), (-D * .93 - .012, H * .55), (-.006, H - .002), (-.006, .0)):
            k.tube([(-W / 2, a, c), (W / 2, a, c)], .0048, IRON, 6)
        for s in (-1, 1):
            k.tube([(s * W / 2, 0, H - .002), (s * W / 2, -D - .010, H - .002)], .0048, IRON, 6)
    elif b == 3:
        m = Mat("terracotta", ["#a8643f", "#b5764f"][n % 2], .92, wear=.35, dirt=.6)
        t = .020
        for y0, y1 in ((-.004, -t), (-D + t, -D)):
            k.grid(lambda u, v, y1=y1: np.column_stack([(u - .5) * (W - .04 * (1 - v)), 0 * u + y1 + (.014 * (1 - v) if y1 < -.1 else 0), v * H]), 8, 4, m, thick=t)
        for s in (-1, 1):
            k.box((s * (W / 2 - t / 2 - .008), -D / 2, H / 2), (t, D - .02, H), m, .004)
        k.box((0, -D / 2, .010), (W - .05, D - .03, .016), m, .002)
        k.box((0, -D - .002, H - .014), (W + .012, .018, .030), m, .006, (4, 1, 1))
        for s in (-1, 1):
            k.box((s * W / 2, -D / 2, H - .014), (.018, D, .030), m, .006)
        for i in range(9):                                                                 # garlands in relief
            x = (i - 4) * W / 9.4
            k.tube([(x + (W / 9.4 - .012) * (a - .5), -D - .002, H * .62 - .030 * math.sin(a * math.pi)) for a in np.linspace(0, 1, 7)], .0042, m, 5, detail=True)
        irons(k, W, D)
    elif b == 4:
        m = Mat("galv", ["#8d9293", "#9aa09f"][n % 2], .42, wear=.35, dirt=.4)
        shell(k, W, D, H, m, .004)
        k.tube([(-W / 2, -.004, H), (-W / 2, -D, H), (W / 2, -D, H), (W / 2, -.004, H)], .0065, m, 7)
        for h in (.30, .36):
            k.tube([(-W / 2, -D - .001, H * h), (W / 2, -D - .001, H * h)], .0035, m, 5)
        for x in (-W * .30, W * .30):                                                       # rings
            k.box((x, -D - .003, H * .74), (.030, .004, .020), m, .001), k.tube(np.column_stack([x + .026 * np.cos(np.linspace(0, TAU, 15)[:-1]), np.full(14, -D - .011), H * .74 - .028 + .026 * np.sin(np.linspace(0, TAU, 15)[:-1])]), .0032, m, 5, closed=True)
        irons(k, W, D)
    elif b == 5:
        m = Mat("paint", ["#26282a", "#3a3f3c"][n % 2], .5, .2, wear=.35, dirt=.45)
        shell(k, W, D, H, m, .012)
        k.box((0, -D / 2, -.012), (W * .86, D * .7, .020), IRON, .002)
        for x in (-W * .4, W * .4):
            k.box((x, -.010, H * .5), (.04, .012, H * .8), IRON, .001)
    elif b == 6:                                                                           # pots on a shelf of iron
        for y in np.linspace(-.012, -D + .006, 6):
            k.box((0, y, .004), (W, .014, .005), IRON, .001)
        k.tube([(-W / 2, -.004, .062), (-W / 2, -D, .062), (W / 2, -D, .062), (W / 2, -.004, .062)], .0045, IRON, 6)
        for x in np.linspace(-W / 2, W / 2, 6):
            k.tube([(x, -D, .003), (x, -D, .062)], .0036, IRON, 5)
        irons(k, W, D)
    else:
        m = Mat("wood_paint", ["#3a8a8c", "#d9a32e"][n % 2], .55, wear=.75, dirt=.45)
        shell(k, W, D, H, m, .016)
        N = 11                                                                             # a scalloped edge before the lower half
        a = np.linspace(math.pi, TAU, 7)
        p = [(-W / 2, H * .55)] + [((i + .5) / N * W - W / 2 + W / N / 2 * math.cos(e), H * .14 + W / N / 2 * .8 * math.sin(e)) for i in range(N) for e in a] + [(W / 2, H * .55)]
        with k.at(0, -D, 0, rx=90):
            k.prism(p, .001, .012, Mat("wood_paint", "#efe6d2", .55, wear=.6, dirt=.4), .002)
        irons(k, W, D)
    X = lambda m, y=-.52, h=0.0: np.column_stack([((np.arange(m) + .5) / m - .5) * (W - .05) + g.normal(0, .012, m), D * y + g.normal(0, .010, m), np.full(m, z + h)])  # noqa: E731
    w, d = W - .04, D - .04
    if b != 6:
        soil(k, w, d, z) if b != 2 else soil(k, W - .03, D - .015, z - .004)
    if n == 0:
        zonals(k, X(6), ("#c4201c", "#d23428"), .10, .16, 5), trail(k, w, D, z, 13, .42, .040, .42, ("#5f8a44", "#7a9f5a", "#4f7a3c"), 13, 21, HEART)
    elif n == 1:
        zonals(k, X(6), ("#e07a9a", "#f0ece6", "#e8a0b4"), .10, .15, 5)
        trail(k, w, D, z, 30, .15, .013, .25, ("#8fa86a",), 8, 22, DROP, (.0070, 4, ("#f4f2ec",), 1, "#e0d890"), nt=1, share=.3)
    elif n == 2:
        petunias(k, X(6), ("#5a3a9a", "#efeaf2", "#7a4ab0")), lobelia(k, w, D, z, ("#4a5ac8", "#5f70d8"))
    elif n == 3:
        petunias(k, X(6, -.45, .02), ("#b8246a", "#c83a80", "#e8b0cc"), H=.13)
        trail(k, w, D, z, 11, .36, .062, .46, ("#b4cf3a", "#a4c234"), 9, 24, HEART)
    elif n == 4:
        petunias(k, X(7), ("#e88aa8", "#e8604a", "#f0a4b8"), per=8)
        trail(k, w, D, z, 20, .40, .030, .30, ("#7f9f56", "#6f9048"), 11, 25, OVAL, (.027, 5, ("#e88aa8", "#e8604a", "#f0b0c0"), 4, "#f0e0a0"))
    elif n == 5:
        petunias(k, X(7), ("#f0a01c", "#e8602a", "#f2cc3a"), per=11, r=.018, eye="#7a3a1c")
        trail(k, w, D, z, 18, .55, .019, .52, ("#b9c8c4", "#a9bab8"), 21, 26, OVAL, curl=.1)
    elif n == 6:
        rosettes(k, X(7, -.52, .028), g.uniform(.065, .095, 7), ("#a9c2b4", "#c9a6a6", "#93a9b8", "#b7c99a"), 16, tip="#c98a8a"), rosettes(k, X(6, -.25, .055), g.uniform(.06, .08, 6), ("#7f8f5a", "#6a3a44"), 14, seed=13)
        mounds(k, X(5, -.8), .05, .035, ("#c9a23c", "#9fb84a"), 40, .020, .42, seed=23)
        trail(k, w, D, z, 26, .45, .0135, .52, ("#9fb87a", "#8fac6e"), 28, 27, OVAL, nt=2, mat=GLOSS, share=.3, curl=-.2)
    elif n == 7:
        C = X(6)
        mounds(k, C[:1], .10, .20, ("#6f8a68", "#5f7c5c"), 170, .035, .06, BAR, 31, up=.9), mounds(k, C[1:2], .10, .12, ("#6fa04a", "#82b056"), 90, .034, .40, OVAL, 32, up=.5, nt=2)
        tufts(k, C[2:3], .24, ("#7fa060", "#6c9152"), 34, .013, .35, .30, 33), mounds(k, C[3:4], .10, .15, ("#9fb29a", "#b0c0a8"), 80, .045, .24, OVAL, 34, up=.7, nt=2)
        mounds(k, C[4:5], .10, .13, ("#4f8a3c", "#5f9a46"), 130, .024, .42, OVAL, 35, up=.5), mounds(k, C[5:], .09, .09, ("#7a9a62", "#93ac78"), 150, .014, .30, DROP, 36)
        trail(k, w * .9, D, z, 14, .30, .022, .07, ("#6f8a68", "#5f7c5c"), 26, 28, BAR, (.007, 5, ("#a8b4e0",), 9, None), nt=1, share=.3)
    elif n == 8:
        tufts(k, X(5, -.35), .30, ("#a9b88c", "#c2b478"), 50, .010, .55, .60, 41, "#d9c78c")
        mounds(k, X(5, -.65), .09, .10, ("#7fa04e", "#8fae5c"), 60, .045, .14, DROP, 42, up=.7), flowers(k, X(6, -.7), .09, .25, 8, .026, 10, ("#f4f1ea",), "#e8b830", seed=43, lean=.9)
        trail(k, w, D, z, 14, .22, .020, .30, ("#a9b8a0",), 10, 44, OVAL)
    elif n == 9:
        C = X(6, -.45)
        mounds(k, C, .085, .13, ("#a9b79a", "#93a586", "#b9c3a8"), 60, .060, .085, DROP, 45, up=1.0, low=.0)
        m = len(C) * 15
        a, s = g.uniform(0, TAU, m), np.sqrt(g.uniform(0, 1, m))
        q = np.column_stack([np.cos(a) * s * .45, np.sin(a) * s * .45 - .1, np.ones(m)])
        B, L = np.repeat(C + [0, 0, .08], 15, 0) + q * [.08, .08, 0], g.uniform(.14, .22, m)
        fol(k, B, q, L, .007, ("#9aa87e",), curl=.03, shape=BAR, nt=1, share=.4, seed=61)
        for j in range(2):
            fol(k, B + unit(q) * (L[:, None] - .010), q + g.normal(0, .08, (m, 3)), .050, .13, ("#8a74c4", "#7560b4", "#a08ad2"), curl=0, fold=.8, shape=OVAL, nt=2, share=.6, seed=62 + j)
        lobelia(k, w, D, z, ("#5a6ad0", "#8a9ae8", "#efeef6"), 24, .15)
    elif n in (10, 11):
        a = np.arange(9) * 2.39996
        q = np.linspace(0, 1, 6)
        for i, p in enumerate(X(5) if n == 10 else X(3, -.45)[::2]):                                  # fronds
            for j in range(9 if not k.lod else 5):
                L, e = g.uniform(.20, .32), a[j] + g.uniform(-.3, .3)
                o = np.array([math.cos(e), math.sin(e) * .75 - .12, 0])
                R = p + o * (L * .85 * q)[:, None] + [0, 0, 1] * (L * np.sin(q * 2.5) * .60)[:, None]
                s = np.linspace(.12, .98, 10 if not k.lod else 5)
                Q = np.column_stack([np.interp(s, q, R[:, c]) for c in range(3)])
                T = unit(np.gradient(Q, axis=0))
                S = unit(np.cross(T, (0, 0, 1)))
                for t in (-1, 1):
                    fol(k, Q, S * t + T * .45, L * .20 * np.sin(np.clip(s + .1, 0, 1) * math.pi) ** .6 + .006, .24, ("#7fa84a", "#6a963e", "#8fb656"), curl=.2, shape=DROP, nt=1, share=1, seed=i * 20 + j * 2 + (t > 0))
        if n == 10:
            trail(k, w, D, z, 16, .50, .036, .42, ("#c9d0a4", "#8fa86a", "#dfe0c0"), 14, 52, HEART)
        else:
            C = X(5)
            mounds(k, C, .11, .14, ("#6a3a30", "#7f4a38", "#5f6a34"), 60, .058, .46, OVAL, 53, up=.5, nt=2, mat=GLOSS)
            m = 60
            d_ = ball(m, .0, g)
            blooms(k, np.repeat(C, 12, 0) + d_ * [.11, .11, .15] + [0, -.012, .015], d_ + [0, -.6, .2], .0165, 4, ("#f0c8cc", "#e88a94", "#f4eee8"), cup=.25, wide=1.0, eye="#e8c040", seed=54, share=.55)
            trail(k, w, D, z, 12, .30, .030, .40, ("#8a9f5a", "#6f7f42"), 11, 55, HEART)
    elif b == 6:
        for i in range(4):
            x, r, h = (i - 1.5) * W * .245 + g.normal(0, .008), .074 + .006 * (i % 2), .128 + .012 * ((i * 7 + n) % 3)
            with k.at(x, -D / 2, .007):
                k.lathe(fillet([(0, .0), (r * .70, 0), (r * .93, h - .028), (r * 1.04, h - .027), (r * 1.06, h), (r * .95, h), (r * .92, h - .02), (0, h - .02)], .002), Mat("terracotta", lin("#a8643f") * g.uniform(.75, 1.25), .92, wear=.35, dirt=.65), 20)
                k.lathe([(0, h - .017), (r * .92, h - .018)], SOIL, 14)
            p = np.array([[x, -D / 2, h - .012]])
            if n == 12:
                zonals(k, p, ([["#c4201c"], ["#f0ece6"], ["#e88a74"], ["#d8487a"]][i]), .095, .16, 5, 70 + i * 40)
            elif i == 0:                                                                    # a column with ribs
                with k.at(x, -D / 2, h - .02):
                    t = np.linspace(0, math.pi / 2, 5)
                    k.lathe([(.026, 0), (.031, .08), (.030, .16)] + [(.030 * math.cos(e), .16 + .030 * math.sin(e)) for e in t[1:]], Mat("leaf", "#4f7a4a", .7, wear=0, dirt=.1, cut=False), 12)
                    a = np.arange(9) / 9 * TAU
                    P = np.array([(.032 * math.cos(e), .032 * math.sin(e), h_) for e in a for h_ in np.linspace(.02, .17, 8)])
                    fol(k, P, P * [1, 1, 0] + [0, 0, .006], .012, .06, ("#e8dcb8",), curl=0, shape=BAR, nt=1, share=.25, seed=71)
            elif i == 1:
                rosettes(k, p + [0, 0, .015], .11, ("#8fa58a",), 22, .22, 72, tip="#a8705a")
            elif i == 2:                                                                    # jade
                for j in range(5):
                    a = j * 2.4
                    k.tube([p[0], p[0] + [math.cos(a) * .035, math.sin(a) * .035, .07], p[0] + [math.cos(a) * .06, math.sin(a) * .06, .13]], [.007, .005, .003], Mat("wood", "#7a6a4a", .9, wear=0), 5)
                d_ = ball(80, .0, g)
                fol(k, p + d_ * [.085, .085, .085] + [0, 0, .085], d_ + [0, 0, .5], .034, .55, ("#5f8a4a", "#6f9a54", "#87a85e"), curl=-.1, shape=SPOON, nt=2, share=.4, mat=GLOSS, seed=73, tip="#a85a44")
            else:
                d_ = ball(90, .1, g)
                fol(k, p + d_ * .012, d_ + [0, 0, .4], .13, .045, ("#7f9a7a", "#8fa886"), curl=.12, fold=.5, shape=DROP, nt=1, share=.35, mat=GLOSS, seed=74, tip="#c9b48a")
    elif n == 14:
        m = 120
        q = g.uniform(-.5, .5, (m, 2)) * [w * 1.05, D * 1.05] - [0, D / 2 + .012]
        h = g.uniform(.05, .17, m)
        N = np.column_stack([g.normal(0, .35, m), g.normal(-.45, .35, m), np.ones(m)])
        blooms(k, np.column_stack([q, z + h]), N, .029, 7, ("#8fb45a", "#7da34a", "#9cc066"), cup=-.10, wide=1.05, seed=3, share=.45, fine=False)
        fol(k, np.column_stack([q, z + 0 * h]), np.column_stack([0 * h, 0 * h, h]) + .001, h, .010, ("#a9b86a",), curl=0, shape=BAR, nt=1, share=.2, seed=4)
        blooms(k, np.column_stack([q, z + h + .03])[::7], N[::7] + [0, -.6, 0], .024, 5, ("#f07a1c", "#e8481c", "#f2b02a"), cup=.55, wide=.95, eye="#8a2a10", seed=5, share=.7)
        s = np.linspace(.05, 1, 9)                                                          # shoots that hang down with the same round leaves
        for i in range(11):
            x, L = (i - 5) * w / 11 + g.normal(0, .02), g.uniform(.14, .42)
            Q = np.column_stack([x + g.normal(0, .05) * s, -D - .02 - .03 * np.sin(s * 3), z + .02 - L * s])
            k.tube(Q, .0016, Mat("straw", "#a9b86a", .8, wear=0, dirt=0), 3, detail=True)
            blooms(k, Q + g.normal(0, .016, Q.shape) + [0, -.02, 0], np.column_stack([g.normal(0, .4, 9), -np.ones(9), g.uniform(.2, .8, 9)]), .027, 7, ("#8fb45a", "#7da34a", "#9cc066"), cup=-.10, wide=1.05, seed=100 + i, share=.5, fine=False)
            blooms(k, Q[3::4] + [0, -.045, .01], np.tile([0, -1, .3], (len(Q[3::4]), 1)), .023, 5, ("#f07a1c", "#f2b02a"), cup=.55, wide=.95, eye="#8a2a10", seed=140 + i, share=.8)
    else:
        C = X(6, -.42)
        mounds(k, C, .085, .12, ("#5f8a3c", "#6f9a48"), 60, .046, .10, DROP, 56, up=.6)
        d_ = ball(42, .25, g)
        for j, t in enumerate(("#f08a1c", "#f2b82a")):                                      # marigolds: rows of petals one upon the other
            for f, e in ((1, .22), (.72, .5), (.45, .9)):
                blooms(k, (np.repeat(C, 7, 0) + d_ * [.085, .085, .125] + [0, -.01, .02])[j::2] + [0, 0, .004 * (1 - f)], d_[j::2] + [0, -.3, .5], .022 * f, 9, (t,), cup=e, wide=1.1, seed=57 + j, share=.6 if f == 1 else .01)
        V = X(9, -.86)
        mounds(k, V, .055, .045, ("#6f9a48",), 26, .026, .34, OVAL, 58)
        blooms(k, np.repeat(V, 4, 0) + g.normal(0, .028, (36, 3)) * [1, .6, .5] + [0, -.02, .05], np.column_stack([g.normal(0, .3, 36), -np.ones(36), .5 + 0 * g.random(36)]), .0165, 5, ("#5a3a9a", "#f0d84a", "#efeaf4"), cup=.12, wide=1.2, eye="#3a1f5a", seed=59, share=.6)
        trail(k, w, D, z, 26, .16, .013, .25, ("#8fa86a",), 8, 60, DROP, (.0070, 4, ("#f4f2ec",), 1, "#e0d890"), nt=1, share=.3)


# ------------------------------------------------------------------ what a house says beside its door and its garage
FIT = {"wall_door": 6, "alley": 1}
ENAMEL = lambda c: Mat("ceramic", c, .28, wear=.25, dirt=.4)  # noqa: E731


def plate(k, w, h, m, lines, rim=None, r=.012, shape=None, screws="#8d9190", bend=.0, t=.0025):
    """a small sign on the wall, its middle at the origin. lines: (words, font, height of a capital, ink, z, how wide at most)"""
    g = np.random.default_rng((k.seed, 5))
    with k.at(0, -bend, 0, rx=math.degrees(bend * 1.2 / h), ry=g.normal(0, 1.1)):               # one that hangs by its upper edge stands off the wall below
        with k.at(0, 0, 0, rx=90):
            p = shape if shape is not None else _round(w, h, r)
            k.prism(p, 0, t, m, .0006)
            if rim:
                i = .0065
                k.prism(_round(w - i * 2, h - i * 2, max(.002, r - i)) if shape is None else [(x * (1 - 2 * i / w), y * (1 - 2 * i / h)) for x, y in shape], t, t + .0004, Mat("paint", rim, .4, wear=.3, dirt=.3), 0,
                        holes=[_round(w - i * 2 - .008, h - i * 2 - .008, max(.002, r - i - .004)) if shape is None else [(x * (1 - 2 * (i + .004) / w), y * (1 - 2 * (i + .004) / h)) for x, y in shape]])
        for a, font, s, c, z, q in lines:
            with k.at(0, -t - .0004, z, rx=90):
                k.letters(a, font, s, .0004, Mat("paint", c, .45, wear=.25, dirt=.2), width=w * q)
    if screws:
        for x in (-1, 1):
            for z in (-1, 1) if h > .16 else (0,):
                with k.at(x * (w / 2 - .011), -t - bend, z * (h / 2 - .011), rx=90):
                    k.lathe([(0, .0022), (.0028, .0020), (.0040, .0004), (.0040, -.003)], Mat("steel", screws, .4, wear=.4, dirt=.5), 9, detail=True)


def _round(w, h, r, n=4):
    a = np.linspace(0, math.pi / 2, n + 1)
    return [(sx * (w / 2 - r) + r * math.cos(e + o), sz * (h / 2 - r) + r * math.sin(e + o)) for (sx, sz), o in zip(((1, 1), (-1, 1), (-1, -1), (1, -1)), (0, math.pi / 2, math.pi, 1.5 * math.pi)) for e in a]


def paint_on(k, P, c, t=.0036, holes=()):
    """a flat shape on a sign: points (x, z)"""
    a = np.array(P)
    if np.sum(a[:, 0] * np.roll(a[:, 1], -1) - a[:, 1] * np.roll(a[:, 0], -1)) < 0:
        P = P[::-1]
    with k.at(rx=90):
        k.prism(P, t, t + .0004, Mat("paint", c, .45, wear=.25, dirt=.2), 0, holes=holes)


def ring_(r, n=20, x=0.0, z=0.0, f=1.0, o=0.0):
    return [(x + r * math.cos(a + o), z + r * f * math.sin(a + o)) for a in np.arange(n) / n * TAU]


@kind("door_sign", 20, FIT, "sign", mount=(1.35, 1.75), scale=(.95, 1.05), budget=3000, coarse=260)
def door_sign(k):
    """enamel, brass, slate, wood and paper beside front doors: no menus, the bell is broken, the cat is in charge"""
    n = k.n
    B, M, H, R, D, G, O, P = "BarlowCondensed-Bold", "BarlowCondensed-Medium", "GochiHand", "CaveatBrush", "DMSerifDisplay", "PermanentMarker", "Oswald", "PlayfairDisplay"
    if n == 0:
        plate(k, .20, .125, ENAMEL("#efece2"), [("NO SOLICITING", B, .021, "#1f3f7a", .016, .82), ("thank you", D, .013, "#1f3f7a", -.022, .5)], "#1f3f7a")
    elif n == 1:
        plate(k, .17, .085, Mat("steel", "#b08d4a", .32, wear=.5, dirt=.5), [("DELIVERIES", D, .013, "#3a2c14", .012, .8), ("ring twice", D, .0105, "#3a2c14", -.014, .6)], r=.004, screws="#b08d4a", bend=.0008)
    elif n == 2:
        plate(k, .19, .16, Mat("wood", "#a98254", .8, wear=.3, dirt=.45), [("please take", R, .021, "#f2ead6", .042, .84), ("off your", R, .021, "#f2ead6", .004, .6), ("shoes", R, .029, "#f2ead6", -.040, .6)], r=.010, t=.010, bend=.0005)
    elif n == 3:
        plate(k, .22, .15, ENAMEL("#17191c"), [("BEWARE", B, .026, "#f0ece0", -.022, .80), ("of the cat", D, .015, "#f0ece0", -.052, .6)], "#f0ece0")
        paint_on(k, [(-.040, .012), (-.040, .030), (-.030, .044), (-.012, .046), (.004, .040), (.012, .050), (.014, .062), (.022, .054), (.031, .056), (.036, .063), (.040, .050), (.038, .040), (.030, .034), (.027, .012), (.021, .012), (.019, .026), (-.018, .026), (-.022, .012)], "#f0ece0")
        k.tube([(-.040, -.0042, .034), (-.052, -.0042, .042), (-.056, -.0042, .058), (-.050, -.0042, .066)], .0022, Mat("paint", "#f0ece0", .45), 5)
    elif n == 4:
        plate(k, .24, .16, Mat("paint", "#e8b820", .45, wear=.6, dirt=.45), [("DOG IN YARD", B, .029, "#17181a", -.040, .86)], "#17181a")
        for x, z, r in ((0, .012, .021), (-.026, .034, .0088), (-.010, .046, .0095), (.010, .046, .0095), (.026, .034, .0088)):
            paint_on(k, ring_(r, 14, x, z, .9 if r > .02 else 1.25), "#17181a")
    elif n == 5:
        plate(k, .216, .14, Mat("paper", "#f0ede2", .8, wear=0, dirt=.25), [("BELL BROKEN", G, .017, "#1c1c22", .030, .82), ("please knock", G, .014, "#1c1c22", -.004, .74), ("loudly!", H, .015, "#b0281c", -.038, .4)], r=.002, screws=None, bend=.006, t=.0006)
        for x in (-1, 1):
            with k.at(x * .100, -.0085, .066, ry=x * 40):
                k.box((0, 0, 0), (.050, .0006, .017), Mat("plastic", "#3a6aa8", .5, wear=.1), 0)
    elif n == 6:
        plate(k, .23, .12, Mat("concrete", "#3f4548", .75, wear=.3, dirt=.35), [("welcome", R, .040, "#efeadd", 0, .8)], r=.003, t=.008, bend=.0005)
        k.tube([(-.085, -.004, .058), (0, -.006, .120), (.085, -.004, .058)], .0016, Mat("straw", "#8a7350", .95), 5)
    elif n == 7:
        plate(k, .18, .18, Mat("plastic", "#efede6", .4, wear=.3, dirt=.45), [("NO MENUS", B, .024, "#c42a1e", .050, .84), ("NO FLYERS", B, .024, "#c42a1e", .010, .84), ("no exceptions", M, .014, "#26282c", -.030, .72), ("coupons are ok", H, .012, "#26282c", -.060, .74)], "#c42a1e", r=.018)
    elif n == 8:
        plate(k, .28, .09, Mat("wood_grey", "#8f7f69", .9, wear=.3, dirt=.5), [("upstairs flat", H, .024, "#1f2420", .010, .72)], r=.006, t=.014)
        paint_on(k, [(-.05, -.030), (.045, -.030), (.045, -.036), (.062, -.027), (.045, -.018), (.045, -.024), (-.05, -.024)], "#1f2420", .0152)
    elif n == 9:
        plate(k, .22, .14, ENAMEL("#24457a"), [("PACKAGES", B, .026, "#f2efe6", .034, .82), ("side door", M, .018, "#f2efe6", -.002, .6)], "#f2efe6")
        paint_on(k, [(.06, -.036), (-.035, -.036), (-.035, -.026), (-.064, -.041), (-.035, -.056), (-.035, -.046), (.06, -.046)], "#f2efe6")
    elif n == 10:
        plate(k, .22, .12, ENAMEL("#1f4f3a"), [("GARDEN", P, .024, "#efe6c8", .018, .8), ("ENTRANCE", P, .016, "#efe6c8", -.026, .7)], "#efe6c8", r=.020)
    elif n == 11:
        plate(k, .20, .15, Mat("paper", "#cfe0ea", .8, wear=0, dirt=.2), [("baby sleeping", H, .019, "#26407a", .036, .84), ("do NOT ring", G, .018, "#c4342a", 0, .8), ("we will see you", H, .012, "#26407a", -.036, .66)], r=.002, screws=None, bend=.005, t=.0006)
        for x in (-1, 1):
            k.box((x * .088, -.008, .064), (.040, .0006, .014), Mat("plastic", "#e8dfb8", .5, wear=0), 0)
    elif n == 12:
        plate(k, .26, .08, Mat("paint", "#2b2d2f", .5, wear=.7, dirt=.4), [("POST NO BILLS", O, .026, "#e8e4d6", 0, .86)], r=.004)
    elif n == 13:
        plate(k, .22, .17, Mat("wood_paint", "#dfe6e2", .6, wear=.8, dirt=.5), [("CLOSE", B, .032, "#1f5a58", .046, .7), ("THE GATE", B, .024, "#1f5a58", .002, .8), ("the dog is faster than you", H, .012, "#8a3a2a", -.048, .88)], r=.004, t=.009)
    elif n == 14:
        plate(k, .16, .16, ENAMEL("#1f3568"), [("UNITS", M, .018, "#f2efe6", .036, .7), ("1 - 4", B, .046, "#f2efe6", -.020, .76)], "#f2efe6")
    elif n == 15:
        plate(k, .21, .13, Mat("rust", "#4f8a78", .75, .2, wear=.2, dirt=.4), [("BUILT", D, .014, "#1d3a30", .034, .4), ("1907", D, .038, "#1d3a30", -.012, .66)], r=.004, shape=ring_(.105, 28, f=.64), screws=None, bend=.0006, t=.006)
    elif n == 16:
        plate(k, .30, .075, Mat("paint", "#e8b820", .45, wear=.6, dirt=.4), [("MIND YOUR HEAD", B, .030, "#17181a", 0, .84)], r=.003)
    elif n == 17:
        plate(k, .20, .20, Mat("wood_paint", "#e8a0ac", .6, wear=.6, dirt=.4), [("a quiet", R, .023, "#4a1f3a", .056, .6), ("knitting", R, .030, "#4a1f3a", .012, .8), ("house", R, .023, "#4a1f3a", -.036, .5)], r=.030, t=.008)
        k.tube(np.column_stack([np.linspace(-.05, .05, 13), np.full(13, -.0095), -.072 + .008 * np.sin(np.linspace(0, 6 * math.pi, 13))]), .0020, Mat("fleece", "#c42a5a", .95), 5)
    elif n == 18:
        plate(k, .22, .17, Mat("paint", "#f0ede2", .5, wear=.4, dirt=.35), [("EVERYONE", B, .026, "#1c1c22", -.026, .84), ("welcome", R, .023, "#1c1c22", -.060, .6)], r=.010)
        for i, c in enumerate(("#d8342a", "#f08a24", "#f0cc3a", "#3f9a4a", "#2f6fb8", "#7a4aa0")):
            paint_on(k, [(-.095, .070 - i * .0125), (-.095, .0578 - i * .0125), (.095, .0578 - i * .0125), (.095, .070 - i * .0125)], c)
    else:
        plate(k, .22, .15, Mat("paint", "#dfe9ee", .5, wear=.5, dirt=.4), [("POWERED BY", M, .015, "#2a4f6a", -.002, .7), ("FOG", B, .034, "#2a4f6a", -.036, .5)], "#2a4f6a", r=.014)
        for x, z, r in ((-.030, .036, .016), (-.008, .044, .020), (.018, .038, .017), (.036, .033, .012)):
            paint_on(k, ring_(r, 16, x, z), "#8fb0c4", .0032 + r * .05)
        paint_on(k, [(-.044, .020), (.046, .020), (.046, .031), (-.044, .031)], "#8fb0c4")


@kind("garage_sign", 16, {"wall_door": 1, "driveway": 6}, "sign", mount=(1.45, 1.85), scale=(.95, 1.05), budget=3000, coarse=260)
def garage_sign(k):
    """a driveway is in use, day and night: tin, enamel, boards painted by hand, an old number plate"""
    n = k.n
    B, M, H, R, D, G, O = "BarlowCondensed-Bold", "BarlowCondensed-Medium", "GochiHand", "CaveatBrush", "DMSerifDisplay", "PermanentMarker", "Oswald"
    W, K, E = "#efece2", "#17181a", "#c42a1e"
    tin = lambda c, w=.6, d=.45: Mat("paint", c, .42, wear=w, dirt=d)  # noqa: E731
    if n == 0:
        plate(k, .30, .22, tin(W), [("NO", B, .044, E, .062, .3), ("PARKING", B, .044, E, .006, .86), ("driveway in use", M, .021, K, -.056, .8)], E, bend=.006)
    elif n == 1:
        plate(k, .34, .20, tin(E), [("DO NOT BLOCK", B, .036, W, .046, .86), ("DRIVEWAY", B, .044, W, -.012, .8), ("day or night", M, .020, W, -.064, .5)], W, bend=.005)
    elif n == 2:
        plate(k, .26, .26, tin("#e8b820"), [("KEEP", O, .050, K, .062, .66), ("CLEAR", O, .050, K, -.008, .76), ("24 HOURS", M, .026, K, -.076, .6)], K, bend=.004)
    elif n == 3:
        plate(k, .36, .27, Mat("wood", "#b08a5c", .8, wear=.3, dirt=.5), [("please don't", H, .033, "#23382f", .082, .8), ("park here", H, .040, "#23382f", .022, .76), ("our car is small", H, .021, "#8a2f22", -.040, .7), ("but it does move", H, .021, "#8a2f22", -.082, .72)], r=.004, t=.012, bend=.0008)
    elif n == 4:
        plate(k, .30, .13, ENAMEL("#22407c"), [("GARAGE IN USE", B, .038, "#f2efe6", 0, .84)], "#f2efe6", r=.016)
    elif n == 5:                                                                           # the round one with a bar across a car
        plate(k, .26, .30, tin(W), [("DRIVEWAY", B, .030, K, -.116, .8)], None)
        paint_on(k, ring_(.088, 34, 0, .040), E, .0030, holes=[ring_(.070, 30, 0, .040)])
        paint_on(k, [(-.050, .020), (-.050, .038), (-.034, .042), (-.022, .062), (.020, .062), (.034, .042), (.050, .038), (.050, .020)], K, .0030)
        for x in (-.028, .028):
            paint_on(k, ring_(.0095, 12, x, .018), K, .0034)
        with k.at(0, 0, .040, ry=45):
            paint_on(k, [(-.076, -.0075), (.076, -.0075), (.076, .0075), (-.076, .0075)], E, .0040)
    elif n == 6:
        plate(k, .30, .20, Mat("rust", "#7a4a30", .85, .3, wear=.3, dirt=.6), [("NO", B, .050, "#d9cdb4", .042, .36), ("PARKING", B, .050, "#d9cdb4", -.036, .84)], r=.006, screws="#5a4636", bend=.009)
    elif n == 7:
        plate(k, .30, .26, tin(W), [("TOW AWAY", B, .044, E, -.028, .84), ("any time", M, .026, E, -.088, .5)], E)
        paint_on(k, [(-.075, .040), (-.075, .058), (-.045, .058), (-.045, .082), (-.022, .082), (-.010, .060), (.022, .060), (.066, .092), (.071, .085), (.036, .050), (.036, .040)], E)
        for x in (-.052, .012):
            paint_on(k, ring_(.0125, 14, x, .038), E, .0038)
    elif n == 8:
        plate(k, .28, .12, tin("#1f2123", .4), [("PRIVATE GARAGE", D, .028, "#d9c99a", 0, .84)], "#d9c99a", r=.004)
    elif n == 9:
        plate(k, .30, .22, Mat("wood_paint", "#e88aa0", .6, wear=.35, dirt=.45), [("ACTIVE", G, .038, "#26203a", .062, .7), ("DRIVEWAY", G, .038, "#26203a", .006, .84), ("yes, even right now", H, .020, "#26203a", -.060, .8)], r=.004, t=.010, bend=.0008)
    elif n == 10:
        plate(k, .28, .28, tin("#e8e4d6", .8, .6), [("NO PARKING", B, .035, "#1f3a78", .080, .86), ("not even", R, .036, E, .020, .7), ("for a", R, .030, E, -.030, .4), ("minute", R, .036, E, -.080, .66)], "#1f3a78", bend=.007)
    elif n == 11:
        plate(k, .34, .15, tin("#e8b820"), [("CAUTION", B, .040, K, .026, .6), ("cars backing out", M, .024, K, -.036, .8)], K, bend=.003)
    elif n == 12:
        plate(k, .30, .20, tin("#2a5a44"), [("BIKES & KIDS", B, .032, "#f0ead6", .044, .84), ("COMING OUT", B, .032, "#f0ead6", -.002, .84), ("slowly, but still", H, .020, "#e8c84a", -.056, .76)], "#f0ead6", bend=.003)
    elif n == 13:                                                                          # an old number plate, pressed
        plate(k, .305, .152, tin("#24407a", .8, .6), [], None, r=.010, screws="#7a5a44")
        with k.at(0, -.0045, .000, rx=90):
            k.letters("DNT BLOK", "ShareTechMono", .062, .0045, tin("#e8b83a", .7), width=.262)
        words = [("GARAGE", B, .016, "#e8b83a", .058, .4), ("DAY AND NIGHT", M, .012, "#e8b83a", -.060, .5)]
        for a, f, s, c, z, q in words:
            with k.at(0, -.0052, z, rx=90):
                k.letters(a, f, s, .0004, tin(c, .5), width=.305 * q)
    elif n == 14:
        plate(k, .22, .30, tin(W), [("P", B, .110, "#c9c5ba", .052, .5), ("NOT HERE", B, .032, E, -.060, .84), ("the one next door", M, .015, K, -.100, .7), ("isn't one either", M, .015, K, -.122, .66)], K, bend=.004)
    else:
        plate(k, .40, .10, Mat("wood_grey", "#8f7f69", .9, wear=.4, dirt=.5), [("no parking please", R, .034, "#e8e2d0", .002, .86)], r=.004, t=.014, bend=.0008)
