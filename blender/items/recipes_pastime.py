"""What the people of a residential block leave and use on the pavement: fruit from the yard for whoever wants it, a cupboard with eggs and a tin for the money, plants to swap, a table for a birthday, a game of
dominoes on crates, a bicycle upside down, a new slab of concrete behind its tape, a sleeve somebody knitted for a post. Where they stand: pipeline/items_stories.py."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise, vnoise3
from itemparts import book, bottle, can, carton, lump, note, paper_cup, pot, screw, wheel
from recipes_doorstep import BAR, DROP
from recipes_flora import GLOSS, LEAF, blooms, fol
from recipes_goods import words
from recipes_litter import LANCE, OVAL

PINE, OLD = Mat("wood", "#c9a878", .8, wear=.25, dirt=.4, var=.08), Mat("wood_grey", "#8d7d68", .92, wear=.3, dirt=.7, var=.1)
STEEL, DARK = Mat("steel", "#a9acad", .35, wear=.3, dirt=.3), Mat("paint", "#1f2224", .45, wear=.5, dirt=.4)
CARD = "#b8935f #c4a06a #a98455 #bf9a66".split()
SKIN = dict(wear=0, dirt=.05, dust=0)


def paint(c, **kw):
    return Mat("wood_paint", c, .55, **{**dict(wear=.45, dirt=.4), **kw})


def cloth(c, r=.92, **kw):
    return Mat("fleece", c, r, **{**dict(wear=0, dirt=.12), **kw})


def rng(k, i=0):
    return np.random.default_rng((k.seed, 500 + i))


def egg(k, c, r, h, m, rx=0, ry=0, rz=0, seg=10, pear=0.0):
    """a round fruit: r thick, h high"""
    t = np.linspace(-math.pi / 2, math.pi / 2, 7 if not k.lod else 5)
    p = np.column_stack([r * np.cos(t) * (1 - pear * np.sin(t)), h / 2 * np.sin(t)])
    with k.at(*c, rx, ry, rz):
        k.lathe(p, m, seg, least=5, sharp=100)


def sign(k, text, w, h, m, fonts="GochiHand", inks=("#1b1b1d",), size=None, share=None, t=.003):
    """a board that stands at the frame's origin, its writing to the front; one line of text each"""
    k.box((0, 0, h / 2), (w, t, h), m, 0)
    n = len(text)
    s = size or [h * .72 / n] * n
    s = [q * min(1, .90 * h / (1.24 * sum(s))) for q in s]
    z = h * .5 + sum(s) * .62
    for i, a in enumerate(text):
        z -= s[i] * .62
        words(k, a, fonts if isinstance(fonts, str) else fonts[i % len(fonts)], s[i] * .72, inks[i % len(inks)], 0, -t / 2 - .0012, z, w * ((share or [.88] * n)[i]), deep=.0005)
        z -= s[i] * .62


def crate(k, w, d, h, m, rows=3, t=.010, floor=True):
    """an open crate of slats on the ground, w along x"""
    g = rng(k, 1)
    for i in range(rows):
        z = (i + .5) * h / rows
        for s in (-1, 1):
            q = m.but(tint=m.tint * g.uniform(.85, 1.12))
            k.box((0, s * (d / 2 - t / 2), z), (w, t, h / rows - .012), q, .001, grain=0), k.box((s * (w / 2 - t / 2), 0, z), (t, d - 2 * t, h / rows - .012), q, .001, grain=1)
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * (w / 2 - t - .012), y * (d / 2 - t - .012), h / 2), (.024, .024, h), m, .001, grain=2)
    if floor:
        k.box((0, 0, .012), (w - .01, d - .01, .010), m, 0, grain=0)


def turned(k, c, size, mat, bev=.0, rot=0.0, **kw):
    """a box that is turned round its own middle"""
    with k.at(*c, rz=rot):
        k.box((0, 0, 0), size, mat, bev, **kw)


def legs(k, w, d, h, m, r=.012, splay=.0):
    for x in (-1, 1):
        for y in (-1, 1):
            k.tube([(x * (w / 2 + splay), y * (d / 2 + splay), 0), (x * w / 2, y * d / 2, h)], r, m, 7)


# ------------------------------------------------------------------ given away, swapped, sold on trust
def lemon(k, c, g, tint="#e8c42c"):
    q = lin(tint) * g.uniform(.85, 1.1)
    t = np.linspace(-math.pi / 2, math.pi / 2, 8 if not k.lod else 5)
    with k.at(*c, g.uniform(50, 130), 0, g.uniform(0, 360)):
        k.lathe(np.column_stack([.030 * np.cos(t) + (.0) * t, .043 * np.sin(t) + .006 * np.sin(t) ** 7]), Mat("ceramic", q, .42, **SKIN), 9, least=5, sharp=100)


def heap(k, W, D, z, r, n, g, put, dome=.05):
    """n round things of radius r in W x D, the later ones on top of the earlier"""
    P = []
    for i in range(n * 6):
        x, y = g.uniform(-W / 2 + r, W / 2 - r), g.uniform(-D / 2 + r, D / 2 - r)
        h = z + r
        for a, b, c in P:
            q = (2 * r) ** 2 - (a - x) ** 2 - (b - y) ** 2
            if q > 0:
                h = max(h, c + math.sqrt(q) * .82)
        if h > z + r + dome * (1.6 - (2 * x / W) ** 2 - (2 * y / D) ** 2) + r * .4:
            continue
        P.append((x, y, h))
        put((x, y, h))
        if len(P) >= n:
            break


@kind("free_fruit", 7, {}, "give", budget=7000, coarse=500)
def free_fruit(k):
    """what the garden has given too much of, with a word on a card: lemons, plums, marrows, avocados, persimmons, apples, herbs in jars"""
    n, g = k.n, rng(k)
    w, d, h = k.each([(.50, .34, .22), (.40, .30, .16), (.56, .38, .20), (.42, .30, .18), (.46, .34, .20), (.52, .36, .24), (.48, .32, .16)])
    if n in (0, 2, 5):
        crate(k, w, d, h, k.each([PINE, PINE, OLD, PINE, PINE, paint("#6f8f7a"), PINE]), 3 if h > .19 else 2)
        z = h - .09
        k.box((0, 0, z - .01), (w - .03, d - .03, .012), Mat("paper", "#cdbd9c", .9, wear=0), 0)
    elif n in (1, 4):                                                                      # a basket, a carton
        if n == 1:
            m = Mat("wicker", "#a9814e", .85, wear=.2, dirt=.3)
            k.lathe(fillet([(0, .01), (.14, .01), (.145, 0), (.19, h), (.18, h + .004), (.140, .02), (0, .02)], .004), m, 24, sy=.76)
            k.tube([(.188 * math.cos(a), .143 * math.sin(a), h + .004) for a in np.linspace(0, TAU, 21)[:-1]], .009, m, 7, closed=True)
        else:
            carton(k, w, d, h, Mat("cardboard", CARD[n % 4], .85, wear=.5, dirt=.3, var=.07), "open", .008)
        z = h - .08
        k.box((0, 0, z - .01), (w * .72, d * .66, .008), Mat("paper", "#cdbd9c", .9, wear=0), 0)
    elif n == 3:                                                                           # a colander of enamel on a stool
        for x in (-.12, .12):
            k.box((x, 0, .20), (.022, .24, .40), paint("#c9d0c4"), .002, grain=2)
        k.box((0, 0, .41), (.34, .28, .022), paint("#c9d0c4"), .003, grain=0), k.box((0, 0, .16), (.24, .05, .02), paint("#c9d0c4"), .002, grain=0)
        k.lathe(fillet([(0, .424), (.07, .424), (.15, .53), (.158, .532), (.148, .528), (.066, .430), (0, .430)], .004), Mat("ceramic", "#e8e6de", .2, wear=.3, dirt=.2), 26)
        z = .44
    put = [lambda c: lemon(k, c, g),
           lambda c: egg(k, c, .019, .043, Mat("ceramic", lin("#4a2440") * g.uniform(.7, 1.5), .4, **SKIN), g.uniform(0, 90), 0, g.uniform(0, 360)),
           None,
           lambda c: egg(k, c, .032, .088, Mat("leather", lin("#2e3a20") * g.uniform(.7, 1.4), .6, **SKIN), g.uniform(60, 110), 0, g.uniform(0, 360), pear=.22),
           lambda c: egg(k, c, .036, .056, Mat("ceramic", lin("#e0701c") * g.uniform(.85, 1.1), .3, **SKIN), g.uniform(-30, 30), g.uniform(-30, 30)),
           lambda c: egg(k, c, .034, .060, Mat("ceramic", lin(["#b8402a", "#c9a83c", "#a8b850"][int(g.integers(3))]) * g.uniform(.85, 1.1), .35, **SKIN), g.uniform(-60, 60), g.uniform(-60, 60)), None][n]
    if put:
        a, b, r, q, m = k.each([(w - .04, d - .04, .033, 34, .035), (.24, .18, .020, 40, .03), 0, (.20, .20, .032, 9, .05), (w * .74, d * .70, .031, 26, .03), (w - .04, d - .04, .034, 32, .03), 0])
        heap(k, a, b, z, r, q if not k.lod else q // 2, g, put, m)
    if n in (0, 4):                                                                        # a few leaves still on
        L = g.uniform(-.5, .5, (12, 2)) * [w * .7, d * .6]
        fol(k, np.column_stack([L, np.full(12, z + .075)]), np.column_stack([g.normal(0, 1, (12, 2)), np.full(12, .25)]), .065, .40, ("#4f7a34", "#6a9444"), curl=.2, shape=OVAL, nt=2, share=.8, mat=GLOSS, seed=5)
    if n == 2:                                                                             # marrows and yellow squash, a few tomatoes
        for i in range(9):
            with k.at(-.18 + (i % 5) * .088 + (i // 5) * .05, g.uniform(-.02, .02), z + .030 + (i // 5) * .046, rz=90 + g.uniform(-9, 9), ry=90):
                c = Mat("ceramic", lin("#2f5a2c" if i % 3 else "#e0b83a") * g.uniform(.8, 1.2), .35, **SKIN)
                k.lathe(fillet([(0, -.13), (.018, -.128), (.027, -.09), (.024, .05), (.016, .11), (.010, .118), (.009, .138), (0, .138)], .006), c, 10, least=6)
        for i in range(7):
            egg(k, (-.21 + i * .07, -.13 + .02 * (i % 2), z + .028), .030, .050, Mat("ceramic", "#c4321e", .2, **SKIN))
    if n == 6:                                                                             # jars with mint, rosemary, sage, flowers
        k.box((0, 0, .008), (w, d, .016), OLD, .002, grain=0)
        for i in range(6):
            x, y, hh = -.17 + (i % 3) * .17, -.07 + (i // 3) * .15, g.uniform(.11, .15)
            k.lathe(fillet([(0, .017), (.034, .017), (.036, .03), (.036, hh - .025), (.030, hh - .012), (.031, hh), (0, hh - .03)], .003), Mat("ceramic", "#b9cfc9", .06, wear=0, dirt=.05), 16, c=(x, y, 0))
            m = 26 if not k.lod else 9
            a, s = g.uniform(0, TAU, m), g.uniform(.1, .55, m)
            D = np.column_stack([np.cos(a) * s, np.sin(a) * s, np.ones(m)])
            fol(k, np.array([[x, y, hh * .5]] * m) + D * [.02, .02, 0], D, g.uniform(.13, .23, m), .016 if i != 4 else .012, ("#5f8a44", "#7a9a6a", "#5a7a52", "#9aab8a")[i % 4: i % 4 + 1], curl=.3, nt=2, share=.7, seed=20 + i)
            for q in range(3):
                b = np.repeat(np.arange(m), 2)
                fol(k, np.array([[x, y, hh * .5]] * (2 * m)) + D[b] * (.09 + .05 * q), np.column_stack([g.normal(0, 1, (2 * m, 2)), np.full(2 * m, .5)]), .034, .38 if i % 2 else .16, ("#5f8a44", "#7a9a6a", "#5a7a52", "#9aab8a")[i % 4: i % 4 + 1], curl=.2, shape=DROP, nt=1, share=.35, seed=40 + i * 5 + q)
    t = k.each([("FREE LEMONS", "take some!"), ("PLUMS", "free, very sweet"), ("TOO MUCH", "ZUCCHINI", "please help"), ("FREE", "avocados"), ("persimmons", "- free -"), ("APPLES", "from our tree"), ("HERBS", "take a bunch")])
    b = [Mat("cardboard", CARD[1], .9, wear=.1), Mat("paper", "#efe9da", .85, wear=0, dirt=.1), Mat("wood", "#c2a274", .8)][n % 3]
    with k.at(k.u(-.05, .05), (-d / 2 - (.050 if n != 4 else .175)) if n != 3 else -.158, .0 if n != 3 else .16, rx=-6 if n != 3 else 0, rz=k.u(-4, 4)):
        sign(k, t, .30 if n != 2 else .34, .17 if n != 2 else .22, b, ["GochiHand", "PermanentMarker", "CaveatBrush"][n % 3], (["#1f4a7a", "#a8281e", "#1b1b1d"][n % 3], "#2b2b2b"))


@kind("honesty_stand", 6, {}, "give", budget=8000, coarse=600)
def honesty_stand(k):
    """a small cupboard before a house, with things from it and a tin for the money: eggs, honey, bunches of flowers, bread, seedlings, jam"""
    n, g = k.n, rng(k)
    w, d, H = k.each([(.56, .34, 1.12), (.50, .32, 1.05), (.80, .36, .74), (.60, .38, 1.18), (.90, .34, .92), (.54, .32, 1.08)])
    c = paint(["#8fb0a4", "#e0b23a", "#efe9dc", "#5a7f9a", "#a9c08a", "#b8564a"][n])
    top = .50 if n not in (2,) else .52
    trim = paint("#efe9dc") if n != 2 else paint("#7a9a7f")
    if n == 2:                                                                             # an open table with a back, buckets of flowers under and on it
        for x in (-1, 1):
            k.box((x * (w / 2 - .02), d / 2 - .02, .62), (.036, .036, 1.24), c, .003, grain=2), k.box((x * (w / 2 - .02), -d / 2 + .02, top / 2), (.036, .036, top), c, .003, grain=2)
        for z in (.14, top):
            for i in range(3):
                k.box((0, (i - 1) * d / 3, z), (w, d / 3 - .008, .018), c, .002, grain=0)
    else:
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * (w / 2 - .022), y * (d / 2 - .022), top / 2), (.040, .040, top), c, .003, grain=2)
            k.box((x * (w / 2 - .009), 0, (top + H) / 2), (.018, d, H - top), c, .002, grain=2)
        k.box((0, d / 2 - .008, (top + H) / 2), (w - .036, .014, H - top), c.but(tint=c.tint * .8), 0, grain=0)
        zs = [top] + ([(top + H) / 2] if n in (0, 1, 5, 3) else [])
        for z in zs:
            k.box((0, 0, z), (w - .03, d - .02, .018), c, .002, grain=0)
        k.box((0, -.0, .16), (w - .06, d - .06, .016), c, .002, grain=0)
        s = 1 if n in (0, 3, 4) else 0
        if s:                                                                              # a pitched roof, else one that slopes to the front
            for e in (-1, 1):
                with k.at(e * w * .27, 0, H + w * .115, ry=e * 24):
                    for i in range(3):
                        k.box((0, (i - 1) * (d + .10) / 3, 0), (w * .64, (d + .10) / 3 + .004, .014), trim if n != 3 else Mat("galv", "#a9adad", .5), .002, grain=0)
            with k.at(0, -d / 2 + .010, H, rx=90):
                k.prism([(-w / 2, 0), (w / 2, 0), (0, w * .225)], 0, .012, c, .001), k.prism([(-w / 2, 0), (w / 2, 0), (0, w * .225)], -d + .02, -d + .032, c, .001)
        else:
            with k.at(0, -.01, H + .03, rx=9):
                k.box((0, 0, 0), (w + .10, d + .12, .018), trim, .003, (4, 2, 1), grain=0)
    z0 = top + .010
    if n == 0:                                                                             # cartons of eggs, one open
        for i in range(5):
            with k.at(-.13 + (i % 2) * .27, .02, z0 + (i // 2) * .072, rz=g.uniform(-4, 4)):
                m = Mat("paper", ["#8f9a8c", "#b0a48c", "#8a93a8"][i % 3], .95, wear=.1)
                k.box((0, 0, .032), (.25, .105, .060), m, .012, (6, 3, 2))
                note(k, i, (0, -.053, .032), (0, -1, 0), .05, taped=False)
        with k.at(0, .02, (top + H) / 2 + .010):
            k.box((0, 0, .016), (.30, .11, .030), Mat("paper", "#8f9a8c", .95), .008, (6, 3, 1))
            for i in range(12):
                egg(k, (-.115 + (i % 6) * .046, -.026 + (i // 6) * .052, .040), .0215, .056, Mat("ceramic", lin(["#e0bd9a", "#cf9f78", "#eae0d2", "#b8c9bc"][int(g.integers(4))]), .5, **SKIN), seg=9)
        T = ("EGGS", "from our six hens", "$7 a dozen")
    elif n in (1, 5):                                                                      # jars in two rows
        for s, z in enumerate((z0, (top + H) / 2 + .010)):
            for i in range(5 if s else 6):
                x, y = -w / 2 + .07 + (i % 6) * (w - .14) / 5, .02 + .05 * (i % 2)
                q = Mat("ceramic", lin(["#c4801c", "#d89a2c", "#a8620f"][i % 3] if n == 1 else ["#7a1420", "#c4481c", "#4a1838", "#d8a02c"][(i + s) % 4]), .10, wear=0, dirt=0)
                hh = .10 if n == 1 or i % 2 else .075
                k.lathe(fillet([(0, z), (.031, z), (.031, z + hh * .78), (.026, z + hh * .85), (0, z + hh * .85)], .005), q, 14, c=(x, y, 0))
                k.lathe(fillet([(.028, z + hh * .84), (.029, z + hh), (0, z + hh)], .002), Mat("steel" if n == 1 else "fleece", "#d8c06a" if n == 1 else ["#c4392f", "#4f7a9a"][i % 2], .4), 14, c=(x, y, 0))
                k.box((x, y - .0315, z + hh * .40), (.036, .002, .040), Mat("paper", "#efe6cf", .8, wear=0), 0)
        T = ("HONEY", "our own bees", "$12 in the tin") if n == 1 else ("JAM", "made upstairs", "$6")
    elif n == 2:
        F = [("#d8487a", 9, .030), ("#f0c03a", 11, .034), ("#efe9e0", 14, .030), ("#8a5ac0", 7, .024), ("#e8702a", 12, .032), ("#e89ab0", 16, .036)]
        for i in range(6):
            x, y, z = (-.26 + (i % 3) * .26, .02, .150 if i > 2 else top + .010)
            hh = .20 if i > 2 else .17
            k.lathe(fillet([(0, z), (.062, z), (.082, z + hh), (.086, z + hh), (.080, z + hh - .004), (.060, z + .01), (0, z + .02)], .003), Mat("galv", "#a4a8a8", .45, wear=.3, dirt=.3) if i % 2 else Mat("plastic", "#2b3230", .6), 20, c=(x, y, 0))
            c_, m, r = F[i]
            q = 17 if not k.lod else 8
            a, s = g.uniform(0, TAU, q), np.sqrt(g.uniform(0, 1, q)) * .50
            D = np.column_stack([np.cos(a) * s, np.sin(a) * s - .10, np.ones(q)])
            B = np.array([[x, y, z + .06]] * q)
            L = g.uniform(.24, .33, q) * (.8 if i > 2 else 1.1)
            fol(k, B, D, L, .010, ("#5f8240",), curl=.02, shape=BAR, nt=1, share=.3, seed=60 + i)
            fol(k, B + D * (L * .55)[:, None], D + g.normal(0, .5, (q, 3)), .09, .22, ("#5f8a44", "#7aa052"), curl=.3, shape=OVAL, nt=2, share=.5, seed=70 + i)
            blooms(k, B + D * L[:, None], D + g.normal(0, .15, (q, 3)), r, m, (c_, lin(c_) * .8), cup=.35, wide=.55, eye="#8a6a2a", seed=80 + i, share=.8)
        T = ("BOUQUETS", "$5  yard flowers")
    elif n == 3:                                                                           # loaves in paper, a cloth
        for i in range(5):
            x, z = (-.17 + (i % 3) * .17, z0 if i < 3 else (top + H) / 2 + .010)
            with k.at(x + (.08 if i > 2 else 0), .0, z, rz=g.uniform(-9, 9)):
                t = np.linspace(-math.pi / 2, math.pi / 2, 13 if not k.lod else 6)                  # a loaf with a crust that has opened along a cut
                with k.at(0, 0, .052, rx=90), k.warp(lambda V: V * [1, 1, 1] + [0, 0, 0]):
                    k.lathe(np.column_stack([.066 * np.cos(t) ** .7, .128 * np.sin(t)]), Mat("leather", lin("#a8682c") * g.uniform(.8, 1.2), .75, wear=.3, dirt=.15, var=.12, scale=.4), 18, least=7, sy=.80, sharp=100)
                k.tube([(-.012, -.075 + q * .05, .102 - .0016 * (q - 1.5) ** 2) for q in range(4)], .010, Mat("leather", "#e0b880", .9, wear=0, dirt=0), 6, flat=.4, detail=True)
                k.box((0, -.02, .040), (.135, .13, .082), Mat("paper", "#cfa978", .85, wear=0), .018, (4, 3, 3))
        T = ("SOURDOUGH", "sat & sun  $8", "ring if empty")
    else:                                                                                  # pots with seedlings
        for i in range(10):
            x, y, z = -.36 + (i % 5) * .18, .05 if i < 5 else -.09, z0
            with k.at(x, y, z):
                zz, r = pot(k, .040, .075, "plastic" if i % 2 else "terracotta")
                m = 16 if not k.lod else 6
                a = g.uniform(0, TAU, m)
                D = np.column_stack([np.cos(a), np.sin(a), g.uniform(.3, 1.6, m)])
                fol(k, np.array([[0, 0, zz]] * m) + D * [.004, .004, .02], D, g.uniform(.05, .11, m), .34 if i % 3 else .16, (["#6fa04a", "#8ab05a", "#5a8a4a", "#9a7a8a"][i % 4],), curl=.35, shape=OVAL, nt=2, share=.8, seed=90 + i)
                k.box((.022, -.012, zz + .03), (.012, .002, .07), Mat("plastic", "#efece2", .5), 0, detail=True)
        T = ("SEEDLINGS", "tomato  basil  beans", "$3")
    x, z = w / 2 - .10, z0 if n != 4 else .168
    k.lathe(fillet([(0, z), (.040, z), (.040, z + .10), (.042, z + .10), (.042, z + .115), (0, z + .115)], .002), Mat("paint", "#4f7a6a", .4, .3, wear=.6), 18, c=(x, -.09 if n != 2 else .10, 0)), k.box((x, (-.09 if n != 2 else .10) - .0405, z + .055), (.04, .002, .03), Mat("paper", "#efe6cf", .8), 0)
    if n == 2:
        with k.at(0, d / 2 - .045, 1.00, rx=2):
            sign(k, T, .62, .24, paint("#7a9a7f"), "CaveatBrush", ("#f6efdc",), [.12, .08], [.86, .72], .010)
    else:
        with k.at(0, -d / 2 - .008, top - .20 if n in (0, 3, 4) else top - .22):
            sign(k, T, w * .92, .19, trim if n != 3 else paint("#efe9dc"), ["CaveatBrush", "GochiHand", "", "CaveatBrush", "GochiHand", "PermanentMarker"][n], (["#2f5a4a", "#7a4a12", "", "#2b4a66", "#3a5a2a", "#7a1a20"][n], "#2b2b2b"), [.095, .05, .05], [.62, .80, .5], .008)


@kind("plant_swap", 4, {}, "give", budget=9000, coarse=700)
def plant_swap(k):
    """boards on bricks or a stand of steps with cuttings in jars and small pots: take one, leave one"""
    n, g = k.n, rng(k)
    w = k.each([1.00, .80, .90, .70])
    S = []
    if n == 0:
        for i, (y, z) in enumerate(((-.10, .15), (.09, .33))):
            k.box((0, y, z), (w, .19, .024), OLD, .003, (4, 1, 1), grain=0), S.append((y, z + .012, w))
            for x in (-w * .38, w * .38):
                for j in range(2 if i == 0 else 4):
                    k.box((x + g.uniform(-.006, .006), y, .036 + j * .078 - .002), (.095, .19, .070), Mat("terracotta", lin("#8a4833") * g.uniform(.7, 1.2), .95, wear=.3, dirt=.6), .004)
    elif n == 1:                                                                           # a step stool of three
        for i in range(3):
            y, z = -.20 + i * .19, .19 + i * .20
            k.box((0, y, z), (w, .20, .022), paint("#d8a23a"), .003, (3, 1, 1), grain=0), S.append((y, z + .011, w))
            for x in (-1, 1):
                k.box((x * (w / 2 - .03), y + .02, z / 2), (.024, .15, z), paint("#d8a23a"), .002, grain=2)
    elif n == 2:                                                                           # a trolley of wire on wheels
        for z in (.13, .48):
            k.box((0, 0, z), (w, .36, .012), Mat("paint", "#e8e4da", .4, wear=.5, dirt=.3), .003), S.append((-.08, z + .006, w)), S.append((.09, z + .006, w))
            for y in (-1, 1):
                k.tube([(-w / 2, y * .18, z + .07), (w / 2, y * .18, z + .07)], .004, STEEL, 5)
        for x in (-1, 1):
            for y in (-1, 1):
                k.tube([(x * w / 2, y * .18, .05), (x * w / 2, y * .18, .74)], .009, Mat("paint", "#e8e4da", .4, wear=.5), 7)
                with k.at(x * w / 2, y * .18, .028, rx=90):
                    k.lathe([(0, -.010), (.028, -.010), (.028, .010), (0, .010)], Mat("rubber", "#26282a", .8), 12)
    else:                                                                                  # two crates, one on the other
        for i in range(2):
            with k.at(0, 0, i * .29, rz=g.uniform(-5, 5)):
                crate(k, w - i * .12, .34, .28, [OLD, PINE][i])
        S += [(-.07, .565, w - .16), (.09, .565, w - .16)]
        k.box((0, 0, .558), (w - .12, .34, .014), PINE, .001, grain=0)
    for j, (y, z, ww) in enumerate(S):
        x = -ww / 2 + .07
        while x < ww / 2 - .05:
            r = g.uniform(.034, .055)
            with k.at(x + r * .5, y + g.uniform(-.02, .02), z):
                jar = g.random() < .42
                if jar:
                    hh = g.uniform(.09, .15)
                    k.lathe(fillet([(0, 0), (.030, 0), (.032, .01), (.032, hh - .02), (.026, hh - .01), (.027, hh), (0, hh * .62)], .003), Mat("ceramic", ["#b9cfc9", "#c9d4c2", "#a8c0b0"][int(g.integers(3))], .06, wear=0, dirt=.05), 14)
                    zz, q = hh * .6, 5
                else:
                    zz, _ = pot(k, r, r * 1.7, ["terracotta", "plastic", "glazed"][int(g.integers(3))])
                    q = int(g.integers(9, 18))
                q = q if not k.lod else max(3, q // 2)
                a, how = g.uniform(0, TAU, q), int(g.integers(5))
                D = np.column_stack([np.cos(a), np.sin(a), g.uniform(.5, 2.0, q) if how != 1 else g.uniform(2, 5, q)])
                L, W, t = [(.10, .46, "#5f8f4a"), (.20, .13, "#7a9a5a"), (.075, .60, "#8fae6a"), (.12, .30, "#4a7a4a"), (.09, .42, "#8a5a72")][how]
                fol(k, np.array([[0, 0, zz]] * q) + D * [.004, .004, .012], D, L * g.uniform(.6, 1.15, q), W, (t, lin(t) * 1.2), curl=.45 if how != 1 else .1, shape=OVAL if how != 1 else LANCE, nt=3, share=.9, mat=GLOSS if how in (0, 3) else LEAF, seed=100 + j * 20 + int(x * 50))
                fol(k, np.array([[0, 0, zz - .01]] * q), D, L * .4, .05, (lin(t) * 1.1,), curl=0, shape=BAR, nt=1, share=.3, seed=300 + j * 20 + int(x * 50))
            x += r * 2 + g.uniform(.03, .07)
    y, z = k.each([(-.225, .0), (-.335, .0), (-.19, .20), (-.205, .0)])
    with k.at(k.u(-.12, .12), y, z, rx=-4 if n != 2 else 0, rz=k.u(-2, 2)):
        sign(k, k.each([("PLANT SWAP", "take one, leave one"), ("cuttings!", "take me home"), ("FREE PLANTS", "we are moving"), ("PLANTS", "need a window"), ]), .44, .16, Mat("cardboard", CARD[n], .9, wear=.1) if n % 2 == 0 else Mat("paper", "#efe9da", .85), ["GochiHand", "CaveatBrush"][n % 2], ("#2f5a34", "#2b2b2b"), [.075, .048], [.82, .72])


# ------------------------------------------------------------------ children
@kind("toy_share", 4, {}, "play", budget=8000, coarse=600)
def toy_share(k):
    """a box of toys that belong to everybody on the block"""
    n, g = k.n, rng(k)
    w, d, h = k.each([(.90, .46, .38), (.62, .42, .30), (1.00, .40, .34), (.66, .50, .30)])
    if n in (0, 2):
        c = paint(["#3f7f9a", "", "#d8a83a"][n])
        for y in (-1, 1):
            for i in range(3):
                k.box((0, y * (d / 2 - .010), (i + .5) * h / 3), (w, .020, h / 3 - .005), c.but(tint=c.tint * g.uniform(.88, 1.1)), .002, grain=0)
        for x in (-1, 1):
            k.box((x * (w / 2 - .010), 0, h / 2), (.020, d - .04, h), c, .002, grain=1)
        k.box((0, 0, h * .35), (w - .04, d - .04, .012), c.but(tint=c.tint * .6), 0)
        if n == 0:                                                                         # its lid leans back open
            with k.at(0, d / 2 + .012, h, rx=-14):
                k.box((0, 0, d / 2), (w, .020, d), c, .003, (4, 1, 1), grain=0)
                words(k, "TOYS FOR EVERYONE", "GochiHand", .075, "#f4efe0", 0, -.0115, d * .62, w * .82), words(k, "please put them back", "GochiHand", .05, "#f4efe0", 0, -.0115, d * .30, w * .6)
        else:
            words(k, "BLOCK TOYS", "PermanentMarker", .11, "#7a2a1a", 0, -d / 2 - .0012, h * .52, w * .72)
    else:
        m = Mat("plastic", ["", "#4f8fc4", "", "#c4442e"][n], .5, wear=.35, dirt=.3)
        with k.warp(lambda V: V * np.column_stack([np.where(np.abs(V[:, 0]) > 0, .86 + .14 * V[:, 2] / h, 1), .86 + .14 * V[:, 2] / h, 1 + 0 * V[:, 2]])):
            for y in (-1, 1):
                k.box((0, y * (d / 2 - .004), h / 2), (w, .006, h), m, .002, (4, 1, 3))
            for x in (-1, 1):
                k.box((x * (w / 2 - .004), 0, h / 2), (.006, d, h), m, .002, (1, 3, 3))
            k.box((0, 0, h * .4), (w - .02, d - .02, .006), m, 0)
            for y in (-1, 1):
                k.box((0, y * (d / 2), h - .008), (w + .03, .022, .014), m, .004)
            for x in (-1, 1):
                k.box((x * w / 2, 0, h - .008), (.022, d + .03, .014), m, .004)
        with k.at(0, -d / 2 - .006, .03, rx=4):
            sign(k, ("toys to share",), .36, .11, Mat("paper", "#efe9da", .85), "GochiHand", ("#1f4a7a",))
    top = h * .45
    P = lambda c: Mat("plastic", c, .42, wear=.3, dirt=.3)  # noqa: E731
    for i in range(3):                                                                     # balls
        egg(k, (-w * .30 + i * w * .27, g.uniform(-.06, .06), top + .10), .085 - .012 * i, .17 - .024 * i, P(["#d8412a", "#e8c43a", "#3f9a6a"][i]), seg=16)
    with k.at(w * .30, .04, top + .02, ry=-24, rz=20):                                      # a spade and a rake
        for t, c in ((-.05, "#e8702a"), (.05, "#3a8ac0")):
            k.tube([(t, 0, 0), (t, 0, .34)], .010, P(c), 7), k.box((t, 0, .36), (.085, .010, .085), P(c), .004), k.tube([(t - .03, 0, -.0), (t + .03, 0, -.0)], .010, P(c), 7)
    with k.at(-w * .10, -d * .16, top + .10, rz=30, rx=12):                                # a tipper
        k.box((0, 0, .05), (.22, .11, .04), P("#e8b82a"), .008), k.box((.07, 0, .10), (.07, .10, .07), P("#c4442e"), .012)
        with k.at(-.04, 0, .10, ry=-14):
            k.box((0, 0, 0), (.14, .12, .06), P("#e8b82a"), .006)
        for x in (-.07, .07):
            for y in (-1, 1):
                with k.at(x, y * .056, .030, rx=90):
                    k.lathe(fillet([(0, -.013), (.030, -.013), (.030, .013), (0, .013)], .004), P("#1f2022"), 12)
    for i in range(4 if not k.lod else 1):                                                 # buckets, one in the other, and blocks
        k.box((g.uniform(-w * .36, w * .36), g.uniform(-d * .28, d * .28), top + .05), (.055, .055, .055), P(["#4f9a5a", "#d8412a", "#e8c43a", "#3a6ac0"][i]), .006)
    k.lathe(fillet([(0, .0), (.060, .0), (.085, .15), (.090, .15), (.088, .158), (.080, .152), (.056, .008), (0, .008)], .002), P("#d85a9a"), 18, c=(w / 2 + .13, -.05, 0))
    k.tube([(w / 2 + .13 + .085 * math.cos(a), -.05 - .04 - .05 * math.sin(a), .150 - .06 * math.sin(a)) for a in np.linspace(0, math.pi, 9)], .003, STEEL, 5)


@kind("slow_sign", 5, {}, "play", scale=(.97, 1.05), budget=5500, coarse=420)
def slow_sign(k):
    """made at home for the drivers: a child of plywood with a flag, a snail, a tortoise, a girl on a scooter, a plain board"""
    n, g = k.n, rng(k)
    c = Mat("wood_paint", ["#e8c02a", "#7aa04a", "#4f8a5a", "#e8702a", "#efe9dc"][n], .5, wear=.35, dirt=.35)
    ink = Mat("paint", "#20242a", .55, wear=.2)
    face = lambda P, t0=-.006, t1=.006, m=c: k.prism(P, t0, t1, m, .0015)  # noqa: E731
    el = lambda x, y, a, b, m, z=.0065, seg=20: k.prism([(x + a * math.cos(t), y + b * math.sin(t)) for t in np.linspace(0, TAU, seg + 1)[:-1]], .0061, z + .0006, m, 0)  # noqa: E731
    with k.at(0, 0, .02), k.at(rx=90):
        if n in (0, 3):
            body = [(-.13, 0), (-.03, 0), (-.01, .26), (.02, .26), (.06, 0), (.16, 0), (.11, .32), (.12, .48), (.24, .62), (.21, .68), (.09, .61), (.045, .62), (.040, .68), (-.020, .68), (-.025, .62), (-.07, .61), (-.19, .68), (-.22, .62), (-.10, .48), (-.09, .32)] if n == 0 else \
                   [(-.10, .10), (-.02, .10), (.02, .34), (.10, .10), (.18, .10), (.10, .42), (.08, .56), (.26, .62), (.26, .68), (.05, .67), (.045, .72), (-.020, .72), (-.025, .67), (-.07, .65), (-.10, .40)]
            face(body)
            y = .75 if n == 0 else .79
            face([(.01 + .105 * math.cos(t), y + .115 * math.sin(t)) for t in np.linspace(0, TAU, 25)[:-1]])
            el(.01, y - .01, .085, .092, Mat("paint", ["#c98f62", "", "", "#8a5a3a"][n], .6))
            el(.01, y + .060, .096, .050, ink)
            for x in (-.022, .044):
                el(x, y + .004, .010, .012, ink, .0072, 10)
            k.prism([(-.025, y - .040), (.0, y - .055), (.025, y - .055), (.046, y - .040), (.025, y - .046), (0, y - .046)], .0061, .0074, Mat("paint", "#8a2a20", .6), 0)
            k.prism([(-.085, .36), (.105, .36), (.085, .60), (-.06, .60)], .0061, .0068, Mat("paint", ["#c4342a", "", "", "#3f6f9a"][n], .6, wear=.3), 0)
            if n == 3:                                                                     # the scooter
                k.prism([(-.24, .06), (.22, .06), (.22, .09), (-.24, .09)], -.006, .006, ink, .001), k.prism([(.20, .06), (.235, .06), (.285, .70), (.26, .70)], -.006, .006, ink, .001)
                for x in (-.25, .24):
                    face([(x + .055 * math.cos(t), .055 + .055 * math.sin(t)) for t in np.linspace(0, TAU, 21)[:-1]], m=ink)
        elif n == 1:                                                                       # the snail
            t = np.linspace(math.pi * .98, .02, 16)
            face([(-.44, 0), (.40, 0), (.50, .10), (.52, .30), (.46, .34), (.40, .30), (.36, .16), (.29, .12)] + [(-.06 + .33 * math.cos(q), .16 + .34 * math.sin(q)) for q in t[::-1]][:15] + [(-.36, .06)])
            t = np.linspace(0, 13, 60)
            r = .175 * (1 - t / 14.5)
            k.tube(np.column_stack([-.06 + r * np.cos(t), .295 + r * np.sin(t), 0 * t + .008]), .011, Mat("paint", "#efe2b0", .6), 5, simplify=False)
            el(.455, .235, .016, .020, ink)
            for x in (.44, .50):
                k.tube([(x, .32, 0), (x + .02, .44, 0)], [.007, .004], ink, 6), egg(k, (x + .021, .45, 0), .014, .028, ink)
        elif n == 2:                                                                       # the tortoise
            face([(-.42, .04), (-.34, 0), (-.22, 0), (-.20, .08), (.12, .08), (.14, 0), (.26, 0), (.27, .11), (.36, .18), (.46, .20), (.50, .28), (.45, .36), (.36, .35), (.27, .26), (.20, .38), (.06, .47), (-.10, .47), (-.24, .40), (-.33, .24), (-.35, .11)])
            for x, y, r in ((-.17, .27, .075), (.0, .33, .080), (.14, .25, .070), (-.05, .17, .060), (.09, .15, .045), (-.17, .14, .04)):
                el(x, y, r, r * .86, Mat("paint", "#c9b04a", .6), seg=6)
            el(.43, .29, .011, .013, ink, seg=10)
        else:
            k.box((0, .42, 0), (.62, .56, .012), c, .002)
            words_ = [("SLOW", .16, .52, "#c42a1c"), ("KIDS LIVE", .085, .34, "#20242a"), ("ON THIS BLOCK", .075, .22, "#20242a")]
            for t, s, y, q in words_:
                k.letters(t, "PermanentMarker", s, .0008, Mat("paint", q, .6), 0, y, .0064, width=.52)
        if n in (1, 2):
            k.letters("SLOW", "PermanentMarker", .13 if n == 2 else .085, .0008, Mat("paint", "#c42a1c" if n == 1 else "#f4efe0", .6), [0, -.02, -.03][n], [0, .062, .255][n], .0085 if n == 1 else .0082, width=.30)
        if n == 0:
            k.letters("SLOW", "PermanentMarker", .075, .0008, Mat("paint", "#f4efe0", .6), .012, .48, .0072, width=.145)
    if n in (0, 3, 4):                                                                     # a flag on a whip
        x = [.225, 0, 0, .27, .29][n]
        k.tube([(x, .012, .06), (x + .02, .012, 1.12)], .0035, Mat("plastic", "#e8e4d8", .5), 5)
        k.grid(lambda u, v: np.column_stack([x + .02 + .20 * u, .012 + .018 * np.sin(u * 5), 1.11 - .02 * u - v * (.15 - .05 * u)]), 6, 3, Mat("canvas", "#f06a1c", .8, wear=0, dirt=.15), thick=.001)
    for x in (-.20, .20) if n != 0 else (-.10, .12):                                        # a foot of timber, a bag of sand
        k.box((x, .02, .018), (.035, .34, .036), OLD, .003, grain=1), k.beam((x, .15, .03), (x, .012, .26), .030, .016, OLD, (1, 0, 0), .001)
    with k.warp(lump(.012, .08, 3)):
        k.pillow((0, .13, .055), (.34, .15, .075), Mat("canvas", "#a89a78", .95, wear=0, dirt=.4), .04, (7, 5, 3), puff=.01)


@kind("play_ramp", 4, {}, "play", scale=(.95, 1.05), budget=5000, coarse=420)
def play_ramp(k):
    """a sheet of plywood on something: bricks, a kerb of timber, a milk crate, a box for grinding along"""
    n, g = k.n, rng(k)
    ply = Mat("plywood", "#b9986a", .75, wear=.6, dirt=.5, var=.08)
    if n < 3:
        L, W, H = k.each([(.95, .60, .16), (1.15, .70, .24), (.85, .50, .30), 0])
        a = math.degrees(math.asin(H / L))
        with k.at(0, 0, .006, ry=-a):
            with k.warp(lambda V: V - [0, 0, 1] * (.012 * np.sin(np.clip(V[:, 0] / L + .5, 0, 1) * math.pi))[:, None]):
                k.box((0, 0, H / 2 / math.cos(math.radians(a))), (L, W, .013), ply, .001, (8, 1, 1), grain=0)
        x = L / 2 * math.cos(math.radians(a)) - .07
        if n == 0:
            for i in range(4):
                k.box((x, (i % 2 - .5) * .34, .036 + (i // 2) * .068), (.092, .195, .064), Mat("terracotta", lin("#8a4833") * g.uniform(.7, 1.2), .95, wear=.3, dirt=.6), .004)
        elif n == 1:
            for y in (-.25, .25):
                k.box((x, y, .10), (.09, .09, .20), OLD, .004, grain=2)
            k.box((x, 0, .19), (.045, .60, .045), OLD, .003, grain=1)
        else:
            x += .16
            for i in range(4):
                for s in (-1, 1):
                    k.box((x - .09, s * .148, .03 + i * .062), (.30, .010, .036), Mat("plastic", "#3f6fb0", .5, wear=.4), .002), k.box((x - .09 + s * .148, 0, .03 + i * .062), (.010, .30, .036), Mat("plastic", "#3f6fb0", .5, wear=.4), .002)
        with k.at(0, 0, .0135 + H / 2, ry=-a):                                              # tracks of tyres, a name
            words(k, "", "GochiHand", .1, "#222", 0, 0, 0) if False else None
        if n != 0:
            with k.at(-.02, 0, H / 2 + .0162, ry=-a), k.at(rz=90):
                k.letters(["", "JUMP", "ZOOM"][n], "PermanentMarker", .12, .0008, Mat("paint", ["", "#c4342a", "#2f5a9a"][n], .7, wear=.6), 0, 0, 0, width=.34)
    else:                                                                                  # a box with an edge of steel angle
        k.box((0, 0, .15), (1.40, .42, .30), ply, .002, (6, 1, 1), grain=0)
        for y in (-1, 1):
            k.box((0, y * .200, .3005), (1.40, .030, .004), STEEL, .001), k.box((0, y * .2115, .286), (1.40, .003, .032), STEEL, 0)
        for x in (-.5, 0, .5):
            screw(k, (x, -.2135, .286), (0, -1, 0))
        with k.at(-.25, -.2105, .15, rx=90):
            k.letters("LOCALS", "PermanentMarker", .11, .0008, Mat("paint", "#20242a", .6, wear=.5), 0, 0, 0, width=.46)
        for i in range(3):
            k.decal(f"stick_{i * 3}", (.25 + i * .15, -.2102, .12 + .05 * (i % 2)), (0, -1, 0), w=.10, rot=g.uniform(-30, 30))


@kind("school_bags", 5, {}, "play", budget=8000, coarse=600)
def school_bags(k):
    """thrown down by the steps: rucksacks, a coat, a lunch box, a ball in a net, a violin"""
    n, g = k.n, rng(k)
    C = ["#2f5a9a", "#c4442e", "#3f8a6a", "#7a4a9a", "#e8a82a", "#26282c", "#d86a9a"]
    m = [3, 2, 3, 1, 4][n]
    for i in range(m):
        c = C[(n * 3 + i * 2) % 7]
        x, lie = (i - (m - 1) / 2) * .36, i == m - 1 and n != 3
        with k.at(x, g.uniform(-.03, .03), 0 if not lie else .10, rx=-13 if not lie else 82, rz=g.uniform(-18, 18)):
            t = .20 if not lie else 0
            f = cloth(c, .8)
            with k.warp(lump(.014, .12, i + n * 7)):
                k.pillow((0, 0, .205), (.29, .17, .41), f, .07, (8, 5, 9), puff=.012), k.pillow((0, -.095, .125), (.23, .075, .21), f.but(tint=f.tint * .78), .035, (7, 4, 6), puff=.008)
            k.tube([(-.13, -.050, .20), (-.12, -.062, .36), (0, -.050, .415), (.12, -.062, .36), (.13, -.050, .20)], .004, Mat("plastic", "#1c1d20", .6), 5)      # zips
            k.tube([(-.10, -.128, .205), (.10, -.128, .205)], .0035, Mat("plastic", "#1c1d20", .6), 5)
            k.tube(spline([(-.03, .03, .40), (-.025, .03, .445), (.025, .03, .445), (.03, .03, .40)], 4), .008, f.but(tint=f.tint * .6), 6)
            for s in (-1, 1):
                k.tube(spline([(s * .06, .075, .38), (s * .09, .125, .30), (s * .10, .115, .16), (s * .11, .070, .05)], 4), .016, f.but(tint=f.tint * .6), 6, flat=.35)
            if i % 2 == 0:                                                                 # something hangs from the zip, a bottle in the side
                k.lathe(fillet([(0, .03), (.030, .03), (.030, .17), (.018, .19), (.018, .215), (0, .215)], .004), Mat("plastic", C[(i + n + 4) % 7], .3, wear=.2), 12, c=(.158, 0, 0))
                egg(k, (.05, -.145, .17), .018, .036, cloth("#e8c8a0"))
            else:
                k.decal(f"stick_{(n + i) % 12}", (0, -.136, .12), (0, -1, 0), w=.08)
    X = (m - 1) / 2 * .36 + .32
    if n in (0, 4):                                                                        # a lunch box
        k.box((-X, -.02, .085), (.24, .12, .17), cloth(C[(n + 5) % 7], .7), .022, (4, 3, 4)), k.tube(spline([(-X - .06, -.02, .165), (-X - .05, -.02, .205), (-X + .05, -.02, .205), (-X + .06, -.02, .165)], 4), .008, DARK, 6)
    if n in (1, 3):                                                                        # a football in a net
        egg(k, (X, -.02, .108), .108, .216, Mat("leather", "#ece8de", .5, wear=.5, dirt=.4), seg=20)
        for i in range(12 if not k.lod else 0):
            a = i * 2.39996
            z = 1 - (i + .5) / 6
            r = math.sqrt(1 - z * z)
            with k.at(X + .1085 * r * math.cos(a), -.02 + .1085 * r * math.sin(a), .108 + .1085 * z, ry=math.degrees(math.acos(z)) if False else 0):
                pass
        for q in range(3):                                                                 # its seams
            t = np.linspace(0, TAU, 25)[:-1]
            R = np.array([[1, 0, 0], [0, math.cos(q * 1.05), -math.sin(q * 1.05)], [0, math.sin(q * 1.05), math.cos(q * 1.05)]])
            k.tube((np.column_stack([np.cos(t), np.sin(t), 0 * t]) * .1075) @ R.T + [X, -.02, .108], .0022, DARK, 4, closed=True, simplify=False)
    if n == 3:                                                                             # a violin case on its side
        with k.at(-.42, .03, .0, rx=-10):
            k.prism([(-.38, .02), (.10, .0), (.36, .0), (.40, .06), (.40, .20), (.34, .245), (.10, .24), (-.38, .20)], -.05, .05, Mat("plastic_grain", "#2a2c30", .7, wear=.4), .02) if False else k.box((0, 0, .125), (.78, .115, .25), Mat("plastic_grain", "#2f3440", .7, wear=.45, dirt=.3), .035, (8, 2, 4), taper=.96)
            k.tube([(-.40, 0, .125), (.40, 0, .125)], .004, STEEL, 5) if False else None
            for x in (-.24, .24):
                k.box((x, -.060, .19), (.045, .006, .030), STEEL, .002)
            k.tube(spline([(-.07, 0, .25), (-.06, 0, .285), (.06, 0, .285), (.07, 0, .25)], 4), .009, DARK, 6)
    if n in (2, 4):                                                                        # a coat over them
        c = cloth(["", "", "#c9a23a", "", "#5a7a4a"][n])
        x0 = -X if n == 2 else X + .06
        with k.warp(lump(.035, .11, n)):
            k.pillow((x0, .0, .055), (.46, .36, .08), c, .045, (12, 9, 3), puff=.02, noise=.015)
        k.tube(spline([(x0 + .12, -.10, .07), (x0 + .24, -.17, .045), (x0 + .30, -.26, .035)], 5), [.050 + .008 * math.sin(i) for i in range(11)], c, 9)


@kind("chalk_bucket", 4, {}, "play", budget=4500, coarse=260, far=False)
def chalk_bucket(k):
    """thick chalks and what they came in; crayons, a jar of bubbles, a tray of water colours"""
    n, g = k.n, rng(k)
    C = "#e87a9a #7ab0e0 #f0dc6a #8fd0a0 #c49ae0 #f0a060 #f4f0e6".split()
    if n < 2:
        k.lathe(fillet([(0, .004), (.070, .004), (.072, 0), (.088, .135), (.092, .135), (.091, .142), (.084, .138), (.066, .010), (0, .010)], .002), Mat("plastic", ["#e8d23a", "#5a9ac4"][n], .4, wear=.3, dirt=.3), 24, c=(-.14, .04, 0))
        k.lathe([(0, .10), (.080, .10)], Mat("soil", "#d8cfc8", 1, dirt=0, wear=0), 14, c=(-.14, .04, 0))
        k.tube([(-.14 + .09 * math.cos(a), .04 + .02 + .07 * math.sin(a), .13 + .03 * math.sin(a)) for a in np.linspace(0, math.pi, 9)], .003, STEEL, 5)
    elif n == 2:
        carton(k, .24, .17, .06, Mat("cardboard", "#c9a878", .85), "open", .004)
    else:                                                                                  # bubbles, and the wand beside the jar
        k.lathe(fillet([(0, 0), (.030, 0), (.030, .13), (.022, .145), (0, .145)], .005), Mat("plastic", "#d85a9a", .3), 18, c=(-.12, .03, 0))
        k.lathe([(.021, 0), (.021, .0)], STEEL, 6) if False else None
        with k.at(.02, -.05, .006, rz=30):
            k.tube([(-.10, 0, 0), (.02, 0, 0)], .004, Mat("plastic", "#e8e0d0", .4), 6), k.tube([(.045 + .026 * math.cos(a), .026 * math.sin(a), 0) for a in np.linspace(0, TAU, 17)[:-1]], .003, Mat("plastic", "#e8e0d0", .4), 6, closed=True)
        k.box((.17, .05, .009), (.21, .095, .016), Mat("plastic", "#26282c", .4), .004)
        for i in range(8 if not k.lod else 0):
            k.lathe([(0, .0185), (.0095, .0185), (.0095, .017)], Mat("paint", C[i % 7], .6), 9, c=(.092 + (i % 4) * .050, .030 + (i // 4) * .042, 0), detail=True)
    for i in range((16 if n < 3 else 5) if not k.lod else 6):
        inn = i < 7 and n < 2
        c = Mat("foam", C[i % 7], 1, wear=0, dirt=0, dust=0)
        L = g.uniform(.05, .105)
        if inn:
            a = i * .9
            with k.at(-.14 + .042 * math.cos(a), .04 + .042 * math.sin(a), .095, rx=g.uniform(-14, 14), ry=g.uniform(-14, 14)):
                k.lathe(fillet([(0, 0), (.011, 0), (.0125, L), (0, L)], .002), c, 8, least=5)
        else:
            x, y = (g.uniform(-.08, .30), g.uniform(-.17, .13)) if n != 2 else (g.uniform(-.09, .09), g.uniform(-.06, .06)) if i < 9 else (g.uniform(.17, .34), g.uniform(-.14, .10))
            with k.at(x, y, .0125 + (.012 if n == 2 and i < 9 else 0), rz=g.uniform(0, 360), rx=90):
                k.lathe(fillet([(0, 0), (.011, 0), (.0125, L), (0, L)], .002), c, 8, least=5)


@kind("roller_skates", 5, {}, "play", budget=6000, coarse=400, far=False)
def roller_skates(k):
    """a pair of skates and what belongs to them: helmet, pads"""
    n, g = k.n, rng(k)
    c, s, wh = k.each([("#e9d4d8", "#c4447a", "#f0c03a"), ("#26282c", "#d8412a", "#e8e4d8"), ("#efe9dc", "#7a4a2a", "#c4442e"), ("#4a7ab0", "#efe9dc", "#3a3c40"), ("#7a4a9a", "#e8c43a", "#5ab0a8")])
    inline = n in (1, 3)
    for i in range(2):
        with k.at((i - .5) * .20, -.04 + .05 * i, 0 if i == 0 or n == 2 else .058, rz=(i - .5) * 34 + 6, rx=0 if i == 0 or n == 2 else 86):
            m = Mat("leather", c, .5, wear=.4, dirt=.3)
            z = .088
            sole = [(x * .5, y) for x, y in ((-.045, .11), (-.052, .05), (-.05, -.02), (-.062, -.09), (-.05, -.15), (0, -.168), (.05, -.15), (.062, -.09), (.05, -.02), (.052, .05), (.045, .11), (0, .128))]
            k.prism([(x * 1.35, y) for x, y in sole], z, z + .016, Mat("rubber", s, .7), .003)
            with k.warp(lambda V: np.column_stack([V[:, 0], V[:, 1], V[:, 2]])):
                R = []
                for a, y0, y1, w in ((0, -.162, .122, .042), (.03, -.155, .125, .043), (.055, -.125, .122, .038), (.08, -.030, .118, .036), (.13, .008, .112, .036), (.19, .000, .112, .040), (.215, -.004, .114, .041)):
                    t = np.linspace(0, TAU, 17)[:-1]
                    R.append(np.column_stack([w * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .8, (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(t), 0 * t + z + .014 + a]))
                k.loft(R, m, caps=(True, False))
            k.lathe([(.0, .0), (.036, .0)], Mat("fleece", "#d8d2c4", .95), 12, c=(0, .055, z + .20), sy=1.4)
            for j in range(6 if not k.lod else 0):                                         # laces
                y, zz = -.095 + j * .017 + max(0, j - 2) * .006, z + .068 + j * .021
                k.tube([(-.026, y + .006, zz), (0, y - .010, zz + .010), (.026, y + .006, zz)], .0028, Mat("fleece", "#efe9dc", .9), 4, detail=True)
            if inline:
                k.box((0, -.02, .060), (.022, .25, .050), Mat("plastic", s, .4, wear=.3), .005)
                W = [(0, y) for y in (-.13, -.055, .02, .095)]
            else:
                for y in (-.105, .075):
                    k.box((0, y, .062), (.030, .05, .050), STEEL, .004), k.tube([(-.055, y, .031), (.055, y, .031)], .005, STEEL, 6)
                W = [(x, y) for x in (-.042, .042) for y in (-.105, .075)]
                egg(k, (0, -.170, .050), .018, .034, Mat("rubber", s, .7))
            for x, y in W:
                with k.at(x, y, .031, ry=90):
                    k.lathe(fillet([(0, -.012), (.031, -.012), (.031, .012), (0, .012)] if inline else [(0, -.016), (.031, -.016), (.031, .016), (0, .016)], .006), Mat("plastic", wh, .35, wear=.2, dirt=.4), 14)
    if n in (0, 1, 4):                                                                     # a helmet
        with k.at(.36, .02, .0, rz=-30):
            t = np.linspace(0, math.pi / 2, 8)
            k.lathe([(.098, .0), (.112, .010), (.114, .03)] + [(.114 * math.cos(a), .035 + .105 * math.sin(a)) for a in t[1:]], Mat("plastic", ["#5ab0a8", "#26282c", "", "", "#e8702a"][n], .3, wear=.4, dirt=.2), 22, sy=1.25)
            for i in range(5):
                k.box(((i - 2) * .036, 0, .138 - .010 * (i - 2) ** 2), (.012, .10, .006), DARK, .002, detail=True)
            k.tube(spline([(-.10, .0, .02), (-.13, -.08, .008), (-.02, -.17, .006), (.09, -.09, .008), (.10, 0, .02)], 5), .005, DARK, 5, flat=.4)
    if n in (0, 2, 3):                                                                     # pads for the knees
        for i in range(2):
            with k.at(-.30 - .03 * i, -.10 + i * .17, .035, rz=20 + i * 50):
                k.pillow((0, 0, 0), (.13, .17, .055), cloth("#26282c"), .024, (5, 6, 3)), k.box((0, 0, .030), (.085, .11, .016), Mat("plastic", s, .4, wear=.5), .010, (3, 3, 1))


@kind("play_hoops", 4, {}, "play", budget=4500, coarse=300)
def play_hoops(k):
    """hoops, a skipping rope, rackets, a frisbee, propped against a wall that stands behind them"""
    n, g = k.n, rng(k)
    C = "#e8487a #3a9ac0 #f0b82a #5aa85a #8a5ac0".split()
    if n < 2:
        for i in range(3 - n):
            r = .42 - .06 * i
            with k.at((i - 1) * .10, .10 - i * .055, 0, rx=-14 - 3 * i):
                t = np.linspace(0, TAU, 41)[:-1]
                for q in range(8):                                                         # bands of two colours
                    b = np.linspace(q / 8, (q + 1) / 8, 7) * TAU
                    k.tube(np.column_stack([r * np.cos(b), 0 * b, r + r * np.sin(b) + .010]), .0095, Mat("plastic", C[(i + (q % 2) * 2) % 5], .35, .1, wear=.2, dirt=.25), 7, caps=False, simplify=False)
        S = spline([(-.30, -.10, .006), (-.12, -.24, .006), (.10, -.14, .012), (.24, -.27, .006), (.40, -.18, .006), (.30, -.06, .006)], 8)
        k.tube(S, .005, Mat("fleece", "#efe2c4", .9), 6)
        for a, b in ((S[0], S[0] + [-.10, .05, .010]), (S[-1], S[-1] + [-.08, .08, .010])):
            k.tube([a + [0, 0, .010], b], .015, Mat("wood_paint", "#c4342a", .5, wear=.5), 9)
    else:                                                                                  # two rackets leaning, balls or a shuttlecock
        for i in range(2):
            with k.at((i - .5) * .34, .08, .008, rx=-15, ry=(i - .5) * 16):
                m = Mat("paint", C[(n + i * 2) % 5], .3, .2, wear=.4)
                a, b = (.125, .165) if n == 2 else (.10, .125)
                t = np.linspace(-1.1, math.pi + 1.1, 25)
                z0 = .17
                P = np.column_stack([a * np.cos(t), 0 * t, z0 + b * np.sin(t)])
                with k.at(0, 0, .52, ry=180) if False else k.at(0, 0, 0):
                    k.tube(np.column_stack([a * np.cos(np.linspace(0, TAU, 33)[:-1]), np.zeros(32), z0 + b * np.sin(np.linspace(0, TAU, 33)[:-1])]), .009 if n == 2 else .005, m, 7, closed=True, simplify=False)
                    k.tube([(-.05, 0, z0 + b * .92), (0, 0, z0 + b + .12), (.05, 0, z0 + b * .92)], .007, m, 6) if n == 2 else None
                    k.tube([(0, 0, z0 + b), (0, 0, z0 + b + .20)], .009 if n == 2 else .005, m, 7), k.tube([(0, 0, z0 + b + (.10 if n == 2 else .20)), (0, 0, z0 + b + .33)], .016, Mat("rubber", "#26282c", .8), 9)
                    for q in range(9 if not k.lod else 0):
                        e = (q - 4) / 4.6
                        w = math.sqrt(1 - e * e)
                        k.tube([(a * e, 0, z0 - b * w), (a * e, 0, z0 + b * w)], .0008, Mat("plastic", "#e8e4d6", .4), 3, detail=True), k.tube([(-a * w, 0, z0 + b * e), (a * w, 0, z0 + b * e)], .0008, Mat("plastic", "#e8e4d6", .4), 3, detail=True)
        for i in range(3):
            egg(k, (-.02 + i * .11, -.16 - .06 * (i % 2), .033), .033, .066, cloth("#c4d83a") if n == 2 else Mat("plastic", C[i], .5), seg=12)
        k.lathe(fillet([(0, .020), (.11, .020), (.130, .004), (.133, .0), (.136, .004), (.115, .026), (0, .026)], .002), Mat("plastic", C[n], .35, wear=.4, dirt=.3), 28, c=(-.32, -.15, 0))


@kind("water_table", 3, {}, "play", scale=(.95, 1.05), budget=6500, coarse=420)
def water_table(k):
    """a tub on legs where small children pour water, a tray of sand, both with cups and boats"""
    n, g = k.n, rng(k)
    P = lambda c: Mat("plastic", c, .42, wear=.35, dirt=.3)  # noqa: E731
    H, W, D = .42, .92 if n != 2 else .70, .62
    legs(k, W - .16, D - .16, H, P(["#3a8ac0", "#4f9a5a", "#d8412a"][n]), .022, .05)
    halves = [(-W / 4, W / 2), (W / 4, W / 2)] if n != 2 else [(0, W)]
    for i, (x, w) in enumerate(halves):
        c = P(["#e8c43a", "#5ab0c8", "#e8c43a", "#c4442e"][(n + i * 2) % 4])
        with k.at(x, 0, H - .06):
            with k.warp(lambda V: V * np.column_stack([.88 + V[:, 2] * .9, .88 + V[:, 2] * .9, 1 + 0 * V[:, 2]])):
                for y in (-1, 1):
                    k.box((0, y * (D / 2 - .006), .07), (w - .01, .010, .14), c, .003, (3, 1, 2))
                for q in (-1, 1):
                    k.box((q * (w / 2 - .008), 0, .07), (.010, D - .02, .14), c, .003, (1, 3, 2))
                k.box((0, 0, .008), (w - .02, D - .02, .012), c, 0)
            water = i == 0 and n != 1 or n == 1 and i == 1
            if water:
                k.box((0, 0, .092), (w - .04, D - .05, .004), Mat("ceramic", "#7a9a9c", .03, wear=0, dirt=0, dust=0), 0)
                for q in range(3):
                    with k.at((q - 1) * w * .26, g.uniform(-.14, .14), .094, rz=g.uniform(0, 360)):
                        k.prism([(-.06, -.026), (.03, -.026), (.065, 0), (.03, .026), (-.06, .026)], -.006, .026, P(["#d8412a", "#efe9dc", "#3a6ac0"][q]), .004), k.box((-.018, 0, .038), (.045, .032, .026), P("#efe9dc"), .004)
            else:
                k.grid(lambda u, v, w=w: np.column_stack([(u - .5) * (w - .04), (v - .5) * (D - .05), .085 + .035 * vnoise(np.column_stack([u, v, 0 * u]) * [w, D, 1], .14, 5, 3)]), 14, 14, Mat("soil", "#c9b088", .97, dirt=0, cut=False), uvfn=lambda u, v: (u * .5, v * .6))
                k.lathe(fillet([(0, 0), (.045, 0), (.034, .08), (0, .08)], .003), Mat("soil", "#bfa57c", .97, dirt=0), 14, c=(-.06, .10, .10))
                with k.at(.08, -.10, .13, rz=40, ry=-20):
                    k.tube([(0, 0, 0), (.12, 0, 0)], .008, P("#4f9a5a"), 6), k.box((-.03, 0, 0), (.07, .05, .008), P("#4f9a5a"), .003)
    for i, x in enumerate((-W * .3, W * .34)):                                             # what fell off
        k.lathe(fillet([(0, .0), (.030, 0), (.040, .075), (.036, .072), (0, .01)], .002), P(["#e87aa0", "#5ab0c8"][i]), 14, c=(x, -D / 2 - .10 - .05 * i, 0))
    k.lathe([(0, .004), (.10, .004), (.11, 0)], Mat("ceramic", "#4a4c4c", .05, wear=0, dirt=0), 18, c=(.05, -D / 2 - .02, -.002), sy=.7) if False else None


@kind("yarn_sleeve", 8, {}, "yarn", scale=(1, 1), budget=5200, coarse=360)
def yarn_sleeve(k):
    """somebody has knitted a coat for a post: stripes, squares, a zigzag, flowers sewn on, pompoms; round a pole of 3 cm (0-3) or 5.5 cm (4-7) radius that stands at the origin"""
    n, g = k.n, rng(k)
    r, z0, z1 = (.034 if n < 4 else .060), k.each([.42, .55, .30, .62]), k.each([1.22, 1.16, 1.30, 1.38, 1.30, 1.20])
    C = [["#d8487a", "#f0c03a", "#3a9ac0", "#efe6d4"], ["#2f6a5a", "#c4553a", "#d9a83a", "#e8e0cc"], ["#7a4a9a", "#5ab0a8", "#e8a03a", "#e87aa0", "#efe6d4"], ["#c4342a", "#efe6d4"],
         ["#e8703a", "#f0c86a", "#7a3a2a", "#4f8a8a"], ["#5a7ab0", "#a83a5a", "#4a8a80", "#e6e4da"], ["#8fb04a", "#e84a6a", "#efe6d4", "#f0b83a"], ["#4a4c54", "#e8c43a", "#c9c4b8"]][n]
    seg, row = (30 if not k.lod else 9), .0135 if not k.lod else .05
    rows = int((z1 - z0) / row)
    how = n % 4
    for j in range(rows):                                                                  # one soft ring for each second row of stitches
        z = z0 + j * row
        c = {0: C[(j // 5) % len(C)], 1: C[0], 2: C[(j // 4) % len(C)], 3: C[(j // 6) % len(C)]}[how]
        t = np.linspace(0, TAU, seg + 1)[:-1]
        w = {0: 0 * t, 1: 0 * t, 2: .022 * np.abs(((t / TAU * 5) % 1) * 2 - 1), 3: 0 * t}[how]
        q = r + .0055 + .0016 * np.sin(t * seg / 2) + .002 * math.sin(j * 1.7) + (.004 if j in (0, 1, rows - 1, rows - 2) else 0)
        if how == 1:                                                                       # squares, each with an edge of another colour
            for a in range(4):
                e = t[a * seg // 4: (a + 1) * seg // 4 + 1] if a < 3 else np.append(t[3 * seg // 4:], TAU)
                f = np.interp(e, np.append(t, TAU), np.append(q, q[0]))
                i = C[-1] if j % 8 == 7 else C[(j // 8 + a) % (len(C) - 1)] if j % 8 in (0, 6) else C[(j // 8 + a + 1) % (len(C) - 1)]
                k.tube(np.column_stack([f * np.cos(e), f * np.sin(e), 0 * e + z]), row * .62, cloth(lin(i) * g.uniform(.93, 1.06), .97, dirt=.2), 5 if not k.lod else 4, simplify=False, up=(0, 0, 1))
            continue
        k.tube(np.column_stack([q * np.cos(t), q * np.sin(t), z + w]), row * .62, cloth(lin(c) * g.uniform(.93, 1.06), .97, dirt=.2), 5 if not k.lod else 4, closed=True, simplify=False, up=(0, 0, 1))
    if how == 3:                                                                           # flowers sewn on
        for i in range(9 if not k.lod else 4):
            a, z = i * 2.4 - 1.6, z0 + .08 + (z1 - z0 - .16) * ((i * .618) % 1)
            with k.at((r + .016) * math.cos(a), (r + .016) * math.sin(a), z, rz=math.degrees(a) + 90):
                for q in range(5):
                    b = q * TAU / 5
                    egg(k, (.022 * math.cos(b), -.002, .022 * math.sin(b)), .014, .010, cloth(["#e87aa0", "#f0c03a", "#efe6d4", "#7ab0d8"][i % 4], .97), 90, seg=7)
                egg(k, (0, -.006, 0), .012, .014, cloth("#e8c43a" if i % 4 != 1 else "#8a4a2a", .97), 90, seg=7)
    if how in (0, 2):                                                                      # a cord with pompoms
        for i, z in enumerate((z1 - .03, z0 + .04)[: 2 if how == 2 else 1]):
            for s in (-1, 1):
                p = np.array([s * .035, -(r + .024), z - .10 - .03 * (s > 0)])
                k.tube([(s * .008, -(r + .016), z), p], .003, cloth(C[-1]), 4)
                if not k.lod:
                    D = np.random.default_rng(i * 2 + s + 5).normal(0, 1, (230, 3))
                    fol(k, np.tile(p, (230, 1)), D, .021, .20, (C[0], C[1]), curl=0, shape=BAR, nt=1, share=1, mat=cloth("#ffffff"), seed=i * 7 + s + 3)
                egg(k, p, .019, .038, cloth(C[0], .97), seg=8)


# ------------------------------------------------------------------ work in the street
@kind("fresh_slab", 4, {}, "works", scale=(1, 1), budget=5200, coarse=450)
def fresh_slab(k):
    """a panel of new concrete that nobody may step on yet: boards round it, stakes with tape; 1 a dog has walked over it, 2 under a sheet, 3 with two initials and a heart"""
    n, g = k.n, rng(k)
    W, D = k.each([(1.50, 1.30), (1.30, 1.35), (1.55, 1.40), (1.40, 1.25)])
    new = Mat("concrete", "#a9aaa6", .55 if n != 2 else .8, wear=0, dirt=.05, dust=0)
    k.box((0, 0, .012), (W, D, .030), new, .006, (8, 8, 1))
    k.box((0, 0, .0272), (W, .010, .0006), Mat("concrete", "#74746f", .9, dirt=.2), 0), k.box((0, 0, .0272), (.010, D, .0006), Mat("concrete", "#74746f", .9, dirt=.2), 0)      # joints
    for (x, y), rz, L in (((0, -D / 2 - .021), 0, W + .22), ((0, D / 2 + .021), 180, W + .08), ((-W / 2 - .021, 0), 270, D + .10), ((W / 2 + .021, 0), 90, D + .02)):
        with k.at(x, y, .038, rz=rz):
            k.box((0, 0, 0), (L, .038, .085), PINE.but(tint=PINE.tint * g.uniform(.75, 1.0), dirt=.7), .002, (5, 1, 1), grain=0)
            for e in (-L * .30, L * .28):
                k.box((e, -.032, .03), (.028, .022, .16), OLD, .002, grain=2)
    S = [(-W / 2 - .10, -D / 2 - .10), (W / 2 + .10, -D / 2 - .10), (W / 2 + .10, D / 2 + .10), (-W / 2 - .10, D / 2 + .10)]
    H = [g.uniform(.86, .98) for _ in S]
    for (x, y), h in zip(S, H):
        a, b = g.uniform(-.03, .03, 2)
        if n in (0, 2):                                                                    # stakes on feet of concrete, cones, crossed sticks
            k.box((x, y, .04), (.17, .17, .08), Mat("concrete", "#8f8d86", .9, dirt=.5), .012), k.beam((x, y, .07), (x + a, y + b, h), .036, .018, PINE, (0, 1, 0), .001)
        else:
            k.lathe(fillet([(.165, 0), (.165, .022), (.105, .030), (.030, .70), (.022, .705), (0, .70)], .004), Mat("plastic", "#e8571a", .5, wear=.4, dirt=.5), 20, c=(x, y, 0), a0=0)
            k.lathe([(.0795, .28), (.0535, .52)], Mat("plastic", "#e9e9e4", .35, wear=.4), 20, c=(x, y, 0))
    y3 = Mat(label="tape_caution_0" if False else None, rough=.4) if False else None  # noqa: F841
    for i in range(4):
        (x0, a), (x1, b) = S[i], S[(i + 1) % 4]
        z = (.80 if n in (0, 2) else .60)
        u = np.linspace(0, 1, 13)
        sag = .05 + .05 * g.random()
        A = np.column_stack([x0 + (x1 - x0) * u, a + (b - a) * u, z - sag * np.sin(u * math.pi)])
        tw = .5 * np.sin(u * math.pi * 2 + i)
        nn = np.array([(b - a), -(x1 - x0), 0]) / math.hypot(b - a, x1 - x0)
        up = np.array([0, 0, 1.0]) * np.cos(tw)[:, None] + nn * np.sin(tw)[:, None]
        for q in range(12):
            k.grid(lambda s, t, q=q: (A[q] * (1 - s)[:, None] + A[q + 1] * s[:, None]) + (up[q] * (1 - s)[:, None] + up[q + 1] * s[:, None]) * ((t - .5) * .075)[:, None], 1, 1, Mat("film", "#e8c81a" if q % 2 else "#1f2022", .4, wear=0, dirt=.1), thick=.0004)
    z = .0276
    if n == 1:
        for i in range(9):                                                                 # paws
            x, y = -.42 + i * .105, -.45 + i * .10 + (.05 if i % 2 else -.05)
            for dx, dy, r in ((0, 0, .019), (-.022, .020, .009), (-.008, .030, .009), (.009, .030, .009), (.023, .018, .009)):
                a = math.radians(-45)
                k.lathe([(0, -.0004), (r, .0004)], Mat("concrete", "#6f706b", .95, dirt=.1), 9, c=(x + dx * math.cos(a) - dy * math.sin(a), y + dx * math.sin(a) + dy * math.cos(a), z), sharp=100, detail=True)
    if n == 3:
        with k.at(.30, -.36, z):
            k.letters("U + ME", "GochiHand", .10, .0006, Mat("concrete", "#6a6b66", .95), 0, 0, 0, width=.34)
        k.tube([(.30 + .055 * 16 / 16 * math.sin(t) ** 3, -.20 + .055 / 16 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t)), z) for t in np.linspace(0, TAU, 25)[:-1]], .0035, Mat("concrete", "#6a6b66", .95), 4, closed=True, simplify=False)
    if n == 2:                                                                             # a sheet of film, held down by bricks and a plank
        f = Mat("film", "#c9d0ce", .22, wear=0, dirt=.2)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .18), (v - .5) * (D + .16), .033 + .022 * vnoise(np.column_stack([u * W, v * D, 0 * u]), .22, 4, 3) + .020 * np.exp(-((v - .5) * 7) ** 2) * np.sin(u * 24) ** 2 + .045 * (np.maximum(np.abs(u - .5), np.abs(v - .5)) > .46)]), 26, 22, f, thick=.0006)
        for x, y in ((-W * .42, -D * .40), (W * .40, -D * .42), (W * .42, D * .40), (-W * .40, D * .42), (0, 0)):
            turned(k, (x, y, .085), (.195, .092, .060), Mat("terracotta", lin("#8a4833") * g.uniform(.8, 1.2), .95, dirt=.5), .004, rot=g.uniform(-30, 30))
    if n == 0:
        with k.at(W * .15, -D / 2 - .13, .62):
            sign(k, ("WET CEMENT", "keep off please"), .42, .20, Mat("cardboard", CARD[0], .9), "PermanentMarker", ("#1b1b1d", "#a8281e"), [.10, .06], [.86, .66])


@kind("garage_kit", 5, {}, "works", budget=8500, coarse=600)
def garage_kit(k):
    """a car is being mended at home: jack and stands, tray of tools, pan of oil, the board on wheels, a wheel that came off"""
    n, g = k.n, rng(k)
    red = Mat("paint", ["#b8241c", "#26282c", "#c4541c", "#2f5a8a", "#8a8c8a"][n], .3, .1, wear=.5, dirt=.5)
    if n in (0, 1, 3):                                                                     # a trolley jack
        with k.at(-.30, .02, 0, rz=k.u(-20, 20)):
            for y in (-1, 1):
                with k.at(0, y * .085, 0, rx=90):
                    k.prism([(-.27, .035), (.20, .035), (.27, .09), (.20, .13), (-.05, .12), (-.27, .07)], -.004, .004, red, .001)
                for x, r in ((-.22, .040), (.20, .032)):
                    with k.at(x, y * .105, r, rx=90):
                        k.lathe(fillet([(0, -.013), (r, -.013), (r, .013), (0, .013)], .003), STEEL, 14)
            k.beam((.14, 0, .08), (-.18, 0, .22), .070, .035, red, (0, 0, 1), .004), k.lathe(fillet([(0, .21), (.045, .21), (.050, .24), (.040, .245), (0, .235)], .003), STEEL, 16, c=(-.19, 0, 0))
            k.tube([(.20, 0, .10), (.34, 0, .16), (.86, 0, .62)], .014, DARK, 9), k.tube([(.72, 0, .497), (.86, 0, .62)], .019, Mat("rubber", "#1c1d1e", .8), 9)
    if n in (1, 2, 3):                                                                     # stands
        for x, y in ((.46, -.18), (.62, .10)):
            for q in range(4):
                a = q * math.pi / 2 + math.pi / 4
                k.beam((x + .13 * math.cos(a), y + .13 * math.sin(a), .006), (x + .022 * math.cos(a), y + .022 * math.sin(a), .25), .035, .004, red, (math.cos(a), math.sin(a), 0), .001)
            k.box((x, y, .29), (.032, .032, .22), STEEL, .003), k.box((x, y, .41), (.10, .034, .022), STEEL, .006)
    if n in (0, 4):                                                                        # the wheel that came off, flat on the ground
        x = .42 if n == 0 else -.35
        k.lathe(fillet([(.20, .02), (.30, .0), (.325, .03), (.325, .17), (.30, .20), (.20, .18), (.195, .15), (.195, .04)], .014, closed=True), Mat("rubber", "#1c1c1d", .85, dirt=.6), 40, c=(x, 0, 0))
        k.lathe(fillet([(0, .115), (.05, .118), (.06, .13), (.13, .10), (.18, .165), (.200, .175), (.200, .03), (0, .03)], .004), Mat("paint", "#a9acad", .3, .6, wear=.4, dirt=.6), 36, c=(x, 0, 0))
        for i in range(5):
            a = i * TAU / 5
            k.lathe([(0, .150), (.017, .150), (.019, .118)], Mat("paint", "#2a2b2c", .6), 10, c=(x + .057 * math.cos(a), .057 * math.sin(a), 0), detail=True), k.beam((x + .06 * math.cos(a), .06 * math.sin(a), .125), (x + .185 * math.cos(a), .185 * math.sin(a), .165), .045, .018, Mat("paint", "#a9acad", .3, .6, wear=.4, dirt=.6), (0, 0, 1), .004)
        for i in range(5):                                                                 # its nuts in the cap
            k.lathe([(0, .022), (.009, .022), (.011, 0)], STEEL, 6, c=(x + .40 + .016 * (i % 3), -.14 + .02 * (i // 3), .004))
    with k.at(.02 if n != 4 else .24, -.34, 0, rz=k.u(-12, 12)):                             # the tools
        if n in (0, 2, 4):
            k.box((0, 0, .085), (.46, .20, .17), red, .008, (4, 2, 2)), k.box((0, 0, .175), (.47, .21, .012), red.but(tint=red.tint * .8), .003), k.tube([(-.10, 0, .18), (-.10, 0, .215), (.10, 0, .215), (.10, 0, .18)], .009, DARK, 7)
            for x in (-.15, .15):
                k.box((x, -.103, .135), (.035, .008, .045), STEEL, .002)
        else:
            k.box((0, 0, .010), (.50, .30, .012), Mat("fleece", "#a4342a", .95, dirt=.6), .004, (6, 4, 1))
        for i in range(8 if not k.lod else 3):                                             # spanners laid out by size
            x, L = -.20 + i * .057, .13 + .012 * i
            y = 0 if n in (1, 3) else -.24
            zz = .020 if n in (1, 3) else .004
            k.box((x, y, zz), (.010, L, .005), STEEL, .001)
            for e in (-1, 1):
                k.lathe([(.006, .0035), (.0125, .0035), (.0125, -.0035), (.006, -.0035)], STEEL, 10, c=(x, y + e * L / 2, zz), detail=e > 0)
    if n in (2, 4):                                                                        # a pan of old oil, a funnel, two bottles
        x, y = (-.42, -.05) if n == 2 else (.30, .06)
        k.lathe(fillet([(0, .008), (.17, .008), (.20, .10), (.215, .10), (.205, .096), (.165, .0), (0, .0)], .004), Mat("plastic", "#1f2022", .5, dirt=.5), 28, c=(x, y, 0)), k.lathe([(0, .05), (.182, .05)], Mat("ceramic", "#120d08", .04, wear=0, dirt=0, dust=0), 24, c=(x, y, 0))
        for i in range(2):
            k.box((x + .34, y + .02 + i * .13, .115), (.075, .11, .23), Mat("plastic", ["#d8b23a", "#2a2c30"][i], .4, wear=.2, dirt=.4), .014, (2, 3, 3)), k.lathe(fillet([(0, .23), (.016, .23), (.016, .262), (0, .262)], .002), Mat("plastic", "#c4342a", .4), 12, c=(x + .34, y + .05 + i * .13, 0))
            k.box((x + .302, y + .02 + i * .13, .10), (.0015, .08, .11), Mat("paper", ["#c4342a", "#e8e0c8"][i], .4), 0)
    if n in (3, 4):                                                                        # the board on wheels
        with k.at(0, .30, .055, rz=k.u(-5, 5)):
            k.box((0, 0, 0), (1.00, .40, .018), Mat("plastic" if n == 3 else "plywood", "#c4342a" if n == 3 else "#a98a5c", .5, wear=.6, dirt=.6), .008, (5, 2, 1)), k.pillow((-.40, 0, .035), (.17, .34, .055), Mat("leather", "#1c1d1e", .5, wear=.6), .02, (3, 5, 2))
            for x in (-.42, .0, .42):
                for y in (-.16, .16):
                    with k.at(x, y, -.030, rx=90):
                        k.lathe(fillet([(0, -.010), (.024, -.010), (.024, .010), (0, .010)], .003), DARK, 10)
    with k.warp(lump(.014, .05, 9)):                                                       # a rag
        k.pillow((.30, -.42, .020), (.19, .14, .032), cloth("#8a4a3a", dirt=.6), .015, (7, 6, 2), noise=.01)


@kind("bike_repair", 4, {}, "works", scale=(.97, 1.02), budget=9000, coarse=900)
def bike_repair(k):
    """a bicycle on its saddle with somebody's tools beside it: a tyre is off, a chain is oiled, a child's one gets bigger wheels"""
    from recipes_street import bicycle
    n, g = k.n, rng(k)
    rim = Mat("steel", "#a9acad", .35, wear=.2, dirt=.4)
    c = Mat("paint", ["#c4441c", "#2f6a5a", "#e0d4b0", "#5a3a7a"][n], .28, wear=.4, dirt=.3)
    old, k.n = k.n, [0, 1, 2, 5][n]
    k_front = n != 0
    with k.at(0, 0, 1.0 if n != 2 else 1.03, rx=180):
        bicycle(k, c, ["flat", "road", "city", "flat"][n], rim, [.022, .0135, .020, .024][n], fenders=n == 2, front=k_front)
    k.n = old
    if n == 0:                                                                             # the front wheel leans against it; its tube beside
        with k.at(-.66, -.26, 0, rx=-16, rz=8):
            wheel(k, (0, 0, .335), .335, Mat("rubber", "#1c1c1d", .85, dirt=.6), rim, STEEL, 20, "y", .022)
        t = np.linspace(0, TAU, 40)[:-1]
        k.tube(np.column_stack([-.18 + .20 * np.cos(t) + .035 * np.sin(3 * t), -.52 + .13 * np.sin(t) + .03 * np.cos(2 * t), .012 + .006 * np.sin(5 * t) ** 2]), .011, Mat("rubber", "#26282a", .6), 6, closed=True, simplify=False)
    x = .26                                                                                # a pump that stands, a tin of oil, a rag with tools
    k.box((x, -.44, .008), (.24, .055, .012), DARK, .004), k.tube([(x, -.44, .01), (x, -.44, .50)], .017, Mat("paint", "#c4342a", .3, .3, wear=.4), 12), k.tube([(x, -.44, .50), (x, -.44, .60)], .006, STEEL, 8), k.tube([(x - .13, -.44, .605), (x + .13, -.44, .605)], .013, Mat("wood", "#8a5a34", .6), 9)
    k.tube(spline([(x, -.46, .05), (x + .10, -.56, .02), (x + .22, -.50, .10), (x + .10, -.45, .32), (x + .03, -.45, .46)], 6), .005, DARK, 6)
    k.box((-.02, -.40, .004), (.34, .24, .006), Mat("fleece", ["#5a7a9a", "#c9b88a", "#a4543a", "#7a8a6a"][n], .95, dirt=.6), .002, (6, 5, 1))
    for i in range(6 if not k.lod else 2):
        a = -.12 + i * .045
        k.tube([(a, -.46 + .01 * i, .012), (a + g.uniform(-.01, .01), -.33, .012)], [.0035, .0045], STEEL, 5)
        if i % 2:
            k.tube([(a, -.33, .014), (a, -.27, .014)], .010, Mat("plastic", ["#e8c43a", "#c4342a", "#26282c"][i // 2], .5), 8)
    k.lathe(fillet([(0, 0), (.024, 0), (.024, .11), (.010, .125), (.004, .165), (0, .165)], .003), Mat("paint", "#3a7a5a", .35, wear=.3), 14, c=(.12, -.30, 0))


@kind("car_wash_kit", 4, {}, "works", budget=5500, coarse=380)
def car_wash_kit(k):
    """buckets with suds, sponge and cloths: the car gets washed at the kerb"""
    n, g = k.n, rng(k)
    B = [("#3a6ab0", -.20, .02), ("#e8b82a", .16, -.06), ("#c4342a", .0, .0), ("#26282c", -.10, .10)]
    for i in range([2, 1, 2, 1][n]):
        c, x, y = B[(n + i) % 4]
        x += [.24, 0, .42, 0][n] * i
        k.lathe(fillet([(0, .006), (.115, .006), (.118, 0), (.145, .27), (.152, .27), (.150, .282), (.140, .278), (.110, .012), (0, .012)], .003), Mat("plastic", c, .45, wear=.35, dirt=.35), 28, c=(x, y, 0))
        k.tube([(x + .148 * math.cos(a), y - .03 - .10 * math.sin(a), .27 - .11 * math.sin(a)) for a in np.linspace(0, math.pi, 11)], .0035, STEEL, 6)
        k.lathe([(0, .215), (.133, .215)], Mat("ceramic", "#6f7a78", .05, wear=0, dirt=0, dust=0), 22, c=(x, y, 0))
        if i == 0:                                                                         # suds
            for q in range(34 if not k.lod else 9):
                a, r = g.uniform(0, TAU), .118 * math.sqrt(g.random())
                s = g.uniform(.012, .030)
                egg(k, (x + r * math.cos(a), y + r * math.sin(a), .218 + s * .45 + .022 * (1 - r / .12)), s, s * 1.5, Mat("foam", "#f1f3f2", .55, wear=0, dirt=0, dust=0), seg=7)
    for i, (x, y, c, w) in enumerate(((.12, -.30, "#e8b84a", .16), (-.08, -.33, "#3a9a8a", .13))[: 2 if n != 1 else 1]):                # sponges
        with k.warp(lump(.007, .04, i)):
            k.pillow((x, y, .035), (w, .10, .065), Mat("foam", c, .95, wear=0, dirt=.3), .018, (5, 4, 3))
    for i in range(3):                                                                     # cloths
        with k.warp(lump(.018, .055, 5 + i + n)):
            k.pillow((-.40 + .20 * i, -.20 - .05 * (i % 2), .022), (.22, .17, .034), cloth(["#5a8ab0", "#e8e0cc", "#d8c43a", "#c47a9a"][(i + n) % 4]), .016, (8, 6, 2), noise=.012)
    if n in (0, 2, 3):                                                                     # bottles with a trigger
        for i in range(2):
            x, y = .44 + .10 * i, -.18 + .06 * i
            k.lathe(fillet([(0, 0), (.040, 0), (.042, .13), (.018, .185), (.014, .21), (0, .21)], .006), Mat("plastic", ["#3a9ac0", "#e8703a", "#efe9dc"][(i + n) % 3], .3, wear=.2), 16, c=(x, y, 0))
            k.box((x, y - .012, .235), (.026, .085, .036), Mat("plastic", "#e8e4d8", .4), .006), k.tube([(x, y - .030, .225), (x, y - .045, .180)], .005, Mat("plastic", "#c4342a", .4), 6), k.box((x, y - .0425, .075), (.05, .0015, .07), Mat("paper", ["#1f4a7a", "#efe2b0"][i], .4), 0)
    if n in (1, 3):                                                                        # a brush on a stick, down on the ground
        with k.at(-.02, .30, .035, rz=6):
            k.tube([(-.62, 0, 0), (.42, 0, .0)], .012, Mat("paint", "#a9adae", .35, .6, wear=.4), 9), k.box((.50, 0, .0), (.07, .24, .035), Mat("plastic", "#26282c", .5), .008), k.box((.50, 0, -.018), (.060, .22, .030), Mat("fleece", "#3a7ab0", .95), .006, (2, 6, 1))


# ------------------------------------------------------------------ people sit, eat, play
def table(k, W, D, H, c=None, drop=.26, wavy=1.0, leg=None):
    """a folding table with a cloth; -> height of the top"""
    legs(k, W - .14, D - .14, H - .02, leg or STEEL, .019 if leg else .011, .02)
    k.box((0, 0, H - .012), (W, D, .024), Mat("plastic_grain", "#e4e1d8", .5, wear=.2), .004, (3, 1, 1))
    if c:
        m = Mat("canvas", c, .85, wear=0, dirt=.15)
        k.box((0, 0, H + .0016), (W + .006, D + .006, .002), m, 0)
        P = [(-W / 2, -D / 2), (W / 2, -D / 2), (W / 2, D / 2), (-W / 2, D / 2)]
        L = np.array([W, D, W, D])
        T = np.concatenate([[0], np.cumsum(L)])
        q = np.array(P + P[:1], float)

        def fn(u, v):
            s = u * T[-1]
            x, y = np.interp(s, T, q[:, 0]), np.interp(s, T, q[:, 1])
            i = np.clip(np.searchsorted(T, s, "right") - 1, 0, 3)
            nx, ny = np.array([0, 1, 0, -1.])[i], np.array([-1, 0, 1, 0.])[i]
            f = min(L)
            e = np.minimum(s - T[i], T[i + 1] - s) / f
            w = .003 + v * (.016 + .014 * wavy * np.sin(s * 21) + .035 * np.exp(-e * 14))
            c0 = np.exp(-e * 30) * v * .03
            return np.column_stack([x + nx * w + np.sign(x) * c0 * (nx == 0), y + ny * w + np.sign(y) * c0 * (ny == 0), H + .002 - v * (drop + .05 * np.exp(-e * 8))])
        k.grid(fn, 72 if not k.lod else 20, 5 if not k.lod else 2, m, thick=.0016, closed_u=False)
        return H + .003
    return H


def plate(k, x, y, z, r=.12, c="#efece2", food=None, g=None):
    k.lathe(fillet([(0, z), (r * .6, z), (r, z + .014), (r * .98, z + .016), (r * .6, z + .005), (0, z + .005)], .002), Mat("ceramic", c, .15, wear=0, dirt=.05), 24, c=(x, y, 0))
    for i in range(food[1] if food and not k.lod else 0):
        a, q = i * 2.4, r * .16 * math.sqrt(i)
        egg(k, (x + q * math.cos(a), y + q * math.sin(a), z + .014), food[2], food[2] * 1.3, Mat("ceramic", lin(food[0]) * g.uniform(.8, 1.2), .5, **SKIN), seg=7)


def glass(k, x, y, z, c="#c9d4d2", h=.10, r=.030, fill=None):
    k.lathe(fillet([(0, z), (r * .85, z), (r, z + h), (r * .94, z + h), (r * .8, z + h * .6), (0, z + h * .6)], .002), Mat("ceramic", c, .05, wear=0, dirt=0, dust=0), 14, c=(x, y, 0))
    if fill:
        k.lathe([(0, z + h * .72), (r * .88, z + h * .72)], Mat("ceramic", fill, .05, wear=0, dirt=0), 12, c=(x, y, 0))


@kind("feast_table", 8, {}, "table", budget=9000, coarse=800)
def feast_table(k):
    """a table on the pavement and what is on it: 0 a birthday, 1 the neighbours' dinner, 2 a jigsaw puzzle, 3 a board game, 4 tea for dolls, 5 seed trays, 6 coffee and the paper, 7 jam jars and paint for children"""
    n, g = k.n, rng(k)
    W, D, H = k.each([(1.55, .70, .73), (1.80, .74, .73), (.90, .74, .70), (.86, .86, .71), (.70, .52, .44), (1.50, .60, .74), (.80, .60, .72), (1.20, .62, .56)])
    z = table(k, W, D, H, k.each(["#e8a0b0", "#e9e2d0", None, None, "#c9d8e8", None, "#6f8a9a", "#e8d27a"]), k.each([.26, .34, 0, 0, .20, 0, .22, .24]), leg=[None, None, OLD, OLD, paint("#efe9dc"), None, None, paint("#c4553a")][n])
    if n in (2, 3):
        k.box((0, 0, H - .006), (W + .02, D + .02, .026), Mat("wood_finish", ["", "", "#8a5a34", "#6a4a30"][n], .45, wear=.4, dirt=.2), .006, (3, 3, 1), grain=0)
        z = H + .007
    if n == 0:
        k.lathe(fillet([(0, z), (.17, z), (.17, z + .008), (0, z + .008)], .002), Mat("paper", "#d8d2c0", .4), 28), k.lathe(fillet([(0, z + .008), (.125, z + .008), (.125, z + .105), (0, z + .108)], .012), Mat("foam", "#f6ece0", .6, wear=0, dirt=0), 30)
        for i in range(14):                                                                # cream round the rim, sprinkles, seven candles
            a = i * TAU / 14
            egg(k, (.108 * math.cos(a), .108 * math.sin(a), z + .112), .015, .024, Mat("foam", "#e87aa0", .6, wear=0, dirt=0), seg=7)
        for i in range(7):
            a = i * TAU / 7
            k.tube([(.055 * math.cos(a), .055 * math.sin(a), z + .105), (.055 * math.cos(a), .055 * math.sin(a), z + .175)], .0032, Mat("plastic", ["#3a9ac0", "#f0c03a", "#5aa85a"][i % 3], .5), 5)
        for i in range(8):
            x, y = -.62 + (i % 4) * .41, (-.24 if i < 4 else .24)
            plate(k, x, y, z, .088, ["#e8c43a", "#5ab0c8", "#e87aa0"][i % 3]), k.lathe(fillet([(0, z + .006), (.024, z + .006), (.033, z + .075), (.030, z + .073), (0, z + .02)], .001), Mat("paper", ["#5ab0c8", "#e87aa0", "#e8c43a"][i % 3], .6), 14, c=(x + .13, y + .02, 0))
            if i % 3 == 0:                                                                 # a hat of card
                k.lathe([(.050, z + .006), (0, z + .15)], Mat("paper", ["#8a5ac0", "#3a9ac0", "#e8703a"][i // 3], .5), 14, c=(x, y, 0)), egg(k, (x, y, z + .152), .012, .022, cloth("#f0c03a"))
        for i, (x, c) in enumerate(((-.48, "#e8a03a"), (.46, "#c4442e"))):                      # bowls
            k.lathe(fillet([(0, z), (.05, z), (.10, z + .065), (.104, z + .065), (.096, z + .06), (0, z + .01)], .003), Mat("plastic", ["#3a9ac0", "#5aa85a"][i], .4), 22, c=(x, 0, 0))
            for q in range(26 if not k.lod else 7):
                a, r = g.uniform(0, TAU), .08 * math.sqrt(g.random())
                egg(k, (x + r * math.cos(a), r * math.sin(a), z + .058 + .025 * (1 - r / .08)), .017, .020, Mat("ceramic", lin(c) * g.uniform(.8, 1.2), .7, **SKIN), g.uniform(0, 90), 0, g.uniform(0, 180), seg=6)
    elif n == 1:
        for i in range(8):
            x, y = -.66 + (i % 4) * .44, (-.25 if i < 4 else .25)
            plate(k, x, y, z, .125, ["#efece2", "#c9d6dc"][i % 2], [("#8a5a2a", 5, .022), ("#7a9a3a", 7, .016), None][i % 3], g), glass(k, x + .15, y * .80, z, "#cfd8d6", .11, .034, ["#7a1c2a", "#e0c870"][i % 2])
            for e in (-1, 1):
                k.box((x + e * .145, y, z + .003), (.012, .19, .003), STEEL, .001, detail=True)
        for x, c in ((-.42, "#5a8a3a"), (.40, "#c9782a")):
            k.lathe(fillet([(0, z), (.07, z), (.135, z + .085), (.140, z + .085), (.128, z + .078), (0, z + .02)], .003), Mat("ceramic", ["#3a5a7a", "#efe6d0"][x > 0], .2), 26, c=(x, 0, 0))
            m = 60 if not k.lod else 14
            a, r = g.uniform(0, TAU, m), .105 * np.sqrt(g.random(m))
            fol(k, np.column_stack([x + r * np.cos(a), r * np.sin(a), z + .065 + .03 * (1 - r / .105)]), np.column_stack([g.normal(0, 1, (m, 2)), g.uniform(.2, 1.2, m)]), .055, .45, (c, lin(c) * 1.3), curl=.4, shape=OVAL, nt=2, share=.5, seed=8 + int(x > 0))
        for i, x in enumerate((-.10, .08)):
            bottle(k, "wine", ["#1c2a18", "#5a6a3a"][i], f"wine_{i + 1}", None, x, .06 - .1 * i) if False else None
            with k.at(x, .06 - .1 * i, z):
                bottle(k, "wine", ["#1c2a18", "#5a6a3a"][i], f"wine_{i + 1}")
        for x in (-.20, .19, .62):                                                         # candles in jars
            glass(k, x, -.02, z, "#e8e0c8", .09, .032), k.lathe([(0, z + .06), (.020, z + .06), (.022, z)], Mat("ceramic", "#f0e6cc", .5), 10, c=(x, -.02, 0))
        with k.at(-.02, -.06, z + .02):
            k.box((0, 0, -.008), (.30, .14, .016), Mat("wood", "#a87a48", .7), .004), k.pillow((-.02, 0, .035), (.22, .09, .07), Mat("leather", "#a8682c", .75, wear=.5), .03, (7, 4, 3))
    elif n == 2:                                                                           # a jigsaw: the rim and one corner are done
        C = [lin(c) for c in "#5a8ab0 #8ab0c8 #6f9a5a #c9b070 #a8602a #e8e0cc".split()]
        s = .026
        nx, ny = (23, 17) if not k.lod else (9, 7)
        s = s if not k.lod else .066
        for i in range(nx):
            for j in range(ny):
                rim = i in (0, nx - 1) or j in (0, ny - 1)
                if not (rim or (i < nx * .45 and j < ny * .6 - i * .3) or (i > nx * .7 and j > ny * .62)):
                    continue
                c = C[0] if j > ny * .72 else C[1] if j > ny * .55 else C[2] if (i * 7 + j * 3) % 5 else C[3]
                k.box(((i - nx / 2 + .5) * s, (j - ny / 2 + .5) * s, z + .001), (s * .97, s * .97, .002), Mat("paper", c * g.uniform(.75, 1.25), .5, wear=0, dirt=0), 0)
        for i in range(120 if not k.lod else 16):
            x, y = g.uniform(-W / 2 + .03, W / 2 - .03), g.uniform(-D / 2 + .03, D / 2 - .03)
            if abs(x) < .31 and abs(y) < .235 and not (abs(x) < .2 and abs(y) < .12):
                continue
            turned(k, (x, y, z + .0012), (.024, .021, .002), Mat("paper", C[int(g.integers(6))] * g.uniform(.7, 1.2), .5, wear=0, dirt=0), 0, rot=g.uniform(0, 90))
        with k.at(.30, .30, z), k.at(rz=8):
            k.box((0, 0, .020), (.26, .17, .040), Mat("paper", "#3a6a8a", .4, wear=.3), .002), k.box((0, -.0, .0405), (.22, .13, .001), Mat("paper", "#8ab0c8", .4), 0), k.box((0, -.03, .0412), (.22, .05, .001), Mat("paper", "#6f9a5a", .4), 0)
        paper_at(k, -.36, .30, z)
    elif n == 3:                                                                           # a board of squares, stacks of cards, dice, two beers
        k.box((0, 0, z + .003), (.50, .50, .006), Mat("paper", "#2f5a4a", .5, wear=.2), .001)
        P = [(-.21 + .06 * i, -.21) for i in range(8)] + [(.21, -.21 + .06 * i) for i in range(1, 8)] + [(.21 - .06 * i, .21) for i in range(1, 8)] + [(-.21, .21 - .06 * i) for i in range(1, 7)]
        for i, (x, y) in enumerate(P):
            k.box((x, y, z + .0065), (.054, .054, .001), Mat("paper", ["#e8dcc0", "#c4553a", "#e8b83a", "#5a8ab0", "#8fae6a"][i % 5], .5), 0)
            if i % 4 == 1:
                k.lathe(fillet([(0, z + .007), (.010, z + .007), (.004, z + .022), (.007, z + .030), (0, z + .036)], .001), Mat("wood_paint", ["#c4342a", "#2f6fb0", "#e8c43a", "#26282c"][(i // 4) % 4], .4), 10, c=(x, y, 0))
        for i, (x, y) in enumerate(((-.08, .06), (.08, -.05))):
            turned(k, (x, y, z + .016), (.066, .092, .020), Mat("paper", ["#a8281e", "#26386a"][i], .4), .001, rot=0)
        for i in range(2):
            turned(k, (.02 + .04 * i, -.10 - .02 * i, z + .014), (.015, .015, .015), Mat("plastic", "#efece2", .3), .002, rot=20 + 40 * i)
        for i in range(4):
            a = i * math.pi / 2
            for q in range(5):                                                             # a fan of cards before each player
                with k.at(.34 * math.sin(a), -.34 * math.cos(a), z + .002 + q * .0006, rz=math.degrees(a)), k.at(0, .03, 0, rz=(2 - q) * 13):
                    k.box((0, -.05, 0), (.055, .085, .0006), Mat("paper", "#2f5a4a" if q % 2 else "#efe9da", .4), 0)
        for x, y, i in ((.36, .30, 0), (-.36, -.30, 1)):
            with k.at(x, y, z):
                bottle(k, "beer", ["#5a3214", "#2a4a24"][i])
    elif n == 4:                                                                           # tea for dolls and a bear on two small chairs
        for x, y in ((-.18, -.12), (.18, -.12), (.0, .15)):
            plate(k, x, y, z, .045, "#e8a0b8", ("#c9883a", 3, .010), g), k.lathe(fillet([(0, z), (.012, z), (.020, z + .030), (.017, z + .029), (0, z + .02)], .001), Mat("ceramic", "#efece2", .15), 12, c=(x + .07, y + .02, 0))
        k.lathe(fillet([(0, z), (.030, z), (.040, z + .035), (.026, z + .062), (0, z + .072)], .008), Mat("ceramic", "#e8a0b8", .15), 18), k.tube([(.036, 0, z + .02), (.058, 0, z + .035), (.068, 0, z + .06)], [.008, .006, .004], Mat("ceramic", "#e8a0b8", .15), 7), k.tube(spline([(-.030, 0, z + .055), (-.060, 0, z + .050), (-.055, 0, z + .025), (-.036, 0, z + .018)], 3), .004, Mat("ceramic", "#e8a0b8", .15), 6)
        for s in (-1, 1):
            x = s * .56
            with k.at(x, 0, 0, rz=-90 * s):
                legs(k, .22, .22, .24, paint("#efe9dc"), .010, .01), k.box((0, 0, .25), (.27, .27, .020), paint("#efe9dc"), .004), k.box((0, .125, .42), (.27, .018, .09), paint("#efe9dc"), .004)
                for e in (-.10, .10):
                    k.box((e, .125, .34), (.022, .018, .20), paint("#efe9dc"), .002)
                c = cloth(["#a8783a", "#efe6d8"][s > 0], .97)
                with k.warp(lump(.008, .05, 2 + s)):                                        # who sits there
                    egg(k, (0, .03, .345), .072, .17, c, seg=14), egg(k, (0, .02, .475), .058, .11, c, seg=14)
                    for e in (-1, 1):
                        egg(k, (e * .045, .025, .525), .022, .040, c), k.tube([(e * .035, .0, .285), (e * .065, -.115, .275)], [.030, .027], c, 9), k.tube([(e * .06, .02, .39), (e * .105, -.055, .33)], [.022, .019], c, 8)
                        egg(k, (e * .020, -.036, .485), .0055, .010, DARK)
                    egg(k, (0, -.038, .462), .022, .028, cloth("#efe0c4")), egg(k, (0, -.060, .468), .007, .010, DARK)
    elif n == 5:                                                                           # trays with rows of seedlings, a bag of soil, labels
        for i in range(3):
            x = -.48 + i * .47
            k.box((x, .04, z + .020), (.42, .30, .040), Mat("plastic", "#1f2422", .6, dirt=.4), .004), k.box((x, .04, z + .0415), (.40, .28, .003), Mat("soil", "#3a2c1f", .97, dirt=0), 0)
            m = 70 if not k.lod else 24
            q = np.arange(m)
            P = np.column_stack([x - .175 + (q % 10) * .039, .04 - .115 + (q // 10) * .038, np.full(m, z + .042)]) + g.normal(0, .004, (m, 3)) * [1, 1, 0]
            for s in range(4):
                a = s * math.pi / 2 + g.uniform(0, 1, m)
                fol(k, P + [0, 0, .012 * (1 + i)], np.column_stack([np.cos(a), np.sin(a), 0 * a + .7]), [.028, .045, .060][i], [.5, .34, .20][i], (["#8fbf4a", "#5f9a44", "#9a5a72"][i],), curl=.4, shape=DROP, nt=1, share=.6, seed=9 + i * 4 + s)
            k.box((x + .17, -.10, z + .07), (.016, .002, .08), Mat("plastic", "#efece2", .5), 0)
        with k.at(.55, -.17, z), k.warp(lump(.012, .07, 2)):
            k.pillow((0, 0, .045), (.26, .18, .09), Mat("film", "#3f7a3a", .35, wear=.2, dirt=.4), .035, (7, 5, 3))
        k.box((-.10, -.20, z + .010), (.16, .035, .010), Mat("wood", "#b08a58", .7), .003), k.prism([(-.24, -.225), (-.18, -.218), (-.18, -.182), (-.24, -.175), (-.265, -.20)], z + .006, z + .009, STEEL, 0)
    elif n == 6:
        for i in range(2):
            with k.at(-.16 + i * .30, -.12 + .16 * i, z):
                paper_cup(k, f"cup_{i}", lid=i == 0, sleeve=True)
        with k.at(.10, -.10, z), k.at(rz=12):
            k.box((0, 0, .006), (.30, .20, .011), Mat("paper", "#dcd6c6", .9, wear=0), .001), k.decal("news_0", (0, 0, .0118), (0, 0, 1), w=.28)
        plate(k, -.22, .12, z, .085, "#efece2", ("#b8782c", 4, .024), g)
        with k.at(.26, .17, z):
            zz, _ = pot(k, .045, .07, "glazed", "#efe6d0")
            blooms(k, np.column_stack([g.normal(0, .025, (9, 2)), zz + g.uniform(.05, .10, 9)]), np.column_stack([g.normal(0, .4, (9, 2)), np.ones(9)]), .020, 8, ("#f0c03a", "#efe9dc"), cup=.2, wide=.5, eye="#8a5a1c", seed=3)
            fol(k, np.array([[0, 0, zz]] * 18), np.column_stack([g.normal(0, .8, (18, 2)), np.ones(18)]), .09, .16, ("#5f8a44",), curl=.4, shape=OVAL, nt=2, share=.6, seed=4)
    else:                                                                                  # jars of paint, wet pictures, brushes
        for i in range(6):
            x = -.42 + (i % 3) * .42
            y = -.13 + (i // 3) * .27
            with k.at(x, y, z + .0008, rz=g.uniform(-12, 12)):
                k.box((0, 0, 0), (.29, .20, .0008), Mat("paper", "#f1ede2", .9, wear=0), 0)
                for q in range(7 if not k.lod else 3):                                    # what small children paint: a sun, a house, blots
                    c = ["#e8c43a", "#c4342a", "#3a7ab0", "#5aa04a", "#26282c", "#e87aa0"][int(g.integers(6))]
                    a, r = g.uniform(0, TAU), g.uniform(.012, .038)
                    p = g.uniform(-1, 1, 2) * [.09, .055]
                    t = np.linspace(0, TAU, 13)[:-1]
                    k.prism(np.column_stack([p[0] + r * np.cos(t) * g.uniform(.6, 1.2, 12), p[1] + r * np.sin(t) * g.uniform(.6, 1.2, 12)]), .0004, .0009 + q * .0001, Mat("paint", c, .5, wear=0, dirt=0), 0)
        for i in range(7):
            x, y = -.52 + i * .17, -.0 + .02 * (i % 2)
            c = ["#c4342a", "#e8c43a", "#3a7ab0", "#5aa04a", "#efece2", "#e8703a", "#7a4a9a"][i]
            k.lathe(fillet([(0, z), (.026, z), (.026, z + .055), (.022, z + .062), (.022, z + .070), (.020, z + .070), (0, z + .045)], .002), Mat("ceramic", lin(c), .10, wear=0, dirt=0), 14, c=(x, y, 0))
            if i % 2 == 0:
                k.tube([(x, y, z + .03), (x + .035, y + .02, z + .17)], [.004, .003], Mat("wood_paint", "#c4553a", .4), 6)


def paper_at(k, x, y, z):
    with k.at(x, y, z):
        paper_cup(k, "cup_2", lid=False, sleeve=False)


@kind("crate_corner", 5, {}, "table", budget=9000, coarse=800)
def crate_corner(k):
    """where some always sit: a low table of a crate between two seats, on it dominoes, a radio, cards, a game of chess, a pan of sunflower seeds"""
    n, g = k.n, rng(k)
    P = lambda c: Mat("plastic", c, .5, wear=.45, dirt=.45)  # noqa: E731

    def milk(c, w=.33, h=.28):
        for i in range(4):
            for s in (-1, 1):
                k.box((0, s * (w / 2 - .006), .032 + i * (h - .05) / 3.2), (w, .012, .030 if i not in (0, 3) else .046), P(c), .002), k.box((s * (w / 2 - .006), 0, .032 + i * (h - .05) / 3.2), (.012, w - .024, .030 if i not in (0, 3) else .046), P(c), .002)
        for x in (-1, 0, 1):
            for s in (-1, 1):
                k.box((x * (w / 2 - .02), s * (w / 2 - .007), h / 2), (.034 if x else .022, .012, h), P(c), .002), k.box((s * (w / 2 - .007), x * (w / 2 - .02), h / 2), (.012, .034 if x else .022, h), P(c), .002)
        k.box((0, 0, h - .006), (w - .01, w - .01, .008), P(c), 0)
    C = ["#2f5a9a", "#c4342a", "#26282c", "#3a7a5a", "#d8a02a"]
    with k.at(rz=k.u(-8, 8)):
        if n in (0, 2):                                                                    # a board over the crate
            milk(C[n])
            k.box((0, 0, .289), (.72, .52, .018), Mat("plywood", "#b08c5e", .7, wear=.6, dirt=.4), .002, (3, 2, 1), grain=0)
            z = .298
        elif n == 3:
            k.box((0, 0, .20), (.50, .50, .40), OLD, .004, (3, 3, 2), grain=0), k.box((0, 0, .41), (.56, .56, .020), OLD, .003, (3, 3, 1), grain=0)
            z = .420
        elif n == 1:                                                                       # a cable drum
            for q in (.012, .43):
                k.lathe(fillet([(0, q - .012), (.34, q - .012), (.34, q + .012), (0, q + .012)], .003), OLD, 32)
            k.lathe([(.14, .02), (.14, .42)], OLD, 20)
            z = .442
        else:
            k.box((0, 0, .21), (.62, .42, .42), Mat("paint", "#5a6a5a", .5, wear=.7, dirt=.5), .012, (3, 2, 2)), k.box((0, -.211, .28), (.10, .006, .02), STEEL, .002)
            z = .421
    if n == 0:                                                                             # dominoes
        x, y, a = -.24, .06, 0
        for i in range(17 if not k.lod else 8):
            with k.at(x, y, z + .005, rz=a):
                k.box((0, 0, 0), (.048, .024, .009), Mat("ceramic", "#ece4d0", .3, wear=.1), .0015), k.box((0, 0, .0047), (.001, .020, .0004), DARK, 0, detail=True)
                for s in (-1, 1):
                    for q in range(int(g.integers(1, 5))):
                        k.lathe([(0, .0052), (.0022, .0052), (.0022, .0045)], DARK, 5, c=(s * .012 + (q % 2 - .5) * .009, (q // 2 - .5) * .009, 0), detail=True)
            x += .051 * math.cos(math.radians(a))
            y += .051 * math.sin(math.radians(a))
            if i in (7,):
                a, x, y = -90, x - .015, y - .015
            elif i == 10:
                a, x, y = 180, x - .038, y + .012
        for s in (-1, 1):
            for i in range(5):
                k.box((-.13 + i * .030, s * .21, z + .012), (.024, .009, .046), Mat("ceramic", "#ece4d0", .3), .0015)
    elif n == 1:                                                                           # a radio, cards, two cans
        with k.at(.0, .14, z, rz=-12):
            k.box((0, 0, .085), (.30, .085, .17), Mat("plastic", "#26282c", .5, wear=.4, dirt=.3), .012, (3, 1, 2)), k.box((0, -.0435, .115), (.20, .002, .035), Mat("ceramic", "#e8dcb0", .2), 0), k.tube(spline([(-.12, 0, .165), (-.11, 0, .205), (.11, 0, .205), (.12, 0, .165)], 4), .007, DARK, 6)
            for x in (-.085, .085):
                with k.at(x, -.043, .055, rx=90):
                    k.lathe([(0, .006), (.038, .003), (.040, 0)], Mat("steel", "#6a6c6c", .5), 18)
            k.tube([(.13, .02, .17), (.20, .02, .55)], [.003, .0015], STEEL, 5)
        for i in range(9):
            turned(k, (-.10 + .028 * i + g.uniform(-.02, .02), -.09 + .03 * math.sin(i * 2), z + .001 + i * .0004), (.058, .086, .0006), Mat("paper", "#efe9da" if i % 3 else "#a8281e", .4), 0, rot=g.uniform(-60, 60))
        for i in range(3):
            can(k, f"can_{i}", -.22 + i * .19, .05 - .20 * (i == 2), z)
    elif n == 2:                                                                           # cards in two hands and a pile, an ashtray, coins
        for s in (-1, 1):
            for q in range(6):
                with k.at(s * .24, 0, z + .0012 + q * .0006, rz=90 * s + (q - 2.5) * 12):
                    k.box((0, .02, 0), (.058, .086, .0006), Mat("paper", "#2f4a7a" if s > 0 else "#efe9da", .4), 0)
        k.box((0, .10, z + .009), (.060, .088, .016), Mat("paper", "#2f4a7a", .4), .001), turned(k, (.0, -.06, z + .001), (.060, .088, .0008), Mat("paper", "#efe9da", .4), 0, rot=14)
        k.lathe(fillet([(0, z), (.055, z), (.06, z + .022), (.050, z + .022), (.044, z + .006), (0, z + .006)], .002), Mat("ceramic", "#8a5a2a", .08), 20, c=(.18, .18, 0))
        for i in range(9 if not k.lod else 3):
            k.lathe([(0, z + .002), (.011, z + .002), (.011, z)], STEEL if i % 3 else Mat("steel", "#a8683a", .4), 10, c=(-.04 + .025 * (i % 4), -.17 + .02 * (i // 4), 0))
        with k.at(-.26, .18, z):
            paper_cup(k, "cup_3", lid=True)
    elif n == 3:                                                                           # chess
        s = .052
        k.box((0, 0, z + .007), (s * 8 + .04, s * 8 + .04, .014), Mat("wood_finish", "#5a3a22", .4, wear=.3), .003)
        for i in range(8):
            for j in range(8):
                if (i + j) % 2:
                    k.box(((i - 3.5) * s, (j - 3.5) * s, z + .0143), (s, s, .0008), Mat("wood_finish", "#d8bd8a", .4), 0)
        for i, (x, y, h, c) in enumerate([(0, 0, .042, 1), (1, 1, .030, 1), (2, 1, .030, 1), (3, 3, .030, 1), (5, 1, .030, 1), (6, 0, .060, 1), (6, 1, .030, 1), (7, 1, .030, 1), (4, 0, .055, 1), (2, 2, .040, 1), (5, 2, .042, 1),
                                          (0, 6, .030, 0), (1, 6, .030, 0), (3, 4, .030, 0), (5, 6, .030, 0), (6, 6, .030, 0), (7, 5, .030, 0), (6, 7, .060, 0), (3, 7, .055, 0), (5, 7, .042, 0), (4, 5, .040, 0), (0, 7, .042, 0)]):
            r = .011 + h * .06
            k.lathe(fillet([(0, 0), (r, 0), (r, .006), (r * .5, .012), (r * .42, h * .6), (r * .75, h * .66), (r * .55, h * .78), (r * .6, h * .86), (0, h)], .001), Mat("wood_finish", "#e8d6ac" if c else "#2e2019", .4), 10, c=((x - 3.5) * s, (y - 3.5) * s, z + .0147))
    else:                                                                                  # seeds, tea in a flask, a paper
        k.lathe(fillet([(0, z), (.10, z), (.13, z + .035), (.134, z + .035), (.098, z + .004), (0, z + .004)], .002), STEEL, 26, c=(.10, .02, 0)), k.lathe([(0, z + .024), (.08, z + .018), (.115, z + .012)], Mat("soil", "#4a443a", .8), 20, c=(.10, .02, 0))
        k.lathe(fillet([(0, z), (.040, z), (.040, z + .19), (.030, z + .21), (.030, z + .25), (0, z + .25)], .004), Mat("paint", "#3a5a8a", .3, .3, wear=.4), 20, c=(-.20, .08, 0))
        for x, y in ((-.10, -.10), (.23, -.12)):
            k.lathe(fillet([(0, z), (.018, z), (.030, z + .045), (.027, z + .044), (0, z + .03)], .001), Mat("ceramic", "#c9d8d4", .1), 14, c=(x, y, 0))
        with k.at(-.02, .13, z, rz=14):
            k.box((0, 0, .004), (.26, .17, .007), Mat("paper", "#dcd6c6", .9), .001), k.decal("news_1", (0, 0, .0078), (0, 0, 1), w=.24)
    for s, m in ((-1, (n + 1) % 3), (1, (n + 2) % 3)):                                      # what one sits on
        with k.at(s * .68, k.u(-.05, .05), 0, rz=k.u(-14, 14)):
            if m == 0:
                milk(C[(n + 2 + (s > 0)) % 5]), k.pillow((0, 0, .30), (.32, .32, .055), cloth(["#8a4a3a", "#4a5a6a"][s > 0]), .024, (6, 6, 2), puff=.01)
            elif m == 1:                                                                   # a bucket upside down
                k.lathe(fillet([(.155, .0), (.152, .03), (.146, .03), (.130, .36), (0, .365)], .004), Mat("plastic", "#e8e4d8" if s > 0 else "#e8641c", .5, wear=.5, dirt=.5), 28)
            else:                                                                          # a stool of three legs
                for q in range(3):
                    a = q * TAU / 3 + .4
                    k.tube([(.19 * math.cos(a), .19 * math.sin(a), 0), (.10 * math.cos(a), .10 * math.sin(a), .43)], [.013, .017], OLD, 8)
                k.lathe(fillet([(0, .42), (.155, .42), (.16, .445), (.14, .455), (0, .450)], .005), OLD, 24)


@kind("painter_corner", 4, {}, "table", budget=8000, coarse=600)
def painter_corner(k):
    """somebody paints the houses across the street: easel, stool, box of colours; the picture is of a street of San Francisco"""
    n, g = k.n, rng(k)
    m = Mat("wood_finish", ["#a87a48", "#7a5030", "#c9a878", "#8a6a48"][n], .5, wear=.4, dirt=.2)
    for a, b in (((-.30, -.12, 0), (-.04, .02, 1.50)), ((.30, -.12, 0), (.04, .02, 1.50)), ((0, .46, 0), (0, .04, 1.44))):
        k.beam(a, b, .032, .020, m, (0, -1, 0) if a[1] < 0 else (0, 1, 0), .002)
    k.box((0, -.075, .72), (.56, .045, .024), m, .002, grain=0), k.beam((-.17, -.055, .58), (.17, -.055, .58), .022, .014, m, (0, -1, 0), .001)
    W, H = k.each([(.60, .45), (.45, .60), (.70, .40), (.50, .50)])
    with k.at(0, -.080, .735, rx=-6.5):
        k.box((0, .010, H / 2), (W, .018, H), Mat("canvas", "#e8e2d2", .9, wear=0, dirt=.1), .002)
        with k.at(0, 0, H / 2, rx=90):                                                     # the picture itself: sky, hill, a row of gabled houses, a street
            sky = [("#a9c4d4", "#d8dcd4"), ("#e0b48a", "#c98a7a"), ("#c9d0d0", "#b8c0c0"), ("#7aa8c8", "#c4d8dc")][n]
            for i in range(6):
                f = i / 5
                y0 = -H * .10 + (H * .60) * i / 6
                k.box((0, y0 + H * .05, .0004), (W, H * .10 + .002, .0008), Mat("paint", lin(sky[1]) * (1 - f) + lin(sky[0]) * f, .55, wear=0, dirt=0), 0)
            hill = [(-W / 2, -H * .12)] + [(x * W, H * (.02 + .10 * math.sin(x * 5 + n * 1.7) + .03 * math.sin(x * 17))) for x in np.linspace(-.5, .5, 12)] + [(W / 2, -H * .12)]
            k.prism(hill, .0009, .0014, Mat("paint", ["#8a9a7a", "#7a5a6a", "#9aa49a", "#7f9a6a"][n], .6, wear=0, dirt=0), 0)
            x, i = -W / 2, 0
            while x < W / 2 - .01:
                w = min(g.uniform(.06, .10), W / 2 - x)
                h0, c = H * g.uniform(.20, .32), ["#d8c9a0", "#c98a72", "#8fa8b0", "#e0d8c8", "#a8b890", "#c4a8b8"][(i * 5 + n) % 6]
                b = -H * .26 + H * .10 * (x / W)
                k.prism([(x, b), (x + w, b), (x + w, b + h0), (x + w / 2, b + h0 + w * (.42 if i % 3 else .0)), (x, b + h0)], .0014, .0022, Mat("paint", lin(c) * g.uniform(.85, 1.1), .55, wear=0, dirt=0), 0)
                for r in range(2):
                    for q in (.30, .70):
                        k.box((x + w * q, b + h0 * (.35 + .36 * r), .0024), (w * .19, h0 * .17, .0006), Mat("paint", "#3a4450", .5, wear=0), 0, detail=r > 0)
                x += w
                i += 1
            k.prism([(-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, -H * .21), (-W / 2, -H * .31)], .0012, .0018, Mat("paint", ["#8a8a88", "#6a5a62", "#9a9c9a", "#7a7f84"][n], .6, wear=0, dirt=0), 0)
            for i in range(26 if not k.lod else 0):                                        # strokes left thick
                p, q = g.uniform(-W * .45, W * .45), g.uniform(-H * .45, H * .45)
                turned(k, (p, q, .0026), (g.uniform(.012, .04), g.uniform(.004, .009), .0012), Mat("paint", lin(["#e8e0cc", "#a9b8a0", "#c9a07a", "#6a7a8a"][i % 4]), .5, wear=0), 0, rot=g.uniform(-25, 25), detail=True)
    with k.at(.56, .02, 0, rz=30):                                                         # a small table with the colours
        legs(k, .26, .20, .52, m, .010, .05), k.box((0, 0, .53), (.38, .28, .016), m, .003, grain=0)
        k.box((-.03, 0, .5395), (.28, .19, .004), Mat("wood", "#a87a48", .5), .001)
        for i in range(9):
            with k.warp(lump(.006, .015, i)):
                k.lathe([(0, .543), (.013, .543), (.008, .551), (0, .553)], Mat("paint", ["#c4342a", "#e8c43a", "#3a6ab0", "#efece2", "#5a3a22", "#4f8a4a", "#e8903a", "#26282c", "#8a5ac0"][i], .3, wear=0, dirt=0), 8, c=(-.14 + (i % 5) * .052, .06 - (i // 5) * .11, 0))
        k.lathe(fillet([(0, .538), (.030, .538), (.032, .63), (.029, .63), (0, .55)], .002), Mat("ceramic", "#a9bcb8", .06), 16, c=(.15, .07, 0))
        for i in range(6):
            a = i * 1.1
            k.tube([(.15, .07, .56), (.15 + .035 * math.cos(a), .07 + .035 * math.sin(a), .75 + .02 * (i % 3))], [.0035, .003], Mat("wood_paint", ["#c4553a", "#26282c", "#d8bd8a"][i % 3], .4), 5)
    with k.at(-.12, -.62, 0, rz=10):                                                       # a stool of canvas
        for s in (-1, 1):
            k.tube([(-.17, s * .14, 0), (.17, s * .14, .42)], .011, m, 8), k.tube([(.17, s * .125, 0), (-.17, s * .125, .42)], .011, m, 8)
        k.grid(lambda u, v: np.column_stack([(u - .5) * .36, (v - .5) * .30, .425 - .045 * np.sin(u * math.pi)]), 8, 2, Mat("canvas", ["#4a6a5a", "#8a3a2a", "#3a4a6a", "#c9a24a"][n], .85, dirt=.3), thick=.003)


@kind("dog_bar", 5, {}, "give", budget=5500, coarse=360)
def dog_bar(k):
    """water and biscuits for dogs that pass: a bowl on a mat, a jar on a crate, two sizes of bowl in a stand, a bucket with balls"""
    n, g = k.n, rng(k)
    st = Mat("steel", "#b4b8b8", .25, 1, wear=.2, dirt=.2)

    def bowl(x, y, z, r, m, water=True):
        k.lathe(fillet([(r * .92, z), (r, z + .006), (r * .86, z + .062), (r * .82, z + .062), (r * .74, z + .012), (0, z + .010)], .003), m, 26, c=(x, y, 0))
        k.lathe([(0, z + .042), (r * .79, z + .042)], Mat("ceramic", "#6f7a7a", .03, wear=0, dirt=0, dust=0), 22, c=(x, y, 0)) if water else None
    if n in (0, 3):
        k.box((-.02, -.02, .003), (.62, .36, .005), Mat("rubber", ["#4a5a5a", "", "", "#7a5a4a"][n], .85, dirt=.5), .002, (4, 3, 1))
        bowl(-.16, -.02, .005, .125, [Mat("ceramic", "#3a6a8a", .15), 0, 0, st][n]), bowl(.15, -.02, .005, .085, [Mat("ceramic", "#e8dcc4", .15), 0, 0, st][n])
    if n == 1:                                                                             # a crate as a counter, a jar of biscuits
        crate(k, .46, .30, .34, PINE, 3), k.box((0, 0, .348), (.50, .34, .016), PINE, .002, grain=0)
        k.lathe(fillet([(0, .357), (.065, .357), (.070, .37), (.070, .50), (.050, .53), (0, .53)], .005), Mat("ceramic", "#c9b48a", .10), 22, c=(.10, .03, 0)), k.lathe(fillet([(.054, .53), (.056, .555), (0, .558)], .003), Mat("steel", "#8a8c8c", .4), 20, c=(.10, .03, 0))
        for i in range(8 if not k.lod else 3):                                             # biscuits like bones
            with k.at(-.14 + .045 * (i % 3), .02 + .05 * (i // 3) - .04, .360 + .006 * (i % 2), rz=i * 47):
                k.box((0, 0, 0), (.040, .013, .010), Mat("leather", "#b07a3c", .9), .003)
                for e in (-1, 1):
                    for q in (-1, 1):
                        egg(k, (e * .021, q * .007, 0), .008, .011, Mat("leather", "#b07a3c", .9), seg=7)
        bowl(-.42, -.05, 0, .13, st)
    if n == 2:
        k.box((0, 0, .17), (.56, .28, .020), OLD, .003, grain=0)
        for x in (-1, 1):
            k.box((x * .26, 0, .08), (.022, .26, .16), OLD, .002, grain=2)
        bowl(-.135, 0, .150, .115, st), bowl(.135, 0, .150, .115, st)
    if n == 4:                                                                             # a zinc tub full of tennis balls to borrow
        k.lathe(fillet([(0, .01), (.15, .01), (.155, 0), (.19, .22), (.198, .222), (.196, .230), (.182, .226), (.146, .016), (0, .016)], .003), Mat("galv", "#9fa4a4", .45, wear=.3, dirt=.4), 30, c=(-.12, 0, 0))
        k.lathe([(0, .13), (.166, .13)], Mat("galv", "#6f7272", .6), 20, c=(-.12, 0, 0))
        heap_at = lambda c: egg(k, (c[0] - .12, c[1], c[2]), .033, .066, cloth(lin("#c4d83a") * g.uniform(.6, 1.1), dirt=.4), seg=11)  # noqa: E731
        heap(k, .25, .25, .13, .033, 17 if not k.lod else 8, g, heap_at, .05)
        bowl(.24, -.04, 0, .12, Mat("ceramic", "#c4553a", .15))
    t = k.each([("DOG BAR", "open all day"), ("biscuits", "one per dog"), ("H2O", "for pups"), ("thirsty?",), ("BORROW", "A BALL")])
    x, y, z = k.each([(-.02, .19, 0), (-.05, -.172, .10), (0, .148, .18), (.0, .19, 0), (.24, .14, 0)])
    with k.at(x, y, z, rx=-5):
        sign(k, t, .30, .21, [paint("#2a3a34"), Mat("paper", "#efe9da", .8), paint("#e8dcc0"), Mat("cardboard", CARD[2], .9), paint("#2a3a4a")][n], ["CaveatBrush", "GochiHand", "PermanentMarker"][n % 3], (["#f0ecdc", "#2b4a66", "#2f5a4a", "#1b1b1d", "#f0c03a"][n],), None, None, .008)
        k.box((0, .05, .05), (.02, .10, .10), OLD, .001) if n in (0, 3, 4) else None


@kind("cat_corner", 4, {}, "give", budget=5500, coarse=380)
def cat_corner(k):
    """for the cat of the block: a small house of foam or wood, bowls, a blanket"""
    n, g = k.n, rng(k)
    c = [Mat("foam", "#e2e0d8", .9, wear=.1, dirt=.4), paint("#7a9aa8"), Mat("plastic", "#3a4a5a", .5, wear=.3, dirt=.4), OLD][n]
    W, D, H = k.each([(.58, .42, .36), (.50, .44, .38), (.60, .44, .34), (.52, .42, .36)])
    r = .085
    t = np.linspace(0, TAU, 17)[:-1]
    with k.at(0, -D / 2 + .012, H / 2, rx=90):
        k.prism([(-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, H / 2), (-W / 2, H / 2)], -.012, .012, c, .002, holes=[np.column_stack([-.10 + r * np.cos(t), -.03 + r * np.sin(t)])])
    k.box((0, D / 2 - .012, H / 2), (W, .024, H), c, .002)
    for x in (-1, 1):
        k.box((x * (W / 2 - .012), 0, H / 2), (.024, D - .048, H), c, .002)
    k.box((0, 0, .012), (W - .05, D - .05, .024), c, 0)
    k.pillow((-.05, .02, .055), (W * .7, D * .7, .07), Mat("straw", "#c9a860", .95, wear=0, dirt=.1), .03, (8, 6, 2), noise=.01)
    if n in (1, 3):                                                                        # a roof of two sides
        for e in (-1, 1):
            with k.at(e * W * .27, 0, H + .075, ry=e * 27):
                k.box((0, 0, 0), (W * .66, D + .10, .016), [0, paint("#a8443a"), 0, Mat("asphalt" if False else "rubber", "#4a4a48", .95, dirt=.4)][n], .002, (2, 2, 1))
        with k.at(0, -D / 2 + .012, H, rx=90):
            k.prism([(-W / 2, 0), (W / 2, 0), (0, W * .25)], -.010, .010, c, .001), k.prism([(-W / 2, 0), (W / 2, 0), (0, W * .25)], -D + .015, -D + .035, c, .001)
    else:
        k.box((0, 0, H + .014), (W + .02, D + .02, .028), c, .005)
        k.box((.04, .0, H + .040), (.20, .10, .06), Mat("terracotta", "#8a4833", .95, dirt=.5), .004) if n == 0 else None
    words(k, k.each(["MIAU", "tiger", "nap time", "cat hotel"]), "GochiHand", .075, "#26282c" if n in (0, 1) else "#efe6d0", .13, -D / 2 - .0012, H * .62, .20)
    for i, x in enumerate((W / 2 + .13, W / 2 + .30)):
        k.lathe(fillet([(.066, 0), (.070, .005), (.058, .040), (.054, .040), (.048, .010), (0, .008)], .002), Mat("ceramic", ["#e8dcc4", "#c4553a", "#5a8a9a", "#efece2"][n], .15), 20, c=(x, -.10 + .03 * i, 0))
        k.lathe([(0, .026), (.052, .026)], Mat("ceramic", "#6f7a7a", .03, wear=0, dirt=0) if i else Mat("soil", "#7a4a2c", .9), 16, c=(x, -.10 + .03 * i, 0))


@kind("stone_stack", 5, {}, "tiny", budget=4000, coarse=300)
def stone_stack(k):
    """stones from the beach that somebody has balanced on each other"""
    n, g = k.n, rng(k)
    for q in range([1, 3, 2, 4, 1][n]):
        x, y, m = [(0, 0), (.24, .05), (-.23, .07), (.05, -.20)][q] + ([6, 5, 7, 4, 8][n] - q,)
        z, r = 0, [.10, .085, .11, .07, .13][n] * (1 - .16 * q)
        for i in range(m):
            h = r * g.uniform(.42, .75)
            c = lin(["#8f8d86", "#6f7274", "#a89a84", "#5a5c5c", "#b4aea2", "#8a7468"][int(g.integers(6))]) * g.uniform(.8, 1.1)
            sd = int(g.integers(9999))
            with k.at(x + g.uniform(-.012, .012), y + g.uniform(-.012, .012), z + h / 2, rz=g.uniform(0, 360), rx=g.uniform(-3, 3)), k.warp(lambda V, sd=sd, r=r: V + vnoise3(V, r * 1.3, sd, 1) * r * .16 * [1, 1, .35]):
                t = np.linspace(-math.pi / 2, math.pi / 2, 9 if not k.lod else 5)
                k.lathe(np.column_stack([r * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .75, h / 2 * np.sin(t) * 1.02]), Mat("concrete", c, .7, wear=.05, dirt=.15, scale=.5), 18, least=6, sy=g.uniform(.72, .95), sharp=100)
            z += h * .97
            r *= g.uniform(.74, .92)


@kind("wish_line", 4, {}, "tiny", scale=(.97, 1.03), budget=8500, coarse=500)
def wish_line(k):
    """two sticks, cords between them, and a hundred tags with what people wish for; pens in a tin"""
    n, g = k.n, rng(k)
    W, H = k.each([(1.10, 1.45), (.95, 1.35), (1.25, 1.50), (.80, 1.40)])
    m = [Mat("wood", "#a8875c", .8, dirt=.4), paint("#efe9dc"), Mat("straw", "#c9b070", .7), OLD][n]
    for s in (-1, 1):
        k.box((s * W / 2, 0, .03), (.07, .40, .06), OLD if n != 1 else m, .004, grain=1), k.tube([(s * W / 2, 0, .03), (s * W / 2, 0, H)], .019, m, 9)
        for t in (-1, 1):
            k.beam((s * W / 2, t * .17, .05), (s * W / 2, 0, .34), .024, .014, OLD if n != 1 else m, (1, 0, 0), .001)
    k.tube([(-W / 2 - .05, 0, H - .03), (W / 2 + .05, 0, H - .03)], .016, m, 9)
    C = [["#e8d8b0"], ["#e87aa0", "#f0c03a", "#5ab0c8", "#8fc06a", "#efe9dc"], ["#c4342a", "#e8b83a"], ["#efe9dc", "#c9d8e0"]][n]
    L = [H - .22, H - .47, H - .72, H - .97][: 4 if n != 3 else 3]
    for z in L:
        u = np.linspace(-.5, .5, 15)
        k.tube(np.column_stack([u * W, 0 * u, z - .035 * (1 - (2 * u) ** 2)]), .0022, Mat("fleece", "#b8a078", .95), 4)
        x = -W / 2 + .06
        while x < W / 2 - .04:
            w, h = g.uniform(.030, .050), g.uniform(.065, .115)
            zz = z - .035 * (1 - (2 * x / W) ** 2)
            a, b = g.normal(0, 9), g.normal(0, 24)
            with k.at(x, 0, zz, ry=a, rz=b):
                k.tube([(0, 0, 0), (0, 0, -.025)], .0008, Mat("fleece", "#d8ccb0", .95), 3, detail=True)
                k.grid(lambda u, v: np.column_stack([(u - .5) * w, .006 * np.sin(v * 2 + x * 40), -.022 - h * v]), 1, 3, Mat("paper", lin(C[int(g.integers(len(C)))]) * g.uniform(.9, 1.05), .85, wear=0, dirt=.12), thick=.0005)
                for q in range(3 if not k.lod else 0):                                      # a few words
                    k.box((g.uniform(-.004, .004), -.0032 + .006 * math.sin((.35 + q * .22) * 2 + x * 40), -.022 - h * (.32 + q * .2)), (w * g.uniform(.4, .75), .0004, .0022), Mat("paint", ["#26386a", "#1b1b1d", "#7a2a3a"][int(g.integers(3))], .7), 0, detail=True)
            x += w + g.uniform(.004, .022) if not k.lod else w * 2
    with k.at(0, -.022, H - .03):
        k.box((0, 0, 0), (.44, .010, .12), m if n != 2 else PINE, .002, grain=0), words(k, k.each(["WISHING TREE", "make a wish", "WISHES", "I hope that ..."]), "CaveatBrush", .065, "#1f3a34" if n else "#5a2a1a", 0, -.0062, 0, .38)
    k.lathe(fillet([(0, .06), (.035, .06), (.035, .16), (.032, .16), (0, .08)], .001), Mat("paint", "#5a8a7a", .4, .2, wear=.4), 16, c=(-W / 2, -.12, 0))
    for i in range(5):
        k.tube([(-W / 2, -.12, .08), (-W / 2 + .02 * math.cos(i * 1.3), -.12 + .02 * math.sin(i * 1.3), .21)], .0035, Mat("plastic", ["#26386a", "#c4342a", "#1b1b1d"][i % 3], .4), 5)


@kind("poem_post", 6, {}, "tiny", scale=(.98, 1.03), budget=5000, coarse=380)
def poem_post(k):
    """a box with a window on a post before the garden: a poem for the week, seeds to take, a photograph of the street in 1920, pictures by a child, news of the block"""
    n, g = k.n, rng(k)
    c = [paint("#3a5a4a"), Mat("wood", "#a8754a", .7, wear=.2, dirt=.4), paint("#c4553a"), paint("#2f4a6a"), OLD, paint("#e0b23a")][n]
    W, H, D, z = k.each([(.34, .42, .07, 1.05), (.42, .34, .09, 1.02), (.36, .46, .07, 1.00), (.52, .38, .08, 1.02), (.30, .38, .16, 1.00), (.40, .32, .10, .96)])
    k.box((0, .02, z / 2), (.075, .075, z), c if n != 1 else OLD, .004, grain=2)
    k.lathe(fillet([(0, 0), (.17, 0), (.17, .05), (.10, .07), (0, .07)], .008), Mat("concrete", "#9a978c", .95, dirt=.5), 20, c=(0, .02, 0))
    with k.at(0, 0, z, rx=-9 if n not in (4,) else 0):
        k.box((0, D * .5 - .006, H / 2), (W, .012, H), c, .002, grain=2)
        for s in (-1, 1):
            k.box((s * (W / 2 - .012), 0, H / 2), (.024, D, H), c, .002, grain=2)
        for e in (.012, H - .012):
            k.box((0, 0, e), (W - .048, D, .024), c, .002, grain=0)
        for i in range(2):
            with k.at((i - .5) * W * .54, -.005, H + .030 + 0 * i, ry=(i - .5) * 34):
                k.box((0, 0, 0), (W * .62, D + .07, .014), c.but(tint=c.tint * .75), .002, grain=1)
        y = D / 2 - .014
        if n in (0, 5):                                                                    # lines of a poem, typed
            k.box((0, y, H / 2), (W - .07, .002, H - .06), Mat("paper", "#f1ede0", .8, wear=0, dirt=.05), 0)
            t = ("FOG", "it comes to dinner", "without being asked", "sits on the hill", "and says nothing") if n == 0 else ("the gate", "still sings", "when you leave")
            for i, a in enumerate(t):
                words(k, a, "CaveatBrush" if i == 0 else "GochiHand", .030 if i == 0 else .022, "#26282c", 0, y - .0016, H * .78 - i * (H * .15 if n == 0 else H * .22), (W - .11) * (.5 if i == 0 else .9), deep=.0003)
        elif n == 3:                                                                       # notes from the block on cork
            k.box((0, y, H / 2), (W - .05, .004, H - .05), Mat("chipboard", "#b08a5a", .95, wear=0), 0)
            for i in range(7):
                note(k, i % 8, (-.18 + (i % 4) * .115, y - .0025, H * (.70 if i < 4 else .32) + .01 * (i % 2)), (0, -1, 0), .095, g.uniform(-8, 8))
        elif n == 2:                                                                       # what a child has painted
            k.box((0, y, H / 2), (W - .07, .002, H - .07), Mat("paper", "#f4f0e4", .9, wear=0), 0)
            with k.at(0, y - .0012, H / 2, rx=90):
                k.prism([(-.10, -.10), (.02, -.10), (.02, .0), (-.04, .06), (-.10, .0)], 0, .0004, Mat("paint", "#c4342a", .6), 0), k.box((-.04, -.07, .0006), (.024, .06, .0004), Mat("paint", "#5a3a22", .6), 0)
                k.lathe([(0, .0008), (.030, .0008), (.030, 0)], Mat("paint", "#f0c03a", .6), 16, c=(.08, .10, 0)), k.box((0, -.125, .0004), (W - .09, .045, .0004), Mat("paint", "#5aa04a", .6), 0)
                for i in range(8):
                    a = i * TAU / 8
                    k.beam((.08 + .036 * math.cos(a), .10 + .036 * math.sin(a), .0005), (.08 + .056 * math.cos(a), .10 + .056 * math.sin(a), .0005), .005, .0005, Mat("paint", "#f0c03a", .6), (0, 0, 1), 0)
                k.lathe([(0, .0009), (.016, .0009), (.016, 0)], Mat("paint", "#c98f62", .6), 12, c=(.075, -.03, 0)), k.beam((.075, -.045, .0006), (.075, -.105, .0006), .024, .0005, Mat("paint", "#3a6ab0", .6), (0, 0, 1), 0)
        elif n == 1:                                                                       # the street a hundred years ago
            k.box((0, y, H / 2), (W - .05, .003, H - .05), Mat("paper", "#b8a888", .5, wear=0), 0)
            with k.at(0, y - .0016, H / 2 + .02, rx=90):
                for i in range(7):
                    w = .042
                    h0 = g.uniform(.07, .12)
                    x = -.147 + i * .049
                    k.prism([(x - w / 2, -.08), (x + w / 2, -.08), (x + w / 2, -.08 + h0), (x, -.08 + h0 + .022 * (i % 3 > 0)), (x - w / 2, -.08 + h0)], 0, .0005, Mat("paper", lin("#6a5a44") * g.uniform(.7, 1.6), .5), 0)
                    k.box((x, -.08 + h0 * .55, .0007), (.012, h0 * .3, .0003), Mat("paper", "#2e261c", .5), 0)
                k.box((0, -.098, .0004), (.35, .034, .0004), Mat("paper", "#8a7a60", .5), 0)
            words(k, "THIS STREET IN 1919", "CaveatBrush", .020, "#2a2018", 0, y - .0028, .055, W - .12, deep=.0003)
        else:                                                                              # packets of seeds
            for i in range(9):
                x, zz = -.085 + (i % 3) * .085, .035 + (i // 3) * .115
                turned(k, (x, -.01, zz + .045), (.066, .012, .090), Mat("paper", ["#e8d8a0", "#b8d0a8", "#e8b8a8", "#c9c0dc"][i % 4], .8), .001, rot=0), k.lathe([(0, .001), (.018, .001), (.018, 0)], Mat("paint", ["#e8703a", "#c4342a", "#8a5ac0", "#e8c43a"][(i * 3) % 4], .6), 10, c=(x, -.0165, zz + .055), sy=1) if False else None
                k.box((x, -.0168, zz + .052), (.040, .0008, .040), Mat("paint", ["#e8703a", "#c4342a", "#8a5ac0", "#5a9a4a"][(i * 3) % 4], .6), 0)
                k.box((x, -.0168, zz + .018), (.044, .0008, .008), Mat("paint", "#3a3a3a", .6), 0)
            for i in range(2):
                k.box((0, 0, .025 + .115 * (i + 1)), (W - .05, D * .8, .008), c, .001)
        if n != 4:
            k.box((0, -D / 2 + .006, H / 2), (W - .04, .002, H - .04), Mat("ceramic", "#c9d4d2", .03, wear=0, dirt=0, dust=0), 0) if False else None
    if n in (0, 4, 5):
        with k.at(0, -.05, z - .13):
            k.box((0, 0, 0), (.26, .010, .085), c.but(tint=c.tint * 1.2), .002), words(k, ["POEM OF THE WEEK", "", "", "", "SEEDS - take some", "a poem for you"][n], "CaveatBrush", .034, "#f2ead6" if n != 5 else "#3a2a1a", 0, -.0062, 0, .22)
