"""What comes to a door in the morning, what one block keeps together (a chest for the big quake, a cupboard to swap things, a board with the word of the day), a cable from the house to the car at the kerb,
mirrors at garages. Where the loose ones stand: pipeline/items_stories.py."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise
from itemparts import carton, lump
from recipes_doorstep import BAR
from recipes_flora import blooms, fol
from recipes_goods import words
from recipes_litter import OVAL
from recipes_pastime import CARD, DARK, OLD, PINE, STEEL, cloth, crate, egg, paint, rng, sign

KRAFT = Mat("cardboard", "#b8935f", .85, wear=.4, dirt=.3, var=.05)


@kind("door_delivery", 9, {"stoop": 5}, "deliveries", budget=7600, coarse=460)
def door_delivery(k):
    """the farm's box, flowers in paper, milk, three bottles, the cleaner's bag, the week's meals, napkins and nappies, a cake, a plant with a ribbon"""
    n, g = k.n, rng(k)
    if n == 0:
        crate(k, .46, .32, .24, PINE, 3)
        k.box((0, 0, .10), (.42, .28, .01), Mat("paper", "#d8ccb0", .9, wear=0), 0)
        for i, (x, y, r, h, c) in enumerate(((-.13, -.07, .050, .10, "#c8321e"), (-.03, -.09, .046, .09, "#d0401e"), (.07, -.08, .040, .075, "#e0a02a"), (-.09, .04, .058, .10, "#6a3a5a"), (.02, .02, .040, .16, "#2c2038"))):
            egg(k, (x, y, .11 + h / 2), r, h, Mat("ceramic", c, .3, wear=0, dirt=.05), seg=11)
        for i in range(7):                                                                  # carrots with their green over the edge
            with k.at(.10 + .012 * i, .02 + .010 * (i % 3), .15 + .012 * (i % 2), rx=-68, rz=-20 + i * 5):
                k.lathe([(0, -.08), (.006, -.075), (.013, 0), (.014, .055), (.006, .062), (0, .063)], Mat("leather", "#e0701e", .5, wear=0, dirt=.15), 7, least=4)
        m = 170
        C = np.column_stack([g.normal(.14, .035, m), g.normal(.10, .03, m), g.uniform(.20, .23, m)])
        fol(k, C, np.column_stack([g.normal(.1, .5, m), g.normal(.6, .4, m), g.uniform(.2, 1, m)]), .10, .10, ("#5f9a3c", "#6fae48"), curl=.5, shape=OVAL, nt=2, share=.3, seed=3)
        for j in range(3):                                                                  # a head of lettuce
            a = np.arange(26) * 2.39996
            e = np.linspace(1.35, .25, 26)
            D = np.column_stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            if j == 0:
                fol(k, np.array([[-.12, .08, .17]] * 26) + D * .02, D, np.linspace(.07, .14, 26), .55, ("#9cc85a", "#8abc4c"), curl=-.2, fold=.3, shape=OVAL, nt=3, share=.6, seed=9)
        with k.at(0, -.170, .055):
            sign(k, ("THREE HENS FARM", "week 32 - flat 2"), .25, .085, Mat("paper", "#f0ecdf", .8, wear=0, dirt=.1), ("BarlowCondensed-Bold", "GochiHand"), ("#2f6a3a", "#2b2b2b"))
    elif n == 1:                                                                            # a bunch in brown paper, lying against the door
        with k.at(0, .02, .018, rx=-62):
            f = lambda u, v: np.column_stack([(.030 + .105 * v ** 1.2) * np.cos(u * TAU), (.024 + .075 * v ** 1.2) * np.sin(u * TAU), v * .40 + .020 * np.sin(u * TAU * 5) * v])  # noqa: E731
            k.grid(f, 26 if not k.lod else 9, 6 if not k.lod else 2, Mat("cardboard", "#c4a06c", .85, wear=.2, dirt=.1), thick=.0012)
            k.lathe([(.034, .085), (.036, .100), (.034, .115)], Mat("fleece", "#c43a5a", .9), 14, sy=.82)
            m = 15
            a, s = np.arange(m) * 2.39996, np.sqrt((np.arange(m) + .5) / m)
            P = np.column_stack([np.cos(a) * s * .11, np.sin(a) * s * .080, .42 + .05 * (1 - s ** 2) + g.uniform(-.01, .02, m)])
            N = P * [3.5, 4.5, 0] + [0, 0, 1]
            for i, t in enumerate(("#e88aa0", "#f2e6d4", "#d8503a")):
                blooms(k, P[i::3], N[i::3], .044, 12, (t,), cup=.45, wide=1.0, seed=10 + i, share=1), blooms(k, P[i::3] + [0, 0, .012], N[i::3], .029, 9, (t,), cup=.8, wide=1.1, seed=20 + i, share=.01)
            q = np.repeat(P, 5, 0) + g.normal(0, .02, (m * 5, 3)) - [0, 0, .04]
            fol(k, q, q * [6, 8, 0] + [0, 0, .5] + g.normal(0, .3, q.shape), .10, .24, ("#5f8a5a", "#7fa088", "#4f7a48"), curl=.2, shape=OVAL, nt=2, share=.4, seed=5)
            for i in range(9 if not k.lod else 3):
                k.tube([(.010 * math.cos(i * 2.4), .010 * math.sin(i * 2.4), .1), (.026 * math.cos(i * 2.4), .020 * math.sin(i * 2.4), -.035 - .01 * (i % 3))], .0030, Mat("straw", "#6f8a48", .8), 5)
    elif n == 2:                                                                            # four bottles of milk in a carrier of wire
        for x in (-.05, .05):
            for y in (-.05, .05):
                k.lathe(fillet([(0, .008), (.036, .008), (.038, .014), (.038, .125), (.021, .170), (.020, .200), (.023, .202), (.023, .212), (0, .212)], .004), Mat("ceramic", "#efeee6" if (x, y) != (.05, -.05) else "#6a4630", .08, wear=0, dirt=.05), 18, c=(x, y, 0))
                k.lathe([(0, .216), (.022, .215), (.0245, .205)], Mat("steel", "#c4342a" if x < 0 else "#a9acad", .35), 14, c=(x, y, 0))
        for z in (.008, .09):
            k.tube([(-.098, -.098, z), (.098, -.098, z), (.098, .098, z), (-.098, .098, z)], .0026, STEEL, 5, closed=True)
        for e in (-.098, 0, .098):
            k.tube([(e, -.098, .09), (e, -.098, .008), (e, .098, .008), (e, .098, .09)], .0022, STEEL, 5), k.tube([(-.098, e, .09), (-.098, e, .008), (.098, e, .008), (.098, e, .09)], .0022, STEEL, 5)
        k.tube(spline([(-.098, 0, .09), (-.090, 0, .22), (-.04, 0, .275), (.04, 0, .275), (.090, 0, .22), (.098, 0, .09)], 4), .0034, STEEL, 6)
        k.tube([(-.035, 0, .275), (.035, 0, .275)], .009, OLD, 8)
    elif n == 3:                                                                            # wine
        carton(k, .27, .18, .33, KRAFT, "closed", .003)
        words(k, "EAST SLOPE", "Oswald", .024, "#6a1f2c", 0, -.0945, .22, .22), words(k, "three bottles - this way up", "BarlowCondensed-Medium", .012, "#3a2c1c", 0, -.0945, .17, .22)
        for s in (-1, 1):
            with k.at(s * .085, -.0945, .09, rx=90):
                k.prism([(-.006, -.03), (.006, -.03), (.006, .008), (.016, .008), (0, .032), (-.016, .008), (-.006, .008)], 0, .0006, Mat("paint", "#3a2c1c", .6), 0)
        with k.at(.27, .02, 0, rz=12):
            k.pillow((0, 0, .15), (.24, .10, .30), Mat("paper", "#c9a87a", .85, wear=.2, dirt=.15), .012, (6, 3, 6), noise=.010)
            for s in (-1, 1):
                k.tube(spline([(-.05, s * .02, .29), (-.045, s * .025, .35), (.045, s * .025, .35), (.05, s * .02, .29)], 4), .0025, Mat("straw", "#8a6a44", .9), 5)
    elif n == 4:                                                                            # shirts from the cleaner's, over a low hook of their own
        k.tube([(0, .01, 0), (0, .01, 1.12)], .011, DARK, 9), k.lathe(fillet([(0, 0), (.14, 0), (.14, .012), (.02, .024), (0, .024)], .003), DARK, 22), k.tube([(-.20, .01, 1.10), (.20, .01, 1.10)], .009, DARK, 8)
        for i, c in enumerate(("#dfe6ee", "#f0eee6", "#7f98b8")):
            y = -.045 + i * .035
            with k.warp(lump(.010, .12, i)):
                k.pillow((0, y, .74), (.42, .030, .66), Mat("film", lin(c), .18, wear=0, dirt=.05), .012, (9, 2, 9), noise=.010)
            k.tube(spline([(-.19, y, 1.02), (0, y, 1.085), (.19, y, 1.02)], 4), .0022, STEEL, 5), k.tube(spline([(0, y, 1.085), (.002, y, 1.115), (.012, y + .005, 1.122)], 3), .0022, STEEL, 5)
        k.box((.07, -.066, .92), (.07, .001, .10), Mat("paper", "#e8c4cc", .8, wear=0), 0)
    elif n == 5:                                                                            # the week's meals, cooled
        carton(k, .38, .28, .27, Mat("cardboard", "#e6e4da", .7, wear=.3, dirt=.25), "closed", .004)
        k.box((0, -.1435, .10), (.376, .0014, .11), Mat("paint", "#3a8a5c", .6, wear=.2), 0)
        words(k, "supper box", "Fredoka", .036, "#f4f0e2", 0, -.1448, .105, .32), words(k, "KEEP COLD", "BarlowCondensed-Bold", .017, "#3a8a5c", 0, -.1430, .20, .2)
        for i in range(3):
            with k.at(-.11 + i * .11, 0, .2745, rz=i * 40):
                k.box((0, 0, 0), (.05, .05, .0006), Mat("paper", ["#d8342a", "#e8b83a", "#2f6fb0"][i], .6), 0)
    elif n == 6:                                                                            # two big light boxes, one on the other, and a roll of paper
        carton(k, .50, .34, .30, KRAFT, "closed", .005)
        with k.at(.03, .01, .303, rz=7):
            carton(k, .42, .30, .24, Mat("cardboard", CARD[3], .85, wear=.4, dirt=.2), "closed", .005)
        words(k, "TINY TROUSERS", "Chango", .030, "#2a6a8a", 0, -.1745, .16, .42), words(k, "size 3 - 92 pieces", "BarlowCondensed-Medium", .018, "#2a6a8a", 0, -.1745, .10, .3)
        with k.at(-.36, .02, 0, rx=6):
            k.lathe(fillet([(0, 0), (.045, 0), (.045, .62), (0, .62)], .004), Mat("cardboard", CARD[0], .85, wear=.3), 16), k.lathe([(0, .621), (.044, .620), (.0455, .60)], Mat("plastic", "#e8e4d8", .5), 16)
    elif n == 7:                                                                            # a cake in its box with a ribbon, and a card
        carton(k, .28, .28, .16, Mat("cardboard", "#f0dfe2", .6, wear=.1, dirt=.1), "closed", .002)
        for a, b in ((.030, .286), (.286, .030)):
            k.box((0, 0, .081), (a, b, .1685), Mat("canvas", "#b8384a", .5, wear=0, dirt=.05), .001)
        for s in (-1, 1):
            k.tube(spline([(0, 0, .172), (s * .05, .012, .205), (s * .085, 0, .195), (s * .06, -.012, .178), (0, 0, .172)], 4), [.004] * 17, Mat("canvas", "#b8384a", .5, wear=0), 5, flat=3.2)
            k.tube(spline([(0, 0, .172), (s * .05, -.05, .176), (s * .09, -.11, .172)], 4), .0036, Mat("canvas", "#b8384a", .5, wear=0), 5, flat=3)
        with k.at(.06, -.142, .165, rx=-14, rz=-6):
            sign(k, ("for the", "whole house"), .10, .07, Mat("paper", "#f4f0e4", .8, wear=0), "CaveatBrush", ("#5a2a3a",))
    else:                                                                                   # a plant for a birthday
        k.lathe(fillet([(0, 0), (.070, 0), (.095, .15), (.088, .152), (.084, .13), (0, .13)], .004), Mat("ceramic", "#d8e0d6", .2, wear=.1, dirt=.1), 22)
        k.lathe([(.092, .085), (.094, .10), (.0955, .115)], Mat("canvas", "#d8a02a", .5), 22)
        m = 60
        a = np.arange(m) * 2.39996
        e = np.linspace(1.4, .1, m)
        D = np.column_stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        L = np.linspace(.20, .34, m)
        fol(k, np.array([[0, 0, .14]] * m), D, L * .62, .008, ("#6f8a48",), shape=BAR, nt=1, share=.5, seed=6)
        fol(k, np.array([[0, 0, .14]] * m) + D * (L * .58)[:, None], D + [0, 0, -.25], .13, .42, ("#3f7a3a", "#4f8f46", "#7fae6a"), curl=.35, fold=.25, shape=OVAL, nt=3, share=.6, seed=7)
        with k.at(.12, -.10, 0, rx=-10):
            sign(k, ("40!", "not a day more"), .13, .10, Mat("paper", "#f2cc4a", .8, wear=0), "GochiHand", ("#2b2b2b",))


@kind("quake_box", 4, {}, "store", scale=(.97, 1.03), budget=5200, coarse=360)
def quake_box(k):
    """a chest that a block keeps for the day the ground shakes: water, blankets, a crowbar"""
    n = k.n
    W, D, H = k.each([(1.25, .55, .62), (1.05, .50, .70), (1.35, .58, .56), (.95, .52, .92)])
    m = [Mat("paint", "#c4522a", .5, wear=.6, dirt=.5), Mat("plastic_grain", "#5a6a62", .6, wear=.4, dirt=.5), Mat("wood_paint", "#e0b83a", .6, wear=.6, dirt=.45), Mat("galv", "#8d9292", .5, wear=.4, dirt=.4)][n]
    c = ["#f2ead6", "#f2ead6", "#26282a", "#b0281c"][n]
    k.box((0, 0, .04), (W - .08, D - .08, .08), DARK, .004)
    k.box((0, 0, .08 + (H - .13) / 2), (W, D, H - .13), m, .008, (6, 3, 3), **({"grain": 0} if n == 2 else {}))
    if n == 2:
        for i in range(3):
            k.box((0, -D / 2 - .001, .08 + (i + 1) * (H - .13) / 4), (W - .01, .003, .004), Mat("rubber", "#1c1a16", 1), 0, detail=True)
    with k.at(0, D / 2, H - .045, rx=2):                                                    # the lid, over the edge all round
        k.box((0, -D / 2 - .012, .022), (W + .04, D + .05, .045), m.but(tint=m.tint * .88), .010, (6, 3, 1))
    for s in (-1, 1):
        k.box((s * W * .30, -D / 2 - .012, H - .075), (.045, .022, .075), STEEL, .003), k.lathe([(0, .012), (.006, .010), (.008, 0)], STEEL, 9, c=(s * W * .30, -D / 2 - .030, H - .11)) if not k.lod else None
        k.tube(spline([(s * (W / 2 + .004), -.07, H * .60), (s * (W / 2 + .035), -.06, H * .56), (s * (W / 2 + .035), .06, H * .56), (s * (W / 2 + .004), .07, H * .60)], 3), .007, DARK, 6)
    k.box((0, -D / 2 - .010, H - .10), (.05, .018, .035), Mat("steel", "#b08d4a", .35), .004), k.tube([(-.014, -D / 2 - .010, H - .085), (-.014, -D / 2 - .010, H - .062), (.014, -D / 2 - .010, H - .062), (.014, -D / 2 - .010, H - .085)], .0035, STEEL, 6)
    t = k.each([("EARTHQUAKE", "BLOCK SUPPLIES"), ("WHEN IT SHAKES", "open me"), ("QUAKE BOX", "water  blankets  radio"), ("EMERGENCY", "ask at any door for the key")])
    z = .08 + (H - .13) * .60
    words(k, t[0], ["Anton", "Fredoka", "PermanentMarker", "BarlowCondensed-Bold"][n], .085 if n != 3 else .11, c, 0, -D / 2 - .0012, z, W * .82, deep=.0006), words(k, t[1], ["BarlowCondensed-Bold", "Fredoka", "GochiHand", "BarlowCondensed-Medium"][n], .042, c, 0, -D / 2 - .0012, z - .11, W * .74, deep=.0006)
    if n in (0, 3):                                                                        # a white disc with a red cross would be somebody's: a wave line as a seismograph draws it
        x = np.linspace(-W * .36, W * .36, 45)
        q = z - .20 + .040 * np.sin(x * 60) * np.exp(-(x / (W * .13)) ** 2)
        k.tube(np.column_stack([x, 0 * x - D / 2 - .001, q]), .0036, Mat("paint", c, .5), 4)


@kind("swap_cabinet", 7, {}, "post", scale=(.97, 1.03), budget=7600, coarse=480)
def swap_cabinet(k):
    """a cupboard on a post like the ones for books, for something else: puzzles, records, seeds in jars, shoes for small feet, tools, vases, wool"""
    n, g = k.n, rng(k)
    W, D, H, z0 = k.each([(.52, .34, .52, .78), (.48, .38, .42, .82), (.50, .26, .56, .80), (.54, .32, .50, .74), (.50, .30, .62, .72), (.52, .30, .54, .78), (.46, .34, .50, .80)])
    c = paint(["#3f7f8a", "#26282c", "#d8b04a", "#c4553a", "#5f7a52", "#e6e0d0", "#8a4a72"][n])
    k.box((0, .02, z0 / 2), (.09, .09, z0), OLD, .004, (1, 1, 5), grain=2)
    k.lathe(fillet([(0, -.01), (.20, -.01), (.18, .035), (.06, .05), (0, .05)], .01), Mat("concrete", "#9c998f", .95, wear=.2, dirt=.6), 18)
    with k.at(0, 0, z0):
        t = .016
        for s in (-1, 1):
            k.box((s * (W - t) / 2, 0, H / 2), (t, D, H), c, .002, grain=2)
        k.box((0, D / 2 - t / 2, H / 2), (W - 2 * t, t, H), c, .001, grain=2), k.box((0, 0, t / 2), (W, D, t), c, .002, grain=0), k.box((0, 0, H * .52), (W - 2 * t, D - .03, .012), c, .001, grain=0)
        if n % 2:                                                                          # roofs: two slopes, or one towards the street
            for s in (-1, 1):
                with k.at(0, 0, H + .10, ry=s * 28):
                    k.box((s * (W * .32), 0, -.004), (W * .66, D + .10, .014), Mat("wood_grey", "#5f564a", .9, wear=.3, dirt=.6), .002, (4, 3, 1), grain=1)
            with k.at(0, -D / 2 + .008, H, rx=90):
                k.prism([(-W / 2, 0), (W / 2, 0), (0, W / 2 * .55)], -.008, .008, c, .001)
            with k.at(0, D / 2 - .008, H, rx=90):
                k.prism([(-W / 2, 0), (W / 2, 0), (0, W / 2 * .55)], -.008, .008, c, .001)
        else:
            with k.at(0, 0, H + .045, rx=11):
                k.box((0, -.01, 0), (W + .10, D + .13, .016), Mat("galv", "#84898a", .5, wear=.4, dirt=.5), .002, (4, 3, 1))
            for s in (-1, 1):
                with k.at(s * (W - t) / 2, 0, H, ry=90, rz=0):
                    k.prism([(0, -D / 2), (-.012, -D / 2), (-.080, D / 2), (0, D / 2)], -t / 2, t / 2, c, 0)
            k.box((0, D / 2 - t / 2, H + .035), (W - 2 * t, t, .07), c, 0)
        for x, z, w, h in ((-W / 2 + .018, H / 2, .036, H), (W / 2 - .018, H / 2, .036, H), (0, H - .018, W - .072, .036), (0, .018 + t, W - .072, .036)):                  # the frame of the door; the pane is so clean that one doesn't see it
            k.box((x, -D / 2 - .010, z), (w, .018, h), c.but(tint=c.tint * 1.12), .002, grain=2 if h > w else 0)
        k.box((W / 2 - .018, -D / 2 - .026, H * .5), (.012, .020, .05), Mat("steel", "#b08d4a", .35, wear=.3), .003)
        for lay, z in enumerate((t, H * .52 + .006)):
            w, h = W - 2 * t - .04, H * .40
            if n == 0:                                                                     # puzzles: flat boxes, some on edge
                x = -w / 2
                while x < w / 2 - .05:
                    e = g.uniform(.030, .052)
                    k.box((x + e / 2, -.01, z + h * .42), (e - .003, .21, h * .82), Mat("paper", ["#c4342a", "#2f6fb0", "#e8b83a", "#4f8f5a", "#e8e0cc", "#7a4a8a"][int(g.integers(6))], .45, wear=.4), .001)
                    k.box((x + e / 2, -.1158, z + h * .42), (e * .55, .0008, h * .5), Mat("paper", "#f0ead8", .6, wear=0), 0, detail=True)
                    x += e
            elif n == 1:                                                                   # records
                for i in range(26 if not k.lod else 9):
                    q = w / (26 if not k.lod else 9)
                    with k.at(-w / 2 + (i + .5) * q, 0, z, ry=g.normal(3, 1.5)):
                        k.box((0, 0, .095 if H < .45 else .1), (q * .6, .30, .18), Mat("paper", lin(["#26282c", "#c9c2ae", "#a83a2c", "#3a5a7a", "#d8a03a", "#5a7a5a"][int(g.integers(6))]) * g.uniform(.7, 1.2), .5, wear=.5), 0)
            elif n == 2:                                                                   # jars of seeds
                for i in range(6):
                    for j in range(2 if not k.lod else 1):
                        x, y, hh = -w / 2 + (i + .5) * w / 6, -.055 + j * .09, .115 + .02 * ((i + j) % 2)
                        k.lathe(fillet([(0, 0), (.029, 0), (.030, .01), (.030, hh * .74)], .003), Mat("straw", ["#c9a86a", "#6a4a30", "#e0d2ae", "#8a9a5a", "#c4703a", "#2c2620"][(i + j * 2) % 6], .8, wear=0, dirt=0), 12, c=(x, y, z)), k.lathe(fillet([(0, hh), (.028, hh), (.0285, hh - .018), (.030, hh * .74)], .002), Mat("steel", "#b9bcbc", .35), 12, c=(x, y, z))
                        if not j:
                            k.box((x, y - .0302, z + hh * .4), (.034, .001, .030), Mat("paper", "#f2eddc", .8, wear=0), 0, detail=True)
            elif n == 3:                                                                   # small shoes in pairs
                for i in range(4):
                    q = lin(["#c4342a", "#2f5a8a", "#e8b83a", "#e08aa8", "#4f8a5a", "#e8e2d2", "#6a4a8a", "#3a3c40"][(i + lay * 4) % 8])
                    for s in (-1, 1):
                        with k.at(-w / 2 + (i + .5) * w / 4 + s * .026, -.02, z, rz=g.normal(0, 6)), k.warp(lump(.004, .05, i * 2 + s)):
                            k.box((0, 0, .008), (.046, .135, .016), Mat("rubber", "#e8e4d8", .7), .007, (2, 5, 1)), k.pillow((0, -.022, .030), (.044, .085, .038), Mat("canvas", q, .8, wear=.3, dirt=.3), .014, (4, 5, 3)), k.pillow((0, .034, .042), (.046, .062, .062), Mat("canvas", q, .8, wear=.3, dirt=.3), .012, (4, 4, 4))
            elif n == 4:                                                                   # tools that a street needs once a year
                if lay:
                    for i in range(6):
                        x = -w / 2 + (i + .5) * w / 6
                        k.tube([(x, .02, z + .01), (x + .01, .04, z + h * .6)], .011, Mat("plastic", ["#e8a02a", "#c4342a", "#26282c"][i % 3], .5), 8), k.tube([(x + .01, .04, z + h * .6), (x + .012, .046, z + h * .92)], .005, STEEL, 6)
                else:
                    k.pillow((-.09, 0, z + .07), (.20, .16, .13), Mat("plastic", "#2f6a5a", .5, wear=.4), .03, (5, 4, 4)), k.tube([(-.05, -.09, z + .07), (.02, -.10, z + .07)], .022, DARK, 10), k.box((.13, 0, z + .05), (.13, .19, .10), Mat("paint", "#c4342a", .4, wear=.6), .006), k.tube(spline([(.09, 0, z + .10), (.10, 0, z + .13), (.16, 0, z + .13), (.17, 0, z + .10)], 3), .006, STEEL, 6)
            elif n == 5:                                                                   # vases and jugs
                for i in range(5):
                    x, r, hh = -w / 2 + (i + .5) * w / 5, g.uniform(.026, .040), g.uniform(.10, h * .92)
                    p = [(0, 0), (r * .7, 0), (r * g.uniform(.9, 1.1), hh * .35), (r * g.uniform(.4, .8), hh * .78), (r * g.uniform(.5, .9), hh), (r * .4, hh * .98), (0, hh * .8)]
                    k.lathe(fillet(p, .01), Mat("ceramic", ["#3f7a8a", "#e8e2d2", "#c9803a", "#6a8a5a", "#a83a3a", "#26324a", "#d8c06a"][int(g.integers(7))], .15, wear=0, dirt=.05), 18, c=(x, g.uniform(-.04, .02), z))
            else:                                                                          # balls of wool
                for i in range(10):
                    r = .043
                    p = (-w / 2 + .045 + (i % 5) * (w - .09) / 4 + .02 * (i // 5), -.05 + .09 * (i // 5), z + r + (.0 if i < 5 else .008))
                    q = cloth(["#c4342a", "#e8c43a", "#3a7ab0", "#e8e0d0", "#7a9a5a", "#d87a9a", "#5a4a7a"][(i * 3 + lay) % 7], .97)
                    egg(k, p, r, r * 1.9, q, seg=11)
                    for j in range(5 if not k.lod else 0):
                        a = np.linspace(0, TAU, 13)[:-1]
                        u, v = g.normal(0, 1, 3), g.normal(0, 1, 3)
                        u /= np.linalg.norm(u)
                        v = np.cross(u, v / np.linalg.norm(v))
                        v /= np.linalg.norm(v)
                        k.tube(np.array(p) + r * 1.005 * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v), .0030, q, 4, closed=True, detail=True)
    s = ["puzzles - swap one", "RECORDS side A or B", "SEED LIBRARY", "little shoes", "TOOL LIBRARY", "take a vase", "WOOL - take a ball"][n]
    k.box((0, .02 - .052, z0 - .10), (.38, .012, .085), PINE, .002, grain=0), words(k, s, ["GochiHand", "Anton", "PermanentMarker", "CaveatBrush", "BarlowCondensed-Bold", "GochiHand", "CaveatBrush"][n], .034, "#23282a", 0, .02 - .0588, z0 - .10, .33)
    k.touch((W / 2, -D / 2, z0 + H / 2), .12, .5)


@kind("day_board", 8, {}, "tiny", scale=(.97, 1.03), budget=3200, coarse=300)
def day_board(k):
    """somebody writes on a slate for whoever passes: a word, a question, the weather as it is, the score"""
    n = k.n
    W, H = k.each([(.46, .62), (.50, .56), (.44, .66), (.60, .48), (.46, .60), (.52, .58), (.44, .60), (.56, .50)])
    f = [PINE, OLD, paint("#c4553a"), PINE, paint("#3f7f8a"), OLD, paint("#e0d6c0"), paint("#d8a83a")][n]
    t = [("word of the day", "PETRICHOR", "smell of rain", "on dry ground"), ("TODAY", "fog, then fog,", "then a surprise", "at 3 pm"), ("QUESTION", "is a hot dog", "a sandwich?", "|||| |||  yes", "|||| ||||  no"), ("you look nice today", "(yes, you)"),
         ("FOUND", "one grey sock", "one small key", "ring no. 4"), ("days since a raccoon", "opened our bin", "0"), ("HILL AHEAD", "you can do it", "(or turn left)"), ("CHESS, all welcome", "Sundays at 10", "bring a hat")][n]
    c = "#22292a" if n % 2 else "#263630"
    with k.at(0, .10, 0, rx=9):                                                              # it leans on a strut
        k.box((0, 0, .10 + H / 2), (W, .010, H), Mat("concrete", c, .85, wear=.15, dirt=.3), 0)
        for s in (-1, 1):
            k.box((s * (W / 2 + .014), -.002, .05 + H / 2 + .015), (.030, .022, H + .13), f, .003, (1, 1, 4), grain=2), k.box((0, -.002, .10 + H / 2 + s * (H / 2 + .012)), (W, .022, .028), f, .003, (4, 1, 1), grain=0)
        k.box((0, -.024, .098), (W * .8, .034, .010), f, .002, grain=0)
        for i, q in enumerate(("#f0ede4", "#e8c84a", "#e89ab0")):
            k.tube([(-.08 + i * .06, -.026, .108), (-.035 + i * .06, -.024 - .004 * i, .108)], .0048, Mat("foam", q, 1, wear=0, dirt=0), 6)
        with k.at(0, -.0062, .10):
            m = len(t)
            s = [H * (.15 if i == (1 if n == 0 else 2 if n == 5 else 0) else .105) * (2.4 if n == 5 and i == 2 else 1) for i in range(m)]
            s = [q * min(1, .84 * H / (1.42 * sum(s))) for q in s]
            z = H * .5 + sum(s) * .71
            for i, a in enumerate(t):
                z -= s[i] * .71
                words(k, a, ("GochiHand", "CaveatBrush", "GloriaHallelujah", "GochiHand")[n % 4], s[i] * .74, ["#f0ede4", "#e8c84a", "#f0ede4", "#a8d0d8", "#e89ab0"][(i + n) % 5 if i else 0], 0, 0, z, W * .88, deep=.0004)
                z -= s[i] * .71
    with k.at(0, .10, 0):
        k.tube([(0, .29, .0), (0, -.055 + .06, H * .8)], .011, f, 6)


@kind("ev_cable", 6, {}, "wires", scale=(1, 1), budget=3000, coarse=300, far=False)
def ev_cable(k):
    """from a house to the car at its kerb: the cable lies in a ramp of rubber where people walk; 2.4 to 4.6 m long. Its plug lies ready at the kerb (-y), the other end goes up the wall at +y"""
    n, g = k.n, rng(k)
    L = 2.4 + .44 * n
    ink = Mat("rubber", ["#1c1e20", "#26282a", "#1c1e20", "#3a4a3f", "#1c1e20", "#2a2c30"][n], .7, wear=.2, dirt=.4)
    m = Mat("rubber", "#232527", .9, wear=.5, dirt=.6)
    a, b = -L / 2 + .55, L / 2 - .45
    N = max(2, round((b - a) / .92))
    for i in range(N):                                                                      # the ramp, in pieces that hook into each other
        y0, y1 = a + (b - a) * i / N, a + (b - a) * (i + 1) / N - .006
        with k.at(0, (y0 + y1) / 2, 0, rz=g.normal(0, .7)):
            h = (y1 - y0) / 2
            k.loft([np.array([(-.13, y, 0), (-.045, y, .026), (-.040, y, .030), (.040, y, .030), (.045, y, .026), (.13, y, 0)]) for y in (-h, h)], m, caps=(True, True))
            if n % 2 == 0:
                for s in (-1, 1):
                    k.box((s * .040, 0, .0302), (.014, h * 1.96, .0016), Mat("paint", "#e0a81e", .6, wear=.8, dirt=.5), 0)
            for q in np.arange(-h + .05, h, .09):
                for s in (-1, 1):
                    k.box((s * .088, q, .0145), (.050, .012, .004), m, 0, detail=True)
    P = spline([(.02, a + .02, .012), (.03, a - .10, .009), (.16, a - .22, .009), (.22, a - .10, .009), (.10, a + .02, .010), (-.03, a - .14, .018), (.03, a - .33, .009), (.00, a - .42, .030)], 6)
    k.tube(P, .0085, ink, 7)
    with k.at(.0, a - .44, .040, rx=-68, rz=6):                                             # the plug with its handle
        k.lathe(fillet([(0, 0), (.026, 0), (.028, .05), (.022, .07), (0, .07)], .004), Mat("plastic", "#2b2d30", .45, wear=.3), 14), k.tube(spline([(0, 0, .0), (0, .008, -.05), (0, .03, -.11), (0, .036, -.13)], 4), [.021] * 10 + [.012] * 3, Mat("plastic", "#d8d9d6" if n % 2 else "#33363a", .45, wear=.3), 10)
    k.tube(spline([(0, b - .03, .012), (.02, b + .14, .009), (-.03, b + .30, .009), (-.02, L / 2 - .02, .02), (-.02, L / 2 - .012, .25), (-.02, L / 2 - .012, .52)], 6), .0085, ink, 7)
    with k.at(-.02, L / 2, .60):
        k.box((0, -.045, 0), (.20, .09, .27), Mat("plastic", "#e4e4de" if n % 2 else "#33373b", .4, wear=.2, dirt=.3), .022, (3, 2, 3)), k.box((0, -.0925, .06), (.05, .002, .006), Mat("plastic", "#4ac07a", .3), 0)
        t = np.linspace(0, TAU, 25)[:-1]
        for i in range(3):
            k.tube(np.column_stack([.105 * np.cos(t), -.105 - .018 * i + 0 * t, -.02 + .125 * np.sin(t)]), .0085, ink, 6, closed=True)
        k.box((0, -.11, .085), (.05, .07, .03), Mat("plastic", "#33373b", .4), .008)


@kind("garage_mirror", 4, {"driveway": 3}, "wall", mount=(1.9, 2.3), scale=(.95, 1.05), budget=2600, coarse=260)
def garage_mirror(k):
    """a round mirror on an arm, so that whoever drives out sees who walks by; the glass shows a painted sky and street, for want of a real one"""
    n = k.n
    r = k.each([.20, .24, .17, .22])
    s = 1 if n % 2 else -1
    c = Mat("plastic", ["#e0641e", "#e0641e", "#26282a", "#c4342a"][n], .5, wear=.4, dirt=.4)
    k.box((0, -.004, 0), (.07, .008, .12), DARK, .002), k.tube(spline([(0, -.006, 0), (0, -.09, .01), (s * .05, -.16, .02), (s * .07, -.20, .02)], 4), .011, DARK, 8)
    with k.at(s * .08, -.225, .02, rx=90 + 16, rz=s * 24):
        k.lathe(fillet([(0, -.045), (r * .75, -.035), (r * 1.02, -.004), (r * 1.06, .006), (r * 1.02, .013), (r * .97, .006)], .004), c, 30)
        sd = k.seed % 50

        def sight(V):
            h = V[:, 1] / r
            sky, wall, road = lin("#b9cfe0"), lin("#c9b9a0"), lin("#6a6a68")
            q = np.where((h > .05)[:, None], sky * (1 + .25 * h[:, None]), np.where((h > -.35)[:, None], wall * (.55 + .8 * vnoise(V, r * .22, sd)[:, None]), road))
            return q
        k.lathe([(0, .030), (r * .35, .026), (r * .65, .018), (r * .85, .011), (r * .97, .006)], Mat("ceramic", "#ffffff", .04, wear=0, dirt=.1, dust=.1), 30, sharp=100, tint=sight)
        k.box((0, r * 1.03, .02), (r * 1.1, .010, .07), c, .003)                              # a small roof against the rain
