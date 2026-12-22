"""What people keep on their stairs, at their doors and in their front yards."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, spline
from itemparts import bush, lump, rosette, sprig

HOME = {"stoop": 3, "sidewalk_home": 1}
IRON = Mat("steel", "#26282a", .5, wear=.3, dirt=.3)
BRASS = Mat("steel", "#b8924a", .35, wear=.3, dirt=.3)
OAK = Mat("wood", "#a8835a", .7, wear=.3, dirt=.3)
GREY = Mat("wood_grey", "#8d8272", .9, wear=.1, dirt=.35)


def words(k, text, font, size, c, x, y, z, width=None, detail=False, deep=.0015):
    with k.at(x, y, z, rx=90):
        k.letters(text, font, size, deep, Mat("paint", c, .6, wear=.3, dirt=.2), width=width, detail=detail)


@kind("welcome_board", 6, {"stoop": 4}, "decoration", back=True, scale=(.92, 1.06), budget=3600, coarse=260)
def welcome_board(k):
    """a tall board with a word on it that leans beside the door"""
    text, c, l = k.each([("WELCOME", "#e9e4d6", "#26282b"), ("HELLO", "#26282b", "#e9e4d6"), ("ALOHA", "#6fa3a8", "#f4efe0"), ("OH, IT'S YOU", "#a8523a", "#f4e6c8"), ("COME ON UP", "#5a7a58", "#efe9d6"), ("HOME", "#d8c39a", "#3a2a1c")])
    H, W = k.each([1.20, .95, 1.05, 1.25, 1.2, .8]), .21
    with k.at(0, -.10, 0, rx=-6):
        for i in range(2):
            k.box(((i - .5) * W / 2, 0, H / 2), (W / 2 - .003, .018, H), Mat("wood_paint", c, .8, wear=.45, dirt=.25, fade=.1), .002, (1, 1, 6), grain=2)
        for z in (.12, H - .12):
            k.box((0, .016, z), (W - .02, .014, .05), GREY, .001, grain=0)
        s = [q for q in text]
        step = (H - .16) / len(s)
        for i, q in enumerate(s):
            if q.strip():
                words(k, q, k.each(["DMSerifDisplay", "ArchivoBlack", "PlayfairDisplay", "ArchivoBlack", "DMSerifDisplay", "ArchivoBlack"]), min(.115, step * .72) if q not in ",'" else .03, l, 0, -.0094, H - .08 - step * (i + .5))
        if k.n in (0, 5):  # a sprig on a nail
            for a in (-40, -15, 12, 38):
                sprig(k, f"twig_broad_{abs(a) % 2}", (0, -.016, H - .02), (math.sin(math.radians(a)), -.35, -math.cos(math.radians(a))), .17, (0, -1, 0))


@kind("plant_stand", 5, {"stoop": 5, "sidewalk_home": 2, "yard": 2}, "plants", scale=(.95, 1.05), budget=7000, coarse=560)
def plant_stand(k):
    """a small rack of steps with pots, no two alike"""
    m = k.each([IRON, OAK, Mat("paint", "#e4e0d2", .6, wear=.5, dirt=.3), GREY, Mat("paint", "#5a8a86", .5, wear=.4, dirt=.3)])
    W, st = .62, [(.16, -.20), (.40, 0), (.64, .20)]
    for s in (-1, 1):
        if k.n in (0, 2, 4):
            k.tube([(s * W / 2, -.30, 0), (s * W / 2, -.30, .16), (s * W / 2, .30, .66), (s * W / 2, .30, 0)], .008, m, 7)
        else:
            k.beam((s * W / 2, -.32, 0), (s * W / 2, .30, .66), .05, .02, m, (1, 0, 0)), k.beam((s * W / 2, .30, 0), (s * W / 2, .30, .68), .05, .02, m, (0, 1, 0))
    for z, y in st:
        for j in range(3):
            k.box((0, y - .06 + j * .06, z), (W + .04, .05, .016), m, .002, grain=0)
        for i in range(2 if z > .5 else 3):
            k.r = np.random.default_rng((k.seed, i, int(z * 100)))      # each pot for itself, or the coarse form, which draws fewer leaves, would have other pots
            if k.r.random() < .1:
                continue
            x = (i - (.5 if z > .5 else 1)) * .21
            r = k.u(.055, .078)
            with k.at(x, y, z + .008):

                h = r * k.u(1.5, 1.9)
                c = k.pick(["#a8623f", "#a8623f", "#3a6a7a", "#d9d2bf", "#6a7a4a", "#26282b", "#c99a3a"])
                k.lathe(fillet([(0, 0), (r * .72, 0), (r * .98, h * .82), (r * 1.08, h * .82), (r * 1.08, h), (r * .92, h), (r * .86, h * .86), (0, h * .86)], .003), Mat("terracotta" if c == "#a8623f" else "ceramic", c, .8 if c == "#a8623f" else .2, wear=.1, dirt=.35), 20)
                q = int(k.r.integers(4))
                if q == 0:
                    rosette(k, (0, 0, h * .9), r * 1.5, k.pick(["#7a9a7a", "#8a9a6a", "#9aa88a"]), 14, .42)
                elif q == 1:
                    bush(k, (0, 0, h + r * .7), r * 1.35, ["twig_box_0", "twig_box_1", "twig_box_2"], 34, r * 1.0, (1, 1, .9), "#cfe0b0")
                elif q == 2:
                    for a in range(9 if not k.lod else 5):
                        t = a * 2.4
                        sprig(k, f"mat_leaf_{a % 5}", (0, 0, h * .88), (math.cos(t) * .6, math.sin(t) * .6, .9), r * k.u(1.8, 2.8), (0, 0, 1), .4)
                else:
                    for a in range(12 if not k.lod else 6):  # hangs over the rim
                        t = a * 2.4
                        sprig(k, f"twig_vinca_{a % 2}", (r * .7 * math.cos(t), r * .7 * math.sin(t), h * .97), (math.cos(t), math.sin(t), .25), r * k.u(1.6, 2.6), (0, 0, 1), .9)


@kind("shoe_rack", 4, {"stoop": 3}, "household", back=True, scale=(.95, 1.05), budget=7000, coarse=440)
def shoe_rack(k):
    """a low rack beside the door, shoes in pairs and one that has fallen off"""
    m = k.each([OAK, IRON, Mat("wood_paint", "#dcd8cc", .7, wear=.5, dirt=.3), GREY])
    W, D = .74, .27
    for s in (-1, 1):
        k.box((s * W / 2, 0, .22), (.022, D, .44), m, .003, grain=2) if k.n != 1 else k.tube([(s * W / 2, -D / 2, 0), (s * W / 2, -D / 2, .44), (s * W / 2, D / 2, .44), (s * W / 2, D / 2, 0)], .008, m, 7)
    zs = (.09, .28)
    for z in zs:
        for j in range(4):
            k.box((0, (j - 1.5) * .065, z + j * .010), (W, .032, .012), m, .002, grain=0)
    cs = ["#c8432c", "#e4e0d6", "#26282b", "#2f5a8a", "#7a5a3a", "#5a7a58", "#d8a53a", "#8a8d90"]

    def shoe(x, y, z, c, L=.27, rz=0, rx=8, sole="#e9e6dc"):
        with k.at(x, y, z, rz=rz, rx=rx):
            n = 14
            t = np.linspace(0, TAU, n, endpoint=False)
            foot = lambda w, l, z_, y_=0.0: np.column_stack([w * np.cos(t) * (1 - .16 * (np.sin(t) > 0) * np.sin(t)), y_ + l * np.sin(t), np.full(n, z_)])  # noqa: E731
            k.loft([foot(.046, L / 2, 0), foot(.049, L / 2 + .003, .012), foot(.047, L / 2, .024)], Mat("rubber", sole, .7, wear=.1, dirt=.4), sharp=50)
            k.loft([foot(.045, L / 2 - .003, .022), foot(.044, L / 2 - .012, .045), foot(.038, L * .36, .066, L * .10), foot(.034, L * .26, .086, L * .18), foot(.036, L * .23, .100, L * .20)], Mat("canvas", c, .85, wear=.1, dirt=.35, cut=False), sharp=70)
            k.lathe([(0, 0), (.026, 0)][::-1], Mat("canvas", "#1a1a1b", .95, wear=0), 10, c=(0, L * .20, .1008), sy=1.7)
            for j in range(3):
                k.box((0, -L * .02 + j * .022 + .01, .062 + j * .008), (.036, .006, .003), Mat("canvas", "#efece2", .9, wear=0), 0, rot=0, detail=True)
    for lv, z in enumerate(zs):
        for i in range(4):
            if k.r.random() < .16:
                continue
            c = k.pick(cs)
            for s in (-1, 1):
                shoe((i - 1.5) * .178 + s * .046, 0, z + .022, c, k.u(.24, .28), k.u(-4, 4), 9)
    shoe(.18, -.30, 0, k.pick(cs), .27, k.u(40, 120), 0)


@kind("rocking_chair", 4, {"stoop": 1, "yard": 3, "front_yard": 0}, "seat", scale=(.97, 1.03), budget=6000, coarse=460)
def rocking_chair(k):
    """a wooden chair on runners, with a cushion or without"""
    m = k.each([OAK, Mat("wood_paint", "#e4e0d4", .6, wear=.4, dirt=.3), Mat("wood_finish", "#5a3a24", .5, wear=.3, dirt=.3), Mat("wood_paint", "#3f6a6a", .6, wear=.45, dirt=.3)])
    for s in (-1, 1):
        x = s * .25
        t = np.linspace(-.30, .30, 11)
        P = np.column_stack([np.full(11, x), .02 + 1.28 * np.sin(t), 1.28 - 1.28 * np.cos(t) + .016])
        for a, b in zip(P, P[1:]):
            k.beam(a, b, .032, .030, m, (1, 0, 0), .003)
        k.tube([(x, -.22, .05), (x, -.23, .66)], .017, m, 9), k.tube([(x, .24, .06), (x * .96, .23, .44), (x * .90, .38, 1.12)], .017, m, 9)
        k.box((x * 1.03, -.02, .665), (.06, .50, .022), m, .006, grain=1), k.tube([(x, -.22, .22), (x, .235, .22)], .010, m, 7)
    for y, z in ((-.225, .24), (.236, .30)):
        k.tube([(-.25, y, z), (.25, y, z)], .010, m, 7)
    for i in range(6):
        k.box((0, -.21 + i * .082, .415 - i * .007), (.50, .072, .018), m, .004, grain=0)
    for i in range(6 if not k.lod else 4):
        x = (i - (2.5 if not k.lod else 1.5)) * (.074 if not k.lod else .11)
        k.tube([(x, .215, .42), (x * .97, .29, .74), (x * .95, .365, 1.06)], .009, m, 7)
    k.box((0, .378, 1.10), (.52, .024, .11), m, .008, (4, 1, 1), grain=0, rot=0)
    if k.n in (0, 2):
        k.pillow((0, -.01, .435), (.44, .42, .05), Mat("canvas", k.each(["#a8432c", "#000000", "#4f6a7a", "#000000"]), .95, wear=0, dirt=.3, cut=False), .024, (8, 8, 3), .01)


@kind("folding_wagon", 4, {"stoop": 1, "sidewalk_home": 3, "park": 2, "yard": 1, "driveway": 1}, "toys", scale=(1, 1), budget=6000, coarse=460)
def folding_wagon(k):
    """a cloth wagon that has carried towels and shopping all summer"""
    c = Mat("canvas", k.each(["#2f5f9a", "#a8322c", "#3f5a3f", "#4a4d50"]), .9, wear=0, dirt=.5, cut=False)
    L, W, z0, h = .84, .44, .20, .28
    for s in (-1, 1):
        k.grid(lambda u, v, s=s: np.column_stack([(u - .5) * (L - .02), s * (W / 2 + .012 * np.sin(np.pi * u) * v), z0 + v * h - .02 * np.sin(np.pi * u) * v]), 8, 3, c, thick=.006), k.grid(lambda u, v, s=s: np.column_stack([s * (L / 2 + .01 * np.sin(np.pi * u) * v), (u - .5) * W, z0 + v * h]), 5, 3, c, thick=.006)
        k.tube([(-L / 2, s * W / 2, z0 - .02), (-L / 2, s * W / 2, z0 + h + .02), ], .010, IRON, 7), k.tube([(L / 2, s * W / 2, z0 - .02), (L / 2, s * W / 2, z0 + h + .02)], .010, IRON, 7)
        k.tube([(-L / 2, s * W / 2, z0 + h), (L / 2, s * W / 2, z0 + h)], .009, IRON, 6)
        k.beam((-L / 2, s * (W / 2 - .02), z0 - .02), (L / 2, s * (W / 2 - .02), z0 - .02), .02, .012, IRON)
        for x in (-L / 2 + .02, L / 2 - .02):
            with k.at(x, s * (W / 2 + .045), .085, rx=90):
                k.lathe(fillet([(0, -.02), (.05, -.02), (.06, -.028), (.083, -.026), (.085, .026), (.06, .028), (.05, .02), (0, .02)], .004), Mat("plastic", "#1d1e20", .7, wear=.2, dirt=.6), 20), k.lathe(fillet([(0, -.031), (.03, -.031), (.03, .031), (0, .031)], .003), Mat("plastic", c.tint, .5, dirt=.4), 12)
            k.tube([(x, s * (W / 2 - .02), z0 - .02), (x, s * (W / 2 + .03), .085)], .009, IRON, 6)
    k.box((0, 0, z0), (L - .02, W - .02, .010), c, .002)
    k.tube(spline([(-L / 2, 0, z0 + .02), (-L / 2 - .10, 0, .26), (-L / 2 - .22, .02, .55), (-L / 2 - .27, .02, .78)], 4), .010, IRON, 8), k.tube([(-L / 2 - .27, -.07, .78), (-L / 2 - .27, .11, .78)], .015, Mat("rubber", "#1b1b1c", .8), 9)
    if k.n in (0, 2):  # a towel and a ball
        with k.warp(lump(.03, .15, k.n)):
            k.pillow((-.12, 0, z0 + .13), (.42, .36, .20), Mat("fleece", k.each(["#e0b03a", "#000000", "#d98a8a", "#000000"]), .95, wear=0, dirt=.2), .07, (7, 6, 3), .01)
        k.lathe([(.11 * math.sin(a), .11 - .11 * math.cos(a)) for a in np.linspace(0, math.pi, 10)], Mat("plastic", "#d8432c", .4, dirt=.3), 18, c=(.22, .02, z0 + .02), sharp=100)
    elif k.n == 1:
        for i in range(3):
            k.box((-.2 + i * .2, .02 * i, z0 + .14), (.17, .30, .26), Mat("paper", ["#b8925f", "#e6e1d4", "#b8925f"][i], .9, wear=.1, dirt=.2), .004, (2, 2, 2), rot=k.u(-6, 6))


@kind("floor_lantern", 5, {"stoop": 4, "balcony": 1}, "decoration", scale=(.9, 1.15), budget=2600, coarse=220, lit=True)
def floor_lantern(k):
    """a lantern with a candle, on the stairs"""
    m = k.each([IRON, Mat("wood_paint", "#e4e0d2", .6, wear=.5, dirt=.3), BRASS, OAK, Mat("rust", "#7a4a2f", .9, wear=0)])
    W, H = .19, .40
    k.box((0, 0, .015), (W + .03, W + .03, .03), m, .003), k.box((0, 0, H), (W + .02, W + .02, .02), m, .003)
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * W / 2, y * W / 2, H / 2 + .015), (.016, .016, H - .03), m, .002, grain=2)
    for i in range(4):
        with k.at(0, 0, 0, rz=90 * i):
            if k.n in (0, 4):
                k.beam((-W / 2, -W / 2, .03), (W / 2, -W / 2, H - .01), .008, .004, m, (0, 1, 0), 0), k.beam((W / 2, -W / 2, .03), (-W / 2, -W / 2, H - .01), .008, .004, m, (0, 1, 0), 0)
            else:
                k.box((0, -W / 2, H * .5), (.008, .008, H - .04), m, .001), k.box((0, -W / 2, H * .52), (W, .008, .008), m, .001)
    k.loft([np.array([(-a, -a, z), (a, -a, z), (a, a, z), (-a, a, z)]) for a, z in ((W / 2 + .01, H + .01), (.045, H + .085), (.04, H + .105))], m, sharp=20), k.lathe(fillet([(0, 0), (.045, 0), (.045, .012), (0, .02)], .003), m, 12, c=(0, 0, H + .105))
    t = np.linspace(0, math.pi, 9)
    k.tube(np.column_stack([.05 * np.cos(t), 0 * t, H + .12 + .07 * np.sin(t)]), .004, m, 6)
    k.lathe([(0, 0), (.036, 0), (.036, .13), (.028, .137), (0, .128)], Mat("ceramic", "#efe6d0", .5, wear=0, dirt=.1), 16, c=(0, 0, .03)), k.lathe([(0, 0), (.007, .010), (.004, .028), (0, .038)], Mat("ceramic", lin("#ffd28a") * [.9, .7, .4], .3, wear=0, dirt=0, glow=True), 8, c=(0, 0, .163), sharp=90)


@kind("glazed_animal", 7, {"stoop": 3, "yard": 2, "front_yard": 0}, "decoration", scale=(.9, 1.25), budget=4200, coarse=320)
def glazed_animal(k):
    """0 a frog, 1 a hen, 2 a tortoise, 3 a rabbit, 4 a lion of stone, 5 an owl, 6 a duck"""
    c = k.each(["#5a8a4a", "#e4d8c0", "#7a7a4a", "#cfc8b8", "#a8a294", "#8a6a4a", "#e9e2cc"])
    m = Mat("ceramic" if k.n != 4 else "concrete", c, .22 if k.n != 4 else .9, wear=.1, dirt=.35)
    dk, wh = Mat("ceramic", "#1a1b1c", .1, wear=0), Mat("ceramic", "#f0ead8", .2, wear=0)

    def ball(p, r, mm=m, s=(1, 1, 1), n=16, rx=0, rz=0):
        with k.at(*p, rx=rx, rz=rz):
            k.grid(lambda u, v: np.column_stack([r * s[0] * np.cos(u * TAU) * np.sin(v * math.pi), r * s[1] * np.sin(u * TAU) * np.sin(v * math.pi), -r * s[2] * np.cos(v * math.pi)]), n, max(6, n // 2), mm, closed_u=True, sharp=100, solid=True)
    if k.n == 0:
        ball((0, .02, .085), .10, m, (1, 1.05, .86)), ball((0, -.075, .135), .066, m, (1.15, .9, .72))
        for s in (-1, 1):
            ball((s * .042, -.075, .185), .022, m, n=12), ball((s * .044, -.092, .189), .011, dk, n=8), ball((s * .092, .05, .042), .055, m, (.72, 1.25, .75), rz=s * 24), ball((s * .098, -.055, .012), .036, m, (.8, 1.4, .33), 10), k.tube([(s * .06, -.09, .10), (s * .078, -.11, .05), (s * .065, -.12, .01)], [.020, .016, .018], m, 8)
        k.tube([(s_ * .055, -.128 + .02 * abs(s_) ** 2, .128) for s_ in np.linspace(-1, 1, 9)], .0025, dk, 4, detail=True)
    elif k.n == 1:
        ball((0, .02, .13), .115, m, (.82, 1.15, .95)), k.tube([(0, -.07, .18), (0, -.115, .25), (0, -.12, .29)], [.062, .042, .036], m, 14, sharp=100), ball((0, -.125, .30), .039, m, n=14)
        k.tube([(0, -.158, .298), (0, -.19, .292)], [.012, .002], Mat("ceramic", "#d99a3a", .2, wear=0), 7)
        for i in range(4):
            ball((0, -.145 + i * .018, .345 - abs(i - 1.3) * .005), .013, Mat("ceramic", "#b8281c", .2, wear=0), (.5, .9, 1.4), 8)
        ball((0, -.158, .268), .012, Mat("ceramic", "#b8281c", .2, wear=0), (.6, .8, 1.4), 8)
        for s in (-1, 1):
            ball((s * .028, -.146, .31), .006, dk, n=8), ball((s * .088, .04, .14), .07, m.but(tint=lin("#c9a884")), (.28, 1.25, .8), 12)
        for i in range(5):
            k.tube(spline([(.012 * (i - 2), .12, .16), (.018 * (i - 2), .185, .22 + .012 * i), (.02 * (i - 2), .20, .28 + .012 * i)], 3), [.018, .020, .021, .02, .017, .012, .004], m.but(tint=lin("#4a3a2f")), 7)
        k.lathe(fillet([(0, 0), (.075, 0), (.06, .03), (0, .03)], .005), m, 16)
    elif k.n == 2:
        ball((0, 0, .055), .125, Mat("ceramic", "#6a5a34", .3, wear=.1, dirt=.3), (.85, 1.05, .72)), ball((0, 0, .046), .128, m, (.88, 1.08, .28))
        k.tube([(0, -.11, .05), (0, -.155, .075), (0, -.18, .085)], [.026, .024, .028], m, 10, sharp=100)
        for s in (-1, 1):
            ball((s * .013, -.200, .093), .0045, dk, n=6)
            for y in (-.08, .085):
                ball((s * .10, y, .024), .032, m, (1.1, .8, .72), 10)
        for i in range(7):
            a = i * TAU / 6
            r = 0 if i == 6 else .064
            k.lathe([(0, .006), (.026, .002), (.031, -.004)][::-1], Mat("ceramic", "#8a7a48", .3, wear=.1), 6, c=(r * math.cos(a), r * 1.1 * math.sin(a), .143 - r * .33), detail=True)
    elif k.n == 3:
        ball((0, .03, .10), .10, m, (.86, 1.05, .95)), ball((0, -.05, .205), .062, m, (.9, 1.05, .95)), ball((0, .13, .075), .03, wh, n=10)
        for s in (-1, 1):
            k.loft([np.column_stack([s * .025 + s * .012 * q + w * np.cos(t_), .005 * q - .035 + .010 * np.sin(t_), np.full(10, .25 + .13 * q)]) for q, w in ((0, .014), (.35, .022), (.75, .019), (1, .004)) for t_ in [np.linspace(0, TAU, 10, endpoint=False)]], m, sharp=90)
            ball((s * .036, -.095, .218), .008, dk, n=8), ball((s * .05, -.07, .02), .028, m, (.75, 1.6, .7), 10), ball((s * .075, .06, .05), .055, m, (.6, 1.15, .95), 12)
        ball((0, -.115, .198), .007, Mat("ceramic", "#c98a8a", .3), n=6)
    elif k.n == 4:
        k.box((0, 0, .03), (.20, .30, .06), m, .006), ball((0, .05, .16), .088, m, (.95, 1.25, 1.05)), ball((0, -.035, .225), .075, m, (1, .9, 1.25)), ball((0, -.085, .34), .062, m, (.95, 1, .95))
        for i in range(13):
            a = -.6 + i * 4.34 / 12
            ball((.074 * math.cos(a), -.055, .345 + .078 * math.sin(a)), .023, m, n=8)
        ball((0, -.142, .325), .028, m, (1.1, .8, .8), 12), ball((0, -.166, .335), .009, dk, n=6)
        for s in (-1, 1):
            ball((s * .025, -.138, .36), .007, dk, n=6), k.tube([(s * .05, -.07, .22), (s * .055, -.115, .12), (s * .055, -.12, .07)], [.034, .028, .026], m, 10, sharp=100), ball((s * .055, -.135, .073), .028, m, (.9, 1.3, .6), 10)
    elif k.n == 5:
        ball((0, 0, .13), .10, m, (.92, .86, 1.3)), ball((0, -.012, .275), .076, m, (1.08, .92, .86)), ball((0, -.045, .12), .075, wh.but(tint=lin("#cdb48c")), (.8, .7, 1.2), 14)
        for s in (-1, 1):
            ball((s * .034, -.062, .287), .030, wh, (1, .5, 1), 14)
            ball((s * .034, -.078, .287), .015, dk, (1, .5, 1), 10), k.tube([(s * .045, -.02, .325), (s * .062, -.024, .365)], [.02, .003], m, 7), ball((s * .088, .01, .14), .06, m.but(tint=lin("#6a4a30")), (.32, .9, 1.55), 12), ball((s * .035, -.07, .012), .02, wh.but(tint=lin("#d99a3a")), (1.1, 1.3, .6), 8)
        k.tube([(0, -.078, .272), (0, -.10, .255)], [.012, .002], wh.but(tint=lin("#d99a3a")), 6)
    else:
        ball((0, .02, .075), .09, m, (.85, 1.35, .82)), k.tube([(0, -.075, .10), (0, -.10, .16), (0, -.098, .20)], [.045, .030, .030], m, 12, sharp=100), ball((0, -.105, .215), .040, m, (.95, 1.1, .95), 14), k.tube([(0, .12, .09), (0, .165, .125)], [.04, .008], m, 9, sharp=100)
        k.tube([(0, -.14, .208), (0, -.185, .202)], [.016, .013], wh.but(tint=lin("#d98a2c")), 9, flat=.45, up=(0, 0, 1))
        for s in (-1, 1):
            ball((s * .027, -.128, .226), .006, dk, n=8), ball((s * .072, .03, .085), .065, m.but(tint=lin(c) * .85), (.3, 1.3, .7), 12)


@kind("umbrella_stand", 4, {"stoop": 2, "sidewalk_shop": 1, "cafe": 1}, "household", scale=(.95, 1.05), budget=5000, coarse=380)
def umbrella_stand(k):
    """a pot by the door with folded umbrellas"""
    m = k.each([Mat("ceramic", "#2f5a7a", .15, wear=0, dirt=.2), IRON, Mat("wicker", "#b08a58", .9, wear=0, dirt=.3), Mat("galv", "#a2a5a3", .45, wear=.2, dirt=.4)])
    H, R = .50, .13
    if k.n == 1:
        for z in (.03, .25, H):
            t = np.linspace(0, TAU, 24, endpoint=False)
            k.tube(np.column_stack([R * np.cos(t), R * np.sin(t), 0 * t + z]), .007, m, 6, closed=True)
        for i in range(10):
            a = i * TAU / 10
            k.tube([(R * math.cos(a), R * math.sin(a), .03), (R * math.cos(a), R * math.sin(a), H)], .004, m, 5)
        k.lathe([(0, .012), (R, .012), (R, 0), (0, 0)][::-1], m, 20)
    else:
        k.lathe(fillet([(0, 0), (R * .86, 0), (R, .04), (R * (1.0 if k.n != 0 else .92), H * .6), (R * 1.04, H), (R * .96, H), (R * .92, .05), (0, .05)], .006), m, 28, sharp=60)
    for i in range(k.each([3, 4, 2, 5])):
        a = i * 2.4 + 1
        c = k.pick("#26282b #26282b #a8322c #2f5a8a #d8a53a #5a7a58 #7a4a6a".split())
        b, d = np.array([.05 * math.cos(a), .05 * math.sin(a), .06]), np.array([.10 * math.cos(a), .10 * math.sin(a), .80 + .05 * (i % 3)])
        u = d - b
        cloth = Mat("canvas", c, .7, wear=0, dirt=.2, cut=False)
        k.tube([b, b + u * .06, b + u * .35, b + u * .75, b + u * .84], [.006, .012, .026, .030, .012], cloth, 9, sharp=40), k.tube([b + u * .80, d], .0045, Mat("steel", "#b4b7b9", .3), 6)
        if i % 2:
            t = np.linspace(0, math.pi, 7)
            k.tube([*(d + np.array([.028 * (1 - math.cos(q)) * math.cos(a + 1), .028 * (1 - math.cos(q)) * math.sin(a + 1), .035 * math.sin(q)]) for q in t)], .009, k.pick([OAK, Mat("plastic", "#1a1b1c", .4)]), 8)
        else:
            k.tube([d, d + u * .12], .013, Mat("rubber", "#1b1b1c", .7), 9)


@kind("milk_can", 5, {"stoop": 2, "yard": 2, "sidewalk_shop": 1}, "decoration", scale=(.85, 1.05), budget=5000, coarse=360)
def milk_can(k):
    """an old milk churn or a tall vase with branches in it"""
    if k.n < 3:
        m = k.each([Mat("galv", "#8f9290", .5, wear=.4, dirt=.4), Mat("paint", "#3a5a6a", .5, wear=.7, dirt=.4), Mat("rust", "#7a4a34", .85, wear=0, dirt=.3)])
        k.lathe(fillet([(0, 0), (.145, 0), (.15, .02), (.15, .36), (.10, .47), (.085, .50), (.085, .55), (.105, .585), (.095, .585), (.078, .55), (.078, .50), (0, .48)], .004), m, 26), k.lathe([(.151, .04), (.154, .05), (.151, .06)], m, 26), k.lathe([(.151, .33), (.154, .34), (.151, .35)], m, 26)
        for s in (-1, 1):
            k.tube([(s * .092, 0, .50), (s * .16, 0, .50), (s * .165, 0, .42), (s * .135, 0, .40)], .007, m, 7)
        top = .54
    else:
        k.lathe(fillet([(0, 0), (.10, 0), (.15, .20), (.14, .38), (.085, .55), (.095, .62), (.085, .62), (.075, .55), (0, .5)], .01), Mat("ceramic", k.each(["#000", "#000", "#000", "#d9d2bf", "#2f4a4a"]), .18, wear=0, dirt=.2), 28, sharp=70)
        top = .58
    if k.n in (0, 1, 3, 4):
        for i in range(9 if not k.lod else 6):  # dry branches or eucalyptus
            a = i * 2.4
            d = np.array([.35 * math.cos(a), .35 * math.sin(a), 1.0 + .2 * (i % 3)])
            P = np.array([(.03 * math.cos(a), .03 * math.sin(a), top - .12)]) + np.linspace(0, 1, 5)[:, None] * d * k.u(.45, .72)
            k.tube(P, [.004, .0035, .003, .0025, .0015], Mat("wood", "#6a5038", .9), 5)
            if k.n in (0, 4):
                for j in range(5 if not k.lod else 3):
                    q = P[1] + (P[-1] - P[1]) * (j + .5) / (5 if not k.lod else 3)
                    for s in (-1, 1):
                        sprig(k, f"twig_olive_{j % 2}", q, (math.cos(a + s * 1.3), math.sin(a + s * 1.3), .5), .13, (0, 0, 1), .2, tint="#cfe0d8")


@kind("pet_carrier", 4, {"stoop": 1, "kerb_bulk": 2, "sidewalk_home": 1}, "household", scale=(.95, 1.1), budget=6000, coarse=420)
def pet_carrier(k):
    """a box for a cat or a small dog, its door open"""
    a, b = k.each([("#d9d2c2", "#7a7d80"), ("#5a7a9a", "#d9d6cc"), ("#a8a294", "#3a3c3f"), ("#c98a9a", "#e4e0d6")])
    L, W, H = .52, .34, .33
    lo, hi = Mat("plastic_grain", b, .6, wear=.3, dirt=.5), Mat("plastic_grain", a, .6, wear=.3, dirt=.4)
    ring = lambda w, l, z: np.column_stack([*np.array(rrect(w, l, .06, 3)).T, np.full(len(rrect(w, l, .06, 3)), z)])  # noqa: E731
    k.loft([ring(W - .05, L - .05, 0), ring(W - .01, L - .01, .06), ring(W, L, H * .48)], lo, caps=(True, False), sharp=40), k.loft([ring(W + .012, L + .012, H * .47), ring(W + .012, L + .012, H * .53)], lo, caps=(True, True), sharp=30)
    k.loft([ring(W, L, H * .52), ring(W - .02, L - .02, H * .85), ring(W - .07, L - .07, H)], hi, caps=(False, True), sharp=40)
    k.tube(fillet([(0, -.10, H - .005), (0, -.09, H + .045), (0, .09, H + .045), (0, .10, H - .005)], .02), .012, lo, 8)
    k.box((0, -L / 2 + .006, H * .52), (W * .62, .03, H * .66), Mat("plastic", "#141516", .9, wear=0, dirt=0), .02)
    for s in (-1, 1):  # slots
        for i in range(5):
            k.box((s * (W / 2 - .008), -.12 + i * .06, H * .72), (.022, .035, .012), Mat("plastic", "#0b0c0d", .9, wear=0), .004, detail=True)
    w = Mat("steel", "#b4b7b9", .35, wear=.2, dirt=.3)
    with k.at(W * .31, -L / 2 - .006, 0, rz=-k.each([75, 0, 110, 40])):
        for i in range(7):
            x = -W * .62 * i / 6
            k.tube([(x, 0, H * .20), (x, 0, H * .84)], .0028, w, 5)
        for z in (.20, .36, .52, .68, .84):
            k.tube([(0, 0, H * z), (-W * .62, 0, H * z)], .0028, w, 5)


@kind("bike_trailer", 3, {"sidewalk_home": 2, "driveway": 1, "park": 1}, "bikes", scale=(1, 1), budget=7000, coarse=520)
def bike_trailer(k):
    """a trailer for two children, behind a bicycle or without one"""
    c, d = k.each([("#d8a52a", "#2a2c2f"), ("#b8322a", "#3a3d40"), ("#4a8a6a", "#2a2c2f")])
    cl, bk = Mat("canvas", c, .85, wear=0, dirt=.35, cut=False), Mat("canvas", d, .9, wear=0, dirt=.35, cut=False)
    W = .62
    side = [(-.42, .20), (.36, .20), (.40, .40), (.30, .82), (.04, .92), (-.30, .52)]
    t = np.array(fillet(side, .06, 3, closed=True))
    R = lambda x, q=1.0: np.column_stack([np.full(len(t), x), (t[:, 0] - 0) * q, .52 + (t[:, 1] - .52) * q])  # noqa: E731
    k.loft([R(-W / 2, .94), R(-W / 2 + .03), R(W / 2 - .03), R(W / 2, .94)], cl, sharp=50)
    k.beam((0, -.335, .56), (0, .03, .925), W - .14, .012, Mat("plastic", "#1d2226", .12, wear=0, dirt=.2), (0, 1, 1))
    k.box((0, 0, .205), (W + .02, .80, .04), bk, .01)
    for s in (-1, 1):
        with k.at(s * (W / 2 + .07), .08, .25, ry=90):
            q = np.linspace(0, TAU, 28, endpoint=False)
            k.tube(np.column_stack([.228 * np.cos(q), .228 * np.sin(q), 0 * q]), .020, Mat("rubber", "#1b1b1c", .85, wear=.1, dirt=.6), 8, closed=True, up=(0, 0, 1), simplify=False), k.tube(np.column_stack([.205 * np.cos(q), .205 * np.sin(q), 0 * q]), .008, Mat("steel", "#a9acad", .35), 6, closed=True, up=(0, 0, 1), simplify=False)
            k.lathe(fillet([(0, -.03), (.02, -.03), (.02, .03), (0, .03)], .003), IRON, 10)
            for i in range(14 if not k.lod else 6):
                a = i * TAU / (14 if not k.lod else 6)
                k.tube([(.018 * math.cos(a), .018 * math.sin(a), .02 * (-1) ** i), (.203 * math.cos(a), .203 * math.sin(a), 0)], .0014, Mat("steel", "#c4c7c9", .3), 4, detail=True)
        k.beam((s * (W / 2 + .02), .08, .24), (s * (W / 2 + .07), .08, .25), .03, .02, IRON)
    k.tube(spline([(W / 2 - .04, -.36, .21), (W / 2 + .02, -.62, .22), (W / 2 - .06, -.95, .30), (W / 2 - .12, -1.12, .34)], 4), .014, Mat("steel", "#a9acad", .35, wear=.2, dirt=.3), 9)
    k.tube([(-.22, .38, .42), (-.22, .52, .82), (.22, .52, .82), (.22, .38, .42)], .011, IRON, 8), k.tube([(-.18, .40, .60), (-.18, .56, 1.25)], .003, IRON, 4)
    k.grid(lambda u, v: np.column_stack([-.18 + .18 * u, .535 + .02 * np.sin(u * 5) + .02 * u, 1.18 + (v - .5) * .13 * (1 - u * .97)]), 4, 2, Mat("canvas", "#e8641c", .8, wear=0, cut=False), thick=.002)


@kind("stone_basin", 4, {"yard": 2, "stoop": 1}, "decoration", scale=(.9, 1.1), budget=4200, coarse=320)
def stone_basin(k):
    """a bowl of stone with water, or with succulents"""
    m = Mat("concrete", k.each(["#8a857a", "#a29a8a", "#6f6e6a", "#97907f"]), .9, wear=.2, dirt=.6, var=.1)
    with k.warp(lump(.012, .12, k.n)):
        k.lathe(fillet([(0, 0), (.16, 0), (.24, .10), (.27, .22), (.235, .235), (.20, .20), (0, .17)], .01), m, 30, sharp=60)
    if k.n in (0, 2):
        k.lathe([(0, .205), (.205, .205)][::-1], Mat("ceramic", "#2a3a34", .03, wear=0, dirt=.05), 28)
        for i in range(5):
            a, r = i * 2.4, .06 + .02 * i
            k.lathe([(0, .0025), (.022, .002), (.026, 0)][::-1], Mat("ceramic", ["#8a857a", "#5a5a56", "#b0a894"][i % 3], .5), 9, c=(r * math.cos(a), r * math.sin(a), .204))
        if k.n == 2:
            k.tube(spline([(-.34, .02, .30), (-.10, .02, .34), (.02, .02, .30)], 4), .020, Mat("wood", "#a8a05a", .5), 10), k.tube([(-.34, .02, 0), (-.34, .02, .36)], .022, Mat("wood", "#9a9450", .5), 10)
    else:
        k.lathe([(0, .215), (.20, .205)][::-1], Mat("soil", "#4a3a2a", dirt=0, cut=False), 20)
        for i in range(9):
            a, r = i * 2.4, .055 * math.sqrt(i)
            rosette(k, (r * math.cos(a), r * math.sin(a), .215), k.u(.035, .065), k.pick(["#7a9a7a", "#8a7a8a", "#9aa86a", "#6a8a8a"]), 11, .5)
