"""The fourth set. At homes: wreaths on doors, bags of water and guards round young trees, gardeners' gear, raked leaves, sacks of cuttings, chairs that keep a parking space. In parks: birthdays, balloons, lawn games,
yoga mats, kites, baskets for flying discs. At work: platforms on ropes before tall houses, window washers, open manholes, roofers, tyres and engines before garages."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import crumple, rosette, wheel
from recipes_flora import LEAF, OVAL, PETAL, fol, unit
from recipes_goods import words
from recipes_litter import rods
from recipes_street import netting

BLACK = Mat("plastic", "#1b1c1e", .5, wear=.3, dirt=.4)
RUB = Mat("rubber", "#1d1d1e", .85, wear=.1, dirt=.6)
STEEL = Mat("steel", "#a9acad", .32, wear=.25, dirt=.4)
ALU = Mat("steel", "#c4c7c8", .38, wear=.3, dirt=.4)
IRON = Mat("paint", "#1f2022", .45, .3, wear=.45, dirt=.45)
YELLOW = Mat("paint", "#dba51e", .45, wear=.6, dirt=.5)
ORANGE = Mat("plastic", "#d8480f", .5, wear=.45, dirt=.55, fade=.15)
PINE = Mat("wood", "#b8925c", .8, wear=.2, dirt=.4)
ROPE = Mat("canvas", "#cfc2a0", .9, wear=.1, dirt=.3)
KRAFT = Mat("cardboard", "#b18a5c", .95, wear=.2, dirt=.35)
WHITE = Mat("plastic", "#e4e2da", .4, wear=.25, dirt=.4)
HOMES = {"sidewalk_home": .4}


def rope(k, P, r=.004, m=ROPE, n=6, seg=5):
    k.tube(spline(np.asarray(P, float), n), r, m, seg, simplify=False)


def ring(k, c, R, r, m, seg=32, sy=1.0, n=8):
    k.tube([(c[0] + R * math.cos(a), c[1] + R * sy * math.sin(a), c[2]) for a in np.linspace(0, TAU, seg, endpoint=False)], r, m, n, closed=True, up=(0, 0, 1), simplify=False)


def cone(k, x, y, h=.71, c=ORANGE):
    r = h * .176
    k.box((x, y, .013), (h * .5, h * .5, .026), RUB, .005)
    k.lathe([(r, .026), (r * .72, h * .30)], c, 22, c=(x, y, 0)), k.lathe([(r * .72, h * .30), (r * .5, h * .52)], Mat("plastic", "#e2e2dc", .3, wear=.4, dirt=.5), 22, c=(x, y, 0))
    k.lathe([(r * .5, h * .52), (.024, h * .98), (.018, h), (.012, h * .98)], c, 22, c=(x, y, 0))


def balloon(k, p, col, r=.14, foot=(0, 0, 0), foil=False, tie=None):
    """a balloon at p and its string down to foot"""
    p = np.asarray(p, float)
    a = np.linspace(-math.pi / 2, math.pi / 2, 12 if not k.lod else 7)
    q = np.column_stack([r * np.cos(a), r * 1.2 * np.sin(a) - .3 * r * np.exp(-((a + math.pi / 2) / .4) ** 2)])
    q[0, 0], q[-1, 0] = .006, 0
    with k.at(*p, k.u(-14, 14), k.u(-14, 14)):
        if foil:                                                                           # a star or a round one of foil, flat and creased at its seam
            five = foil == "star"
            t = np.linspace(0, TAU, 40, endpoint=False)
            R = r * 1.35 * (1 + (.30 * (np.abs(((t * 5 / TAU) % 1) - .5) * 2 - .5) if five else 0) + .015 * np.sin(t * 20))
            rim = np.column_stack([R * np.sin(t), 0 * t, R * np.cos(t)])
            m = Mat("steel", col, .22, wear=0, dirt=.05)
            for s in (-1, 1):
                k.loft([rim, rim * [.86, 1, .86] + [0, s * .055, 0], rim * [.55, 1, .55] + [0, s * .085, 0], rim * [.02, 1, .02] + [0, s * .095, 0]][::s], m, (False, False), sharp=70)
            low = np.array([0, 0, -r * 1.3])
        else:
            k.lathe([(0, q[0, 1] - .013), (.014, q[0, 1] - .015), *q], Mat("rubber", col, .16, wear=0, dirt=.04, var=.02, dust=0), 22, sharp=90)
            low = np.array([0, 0, q[0, 1] - .012])
    tie = np.asarray(foot if tie is None else tie, float)
    a = p + low
    if not k.lod:
        rope(k, [a, a * [.8, .8, 1] + tie * [.2, .2, 0] + [k.u(-.03, .03), k.u(-.03, .03), -(a[2] - tie[2]) * .35], a * [.3, .3, 0] + tie * [.7, .7, 0] + [0, 0, tie[2] + (a[2] - tie[2]) * .25], tie], .0012, Mat("straw", "#e6e2d8", .8, wear=0), 4, 3)


BRIGHT = ["#c22a34", "#e0b02a", "#2f6fae", "#3f8a5a", "#c65a8a", "#e6e2d8", "#d8702a", "#7a4fa0"]


# ------------------------------------------------------------------ at homes
@kind("door_wreath", 8, {}, "flowers", scale=(.92, 1.1), budget=5200, coarse=420, mount=(1.45, 1.6), grown=True)
def door_wreath(k):
    """hangs on a door, origin = its middle on the door: silver eucalyptus, laurel, fir with berries and a bow, dried flowers, lavender, olive, succulents, half a wreath on a hoop of brass"""
    n, g = k.n, np.random.default_rng((k.seed, 5))
    R = k.each([.17, .19, .18, .17, .15, .18, .14, .20])
    if n == 7:
        with k.at(0, -.02, 0, rx=90):
            ring(k, (0, 0, 0), R, .0035, Mat("steel", "#b8924a", .3, wear=.2), 44, 1, 6)
    else:
        with k.at(0, -.025, 0, rx=90):
            ring(k, (0, 0, 0), R, .013, Mat("straw", "#6a5236", .95, wear=0, dirt=.3), 36, 1, 7)
    m = k.each([190, 200, 420, 170, 300, 260, 0, 90])
    a = g.uniform(0, TAU, m) if n != 7 else g.uniform(-.2, 2.9, m) + math.pi
    rad = np.column_stack([np.cos(a), 0 * a, np.sin(a)])
    run = np.column_stack([-np.sin(a), 0 * a, np.cos(a)])
    out = g.uniform(-1, 1, (m, 1)) * rad + np.column_stack([0 * a, -g.uniform(.1, 1, m), 0 * a])
    P = rad * R + [0, -.03, 0] + unit(out) * .016
    D = run * g.uniform(.5, 1.1, (m, 1)) + out * .75 + g.normal(0, .15, (m, 3))
    if n == 0:
        fol(k, P, D, .058, .40, ("#8fa39a", "#a4b3a8", "#7d9488", "#b0bab0"), (0, -1, 0), shape=lambda t: np.sin(np.clip(t * 1.05, 0, 1) * math.pi) ** .55, seed=3)
    elif n == 1:
        fol(k, P, D, .085, .20, ("#4a6a34", "#3c5a2c", "#5d7a40"), (0, -1, 0), curl=.15, seed=3)
    elif n == 2:
        fol(k, P, D, .060, .035, ("#2f4f34", "#3f5f3c", "#274530"), (0, -1, 0), seed=3, share=.4)
        for i in range(16):
            t = i / 16 * TAU + k.u(-.15, .15)
            k.lathe([(0, -.009), (.007, -.005), (.009, 0), (.006, .007), (0, .009)], Mat("ceramic", "#a81e22", .2, wear=0, dirt=.05), 8, c=(R * math.cos(t) + k.u(-.02, .02), -.055, R * math.sin(t) + k.u(-.02, .02)))
        red = Mat("canvas", "#9a1f26", .7, wear=0, dirt=.1)
        for s in (-1, 1):                                                                  # the bow
            k.grid(lambda u, v, s=s: (s * (.005 + .075 * np.sin(u * math.pi) + 0 * v), -.062 - .02 * np.sin(u * TAU), -R + .045 * np.sin(u * math.pi) * (u - .5) * 2 + (v - .5) * (.012 + .035 * np.sin(u * math.pi))), 12, 2, red, thick=.0012)
            k.grid(lambda u, v, s=s: (s * (.01 + .05 * u) + (v - .5) * .03, -.058 - .008 * np.sin(u * 7), -R - .17 * u), 7, 2, red, thick=.0012)
        k.pillow((0, -.066, -R), (.03, .022, .028), red, .008, (3, 2, 3))
    elif n == 3:
        fol(k, P, D, .075, .03, ("#c9b184", "#b89a6a", "#d8c8a0"), (0, -1, 0), seed=3)
        q = g.permutation(m)[:70]
        fol(k, P[q] + [0, -.01, 0], unit(D[q] + [0, -.8, 0]), .035, .42, ("#c98a94", "#d8a8a0", "#b06a78", "#e0cdb0"), (0, -1, 0), seed=4, mat=PETAL)
    elif n == 4:
        fol(k, P, D, .070, .045, ("#8a9a82", "#9aa890"), (0, -1, 0), seed=3)
        q = g.permutation(m)[:150]
        fol(k, P[q], unit(D[q] + [0, -.35, 0]), .062, .10, ("#7a68a0", "#8a78b0", "#6a5890"), (0, -1, 0), seed=4, mat=PETAL, fold=.6)
    elif n == 5:
        fol(k, P, D, .060, .11, ("#7f8c66", "#93a07c", "#6b7a55", "#a8b096"), (0, -1, 0), seed=3)
        for i in range(14):
            t = g.uniform(0, TAU)
            k.lathe([(0, -.011), (.007, -.006), (.008, .002), (0, .011)], Mat("ceramic", k.pick("#3a2c38 #5a6a34"), .3, wear=0), 8, c=(R * math.cos(t) + k.u(-.025, .025), -.05, R * math.sin(t) + k.u(-.02, .02)))
    elif n == 6:
        for i in range(17):
            t = i / 17 * TAU
            with k.at(R * math.cos(t) * k.u(.92, 1.12), -.032, R * math.sin(t) * k.u(.92, 1.12), rx=90 + k.u(-14, 14), ry=k.u(-14, 14)):
                rosette(k, (0, 0, 0), k.u(.026, .044), k.pick("#8fa88f #7f9f5a #5a3a48 #a8b58a #9ab0a8"), 7 if k.lod else 14, .44, k.pick("#b8737a #c96a4a #c08a98"))
    else:
        fol(k, P, D, .085, .16, ("#5d7a48", "#6f8a58", "#4d6a3c"), (0, -1, 0), seed=3, share=.5)
        for i in range(7):
            t = math.pi + .5 + 1.9 * i / 6
            c = np.array([R * math.cos(t), -.045, R * math.sin(t)])
            d = unit(np.column_stack([g.normal(0, .8, 16), -np.ones(16), g.normal(0, .8, 16)]))
            fol(k, np.repeat(c[None], 16, 0), d, .030, .45, (("#e6dccb", "#d8b0a0", "#c97a6a")[i % 3],), (0, -1, 0), seed=20 + i, mat=PETAL)
    k.tube([(0, -.004, R + .10), (0, -.012, R + .02)], .003, Mat("canvas", "#cfc6b0", .8, wear=0), 4)


@kind("tree_bag", 4, {}, "garden", scale=(.95, 1.08), budget=2600, coarse=420)
def tree_bag(k):
    """a bag that waters a young tree, zipped round the trunk (the trunk stands in the middle): full, slack, a flat ring, two of them"""
    n = k.n
    if n == 2:
        m = Mat("canvas", "#5a4028", .75, wear=.3, dirt=.6)
        k.lathe(fillet([(.10, .012), (.12, .0), (.42, .0), (.46, .05), (.42, .115), (.13, .10), (.10, .05)], .03, 3), m, 34, sy=.92, sharp=60)
        k.lathe([(0, .0), (.022, .0), (.022, .022), (0, .022)], BLACK, 12, c=(.30, -.05, .108))
        return
    for i in range(2 if n == 3 else 1):
        z0, H, c = 0, k.each([.74, .66, 0, .72]), k.each(["#3f5f34", "#4a6238", "#000", "#5f6a2a"])
        m = Mat("canvas", c, .72, wear=.25, dirt=.55, fade=.2)
        full, sd = k.each([1.0, .62, 1, .85]), k.seed % 97

        def skin(u, v):
            a = u * TAU
            low = (1 - v) ** 1.4
            r = .055 + (.235 * full) * (low * .9 + .12) * np.where(v < .06, .75 + v * 4, 1) * (1 + .10 * np.cos(2 * a) + .05 * np.sin(a * 5 + v * 6 + sd) * (1.4 - full))
            r = r + .010 * np.sin(a * 13 + 9 * v) * (v > .5) + .012 * (1 - full) * np.sin(v * 25 + a * 2)
            return r * np.cos(a), r * np.sin(a), z0 + H * v
        k.grid(skin, 40, 18, m, closed_u=True, solid=False, thick=.004, sharp=60)
        for s in ((-1, 1) if n == 3 else (-1,)):                                              # zip and strap
            v = np.linspace(.03, .98, 9)
            p = np.column_stack(skin(np.full(9, .75 if s < 0 else .25), v)) + [0, s * .003, 0]
            k.tube(p, .0055, BLACK, 5, simplify=False)
        k.grid(lambda u, v: (.075 * np.cos(u * TAU) * (1.0 + .08 * v), .075 * np.sin(u * TAU) * (1 + .08 * v), H - .07 + .04 * v), 20, 1, BLACK, closed_u=True, thick=.003)


def _slats(k, W, D, H, w, gap, m, tops=None):
    for s in (-1, 1):
        for L, y in ((W, D / 2), (D, W / 2)):
            q = max(2, int(L / (w + gap)))
            for i in range(q):
                u = (i + .5) / q * L - L / 2
                with k.at(rz=0 if L == W and y == D / 2 else 90):
                    k.box((u, s * y, H / 2), (w, .016, H * (1 + k.u(-.02, .02))), m, .003)


@kind("tree_guard", 6, {}, "garden", scale=(1, 1), budget=5200)
def tree_guard(k):
    """round the foot of a young tree, which stands in the middle: iron bars, slats, wire, low hoops round the bed, bamboo and rope, an iron fence with a sign"""
    n = k.n
    if n == 0:                                                                             # bars that open like a flower
        for i in range(14):
            a = i * TAU / 14
            q = np.array([math.cos(a), math.sin(a), 0])
            k.tube(spline([q * .27 + [0, 0, .0], q * .27 + [0, 0, .7], q * .27 + [0, 0, 1.15], q * .33 + [0, 0, 1.32], q * .39 + [0, 0, 1.36]], 4), .007, IRON, 6)
        for z in (.10, .72, 1.18):
            ring(k, (0, 0, z), .27, .008, IRON, 28, 1, 6)
    elif n == 1:
        w = Mat("wood_grey", "#9a8a74", .9, wear=.3, dirt=.45)
        _slats(k, .72, .72, .62, .060, .035, w)
        for z in (.12, .50):
            for s in (-1, 1):
                k.box((0, s * .345, z), (.70, .022, .045), w, .003), k.box((s * .345, 0, z), (.022, .70, .045), w, .003)
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * .335, y * .335, .36), (.05, .05, .72), w, .004)
    elif n == 2:                                                                           # wire on three stakes
        g = Mat("galv", "#a4a7a6", .45, wear=.3, dirt=.4)
        for i in range(18):
            a = i * TAU / 18
            k.tube([(.24 * math.cos(a), .24 * math.sin(a), .02), (.24 * math.cos(a), .24 * math.sin(a), 1.12)], .0017, g, 4)
        for z in np.arange(.04, 1.13, .12):
            ring(k, (0, 0, z), .24, .0017, g, 24, 1, 4)
        for i in range(3):
            a = i * TAU / 3 + .3
            k.box((.262 * math.cos(a), .262 * math.sin(a), .62), (.035, .035, 1.24), PINE, .003)
    elif n == 3:                                                                           # hoops round the whole bed
        for s in (-1, 1):
            for i in range(4):
                x = (i - 1.5) * .30
                k.tube(fillet([(x - .16, s * .46, 0), (x - .16, s * .46, .36), (x + .16, s * .46, .36), (x + .16, s * .46, 0)], .15, 6), .008, IRON, 7)
            for i in range(3):
                y = (i - 1) * .30
                k.tube(fillet([(s * .62, y - .16, 0), (s * .62, y - .16, .36), (s * .62, y + .16, .36), (s * .62, y + .16, 0)], .15, 6), .008, IRON, 7)
    elif n == 4:                                                                           # bamboo and rope
        b = Mat("straw", "#b89a5a", .55, wear=.1, dirt=.3)
        for i in range(8):
            a = i * TAU / 8
            with k.at(.38 * math.cos(a), .38 * math.sin(a), 0, k.u(-4, 4), k.u(-4, 4)):
                k.lathe([(0, 0), *[(.012 + .0025 * (j % 2), .1 * j + .02) for j in range(8)], (0, .74)], b, 8)
        for z in (.30, .60):
            P = []
            for i in range(8):
                a, b_ = i * TAU / 8, (i + 1) * TAU / 8
                P += [(.392 * math.cos(a), .392 * math.sin(a), z), (.37 * math.cos((a + b_) / 2), .37 * math.sin((a + b_) / 2), z - .05)]
            k.tube(spline(P, 3, closed=True), .0065, ROPE, 6, closed=True, simplify=False)
    else:                                                                                  # a little fence and a board with a wish
        m = Mat("paint", "#23402f", .45, .2, wear=.5, dirt=.4)
        for s in (-1, 1):
            for L, y, rz in ((1.0, .40, 0), (.80, .50, 90)):
                with k.at(rz=rz):
                    for z in (.10, .40):
                        k.box((0, s * y, z), (L, .012, .022), m, .002)
                    for i in range(int(L / .1) + 1):
                        x = -L / 2 + L * i / int(L / .1)
                        k.box((x, s * y, .25), (.010, .010, .50), m, .001), k.lathe([(0, .50), (.011, .505), (.007, .52), (0, .55)], m, 6, c=(x, s * y, 0))
        with k.at(.18, -.415, .27, rz=2):
            k.box((0, 0, 0), (.30, .008, .20), Mat("wood_paint", "#e2dccb", .7, wear=.5, dirt=.4), .003)
            words(k, "I AM THIRSTY", "PermanentMarker", .030, "#2f5f3a", 0, -.0048, .035, .25, deep=.0005), words(k, "one bucket a week, please", "CaveatBrush", .022, "#33302c", 0, -.0048, -.03, .26, deep=.0005)


def _blower(k, c, rz=0):
    """a leaf blower one wears on the back"""
    o = Mat("plastic", c, .45, wear=.45, dirt=.5)
    with k.at(rz=rz):
        k.box((0, 0, .03), (.36, .30, .05), BLACK, .012), k.box((0, .10, .26), (.32, .05, .46), BLACK, .02)
        k.pillow((0, -.06, .25), (.33, .24, .32), o, .06, (6, 5, 5), puff=.012), k.lathe(fillet([(0, .0), (.12, 0), (.135, .02), (.135, .05), (.10, .065), (0, .065)], .008), BLACK, 24, c=(0, -.05, .41))
        k.box((.10, -.10, .10), (.12, .16, .10), Mat("plastic", "#e4e2da", .35, dirt=.5), .02)
        P = spline([(.16, -.05, .16), (.30, -.12, .14), (.40, -.24, .20), (.44, -.42, .16), (.40, -.60, .06)], 5)
        k.tube(P, .040, BLACK, 12), k.tube([(.40, -.60, .06), (.33, -.95, .045), (.25, -1.28, .04)], .034, BLACK, 12), k.tube([(.25, -1.28, .04), (.235, -1.36, .04)], .040, o, 12)
        for s in (-1, 1):
            k.tube(spline([(s * .10, .13, .47), (s * .13, .24, .42), (s * .13, .25, .20), (s * .11, .13, .07)], 4), .018, Mat("canvas", "#26282a", .85, dirt=.4), 6, flat=.35)


def _rake(k, a, b, c="#3f6a3a", fan=True):
    """from the end of the stick a to the head b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = unit(b - a)
    s = unit(np.cross(d, (0, 0, 1)))
    k.tube([a, b], .013, PINE, 8)
    m = Mat("plastic" if fan else "steel", c if fan else "#8a8c8d", .5, wear=.4, dirt=.5)
    for i in range(15):
        t = (i - 7) / 7
        tip = b + d * (.42 - .06 * t * t) + s * t * .27
        k.tube([b, b * .4 + tip * .6 + [0, 0, .015], tip, tip + d * .02 + [0, 0, -.035]], .0035, m, 4)
    k.tube([b + d * .22 - s * .125, b + d * .235, b + d * .22 + s * .125], .005, m, 5)


@kind("gardener_kit", 4, HOMES, "garden", scale=(1, 1), budget=7000)
def gardener_kit(k):
    """what a gardener has put down before a house: blower and rake, a trimmer with its fuel, a tarp of cuttings, bin and brooms"""
    n = k.n
    gn, g = ("#5d7a3c", "#6f8a48", "#4a6a34", "#8a8a4a"), np.random.default_rng((k.seed, 3))
    if n == 0:
        _blower(k, "#d8601c", 12), _rake(k, (-.55, .55, .02), (-.75, -.55, .03))
    elif n == 1:                                                                           # trimmer on a long tube, can, gloves
        o = Mat("plastic", "#c8781c", .45, wear=.4, dirt=.5)
        k.tube([(-.85, .05, .10), (.62, -.05, .06)], .013, ALU, 8), k.pillow((-.955, .06, .125), (.17, .15, .15), o, .035, (4, 4, 4), puff=.005), k.box((-.95, .06, .038), (.15, .12, .055), Mat("plastic", "#d9d6cc", .4, wear=.2, dirt=.5), .015), k.lathe([(0, 0), (.040, 0), (.040, .035), (.030, .045), (0, .045)], BLACK, 16, c=(-.955, -.035, .10)), k.box((-1.045, .06, .125), (.05, .10, .10), BLACK, .012), k.tube([(-.93, .10, .19), (-.93, .145, .19)], .016, STEEL, 8)
        k.tube(fillet([(-.40, .02, .09), (-.36, -.16, .16), (-.28, -.16, .16), (-.26, .01, .085)], .05), .012, BLACK, 8)
        with k.at(.68, -.055, .03):
            k.lathe([(0, .0), (.045, .0), (.055, .03), (.03, .06), (0, .06)], BLACK, 18), k.grid(lambda u, v: ((.06 + .11 * v) * np.cos(2.2 + u * 2.6), (.06 + .11 * v) * np.sin(2.2 + u * 2.6), .055 - .03 * v ** 2), 14, 3, o, thick=.004)
        k.box((-.20, .42, .13), (.24, .15, .24), Mat("plastic", "#b8261e", .45, wear=.4, dirt=.5), .03), k.tube(fillet([(-.28, .42, .25), (-.26, .42, .31), (-.14, .42, .31), (-.12, .42, .25)], .02), .012, Mat("plastic", "#b8261e", .45), 8)
        k.lathe([(0, .25), (.025, .25), (.025, .28), (0, .28)], BLACK, 12, c=(-.09, .42, 0))
    elif n == 2:                                                                           # cuttings on a sheet, pulled together at the corners
        t = Mat("canvas", "#2f5f8a", .7, wear=.4, dirt=.5)

        def sheet(u, v):
            x, y = (u - .5) * 2, (v - .5) * 2
            q = np.maximum(np.abs(x), np.abs(y))
            z = .012 + .22 * np.clip((q - .55) / .45, 0, 1) ** 1.5 * (.6 + .7 * (np.abs(x * y))) + .02 * vnoise(np.column_stack([x * .8, y * .8, 0 * x]), .3, k.seed % 90)
            return x * (.86 - .14 * np.abs(y) * (q > .6)), y * (.74 - .12 * np.abs(x) * (q > .6)), z
        k.grid(sheet, 18, 16, t, thick=.003, sharp=60)
        P = g.normal(0, 1, (620, 2)) * [.24, .20]
        P = P[np.hypot(P[:, 0] / .62, P[:, 1] / .52) < 1]
        z = .05 + .24 * np.exp(-(np.hypot(P[:, 0] / .36, P[:, 1] / .30)) ** 2) * g.uniform(.55, 1, len(P))
        D = np.column_stack([g.normal(0, 1, (len(P), 2)), g.uniform(-.2, .9, len(P))])
        k.grid(lambda u, v: (.50 * v * np.cos(u * TAU), .42 * v * np.sin(u * TAU), .03 + .22 * np.exp(-(v / .6) ** 2)), 18, 6, Mat("leaf", "#3a4a26", .95, wear=0), closed_u=True)
        fol(k, np.column_stack([P, z]), D, .075, .22, gn, seed=6, share=.35)
        _rake(k, (.95, .30, .03), (.42, -.86, .03), "#c8a02a")
    else:                                                                                  # bin on wheels with brooms in it
        c = Mat("plastic", "#4a4c4e", .6, wear=.4, dirt=.55)
        k.lathe(fillet([(0, .06), (.21, .06), (.265, .72), (.285, .73), (.285, .76), (.25, .76), (.20, .10), (0, .10)], .01), c, 32)
        for i in range(5):
            a = i * TAU / 5
            k.lathe([(0, 0), (.025, 0), (.025, .04), (0, .05)], RUB, 10, c=(.18 * math.cos(a), .18 * math.sin(a), 0))
        k.lathe([(0, .66), (.235, .66)], Mat("leaf", "#4a4a2c", .95, wear=0), 20)
        a = g.uniform(0, TAU, 170)
        q = .22 * np.sqrt(g.random(170))
        fol(k, np.column_stack([q * np.cos(a), q * np.sin(a), .66 + g.uniform(0, .10, 170)]), np.column_stack([np.cos(a), np.sin(a), g.uniform(0, 1.6, 170)]), .08, .2, gn + ("#9a7a3a",), seed=7, share=.4)
        for x, y, tx, ty in ((-.12, .08, -.30, .16), (.10, .10, .16, .22)):
            k.tube([(x, y, .15), (tx, ty, 1.45)], .013, PINE, 8)
        with k.at(-.31, .163, 1.47, ry=-8):
            k.box((0, 0, .05), (.30, .05, .05), Mat("wood_paint", "#8a2a24", .7, wear=.6), .008), k.box((0, 0, .11), (.29, .045, .09), Mat("coir", "#b8934a", .95), .01)
        _rake(k, (.10, .10, .2), (.17, .23, 1.35), "#2f5a7a")


FALLEN = [("#8a5a2a", "#a8742f", "#6f4a26", "#b88a3a"), ("#d8b02a", "#e0c04a", "#c89a24", "#b8a03a"), ("#8a2a24", "#a83a24", "#6a2430", "#b85a2a"), ("#7a6a34", "#8f7a3a", "#5a6a34", "#a88a4a")]


@kind("leaf_pile", 4, HOMES, "nature", scale=(.85, 1.2), budget=7600, coarse=900)
def leaf_pile(k):
    """raked together and not picked up yet: plane, ginkgo, plum and maple, mixed with twigs; a rake lies by the second"""
    n, g = k.n, np.random.default_rng((k.seed, 2))
    A, B, H = k.each([(.85, .55, .26), (.62, .56, .30), (.75, .60, .24), (1.05, .45, .22)])
    under = lin(("#4a3420", "#8a7424", "#4a2018", "#4a4226")[n])
    top = lambda x, y: H * np.exp(-1.5 * ((x / A) ** 2 + (y / B) ** 2)) * (1 + .25 * vnoise(np.column_stack([x, y, 0 * x]), .28, k.seed % 90)) - .035  # noqa: E731
    rim = lambda u: 1.0 + .13 * np.sin(5 * u * TAU + n) + .09 * np.sin(11 * u * TAU + 2 * n)  # noqa: E731   ragged, and inside the outermost leaves

    def heap(u, v):
        x, y = A * .80 * rim(u) * v * np.cos(u * TAU), B * .80 * rim(u) * v * np.sin(u * TAU)
        return x, y, np.maximum(top(x, y) - .012, .003) * (v < .99)
    k.grid(heap, 44, 14, Mat("leaf", "#ffffff", .95, wear=0, dirt=.2), closed_u=True, tint=lambda u, v: under[None] * g.uniform(.35, 1.25, (len(u), 1)))      # nothing of it shows between the leaves
    m = 790
    P = g.normal(0, 1, (m, 2)) * [A * .46, B * .46]
    q, a = 1.18 * g.random(m // 2) ** .30, g.uniform(0, TAU, m // 2)                 # as many at the rim as in the middle, and some that the rake has missed
    P[:m // 2] = np.column_stack([A * q * np.cos(a), B * q * np.sin(a)]) * (1 + .25 * (g.random((m // 2, 1)) < .12))
    z = np.maximum(top(P[:, 0], P[:, 1]), 0) + g.uniform(.004, .022, m)
    e = .04
    N = unit(np.column_stack([-(top(P[:, 0] + e, P[:, 1]) - top(P[:, 0] - e, P[:, 1])) / (2 * e), -(top(P[:, 0], P[:, 1] + e) - top(P[:, 0], P[:, 1] - e)) / (2 * e), np.ones(m)]))
    N[z < .03] = [0, 0, 1]
    D = g.normal(0, 1, (m, 3))
    D = unit(D - (D * N).sum(1, keepdims=True) * N + N * g.uniform(-.05, .5, (m, 1)))
    fan = lambda t: np.clip(t * 1.6, .05, 1) * np.where(t > .92, .8, 1)  # noqa: E731
    fol(k, np.column_stack([P, z]), D, (.115, .070, .075, .085)[n], (.42, .55, .34, .30)[n], FALLEN[n], N, curl=.5, fold=.15, shape=(OVAL, fan, OVAL, OVAL)[n], seed=8, share=.4, nt=2)
    if n == 3:
        rods(k, g.normal(0, 1, (22, 2)) * [A * .5, B * .5], g.uniform(.15, .4, 22), g.uniform(0, TAU, 22), .006, lin("#5a4a38"), z=.05)
    if n == 1:
        _rake(k, (.95, .75, .02), (.25, -.62, .04), "#2f6a4a")


@kind("yard_waste", 4, HOMES, "garden", scale=(.95, 1.06), budget=6500)
def yard_waste(k):
    """for the green collection: tall sacks of brown paper with cuttings, twigs tied in bundles"""
    n, g = k.n, np.random.default_rng((k.seed, 4))

    def sack(x, y, rz, H=.72, open_=True):
        with k.at(x, y, 0, rz=rz):
            W, D = .40, .30
            sd = k.seed % 90 + x * 10
            rings = []
            for z in np.linspace(0, 1, 8):
                q = rrect(W * (1 + .05 * math.sin(z * 3)), D * (1 + .10 * math.sin(z * 3.1)), .05, 4)
                p = np.column_stack([q, np.full(len(q), z * H)])
                p[:, :2] += (vnoise(p + sd, .16, 7) - .5)[:, None] * .045 * unit(q)
                rings.append(p)
            lip = rings[-1].copy()
            rings += [lip * [.98, .98, 1] + [0, 0, .001], lip * [.95, .94, 1] - [0, 0, .10]]
            k.loft(rings, KRAFT, (True, False), sharp=50)
            words(k, k.pick(["YARD TRIMMINGS", "GREEN WASTE", "LEAVES ONLY"]), "ArchivoBlack", .030, "#4a5f34", 0, -D / 2 * 1.115, .40, .26, deep=.0006)
            k.lathe([(0, H - .07), (.17, H - .08)], Mat("leaf", "#4a4a2a", .95, wear=0), 14, sy=.75)
            m = 90
            P = np.column_stack([g.uniform(-.16, .16, m), g.uniform(-.11, .11, m), H - .07 + g.uniform(0, .05, m)])
            fol(k, P, np.column_stack([g.normal(0, .8, (m, 2)), g.uniform(.1, 1.5, m)]), .10, .16, ("#6f8a48", "#5d7a3c", "#8a7a3a", "#a08a4a"), seed=int(10 + abs(x) * 100), share=.4)

    def bundle(x, y, rz, L=1.1):
        w = Mat("wood_grey", "#6f5f4c", .95, wear=0, dirt=.3, var=.2)
        with k.at(x, y, .10, rz=rz):
            for i in range(16):
                a, q = i * 2.4, .085 * math.sqrt((i + .5) / 16)
                c = np.array([0, q * math.cos(a), q * math.sin(a)])
                k.tube([c + [-L / 2 + k.u(-.1, .1), k.u(-.03, .03), k.u(-.02, .02)], c, c + [L / 2 + k.u(-.12, .12), k.u(-.05, .05), k.u(-.02, .05)]], k.u(.006, .013), w, 5)
            for s in (-1, 1):
                k.tube([(s * L * .24, .10 * math.cos(a), .10 * math.sin(a)) for a in np.linspace(0, TAU, 14, endpoint=False)], .004, ROPE, 5, closed=True, up=(1, 0, 0), simplify=False)
            m = 70
            fol(k, np.column_stack([g.uniform(L * .1, L * .55, m), g.normal(0, .06, m), g.uniform(-.05, .10, m)]), np.column_stack([np.ones(m), g.normal(0, .7, m), g.normal(.2, .5, m)]), .07, .2, ("#6f7a48", "#8a7a44", "#5d6a3c"), seed=30, share=.4)
    if n == 0:
        sack(-.24, 0, 4), sack(.24, .03, -8)
    elif n == 1:
        sack(0, 0, 10), bundle(.05, -.34, 4)
    elif n == 2:
        sack(-.45, .02, 0), sack(0, .05, 6), sack(.46, -.02, -5)
    else:
        bundle(0, .14, 2), bundle(.10, -.16, -6, .95)


@kind("kerb_chairs", 5, {}, "furniture", scale=(1, 1), budget=4500)
def kerb_chairs(k):
    """somebody keeps a parking space: a kitchen chair and a broom, cones with a plank, a sawhorse, buckets with a pole, a chair with a sign. 1.6 m along x"""
    n = k.n

    def chair(x, y, rz, m):
        with k.at(x, y, 0, rz=rz):
            for a in (-1, 1):
                k.box((a * .18, -.18, .22), (.034, .034, .44), m, .004), k.box((a * .18, .18, .45), (.034, .034, .90), m, .004)
                k.box((a * .18, 0, .18), (.022, .34, .026), m, .003)
            k.box((0, 0, .45), (.42, .42, .026), m, .008)
            for z in (.62, .74, .86):
                k.box((0, .18, z), (.34, .016, .06), m, .004)
            k.box((0, -.18, .30), (.34, .02, .026), m, .003)
    if n == 0:
        chair(-.62, 0, 12, Mat("wood_paint", "#e0dccf", .7, wear=.9, dirt=.5)), chair(.62, .04, -8, Mat("wood_finish", "#8a5a30", .5, wear=.7, dirt=.4))
        k.tube([(-.95, -.02, .49), (.80, .03, .49)], .012, PINE, 8), k.box((.90, .032, .49), (.16, .32, .05), Mat("coir", "#b8934a", .95), .01)
    elif n == 1:
        cone(k, -.7, 0), cone(k, .7, .05)
        with k.at(0, .02, .60, ry=1.2):
            k.box((0, 0, 0), (1.75, .10, .035), PINE, .004, grain=0)
    elif n == 2:
        w = Mat("wood", "#b8925c", .85, wear=.3, dirt=.5)
        k.box((0, 0, .72), (1.25, .09, .085), w, .004, grain=0)
        for x in (-.5, .5):
            for s in (-1, 1):
                k.beam((x + math.copysign(.06, x), s * .27, 0), (x, s * .035, .72), .085, .034, w, (1, 0, 0), .003)
            k.box((x + math.copysign(.03, x), 0, .34), (.03, .34, .08), w, .003)
        words(k, "MOVING TODAY - thank you!", "PermanentMarker", .050, "#1d1d1f", 0, -.0462, .72, 1.05, deep=.0005)
    elif n == 3:
        for x, c in ((-.7, "#e4e2da"), (.7, "#d8701c")):
            k.lathe(fillet([(0, .0), (.125, .0), (.148, .36), (.156, .365), (.156, .38), (.142, .38), (.12, .02), (0, .02)], .004), Mat("plastic", c, .45, wear=.4, dirt=.6), 28, c=(x, 0, 0))
            k.lathe([(0, .34), (.14, .34)], Mat("concrete", "#a09c92", .95, dirt=.4), 20, c=(x, 0, 0)), k.tube([(x, 0, .3), (x + k.u(-.03, .03), 0, 1.10)], .016, PINE, 8)
        t = np.linspace(0, 1, 9)
        for z in (1.02, .72):
            k.grid(lambda u, v, z=z: (-.7 + 1.4 * u, .0 + .01 * np.sin(u * 9), z - .13 * np.sin(u * math.pi) + .05 * (v - .5)), 14, 1, Mat("film", "#d8b01e", .35, wear=.2, dirt=.3), thick=.0008)
    else:
        m = Mat("plastic", "#e6e4dc", .45, wear=.4, dirt=.6)
        for s in (-1, 1):
            k.tube([(s * .24, -.24, 0), (s * .22, -.20, .43)], .018, m, 8), k.tube([(s * .25, .26, 0), (s * .22, .20, .43), (s * .20, .30, .84)], .018, m, 8)
            k.tube(fillet([(s * .26, -.18, .43), (s * .29, -.16, .64), (s * .27, .22, .66)], .06), .016, m, 8)
        k.grid(lambda u, v: ((u - .5) * .46, -.24 + .46 * v, .43 - .02 * np.sin(u * math.pi) * np.sin(v * math.pi)), 8, 8, m, thick=.010)
        for i in range(7):
            x = (i - 3) * .058
            k.beam((x, .215, .46), (x, .30, .84), .034, .008, m, (0, 1, 0), .002)
        k.box((0, .305, .85), (.44, .022, .05), m, .008)
        with k.at(0, -.03, .64, rx=-14):
            k.box((0, 0, 0), (.44, .006, .34), Mat("cardboard", "#b18a5c", .95, dirt=.3), 0)
            for i, t_ in enumerate(("PLEASE", "NO PARKING", "piano comes at 2")):
                words(k, t_, "PermanentMarker", (.055, .060, .034)[i], ("#1b1b1b", "#b0201c", "#1b1b1b")[i], 0, -.0036, (.10, .01, -.08)[i], .38, deep=.0005)


# ------------------------------------------------------------------ in parks
@kind("balloon_bunch", 6, {}, "leisure", scale=(.95, 1.1), budget=5200, coarse=700)
def balloon_bunch(k):
    """balloons on a weight: red and white, all colours, pastel, gold and black with a star of foil, an arch, one that has almost gone"""
    n = k.n
    sets = [["#c22a34", "#e6e2d8"], BRIGHT, ["#e0b8c0", "#b8cfe0", "#e6dcc0", "#c0d8c0"], ["#b8924a", "#1d1d1f", "#e6e2d8"], ["#2f6fae", "#e6e2d8", "#e0b02a"], ["#c65a8a"]]
    if n == 4:                                                                             # an arch of 34, on two feet
        for i in range(34):
            t = i / 33 * math.pi
            c = np.array([-1.15 * math.cos(t), 0, .10 + 2.15 * math.sin(t) ** .8])
            a = i * 2.4
            q = c + .10 * np.array([math.cos(a) * math.sin(t), math.sin(a), math.cos(a) * math.cos(t) * .6])
            with k.at(*q, k.u(-40, 40), k.u(-40, 40)):
                k.lathe([(0, -.15), *[(.125 * math.cos(b), .14 * math.sin(b)) for b in np.linspace(-1.45, 1.57, 9 if not k.lod else 6)]], Mat("rubber", sets[n][i % 3], .16, wear=0, dirt=.04, dust=0), 16, sharp=90)
        for s in (-1, 1):
            k.lathe([(0, 0), (.17, 0), (.17, .03), (.02, .045), (0, .045)], WHITE, 20, c=(s * 1.15, 0, 0))
        return
    m = k.each([7, 9, 6, 6, 0, 1])
    k.lathe(fillet([(0, 0), (.055, 0), (.045, .06), (.025, .075), (0, .075)], .006), Mat("film", sets[n][0] if n != 3 else "#b8924a", .3, wear=0), 12)
    for i in range(m):
        a = i * 2.4 + .4
        q = .26 * math.sqrt((i + .3) / m)
        balloon(k, (q * math.cos(a), q * math.sin(a), (1.75 + .10 * (i % 4) - .5 * q) if n != 5 else .42), sets[n][i % len(sets[n])], k.u(.125, .15), (0, 0, .07), foil="star" if (n == 3 and i in (1, 4)) else None)


@kind("park_party", 3, {}, "leisure", scale=(1, 1), budget=8000, coarse=1100)
def park_party(k):
    """a folding table on the grass: a birthday with cake, a baby shower, everybody brought something. 1.8 m along x"""
    n = k.n
    cols = k.each([BRIGHT, ["#b8cfe0", "#e6dcc0", "#e6e2d8", "#c0d8c0"], ["#d8702a", "#e0b02a", "#3f8a5a", "#c22a34"]])
    W, D, Z = 1.82, .74, .735
    cl = Mat("canvas", k.each(["#c23a4a", "#cfe0e6", "#e6dfcc"]), .9, wear=0, dirt=.15)

    def cloth(u, v):
        x, y = (u - .5) * (W + .5), (v - .5) * (D + .5)
        ex, ey = np.clip(np.abs(x) - W / 2, 0, 1), np.clip(np.abs(y) - D / 2, 0, 1)
        wave = .012 * np.sin((x + y) * 24)
        return np.sign(x) * (np.minimum(np.abs(x), W / 2) + .012 * (ex > 0) + wave * (ex > 0)), np.sign(y) * (np.minimum(np.abs(y), D / 2) + .012 * (ey > 0) + wave * (ey > 0)), Z + .006 - np.maximum(ex, ey)
    k.grid(cloth, 40, 22, cl, thick=.0012, sharp=50)
    for x in (-1, 1):
        k.tube(fillet([(x * .72, -.30, .70), (x * .74, -.31, .02), (x * .74, .31, .02), (x * .72, .30, .70)], .03), .013, IRON, 7)
    z = Z + .008
    if n == 0:                                                                             # cake with candles, parcels
        k.lathe([(0, z), (.17, z), (.17, z + .012), (0, z + .012)], WHITE, 26), k.lathe(fillet([(0, z + .01), (.135, z + .01), (.135, z + .105), (.12, z + .115), (0, z + .115)], .01), Mat("ceramic", "#f0e6d8", .5, wear=0, dirt=0), 30)
        for i in range(12):
            a = i * TAU / 12
            k.lathe([(0, 0), (.014, .004), (.010, .018), (0, .026)], Mat("ceramic", cols[i % 5], .5, wear=0), 8, c=(.115 * math.cos(a), .115 * math.sin(a), z + .113))
        for i in range(7):
            a = i * TAU / 7
            k.tube([(.07 * math.cos(a), .07 * math.sin(a), z + .11), (.07 * math.cos(a), .07 * math.sin(a), z + .175)], .0035, Mat("plastic", cols[i % 7], .5, wear=0), 6)
        for x, y, w, h, c, r in ((-.68, .10, .26, .18, "#2f6fae", "#e6e2d8"), (-.62, -.17, .20, .10, "#e0b02a", "#c22a34"), (-.42, .20, .16, .22, "#c65a8a", "#e6e2d8")):
            with k.at(x, y, z, rz=k.u(-20, 20)):
                k.box((0, 0, h / 2), (w, w * .8, h), Mat("paper", c, .5, wear=0), .003)
                for a, b in (((.022, w * .8 + .003, h + .003), 0), ((w + .003, .022, h + .003), 0)):
                    k.box((0, 0, h / 2), a, Mat("film", r, .3, wear=0), 0)
    elif n == 1:                                                                           # letters, a bowl of punch
        for i, ch in enumerate("BABY"):
            with k.at(-.55 + i * .21, .15, z + .09, rz=k.u(-8, 8)):
                k.box((0, 0, 0), (.17, .17, .17), Mat("paper", cols[i % 4], .8, wear=.05), .004), words(k, ch, "ArchivoBlack", .10, "#4a5a6a", 0, -.0855, 0, .12, deep=.0008)
        k.lathe([(0, z), (.07, z), (.05, z + .02), (.15, z + .09), (.17, z + .16), (.163, z + .16), (.14, z + .09), (0, z + .03)], Mat("ceramic", "#dfe6e6", .08, wear=0), 28, c=(.52, .10, 0)), k.lathe([(0, z + .12), (.155, z + .12)], Mat("ceramic", "#c86a6a", .06, wear=0), 24, c=(.52, .10, 0))
    else:                                                                                  # pots, a salad, bread
        for x, y, r, h, c in ((-.66, .12, .13, .15, "#8a2a24"), (.62, .16, .15, .12, "#3f6a8a")):
            m = Mat("ceramic", c, .25, wear=.2, dirt=.2)
            k.lathe(fillet([(0, z), (r, z), (r * 1.02, z + h), (r * .9, z + h + .02), (.02, z + h + .045), (0, z + h + .045)], .012), m, 28, c=(x, y, 0)), k.lathe([(0, 0), (.018, .004), (.022, .02), (0, .026)], BLACK, 10, c=(x, y, z + h + .043))
            for s in (-1, 1):
                k.tube(fillet([(x + s * r, y - .04, z + h * .8), (x + s * (r + .045), y - .04, z + h * .8), (x + s * (r + .045), y + .04, z + h * .8), (x + s * r, y + .04, z + h * .8)], .02), .008, m, 7)
        g = np.random.default_rng((k.seed, 8))
        k.lathe([(0, z), (.08, z), (.16, z + .08), (.17, z + .10), (.16, z + .10), (.075, z + .012), (0, z + .012)], Mat("wood_finish", "#9a6a3a", .5, wear=.1), 28, c=(-.20, .10, 0)), k.lathe([(0, z + .075), (.15, z + .07)], Mat("leaf", "#4a6a2a", .8, wear=0), 18, c=(-.20, .10, 0))
        a, q = g.uniform(0, TAU, 90), .14 * np.sqrt(g.random(90))
        fol(k, np.column_stack([-.20 + q * np.cos(a), .10 + q * np.sin(a), z + .075 + g.uniform(0, .02, 90)]), np.column_stack([np.cos(a), np.sin(a), g.uniform(0, 1, 90)]), .055, .4, ("#7f9f3a", "#5f8a34", "#a8b84a", "#c23a2a"), seed=9, share=.4)
        k.box((.22, .16, z + .009), (.36, .20, .018), PINE, .006)
        for i in range(2):
            with k.at(.22, .11 + .10 * i, z + .052, rz=4 * i - 2):
                k.loft([np.column_stack([np.full(12, x), r * np.cos(np.arange(12) * TAU / 12), .75 * r * np.sin(np.arange(12) * TAU / 12)]) for x, r in ((-.17, .008), (-.14, .032), (-.06, .044), (.06, .044), (.14, .032), (.17, .008))], Mat("leather", "#b8803a", .8, wear=.3), sharp=60)
    for i in range(9):                                                                     # cups and plates along the front
        x = -.78 + i * .195 + k.u(-.03, .03)
        if i % 2:
            k.lathe([(0, z), (.030, z), (.041, z + .105), (.043, z + .107), (.039, z + .105), (.028, z + .004), (0, z + .004)], Mat("plastic", cols[i % 4], .35, wear=0, dirt=.05), 16, c=(x, -.24 + k.u(-.05, .05), 0))
        else:
            k.lathe([(0, z + .002), (.07, z + .002), (.105, z + .016), (.107, z + .018), (.10, z + .017), (.068, z + .006), (0, z + .006)], Mat("paper", "#eceae2", .8, wear=0, dirt=.05), 22, c=(x, -.22 + k.u(-.04, .04), 0))
    for s in (-1, 1):                                                                      # two poles with flags of paper, or a name
        k.tube([(s * 1.08, .42, 0), (s * 1.06, .40, 2.05)], .012, PINE, 7)
    t = np.linspace(0, 1, 13)
    x, y = -1.06 + 2.12 * t, .40
    s_ = 2.0 - .22 * np.sin(t * math.pi)
    k.tube(np.column_stack([x, np.full(13, y), s_]), .002, ROPE, 4, simplify=False)
    word = ("HAPPY  BIRTHDAY", "WELCOME  LITTLE  ONE", "")[n]
    for i in range(17):
        u = (i + .5) / 17
        c = np.array([-1.06 + 2.12 * u, y - .003, 2.0 - .22 * math.sin(u * math.pi)])
        with k.at(*c, rx=90):
            k.prism([(-.055, 0), (0, -.13), (.055, 0)], 0, .0012, Mat("paper", cols[i % len(cols)], .8, wear=0, dirt=.05), 0)
    if word:
        with k.at(0, y + .012, 1.52):
            k.grid(lambda u, v: ((u - .5) * 1.9, 0 * u, .13 * (v - .5) * 2 - .05 * np.sin(u * math.pi)), 16, 1, Mat("paper", "#ece8dc", .8, wear=0, dirt=.05), thick=.001)
        with k.warp(lambda V: V + np.column_stack([0 * V[:, 0], 0 * V[:, 0], -.05 * np.cos(V[:, 0] / .95 * math.pi / 2)])):
            words(k, word, "ArchivoBlack", .11, k.each(["#c22a34", "#5a7a9a", "#000"]), 0, y + .009, 1.52, 1.7, deep=.001)
        for s in (-1, 1):
            k.tube([(s * .95, y + .012, 1.60), (s * 1.06, y, 1.68)], .002, ROPE, 4)
    for i in range(4):
        balloon(k, (1.08 + .16 * math.cos(i * 2.4), .40 + .16 * math.sin(i * 2.4), 2.35 + .12 * (i % 2)), cols[i % len(cols)], .13, (1.06, .40, 2.03))
    k.box((-1.25, -.05, .20), (.55, .34, .36), Mat("plastic", k.each(["#2f6fae", "#c23a34", "#3f7a5a"]), .4, wear=.3, dirt=.3), .03), k.box((-1.25, -.05, .405), (.58, .37, .06), Mat("plastic", "#e6e4dc", .4, wear=.3, dirt=.3), .02)


@kind("lawn_game", 4, {}, "leisure", scale=(1, 1), budget=5200)
def lawn_game(k):
    """bowls round the jack, croquet with its hoops, wooden pins to throw at, rings on a cross. About 2 m across, flat"""
    n = k.n
    if n == 0:
        for i in range(8):
            a, q = i * 2.4 + .3, .15 + .75 * math.sqrt(i / 8)
            c = ("#8a2a24", "#2f5f8a", "#3f6a3a", "#c89a2a")[i % 4]
            k.lathe([(.054 * math.cos(t), .054 + .054 * math.sin(t)) for t in np.linspace(-1.57, 1.57, 11)], Mat("ceramic", c, .25, wear=.4, dirt=.4), 20, c=(q * math.cos(a), q * math.sin(a), 0), sharp=90)
        k.lathe([(.02 * math.cos(t), .02 + .02 * math.sin(t)) for t in np.linspace(-1.57, 1.57, 8)], Mat("ceramic", "#e6e2d8", .3, wear=.3), 14, sharp=90)
        k.pillow((1.0, .7, .10), (.42, .20, .20), Mat("canvas", "#2f3a4a", .85, dirt=.4), .05, (6, 4, 4), puff=.01), k.tube(spline([(.84, .7, .19), (.92, .66, .30), (1.08, .66, .30), (1.16, .7, .19)], 4), .010, Mat("canvas", "#2f3a4a", .85), 6)
    elif n == 1:
        w = Mat("paint", "#e4e2da", .4, wear=.5, dirt=.4)
        for x, y, rz in ((-.9, .1, 80), (0, -.35, 20), (.9, .35, 95)):
            with k.at(x, y, 0, rz=rz):
                k.tube(fillet([(-.055, 0, 0), (-.055, 0, .27), (.055, 0, .27), (.055, 0, 0)], .03), .005, w, 7)
        for i, (c, x, y) in enumerate((("#c22a34", -.55, -.05), ("#2f6fae", .25, .10), ("#e0b02a", .62, -.42))):
            k.lathe([(.046 * math.cos(t), .046 + .046 * math.sin(t)) for t in np.linspace(-1.57, 1.57, 10)], Mat("ceramic", c, .35, wear=.4, dirt=.4), 18, c=(x, y, 0), sharp=90)
            with k.at(x + .1, y + .2, .045, rz=(25, -40, 70)[i]):
                k.tube([(0, 0, 0), (0, .80, -.02)], .012, PINE, 8)
                with k.at(rx=0, ry=90):
                    k.lathe([(0, -.12), (.036, -.12), (.036, .12), (0, .12)], PINE, 14)
                k.tube([(0, .30, -.0075), (0, .36, -.009)], .0135, Mat("paint", c, .4, wear=.3), 8)
    elif n == 2:
        for i in range(12):
            r, c = (0, 0) if i == 0 else (1, i - 1) if i < 3 else (2, i - 3) if i < 7 else (3, i - 7)
            x, y = (c - (0, .5, 1.5, 2)[r]) * .16 + k.u(-.02, .02), -.3 + r * .16
            down = i in (1, 5, 8)
            with k.at(x, y, .03 if down else 0, rx=84 if down else 0, rz=k.u(-60, 60) if down else 0):
                k.lathe([(0, 0), (.029, 0), (.029, .13), (0, .155)], PINE, 14, sharp=30), words(k, str(i + 1), "Oswald", .035, "#2a2622", 0, -.0292, .10, .03, deep=.0005) if not down else None
        with k.at(.55, -.55, .03, rz=30):
            k.tube([(-.11, 0, 0), (.11, 0, 0)], .029, PINE, 12)
        k.box((-.75, .45, .10), (.36, .22, .20), Mat("wood", "#c09a64", .85, wear=.2, dirt=.3), .006)
    else:
        k.box((0, 0, .03), (.62, .06, .05), PINE, .004), k.box((0, 0, .032), (.06, .62, .05), PINE, .004)
        for i, (x, y) in enumerate(((0, 0), (.27, 0), (-.27, 0), (0, .27), (0, -.27))):
            k.lathe([(0, .04), (.012, .04), (.012, .22 + .05 * (i == 0)), (0, .24 + .05 * (i == 0))], Mat("paint", BRIGHT[i], .45, wear=.4), 10, c=(x, y, 0))
        for i, (x, y, z) in enumerate(((.27, .01, .062), (.5, -.45, .009), (-.6, .3, .009), (.02, -.6, .009))):
            ring(k, (x, y, z), .085, .009, Mat("canvas", BRIGHT[i], .8, dirt=.3), 24, 1, 7)


@kind("yoga_mats", 4, {}, "leisure", scale=(1, 1), budget=4200)
def yoga_mats(k):
    """mats on the grass with what lies on them: two side by side, one half rolled, three in a row, one with a towel, shoes beside"""
    n = k.n
    m = k.each([2, 1, 3, 1])
    for i in range(m):
        x = (i - (m - 1) / 2) * .95
        c = Mat("foam", (["#5a4a7a", "#3f7a7a"], ["#2f5f8a"], ["#8a3a5a", "#4a5f3a", "#26282c"], ["#c87a4a"])[n][i], .9, wear=0, dirt=.3)
        with k.at(x, k.u(-.05, .05), 0, rz=k.u(-4, 4)):
            L = 1.75 if n != 1 else 1.05
            k.grid(lambda u, v, s=k.u(0, 9): ((u - .5) * .61, (v - .5) * 1.75 if n != 1 else -.875 + L * v, .007 + .007 * vnoise(np.column_stack([u * .6, v * 1.7, 0 * u + s]), .4, 3) + .05 * np.clip(v - .965, 0, 1) * (s % 1)), 8, 18, c, thick=.005)
            if n == 1:                                                                     # the roll
                a = np.linspace(0, 3.2 * TAU, 60)
                r = .058 - .0075 * a / TAU
                q = np.column_stack([L - .875 + r * np.sin(a), .064 - r * np.cos(a)])
                k.grid(lambda u, v: ((u - .5) * .61, np.interp(v * 59, np.arange(60), q[:, 0]), np.interp(v * 59, np.arange(60), q[:, 1])), 2, 59 if not k.lod else 20, c, thick=.005, sharp=60)
            if n == 3:
                k.grid(lambda u, v: ((u - .5) * .52 + .02 * np.sin(v * 7), .20 + v * .6, .020 + .012 * vnoise(np.column_stack([u, v, 0 * u]), .2, 4)), 8, 8, Mat("fleece", "#e2dccc", .95, wear=0, dirt=.15), thick=.006)
            if i == 0:
                k.box((.42, .5, .04), (.10, .22, .075), Mat("foam", "#8a7ab0", .9, dirt=.2), .006), k.box((.42, .5, .115), (.10, .22, .075), Mat("foam", "#8a7ab0", .9, dirt=.2), .006, rot=0)
            k.lathe(fillet([(0, 0), (.036, 0), (.036, .17), (.022, .20), (.022, .225), (.026, .23), (.026, .255), (0, .255)], .006), Mat("steel", ["#2f6a7a", "#c8c4b8", "#b8322c"][i % 3], .35, .4, wear=.3), 18, c=(-.40, .45, 0))
    from recipes_bulk import _shoe
    for s in (-1, 1):
        with k.at((m - 1) / 2 * .95 + .50 + s * .06, -.75, 0, rz=175 + s * 6):
            _shoe(k, Mat("canvas", ("#c9c5ba", "#2f3f5a", "#b8586a", "#3a3b3e")[n % 4], .9, wear=0, dirt=.4), 40 + n)


@kind("kite", 5, {}, "leisure", scale=(1, 1), budget=3000, coarse=420)
def kite(k):
    """it has come down and lies on the grass with its line and its reel: a delta, a diamond with a tail, a parafoil, a fish, a bird"""
    n = k.n
    A, B, C = k.each([("#c22a34", "#e0b02a", "#2f6fae"), ("#2f6fae", "#e6e2d8", "#c22a34"), ("#7a4fa0", "#e0b02a", "#3f8a5a"), ("#d8702a", "#e6e2d8", "#1d1d1f"), ("#1d1d1f", "#c22a34", "#e6e2d8")])
    film = lambda c: Mat("film", c, .55, wear=.05, dirt=.15)  # noqa: E731
    sail = lambda P, c, z=0.0: k.grid(lambda u, v: tuple(np.moveaxis(((np.asarray(P[0]) * (1 - u)[:, None] + np.asarray(P[1]) * u[:, None]) * (1 - v)[:, None] + (np.asarray(P[3]) * (1 - u)[:, None] + np.asarray(P[2]) * u[:, None]) * v[:, None]) + np.column_stack([0 * u, 0 * u, z + .035 * np.sin(u * math.pi) * np.sin(v * math.pi)]), 1, 0)), 7, 7, film(c), thick=.0008, sharp=70)  # noqa: E731
    S = Mat("plastic", "#26282a", .4, wear=.1)
    with k.at(0, 0, .03, rx=-3, ry=4):
        if n in (0, 4):
            for s in (-1, 1):
                sail([(0, .45, .06), (s * .50, .02, .05), (s * .30, -.18, .02), (0, -.10, .05)], A), sail([(s * .50, .02, .05), (s * .98, -.38, .0), (s * .62, -.40, .0), (s * .30, -.18, .02)], B)
                k.tube([(0, .46, .055), (s * 1.0, -.40, -.005)], .004, S, 5)
            k.tube([(0, .46, .05), (0, -.32, .05)], .004, S, 5), k.tube([(-.42, .0, .055), (.42, .0, .055)], .004, S, 5), sail([(0, -.10, .05), (.30, -.18, .02), (0, -.42, .02), (-.30, -.18, .02)], C)
        elif n == 1:
            sail([(0, .5, 0), (.38, .16, .01), (0, .16, .02), (0, .16, .02)], A), sail([(0, .5, 0), (0, .16, .02), (0, .16, .02), (-.38, .16, .01)], B)
            sail([(0, .16, .02), (.38, .16, .01), (0, -.55, 0), (0, -.55, 0)], B), sail([(0, .16, .02), (0, -.55, 0), (0, -.55, 0), (-.38, .16, .01)], C)
            k.tube([(0, .5, .012), (0, -.55, .012)], .004, S, 5), k.tube([(-.38, .16, .02), (.38, .16, .02)], .004, S, 5)
        elif n == 2:                                                                       # cells of cloth with the air gone out
            for i in range(6):
                x = (i - 2.5) * .19
                k.pillow((x, 0, .045), (.19, .62, .07), film((A, B, C)[i % 3]), .03, (4, 7, 2), puff=.012, noise=.006)
        else:
            t = np.linspace(0, 1, 12)
            k.grid(lambda u, v: ((.24 * np.sin(np.clip(v * 1.1 + .05, 0, 1) * math.pi) ** .7 + .03) * np.cos(u * TAU), .6 - 1.2 * v, .05 + (.05 + .03 * np.sin(v * 3)) * np.sin(u * TAU)), 14, 12, film(A), closed_u=True, thick=.001)
            for s in (-1, 1):
                sail([(s * .2, .15, .05), (s * .52, .02, .02), (s * .46, -.18, .01), (s * .18, -.10, .05)], B)
                k.lathe([(0, 0), (.035, .004), (.03, .012), (0, .014)], Mat("ceramic", "#1b1b1c", .3), 14, c=(s * .13, .42, .10))
            sail([(-.04, -.55, .05), (.04, -.55, .05), (.26, -.86, .01), (-.26, -.86, .01)], C)
    if n in (1, 4):                                                                        # tail
        P = spline([(0, -.52, .02), (.15, -.80, .012), (-.12, -1.10, .010), (.20, -1.42, .010), (.05, -1.75, .008)], 6)
        k.tube(P, .002, ROPE, 4, simplify=False)
        for i in range(3, len(P) - 1, 4):
            with k.at(*P[i], rz=k.u(0, 90)):
                k.prism([(-.06, -.02), (0, 0), (-.06, .02)], 0, .001, film((A, B, C)[i % 3]), 0), k.prism([(.06, .02), (0, 0), (.06, -.02)], 0, .001, film((A, B, C)[i % 3]), 0)
    rope(k, [(0, .1, .06), (.6, .5, .015), (.9, .2, .010), (1.15, .45, .010), (1.05, .60, .03)], .0012, ROPE, 6, 3)
    with k.at(1.05, .62, .03, rz=20):
        k.tube([(-.08, 0, 0), (.08, 0, 0)], .016, Mat("plastic", "#d8a51c", .5, wear=.3), 10), k.tube([(-.045, 0, 0), (.045, 0, 0)], .028, ROPE, 12)


@kind("disc_basket", 2, {}, "sport", scale=(1, 1), budget=7000)
def disc_basket(k):
    """a basket that catches flying discs: chains round a post, a yellow band, a number"""
    g = Mat("galv", "#a4a7a6", .45, wear=.3, dirt=.4)
    y = Mat("paint", k.each(["#d8a51c", "#b8322c"]), .45, wear=.4, dirt=.4)
    k.lathe([(0, 0), (.032, 0), (.032, 1.50), (0, 1.505)], g, 14)
    for z, r in ((.50, .05), (.50, .33), (.60, .335), (.74, .34), (1.36, .30)):
        ring(k, (0, 0, z), r, .006, g, 30, 1, 6)
    for i in range(20):
        a = i * TAU / 20
        c, s = math.cos(a), math.sin(a)
        k.tube([(.05 * c, .05 * s, .50), (.33 * c, .33 * s, .50), (.34 * c, .34 * s, .74)], .004, g, 5)
    k.lathe([(.300, 1.33), (.302, 1.33), (.302, 1.46), (.300, 1.46)], y, 34)
    for i in range(8):
        a = i * TAU / 8
        k.tube([(.03 * math.cos(a), .03 * math.sin(a), 1.42), (.30 * math.cos(a), .30 * math.sin(a), 1.42)], .005, g, 5)
    for i in range(14 if not k.lod else 7):                                                # chains hang from the band to the post
        a = i * TAU / (14 if not k.lod else 7)
        for r in ((.27, .15) if not k.lod else (.25,)):
            t = np.linspace(0, 1, 15 if not k.lod else 4)
            R = r * (1 - t) ** 1.3 + .035
            P = np.column_stack([R * math.cos(a), R * math.sin(a), 1.41 - .70 * t])
            for j in range(len(P) - 1):
                k.tube([P[j], P[j + 1]], .0045 if j % 2 else .0065, STEEL, 4, caps=False)
    words(k, str(k.each([7, 12])), "ArchivoBlack", .08, "#1b1b1d", 0, -.304, 1.395, .1, deep=.0008)
    if k.n == 1:
        with k.at(.12, .05, .53, rx=8, ry=-12):
            k.lathe([(0, .018), (.095, .016), (.106, .006), (.104, 0), (.10, .004), (.09, .012), (0, .014)], Mat("plastic", "#2f6fae", .35, wear=.2), 28)


# ------------------------------------------------------------------ at work
@kind("swing_stage", 4, {}, "site", scale=(1, 1), budget=5200, coarse=700, mount=(0, 0), own=2)
def swing_stage(k):
    """a platform on two ropes before the front of a tall house. Origin: the edge of the roof on the wall; it hangs 9, 16, 26 or 38 m below, .35 m before the wall"""
    k.ground = False
    n = k.n
    drop, L = k.each([9.0, 16.0, 26.0, 38.0]), k.each([4.0, 6.0, 5.0, 8.0])
    y0 = -.72
    red = Mat("paint", k.each(["#b8322c", "#c8901c", "#2f5f8a", "#b8322c"]), .45, wear=.5, dirt=.5)
    if k.lod:                                                                              # from the street it is a bar with a rail on two threads
        for s in (-1, 1):
            x = s * L / 2
            k.beam((x, y0, .30), (x, y0, -drop + 1.15), .022, .022, STEEL, (0, 1, 0), 0), k.box((x, .10, .35), (.10, 1.9, .12), red), k.box((x, y0, -drop + 1.02), (.26, .30, .34), red), k.box((x, .85, .20), (.34, .34, .40), Mat("concrete", "#8f8b82", .95, dirt=.4))
        k.box((0, y0, -drop + .05), (L, .72, .14), Mat("steel", "#aeb2b3", .5, wear=.4, dirt=.6))
        for y, z in ((-.34, 1.06), (.34, .86), (-.34, .55)):
            k.box((0, y0 + y, -drop + z), (L, .034, .034), ALU)
        for i in range(int(L) + 1 if k.lod == 1 else 0):
            for y in (-.34, .34):
                k.box((-L / 2 + i * L / int(L), y0 + y, -drop + .55), (.03, .03, 1.0), ALU)
        for i in range(3 + n):
            k.lathe([(0, 0), (.13, 0), (.15, .34), (0, .34)], Mat("plastic", ["#e4e2da", "#3f6a9a", "#d8701c"][i % 3], .5, wear=.4, dirt=.6), 8, c=(-L * .35 + i * L * .7 / (2 + n), y0 + .08, -drop + .12))
        return
    for s in (-1, 1):                                                                      # hooks over the parapet, ropes, winches
        x = s * L / 2
        k.box((x, .10, .35), (.10, 1.9, .12), red, .006), k.box((x, .85, .20), (.34, .34, .40), Mat("concrete", "#8f8b82", .95, dirt=.4), .01)
        for e in (-.03, .03):
            k.tube([(x + e, y0, .30), (x + e, y0, -drop + 1.15)], .005, STEEL, 5)
        k.box((x, y0, -drop + 1.02), (.26, .30, .34), red, .02), k.box((x, y0 - .17, -drop + 1.0), (.16, .06, .20), BLACK, .01)
        for y in (-.33, .33):
            k.tube([(x, y0 + y, -drop + .02), (x, y0 + y, -drop + 1.08)], .018, ALU, 7)
        k.tube([(x, y0 - .33, -drop + 1.08), (x, y0 + .33, -drop + 1.08)], .018, ALU, 7)
        for y in (-.2, .2):
            k.lathe([(0, 0), (.06, 0), (.06, .04), (0, .04)], RUB, 12, c=(x * .9, y0 + y, -drop - .10))
    k.box((0, y0, -drop + .02), (L, .70, .05), Mat("steel", "#aeb2b3", .5, wear=.4, dirt=.6), .004)
    for y in (-.34, .34):
        for z in (.55, 1.06) if y < 0 else (.55, .86):
            k.tube([(-L / 2, y0 + y, -drop + z), (L / 2, y0 + y, -drop + z)], .016, ALU, 7)
        k.box((0, y0 + y, -drop + .11), (L, .012, .13), ALU, .002)
        for i in range(int(L / 1.0) + 1):
            x = -L / 2 + i * L / int(L / 1.0)
            k.tube([(x, y0 + y, -drop + .03), (x, y0 + y, -drop + (1.06 if y < 0 else .86))], .014, ALU, 6)
    if n in (1, 3):                                                                        # a net towards the street
        netting(k, [(-L / 2, y0 - .35, -drop + .1), (L / 2, y0 - .35, -drop + .1), (L / 2, y0 - .35, -drop + 1.06), (-L / 2, y0 - .35, -drop + 1.06)], "net_orange") if "net_orange" in _labels() else None
    for i in range(3 + n):
        x = -L * .35 + i * L * .7 / (2 + n)
        k.lathe(fillet([(0, 0), (.13, 0), (.15, .34), (.142, .34), (.12, .02), (0, .02)], .004), Mat("plastic", ["#e4e2da", "#3f6a9a", "#d8701c"][i % 3], .5, wear=.4, dirt=.6), 18, c=(x, y0 + .08, -drop + .045))
    k.box((L * .2, y0 + .12, -drop + .16), (.46, .22, .22), Mat("paint", "#b8261e", .4, wear=.5, dirt=.4), .01)
    for s in (-1, 1):                                                                      # lines for the harnesses
        k.tube([(s * L * .28, -.62, .28), (s * L * .28, -.60, -drop - 1.6)], .006, Mat("canvas", "#d8a51c", .8), 4)


def _labels():
    from itemkit import LABELS
    return LABELS


@kind("window_washer", 3, {"sidewalk_shop": .35}, "cleaning", scale=(1, 1), budget=5200, back=True)
def window_washer(k):
    """leans at a shop front: a bucket with squeegee and pole, a ladder that narrows to the top, a cart with a tank and a reel of hose"""
    n = k.n
    blue, brass = Mat("plastic", "#2f6fae", .45, wear=.35, dirt=.5), Mat("steel", "#b8924a", .3, wear=.3, dirt=.3)

    def squeegee(a, b, w=.34):
        a, b = np.asarray(a, float), np.asarray(b, float)
        k.tube([a, b], .012, ALU, 8), k.tube([a, a + (b - a) * .12], .016, BLACK, 8)
        k.box(b + [0, -.004, .012], (w, .014, .022), brass, .002), k.box(b + [0, -.004, .034], (w - .01, .004, .026), RUB, 0)
    if n in (0, 1):
        with k.at(-.28 if n == 0 else -.62, -.22, 0, rz=8):
            k.loft([np.column_stack([rrect(a, b, .03, 3), np.full(16, z)]) for a, b, z in ((.42, .20, 0), (.50, .25, .26), (.52, .27, .265), (.52, .27, .28), (.49, .24, .28), (.41, .19, .02))], blue, (True, True), sharp=45)
            k.tube(fillet([(-.255, 0, .25), (-.255, -.17, .20), (.255, -.17, .20), (.255, 0, .25)], .02), .005, STEEL, 6)
            k.box((0, 0, .21), (.46, .21, .004), Mat("ceramic", "#8fa0a0", .06, wear=0), 0)
            k.box((.08, .02, .31), (.30, .055, .055), Mat("fleece", "#d8d2c0", .95, dirt=.4), .02), k.tube([(.08, .02, .31), (.08, .07, .46)], .011, BLACK, 7)
        squeegee((.15 if n == 0 else -.35, -.45, .01), (.10 if n == 0 else -.32, -.03, 1.75))
    if n == 0:
        crumple(k, (.30, -.22, .04), .07, "#d8d4c6")
    if n == 1:                                                                             # the ladder of a window cleaner ends in one point
        w = Mat("wood_finish", "#b8864a", .55, wear=.6, dirt=.4)
        a, b = lambda s: np.array([s * .32, -.62, 0]), np.array([0, -.03, 2.35])
        for s in (-1, 1):
            k.beam(a(s), b + [s * .03, 0, 0], .055, .028, w, (1, 0, 0), .004)
        for i in range(8):
            t = .08 + i * .115
            p = [a(s) * (1 - t) + (b + [s * .03, 0, 0]) * t for s in (-1, 1)]
            k.tube(p, .013, w, 7)
        k.pillow((0, -.04, 2.36), (.14, .06, .10), Mat("fleece", "#8a8478", .95), .02, (4, 2, 3))
    if n == 2:
        k.lathe(fillet([(0, .12), (.17, .12), (.17, .92), (.13, 1.02), (.04, 1.05), (0, 1.05)], .02), Mat("plastic", "#d8dcdc", .4, wear=.3, dirt=.4), 26, c=(-.10, -.26, 0))
        for s in (-1, 1):
            k.tube(fillet([(-.10 + s * .20, -.06, .10), (-.10 + s * .20, -.06, 1.20), (-.10 + s * .14, .0, 1.28)], .04), .014, blue, 8)
            wheel(k, (-.10 + s * .25, -.12, .13), .13, RUB, BLACK, STEEL, 8, "x", .024)
        k.tube([(-.24, -.0, 1.28), (.04, -.0, 1.28)], .014, blue, 8), k.box((-.10, -.24, .09), (.42, .34, .02), blue, .004)
        with k.at(.38, -.26, .24):
            for s in (-1, 1):
                with k.at(s * .10, 0, 0, ry=90):
                    ring(k, (0, 0, 0), .21, .008, STEEL, 26, 1, 6)
                k.tube(fillet([(s * .13, -.16, -.24), (s * .13, 0, .02), (s * .13, .16, -.24)], .03), .010, STEEL, 6)
            for i in range(7):
                with k.at((i - 3) * .026, 0, 0, ry=90):
                    ring(k, (0, 0, 0), .15 + .012 * (i % 2), .013, Mat("rubber", "#d8b01e", .6, wear=.2, dirt=.4), 26, 1, 6)
        rope(k, [(.30, -.40, .20), (.20, -.62, .012), (-.10, -.75, .012), (-.45, -.60, .012), (-.42, -.35, .3)], .007, Mat("rubber", "#d8b01e", .6, dirt=.4), 6, 6)
        k.tube([(.62, -.40, .01), (.60, -.03, 1.95)], .014, BLACK, 8), k.box((.60, -.045, 1.98), (.30, .05, .05), Mat("coir", "#e2ded0", .9), .01)


@kind("manhole_work", 4, {}, "roadwork", scale=(1, 1), budget=7000)
def manhole_work(k):
    """an open manhole and what keeps people out of it: a folding guard, a tripod with a winch, a fan with its yellow hose, a small tent. About 1.8 m across"""
    n = k.n
    k.lathe([(0, .003), (.36, .003)], Mat("plastic", "#050505", .95, wear=0, dirt=0), 32), k.lathe([(.35, .0), (.35, .008), (.46, .008), (.47, 0)], Mat("rust", "#4a4440", .7, .5, wear=.3, dirt=.5), 36)
    with k.at(.95 if n != 3 else 1.15, .55, .0, rx=2.5, rz=20):                                # the lid beside it
        k.lathe([(0, 0), (.36, 0), (.365, .035), (0, .04)], Mat("rust", "#4a4440", .6, .5, wear=.5, dirt=.5), 34)
        for i in range(5):
            for j in range(5):
                if (i - 2) ** 2 + (j - 2) ** 2 < 7:
                    k.box(((i - 2) * .12, (j - 2) * .12, .040), (.075, .03, .005), Mat("rust", "#5a534c", .5, .6, wear=.7), 0, detail=True)
    if n in (0, 2):                                                                        # guard: four frames that fold
        R = .62
        for i in range(4):
            with k.at(rz=90 * i):
                for x in (-1, 1):
                    k.tube([(x * R, -R, 0), (x * R, -R, .98)], .017, YELLOW, 8)
                for z in (.94, .50, .08):
                    k.tube([(-R, -R, z), (R, -R, z)], .015, YELLOW, 7)
                if i % 2 == 0:
                    k.box((0, -R - .018, .72), (.70, .004, .26), Mat("paint", "#d8480f", .45, wear=.4, dirt=.5), .001), words(k, "OPEN  HOLE", "ArchivoBlack", .075, "#161617", 0, -R - .021, .72, .60, deep=.0008)
        k.tube([(R, R, .95), (R, R, 1.9)], .010, PINE, 6), k.grid(lambda u, v: (R + .02 + .34 * u, R + .03 * np.sin(u * 5), 1.62 + .26 * v - .05 * u), 6, 3, Mat("canvas", "#d8480f", .8, dirt=.3), thick=.0015)
    if n == 1:
        top = np.array([0, 0, 2.05])
        for i in range(3):
            a = i * TAU / 3 + .5
            f = np.array([.92 * math.cos(a), .92 * math.sin(a), 0])
            k.tube([f, top], .024, ALU, 9), k.lathe([(0, 0), (.05, 0), (.045, .02), (0, .025)], RUB, 12, c=tuple(f))
        P = [np.array([.55 * math.cos(i * TAU / 3 + .5), .55 * math.sin(i * TAU / 3 + .5), .80]) for i in range(3)]
        for i in range(3):
            k.tube([P[i], (P[i] + P[(i + 1) % 3]) / 2 + [0, 0, -.05], P[(i + 1) % 3]], .004, Mat("steel", "#8a8c8d", .4), 5)
        k.lathe([(0, 2.02), (.09, 2.02), (.10, 2.08), (0, 2.10)], Mat("paint", "#b8322c", .4, wear=.4), 18)
        with k.at(.42 * math.cos(.5), .42 * math.sin(.5), 1.10, rz=28):
            k.box((.05, 0, 0), (.20, .16, .24), Mat("paint", "#b8322c", .4, wear=.4), .02), k.tube(fillet([(.05, -.08, 0), (.05, -.16, 0), (.05, -.16, .16), (.05, -.24, .16)], .01), .010, BLACK, 7)
        k.tube([(.22, .10, 1.22), (0, 0, 1.98), (0, 0, .01)], .004, STEEL, 5)
        cone(k, -1.0, .1), cone(k, .2, -1.05)
    if n == 2:                                                                             # fan and hose
        y = Mat("plastic", "#e0b01c", .5, wear=.3, dirt=.5)
        with k.at(-1.15, .1, .22, ry=90):
            k.lathe([(.12, -.16), (.17, -.15), (.19, -.05), (.19, .05), (.17, .15), (.12, .16)], y, 26, sharp=45), k.lathe([(0, .0), (.125, .0)], BLACK, 20)
        k.box((-1.15, .1, .03), (.30, .34, .05), BLACK, .008), k.tube(fillet([(-1.25, .1, .38), (-1.25, .1, .48), (-1.05, .1, .48), (-1.05, .1, .38)], .02), .011, BLACK, 7)
        P = spline([(-.98, .1, .22), (-.80, .12, .30), (-.62, .10, 1.02), (-.35, .06, 1.12), (-.10, .02, .70), (-.05, 0, .01)], 14)
        for i in range(0, len(P) - 1, 1):
            k.tube([P[i], P[i + 1]], .098 if i % 2 else .108, Mat("canvas", "#dba81e", .7, wear=.1, dirt=.4), 12, caps=False)
    if n == 3:                                                                             # tent: white and orange, open to the front
        c = Mat("canvas", "#d8480f", .8, wear=.1, dirt=.4, fade=.2)
        W, H = .95, 1.75
        for x in (-1, 1):
            for y in (-1, 1):
                k.tube([(x * W, y * W, 0), (x * W, y * W, H)], .013, ALU, 7)
            k.grid(lambda u, v, x=x: (x * W + .02 * np.sin(v * 7) * x, (u - .5) * 2 * W, .05 + (H - .05) * v), 8, 8, c, thick=.0015)
        k.grid(lambda u, v: ((u - .5) * 2 * W, W + .02 * np.sin(u * 9), .05 + (H - .05) * v), 8, 8, Mat("canvas", "#e2e0d8", .8, dirt=.4), thick=.0015)
        for i in range(4):
            with k.at(rz=90 * i):
                k.grid(lambda u, v: ((u - .5) * 2 * W * 1.03 * (1 - v), -W * 1.03 * (1 - v), H - .03 + .42 * v - .03 * np.sin(u * math.pi) * (1 - v)), 8, 5, Mat("canvas", "#e2e0d8", .8, dirt=.4), thick=.0015)
        cone(k, -.75, -1.15), cone(k, .75, -1.15)
        k.box((-.55, .55, .16), (.5, .3, .3), Mat("paint", "#b8261e", .4, wear=.5, dirt=.4), .012)


@kind("roofing_job", 4, {"roof": 2}, "roof", scale=(1, 1), budget=5600)
def roofing_job(k):
    """on a flat roof: a blue sheet held down with sandbags, rolls of felt and a burner, buckets of tar and mops, stacks of boards under a sheet"""
    n = k.n

    def sheet(W, D, c, bump, lift=.02):
        k.grid(lambda u, v: ((u - .5) * W + .03 * np.sin(v * 9), (v - .5) * D + .03 * np.sin(u * 11), lift + bump(u, v) + .035 * vnoise(np.column_stack([u * W, v * D, 0 * u]), .45, k.seed % 90)), 26, 20, Mat("film", c, .5, wear=.15, dirt=.5), thick=.002, sharp=60)

    def bags(P):
        for x, y, z, a in P:
            with k.at(x, y, z, rz=a):
                k.pillow((0, 0, .06), (.50, .28, .12), Mat("canvas", "#a89a78", .95, wear=.1, dirt=.5), .05, (7, 5, 2), puff=.02, noise=.012)
    if n == 0:
        sheet(3.2, 2.4, "#2f62a0", lambda u, v: 0 * u)
        bags([(x, y, .045, a) for x, y, a in ((-1.35, -.95, 10), (0, -1.02, 0), (1.35, -.9, -20), (-1.4, .95, 30), (.1, 1.0, 4), (1.3, .95, 80), (1.42, 0, 88), (-.2, .1, 40))])
    elif n == 1:
        for i in range(5):
            with k.at(-.5 + .27 * (i % 4) + .13 * (i // 4), .3, .125 + .235 * (i // 4), rx=90):
                k.lathe([(.04, -.5), (.122, -.5), (.122, .5), (.04, .5)], Mat("rubber", "#26282a", .9, wear=.1, dirt=.4), 24, sharp=40)
        k.grid(lambda u, v: ((u - .5) * 1.0 + .1, -.35 - 1.5 * v, .006 + .05 * np.exp(-((v - 1) / .05) ** 2)), 6, 10, Mat("rubber", "#2c2e30", .9, dirt=.5), thick=.004)
        k.lathe(fillet([(0, 0), (.15, 0), (.155, .05), (.155, .40), (.10, .48), (.03, .50), (.03, .56), (0, .56)], .02), Mat("paint", "#b8c0c4", .4, wear=.5, dirt=.5), 26, c=(.95, .1, 0))
        rope(k, [(.95, .1, .56), (1.15, -.1, .40), (.9, -.6, .012), (.5, -.9, .012), (.35, -1.0, .04)], .007, RUB, 6, 6), k.tube([(.35, -1.0, .04), (-.05, -1.25, .16), (-.20, -1.38, .10)], .010, STEEL, 7), k.lathe([(.02, 0), (.035, .02), (.035, .10), (.03, .10)], Mat("steel", "#8a7a5a", .5), 14, c=(-.20, -1.40, .06))
    elif n == 2:
        t = Mat("rubber", "#0e0e0f", .25, wear=0, dirt=.2)
        for i, (x, y) in enumerate(((-.4, .1), (.0, .3), (.42, .05), (.1, -.25))):
            k.lathe(fillet([(0, 0), (.14, 0), (.155, .36), (.147, .36), (.13, .02), (0, .02)], .004), Mat("plastic" if i % 2 else "galv", ["#a5a8a8", "#e2e0d8"][i % 2], .5, wear=.4, dirt=.8), 24, c=(x, y, 0)), k.lathe([(0, .29), (.142, .29)], t, 20, c=(x, y, 0))
            for j in range(3):
                a = j * 2.1 + i
                k.beam((x + .152 * math.cos(a), y + .152 * math.sin(a), .35), (x + .148 * math.cos(a), y + .148 * math.sin(a), .35 - k.u(.08, .24)), .03, .004, t, (0, 0, 1), 0)
        for x, y, tx, ty in ((-.40, .12, -.75, .55), (.42, .08, .70, .50)):
            k.tube([(x, y, .20), (tx, ty, 1.35)], .013, PINE, 7)
        k.tube([(-.9, -.6, .02), (.55, -.75, .02)], .013, PINE, 7), k.pillow((.66, -.76, .05), (.28, .22, .09), Mat("fleece", "#1a1918", .8, dirt=0), .03, (6, 5, 3), puff=.02, noise=.02)
        k.grid(lambda u, v: ((u - .5) * 1.6, -1.0 + .35 * (v - .5) * (1 + .3 * np.sin(u * 7)), .004 + 0 * u), 14, 2, t, thick=.002)
    else:
        for i in range(7):
            k.box((k.u(-.02, .02), k.u(-.02, .02), .10 + .05 * i), (2.40, 1.20, .048), Mat("foam", "#d8c89a" if i % 3 else "#c8b070", .9, wear=.1, dirt=.3), .002)
        for x in (-.8, .8):
            k.box((x, 0, .035), (.09, 1.1, .07), PINE, .003)
        W, D, H = 2.7, 1.5, .44

        def over(u, v):
            x, y = (u - .5) * W * 1.25, (v - .5) * D * 1.4
            ex, ey = np.clip(np.abs(x) - 1.21, 0, 1), np.clip(np.abs(y) - .61, 0, 1)
            q = np.maximum(ex, ey)
            return np.sign(x) * (np.minimum(np.abs(x), 1.21) + .02 + ex * .35 + .02 * np.sin(y * 13) * (ex > 0)), np.sign(y) * (np.minimum(np.abs(y), .61) + .02 + ey * .35 + .02 * np.sin(x * 11) * (ey > 0)), np.maximum(H + .015 - q * 1.05, .10) + .01 * vnoise(np.column_stack([x, y, 0 * x]), .3, 7)
        k.grid(over, 30, 22, Mat("film", "#4a6a4a", .5, wear=.15, dirt=.5), thick=.002, sharp=60)
        for x in (-.7, .7):
            k.tube([(x, -.80, .10), (x, -.64, H + .02), (x, .64, H + .02), (x, .80, .10)], .006, ROPE, 5)
        bags([(-.4, .1, H + .02, 20), (.6, -.2, H + .02, 70)])


def _tyre(k, R=.32, w=.21, rim=None, many=False):
    q = R * .64
    if many:                                                                               # in stacks: the grooves run round, no blocks
        g = [(R, z * w) for z in (-.36,)] + [p for z in (-.13, .13) for p in ((R, (z - .035) * w), (R - .009, (z - .02) * w), (R - .009, (z + .02) * w), (R, (z + .035) * w))] + [(R, .36 * w)]
        k.lathe([(q, -w * .36), (q + .01, -w * .46), (R * .88, -w * .52), (R - .008, -w * .44), *g, (R - .008, w * .44), (R * .88, w * .52), (q + .01, w * .46), (q, w * .36), (q - .008, 0), (q, -w * .36)], RUB, 22, sharp=50)
        return
    k.lathe(fillet([(q, -w * .36), (q + .01, -w * .45), (R * .87, -w * .52), (R - .008, -w * .44), (R, -w * .36), (R, w * .36), (R - .008, w * .44), (R * .87, w * .52), (q + .01, w * .45), (q, w * .36)], .008, 2, closed=True), RUB, 36, sharp=50)
    if not k.lod:
        for i in range(40):
            for z in (-w * .24, w * .02, w * .27):
                with k.at(rz=9 * i + z * 40):
                    k.box((R + .001, 0, z), (.007, .032, w * .18), RUB, 0, detail=True)
    k.lathe([(q + .002, -w * .3), (q - .012, 0), (q + .002, w * .3)], RUB, 24)
    if rim:
        k.lathe([(q + .012, w * .40), (q - .01, w * .36), (q - .025, w * .20), (.10, w * .10), (.07, w * .26), (0, w * .28)], rim, 28)
        for i in range(5):
            with k.at(rz=72 * i):
                k.box((q * .55, 0, w * .20), (q * .8, .055, .03), rim, .008)


@kind("tyre_rack", 4, {}, "trade", scale=(1, 1), budget=12000, coarse=1100, back=True)
def tyre_rack(k):
    """before a garage: new tyres on a rack, a wall of old ones, painted ones in a row with a sign, rims for sale"""
    n = k.n
    if n == 0:
        m = Mat("paint", "#b8322c", .45, wear=.6, dirt=.5)
        for x in (-1, 1):
            for y in (-.50, -.08):
                k.tube([(x * .95, y, 0), (x * .95, y, 1.62)], .02, m, 8)
        for z in (.18, .95):
            for y in (-.44, -.16):
                k.tube([(-.95, y, z), (.95, y, z)], .018, m, 8)
            for i in range(7):
                with k.at((i - 3) * .255, -.30, z + .30, ry=90):
                    _tyre(k, .315, .21, many=True)
    elif n == 1:
        for i in range(4):
            for j in range(4 if i % 2 == 0 else 5):
                with k.at((i - 1.5) * .66 + k.u(-.02, .02), -.36 + k.u(-.03, .03), .105 + .208 * j, k.u(-1.5, 1.5), k.u(-1.5, 1.5), k.u(0, 90)):
                    _tyre(k, k.u(.30, .325), .205, many=True)
    elif n == 2:
        for i in range(4):
            with k.at((i - 1.5) * .62, -.18, .30, rx=78):
                _tyre(k, .30, .19)
        with k.at(0, -.32, .30, rx=-12):
            k.box((0, -.06, .10), (1.5, .015, .44), Mat("wood_paint", "#e2dcc8", .7, wear=.7, dirt=.5), .004), words(k, "USED TIRES", "ArchivoBlack", .13, "#b0201c", 0, -.0685, .18, 1.35, deep=.0008), words(k, "from $35  ·  mounted while you wait", "Oswald", .05, "#23262a", 0, -.0685, -.02, 1.35, deep=.0008)
    else:
        w = Mat("wood_grey", "#8a7a64", .95, dirt=.4)
        k.box((0, -.06, .95), (1.9, .03, 1.7), w, .004, grain=0)
        for i in range(6):
            r = Mat("steel", ["#c4c7c8", "#8a8c8e", "#26282a", "#b8924a", "#d0d2d2", "#5a5c5e"][i], .3, wear=.3, dirt=.3)
            with k.at((i % 3 - 1) * .60, -.13, .52 + .80 * (i // 3), rx=90, rz=11 * i):
                q = .235
                k.lathe([(q, -.08), (q + .012, -.07), (q - .01, .0), (q, .07), (q + .012, .08), (q - .012, .075), (q - .03, .0), (q - .03, -.08)], r, 30, sharp=50)
                for j in range((5, 6, 10, 5, 7, 8)[i]):
                    with k.at(rz=360 * j / (5, 6, 10, 5, 7, 8)[i]):
                        k.loft([np.column_stack([np.full(4, x), np.array([-.5, .5, .5, -.5]) * b, np.array([-.012, -.012, .012, .012]) + z]) for x, b, z in ((.03, .06, .05), (.12, .040, .055), (q - .025, .055 if (i % 2) else .03, .06))], r, sharp=40)
                k.lathe([(0, .04), (.06, .04), (.055, .075), (0, .08)], r, 18)


@kind("engine_hoist", 3, {}, "trade", scale=(1, 1), budget=8000, coarse=1200)
def engine_hoist(k):
    """before a workshop: an engine on a hoist, one on a stand, a jack with stands and a tray of tools"""
    n = k.n
    red = Mat("paint", "#b8261e", .4, wear=.55, dirt=.5)

    def engine():
        a = Mat("steel", "#8f9294", .55, wear=.4, dirt=.8)
        k.box((0, 0, 0), (.34, .56, .30), a, .02, (3, 5, 3)), k.box((0, .02, -.20), (.26, .46, .12), Mat("steel", "#4a4c4e", .6, dirt=.8), .02)
        for s in (-1, 1):
            with k.at(s * .15, 0, .17, ry=s * 38):
                k.box((0, 0, .04), (.17, .52, .16), a, .015), k.box((0, 0, .145), (.13, .48, .05), Mat("paint", "#2f4f8a", .4, wear=.4, dirt=.5), .015)
                for i in range(4):
                    k.tube(spline([(s * .08, -.18 + .12 * i, .06), (s * .20, -.18 + .12 * i, .02), (s * .20, -.16 + .11 * i, -.14)], 4), .021, Mat("rust", "#7a5a44", .8, .4, dirt=.4), 8)
        k.box((0, 0, .24), (.15, .40, .10), a, .02), k.lathe([(0, .29), (.10, .29), (.11, .31), (.11, .36), (0, .37)], BLACK, 22)
        with k.at(0, -.30, -.02, rx=90):
            k.lathe([(0, 0), (.09, 0), (.095, .012), (.085, .02), (.09, .03), (.04, .035), (0, .035)], Mat("steel", "#5a5c5e", .5, wear=.5), 22), k.lathe([(0, 0), (.05, 0), (.055, .03), (0, .03)], BLACK, 16, c=(.13, .13, 0)), k.lathe([(0, 0), (.045, 0), (.05, .03), (0, .03)], BLACK, 16, c=(-.13, .10, 0))
        for i in range(8):
            s = -1 if i % 2 else 1
            rope(k, [(s * .22, -.18 + .10 * (i // 2), .26), (s * .12, -.1 + .08 * (i // 2), .38), (.02, .05, .38)], .0045, BLACK, 4, 4)
    if n == 0:
        for s in (-1, 1):
            k.beam((s * .10, .75, .10), (s * .42, -.80, .10), .07, .07, red, bev=.006)
            for y, x in ((.78, .10), (-.80, .42)):
                k.lathe([(0, -.02), (.05, -.02), (.05, .02), (0, .02)], BLACK, 14, c=(s * x, y, .05))
        k.box((0, .70, .80), (.09, .09, 1.45), red, .006), k.beam((0, .74, 1.50), (0, -.55, 1.78), .08, .08, red, bev=.006), k.tube([(0, .62, .62), (0, .18, 1.58)], .032, BLACK, 12), k.tube([(0, .30, 1.30), (0, .16, 1.62)], .018, STEEL, 10)
        for s in (-1, 1):
            k.tube([(s * .02, -.52, 1.74), (s * .12, -.35, 1.10)], .007, STEEL, 5), k.tube([(s * .02, -.52, 1.74), (s * .12, -.68, 1.10)], .007, STEEL, 5)
        with k.at(0, -.52, .84):
            engine()
    elif n == 1:
        b = Mat("paint", "#2f5f9a", .45, wear=.5, dirt=.5)
        k.box((0, .55, .10), (.80, .07, .07), b, .006), k.box((0, .10, .10), (.07, .95, .07), b, .006), k.box((0, -.35, .10), (.40, .07, .07), b, .006), k.box((0, .55, .48), (.08, .08, .74), b, .006)
        for x, y in ((-.38, .55), (.38, .55), (-.18, -.35), (.18, -.35)):
            k.lathe([(0, 0), (.04, 0), (.04, .07), (0, .07)], RUB, 12, c=(x, y, 0))
        k.tube([(0, .60, .86), (0, .30, .86)], .035, b, 12), k.box((0, .30, .86), (.30, .03, .30), b, .01)
        with k.at(0, -.02, .88, ry=6):
            engine()
        k.box((0, -.05, .02), (.55, .75, .04), Mat("steel", "#4a4c4e", .6, dirt=.9), .01)
    else:
        k.box((0, 0, .09), (.24, .66, .10), red, .02), k.box((0, -.10, .16), (.12, .40, .07), red, .015), k.lathe([(0, .20), (.055, .20), (.06, .23), (0, .235)], BLACK, 18, c=(0, -.28, 0)), k.tube([(0, .30, .14), (0, .95, .75)], .015, STEEL, 9), k.tube([(0, .82, .63), (0, .96, .76)], .019, BLACK, 9)
        for s in (-1, 1):
            for y in (-.28, .28):
                k.tube([(s * .11, y, .045), (s * .15, y, .045)], .045, BLACK, 14)
            with k.at(s * .48, -.05 + .2 * s, 0, rz=20 * s):
                k.loft([np.column_stack([rrect(a, a, .01, 2), np.full(12, z)]) for a, z in ((.24, 0), (.24, .012), (.09, .27), (.075, .28))], YELLOW, sharp=30), k.box((0, 0, .33), (.045, .045, .14), STEEL, .003), k.box((0, 0, .41), (.10, .05, .025), STEEL, .005)
        k.box((-.10, -.62, .035), (.42, .26, .05), Mat("paint", "#26282a", .4, wear=.5, dirt=.5), .008)
        for i in range(6):
            with k.at(-.26 + .06 * i, -.62, .066, rz=k.u(-5, 5)):
                k.tube([(0, -.09, 0), (0, .09, 0)], .006, STEEL, 6), k.tube([(0, .06, 0), (0, .10, 0)], .010, STEEL if i % 2 else red, 8)
