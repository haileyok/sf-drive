"""The fifth set, what people are busy with: films on location, surveyors, cable crews, tree crews, the post, street sweepers, collectors of cans; bins for old oil, lockers for bicycles, ramps in the gutter, moving day.
recipes_leisure.py has the rest of it: food, music, games, banners, birds."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, spline, vnoise
from itemparts import bag, carton, caster, crumple, wheel
from recipes_corner import ALU, BLACK, KRAFT, PINE, RUB, STEEL, YELLOW, cone, rope
from recipes_goods import words
from recipes_litter import rods
from recipes_street import netting, shopping_cart
from recipes_works import GALV, lamp, road_wheel

CORD = Mat("rubber", "#19191a", .7, wear=0, dirt=.45)
AMBER = Mat("rubber", "#c8641c", .7, wear=0, dirt=.45)
LENS = Mat("ceramic", "#0b0f14", .05, wear=0, dirt=.1)


def tripod(k, H, r, m, foot=RUB, w=.030, a0=.5, top=.05, flat=.018):
    """three legs from a head at height H to a circle of radius r"""
    for i in range(3):
        a = a0 + i * TAU / 3
        c, s = math.cos(a), math.sin(a)
        k.beam((c * top, s * top, H), (c * r, s * r, .03), w, flat, m, (-s, c, 0), .003)
        k.lathe([(0, 0), (.012, .03), (.016, .06), (0, .06)], foot, 8, c=(c * r, s * r, 0))


def knob(k, c, r, m=BLACK, h=.02):
    k.lathe(fillet([(0, 0), (r, 0), (r, h), (0, h)], r * .2), m, 10, c=c, detail=True)


def around(u, w, d, r=.04):
    """a point on the outline of a rounded rectangle for each u in 0..1"""
    q = rrect(w, d, r, 4)
    q = np.vstack([q, q[:1]])
    t = np.linspace(0, 1, len(q))
    return np.column_stack([np.interp(u, t, q[:, 0]), np.interp(u, t, q[:, 1])])


def belt(k, pts, m, w=.04, t=.003):
    """a flat strap through points"""
    k.tube(np.asarray(pts, float), w / 2, m, 4, flat=t / w, simplify=False)


# ------------------------------------------------------------------ on wheels through the streets
@kind("can_cart", 4, {}, "carts", scale=(1, 1), budget=15000, coarse=1500)
def can_cart(k):
    """the cart of somebody who collects cans and bottles: sacks in it, sacks on it, sacks hanging from its sides"""
    n, k.n = k.n, 0
    shopping_cart(k)
    k.n = n
    film = lambda c, r=.35: Mat("film", c, r, wear=0, dirt=.3)  # noqa: E731
    a, b, c = k.each([("#cfd6d8", "#2f5a8a", "#cfd6d8"), ("#1a1a1c", "#cfd6d8", "#1a1a1c"), ("#4a7aa8", "#e4e2dc", "#7aa88a"), ("#cfd6d8", "#cfd6d8", "#b8322c")])
    bag(k, (-.06, 0, .56), .33, .82, film(a), 11 + n, n=(36, 20), thin=True), bag(k, (-.12, .02, 1.12), .27, .60, film(b), 21 + n, lean=(.15, .1), n=(34, 18), thin=n == 2)
    for s in (-1, 1):
        bag(k, (-.05 + .12 * s, s * .46, .30), .24, .66, film(c if s < 0 else a), 31 + n + s, lean=(0, -s * .25), n=(32, 18), thin=True)
        rope(k, [(-.05 + .12 * s, s * .32, .95), (-.03 + .1 * s, s * .26, .97), (-.02, s * .2, .93)], .004)
    if n in (0, 3):
        bag(k, (-.74, 0, .34), .21, .56, film(b), 44 + n, lean=(.35, 0), n=(30, 16), thin=True)
    k.tube([(.46, -.24, .30), (.40, -.30, 1.62)], .011, PINE, 7), k.box((.395, -.305, 1.66), (.05, .26, .10), Mat("straw", "#c8a85a", .9, dirt=.4), .01)
    if n in (1, 2):
        k.pillow((.10, .02, .24), (.58, .28, .12), Mat("canvas", k.each(["#6a705a", "#8a4a3a", "#3f5a7a", "#3f5a7a"]), .95, dirt=.5), .05, (7, 4, 1), noise=.02)


@kind("sweeper_cart", 3, {}, "cleaning", scale=(1, 1), budget=8000)
def sweeper_cart(k):
    """the barrow of a street sweeper: a drum on two wheels with brooms, a pan and spare sacks"""
    n = k.n
    c = Mat("plastic", k.each(["#3f7a4a", "#e0a42a", "#4a4e52"]), .5, wear=.45, dirt=.6, fade=.2)
    for x in ((0,) if n != 1 else (-.30, .30)):
        k.lathe(fillet([(0, .14), (.20, .14), (.255, .86), (.27, .865), (.27, .90), (.248, .90), (.20, .18), (0, .18)], .01), c, 28, c=(x, 0, 0))

        def lip(u, v, x=x):
            r = .262 + .012 * np.sin(u * 40) * v + .01 * v
            return np.column_stack([x + r * np.cos(u * TAU), r * np.sin(u * TAU), .905 - .20 * v * (1 + .12 * np.sin(u * 23))])
        k.grid(lip, 60, 3, Mat("film", "#17181a", .35, wear=0, dirt=.2), closed_u=True)
        k.lathe([(0, .78), (.24, .80)], Mat("film", "#17181a", .4, wear=0, dirt=.3), 16, c=(x, 0, 0)), crumple(k, (x + .06, .05, .84), .08, "#d8d2c0"), crumple(k, (x - .08, -.06, .82), .07, "#b8925c", 5)
    W = .29 if n != 1 else .60
    for s in (-1, 1):
        wheel(k, (s * (W + .03), .12, .20), .20, RUB, BLACK, STEEL, 10, "x", .024)
        k.tube(fillet([(s * W, -.24, .06), (s * W, .20, .12), (s * W, .34, 1.02), (s * W * .8, .46, 1.10)], .06), .014, GALV, 8)
        k.tube([(s * W, -.24, .06), (s * W, -.26, .0)], .012, GALV, 6)
    k.tube([(-W * .8, .46, 1.10), (W * .8, .46, 1.10)], .016, BLACK, 8), k.tube([(-W, .12, .20), (W, .12, .20)], .010, STEEL, 6), k.box((0, .02, .11), (2 * W, .42, .02), GALV, .003)
    for i, (x, y, h) in enumerate(((-.24, .30, 1.0), (.20, .32, 1.15))):
        x = x if n != 1 else x * 2
        k.tube([(x, y, .30), (x + .03, y + .05, .30 + h)], .012, PINE, 7)
        if i:
            k.box((x + .032, y + .055, .36 + h), (.40, .05, .05), Mat("wood", "#a8743c", .8, dirt=.4), .006), k.box((x + .034, y + .056, .43 + h), (.38, .055, .10), Mat("straw", "#4a5a3a" if n else "#c8402c", .9, wear=0, dirt=.4), .01)
        else:
            k.lathe([(.02, .30 + h), (.05, .36 + h), (.14, .62 + h), (0, .60 + h)], Mat("straw", "#c8a85a", .9, wear=0, dirt=.3), 14, c=(x + .03, y + .05, 0), sy=.35)
    with k.at(.19, -.29, .30, rx=8):
        k.box((0, 0, .10), (.30, .012, .28), Mat("paint", "#a8261e", .5, wear=.7, dirt=.5), .003), k.tube([(0, 0, .22), (0, .02, .78)], .010, BLACK, 7)
    if n != 1:
        with k.warp(lambda V: np.column_stack([V[:, 1] * 0 + (.239 - V[:, 1]) * np.sin(V[:, 0] / .239), -(.239 - V[:, 1]) * np.cos(V[:, 0] / .239), V[:, 2]])):      # round the drum
            words(k, "KEEP IT CLEAN", "ArchivoBlack", .034, "#f0eee4", -.10, -.001, .60, .30)


@kind("mail_cart", 3, {}, "carts", scale=(1, 1), budget=8000)
def mail_cart(k):
    """the three-wheeled satchel cart of whoever brings the post, with bundles and parcels"""
    n = k.n
    cl = Mat("canvas", k.each(["#2f4a6a", "#5a5f58", "#2a2d33"]), .9, wear=0, dirt=.35)
    for s in (-1, 1):
        wheel(k, (s * .26, .10, .19), .19, RUB, Mat("plastic", "#8a8f92", .5, wear=.3, dirt=.5), STEEL, 8, "x", .022)
        k.tube(fillet([(s * .20, -.38, .24), (s * .22, .10, .24), (s * .22, .30, .95), (s * .22, .46, 1.02)], .07), .013, GALV, 8)
    wheel(k, (0, -.42, .10), .10, RUB, BLACK, STEEL, 6, "x", .020), k.beam((0, -.40, .32), (0, -.42, .10), .05, .02, GALV, (1, 0, 0), .002)
    k.tube([(-.22, .46, 1.02), (.22, .46, 1.02)], .017, BLACK, 9), k.tube([(-.26, .10, .19), (.26, .10, .19)], .009, STEEL, 6), k.tube([(-.20, -.38, .24), (.20, -.38, .24)], .012, GALV, 7)

    def box(x, y, w, d, z0, z1, sd):
        rings = []
        for z in np.linspace(0, 1, 6):
            q = rrect(w * (1 + .05 * math.sin(z * 3.1)), d * (1 + .06 * math.sin(z * 3.1)), .035, 4)
            p = np.column_stack([q[:, 0] + x, q[:, 1] + y, np.full(len(q), z0 + (z1 - z0) * z)])
            p[:, :2] += ((vnoise(p + sd, .14, 5) - .5) * .02)[:, None]
            rings.append(p)
        lip = rings[-1] - [x, y, 0]
        k.loft([*rings, lip * [.93, .93, 1] + [x, y, -.004], lip * [.9, .9, 1] + [x, y, -.10]], cl, (True, False), sharp=50)
        k.box((x, y, z1 - .10), (w * .88, d * .88, .01), cl.but(tint=cl.tint * .4), 0)
    box(0, -.14, .40, .42, .26, .82, n), box(0, .20, .38, .18, .30, 1.0, n + 7)
    g = np.random.default_rng(n + 3)
    for i in range(16):                                                                    # letters on edge, in bundles
        k.box((g.uniform(-.13, .13), -.30 + i * .017, .80 + g.uniform(-.02, .02)), (g.uniform(.15, .24), .0035, .13), Mat("paper", ["#eeeae0", "#e2d8c0", "#d8dce0", "#c8a878"][i % 4], .85, wear=0, dirt=.1), 0)
    with k.at(.02, .03, .80, rz=8):
        carton(k, .22, .10, .16, KRAFT)
    if n != 2:
        with k.at(-.04, .20, .97, rz=-6):
            carton(k, .26, .12, .15, KRAFT.but(tint=KRAFT.tint * 1.15))
    k.grid(lambda u, v: np.column_stack([(u - .5) * .39, -.360 - .012 * np.sin(v * 3), .80 - .26 * v]), 6, 4, cl.but(tint=cl.tint * 1.25), thick=.004)
    words(k, "CITY POST", "ArchivoBlack", .042, "#e6e2d4", 0, -.378, .66, .30, deep=.0006)
    k.tube([(-.17, -.366, .50), (.17, -.366, .50)], .010, Mat("film", "#d8dce0", .2, wear=0, dirt=.2), 6)


@kind("roll_cage", 6, {"alley": 1, "loading_dock": 3}, "trade", scale=(1, 1), budget=9000, coarse=1100)
def roll_cage(k):
    """a cage on four castors, as the vans bring them: cartons, crates of drink, sacks of rice, bread, cartons wound in film, three empty ones pushed together"""
    n = k.n
    zn = Mat("steel", "#b4b8b9", .4, wear=.2, dirt=.4)
    W, D, H = .80, .68, 1.68
    if n == 5:
        for j in range(3):
            y = -.20 + j * .20
            for s in (-1, 1):
                k.tube(fillet([(s * W / 2, y, .16), (s * W / 2, y, H), (s * (W / 2 - .10), y, H)], .05), .012, zn, 7), caster(k, s * W * .42, y, .13, .05, k.u(-60, 60))
            netting(k, [(-W / 2, y, .22), (W / 2, y, .22), (W / 2, y, H - .02), (-W / 2, y, H - .02)], "wiremesh"), k.tube([(-W / 2, y, .18), (W / 2, y, .18)], .011, zn, 7), k.tube([(-W / 2, y, H), (W / 2, y, H)], .012, zn, 7)
        k.box((0, 0, .175), (W, .56, .02), zn, .003)
        return
    k.box((0, 0, .18), (W, D, .025), zn, .004)
    for sx in (-1, 1):
        for sy in (-1, 1):
            caster(k, sx * W * .42, sy * D * .40, .165, .055, k.u(-70, 70)), k.tube([(sx * W / 2, sy * D / 2, .17), (sx * W / 2, sy * D / 2, H)], .012, zn, 7)
        netting(k, [(sx * W / 2, -D / 2 * sx, .20), (sx * W / 2, D / 2 * sx, .20), (sx * W / 2, D / 2 * sx, H), (sx * W / 2, -D / 2 * sx, H)], "wiremesh")
        for z in (.55, 1.1, H):
            k.tube([(sx * W / 2, -D / 2, z), (sx * W / 2, D / 2, z)], .007, zn, 5)
    netting(k, [(W / 2, D / 2, .20), (-W / 2, D / 2, .20), (-W / 2, D / 2, H), (W / 2, D / 2, H)], "wiremesh"), k.tube([(-W / 2, D / 2, H), (W / 2, D / 2, H)], .009, zn, 6)
    k.tube([(-W / 2, -D / 2, .95), (W / 2, -D / 2, .95)], .010, Mat("canvas", "#d8701c", .8), 5)
    g = np.random.default_rng(n + 40)
    z = .195
    if n in (0, 4):
        while z < 1.35:
            h, two = g.uniform(.20, .32), g.random() < .6
            for x in ((-.19, .19) if two else (0,)):
                with k.at(x + g.uniform(-.01, .01), g.uniform(-.02, .02), z, rz=g.uniform(-3, 3)):
                    carton(k, .36 if two else .70, .58, h - .004, KRAFT.but(tint=KRAFT.tint * g.uniform(.85, 1.25)))
                    if g.random() < .75:
                        words(k, ["NOODLES 24 x", "PAPER TOWELS", "TOMATO 6 x 3 kg", "THIS SIDE UP", "COCONUT MILK", "CUPS 1000"][int(g.integers(6))], "ArchivoBlack", .030, ["#3a2c1c", "#a8261e", "#23508a"][int(g.integers(3))], 0, -.2935, h * .55, .26, deep=.0005)
            z += h
        if n == 4:                                                                         # film wound round it: bands that shine
            for zz in np.arange(.30, 1.30, .09):
                q = around(np.linspace(0, 1, 13)[:-1], .75, .63)
                k.tube(np.column_stack([q, zz + .03 * np.sin(np.arange(12) * .5 + zz * 9)]), .045, Mat("film", "#d4dcde", .12, wear=0, dirt=.1), 4, closed=True, flat=.03, simplify=False, up=(0, 0, 1))
    elif n == 1:
        for j in range(4):
            cr = Mat("plastic", ["#c8342c", "#2a6aa8", "#c8342c", "#3f7a4a"][j], .45, wear=.25, dirt=.5)
            for x in (-.19, .19):
                for y in (-.155, .155):
                    k.box((x, y, z + .02), (.35, .29, .03), cr, .004)
                    for s in (-1, 1):
                        k.box((x + s * .17, y, z + .13), (.014, .29, .22), cr, .003), k.box((x, y + s * .138, z + .13), (.35, .014, .22), cr, .003)
                    if y < 0:                                                              # grip and bottle slots in the wall that one sees
                        k.box((x, y - .1455, z + .205), (.11, .003, .032), BLACK, .001), k.box((x, y - .1455, z + .155), (.31, .003, .008), cr.but(tint=cr.tint * .6), 0)
                        for q in range(5 if not k.lod else 0):
                            k.box((x - .13 + q * .065, y - .1455, z + .085), (.040, .003, .10), cr.but(tint=cr.tint * .35), .001, detail=True)
                    for i in range(12 if j == 3 else 0):
                        k.lathe([(0, .02), (.034, .02), (.034, .16), (.014, .22), (.014, .25), (0, .252)], Mat("ceramic", "#3a4a2a" if i % 5 else "#6a4020", .08, wear=0, dirt=.1), 8, c=(x - .12 + .08 * (i % 4), y - .09 + .09 * (i // 4), z))
            z += .245
    elif n == 2:
        for j in range(6):
            for x in (-.18, .18):
                with k.at(x + g.uniform(-.02, .02), g.uniform(-.03, .03), z + .055, rz=g.uniform(-4, 4)):
                    k.pillow((0, 0, 0), (.36, .60, .12), Mat("canvas", ["#e6e0cc", "#e6e0cc", "#d8b890"][j % 3], .8, wear=0, dirt=.2), .05, (6, 8, 1), puff=.01, noise=.02)
            z += .112
        with k.at(-.18, 0, z + .012, rx=-90):
            words(k, "LONG GRAIN 25 kg", "ArchivoBlack", .034, "#a8322c", 0, 0, 0, .28, deep=.0006)
    else:
        yl = Mat("plastic", "#d8a42a", .5, wear=.4, dirt=.5)
        for j in range(5):
            k.box((0, 0, z + .01), (.72, .60, .018), yl, .003)
            for s in (-1, 1):
                k.box((s * .355, 0, z + .07), (.014, .60, .12), yl, .003), k.box((0, s * .295, z + .05), (.72, .014, .08), yl, .003)
            for i in range(8):
                k.pillow((-.26 + .175 * (i % 4), -.14 + .28 * (i // 4), z + .075), (.155, .25, .11), Mat("foam", ["#b8783a", "#a8682c", "#c48a4a"][(i + j) % 3], .85, wear=0, dirt=.1), .045, (4, 6, 2), noise=.01)
            z += .20


# ------------------------------------------------------------------ surveyors, films
@kind("survey_tripod", 3, {}, "site", scale=(1, 1), budget=6500)
def survey_tripod(k):
    """a surveyor's instrument on its tripod with a case beside it; the prism on a pole; a laser that turns"""
    n = k.n
    wood = Mat("wood_finish" if n == 0 else "paint", k.each(["#c08a3c", "#e0a81c", "#d8501e"]), .45, wear=.5, dirt=.4)
    H = k.each([1.32, 1.36, 1.10])
    tripod(k, H, .52, wood, STEEL, .040, .5, .07, .022)
    for i in range(3):
        a = .5 + i * TAU / 3
        c, s = math.cos(a), math.sin(a)
        k.beam((.07 * c - .012 * s, .07 * s + .012 * c, H * .98), (.30 * c, .30 * s, H * .48), .070, .012, wood, (-s, c, 0), .002), knob(k, (.30 * c, .30 * s, H * .48), .02)
    k.lathe(fillet([(0, H - .01), (.085, H - .01), (.085, H + .012), (0, H + .012)], .004), ALU, 20), k.lathe(fillet([(0, H + .012), (.062, H + .012), (.062, H + .05), (0, H + .05)], .006), BLACK, 18)
    z = H + .05
    if n != 1:
        gy = Mat("plastic", "#c9c6b8" if n == 0 else "#d8a01c", .4, wear=.3, dirt=.3)
        if n == 0:
            k.box((0, 0, z + .035), (.17, .15, .07), gy, .018)
            for s in (-1, 1):
                k.box((s * .078, 0, z + .16), (.036, .10, .22), gy, .016), k.box((0, s * .078, z + .038), (.11, .006, .048), LENS, .002)
            with k.at(0, 0, z + .18, rx=-4):
                k.box((0, 0, 0), (.105, .12, .11), gy.but(tint=gy.tint * .8), .02)
                with k.at(0, 0, .0, rx=90):
                    k.lathe(fillet([(0, .15), (.030, .15), (.034, .155), (.036, .06), (.034, -.06), (.022, -.10), (.018, -.13), (0, -.13)][::-1], .003), BLACK, 18), k.lathe([(0, .1515), (.028, .1515)], LENS, 16)
            k.tube(fillet([(-.078, 0, z + .26), (-.078, 0, z + .31), (.078, 0, z + .31), (.078, 0, z + .26)], .02), .010, BLACK, 8)
        else:
            k.lathe(fillet([(0, z), (.09, z), (.09, z + .08), (.05, z + .12), (.045, z + .19), (.035, z + .20), (0, z + .20)], .01), gy, 22), k.lathe([(.047, z + .13), (.047, z + .18)], LENS, 18)
            k.tube(fillet([(-.10, 0, z + .03), (-.10, 0, z + .25), (.10, 0, z + .25), (.10, 0, z + .03)], .04), .009, BLACK, 7)
        with k.at(.48, -.52, 0, rz=24):                                                    # its case
            k.box((0, 0, .13), (.46, .30, .26), Mat("plastic_grain", "#c8281e" if n == 0 else "#d8a01c", .5, wear=.4, dirt=.5), .025), k.tube(fillet([(-.07, -.155, .20), (-.07, -.185, .20), (.07, -.185, .20), (.07, -.155, .20)], .01), .008, BLACK, 6)
            for s in (-1, 1):
                k.box((s * .14, -.153, .17), (.05, .012, .06), BLACK, .003)
    else:                                                                                  # the prism on its pole of red and white
        for i in range(5):
            k.tube([(0, 0, .06 + i * .33), (0, 0, .39 + i * .33)], .015, Mat("paint", "#c8281e" if i % 2 else "#eeeae0", .4, wear=.3, dirt=.3), 9)
        k.lathe([(0, 0), (.015, .06)], STEEL, 9)
        with k.at(0, -.02, 1.80, rx=90):
            k.lathe(fillet([(.030, -.02), (.044, -.02), (.044, .03), (.034, .03)], .004), Mat("paint", "#d8501e", .4, wear=.2), 20), k.lathe([(0, -.012), (.032, .022)], Mat("steel", "#cfe0e4", .05, wear=0, dirt=0), 6)
        k.box((0, 0, 1.92), (.14, .004, .10), Mat("plastic", "#e0a01c", .5), 0)
    if n == 2:
        cone(k, -.62, -.30, .46)


CHROME = Mat("steel", "#c0c3c4", .18, wear=.15, dirt=.2)


def sack(k, x, y, rz=0, c="#d8501e"):
    """a saddle of sand over a foot"""
    with k.at(x, y, 0, rz=rz):
        for s in (-1, 1):
            k.pillow((s * .15, 0, .06), (.26, .20, .12), Mat("canvas", c, .85, wear=0, dirt=.5), .05, (4, 3, 1), noise=.015)
        k.box((0, 0, .09), (.08, .06, .01), BLACK, .002)


def stand(k, H, r=.55, wheels=False, m=CHROME):
    """the stand of a lamp: three legs, three tubes one in another"""
    for i in range(3):
        a = .4 + i * TAU / 3
        c, s = math.cos(a), math.sin(a)
        k.tube([(0, 0, .55), (c * r, s * r, .07 if not wheels else .16)], .014, m, 8), k.tube([(0, 0, .18), (c * r * .62, s * r * .62, .27)], .009, m, 6)
        if wheels:
            caster(k, c * r, s * r, .15, .055, k.u(-80, 80))
        else:
            k.lathe([(0, 0), (.018, 0), (.018, .07), (0, .08)], RUB, 8, c=(c * r, s * r, 0))
    for j in range(3):
        k.tube([(0, 0, .15 + (H - .15) * (0, .34, .66)[j]), (0, 0, .15 + (H - .15) * (.36, .68, 1)[j])], (.019, .015, .012)[j], m, 9), knob(k, (.022, 0, .15 + (H - .15) * (.34, .67, .99)[j]), .014)


@kind("film_light", 6, {}, "film", scale=(1, 1), budget=8000, coarse=900)
def film_light(k):
    """lamps of a film crew: a big one with a lens on a rolling stand, a soft box, a frame of white silk, a flag on a crooked arm, a panel of tubes, a balloon of light"""
    n = k.n
    H = k.each([2.5, 2.3, 2.6, 2.2, 2.0, 3.3])
    sack(k, .28, .10, 30, k.each(["#d8501e", "#2a2c2e", "#2a2c2e", "#d8501e", "#2f5a8a", "#d8501e"])), sack(k, -.22, .20, -40, "#2a2c2e")
    if n == 0:
        stand(k, H, .62, True)
        k.tube(fillet([(-.30, 0, H + .32), (-.30, 0, H + .02), (.30, 0, H + .02), (.30, 0, H + .32)], .04), .014, BLACK, 7)
        with k.at(0, 0, H + .32, rx=90 + 18):
            k.lathe(fillet([(0, -.30), (.16, -.30), (.24, -.22), (.27, .06), (.27, .16), (.245, .165), (.245, .12)], .01), Mat("paint", "#2f5f8a", .5, wear=.4, dirt=.3), 26), k.lathe([(.24, .12), (.10, .145), (0, .15)], Mat("ceramic", "#cfd8dc", .06, wear=0, dirt=.1), 26)
            for i in range(6):
                k.lathe([(.272, -.18 + i * .036), (.282, -.176 + i * .036), (.272, -.166 + i * .036)], BLACK, 26, detail=True)
            for a in range(4):
                with k.at(0, 0, .165, rz=a * 90):
                    k.grid(lambda u, v: np.column_stack([(u - .5) * (.42 + .10 * v), .25 + .12 * v, .24 * v]), 1, 1, BLACK, thick=.003)
    elif n == 1:
        stand(k, H)
        with k.at(0, -.05, H + .10, rx=8):
            a, b = rrect(.20, .20, .02, 3), rrect(1.15, .85, .03, 3)
            f = lambda q, y, s=1.0: np.column_stack([q[:, 0] * s, np.full(len(q), y), q[:, 1] * s])  # noqa: E731
            k.loft([f(a, .12), f(b, -.36, .97), f(b, -.44)], Mat("canvas", "#17181a", .8, wear=0, dirt=.2), (True, False), sharp=60)
            k.grid(lambda u, v: np.column_stack([(u - .5) * 1.13, -.42 + .02 * np.sin(u * math.pi) * np.sin(v * math.pi), (v - .5) * .83]), 6, 5, Mat("canvas", "#f0efe8", .7, wear=0, dirt=.03), thick=.002)
            k.box((0, .22, 0), (.22, .24, .20), BLACK, .02)
    elif n == 2:
        for s in (-1, 1):
            with k.at(s * 1.32, 0, 0):
                stand(k, H, .5)
            sack(k, s * 1.32 + .1, .12, 20 * s)
        k.tube([(sx * 1.24, 0, H - 1.22 + sz * 1.22) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))], .016, ALU, 6, closed=True, up=(0, 1, 0), simplify=False)
        k.grid(lambda u, v: np.column_stack([(u - .5) * 2.42, .02 * np.sin(u * 5 + v * 3) - .06 * np.sin(u * math.pi) * np.sin(v * math.pi), H - 2.42 + 2.38 * v]), 12, 10, Mat("canvas", "#f2f1ea", .75, wear=0, dirt=.04), thick=.002)
        for i in range(9):
            for x in (-1.22, 1.22):
                k.tube([(x, 0, H - 2.36 + i * .29), (x * 1.013, .0, H - 2.36 + i * .29)], .006, BLACK, 4, detail=True)
    elif n == 3:
        stand(k, H, .42)
        k.tube([(-.25, 0, H - .05), (.86, 0, H + .22)], .008, CHROME, 7), k.lathe(fillet([(0, -.02), (.04, -.02), (.04, .02), (0, .02)], .005), BLACK, 14, c=(0, 0, H))
        with k.at(.95, 0, H + .02, ry=12):
            k.box((0, 0, 0), (.62, .008, .90), Mat("canvas", "#141415", .95, wear=0, dirt=.2), .002), k.tube([(sx * .31, 0, sz * .45) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))], .005, CHROME, 5, closed=True, up=(0, 1, 0), simplify=False)
        with k.at(-.10, -.55, 0, rz=12):
            for i, (h, z) in enumerate(((.20, .10), (.10, .25), (.05, .325))):
                k.box((.02 * i, 0, z), (.51, .305, h - .004), Mat("plywood", "#c8a468", .8, wear=.4, dirt=.4), .004)
    elif n == 4:
        stand(k, H, .5)
        for i in range(2):
            with k.at(0, -.04, H - .15 + i * .42, rx=6):
                k.box((0, 0, 0), (1.22, .07, .34), BLACK, .012), k.box((0, -.037, 0), (1.16, .004, .28), Mat("plastic", "#e6e8e4", .4, wear=0, dirt=.05), .001)
                for s in (-1, 1):
                    k.box((s * .60, -.01, 0), (.02, .10, .36), Mat("paint", "#2f5f8a", .5, wear=.4), .003)
    else:
        stand(k, H - .5, .62, True)
        k.lathe([(0, H - .52), (.10, H - .50), (.42, H - .30), (.62, H - .02), (.62, H + .06), (.42, H + .30), (.12, H + .42), (0, H + .43)], Mat("canvas", "#f4f3ec", .7, wear=0, dirt=.03), 26, sharp=100)
        k.lathe([(.625, H - .01), (.632, H + .02), (.625, H + .05)], BLACK, 26), k.lathe(fillet([(0, H - .62), (.07, H - .62), (.08, H - .50), (0, H - .50)], .01), BLACK, 16)
    rope(k, [(.0, .0, .5), (.10, .25, .10), (.35, .5, .012), (.75, .55, .012), (1.05, .30, .012), (1.35, .45, .012)], .008, CORD, 6, 6)


def case(k, x, y, z, w, d, h, c, tag=None, rim=True):
    """a hard case with a rim of metal and a handle, open towards nobody"""
    k.box((x, y, z + h / 2), (w, d, h), Mat("plastic_grain", c, .55, wear=.5, dirt=.4), .02)
    if rim:
        k.box((x, y, z + h * .62), (w + .004, d + .004, .010), ALU, 0)
    f = y - d / 2 - .004
    k.tube(fillet([(x - .06, f, z + h * .40), (x - .06, f - .026, z + h * .40), (x + .06, f - .026, z + h * .40), (x + .06, f, z + h * .40)], .01), .007, BLACK, 5)
    if tag:
        k.box((x + w * .26, f + .002, z + h * .78), (.12, .003, .05), Mat("canvas", tag, .8, wear=0), 0)


@kind("film_set", 5, {}, "film", scale=(1, 1), budget=9500, coarse=1200)
def film_set(k):
    """a camera on a dolly, two folding chairs of canvas with names on them, a cart with monitors under a hood, a cart of cases, coils of cable with a box of plugs"""
    n = k.n

    def chair(x, y, rz, c, w):
        fr = Mat("wood_finish", "#a8743c", .45, wear=.4, dirt=.3)
        cl = Mat("canvas", c, .9, wear=0, dirt=.25)
        with k.at(x, y, 0, rz=rz):
            for s in (-1, 1):
                for y_ in (-.20, .20):
                    k.beam((s * .27, y_, .02), (-s * .25, y_, .72), .034, .020, fr, (0, 1, 0), .003), k.box((s * .26, y_, .80), (.028, .028, .24), fr, .003)
                k.box((s * .27, 0, .02), (.034, .50, .034), fr, .004), k.box((s * .26, 0, .92), (.05, .46, .022), fr, .006), k.box((s * .26, .22, 1.10), (.026, .022, .38), fr, .003)
            k.grid(lambda u, v: np.column_stack([(u - .5) * .52, (v - .5) * .42, .73 - .035 * np.sin(u * math.pi)]), 8, 3, cl, thick=.004)
            k.grid(lambda u, v: np.column_stack([(u - .5) * .54, .205 + .03 * np.sin(u * math.pi), 1.10 + .18 * v]), 8, 2, cl, thick=.004)
            with k.at(0, .245, 1.19, rz=180):
                words(k, w, "ArchivoBlack", .052, "#f0eee4", 0, -.006, 0, .40, deep=.0008)
    if n == 0:
        k.box((0, 0, .17), (.80, 1.10, .04), Mat("plywood", "#2a2b2d", .7, wear=.6, dirt=.5), .006)
        for sx in (-1, 1):
            for sy in (-1, 1):
                with k.at(sx * .36, sy * .46, .085, ry=90):
                    k.lathe(fillet([(0, -.03), (.085, -.03), (.085, .03), (0, .03)], .008), RUB, 18), k.lathe(fillet([(0, -.033), (.05, -.033), (.05, .033), (0, .033)], .004), ALU, 14)
        k.tube(fillet([(-.30, .54, .19), (-.30, .72, 1.02), (.30, .72, 1.02), (.30, .54, .19)], .08), .017, ALU, 8)
        with k.at(0, -.10, .19):
            tripod(k, 1.05, .40, BLACK, STEEL, .034, .52, .06, .034)
            gr = Mat("plastic_grain", "#2a2c2f", .5, wear=.2, dirt=.2)
            k.lathe(fillet([(0, 1.03), (.09, 1.03), (.09, 1.08), (.05, 1.10), (.05, 1.15), (0, 1.15)], .008), BLACK, 18), k.box((0, 0, 1.19), (.12, .22, .06), BLACK, .012), k.tube([(.05, .10, 1.18), (.16, .58, .98)], .010, BLACK, 7)
            k.box((0, .02, 1.33), (.14, .30, .20), gr, .015), k.box((0, .26, 1.32), (.12, .15, .17), gr.but(tint=gr.tint * 1.7), .01), k.box((0, .02, 1.47), (.03, .24, .03), BLACK, .006)
            with k.at(0, -.13, 1.33, rx=90):
                k.lathe(fillet([(0, 0), (.055, 0), (.055, .10), (.062, .11), (.062, .20), (.05, .20), (.045, .185), (0, .175)], .004), BLACK, 22), k.lathe([(.046, .186), (0, .187)], LENS, 18)
            k.box((0, -.36, 1.33), (.22, .06, .17), BLACK, .006), k.grid(lambda u, v: np.column_stack([(u - .5) * .30, -.39 - .10 * v, 1.42 + .05 * v]), 1, 1, BLACK, thick=.003)
            with k.at(-.17, .04, 1.44, rz=-20):
                k.box((0, 0, 0), (.20, .03, .13), BLACK, .006), k.box((0, .016, 0), (.18, .002, .11), Mat("ceramic", "#2a3a4a", .08, wear=0, dirt=0), 0)
        k.pillow((.20, .32, .24), (.30, .22, .11), Mat("canvas", "#d8501e", .85, dirt=.4), .05, (4, 3, 1))
    elif n == 1:
        chair(-.42, 0, 12, "#1c1d1f", "DIRECTOR"), chair(.42, .05, -14, "#2f4a6a", "SLOW TIDE")
        with k.at(.02, -.52, 0, rz=8):
            k.box((0, 0, .10), (.51, .305, .20), Mat("plywood", "#c8a468", .8, wear=.4, dirt=.4), .004), k.box((-.05, .02, .206), (.21, .28, .006), Mat("paper", "#eeeae0", .8, wear=0, dirt=.05), 0)
    elif n == 2:
        cl = Mat("canvas", "#141416", .95, wear=0, dirt=.2)
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.tube([(sx * .42, sy * .27, .16), (sx * .42, sy * .27, 1.30)], .014, ALU, 7), caster(k, sx * .42, sy * .27, .15, .06, k.u(-60, 60))
        for z in (.22, .78, 1.10):
            k.box((0, 0, z), (.88, .58, .022), BLACK, .004)
        for i, (x, w) in enumerate(((-.21, .42), (.24, .40))):
            with k.at(x, .02, 1.36, rx=-6, rz=(6, -8)[i]):
                k.box((0, 0, 0), (w, .05, .27), BLACK, .008), k.box((0, -.026, .005), (w - .03, .002, .23), Mat("ceramic", ("#31465a", "#4a5a4a")[i], .07, wear=0, dirt=0), 0), k.box((0, .02, -.17), (.05, .05, .10), BLACK, .004)
        roof = lambda t: 1.62 + .10 * np.sin(t * 2.2)  # noqa: E731
        k.grid(lambda u, v: np.column_stack([(u - .5) * 1.06, -.42 + .86 * v, roof(v) + .012 * np.sin(u * 20)]), 14, 6, cl, thick=.004)
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: np.column_stack([s * .53 + .012 * np.sin(u * 14) * v, -.42 + .86 * u, roof(u) - v * .55]), 8, 3, cl, thick=.004), k.tube([(s * .5, .30, 1.1), (s * .5, .30, 1.68)], .010, ALU, 6)
        for i in range(4):
            k.box((-.28 + i * .19, .02, .87 + .01 * (i % 2)), (.16, .36, .15), Mat("plastic_grain", ["#2a2c2f", "#3a3c40", "#1c1d1f", "#5a5d60"][i], .5, dirt=.2), .008)
        case(k, -.18, 0, .235, .40, .44, .25, "#2f3236"), case(k, .23, .02, .235, .32, .40, .19, "#d8a01c")
    elif n == 3:
        for sx in (-1, 1):
            for sy in (-1, 1):
                caster(k, sx * .52, sy * .26, .14, .055, k.u(-60, 60))
            k.tube(fillet([(sx * .60, -.30, .17), (sx * .60, -.30, 1.02), (sx * .60, .30, 1.02), (sx * .60, .30, .17)], .06), .014, ALU, 8)
        for z in (.17, .70):
            k.box((0, 0, z), (1.19, .61, .028), Mat("plywood", "#8a6a44", .8, wear=.5, dirt=.4), .004)
        for i, a in enumerate(((-.34, 0, .185, .46, .50, .36), (.18, 0, .185, .52, .50, .30), (-.32, .02, .715, .50, .40, .26), (.24, -.02, .715, .44, .46, .22), (.24, 0, .935, .40, .34, .16))):
            case(k, *a, ["#1f2123", "#1f2123", "#2f3236", "#8a8f92", "#1f2123"][i], ["#e0c02a", "#e4e2da", "#c8502c"][i % 3])
    else:
        for j, (x, y, r) in enumerate(((-.36, .05, .27), (.26, .14, .30), (.05, -.38, .22))):
            for i in range(4):
                a = np.linspace(0, TAU, 30, endpoint=False)
                q = r * (1 - .04 * (i % 2)) + .012 * np.sin(a * 3 + i)
                k.tube(np.column_stack([x + q * np.cos(a) + k.u(-.012, .012), y + q * np.sin(a), .014 + .022 * i + .004 * np.sin(a * 5 + j)]), .012, CORD if j != 1 else AMBER, 6, closed=True, up=(0, 0, 1), simplify=False)
        with k.at(.62, -.32, 0, rz=-18):
            k.box((0, 0, .15), (.42, .30, .30), Mat("paint", "#3a3c3e", .5, wear=.5, dirt=.5), .015), k.tube(fillet([(-.16, 0, .30), (-.16, 0, .37), (.16, 0, .37), (.16, 0, .30)], .03), .011, STEEL, 7)
            for i in range(6):
                with k.at(-.13 + .13 * (i % 3), -.150, .10 + .11 * (i // 3), rx=90):
                    k.lathe(fillet([(0, 0), (.036, 0), (.036, .018), (0, .02)], .004), Mat("plastic", ["#c8281e", "#2a2c2e", "#2f5f8a"][i % 3], .5), 14)
        rope(k, [(.55, -.48, .14), (.40, -.60, .02), (.0, -.66, .014), (-.30, -.45, .014), (-.45, -.20, .03)], .011, CORD, 6, 6)


@kind("cable_ramp", 4, {}, "film", scale=(1, 1), budget=5200, coarse=420)
def cable_ramp(k):
    """a sill of rubber with yellow lids over cables that cross the walk; two to four pieces of .9 m along x, the cables come out at both ends"""
    n, m = k.n, k.each([2, 3, 4, 2])
    W, c = .50, "#d8b01e" if k.n != 3 else "#c8501e"
    prof = np.array([(-W / 2, 0), (W / 2, 0), (W / 2, .008), (.15, .052), (-.15, .052), (-W / 2, .008)])
    lid = Mat("plastic", c, .5, wear=.7, dirt=.65)
    for i in range(m):
        x = (i - (m - 1) / 2) * .91
        k.loft([np.column_stack([np.full(6, x + s * .45), prof]) for s in (-1, 1)], Mat("rubber", "#1c1c1d", .85, wear=.2, dirt=.7), (True, True), sharp=30), k.box((x, 0, .056), (.88, .27, .012), lid, .003)
        for j in range(9 if not k.lod else 0):
            for y in (-.085, 0, .085):
                k.box((x - .39 + j * .0975, y, .0635), (.05, .012, .004), lid.but(tint=lid.tint * .7), .001, detail=True)
    L = m * .455
    for j, y in enumerate((-.09, .0, .09)[:3 if n != 3 else 2]):
        for s in (-1, 1):
            rope(k, [(s * (L - .02), y, .026), (s * (L + .12), y * 1.3, .014), (s * (L + .42), y * 3 + .1 * math.sin(j * 2 + s), .014), (s * (L + .80), y * 4 + .2 * math.sin(j + s), .014)], .012, CORD if j != 1 else AMBER, 5, 6)


# ------------------------------------------------------------------ large gear on wheels
def tow(k, L, W, z, m, r=.31, x0=0.0, tongue=1.0):
    """the under side of something towed: axle, wheels under mudguards, a drawbar towards -x with a jack, lamps and a blank plate at the back"""
    for s in (-1, 1):
        road_wheel(k, (x0, s * (W / 2 + .10), r), r, .19, "#c9c9c5", "y", 5, side=s)
        t = np.linspace(0, math.pi, 9)
        qx, qz = x0 - (r + .06) * np.cos(t), r + (r + .06) * np.sin(t)
        k.grid(lambda u, v, s=s: np.column_stack([np.interp(u, np.linspace(0, 1, 9), qx), s * (W / 2 + .01 + .21 * v), np.interp(u, np.linspace(0, 1, 9), qz)]), 10, 1, m, thick=.004)
        k.beam((-L / 2, s * W * .36, z), (-L / 2 - tongue, 0, z), .09, .06, BLACK, (0, 0, 1), .004), k.box((0, s * W * .36, z), (L, .06, .09), BLACK, .004)
        lamp(k, (L / 2 + .012, s * W * .42, z + .06), (.12, .07), "#a8181c")
    k.box((x0, 0, r), (.07, W, .07), BLACK, .004)
    x = -L / 2 - tongue
    k.lathe(fillet([(0, -.03), (.04, -.03), (.045, .05), (0, .06)], .01), STEEL, 12, c=(x, 0, z)), k.tube([(x + .28, .09, .05), (x + .28, .09, z + .42)], .024, STEEL, 9), k.lathe([(0, 0), (.07, 0), (.07, .02), (.03, .05), (0, .05)], STEEL, 14, c=(x + .28, .09, 0)), k.tube([(x + .28, .09, z + .40), (x + .28, .24, z + .40)], .008, BLACK, 6)
    for s in (-1, 1):
        rope(k, [(-L / 2 - .3, s * .12, z - .02), (-L / 2 - tongue * .7, s * .08, z - .20), (x + .05, s * .03, z - .02)], .005, STEEL, 5, 5)
    k.box((L / 2 + .012, 0, z), (.01, .30, .15), Mat("paint", "#dfe2e0", .4, wear=.2, dirt=.5), .001)


@kind("tow_compressor", 4, {}, "site", scale=(1, 1), budget=9000, coarse=900)
def tow_compressor(k):
    """a compressor under a hood on one axle, its hose out"""
    n = k.n
    c = Mat("paint", k.each(["#d8a01c", "#c8502c", "#e4e1d8", "#4a7a5a"]), .4, .05, wear=.4, dirt=.55, fade=.2)
    L, W, z = 1.9, 1.05, .50
    tow(k, L, W, z, BLACK, .31, x0=.12, tongue=.95)
    p = fillet([(-L / 2, z + .06), (L / 2, z + .06), (L / 2, z + .62), (L / 2 - .22, z + .90), (-L / 2 + .30, z + .90), (-L / 2, z + .62)], [.03, .03, .10, .12, .12, .10], 3, closed=True)
    k.loft([np.column_stack([p[:, 0], np.full(len(p), y), p[:, 1]]) for y in (W / 2, -W / 2)], c, (True, True), sharp=40)
    for s in (-1, 1):
        k.box((0, s * (W / 2 + .003), z + .50), (L * .96, .008, .012), BLACK, .001)
        for j in range(9 if not k.lod else 0):
            k.box((.52, s * (W / 2 + .006), z + .16 + j * .036), (.46, .014, .016), BLACK, .001, detail=j % 2 == 1)
        for x in (-.62, .0):
            k.box((x, s * (W / 2 + .010), z + .50), (.10, .018, .03), STEEL, .004)
        with k.at(-.22, s * (W / 2 + .004), z + .28, rz=0 if s < 0 else 180):
            words(k, k.each(["BAY AIR 185", "RENT ME", "185 CFM", "TIDEWATER"]), "ArchivoBlack", .11, "#1c1d1f" if n != 3 else "#eeeae0", 0, 0, 0, .74, deep=.001)
    k.lathe(fillet([(.035, 0), (.045, 0), (.045, .16), (.035, .16)], .004), Mat("rust", "#6a5a4c", .7, .5), 14, c=(.55, .20, z + .90)), k.tube(fillet([(-.35, 0, z + .89), (-.35, 0, z + .98), (.05, 0, z + .98), (.05, 0, z + .89)], .03), .014, BLACK, 7)
    if n != 2:
        red = Mat("rubber", k.each(["#c8281e", "#d8a01c", "#1c1c1e", "#2f5f8a"]), .6, wear=.2, dirt=.55)
        q = [(L / 2 + .01, -.25, z + .12), (L / 2 + .22, -.27, .30), (L / 2 + .36, -.45, .02), (L / 2 + .25, -.95, .02), (.45, -1.10, .02), (.15, -.85, .02), (.42, -.75, .022), (.62, -.98, .035), (.2, -1.28, .02), (-.5, -1.12, .02)]
        rope(k, q, .017, red, 6, 7), k.tube([(-.80, -1.14, .045), (-.50, -1.11, .045)], .022, YELLOW, 9)


@kind("reel_trailer", 4, {}, "site", scale=(1, 1), budget=9500, coarse=900)
def reel_trailer(k):
    """a drum of cable on a trailer of its own: orange tube, black cable, a drum of wood with letters, one almost empty"""
    n = k.n
    fr = Mat("paint", k.each(["#d8501e", "#e4e1d8", "#d8a01c", "#4a4e52"]), .45, wear=.5, dirt=.55)
    L, W, z, R = 2.0, 1.12, .52, k.each([.86, .92, .98, .80])
    tow(k, L, W, z, fr, .33, x0=.10, tongue=1.05)
    Z, w = R + .30, .43
    for s in (-1, 1):
        for x in (-.62, .82):
            k.beam((x, s * W * .47, z), (.10, s * W * .47, Z), .07, .07, fr, (0, 1, 0), .004)
        k.box((.10, s * W * .47, Z), (.16, .10, .16), BLACK, .008)
    cab = Mat("rubber" if n in (1, 2) else "plastic", k.each(["#d8641c", "#1b1b1c", "#1b1b1c", "#d8641c"]), .5, wear=.1, dirt=.35)
    with k.at(.10, 0, Z, rx=90):
        wood = Mat("wood", "#b8925c", .85, wear=.3, dirt=.45) if n != 3 else Mat("paint", "#4a7a5a", .5, wear=.5, dirt=.5)
        core = R * k.each([.84, .80, .86, .46])
        for s in (-1, 1):
            k.lathe(fillet([(.05, s * w - .03), (R, s * w - .03), (R, s * w + .03), (.05, s * w + .03)], .004), wood, 44, least=18)
            for i in range(8 if not k.lod else 0):
                a = i * TAU / 8
                k.lathe([(0, 0), (.018, 0), (.014, .02), (0, .022)] if s > 0 else [(0, -.022), (.014, -.02), (.018, 0), (0, 0)], STEEL, 8, c=(R * .42 * math.cos(a), R * .42 * math.sin(a), s * (w + .03)), detail=True)
        k.lathe([(core * .94, -w), (core * .94, w)], cab, 40, least=18)
        if not k.lod:                                                                      # windings
            t = np.linspace(0, 11 * TAU, 11 * 26)
            k.tube(np.column_stack([core * np.cos(t), core * np.sin(t), -w + .06 + (2 * w - .12) * t / t[-1]]), (2 * w - .10) / 24, cab, 6, simplify=False)
        k.tube([(0, 0, -W * .5), (0, 0, W * .5)], .034, STEEL, 10)
    for s in (-1, 1) if n in (1, 2) else ():
        with k.at(.10, 0, Z, rz=0 if s < 0 else 180):
            words(k, ("NORTH BEAM CABLE", "2 IN. CONDUIT")[n - 1], "ArchivoBlack", .085, "#3a2c1c", 0, -.462, R * .55, R * 1.1, deep=.0008)
    rope(k, [(.10 + core * .7, .1, Z + core * .7), (.10 + R + .10, .12, Z - .1), (1.55, .15, .35), (1.95, .10, .03), (2.5, .0, .026)], .026, cab, 6, 7)


@kind("wood_chipper", 3, {}, "site", scale=(1, 1), budget=11000, coarse=1100)
def wood_chipper(k):
    """what a tree crew tows: a feed tray towards +x, the drum in its housing, a chute that throws forwards; boughs wait behind it, chips lie about"""
    from recipes_flora import fol
    n = k.n
    c = Mat("paint", k.each(["#d8a01c", "#c8401c", "#5a8a3c"]), .42, .05, wear=.5, dirt=.55, fade=.15)
    L, W, z = 2.2, 1.05, .56
    tow(k, L, W, z, BLACK, .34, x0=.05, tongue=1.0)
    k.box((.12, 0, z + .42), (.95, .78, .72), c, .04), k.box((-.62, -.05, z + .36), (.62, .70, .56), c.but(tint=c.tint * .92), .03)
    for s in (-1, 1):
        for j in range(8 if not k.lod else 0):
            k.box((-.62, s * .35 - .05, z + .18 + j * .042), (.44, .014, .018), BLACK, .001, detail=j % 2 == 1)
        with k.at(.12, s * .392, z + .52, rz=0 if s < 0 else 180):
            words(k, k.each(["TIMBER FOX", "OAKJAW 12", "GREENLINE"]), "ArchivoBlack", .10, "#1c1d1f" if n != 2 else "#eeeae0", 0, 0, 0, .74, deep=.001)
    a, b = rrect(.62, .52, .03, 3), rrect(1.40, .95, .05, 3)
    f = lambda q, x, zz, s=1.0: np.column_stack([np.full(len(q), x), q[:, 0] * s, q[:, 1] * s + zz])  # noqa: E731
    k.loft([f(a, .58, z + .34), f(b, 1.42, z + .42)], c.but(tint=c.tint * .9), (False, False), sharp=60), k.loft([f(b, 1.42, z + .42, .98), f(a, .58, z + .34, .95)], BLACK, (False, True), sharp=60)
    k.grid(lambda u, v: np.column_stack([1.42 + .62 * v, (u - .5) * 1.38, z - .05 + .02 * v]), 2, 1, c, thick=.006), k.tube(fillet([(1.44, -.72, z + .86), (1.70, -.74, z + .70), (1.70, .74, z + .70), (1.44, .72, z + .86)], .06), .018, Mat("paint", "#c8281e", .5, wear=.4), 7)
    ch = spline([(.10, 0, z + .75), (.06, 0, z + 1.15), (-.12, 0, z + 1.50), (-.55, 0, z + 1.66), (-.90, 0, z + 1.58)], 4)
    q = rrect(.26, .30, .02, 2)
    T = np.gradient(ch, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    pipe = [p + np.outer(q[:, 0], (0, 1, 0)) + np.outer(q[:, 1], np.cross(t, (0, 1, 0))) for p, t in zip(ch, T)]
    k.loft(pipe, c, (False, False), sharp=40), k.loft([p + (r - p) * .94 for p, r in zip(ch[::-1], pipe[::-1])], BLACK, (False, True), sharp=40)
    g = np.random.default_rng(n)
    wd = Mat("wood_grey", "#7a6a54", .95, wear=0, dirt=.3, var=.2)
    for i in range(11 if not k.lod else 6):
        y, zz, h = g.uniform(-.55, .55), .06 + .16 * g.random() * (i % 3), g.uniform(1.0, 2.0)
        p, r = np.array([2.25 + g.uniform(0, .3), y, zz]), g.uniform(.018, .055)
        k.tube([p, p + [h * .5, g.uniform(-.1, .1), .06], p + [h, g.uniform(-.25, .25), g.uniform(.0, .25)]], [r, r * .85, r * .6], wd, 8)
        with k.at(*(p - [.002, 0, 0]), ry=-90):
            k.lathe([(r * .97, 0), (0, .001)][::-1], Mat("wood", "#cfa874", .8, wear=0, dirt=.1), 10, detail=True)
    m = 260
    fol(k, np.column_stack([g.uniform(2.6, 4.2, m), g.normal(0, .42, m), g.uniform(.04, .50, m)]), np.column_stack([g.uniform(.2, 1.4, m), g.normal(0, .8, m), g.normal(.1, .6, m)]), .11, .30, ("#4f6a34", "#5d7a3c", "#3f5a2c", "#7a8a4a"), seed=60 + n, share=.35)
    m = 420 if not k.lod else 60
    a, r = g.uniform(0, TAU, m), .9 * np.sqrt(g.random(m))
    rods(k, np.column_stack([-1.0 + 2.0 * r * np.cos(a), .75 + r * .5 * np.sin(a)]), .035, g.uniform(0, TAU, m), .012, lin("#c8a26a"), seed=9 + n)


# ------------------------------------------------------------------ what stands there for years
@kind("grease_bin", 4, {"alley": 2.5}, "trash", scale=(1, 1), budget=6500, coarse=520)
def grease_bin(k):
    """the tank for old frying oil behind a restaurant, greasy down its front"""
    n = k.n
    c = Mat("paint" if n != 1 else "plastic", k.each(["#33373a", "#4a4e4a", "#7a2a22", "#4a6a4a"]), .45, wear=.55, dirt=.85, fade=.15)
    W, D, H = k.each([(1.05, .80, .92), (.62, .62, .95), (1.35, .85, 1.02), (.95, .70, .80)])
    if n == 1:
        k.lathe(fillet([(0, .05), (.28, .05), (.30, .10), (.30, .88), (.27, .93), (0, .95)], .02), c, 30)
        for zz in (.32, .62):
            k.lathe([(.30, zz - .02), (.312, zz), (.30, zz + .02)], c, 30)
        k.lathe(fillet([(0, .94), (.16, .94), (.16, .98), (0, .985)], .008), BLACK, 20), k.box((0, 0, .035), (.60, .60, .03), GALV, .004)
    else:
        q = [rrect(W * .94, D * .90, .05, 4), rrect(W, D, .06, 4)]
        at = lambda q, zz: np.column_stack([q, np.full(len(q), zz)])  # noqa: E731
        k.loft([at(q[0], .14), at(q[1], H * .72), at(q[1], H)], c, (True, True), sharp=50)
        for zz in (H * .72, H * .97):
            r = rrect(W + .03, D + .03, .06, 4)
            k.loft([at(r, zz - .02), at(r, zz + .02)], c, (True, True), sharp=50)
        with k.at(-W * .02, D * .25, H + .02, rx=-7):
            for x, w, s in ((-W * .22, W * .46, .8), (W * .26, W * .44, .85)):
                k.box((x, -D * .28, .012), (w, D * .58, .018), c.but(tint=c.tint * s), .004), k.tube(fillet([(x - .07, -D * .52, .02), (x - .07, -D * .52, .06), (x + .07, -D * .52, .06), (x + .07, -D * .52, .02)], .01), .006, STEEL, 6)
        for sx in (-1, 1):
            for sy in (-1, 1):
                caster(k, sx * W * .40, sy * D * .36, .13, .055, k.u(-60, 60))
            k.tube(fillet([(sx * W / 2, -.12, H * .84), (sx * (W / 2 + .06), -.12, H * .84), (sx * (W / 2 + .06), .12, H * .84), (sx * W / 2, .12, H * .84)], .02), .012, c, 7)
        k.lathe(fillet([(0, 0), (.05, 0), (.05, .05), (0, .055)], .006), STEEL, 14, c=(W * .30, D * .30, H + .02))
    y, ink = (-D / 2 - .0015, "#1c1c1c") if n != 1 else (-.301, "#e4c02a")
    if n != 1:
        k.box((0, y - .001, H * .50), (min(W * .66, .62), .002, .27), Mat("film", "#e4c02a", .4, wear=.5, dirt=.6), 0)
    words(k, "USED COOKING", "ArchivoBlack", .052, ink, 0, y - .003 - .012 * (n == 1), H * .54, .52 if n != 1 else .22, deep=.0006), words(k, "OIL ONLY", "ArchivoBlack", .064, ink, 0, y - .003 - .012 * (n == 1), H * .44, .40 if n != 1 else .20, deep=.0006)
    g = np.random.default_rng(n + 2)                                                       # what ran down
    for i in range(7):
        x, h = g.uniform(-W * .4, W * .4) if n != 1 else g.uniform(-.10, .10), g.uniform(.12, .55) * H
        k.grid(lambda u, v, x=x, h=h: np.column_stack([x + (u - .5) * (.045 - .025 * v) + .006 * np.sin(v * 7), np.full(len(u), y - .0045), H * .95 - h * v]), 1, 5, Mat("grime", "#3a2a14", .25, wear=0, dirt=0), solid=False)


@kind("bike_lockers", 3, {}, "transit", scale=(1, 1), budget=6000, coarse=420)
def bike_lockers(k):
    """lockers for bicycles, two, three or five side by side: boxes of steel with a door at the front (-y)"""
    n, m = k.n, k.each([2, 3, 5])
    c = Mat("paint", k.each(["#8a9296", "#3f6a5a", "#c8c2b0"]), .45, .05, wear=.4, dirt=.6, fade=.25)
    ink = "#eeeae0" if n == 1 else "#23272a"
    W, D, H = .86, 2.0, 1.26
    for i in range(m):
        x = (i - (m - 1) / 2) * W
        k.box((x, 0, .06 + H / 2), (W - .008, D, H), c.but(tint=c.tint * k.u(.94, 1.05)), .012), k.box((x, -D / 2 - .008, .06 + H / 2), (W - .07, .016, H - .10), c.but(tint=c.tint * k.u(.88, .98)), .006)
        for zz in (.35, H - .15):
            k.box((x - W / 2 + .05, -D / 2 - .020, zz), (.03, .014, .09), STEEL, .003)
        h = x + W / 2 - .10
        k.box((h, -D / 2 - .022, H * .60), (.05, .016, .15), BLACK, .004), k.tube(fillet([(h, -D / 2 - .03, H * .64), (h, -D / 2 - .065, H * .64), (h, -D / 2 - .065, H * .54)], .01), .007, STEEL, 6)
        words(k, f"{i + 1 + 4 * n:02d}", "ArchivoBlack", .09, ink, x - .10, -D / 2 - .0175, H * .90, .16, deep=.0008)
        for j in range(5 if not k.lod else 0):
            k.box((x, -D / 2 - .017, .22 + j * .030), (W * .5, .003, .010), BLACK, 0, detail=True)
    k.box((0, .02, .03), (m * W - .06, D - .06, .06), Mat("concrete", "#8f8b82", .95, dirt=.6), .004)
    r = np.array([(-m * W / 2 - .02, -D / 2 - .05), (m * W / 2 + .02, -D / 2 - .05), (m * W / 2 + .02, D / 2 + .02), (-m * W / 2 - .02, D / 2 + .02)])
    k.loft([np.column_stack([r, np.array([0, 0, .03, .03]) + H + a]) for a in (.055, .085)], c.but(tint=c.tint * .8), (True, True), sharp=30)
    with k.at(-m * W * .5 + .002, .1, .75, rz=-90):
        words(k, "BIKES", "ArchivoBlack", .16, ink, 0, -.0005, 0, .80, deep=.001)


@kind("ballot_box", 2, {}, "civic", scale=(1, 1), budget=4500, coarse=420)
def ballot_box(k):
    """the steel box for ballots, bolted down on the walk"""
    n = k.n
    c, t = Mat("paint", k.each(["#e6e2d6", "#a8261e"]), .4, .05, wear=.3, dirt=.45, fade=.15), k.each(["#23407e", "#f0ece0"])
    W, D, H = .66, .60, 1.16
    p = fillet([(-D / 2, .10), (D / 2, .10), (D / 2, H + .10), (-D / 2 + .16, H + .10), (-D / 2, H - .06)], [.01, .01, .03, .06, .06], 2, closed=True)
    k.loft([np.column_stack([np.full(len(p), x), p[:, 0], p[:, 1]]) for x in (-W / 2, W / 2)], c, (True, True), sharp=40)
    k.box((0, 0, .05), (W * .82, D * .82, .10), BLACK, .006), k.box((0, 0, .008), (W + .08, D + .08, .016), STEEL, .003)
    k.box((0, -D / 2 - .012, H - .16), (.40, .03, .07), STEEL, .008), k.box((0, -D / 2 - .028, H - .16), (.30, .004, .012), BLACK, 0)
    for s, z, h, w in (("OFFICIAL", .80, .060, .44), ("BALLOT", .69, .095, .54), ("DROP BOX", .57, .080, .54)):
        words(k, s, "ArchivoBlack", h, t, 0, -D / 2 - .0012, z, w, deep=.0008)
    k.box((0, -D / 2 - .0012, .42), (W * .90, .002, .05), Mat("paint", "#b8282c" if n == 0 else "#e6e2d6", .4), 0)
    for s in (-1, 1):
        with k.at(s * W / 2, 0, .72, rz=90 * s):
            words(k, "VOTE", "ArchivoBlack", .13, t, 0, -.0012, 0, .46, deep=.0008), words(k, "VOTA", "ArchivoBlack", .07, t, 0, -.0012, -.16, .30, deep=.0008)
    k.box((W * .30, D / 2 + .008, .60), (.06, .016, .10), STEEL, .004)


@kind("gutter_ramp", 6, {}, "road", scale=(1, 1), budget=2600, coarse=220)
def gutter_ramp(k):
    """what people lay in the gutter so that the car doesn't scrape: a plank on a batten, checker plate, rubber wedges, a beam cut slanting, concrete by hand, two short boards. 2.6 m along x; the back edge (y = 0) lies against the kerb, .09 high"""
    k.centre = False
    n = k.n
    g = np.random.default_rng(n)
    wd = Mat("wood_grey", "#8a7a66", .95, wear=.4, dirt=.7, var=.15)
    if n == 0:
        with k.at(0, -.15, .045, rx=12):
            k.box((0, 0, 0), (2.44, .28, .036), wd, .004, (8, 1, 1), grain=0)
        k.box((0, -.04, .035), (2.40, .05, .07), wd, .004, grain=0)
    elif n == 1:
        st = Mat("steel", "#8a8d8e", .45, wear=.4, dirt=.7)
        q = np.array([(-.34, .002), (-.33, .010), (-.05, .088), (.0, .090), (.0, .082), (-.05, .080)])
        k.loft([np.column_stack([np.full(len(q), x), q]) for x in np.linspace(-1.22, 1.22, 3)], st, (True, True), sharp=30)
        for i in range(26 if not k.lod else 0):
            for j in range(5):
                with k.at(-1.17 + i * .094 + .047 * (j % 2), -.29 + j * .055, .0220 + j * .0153, rx=15.5):
                    k.box((0, 0, 0), (.032, .008, .004), st, .001, detail=True, rot=0)
    elif n == 2:
        q = np.array([(-.30, .002), (-.30, .010), (-.04, .092), (.0, .092), (.0, .002)])
        for i in range(4):
            x = (i - 1.5) * .62
            k.loft([np.column_stack([np.full(5, x + s * .302), q]) for s in (1, -1)], Mat("rubber", "#1c1c1d", .9, wear=.3, dirt=.75), (True, True), sharp=30)
            for s in (-1, 1):
                with k.at(x + s * .16, -.17, .0525, rx=17.5):
                    k.box((0, 0, 0), (.13, .05, .003), Mat("film", "#d8b01e", .4, wear=.6, dirt=.6), 0)
    elif n == 3:
        q = np.array([(-.14, .0), (-.14, .012), (-.02, .088), (.0, .088), (.0, .0)])
        for a, b in ((-1.30, -.02), (.02, 1.28)):
            k.loft([np.column_stack([np.full(5, x), q + g.normal(0, .001, q.shape)]) for x in np.linspace(b, a, 4)], wd.but(tint=wd.tint * g.uniform(.8, 1.1)), (True, True), sharp=30, grain=0)
    elif n == 4:
        def f(u, v):
            x = (u - .5) * 2.7
            e = np.clip(np.minimum(u, 1 - u) * 14, 0, 1) ** .7
            P = np.column_stack([x, -v * (.34 + .05 * np.sin(x * 4) + .03 * np.sin(x * 11)) * (.6 + .4 * e), .092 * (1 - v) ** .85 * e + .002])
            P[:, 2] += (vnoise(P, .10, 3, 2) - .5) * .014 * np.sin(np.clip(v, 0, 1) * math.pi)
            return P
        k.grid(f, 40, 8, Mat("concrete", "#9a958a", .95, wear=.3, dirt=.7))
    else:
        for x in (-.72, .74):
            with k.at(x, -.15, .046, rx=13, rz=g.uniform(-3, 3)):
                k.box((0, 0, 0), (.62, .30, .032), wd.but(tint=wd.tint * g.uniform(.8, 1.2)), .004, grain=0)
            k.box((x, -.035, .032), (.60, .04, .064), wd, .003, grain=0)


# ------------------------------------------------------------------ at homes
def hang(k, a, b, drop, m, seed=0, back=None, ripple=.012, n=14, tint=None):
    """cloth over a bar from a to b: it falls drop on the front and `back` behind"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    e = np.array([d[1], -d[0], 0])
    back = drop * .8 if back is None else back

    def f(u, v):
        s = v * (drop + back) - back
        fall = np.maximum(np.abs(s) - .012, 0)
        w = ripple * np.sin(u * 13 + seed) * np.clip(fall / .2, 0, 1) + ripple * .6 * np.sin(u * 29 + seed * 2.1) * np.clip(fall / .3, 0, 1)
        z = .008 - fall - .012 * vnoise(np.column_stack([u * 3, v, 0 * u + seed]), .5, 3)
        return a + np.outer(u, b - a) + np.outer(np.sign(s) * .012 * np.clip(np.abs(s) / .012, 0, 1) + w, e) + np.column_stack([0 * u, 0 * u, z])
    k.grid(f, n if not k.lod else 6, 12 if not k.lod else 4, m, thick=.003, tint=tint)


@kind("clothes_airer", 5, {"balcony": 2, "yard": 1.5, "fire_escape": .6}, "home", scale=(1, 1), budget=7000, coarse=700)
def clothes_airer(k):
    """a folding rack with washing: towels, shirts, the same on wood, sheets, swimming things with a striped towel"""
    n = k.n
    m = Mat("steel", "#dcdedd", .35, wear=.2, dirt=.25) if n != 2 else Mat("wood", "#cda874", .8, wear=.2, dirt=.25)
    W, D, H = 1.05, .55, 1.0
    for s in (-1, 1):
        k.tube([(s * W / 2, -D / 2, 0), (s * W / 2, D / 2, H - .02)], .009, m, 7), k.tube([(s * W / 2 * .97, D / 2, 0), (s * W / 2 * .97, -D / 2, H - .02)], .009, m, 7), k.tube([(s * W / 2, -D / 2, H - .02), (s * W / 2, D / 2, H - .02)], .008, m, 7)
        for y in (-D / 2, D / 2):
            k.tube([(s * W / 2, y, H - .02), (s * (W / 2 + .30), y * .9, H + .14)], .008, m, 7)
        k.tube([(s * (W / 2 + .30), -D / 2 * .9, H + .14), (s * (W / 2 + .30), D / 2 * .9, H + .14)], .008, m, 7)
    for y in np.linspace(-D / 2, D / 2, 7 if not k.lod else 3):
        k.tube([(-W / 2, y, H - .02), (W / 2, y, H - .02)], .0055, m, 5)
    for y in (-D / 2, D / 2):
        k.tube([(-W / 2, y, .01), (W / 2, y, .01)], .008, m, 6)
    cols = k.each([["#cfd8dc", "#8fb0c0", "#e6dcc8", "#c88a7a"], ["#e8e4da", "#37507a", "#8f2f33", "#a8a49b"], ["#e6d8b0", "#7d8a5f", "#d9a441", "#e8e3d8"], ["#e6e8e8", "#dfe6ea", "#e8e4da", "#d8dfe4"], ["#1f3a5a", "#c8342c", "#e8b52a", "#e9e6de"]])
    fl = lambda c: Mat("fleece" if n in (0, 2) else "canvas", c, .95, wear=0, dirt=.1)  # noqa: E731
    g = np.random.default_rng(n)
    z = H - .015
    if n in (0, 3):
        for i, y in enumerate((-D / 2, -D / 6, D / 6, D / 2)):
            a = -W / 2 + .03 + .42 * (i % 2) * (n == 0)
            hang(k, (a, y, z), (a + (.52 if n == 0 else .98), y, z), g.uniform(.45, .62) if n == 0 else .72, fl(cols[i % 4]), i, ripple=.010 if n == 0 else .018)
    elif n in (1, 2):
        for i, y in enumerate((-D / 2, 0, D / 2)):                                         # shirts by the hem: their sleeves hang down beside them
            x = -.24 + .46 * (i % 2)
            hang(k, (x - .23, y, z), (x + .23, y, z), .60, fl(cols[i]), i, .05)
            for s in (-1, 1):
                k.grid(lambda u, v, s=s, y=y, x=x: np.column_stack([x + s * (.21 + .07 * v) + (u - .5) * .13, y + .018 * np.sin(v * 5 + s), H - .42 - .30 * v]), 2, 6, fl(cols[i]), thick=.012)
        for i in range(7):
            x = -.44 + i * .145
            hang(k, (x - .04, -D / 6, z), (x + .04, -D / 6, z), g.uniform(.16, .24), fl(cols[(i // 2) % 4]), i, .10, .004, 4)
    else:
        for i, y in enumerate((-D / 2, D / 6)):
            hang(k, (-.42 + .5 * i, y, z), (.14 + .3 * i, y, z), .50 if i == 0 else .34, fl(cols[i]), i)
        hang(k, (-.10, D / 2, z), (.44, D / 2, z), .66, fl(cols[2]), 5, tint=lambda u, v: np.where((v * 9).astype(int)[:, None] % 2 == 0, lin(cols[2]), lin(cols[3])))


@kind("moving_pads", 4, {}, "home", scale=(1, 1), budget=8000, coarse=800)
def moving_pads(k):
    """moving day: a pile of quilted pads on a board with wheels, a chest under a pad and two belts, cartons with a tall one for clothes, a sofa on end with a pad and belts round its middle"""
    n = k.n
    quilt = lambda c: Mat("quilt", c, .95, wear=0, dirt=.35)  # noqa: E731
    strap = Mat("canvas", "#c8641c", .8, wear=0, dirt=.3)

    def board(w=.76, d=.46):
        for s in (-1, 1):
            k.box((0, s * d * .42, .125), (w, .09, .028), Mat("wood", "#b8925c", .8, wear=.4, dirt=.4), .003, grain=0), k.box((s * w * .44, 0, .125), (.08, d, .028), Mat("canvas", "#4a4e52", .95, dirt=.4), .004)
            for t in (-1, 1):
                caster(k, s * w * .42, t * d * .40, .112, .042, k.u(-80, 80))
        return .14

    def box(x, y, z, rz, w, d, h, text, size, ink, shade=1.0):
        with k.at(x, y, z, rz=rz):
            carton(k, w, d, h, KRAFT.but(tint=KRAFT.tint * shade)), words(k, text, "PermanentMarker", size, ink, 0, -d / 2 - .004, h * .66, w * .78, deep=.0005)
    if n == 0:
        z = board()
        for i in range(11):
            with k.at(k.u(-.03, .03), k.u(-.02, .02), z + .034, rz=k.u(-4, 4)):
                k.pillow((0, 0, 0), (.68, .50, .070), quilt(["#2f4a78", "#3a5a86", "#6a6e72", "#2f4a78"][i % 4]), .032, (8, 6, 1), puff=.006, noise=.012)
            z += .062
        for s in (-1, 1):
            belt(k, [(.20 * s, -.268, .13), (.20 * s, -.272, z - .02), (.20 * s, -.22, z + .016), (.20 * s, .22, z + .016), (.20 * s, .272, z - .02), (.20 * s, .268, .13)], strap)
    elif n == 1:
        z = board(.84, .46)
        k.box((0, 0, z + .46), (.92, .46, .90), Mat("wood_finish", "#6a4226", .5, wear=.3, dirt=.2), .01)

        def f(u, v):
            q = around(u, 1.0, .54)
            return np.column_stack([q * (1 + .04 * np.sin(u * 60) * v)[:, None], z + .945 - (.60 + .05 * np.sin(u * 19)) * v])
        k.grid(f, 72, 6, quilt("#2f4a78"), closed_u=True, thick=.012), k.pillow((0, 0, z + .945), (1.02, .56, .04), quilt("#2f4a78"), .02, (8, 5, 1), noise=.012)
        for zz in (z + .52, z + .80):
            q = rrect(1.06, .60, .05, 3)
            k.tube(np.column_stack([q, np.full(len(q), zz)]), .022, strap, 4, closed=True, flat=.12, up=(0, 0, 1), simplify=False)
    elif n == 2:
        box(-.36, 0, 0, 4, .52, .52, 1.18, "BEDROOM coats", .055, "#1b1b1b"), box(.32, .02, 0, -7, .46, .40, .38, "KITCHEN fragile!", .040, "#b0201c", 1.1), box(.34, 0, .39, 5, .42, .36, .30, "BOOKS sorry", .040, "#1b1b1b", .9)
        k.pillow((.34, 0, .73), (.40, .34, .08), quilt("#6a6e72"), .035, (6, 5, 1), noise=.02)
    else:
        z = board(.80, .60)
        so, leg = Mat("canvas", "#5c4636", .95, wear=0, dirt=.2), Mat("wood", "#4a3222", .6, wear=.3, dirt=.2)
        with k.at(0, 0, z):      # a sofa on end: x is its up, z its length; its seat looks to -y
            L, A = 1.84, .19
            for zz in (A / 2, L - A / 2):
                k.pillow((-.06, 0, zz), (.60, .84, A), so, .06, (6, 7, 2), puff=.006)
            k.pillow((.02, .31, L / 2), (.78, .22, L - 2 * A - .01), so, .06, (6, 2, 12), puff=.004), k.box((-.22, -.03, L / 2), (.28, .74, L - 2 * A - .01), so, .02)
            for s in (-1, 1):
                k.pillow((.005, -.10, L / 2 + s * (L - 2 * A) / 4), (.17, .64, (L - 2 * A) / 2 - .012), so.but(tint=so.tint * 1.06), .055, (3, 7, 7), puff=.014, noise=.008), k.pillow((.25, .13, L / 2 + s * (L - 2 * A) / 4), (.34, .20, (L - 2 * A) / 2 - .012), so.but(tint=so.tint * 1.06), .06, (4, 3, 7), puff=.016, noise=.01)
                for t in (-1, 1):
                    with k.at(-.355, t * .34, L / 2 + s * (L / 2 - .09), ry=-90):
                        k.lathe([(.026, 0), (.016, .11), (0, .11)], leg, 10)

            def f(u, v):
                q = around(u, .815, .875)
                return np.column_stack([q * (1 + .035 * np.sin(u * 44 + v * 2) * v + .015 * np.sin(u * 19))[:, None] + [.02, 0], 1.24 - (.62 + .07 * np.sin(u * 13)) * v])
            k.grid(f, 64, 6, quilt("#6a6e72"), closed_u=True, thick=.012)
            for zz in (.80, 1.10):
                q = rrect(.865, .925, .06, 3)
                k.tube(np.column_stack([q + [.02, 0], np.full(len(q), zz)]), .022, strap, 4, closed=True, flat=.12, up=(0, 0, 1), simplify=False)
