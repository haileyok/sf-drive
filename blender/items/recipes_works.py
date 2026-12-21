"""Large things of yards, kerbs and drives: concrete barriers, forklifts, lifts, tanks, drums, bales, gas bottles; food trucks; cars under a cover, trailers with and without a boat."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, vnoise
from itemparts import lump
from recipes_goods import words
from recipes_street import netting

BLACK = Mat("paint", "#1c1d1f", .5, .1, wear=.4, dirt=.5)
STEEL = Mat("steel", "#a9adaf", .35, wear=.2, dirt=.4)
GALV = Mat("galv", "#a3a7a8", .5, wear=.3, dirt=.45)
CHROME = Mat("steel", "#c9cccc", .15, wear=0, dirt=.2)
TYRE = Mat("rubber", "#1b1b1c", .85, wear=.3, dirt=.75)
GLASS = Mat("plastic", "#10161a", .06, wear=0, dirt=.07)      # the smoothest surface there is: what mirrors shows every wave


def road_wheel(k, c, r, w, rim="#c9c9c5", axis="y", nuts=8, dish=.35, side=0):
    """a wheel of a truck or a trailer: tyre with a tread, dished rim, nuts; side +1 / -1: only that face is worked out"""
    with k.at(*c, rx=90 if axis == "y" else 0, ry=90 if axis == "x" else 0):
        h, q = w / 2, r * .62
        if k.lod:      # a closed drum with a closed disc in it: nothing thin that the reduction could take away
            k.lathe([(0, -h * .92), (r * .95, -h), (r, -h * .7), (r, h * .7), (r * .95, h), (0, h * .92)], TYRE, 28, least=12)
            k.lathe([(0, -h * 1.03), (q, -h * 1.03), (q, h * 1.03), (0, h * 1.03)], Mat("paint", lin(rim) * .72, .45, .2, wear=0, dirt=.6), 24, least=10)
            for s in ((-1, 1) if not side else (side,)) if k.lod == 1 and r > .3 else ():      # the shade in the dish and the hub that stands out of it
                p = [(q * .50, s * h * 1.055), (q * .86, s * h * 1.055)]
                k.lathe(p if s < 0 else p[::-1], Mat("paint", lin(rim) * .30, .6, .2, wear=0, dirt=.6), 20, least=10)
                p = [(0, s * h * 1.12), (q * .24, s * h * 1.12), (q * .28, s * h * 1.05)]
                k.lathe(p if s < 0 else p[::-1], Mat("paint", lin(rim) * .85, .45, .2, wear=0, dirt=.5), 12, least=8)
            return
        k.lathe(fillet([(q, -h * .86), (r * .93, -h), (r, -h * .72), (r, h * .72), (r * .93, h), (q, h * .86)], r * .035), TYRE, 28, least=12)
        if not k.lod:
            for s in (-.33, .33):
                k.lathe([(r * 1.002, h * s - .005), (r * 1.002, h * s + .005)], Mat("rubber", "#0c0c0d", .9, wear=0, dirt=.3), 28, detail=True)
        m = Mat("paint", rim, .4, .3, wear=.35, dirt=.6)
        for s in ((-1, 1) if not side else (side,)):
            z = lambda v: s * h * v  # noqa: E731
            p = [(q + .004, z(.86)), (q - .012, z(.90)), (q - .03, z(.5)), (r * .36, z(dish)), (r * .20, z(dish)), (r * .18, z(dish + .18)), (0, z(dish + .2))]
            k.lathe(p if s < 0 else p[::-1], m, 24, least=10)
            for i in range(nuts if not k.lod else 0):
                a = i / nuts * TAU
                k.lathe([(0, 0), (.012, 0), (.010, .018), (0, .02)] if s > 0 else [(0, -.02), (.010, -.018), (.012, 0), (0, 0)], CHROME, 6, c=(r * .28 * math.cos(a), r * .28 * math.sin(a), z(dish)), detail=True, least=4)


def lamp(k, c, size, col, n=(1, 0, 0)):
    with k.at(*c, rz=math.degrees(math.atan2(n[1], n[0]))):
        k.box((0, 0, 0), (.02, size[0], size[1]), Mat("plastic", col, .2, wear=0, dirt=.3), .004)


# ------------------------------------------------------------------ on the road
@kind("k_rail", 5, {"street_work": 3, "construction": 2}, "roadwork", scale=(1, 1), budget=2600, coarse=300)
def k_rail(k):
    """a concrete barrier of 3.05 m, end to end along x: 0 grey, 1 white with scars of paint, 2 with a fence on top, 3 with a lamp and an arrow, 4 old and broken at one end"""
    L = 3.04
    c = Mat("concrete", k.each(["#a5a29a", "#cfccc2", "#a8a59d", "#b3afa4", "#98948a"]), .9, wear=.5, dirt=.7, fade=.2)
    half = [(.305, 0), (.305, .08), (.19, .335), (.105, .80), (.075, .815)]
    q = np.array(half + [(-x, z) for x, z in half[::-1]])
    n = 9 if not k.lod else 1
    chip = lump(.012, .35, 7 + k.n)

    def bad(P):
        P = chip(P)
        if k.n == 4:
            a = np.clip((P[:, 0] - L / 2 + .42) / .42, 0, 1) * np.clip((P[:, 2] - .45) / .35, 0, 1)
            P[:, 0] -= a * (.30 + .25 * vnoise(P, .1, 3, 2))
            P[:, 2] -= a * .22 * vnoise(P, .16, 5, 2)
        return P
    with k.warp(bad):
        rings = [np.column_stack([np.full(len(q), x), q * (1 if abs(x) < L / 2 - .001 else .985)]) for x in np.linspace(-L / 2, L / 2, n + 1)]
        if not k.lod:
            hole = lambda P: c.tint * (1 - .5 * (np.exp(-((P[:, 2] - .16) / .10) ** 2) * (vnoise(P * [.3, 1, 1], .2, k.n, 2) > .55))[:, None] - .25 * (vnoise(P * [1, 1, .3], .3, 9 + k.n, 2) - .5)[:, None])  # noqa: E731
            if k.n == 1:
                scar = lambda P: hole(P) * (1 - (np.abs(P[:, 2] - .5 - .12 * (vnoise(P * [1, 0, 0], .8, 4, 1) - .5)) < .05 * (vnoise(P * [1, 0, 0], .15, 8, 2) + .2))[:, None] * np.array([.55, .8, .95]))  # noqa: E731
            k.loft(rings, c, sharp=35, tint=scar if k.n == 1 else hole)
        else:
            k.loft(rings, c, sharp=35)
    dark = Mat("rust", "#2f2b27", .9, .1, wear=0, dirt=.8)
    for x in (-.85, .85):
        k.box((x, -.262, .045), (.40, .1, .09), Mat("concrete", "#1b1a18", 1, wear=0, dirt=0), 0), k.box((x, .262, .045), (.40, .1, .09), Mat("concrete", "#1b1a18", 1, wear=0, dirt=0), 0)
    for s in (-1, 1) if k.n != 4 else (-1,):      # loops and pin of the joint
        for z in (.22, .58):
            k.tube([(s * L / 2 - s * .01, -.05, z), (s * (L / 2 + .012), -.035, z), (s * (L / 2 + .012), .035, z), (s * L / 2 - s * .01, .05, z)], .009, dark, 5, detail=True)
    with k.warp(bad), k.at(k.each([.9, .8, .9, .7, .5]), -.1545, .53, rx=90 - math.degrees(math.atan(.085 / .465))):      # stencilled on the slope
        k.letters(k.each(["C-1147", "MARL BARRIER 08", "K-RAIL 22", "RENT-A-WALL", "C-0631"]), "RobotoCondensed", .075, .007, Mat("paint", "#3a3834", .8, wear=.7, dirt=.4), width=.7, detail=True)
    if k.n == 2:      # a fence on it, with a green screen tied to the lower part
        for x in (-1.2, 0, 1.2):
            k.tube([(x, 0, .8), (x, 0, 2.55)], .024, GALV, 8)
        for z in (.86, 2.52):
            k.tube([(-L / 2, 0, z), (L / 2, 0, z)], .02, GALV, 6)
        netting(k, ((-L / 2, 0, .86), (L / 2, 0, .86), (L / 2, 0, 2.52), (-L / 2, 0, 2.52)), "chainlink", Mat(label="chainlink", tint="#c6c9c7", rough=.5, metal=.6, wear=0, dirt=.3))
        k.grid(lambda u, v: ((u - .5) * L, -.035 + .02 * np.sin(u * 9 + 3 * v) * np.sin(v * math.pi), .89 + 1.62 * v), 12, 4, Mat("film", "#3f6a4e", .8, wear=0, dirt=.5, cut=False), thick=.003, solid=True)
    if k.n == 3:      # a flasher
        amber = Mat("ceramic", "#ffb340", .2, wear=0, dirt=.1, glow=True)
        k.box((0, 0, .84), (.20, .09, .06), Mat("plastic", "#e08a1c", .5, wear=.3, dirt=.5), .01)
        with k.at(0, 0, .96, rx=90):
            k.lathe(fillet([(0, -.045), (.095, -.045), (.095, .045), (0, .045)], .015), Mat("plastic", "#e08a1c", .5, wear=.3, dirt=.5), 18)
            k.lathe([(.078, .045), (.05, .053), (0, .056)], amber, 16), k.lathe([(0, -.056), (.05, -.053), (.078, -.045)], amber, 16)
    if k.n in (0, 3):
        for x in (-1.1, 0, 1.1):
            k.box((x, -.112, .74), (.09, .012, .09), Mat("plastic", "#d8d23a" if k.n == 0 else "#d8d6cc", .3, wear=.1, dirt=.3), .003, detail=True)


def plat(k, z=0.0, W=1.2, D=1.0, m=None, sheer=0.0):
    """a plain pallet under a load"""
    m = m or Mat("wood_grey", "#92866f", .92, wear=.6, dirt=.6, var=.09)
    for x in (-W / 2 + .05, 0, W / 2 - .05):
        k.box((x, 0, z + .065), (.045, D, .09), m, .003, grain=1)
    for zz, n in ((.120, 7), (.0095, 3)):
        for i in range(n):
            k.box((k.u(-.006, .006), (i / (n - 1) - .5) * (D - .09), z + zz), (W, .09, .018), m, .002, grain=0)


# ------------------------------------------------------------------ yards
@kind("oil_drums", 7, {"alley": 2, "loading_dock": 4, "construction": 2}, "yard goods", scale=(1, 1), budget=5000)
def oil_drums(k):
    """0 a blue one, 1 three on a pallet, 2 a rusty one lies beside one that stands, 3 two of blue plastic with rings, 4 burnt out, with holes, 5 a yellow one for spills, 6 four of them in a square"""
    def ribs(r=.29, h=.88):
        return fillet([(0, .012), (r - .02, .012), (r - .012, 0), (r + .004, 0), (r + .004, .02), (r, .03), (r, h * .30), (r + .010, h * .32), (r + .010, h * .34), (r, h * .36), (r, h * .64), (r + .010, h * .66), (r + .010, h * .68), (r, h * .70),
                       (r, h - .03), (r + .004, h - .02), (r + .004, h), (r - .012, h), (r - .014, h - .018), (0, h - .018)], .002, 1)

    def steel(x, y, z, c, seed, lie=None, rust=.3, name=None):
        m = Mat("paint", c, .45, .2, wear=.6, dirt=.6, fade=.15)
        sd = seed * 7 + 3
        r2 = lin("#5a3a26")
        tint = lambda P: m.tint + (r2 - m.tint) * np.clip((vnoise(P * [1, 1, .35], .16, sd, 3) - (1 - rust)) * 5, 0, 1)[:, None]  # noqa: E731
        with (k.at(x, y, z, rz=seed * 77 % 360) if lie is None else k.at(x, y, z + .295, 0, 90, 0)):
            with k.at(0, 0, 0 if lie is None else -.44), k.warp(lump(.006, .25, sd)):
                k.lathe(ribs(), m, 30 if k.n in (0, 2) else 19, tint=tint, least=12)
                for a, q in ((.4, .032), (3.6, .016)):
                    k.lathe(fillet([(0, 0), (q, 0), (q * .9, .014), (0, .014)], .002), STEEL, 10, c=(.21 * math.cos(a), .21 * math.sin(a), .862), detail=True)
        if name and lie is None:
            with k.at(x, y, z):
                k.wrap(name, .2915, .36, .56, a0=-120, a1=-60, seg=6, rough=.6, detail=True)
    if k.n == 0:
        steel(0, 0, 0, "#2a4f86", 1)
    elif k.n == 1:
        plat(k)
        for i, (x, y) in enumerate(((-.30, -.19), (.30, -.19), (0, .30 - .0))):
            steel(x, y * .95, .13, ["#2f3336", "#a8332a", "#2f3336"][i], i + 3, rust=.2)
        k.tube([(-.6, -.36, .62), (.6, -.36, .62), (.6, -.1, .62), (.14, .595, .62), (-.14, .595, .62), (-.6, -.1, .62)], .008, Mat("canvas", "#d98a1c", .8, wear=0), 4, closed=True, flat=.3, up=(0, 0, 1), simplify=False)
    elif k.n == 2:
        steel(.32, .10, 0, "#6a5a40", 5, rust=.75), steel(-.38, -.12, 0, "#7a4a2a", 9, lie=True, rust=.8)
        for s in (-1, 1):
            k.beam((-.38 + s * .30, -.02 + .2, .03), (-.38 + s * .30, -.02 - .4, .03), .09, .05, Mat("wood_grey", "#857a6a", .9, wear=.5, dirt=.7))
    elif k.n == 3:
        for i, (x, y) in enumerate(((-.31, .0), (.30, .06))):
            m = Mat("plastic", "#24569a" if i == 0 else "#2a62a8", .42, wear=.25, dirt=.5)
            k.lathe(fillet([(0, 0), (.27, 0), (.285, .05), (.29, .3), (.285, .32), (.29, .34), (.29, .62), (.285, .64), (.29, .66), (.285, .84), (.262, .88), (.262, .93), (0, .93)], .012, 2), m, 28, c=(x, y, 0), least=12)
            k.lathe(fillet([(.262, .865), (.292, .865), (.292, .905), (.262, .905)], .004), GALV, 28, c=(x, y, 0), least=12), k.box((x + .30, y, .885), (.03, .06, .03), GALV, .003, detail=True)
            k.lathe([(.032, .93), (.030, .95), (0, .95)], Mat("plastic", "#d8d6cc", .5), 12, c=(x + .15, y, 0), detail=True)
    elif k.n == 4:
        r, h, c = .29, .86, Mat("rust", "#6a4430", .9, .3, wear=.3, dirt=.5)
        soot = lin("#17130f")
        tint = lambda P: c.tint + (soot - c.tint) * np.clip((P[:, 2] / h - .35 + .5 * (vnoise(P, .2, 4, 2) - .5)) * 1.8, 0, .95)[:, None]  # noqa: E731
        with k.warp(lump(.018, .3, 5)):
            k.lathe(fillet([(0, .015), (r, 0), (r, h * .32), (r + .01, h * .34), (r, h * .36), (r, h * .66), (r + .01, h * .68), (r, h * .70), (r, h), (r - .006, h), (r - .006, .25), (0, .25)], .002, 1), c, 28, tint=tint, least=12)
            for i in range(9):
                a, z = i / 9 * TAU, .12 + .06 * (i % 2)
                with k.at((r + .001) * math.cos(a), (r + .001) * math.sin(a), z, rz=math.degrees(a), ry=90):
                    k.lathe([(.024, 0), (0, .002)], Mat("paint", "#050505", 1, wear=0, dirt=0), 8, detail=True)
        for i in range(7):
            a, b = k.u(0, TAU), k.u(0, TAU)
            k.beam((.2 * math.cos(a), .2 * math.sin(a), .28), (.24 * math.cos(b), .24 * math.sin(b), .74 + k.u(0, .28)), k.u(.03, .07), .025, Mat("wood", ["#8a6a48", "#1f1a16", "#3a2c20"][i % 3], .95, wear=.2, dirt=.5))
    elif k.n == 5:
        m = Mat("plastic", "#e0b01c", .45, wear=.25, dirt=.45)
        k.lathe(fillet([(0, 0), (.30, 0), (.33, .06), (.345, .72), (.345, .76), (0, .76)], .02, 3), m, 30, least=12)
        k.lathe(fillet([(.33, .74), (.375, .74), (.375, .80), (.35, .83), (.2, .86), (0, .87)], .012, 2), m.but(tint=m.tint * .9), 30, least=12)
        words(k, "SPILL KIT", "ArchivoBlack", .075, "#1c1c1c", 0, -.348, .50, .42, detail=False, deep=.004), words(k, "absorbent - gloves - bags", "Inter", .02, "#1c1c1c", 0, -.348, .42, .36, detail=True, deep=.004)
    else:
        plat(k, W=1.22, D=1.2)
        for i, (x, y) in enumerate(((-.30, -.30), (.30, -.30), (-.30, .30), (.30, .30))):
            steel(x, y, .13, ["#c8b23a", "#c8b23a", "#3c5a40", "#c8b23a"][i], i + 13, rust=.25)


@kind("ibc_tote", 5, {"loading_dock": 3, "construction": 2, "alley": 1}, "yard goods", scale=(1, 1), budget=7500, coarse=620)
def ibc_tote(k):
    """a tank of 1000 litres in its cage: 0 empty and white, 1 two thirds full, 2 two on top of each other, 3 with grey water and a hose, 4 yellowed, dented, its cage bent"""
    def one(z, seed, level=0.0, body="#dcdcd2", liquid="#8a9a94", bent=0.0):
        W, D, H = 1.18, .98, .98
        with k.at(0, 0, z, rz=(seed % 3 - 1) * 1.2), k.warp(lump(.004 + .03 * bent, .5, seed)):
            for x in (-.5, 0, .5):
                k.box((x, 0, .05), (.14, D, .10), Mat("plastic", "#1f2022", .6, wear=.4, dirt=.6), .01)
            k.box((0, 0, .115), (W + .02, D + .02, .035), GALV, .006)
            t = Mat("plastic", body, .38, wear=0, dirt=.35)
            c, w = t.tint, lin(liquid or body)
            q = np.array(rrect(W - .06, D - .06, .09, 4))
            rib = lambda i: .985 if i % 2 else 1.0  # noqa: E731
            zs = np.linspace(.14, .14 + H - .06, 13)
            rings = [np.column_stack([q * (rib(i) if 0 < i < 12 else .95), np.full(len(q), zz)]) for i, zz in enumerate(zs)]
            tint = lambda P: c * (.9 + .1 * vnoise(P, .3, seed, 1))[:, None] if level <= 0 else np.where((P[:, 2] - .14 < level * H)[:, None], w * (.9 + .2 * vnoise(P, .3, seed, 1))[:, None], c)  # noqa: E731
            k.loft(rings, t, tint=tint, sharp=50)
            k.lathe(fillet([(0, 1.05), (.10, 1.05), (.11, 1.06), (.11, 1.10), (0, 1.10)], .008), Mat("plastic", "#a8261e" if seed % 2 else "#1f2022", .5, wear=.1, dirt=.4), 16)
            n = 5 if not k.lod else 3
            for zz in np.linspace(.22, 1.10, 6):
                k.tube([(x, y, zz) for x, y in np.array(rrect(W + .01, D + .01, .05, 2))], .009, GALV, 5, closed=True, simplify=False, least=3)
            for s in (-1, 1):
                for i in range(n * 2 - 1):
                    k.tube([(((i + .5) / (n * 2 - 1) - .5) * (W - .08), s * (D / 2 + .006), .13), (((i + .5) / (n * 2 - 1) - .5) * (W - .08), s * (D / 2 + .006), 1.12)], .009, GALV, 5, least=3)
                for i in range(n):
                    k.tube([(s * (W / 2 + .006), ((i + .5) / n - .5) * (D - .08), .13), (s * (W / 2 + .006), ((i + .5) / n - .5) * (D - .08), 1.12)], .009, GALV, 5, least=3)
            for x in (-.25, .25):
                k.tube([(x, -D / 2, 1.125), (x, D / 2, 1.125)], .009, GALV, 5, least=3)
            with k.at(0, -D / 2 - .03, .19, rx=90):      # the tap
                k.lathe(fillet([(0, -.04), (.035, -.04), (.035, .02), (.045, .02), (.045, .06), (0, .06)], .004), Mat("plastic", "#1f2022", .5), 12, detail=True)
            k.box((0, -D / 2 - .05, .245), (.13, .02, .025), Mat("plastic", "#b8261e", .4), .004, detail=True)
            k.box((0, -D / 2 - .02, .80), (.36, .004, .26), Mat("galv", "#c9ccc8", .4, wear=.1, dirt=.3), 0, detail=False)
            words(k, ["RINSED", "POTABLE", "NON-POTABLE", "GREY WATER", "FLOOR COAT"][k.n], "ArchivoBlack", .04, "#26282a", 0, -D / 2 - .0225, .84, .32, detail=True, deep=.001)
    if k.n == 2:
        one(0, 5, .8, liquid="#5a7a96"), one(1.13, 8)
    else:
        one(0, k.n + 2, [0, .66, 0, .35, 0][k.n], ["#dcdcd2", "#d9dad2", "", "#cfcfc2", "#c9bc92"][k.n], ["", "#9db4bd", "", "#6a665a", ""][k.n], bent=.6 if k.n == 4 else 0)
    if k.n == 3:
        P = np.array([(0, -.56, .19), (.02, -.66, .10), (.10, -.80, .025), (.4, -.88, .025), (.6, -.78, .025), (.52, -.66, .025), (.26, -.70, .045), (.30, -.86, .06), (.62, -.92, .04), (.78, -.84, .025)])
        k.tube(P, .019, Mat("rubber", "#2f5a3a", .5, wear=.1, dirt=.6), 7)


@kind("gas_cylinders", 5, {"loading_dock": 2, "construction": 3, "alley": 1}, "yard goods", scale=(1, 1), budget=6500)
def gas_cylinders(k):
    """0 a welder's cart with two, 1 four chained to a rail, 2 a cage with eight, 3 three of carbon dioxide behind a bar, 4 one alone, chained to a post"""
    def bottle(x, y, z, c, h=1.38, r=.115, cap=True, sh=None):
        m = Mat("paint", c, .45, .2, wear=.55, dirt=.5)
        q = lin(sh) if sh else None
        tint = (lambda P: np.where((P[:, 2] > h * .80)[:, None], q, m.tint)) if sh else None
        with k.at(x, y, z):
            k.lathe(fillet([(0, .01), (r * .9, 0), (r, .02), (r, h * .80), (r * .86, h * .88), (r * .45, h * .935), (.038, h * .945), (.038, h * .965), (0, h * .965)], .012, 2), m, 18, least=8, tint=tint)
            if cap:
                k.lathe(fillet([(.045, h * .95), (.052, h * .96), (.050, h * 1.04), (.03, h * 1.075), (0, h * 1.08)], .006, 2), m.but(tint=m.tint * .8), 12, least=6)
            else:
                k.lathe(fillet([(.016, h * .96), (.016, h * 1.02), (0, h * 1.02)], .002), Mat("steel", "#b89a4a", .35, wear=.2), 8), k.tube([(0, 0, h * 1.0), (.055, 0, h * 1.0)], .010, Mat("steel", "#b89a4a", .35), 6, detail=True)
                k.lathe(fillet([(0, h * 1.02), (.032, h * 1.02), (.032, h * 1.034), (0, h * 1.034)], .003), Mat("paint", "#2f6a3a", .5, wear=.5), 10, detail=True)

    def chain(pts):
        k.tube(pts, .007, GALV, 4)
    iron = Mat("paint", "#26282a", .5, .1, wear=.6, dirt=.6)
    if k.n == 0:
        bottle(-.13, 0, .05, "#2f6a48", cap=False), bottle(.14, 0, .05, "#8a2a22", 1.05, .13, cap=False)
        red = Mat("paint", "#b02a20", .45, .1, wear=.6, dirt=.5)
        k.box((0, .0, .035), (.56, .32, .012), red, .002)
        for x in (-.27, .27):
            k.tube(fillet([(x, .14, .04), (x, .14, 1.0), (x * .8, .26, 1.18), (x * .8, .34, 1.20)], .1), .013, red, 7)
            road_wheel(k, (x * 1.22, .15, .15), .15, .05, "#b02a20", axis="x", nuts=0)
        for z in (.42, .86):
            k.tube([(-.27, .14, z), (.27, .14, z)], .011, red, 6), chain([(-.27, .13, z), (-.20, -.125, z - .01), (0, -.10, z - .03), (.20, -.145, z - .01), (.27, .13, z)])
        for i, c in enumerate(("#2f6a48", "#a83226")):      # hoses in rings over the handle
            t = np.linspace(0, TAU * 2.2, 40)
            k.tube(np.column_stack([.02 * i + .17 * np.cos(t), .33 + .012 * i + .006 * t, .98 + .21 * np.sin(t)]), .008, Mat("rubber", c, .6, wear=0, dirt=.4), 5, least=3)
        for x, z in ((-.13, 1.34), (.14, 1.03)):      # gauges
            for s in (-1, 1):
                with k.at(x + s * .038, -.06, z + .09, rx=90):
                    k.lathe(fillet([(0, 0), (.028, 0), (.028, .02), (0, .02)], .003), Mat("steel", "#c2a458", .3), 12, detail=True), k.lathe([(.024, .0205), (0, .021)], Mat("ceramic", "#e9e6de", .3, wear=0, dirt=.1), 12, detail=True)
    elif k.n in (1, 3):
        n = 4 if k.n == 1 else 3
        for x in (-.6, .6):
            k.tube([(x, .16, 0), (x, .16, 1.05)], .024, GALV, 8)
        for z in (.35, 1.0):
            k.tube([(-.6, .16, z), (.6, .16, z)], .02, GALV, 7)
        for i in range(n):
            bottle((i - (n - 1) / 2) * .27 + k.u(-.01, .01), .02, 0, (["#6d7275", "#3a6a86", "#6d7275", "#c8841c"] if k.n == 1 else ["#7d8284"] * 3)[i], [1.38, 1.38, 1.30, 1.38][i], sh=["#e0ddd2", None, "#8a2a22", None][i] if k.n == 1 else "#d8d6cc", cap=not (k.n == 3 and i == 1))
        chain([(-.6, .14, .95)] + [((i - (n - 1) / 2) * .27 + s * .08, -.105 + .03 * (s > 0), .93 - .015 * (i % 2)) for i in range(n) for s in (-1, 1)] + [(.6, .14, .95)])
        if k.n == 3:
            k.box((0, .185, .68), (.5, .008, .24), Mat("paint", "#e0ddd2", .5, wear=.3, dirt=.4), .002), words(k, "CO2 - DRAFT BEER", "BarlowCondensed-Bold", .055, "#1c1c1c", 0, .180, .68, .44, detail=True)
    elif k.n == 2:
        W, D, H = 1.25, .72, 1.85
        for x in (-W / 2, W / 2):
            for y in (-D / 2, D / 2):
                k.box((x, y, H / 2), (.045, .045, H), Mat("paint", "#d8b01c", .5, .1, wear=.6, dirt=.5), .004)
        for z in (.05, H * .5, H - .02):
            for y in (-D / 2, D / 2):
                k.box((0, y, z), (W, .035, .035), Mat("paint", "#d8b01c", .5, .1, wear=.6, dirt=.5), .003)
            for x in (-W / 2, W / 2):
                k.box((x, 0, z), (.035, D, .035), Mat("paint", "#d8b01c", .5, .1, wear=.6, dirt=.5), .003)
        k.box((0, 0, .06), (W, D, .02), iron, .002), k.box((0, 0, H), (W + .08, D + .08, .015), Mat("galv", "#9a9ea0", .5, wear=.3, dirt=.6), .002)
        lab = Mat(label="wiremesh", tint="#d8b01c", rough=.6, metal=.1, wear=0, dirt=.3)
        for y in (-D / 2, D / 2):
            netting(k, ((-W / 2, y, .06), (W / 2, y, .06), (W / 2, y, H - .02), (-W / 2, y, H - .02)), "wiremesh", lab)
        for x in (-W / 2, W / 2):
            netting(k, ((x, -D / 2, .06), (x, D / 2, .06), (x, D / 2, H - .02), (x, -D / 2, H - .02)), "wiremesh", lab)
        for i in range(8):
            bottle((i % 4 - 1.5) * .28, -.17 if i < 4 else .15, .07, ["#6d7275", "#8a2a22", "#2f6a48", "#6d7275", "#3a6a86", "#6d7275", "#c8841c", "#6d7275"][i], [1.38, 1.05, 1.38, 1.38][i % 4], [.115, .13, .115, .115][i % 4])
        k.box((0, -D / 2 - .022, H * .5 + .22), (.52, .006, .30), Mat("paint", "#c22a20", .4, wear=.2, dirt=.4), .002), words(k, "FLAMMABLE", "ArchivoBlack", .055, "#f0eee6", 0, -D / 2 - .0255, H * .5 + .27, .46), words(k, "NO SMOKING - NO OPEN FLAME", "BarlowCondensed-Bold", .03, "#f0eee6", 0, -D / 2 - .0255, H * .5 + .17, .46, detail=True)
    else:
        bottle(0, 0, 0, "#6d7275", sh="#d8b01c")
        k.tube([(0, .19, 0), (0, .19, 1.2)], .03, GALV, 9), chain([(.03, .19, .92), (.12, .04, .91), (.05, -.11, .90), (-.06, -.11, .90), (-.12, .04, .91), (-.03, .19, .92)])


@kind("bale_stack", 4, {"loading_dock": 4, "alley": 2}, "yard goods", scale=(1, 1), budget=5200, coarse=520)
def bale_stack(k):
    """what the baler makes of boxes: 0 one bale, 1 two side by side, 2 three in a heap, 3 clear film"""
    film = k.n == 3

    def one(x, y, z, rz, seed):
        W, D, H = 1.5, .78, 1.05
        base = [lin(c) for c in (["#b08a5c", "#a07a50", "#8f6c46", "#b89a72", "#c9b48e", "#d8d2c4"] if not film else ["#c9cdcd", "#b9bfc0", "#d6d8d6", "#a8b0b2", "#8fa0b0", "#cfd2d0"])]
        g = np.random.default_rng(seed)
        n = 26 if not k.lod else 8
        with k.at(x, y, z, rz=rz):
            m = Mat("cardboard" if not film else "film", "#a88458" if not film else "#c2c7c8", .92 if not film else .4, wear=0, dirt=.35, cut=False)
            pal = np.array(base)[g.choice(6, 400, p=[.27, .24, .18, .15, .10, .06])]

            def side(P):      # layers of 2 to 5 cm, pressed, their edges in and out
                q = P.copy()
                lay = np.floor((P[:, 2] + .03 * (vnoise(P * [1, 1, 0], .5, seed, 1) - .5)) / .034).astype(int)
                out = (vnoise(np.column_stack([P[:, 0] * .8 + lay * 7.7, P[:, 1] * .8 + lay * 3.1, 0 * P[:, 0]]), .3, seed + 1, 2) - .5) * .085
                for a, h in ((0, W / 2), (1, D / 2)):
                    e = np.abs(np.abs(P[:, a]) - h) < .02
                    q[e, a] += np.sign(P[e, a]) * out[e]
                puff = .05 * np.cos(P[:, 0] / W * math.pi) * (P[:, 2] / H)
                q[:, 2] += puff + .03 * (vnoise(P * [1, 1, 0], .25, seed + 2, 2) - .5) * (P[:, 2] > H * .97)
                wire = np.exp(-((np.abs(((P[:, 0] + .75) / .3) % 1 - .5) - .5) / .06) ** 2)
                q[:, 1] -= np.sign(P[:, 1]) * .025 * wire
                return q
            col = lambda P: pal[(np.floor(P[:, 2] / .034).astype(int) * 7 + np.floor(P[:, 0] * 3.1 + P[:, 2] * 1.7).astype(int) * 3 + np.floor(P[:, 1] * 3.1).astype(int)) % 400] * (.75 + .5 * vnoise(P, .05, seed, 1))[:, None]  # noqa: E731
            with k.warp(side):
                k.box((0, 0, H / 2 + .005), (W, D, H), m, .015, (18, 8, n) if k.n in (0, 3) else (12, 6, 20), inset=0, tint=col)
            for i in range(5):
                xx = (i - 2) * .3
                w = [(xx, -D / 2 - .012, .02), (xx, -D / 2 - .022, H * .5), (xx, -D / 2 - .01, H + .01), (xx, 0, H + .055), (xx, D / 2 + .01, H + .01), (xx, D / 2 + .022, H * .5), (xx, D / 2 + .012, .02)]
                k.tube(w, .0035 if not k.lod else .006, Mat("steel", "#8d8f90", .4, wear=0), 4, caps=False, least=3)
    if k.n in (0, 3):
        one(0, 0, 0, 2, 3 + k.n)
    elif k.n == 1:
        one(-.05, -.42, 0, -2, 11), one(.03, .44, 0, 3, 12)
    else:
        one(0, -.42, 0, 1, 21), one(.06, .44, 0, -3, 22), one(-.04, .03, 1.08, 6, 23)


@kind("forklift", 4, {"loading_dock": 2, "construction": 1}, "yard goods", scale=(1, 1), budget=8000, coarse=900)
def forklift(k):
    """2.5 tons, along x, the forks at -x: 0 yellow, 1 orange with a pallet on the forks, 2 green and electric, 3 old and red"""
    c = k.each(["#e0a81e", "#d8611e", "#3f7a4a", "#8f2f24"])
    m, dk = Mat("paint", c, .42, .05, wear=.55, dirt=.6, fade=.1), Mat("paint", "#232527", .5, .2, wear=.55, dirt=.6)
    for s in (-1, 1):
        road_wheel(k, (-.72, s * .48, .34), .34, .22, c, side=-s, nuts=6), road_wheel(k, (.78, s * .43, .27), .27, .18, c, side=-s, nuts=5)
    side = fillet([(-.62, .30), (-.40, .30), (-.36, .62), (.42, .62), (.50, .30), (.62, .28), (.95, .55), (1.22, .42), (1.26, .62), (1.24, 1.02), (1.10, 1.12), (.44, 1.12), (.38, .86), (-.02, .80), (-.30, .52), (-.52, .56), (-.62, .74)], .05, 3, closed=True)
    with k.at(rx=90):
        k.prism(side, -.52, .52, m, .03), k.prism(fillet([(-.42, .20), (.60, .20), (.60, .60), (-.42, .60)], .04, 2, closed=True), -.46, .46, dk, .01)
    k.box((1.02, 0, .30), (.30, .8, .24), dk, .03)
    words(k, k.each(["MARL 25", "OXBOW", "KESTER E", "MARL"]), "ArchivoBlack", .13, "#232527" if k.n < 2 else "#e6e2d8", .78, -.521, .92, .6)
    with k.at(rz=180):
        words(k, k.each(["MARL 25", "OXBOW", "KESTER E", "MARL"]), "ArchivoBlack", .13, "#232527" if k.n < 2 else "#e6e2d8", -.78, -.521, .92, .6)
    for s in (-1, 1):      # guard over the driver
        k.tube(fillet([(-.58, s * .47, .74), (-.40, s * .46, 1.98), (-.26, s * .45, 2.08), (.62, s * .45, 2.08), (.78, s * .46, 1.98), (.98, s * .47, 1.10)], .10, 3), .028, dk, 8)
    for i in range(6):
        k.box((-.24 + i * .17, 0, 2.085), (.05, .9, .03), dk, .003)
    seat = Mat("leather", "#1c1c1e", .6, wear=.4, dirt=.4)
    k.pillow((.30, 0, 1.17), (.46, .46, .12), seat, .05, (4, 4, 2), puff=.02)
    with k.at(.55, 0, 1.40, ry=12):
        k.pillow((0, 0, 0), (.11, .44, .48), seat, .05, (2, 4, 4), puff=.02)
    k.tube([(-.36, -.02, .72), (-.20, -.02, 1.14)], .022, dk, 8)
    with k.at(-.195, -.02, 1.16, ry=24):
        t = np.linspace(0, TAU, 20, endpoint=False)
        k.tube(np.column_stack([.155 * np.cos(t), .155 * np.sin(t), 0 * t]), .013, Mat("plastic", "#151516", .5), 6, closed=True, up=(0, 0, 1), simplify=False), k.box((0, 0, 0), (.29, .03, .012), dk, .002), k.box((0, 0, 0), (.03, .29, .012), dk, .002)
    for i in range(3):
        k.tube([(-.30, -.22 - i * .055, .74), (-.26, -.22 - i * .055, 1.02)], .007, STEEL, 5, detail=True), k.lathe([(0, 0), (.016, .006), (.016, .02), (0, .03)], Mat("plastic", "#151516", .4), 8, c=(-.26, -.22 - i * .055, 1.01), detail=True)
    if k.n != 2:      # the gas bottle across the back
        with k.at(1.02, 0, 1.28, rx=90):
            k.lathe(fillet([(0, -.34), (.09, -.33), (.145, -.28), (.145, .24), (.09, .30), (.05, .32), (.05, .38), (0, .38)], .02), Mat("steel", "#b9bcbc", .4, wear=.4, dirt=.4), 18)
        for y in (-.18, .14):
            k.box((1.02, y, 1.15), (.24, .04, .06), dk, .004)
    mast, up = -.86, .16 if k.n != 1 else .62      # mast, carriage, forks
    for s in (-1, 1):
        k.box((mast + .06, s * .30, 1.06), (.12, .07, 1.98), dk, .006), k.box((mast - .01, s * .235, 1.10 + up * .5), (.09, .05, 1.95), dk.but(tint=dk.tint * 1.5), .004)
        k.tube([(mast + .04, s * .15, .2), (mast + .04, s * .15, 1.6 + up * .5)], .030, CHROME, 8)
        k.box((mast - .28 - .28, s * .22, up - .02 + .0), (1.02, .11, .038), Mat("steel", "#5f6264", .5, wear=.7, dirt=.6), .006), k.box((mast - .075, s * .22, up + .24), (.045, .11, .54), Mat("steel", "#5f6264", .5, wear=.7, dirt=.6), .006)
    for z in (.12, .44):
        k.box((mast - .06, 0, up + z), (.05, .96, .07), dk, .004)
    for y in np.linspace(-.44, .44, 7):
        k.box((mast - .055, y, up + .72), (.02, .02, .56), dk, .002)
    k.box((mast - .055, 0, up + 1.0), (.03, .94, .03), dk, .003)
    for z in (.13, 2.05, 1.2):
        k.box((mast + .06, 0, z), (.09, .60, .07), dk, .004)
    for s in (-1, 1):
        lamp(k, (-.45, s * .46, 1.86), (.10, .10), "#dfe3e4", (-1, 0, 0)), lamp(k, (1.255, s * .40, .82), (.10, .05), "#a8201c", (1, 0, 0))
    k.lathe(fillet([(0, 0), (.05, 0), (.05, .08), (.03, .10), (0, .10)], .01), Mat("ceramic", "#f0a030", .2, wear=0), 12, c=(.6, .3, 2.10))
    if k.n == 1:
        with k.at(mast - .66, 0, up):
            plat(k, 0, 1.0, 1.2)
            for i in range(9):
                k.pillow(((i % 3 - 1) * .31 + k.u(-.01, .01), 0 + k.u(-.02, .02), .19 + .115 * (i // 3)), (.34, .56, .12), Mat("paper", ["#c9bda0", "#bfb59c"][i % 2], .9, wear=0, dirt=.4), .04, (4, 4, 2), puff=.01, noise=.006)


@kind("scissor_lift", 4, {"construction": 3, "loading_dock": 1}, "yard goods", scale=(1, 1), budget=8000, coarse=900)
def scissor_lift(k):
    """a platform on crossed arms, along x: 0 down, 1 up at 5 m, 2 orange with a load of pipes, 3 half way up, blue"""
    c = k.each(["#c8622a", "#c8841c", "#d8611e", "#2a5a9a"])
    z1 = k.each([.98, 5.1, .98, 2.9])
    m, dk = Mat("paint", c, .42, .05, wear=.45, dirt=.55), Mat("paint", "#2a2c2e", .5, .2, wear=.45, dirt=.55)
    grey = Mat("paint", "#8f9496", .45, .2, wear=.45, dirt=.5)
    L, W = 1.86, .76
    for s in (-1, 1):
        for x in (-.66, .66):
            road_wheel(k, (x, s * (W / 2 - .07), .165), .165, .12, "#3a3c3e", side=-s, nuts=5)
    k.box((0, 0, .30), (L, W - .30, .26), dk, .02), k.box((0, 0, .46), (L, W, .10), m, .015)
    for s in (-1, 1):
        k.box((0, s * (W / 2 - .03), .34), (.84, .06, .30), m, .012), k.box((0, s * (W / 2 + .003), .36), (.6, .004, .16), dk, 0, detail=True)
    n = 5
    lo, hi, h = .54, z1 - .06, (z1 - .06 - .54) / n
    half = math.sqrt(max(.05, (.88 ** 2) - (h / 2) ** 2)) if h / 2 < .85 else .3
    for i in range(n):
        for s in (-1, 1):
            for d, y in ((1, .26), (-1, .21)):
                k.beam((-half * d, s * y, lo + i * h + .012), (half * d, s * y, lo + (i + 1) * h - .012), .075, .035, grey, (0, 0, 1) if h < .4 else (1, 0, 0), .003)
        for x in (-half, 0, half):
            k.tube([(x, -.28, lo + (i + (0 if x else .5)) * h + .012), (x, .28, lo + (i + (0 if x else .5)) * h + .012)], .018, STEEL, 6, detail=i > 2)
    k.tube([(-half * .6, 0, lo + .06), (half * .5, 0, lo + max(.1, 1.4 * h))], .05, dk, 9), k.tube([(half * .2, 0, lo + max(.08, 1.0 * h)), (half * .8, 0, lo + max(.12, 1.8 * h))], .03, CHROME, 8)
    k.box((0, 0, z1), (L + .02, W, .09), m, .01), k.box((.12, 0, z1 + .048), (L - .1, W - .06, .012), Mat("galv", "#8a8e90", .5, wear=.4, dirt=.6), .001)
    bar = Mat("paint", c, .42, .05, wear=.5, dirt=.4)
    for z in (.56, 1.08):
        k.tube([(x, y, z1 + z) for x, y in np.array(rrect(L, W - .05, .05, 2))], .018, bar, 6, closed=True, simplify=False, least=4)
    for x in (-L / 2 + .04, -L / 6, L / 6, L / 2 - .04):
        for s in (-1, 1):
            k.tube([(x, s * (W / 2 - .025), z1 + .04), (x, s * (W / 2 - .025), z1 + 1.08)], .016, bar, 6, least=4)
    for s in (-1, 1):
        k.box((0, s * (W / 2 - .012), z1 + .12), (L, .008, .15), bar, .001)
        with k.at(rz=0 if s < 0 else 180):
            words(k, k.each(["MARL 19", "OXBOW LIFT", "MARL 19", "KESTER 26"]), "ArchivoBlack", .075, "#e6e2d8", 0, -W / 2 + .0079, z1 + .12, .8)
    k.box((-L / 2 + .06, -.18, z1 + .98), (.12, .22, .24), Mat("plastic", "#d8b01c", .5, wear=.2, dirt=.4), .015), k.tube([(-L / 2 + .06, -.18, z1 + 1.1), (-L / 2 + .06, -.18, z1 + 1.2)], .012, BLACK, 6)
    k.box((L / 2 + .02, 0, .8 if z1 < 1 else .8), (.03, .32, .6), dk, .004)      # ladder at the end
    if k.n == 2:
        for i in range(7):
            k.tube([(-1.25 + k.u(-.1, .1), -.12 + .045 * i, z1 + .60 + .016 * (i % 2)), (1.35 + k.u(-.1, .1), -.12 + .045 * i, z1 + .60 + .016 * (i % 2))], .021, GALV, 7)
        k.box((.3, .1, z1 + .16), (.42, .26, .22), Mat("plastic", "#a8261e", .5, wear=.3), .02)


@kind("boom_lift", 3, {"construction": 2}, "yard goods", scale=(1, 1), budget=8000, coarse=950)
def boom_lift(k):
    """an articulated lift of 13 m, along x, the basket at -x: 0 folded, 1 the arm up over the street, 2 half way, white and blue"""
    c = k.each(["#d8611e", "#e0a81e", "#d9d7ce"])
    m, dk = Mat("paint", c, .42, .05, wear=.45, dirt=.55), Mat("paint", "#26282a", .5, .2, wear=.45, dirt=.6)
    if k.n == 2:
        dk = Mat("paint", "#2a4a86", .5, .1, wear=.45, dirt=.6)
    for s in (-1, 1):
        for x in (-1.0, 1.0):
            road_wheel(k, (x, s * .86, .42), .42, .30, "#e6e2d8", side=-s, nuts=8)
    k.box((0, 0, .50), (2.5, .9, .34), dk, .03)
    for x in (-1.0, 1.0):
        k.box((x, 0, .42), (.2, 1.5, .16), dk, .02)
    k.lathe(fillet([(0, .66), (.44, .66), (.44, .80), (0, .80)], .02), dk, 24, least=10)
    for s in (-1, 1):      # covers of engine and tanks
        k.box((.35, s * .66, 1.12), (1.9, .46, .62), m, .07), k.box((.35, s * .895, 1.12), (.9, .006, .28), Mat("paint", "#1c1d1f", .6, wear=.1, dirt=.4), 0, detail=True)
    k.box((1.15, 0, 1.05), (.55, 1.5, .62), m, .08)
    for s in (-1, 1):
        with k.at(rz=0 if s < 0 else 180):
            words(k, k.each(["OXBOW 45", "MARL 45", "KESTER"]), "ArchivoBlack", .115, "#26282a" if k.n != 2 else "#2a4a86", -s * .35, -.892, 1.335, .9)
    # the arms
    A = np.array([.9, 0, 1.45])
    B, C, D = k.each([((-.95, 0, 1.62), (.95, 0, 1.95), (-2.15, 0, 1.75)), ((-.75, 0, 4.4), (.35, 0, 6.6), (-5.2, 0, 9.3)), ((-.9, 0, 3.0), (.7, 0, 4.1), (-4.0, 0, 5.4))])
    B, C, D = map(np.array, (B, C, D))
    arm = m.but(tint=m.tint * (1 if k.n != 2 else .97))
    k.box((.9, 0, 1.45), (.34, .30, .5), dk, .02)
    k.beam(A, B, .20, .20, arm, bev=.012), k.beam(B + [0, 0, .06], C, .20, .20, arm, bev=.012), k.beam(C, D, .22, .20, arm, bev=.012), k.beam(C + (D - C) * .5, D + (D - C) / np.linalg.norm(D - C) * .3, .15, .14, dk, bev=.008)
    for p in (A, B, C):
        with k.at(*p, rx=90):
            k.lathe(fillet([(0, -.17), (.12, -.17), (.12, .17), (0, .17)], .01), dk, 14)
    for a, b in ((A + [-.2, 0, -.2], A + (B - A) * .45 + [0, 0, -.12]), (B + (C - B) * .2 + [0, 0, -.12], B + (C - B) * .6 + [0, 0, -.14]), (C + (D - C) * .08 + [0, 0, -.18], C + (D - C) * .35 + [0, 0, -.14])):
        q = a + (b - a) * .6
        k.tube([a, q], .05, dk, 9), k.tube([q, b], .03, CHROME, 8)
    k.tube([A + [0, .13, .1], B + [0, .13, .1], B + [.1, .14, .3], C + [-.1, .14, .16], C + (D - C) * .5 + [0, .14, .14], D + [0, .13, .12]], .022, Mat("rubber", "#1a1a1b", .7, dirt=.5), 6)
    E = D + [-.45, 0, -.35]      # basket
    k.beam(D, E + [.1, 0, .1], .10, .10, dk), k.box(E + [-.4, 0, 0], (.76, 1.6, .05), dk, .006)
    for z in (.55, 1.05):
        k.tube([(E[0] - .4 + x, y, E[2] + z) for x, y in np.array(rrect(.76, 1.6, .06, 2))], .019, arm, 6, closed=True, simplify=False, least=4)
    for x in (-.77, -.03):
        for y in (-.78, -.26, .26, .78):
            k.tube([(E[0] + x, y, E[2]), (E[0] + x, y, E[2] + 1.05)], .016, arm, 6, least=4)
    k.box(E + [-.12, 0, 1.0], (.16, .55, .2), dk, .02)


# ------------------------------------------------------------------ on wheels
def side_words(k, L, z, y, text, font, size, col, width, x=0.0, deep=.003):
    for s in (0, 180):
        with k.at(rz=s):
            words(k, text, font, size, col, x if s == 0 else -x, -y, z, width, deep=deep)


@kind("semi_trailer", 6, {}, "wheels", scale=(1, 1), budget=15000, coarse=1500)
def semi_trailer(k):
    """a trailer that waits without its truck, along x, the doors at +x: 0 white, 8.6 m; 1 white with a name, 13.7 m; 2 a cooled one; 3 a flat bed with steel; 4 a container on a chassis; 5 an old one, painted over and tagged"""
    L = k.each([8.6, 13.7, 12.2, 12.2, 12.4, 8.6])
    W, z0, H = 2.55, 1.18, 2.85
    c = Mat("paint", k.each(["#dcdbd5", "#d9d8d2", "#e0dfda", "#2c2e30", "#3a3c3e", "#b9b4a4"]), .4, .1, wear=.25 if k.n in (3, 4) else .06, dirt=.5, scale=2.6)
    fr = Mat("paint", "#232527", .55, .2, wear=.5, dirt=.7)
    alu = Mat("galv", "#b4b8b9", .42, wear=.25, dirt=.4)
    xb = L / 2 - 1.75                                                                 # the axles
    for x in (xb - .62, xb + .62) if L > 9 else (xb + .2,):
        for s in (-1, 1):
            road_wheel(k, (x, s * 1.10, .50), .50, .27, "#d5d4cd", side=-s, nuts=10, dish=.1)
            with k.at(x, s * .80, .50, rx=90):
                k.lathe(fillet([(.3, -.13), (.5, -.13), (.5, .13), (.3, .13)], .02), TYRE, 20, least=10)
        k.tube([(x, -1.0, .50), (x, 1.0, .50)], .065, fr, 9)
    k.box((xb, 0, .86), (2.6 if L > 9 else 1.4, 1.0, .22), fr, .01)
    for s in (-1, 1):
        k.box((0, s * .5, z0 - .12), (L - .4, .10, .20), fr, .006)
        k.box((-L / 2 + 2.3, s * .85, .62), (.12, .12, 1.0), fr, .008), k.box((-L / 2 + 2.3, s * .85, .13), (.26, .26, .025), fr, .004), k.beam((-L / 2 + 2.3, s * .85, .75), (-L / 2 + 3.0, s * .5, z0 - .1), .05, .05, fr)
        k.box((xb + (1.35 if L > 9 else .85), s * 1.02, .52), (.012, .5, .62), Mat("rubber", "#1b1b1c", .8, wear=.1, dirt=.7), 0)      # flaps
    k.tube([(-L / 2 + 2.3, -.85, .72), (-L / 2 + 2.3, .85, .72)], .02, fr, 6), k.tube([(-L / 2 + 2.3, -.85, .8), (-L / 2 + 2.3, -1.12, .8), (-L / 2 + 2.3, -1.12, .6)], .012, STEEL, 6)
    k.box((L / 2 - .05, 0, .56), (.10, 2.3, .11), fr, .008)                              # under-run bar
    for s in (-1, 1):
        k.box((L / 2 - .05, s * .55, .80), (.07, .07, .45), fr, .005)
        for q in (.75, .95):
            lamp(k, (L / 2 + .002, s * q, z0 - .12), (.11, .11), "#a81c18")
    red, white = Mat("plastic", "#b0201c", .25, wear=0, dirt=.3), Mat("plastic", "#e6e4dc", .25, wear=0, dirt=.3)

    def strip(y):
        for i in range(int((L - .6) / .62)):
            k.box((-L / 2 + .5 + i * .62, y, z0 + .05), (.28, .004, .045), red if i % 2 else white, 0, detail=i % 2 == 0)
    if k.n in (0, 1, 2, 5):
        top = z0 + H
        n = 3 if not k.lod else 1
        k.box((0, 0, z0 + H / 2), (L - .06, W - .05, H - .06), c, .03, (12, 3, 5) if k.n == 5 else (n * 2, 1, 2))
        for s in (-1, 1):
            k.box((0, s * (W / 2 - .02), z0 + .05), (L, .05, .14), alu, .006), k.box((0, s * (W / 2 - .02), top - .05), (L, .05, .11), alu, .006)
            for x in np.arange(-L / 2 + .62, L / 2 - .3, .61 if k.n != 2 else 1.22) if not k.lod else ():
                k.box((x, s * (W / 2 - .0245), z0 + H / 2), (.035, .006, H - .25), c.but(tint=c.tint * .93), 0)
                for zz in np.linspace(.22, H - .22, 9 if k.n != 1 else 4) if k.n != 2 else ():
                    k.box((x, s * (W / 2 - .0205), z0 + zz), (.012, .003, .012), alu, 0, detail=True)
            strip(s * (W / 2 + .006))
            for x in (-L / 2 + .15, 0, L / 2 - .15):
                k.box((x, s * (W / 2 + .008), top - .05), (.07, .012, .03), Mat("plastic", "#d8841c", .25, wear=0, dirt=.2), .002, detail=True)
        for x in (-L / 2, L / 2):
            for s in (-1, 1):
                k.box((x, s * (W / 2 - .035), z0 + H / 2), (.07, .07, H), alu, .012)
            k.box((x, 0, top - .05), (.07, W, .10), alu, .008), k.box((x, 0, z0 + .04), (.07, W, .14), alu, .008)
        for s in (-1, 1):      # doors
            k.box((L / 2 - .012, s * .615, z0 + H / 2 + .02), (.045, 1.19, H - .24), c.but(tint=c.tint * .97), .006)
            for y in (s * .30, s * .95):
                k.tube([(L / 2 + .035, y, z0 + .08), (L / 2 + .035, y, top - .1)], .014, STEEL, 6)
                for zz in (z0 + .5, z0 + 1.6, z0 + 2.4):
                    k.box((L / 2 + .02, y, zz), (.03, .09, .04), STEEL, .003, detail=True)
                k.box((L / 2 + .05, y - s * .12, z0 + .62), (.014, .30, .035), STEEL, .004)
            for i in range(4):
                k.box((L / 2 + .012, s * 1.20, z0 + .35 + i * .7), (.015, .1, .06), STEEL, .002, detail=True)
            k.box((L / 2 + .012, s * .62, z0 + .18), (.004, .9, .045), red if s > 0 else white, 0)
        if k.n == 0:
            side_words(k, L, z0 + 1.95, W / 2 - .02, "RENT ME - 415 555 0188", "RobotoCondensed", .16, "#26437a", 2.6, L / 2 - 2.2)
        if k.n == 1:
            side_words(k, L, z0 + 1.72, W / 2 - .02, "HALLIDAY & PIKE", "ArchivoBlack", .72, "#8a1f1c", 8.6), side_words(k, L, z0 + 1.02, W / 2 - .02, "MOVING THE WEST SINCE 1951", "BarlowCondensed-Bold", .22, "#2a2a2a", 5.2)
        if k.n == 2:      # the cooler at the front end
            g = Mat("paint", "#e6e5e0", .4, wear=.15, dirt=.4)
            k.box((-L / 2 - .22, 0, z0 + 1.95), (.42, 2.0, 1.75), g, .09)
            for i in range(10 if not k.lod else 4):
                k.box((-L / 2 - .435, 0, z0 + 1.35 + i * (.09 if not k.lod else .22)), (.012, 1.5, .03), Mat("paint", "#3a3c3e", .6, wear=0), .002)
            with k.at(-L / 2 - .43, 0, z0 + 2.5, ry=-90):
                k.lathe([(.26, 0), (.24, .02), (0, .02)], Mat("paint", "#26282a", .7, wear=0), 24)
            words_at = (z0 + 1.7, W / 2 - .02)
            side_words(k, L, words_at[0], words_at[1], "GLACIER BAY PRODUCE", "Oswald", .52, "#2a6a4a", 7.8), side_words(k, L, z0 + .95, W / 2 - .02, "kept at 34 degrees", "Pacifico", .26, "#d07a2a", 2.6, 2.4)
            with k.at(-.8, -.95, .72, ry=90):
                k.lathe(fillet([(0, -.55), (.24, -.55), (.24, .55), (0, .55)], .05), alu, 18)
        if k.n == 5:
            col = ["#2f6f9a", "#c0392b", "#e0b32c", "#1c1c1e"]
            for s in (0, 180):
                with k.at(rz=s):
                    for t, x, zz, h, q in (("ROZE" if s else "KELPO", -1.7, z0 + 1.15, 1.25, 0), ("SNAG" if s else "OMEN", 1.9, z0 + .95, .95, 1)):
                        words(k, t, "SedgwickAveDisplay-Regular", h * 1.05, col[3], x + .03, -W / 2 + .012, zz - .03, 3.7, deep=.001), words(k, t, "SedgwickAveDisplay-Regular", h, col[q * 2 % 3], x, -W / 2 + .008, zz, 3.6, deep=.001)
    elif k.n == 3:
        k.box((0, 0, z0 - .02), (L, W, .10), fr, .01)
        for i in range(8 if not k.lod else 3):
            w = (W - .1) / (8 if not k.lod else 3)
            k.box((0, -W / 2 + .05 + w * (i + .5), z0 + .05), (L - .1, w - .008, .045), Mat("wood_grey", "#7d725f", .9, wear=.5, dirt=.6, var=.1), .003, (6, 1, 1), grain=0)
        strip(-W / 2 - .003), strip(W / 2 + .003)
        k.box((-L / 2 + .06, 0, z0 + .6), (.08, W - .1, 1.1), alu, .01)
        for i in range(5):      # beams on timbers, held by straps
            k.box((-4 + i * 2, 0, z0 + .12), (.10, 2.1, .10), Mat("wood", "#a5855a", .9), .004)
        for i, y in enumerate((-.72, -.36, 0, .36, .72)):
            rst = Mat("rust", "#7a4a34", .8, .3, wear=.3, dirt=.5)
            Lb = 9.2 + (i % 3) * .5
            for zz, w, t in ((.18, .26, .02), (.33, .02, .30), (.49, .26, .02)):
                k.box((.2 + .1 * (i % 2), y, z0 + zz), (Lb, w, t), rst, .003)
        for x in (-3.1, -1.0, 1.1, 3.2):
            k.tube([(x, -W / 2, z0 + .02), (x, -1.0, z0 + .50), (x, 0, z0 + .52), (x, 1.0, z0 + .50), (x, W / 2, z0 + .02)], .03, Mat("canvas", "#d8a01c", .8, wear=0, dirt=.3), 4, flat=.15, up=(0, 0, 1))
    else:
        g = Mat("paint", "#1f4f7a", .55, .1, wear=.55, dirt=.55, fade=.25)
        H2, L2 = 2.6, 12.19
        n = 40 if not k.lod else 12
        for s in (-1, 1):
            xs = np.linspace(-L2 / 2 + .15, L2 / 2 - .15, n * 4 + 1)
            yy = np.tile([0, .036, .036, 0], n + 1)[:len(xs)]
            V = np.array([(x, s * (W / 2 - .06 - y0 * 1), z) for x, y0 in zip(xs, yy) for z in (z0 + .16, z0 + H2 - .10)])
            F = [[i * 2, i * 2 + 2, i * 2 + 3, i * 2 + 1][::1 if s < 0 else -1] for i in range(len(xs) - 1)]
            k.add(V, F, g, solid=False, sharp=20)
            k.box((0, s * (W / 2 - .06), z0 + .08), (L2, .10, .16), g, .006), k.box((0, s * (W / 2 - .06), z0 + H2 - .05), (L2, .09, .10), g, .006)
            for x in (-1, 1):
                k.box((x * (L2 / 2 - .08), s * (W / 2 - .09), z0 + H2 / 2), (.16, .16, H2), g, .008)
        k.box((0, 0, z0 + H2 - .03), (L2, W - .15, .04), g, .004), k.box((-L2 / 2 + .06, 0, z0 + H2 / 2), (.05, W - .2, H2 - .1), g, .005)
        for s in (-1, 1):
            k.box((L2 / 2 - .03, s * .6, z0 + H2 / 2), (.05, 1.15, H2 - .16), g, .006)
            for y in (s * .28, s * .88):
                k.tube([(L2 / 2 + .02, y, z0 + .04), (L2 / 2 + .02, y, z0 + H2 - .04)], .016, GALV, 6)
        side_words(k, L2, z0 + 1.62, W / 2 - .055, "KORVO LINE", "ArchivoBlack", .85, "#e6e2d8", 6.4)
