"""Tree beds, front gardens and what neighbours put in them."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import blade, leaf, lump, soil, wheel


@kind("bed_sign", 4, {"tree_bed": 6, "yard": 2}, "sign")
def bed_sign(k):
    st = [Mat("wood", "#a5834f", .8, wear=.5, dirt=.7), Mat("steel", "#8f9190", .5, wear=.5, dirt=.6), Mat("wood_grey", "#8a7d6a", .9, wear=.5, dirt=.7), Mat("wood", "#b3925f", .8, wear=.5, dirt=.7)][k.n]
    H = k.each([.34, .42, .3, .36])
    with k.at(0, 0, 0, rx=k.u(-10, 0), ry=k.u(-7, 7)):
        if k.n == 1:
            k.tube(fillet([(-.07, 0, 0), (-.07, 0, H + .1), (.07, 0, H + .1), (.07, 0, 0)], .012), .003, st, 6)
        else:
            k.box((0, .008, H * .55), (.035, .014, H * 1.1), st, .002, grain=2)
        k.box((0, -.001, H), (.235, .005 if k.n != 2 else .018, .165), Mat("plywood", "#b89a68", .8, wear=.6, dirt=.4), .001, (3, 1, 2))
        k.decal(f"bed_{k.n}", (0, -.0035 if k.n != 2 else -.01, H), (0, -1, 0), w=.226, h=.157, rough=.6 if k.n != 1 else .25)
        for s in (-1, 1):
            with k.at(*(0, -.004 if k.n != 2 else -.0105, H + s * .073), rx=90):
                k.lathe([(.0045, 0), (.004, .0015), (0, .002)], Mat("steel", "#8d8d8b"), 8, detail=True)
    k.lathe([(.07, 0), (.045, .012), (0, .02)], Mat("soil", "#3f2f22", dirt=0), 14, detail=True)


@kind("garden_gnome", 3, {"tree_bed": 2, "yard": 3, "stoop": 2, "window_sill": 1}, "ornament")
def garden_gnome(k):
    hat, coat = k.each([("#a8281f", "#2f5a8a"), ("#3f7a3f", "#8a3f2a"), ("#8f8c84", "#8f8c84")])
    grey = k.n == 2
    p = (lambda c, r=.45: Mat("concrete", "#8f8c84", .95, wear=.3, dirt=.7)) if grey else (lambda c, r=.45: Mat("ceramic", c, r, wear=.5, dirt=.5, var=.08))
    skin, white, boot = p("#d09a7a"), p("#dcd8cc"), p("#2f241c")
    with k.at(rz=k.u(-20, 20), ry=k.u(-3, 3)):
        k.lathe(fillet([(0, 0), (.085, 0), (.088, .012), (.08, .02), (0, .022)], .004), p("#4f6b34"), 20)
        for x in (-1, 1):
            with k.at():
                k.pillow((x * .035, -.022, .038), (.05, .085, .036), boot, .017, (2, 3, 1))
        with k.at(0, 0, 0):
            k.lathe(fillet([(0, .05), (.055, .05), (.07, .07), (.074, .12), (.06, .175), (.035, .195), (0, .2)], [0, .01, .02, .03, .03, .01, 0], 3), p(coat), 22)
            k.tube([(.0745 * math.cos(a), .0745 * math.sin(a), .105) for a in np.linspace(0, TAU, 22, endpoint=False)], .007, boot, 6, closed=True, up=(0, 0, 1))
            k.box((0, -.078, .105), (.024, .01, .02), Mat("paint", "#a5803a", .35, .9) if not grey else skin, .002)
        for x in (-1, 1):  # arms on the belt
            k.tube(spline([(x * .055, 0, .17), (x * .092, -.005, .135), (x * .078, -.055, .11)], 4), [.021] * 6 + [.018] * 2 + [.017], p(coat), 9)
            k.lathe([(0, -.014), (.012, -.009), (.015, 0), (.012, .009), (0, .014)], skin, 10, c=(x * .068, -.066, .108))
        k.lathe([(0, -.045), (.03, -.036), (.046, -.012), (.047, .012), (.034, .036), (0, .046)], skin, 18, c=(0, -.004, .225))
        k.lathe([(0, -.011), (.009, -.007), (.0125, 0), (.009, .008), (0, .012)], skin.but(tint=lin("#c97f63")) if not grey else skin, 10, c=(0, -.054, .226))
        for x in (-1, 1):
            k.lathe([(0, -.004), (.004, 0), (0, .004)], boot, 8, c=(x * .017, -.0465, .24), detail=True)
            k.lathe([(0, -.009), (.007, 0), (0, .009)], skin, 8, c=(x * .048, 0, .225), detail=True)

        def beard(u, v):
            a = -math.pi / 2 + (u - .5) * 2.5 * (1 - .45 * v)
            r = .05 + .012 * np.sin(v * 3) + .004 * np.sin(u * 38 + 4 * np.sin(v * 6))
            return r * np.cos(a), r * np.sin(a) - .012 - .012 * v, .222 - v * .105 * (1 - .35 * np.abs(u - .5) * 2)
        k.grid(beard, 26, 8, white, thick=.012, sharp=50)
        hats = spline([(0, 0, .245), (0, .004, .3), (.004, .012, .36), (.018, .02, .4)], 5)
        k.tube(hats, np.linspace(.055, .004, len(hats)) * (1 + .06 * np.sin(np.arange(len(hats)))), p(hat), 18)
        k.tube([(.054 * math.cos(a), .054 * math.sin(a), .249) for a in np.linspace(0, TAU, 20, endpoint=False)], .008, p(hat), 7, closed=True, up=(0, 0, 1))
    k.touch((0, 0, .4), .08, .8), k.touch((0, -.09, .04), .06, .8)


@kind("bed_edging", 4, {"tree_bed": 7, "yard": 2}, "garden")
def bed_edging(k):
    if k.n == 0:  # low wire hoops
        m = Mat("paint", "#26382c", .5, wear=.8, dirt=.5)
        for i in range(4):
            x = (i - 1.5) * .2
            with k.at(x, 0, 0, rx=k.u(-6, 6), rz=k.u(-3, 3)):
                k.tube([(-.13, 0, 0), (-.13, 0, .2)] + [(.13 * math.cos(a), 0, .2 + .13 * math.sin(a)) for a in np.linspace(math.pi, 0, 11)[1:-1]] + [(.13, 0, .2), (.13, 0, 0)], .0032, m, 6)
                k.tube([(-.06, .004, 0), (-.06, .004, .16)] + [(.06 * math.cos(a), .004, .16 + .06 * math.sin(a)) for a in np.linspace(math.pi, 0, 8)[1:-1]] + [(.06, .004, .16), (.06, .004, 0)], .0026, m, 5)
        k.tube([(-.43, .003, .1), (0, .003, .096), (.43, .003, .1)], .003, m, 6)
    elif k.n == 1:  # short pickets, one down
        m = Mat("wood_paint", "#dcd7ca", .6, wear=1, dirt=.6)
        for i in range(8):
            if i == 5:
                continue
            with k.at((i - 3.5) * .1, k.u(-.002, .002), 0, ry=k.u(-2, 2) if i != 2 else 9):
                with k.at(rx=90):
                    k.prism([(-.03, 0), (.03, 0), (.03, .25), (0, .3), (-.03, .25)], -.007, .007, m, .002)
        for z in (.09, .2):
            k.box((0, .013, z), (.84, .011, .028), m, .002, grain=0)
        with k.at(.17, -.16, .008, rx=0, rz=60):
            k.prism([(-.03, 0), (.03, 0), (.03, .25), (0, .3), (-.03, .25)], -.007, .007, m, .002)
    elif k.n == 2:  # a row of old bricks set on edge
        for i in range(11):
            with k.at((i - 5) * .078, k.u(-.008, .008), -.02, ry=20 + k.u(-7, 7), rz=k.u(-5, 5)):
                with k.warp(lump(.003, .035, i)):
                    k.box((0, 0, .06), (.057, .1, .2), Mat("terracotta", lin("#8a4833") * k.u(.65, 1.2), .95, wear=.3, dirt=.8, var=.1, scale=.5), .004, (1, 1, 3))
    else:  # log roll
        for i in range(17):
            r, h = k.u(.02, .026), k.u(.16, .19)
            with k.at((i - 8) * .047, .02 * math.sin(i * .5), 0, k.u(-2, 2), k.u(-2, 2)):
                k.lathe(fillet([(0, 0), (r, 0), (r, h), (0, h)], .003), Mat("wood_grey", k.pick("#8f7f66 #7f7260 #9a8a70"), .9, wear=.4, dirt=.7), 10, least=5)


@kind("river_stones", 4, {"tree_bed": 5, "yard": 3, "sidewalk_home": 1}, "garden")
def river_stones(k):
    n = k.each([9, 5, 16, 7])
    cols = k.each(["#8f8d86 #7a7872 #a39d90 #6f706e", "#d9d6cc #c9c4b6", "#7f7a70 #94603f #6a6c6c #a89a80", "#5f6260 #77766f"]).split()
    for i in range(n):
        s = k.u(.05, .11) if k.n != 1 else k.u(.1, .17)
        if k.n == 2:
            x, y, z = (i - n / 2) * .075 + k.u(-.01, .01), .05 * math.sin(i * .4), 0
            s = k.u(.04, .06)
        elif k.n == 3:  # a little tower
            s = .11 * .8 ** i
            x, y = k.u(-.006, .006), k.u(-.006, .006)
            z = sum(.11 * .8 ** j * .66 for j in range(i)) * 1.04
        else:
            a, q = i * 2.4, .11 * math.sqrt(i) * (1 if k.n == 0 else 1.6)
            x, y, z = q * math.cos(a), q * math.sin(a), 0
        sq, el, sd = k.u(.5, .7) if k.n != 3 else .36, k.u(.72, 1), i + k.seed % 999

        def stone(u, v):
            t, p = u * TAU, v * math.pi
            d = np.column_stack([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), -np.cos(p)])
            return d * (s * (.85 + .35 * vnoise(d, .9, sd, 2)))[:, None] * [1, el, sq]
        with k.at(x, y, z + s * sq * (.75 if k.n != 3 else .9), rx=k.u(-8, 8) if k.n != 3 else 0, rz=k.u(0, 360)):
            k.grid(stone, 14, 9, Mat("concrete", k.pick(cols), .6 if k.n != 1 else .75, wear=0, dirt=.6, var=.15, scale=.4), closed_u=True, solid=True, sharp=90)


@kind("pinwheel", 3, {"tree_bed": 3, "window_sill": 1, "yard": 2}, "ornament")
def pinwheel(k):
    H = k.each([.52, .44, .6])
    cols = k.each([("#c8372c", "#e2b22c", "#2f6fb0", "#3f8a52"), ("#8f9fc0", "#c0c8d8", "#8f9fc0", "#c0c8d8"), ("#d9628f", "#e9e4da", "#d9628f", "#e9e4da")])
    with k.at(rx=k.u(-6, 6), ry=k.u(-9, 9)):
        k.tube([(0, 0, 0), (0, 0, H)], .0042, Mat("wood" if k.n != 1 else "plastic", "#b8996a" if k.n != 1 else "#e4e2dc", .7, dirt=.5), 7)
        with k.at(0, -.012, H - .02, rx=90, rz=k.u(0, 60)):
            n = 4 if k.n != 1 else 8
            for i in range(n):
                with k.at(rz=360 / n * i):
                    R = .1

                    def sail(u, v):  # a corner folded to the hub
                        x, y = v * R * (1 - .0 * u), (u - .0) * R * .75 * v
                        b = u ** 1.5 * v
                        return x * (1 - .55 * b), y * (1 - .35 * b), .004 + .038 * np.sin(np.clip(u * 1.25, 0, 1) * math.pi * .8) * v ** 1.2
                    k.grid(sail, 6, 5, Mat("film" if k.n != 2 else "paper", cols[i % 4], .25, .6 if k.n == 1 else 0, wear=0, dirt=.15, cut=True))
            k.lathe(fillet([(0, .0), (.008, 0), (.009, .014), (0, .018)], .003), Mat("plastic", "#e4e2dc", .4), 10, c=(0, 0, .002))
    k.lathe([(.03, 0), (.018, .006), (0, .008)], Mat("soil", "#3f2f22", dirt=0), 10, detail=True)


@kind("solar_light", 3, {"tree_bed": 4, "yard": 4, "driveway": 2}, "garden", lit=True)
def solar_light(k):
    bk = Mat("plastic" if k.n != 1 else "steel", k.each(["#1c1c1d", "#a9abab", "#6b4a30"]), .45, wear=.4, dirt=.5)
    H = k.each([.36, .33, .42])
    gl = Mat("ceramic", "#d6d8d2", .15, wear=0, dirt=.4)
    with k.at(rx=k.u(-7, 7), ry=k.u(-7, 7)):
        k.tube([(0, 0, 0), (0, 0, H - .09)], .008, bk, 9)
        if k.n == 2:  # little lantern
            for x in (-1, 1):
                for y in (-1, 1):
                    k.beam((x * .03, y * .03, H - .09), (x * .036, y * .036, H), .006, .006, bk, bev=.001)
            k.box((0, 0, H - .092), (.076, .076, .008), bk, .002), k.box((0, 0, H - .045), (.058, .058, .085), gl, .002)
            k.loft([np.column_stack([rrect(q, q, .004, 1), np.full(8, H + z)]) for q, z in ((.092, 0), (.094, .004), (.05, .026), (.02, .032))], bk, sharp=25)
        else:
            k.lathe(fillet([(0, H - .092), (.022, H - .09), (.03, H - .05), (.036, H), (0, H)], .003), gl, 20)
            k.lathe(fillet([(.03, H - .004), (.052, H - .002), (.055, H + .003), (.048, H + .014), (0, H + .018)], .003), bk, 26)
        k.box((0, 0, H + (.0185 if k.n != 2 else .033)), (.034, .034, .002), Mat("ceramic", "#141a2c", .08, dirt=.2), .0005)
        for i in range(3):
            k.lathe(fillet([(.026 + .001 * i, H - .075 + .022 * i), (.03 + .002 * i, H - .074 + .022 * i), (.03 + .002 * i, H - .071 + .022 * i)], .001), bk, 20, detail=True) if k.n == 1 else None


@kind("leaf_litter", 4, {"tree_bed": 8, "sidewalk_home": 5, "stoop": 2, "driveway": 2, "park": 3, "alley": 1}, "nature", far=False)
def leaf_litter(k):
    n, R = k.each([(44, .32), (64, .42), (28, .24), (54, .36)])
    pick = k.each([("litter_0", "leaf_7", "leaf_8"), ("litter_1", "litter_2", "leaf_6"), ("leaf_9", "willow_1", "litter_3"), ("leaf_0", "litter_2", "willow_0")])
    for i in range(n):
        a, q = k.u(0, TAU), R * math.sqrt(k.u(0, 1)) * (1 if k.n != 3 else k.u(.3, 1.2))
        x, y = q * math.cos(a), q * math.sin(a) * (.45 if k.n == 1 else .8)
        nm = pick[i % len(pick)]
        w = k.u(.05, .078)
        m = Mat(label=nm, rough=.75, wear=0, dirt=.2, cut=True, var=.12)
        c, h = k.u(-.1, .9) * w * .2, w * (LABELS[nm]["m"][1] / LABELS[nm]["m"][0])
        t = k.u(-.4, .4)
        if k.lod and i % 3 == 0:
            continue
        if h > w:  # upright on the sheet
            w, h = w * w / h, w
        with k.at(x, y, .0012 + .0003 * i, rx=k.u(-5, 5), ry=k.u(-5, 5), rz=k.u(0, 360)):
            k.grid(lambda u, v: ((u - .5) * w, (v - .5) * h, c * (2 * u - 1) ** 2 + .3 * c * (2 * v - 1) ** 2 + t * .02 * (u - .5) * (v - .5) + .003), 3, 1, m)
    tw = Mat("straw", "#6a5236", .9, wear=0, dirt=.3)
    for i in range(k.each([4, 7, 3, 5])):
        x, y, a, l = k.u(-R, R) * .8, k.u(-R, R) * .5, k.u(0, TAU), k.u(.05, .16)
        k.tube(spline([(x, y, .004), (x + l * .5 * math.cos(a), y + l * .5 * math.sin(a) + .006, .008), (x + l * math.cos(a), y + l * math.sin(a), .004)], 3), .0018, tw, 4, detail=True)
