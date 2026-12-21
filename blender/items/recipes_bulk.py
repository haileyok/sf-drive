"""Household things on the kerb and in front of doors, second lot: big furniture, machines, clothes, shoes, toys."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import bag, book, bottle, bulge, carton, caster, crumple, lump, note, paper_cup, screw, sprig, wheel

BLK = Mat("plastic_grain", "#1b1b1d", .5, wear=.5, dirt=.5)
CHROME = Mat("steel", "#b0b3b5", .3, wear=.2, dirt=.35)
CHIP = Mat("chipboard", "#b59a70", .95, wear=0, dirt=.3)
RUB = Mat("rubber", "#1c1c1d", .85, wear=.1, dirt=.6)
CORD = Mat("rubber", "#1a1a1b", .6, dirt=.4)
BULK = {"kerb_bulk": 6, "sidewalk_home": 2, "alley": 2}


def cord(k, p, d=(.3, .2), r=.0035, m=CORD, plug=True):
    """a mains lead that lies on the ground"""
    p = np.asarray(p, float)
    a, b = k.u(-.1, .1), k.u(-.1, .1)
    P = spline([p, p + [0, .03, 0], [p[0] + d[0] * .15, p[1] + .05, .02], [p[0] + d[0] * .4 + a, p[1] + d[1] * .5 + b, r], [p[0] + d[0] * .8, p[1] + d[1] + a, r], [p[0] + d[0], p[1] + d[1] * .7, r]], 6)
    k.tube(P, r, m, 5)
    if plug:
        k.box(P[-1] + [0, 0, .008], (.03, .02, .018), m, .004, detail=True)


def creased(sd, W, amount=.012):
    """old upholstery: slumps, and folds where people sat"""
    def fn(P):
        Q = P + vnoise3(P, .25, sd, 2) * .018 * np.clip(P[:, 2:3] / .2, 0, 1)
        r = 1 - np.abs(vnoise(P * [.6, 1, 1] + 3, .1, sd + 5, 1) * 2 - 1)
        return Q - (r ** 4 * amount * np.clip((P[:, 2] - .25) / .1, 0, 1))[:, None] * np.array([0, -1, .7])
    return fn


@kind("sofa", 5, BULK, "furniture", scale=(1, 1), budget=8000)
def sofa(k):
    n, W, D = k.each([(3, 2.1, .9), (2, 1.65, .88), (3, 2.0, .85), (2, 1.5, .82), (3, 1.95, .86)])
    m = [Mat("canvas", "#8d8f92", .95, wear=0, dirt=.5, var=.08, scale=1.5), Mat("leather", "#5a3a26", .4, wear=.9, dirt=.35, var=.08), Mat("fleece", "#2f6a6e", .95, wear=0, dirt=.45, var=.1, scale=.7),
         Mat("canvas", "#c3b496", .95, wear=0, dirt=.65, var=.12, scale=1.5), Mat("leather", "#1c1c1e", .42, wear=.7, dirt=.4, var=.06)][k.n]
    aw, ah, bh = k.each([(.15, .60, .82), (.2, .58, .86), (.13, .56, .8), (.18, .62, .88), (.22, .6, .84)])
    piping = m.but(tint=m.tint * .75, wear=.1)
    ft = Mat("wood_finish", k.each(["#8a6238", "#3f2817", "#8a6238", "#5a3a22", "#1c1c1d"]), .4, wear=.7, dirt=.4)
    up = k.n == 3  # stood on its end to save room
    with k.at(**(dict(ry=-90, z=W / 2) if up else {})):
        with k.warp(creased(k.seed % 999, W)):
            k.box((0, 0, .2), (W - .03, D - .04, .2), m, .02, (8, 3, 2))
            for s in (-1, 1):
                k.pillow((s * (W - aw) / 2, -.01, .1 + (ah - .1) / 2), (aw, D - .02, ah - .1), m, min(.06, aw * .4), (2, 7, 4), puff=.012)
            with k.at(0, D / 2 - .1, .28, rx=-7):
                k.pillow((0, 0, (bh - .28) / 2), (W - 2 * aw * .7, .2, bh - .28), m, .06, (12, 1, 4), puff=.01)
            iw = (W - 2 * aw) / n
            for i in range(n):
                x = (i - (n - 1) / 2) * iw
                gone = (k.n == 2 and i == 2) or (k.n == 4 and i == 0)
                if gone:  # bare webbing where the cushion was
                    k.box((x, -.03, .305), (iw - .03, D - .3, .006), Mat("canvas", "#2b2926", .98, wear=0, dirt=.7), 0)
                else:
                    with k.at(x + k.u(-.01, .01), -.08 + k.u(-.03, .02), .372, k.u(-1, 2), k.u(-3, 3), k.u(-2, 2)):
                        k.pillow((0, 0, 0), (iw - .008, D - .2, .14), m, .045, (8, 8, 1), puff=.022)
                        e = rrect(iw - .012, D - .205, .045, 3)
                        for z in (-.052, .052):
                            k.tube(np.column_stack([e, np.full(len(e), z)]), .0042, piping, 4, closed=True, up=(0, 0, 1), detail=True, simplify=False)
                if not (k.n == 4 and i == 0):
                    with k.at(x + k.u(-.015, .015), D / 2 - .27, .43, rx=-13 + k.u(-3, 3), ry=k.u(-4, 4)):
                        k.pillow((0, 0, .2), (iw - .012, .15, .42), m, .055, (7, 1, 7), puff=.035)
        for x in (-1, 1):
            for y in (-1, 1):
                k.lathe(fillet([(0, 0), (.02, 0), (.028, .1), (0, .1)], .004), ft, 10, c=(x * (W / 2 - .09), y * (D / 2 - .09), 0))
        k.decal(f"rip_{k.n % 3}", (W / 2 - aw * .5, -D / 2 + .02, ah * .6), (0, -1, 0), w=.16, h=.2, rot=k.u(60, 120), reach=.12, rough=.95)
        if k.n in (0, 2):  # a stray cushion
            with k.at(-W / 2 + aw + .2, -.12, .56, -62, 8, 12):
                k.pillow((0, 0, 0), (.42, .4, .11), Mat("canvas", ("#c98a2b", "", "#c4b9a4")[k.n], .95, wear=0, dirt=.4), .05, (6, 6, 1), puff=.045, noise=.01)
    if k.n in (0, 4):
        note(k, (0, 1)[k.n == 4], (.1, D / 2 - .37, .66), (0, -1, .22), w=.2, rot=5)
    k.touch((0, -D / 2, .4), .7, .5), k.touch((-W / 2, 0, ah), .3, .7), k.touch((.2, -.1, .45), .35, .4, dirt=True)


def drawer(k, x, z, w, h, d, y, out, m, inner, knob, tilt=0.0):
    """a drawer front with its box, `out` metres open"""
    with k.at(x, y - out, z, rx=tilt):
        k.box((0, 0, 0), (w, .018, h), m, .003, (3, 1, 1), grain=0)
        if out > .02 or tilt:
            for s in (-1, 1):
                k.box((s * (w / 2 - .02), d / 2, -.01), (.012, d, h * .7), inner, .001, grain=1)
            k.box((0, d / 2, -h * .33), (w - .04, d, .006), inner, 0)
        for s in ((-1, 1) if w > .5 else (0,)):
            if knob == "ball":
                with k.at(s * w * .28, -.009, 0, rx=90):
                    k.lathe(fillet([(.012, 0), (.007, .005), (.007, .014), (.016, .022), (.013, .032), (0, .034)], .003), Mat("steel", "#a8823f", .35, wear=.5), 12)
            elif knob == "bar":
                k.tube(fillet([(s * w * .25 - .05, -.009, 0), (s * w * .25 - .05, -.032, 0), (s * w * .25 + .05, -.032, 0), (s * w * .25 + .05, -.009, 0)], .008), .0045, CHROME, 7)
            else:
                k.box((s * w * .0, -.0092, h * .5 - .012), (.12, .002, .022), Mat("rubber", "#141414", 1, wear=0), .001) if s <= 0 else None


@kind("dresser", 5, BULK, "furniture", back=True, scale=(1, 1))
def dresser(k):
    W, D, H = k.each([(.85, .45, .92), (1.45, .46, .74), (.72, .42, 1.18), (.5, .4, 1.1), (.95, .48, .85)])
    m = [Mat("wood_paint", "#e2dccd", .5, wear=1, dirt=.4), Mat("wood_finish", "#7a4a2a", .38, wear=.5, dirt=.3), Mat("wood_paint", "#2b2c2e", .5, wear=.8, dirt=.35), Mat("wood", "#c8a46a", .7, wear=.4, dirt=.35), Mat("wood_paint", "#5f8a86", .5, wear=1, dirt=.4)][k.n]
    inn = Mat("plywood", "#b39a72", .8, wear=.2, dirt=.4)
    cols, rows = k.each([(1, 4), (3, 3), (1, 5), (1, 6), (2, 3)])
    t, z0 = .02, k.each([.09, .2, .06, .04, .1])
    with k.at(rz=k.u(-3, 3), ry=k.each([0, 0, 1.5, 0, -1])):
        for s in (-1, 1):
            k.box((s * (W / 2 - t / 2), 0, z0 + (H - z0) / 2), (t, D, H - z0), m, .002, (1, 2, 4), grain=2)
        k.box((0, -.008, H - t / 2), (W + .03, D + .03, t + .006), m, .004, (4, 2, 1), grain=0), k.box((0, 0, z0 + t / 2), (W - .02, D - .02, t), m, .002), k.box((0, D / 2 - .004, z0 + (H - z0) / 2), (W - .02, .005, H - z0 - .02), Mat("chipboard", "#a88a60", .95, dirt=.4), 0)
        if k.n == 1:
            for x in (-1, 1):
                for y in (-1, 1):
                    k.tube([(x * (W / 2 - .1), y * (D / 2 - .08), z0 + .01), (x * (W / 2 - .06), y * (D / 2 - .05), 0)], [.018, .011], m, 10)
        elif k.n in (0, 4):
            for x in (-1, 1):
                k.box((x * (W / 2 - .03), -D / 2 + .03, z0 / 2), (.05, .05, z0), m, .004), k.box((x * (W / 2 - .03), D / 2 - .03, z0 / 2), (.05, .05, z0), m, .004)
        else:
            k.box((0, .02, z0 / 2), (W - .02, D - .06, z0), m, .002)
        cw, rh = (W - 2 * t) / cols, (H - z0 - 2 * t - .01) / rows
        miss = {0: (0, 1), 2: (0, 2), 4: (1, 0)}.get(k.n)
        for c in range(cols):
            for r in range(rows):
                x, z = (c - (cols - 1) / 2) * cw, z0 + t + .005 + (r + .5) * rh
                if miss == (c, r):
                    k.box((x, 0, z), (cw - .012, D - .06, .008), inn, 0)
                    k.box((x, D / 2 - .012, z), (cw - .01, .004, rh - .01), Mat("rubber", "#0c0b0a", 1, wear=0, dirt=0), 0)
                    continue
                out = k.u(.05, .2) if k.r.random() < .28 else k.u(0, .006)
                drawer(k, x, z, cw - .008, rh - .008, D - .06, -D / 2 + .004, out, m.but(tint=m.tint * k.u(.93, 1.05)), inn, k.each(["ball", "slot", "bar", "slot", "ball"]), k.u(0, 4) if out > .05 else 0)
        if k.n in (0, 3):
            note(k, k.each([2, 0, 0, 5, 0]), (W * .15, -D / 2 - .012, H * .55), (0, -1, 0), w=.16, rot=k.u(-9, 9))
        if k.n == 4:
            k.pillow((-.2, .0, H + .03), (.3, .25, .05), Mat("canvas", "#a8423a", .95, dirt=.3), .02, (4, 4, 1), noise=.015), book(k, 4, .15, .22, .03, .2, .05, H + .013, 20)
        k.touch((0, -D / 2, H), .5, .7), k.touch((W / 2, -D / 2, z0), .3, .9), k.touch((-W / 2, -D / 2, H), .25, .9)


@kind("desk", 4, BULK | {"office_lobby": 1}, "furniture", back=True, scale=(1, 1))
def desk(k):
    W, D, H = k.each([(1.2, .6, .73), (1.3, .62, .75), (1.1, .5, .74), (1.4, .7, .72)])
    if k.n in (0, 3):  # laminate top on steel legs
        top = Mat("wood_paint", "#e3dfd4", .4, wear=.6, dirt=.4) if k.n == 0 else Mat("wood", "#c39a62", .6, wear=.5, dirt=.35)
        st = Mat("paint", "#2b2d30" if k.n == 0 else "#b9bcbb", .45, wear=.6, dirt=.4)
        k.box((0, 0, H - .013), (W, D, .026), top, .003, (5, 3, 1), grain=0)
        k.box((0, -D / 2 - .0004, H - .013), (W - .1, .0012, .024), CHIP, 0) if k.n == 0 else None
        for x in (-1, 1):
            k.tube(fillet([(x * (W / 2 - .06), -D / 2 + .05, 0), (x * (W / 2 - .06), -D / 2 + .05, H - .05), (x * (W / 2 - .06), D / 2 - .05, H - .05), (x * (W / 2 - .06), D / 2 - .05, 0)], .03), .014, st, 9)
        k.box((0, D / 2 - .06, H - .07), (W - .14, .02, .05), st, .003)
        if k.n == 3:  # a drawer unit under it
            for i in range(3):
                drawer(k, W / 2 - .28, .12 + i * .17, .38, .16, .45, -D / 2 + .06, (.12, 0, 0)[i], Mat("paint", "#c9ccca", .5, wear=.6, dirt=.4), Mat("steel", "#8d8f90", .5), "bar")
            k.box((W / 2 - .28, .02, .3), (.4, D - .12, .56), Mat("paint", "#b9bcba", .5, wear=.6, dirt=.4), .003)
        for i in range(2):
            k.decal(f"stick_{(3, 6)[i]}", (W * .3 - i * .14, -.1, H), (0, 0, 1), (0, 1, 0), w=.07, flat=True, rot=k.u(0, 360), detail=True)
    else:  # wood, with a pedestal of drawers
        m = Mat("wood_finish", "#6a4226", .4, wear=.7, dirt=.35) if k.n == 1 else Mat("wood_paint", "#cfd8d2", .5, wear=1, dirt=.45)
        k.box((0, 0, H - .014), (W, D, .028), m, .005, (5, 3, 1), grain=0)
        px = W / 2 - .2
        k.box((px, .0, H / 2 - .02), (.36, D - .08, H - .1), m, .003, (1, 2, 3), grain=2)
        for i in range(3):
            drawer(k, px, .13 + i * .2, .34, .185, D - .16, -D / 2 + .032, (0, .16, 0)[i] if k.n == 1 else 0, m.but(tint=m.tint * k.u(.92, 1.05)), Mat("plywood", "#b39a72", .8), "ball")
        k.box((-W * .12, -D / 2 + .05, H - .08), (W - .5, .018, .1), m, .002, grain=0), k.box((0, D / 2 - .03, H * .6), (W - .06, .012, H * .5), m, .001, grain=0)
        for y in (-1, 1):
            k.tube([(-W / 2 + .04, y * (D / 2 - .05), H - .03), (-W / 2 + .04, y * (D / 2 - .05), 0)], [.022, .015], m, 8)
        if k.n == 2:
            note(k, 3, (-.1, -D / 2 + .038, H - .09), (0, -1, 0), w=.15, rot=-6)
    k.touch((0, -D / 2, H), .6, .7)


@kind("bed_frame", 4, BULK, "furniture", back=True, scale=(1, 1))
def bed_frame(k):
    """taken apart and leant on the wall"""
    m = [Mat("wood", "#c29a62", .65, wear=.4, dirt=.35), Mat("paint", "#26272a", .45, wear=.7, dirt=.4), Mat("wood_finish", "#5a3822", .4, wear=.6, dirt=.35), Mat("canvas", "#8f8a80", .95, wear=0, dirt=.4, scale=1.4)][k.n]
    W = k.each([1.45, 1.4, 1.6, 1.58])
    with k.at(0, .10, 0, rx=-7):
        if k.n == 0:  # slatted headboard
            for s in (-1, 1):
                k.box((s * (W / 2 - .03), 0, .5), (.055, .045, 1.0), m, .004, (1, 1, 3), grain=2)
            for i in range(5):
                k.box((0, 0, .42 + i * .125), (W - .08, .018, .095), m.but(tint=m.tint * k.u(.88, 1.1)), .003, grain=0)
        elif k.n == 1:  # wrought iron
            k.tube(spline([(-W / 2, 0, 0), (-W / 2, 0, .85), (-W * .3, 0, 1.12), (0, 0, 1.2), (W * .3, 0, 1.12), (W / 2, 0, .85), (W / 2, 0, 0)], 5), .014, m, 9), k.tube([(-W / 2, 0, .45), (W / 2, 0, .45)], .011, m, 8)
            for i in range(9):
                x = (i - 4) * W / 10
                k.tube([(x, 0, .45), (x, 0, 1.17 - .55 * (abs(x) / W) ** 1.6 * 1.6)], .006, m, 6)
            for s in (-1, 1):
                k.lathe(fillet([(0, -.03), (.022, -.02), (.026, 0), (.022, .02), (0, .03)], .008), Mat("steel", "#a8823f", .35, wear=.5), 12, c=(s * W / 2, 0, .87))
        elif k.n == 2:  # panelled
            k.box((0, 0, .55), (W, .03, 1.1), m, .006, (4, 1, 3), grain=0), k.box((0, -.02, 1.1), (W + .06, .08, .045), m, .008, grain=0)
            for i in range(3):
                k.box(((i - 1) * W * .31, -.018, .72), (W * .27, .012, .5), m.but(tint=m.tint * 1.15), .006, grain=0)
        else:  # upholstered with buttons
            knots = [((i - 3) * W / 7.5 + (.1 if j % 2 else 0), .55 + j * .2) for i in range(7) for j in range(3)]
            def tuft(P):
                Q = P.copy()
                for x, z in knots:
                    d = np.hypot(P[:, 0] - x, P[:, 2] - z)
                    Q[:, 1] += (P[:, 1] < 0) * (.03 * np.exp(-(d / .045) ** 2) + .008 * np.exp(-(d / .1) ** 2))
                return Q
            with k.warp(tuft):
                k.pillow((0, 0, .65), (W, .09, 1.2), m, .035, (30, 1, 22))
            for x, z in knots:
                with k.at(x, -.018, z, rx=90):
                    k.lathe([(.013, 0), (.01, .006), (0, .008)], m.but(tint=m.tint * .7), 8, detail=True)
    sl = Mat("wood", "#c6a878", .8, wear=.3, dirt=.4)
    for i, s in enumerate((-1, 1)):  # side rails, slats in a bundle, bolts in a bag
        with k.at(s * W * .3 + .1, -.12 - .05 * i, .0, rx=-10, ry=s * 3 + 4):
            k.box((0, 0, .98), (.14, .022, 1.94), m if k.n != 3 else Mat("wood", "#b08c5a", .8), .003, (1, 1, 5), grain=2)
    for i in range(9):
        with k.at(-W * .18 + k.u(-.02, .02) + (i % 3) * .075, -.13 - (i // 3) * .014, 0, rx=-11 + k.u(-.6, .6), ry=k.u(-1.5, 1.5) - 2):
            k.box((0, 0, .7), (.065, .011, 1.4), sl.but(tint=sl.tint * k.u(.85, 1.12)), .001, grain=2)
    if k.n in (0, 2):
        note(k, 4 if k.n else 6, (.05, -.04 if k.n else -.03, .72), (0, -1, .1), w=.18, rot=k.u(-8, 8))


@kind("coffee_table", 4, BULK | {"cafe": 1}, "furniture")
def coffee_table(k):
    H = k.each([.42, .4, .45, .38])
    if k.n == 0:  # round on hairpins
        m = Mat("wood", "#a9774a", .55, wear=.6, dirt=.35)
        k.prism(circle(.4, 44)[:, :2], H - .032, H, m, bev=.005, grain=0, sharp=35)
        for i in range(3):
            a = i * TAU / 3 + .4
            for s in (-1, 1):
                c, d = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
                k.tube([c * .27 + d * s * .045 + [0, 0, H - .035], c * .37 + d * s * .006 + [0, 0, .008], c * .37 + [0, 0, .004]], .005, Mat("paint", "#1c1c1e", .45, wear=.4), 6)
        with k.at(.1, -.08, H):
            paper_cup(k, "cup_1", lid=False)
        k.tube(circle(.043, 26, H + .0004, -.12, .1), .0022, Mat("paper", "#5a3a20", .9, wear=0), 4, closed=True, up=(0, 0, 1), flat=.2, detail=True)
    elif k.n == 1:  # oak with a shelf
        m = Mat("wood_finish", "#8a5a30", .4, wear=.7, dirt=.35)
        k.box((0, 0, H - .016), (1.05, .58, .032), m, .007, (5, 3, 1), grain=0), k.box((0, 0, .13), (.94, .47, .018), m, .003, grain=0)
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * .47, y * .24, (H - .03) / 2), (.05, .05, H - .03), m, .005, (1, 1, 2), grain=2)
            k.box((x * .47, 0, H - .06), (.02, .43, .06), m, .002, grain=1)
        for i in range(4):
            book(k, 3 + i, .21, .28, .012, -.2 + k.u(-.02, .02), 0, .139 + i * .0125, k.u(-8, 8))
    elif k.n == 2:  # tiled top in an iron frame
        fr = Mat("rust", "#4a3c34", .7, .5, wear=.4)
        k.box((0, 0, H - .014), (.62, .62, .012), Mat("plywood", "#8a7350", .9), 0)
        for i in range(5):
            for j in range(5):
                k.box(((i - 2) * .118, (j - 2) * .118, H - .003), (.113, .113, .01), Mat("ceramic", k.pick("#2f6a86 #d9d2bc #c98a2b #2f6a86 #d9d2bc"), .15, wear=.1, dirt=.35, var=.1), .0015, inset=0)
        for s in (-1, 1):
            k.box((s * .305, 0, H - .01), (.018, .63, .03), fr, .002), k.box((0, s * .305, H - .01), (.63, .018, .03), fr, .002)
            for y in (-1, 1):
                k.tube(spline([(s * .29, y * .29, H - .02), (s * .3, y * .3, .25), (s * .24, y * .24, .12), (s * .3, y * .3, 0)], 5), .008, fr, 7)
    else:  # white, square, bruised
        m = Mat("wood_paint", "#e6e2d8", .4, wear=1, dirt=.45)
        k.box((0, 0, H - .025), (.55, .55, .05), m, .003, (3, 3, 1))
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * .25, y * .25, (H - .05) / 2), (.05, .05, H - .05), m, .002, (1, 1, 2))
        k.decal(None, (.24, -.275, H - .025), (0, -1, 0), w=.09, h=.05, layer="chipboard", tint="#b59a70", flat=True), note(k, 1, (-.05, 0, H + .001), (0, 0, 1), w=.17, up=(0, 1, 0), rot=12)
    k.touch((0, 0, H), .4, .5)


@kind("plastic_drawers", 3, BULK, "furniture")
def plastic_drawers(k):
    W, D = .36, .4
    n = k.each([3, 4, 5])
    fr = Mat("plastic", k.each(["#e9e7e0", "#1f2022", "#e9e7e0"]), .4, wear=.4, dirt=.4)
    dr = Mat("plastic", k.each(["#c9d3d6", "#aeb8bb", "#d9a8bd"]), .22, wear=.3, dirt=.35)
    z = .0
    for i in range(4):
        caster(k, (i % 2 - .5) * .28, (i // 2 - .5) * .32, .06, .02, k.u(0, 360))
    with k.at(ry=k.each([0, -1.5, 2])):
        z = .06
        for i in range(n):
            h = .19 if n < 5 else .155
            for s in (-1, 1):
                k.box((s * (W / 2 - .006), 0, z + h / 2), (.012, D, h), fr, .002), k.box((s * (W / 2 - .012), -D / 2 + .012, z + h / 2), (.024, .024, h), fr, .006)
            k.box((0, 0, z + h - .006), (W, D, .012), fr, .003)
            out = (0, .13, 0, .05, 0)[(i + k.n) % 5]
            with k.at(0, -out, z + .008, rx=out * 10):
                hh = h - .028
                for s in (-1, 1):
                    k.box((s * (W / 2 - .02), 0, hh / 2), (.003, D - .03, hh), dr, 0), k.box((0, s * (D / 2 - .014), hh / 2), (W - .04, .003, hh), dr, 0)
                k.box((0, 0, .002), (W - .04, D - .03, .003), dr, 0), k.box((0, -D / 2 + .004, hh - .012), (W - .03, .026, .018), dr, .006)
                k.pillow((0, .02, hh * .42), (W - .06, D - .06, hh * .75), Mat("canvas", k.pick("#7a4a5a #46586a #a99a78 #3a4a3a #b5533a"), .95, wear=0, dirt=.2, var=.25), .03, (6, 6, 2), noise=.03)
            z += h
        if k.n == 1:
            crumple(k, (.05, 0, z + .04), .05, "#d9d5c8")


@kind("picture_stack", 3, {"kerb_bulk": 5, "sidewalk_home": 2, "sidewalk_shop": 1}, "ornament", back=True)
def picture_stack(k):
    n = k.each([4, 3, 5])
    for i in range(n):
        q = n - 1 - i
        w, h = ((.62, .8), (.5, .64), (.42, .54), (.36, .3), (.3, .4))[(i + k.n) % 5]
        art = ("poster_2", "flyer_3", "poster_4", "mirror_1", "poster_0", "menu_1")[(i * 2 + k.n) % 6]
        m = [Mat("wood_finish", "#3f2a1c", .4, wear=.6), Mat("wood", "#b8925a", .6, wear=.4), Mat("paint", "#17181a", .4, wear=.6), Mat("paint", "#b5924a", .35, .7, wear=.7)][(i + k.n) % 4]
        with k.at((-1) ** i * .06 * i, .02 - i * .035, 0, rx=-(9 + i * 1.2), ry=k.u(-1.5, 1.5), rz=k.u(-2, 2)):
            t = .035 if (i + k.n) % 4 != 2 else .018
            for s in (-1, 1):
                k.beam((s * (w / 2 - t / 2), 0, 0), (s * (w / 2 - t / 2), 0, h), t, .02, m, (0, 1, 0), .004), k.beam((-w / 2 + t, 0, t / 2 if s < 0 else h - t / 2), (w / 2 - t, 0, t / 2 if s < 0 else h - t / 2), t, .02, m, (0, 1, 0), .004)
            k.box((0, .005, h / 2), (w - t, .003, h - t), Mat("cardboard", "#8a7350", .95), 0)
            k.box((0, .002, h / 2), (w - 2 * t + .002, .002, h - 2 * t + .002), Mat("paper", "#e9e4d6", .9, wear=0, dirt=.15), 0)
            mat = .0 if art.startswith("mirror") or i % 2 else .045
            k.decal(art, (0, .0005, h / 2), (0, -1, 0), w=w - 2 * t - 2 * mat, h=h - 2 * t - 2 * mat, flat=True, rough=.12, wear=0, dirt=.12)


GARMENTS = {  # which cells of a sheet belong to the piece, u across, v up; and its size
    "shirt": (.86, .7, lambda u, v: (np.abs(u - .5) < .29) | (v > .72 - .25 * (np.abs(u - .5) - .29))),
    "jumper": (1.25, .66, lambda u, v: (np.abs(u - .5) < .21) | ((v > .74 - .5 * (np.abs(u - .5) - .21)) & (v < 1.02 - .35 * (np.abs(u - .5) - .1)))),
    "jeans": (.52, 1.02, lambda u, v: (v > .72) | (np.abs(u - .5) > .03 + .06 * (.72 - v))),
    "towel": (.62, 1.0, lambda u, v: u < 2),
    "shorts": (.5, .48, lambda u, v: (v > .5) | (np.abs(u - .5) > .03)),
}


def garment(k, key, what, at, heap, fold=.62, turn=0.0, drop=.05, seed=0, frames=46):
    """let a piece of clothing fall on what lies there already -> points, faces, uv in metres"""
    w, h, on = GARMENTS[what]
    nu, nv = max(8, int(round(w / .032))), max(8, int(round(h / .032)))
    u, v = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)))
    j, i = (a.ravel() for a in np.meshgrid(np.arange(nu), np.arange(nv)))
    a = i * (nu + 1) + j
    F = np.stack([a, a + 1, a + nu + 2, a + nu + 1], -1)[on((j + .5) / nu, (i + .5) / nv)]
    use = np.unique(F)
    new = np.full(len(u), -1)
    new[use] = np.arange(len(use))
    F, u, v = new[F], u[use], v[use]
    x, y = (u - .5) * w, (v - .5) * h
    q = np.column_stack([x, y, 0 * x])
    P = q * [fold, fold, 1] + vnoise3(q, .22, seed, 2) * [.05, .05, .11]  # gathered up, as it leaves the hand
    c, s_ = math.cos(turn), math.sin(turn)
    top = max((float(b[np.hypot(b[:, 0] - at[0], b[:, 1] - at[1]) < .3][:, 2].max(initial=0)) for b, _ in heap), default=0)
    P = np.column_stack([at[0] + P[:, 0] * c - P[:, 1] * s_, at[1] + P[:, 0] * s_ + P[:, 1] * c, P[:, 2] - P[:, 2].min() + top + drop])
    P = k.cloth(key, P, F, collide=heap, frames=frames, mass=.35, tension=12, bend=.25, thickness=.005)
    return P, F, np.column_stack([x, y])


@kind("clothes_heap", 4, {"kerb_bulk": 5, "sidewalk_home": 2, "alley": 3, "encampment": 3, "bus_stop": 1}, "clothes", budget=7500)
def clothes_heap(k):
    """garments thrown on each other, each let fall on the ones before"""
    what = k.each([["jeans", "shirt", "towel", "jumper", "shirt", "jeans", "shirt", "shorts"], ["jumper", "shirt", "jeans", "shirt"], ["towel", "jumper", "jeans", "shirt", "jumper", "shirt", "shorts", "jeans", "shirt"], ["jeans", "shirt"]])
    cols = k.each([["#2c3e55", "#7a3a36", "#c9c2b2", "#4a5a48", "#1d1e21", "#34465a", "#a5763a", "#6a6f78"], ["#6b6a70", "#c9c3b4", "#33495f", "#7c4038"],
                   ["#8f8a7c", "#5b6b7a", "#27323f", "#a05238", "#20262e", "#c9c0ac", "#3f5a4e", "#3d5270", "#86606f"], ["#3a5274", "#a9a498"]])
    R = k.each([.2, .24, .23, .18])
    heap, sd = [], k.seed % 9999
    for i, w in enumerate(what):
        a, d = i * 2.4 + k.u(-.5, .5), R * math.sqrt((i % 4) / 3) * k.u(.8, 1.1)
        t = k.u(0, TAU)
        P, F, uv = garment(k, f"g{i}", w, (d * math.cos(a), d * math.sin(a)), heap, k.u(.5, .72), t, seed=sd + i * 31)
        heap.append((P, F))
        m = Mat("canvas" if w in ("jeans", "shorts") or i % 2 else "fleece", cols[i], .95, wear=0, dirt=.4, var=.06, scale=.5, cut=True, dust=.15)
        tint = None
        if w == "shirt" and i % 3 == 1:
            base = lin(cols[i])
            tint = np.where((np.sin(uv[:, 1] * 105) > .25)[:, None], base, base * .3 + .02)
        if tint is None:
            k.soft(P, F, m, uv[F].reshape(-1, 2), target=int(7000 / max(6, len(what))))
        else:
            k.add(P, F, m, uv[F].reshape(-1, 2), sharp=180, solid=False, tint=tint)
    for j in range(k.each([2, 1, 3, 1])):  # shoes that came with them
        a = -1.9 + j * .75 + k.u(-.2, .2)
        with k.at((R + .3) * math.cos(a), (R + .27) * math.sin(a), 0, 0, 0, k.u(0, 360)):
            _shoe(k, Mat("canvas", k.pick("#c9c5ba #2a2b2e #7a3a34"), .9, wear=0, dirt=.6), 60 + j)


def _shoe(k, m, seed=0, L=.285, sole="#e6e2d6", lace="#e9e6dc", high=False, cap=None):
    """a trainer, toe towards -y"""
    so = Mat("rubber", sole, .8, wear=.3, dirt=.7)

    def out(t, g=0.0):  # half width along the sole, t = 0 heel ... 1 toe; both ends round
        t = np.asarray(t, float)
        w = np.interp(t, [0, .1, .25, .42, .6, .72, .82, 1], [.030, .032, .031, .030, .039, .044, .043, .036])
        w = w * np.sqrt(np.clip(1 - np.clip((.11 - t) / .11, 0, 1) ** 2.2, 0, 1)) * np.sqrt(np.clip(1 - np.clip((t - .8) / .2, 0, 1) ** 2.4, 0, 1))
        return w + g * (w > 0)
    mid = lambda t: .011 * np.sin(np.clip((t - .1) * 3.0, 0, 3)) - .004 * np.clip((t - .75) / .25, 0, 1)
    dense = lambda n: .5 - .5 * np.cos(np.linspace(0, math.pi, n))
    t = dense(17)
    e = np.concatenate([np.column_stack([out(t, .003), L * (.5 - t)]), np.column_stack([-out(t[1:-1][::-1], .003), L * (.5 - t[1:-1][::-1])])])
    e[:, 0] += mid(.5 - e[:, 1] / L)
    zt = lambda y: np.interp(.5 - y / L, [0, .5, .85, 1], [.031, .025, .023, .028])
    zb = lambda y: np.interp(.5 - y / L, [0, .7, 1], [0, 0, .011])
    k.loft([np.column_stack([e * s, z(e[:, 1])]) for s, z in ((.96, zb), (1.0, lambda y: zb(y) + .004), (1.0, lambda y: zt(y) - .003), (.97, zt))], so, sharp=40)
    T = [0, .06, .2, .33, .42, .55, .68, .8, .9, 1]
    H = [.062, .068, .056, .056, .066, .060, .048, .036, .030, .022]
    if high:
        H = [.118, .122, .116, .108, .088, .066, .050, .037, .030, .022]

    def up(u, v):
        q, a = .5 - .5 * np.cos(v * math.pi), (u - .5) * math.pi * 1.02
        w = out(q) * 1.0 + .0005
        r = np.sqrt(np.clip(1 - np.clip((q - .84) / .16, 0, 1) ** 2.6, 0, 1))
        h = np.interp(q, T, H) * (.25 + .75 * r)
        lean = .010 * np.clip((.12 - q) / .12, 0, 1) * np.clip(np.cos(a), 0, 1)  # the heel leans back over the sole
        x = np.sin(a) * w * (1 - .10 * np.cos(a) ** 2)
        z = .024 + h * np.clip(np.cos(a), 0, 1) ** .6
        y = L * (.5 - q) - lean
        crease = .0025 * np.sin(q * 160) * np.exp(-((q - .7) / .05) ** 2) * np.clip(np.cos(a) - .3, 0, 1)
        return np.column_stack([x + mid(q), y, z + crease + .002 * (vnoise(np.column_stack([x, y, z]), .03, seed) - .5)])
    base = m.tint
    tint = None
    if cap:  # rubber toe
        tint = lambda u, v: np.where((v > .80)[:, None], lin(cap), base)
    k.grid(up, 16, 20, m, keep=lambda u, v: ~((np.abs(u - .5) < .25) & (v < .43)), thick=.003, tint=tint)
    dark = Mat("canvas", "#2a2826", .98, wear=0, dirt=.2)
    k.grid(lambda u, v: np.column_stack([(u - .5) * .05 + .006, L * (.5 - .04 - v * .36), .036 + 0 * u]), 2, 3, dark)
    k.grid(lambda u, v: np.column_stack([(u - .5) * (.034 + .010 * (1 - v)) + .010, L * (.5 - .345 - .26 * v), .024 + np.interp(v, [0, .35, 1], [H[3] + (.030 if high else .034), H[4] + .008, H[5] - .003]) - .010 * (2 * u - 1) ** 2]), 4, 4, m.but(tint=m.tint * .8), thick=.004)
    la = Mat("straw", lace, .9, wear=0, dirt=.4)
    for i in range(4):
        q = .43 + i * .052
        y, z = L * (.5 - q), np.interp(q, T, H) + .0275
        k.tube([(-.020 + .01, y, z - .006), (.01, y + .004 * (-1) ** i, z + .002), (.031, y, z - .006)], .0022, la, 4, flat=.6, detail=True)
    y, z = L * .08, np.interp(.42, T, H) + .030
    for s in (-1, 1):
        k.tube(spline([(.01, y, z), (.01 + s * .02, y + .010, z + .008), (.01 + s * .032, y - .006, z - .006), (.01 + s * .012, y - .004, z)], 4), .0018, la, 4, detail=True), k.tube(spline([(.01, y, z), (.01 + s * .026, y - .018, z - .008), (.01 + s * .040, y - .032, z - .034)], 4), .0018, la, 4, detail=True)


@kind("sneakers", 5, {"stoop": 7, "sidewalk_home": 1, "kerb_bulk": 1, "balcony": 2, "yard": 1}, "shoes")
def sneakers(k):
    c = k.each([[("#e9e5da", "#efece2")], [("#1d1e21", "#e9e5da")], [("#9a2f28", "#e9e5da"), ("#c9b48c", "#6a4a30")], [("#3a5a7a", "#d9d5c8"), ("#e3a9b8", "#efece2"), ("#5a6b4a", "#c9b98a")], [("#6a5136", "#2a2622")]])
    for i, (u, s) in enumerate(c):
        m = Mat("canvas" if k.n != 4 else "leather", u, .9 if k.n != 4 else .6, wear=.2, dirt=.5 + .3 * (k.n == 4), scale=.4)
        x = (i - (len(c) - 1) / 2) * .27
        for q in (-1, 1):
            tip = k.n == 1 and q == 1
            with k.at(x + q * .056 + (.05 if tip else 0), k.u(-.02, .02) - (.1 if tip else 0), .046 if tip else 0, 0, 82 if tip else 0, k.u(-9, 9) + (40 if tip else 0)):
                with k.at(s_=(1, 1, .92, .78, 1.05)[k.n] * (1 if i != 1 or k.n != 3 else .7)):
                    _shoe(k, m, i * 7 + q, sole=s, cap="#e6e2d6" if (k.n, i) in ((1, 0), (3, 0), (2, 0)) else None, lace=("#e9e6dc", "#e9e6dc", "#e9e6dc", "#e9e6dc", "#a8823f")[k.n], high=k.n in (2, 4))


# ------------------------------------------------------------------ machines
@kind("microwave", 3, BULK, "electronics")
def microwave(k):
    W, D, H = k.each([(.5, .36, .29), (.52, .4, .31), (.46, .34, .27)])
    c = k.each(["#1b1c1e", "#dcd9d0", "#a9acad"])
    m = Mat("paint" if k.n != 2 else "steel", c, .45, wear=.5, dirt=.45)
    with k.at(ry=k.each([0, 2, 0]), rz=k.u(-5, 5)):
        k.box((0, 0, .015 + H / 2), (W, D, H), m, .006, (3, 2, 2))
        for x in (-1, 1):
            for y in (-1, 1):
                k.lathe([(.014, 0), (.014, .016), (0, .016)], BLK, 8, c=(x * (W / 2 - .05), y * (D / 2 - .05), 0))
        z = .015 + H / 2
        dw = W * .74
        op = k.n == 1
        with k.at(-W / 2 + .004, -D / 2 - .001, 0, rz=-68 if op else 0):
            k.box((dw / 2, -.012, z), (dw, .024, H - .016), m, .005)
            k.box((dw / 2 - .012, -.0246, z), (dw - .1, .002, H - .09), Mat("ceramic", "#0b0c0d", .08, wear=0, dirt=.25), .001)
            k.tube(fillet([(dw - .03, -.024, z - H * .32), (dw - .03, -.052, z - H * .32), (dw - .03, -.052, z + H * .32), (dw - .03, -.024, z + H * .32)], .012), .007, m.but(tint=m.tint * .8), 8)
        k.decal(f"panel_oven_{0 if k.n == 0 else 1}", (W / 2 - W * .125, -D / 2 - .0012, z), (0, -1, 0), w=W * .22, h=H * .92, flat=True, rough=.35)
        if op:  # the cavity and its plate
            k.box((-W * .12, -D / 2 - .0008, z), (dw - .05, .0012, H - .05), Mat("rubber", "#141312", 1, wear=0, dirt=.2), 0), k.lathe(fillet([(0, 0), (.13, 0), (.135, .008), (0, .004)], .001), Mat("ceramic", "#b9c4c4", .08), 26, c=(-.35, -.32, .0)) if k.n == 1 else None
        for i in range(8):
            k.box((W / 2 + .0002, -D * .1 + i * .018, .015 + H * .75), (.001, .006, .05), Mat("rubber", "#0c0c0c", 1, wear=0), 0, detail=True)
        note(k, (3, 0, 7)[k.n], (-W * .1, -D / 2 - .028, z + .02) if not op else (0, 0, .016 + H), (0, -1, 0) if not op else (0, 0, 1), w=.15, rot=k.u(-10, 10), up=(0, 0, 1) if not op else (0, 1, 0))
    cord(k, (W * .3, D / 2, .06), (.2, .12))


@kind("mini_fridge", 4, BULK, "electronics", back=True, scale=(1, 1))
def mini_fridge(k):
    W, D, H = k.each([(.48, .5, .84), (.55, .55, 1.25), (.48, .5, .52), (.6, .62, 1.55)])
    m = Mat("paint", k.each(["#e4e1d8", "#1c1d1f", "#c9ccca", "#cfe0d6"]), .3, wear=.6, dirt=.5, fade=.1)
    seal = Mat("rubber", "#8d8b85", .9, dirt=.7)
    hollow = {0: (.03, H), 3: (.03, H * .66)}.get(k.n)
    z0 = hollow[1] if hollow else .03
    if z0 < H - .1:
        k.box((0, .03, z0 + (H - z0) / 2), (W, D - .07, H - z0), m, .008, (2, 2, 4))
    if hollow:
        a, b = hollow
        for s in (-1, 1):
            k.box((s * (W / 2 - .02), .03, (a + b) / 2), (.04, D - .07, b - a), m, .006, (1, 2, 3))
        k.box((0, D / 2 - .03, (a + b) / 2), (W - .07, .05, b - a - .02), m, .003)
        for z in (a + .02, b - .02):
            k.box((0, .03, z), (W - .07, D - .075, .04), m, .004)
    k.box((0, .02, .02), (W - .04, D - .12, .04), BLK, .003)
    doors = [(.045, H)] if k.n in (0, 2) else [(.045, H * .66), (H * .66 + .008, H)]
    for i, (a, b) in enumerate(doors):
        op = (k.n == 0 or (k.n == 3 and i == 0)) and 58 + 40 * (k.n == 3)
        with k.at(-W / 2, -D / 2 + .062, 0, rz=-op if op else k.u(-1, 0)):
            k.box((W / 2, -.03, (a + b) / 2), (W, .05, b - a), m, .012, (3, 1, 4)), k.box((W / 2, .0, (a + b) / 2), (W - .03, .012, b - a - .03), seal, .004)
            if op:
                k.box((W / 2, .008, (a + b) / 2), (W - .07, .008, b - a - .08), Mat("plastic", "#e9e7e0", .4, dirt=.5), .004)
                for z in (.3, .62):
                    k.box((W / 2, .035, a + (b - a) * z), (W - .1, .05, .06), Mat("plastic", "#dfe3e2", .3, dirt=.4), .006)
            k.box((W - .03, -.066, a + (b - a) * (.8 if i == 0 else .25)), (.022, .026, min(.22, (b - a) * .4)), Mat("plastic", "#b9bab6" if k.n != 1 else "#2a2b2d", .4, wear=.4), .006)
            if not op:
                for q in range(3):
                    k.decal(f"stick_{(q * 3 + k.n) % 12}", (W * k.u(.25, .75), -.0555, a + (b - a) * k.u(.25, .85)), (0, -1, 0), w=.06, flat=True, rot=k.u(-25, 25))
        if op:  # empty inside
            inn = Mat("plastic", "#d5d4cb", .45, wear=0, dirt=.6, dust=.2)
            y0, y1, x1, za, zb = -D / 2 + .068, D / 2 - .056, W / 2 - .041, a + .042, b - .042
            k.box((0, y1, (za + zb) / 2), (2 * x1, .003, zb - za), inn, 0), k.box((0, (y0 + y1) / 2, za), (2 * x1, y1 - y0, .003), inn, 0), k.box((0, (y0 + y1) / 2, zb), (2 * x1, y1 - y0, .003), inn, 0)
            k.box((0, y1 - .09, za + .06), (2 * x1, .18, .12), inn, .008)  # hump over the compressor
            for s in (-1, 1):
                k.box((s * x1, (y0 + y1) / 2, (za + zb) / 2), (.003, y1 - y0, zb - za), inn, 0)
            st = Mat("steel", "#b5b8b8", .3)
            for i_, z in enumerate(np.linspace(za + .2, zb - .15, 3 if b - a > .6 else 2)):
                tilt = -.05 if i_ == 1 else 0  # one shelf has slipped
                for y in (y0 + .02, y1 - .02):
                    k.tube([(-x1, y, z + tilt), (x1, y, z)], .003, st, 5)
                for x in np.linspace(-x1 + .03, x1 - .03, 9):
                    zz = z + tilt * (.5 - x / x1 / 2)
                    k.tube([(x, y0 + .02, zz + .003), (x, y1 - .02, zz + .003)], .0016, st, 4, detail=True)
    note(k, 5, (.05, .03, H + .001), (0, 0, 1), w=.16, up=(0, 1, 0)) if k.n == 2 else None
    cord(k, (W * .3, D / 2 - .01, .08), (.25, -.1))
    k.touch((0, -D / 2, H * .5), .5, .5), k.touch((0, -D / 2, 0), .4, .8, dirt=True)


@kind("washer", 3, BULK, "electronics", back=True, scale=(1, 1))
def washer(k):
    W, D, H = .69, .66, .92
    m = Mat("paint", k.each(["#e9e7e0", "#dcd8cb", "#e9e7e0"]), .3, wear=.6, dirt=.5, fade=.1)
    with k.at(ry=k.each([0, 0, 1])):
        k.box((0, 0, .03 + (H - .03) / 2), (W, D, H - .03), m, .012, (3, 2, 4)), k.box((0, 0, .02), (W - .06, D - .06, .04), BLK, .003)
        if k.n in (0, 2):  # top loader with a console
            k.box((0, -.04, H + .004), (W - .02, D - .14, .012), m, .008), k.box((0, -D / 2 + .05, H + .013), (.2, .02, .01), m, .004)
            with k.frame([[0, 0, 1, 0], [1, 0, 0, D / 2 - .1], [0, 1, 0, H], [0, 0, 0, 1]]):
                k.prism([(0, 0), (.1, 0), (.1, .16), (.06, .16)], -W / 2, W / 2, m, .006)
            with k.at(0, D / 2 - .1 + .03, H + .08, rx=-20.6):
                k.decal("panel_wash", (0, -.0008, 0), (0, -1, 0), w=W * .93, h=.125, flat=True, rough=.35)
                for x in (260, 380, 520):
                    with k.at((x / 600 - .5) * W * .93, -.001, .006, rx=90):
                        k.lathe(fillet([(.026, 0), (.024, .018), (0, .02)], .003), CHROME, 16), k.box((0, .01, .021), (.004, .022, .004), BLK, .001, detail=True)
        else:  # front loader, door ajar
            k.box((0, -D / 2 - .003, H - .07), (W - .02, .008, .11), Mat("plastic", "#d5d3cb", .4, dirt=.4), .003)
            for i in range(5):
                k.box((-.1 + i * .06, -D / 2 - .009, H - .07), (.035, .006, .014), BLK, .002, detail=True)
            with k.at(.24, -D / 2 - .006, H - .07, rx=90):
                k.lathe(fillet([(.035, 0), (.033, .022), (0, .024)], .004), CHROME, 20)
            c = (0, -D / 2, .47)
            with k.at(*c, rx=90):
                k.lathe(fillet([(.215, -.002), (.215, .012), (.185, .014), (.17, -.0), (.165, .001), (0, .001)], .003), Mat("steel", "#9a9d9e", .35, wear=.2), 36), k.lathe([(.166, .003), (.0, .003)], Mat("rubber", "#0d0d0e", .9, wear=0, dirt=.1), 30)
            with k.at(-.2, -D / 2 - .012, .47, rz=-52):
                with k.at(.2, 0, 0, rx=90):
                    k.lathe(fillet([(.21, 0), (.21, .03), (.2, .038), (.15, .04), (.145, .03), (.15, 0)], .005), Mat("plastic", "#cfcfc9", .35, wear=.3), 34), k.lathe(fillet([(.149, .03), (.1, .0), (.0, -.03)], .02), Mat("ceramic", "#3f4a4e", .06, wear=0, dirt=.2), 30), k.lathe(fillet([(.0, -.034), (.1, -.004), (.149, .026)], .02), Mat("ceramic", "#3f4a4e", .06, wear=0, dirt=.2), 30)
    for i, c in enumerate(("#8a8d8f", "#2f5fa8")):
        k.tube(spline([(-.2 + i * .1, D / 2 - .01, .8), (-.2 + i * .1, D / 2 + .05, .7), (-.3 + i * .1, D / 2 + .06, .2), (-.45 + i * .06, D / 2 - .1, .02), (-.55, .1 - i * .12, .014)], 6), .011, Mat("rubber", c, .7, dirt=.5), 8)
    note(k, 2, (.12, -D / 2 - .002, .62) if k.n != 1 else (.24, -D / 2 - .002, .2), (0, -1, 0), w=.18, rot=-5)
    k.touch((0, -D / 2, .1), .5, .8, dirt=True)


@kind("monitor", 3, BULK, "electronics")
def monitor(k):
    W, H = k.each([(.55, .33), (.41, .33), (.62, .37)])
    pl = Mat("plastic_grain", k.each(["#1a1a1c", "#c9c5b8", "#1a1a1c"]), .45, wear=.4, dirt=.4)
    face = k.n == 2
    with k.at(**(dict(rx=-84, z=.05) if face else dict(rx=k.each([0, 0, 0])))):
        z = .13 + H / 2 if not face else .0
        with k.at(0, 0, z, rx=-6 if not face else 0):
            k.pillow((0, .02, 0), (W, .045, H), pl, .012, (4, 1, 3)), k.box((0, -.0035, .004), (W - .03, .004, H - .04), Mat("ceramic", "#0c0f13", .12, wear=0, dirt=.35, dust=.3), .001)
            k.box((0, .05, 0), (W * .5, .03, H * .55), pl, .01), k.box((W / 2 - .05, -.004, -H / 2 + .012), (.02, .002, .004), Mat("plastic", "#5ad07a", .3), 0, detail=True)
            if face:
                for i in range(4):  # a crack running from one blow
                    a = i * 1.7 + .4
                    P = [(.08, -.0062, .03)]
                    for q in range(4):
                        a += k.u(-.4, .4)
                        P.append((P[-1][0] + .05 * math.cos(a), -.0062, P[-1][2] + .05 * math.sin(a)))
                    k.tube(P, .0008, Mat("plastic", "#c9d0d2", .3), 3, detail=True)
        if not face:
            k.tube([(0, .055, .02), (0, .055, z)], .022, pl, 10, flat=.6), k.prism(rrect(.24, .19, .04, 4, 0, .03), 0, .014, pl, .005)
    if k.n == 0:  # keyboard and mouse left with it
        with k.at(-.02, -.22, 0, rz=8):
            k.box((0, 0, .01), (.42, .13, .016), pl, .004)
            for r in range(5):
                for c in range(14):
                    k.box((-.19 + c * .0285 + r * .004, .045 - r * .0225, .0205), (.0235, .0185, .006), pl.but(tint=pl.tint * 1.4), .001, detail=True, inset=0)
        k.pillow((.3, -.2, .018), (.06, .1, .034), pl, .016, (2, 3, 1))
    cord(k, (.05, .08, .1), (.3, .1))
    if k.n == 1:
        note(k, 0, (0, -.045, .13 + H * .55), (0, -1, .1), w=.15, rot=6)


@kind("printer", 2, BULK, "electronics")
def printer(k):
    m, d = Mat("plastic_grain", k.each(["#d5d3cb", "#26272a"]), .45, wear=.4, dirt=.45), Mat("plastic_grain", "#3a3c40", .45, wear=.4, dirt=.4)
    W, D, H = .44, .36, .17
    k.loft([[(x * s, y * s, z) for x, y in rrect(W, D, .03, 4)] for s, z in ((.97, 0), (1, .01), (1, .1), (.98, H - .01), (.95, H))], m, sharp=40), k.box((0, -D / 2 + .01, .07), (W - .1, .06, .05), Mat("rubber", "#0c0c0d", 1, wear=0), .002)
    k.box((0, -D / 2 - .06, .045), (W - .14, .16, .006), d, .002), k.box((0, .02, H + .008), (W - .03, D - .1, .02), d if k.n == 0 else m, .006), k.box((W * .33, -D / 2 + .035, H - .002), (.1, .055, .012), d, .003)
    with k.at(0, D / 2 - .05, H, rx=-24):
        k.box((0, 0, .1), (W * .6, .006, .2), d, .002), k.grid(lambda u, v: ((u - .5) * .21 + .01, -.006 - .02 * v * v, .02 + .26 * v), 3, 5, Mat("paper", "#efece4", .9, wear=0, dirt=.1), thick=.002)
    k.grid(lambda u, v: ((u - .5) * .21, -D / 2 - .02 - .22 * v, .05 + .01 * np.sin(v * 3)), 3, 4, Mat(label="slip_0", rough=.9)), k.decal("caution_1", (-W * .3, -D / 2 - .0005, .12), (0, -1, 0), w=.05, flat=True, detail=True)
    note(k, 7, (-.05, 0, H + .0185), (0, 0, 1), w=.15, up=(0, 1, 0), rot=-14), cord(k, (.1, D / 2, .05), (-.3, .1))


@kind("speakers", 3, BULK, "electronics")
def speakers(k):
    W, D, H = k.each([(.26, .24, .42), (.36, .3, .92), (.17, .18, .27)])
    m = [Mat("wood_finish", "#6f4425", .4, wear=.7, dirt=.35), Mat("wood_paint", "#1c1c1e", .5, wear=.7, dirt=.4), Mat("plastic_grain", "#1c1c1e", .5, wear=.4, dirt=.4)][k.n]
    for i, x in enumerate((-W * .75, W * .75)):
        with k.at(x, k.u(-.04, .04), 0, 0, 0, k.u(-14, 14)):
            k.box((0, 0, H / 2), (W, D, H), m, .003, (2, 2, 3), grain=2)
            k.box((0, -D / 2 - .001, H / 2), (W - .02, .004, H - .02), Mat("plastic", "#141416", .6, wear=.2, dirt=.4), .001)
            for f, r in ([(.36, .095), (.8, .032)], [(.25, .12), (.52, .12), (.76, .045)], [(.35, .055), (.76, .02)])[k.n]:
                with k.at(0, -D / 2 - .003, H * f, rx=90):
                    k.lathe(fillet([(r + .008, 0), (r + .008, .004), (r, .005), (r * .92, .008), (r * .8, .001), (r * .3, -.02), (0, -.02)], .002), Mat("rubber", "#1a1a1b", .8, wear=.1, dirt=.4, dust=.5), 28, sharp=50)
                    k.lathe([(r * .32, -.018), (r * .22, -.006), (0, -.001)], Mat("paper", "#4a4842" if i else "#2a2a2a", .7, dirt=.3), 16)
            if k.n == 1 and i:  # grille cloth hangs off
                with k.at(.02, -D / 2 - .012, H / 2, ry=7):
                    k.box((0, 0, 0), (W - .03, .012, H - .05), Mat("canvas", "#2b2a28", .98, wear=0, dirt=.5), .002)
            k.decal(f"maker_{k.each([2, 5, 4])}", (0, -D / 2 - .0035, .035), (0, -1, 0), w=.06, flat=True, detail=True) if not (k.n == 1 and i) else None
    cord(k, (0, D / 2, .05), (.25, .1), .0025, Mat("rubber", "#a8823f", .5), False)
    if k.n == 0:
        note(k, 6, (-W * .75, 0, H + .001), (0, 0, 1), w=.14, up=(0, 1, 0), rot=8)


@kind("vacuum", 2, BULK, "electronics")
def vacuum(k):
    m, g = Mat("plastic", k.each(["#8a2a34", "#2f6a5a"]), .35, wear=.5, dirt=.5), Mat("plastic_grain", "#2a2b2e", .5, wear=.5, dirt=.5)
    if k.n == 0:  # upright
        k.loft([[(x, y - .1, z) for x, y in rrect(.33 * s, .26 * s, .05, 4)] for s, z in ((.97, .012), (1, .02), (1, .06), (.9, .095), (.6, .11))], g, sharp=45), k.box((0, -.225, .035), (.3, .02, .035), Mat("rubber", "#4a4a4c", .8), .006)
        for s in (-1, 1):
            with k.at(s * .15, .04, .045, ry=90):
                k.lathe(fillet([(0, -.014), (.045, -.014), (.045, .014), (0, .014)], .005), RUB, 18)
        with k.at(0, -.02, .1, rx=-16):
            k.loft([[(x * a, y * b, z) for x, y in rrect(.2, .15, .06, 4)] for a, b, z in ((.7, .7, 0), (.95, .95, .05), (1, 1, .2), (1, 1, .42), (.8, .8, .5), (.35, .4, .56))], m, sharp=50), k.lathe(fillet([(0, 0), (.062, 0), (.066, .2), (.05, .22), (0, .22)], .006), Mat("plastic", "#8f9a9c", .15, wear=.1, dirt=.7), 24, c=(0, -.055, .12))
            k.tube([(0, .0, .5), (0, .01, .98)], .013, CHROME, 10), k.tube(fillet([(0, .01, .96), (0, .0, 1.12), (0, .11, 1.12), (0, .09, .98)], .04), .014, g, 9)
            k.tube(spline([(.08, .05, .1), (.14, .07, .3), (.12, .06, .7), (.05, .05, .85), (-.05, .06, .7), (-.09, .07, .35)], 7), .018, RUB, 9)
            for z in (.62, .9):
                k.box((0, .03, z), (.05, .02, .012), g, .003)
            k.tube(circle(.05, 30)[:, [0, 1, 2]] @ np.diag([.7, 0, 3.2]) + [0, .045, .76], .0045, CORD, 5, closed=True, up=(0, 1, 0))
    else:  # canister with a hose
        k.pillow((0, 0, .13), (.27, .4, .2), m, .08, (4, 6, 2)), k.pillow((0, .05, .235), (.18, .2, .04), g, .018, (3, 3, 1))
        for s in (-1, 1):
            with k.at(s * .13, .11, .075, ry=90):
                k.lathe(fillet([(0, -.02), (.075, -.02), (.075, .02), (0, .02)], .008), g, 22)
        P = spline([(0, -.19, .15), (0, -.3, .2), (.15, -.42, .1), (.38, -.35, .03), (.5, -.1, .025), (.42, .15, .03), (.3, .3, .03)], 8)
        k.tube(P, [.0225 if i % 2 else .019 for i in range(len(P))], RUB, 10, simplify=False), k.tube([P[-1], P[-1] + [-.12, .06, 0], (-.5, .5, .02)], .016, CHROME, 10)
        k.pillow((-.53, .52, .022), (.28, .08, .036), g, .015, (4, 1, 1)), k.tube(fillet([(-.05, .1, .25), (-.05, .1, .31), (.05, .1, .31), (.05, .1, .25)], .015), .009, g, 8)


@kind("box_fan", 3, BULK | {"window_sill": 1, "stoop": 1}, "electronics")
def box_fan(k):
    c = Mat("plastic", k.each(["#dcdacf", "#2a2b2e", "#a9b8bc"]), .4, wear=.4, dirt=.5)
    gr = Mat("paint", k.each(["#dcdacf", "#2a2b2e", "#b9bcbb"]), .4, wear=.4, dirt=.6)
    if k.n != 1:  # square
        W = .52
        with k.at(0, 0, 0, rx=k.each([0, 0, -8])):
            t = .1
            with k.at(0, 0, W / 2 + .02, rx=90):
                k.prism(rrect(W, W, .05, 4), -t / 2, t / 2, c, .006, holes=[circle(.225, 30)[:, :2]])
                for i in range(5):
                    with k.at(0, 0, 0, rz=i * 72):
                        k.grid(lambda u, v: (.035 + .17 * v, (u - .5) * (.07 + .1 * v), (u - .5) * -.05 * (1.3 - .5 * v)), 4, 4, Mat("plastic", "#c9d3d4" if k.n == 0 else "#3a5a72", .3, wear=.1, dirt=.7), thick=.003)
                k.lathe(fillet([(0, -.03), (.04, -.03), (.04, .02), (0, .026)], .006), c, 18)
                for s in (-1, 1):
                    for r in np.linspace(.04, .22, 8):
                        k.tube(circle(r, 30 if r > .12 else 18, s * (t / 2 - .002)), .0014, gr, 4, closed=True, up=(0, 0, 1), simplify=False, detail=s < 0)
                    for i in range(8):
                        a = i * TAU / 8
                        k.tube([(.03 * math.cos(a), .03 * math.sin(a), s * (t / 2 - .001)), (.232 * math.cos(a), .232 * math.sin(a), s * (t / 2 - .001))], .002, gr, 4)
            for s in (-1, 1):
                k.box((s * .17, 0, .011), (.05, .2, .022), c, .004)
            k.lathe(fillet([(0, W + .02), (.022, W + .02), (.02, W + .036), (0, W + .038)], .003), Mat("plastic", "#2a2b2d", .4), 14, c=(.17, 0, 0)), k.box((0, 0, W + .028), (.12, .03, .018), c, .006)
    else:  # on a stand, knocked over
        with k.at(0, 0, .19, rx=0):
            with k.at(0, 0, 0, ry=84, rz=20):
                k.lathe(fillet([(0, -.55), (.17, -.55), (.17, -.535), (.03, -.51), (.014, -.48)], .01), c, 28), k.tube([(0, 0, -.5), (0, 0, .28)], .012, c, 10)
                with k.at(0, -.03, .36, rx=90):
                    for s in (-1, 1):
                        for i in range(20):
                            a = i * TAU / 20
                            k.tube([(.03 * math.cos(a), .03 * math.sin(a), s * .06), (.12 * math.cos(a + .1), .12 * math.sin(a + .1), s * .055), (.185 * math.cos(a + .2), .185 * math.sin(a + .2), s * .02), (.19 * math.cos(a + .2), .19 * math.sin(a + .2), 0)], .0014, gr, 3, detail=i % 2 == 1)
                        k.lathe([(.035, s * .058), (0, s * .062)][::s], c, 16)
                    k.tube(circle(.19, 32), .005, gr, 6, closed=True, up=(0, 0, 1)), k.lathe(fillet([(0, -.12), (.05, -.11), (.06, -.04), (0, -.03)], .01), c, 18)
                    for i in range(3):
                        with k.at(0, 0, 0, rz=i * 120):
                            k.grid(lambda u, v: (.03 + .13 * v, (u - .5) * (.06 + .1 * v), (u - .5) * -.04), 4, 4, Mat("plastic", "#8fa9b4", .25, wear=0, dirt=.7), thick=.003)
    cord(k, (.1, .06, .06), (.35, .15))


@kind("storage_tubs", 4, BULK | {"stoop": 1, "driveway": 3, "yard": 1, "encampment": 2}, "moving")
def storage_tubs(k):
    n = k.each([1, 2, 3, 2])
    for i in range(n):
        W, D, H = (.6, .42, .34) if (i + k.n) % 2 else (.52, .38, .29)
        c = ("#3a5a7a", "#5a5d60", "#a8322a", "#c9d0d0", "#4a6a4a")[(i * 2 + k.n) % 5]
        m, l = Mat("plastic_grain", c, .4, wear=.5, dirt=.5), Mat("plastic_grain", ("#26282b", "#d8a21c", "#3a3c40")[(i + k.n) % 3], .4, wear=.5, dirt=.5)
        z = sum(((.6, .42, .34) if (j + k.n) % 2 else (.52, .38, .29))[2] + .02 for j in range(i)) if k.n != 3 else 0
        x = 0 if k.n != 3 else (i - .5) * .66
        with k.at(x + k.u(-.02, .02), k.u(-.02, .02), z, rz=k.u(-6, 6)):
            o = lambda s, z, r=.05: [(x * s, y * s, z) for x, y in rrect(W, D, r, 4)]
            op = i == n - 1 and k.n in (0, 3)
            with k.warp(lump(.006, .25, 3 + i)):
                rings = [o(.86, 0), o(.87, .004), o(.95, H * .8), o(.955, H * .81), o(.975, H * .82), o(.985, H - .012), o(1.0, H - .01), o(1.0, H)]
                k.loft(rings + ([o(.965, H), o(.935, H * .8), o(.895, H * .5), o(.84, .008)] if op else [o(.9, H)]), m, sharp=40)
                for s in (-1, 1):
                    for q in range(5):
                        k.box((s * W * .465, (q - 2) * .055, H * .4), (.012, .016, H * .66), m, .004, detail=True)
                    k.box((s * W * .5, 0, H - .03), (.03, .14, .045), m, .008)
                if not op:
                    k.loft([o(1.02, H - .008), o(1.025, H), o(1.02, H + .012), o(.96, H + .016), o(.94, H + .008), o(.0, H + .008)], l, sharp=40, caps=(True, False)), k.box((0, 0, H + .01), (W * .6, D * .5, .008), l, .003)
            if op:  # full of things, the lid leans beside it
                for q in range(5):
                    k.pillow((k.u(-.16, .16), k.u(-.08, .08), H * .6 + q * .03), (k.u(.2, .3), k.u(.16, .26), .08), Mat("canvas", k.pick("#7a4a5a #46586a #c9b98a #3a4a3a #b5533a #d9d5c8"), .95, wear=0, dirt=.25), .03, (5, 5, 1), noise=.03)
                book(k, 6, .15, .22, .03, .1, -.05, H * .85, 30, rx=14)
                with k.at(W * .5 + .1, .0, .28, ry=66):
                    k.loft([o(1.02, -.008), o(1.025, 0), o(1.02, .012), o(.96, .016), o(0, .008)], l, sharp=40)
            k.decal(f"mark_{(i * 3 + k.n) % 12}", (0, -D * .465, H * .5), (0, -1, -.1), w=.26, reach=.05, rough=.5)


@kind("guitar_case", 3, {"kerb_bulk": 3, "bus_stop": 1, "stoop": 1, "sidewalk_shop": 1, "park": 1}, "music", back=True)
def guitar_case(k):
    m = [Mat("plastic_grain", "#1c1c1e", .5, wear=.8, dirt=.4), Mat("canvas", "#8a6a44", .85, wear=.5, dirt=.4), Mat("plastic_grain", "#3a2a22", .55, wear=.9, dirt=.45)][k.n]
    e = np.array([(0, 0), (.15, .01), (.205, .08), (.21, .18), (.185, .26), (.145, .34), (.15, .42), (.165, .5), (.13, .575), (.075, .61), (.055, .7), (.07, .98), (.085, 1.06), (.05, 1.12), (0, 1.125)])
    p = spline(np.column_stack([e, 0 * e[:, 0]]), 3)[:, :2]
    p = np.concatenate([p, (p[1:-1] * [-1, 1])[::-1]])
    tr = Mat("steel", "#a8a49a", .4, wear=.4, dirt=.4)
    with k.at(0, .03, .0, rx=-13, ry=k.each([0, 4, -3])):
        with k.at(0, -.06, 0, rx=90):
            c = p.mean(0)
            q = lambda s: np.column_stack([p * [s, s] + c * (1 - s) * [1, 1], 0 * p[:, 0]])
            k.loft([q(s) + [0, 0, z] for s, z in ((.955, -.066), (.985, -.062), (1, -.05), (1, .05), (.985, .062), (.955, .066))], m, sharp=50)
            for z in (-.004, .004):
                k.tube(q(1.004) + [0, 0, z], .003, tr, 4, closed=True, up=(0, 0, 1), simplify=False)
        for s, z in ((1, .3), (1, .62), (-1, .2), (-1, .5)):
            x = np.interp(z, e[2:12, 1], e[2:12, 0])
            k.box((s * (x + .004), -.06, z), (.014, .036, .03), tr, .003)
        k.tube(fillet([(.158, -.09, .38), (.2, -.09, .38), (.2, -.09, .48), (.158, -.09, .48)], .02), .009, m.but(tint=m.tint * .8), 8)
        for i in range(4):
            k.decal(f"stick_{(i * 3 + k.n * 2) % 12}", (k.u(-.1, .1), -.126, .1 + i * .11), (0, -1, 0), w=.075, flat=True, rot=k.u(-40, 40), off=.001)


@kind("dumbbells", 2, BULK | {"yard": 1, "balcony": 1}, "sport")
def dumbbells(k):
    ir = Mat("rust", "#3f3a37", .7, .6, wear=.4) if k.n else Mat("rubber", "#1e1e20", .7, wear=.3, dirt=.5)
    def bell(x, y, rz, r, w, z=0):
        with k.at(x, y, r + z, 90, 0, rz):
            with k.at(rz=22.5):
                for s in (-1, 1):
                    k.lathe(fillet([(0, s * .07 if s > 0 else -.07 - w), (r, s * .07 if s > 0 else -.07 - w), (r, .07 + w if s > 0 else -.07), (0, .07 + w if s > 0 else -.07)], .006), ir, 8, sharp=25)
            k.tube([(0, 0, -.07), (0, 0, -.03), (0, 0, .03), (0, 0, .07)], [.014, .0165, .0165, .014], CHROME, 12)
    for i, (r, w) in enumerate(((.06, .06), (.06, .06), (.05, .045)) if k.n == 0 else ((.05, .05), (.072, .07))):
        bell((i - 1) * .17, k.u(-.04, .04), 90 + k.u(-25, 25), r, w)
    if k.n == 1:  # a kettlebell
        with k.at(.22, -.05, 0):
            k.lathe(fillet([(0, 0), (.06, 0), (.095, .05), (.1, .095), (.075, .16), (0, .185)], [0, .01, .03, .04, .03, 0], 4), ir, 26), k.tube(fillet([(-.055, 0, .14), (-.065, 0, .25), (.065, 0, .25), (.055, 0, .14)], .04, 5), .016, ir, 10)


# ------------------------------------------------------------------ doors, trees, shoes, wheels
@kind("old_door", 4, {"kerb_bulk": 4, "alley": 4, "construction": 3, "driveway": 1}, "renovation", back=True, scale=(1, 1))
def old_door(k):
    m = [Mat("wood_paint", "#d9d2c0", .5, wear=1, dirt=.5), Mat("wood_finish", "#6a4226", .45, wear=.7, dirt=.4), Mat("wood_paint", "#4a6a5a", .55, wear=1, dirt=.5), Mat("wood_paint", "#c9c4b6", .5, wear=1, dirt=.55)][k.n]
    W, H = k.each([(.76, 2.0), (.81, 2.03), (.86, 2.05), (.95, 1.35)])
    def leaf(rows, glass=()):
        t, st = .038, .11
        for s in (-1, 1):
            k.box((s * (W / 2 - st / 2), 0, H / 2), (st, t, H), m, .003, (1, 1, 5), grain=2)
        z = [0] + rows + [H]
        for i in range(len(z)):
            h = .2 if i == 0 else st
            c = h / 2 if i == 0 else H - h / 2 if i == len(z) - 1 else z[i]
            k.box((0, 0, c), (W - 2 * st + .002, t - .002, h), m, .003, grain=0)
        for i in range(len(z) - 1):
            a = .2 if i == 0 else z[i] + st / 2
            b = H - st if i == len(z) - 2 else z[i + 1] - st / 2
            if i in glass:
                k.box((0, 0, (a + b) / 2), (W - 2 * st, .004, b - a), Mat("ceramic", "#7f9496", .05, wear=0, dirt=.5, dust=.6), 0)
                k.box((0, 0, (a + b) / 2), (.022, t * .7, b - a), m, .002), k.box((0, 0, (a + b) / 2), (W - 2 * st, t * .7, .022), m, .002)
            else:
                k.box((0, 0, (a + b) / 2), (W - 2 * st, .014, b - a), m, 0), k.box((0, 0, (a + b) / 2), (W - 2 * st - .07, .026, b - a - .07), m, .007, grain=2)
    with k.at(0, .05, 0, rx=-k.each([7, 9, 6, 12]), ry=k.each([0, 0, 1.5, 0])):
        if k.n == 0:
            leaf([.55, 1.0, 1.45])
        elif k.n == 1:
            leaf([.95], ())
        elif k.n == 2:
            leaf([1.05], (1,))
        else:  # a sash window instead
            leaf([.7], (0, 1))
        if k.n != 3:
            for s in (-1, 1):
                with k.at(W / 2 - .055, s * .019, .95, rx=90 * -s):
                    k.lathe(fillet([(.028, 0), (.028, .005), (.011, .008), (.011, .03), (.026, .038), (.026, .058), (0, .062)], .004), Mat("steel", "#a8823f", .35, wear=.6), 16) if not (k.n == 2 and s < 0) else k.lathe([(.027, .0005), (0, .0005)], Mat("rubber", "#0d0c0b", 1, wear=0), 16)
            for z in (.25, 1.0, 1.75):
                k.box((-W / 2 - .002, .012, z), (.006, .03, .09), Mat("steel", "#8a7a5a", .5, wear=.4), .001), k.tube([(-W / 2 - .006, .024, z - .045), (-W / 2 - .006, .024, z + .045)], .005, Mat("steel", "#8a7a5a", .5), 7)
        if k.n in (0, 3):
            note(k, 0, (0, -.021, H * .72) if k.n == 0 else (0, -.021, .70), (0, -1, 0), w=.2 if k.n == 0 else .15, rot=-7 if k.n == 0 else -2)
    k.touch((0, -.05, .9), .4, .7), k.touch((0, -.05, 0), .5, .9, dirt=True)


@kind("xmas_tree", 3, {"kerb_bulk": 4, "sidewalk_home": 2, "alley": 1}, "seasonal", scale=(1, 1), budget=8000)
def xmas_tree(k):
    """thrown out in January: on its side, going brown, tinsel left on"""
    L, R = k.each([(1.8, .5), (1.5, .45), (1.1, .34)])
    lie = k.n != 2
    tone = k.each(["#a9b88c", "#b5a06a", "#9ab08c"])
    with k.at(**(dict(rx=88, z=R * .55) if lie else {})):
        z0 = 0 if lie else .16
        k.tube([(0, 0, z0 - .02), (0, 0, z0 + L * .97)], [.035 if k.n < 2 else .024, .006], Mat("wood", "#5a4430", .95, wear=.2, dirt=.4), 9)
        k.lathe([(.0355 if k.n < 2 else .0245, z0 - .021), (0, z0 - .021)][::-1], Mat("wood", "#c9a878", .9), 12) if lie else None
        N = 620 if k.lod == 0 else 100
        for i in range(N):
            q = (i + .5) / N
            z = z0 + L * (.07 + .9 * q ** 1.25)
            rr = R * (1 - (z - z0) / L) ** .85 + .03
            a = i * 2.39996 + k.u(-.3, .3)
            f = k.u(.25, .98)
            d = np.array([math.cos(a), math.sin(a), k.u(.1, .55)])
            p = np.array([math.cos(a) * rr * f * .75, math.sin(a) * rr * f * .75, z - .02])
            if lie:  # squashed where it lies (y is up after the turn)
                w = p + d * .1
                if w[1] < -R * .5:
                    d = d * [1, .15, 1.2]
                    p[1] = max(p[1], -R * .5)
            s = k.u(.75, 1.1) * (.5 + .5 * f)
            sprig(k, f"twig_fir_{i % 3}", p, d, k.u(.14, .22) * (1 if k.lod == 0 else 2.0) * (.6 + .5 * rr / R), d + k.r.normal(0, .5, 3), .05, .15, np.clip(lin(tone) * s, 0, 1), nv=1)
        if k.n in (0, 2):
            for i in range(7):
                a, z = k.u(0, TAU), z0 + L * k.u(.15, .75)
                rr = R * (1 - (z - z0) / L) ** .85 * .9
                k.lathe([(.022 * math.sin(t), -.022 * math.cos(t)) for t in np.linspace(0, math.pi, 8)], Mat("paint", k.pick("#b8231d #c9a22c #2a5a9a"), .12, .8, wear=0, dirt=.1), 12, c=(rr * math.cos(a), rr * math.sin(a), z), detail=True)
        else:
            t = np.linspace(0, 1, 60)
            k.tube(np.column_stack([R * (1 - t * .85) * np.cos(t * 26), R * (1 - t * .85) * np.sin(t * 26) * .8 + .03, z0 + L * (.1 + .8 * t)]), .006, Mat("steel", "#c9ccd0", .15, wear=0), 4, detail=True)
        if not lie:
            k.lathe(fillet([(.0, 0), (.13, 0), (.15, .15), (.14, .15), (.0, .13)], .006), Mat("paint", "#a8322a", .4, wear=.6), 24)
    if lie:  # needles on the pavement
        for i in range(60 if k.lod == 0 else 0):
            x, y, a = k.r.normal(0, R * .9), -L / 2 * 0 - k.u(0, L), k.u(0, TAU)
            k.tube([(x, y, .0015), (x + .02 * math.cos(a), y + .02 * math.sin(a), .0018)], .0009, Mat("straw", k.pick("#6a7a3f #8a7a3a #7a5a2c"), .9, wear=0), 3, detail=True, caps=False)


@kind("stroller", 3, {"stoop": 3, "sidewalk_home": 2, "park": 3, "cafe": 2, "kerb_bulk": 1}, "children", scale=(1, 1))
def stroller(k):
    c = k.each(["#26282c", "#5f8a96", "#8a3a34"])
    fab = Mat("canvas", c, .9, wear=0, dirt=.35, scale=.7)
    al = Mat("steel", "#b4b7b8" if k.n != 0 else "#2a2b2e", .35, wear=.4, dirt=.35)
    big = k.n == 2
    W = .44
    for x, y, r in ((-W / 2, .22, .13), (W / 2, .22, .13)) if not big else ((-W / 2 - .04, .25, .19), (W / 2 + .04, .25, .19)):
        wheel(k, (x, y, r), r, RUB, Mat("plastic", "#d5d2c8", .4), al, 14 if big else 7, "x", .022)
    for x in ((0,) if big else (-W / 2 + .02, W / 2 - .02)):
        with k.at(x, -.36, .0, rz=k.u(-30, 30)):
            wheel(k, (0, 0, .09), .09, RUB, Mat("plastic", "#d5d2c8", .4), al, 6, "x", .02), k.tube([(0, 0, .09), (0, .02, .2)], .012, BLK, 8)
    for s in (-1, 1):
        x = s * W / 2
        k.tube(fillet([(s * .03 if big else x * .92, -.35, .19), (x, -.05, .42), (x, .30, .88), (x, .42, 1.0)], .06, 4), .0125, al, 9), k.tube([(x, .24, .15), (x, -.02, .45)], .012, al, 9), k.box((x, .02, .43), (.03, .06, .05), BLK, .01)
        k.tube([(x, .05, .5), (x, -.2, .62)], .01, al, 8)
        k.box((x, -.1, .62), (.03, .16, .022), BLK, .008)
    k.tube(fillet([(-W / 2, .40, .98), (-W / 2, .43, 1.02), (W / 2, .43, 1.02), (W / 2, .40, .98)], .03), .0165, Mat("rubber", "#1c1c1d", .8), 10), k.tube([(-W / 2, -.2, .62), (0, -.26, .62), (W / 2, -.2, .62)], .015, Mat("rubber", "#1c1c1d", .8), 9)
    # seat of padded cloth, hood, basket
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .06), np.interp(v, [0, .2, .55, 1], [-.32, -.22, .06, .27]), np.interp(v, [0, .2, .55, 1], [.22, .40, .38, .88]) + .03 * (np.abs(u - .5) * 2) ** 3 - .012 * np.sin(u * math.pi) + .006 * np.sin(v * 30)]), 8, 18, fab, thick=.03)
    k.box((0, -.31, .2), (W - .1, .1, .02), BLK, .006)
    n = 5
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .01), .26 - .34 * np.sin(v * 1.75) * (1 + .03 * np.cos(v * n * TAU)), .74 + .34 * np.cos(v * 1.75 - .35) * np.sqrt(np.clip(1 - .28 * (np.abs(u - .5) * 2) ** 4, 0, 1)) + .010 * np.abs(np.sin(v * n * math.pi))]), 10, 26, fab.but(tint=fab.tint * 1.15, cut=True))
    for s in (-1, 1):  # sides of the hood
        k.grid(lambda u, v: np.column_stack([np.full(len(u), s * (W / 2 + .002)), .26 - .34 * np.sin(v * 1.75) * u, .74 + .29 * np.cos(v * 1.75 - .35) * u]), 3, 14, fab.but(tint=fab.tint * 1.05, cut=True))
    o = lambda a, z: [(x * a, .08 + y * a, z) for x, y in rrect(W - .06, .34, .05, 3)]
    k.loft([o(.8, .15), o(1, .27), o(.97, .27), o(.78, .16)], fab.but(tint=fab.tint * .8, cut=False), sharp=50)
    for s in (-1, 1):
        k.tube([(s * .08, .2, .74), (s * .07, .05, .52), (s * .03, -.03, .47)], .009, Mat("canvas", "#1c1c1e", .9), 5, flat=.3, up=(0, 0, 1))
    k.box((0, -.03, .47), (.05, .02, .045), BLK, .008)
    if k.n == 1:
        with k.at(.0, .32, .93):
            bag(k, (0, .1, -.35), .1, .3, Mat("film", "#e4e2dc", .35, wear=0), 4, n=(24, 14))
    k.pillow((0, .06, .2), (.26, .2, .07), Mat("fleece", "#c9b48c", .95, wear=0, dirt=.3), .03, (4, 4, 1), noise=.015)


@kind("kids_scooter", 4, {"stoop": 4, "sidewalk_home": 3, "yard": 2, "playground": 4, "driveway": 2}, "children")
def kids_scooter(k):
    c = k.each(["#d9628f", "#2a7ab8", "#5fa83a", "#e0a21c"])
    m, dk = Mat("plastic", c, .35, wear=.5, dirt=.45), Mat("plastic_grain", "#232427", .5, wear=.5, dirt=.5)
    al = Mat("steel", "#b9bcbd", .35, wear=.3, dirt=.3)
    H = k.each([.68, .78, .62, .74])
    three = k.n in (0, 2)
    with k.at(**k.each([dict(), dict(rx=9), dict(rx=86, z=.06, rz=30), dict(rx=-88, z=.05, rz=-15)])):
        k.prism(fillet(np.array([(-.2, -.045), (.18, -.055), (.25, -.03), (.25, .03), (.18, .055), (-.2, .045)]), .02, 3, closed=True), .05, .072, m, .006), k.box((.03, 0, .0735), (.3, .075, .003), dk, .001)
        for i in range(6):
            k.box((-.09 + i * .045, 0, .0755), (.02, .06, .002), dk, 0, detail=True)
        fr = [(-.25, s * .1) for s in (-1, 1)] if three else [(-.27, 0)]
        for x, y in fr + [(.25, 0)]:
            r = .058 if x < 0 else .045
            with k.at(x, y, r, rx=90):
                k.lathe(fillet([(0, -.013), (r - .01, -.013), (r, -.007), (r, .007), (r - .01, .013), (0, .013)], .004), Mat("plastic", "#e9e6dc" if three else "#2a2b2e", .3, wear=.3, dirt=.6), 22), k.lathe([(0, -.0145), (r * .45, -.0145), (r * .45, .0145), (0, .0145)], m, 12)
        k.tube([(-.25, -.1, .058), (-.25, .1, .058)], .01, dk, 8) if three else [k.beam((-.27, s * .02, .058), (-.22, s * .02, .12), .025, .005, al, (0, 1, 0), .001) for s in (-1, 1)]
        k.grid(lambda u, v: np.column_stack([.19 + .09 * v, (u - .5) * .05, .075 + .035 * np.sin(v * 2.4)]), 3, 5, al, thick=.003)
        k.tube([(-.2, 0, .06), (-.225, 0, .11), (-.22, 0, .16)], .018, m, 10), k.tube([(-.225, 0, .1), (-.18, 0, H)], .0145, al, 10), k.lathe(fillet([(.02, H * .55), (.02, H * .55 + .035), (.0145, H * .55 + .035)], .003), dk, 12, c=(-.2, 0, 0))
        k.tube([(-.18, -.13, H), (-.18, .13, H)], .011, al, 8)
        for s in (-1, 1):
            k.tube([(-.18, s * .07, H), (-.18, s * .15, H), (-.18, s * .153, H)], [.016, .016, .02], m, 10)
            if k.n == 0:
                for i in range(5):
                    k.tube(spline([(-.18, s * .153, H), (-.18 + k.u(-.03, .03), s * .2, H - .03), (-.18 + k.u(-.04, .04), s * .21, H - .13)], 4), .0014, Mat("plastic", k.pick("#e9e6dc #d9628f #8a5ab8"), .3), 3, detail=True)
        k.box((-.187, 0, H - .06), (.012, .07, .09), m, .01)


def _football(k, r):
    """twelve dark and twenty light panels, each a little cushion with a seam round it"""
    g = (1 + 5 ** .5) / 2
    I = np.array([(0, s, t * g) for s in (-1, 1) for t in (-1, 1)] + [(s, t * g, 0) for s in (-1, 1) for t in (-1, 1)] + [(t * g, 0, s) for s in (-1, 1) for t in (-1, 1)]) / math.sqrt(1 + g * g)
    D = np.linalg.norm(I[:, None] - I[None], axis=2)
    near = (D > .1) & (D < 1.1)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    panels = [("#1d1d20", [I[i] * 2 / 3 + I[j] / 3 for j in np.nonzero(near[i])[0]], I[i]) for i in range(12)]
    for a in range(12):
        for b in range(a + 1, 12):
            for c in range(b + 1, 12):
                if near[a, b] and near[b, c] and near[a, c]:
                    t = [I[a], I[b], I[c]]
                    panels.append(("#dedbd2", [t[i] * 2 / 3 + t[j] / 3 for i in range(3) for j in range(3) if i != j], unit(sum(t))))
    div, rings = (3, (.45, .8, .94, 1.0)) if not k.lod else (1, (1.0,))
    for col, c, n in panels:
        n = unit(np.asarray(n))
        e = unit(np.cross(n, (.3, .5, .8)))
        f = np.cross(n, e)
        c = np.array(sorted(c, key=lambda p: math.atan2(p @ f, p @ e)))
        rim = np.concatenate([c[i] + (c[(i + 1) % len(c)] - c[i]) * (np.arange(div) / div)[:, None] for i in range(len(c))])
        m0 = c.mean(0)
        V, F, w = [n * r], [], len(rim)
        for q, a in enumerate(rings):
            V += list(unit(m0 + (rim - m0) * a) * (r * (1 if a < .99 else .982)))
            for i in range(w):
                j = (i + 1) % w
                F.append([0, 1 + i, 1 + j] if not q else [1 + (q - 1) * w + i, 1 + q * w + i, 1 + q * w + j, 1 + (q - 1) * w + j])
        k.add(np.array(V), F, Mat("plastic", col, .45, wear=.15, dirt=.55, var=.03), sharp=60, solid=False)


@kind("play_ball", 5, {"yard": 4, "playground": 5, "driveway": 3, "sidewalk_home": 1, "stoop": 1, "park": 2, "tree_bed": 1}, "children", budget=4000)
def play_ball(k):
    R = k.each([.121, .11, .125, .034, .14])
    c = k.each(["#b5622a", "#e6e2d8", "#c4303a", "#b9c83a", "#2f7fc4"])
    sag = k.each([0, 0, .0, 0, .35])
    def ball(x, y, r, spin=0):
        with k.at(x, y, r * (1 - sag * .5), k.u(0, 40), k.u(0, 40), k.u(0, 360)) if not sag else k.at(x, y, 0):
            def skin(u, v):
                a, p = u * TAU, v * math.pi
                d = np.column_stack([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), -np.cos(p)])
                q = d * r
                if sag:  # gone soft: flat below, a dent on top
                    zz = d[:, 2]
                    q[:, 2] = r * .74 * (1 + np.where(zz < 0, -np.abs(zz) ** .62, zz)) + .001 - .045 * np.exp(-((d[:, 0] - .25) ** 2 + d[:, 1] ** 2) / .12) * np.clip(zz * 2, 0, 1)
                    q[:, :2] *= (1 + .07 * np.exp(-((zz + .35) / .45) ** 2))[:, None]
                    q += vnoise3(d, .7, 5, 1) * .006 * np.clip(zz + .8, 0, 1)[:, None]
                return q
            def paint(u, v):
                a, p = u * TAU, v * math.pi
                d = np.column_stack([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), -np.cos(p)])
                b = lin(c) * np.ones((len(u), 1))
                if k.n == 2:
                    b = np.where((np.abs(d[:, 2]) < .22)[:, None], lin("#e6e2d8"), b)
                return b * (.85 + .3 * vnoise(d, .5, 4))[:, None]
            if k.n == 1:
                _football(k, r)
                return
            k.grid(skin, 28, 18, Mat("rubber" if k.n in (0, 4) else "plastic", c, .55 if k.n != 3 else .95, wear=0, dirt=.45), closed_u=True, solid=True, sharp=100, tint=paint)
            if k.n == 0:  # seams
                s = Mat("rubber", "#1c1a19", .8, wear=0)
                t = np.linspace(0, TAU, 33)[:-1]
                for P in (np.column_stack([np.cos(t), np.sin(t), 0 * t]), np.column_stack([np.cos(t), 0 * t, np.sin(t)])):
                    k.tube(P * r * 1.0, .0018, s, 4, closed=True, simplify=False, up=(0, 1, 0) if abs(P[8][1]) < .1 else (0, 0, 1))
                for q in (-1, 1):
                    P = np.column_stack([np.cos(t) * .62, q * (.72 + .1 * np.cos(2 * t)), np.sin(t) * .62])
                    P /= np.linalg.norm(P, axis=1, keepdims=True)
                    k.tube(P * r * 1.0, .0018, s, 4, closed=True, simplify=False, up=(0, 1, 0))
            if k.n == 3:
                t = np.linspace(0, TAU, 33)[:-1]
                P = np.column_stack([np.cos(t) + .35 * np.cos(3 * t), np.sin(t) - .35 * np.sin(3 * t), .9 * np.sin(2 * t)])
                k.tube(P / np.linalg.norm(P, axis=1, keepdims=True) * r, .0014, Mat("rubber", "#e9e6dc", .9), 4, closed=True, simplify=False)
    if k.n == 3:
        for i in range(3):
            ball(k.u(-.12, .12), k.u(-.1, .1) + (i - 1) * .1, R)
    else:
        ball(0, 0, R)


@kind("cooler_box", 3, {"yard": 2, "park": 4, "driveway": 2, "stoop": 1, "kerb_bulk": 1, "construction": 3, "waterfront": 2}, "leisure")
def cooler_box(k):
    W, D, H = k.each([(.62, .36, .3), (.4, .28, .3), (.7, .4, .36)])
    m, w = Mat("plastic_grain", k.each(["#a8272a", "#2a5fa0", "#d9c9a8"]), .4, wear=.5, dirt=.5, fade=.2), Mat("plastic_grain", "#e6e3da", .4, wear=.4, dirt=.5)
    o = lambda s, z, g=0: [(x * s + 0, y * s, z) for x, y in rrect(W + g, D + g, .04, 4)]
    k.loft([o(.93, 0), o(.94, .008), o(1, H - .03), o(1.0, H), o(.9, H), o(.86, .05)], m, sharp=40)
    op = k.n == 1
    with k.at(0, D / 2, H, rx=-(72 if op else 0)):
        with k.at(0, -D / 2, 0):
            k.loft([o(1.0, .002), o(1.03, .004), o(1.035, .02), o(1.02, .045), o(.95, .055), o(.6, .052), o(0, .05)], w, sharp=40)
    for s in (-1, 1):
        k.box((s * (W / 2 + .006), 0, H * .72), (.03, .13, .05), w, .008), k.tube(fillet([(s * (W / 2 + .012), -.09, H * .8), (s * (W / 2 + .05), -.09, H * .62), (s * (W / 2 + .05), .09, H * .62), (s * (W / 2 + .012), .09, H * .8)], .02), .009, w, 8)
    with k.at(W * .38, -D / 2 - .0, .045, rx=90):
        k.lathe(fillet([(.016, 0), (.016, .012), (.009, .014), (.009, .022), (0, .022)], .003), w, 12)
    k.decal(f"maker_{k.each([1, 4, 5])}", (0, -D / 2 * .985, H * .6), (0, -1, 0), w=.14, reach=.03), k.decal(f"stick_{k.n + 4}", (-W * .3, -D / 2 * .97, H * .4), (0, -1, 0), w=.07, rot=20, reach=.04)
    if op:  # ice and cans
        for i in range(26 if k.lod == 0 else 0):
            with k.at(k.u(-.4, .4) * W * .8, k.u(-.4, .4) * D * .8, H * .72 + k.u(0, .02), k.u(0, 90), k.u(0, 90), k.u(0, 90)):
                k.box((0, 0, 0), (.03, .03, .025), Mat("ceramic", "#cfdde2", .08, wear=0, dirt=0), .004, detail=True, inset=0)
        k.box((0, 0, H * .66), (W * .84, D * .84, .01), Mat("ceramic", "#b9ccd4", .1, wear=0), 0)
        from itemparts import can
        for i in range(3):
            can(k, f"can_{i * 2}", -.09 + i * .08, k.u(-.04, .04), H * .72, k.u(-20, 20), k.u(-20, 20))
