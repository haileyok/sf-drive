"""Moving day and bulk pick-up: what people put on the kerb."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import CARD, bag, book, bottle, bulge, can, carton, caster, crumple, lump, note, paper_cup, screw, shelf_book

LAM = Mat("wood_paint", "#d8d3c8", .45, wear=.7, dirt=.35)
CHIP = Mat("chipboard", "#b59a70", .95, wear=0, dirt=.3)


@kind("office_chair", 4, {"kerb_bulk": 6, "sidewalk_home": 1, "alley": 2, "sidewalk_shop": 1}, "furniture")
def office_chair(k):
    pl = Mat("plastic_grain", "#1d1d1f", .55, wear=.6, dirt=.7)
    fab = [Mat("canvas", "#25272b", .95, wear=.4, dirt=.6), Mat("leather", "#1b1a1a", .45, wear=.8, dirt=.4), Mat("canvas", "#565b62", .95, wear=.4, dirt=.6), Mat("canvas", "#84302a", .95, wear=.4, dirt=.6)][k.n]
    st = Mat("steel", "#a9abac", .3, wear=.2, dirt=.4)
    base = pl if k.n != 1 else st
    sh = k.each([.455, .47, .44, .56])
    tip = k.each([dict(), dict(rx=-88, rz=30), dict(), dict()])
    with k.at(**tip):
        for i in range(5):
            a = math.radians(i * 72 + 18)
            c, s = math.cos(a), math.sin(a)
            k.tube([(c * .02, s * .02, .098), (c * .16, s * .16, .092), (c * .30, s * .30, .068), (c * .325, s * .325, .066)], [.027, .021, .016, .013], base, 8, flat=.75)
            if not (k.n == 3 and i == 1):
                caster(k, c * .3, s * .3, .062, turn=k.u(0, 360))
        k.lathe(fillet([(0, .07), (.04, .07), (.044, .115), (.031, .13), (.03, .25), (.0265, .252), (.0265, .26), (0, .26)], .004), pl, 20)
        k.tube([(0, 0, .25), (0, 0, sh - .06)], .014, st, 12)
        if k.n == 3:
            t = np.linspace(0, TAU, 28, endpoint=False)
            k.tube(np.column_stack([.2 * np.cos(t), .2 * np.sin(t), 0 * t + .27]), .01, st, 7, closed=True, up=(0, 0, 1))
            for i in range(4):
                k.tube([(0, 0, .275), (.2 * math.cos(i * TAU / 4), .2 * math.sin(i * TAU / 4), .27)], .007, st, 6)
        k.box((0, .01, sh - .055), (.19, .24, .03), pl, .006)
        k.tube([(.05, .0, sh - .055), (.2, .02, sh - .065), (.24, .02, sh - .063)], [.005, .005, .012], pl, 7, flat=.6)

        def droop(P):
            Q = P.copy()
            y = np.clip((-P[:, 1] - .14) / .12, 0, 1)
            Q[:, 2] -= .03 * y ** 2 + .012 * np.exp(-((P[:, 0] / .13) ** 2 + ((P[:, 1] - .03) / .13) ** 2)) * (P[:, 2] > sh)
            Q[:, 0] *= 1 - .1 * np.clip((P[:, 1] - .05) / .2, 0, 1)
            return Q
        with k.warp(droop):
            k.pillow((0, 0, sh - .032), (.46, .44, .03), pl, .014, (8, 8, 1))
            k.pillow((0, 0, sh + .005), (.49, .47, .075), fab, .034, (10, 10, 1), puff=.014)
            if k.n in (1, 3):
                k.decal(f"rip_{k.n % 3}", (.08, -.06, sh + .06), (0, 0, 1), (0, 1, 0), w=.2, h=.15, rot=k.u(0, 360), reach=.08, rough=.95)
        by = .265
        k.tube(spline([(0, .1, sh - .055), (0, by - .02, sh - .045), (0, by + .035, sh + .06), (0, by + .035, sh + .25)], 4), .021, pl, 8, flat=.45, up=(1, 0, 0))
        tilt = k.each([k.u(6, 9), 10, 16, 8])
        bw, bh = k.each([(.42, .44), (.5, .66), (.46, .5), (.38, .32)])
        with k.at(k.u(-.01, .01), by, sh + .1 + bh / 2, rx=-tilt, ry=k.each([0, 0, 5, -3])):
            def curve(P):
                Q = P.copy()
                Q[:, 1] += -.045 * (P[:, 0] / bw * 2) ** 2 - .03 * np.exp(-((P[:, 2] + bh * .22) / .1) ** 2)
                Q[:, 0] *= 1 - .12 * np.clip(P[:, 2] / bh * 2, 0, 1) ** 2
                return Q
            with k.warp(curve):
                if k.n == 2:  # mesh back: frame and net
                    fr = rrect(bw, bh, .09, 5)
                    k.tube(np.column_stack([fr[:, 0], 0 * fr[:, 0], fr[:, 1]]), .013, pl, 7, closed=True, up=(0, 1, 0), simplify=False)
                    k.grid(lambda u, v: ((u - .5) * (bw - .02), 0 * u + .004, (v - .5) * (bh - .02)), 10, 10, Mat("canvas", "#2b2d31", .9, wear=0, scale=.6), thick=.003,
                           keep=lambda u, v: (np.maximum(np.abs(u - .5) * bw - (bw / 2 - .1), 0) ** 2 + np.maximum(np.abs(v - .5) * bh - (bh / 2 - .1), 0) ** 2) < .098 ** 2)
                    k.box((0, -.015, -bh * .24), (bw * .8, .012, .06), pl, .005, (6, 1, 1))
                else:
                    k.pillow((0, 0, 0), (bw, .075, bh), fab, .034, (8, 1, 9), puff=.012)
                    k.pillow((0, .026, 0), (bw * .93, .035, bh * .93), pl, .015, (6, 1, 6))
                    if k.n == 1:
                        for z in (-.18, -.06, .06, .18):
                            k.tube([(-bw / 2 + .02, -.047, z), (0, -.051, z), (bw / 2 - .02, -.047, z)], .0025, fab.but(tint="#0d0d0d"), 4, detail=True)
        if k.n != 3:
            for s in (-1, 1):
                k.tube(fillet([(s * .16, .02, sh - .05), (s * .275, .02, sh - .045), (s * .285, .03, sh + .2)], .03, 3), .014, pl if k.n != 1 else st, 8, flat=.7)
                if not (k.n == 0 and s == 1):
                    k.box((s * .283, .01, sh + .215), (.065, .25, .03), pl, .012, (1, 4, 1))
    if k.n == 3:
        note(k, 0, (0, -.0, sh + .055), (0, -.2, 1), rot=k.u(-9, 9), up=(0, 1, 0))
    k.touch((0, 0, sh), .3, .4, dirt=True)


@kind("mattress", 4, {"kerb_bulk": 6, "alley": 3, "sidewalk_home": 1}, "furniture", back=True)
def mattress(k):
    W, H, T, lean = k.each([(2.0, 1.5, .26, 13), (1.9, .98, .2, 17), (1.37, 1.88, .23, 12), (1.9, 1.35, .14, 15)])
    m = Mat("quilt", k.each(["#d9d3c6", "#c9cfd4", "#cfc4b0", "#e2ddd0"]), .95, wear=0, dirt=.5, var=.1, scale=k.each([1, .8, 1.15, .9]))
    pip = Mat("canvas", k.each(["#b9ae98", "#5d7690", "#a08a66", "#cfc6b2"]), .9, wear=.2, dirt=.4)
    sd = k.seed % 999
    sag = k.each([.05, .1, .07, .15])

    def slump(P):
        Q = P.copy()
        t = np.clip(P[:, 2] / H, 0, 1.1)
        x = P[:, 0] / W * 2
        Q[:, 1] += sag * np.sin(t * math.pi) + .03 * (vnoise(P * [1, 0, 1], .7, sd) - .5)
        Q[:, 2] -= (.05 * np.abs(x) ** 3 * (.4 + .9 * (x > 0)) + .03 * np.sin(x * 2 + sd)) * t
        Q[:, 1] -= .09 * np.clip(x * (1 if k.n % 2 else -1), 0, 1) ** 3 * t ** 2
        Q[:, 0] += .05 * t * (1 if k.n % 2 else -1)
        return Q
    with k.warp(slump):
        with k.at(0, 0, H / 2 * math.cos(math.radians(lean)), rx=90 - lean):
            k.pillow((0, 0, 0), (W, H, T), m, .05, (16, 12, 2), puff=.018, noise=.012)
            e = rrect(W - .024, H - .024, .05, 3)
            e = np.concatenate([p + (q - p) * np.linspace(0, 1, 1 + max(1, round(np.linalg.norm(q - p) / .13)))[:-1, None] for p, q in zip(e, np.roll(e, -1, 0))])  # it bends with the mattress
            for z in (-1, 1):
                k.tube(np.column_stack([e, np.full(len(e), z * (T / 2 - .014))]), .008, pip, 6, closed=True, up=(0, 0, 1), simplify=False)
            for x in (-W * .25, W * .25):
                k.tube([(x - .09, H / 2, 0), (x - .07, H / 2 + .012, 0), (x + .07, H / 2 + .012, 0), (x + .09, H / 2, 0)], .013, pip, 6, flat=.25, up=(0, 1, 0), detail=True)
            k.decal("slip_0", (W * .4, -H / 2 + .02, T / 2), (0, 0, 1), (0, 1, 0), w=.07, h=.1, rot=k.u(-12, 12), reach=.1, rough=.9)
            if k.n == 2:
                k.decal("mark_10", (0, .25, T / 2 + .02), (0, 0, 1), (0, 1, 0), w=1.1, rot=k.u(-9, 9), reach=.12)
            if k.n == 1:
                k.decal("rip_1", (.5, .1, T / 2 + .02), (0, 0, 1), (0, 1, 0), w=.24, rot=30, reach=.12)
    for i in range(3):
        k.touch((k.u(-.7, .7), -.1, H * k.u(.2, .8)), k.u(.2, .4), k.u(.2, .45), dirt=True)
    k.touch((0, 0, 0), .5, .4, dirt=True)


@kind("rolled_rug", 4, {"kerb_bulk": 4, "sidewalk_home": 1, "stoop": 1, "alley": 1}, "furniture")
def rolled_rug(k):
    L, turns, r0, t = k.each([(1.75, 4.6, .025, .013), (1.4, 3.4, .03, .010), (2.1, 5.2, .02, .012), (1.2, 4.2, .03, .012)])
    m = Mat("rug", k.each(["#a8604c", "#7f8a94", "#8a6f4c", "#4f6a6a"]), 1, wear=0, dirt=.35, var=.06)
    back = Mat("canvas", k.each(["#b3a27f", "#a9a294", "#b09a72", "#8f8a78"]), 1, wear=0, dirt=.5, var=.08)
    A = turns * TAU
    R = r0 + t * 1.18 * turns
    sd = k.seed % 99

    def spiral(u, v, o=0.0):
        a = v * A
        r = r0 + t * 1.18 * a / TAU + o
        c = (v > .985) * .012
        x = (u - .5) * L + .02 * np.sin(a) + .06 * v * (k.n - 1.5) * .4
        return np.column_stack([x, (r + c) * np.cos(a - A - .5), (r + c) * np.sin(a - A - .5)])

    def limp(P):
        Q = P.copy()
        Q[:, 2] = np.maximum(Q[:, 2] * (1 - .16 * np.clip(1 - np.abs(P[:, 0]) / L, 0, 1)), 0) + 0
        Q[:, 1] += .05 * np.sin(P[:, 0] * 2.1 + sd) + .02 * np.sin(P[:, 0] * 5)
        return Q
    with k.warp(limp):
        with k.at(0, 0, R + .004):
            n = int(turns * 15)
            a, b = (back, m) if k.n % 2 else (m, back)  # pile inside or outside
            k.grid(lambda u, v: spiral(u, v, t * .25), 8, n, a, thick=t * .45, sharp=70)
            k.grid(lambda u, v: spiral(1 - u, v, -t * .2), 8, n, b, thick=t * .5, sharp=70)
            for x in (-L * .27, L * .3):  # string
                a = np.linspace(0, TAU, 18, endpoint=False)
                k.tube(np.column_stack([x + .012 * np.sin(a * 2), (R + .003) * np.cos(a), (R + .003) * np.sin(a)]), .004, Mat("canvas", "#d8cfb8", 1) if k.n != 1 else Mat("film", "#c9c9c4", .3), 5, closed=True, up=(1, 0, 0), detail=True)
            if k.n in (0, 2):
                fr = Mat("canvas", "#d9cdb0", 1, wear=0, dirt=.5)
                for i in range(int(L / .035)):
                    x = -L / 2 + .02 + i * .035
                    e = spiral(np.array([.5 + x / L]), np.array([1.0]))[0]
                    k.tube([e, e + [k.u(-.008, .008), .012, -.03], e + [k.u(-.02, .02), .018 + k.u(0, .02), -.065]], [.004, .003, .001], fr, 4, caps=False, detail=True)
    if k.n == 3:
        note(k, 5, (0, -R * .8, R * 1.5), (0, -.8, .6), w=.14, rot=k.u(-8, 8))


@kind("trash_bags", 4, {"kerb_bulk": 6, "alley": 5, "sidewalk_shop": 2, "sidewalk_home": 2, "restaurant": 3}, "rubbish")
def trash_bags(k):
    b = Mat("film", "#121214", .3, wear=0, dirt=.3, var=.03)
    w = Mat("film", "#dcdcd8", .27, wear=0, dirt=.3, var=.03)
    g = Mat("film", "#2a5f8e", .35, wear=0, dirt=.3)
    red = Mat("plastic", "#a8261c", .4)
    s = k.seed % 9000
    if k.n == 0:
        bag(k, (0, 0, 0), .29, .52, b, s, lean=(.05, -.03))
    elif k.n == 1:
        bag(k, (-.27, .05, 0), .28, .46, b, s, lean=(-.08, 0), n=(40, 22))
        bag(k, (.27, .02, 0), .25, .5, b, s + 1, lean=(.1, .02), n=(40, 22))
        bag(k, (.02, -.3, 0), .2, .3, w, s + 2, lean=(.1, -.1), n=(36, 20), tie=red, folds=9, thin=True)
    elif k.n == 2:
        bag(k, (0, 0, 0), .2, .36, w, s, lean=(.12, -.05), n=(44, 24), tie=red, folds=9, thin=True)
        with k.at(.27, -.12, .0405, rx=-93.8, rz=50):
            paper_cup(k, "cup_1", lid=False)
    else:
        bag(k, (-.2, 0, 0), .27, .5, g, s, lean=(-.04, 0), n=(42, 24))
        with k.at(.25, -.04, 0, rz=12):
            carton(k, .34, .26, .24, Mat("cardboard", k.pick(CARD), .85, wear=.6, dirt=.6), "open", .012)
            for i in range(5):
                can(k, f"can_{i}", k.u(-.1, .1), k.u(-.07, .07), .11 + .035 * i, rx=k.u(50, 110), rz=k.u(0, 360), crush=k.u(0, .4))


@kind("free_box", 4, {"stoop": 3, "kerb_bulk": 4, "sidewalk_home": 4}, "moving")
def free_box(k):
    w, d, h = k.each([(.46, .34, .26), (.42, .3, .22), (.5, .38, .28), (.4, .3, .2)])
    carton(k, w, d, h, Mat("cardboard", k.pick(CARD), .85, wear=.6, dirt=.45, var=.07), "open", .012, word=f"mark_{k.each([2, 6, 6, 2])}")

    def mug(x, y, z, tint, rx=0, ry=0, rz=0, label=None):
        c = Mat("ceramic", tint, .14, wear=.1, dirt=.15, dust=.2)
        with k.at(x, y, z, rx, ry, rz):
            k.lathe(fillet([(0, .003), (.032, .003), (.035, 0), (.041, .012), (.041, .094), (.0385, .095), (.037, .012), (0, .01)], [0, .001, .002, .008, .001, .001, .006, 0]), c, 24)
            k.tube(spline([(.04, 0, .08), (.062, 0, .082), (.072, 0, .055), (.06, 0, .028), (.04, 0, .022)], 4), .0055, c, 8, flat=.7)
            if label:
                k.decal(label, (0, -.041, .05), (0, -1, 0), w=.05, rough=.2)
    if k.n == 0:  # books standing spine up, one on top
        x = -w / 2 + .035
        i = 0
        while x < w / 2 - .04:
            t = k.u(.016, .042)
            with k.at(x + t / 2, k.u(-.02, .02), .012, ry=k.u(-3, 5)):
                with k.at(0, 0, 0, ry=90, rz=0):
                    book(k, i * 5 + 1, k.u(.17, .21), k.u(.2, .26), t, x=-.105, z=-t / 2)
            x += t + .004
            i += 1
        with k.at(.03, -.02, .235, rz=24, rx=5):
            book(k, 3, .15, .22, .03)
    elif k.n == 1:  # kitchen things
        crumple(k, (-.1, .04, .1), .08)
        crumple(k, (.12, -.05, .09), .08)
        mug(-.1, -.06, .13, "#2f5f7a", rx=20, rz=40, label="stick_3")
        mug(.0, .03, .14, "#e9e4d8", rx=-60, rz=100, label="stick_7")
        mug(.13, .06, .13, "#c8932c", rx=8, rz=200)
        pl = Mat("ceramic", "#e6e4dc", .12, wear=.05, dirt=.15)
        with k.at(.09, -.06, .15, rx=62, rz=20):
            for i in range(4):
                k.lathe(fillet([(0, .0), (.06, 0), (.075, .005), (.12, .016), (.12, .018), (.074, .008), (0, .003)], .002), pl, 28, c=(0, 0, i * .008))
        bottle(k, "wine", "#121d0d", "wine_2", x=-.15, y=.06)
    elif k.n == 2:  # toys and a frame
        for i, (c, s) in enumerate((("#c8372c", .05), ("#2f6fb0", .045), ("#e2b22c", .05), ("#3f8a52", .04), ("#c8372c", .04))):
            with k.at(k.u(-.16, .16), k.u(-.1, .1), .2 + .02 * i, rx=k.u(0, 90), ry=k.u(0, 90), rz=k.u(0, 90)):
                k.box((0, 0, 0), (s, s, s), Mat("wood_paint", c, .5, wear=.9), .003)
        with k.at(-.08, .1, .1, rx=8, ry=8):  # frame
            f = Mat("wood_finish", "#4a2f1d", .4, wear=.5)
            k.box((0, 0, .02), (.32, .02, .028), f, .003), k.box((0, 0, .38), (.32, .02, .028), f, .003)
            for s in (-1, 1):
                k.box((s * .146, 0, .2), (.028, .02, .34), f, .003)
            k.box((0, .004, .2), (.27, .004, .34), Mat("paper", "#cdbf9a", .3), 0)
            k.decal("flyer_2", (0, 0, .2), (0, -1, 0), w=.2)
        crumple(k, (.12, .0, .12), .1)
        crumple(k, (-.05, -.08, .1), .09)
        with k.at(.11, -.06, .25, rz=30, rx=12):  # a small robot toy
            t = Mat("plastic", "#7f9aa8", .4, wear=.6)
            k.box((0, 0, 0), (.07, .05, .08), t, .008), k.box((0, 0, .066), (.055, .045, .045), t.but(tint="#d8d4c8"), .008)
            for s in (-1, 1):
                with k.at(s * .013, -.023, .07, rx=90):
                    k.lathe(fillet([(0, 0), (.008, 0), (.008, .004), (0, .005)], .001), Mat("plastic", "#1c1c1e", .15), 10, detail=True)
                k.tube([(s * .035, 0, .025), (s * .055, -.005, .0), (s * .055, -.03, -.015)], .009, t, 7)
            k.tube([(0, 0, .088), (0, 0, .115)], .002, t, 5, detail=True)
            k.lathe([(0, .112), (.006, .116), (.006, .12), (0, .125)], Mat("plastic", "#c8372c", .3), 8, detail=True)
    else:  # records and a cable nest
        for i in range(9):  # sleeves
            with k.at(-.12 + i * .012, .01, .02, ry=k.u(4, 9), rx=k.u(-1, 1)):
                k.box((0, 0, .157), (.004, .315 * .9, .315), Mat("paper", k.pick("#d8c9a4 #3f5f7a #a83a2c #232326 #cfd6cf #7a8f4a"), .4, wear=.8, dirt=.2), .0008)
        for j in range(3):
            P = [(.1 + .07 * math.cos(a * 2.2 + j) * (1 + .2 * math.sin(a * 5)), .07 * math.sin(a * 2.2 + j), .1 + .03 * j + .02 * math.sin(a * 3 + j)) for a in np.linspace(0, 7, 36)]
            k.tube(P, .003, Mat("rubber", k.pick("#1d1d1f #e4e1da #2a2a2c"), .5), 5)
        k.box((.12, .05, .16), (.06, .045, .035), Mat("plastic", "#1d1d1f", .5), .004)
    if k.n != 3:
        note(k, k.each([7, 2, 0]), (w / 2, 0, h * .55), (1, 0, 0), w=.15, rot=k.u(-6, 6))


def _cabinet(k, W, D, H, m, t=.018, back=True, edge=None):
    """carcass standing on z = 0: sides, top, bottom, back"""
    for s in (-1, 1):
        k.box((s * (W / 2 - t / 2), 0, H / 2), (t, D, H), m, .0015)
    k.box((0, 0, H + t / 2), (W + .012, D + .012, t), m, .002)
    k.box((0, 0, t / 2 + .0), (W - 2 * t, D - .004, t), m, .001)
    if back:
        k.box((0, D / 2 - .004, H / 2), (W - .004, .004, H - .004), CHIP, 0)


def _drawer(k, W, h, D, m, out=0.0, knob=None, front=.018, z=0.0, inside=None):
    k.box((0, -D / 2 - out + front / 2 - .001, z), (W, front, h), m, .002)
    i = inside or CHIP
    if out > .01:
        for s in (-1, 1):
            k.box((s * (W / 2 - .018), -out / 2, z - .01), (.01, D - .03, h * .62), i, .0008)
        k.box((0, -out / 2, z - h * .32), (W - .04, D - .03, .005), i, 0)
    if knob:
        with k.at(0, -D / 2 - out - .0005, z, rx=90):
            k.lathe(fillet([(.006, 0), (.006, .012), (.015, .018), (.015, .024), (0, .028)], .003), knob, 14)


@kind("nightstand", 4, {"kerb_bulk": 5, "stoop": 1, "sidewalk_home": 2}, "furniture")
def nightstand(k):
    if k.n == 0:  # white laminate, one drawer gone
        W, D, H = .45, .39, .5
        _cabinet(k, W, D, H, LAM)
        _drawer(k, W - .042, .21, D, LAM, 0, Mat("steel", "#9a9b9b", .35), z=.37)
        for s in (-1, 1):
            k.box((s * (W / 2 - .024), 0, .14), (.01, D - .06, .012), Mat("steel", "#b5b7b7", .4), .001)
        k.box((0, 0, .25), (W - .036, D - .02, .012), CHIP, 0)
        note(k, 0, (.03, -.1, H + .018), (0, 0, 1), up=(0, 1, 0), rot=k.u(-12, 12))
    elif k.n == 1:  # walnut on splayed legs
        m = Mat("wood_finish", "#6b4327", .38, wear=.6, dirt=.3)
        with k.at(0, 0, .2):
            _cabinet(k, .5, .38, .28, m)
            _drawer(k, .455, .115, .38, m, 0, Mat("paint", "#a5803a", .3, .9), z=.205)
            _drawer(k, .455, .115, .38, m, .11, Mat("paint", "#a5803a", .3, .9), z=.082, inside=Mat("wood", "#b8976a"))
        for x in (-1, 1):
            for y in (-1, 1):
                k.tube([(x * .19, y * .14, .205), (x * .235, y * .175, 0)], [.017, .0095], m, 10)
        with k.at(-.12, .04, .5):
            k.lathe(fillet([(0, .0), (.04, 0), (.04, .008), (0, .008)], .002), Mat("wood", "#b39162", .8), 20)  # coaster
    elif k.n == 2:  # painted, chippy, with a lower shelf
        m = Mat("wood_paint", "#7f9a93", .6, wear=1, dirt=.5)
        for x in (-1, 1):
            for y in (-1, 1):
                k.beam((x * .18, y * .15, 0), (x * .18, y * .15, .58), .034, .034, m)
        k.box((0, 0, .59), (.46, .4, .02), m, .005)
        k.box((0, 0, .18), (.37, .31, .015), m, .002)
        for s in (-1, 1):
            k.box((s * .18, 0, .5), (.014, .27, .13), m, .001)
        k.box((0, .15, .5), (.33, .014, .13), m, .001)
        _drawer(k, .322, .12, .32, m, .04, Mat("ceramic", "#e6e1d4", .2), z=.5, inside=Mat("wood", "#b8976a"))
        for i, (a, b) in enumerate(((2, 18), (6, 60), (9, -10))):
            book(k, a, k.u(.13, .17), k.u(.19, .24), k.u(.018, .035), x=k.u(-.04, .04), y=k.u(-.03, .03), z=.188 + i * .036, rz=b)
    else:  # knocked over, a leg off
        m = Mat("wood_finish", "#8a5a30", .4, wear=.7, dirt=.4)
        with k.at(0, 0, .24, ry=90):
            _cabinet(k, .46, .36, .34, m)
            _drawer(k, .42, .14, .36, m, .17, Mat("steel", "#8d8e8e", .3), z=.245)
            _drawer(k, .42, .14, .36, m, .02, Mat("steel", "#8d8e8e", .3), z=.095)
            for x in (-1, 1):
                for y in (-1, 1):
                    if (x, y) != (-1, -1):
                        k.tube([(x * .19, y * .14, 0), (x * .2, y * .15, -.17)], [.018, .011], m, 10)
        with k.at(-.3, -.3, .014, ry=90, rz=35):
            k.tube([(0, 0, -.08), (0, 0, .09)], [.018, .011], m, 10)


@kind("bookshelf", 4, {"kerb_bulk": 5, "sidewalk_home": 1, "alley": 1}, "furniture")
def bookshelf(k):
    W, D, H, n = k.each([(.78, .27, 1.86, 5), (.42, .3, 1.1, 3), (.76, .29, .98, 2), (.6, .25, 1.5, 4)])
    m = k.each([Mat("wood_finish", "#b08a5a", .5, wear=.35, dirt=.3), LAM, Mat("wood_finish", "#3a2a20", .45, wear=.7, dirt=.35), Mat("wood", "#b8996c", .75, wear=.5, dirt=.5)])
    t = .019
    skew = k.each([.035, .0, -.02, .05])
    lie = k.n == 1

    def rack(P):  # out of square, boards sagging
        Q = P.copy()
        Q[:, 0] += skew * P[:, 2] / H
        Q[:, 2] -= .014 * np.clip(1 - (P[:, 0] / (W / 2)) ** 2, 0, 1) * (P[:, 2] > .1) * (P[:, 2] < H - .01)
        return Q
    with k.at(0, 0, D / 2 if lie else 0, rx=-90 if lie else 0):
        with k.warp(rack):
            for s in (-1, 1):
                k.box((s * (W / 2 - t / 2), 0, H / 2), (t, D, H), m, .0015, (1, 1, 4))
            zs = [.05 + (H - .06) * i / n for i in range(n + 1)]
            for i, z in enumerate(zs):
                if k.n == 0 and i == 3:  # one board slid down at an end
                    with k.at(0, 0, z - .06, ry=9.5):
                        k.box((0, 0, 0), (W - 2 * t - .004, D - .012, t), m, .0015)
                    continue
                k.box((0, -.004, z), (W - 2 * t, D - .012, t), m, .0015, (6, 1, 1))
            if k.n != 3:
                with k.at(0, D / 2 + .002, H / 2 + .02, rz=0 if k.n != 2 else 5, rx=0):
                    k.box((0, 0, 0), (W - .004, .004, H - .05), CHIP.but(tint="#8f7a5a"), 0, (4, 1, 6))
            else:  # open ladder back with a brace
                k.beam((-W / 2, D / 2 + .004, .1), (W / 2, D / 2 + .004, H - .1), .03, .008, Mat("steel", "#8f9091", .5, wear=.6), (0, 1, 0), .001)
            for s in (-1, 1):
                for z in zs[1:-1]:
                    screw(k, (s * W / 2, -.08, z), (s, 0, 0), .006, Mat("steel", "#8a8b8b"))
            if k.n == 2:
                x = -W / 2 + t + .004
                for i in range(9):
                    b = k.u(.018, .045)
                    q = k.u(.12, .17)
                    if i < 8:
                        shelf_book(k, i * 7 + 2, q, k.u(.19, .24), b, x + b / 2, zs[1] + t / 2 + .001, -D / 2 + k.u(.015, .04))
                    else:
                        with k.at(x + .05, 0, zs[1] + t / 2 + .012, ry=-19):
                            shelf_book(k, 11, q, .21, b, 0, 0, -D / 2 + .03)
                    x += b + .002
    k.touch((0, -D / 2, .1), .3, .5, dirt=True)


@kind("floor_lamp", 4, {"kerb_bulk": 4, "stoop": 1, "sidewalk_home": 1}, "furniture")
def floor_lamp(k):
    m = [Mat("steel", "#8f8a80", .35, wear=.2, dirt=.3), Mat("paint", "#1c1c1d", .45, wear=.5, dirt=.3), Mat("wood", "#a9875a", .5, wear=.4), Mat("paint", "#a5803a", .3, .9, wear=.4, dirt=.4)][k.n]
    cord = Mat("rubber", k.each(["#d8d2c4", "#1b1b1c", "#1b1b1c", "#8a7a5a"]), .5)

    def shade(r0, r1, h, z, tilt, tint, dent=.02):
        with k.at(0, 0, z, rx=tilt, ry=k.u(-8, 8)):
            c = Mat("canvas", tint, .95, wear=.1, dirt=.35, var=.05, scale=.7)
            with k.warp(lump(dent, .22, k.seed % 77)):
                k.grid(lambda u, v: ((r0 + (r1 - r0) * v) * np.cos(u * TAU), (r0 + (r1 - r0) * v) * np.sin(u * TAU), h * (v - .5)), 32, 5, c, thick=.0025, closed_u=True, solid=False)
                for r, zz in ((r0, -h / 2), (r1, h / 2)):
                    t = np.linspace(0, TAU, 28, endpoint=False)
                    k.tube(np.column_stack([r * np.cos(t), r * np.sin(t), 0 * t + zz]), .0035, c.but(tint=lin(tint) * .8), 5, closed=True, up=(0, 0, 1), detail=True)
            for i in range(3):
                a = i * TAU / 3
                k.tube([(0, 0, h * .3), (r1 * math.cos(a), r1 * math.sin(a), h / 2)], .002, Mat("steel", "#9a9a9a"), 4, detail=True)
            k.lathe(fillet([(.014, -.06), (.018, -.05), (.018, 0), (.012, .01), (.028, .05), (.03, .075), (.02, .1), (0, .108)], .006), Mat("ceramic", "#e6e3da", .3), 14)
    if k.n == 2:  # tripod
        for i in range(3):
            a = math.radians(90 + 120 * i)
            k.tube([(.02 * math.cos(a), .02 * math.sin(a), 1.2), (.3 * math.cos(a), .3 * math.sin(a), 0)], [.017, .013], m, 10)
        k.lathe(fillet([(0, 1.12), (.04, 1.13), (.045, 1.17), (.03, 1.21), (.012, 1.22), (.012, 1.28), (0, 1.28)], .006), Mat("steel", "#8f8a80", .35), 18)
        shade(.24, .2, .28, 1.4, 0, "#d9cfb6")
        end = (0, 0, 1.12)
    else:
        k.lathe(fillet([(0, 0), (.14, 0), (.14, .012), (.05, .03), (.018, .036), (.014, .06), (0, .06)], .004), m, 32, least=12)
        H = k.each([1.42, 1.72, 0, 1.36])
        bow = .05 if k.n == 1 else .0
        k.tube([(0, 0, .03), (bow * .4, 0, H * .5), (bow, 0, H)], .0115, m, 10)
        for z in (.52, .98):
            k.lathe(fillet([(.0115, z - .012), (.015, z - .01), (.015, z + .01), (.0115, z + .012)], .002), m, 12, c=(bow * z / H, 0, 0), detail=True)
        if k.n == 1:  # torchiere with a reading arm
            with k.at(bow, 0, H, rx=9):
                k.lathe(fillet([(.012, -.02), (.03, 0), (.12, .05), (.16, .09), (.158, .092), (.115, .054), (.025, .008), (0, .006)], .004), Mat("plastic", "#d8d5cc", .5, wear=.3, dirt=.4), 30)
            k.tube(spline([(bow * .6, 0, H * .62), (.06, -.1, H * .68), (.08, -.24, H * .72), (.07, -.3, H * .66)], 4), .006, m, 7)
            with k.at(.07, -.31, H * .64, rx=30):
                k.lathe(fillet([(.012, .03), (.03, .02), (.055, -.05), (.053, -.05), (.028, .014), (0, .02)], .004), m, 20)
        else:
            shade(*k.each([(.21, .13, .26), 0, 0, (.2, .2, .22)]), H + .06, k.each([7, 0, 0, 14]), k.each(["#e2d9c2", "", "", "#a8543c"]), .03)
        end = (0, .13, .008)
    P = [end if k.n != 2 else (.0, .02, 1.1), (.05, .2, .006) if k.n != 2 else (.05, .1, .5), (.2, .27, .005), (.33, .18, .005), (.4, .02, .005), (.3, -.1, .012), (.22, .0, .005), (.3, .08, .012), (.44, -.02, .005)]
    P = spline(P, 5)
    k.tube(P, .0032, cord, 5)
    with k.at(*P[-1][:2], .011, rz=-30, ry=90):
        k.lathe(fillet([(.004, -.03), (.011, -.012), (.013, .008), (0, .01)], .003), cord, 8)
        for s in (-1, 1):
            k.box((0, s * .0065, .017), (.006, .0015, .016), Mat("steel", "#b5a06a"), 0, detail=True)


@kind("old_tv", 4, {"kerb_bulk": 5, "alley": 2, "sidewalk_home": 1}, "electronics")
def old_tv(k):
    gl = Mat("ceramic", "#0c0d0f", .07, wear=0, dirt=.25, dust=.4)
    if k.n in (0, 2):  # tube television
        W, H, D = k.each([(.52, .44, .42), 0, (.36, .33, .34), 0])
        m = Mat("plastic_grain", k.each(["#26272a", 0, "#b9b5aa"]), .55, wear=.4, dirt=.5, dust=.6)
        sq = lambda w, h, y, r, z=0.0: np.column_stack([(q := rrect(w, h, r, 4))[:, 0], np.full(len(q), y), q[:, 1] + H / 2 + z])
        k.loft([sq(W * .97, H * .96, -D / 2, .02), sq(W, H, -D / 2 + .012, .024), sq(W, H, -D / 2 + .1, .024), sq(W * .93, H * .9, -D / 2 + .13, .03, -.01), sq(W * .8, H * .75, D * .12, .05, -.02), sq(W * .62, H * .6, D * .42, .05, -.03), sq(W * .58, H * .55, D / 2, .04, -.03)][::-1], m, sharp=35)
        sw, sh = W * .8, H * .72
        zc = H * .55
        k.grid(lambda u, v: ((u - .5) * sw, -D / 2 - .004 - .016 * (1 - (2 * u - 1) ** 2) * (1 - (2 * v - 1) ** 2) + .014 * np.maximum(np.abs(2 * u - 1), np.abs(2 * v - 1)) ** 8, zc + (v - .5) * sh), 14, 12, gl, solid=True, sharp=80)
        fr = rrect(sw + .02, sh + .02, .03, 4)
        k.tube(np.column_stack([fr[:, 0], np.full(len(fr), -D / 2 - .001), fr[:, 1] + zc]), .011, m.but(tint=m.tint * .55), 6, closed=True, up=(0, 1, 0), simplify=False)
        for i in range(5):
            k.box((W * .1 + i * .03, -D / 2 - .001, H * .09), (.018, .006, .008), m.but(tint=m.tint * .6), .002, detail=True)
        for i in range(9):
            for s in (-1, 1):
                k.box((s * W * .43, -D / 2 - .0005, H * .3 + i * .014), (.018, .003, .005), m.but(tint="#0e0e0e"), 0, detail=True)
        k.tube(spline([(.05, D / 2, .08), (.06, D / 2 + .05, .02), (.16, D / 2 + .04, .006), (.24, D / 2 - .06, .006), (W / 2 + .06, .05, .006), (W / 2 + .05, -.06, .006)], 5), .0035, Mat("rubber", "#1b1b1c", .5), 5)
        note(k, 1, (-W * .1, -D / 2 - .02, zc + .02), (0, -1, 0), w=.15, rot=k.u(-8, 8))
    else:  # flat screen
        W, H = k.each([0, (.93, .55), 0, (.73, .43)])
        m = Mat("plastic", "#141416", .28, wear=.3, dirt=.4)
        lie = k.n == 3
        with k.at(0, 0, .02 if lie else .075, rx=-83 if lie else -2):
            k.box((0, 0, H / 2), (W, .035, H), m, .005, (4, 1, 3))
            k.box((0, .028, H * .45), (W * .7, .03, H * .6), m.but(tint="#1d1d1f", rough=.6), .01)
            k.box((0, -.0178, H / 2 + .006), (W - .05, .001, H - .06), gl.but(rough=.18), 0)
            for i in range(10):  # cracks from one blow
                a = i * 2.4
                q = [(W * .2, H * .62)]
                for j in range(4):
                    q.append((q[-1][0] + math.cos(a) * k.u(.02, .06), q[-1][1] + math.sin(a) * k.u(.02, .05)))
                    a += k.u(-.5, .5)
                k.tube([(np.clip(x, -W / 2 + .03, W / 2 - .03), -.0184, np.clip(z, .045, H - .03)) for x, z in q], [.0011] * 4 + [.0003], Mat("ceramic", "#8d9298", .3, dust=0, dirt=0), 3, caps=False, detail=True)
            if not lie:
                note(k, 1, (-W * .22, -.018, H * .55), (0, -1, 0), w=.15, rot=-4)
        if not lie:
            k.box((0, .01, .05), (.07, .03, .09), m, .004)
            k.box((0, .02, .008), (.45, .24, .014), m, .006)


@kind("toilet", 3, {"kerb_bulk": 3, "construction": 2, "alley": 1}, "renovation")
def toilet(k):
    c = Mat("ceramic", k.each(["#e4e2db", "#d9c9a8", "#e4e2db"]), .1, wear=.05, dirt=.45, var=.02)

    def ring(x, y0, y1, z, sq=2.2):
        t = np.linspace(0, TAU, 28, endpoint=False)
        a, b = np.cos(t), np.sin(t)
        w = x * (1 - .13 * np.clip(-b, 0, 1) ** 2)
        return np.column_stack([np.sign(a) * np.abs(a) ** (2 / sq) * w, (y0 + y1) / 2 + np.sign(b) * np.abs(b) ** (2 / sq) * (y1 - y0) / 2, np.full(28, z)])
    k.loft([ring(.105, -.15, .22, 0, 3), ring(.11, -.155, .225, .012, 3), ring(.1, -.13, .215, .05, 2.8), ring(.098, -.12, .22, .15, 2.5), ring(.125, -.2, .235, .24), ring(.17, -.31, .25, .33), ring(.182, -.345, .25, .375), ring(.184, -.35, .25, .392),
            ring(.176, -.342, .24, .398), ring(.14, -.29, .13, .396), ring(.13, -.28, .12, .37), ring(.1, -.22, .08, .27), ring(.05, -.12, .03, .19)], c, (True, True), sharp=50)
    k.lathe([(0, .235), (.085, .235)], Mat("ceramic", "#6f7a72", .03, dirt=.4), 16, c=(0, -.07, 0), sy=1.3)
    if k.n != 1:
        with k.at(0, .27, .39):
            k.loft([np.column_stack([(q := rrect(w, d, .035, 4))[:, 0], q[:, 1], np.full(len(q), z)]) for w, d, z in ((.38, .15, 0), (.4, .16, .02), (.43, .175, .3), (.43, .175, .325))], c, sharp=50)
            k.loft([np.column_stack([(q := rrect(w, d, .035, 4))[:, 0], q[:, 1], np.full(len(q), z)]) for w, d, z in ((.445, .19, .326), (.452, .196, .335), (.45, .194, .355), (.43, .175, .362))], c, sharp=50)
            k.tube([(-.16, -.088, .27), (-.16, -.105, .27), (-.09, -.108, .262)], [.012, .007, .006], Mat("steel", "#c4c6c7", .15), 9)
    s = Mat("plastic", "#e9e7e0" if k.n != 1 else "#cdbb95", .25, wear=.2, dirt=.4)
    q = ring(.186, -.355, .15, 0)[:, :2]
    if k.n != 2:
        with k.at(0, 0, .402, rx=0):
            k.prism(q, 0, .016, s, .005)
            k.prism(q * [.985, .99], .018, .034, s, .006)
        for x in (-.07, .07):
            k.lathe(fillet([(0, 0), (.014, 0), (.014, .036), (0, .038)], .003), s, 10, c=(x, .165, .4), detail=True)
    else:
        note(k, 6, (0, .18, .56), (0, -1, 0), w=.15, rot=5)
        crumple(k, (.0, -.1, .3), .09, "#d9d6cc")
    k.touch((0, -.1, .35), .2, .35, dirt=True)


@kind("suitcase", 4, {"kerb_bulk": 4, "stoop": 1, "bus_stop": 1, "office_lobby": 1, "alley": 1}, "luggage")
def suitcase(k):
    W, H, D = k.each([(.45, .64, .26), (.42, .58, .24), (.62, .42, .19), (.48, .7, .3)])
    al = Mat("steel", "#a9abad", .35, wear=.2, dirt=.3)
    bl = Mat("plastic", "#1b1b1d", .5, wear=.5, dirt=.5)
    if k.n == 2:  # old leather case with straps
        m = Mat("leather", "#7a4a2a", .5, wear=.9, dirt=.35, var=.08)
        with k.at(0, 0, H / 2):
            k.pillow((0, 0, 0), (W, D, H), m, .028, (8, 3, 6), puff=.008)
            ed = rrect(W + .004, H + .004, .03, 3)
            for y in (-1, 1):
                k.tube(np.column_stack([ed[:, 0], np.full(len(ed), y * D * .47), ed[:, 1]]), .006, m.but(tint="#5a331c", wear=.25), 6, closed=True, up=(0, 1, 0), simplify=False)
            k.tube(np.column_stack([ed[:, 0], np.full(len(ed), D * .12), ed[:, 1]]), .003, m.but(tint="#1d120b"), 4, closed=True, up=(0, 1, 0), simplify=False)
            for x in (-.2, .2):
                e = rrect(D + .014, H + .014, .035, 3)
                k.loft([np.column_stack([np.full(len(e), x + a), e]) for a in (-.016, .016)], m.but(tint="#5a331c"), (False, False), sharp=40)
                k.box((x, -D / 2 - .009, .11), (.045, .006, .04), Mat("paint", "#a5803a", .35, .9), .002)
            for x in (-.12, .12):
                k.box((x, 0, H / 2 + .008), (.045, .04, .012), Mat("paint", "#a5803a", .35, .9, wear=.6), .003)
            k.tube(spline([(-.075, 0, H / 2 + .008), (-.06, 0, H / 2 + .038), (0, 0, H / 2 + .045), (.06, 0, H / 2 + .038), (.075, 0, H / 2 + .008)], 4), .011, m, 9, flat=.7)
            for i, (x, z) in enumerate(((-.05, .06), (.08, -.08), (-.1, -.1), (.02, .13))):
                k.decal(f"stick_{i * 2 + 1}", (x, -D / 2 - .01, z), (0, -1, 0), w=.085, rot=k.u(-25, 25))
        return
    tip = dict(rx=-88) if k.n == 3 else {}
    with k.at(**tip):
        with k.at(0, 0, .045 + H / 2):
            if k.n in (0, 3):  # hard shell with ribs
                m = Mat("plastic_grain", k.each(["#4a6a7f", 0, 0, "#8f2f3a"]), .4, wear=.7, dirt=.35, scale=.7)
                sd = k.seed % 99

                def shell(P):
                    Q = P.copy()
                    w = np.clip(1 - np.abs(P[:, 2]) / (H * .46), 0, 1) ** .3 * (np.abs(P[:, 1]) > D * .3)
                    Q[:, 1] += np.sign(P[:, 1]) * .006 * w * np.sign(np.sin(P[:, 0] / W * TAU * 4.5)) * np.abs(np.sin(P[:, 0] / W * TAU * 4.5)) ** .4
                    if k.n == 3:
                        Q[:, 1] += .035 * np.exp(-((P[:, 0] - .1) ** 2 + (P[:, 2] - .15) ** 2) / .008) * (P[:, 1] < 0)
                    return Q
                with k.warp(shell):
                    for s in (-1, 1):
                        k.pillow((0, s * D / 4, 0), (W, D / 2 - .004, H), m, .045, (34, 1, 6))
                e = rrect(W + .002, H + .002, .05, 4)
                k.tube(np.column_stack([e[:, 0], 0 * e[:, 0], e[:, 1]]), .005, bl, 5, closed=True, up=(0, 1, 0), simplify=False)
            else:  # soft, with a burst zip
                m = Mat("canvas", "#2f3440", .9, wear=.5, dirt=.5, scale=.5)
                with k.warp(lump(.012, .2, 5)):
                    k.pillow((0, 0, 0), (W, D, H), m, .035, (6, 2, 8), puff=.01)
                    k.pillow((0, -D / 2 - .012, -.07), (W * .84, .05, H * .56), m, .022, (5, 1, 5), puff=.008)
                    k.pillow((0, -D / 2 - .008, H * .33), (W * .84, .035, H * .2), m, .016, (5, 1, 2), puff=.006)
                for z in (H * .335, H * .23):
                    k.box((0, -D / 2 - .034, z * .73), (W * .72, .004, .008), bl, .001, detail=True)
                k.decal("rip_0", (.08, -D / 2 - .05, -.05), (0, -1, 0), w=.17, rot=k.u(60, 110))
                e = rrect(W + .004, H + .004, .04, 3)
                for y in (-D * .32, D * .36):
                    k.tube(np.column_stack([e[:, 0], np.full(len(e), y), e[:, 1]]), .004, bl, 5, closed=True, up=(0, 1, 0), simplify=False)
            up = k.each([.38, .0, 0, .2])
            for s in (-1, 1):
                k.tube([(s * .075, D * .3, H / 2 - .02), (s * .075, D * .3, H / 2 + .012 + up)], .0065, al, 7)
            k.box((0, D * .3, H / 2 + .02 + up), (.19, .028, .024), bl, .008)
            k.tube(spline([(-.07, 0, H / 2), (-.05, 0, H / 2 + .022), (.05, 0, H / 2 + .022), (.07, 0, H / 2)], 4), .009, bl, 7, flat=.6)
        for x in (-1, 1):
            for y in (-1, 1):
                if k.n == 1 and y < 0:
                    k.box((x * W * .36, y * D * .36, .022), (.03, .03, .044), bl, .006)
                elif not (k.n == 0 and x == 1 and y == -1):
                    caster(k, x * W * .4, y * D * .33, .052, .02, k.u(0, 360))
    k.touch((0, 0, 0), .3, .4)


@kind("armchair", 4, {"kerb_bulk": 5, "alley": 2, "sidewalk_home": 1}, "furniture", budget=8000)
def armchair(k):
    m = [Mat("canvas", "#66704f", .95, wear=0, dirt=.5, var=.1, scale=1.6), Mat("leather", "#6a4530", .42, wear=.9, dirt=.35, var=.08), Mat("canvas", "#8a8f96", .95, wear=.2, dirt=.6, var=.08, scale=.8), Mat("fleece", "#7d3a30", .95, wear=0, dirt=.5, var=.12, scale=.6)][k.n]
    W, D = k.each([(.88, .84), (.84, .86), (.78, .78), (.92, .88)])
    aw, ah, bh, bt = k.each([(.17, .58, .92, .2), (.2, .56, .86, .22), (.09, .62, .84, .15), (.2, .6, 1.02, .2)])
    sd = k.seed % 999
    foam = Mat("foam", "#d8b765", .95, wear=0, dirt=.3)

    def tired(P):
        Q = P + vnoise3(P, .22, sd, 2) * .022 * np.clip(P[:, 2:3] / .2, 0, 1)
        Q[:, 2] -= .03 * np.clip(P[:, 2] / .5, 0, 1) * np.clip(P[:, 0] / W + .5, 0, 1)
        # slack cloth: creases that run across, deepest where people sit and lean
        r = 1 - np.abs(vnoise(P * [.55, 1, 1] + 3, .085, sd + 5, 1) * 2 - 1)
        w = np.exp(-((P[:, 0] / (W * .5)) ** 2)) * np.clip((P[:, 2] - .3) / .1, 0, 1)
        Q -= (r ** 4 * (.004 + .007 * w))[:, None] * np.array([0, -1, .7])
        return Q

    knots = [((i - 1) * .15 + (.075 if j % 2 else 0) - .0375, .3 + j * .13) for i in range(3) for j in range(3)] if k.n in (0, 3) else []

    def tufts(P):  # the cloth is pulled in at every button and folds between them
        Q, f = P.copy(), P[:, 1] < 0
        for x, z in knots:
            d = np.hypot(P[:, 0] - x, P[:, 2] - z)
            Q[:, 1] += f * (.024 * np.exp(-(d / .035) ** 2) + .006 * np.exp(-(d / .075) ** 2))
        return Q
    piping = m.but(tint=m.tint * .72, wear=.1, var=.02)
    with k.warp(tired):
        k.box((0, 0, .19), (W - .04, D - .06, .2), m, .02, (4, 4, 2))
        for s in (-1, 1):
            k.pillow((s * (W - aw) / 2, -.02, .1 + (ah - .1) / 2), (aw, D - .06, ah - .1), m, min(.07, aw * .45), (2, 8, 5), puff=.012)
            if k.n in (0, 3):  # rolled arm fronts
                with k.at(s * (W - aw) / 2, -D / 2 + .012, ah - .085, rx=90):
                    k.lathe(fillet([(0, .012), (.085, .01), (.098, 0), (.098, -.1), (.096, -D * .7), (0, -D * .7)], .008), m, 22)
                    q = circle(.099, k.seg(22), .006)
                    k.tube(q, .0045, piping, 5, closed=True, up=(0, 0, 1), detail=True, simplify=False)
                    for a in np.linspace(0, TAU, 14, endpoint=False) + .2:  # gathered towards the middle
                        c, e = math.cos(a), math.sin(a)
                        k.tube([(c * .05, e * .05, .0085), (c * .075, e * .075, .0118), (c * .094, e * .094, .0075)], [.0012, .0028, .0036], m, 3, flat=.6, detail=True)
        with k.at(0, D / 2 - bt / 2 - .02, .1, rx=-8):
            with k.warp(tufts):
                k.pillow((0, 0, (bh - .1) / 2), (W - 2 * aw * .6, bt, bh - .1), m, .07, (18, 1, 18) if knots else (9, 2, 8), puff=.02)
            for x, z in knots:
                with k.at(x, -bt / 2 + .0095 - .02 * math.sqrt(max(0, (1 - (x / (W / 2 - aw * .6)) ** 2) * (1 - (z / (bh - .1) * 2 - 1) ** 2))), z, rx=90):
                    k.lathe(fillet([(.014, -.004), (.0125, .005), (0, .0075)], .003), m.but(tint=m.tint * .7), 10, detail=True)
        with k.at(k.each([.0, .02, -.03, 0]), -.06 - k.each([0, .06, 0, .02]), .36, ry=k.each([2, -4, 5, 0]), rz=k.u(-4, 4)):
            k.pillow((0, 0, 0), (W - 2 * aw - .01, D - bt - .03, .15), m, .05, (12, 11, 1), puff=.025)
            e = rrect(W - 2 * aw - .012, D - bt - .034, .05, 3)
            for z in (-.055, .055):
                k.tube(np.column_stack([e, np.full(len(e), z)]), .005, piping, 5, closed=True, up=(0, 0, 1), detail=True, simplify=False)
    ft = Mat("wood_finish", "#3f2817", .4, wear=.7, dirt=.4)
    for x in (-1, 1):
        for y in (-1, 1):
            if k.n == 1 and (x, y) == (1, -1):
                continue
            k.lathe(fillet([(0, 0), (.018, 0), (.027, .095), (0, .095)], .004), ft, 12, c=(x * (W / 2 - .09), y * (D / 2 - .1), 0))
    # the cat, the years
    k.decal(f"rip_{k.n % 3}", (-(W / 2 - aw * .4), -D / 2 + .02, ah * .55), (0, -1, 0), w=.17, h=.2, rot=k.u(70, 110), reach=.12, rough=.95)
    if k.n in (1, 2):
        k.decal("rip_2", (.06, -.12, .5), (0, 0, 1), (0, 1, 0), w=.24, h=.16, rot=k.u(0, 360), reach=.14, rough=.95)
    if k.n == 0:
        note(k, 0, (0, D / 2 - bt - .05, .74), (0, -1, .1), w=.18, rot=-7)
    k.touch((0, -D / 2, .4), .3, .6), k.touch((-W / 2, 0, ah), .25, .8), k.touch((W / 2, -.1, ah), .25, .8)
    k.touch((0, -.1, .45), .28, .4, dirt=True)


@kind("wood_chair", 4, {"kerb_bulk": 5, "stoop": 2, "sidewalk_home": 2, "cafe": 2, "alley": 1}, "furniture")
def wood_chair(k):
    m = [Mat("wood_finish", "#8a5a32", .4, wear=.6, dirt=.3), Mat("wood_paint", "#cfc8b4", .55, wear=1, dirt=.4), Mat("wood_finish", "#3f2a1d", .4, wear=.7, dirt=.35), Mat("wood_paint", "#4f7f8a", .5, wear=1, dirt=.4)][k.n]
    sh, w0, w1, d = .45, .4, .36, .39
    turned = k.n in (0, 1)
    tip = k.n == 3
    with k.at(**(dict(rx=-90, rz=40) if tip else dict(ry=k.each([0, 1.2, 0, 0])))):
        for x in (-1, 1):
            f0, f1 = np.array([x * w0 * .5, -d * .52, 0]), np.array([x * w0 * .42, -d * .44, sh - .02])
            if turned:
                q = lambda t: f0 + (f1 - f0) * t
                k.tube([q(t) for t in (0, .1, .16, .2, .5, .72, .76, .8, 1)], [.011, .014, .02, .015, .02, .016, .021, .016, .015], m, 10, sharp=50)
            else:
                k.beam(f0, f1, .03, .03, m, (0, 1, 0), .004)
            b = spline([(x * w1 * .5, d * .56, 0), (x * w1 * .48, d * .47, sh * .6), (x * w1 * .49, d * .46, sh), (x * w1 * .53, d * .56, .72), (x * w1 * .56, d * .72, .92)], 4)
            if turned:
                k.tube(b[:9], np.linspace(.012, .017, 9), m, 9)
            else:
                k.tube(b, .0165, m, 6, flat=1.15, sharp=30)
            k.beam((x * w0 * .47, -d * .5, .16), (x * w1 * .49, d * .52, .2), .018, .018, m, bev=.004)
        k.beam((-w0 * .47, -.02, .175), (w0 * .47, -.02, .175), .018, .018, m, bev=.004)
        seat = fillet([(-w0 / 2 - .01, -d / 2 - .02), (w0 / 2 + .01, -d / 2 - .02), (w1 / 2 + .01, d / 2), (-w1 / 2 - .01, d / 2)], .04, 4, closed=True)
        if k.n == 2:  # rails and a broken cane seat
            for (a, b) in (((-w0 / 2, -d / 2), (w0 / 2, -d / 2)), ((w0 / 2, -d / 2), (w1 / 2, d / 2)), ((w1 / 2, d / 2), (-w1 / 2, d / 2)), ((-w1 / 2, d / 2), (-w0 / 2, -d / 2))):
                k.beam((*a, sh - .012), (*b, sh - .012), .05, .035, m, (0, 0, 1), .004)
            k.grid(lambda u, v: ((u - .5) * (w0 - .05), (v - .5) * (d - .04), sh + .008 - .05 * np.exp(-((u - .55) ** 2 + (v - .45) ** 2) / .03)), 14, 14, Mat("wicker", "#c4a06a", .8, wear=0, dirt=.4), thick=.003,
                   keep=lambda u, v: ((u - .58) ** 2 + (v - .42) ** 2 + .015 * np.sin(u * 40) * np.sin(v * 33)) > .022)
            for i in range(9):
                a = i * .7
                k.tube(spline([(.03 + .07 * math.cos(a), -.03 + .07 * math.sin(a), sh - .02), (.03 + .03 * math.cos(a), -.03 + .03 * math.sin(a), sh - .05 - k.u(0, .05))], 2), .0018, Mat("wicker", "#c4a06a"), 3, caps=False, detail=True)
        else:
            with k.warp(lambda P: P - np.column_stack([0 * P[:, 0], 0 * P[:, 0], .012 * np.exp(-((P[:, 0] / .12) ** 2 + ((P[:, 1] - .02) / .12) ** 2)) * (P[:, 2] > sh)])):
                k.prism(seat, sh - .016, sh + .012, m, .005)
        if turned:  # spindle back
            k.tube(spline([(-w1 * .5, d * .43, sh + .01), (-w1 * .58, d * .6, .74), (-w1 * .36, d * .74, .93), (0, d * .78, .97), (w1 * .36, d * .74, .93), (w1 * .58, d * .6, .74), (w1 * .5, d * .43, sh + .01)], 6), .0125, m, 9)
            for i in range(5 if k.n == 0 else 7):
                if k.n == 1 and i == 4:
                    continue
                t = (i + .5) / (5 if k.n == 0 else 7) - .5
                e = (t * w1 * 1.0, d * (.78 - .25 * t * t * 1.2), .965 - .42 * t * t)
                k.tube([(t * w1 * .75, d * .44, sh), tuple((np.array([t * w1 * .75, d * .44, sh]) + e) / 2), e], [.006, .009, .005], m, 8)
        else:
            for z in ((.6, .75, .89) if k.n == 2 else (.87,)):
                y = np.interp(z, [.45, .72, .92], [d * .46, d * .56, d * .72])
                k.grid(lambda u, v: ((u - .5) * w1 * 1.08, y + .02 * (1 - (2 * u - 1) ** 2) + (v - .5) * .02, z + (v - .5) * (.055 if k.n == 2 else .09) + .008 * (1 - (2 * u - 1) ** 2)), 8, 2, m, thick=.014, sharp=50)
            if k.n == 3:
                k.box((0, d * .56, .66), (.09, .012, .4), m, .003)
    if k.n == 1:
        note(k, 0, (0, -.03, sh + .012), (0, 0, 1), up=(0, 1, 0), rot=k.u(-14, 14), taped=False)
    if tip:
        with k.at(.3, -.1, .016, rx=90, rz=70):
            k.tube([(0, 0, -.13), (0, 0, .14)], [.012, .016], m, 9)


@kind("wall_mirror", 3, {"kerb_bulk": 4, "stoop": 1, "alley": 1}, "furniture", back=True)
def wall_mirror(k):
    W, H = k.each([(.6, .9), (.4, 1.3), (.7, .7)])
    f = [Mat("paint", "#a5803a", .35, .8, wear=.7, dirt=.4), Mat("wood_paint", "#e0dbcf", .5, wear=.9, dirt=.4), Mat("wood_finish", "#4a2f1d", .4, wear=.6)][k.n]
    gl = Mat(label=f"mirror_{k.n}", rough=.02, metal=1.0, wear=0, dirt=.05, dust=.1, var=0)  # printed sheets have no relief: the reflection stays straight
    with k.at(0, 0, .004, rx=-k.u(8, 13), rz=0):
        if k.n == 2:
            with k.at(0, 0, W / 2, rx=90):
                k.lathe(fillet([(.29, -.012), (.35, -.012), (.35, .008), (.33, .016), (.3, .01), (.29, .004)], .004), f, 44, least=18)
                q = circle(.292, k.seg(44, 18), .003)
                k.add(q, [list(range(len(q)))], gl, q[:, :2] / .584 + .5, solid=False)
                k.lathe([(.33, -.012), (0, -.012)], CHIP, 24)
        else:
            b = k.each([.065, .035, 0])
            t = .022
            for s in (-1, 1):
                k.box((s * (W - b) / 2, 0, H / 2), (b, t, H), f, .005, grain=2), k.box((0, 0, H / 2 + s * (H - b) / 2), (W - 2 * b + .002, t, b), f, .005, grain=0)
                if k.n == 0:
                    for q in (.012, b - .012):
                        k.box((s * (W / 2 - q), -t / 2, H / 2), (.008, .006, H - 2 * q), f, .002, grain=2, detail=True)
                        k.box((0, -t / 2, H / 2 + s * (H / 2 - q)), (W - 2 * q, .006, .008), f, .002, grain=0, detail=True)
            k.decal(f"mirror_{k.n}", (0, .001, H / 2), (0, -1, 0), w=W - b * 1.8, h=H - b * 1.8, mat=gl, flat=True)
            k.box((0, .012, H / 2), (W - .02, .004, H - .02), CHIP, 0)
    if k.n == 1:
        note(k, 4, (0, 0, H * .7), (0, -1, .15), w=.13, rot=6)
