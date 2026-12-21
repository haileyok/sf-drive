"""The eighth set, first part: what a home grows out of and puts out at the kerb. Exercise machines, cots and high chairs, a kitchen for children, cages, aquariums, cat trees, golf clubs, skis;
and in back yards hutches and wetsuits that dry."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import book, carton, crumple, note, wheel
from recipes_bulk import BULK
from recipes_corner import ALU, BLACK, KRAFT, PINE, RUB, STEEL, WHITE, rope
from recipes_goods import words

CHROME = Mat("steel", "#c4c7c8", .2, wear=.1, dirt=.35)


def plate(k, x, z, w, h, y, m, t=.012, rx=0, n=3, r=.02):
    """a rounded board that stands upright, its front at y"""
    with k.at(x, y, z, rx=90 + rx):
        k.prism(rrect(w, h, r, n), -t, 0, m, .002)


@kind("exercise_bike", 4, BULK | {"driveway": 1}, "fitness", scale=(1, 1), budget=8000)
def exercise_bike(k):
    """0 upright with a cased wheel, 1 a fan bike with levers, 2 for spinning, heavy open wheel, 3 folding, thin"""
    n = k.n
    c = Mat("paint", k.each(["#c9ccce", "#2f5a8a", "#1d1e20", "#e2e4e2"]), .35, wear=.45, dirt=.5)
    d = Mat("plastic", k.each(["#4a4f54", "#d9dad6", "#b8281e", "#2a5f7a"]), .4, wear=.35, dirt=.45)
    foot = lambda y, w: (k.tube([(-w, y, .035), (w, y, .035)], .024, c, 10), [k.lathe(fillet([(0, 0), (.032, 0), (.032, .05), (0, .05)], .006), BLACK, 12, c=(s * w, y, .008)) for s in (-1, 1)])  # noqa: E731
    Y = -.40 if n != 3 else -.30
    foot(Y - .06, .24), foot(-Y + .06, .24)
    crank = np.array([0, -.02, .34])
    # frame: the front of the machine (handlebar) looks along -y
    k.tube([(0, Y - .06, .05), (0, -Y + .06, .05)] if n != 3 else [(0, Y - .06, .05), (0, .20, .78)], .024, c, 10)
    if n == 3:
        k.tube([(0, -Y + .06, .05), (0, -.12, .74)], .022, c, 10)
    seat = np.array([0, .24, .80 if n != 3 else .84])
    post = np.array([0, -.30, 1.10 if n != 2 else 1.02])
    if n != 3:
        k.tube([(0, .16, .06), seat - [0, 0, .06]], .024, c, 10), k.tube([seat * [0, 1, 1] - [0, .012, .14], seat + [0, 0, .02]], .016, CHROME, 8)
        k.tube([(0, Y + .02, .06), post], .024, c, 10)
    else:
        k.tube([(0, .20, .78), seat], .018, CHROME, 8), k.tube([(0, -.12, .74), post], .018, c, 8)
    with k.at(*seat):
        k.loft([[(x, y, z) for x, y in rrect(w, L, .05 * w / .16, 4)] for w, L, z in ((.16, .22, 0), (.23, .27, .02), (.22, .26, .05), (.14, .18, .065))], Mat("leather", "#1b1c1e", .55, wear=.4, dirt=.4), sharp=60)
        k.loft([[(x * w, y * w - .15, z) for x, y in rrect(.09, .14, .04, 3)] for w, z in ((.8, .01), (1, .02), (.95, .045), (.5, .056))], Mat("leather", "#1b1c1e", .55, wear=.4, dirt=.4), sharp=60)
    R = [.20, .30, .24, .13][n]
    fw = np.array([0, Y + .12 if n != 3 else -.06, R + .08 if n != 3 else .36])
    with k.at(*fw, ry=90):
        if n in (0, 3):
            k.lathe(fillet([(0, -.055), (R, -.05), (R + .012, -.02), (R + .012, .02), (R, .05), (0, .055)], .012), d, 32), k.lathe(fillet([(R * .55, .052), (R * .8, .058), (R * .8, .062), (R * .5, .060)], .003), c, 28)
        elif n == 1:      # a fan in a cage of wire
            for a in np.linspace(0, TAU, 9)[:-1]:
                with k.at(rz=math.degrees(a)):
                    k.box((R * .55, 0, 0), (R * .75, .004, .09), d, .001)
            for s in (-1, 1):
                for r in np.linspace(.09, R, 7 if k.lod == 0 else 3):
                    k.tube(circle(r, 26, s * (.062 - .02 * (r / R) ** 3)), .0028, CHROME, 4, closed=True, up=(0, 0, 1))
                for a in np.linspace(0, TAU, 9)[:-1]:
                    k.tube([(.05 * math.cos(a), .05 * math.sin(a), s * .066), (R * math.cos(a), R * math.sin(a), s * .043)], .003, CHROME, 4)
            k.tube(circle(R + .006, 32), .012, c, 6, closed=True, up=(0, 0, 1))
        else:
            k.lathe(fillet([(R - .05, -.016), (R, -.018), (R, .018), (R - .05, .016), (R - .055, .006), (.05, .006), (.05, -.006), (R - .055, -.006), (R - .05, -.016)], .003), CHROME, 40), k.lathe([(0, -.03), (.035, -.03), (.035, .03), (0, .03)], c, 14)
    if n != 3:
        for s in (-1, 1):
            k.beam(crank * [0, 1, 1] + [s * .045, .02, 0], fw + [s * .045, 0, 0], .05, .012, d, (1, 0, 0), .004)
    for s, a in ((-1, k.u(0, 6.2)), (1, None)):      # cranks and pedals
        a = a if a is not None else k.cache.get("a", 0) + math.pi
        k.cache["a"] = a
        e = crank + [s * .075, .16 * math.cos(a), .16 * math.sin(a)]
        k.tube([crank + [s * .06, 0, 0], e], .011, CHROME, 6), k.box(e + [s * .055, 0, 0], (.09, .085, .022), BLACK, .005), k.tube([e + [s * .055, -.04, .008], e + [s * .055, 0, .055], e + [s * .055, .04, .008]], .008, BLACK, 5)
    k.tube([crank - [.06, 0, 0], crank + [.06, 0, 0]], .016, CHROME, 8)
    if n != 3:
        k.tube([(0, .14, .10), crank], .02, c, 8)
    grip = Mat("foam", "#17181a", .85, wear=.4, dirt=.4)
    for s in (-1, 1):
        if n == 1:      # levers that go with the pedals
            P = [(s * .13, .06, .26), (s * .15, -.10 + .07 * s, .70), (s * .20, -.16 + .09 * s, 1.16)]
            k.tube(P, .016, c, 8), k.tube([P[-1], np.array(P[-1]) + [s * .02, .10, .02]], .020, grip, 8), k.tube([(0, .06, .26), P[0]], .012, CHROME, 6)
        else:
            P = fillet([post, post + [s * .20, -.02, .0], post + [s * .24, .14, .02], post + [s * .20, .22, .02]], .05)
            k.tube(P, .014, c, 8), k.tube(P[-3:], .020, grip, 8)
    with k.at(*(post + [0, .01, .05]), rx=-38):      # the display
        k.box((0, 0, 0), (.17, .035, .11), BLACK, .012), k.box((0, .019, .008), (.12, .003, .06), Mat("ceramic", "#5a665c", .1, wear=0, dirt=.2), .001)


@kind("treadmill", 3, BULK | {"driveway": 1}, "fitness", scale=(1, 1), budget=7000)
def treadmill(k):
    """nobody runs on it any more: standing ready, folded up, folded up with a note"""
    n = k.n
    c, d = Mat("paint", k.each(["#8f9496", "#26282b", "#c9ccce"]), .35, wear=.35, dirt=.45), Mat("plastic", k.each(["#26282b", "#5a6064", "#33373b"]), .45, wear=.35, dirt=.5)
    belt_ = Mat("rubber", "#16171a", .8, wear=.35, dirt=.55)

    def deck():      # its front end at the origin, along +y
        for s in (-1, 1):
            k.box((s * .33, .74, .0), (.09, 1.42, .05), d, .01), k.box((s * .33, .74, .028), (.07, 1.34, .008), Mat("rubber", "#3a3d40", .9, wear=.5, dirt=.6), .002)
        k.box((0, .76, .005), (.56, 1.32, .035), belt_, .006, (1, 6, 1)), k.tube([(-.28, .08, .0), (.28, .08, .0)], .026, belt_, 12), k.tube([(-.28, 1.43, .0), (.28, 1.43, .0)], .026, belt_, 12)
        k.loft([[(x, y - .02, z) for x, y in rrect(w, l, .06, 4)] for w, l, z in ((.74, .30, -.05), (.76, .32, .0), (.72, .28, .07), (.60, .18, .11))], d, sharp=50)
        k.box((0, .76, -.035), (.50, 1.2, .012), Mat("plywood", "#8a7a5c", .8, dirt=.5), .002)
    for s in (-1, 1):
        k.box((s * .37, -.06, .03), (.06, .62, .05), c, .012), k.tube(fillet([(s * .37, -.28, .04), (s * .37, -.20, .60), (s * .37, -.16, 1.22), (s * .33, .10, 1.24)], .05), .026, c, 10)
        k.tube([(s * .345, .0, 1.235), (s * .33, .16, 1.24)], .030, Mat("foam", "#17181a", .85, wear=.4), 9), k.lathe(fillet([(0, -.02), (.04, -.02), (.04, .02), (0, .02)], .005), RUB, 14, c=(s * .37, -.36, .04))
    k.tube([(-.37, .22, .03), (.37, .22, .03)], .02, c, 8), k.tube([(-.37, -.28, .30), (.37, -.28, .30)], .016, c, 8)
    with k.at(0, -.20, 1.24, rx=-32):
        k.box((0, 0, 0), (.74, .06, .24), d, .03, (3, 1, 2)), k.box((0, .032, .02), (.26, .004, .11), Mat("ceramic", "#0e1512", .08, wear=0, dirt=.3), .001)
        for i in range(6):
            for s in (-1, 1):
                k.box((s * (.18 + .035 * (i % 3)), .032, .04 - .05 * (i // 3)), (.024, .004, .018), Mat("plastic", ["#c8c8c2", "#4a8a5a", "#b83a2c"][i % 3], .5), .002, detail=True)
        k.box((0, .034, -.085), (.05, .006, .03), Mat("plastic", "#c8281e", .4), .004)
    with (k.at(0, -.02, .13, rx=2) if n == 0 else k.at(0, .06, .16, rx=80)):
        deck()
    if n:
        k.tube([(-.05, -.02, .20), (-.05, .24, .88)], .014, CHROME, 7)
    if n == 2:
        note(k, 4, (0, .262, .90), (0, 1, 0), .20)
    P = spline([(.25, -.34, .05), (.42, -.46, .008), (.20, -.60, .008), (-.10, -.52, .008), (-.02, -.44, .012), (.12, -.50, .01)], 6)
    k.tube(P, .005, BLACK, 5, simplify=False)


@kind("filing_cabinet", 5, BULK | {"alley": 1}, "furniture", scale=(1, 1), budget=5000, coarse=420)
def filing_cabinet(k):
    """two, three or four drawers of dented steel, one of them open, labels in their frames"""
    n = k.n
    W, D, N = k.each([(.38, .62, 4), (.38, .56, 2), (.46, .66, 4), (.38, .60, 3), (.90, .46, 2)])
    c = Mat("paint", k.each(["#b9ad93", "#2a2c2e", "#7e8a86", "#4f5a46", "#c9c7bf"]), .42, wear=.45, dirt=.5)
    H = N * .315 + .08
    dent = lambda V: V + np.column_stack([.010 * (vnoise(V, .35, k.seed % 97) - .5) * (np.abs(V[:, 0]) > W * .45), 0 * V[:, 0], 0 * V[:, 0]])  # noqa: E731
    with k.warp(dent):
        for s in (-1, 1):
            k.box((s * (W / 2 - .006), 0, H / 2), (.012, D, H), c, .002, (1, 4, 6), inset=.012)
        k.box((0, 0, H - .008), (W, D, .016), c, .003, (3, 3, 1)), k.box((0, D / 2 - .004, H / 2), (W - .01, .008, H - .02), c, .001), k.box((0, .0, .035), (W - .03, D - .03, .03), c.but(tint=c.tint * .5), .002)
    out = {0: 1, 2: 3, 4: 0}.get(n)
    for i in range(N):
        z = .075 + i * .315
        y = -D / 2 + .004 - (.34 if i == out else .012 if k.chance(.4) else 0)
        with k.at(0, y, z, rz=0 if i != out else k.u(-1, 1)):
            k.box((0, 0, .150), (W - .030, .020, .296), c, .004, (2, 1, 2), inset=.012), k.box((0, -.012, .148), (W - .075, .004, .240), c, .003)
            for x in ((0,) if W < .6 else (-.2, .2)):
                k.tube(fillet([(x - .05, -.012, .20), (x - .05, -.038, .19), (x + .05, -.038, .19), (x + .05, -.012, .20)], .01), .006, CHROME, 6)
                k.box((x, -.014, .245), (.085, .004, .040), CHROME, .001), k.box((x, -.0165, .245), (.072, .002, .028), Mat("paper", "#e8e2d0", .9, wear=0, dirt=.4), 0)
            k.lathe([(0, 0), (.009, 0), (.009, .006), (0, .006)], CHROME, 9, c=(W / 2 - .05, -.02, .27), detail=True) if i == N - 1 else None
            if i == out:      # folders on edge, some fallen over
                for s in (-1, 1):
                    k.box((s * (W / 2 - .035), .20, .09), (.004, .38, .16), c, .001)
                k.box((0, .20, .02), (W - .07, .38, .004), c, .001)
                g = np.random.default_rng(n + 5)
                for j in range(17):
                    with k.at(0, .05 + j * .018, .025, rx=-4 - g.uniform(0, 12)):
                        k.box((g.uniform(-.01, .01), 0, .115), (min(.30, W - .09), .0025, .23 + g.uniform(-.004, .004)), Mat("paper", ["#d9b878", "#cfae6c", "#7a9a6a", "#d9b878"][j % 4], .85, wear=0, dirt=.2), 0), \
                            k.box((-.08 + .05 * (j % 4), -.0005, .24), (.05, .0025, .018), Mat("paper", "#ece6d2", .9, wear=0, dirt=.2), 0, detail=True)
    k.touch((W / 2, -D / 2, H * .8), .12)


@kind("crib", 3, BULK, "children", scale=(1, 1), budget=6500, coarse=900)
def crib(k):
    """a cot with bars; one of them taken apart and tied into a bundle"""
    n = k.n
    c = [Mat("wood_paint", "#e6e2d6", .4, wear=.4, dirt=.35), Mat("wood_finish", "#6a4128", .45, wear=.35, dirt=.35), Mat("wood", "#c39a68", .55, wear=.3, dirt=.35)][n]
    L, W = 1.34, .72

    def side(h):      # a side along x, its foot at z = 0
        k.beam((-L / 2 + .02, 0, h), (L / 2 - .02, 0, h), .045, .026, c, bev=.008), k.beam((-L / 2 + .02, 0, .10), (L / 2 - .02, 0, .10), .045, .022, c, bev=.005)
        for x in np.linspace(-L / 2 + .07, L / 2 - .07, 19 if k.lod == 0 else 12):
            k.tube([(x, 0, .11), (x, 0, h - .01)], .0085, c, 6, caps=False)

    def end(h):      # a head end along x
        k.prism([(-W / 2 + .03, .24), (W / 2 - .03, .24), *[(x, h - .06 + .06 * math.cos(x / W * 2.6)) for x in np.linspace(W / 2 - .03, -W / 2 + .03, 9)]], -.009, .009, c, .003)
    legs = lambda: [k.box((sx * L / 2, sy * W / 2, .47), (.045, .045, .94), c, .008, (1, 1, 3)) for sx in (-1, 1) for sy in (-1, 1)]  # noqa: E731
    if n != 2:
        legs()
        with k.at(0, -W / 2, .22):
            side(.62)
        with k.at(0, W / 2, .22):
            side(.70)
        for s in (-1, 1):
            with k.at(s * L / 2, 0, 0, rx=90, rz=0), k.at(ry=90):
                end(.98)
        k.box((0, 0, .36), (L - .05, W - .05, .012), Mat("plywood", "#a98f68", .8, dirt=.4), .002)
        if n == 1:
            k.pillow((0, 0, .43), (L - .07, W - .07, .11), Mat("quilt", "#dfe3e2", .8, wear=0, dirt=.35), .03, (9, 6, 2), puff=.012, noise=.006)
        else:
            k.pillow((.30, .05, .42), (.45, .40, .10), Mat("fleece", "#c4a7a0", .95, wear=0, dirt=.3), .045, (6, 5, 2), puff=.02, noise=.03)
            note(k, 2, (.18, -W / 2 - .014, .72), (0, -1, 0), .19)
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.lathe(fillet([(0, .0), (.02, .0), (.02, .035), (0, .035)], .004), BLACK, 10, c=(sx * L / 2, sy * W / 2, -.0))
    else:
        with k.at(0, .05, .02, rx=-13):
            for i, (h, y) in enumerate(((.62, 0), (.70, -.05), (.62, -.10))):
                with k.at(k.u(-.03, .03), y, 0, rz=k.u(-.6, .6)):
                    side(h)
            with k.at(-.22, -.14, -.22, rx=90, rz=0):
                end(.98)
        for x in (-.45, .45):
            q = np.array([(x, .10, .105), (x, -.17, .10), (x, -.02, .72), (x, .20, .72)])
            k.tube(np.vstack([q, q[:1]]), .004, Mat("canvas", "#d8d2c0", .9, wear=0), 5)


@kind("high_chair", 4, BULK | {"stoop": 1, "restaurant": .3}, "children", scale=(1, 1), budget=5500, coarse=520)
def high_chair(k):
    """0 of plastic with a tray, 1 folded, of steel tubes, 2 the plain wooden one that restaurants stack, 3 bentwood"""
    n = k.n
    if n in (0, 1):
        c, d = Mat("plastic", k.each(["#e6e4dc", "#d9dcda"]), .35, wear=.3, dirt=.45), Mat("leather", k.each(["#6f9a92", "#b8683a"]), .5, wear=.25, dirt=.35, scale=.6)
        for s in (-1, 1):
            k.tube([(s * .30, -.32, .02), (s * .20, -.03, .62)], .015, c, 8), k.tube([(s * .30, .32, .02), (s * .20, .04, .62)], .015, c, 8)
            k.lathe(fillet([(0, 0), (.022, 0), (.022, .05), (0, .05)], .005), BLACK, 10, c=(s * .30, -.32, 0)), k.lathe(fillet([(0, 0), (.022, 0), (.022, .05), (0, .05)], .005), BLACK, 10, c=(s * .30, .32, 0))
            k.box((s * .20, .0, .64), (.05, .30, .12), c, .02)
        k.tube([(-.28, -.27, .12), (.28, -.27, .12)], .010, c, 7), k.tube([(-.28, .27, .12), (.28, .27, .12)], .010, c, 7)
        k.pillow((0, -.02, .60), (.36, .32, .06), d, .025, (5, 5, 1), puff=.012)
        with k.at(0, .15, .60, rx=-12):
            k.pillow((0, 0, .26), (.36, .06, .54), d, .03, (5, 1, 6), puff=.014)
            for s in (-1, 1):
                k.pillow((s * .17, -.05, .20), (.05, .16, .36), d, .02, (1, 3, 4), puff=.006), k.box((s * .06, -.034, .25), (.022, .003, .30), BLACK, .001)
        k.box((0, -.10, .42), (.30, .03, .10), c, .01)
        with k.at(0, -.30, .77, rx=3):      # the tray, with a rim and an old stain
            q = rrect(.52, .36, .09, 5)
            k.loft([np.column_stack([q * s, np.full(len(q), z)]) for s, z in ((.9, -.02), (1, 0), (1, .022), (.95, .022), (.93, .004))], c, (True, True), sharp=45)
        if n == 1:
            note(k, 6, (0, .185, .86), (0, 1, 0), .16)
    elif n == 2:
        c = Mat("wood_finish", "#8a5a30", .5, wear=.5, dirt=.4)
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.beam((sx * .24, sy * .24, 0), (sx * .19, sy * .17, .74), .032, .032, c, (1, 0, 0), .004)
            for z in (.18, .50):
                k.beam((sx * (.24 - .06 * z), -.23 + .08 * z, z), (sx * (.24 - .06 * z), .23 - .08 * z, z), .03, .018, c, bev=.003)
            k.beam((sx * .19, -.19, .74), (sx * .19, .19, .74), .035, .022, c, bev=.005), k.beam((sx * .20, -.16, .62), (sx * .20, .17, .62), .03, .018, c, bev=.003)
        for y in (-1, 1):
            k.beam((-.21, y * .185, .50), (.21, y * .185, .50), .045, .018, c, bev=.003), k.beam((-.23, y * .22, .16), (.23, y * .22, .16), .035, .018, c, bev=.003), k.beam((-.19, y * .175, .735), (.19, y * .175, .735), .045, .02, c, bev=.004)
        k.box((0, 0, .515), (.38, .34, .016), c, .003), k.box((0, -.10, .62), (.03, .016, .22), c, .003)
        k.tube(spline([(-.19, .05, .58), (-.06, -.10, .56), (.08, -.08, .57), (.19, .05, .58)], 5), .011, Mat("canvas", "#2a2b2d", .9, wear=0), 5, flat=.2)
    else:
        c = Mat("wood_finish", "#7a4a28", .4, wear=.4, dirt=.35)
        for sx in (-1, 1):
            k.tube([(sx * .22, -.24, 0), (sx * .15, -.13, .54)], [.010, .014], c, 8), k.tube(spline([(sx * .22, .26, 0), (sx * .16, .15, .54), (sx * .15, .20, .92)], 5), .013, c, 8)
            k.tube(spline([(sx * .15, .19, .74), (sx * .21, -.02, .74), (sx * .16, -.18, .72)], 5), .010, c, 7), k.tube([(sx * .16, -.16, .72), (sx * .16, -.12, .55)], .009, c, 6)
        k.tube(fillet([(-.15, .20, .90), (-.13, .22, 1.02), (.13, .22, 1.02), (.15, .20, .90)], .06), .013, c, 8), k.lathe(fillet([(0, .53), (.19, .53), (.195, .545), (.19, .56), (0, .56)], .006), c, 24)
        for y, z in ((-.21, .16), (.225, .16)):
            k.tube([(-.20, y, z), (.20, y, z)], .009, c, 6)
        for x in (-.08, 0, .08):
            k.tube([(x, .16, .55), (x, .215, 1.0)], .007, c, 6)
        k.prism(rrect(.44, .22, .05, 4, 0, -.27), .735, .750, c, .004)


@kind("ironing_board", 3, BULK, "household", scale=(1, 1), budget=4500, coarse=420, back=True)
def ironing_board(k):
    """0 set up, with an iron, 1 and 2 folded, leaning"""
    n = k.n
    cl = Mat("canvas", k.each(["#8fa8b8", "#c4b49a", "#b8584a"]), .9, wear=.1, dirt=.4)
    c = Mat("paint", k.each(["#d9dcdc", "#b9bcbc", "#e0ddd4"]), .4, wear=.4, dirt=.5)
    T = np.linspace(0, 1, 13)
    out = np.array([(1.24 * t - .62, .19 * (min(1, (1 - t) * 3.2) ** .5 if t > .69 else 1)) for t in T] + [(1.24 * t - .62, -.19 * (min(1, (1 - t) * 3.2) ** .5 if t > .69 else 1)) for t in T[::-1]])

    def board():
        q = out[::-1]
        k.loft([np.column_stack([q * s, np.full(len(q), z)]) for s, z in ((.94, -.012), (1, -.006), (1.005, .010), (.98, .020))], cl, sharp=40)
        k.tube(np.column_stack([out * .93, np.full(len(out), -.016)]), .007, c, 6, closed=True, up=(0, 0, 1))
        for i in range(3):
            k.tube([(-.55, -.12 + .12 * i, -.016), (.45, -.12 + .12 * i, -.016)], .004, c, 5)
    if n == 0:
        with k.at(0, 0, .88):
            board()
        for s, y in ((-1, .10), (1, -.03)):
            for d in (-.045, .045):
                k.tube([(s * .42, y + d, .02), (-s * .36, y + d, .86)], .010, c, 7)
            k.tube(fillet([(s * .42, y - .20, .012), (s * .42, y - .16, .02), (s * .42, y + .16, .02), (s * .42, y + .20, .012)], .01), .011, c, 7)
        with k.at(-.36, .0, .905, rz=20):      # the iron
            m = Mat("plastic", "#3f7a8f", .35, wear=.3, dirt=.3)
            tip = np.array([(-.12, -.05), (.0, -.055), (.08, -.035), (.13, 0), (.08, .035), (0, .055), (-.12, .05)])
            k.prism(tip, 0, .010, CHROME, .001), k.loft([np.column_stack([tip * s, np.full(7, z)]) for s, z in ((.97, .010), (.9, .035), (.62, .055))], m, sharp=50)
            k.tube(fillet([(.06, 0, .045), (.05, 0, .11), (-.10, 0, .115), (-.10, 0, .05)], .02), .013, m, 8)
    else:
        with k.at(0, .10, .0, rx=8 if n == 1 else 5, rz=0), k.at(0, 0, .64, ry=-90 if n == 1 else 90), k.at(rz=90 * 0):
            with k.at(rx=90 if n == 1 else -90):
                board()
                for d in (-.05, .05):
                    k.tube([(-.58, d, -.035), (.44, d, -.035)], .010, c, 6), k.tube([(-.50, d * .5, -.055), (.52, d * .5, -.055)], .010, c, 6)
                k.tube([(-.50, -.17, -.055), (-.50, .17, -.055)], .011, c, 6), k.tube([(.44, -.17, -.035), (.44, .17, -.035)], .011, c, 6)


@kind("play_kitchen", 3, BULK | {"yard": 1, "driveway": .5}, "children", scale=(1, 1), budget=6500)
def play_kitchen(k):
    """a kitchen in the size of a four-year-old, of wood or of moulded plastic, faded by the sun"""
    n = k.n
    if n == 1:
        a, b, d = Mat("plastic", "#d8cdb4", .5, wear=.4, dirt=.5, fade=.3), Mat("plastic", "#5f86b0", .5, wear=.4, dirt=.5, fade=.35), Mat("plastic", "#c4524a", .5, wear=.4, dirt=.5, fade=.3)
    else:
        a, b, d = Mat("wood_paint", ["#e8e4da", 0, "#d9a9a4"][n], .45, wear=.35, dirt=.35), Mat("wood", "#c9a878", .55, wear=.25, dirt=.3), Mat("wood_paint", ["#7a9a94", 0, "#f0ece2"][n], .45, wear=.35, dirt=.35)
    W, D, H = .82, .32, .50
    k.box((0, 0, H / 2), (W, D, H), a, .006 if n != 1 else .02, (3, 1, 2)), k.box((0, -.005, H + .012), (W + .03, D + .03, .026), b, .006 if n != 1 else .012, (3, 1, 1))
    for i, x in enumerate((-W / 4, W / 4)):      # an oven with a window, a cupboard
        plate(k, x, .25, W / 2 - .03, .38, -D / 2 - .001, d, .016, r=.01 if n != 1 else .04)
        k.tube(fillet([(x - .09, -D / 2 - .016, .40), (x - .09, -D / 2 - .045, .40), (x + .09, -D / 2 - .045, .40), (x + .09, -D / 2 - .016, .40)], .012), .007, CHROME if n != 1 else b, 7)
        if i == 0:
            plate(k, x, .22, .24, .19, -D / 2 - .016, Mat("ceramic", "#1a1d20", .1, wear=0, dirt=.4), .003, r=.015)
    for i in range(4):
        with k.at(-W / 2 + .08 + i * .075, -D / 2 - .004, H - .025, rx=90):
            k.lathe(fillet([(0, 0), (.019, 0), (.017, .018), (0, .018)], .004), BLACK if n != 1 else b, 12)
    for i, (x, y) in enumerate(((-.28, -.06), (-.12, .05))):      # rings of the stove
        k.lathe([(0, 0), (.062, 0), (.062, .004), (0, .004)], Mat("paint", "#1f2022", .4, wear=.3, dirt=.3), 20, c=(x, y, H + .025)), k.lathe([(.030, .004), (.036, .0052), (.042, .004)], Mat("paint", "#b8402c", .5, wear=.3), 20, c=(x, y, H + .025), detail=True)
    k.lathe(fillet([(.115, .0), (.115, .006), (.10, .006), (.09, -.035), (0, -.04)], .004), CHROME, 26, c=(.22, -.01, H + .026)), k.tube(fillet([(.22, .125, H + .02), (.22, .125, H + .20), (.22, .02, H + .20), (.22, .02, H + .15)], .03), .009, CHROME, 8)
    for s in (-1, 1):
        k.box((s * (W / 2 - .012), D / 2 - .03, H + .24), (.022, .05, .46), a, .004)
    k.box((0, D / 2 - .008, H + .24), (W - .03, .010, .44), a if n != 0 else d, .002, (3, 1, 2)), k.box((0, D / 2 - .07, H + .34), (W - .03, .13, .018), b, .003)
    k.box((-.20, D / 2 - .06, H + .445), (.30, .10, .17), d if n != 0 else a, .008), k.box((-.23, D / 2 - .114, H + .445), (.19, .004, .11), Mat("ceramic", "#1a1d20", .1, wear=0, dirt=.3), .001)
    for i in range(3 if n != 1 else 2):      # a pot, cups
        k.lathe(fillet([(0, 0), (.035, 0), (.038, .06), (.034, .06), (.031, .006), (0, .006)], .003), Mat("plastic", ["#d8b23a", "#6a9a5a", "#b8586a"][i], .45, wear=.2, dirt=.3), 16, c=(.10 + i * .1, D / 2 - .07, H + .35))
    k.lathe(fillet([(0, 0), (.055, 0), (.06, .05), (.056, .05), (.05, .005), (0, .005)], .003), CHROME, 20, c=(-.28, -.06, H + .030)), k.tube([(-.34, -.06, H + .07), (-.45, -.075, H + .075)], .007, BLACK, 6)
    if n == 2:
        note(k, 0, (W / 4, -D / 2 - .018, .27), (0, -1, 0), .15)


@kind("ride_on_car", 5, BULK | {"yard": 2, "driveway": 2, "stoop": 1}, "children", scale=(1, 1), budget=7000)
def ride_on_car(k):
    """what small children drive: 0, 1 a round one with a roof that is pushed with the feet, 2 an open jeep with batteries, 3 a tractor with pedals, 4 a red racer to sit on"""
    n = k.n
    c, d = k.each([("#b8342a", "#d9b23a"), ("#c87a9a", "#e4ded0"), ("#3a5f3f", "#26282a"), ("#3f7a3a", "#d9b23a"), ("#b02a22", "#26282a")])
    c, d = Mat("plastic", c, .45, wear=.45, dirt=.5, fade=.35), Mat("plastic", d, .45, wear=.4, dirt=.5, fade=.3)
    tyre = Mat("plastic", "#1d1e20", .6, wear=.4, dirt=.6)

    def roll(x, y, r, w=.075):
        with k.at(x, y, r, ry=90):
            k.lathe(fillet([(0, -w / 2 + .01), (r * .55, -w / 2 + .01), (r * .6, -w / 2), (r * .95, -w / 2), (r, -w / 4), (r, w / 4), (r * .95, w / 2), (r * .6, w / 2), (r * .55, w / 2 - .01), (0, w / 2 - .01)], .008), tyre, 22)
            for s in (-1, 1):
                k.lathe(fillet([(0, s * (w / 2 + .004)), (r * .45, s * (w / 2 - .002)), (r * .52, s * (w / 2 - .01))], .004), d, 16)
    if n in (0, 1, 2, 4):
        L, W, H = (.76, .42, .36) if n < 2 else (.98, .52, .36) if n == 2 else (.66, .28, .24)
        r = .085 if n < 2 else .13 if n == 2 else .07
        Y, z0 = np.linspace(-1, 1, 15), r * .8
        # body: a skin of sections along y, the front at -y
        top = {0: lambda t: H * (.80 + .20 * math.cos(min(1, abs(t + .55) * 1.6) * 1.5)), 2: lambda t: H * (.96 if t < .1 else .9), 4: lambda t: H * (.72 + .3 * math.exp(-((t - .85) / .25) ** 2))}[0 if n < 2 else n]
        rings = []
        for t in Y:
            q = (1 - abs(t) ** 6) ** .5 if n != 2 else (1 - abs(t) ** 14) ** .5
            w, h = max(.05, W / 2 * (.82 + .18 * q) * q ** .5), top(t)
            p = rrect(2 * w, max(.03, (h - z0)), min(w, h - z0) * (.45 if n != 2 else .22), 4)
            rings.append(np.column_stack([p[:, 0], np.full(len(p), t * L / 2), p[:, 1] + (h + z0) / 2]))
        k.loft(rings[::-1], c, sharp=50)
        k.loft([[(x, y + (.06 if n < 2 else .09 if n == 2 else .03) * L, z) for x, y in rrect(W * .68 * s, L * .36 * s, .05, 4)] for s, z in ((1.03, H * .86), (1.05, H * 1.02), (.92, H * 1.03), (.86, H * .62))], d, (False, True), sharp=50)      # where one sits
        for sy in (-1, 1):
            for sx in (-1, 1):
                roll(sx * (W / 2 - .015), sy * L * .33, r, .07 if n != 2 else .09)
        with k.at(0, -.10 * L, H * 1.0, rx=30):
            k.tube([(0, 0, -.08), (0, 0, .07)], .012, BLACK, 7), k.tube(circle(.075, 20, .07), .010, BLACK, 7, closed=True, up=(0, 0, 1)), k.box((0, 0, .07), (.14, .02, .008), BLACK, .003)
        for s in (-1, 1):
            with k.at(s * W * (.28 if n != 2 else .35), -L * (.475 if n != 2 else .485), H * .66, rx=90):
                k.lathe(fillet([(0, 0), (.032, 0), (.030, .012), (0, .018)], .003), Mat("ceramic", "#e4e2d4", .15, wear=0, dirt=.3), 14)
        if n < 2:      # posts, a roof, and eyes on the hood
            for sx in (-1, 1):
                for sy, lean in ((-1, .06), (1, -.04)):
                    k.beam((sx * W * .40, sy * L * .22 + .05, H * .86), (sx * W * .36, sy * L * .20 + .05 + lean, .82), .045, .035, d, (1, 0, 0), .010)
            k.loft([[(x, y + .05, z) for x, y in rrect(W * .94 * s, L * .56 * s, .07, 4)] for s, z in ((.96, .81), (1.02, .825), (.98, .86), (.70, .885))], d, sharp=50)
        elif n == 2:
            for s in (-1, 1):
                k.box((s * (W / 2 + .004), .06, .27), (.012, .26, .16), c, .006), k.box((s * W * .33, -L / 2 - .012, .19), (.08, .03, .05), BLACK, .008)
            k.tube(fillet([(-W * .44, .22, H * .9), (-W * .44, .24, .66), (W * .44, .24, .66), (W * .44, .22, H * .9)], .05), .016, BLACK, 9), k.box((0, -.17, H + .09), (W * .84, .012, .15), Mat("film", "#9fb0b4", .15, wear=.1, dirt=.4), .004)
            k.box((0, -L / 2 - .012, .20), (W * .56, .03, .045), BLACK, .008), k.tube([(-W * .4, .235, .64), (W * .4, .235, .64)], .008, BLACK, 6)
            words(k, "TRAILCUB", "ArchivoBlack", .035, "#e8e4d6", 0, -L / 2 - .008, .285, .20, deep=.004)
    else:      # the tractor
        k.box((0, -.20, .34), (.18, .44, .17), c, .03, (1, 3, 1)), k.box((0, .05, .25), (.10, .80, .06), BLACK, .01), k.box((0, -.425, .34), (.15, .012, .12), BLACK, .004), k.tube([(.06, -.30, .42), (.06, -.30, .56)], .010, BLACK, 8)
        for s in (-1, 1):
            roll(s * .22, .27, .17, .09), roll(s * .19, -.33, .095, .06), k.box((s * .16, .25, .40), (.10, .26, .025), c, .010), k.tube([(s * .10, -.05, .20), (s * .16, -.05 - .06 * s, .15 + .06 * s)], .008, STEEL, 6), k.box((s * .18, -.05 - .06 * s, .15 + .06 * s), (.07, .06, .02), BLACK, .004)
        k.tube([(-.22, .27, .17), (.22, .27, .17)], .012, STEEL, 7), k.tube([(-.19, -.33, .095), (.19, -.33, .095)], .010, STEEL, 7)
        k.loft([[(x, y + .22, z) for x, y in rrect(.26 * s, .24 * s, .05, 4)] for s, z in ((.8, .42), (1, .45), (.95, .46), (.8, .45))], d, sharp=50), k.box((0, .335, .53), (.24, .03, .16), d, .012)
        with k.at(0, -.02, .46, rx=35):
            k.tube([(0, 0, -.06), (0, 0, .09)], .010, BLACK, 7), k.tube(circle(.085, 20, .09), .009, BLACK, 7, closed=True, up=(0, 0, 1)), k.box((0, 0, .09), (.16, .02, .008), BLACK, .003)


@kind("bird_cage", 4, BULK | {"stoop": .5}, "household", scale=(1, 1), budget=6500, coarse=700)
def bird_cage(k):
    """empty cages: a dome of wire, a tall one on castors, a small white one, a brass one on its stand"""
    n = k.n
    w = [Mat("steel", "#a9acad", .35, wear=.3, dirt=.5), Mat("paint", "#26282a", .5, .2, wear=.4, dirt=.5), Mat("paint", "#e4e0d4", .45, .1, wear=.45, dirt=.45), Mat("steel", "#b08a42", .35, wear=.35, dirt=.4)][n]
    tray = Mat("plastic", k.each(["#4a7a9a", "#26282a", "#c9a0a8", "#6a5a34"]), .45, wear=.35, dirt=.5)
    near = k.lod == 0
    if n in (0, 3):
        z0 = 0 if n == 0 else .92
        R, H = .20, .34
        prof = [(R, .05), (R, .05 + H * .55), (R * .92, .05 + H * .75), (R * .62, .05 + H * .93), (.02, .05 + H)]
        k.lathe(fillet([(0, z0), (R + .02, z0), (R + .025, z0 + .05), (R + .015, z0 + .05), (R + .01, z0 + .008), (0, z0 + .008)], .004), tray, 30)
        P = spline([(r, 0, z) for r, z in prof], 4)
        for a in np.linspace(0, TAU, 31 if near else 13)[:-1]:
            c, s = math.cos(a), math.sin(a)
            k.tube([(p[0] * c, p[0] * s, p[2] + z0) for p in P], .0016 if near else .003, w, 4 if near else 3, caps=False)
        for z in (.09, .16, .235):
            k.tube(circle(R + .002, 30, z + z0), .0022, w, 4, closed=True, up=(0, 0, 1))
        k.tube([(-R + .01, 0, .16 + z0), (R - .01, 0, .16 + z0)], .006, PINE, 6), k.tube(circle(.028, 14)[:, [0, 2, 1]] + [0, 0, .05 + H + .03 + z0], .003, w, 5, closed=True, up=(0, 1, 0))
        k.tube(fillet([(-.055, -R - .004, .09 + z0), (.055, -R - .004, .09 + z0), (.055, -R - .004, .22 + z0), (-.055, -R - .004, .22 + z0)], .008, closed=True), .003, w, 5, closed=True, up=(0, 1, 0))
        if n == 3:      # the stand: a foot, a pole that bends over
            k.lathe(fillet([(0, 0), (.17, 0), (.17, .012), (.05, .035), (.018, .05), (0, .05)], .006), w, 26, c=(0, .26, 0))
            k.tube(spline([(0, .26, .04), (0, .27, .9), (0, .27, 1.42), (0, .20, 1.56), (0, .06, 1.52), (0, 0, 1.40), (0, .0, 1.335)], 7), .010, w, 8)
    else:
        W, D, H, z0 = (.52, .46, .92, .62) if n == 1 else (.42, .28, .36, .0)
        k.box((0, 0, z0 + .03), (W + .03, D + .03, .06), tray, .01)
        m = (19, 17) if n == 1 else (22, 15)
        m = m if near else (9, 7)
        t = .0016 if near else .0032
        for s in (-1, 1):
            for x in np.linspace(-W / 2, W / 2, m[0]):
                k.tube([(x, s * D / 2, z0 + .06), (x, s * D / 2, z0 + H)], t, w, 4, caps=False)
            for y in np.linspace(-D / 2, D / 2, m[1])[1:-1]:
                k.tube([(s * W / 2, y, z0 + .06), (s * W / 2, y, z0 + H)], t, w, 4, caps=False)
        for z in np.linspace(.06, H, 6 if n == 1 else 4):
            k.tube(np.column_stack([rrect(W + .003, D + .003, .004, 0), np.full(4, z0 + z)]), .0024, w, 4, closed=True, up=(0, 0, 1))
        for x in np.linspace(-W / 2, W / 2, m[0]):      # the roof, a ridge along x
            k.tube([(x, -D / 2, z0 + H), (x, 0, z0 + H + .10), (x, D / 2, z0 + H)], t, w, 4, caps=False)
        k.tube([(-W / 2, 0, z0 + H + .10), (W / 2, 0, z0 + H + .10)], .004, w, 5), k.tube(fillet([(-.08, -D / 2 - .003, z0 + .14), (.08, -D / 2 - .003, z0 + .14), (.08, -D / 2 - .003, z0 + .34), (-.08, -D / 2 - .003, z0 + .34)], .01, closed=True), .0035, w, 5, closed=True, up=(0, 1, 0))
        for z in (.18, .42) if n == 1 else (.18,):
            k.tube([(-W / 2, .04, z0 + z), (W / 2, .02, z0 + z)], .007, PINE, 6)
        k.box((W * .28, -D / 2 + .035, z0 + .13), (.07, .05, .05), Mat("plastic", "#e2ded0", .5, wear=.2, dirt=.5), .006)
        if n == 1:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    k.tube([(sx * W / 2, sy * D / 2, .05), (sx * W / 2, sy * D / 2, z0 + .02)], .011, w, 7), k.lathe(fillet([(0, 0), (.02, 0), (.022, .045), (0, .045)], .006), BLACK, 10, c=(sx * W / 2, sy * D / 2, .0))
            k.box((0, 0, .16), (W, D, .012), w, .002)
        else:
            k.tube(fillet([(-.05, 0, H + .10), (-.05, 0, H + .15), (.05, 0, H + .15), (.05, 0, H + .10)], .015), .004, w, 6)


@kind("book_pile", 5, {"kerb_bulk": 2, "stoop": 2, "sidewalk_home": .5}, "books", scale=(1, 1), budget=5000, coarse=600)
def book_pile(k):
    """books that look for a new reader: in towers, a row between two bricks, spilt out of a bag"""
    n = k.n
    g = np.random.default_rng(n + 71)

    def tower(x, y, m, rz=0, i0=0):
        z = 0
        for i in range(m):
            w, h, t = g.uniform(.12, .20), 0, g.uniform(.014, .045)
            h = w * g.uniform(1.30, 1.5)
            book(k, int(i0 + i * 5 + g.integers(3)), w, h, t, x + g.uniform(-.012, .012), y + g.uniform(-.012, .012), z, rz + g.uniform(-9, 9) + (180 if g.random() < .4 else 0) - 90, hard=g.random() < .45)
            z += t + .0008
        return z
    if n in (0, 2, 4):
        N = {0: ((-.30, .02, 11), (-.06, 0, 7), (.18, .03, 14), (.40, -.02, 4)), 2: ((-.14, 0, 16), (.10, .02, 9)), 4: ((-.22, .06, 8), (.02, .10, 12), (.06, -.14, 3), (.27, .05, 6))}[n]
        H = [tower(x, y, m, i0=i * 7) for i, (x, y, m) in enumerate(N)]
        if n == 0:
            with k.at(-.06, -.02, H[1], rx=-62):
                k.box((0, 0, .09), (.24, .003, .18), KRAFT, .0005)
                words(k, "FREE BOOKS", "Caveat", .042, "#22242a", 0, -.0022, .09, .20)
    else:
        if n == 1:      # a row on edge between two bricks
            for s in (-1, 1):
                k.box((s * .33, 0, .05), (.06, .20, .10), Mat("terracotta", "#9a4f38", .9, wear=.4, dirt=.4), .004)
            x = -.295
            while x < .26:
                w, t = g.uniform(.12, .17), g.uniform(.015, .04)
                lean = math.radians(g.uniform(-1, 3))
                with k.frame([[0, 0, 1, x], [1, 0, 0, 0], [0, 1, 0, w * .725 + .001], [0, 0, 0, 1]]), k.at(rx=0, ry=0, z=math.sin(lean) * .02):      # upright, the back to the street
                    book(k, int(g.integers(12)), w, w * 1.45, t, hard=g.random() < .4)
                x += t + .002
        else:
            b = Mat("paper", "#c4a06a", .9, wear=0, dirt=.35)
            with k.at(-.16, .02, .085, ry=90, rz=8):      # a bag of paper on its side
                q = lambda w, d, z: [(x, y, z) for x, y in rrect(w, d, .012, 2)]  # noqa: E731
                k.loft([q(.17, .29, -.20), q(.175, .30, 0), q(.165, .31, .18), q(.160, .305, .18), q(.166, .29, -.18)], b, (True, True), sharp=40)
            tower(-.10, .02, 4, 90), tower(.17, .03, 3, 40, 3)
            for i, (x, y, r) in enumerate(((.33, -.10, 20), (.42, .12, -50), (.20, -.22, 70))):
                book(k, 5 * i + 2, .13 + .02 * i, .20 + .02 * i, .02 + .008 * i, x, y, 0, r)


@kind("golf_bag", 3, BULK | {"driveway": 1}, "sport", scale=(1, 1), budget=6000, coarse=650)
def golf_bag(k):
    """clubs in their bag: on its little legs, on a trolley with two wheels, or thrown down"""
    n = k.n
    cl = Mat("canvas", k.each(["#22405f", "#5a1f22", "#2c2e31"]), .8, wear=.2, dirt=.4)
    tr = Mat("leather", k.each(["#d9d5c8", "#1d1e20", "#a8a294"]), .5, wear=.4, dirt=.4)

    def bagful():      # its foot at the origin, along +z
        k.loft([[(x, y, z) for x, y in rrect(.22 * s, .20 * s, .08, 5)] for s, z in ((.9, 0), (1, .02), (1, .08), (.94, .3), (.92, .6), (1.02, .84), (1.04, .87), (.97, .87), (.93, .72))], cl, (True, False), sharp=50)
        for z in (.06, .84):
            k.tube([(x * 1.02, y * 1.02, z) for x, y in rrect(.225, .205, .08, 5)], .009, tr, 6, closed=True, up=(0, 0, 1))
        k.pillow((0, -.115, .30), (.17, .07, .34), cl.but(tint=cl.tint * 1.25), .03, (4, 2, 5), puff=.01), k.pillow((.105, -.01, .42), (.06, .13, .40), cl, .025, (2, 4, 5), puff=.01)
        k.tube([(-.06, -.152, .455), (.06, -.152, .455)], .003, CHROME, 5, detail=True), k.tube(spline([(-.11, .04, .80), (-.19, .04, .62), (-.18, .02, .40), (-.11, 0, .26)], 6), .022, tr, 6, flat=.25)
        g = np.random.default_rng(n + 3)
        for i in range(11):
            a, r = i * 2.4, .068 * math.sqrt((i + .5) / 11)
            p = np.array([r * math.cos(a), r * math.sin(a), .70])
            d = np.array([p[0] * .9 + g.uniform(-.02, .02), p[1] * .9, 1.0])
            L = g.uniform(.38, .46) if i % 4 else .52
            e = p + d * L
            k.tube([p, e], .0055, CHROME, 5, caps=False)
            u = g.uniform(0, TAU)
            if i % 4:      # an iron
                with k.at(*e, rz=math.degrees(u)):
                    k.loft([[(x, y, z * 1.0) for x, z in ((-.006, -.01), (.062, -.022), (.078, .006), (.062, .030), (.0, .010))] for y in (-.007, .006)], CHROME, sharp=30)
            else:      # a wood under a knitted cap
                with k.at(*e, rz=math.degrees(u)):
                    m = Mat("fleece", ["#b8342a", "#e2dccb", "#2f4a6a"][i // 4], .95, wear=0, dirt=.3)
                    k.lathe([(0, -.07), (.014, -.068), (.018, -.02), (.044, .0), (.055, .03), (.045, .065), (0, .08)], m, 14, sy=1.3)
        k.pillow((.06, -.02, .86), (.10, .02, .20), Mat("fleece", "#d8d5ca", .95, wear=0, dirt=.35), .008, (3, 1, 4), noise=.02)
    if n == 0:
        with k.at(0, .10, .02, rx=-24):
            bagful()
        for s in (-1, 1):
            k.tube([(s * .05, .30, .72), (s * .22, .60, .01)], .008, ALU, 6), k.lathe([(0, 0), (.014, 0), (.014, .02), (0, .02)], BLACK, 8, c=(s * .22, .60, 0))
    elif n == 1:
        with k.at(0, -.02, .10, rx=-30):
            bagful(), k.tube([(0, .125, -.04), (0, .125, .86)], .014, ALU, 8), k.tube(fillet([(0, .125, .80), (0, .16, 1.05), (0, .06, 1.16)], .05), .013, ALU, 8), k.box((0, .02, -.02), (.18, .20, .014), ALU, .003)
        for s in (-1, 1):
            wheel(k, (s * .30, .30, .14), .14, RUB, BLACK, STEEL, 8, "x", .018), k.tube([(s * .28, .30, .14), (0, .22, .36)], .010, ALU, 6)
        k.tube([(-.05, -.06, 0), (-.05, .02, .10)], .010, ALU, 6), k.tube([(.05, -.06, 0), (.05, .02, .10)], .010, ALU, 6)
    else:
        with k.at(-.55, 0, .115, rz=8), k.at(ry=90), k.at(rz=70):
            bagful()


@kind("cat_tree", 4, BULK, "household", scale=(1, 1), budget=6500, coarse=560)
def cat_tree(k):
    """posts wound with rope, boards in plush, a cave: clawed to shreds and put out"""
    n = k.n
    pl = Mat("fleece", k.each(["#cbbfa4", "#8a8c8e", "#6a5a48", "#d8d0c0"]), .95, wear=.3, dirt=.45, scale=.6)
    si = Mat("coir", "#b8a078", .95, wear=.2, dirt=.35, scale=.5)
    H = k.each([1.55, 1.10, 1.75, .78])

    def post(x, y, a, b, r=.042):
        near = k.lod == 0
        Z = np.linspace(a, b, max(4, int((b - a) / .012)) if near else 3)
        k.lathe([(r + (.003 if i % 2 else 0), z) for i, z in enumerate(Z)], si, 14, c=(x, y, 0), sharp=70)
        z = a + (b - a) * k.u(.25, .5)      # where they scratched
        for i in range(12 if near else 0):
            t = k.u(0, TAU)
            p = np.array([x + r * math.cos(t), y + r * math.sin(t), z + k.u(-.09, .09)])
            k.tube(spline([p, p + [.02 * math.cos(t), .02 * math.sin(t), .0], p + [.026 * math.cos(t), .026 * math.sin(t), -k.u(.02, .06)]], 3), .0016, si, 3, detail=True)

    def deck(x, y, z, w, d, rim=True):
        k.pillow((x, y, z), (w, d, .05), pl, .02, (5, 4, 1), noise=.006)
        if rim:
            k.tube([(x + a, y + b, z + .035) for a, b in rrect(w - .05, d - .05, .07, 4)], .030, pl, 8, closed=True, up=(0, 0, 1))
    k.box((0, 0, .02), (.56, .48, .04), pl, .012, (3, 3, 1))
    if n == 3:
        post(0, 0, .04, .74, .05), k.pillow((0, 0, .76), (.30, .30, .05), pl, .02, (4, 4, 1), noise=.006)
        rope(k, [(.12, 0, .74), (.16, .02, .60), (.13, .03, .46)], .003), k.lathe([(0, .39), (.028, .42), (.03, .44), (0, .47)], Mat("fleece", "#b84a3a", .95, wear=0, dirt=.3), 9, c=(.13, .03, 0))
    else:
        post(-.18, .13, .04, H - .30), post(.18, .13, .04, H - .03), post(.17, -.14, .04, .62)
        # the cave
        z = .62
        k.box((-.02, .02, z), (.54, .44, .035), pl, .012, (3, 3, 1)), k.box((-.02, .02, z + .30), (.54, .44, .035), pl, .012, (3, 3, 1))
        with k.at(-.02, -.18, z + .16, rx=90):
            k.prism(rrect(.50, .28, .02, 2), -.012, .012, pl, .003, holes=[circle(.095, 18)[:, :2] + [-.06, 0]])
        for s in (-1, 1):
            k.box((-.02 + s * .25, .02, z + .16), (.022, .40, .28), pl, .004)
        k.box((-.02, .20, z + .16), (.48, .022, .28), pl, .004), k.box((-.02, .02, z + .025), (.46, .36, .02), pl.but(tint=pl.tint * .45), .004)
        if n in (0, 2):
            deck(-.17, .12, H - .30, .30, .30), deck(.18, .10, H, .32, .32)
        else:
            deck(.10, .06, z + .47, .36, .32), post(.18, .13, z + .30, z + .46)
        k.beam((-.24, -.20, .05), (-.20, -.17, z), .16, .022, pl, (0, 1, 0), .004) if n != 2 else None
        if n == 2:      # it has fallen apart a little: a board hangs
            with k.at(-.16, -.285, .10, rx=62, rz=6):
                k.box((0, 0, 0), (.24, .20, .03), pl, .01)
        rope(k, [(.30, .0, H - .02), (.32, -.05, H - .15), (.31, -.04, H - .28)], .003), k.pillow((.31, -.04, H - .31), (.05, .03, .06), Mat("fleece", "#7a8a9a", .95, wear=0), .012, (2, 1, 2))


@kind("aquarium", 4, BULK | {"stoop": .3}, "household", scale=(1, 1), budget=5000, coarse=500)
def aquarium(k):
    """dry fish tanks: on the ground with gravel in it, on an iron stand, a bow front, one full of rolled up hoses"""
    n = k.n
    W, D, H = k.each([(.61, .31, .41), (.76, .33, .47), (.91, .40, .46), (.41, .22, .26)])
    rim = Mat("plastic", k.each(["#1c1d1f", "#5a3a24", "#1c1d1f", "#1c1d1f"]), .45, wear=.3, dirt=.45)
    gl = Mat("film", "#a9bdb6", .08, wear=0, dirt=.35)
    z0 = 0 if n != 1 else .62
    if n == 1:
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.box((sx * (W / 2 - .012), sy * (D / 2 - .012), z0 / 2), (.025, .025, z0), BLACK, .002)
            k.beam((sx * (W / 2 - .012), -D / 2 + .02, .16), (sx * (W / 2 - .012), D / 2 - .02, .16), .022, .012, BLACK, bev=.001)
        for y in (-1, 1):
            k.beam((-W / 2 + .02, y * (D / 2 - .012), .16), (W / 2 - .02, y * (D / 2 - .012), .16), .022, .012, BLACK, bev=.001), k.beam((-W / 2 + .02, y * (D / 2 - .012), z0 - .02), (W / 2 - .02, y * (D / 2 - .012), z0 - .02), .03, .012, BLACK, bev=.001)
    for z, h in ((z0 + .014, .028), (z0 + H - .014, .028)):      # frames below and above
        for s in (-1, 1):
            k.box((0, s * (D / 2 - .004), z), (W + .012, .016, h), rim, .003), k.box((s * (W / 2 - .004), 0, z), (.016, D, h), rim, .003)
    k.box((0, 0, z0 + .012), (W - .01, D - .01, .006), Mat("ceramic", "#7f938c", .1, wear=0, dirt=.5), .001)
    sheet = lambda a, b, cc, d: k.add(np.array([a, b, cc, d], float), [[0, 1, 2, 3]], gl, uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), solid=False)  # noqa: E731
    x, y, a, b = W / 2 - .004, D / 2 - .004, z0 + .02, z0 + H - .02      # the panes: only their edges and a film of lime are to be seen
    lime = Mat("ceramic", "#b9c4bc", .35, wear=0, dirt=.5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.box((sx * x, sy * y, (a + b) / 2), (.006, .006, b - a), Mat("ceramic", "#5f8074", .1, wear=0, dirt=.2), 0)
    for sy in (-1, 1):
        q = [(-x, a + H * .62), (x, a + H * .62), *[(t, a + H * (.632 + .004 * math.sin(t * 23 + n) + .003 * math.sin(t * 61))) for t in np.linspace(x, -x, 25)]]
        with k.at(0, sy * y, 0, rx=90):
            k.prism(q, -.0012, .0012, lime, 0)
    g = np.random.default_rng(n + 9)
    if n != 3:      # gravel, a little castle, a filter
        def bed(u, v):
            return np.column_stack([(u - .5) * (W - .016), (v - .5) * (D - .016), z0 + .022 + .035 * vnoise(np.column_stack([u * 3, v * 2, 0 * u]), .8, n)])
        k.grid(bed, 10, 6, Mat("concrete", k.each(["#8a7a5c", "#4a6a8a", "#a89a84"]), .95, wear=0, dirt=.3, scale=.25), sharp=30)
        c = Mat("terracotta", "#8f8a7c", .9, wear=.1, dirt=.4)
        for i, (px, h) in enumerate(((-.10, .13), (-.02, .19), (.06, .11))):
            k.lathe(fillet([(0, 0), (.026, 0), (.024, h), (.030, h + .004), (.030, h + .02), (.022, h + .02), (0, h + .01)], .002), c, 9, c=(px, .03, z0 + .05))
        k.box((W * .33, D / 2 - .05, z0 + H * .55), (.06, .05, .22), BLACK, .008)
    else:
        for i in range(4):
            k.tube([(p[0] * .7, p[1] * .45, .05 + .035 * i + .01 * math.sin(p[0] * 30 + i)) for p in circle(.16, 18, 0, 0, 0, None, i)], .009, [Mat("film", "#9fb4a8", .3, wear=0, dirt=.3), BLACK][i % 2], 6, closed=True, up=(0, 0, 1))
        crumple(k, (.08, 0, .20), .06, "#d8d4c8")


@kind("bean_bag", 3, BULK, "furniture", scale=(1, 1), budget=3500, coarse=320)
def bean_bag(k):
    """a seat that has lost its shape"""
    n = k.n
    m = [Mat("canvas", "#6f7f5a", .9, wear=.2, dirt=.5), Mat("leather", "#7a2a24", .5, wear=.45, dirt=.45), Mat("fleece", "#a89a88", .95, wear=.1, dirt=.5)][n]
    R, H = k.each([(.44, .46), (.42, .38), (.48, .42)])
    sd = n * 13 + 5

    def skin(u, v):
        a, t = u * TAU, v
        r = R * np.sin(np.clip(t * 1.10 + .04, 0, 1) * math.pi) ** .55 * (1 + .10 * np.cos(a * 2 + 1))
        z = H * (.5 - .5 * np.cos(np.clip(t, 0, 1) * math.pi)) * (1 - .26 * np.clip(np.sin(a - .3), 0, 1) * np.clip(t * 2 - .6, 0, 1))
        r = r * np.where(t > .97, .35, 1)
        P = np.column_stack([r * np.cos(a), r * np.sin(a), z])
        seams = -.022 * np.exp(-((np.mod(u * 6, 1) - .5) / .06) ** 2) * np.sin(np.clip(t, 0, 1) * math.pi)
        dent = np.exp(-(((P[:, 0]) / .22) ** 2 + ((P[:, 1] + .08) / .22) ** 2)) * np.clip(t * 2 - .9, 0, 1) * .16
        P[:, :2] *= (1 + seams / np.maximum(r, .05))[:, None]
        P[:, 2] = np.maximum(0, P[:, 2] - dent + .03 * (vnoise(P, .16, sd) - .5) * np.clip(t * 4, 0, 1))
        P[:, :2] += ((vnoise(P + 5, .10, sd + 1) - .5) * .05 * np.clip(t * 4, 0, 1))[:, None]
        return P
    k.grid(skin, 48, 22, m, closed_u=True, solid=True, sharp=60)
    if n == 1:      # torn: small white balls run out
        g = np.random.default_rng(4)
        for i in range(50 if k.lod == 0 else 0):
            q = g.normal(0, .07, 2) + [.40, -.24]
            k.lathe([(0, 0), (.0035, .0025), (0, .005)], Mat("foam", "#eeece4", .9, wear=0, dirt=.1), 5, c=(q[0], q[1], 0), detail=True)


@kind("dog_crate", 3, BULK | {"yard": .5}, "pets", scale=(1, 1), budget=6000, coarse=700)
def dog_crate(k):
    """a crate of black wire, its door open; folded flat; with a blanket over it"""
    n = k.n
    w = Mat("paint", "#1f2022", .45, .3, wear=.4, dirt=.5)
    L, W, H = (.91, .58, .64) if n != 2 else (.76, .48, .53)
    near = k.lod == 0
    t = .0022 if near else .004

    def mesh(a, b, nx, nz):      # a net in the x-z plane, from -a/2 to a/2 and 0 to b
        for x in np.linspace(-a / 2, a / 2, nx if near else max(4, nx // 2)):
            k.tube([(x, 0, 0), (x, 0, b)], t, w, 4, caps=False)
        for z in np.linspace(0, b, nz):
            k.tube([(-a / 2, 0, z), (a / 2, 0, z)], t * 1.3, w, 4, caps=False)
    if n == 1:
        with k.at(0, .10, .015, rx=-9 + 3):
            for i in range(4 if near else 2):
                with k.at(k.u(-.01, .01), (-.014 if near else -.042) * i, 0):
                    mesh(L, H, 21, 5)
            k.box((0, -.065, .30), (L - .02, .012, .56), Mat("plastic", "#17181a", .5, wear=.4, dirt=.5), .005)
        return
    for s in (-1, 1):
        with k.at(0, s * W / 2, .02):
            mesh(L, H, 23, 5)
    with k.at(-L / 2, 0, .02, rz=90):
        mesh(W, H, 15, 5)
    with k.at(0, W / 2, H + .02, rx=90):
        mesh(L, W, 23, 4)
    with k.at(L / 2, 0, .02, rz=90):
        for x in (-W / 2, -W / 2 + .07, W / 2 - .07, W / 2):
            k.tube([(x, 0, 0), (x, 0, H)], .0026, w, 4)
        for z in (0, .06, H - .06, H):
            k.tube([(-W / 2, 0, z), (W / 2, 0, z)], .0026, w, 4)
    with k.at(L / 2, -W / 2 + .07, .08, rz=-25 if n == 0 else 10), k.at((W - .14) / 2, 0, 0):
        mesh(W - .15, H - .13, 11, 4)
    k.box((0, 0, .022), (L - .02, W - .02, .012), Mat("plastic", "#17181a", .5, wear=.4, dirt=.6), .004)
    if n == 0:
        k.pillow((-.06, 0, .055), (L - .16, W - .08, .06), Mat("fleece", "#8a7f74", .95, wear=0, dirt=.5), .025, (7, 5, 1), puff=.01, noise=.015)
    else:
        cl = Mat("canvas", "#5a6a7a", .92, wear=0, dirt=.4)

        def cover(u, v):
            s = (v - .5) * (W + 2 * H * .8)
            y = np.clip(s, -W / 2 - .012, W / 2 + .012)
            z = H + .03 - np.maximum(0, np.abs(s) - W / 2 - .012)
            P = np.column_stack([(u - .5) * (L * .86) - .04, y, z])
            P[:, 1] += np.sign(s) * np.where(np.abs(s) > W / 2, .02 * np.abs(np.sin(u * 17 + v * 3)), 0)
            P[:, 2] += .012 * (vnoise(P, .12, 3) - .5) - .02 * np.abs(np.sin(u * 9)) * (np.abs(s) > W / 2 + H * .7)
            return P
        k.grid(cover, 26, 20, cl, thick=.003, sharp=60)


@kind("snow_gear", 3, BULK | {"driveway": .5}, "sport", scale=(1, 1), budget=4500, coarse=420, back=True)
def snow_gear(k):
    """skis and poles, a snowboard, boots, against a wall after the last season"""
    n = k.n
    if n != 1:
        for i in range(4 if n == 0 else 2):
            c = Mat("plastic", ["#b8342a", "#b8342a", "#3a6a9a", "#3a6a9a"][i] if n == 0 else "#d9d5c8", .3, wear=.4, dirt=.35)
            x = -.20 + .085 * i + (.05 if i > 1 else 0)
            Z = np.linspace(0, 1, 15)
            L = 1.68 if i < 2 else 1.52
            with k.at(x, .05, 0, rx=-5 + .6 * (i % 2), ry=k.u(-1.5, 1.5)):
                R = []
                for z in Z:
                    w = .038 + .012 * abs(2 * z - 1) ** 2 if z < .93 else .046 * math.sqrt(max(.03, 1 - ((z - .93) / .072) ** 2))
                    y = -.05 * max(0, (z - .86) / .14) ** 2 * 1.4 - .018 * math.sin(z * math.pi)
                    R.append([(a * w, y + b * .005, z * L) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                k.loft(R, c, sharp=40), k.box((0, -.030, L * .46), (.055, .035, .26), BLACK, .008), k.box((0, -.05, L * .40), (.06, .05, .05), BLACK, .01), k.box((0, -.05, L * .56), (.065, .05, .07), BLACK, .012)
        for s in (0, 1):
            x = .16 + .06 * s
            k.tube([(x, -.02, 0), (x + .02, .10, 1.18)], .007, ALU, 6), k.tube([(x + .02 * .9, .09, 1.06), (x + .02, .102, 1.20)], .014, BLACK, 7), k.lathe([(.006, 0), (.045, .004), (.045, .01), (.006, .014)], BLACK, 12, c=(x, -.012, .07))
            k.tube(spline([(x + .02, .10, 1.19), (x + .05, .06, 1.10), (x + .035, .05, .98), (x + .015, .09, 1.05)], 5), .006, BLACK, 4, flat=.3)
    else:
        with k.at(0, .06, 0, rx=-7):
            q = np.array([(.145 * (1 - .10 * math.cos((t - .5) * math.pi)) * (1 if .1 < t < .9 else math.sqrt(max(0, 1 - ((abs(t - .5) - .4) / .1) ** 2))), t * 1.54) for t in np.linspace(0, 1, 25)])
            with k.at(rx=90):
                k.prism(np.vstack([q, q[::-1] * [-1, 1]]), -.005, .005, Mat("plastic", "#26415a", .25, wear=.35, dirt=.35), .001)
                k.prism(np.vstack([q[6:19] * [.55, 1], (q[6:19] * [-.55, 1])[::-1]]), .005, .0056, Mat("paint", "#d9a83a", .3, wear=.35, dirt=.3), 0)
            for z in (.52, 1.02):
                k.box((0, -.02, z), (.24, .03, .13), BLACK, .010), k.box((.07, -.085, z), (.02, .13, .10), BLACK, .008)
                k.tube(spline([(-.09, -.03, z), (-.05, -.10, z + .03), (.05, -.10, z + .03), (.09, -.03, z)], 4), .018, BLACK, 5, flat=.3)
    for s in ((-1, 1) if n != 2 else (1,)):      # boots
        with k.at(.42 + .07 * s, -.05 + .02 * s, 0, rz=-12 + 9 * s):
            m = Mat("plastic", k.each(["#d9d7ce", "#3a3c3f", "#8f2a24"]), .4, wear=.4, dirt=.4)
            k.loft([[(x, y - .03 * f, z) for x, y in rrect(.105 * a, .30 * b, .045, 4)] for a, b, f, z in ((.95, .98, 1, 0), (1, 1, 1, .025), (1, .98, 1, .06), (.95, .72, -.9, .12), (.98, .56, -2.0, .20), (1.05, .54, -1.7, .32), (.92, .46, -1.7, .32), (.9, .42, -1.7, .24))], m, (True, True), sharp=50)
            for z, y in ((.09, -.12), (.17, -.03), (.25, -.03)):
                k.box((0, y - .02, z), (.112, .03, .022), BLACK, .005)
    if n == 2:
        with k.at(.02, -.10, .52):
            k.box((0, 0, 0), (.30, .003, .20), KRAFT, .0005), words(k, "SKIS", "Caveat", .075, "#1f2024", 0, -.0022, .035, .2), words(k, "take them!", "Caveat", .045, "#1f2024", 0, -.0022, -.05, .2)


@kind("rabbit_hutch", 3, {"yard": 3}, "pets", scale=(1, 1), budget=6500, coarse=800)
def rabbit_hutch(k):
    """a hutch on legs with a roof of felt, wire in front of one room, a door before the other; straw comes out between the bars"""
    n = k.n
    wd = [Mat("wood", "#b58a58", .75, wear=.3, dirt=.45), Mat("wood_paint", "#5f7a6a", .6, wear=.5, dirt=.45), Mat("wood_grey", "#8f887c", .9, wear=.2, dirt=.5)][n]
    W, D, H, z0 = k.each([(1.10, .50, .52, .34), (1.20, .55, .56, .02), (.95, .48, .50, .52)])
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.box((sx * (W / 2 - .02), sy * (D / 2 - .02), (z0 + H) / 2), (.045, .045, z0 + H), wd, .003, grain=2)
        k.box((sx * (W / 2 - .008), 0, z0 + H / 2), (.014, D - .05, H - .02), wd, .002, (1, 2, 3), grain=2)
    k.box((0, D / 2 - .008, z0 + H / 2), (W - .05, .014, H - .02), wd, .002, grain=0), k.box((0, 0, z0 + .012), (W - .03, D - .03, .018), wd, .002, grain=0), k.box((-.02, -.02, z0 + H / 2), (.02, D - .06, H - .03), wd, .002)
    fy = -D / 2 + .004
    for z in (z0 + .025, z0 + H - .025):
        k.beam((-W / 2 + .04, fy, z), (W / 2 - .04, fy, z), .045, .022, wd, bev=.002)
    a, b = .0, W / 2 - .05      # the door on the right
    k.box(((a + b) / 2, fy - .014, z0 + H / 2), (b - a - .01, .016, H - .09), wd, .003, (3, 1, 1), grain=2)
    for z in (.14, H - .14):
        k.box((a + .06, fy - .024, z0 + z), (.10, .004, .022), STEEL, .001)
    k.box((b - .03, fy - .026, z0 + H / 2), (.06, .008, .018), STEEL, .002)
    x0, x1 = -W / 2 + .05, -.02      # wire on the left
    near = k.lod == 0
    w = Mat("galv", "#9da1a2", .5, wear=.2, dirt=.4)
    for x in np.arange(x0, x1, .026 if near else .06):
        k.tube([(x, fy, z0 + .05), (x, fy, z0 + H - .05)], .0011 if near else .0025, w, 3, caps=False)
    for z in np.arange(z0 + .05, z0 + H - .04, .026 if near else .06):
        k.tube([(x0, fy, z), (x1, fy, z)], .0011 if near else .0025, w, 3, caps=False)
    with k.at(0, 0, z0 + H + .02, rx=6):      # the roof falls to the back
        k.box((0, -.01, .02), (W + .12, D + .14, .022), Mat("concrete", "#4a4d4a", .95, wear=.1, dirt=.4, scale=.4), .004, (3, 2, 1)), k.beam((-W / 2 - .06, -D / 2 - .08, .012), (W / 2 + .06, -D / 2 - .08, .012), .04, .016, wd, bev=.002)
    g = np.random.default_rng(n + 1)
    for i in range(170 if near else 26):      # straw
        p = np.array([g.uniform(x0, x1 + .02), g.uniform(-D / 2 - .02, .10), z0 + .025 + .05 * g.random()])
        d = g.normal(0, 1, 3) * [1, 1, .22]
        k.tube([p, p + d / np.linalg.norm(d) * g.uniform(.04, .09)], .0014 if near else .004, Mat("straw", ["#c8a85c", "#b8954a", "#d8bc74"][i % 3], .85, wear=0, dirt=.1), 3, caps=False)
    with k.at(-W * .28, fy - .02, z0 + .30):      # a bottle with a spout
        k.lathe(fillet([(0, 0), (.032, .0), (.032, .13), (.014, .155), (0, .155)], .006), Mat("film", "#bcd0d8", .15, wear=0, dirt=.25), 14, c=(0, -.03, -.05)), k.tube([(0, -.03, -.05), (0, -.02, -.085), (0, .02, -.10)], .005, STEEL, 6)
    k.lathe(fillet([(.0, 0), (.055, 0), (.065, .045), (.058, .045), (.045, .008), (0, .008)], .003), Mat("ceramic", "#8a5a3a", .4, wear=.1, dirt=.4), 18, c=(-W * .34, -.05, z0 + .03))


@kind("wetsuit_rail", 4, {"yard": 1.5, "driveway": 1.5, "sidewalk_home": .2}, "sport", scale=(1, 1), budget=7500, coarse=900)
def wetsuit_rail(k):
    """wetsuits on hangers: on a rail with castors, on a stand of pipe, over a sawhorse"""
    n = k.n
    st = Mat("paint", "#c9cbca", .4, .2, wear=.4, dirt=.45) if n != 1 else Mat("galv", "#9da1a2", .5, wear=.3, dirt=.4)
    H, W = 1.62, k.each([1.0, 1.3, .8, 1.1])
    if n != 3:
        for s in (-1, 1):
            k.tube([(s * W / 2, 0, .05), (s * W / 2, 0, H)], .014, st, 9), k.tube([(s * W / 2, -.26, .05), (s * W / 2, .26, .05)], .014, st, 9)
            for y in (-.26, .26):
                k.lathe(fillet([(0, 0), (.022, 0), (.022, .05), (0, .05)], .006), BLACK, 10, c=(s * W / 2, y, 0))
        k.tube([(-W / 2 - .03, 0, H), (W / 2 + .03, 0, H)], .014, st, 9), k.tube([(-W / 2, 0, .22), (W / 2, 0, .22)], .010, st, 7)
    else:
        H = .92
        for s in (-1, 1):
            for y in (-1, 1):
                k.beam((s * .48, y * .26, 0), (s * .44, y * .03, H - .04), .07, .035, PINE, (1, 0, 0), .003)
        k.beam((-W / 2, 0, H - .03), (W / 2, 0, H - .03), .06, .085, PINE, bev=.004)

    def suit(c, c2, sleeve, leg, hang, sd):
        """flat neoprene, back to front: chest, arms that hang down, legs; the hanger's hook at z = 0"""
        m, a = Mat("rubber", c, .75, wear=.1, dirt=.3, var=.08), Mat("rubber", c2, .7, wear=.1, dirt=.3)
        sway = lambda P: np.column_stack([P[:, 0] + .012 * np.sin(P[:, 2] * 5 + sd), P[:, 1] + .03 * (vnoise(P * [1, 0, 1], .22, sd) - .5) + .014 * np.sin(P[:, 2] * 4 + sd * 2), P[:, 2]])  # noqa: E731
        with k.warp(sway):
            sec = lambda z, w, d, x=0: [(x + p * w, q * d, z) for p, q in ((-1, 0), (-.7, -1), (0, -1.15), (.7, -1), (1, 0), (.7, 1), (0, 1.15), (-.7, 1))]  # noqa: E731
            k.loft([sec(-.10, .05, .03), sec(-.13, .075, .03), sec(-.17, .185, .035), sec(-.24, .205, .045), sec(-.42, .185, .042), sec(-.60, .160, .036), sec(-.76, .180, .042), sec(-.82, .175, .040)][::-1], m, sharp=50)
            for s in (-1, 1):
                k.loft([sec(-.80, .088, .038, s * .088), sec(-1.0, .080, .034, s * .092), sec(-1.0 - leg * .45, .062, .028, s * .095), sec(-1.0 - leg, .050, .022, s * .098)][::-1], m, sharp=50)
                q = [sec(-.185, .045, .034, s * .165), sec(-.30, .058, .032, s * .215), sec(-.30 - sleeve * .5, .046, .026, s * .240), sec(-.30 - sleeve, .036, .020, s * .238)]
                k.loft(q[::-1], a if sd % 2 else m, sharp=50)
                k.box((s * .145, -.047, -.50), (.018, .004, .42), a, .001)
            k.tube([(0, .050, -.14), (0, .050, -.62)], .004, BLACK, 5), k.tube([(0, .055, -.60), (.01, .062, -.20)], .003, a, 4)
        k.tube(spline([(0, 0, .0), (.02, 0, .018), (.028, 0, -.006), (.004, 0, -.04), (0, 0, -.10)], 5), .003, STEEL, 5), k.tube(fillet([(-.17, 0, -.165), (0, 0, -.10), (.17, 0, -.165)], .03), .014, BLACK, 7)
    S = [("#1b1c1f", "#2f6a8a"), ("#1d1e20", "#4a4d52"), ("#202226", "#b8582a"), ("#1b1d22", "#7a8a3a")]
    if n != 3:
        N = {0: 3, 1: 4, 2: 2}[n]
        for i in range(N):
            c = S[(i + n) % 4]
            with k.at((i - (N - 1) / 2) * W / N * .92, 0, H + .012, rz=90 + k.u(-28, 28) if N > 2 else k.u(-14, 14)):
                suit(*c, .52 if (i + n) % 3 else .12, .34 if (i + n) % 4 else .02, 0, i + n * 5)
    else:      # folded over the beam
        for i, x in enumerate((-.24, .22)):
            m = Mat("rubber", S[i][0], .75, wear=.1, dirt=.3, var=.08)

            def over(u, v, x=x, i=i):
                s = (v - .45) * 1.36
                y = np.clip(s, -.062, .062)
                w = .185 * (1 - .15 * np.sin(v * 7 + i))
                z = H + .022 - np.maximum(0, np.abs(s) - .062)
                P = np.column_stack([x + (u - .5) * 2 * w, y * 1.05, z])
                P[:, 1] += np.sign(s) * .012 + .02 * (vnoise(P, .15, i) - .5)
                return P
            k.grid(over, 12, 30, m, thick=.010, sharp=60), k.grid(lambda u, v, x=x, i=i: over(.44 + .12 * u, .12 + .70 * v) + [0, 0, .0] + np.column_stack([0 * u, np.where((.12 + .7 * v) < .45, -.007, .007), .006 + 0 * u]), 2, 24, Mat("rubber", S[i][1], .7, wear=.1, dirt=.3), sharp=60)
