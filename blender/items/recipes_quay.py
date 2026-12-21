"""The wharf and Chinatown: stands with crabs in steam, tubs of fish, rods against a rail, piles tied together, small boats upside down, nets; tubs of dried things, stone lions, urns with incense, a shrine by a door, jars of tea.
Names and signs are invented."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from recipes_goods import BLACK, BRASS, CHROME, OAK, words

IRON = Mat("paint", "#1d1e1f", .45, .3, wear=.4, dirt=.4)
GALV = Mat("galv", "#a5a8a8", .5, wear=.3, dirt=.45)
ROPE = Mat("straw", "#b8a070", .9, wear=0, dirt=.3)
BOARD = Mat("wood_grey", "#7f7364", .95, wear=0, dirt=.5, var=.12)


def crab(k, c="#c8502c", s=1.0):
    """a Dungeness crab: shell, two claws, legs folded under"""
    m = Mat("ceramic", c, .4, wear=0, dirt=.1, var=.08)
    k.lathe([(0, -.012 * s), (.075 * s, -.006 * s), (.085 * s, .006 * s), (.06 * s, .026 * s), (0, .034 * s)], m, 14 if not k.lod else 8, sy=.68, sharp=70)
    if k.lod:
        return k.box((0, 0, 0), (.24 * s, .07 * s, .014 * s), m, 0)
    for t in (-1, 1):
        k.tube([(t * .06 * s, -.03 * s, .004), (t * .11 * s, -.06 * s, .006), (t * .085 * s, -.105 * s, .004), (t * .04 * s, -.12 * s, .002)], np.array([.012, .013, .018, .006]) * s, m, 6)
        for i in range(4):
            y = (-.015 + .024 * i) * s
            k.tube([(t * .07 * s, y, 0), (t * .12 * s, y * 1.5 + .01 * s, .016 * s), (t * .15 * s, y * 2 + .02 * s, -.008 * s)], np.array([.008, .007, .002]) * s, m, 4, detail=i % 2 == 1)


@kind("crab_stand", 4, {}, "harbour", lit=True, scale=(1, 1), budget=8000, coarse=1000)
def crab_stand(k):
    """a stand on the wharf: a front of tiles or steel, two kettles, crabs on ice behind a low pane, a board with prices and a roof"""
    n = k.n
    W, D = 2.4, 1.1
    name, c, c2 = k.each([("CRAB & CO.", "#1f4a7a", "#f1ece0"), ("Old Salt's", "#a8281e", "#f1ece0"), ("DUNGENESS DAILY", "#1f6a5a", "#f0d060"), ("Pier Pressure", "#e8a02a", "#1b1b1d")])
    k.box((0, 0, .42), (W, D, .84), Mat("ceramic", c, .2, wear=.05, dirt=.3), .006)
    k.box((0, -D / 2 - .002, .60), (W, .004, .10), Mat("ceramic", c2, .2, wear=0, dirt=.2), 0)
    k.box((0, 0, .06), (W + .01, D + .01, .12), Mat("steel", "#8f9294", .4, wear=.3, dirt=.5), .002)
    k.box((0, 0, .865), (W + .04, D + .04, .05), CHROME.but(rough=.3, dirt=.3), .006)
    # ice and crabs on the left, kettles on the right
    k.grid(lambda u, v: np.column_stack([-W / 2 + .08 + u * 1.22, -D / 2 + .06 + v * .84, .895 + .07 * v + .014 * vnoise(np.column_stack([u * 22, v * 15, 0 * u]), 1.0, n, 1)]), 26, 16, Mat("ceramic", "#dfe9ec", .25, wear=0, dirt=0), solid=True)
    for i in range(10):
        with k.at(-W / 2 + .24 + (i % 5) * .23 + k.u(-.02, .02), -D / 2 + .24 + .40 * (i // 5), .935 + .045 * (i // 5), rx=8, rz=k.u(-25, 25)):
            crab(k, k.pick(["#c8502c", "#c04a28", "#d05c34"]), k.u(.92, 1.08))
    for i in range(3):      # shrimp cocktails, sourdough
        with k.at(-W / 2 + .22 + i * .15, -D / 2 + .80, 1.0):
            k.lathe([(0, 0), (.028, 0), (.04, .07), (.037, .07), (0, .055)], Mat("plastic", "#e6d0c4", .2, wear=0), 12)
    glass = Mat("ceramic", "#bcccd0", .05, wear=0, dirt=.05)
    k.box((-W / 2 + .69, -D / 2 + .03, 1.18), (1.26, .008, .02), CHROME, .001), k.box((-W / 2 + .06, -D / 2 + .03, 1.03), (.02, .012, .30), CHROME, .001), k.box((-W / 2 + 1.32, -D / 2 + .03, 1.03), (.02, .012, .30), CHROME, .001)
    for i in range(2):
        x = W * .18 + i * .52
        k.lathe(fillet([(0, .89), (.21, .89), (.23, .92), (.23, 1.22), (.245, 1.23), (.245, 1.25), (.22, 1.25), (.215, 1.16), (0, 1.15)], .008), CHROME.but(rough=.35, dirt=.35), 26, c=(x, .02, 0))
        if i == 0:
            k.lathe(fillet([(.24, 1.255), (.22, 1.285), (.06, 1.33), (.025, 1.335), (.025, 1.355), (.045, 1.37), (0, 1.38)], .006), CHROME.but(rough=.35, dirt=.3), 24, c=(x, .02, 0))
        else:
            for j in range(3):
                with k.at(x + .09 * math.cos(j * 2.1), .02 + .09 * math.sin(j * 2.1), 1.18, rz=j * 100, rx=20):
                    crab(k, "#c04a28", .95)
        for s in (-1, 1):
            k.tube([(x + s * .23, -.02, 1.15), (x + s * .27, -.02, 1.16), (x + s * .27, .06, 1.16), (x + s * .23, .06, 1.15)], .008, CHROME, 5)
    # posts, roof, board
    for x in (-1, 1):
        for y in (-1, 1):
            k.tube([(x * (W / 2 - .05), y * (D / 2 - .05), .89), (x * (W / 2 - .05), y * (D / 2 - .05), 2.30)], .022, GALV, 8)
    H = 2.30
    cl = Mat("canvas", c, .85, wear=0, dirt=.3, fade=.25)
    for i in range(8):
        a = i / 8
        k.grid(lambda u, v: np.column_stack([-W / 2 - .15 + (a + u / 8) * (W + .30), -D / 2 - .45 + v * (D + .60), H + .02 + .42 * v - .02 * np.sin(v * math.pi)]), 2, 5, cl if i % 2 == 0 else cl.but(tint=c2), thick=.003)
        k.grid(lambda u, v: np.column_stack([-W / 2 - .15 + (a + u / 8) * (W + .30), -D / 2 - .452 + 0 * u, H + .02 - v * (.13 + .05 * np.sin(u * math.pi))]), 5, 2, cl if i % 2 == 0 else cl.but(tint=c2), thick=.003)
    k.box((0, D / 2 - .06, 1.86), (W - .15, .03, .62), Mat("paint", "#f1ece0" if n != 3 else "#1d2a34", .5, wear=.15, dirt=.2), .003)
    ink = "#1b1b1d" if n != 3 else "#f1ece0"
    words(k, name, k.each(["ArchivoBlack", "Lobster", "BebasNeue", "Pacifico"]), .20, c if n != 3 else "#e8a02a", 0, D / 2 - .078, 2.05, W * .8)
    for i, (t, p) in enumerate((("WHOLE CRAB", "38"), ("CRAB ROLL", "24"), ("CHOWDER IN BREAD", "13"), ("SHRIMP CUP", "9"))):
        z = 1.87 - .085 * i
        words(k, t, "BarlowCondensed-Bold", .062, ink, -.35, D / 2 - .078, z, .95), words(k, p, "BarlowCondensed-Bold", .062, "#c8281e" if n != 3 else "#e8a02a", .72, D / 2 - .078, z)
    for i in range(2):      # lamps under the roof
        with k.at(-.6 + 1.2 * i, -.1, 2.24):
            k.lathe([(.10, -.10), (.095, -.06), (.03, 0), (0, .01)], Mat("paint", c, .35, wear=.1, dirt=.2), 16), k.lathe([(0, -.115), (.035, -.095), (.03, -.05), (0, -.04)], Mat("ceramic", "#ffd9a0", .2, wear=0, dirt=0, glow=True), 10)


@kind("fish_tubs", 5, {"waterfront": 2, "restaurant": 1}, "harbour", scale=(1, 1), budget=6500, coarse=520)
def fish_tubs(k):
    """tubs of plastic with ice and fish, or empty and rinsed, stacked behind a restaurant or on the pier"""
    n = k.n
    cols = k.each([["#2a6fa8", "#2a6fa8", "#e4e2da"], ["#e4e2da"] * 3, ["#d8602c", "#2a6fa8", "#d8602c"], ["#3f7a4a", "#3f7a4a"], ["#e8c22a", "#e4e2da", "#e8c22a", "#2a6fa8"]])

    def tub(x, y, z, a, c, full):
        W, D, H = .70, .44, .24
        with k.at(x, y, z, rz=a):
            m = Mat("plastic_grain", c, .5, wear=.35, dirt=.45, fade=.15)
            k.loft([[(px * f, py * f, zz) for px, py in rrect(W, D, .05)] for f, zz in ((.88, 0), (1, H), (1.045, H), (1.045, H - .02), (1.03, H + .008), (.97, H + .006), (.86, .02))], m, caps=(True, True))
            if full:
                k.grid(lambda u, v: np.column_stack([(u - .5) * W * .92, (v - .5) * D * .9, H - .05 + .022 * vnoise(np.column_stack([u * 14, v * 9, 0 * u]), 1.0, 3, 1)]), 16, 10, Mat("ceramic", "#dfe9ec", .25, wear=0, dirt=0), solid=True)
                sil = lin(k.pick(["#8f9aa0", "#c8705a", "#a8a49a"]))
                for i in range(6):
                    with k.at((i % 3 - 1) * .19 + k.u(-.02, .02), (-.08, .09)[i // 3], H - .015, rz=k.u(-20, 20) + 90 * 0):
                        fish(k, sil)
    i = 0
    for q in range(k.each([3, 5, 4, 2, 4])):
        col = q if n != 1 else 0
        tub((q % 2) * .78 if n != 1 else k.u(-.01, .01), (q // 2) * .52 if n != 1 else 0, 0 if n != 1 else q * .10, k.u(-6, 6), cols[q % len(cols)], n in (0, 3) or (n == 4 and q < 2))
    if n == 2:
        tub(.05, .05, .252, k.u(-10, 10), "#e4e2da", True)


def fish(k, c):
    """lies on its side along x, nose at -x"""
    t = np.linspace(0, 1, 9)
    w = np.interp(t, [0, .06, .28, .55, .85, 1], [.004, .018, .040, .034, .010, .008])
    R = [[(-.15 + .27 * a, q * math.cos(b), .45 * q * math.sin(b)) for b in np.linspace(0, TAU, 9)[:-1]] for a, q in zip(t, w)]
    m = Mat("ceramic", "#ffffff", .18, wear=0, dirt=.05, var=.05)
    k.loft(R, m, sharp=100, tint=lambda V: c * np.interp(V[:, 1], [-.035, 0, .035], [.5, .95, 1.5])[:, None])
    k.grid(lambda u, v: np.column_stack([.115 + .055 * v - .02 * np.abs(2 * u - 1) * (v < .6), (u - .5) * (.016 + .085 * v), 0 * u]), 4, 2, m, thick=.003, tint=lambda u, v: np.repeat(c[None] * .6, len(u), 0))
    k.lathe([(0, .0), (.005, .001), (0, .002)], BLACK, 6, c=(-.135, .003, .008), detail=True)


@kind("fishing_rods", 5, {}, "harbour", scale=(1, 1), budget=5200, coarse=420)
def fishing_rods(k):
    """rods in a stand at the edge of a pier, their lines in the water beyond y = 0, with a bucket, a box of tackle, a folding seat; the person has gone for coffee"""
    k.centre = (0, 0)
    n = k.n
    for i in range(k.each([2, 3, 1, 4, 2])):
        x = (i - (k.each([2, 3, 1, 4, 2]) - 1) / 2) * .34 + k.u(-.05, .05)
        a, b = np.array([x, -.62 + k.u(-.05, .05), .03]), np.array([x + k.u(-.10, .10), .02, 1.10])
        d = (b - a) / np.linalg.norm(b - a)
        L = k.u(2.4, 3.1)
        c = k.pick(["#1c1d20", "#8a2a24", "#23405c", "#3a3a3c"])
        k.tube([a, a + d * .42], .014, Mat("foam", "#1d1d1e", .9, wear=.1), 8), k.tube([a + d * .40, a + d * .52, a + d * .9, a + d * .9 * L * .7, a + d * L + [0, 0, -.05]], [.009, .008, .006, .004, .0016], Mat("paint", c, .25, wear=.1), 6)
        r = a + d * .50 + [0, -.045, -.02]
        with k.at(*r, ry=90):
            k.lathe(fillet([(0, -.022), (.026, -.022), (.026, -.016), (.018, -.012), (.018, .012), (.026, .016), (.026, .022), (0, .022)], .001), Mat("steel", "#9a9c9e", .3, wear=.2), 14)
        k.tube([r + [.03, 0, 0], r + [.045, -.03, .01], r + [.06, -.03, .01]], .004, BLACK, 5)
        for t in (.9, 1.4, 1.9, 2.3):
            k.tube([a + d * t + [.0, -.006 + .010 * math.cos(q), .010 * math.sin(q)] for q in np.linspace(0, TAU, 8)[:-1]], .0009, CHROME, 3, closed=True, detail=True)
        k.tube([a + d * .55 + [0, -.03, 0], a + d * L + [0, -.004, -.05], a + d * L + [0, .35, -1.2]], .0006, Mat("plastic", "#cfd8d8", .2, wear=0, dirt=0), 3, detail=True)
    rod = Mat("paint", "#3a3d40" if n % 2 else "#8f9396", .4, .5, wear=.3, dirt=.4)      # the stand
    w = .62 if n in (1, 3) else .5
    k.tube([(-w - .06, .005, 1.03), (w + .06, .005, 1.03)], .013, rod, 7)
    for s in (-1, 1):
        for y in (-.24, .24):
            k.tube([(s * w, .005, 1.03), (s * (w + .05), y, 0)], .011, rod, 6), k.lathe([(0, 0), (.018, 0), (.016, .02), (0, .02)], BLACK, 8, c=(s * (w + .05), y, 0))
        k.tube([(s * (w + .03), -.144, .42), (s * (w + .03), .15, .42)], .006, rod, 5)
    k.lathe(fillet([(0, 0), (.125, 0), (.15, .34), (.156, .345), (.156, .36), (.144, .36), (.12, .012), (0, .012)], .003), Mat("plastic", "#e9e6de" if n % 2 else "#d8602c", .5, wear=.3, dirt=.5), 20, c=(.88, -.45, 0))
    k.tube([(.88 + .15 * math.cos(t), -.45 - .02, .35 - .17 * math.sin(t) * (1 if n % 2 else 0) + (0 if n % 2 else .17 * math.sin(t))) for t in np.linspace(0, math.pi, 13)], .003, CHROME, 5)
    if n != 2:
        with k.at(-.94, -.42, 0, rz=k.u(-20, 20)):
            c = Mat("plastic", k.each(["#2f6a4a", "#23405c", "", "#8a2a24", "#5a5d60"]), .5, wear=.3, dirt=.4)
            k.box((0, 0, .10), (.42, .22, .20), c, .015), k.box((0, 0, .215), (.43, .23, .04), c.but(tint=c.tint * .7), .012), k.tube([(-.08, 0, .235), (-.06, 0, .27), (.06, 0, .27), (.08, 0, .235)], .009, BLACK, 6)
    if n in (0, 3):
        for s in (-1, 1):
            k.tube([(-.20 + .3 * s, -1.05, 0), (-.20 - .3 * s, -1.05, .44)], .011, GALV, 6), k.tube([(-.20 + .3 * s, -.70, 0), (-.20 - .3 * s, -.70, .44)], .011, GALV, 6)
        k.grid(lambda u, v: np.column_stack([-.20 + (u - .5) * .60, -1.05 + v * .35, .44 - .05 * np.sin(u * math.pi)]), 6, 2, Mat("canvas", "#2f5f7a", .85, wear=0, dirt=.3, fade=.3), thick=.004)


@kind("pile_cluster", 6, {}, "harbour", scale=(.95, 1.05), budget=5200, coarse=460)
def pile_cluster(k):
    """piles of wood in the water, 1 to 7 of them, tied with cable: black and hairy below, grey above, a cap of plastic or of moss; origin 1.6 m above the water, they reach 4 m down"""
    n = k.n
    k.ground, k.centre = False, (0, 0)
    P = k.each([[(0, 0)], [(0, 0), (.36, .05), (.17, .33)], [(0, 0)], [(0, 0)] + [(.38 * math.cos(a), .38 * math.sin(a)) for a in np.arange(6) / 6 * TAU], [(0, 0), (.37, 0)], [(0, 0), (.36, .05), (.17, .33)]])
    for i, (x, y) in enumerate(P):
        R, top = .165 * k.u(.92, 1.08), (.05 if i == 0 else k.u(-.05, .08)) + (.18 if i == 0 and len(P) == 7 else 0)
        lean = k.u(-.02, .02), k.u(-.02, .02)
        sd = i * 7 + n * 31

        def side(u, v):
            a, z = u * TAU, -4.0 + v * (4.0 + top)
            rr = R * (.95 + .10 * vnoise(np.column_stack([np.cos(a), np.sin(a), z * .5]), .6, sd, 2) + .03 * np.sin(a * 17 + 3 * z * .2))
            rr = rr * (1 - .28 * np.exp(-((z + 1.35) / .30) ** 2) * (n in (2, 5)))      # eaten thin where the tide goes up and down
            return np.column_stack([x + rr * np.cos(a) + lean[0] * z, y + rr * np.sin(a) + lean[1] * z, z])

        def tone(u, v):
            z = -4.0 + v * (4.0 + top)
            q = vnoise(side(u, v), .10, sd, 2)
            wet = np.clip((-.95 - z + .5 * (q - .5)) * 5, 0, 1)[:, None]
            weed = np.clip((-1.35 - z + .4 * (q - .5)) * 6, 0, 1)[:, None]
            c = lin("#857a6a") * (.6 + .7 * q)[:, None]
            return (c * (1 - wet) + lin("#2c2822") * wet) * (1 - weed * .6) + lin("#3f4a2c") * (.5 + q)[:, None] * weed * .6
        k.grid(side, 18, 22, Mat("wood_grey", "#ffffff", .92, wear=0, dirt=.3, var=.04), closed_u=True, solid=True, sharp=70, tint=tone)
        t = lean[0] * top + x, lean[1] * top + y
        if n in (0, 4):
            k.lathe([(R * 1.04, top - .05), (R * 1.05, top + .01), (0, top + .20)], Mat("plastic", "#e4e2da" if n == 0 else "#1d1e20", .5, wear=.2, dirt=.5), 18, c=(*t, 0))
        else:
            k.lathe([(0, top + .012), (R * .8, top + .010), (R * 1.0, top - .012)], Mat("wood_grey", "#6a6050", .95, wear=0, dirt=.6), 16, c=(*t, 0), tint=lambda V: lin("#7a6e5c") * (.6 + .7 * vnoise(V, .06, sd, 2))[:, None])
    if len(P) > 1:
        c = np.mean(P, 0)
        r = max(np.hypot(*(np.array(p) - c)) for p in P) + .175
        for z in (-.20, -.25, -.62, -.67):
            a = np.linspace(0, TAU, 25)[:-1]
            k.tube(np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), z + .008 * np.sin(a * 3)]), .014, Mat("rust", "#5a4a40", .8, .4, wear=.3, dirt=.5), 5, closed=True, up=(0, 0, 1))


@kind("dinghy", 7, {"waterfront": 2}, "harbour", scale=(.95, 1.05), budget=6500, coarse=620)
def dinghy(k):
    """small boats ashore: upside down on two beams or upright with oars in them; painted wood, fibreglass, one of rubber"""
    n = k.n
    L, W, H = k.each([2.7, 2.9, 2.4, 3.1, 2.6, 2.8, 2.5]), k.each([1.25, 1.30, 1.15, 1.35, 1.5, 1.28, 1.2]), .46
    over = n in (0, 2, 5)
    cout, cin, trim = k.each([("#e8e4d8", "#7f9a94", "#2f5f8f"), ("#2f6a8f", "#d9cfb4", "#e8e4d8"), ("#c8402c", "#e8e4d8", "#e8e4d8"), ("#e6e4dc", "#d8d6ce", "#8a6a44"), ("#8f9498", "#7a7e82", "#1d1e20"), ("#1f4a3c", "#c9b48a", "#c9a86a"), ("#e8c22a", "#e8e4d8", "#1d1e20")])
    with (k.at(0, 0, H + .12, rx=180, rz=k.u(-6, 6)) if over else k.at(0, 0, .06, rx=k.u(-5, 5), rz=k.u(-6, 6))):
        if n == 4:      # rubber: two tubes that meet in the bow
            t = Mat("rubber", cout, .55, wear=.1, dirt=.4, fade=.2)
            P = spline([(W / 2 - .2, L / 2, .24), (W / 2 - .2, -L * .10, .24), (W * .22, -L * .38, .28), (0, -L * .47, .32), (-W * .22, -L * .38, .28), (-W / 2 + .2, -L * .10, .24), (-W / 2 + .2, L / 2, .24)], 6)
            k.tube(P, .20, t, 14), k.box((0, L * .08, .09), (W - .5, L * .75, .03), Mat("wood_paint", "#8f8a80", .8, wear=.4, dirt=.5), .004), k.box((0, L / 2 - .08, .28), (W - .55, .05, .42), Mat("wood_paint", "#5a5d60", .7, wear=.4, dirt=.4), .004)
            k.box((0, L * .12, .34), (W - .38, .20, .03), OAK, .003)
            for p in P[::4]:
                k.lathe([(0, 0), (.05, 0), (.05, .008), (0, .012)], t.but(tint="#2a2c2e"), 10, c=(p[0], p[1], p[2] + .195))
        else:
            def hull(u, v, s=1.0):      # v 0 bow at -y .. 1 stern, u 0..1 from rail to rail
                a = (u - .5) * 2
                wd = W / 2 * np.interp(v, [0, .12, .35, .65, 1], [.02, .42, .88, 1.0, .82]) * s
                rail = H * (1 + .30 * (1 - v) ** 2.2)
                keel = .03 + H * .55 * np.clip(1 - v / .16, 0, 1) ** 1.8
                q = np.abs(a)
                return np.column_stack([np.sign(a) * wd * np.sin(np.clip(q * 1.12, 0, 1) * math.pi / 2) ** .85, -L / 2 + v * L - .10 * (1 - v) * (q > .5) * (q - .5), keel + (rail - keel) * q ** 2.6 + (1 - s) * .4])
            shell = Mat("wood_paint" if n in (0, 1, 2, 5) else "plastic", cout, .5, wear=.4, dirt=.45, fade=.2)
            k.grid(lambda u, v: hull(u, v), 18, 20, shell, solid=True, sharp=70)
            k.grid(lambda u, v: hull(1 - u, v, .955), 18, 20, shell.but(tint=cin), solid=True, sharp=70)
            st = [hull(np.array([u]), np.array([1.0]))[0] for u in np.linspace(0, 1, 15)]
            k.add(np.concatenate([st, np.array(st) - [0, .03, 0]]), [list(range(15)), list(range(15, 30))[::-1]], shell, solid=False)
            for s in (0.0, 1.0):
                k.tube([hull(np.array([s]), np.array([v]))[0] + [0, 0, .005] for v in np.linspace(.0, 1, 14)], .020, Mat("wood", trim, .6, wear=.4, dirt=.3) if n in (3, 5) else shell.but(tint=trim), 6)
            k.tube([st[0], st[0] * [0, 1, 1] + [0, 0, .02], st[-1]], .020, shell.but(tint=trim), 6)
            for v in (.36, .62, .88):
                w = W * np.interp(v, [.35, .65, 1], [.80, .93, .74])
                k.box((0, -L / 2 + v * L, H * .66), (w, .20, .022), Mat("wood", "#a8854f", .75, wear=.3, dirt=.4), .003)
            k.box((0, -L * .02, .015), (.03, L * .72, .05), shell.but(tint=trim), .004)
        if not over:
            for s in (-1, 1):
                with k.at(s * .20, .05, H * .70 + .03, rz=s * 3):
                    k.tube([(0, -L * .36, .0), (0, L * .34, .03)], .017, OAK, 7), k.grid(lambda u, v: np.column_stack([(u - .5) * .13, -L * .36 - .42 * v + .10, .004 * np.sin(u * 3) + 0 * v]), 3, 4, OAK, thick=.012)
    if over:
        for y in (-L * .26, L * .28):
            k.box((0, y, .06), (W * 1.05, .12, .12), BOARD, .006)
    else:
        for s in (-1, 1):
            k.box((s * .34, .2, .06), (.10, .5, .12), BOARD, .006)


@kind("net_heap", 4, {"waterfront": 3}, "harbour", scale=(.9, 1.15), budget=7000, coarse=560)
def net_heap(k):
    """a fishing net in a heap with its line of corks"""
    n = k.n
    A, B, H = k.each([(1.3, 1.0, .42), (1.0, .9, .55), (1.7, .9, .35), (1.1, 1.1, .5)])
    c = lin(k.each(["#2f6a5a", "#3a5a8a", "#6a5a3a", "#2a2c2a"]))
    sd = 11 + n

    def heap(u, v):
        a = u * TAU
        q = v * (1 + .22 * np.sin(a * 3 + n) + .10 * np.sin(a * 7))
        p = np.column_stack([A / 2 * q * np.cos(a), B / 2 * q * np.sin(a), 0 * a])
        return p + np.column_stack([0 * a, 0 * a, H * (1 - v ** 2.4) * (.62 + .7 * vnoise(p, .30, sd, 2)) + .045 * np.sin(vnoise(p, .24, sd + 2, 2) * 34) * (1 - v ** 6) + .004])
    k.grid(heap, 46, 20, Mat("coir", "#ffffff", .95, wear=0, dirt=.3, var=.05, scale=.6), closed_u=True, solid=True, sharp=80, tint=lambda u, v: c * (.42 + 1.0 * vnoise(heap(u, v), .035, sd + 4, 2))[:, None])
    r = np.random.default_rng(n)
    t = np.linspace(0, 1, 60)
    a = t * TAU * 2.6
    q = .85 - .6 * t + .10 * np.sin(a * 2.3)
    P = np.column_stack([A / 2 * q * np.cos(a), B / 2 * q * np.sin(a)])
    z = [heap(np.array([(math.atan2(y / B, x / A) / TAU) % 1]), np.array([min(1.0, math.hypot(x / A, y / B) * 2)]))[0, 2] for x, y in P]
    L = np.column_stack([P, np.array(z) + .035])
    k.tube(L, .008, ROPE, 5)
    cork = Mat("foam", k.each(["#e8a02a", "#e4e2da", "#a8683a", "#e8641b"]), .8, wear=.3, dirt=.4)
    for i in range(2, 58, 3 if not k.lod else 6):
        d = L[i + 1] - L[i - 1]
        with k.at(*L[i], rz=math.degrees(math.atan2(d[1], d[0])), ry=90 - math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))):
            k.lathe(fillet([(0, -.055), (.030, -.05), (.036, 0), (.030, .05), (0, .055)], .008), cork, 9, sharp=80)


# ------------------------------------------------------------------ Chinatown
DRIED = [("#8a5a34", "MUSHROOM", "22/lb"), ("#d8a04a", "SCALLOP", "88/lb"), ("#b8482c", "RED DATE", "7/lb"), ("#3a2a22", "FUNGUS", "14/lb"), ("#e0c08a", "SHRIMP", "28/lb"), ("#c84a2a", "GOJI", "12/lb"), ("#e6ddc4", "LILY", "16/lb"), ("#7a6a4a", "FISH", "19/lb"), ("#c9a86a", "GINSENG", "120/lb"), ("#5a3a26", "TEA", "30/lb")]


@kind("dried_goods", 7, {}, "shop front", scale=(1, 1), budget=8000, coarse=700)
def dried_goods(k):
    """tubs and sacks of dried mushrooms, shrimp and roots on a step before a shop in Chinatown, with a card in each"""
    n, r = k.n, k.r
    k.centre = (0, 0)
    N, rows = k.each([4, 3, 5, 4, 3, 4, 3]), 2
    w = .36
    W = N * w
    for q in range(rows):
        z = .10 + .22 * q
        k.box((0, -.20 + .40 * q, z / 2), (W + .04, .39, z), Mat("wood_paint" if n % 2 else "plywood", k.each(["#a8854f", "#8a2a22", "#a8854f", "#2f5a4a"]), .8, wear=.4, dirt=.5), .004)
        for i in range(N):
            c, t, p = DRIED[(i + q * N + n * 3) % 10]
            x, y = (i - (N - 1) / 2) * w, -.20 + .40 * q
            sack = (n + q) % 3 == 1
            with k.at(x, y, z, rz=k.u(-4, 4)):
                if sack:
                    k.lathe([(0, 0), (.13, 0), (.155, .05), (.15, .18), (.165, .20), (.17, .235), (.155, .24), (.145, .21), (.14, .19)], Mat("canvas", "#d6c8a4", .95, wear=0, dirt=.3), 18, tint=lambda V: lin("#d6c8a4") * (.75 + .4 * vnoise(V, .05, i))[:, None])
                else:
                    k.loft([[(px * f, py * f, zz) for px, py in rrect(.33, .36, .03)] for f, zz in ((.90, 0), (1, .20), (1.03, .205), (.97, .206), (.92, .10))], Mat("plastic", ("#e6e4dc", "#c8402c", "#2a6fa8", "#e6e4dc")[(i + q + n) % 4], .45, wear=.2, dirt=.3), caps=(True, False))
                R = .135
                col = lin(c)

                def mound(u, v):
                    a = u * TAU
                    f = 1 if sack else np.minimum(1.18, 1 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a))))
                    P = np.column_stack([R * v * f * np.cos(a), R * v * f * np.sin(a) * (1 if sack else 1.08), 0 * a])
                    return P + np.column_stack([0 * a, 0 * a, .185 + .075 * (1 - v ** 2) + .022 * vnoise(P * [1, 1, 0] + [i, q, 0], .026, 3, 1)])
                k.grid(mound, 18, 6, Mat("soil", "#ffffff", .9, wear=0, dirt=0, var=.04, scale=.5), closed_u=True, solid=True, sharp=50, tint=lambda u, v: col * (.45 + 1.1 * vnoise(mound(u, v), .020, 5, 1))[:, None])
                for j in range(6 if not k.lod else 0):      # single pieces that lie on top
                    a, d = r.uniform(0, TAU), R * r.uniform(0, .85)
                    with k.at(d * math.cos(a), d * math.sin(a), .205 + .07 * (1 - (d / R) ** 2), rx=r.uniform(-40, 40), rz=r.uniform(0, 360), ry=r.uniform(-30, 30)):
                        g = Mat("leather", col * r.uniform(.7, 1.35), .7, wear=0, dirt=0)
                        if t in ("MUSHROOM", "SCALLOP", "FUNGUS"):
                            k.lathe([(0, .0), (.022, -.003), (.024, .003), (.012, .012), (0, .013)], g, 7)
                        elif t in ("SHRIMP", "GINSENG", "FISH", "LILY"):
                            k.tube([(-.022, 0, 0), (0, .007, .003), (.020, -.002, 0), (.030, -.010, 0)], [.004, .007, .005, .001], g, 5)
                        else:
                            k.lathe([(0, -.012), (.007, -.006), (.008, .004), (0, .012)], g, 6)
                with k.at(.02, -.155, .235, rx=12, rz=k.u(-8, 8)):
                    k.box((0, 0, .06), (.15, .002, .11), Mat("paper", ("#f2ecdc", "#f0dc6a", "#e8a0a0")[(i + n) % 3], .8, wear=0, dirt=.1), 0), k.tube([(0, .002, -.05), (0, .002, .02)], .0022, CHROME, 4, detail=True)
                    words(k, t, "PermanentMarker", .030, "#1b1b1d", 0, -.0014, .080, .13, deep=.0004), words(k, p, "PermanentMarker", .040, "#b81e1a", 0, -.0014, .036, .12, deep=.0004)


@kind("guardian_lion", 4, {}, "ornament", scale=(1, 1), budget=10800, coarse=800)
def guardian_lion(k):
    """a lion of stone before a door, one of a pair: even looks look to their right and hold a ball, odd ones to their left with a cub; two sorts of stone"""
    from recipes_fauna import P3, ball, flesh
    n = k.n
    s0 = -1 if n % 2 == 0 else 1
    c = lin("#b4aea2" if n < 2 else "#8f9a90")
    st = Mat("concrete", "#ffffff", .85, wear=0, dirt=.35, var=.04, scale=.6)
    k.box((0, 0, .16), (.46, .66, .32), Mat("concrete", "#a39d92" if n < 2 else "#8a9088", .9, wear=.3, dirt=.5), .012), k.box((0, 0, .335), (.50, .70, .05), Mat("concrete", "#aaa498" if n < 2 else "#8f958c", .9, wear=.3, dirt=.5), .010), k.box((0, 0, .025), (.52, .72, .05), Mat("concrete", "#a39d92" if n < 2 else "#8a9088", .9, wear=.3, dirt=.5), .010)
    z0 = .36
    J = []
    add = lambda a, b, r, s, f=None: J.append((P3(a[0], a[1] + z0, a[2] if len(a) > 2 else 0), P3(b[0], b[1] + z0, b[2] if len(b) > 2 else 0), r, s) + ((f,) if f else ()))  # noqa: E731
    add((-.14, .14), (.02, .34), .135, .125), add((.02, .34), (.10, .46), .13, .12)
    for s in (-1, 1):
        add((-.14, .12, s * .10), (.04, .10, s * .15), .10, .065), add((-.02, .03, s * .15), (.14, .03, s * .15), .035, .042)
        lift = .10 if s == s0 else 0
        add((.08, .34, s * .10), (.14, .18 + lift * .5, s * .125), .065, .050), add((.14, .18 + lift * .5, s * .125), (.20, .045 + lift, s * .13), .046, .046), add((.20, .035 + lift, s * .13), (.25, .035 + lift, s * .13), .045, .045)
    t = s0 * .5
    look = lambda f, u, s=0.0: (.10 + f * math.cos(t) - s * math.sin(t), .60 + u, s * math.cos(t) + f * math.sin(t))  # noqa: E731
    add(look(0, 0), look(.05, .0), .135, .130), add(look(.10, -.035), look(.165, -.035), .085, .075, (1, 1.0)), add(look(.10, -.105), look(.15, -.115), .060, .050)
    for s in (-1, 1):
        add(look(.10, .075, s * .060), look(.145, .070, s * .072), .034, .026), add(look(-.01, .07, s * .115), look(-.04, .10, s * .15), .032, .016), add(look(.145, -.020, s * .045), look(.20, -.032, s * .050), .040, .034)
    curls = []               # of the mane, in three rows round the head, and down the back
    for j, (f, r, m, w) in enumerate(((-.005, .140, 13, .034), (-.055, .150, 14, .038), (-.105, .120, 11, .038))):
        for i in range(m):
            a = (i + .5 * (j % 2)) / m * TAU
            if j or math.sin(a) > -.75:
                curls.append((look(f, .005 + r * math.sin(a), r * math.cos(a)), w))
    curls += [((-.075 - .035 * i, .50 - .075 * i, s * .035), .036) for i in range(4) for s in (-1, 1)] + [(look(.135, -.155 - .022 * abs(i), i * .034), .024) for i in (-2, -1, 0, 1, 2)]
    add((-.26, .10), (-.30, .28), .05, .06), add((-.30, .28), (-.26, .42), .058, .02)

    def tone(V):
        q = vnoise(V, .06, n, 3)
        return c * (.55 + .8 * q)[:, None] * (1 - .35 * np.clip(1 - (V[:, 2] - z0) / .08, 0, 1))[:, None]
    flesh(k, J, st, tone, cell=.0205, melt=.014, seed=n)
    at = lambda q: P3(q[0], q[1] + z0, q[2])  # noqa: E731
    for i, (q, w) in enumerate(curls):       # a ball with a small knob: a curl that is wound up
        o = at(q)
        d = o - at(look(-.02, .0) if q[0] > -.07 or i < 38 else (.02, q[1], 0))
        d /= np.linalg.norm(d)
        ball(k, o, w, st.but(tint=c * (.80 + .12 * (i % 3))), 9), ball(k, o + d * w * .72, w * .52, st.but(tint=c * 1.12), 7)
    for s in (-1, 1):
        ball(k, at(look(.153, .070, s * .070)), .025, st.but(tint=c * 1.12), 11), ball(k, at(look(.1755, .069, s * .076)), .009, st.but(tint=c * .45), 7)
        for i in range(4):                   # brows that curl outwards
            ball(k, at(look(.142 - .012 * i, .108 + .010 * i, s * (.040 + .026 * i))), .017 + .003 * (i == 3), st.but(tint=c * .95), 7)
        ball(k, at(look(.240, .002, s * .022)), .017, st.but(tint=c * .85), 8)
        k.lathe([(0, -.030), (.011, 0), (0, .002)], st.but(tint=c * 1.35), 6, c=tuple(at(look(.215, -.062, s * .045)))), k.lathe([(0, .026), (.010, 0), (0, -.002)], st.but(tint=c * 1.35), 6, c=tuple(at(look(.200, -.098, s * .036))))
    ball(k, at(look(.232, .010, 0)), .028, st.but(tint=c * .92), 9, sz=.75)
    with k.at(*at(look(.165, -.080, 0)), rz=math.degrees(t)):
        k.box((0, 0, 0), (.115, .085, .034), Mat("concrete", c * .10, .95, wear=0, dirt=0), .008), k.box((0, -.036, .013), (.080, .012, .010), st.but(tint=c * 1.3), .002), k.box((0, -.030, -.013), (.070, .012, .010), st.but(tint=c * 1.3), .002)
    p = P3(.23, .045 + z0, s0 * .13)
    if n % 2 == 0:
        ball(k, p, .062, st.but(tint=c), 14)
    else:
        ball(k, p + [0, 0, -.005], .045, st.but(tint=c), 10), ball(k, p + [0, -.055, .02], .032, st.but(tint=c), 10)
    k.grid(lambda u, v: P3(0, 0, 0) + np.column_stack([(u - .5) * .30 * (1 - .2 * v), -.215 - .035 * np.sin(u * math.pi) + .03 * v, z0 + .30 + .14 * v]), 8, 2, Mat("canvas", "#b8241e", .7, wear=0, dirt=.2), thick=.006) if n in (0, 1) else None


@kind("incense_urn", 3, {}, "ornament", scale=(1, 1), budget=6500, coarse=520)
def incense_urn(k):
    """a kettle of bronze or iron on three feet, ash in it and burning sticks"""
    n = k.n
    m = k.each([Mat("steel", "#8a6a3a", .45, wear=.4, dirt=.5), Mat("rust", "#3a332c", .7, .5, wear=.3, dirt=.5), Mat("steel", "#a8843f", .4, wear=.5, dirt=.5)])
    R, z = .30, .28
    k.lathe(fillet([(0, z), (.16, z + .01), (R, z + .13), (R * 1.03, z + .24), (R * .86, z + .33), (R * .90, z + .37), (R * 1.06, z + .39), (R * 1.06, z + .42), (R * .88, z + .42), (R * .84, z + .34), (0, z + .33)], .015), m, 34)
    for i in range(3):
        a = math.radians(90 + 120 * i)
        k.tube(spline([(.17 * math.cos(a), .17 * math.sin(a), z + .06), (.25 * math.cos(a), .25 * math.sin(a), z - .05), (.21 * math.cos(a), .21 * math.sin(a), .10), (.26 * math.cos(a), .26 * math.sin(a), .0)], 5), [.055] * 5 + [.040] * 6 + [.034] * 5, m, 9)
    for s in (-1, 1):
        k.tube(spline([(s * R * .92, 0, z + .40), (s * R * 1.18, 0, z + .46), (s * R * 1.16, 0, z + .64), (s * R * .92, 0, z + .60), (s * R * .92, 0, z + .42)], 5), .022, m, 8)
    k.lathe([(0, z + .39), (.10, z + .385), (R * .86, z + .37)], Mat("soil", "#b8b2a6", .98, wear=0, dirt=0), 20)
    for i in range(16 if n != 2 else 26):
        a, d = i * 2.4, .035 * math.sqrt(i)
        p = np.array([d * math.cos(a), d * math.sin(a), z + .37])
        q = p + [k.u(-.03, .03), k.u(-.03, .03), k.u(.10, .30)]
        k.tube([p, q], .0022, Mat("wood", "#a82a24", .8, wear=0), 4, detail=i % 2 == 1), k.tube([p + (q - p) * .55, q], .0032, Mat("soil", "#7a5a34", .95, wear=0, dirt=0), 4, detail=i % 2 == 1)
        k.lathe([(0, -.004), (.004, 0), (0, .004)], Mat("ceramic", "#ff7a3a", .4, wear=0, dirt=0, glow=True), 5, c=tuple(q), detail=True)
    if n == 0:
        k.box((0, 0, -.0), (.75, .75, .03), Mat("concrete", "#a09c94", .9, wear=.2, dirt=.5), .005)


@kind("street_shrine", 5, {}, "ornament", lit=True, scale=(1, 1), budget=5200, coarse=460)
def street_shrine(k):
    """a small red altar on the ground beside the door of a shop: a card, a cup, oranges, two lamps, sticks in a can"""
    n = k.n
    W, D, H = k.each([.34, .30, .40, .28, .36]), .22, k.each([.40, .34, .46, .30, .38])
    red, gold = Mat("wood_paint", "#a81e1a", .4, wear=.3, dirt=.3), Mat("paint", "#d8a83a", .35, .5, wear=.2, dirt=.2)
    k.box((0, 0, .02), (W + .06, D + .06, .04), red, .003), k.box((0, D / 2 - .008, H / 2), (W, .016, H), red, .002)
    for s in (-1, 1):
        k.box((s * (W / 2 - .008), 0, H / 2), (.016, D, H), red, .002), k.box((s * (W / 2 - .008), -D / 2 - .002, H / 2 + .02), (.022, .008, H - .02), gold, .002)
    with k.at(0, 0, H, rx=0):
        k.box((0, -.01, .012), (W + .07, D + .06, .022), red, .003), k.box((0, -D / 2 - .022, -.030), (W - .03, .010, .050), gold, .003)
        if n in (0, 2, 4):
            k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .13), (v - .5) * (D + .13), .035 + .055 * (1 - np.abs(2 * v - 1)) ** 1.6 + .022 * np.abs(2 * u - 1) ** 3]), 8, 8, Mat("ceramic", "#c89a2a" if n != 2 else "#2f6a4a", .3, wear=.1, dirt=.3), thick=.012)
    k.box((0, D / 2 - .020, H * .55), (W * .46, .004, H * .60), Mat("paper", "#c8281e", .6, wear=0, dirt=.1), 0)
    r = np.random.default_rng(n + 2)      # strokes that look like brush writing, and say nothing
    for i in range(3 if n != 3 else 2):
        zc = H * (.74 - .19 * i)
        for _ in range(6):
            a, q = r.uniform(-.034, .034, 2), r.uniform(-.026, .026, 2)
            if abs(a[0] - a[1]) + abs(q[0] - q[1]) > .02:
                k.beam((a[0], D / 2 - .0235, zc + q[0]), (a[1], D / 2 - .0235, zc + q[1] * .4), .006, .001, gold, (0, 1, 0), 0, detail=True)
    for s in (-1, 1):
        k.lathe([(0, 0), (.016, 0), (.012, .02), (.020, .05), (.012, .085), (0, .09)], Mat("ceramic", "#ff6a3a", .3, wear=0, dirt=0, glow=True), 9, c=(s * W * .34, -.02, .04))
    k.lathe(fillet([(0, 0), (.030, 0), (.032, .055), (.027, .055), (.025, .03), (0, .03)], .003), gold if n % 2 else Mat("ceramic", "#e8e4d8", .2), 14, c=(0, -.04, .04))
    for i in range(7):
        a = i * 2.4
        k.tube([(.008 * math.cos(a), -.04 + .008 * math.sin(a), .065), (.022 * math.cos(a), -.04 + .022 * math.sin(a), .16 + .02 * (i % 3))], .0014, Mat("wood", "#b8302a", .8, wear=0), 3, detail=True)
    for i in range(4 if n != 3 else 3):
        x, y, z = ((-1, 1, 0, 0)[i] * .036 + W * .02, -D / 2 - .02 + (0, 0, .055, .02)[i], .072 + (.055 if i == 3 else 0))
        k.lathe([(0, -.033), (.024, -.022), (.034, 0), (.024, .022), (0, .031)], Mat("plastic_grain", "#e8861e", .5, wear=0, dirt=.05), 11, c=(x, y, z), sharp=90)


@kind("tea_jars", 5, {}, "window", scale=(1, 1), budget=6500, coarse=520)
def tea_jars(k):
    """for the window of a shop for tea or herbs: tins with labels, jars of glass with roots, a pot and cups on a tray"""
    n = k.n
    W = k.each([1.1, .9, 1.3, 1.0, 1.2])
    wood = Mat("wood_finish", k.each(["#5a2c1c", "#7a4a2c", "#3a2018"]), .4, wear=.1, dirt=.15)
    for z, d in ((.36, .42), (.72, .28)):
        k.box((0, .21 - d / 2, z), (W, d, .024), wood, .003)
    for s in (-1, 1):
        k.box((s * (W / 2 - .02), .19, .55), (.035, .035, 1.10), wood, .003), k.box((s * (W / 2 - .02), -.18, .18), (.035, .035, .36), wood, .003), k.box((s * (W / 2 - .02), .0, .10), (.03, .38, .03), wood, .003)
    k.box((0, .195, 1.09), (W, .03, .05), wood, .003)
    N = int((W - .1) / .155)
    for i in range(N):
        x = -W / 2 + .10 + i * (W - .20) / max(1, N - 1)
        c = k.pick(["#a81e1a", "#1f4a3a", "#c89a3a", "#1c1d20", "#2f4f7a"])
        with k.at(x, .10, .732):
            if (i + n) % 3:
                k.lathe(fillet([(0, 0), (.058, 0), (.058, .15), (.052, .16), (.052, .185), (0, .19)], .004), Mat("paint", c, .3, .4, wear=.25, dirt=.2), 16)
                k.lathe([(.0585, .035), (.0592, .036), (.0592, .120), (.0585, .121)], Mat("paper", "#e8dcb8", .7, wear=0, dirt=.15), 14, a0=215, a1=325), words(k, ("OOLONG", "PU-ERH", "JASMINE", "DRAGON", "WHITE", "SMOKED")[(i + n) % 6], "BarlowCondensed-Bold", .024, "#7a1f1c", 0, -.0605, .088, .06, deep=.0008)
            else:
                g = Mat("ceramic", "#c9d6d2", .05, wear=0, dirt=.05)
                k.lathe(fillet([(0, 0), (.060, 0), (.064, .03), (.064, .15), (.045, .175), (.048, .185), (0, .185)], .004), Mat("soil", k.pick(["#8a5a34", "#c9a86a", "#b8482c", "#5a4a34"]), .5, wear=0, dirt=0, scale=.4), 16)
                k.lathe([(0, .185), (.050, .185), (.052, .20), (.03, .215), (.012, .225), (.014, .24), (0, .25)], g, 14)
    for i in range(3):
        with k.at(-W / 2 + .20 + i * (W - .40) / 2, .0, .372):
            if i == 1:
                po = Mat("terracotta" if n % 2 else "ceramic", k.each(["#7a3a26", "#5a2f22", "#3a5a4a", "#8a4a30", "#2a2c30"]), .6 if n % 2 else .2, wear=0, dirt=.1)
                k.box((0, 0, .008), (.34, .24, .016), wood, .003)
                k.lathe(fillet([(0, .016), (.045, .016), (.075, .05), (.070, .09), (.035, .11), (0, .115)], .008), po, 20, c=(-.05, 0, 0), sharp=80), k.lathe([(0, .11), (.030, .112), (.012, .122), (.011, .134), (0, .137)], po, 12, c=(-.05, 0, 0)), k.tube(spline([(.015, 0, .055), (.05, 0, .075), (.062, 0, .105)], 4), [.012] * 4 + [.007] * 5, po, 8), k.tube(spline([(-.115, 0, .085), (-.155, 0, .09), (-.155, 0, .05), (-.12, 0, .045)], 4), .006, po, 6)
                for q in range(3):
                    k.lathe([(0, .018), (.014, .018), (.026, .045), (.023, .045), (.012, .024), (0, .024)], po, 12, c=(.09 + .025 * (q % 2), -.075 + .07 * q, 0))
            else:
                k.lathe(fillet([(0, 0), (.09, 0), (.095, .012), (.09, .02), (0, .024)], .004), Mat("soil", "#4a3424", .8, wear=0, dirt=0, scale=.5), 20), k.box((0, -.01, .055), (.10, .002, .06), Mat("paper", "#f0ead8", .8, wear=0), 0), words(k, ("AGED 12 YRS", "TRY ME")[i // 2], "PermanentMarker", .020, "#1b1b1d", 0, -.0118, .055, .09, deep=.0004)
