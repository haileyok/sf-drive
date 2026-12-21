"""Back yards, decks and roofs of people who sit outside: roofs of beams, arches with roses, loungers, sofas, a sauna like a barrel, screens, statues, games, a pool of plastic."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import bottle, leaf
from recipes_goods import BLACK, CHROME, OAK, words

IRON = Mat("paint", "#1d1e1f", .45, .3, wear=.4, dirt=.4)
GREY = Mat("wood_grey", "#8d8272", .9, wear=.1, dirt=.4, var=.1)
CUSHION = ["#d9d2c2", "#5a7a86", "#c4754a", "#6d7f56", "#3a4452", "#e8e2d4", "#b84a3c", "#c9a44a"]


def vine(k, P, m, n, spread, size=.045, flower=None, seed=0):
    """leaves and now and then a flower along the line P"""
    r = np.random.default_rng(seed)
    P = np.asarray(P, float)
    k.tube(P, .006, Mat("wood_grey", "#6a5a48", .95, wear=0, dirt=.2), 4, detail=True)
    for i in range(n if not k.lod else n // 3):
        t = r.uniform(0, len(P) - 1.001)
        p = P[int(t)] * (1 - t % 1) + P[int(t) + 1] * (t % 1) + r.normal(0, spread, 3)
        d = r.normal(0, 1, 3)
        s = size * r.uniform(.7, 1.3) * (1.7 if k.lod else 1)
        leaf(k, p, d / np.linalg.norm(d), s * 1.3, s, m, tint=m.tint * r.uniform(.6, 1.3), nv=2)
        if flower and i % 9 == 0:
            with k.at(*(p + [0, 0, .01]), rx=r.uniform(0, 360), rz=r.uniform(0, 360)):
                for q in range(5 if not k.lod else 2):
                    with k.at(rz=q * (72 if not k.lod else 90)):
                        k.grid(lambda u, v: np.column_stack([.004 + .034 * v, (u - .5) * .034 * np.sin(np.clip(v, .15, 1) * 2.6), .020 * v * (1 - .3 * v)]), 2, 2, Mat("leaf", flower, .6, wear=0, dirt=0))


@kind("pergola", 5, {}, "yard", scale=(1, 1), budget=8000, coarse=900)
def pergola(k):
    """a roof of beams over a place to sit: 0 redwood with a vine, 1 white, 2 grey steel with a cloth, 3 cedar with a string of lamps, 4 small, bamboo on top"""
    n = k.n
    W, D, H = k.each([3.2, 2.8, 3.0, 3.4, 2.4]), k.each([2.6, 2.4, 2.6, 2.8, 2.0]), 2.35
    m = k.each([Mat("wood", "#8a5a40", .8, wear=.3, dirt=.4, var=.1), Mat("wood_paint", "#e4e1d8", .6, wear=.4, dirt=.35), Mat("paint", "#3f4448", .4, .2, wear=.15, dirt=.3), Mat("wood", "#a8794c", .8, wear=.3, dirt=.35, var=.1), Mat("wood_grey", "#857762", .9, wear=.1, dirt=.45, var=.1)])
    a = .10 if n != 2 else .08
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * (W / 2 - .15), y * (D / 2 - .15), H / 2), (a, a, H), m, .004), k.box((x * (W / 2 - .15), y * (D / 2 - .15), .04), (a + .05, a + .05, .08), Mat("concrete", "#a09c94", .9) if n % 2 == 0 else GREY, .006)
            if n != 2:
                k.beam((x * (W / 2 - .15), y * (D / 2 - .15), H - .5), (x * (W / 2 - .60), y * (D / 2 - .15), H - .02), .06, .05, m)
    for y in (-1, 1):
        for s in (-1, 1) if n != 2 else (0,):
            k.box((0, y * (D / 2 - .15) + s * .065, H - .02), (W + .3, .035, .16), m, .004)
    if n == 4:
        r = np.random.default_rng(3)
        for i in range(46 if not k.lod else 14):
            x = -W / 2 - .05 + (i + .5) * (W + .1) / (46 if not k.lod else 14)
            k.tube([(x, -D / 2 - .15 + r.uniform(-.05, .05), H + .09), (x + r.uniform(-.02, .02), D / 2 + .15 + r.uniform(-.05, .05), H + .09 + r.uniform(-.008, .01))], .013 if not k.lod else .04, Mat("straw", k.pick(["#b59a5a", "#a08a50", "#c4aa6a"]), .6, wear=0, dirt=.3), 5)
    else:
        N = 9 if n != 2 else 5
        for i in range(N):
            x = -W / 2 + .06 + i * (W - .12) / (N - 1)
            k.box((x, 0, H + .11), (.038, D + .45, .12), m, .003)
    if n == 2:
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .1), (v - .5) * D, H + .02 - .16 * np.abs(np.sin(v * math.pi * 4)) * (1 - .2 * np.cos(u * 6)) + .02]), 8, 24, Mat("canvas", "#d9cfb8", .85, wear=0, dirt=.3, fade=.2, cut=True))
    if n == 0:
        lf = Mat("leaf", "#4f7a34", .5, wear=0, dirt=.05)
        x, y = W / 2 - .15, -D / 2 + .15
        vine(k, spline([(x + .06, y, 0), (x + .07, y - .05, .8), (x - .02, y - .07, 1.6), (x - .05, y, 2.4), (x - .5, y + .4, 2.55), (x - 1.2, y + .7, 2.56), (x - 2.0, y + .6, 2.55)], 5), lf, 300, .13, .06, "#8a5ab0", 4)
    if n in (1, 3):
        c = Mat("rubber", "#1b1b1c", .7, wear=0)
        P = spline([(-W / 2 + .15, -D / 2, H - .10), (-W / 6, -D / 2 - .01, H - .28), (W / 6, -D / 2, H - .10), (W / 2 - .15, -D / 2, H - .16)], 6)
        k.tube(P, .004, c, 4)
        for p in P[1::3]:
            k.lathe([(0, -.095), (.018, -.080), (.026, -.055), (.014, -.022), (0, -.018)], Mat("ceramic", "#ffd9a0", .15, wear=0, dirt=0, glow=True), 8, c=tuple(p)), k.lathe([(0, 0), (.014, 0), (.014, -.022), (0, -.022)], c, 7, c=tuple(p))


@kind("garden_arch", 6, {"yard": 2, "front_yard": 2}, "garden", scale=(.97, 1.03), budget=7600, coarse=760)
def garden_arch(k):
    """an arch over a path: iron or wood, roses, jasmine or a bean on it"""
    n = k.n
    W, D, H = k.each([1.2, 1.3, 1.15]), .45, k.each([2.15, 2.25, 2.1])
    iron = n in (0, 2, 4)
    m = Mat("paint", k.each(["#1d2422", "#e2dfd4", "#24382c", "#8a7a64", "#2a2c2e", "#cfd6cc"]), .5, wear=.4, dirt=.4) if iron else Mat("wood_paint" if n != 3 else "wood_grey", k.each(["#1d2422", "#e2dfd4", "#24382c", "#8a7a64", "#2a2c2e", "#cfd6cc"]), .7, wear=.4, dirt=.4)
    if iron:
        A = [(-W / 2, 0), (-W / 2, H - W / 2)] + [(-W / 2 * math.cos(t), H - W / 2 + W / 2 * math.sin(t)) for t in np.linspace(.15, math.pi - .15, 12)] + [(W / 2, H - W / 2), (W / 2, 0)]
        for s in (-1, 1):
            k.tube([(x, s * D / 2, z) for x, z in A], .010, m, 7)
        for i, (x, z) in enumerate([(-W / 2, z) for z in np.arange(.2, H - W / 2, .22)] + A[2:14:1] + [(W / 2, z) for z in np.arange(.2, H - W / 2, .22)]):
            k.tube([(x, -D / 2, z), (x, D / 2, z)], .0055, m, 5)
            if i % 3 == 1 and not k.lod and abs(x) > W / 2 - .01:
                k.tube([(x, .10 * math.cos(t), z + .11 + .10 * math.sin(t)) for t in np.linspace(0, TAU, 13)], .004, m, 4, detail=True)
    else:
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * W / 2, y * D / 2, (H - .1) / 2), (.07, .07, H - .1), m, .003)
            for i in range(9):
                k.box((x * W / 2, 0, .25 + i * .20), (.018, D - .05, .024), m, .001)
            for y in (-.10, .10):
                k.box((x * (W / 2 - .014), y, .95), (.012, .024, 1.7), m, .001)
        for y in (-1, 1):
            k.box((0, y * D / 2, H - .08), (W + .42, .035, .11), m, .004)
        for i in range(7):
            k.box((-W / 2 - .05 + i * (W + .1) / 6, 0, H), (.032, D + .28, .06), m, .003)
    lf = Mat("leaf", k.each(["#3f6a2c", "#4a7a3a", "#5a8a3a", "#4f7434", "#3a6230", "#4a7436"]), .5, wear=0, dirt=.05)
    fl = k.each(["#d8506a", "#f2efe6", "#e8762a", "#f0d0d8", "#a82a3c", "#7a5ab0"])
    top = H if iron else H + .03
    for s, q in ((-1, 1.0), (1, k.each([.6, .9, .35, 1.0, .5, .8]))):
        P = [(s * (W / 2 + .02), -.10, 0), (s * (W / 2 + .04), .08, .5), (s * (W / 2 + .02), -.10, 1.0), (s * (W / 2 + .02), .10, top - W / 2 * .9), (s * W * .32, -.05, top - .05), (0, .05, top + .03)]
        P = spline(P[:max(3, round(6 * q))], 5)
        vine(k, P, lf, int(170 * q), .07, .055, fl, n * 7 + s + 3)


@kind("sun_lounger", 7, {"yard": 2, "roof": 1}, "seating", scale=(1, 1), budget=5600, coarse=420)
def sun_lounger(k):
    """a long chair with its back up, slats or cloth, some with a towel or a hat on it"""
    n = k.n
    L, W, h = 1.95, .66, .32
    m = k.each([Mat("wood", "#a8794c", .75, wear=.3, dirt=.35, var=.08), Mat("steel", "#c9cccd", .4, wear=.1, dirt=.3), Mat("plastic", "#e6e3da", .5, wear=.3, dirt=.45), GREY, IRON, Mat("wood_paint", "#5a7a86", .6, wear=.5, dirt=.4), Mat("steel", "#8f9496", .4, wear=.1, dirt=.3)])
    b, tilt = .72, math.radians(k.each([38, 28, 45, 20, 52, 35, 8]))
    joint = np.array([0, L / 2 - b, h])
    up = np.array([0, math.cos(tilt), math.sin(tilt)])
    for s in (-1, 1):
        k.beam((s * W / 2, -L / 2, h), (s * W / 2, L / 2 - .05, h), .05, .035, m), k.beam(joint + [s * (W / 2 - .05), 0, .01], joint + [s * (W / 2 - .05), 0, .01] + up * b, .04, .03, m, (1, 0, 0))
        for y in (-L / 2 + .12, L / 2 - .25):
            k.box((s * W / 2, y, h / 2), (.045, .05, h), m, .003)
        k.beam(joint + [s * (W / 2 - .08), 0, 0] + up * b * .6, (s * (W / 2 - .08), L / 2 - .08, h), .025, .02, m, (1, 0, 0))
    if n == 2:
        for s in (-1, 1):
            k.tube([(s * W / 2 - .02, L / 2 - .1, .09), (s * W / 2 + .02, L / 2 - .1, .09)], .09, BLACK, 14)
    if n in (1, 4, 6):      # cloth stretched over it
        c = k.each(["", "#2f5f7a", "", "", "#d9d2c2", "", "#6d7f56"])
        cl = Mat("canvas", c, .8, wear=0, dirt=.3, fade=.2)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .06), -L / 2 + .04 + v * (L - b - .04), h + .02 - .03 * np.sin(u * math.pi) * np.sin(v * math.pi)]), 6, 6, cl, thick=.004)
        k.grid(lambda u, v: joint + [0, 0, .03] + np.column_stack([(u - .5) * (W - .10), 0 * u, 0 * u]) + np.outer(v * b * .98, up) - np.outer(.025 * np.sin(u * math.pi) * np.sin(v * math.pi), [0, -math.sin(tilt), math.cos(tilt)]), 6, 5, cl, thick=.004)
    else:
        for i in range(13):
            k.box((0, -L / 2 + .06 + i * (L - b - .08) / 12, h + .018), (W - .02, .075, .016), m, .002)
        for i in range(8):
            p = joint + up * (.04 + i * (b - .06) / 7) + [0, -math.sin(tilt) * .02, .026]
            with k.at(*p, rx=math.degrees(tilt)):
                k.box((0, 0, 0), (W - .10, .072, .016), m, .002)
    if n in (0, 3, 5):      # a pad
        c = Mat("canvas", k.each(["#e8e2d4", "", "", "#3a4452", "", "#e8e2d4"]), .9, wear=0, dirt=.3, fade=.2)
        for i in range(3):
            k.pillow((0, -L / 2 + .22 + i * .40, h + .055), (W - .06, .40, .065), c, .03, (5, 4, 2), .006)
        with k.at(*(joint + up * b * .5 + [0, -.045 * math.sin(tilt), .055 * math.cos(tilt) + .01]), rx=math.degrees(tilt)):
            k.pillow((0, 0, .01), (W - .10, b * .95, .065), c, .03, (5, 5, 2), .006)
    if n in (1, 5):      # a towel over the end
        t = Mat("fleece", k.each(["", "#e8b83a", "", "", "", "#c8506a"]), .95, wear=0, dirt=.1)
        k.grid(lambda u, v: np.column_stack([(u - .5) * .55 + .02 * np.sin(v * 5), -L / 2 + np.where(v < .45, -.045 + .004 * np.sin(u * 9), (v - .45) * .9 - .05), np.where(v < .45, .08 + v / .45 * (h - .03), h + .095 * (n == 5) + .035 + .008 * np.sin(u * 14 + v * 5))]), 8, 12, t, thick=.006)
    if n == 6:      # a hat
        with k.at(.05, -.35, h + .01, rz=30, rx=-4):
            k.lathe(fillet([(.20, .0), (.195, .012), (.105, .012), (.10, .09), (.085, .115), (0, .12)], .012), Mat("straw", "#d4b878", .85, wear=0, dirt=.1), 20), k.lathe([(.1065, .014), (.106, .040), (.103, .040)], Mat("canvas", "#23304a", .8, wear=0), 20)


def cushions(k, c, at, size, puff=.018):
    k.pillow(at, size, c, .05, (7, 5, 3), puff)


@kind("patio_sofa", 6, {"yard": 2, "roof": 2, "balcony": 1}, "seating", scale=(1, 1), budget=7600, coarse=700)
def patio_sofa(k):
    """a sofa for outside: rope, wicker, a frame of steel, pallets somebody sanded; one has its cushions stacked for the rain"""
    n = k.n
    W, D = k.each([1.75, 1.6, 2.1, 1.3, 1.9, 1.7]), .78
    c = Mat("canvas", CUSHION[(n * 3 + 5) % 8], .9, wear=0, dirt=.25, fade=.15, scale=.8)
    if n == 3:      # pallets
        for z in (.0, .14):
            for i in range(6):
                k.box((0, -D / 2 + .06 + i * (D - .12) / 5, z + .125), (W, .095, .018), OAK.but(tint="#c2a274", rough=.85), .002)
            for x in (-W / 2 + .05, 0, W / 2 - .05):
                k.box((x, 0, z + .07), (.10, D, .09), OAK.but(tint="#a88a60", rough=.85), .003)
        with k.at(0, D / 2 - .02, .29, rx=-12):
            for i in range(5):
                k.box((-W / 2 + .08 + i * (W - .16) / 4, 0, .25), (.095, .018, .52), OAK.but(tint="#c2a274", rough=.85), .002)
        seat = .29
    else:
        fr = k.each([Mat("wood", "#94693f", .7, wear=.2, dirt=.35, var=.08), Mat("wicker", "#4a3c30", .8, wear=.1, dirt=.35), Mat("steel", "#2c2e30", .5, wear=.15, dirt=.3), None, Mat("wicker", "#a08a6a", .85, wear=.1, dirt=.35), Mat("wood_grey", "#8d8272", .9, wear=.1, dirt=.4)])
        seat = .30
        if n in (1, 4):
            k.box((0, .0, .16), (W, D, .28), fr, .03, (6, 3, 2)), k.box((0, D / 2 - .06, .47), (W, .12, .40), fr, .04, (6, 1, 3))
            for s in (-1, 1):
                k.box((s * (W / 2 - .06), -.03, .42), (.12, D - .06, .28), fr, .04, (1, 4, 2))
        else:
            for x in (-1, 1):
                for y in (-1, 1):
                    k.box((x * (W / 2 - .03), y * (D / 2 - .03), (.56 if y < 0 else .72) / 2), (.05, .05, .56 if y < 0 else .72), fr, .004)
                k.box((x * (W / 2 - .03), 0, .57), (.065, D, .03), fr, .004), k.box((x * (W / 2 - .03), 0, seat - .03), (.04, D - .06, .05), fr, .003)
            for y in (-1, 1):
                k.box((0, y * (D / 2 - .03), seat - .03), (W - .06, .04, .06), fr, .003)
            k.box((0, D / 2 - .03, .70), (W, .04, .06), fr, .004)
            for i in range(17 if not k.lod else 6):
                x = -W / 2 + .10 + i * (W - .20) / (16 if not k.lod else 5)
                k.tube([(x, D / 2 - .03, seat), (x, D / 2 - .03, .69)], .006, Mat("canvas", "#cfc6b0", .9, wear=0, dirt=.2) if n != 2 else fr, 5)
            for i in range(5):
                k.box((0, -D / 2 + .1 + i * (D - .2) / 4, seat - .02), (W - .10, .07, .016), fr, .002)
    m = 2 if W < 1.8 else 3
    w = (W - (.26 if n in (1, 4) else .14)) / m
    if n == 5:      # stood on edge under a sheet
        for i in range(m * 2):
            with k.at(-W * .18 + i * .17, .02, seat, ry=k.u(-3, 3) + 90):
                cushions(k, c, (-.30, 0, 0), (.58, .60, .14))
    else:
        for i in range(m):
            x = (i - (m - 1) / 2) * w
            cushions(k, c, (x, -.05, seat + .07), (w - .01, D - .14, .14))
            with k.at(x, D / 2 - .17, seat + .14, rx=-14):
                cushions(k, c, (0, 0, .20), (w - .02, .15, .40))
        for i in range(2):
            with k.at((-1, 1)[i] * W * .30, D * .10, seat + .16, rx=-24 + 4 * i, rz=(-1, 1)[i] * -18, ry=k.u(-8, 8)):
                cushions(k, Mat("canvas", CUSHION[(n * 5 + i * 3 + 1) % 8], .9, wear=0, dirt=.15, scale=.8), (0, 0, .19), (.40, .12, .38), .03)


@kind("patio_set", 6, {"yard": 3, "roof": 2}, "seating", scale=(1, 1), budget=8000, coarse=900)
def patio_set(k):
    """a table outside with four or six chairs, one pushed back; candles, a jug, nothing"""
    n = k.n
    round_ = n in (0, 3)
    W, D = k.each([1.1, 1.6, 1.9, 1.0, 1.5, 2.0]), k.each([1.1, .85, .95, 1.0, .8, .9])
    fr = k.each([Mat("paint", "#2f4a3c", .45, .2, wear=.4, dirt=.4), Mat("wood", "#a8794c", .75, wear=.25, dirt=.35, var=.08), Mat("steel", "#2c2e30", .5, wear=.2, dirt=.3), Mat("paint", "#e2dfd4", .45, .2, wear=.4, dirt=.4), Mat("steel", "#b9bcbd", .4, wear=.1, dirt=.3), GREY])
    h = .73
    if round_:
        k.lathe([(0, h), (W / 2, h), (W / 2 + .006, h + .012), (W / 2, h + .024), (0, h + .024)], fr, 32)
        for a in range(4):
            t = math.radians(45 + 90 * a)
            k.tube(spline([(.42 * math.cos(t), .42 * math.sin(t), 0), (.20 * math.cos(t), .20 * math.sin(t), .30), (.36 * math.cos(t), .36 * math.sin(t), h)], 6), .013, fr, 7)
        k.tube(circle(.20, 16, .30), .008, fr, 6, closed=True, up=(0, 0, 1))
    else:
        if n in (1, 5):
            for i in range(7):
                k.box((0, -D / 2 + .06 + i * (D - .12) / 6, h + .012), (W, (D - .12) / 6 - .006, .024), fr, .002)
        else:
            k.box((0, 0, h + .012), (W, D, .014 if n == 4 else .024), Mat("ceramic", "#3a4648", .08, wear=0, dirt=.2) if n == 4 else fr, .003)
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * (W / 2 - .07), y * (D / 2 - .07), h / 2), (.055, .055, h), fr, .003)
            k.box((x * (W / 2 - .07), 0, h - .05), (.03, D - .14, .07), fr, .002)
        for y in (-1, 1):
            k.box((0, y * (D / 2 - .07), h - .05), (W - .14, .03, .07), fr, .002)
    seats = [(math.cos(a) * (W / 2 + .30), math.sin(a) * (W / 2 + .30), math.degrees(a) + 90) for a in np.radians([20, 110, 200, 290])] if round_ else [((i - (m_ - 1) / 2) * W / m_, s * (D / 2 + .22), 0 if s > 0 else 180) for m_ in (2 if W < 1.8 else 3,) for i in range(m_) for s in (-1, 1)]
    cu = Mat("canvas", CUSHION[(n * 3 + 1) % 8], .9, wear=0, dirt=.25, fade=.2) if n % 2 == 0 else None
    for i, (x, y, a) in enumerate(seats):
        away = .28 if i == n % len(seats) else k.u(0, .06)
        d = np.array([x, y]) / math.hypot(x, y) if round_ else np.array([0, np.sign(y)])
        with k.at(x + d[0] * away, y + d[1] * away, 0, rz=a + k.u(-9, 9)):      # its back is at +y
            for s in (-1, 1):
                k.tube([(s * .21, -.19, 0), (s * .20, -.19, .44)], .013, fr, 6), k.tube([(s * .21, .21, 0), (s * .20, .19, .44), (s * .19, .25, .86)], .013, fr, 6)
            k.tube([(-.19, .25, .86), (.19, .25, .86)], .013, fr, 6)
            k.box((0, 0, .445), (.43, .42, .016), fr, .004)
            for j in range(4):
                k.box((-.13 + j * .087, .225, .66), (.030, .012, .40), fr, .001)
            if cu:
                k.pillow((0, -.005, .475), (.40, .39, .045), cu, .02, (4, 4, 2), .006)
    z = h + .025
    if n in (0, 2, 5):
        with k.at(.10, .06, z):
            bottle(k, "wine", k.each(["#22301c", "", "#2a3a1c", "", "", "#4a3018"]))
        for i in range(3):
            k.lathe([(0, 0), (.028, 0), (.028, .003), (.004, .008), (.004, .07), (.026, .09), (.034, .13), (.028, .165), (.027, .165), (.032, .13), (.024, .092), (0, .085)], Mat("ceramic", "#cfdcda", .05, wear=0, dirt=.02), 12, c=(-.18 + .16 * i, -.16 + .09 * i, z), detail=i > 1)
    elif n in (1, 3):
        k.lathe(fillet([(0, 0), (.09, 0), (.12, .04), (.13, .08), (.125, .08), (.115, .045), (0, .02)], .006), Mat("ceramic", "#3a6a7a", .2, wear=0, dirt=.05), 20, c=(0, 0, z))
        for i in range(6):
            a = i * 1.05
            k.lathe([(0, -.034), (.024, -.022), (.034, 0), (.024, .022), (0, .034)], Mat("plastic_grain", k.pick(["#e8c62a", "#d8762a", "#8aa83a"]), .5, wear=0, dirt=.05), 9, c=(.055 * math.cos(a) * (i > 0), .055 * math.sin(a) * (i > 0), z + .07 + (.03 if i == 0 else 0)), sharp=80)


@kind("deck_box", 4, {"yard": 2, "roof": 1, "balcony": 1}, "yard", scale=(1, 1), budget=3000, coarse=260)
def deck_box(k):
    """a chest for cushions and hoses"""
    n = k.n
    W, D, H = k.each([1.25, 1.1, 1.5, .85]), .58, .56
    m = k.each([Mat("plastic_grain", "#6a6258", .6, wear=.2, dirt=.4), Mat("wood", "#a8794c", .75, wear=.3, dirt=.4, var=.1), Mat("plastic_grain", "#3a3d40", .6, wear=.2, dirt=.4), Mat("wood_paint", "#7f9a94", .65, wear=.5, dirt=.4)])
    if n in (1, 3):
        for i in range(5):
            for s in (-1, 1):
                k.box((0, s * D / 2, .06 + i * .10), (W, .018, .094), m, .002)
                k.box((s * W / 2, 0, .06 + i * .10), (.018, D, .094), m, .002)
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * W / 2, y * D / 2, .27), (.05, .05, .54), m, .003)
    else:
        k.box((0, 0, H / 2 - .02), (W, D, H - .04), m, .015)
        for i in range(5):
            k.box((0, -D / 2 - .002, .06 + i * .095), (W - .06, .008, .082), m, .003)
        for s in (-1, 1):
            k.box((s * (W / 2 + .006), 0, .36), (.02, .16, .03), m, .006)
    with k.at(0, D / 2, H - .02, rx=0 if n != 1 else -3):
        k.box((0, -D / 2, .02), (W + .05, D + .05, .05), m.but(tint=m.tint * .9), .012)
    k.box((0, -D / 2 - .03, H - .05), (.05, .02, .07), CHROME if n != 2 else BLACK, .003)


@kind("barrel_sauna", 3, {}, "yard", scale=(1, 1), budget=7600, coarse=800)
def barrel_sauna(k):
    """a sauna like a barrel lying on two feet, a door with a pane in its front, a chimney; origin in its middle"""
    n = k.n
    L, R = k.each([2.4, 1.9, 2.1]), 1.0
    m = Mat("wood", k.each(["#a8703f", "#b98a58", "#7f5a3c"]), .7, wear=.2, dirt=.35, var=.12)
    zc = R + .16
    N = 36 if not k.lod else 14
    for i in range(N):
        a = (i + .5) / N * TAU
        with k.at(R * math.cos(a), 0, zc + R * math.sin(a), ry=-math.degrees(a)):
            k.box((0, 0, 0), (.042, L, TAU * R / N - .004), m, .004 if not k.lod else 0)
    for y in (-L / 2 + .10, L / 2 - .12):
        with k.at(0, y, zc, rx=90):
            k.prism(circle(R - .015, 30)[:, :2], -.02, .02, m.but(tint=m.tint * .95), 0, grain=1)
    for y in (-L / 2 + .3, 0, L / 2 - .3):
        k.tube([((R + .024) * math.cos(t), y, zc + (R + .024) * math.sin(t)) for t in np.linspace(0, TAU, 37)[:-1]], .012, Mat("steel", "#9a9c9d", .4, wear=.2, dirt=.4), 5, closed=True, flat=.4, up=(0, 1, 0))
    for y in (-L * .3, L * .3):
        with k.at(0, y, 0, rx=90):
            k.prism([(-.78, 0), (.78, 0), (.78, .36), (.45, .21), (0, .145), (-.45, .21), (-.78, .36)], -.06, .06, m.but(tint=m.tint * .7), .004)
    y = -L / 2 + .075
    k.box((0, y - .02, zc - .05), (.66, .04, 1.62), m.but(tint=m.tint * .85), .004), k.box((0, y - .045, zc - .05), (.58, .02, 1.54), Mat("ceramic", "#2a2622", .08, wear=0, dirt=.15), .002)
    k.tube([(.22, y - .06, zc - .22), (.22, y - .10, zc - .20), (.22, y - .10, zc + .16), (.22, y - .06, zc + .18)], .014, m, 7)
    k.tube([(.45, L * .28, zc + .85), (.45, L * .28, zc + 1.42)], .065, BLACK.but(dirt=.5), 14), k.lathe([(.12, 1.42), (.11, 1.47), (0, 1.53)], BLACK, 14, c=(.45, L * .28, zc))
    k.box((0, -L / 2 - .28, .07), (.95, .40, .14), GREY, .006)
    if n == 1:
        k.lathe(fillet([(0, 0), (.13, 0), (.15, .24), (.14, .24), (.125, .02), (0, .02)], .004), OAK, 18, c=(.72, -L / 2 - .15, 0)), k.tube([(.60, -L / 2 - .10, .20), (.90, -L / 2 - .22, .36)], .011, OAK, 6)


@kind("lattice_screen", 5, {"yard": 2, "roof": 1}, "fence", scale=(1, 1), budget=6500, coarse=520)
def lattice_screen(k):
    """a screen against the neighbours: slats, a lattice, bamboo, steel with a pattern cut into it, boxwood of plastic"""
    n = k.n
    W, H = k.each([1.8, 1.5, 1.7, 1.2, 1.6]), k.each([1.8, 1.7, 1.65, 1.8, 1.75])
    m = k.each([Mat("wood", "#94693f", .75, wear=.2, dirt=.4, var=.1), Mat("wood_paint", "#e2dfd4", .65, wear=.45, dirt=.4), Mat("straw", "#b59a5a", .6, wear=0, dirt=.3), Mat("rust", "#8a4a2c", .8, .4, wear=.2, dirt=.4), Mat("steel", "#2c2e30", .5, wear=.2, dirt=.3)])
    post = m if n in (0, 1) else IRON if n != 2 else GREY
    for s in (-1, 1):
        k.box((s * W / 2, 0, H / 2), (.07, .07, H), post, .004), k.box((s * W / 2, 0, .012), (.18, .34, .024), IRON, .003)
    if n == 0:
        for i in range(16):
            k.box((0, 0, .10 + i * (H - .16) / 15), (W - .06, .022, .078 if i % 3 else .045), m, .002)
    elif n == 1:
        c = 16
        for s in (-1, 1):
            for i in range(-c, c + 1):
                x0, x1 = i * .13 - H / 2, i * .13 + H / 2
                a, b = max(x0, -W / 2 + .03), min(x1, W / 2 - .03)
                if b - a > .06:
                    f = lambda x: .06 + (x - x0) * (H - .1) / H  # noqa: E731
                    k.beam((s * a, s * .005, f(a)), (s * b, s * .005, f(b)), .032, .008, m, (0, 1, 0), 0)
        for z in (.04, H - .02):
            k.box((0, 0, z), (W, .05, .06), m, .003)
    elif n == 2:
        r = np.random.default_rng(2)
        N = 52 if not k.lod else 16
        for i in range(N):
            x = -W / 2 + .05 + i * (W - .10) / (N - 1)
            k.tube([(x, r.uniform(-.006, .006), .03), (x + r.uniform(-.008, .008), r.uniform(-.006, .006), H - r.uniform(0, .07))], .0135 if not k.lod else .05, m.but(tint=m.tint * r.uniform(.7, 1.2)), 6)
        for z in (.3, .9, 1.45):
            k.tube([(-W / 2, -.018, z), (W / 2, -.018, z)], .003, IRON, 4), k.box((0, .024, z), (W, .02, .04), GREY, .002)
    elif n == 3:      # leaves cut out of a plate
        r = np.random.default_rng(5)
        holes = []
        for i in range(5):
            for j in range(8):
                x, z, a = -W / 2 + .16 + i * .22 + (.05 if j % 2 else -.02), .18 + j * .205, r.uniform(0, math.pi)
                t = np.linspace(0, TAU, 11)[:-1]
                p = np.column_stack([.085 * np.cos(t), .034 * np.sin(t) * (1 + .4 * np.cos(t))])
                holes.append(np.column_stack([x + p[:, 0] * math.cos(a) - p[:, 1] * math.sin(a), z + p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a)]))
        with k.at(rx=90):
            k.prism([(-W / 2 + .03, .05), (W / 2 - .03, .05), (W / 2 - .03, H - .02), (-W / 2 + .03, H - .02)], -.003, .003, m, 0, holes=holes)
    else:
        lf = Mat("leaf", "#3a6a30", .5, wear=0, dirt=.05)
        r = np.random.default_rng(6)
        k.box((0, 0, H / 2 + .02), (W - .08, .05, H - .08), Mat("soil", "#1f3018", .95, wear=0, dirt=0), 0)
        for i in range(620 if not k.lod else 120):
            s = 1 if r.random() < .5 else -1
            p = np.array([r.uniform(-W / 2 + .05, W / 2 - .05), s * r.uniform(.025, .055), r.uniform(.05, H - .02)])
            d = np.array([r.normal(0, .8), s * .7, r.normal(.2, .8)])
            z = (.05 if not k.lod else .12) * r.uniform(.7, 1.3)
            leaf(k, p, d / np.linalg.norm(d), z, z * .6, lf, tint=lf.tint * r.uniform(.6, 1.5), nv=2)


@kind("garden_statue", 8, {"yard": 2, "front_yard": 2, "tree_bed": 1}, "ornament", scale=(.92, 1.08), budget=6500, coarse=520)
def garden_statue(k):
    """cast stone and bronze among the plants: 0 one who sits and thinks nothing, 1 a heron, 2 a hare that stands, 3 a ball on a column, 4 a face as tall as a child, 5 an owl on a stump, 6 a whale's tail, 7 a tower of stones with a hole"""
    from recipes_fauna import P3, ball, flesh
    n, sd = k.n, k.seed % 991
    st = Mat("concrete", "#ffffff", .93, wear=0, dirt=.3, var=.05, scale=.7)
    c = lin(k.each(["#a8a294", "#5a5a48", "#9a9488", "#b3aa98", "#8f8d86", "#a09a8c", "#5f6a66", "#8a8880"]))
    J = []
    add = lambda a, b, r, s, f=None: J.append((P3(*a), P3(*b), r, s) + ((f,) if f else ()))  # noqa: E731

    def moss(V):
        q = vnoise(V, .12, sd, 3)
        up = np.clip((vnoise(V, .07, sd + 5, 2) - .52) * 5, 0, 1) * np.clip(1.2 - V[:, 2] * 1.6, 0, 1)
        return (c * (.62 + .7 * q)[:, None]) * (1 - .5 * up[:, None]) + lin("#5a6a34") * .5 * up[:, None]
    if n == 0:
        k.lathe(fillet([(0, 0), (.24, 0), (.26, .03), (.24, .07), (.20, .085), (0, .085)], .012), st, 30, tint=moss, sy=.8)
        add((0, .16), (0, .34), .125, .110, (1, 1.25)), add((0, .34), (0, .43), .115, .085, (1, 1.2)), add((0, .46), (0, .52), .046, .040), add((.05, .16), (.12, .15), .070, .055, (1, 1.7))
        for s in (-1, 1):
            add((0, .15, s * .08), (.12, .135, s * .19), .07, .055), add((.12, .13, s * .19), (.17, .125, s * -.02), .05, .036), add((0, .42, s * .12), (.03, .28, s * .16), .045, .036), add((.03, .28, s * .16), (.13, .20, s * .04), .034, .028)
        add((.10, .195), (.14, .195), .036, .034, (2, 1.5))
        flesh(k, J, st, moss, cell=.0178, melt=.018, seed=n)

        def parts(u, v):
            a, p = u * TAU, v * math.pi
            x, f, z = np.sin(p) * np.sin(a), np.sin(p) * np.cos(a), -np.cos(p)
            g = lambda cx, cz, w, h: np.exp(-(((np.abs(x) - cx) / w) ** 2 + ((z - cz) / h) ** 2)) * (f > 0)  # noqa: E731
            hair = np.clip((z - (.50 - 1.05 * (1 - f) / 2)) / .05, 0, 1)
            return a, p, x, f, z, g, hair

        def head(u, v):      # lids closed, a small smile, hair in curls and gathered on the crown
            a, p, x, f, z, g, hair = parts(u, v)
            d = .021 * np.exp(-((x / (.10 + .10 * np.clip(-z + .1, 0, .3))) ** 2 + ((z + .04) / .20) ** 2)) * (f > 0) - .009 * g(.34, .10, .20, .10) + .006 * g(.35, .03, .17, .055) + .005 * g(.36, .27, .26, .045)
            d = d + .008 * g(0, -.38, .19, .045) + .008 * g(0, -.50, .15, .05) - .003 * g(0, -.44, .26, .015) + .007 * g(0, -.76, .22, .13)
            d = d + hair * (.006 + .0035 * np.sin(a * 15) * np.sin(p * 21)) + .030 * np.exp(-((1 - z) / .15) ** 2.2)
            return np.column_stack([x * (.064 + d), -.006 - f * (.074 + d), .588 + z * (.086 + d)])

        def skin(u, v):
            a, p, x, f, z, g, hair = parts(u, v)
            return moss(head(u, v)) * (1 - .55 * np.exp(-((z + .015) / .022) ** 2) * (np.abs(np.abs(x) - .35) < .19) * (f > 0) - .25 * hair - .35 * np.exp(-((z + .44) / .02) ** 2) * (np.abs(x) < .22) * (f > 0))[:, None]
        k.grid(head, 44, 34, st, closed_u=True, solid=True, sharp=120, tint=skin)
        for s in (-1, 1):
            ball(k, P3(-.004, .572, s * .068), .017, st.but(tint=c * .9), 9, sy=.62, sz=2.3)
    elif n == 1:
        br = Mat("steel", "#ffffff", .5, wear=.1, dirt=.4)
        add((.06, .62), (-.16, .56), .085, .06), add((-.16, .56), (-.34, .46), .055, .015)
        N = spline([(.10, .66, 0), (.18, .76, 0), (.10, .90, 0), (.13, 1.03, 0)], 4)
        rr = np.interp(np.linspace(0, 1, len(N)), [0, .3, 1], [.055, .026, .022])
        for a, b, r, s in zip(N, N[1:], rr, rr[1:]):
            add(a, b, r, s)
        add((.13, 1.04), (.18, 1.045), .030, .022), add((.18, 1.045), (.36, 1.02), .013, .003), add((.10, 1.065), (-.06, 1.09), .008, .003)
        flesh(k, J, br, lambda V: c * (.5 + .7 * vnoise(V, .05, sd, 2))[:, None] + lin("#3f7a6a") * np.clip((vnoise(V, .09, sd + 3) - .55) * 3, 0, .6)[:, None], cell=.0112, melt=.018, seed=n)
        for s in (-1, 1):
            k.tube([P3(-.02, .56, s * .025), P3(-.05, .30, s * .03), P3(.0, .05, s * .035)], .008, IRON, 6), k.tube([P3(-.05, .06, s * .035), P3(.10, .05, s * .05)], .006, IRON, 5)
        k.lathe(fillet([(0, 0), (.16, 0), (.17, .03), (.13, .055), (0, .06)], .01), Mat("concrete", "#8f8d86", .95), 16, sy=.8)
    elif n == 2:
        add((-.05, .12), (0, .32), .105, .075), add((0, .32), (.02, .44), .07, .048), add((.03, .50), (.065, .50), .055, .040), add((.08, .485), (.105, .478), .028, .022)
        for s in (-1, 1):
            add((-.05, .10, s * .07), (.05, .09, s * .085), .070, .042), add((-.03, .025, s * .075), (.11, .022, s * .07), .026, .022), add((.02, .36, s * .06), (.07, .26, s * .05), .026, .018), add((.02, .55, s * .025), (-.02, .70, s * .045), .020, .024, (1, 1.8)), add((-.02, .70, s * .045), (-.03, .76, s * .05), .022, .008, (1, 1.8))
        flesh(k, J, st, moss, cell=.0128, melt=.012, floor=0, seed=n)
    elif n == 3:
        k.box((0, 0, .05), (.30, .30, .10), st, .008), k.lathe(fillet([(0, .10), (.12, .10), (.115, .14), (.085, .17), (.075, .55), (.095, .60), (.12, .62), (.12, .66), (0, .66)], .008), st, 24, tint=moss)
        k.lathe([(.13 * math.cos(u), .79 + .13 * math.sin(u)) for u in np.linspace(-math.pi / 2, math.pi / 2, 13)], st, 26, sharp=180, tint=moss)
    elif n == 4:      # an oval face with closed eyes, hollow behind
        def face(u, v):
            x, z = (u - .5) * 2, v * 2 - 1
            w = .235 * np.sqrt(np.clip(1.0 - np.abs(z) ** 2.4, .0, 1)) * (1 - .12 * np.clip(-z, 0, 1))
            d = .17 * np.sqrt(np.clip(1.02 - x ** 2 * .96, 0, 1)) * np.sqrt(np.clip(1.02 - z ** 2 * .85, 0, 1))
            g = lambda cx, cz, a, b, h: h * np.exp(-(((x * w / .235 - cx) / a) ** 2 + ((z - cz) / b) ** 2))  # noqa: E731
            d = d + g(0, -.02, .11, .26, .045) + g(0, -.17, .15, .08, .035) + g(-.36, .14, .22, .06, .016) + g(.36, .14, .22, .06, .016) - g(-.36, .16, .30, .12, .030) - g(.36, .16, .30, .12, .030) + g(-.36, .30, .30, .05, .014) + g(.36, .30, .30, .05, .014)
            d = d + g(0, -.42, .26, .045, .022) + g(0, -.52, .20, .05, .022) - g(0, -.465, .30, .018, .014) + g(0, -.78, .22, .12, .02)
            return np.column_stack([x * w, -d, .44 + z * .42])
        k.grid(face, 34, 44, st, thick=.022, tint=lambda u, v: moss(face(u, v)))
        k.box((0, -.02, .02), (.30, .22, .05), st, .01)
    elif n == 5:
        k.lathe(fillet([(0, 0), (.15, 0), (.13, .06), (.12, .22), (.13, .26), (0, .26)], .01), Mat("concrete", "#7a6e60", .95, dirt=.5), 16)
        add((0, .37), (0, .50), .115, .100, (1, 1.05)), add((.01, .60), (.01, .62), .092, .088)
        for s in (-1, 1):
            add((0, .68, s * .055), (0, .725, s * .07), .022, .006), add((-.02, .48, s * .09), (-.04, .33, s * .085), .050, .02), add((.06, .285, s * .04), (.10, .275, s * .045), .022, .018)
        flesh(k, J, st, lambda V: moss(V) * (.75 + .5 * (np.sin(V[:, 2] * 210 + 2 * np.sin(V[:, 0] * 160)) > 0) * (V[:, 2] < .58))[:, None], cell=.0112, melt=.012, seed=n)
        for s in (-1, 1):
            with k.at(s * .038, -.090, .625, rx=90, rz=0):
                k.lathe([(.030, 0), (.030, .008), (.020, .012), (.014, .008), (0, .010)], st, 14, tint=lambda V: np.where(np.hypot(V[:, :1], V[:, 1:2]) < .016, lin("#1b1b1a"), c * 1.1))
        k.lathe([(0, -.022), (.010, 0), (0, .012)], st, 7, c=(0, -.105, .60), tint=lambda V: np.repeat(c[None] * .5, len(V), 0))
    elif n == 6:
        def tail(u, v, s):      # half of the fluke
            x = v
            return np.column_stack([s * (-.02 + .45 * x ** .9), -(.055 * (1 - x) + .02) * np.sin(u * TAU) * .6 - .03 * x, .62 + .20 * x ** .8 - .05 * np.sin(x * 3) + (.11 * (1 - x ** 2) + .008) * np.cos(u * TAU)])
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: tail(u, v, s), 14, 12, st, closed_u=True, solid=True, sharp=80, tint=lambda u, v, s=s: moss(tail(u, v, s)))
        k.lathe([(.0, 0), (.17, .0), (.15, .10), (.095, .30), (.060, .52), (.055, .66), (0, .70)], st, 22, tint=moss, sy=.62)
    else:
        z = 0
        for i, (a, h) in enumerate(((.34, .16), (.28, .13), (.30, .17), (.20, .11), (.16, .12), (.10, .07))):
            def stone(u, v, a=a, h=h, i=i):
                t, p = u * TAU, v * math.pi
                d = np.column_stack([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), -np.cos(p)])
                return d * (.9 + .25 * vnoise(d, .8, sd + i, 2))[:, None] * [a / 2, a / 2 * (.75 + .1 * (i % 3)), h / 2]
            with k.at(.012 * (-1) ** i, .008 * (i % 3), z + h * .47, rz=i * 50, ry=(-1) ** i * 3):
                k.grid(stone, 18, 11, st, closed_u=True, solid=True, sharp=100, tint=lambda u, v, i=i: (lin(("#8a8880", "#6f7476", "#a39a88", "#7a6a5c", "#b0aca2", "#5f6466")[i]) * (.7 + .5 * vnoise(np.column_stack([u * 3, v * 3, 0 * u]), .4, i, 2)[:, None])))
            z += h * .90


@kind("cornhole", 4, {"yard": 1, "park": 1}, "sport", scale=(1, 1), budget=3600, coarse=320)
def cornhole(k):
    """a board with a hole and the bags that missed it"""
    n = k.n
    W, L = .61, 1.22
    c = k.each(["#1f4a7a", "#8a2a24", "#2f6a4a", "#d9a23a"])
    al = math.degrees(math.asin(.24 / L))
    with k.at(0, -L / 2, .075, rx=al):
        t = np.linspace(0, TAU, 17)[:-1]
        k.prism([(-W / 2, 0), (W / 2, 0), (W / 2, L), (-W / 2, L)], 0, .016, Mat("wood_paint", c, .5, wear=.4, dirt=.3), 0, holes=[np.column_stack([.076 * np.cos(t), L - .23 + .076 * np.sin(t)])])
        k.prism([(-W / 2 + .04, .08), (W / 2 - .04, .08), (0, L - .38)], .0162, .0168, Mat("paint", "#efe9d8", .5, wear=.4, dirt=.3), 0)
        for s in (-1, 1):
            k.box((s * (W / 2 - .01), L / 2, -.035), (.02, L, .07), OAK, .002)
        k.box((0, .01, -.035), (W, .02, .07), OAK, .002)
        if n % 2 == 0:
            for i in range(2):
                with k.at(k.u(-.18, .18), k.u(.35, .9), .034, rz=k.u(0, 90)):
                    k.pillow((0, 0, 0), (.15, .15, .035), Mat("canvas", ("#c8402c", "#e8e2d4")[i], .9, wear=0, dirt=.2), .015, (4, 4, 2), .008)
    for s in (-1, 1):
        k.box((s * (W / 2 - .04), L / 2 - .12, .15), (.03, .04, .30), OAK, .002)
    for i in range(3):
        with k.at(k.u(-.6, .6), L / 2 + k.u(.15, .7) if i else -.9, .019, rz=k.u(0, 90)):
            k.pillow((0, 0, 0), (.15, .15, .035), Mat("canvas", ("#c8402c", "#e8e2d4")[i % 2], .9, wear=0, dirt=.2), .015, (4, 4, 2), .008)


@kind("paddling_pool", 4, {"yard": 2}, "children", scale=(.95, 1.05), budget=5200, coarse=460)
def paddling_pool(k):
    """rings of air or a shell of hard plastic, some water in it, a duck, a hose hung over the rim"""
    n = k.n
    R = k.each([.75, .70, .90, .62])
    cols = k.each([("#3f9ad0", "#f0e04a", "#e8506a"), ("#4aa8d8",) * 3, ("#e6eef0", "#7ac0e0", "#e6eef0"), ("#e87a3a", "#f3e6c8", "#4ab0a0")])
    if n == 1:      # hard, with a rim like petals
        def shell(u, v):
            a = u * TAU
            q = R * (1 + .045 * np.cos(a * 9)) * np.interp(v, [0, .45, .5, .62, .9, 1], [.02, .80, .86, .92, .97, 1.06])
            return np.column_stack([q * np.cos(a), q * np.sin(a), np.interp(v, [0, .45, .5, .62, .9, 1], [.012, .012, .03, .16, .27, .265])])
        k.grid(shell, 54, 10, Mat("plastic", cols[0], .35, wear=.2, dirt=.3, fade=.25), thick=.005, closed_u=True)
        top = .13
    else:
        r = .075
        for i in range(3):
            k.tube(circle(R, 34 if not k.lod else 16, r * (1 + 1.75 * i)), r, Mat("plastic", cols[i], .25, wear=0, dirt=.2, fade=.2), 10, closed=True, up=(0, 0, 1), simplify=False)
        k.lathe([(0, .006), (R, .006), (R, .012), (0, .012)], Mat("plastic", cols[1], .4, wear=0, dirt=.2), 30)
        top = .20
    if n != 3:
        k.lathe([(0, top), (R * (.90 if n != 1 else .88), top)], Mat("ceramic", "#7fb8c4", .03, wear=0, dirt=.05).but(fixed=True), 34, sharp=20)
        for i in range(3):      # what floats in it
            with k.at(k.u(-.35, .35), k.u(-.35, .35), top, rz=k.u(0, 360)):
                if i == 0:
                    k.lathe([(0, -.015), (.05, -.01), (.058, .015), (.035, .04), (0, .045)], Mat("plastic", "#f0c22a", .35, wear=0, dirt=.1), 12, sy=.75, sharp=90), k.lathe([(0, -.03), (.03, -.01), (.028, .015), (0, .028)], Mat("plastic", "#f0c22a", .35, wear=0, dirt=.1), 10, c=(.035, 0, .065), sharp=90), k.box((.070, 0, .062), (.022, .016, .006), Mat("plastic", "#e8641b", .35, wear=0), .002)
                else:
                    k.lathe([(0, 0), (.035, 0), (.05, .07), (.046, .07), (.032, .008), (0, .008)], Mat("plastic", k.pick(["#d8402c", "#3f8a4a", "#8a5ab0"]), .4, wear=.1), 12)
    G = Mat("rubber", "#3f7a3a", .5, wear=.1, dirt=.3)
    k.tube(spline([(R * .55, 0, top + .06), (R * .92, .02, .32), (R * 1.13, .05, .22), (R * 1.25, .12, .02), (R * 1.35, .45, .012), (R * .9, .95, .012), (R * .2, 1.05, .012)], 7), .010, G, 7)


@kind("bar_cart", 4, {"yard": 1, "roof": .6, "balcony": 1}, "seating", scale=(1, 1), budget=6500, coarse=520)
def bar_cart(k):
    """a trolley with bottles, glasses and a bucket of ice"""
    n = k.n
    W, D, H = .72, .40, .80
    fr = k.each([Mat("steel", "#c09a50", .3, wear=.1, dirt=.2), OAK, Mat("steel", "#2c2e30", .5, wear=.1, dirt=.2), Mat("paint", "#c8402c", .4, wear=.2, dirt=.25)])
    for x in (-1, 1):
        for y in (-1, 1):
            k.tube([(x * W / 2, y * D / 2, .06), (x * W / 2, y * D / 2, H)], .010, fr, 7)
            with k.at(x * W / 2, y * D / 2, .04, rz=k.u(0, 90)):
                k.tube([(-.01, 0, 0), (.01, 0, 0)], .038, BLACK, 12)
        k.tube([(x * W / 2, -D / 2, H), (x * W / 2, D / 2, H)], .010, fr, 7)
    k.tube([(W / 2, -D / 2 + .02, H), (W / 2 + .09, -D / 2 + .03, H + .03), (W / 2 + .09, D / 2 - .03, H + .03), (W / 2, D / 2 - .02, H)], .010, fr, 7)
    for z in (.22, H - .06):
        k.box((0, 0, z), (W, D, .014), Mat("ceramic", "#3a4648", .06, wear=0, dirt=.1) if n in (0, 2) else fr, .002)
        for y in (-1, 1):
            k.tube([(-W / 2, y * D / 2, z + .06), (W / 2, y * D / 2, z + .06)], .005, fr, 5)
    for i in range(6):
        with k.at(-W * .38 + i * .085 + k.u(-.01, .01), k.u(-.08, .10), (H - .052) if i < 4 else .228):
            bottle(k, k.pick(["wine", "wine", "beer"]), k.pick(["#22301c", "#3f4a2c", "#6a3a1c", "#7a4a1a", "#1c2a3a"]))
    k.lathe(fillet([(0, 0), (.075, 0), (.10, .15), (.104, .15), (.10, .16), (.092, .15), (.07, .01), (0, .01)], .004), CHROME, 20, c=(W * .30, 0, H - .052))
    for i in range(6):
        with k.at(W * .30 + k.u(-.05, .05), k.u(-.05, .05), H + .07 + k.u(0, .02), rx=k.u(0, 90), rz=k.u(0, 90)):
            k.box((0, 0, 0), (.028, .028, .028), Mat("ceramic", "#d6e4e6", .06, wear=0, dirt=0), .004)
    for i in range(4):
        k.lathe([(0, 0), (.032, 0), (.036, .09), (.034, .09), (.030, .006), (0, .006)], Mat("ceramic", "#cfdcda", .05, wear=0, dirt=.02), 12, c=(-W * .2 + .085 * i, -.05 + .07 * (i % 2), .229))
