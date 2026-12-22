"""For gardens, for a day in the park, and for the kerb: swings under a canopy, trees of bottles, tubs full of flowers, castles of air, stages, what a removal leaves in the street."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import blade, bottle, bulge, caster, lump
from recipes_escape import drape
from recipes_flora import blooms, unit
from recipes_goods import words
from recipes_hawk import glaze, hoop, lamp_, small_wheel, warped
from recipes_plants import _planting
from recipes_walk import BLACK
from recipes_works import CHROME, GALV, STEEL

INOX = Mat("steel", "#c6c9ca", .32, wear=.15, dirt=.35)
SOIL = Mat("soil", "#4a3626", .98, wear=0, dirt=0)


def flowers(k, c, r, z, tints, n=70, h=.16, green="#6f8f4a", seed=1, up=.6):
    """a low heap of leaves with flowers above them, filling a round tub of radius r (or an oval: r = (a, b))"""
    a, b = r if hasattr(r, "__len__") else (r, r)
    g = np.random.default_rng((k.seed, seed))
    m = int(n * 2.4) if not k.lod else n // 3
    q, t = np.sqrt(g.random(m)), g.uniform(0, TAU, m)
    P = np.column_stack([c[0] + a * q * np.cos(t), c[1] + b * q * np.sin(t), z + h * (1 - q ** 2) * g.uniform(.2, .9, m)])
    D = unit(np.column_stack([np.cos(t) * q, np.sin(t) * q, up + g.uniform(0, .6, m)]) + g.normal(0, .3, (m, 3)))
    L = g.uniform(.05, .095, m) * (1 if not k.lod else 2.1)
    S = unit(np.cross(D, g.normal(0, 1, (m, 3))))
    V = np.stack([P, P + D * (L * .5)[:, None] + S * (L * .24)[:, None], P + D * L[:, None] - [0, 0, .01], P + D * (L * .5)[:, None] - S * (L * .24)[:, None]], 1)
    C = lin(green) * g.uniform(.45, 1.15, (m, 1)) * g.uniform(.92, 1.08, (m, 3))
    with k.rounded(lambda V: np.column_stack([V[:, 0] - c[0], V[:, 1] - c[1], 0 * V[:, 0] + .5]), .5):
        k.add(V.reshape(-1, 3), np.arange(m * 4).reshape(-1, 4), Mat("leaf", "#ffffff", .7, wear=0, dirt=0), np.tile([[.5, .02], [.05, .5], [.5, .98], [.95, .5]], (m, 1)), tint=np.repeat(C, 4, 0), sharp=80)
    f = n if not k.lod else n // 2
    q, t = np.sqrt(g.random(f)), g.uniform(0, TAU, f)
    N = np.column_stack([np.cos(t) * q * .8, np.sin(t) * q * .8 - .15, .8 + 0 * q]) + g.normal(0, .2, (f, 3))
    blooms(k, np.column_stack([c[0] + a * q * np.cos(t), c[1] + b * q * np.sin(t), z + h * (1.05 - .7 * q ** 2) + g.uniform(-.01, .03, f)]), N, .020, 5, tints, cup=.2, wide=.9, seed=seed + 5, share=.5, eye="#e8c83a", eye_r=.25)


@kind("swing_seat", 3, {"yard": 3}, "seating", scale=(1, 1), budget=8000, coarse=1200)
def swing_seat(k):
    """a seat for two or three that hangs in a frame, with a roof of cloth and cushions"""
    n = k.n
    W, m = k.each([1.75, 1.45, 1.90]), k.each([Mat("paint", "#3a3c3e", .5, wear=.5, dirt=.3), Mat("wood", "#a07040", .75, wear=.3, dirt=.4), Mat("paint", "#e8e4d8", .5, wear=.6, dirt=.4)])
    cl = k.each(["#8a9a6a", "#c86a4a", "#3a5f8a"])
    H = 1.62
    for s in (-1, 1):
        for t in (-1, 1):
            if n == 1:
                k.beam((s * W / 2, t * .52, 0), (s * W / 2, t * .05, H), .07, .045, m, (1, 0, 0))
            else:
                k.tube(spline([(s * W / 2, t * .55, .02), (s * W / 2, t * .30, .9), (s * W / 2, t * .06, H)], 5), .024, m, 9)
        if n == 1:
            k.beam((s * W / 2, -.34, .62), (s * W / 2, .34, .62), .06, .03, m, (1, 0, 0))
        else:
            k.tube([(s * W / 2, -.60, .025), (s * W / 2, .60, .025)], .024, m, 9)
    (k.beam if n == 1 else lambda a, b, w, t, m: k.tube([a, b], .026, m, 9))((-W / 2 - .05, 0, H), (W / 2 + .05, 0, H), .08, .05, m)
    # the seat, a little back from the middle
    w = W - .28
    with k.at(0, .03, 0):
        for s in (-1, 1):
            for y in (-.24, .20):
                k.tube([(s * w / 2, y, .62 if y > 0 else .47), (s * w / 2 * 1.01, 0, H - .02)], .0035, CHROME, 5)
            k.tube(spline([(s * w / 2, -.26, .44), (s * w / 2, -.26, .64), (s * w / 2, .15, .66), (s * w / 2, .30, .95)], 5), .013, m, 7)
        for i in range(7):
            k.box((0, -.24 + .075 * i, .43 - .012 * math.sin(i / 6 * math.pi)), (w, .055, .02), m, .002, grain=0)
        with k.at(0, .24, .46, rx=-14):
            for i in range(6):
                k.box((0, 0, .06 + .082 * i), (w, .018, .058), m, .002, grain=0)
        seats = 2 if W < 1.6 else 3
        for i in range(seats):
            x = (i - (seats - 1) / 2) * (w - .02) / seats
            c = Mat("canvas", cl, .95, wear=0, dirt=.25)
            k.pillow((x, -.02, .49), ((w - .04) / seats, .47, .085), c, .035, (5, 5, 2), puff=.018)
            with k.at(x, .185, .50, rx=-14):
                k.pillow((0, 0, .24), ((w - .04) / seats, .085, .44), c, .035, (5, 2, 5), puff=.018)
        for i, (x, c2, r) in enumerate(((-w * .36, "#ece2c8", 24), (w * .34, "#e0a83a", -18))):
            with k.at(x, .06, .66, rx=-24, ry=r):
                k.pillow((0, 0, 0), (.36, .11, .36), Mat("canvas", c2, .95, wear=0, dirt=.15), .05, (4, 2, 4), puff=.02)
    a = 14                                                                                 # the roof
    with k.at(0, 0, H + .16, rx=k.each([4, 0, 6])):
        R = Mat("canvas", cl, .92, wear=0, dirt=.4)
        for s in (-1, 1):
            k.tube(spline([(s * (W / 2 + .02), 0, -.16), (s * (W / 2 + .02), 0, .05)], 2), .014, m, 7), k.tube([(s * (W / 2 + .02), -.62, -.05), (s * (W / 2 + .02), 0, .06), (s * (W / 2 + .02), .62, -.05)], .011, m, 6)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .16), (v - .5) * 1.34, .075 - .13 * np.abs(2 * v - 1) ** 1.6 - .022 * np.sin(u * math.pi) * np.sin(v * math.pi)]), a, 10, R, thick=.003)
        for s in (-1, 1):
            k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .16), 0 * u + s * .67, -.055 - v * (.09 + .025 * np.abs(np.sin(u * 9 * math.pi)))]), 54 if not k.lod else 9, 1, R, thick=.002)


@kind("bottle_tree", 3, {"front_yard": .8, "yard": 1.5}, "garden", scale=(.92, 1.1), budget=7600, coarse=900)
def bottle_tree(k):
    """a post with rods, a bottle put over the end of each: all blue, all colours, green and brown from the bar round the corner"""
    n = k.n
    g = np.random.default_rng(k.seed)
    H, m = k.each([(1.75, 26), (1.55, 22), (1.35, 18)])
    post = Mat("rust", "#6a4632", .85, wear=.2, dirt=.3) if n != 1 else Mat("wood_grey", "#8a7a66", .9, wear=.3, dirt=.4)
    k.tube([(0, 0, 0), (.01, 0, H * .5), (0, 0, H)], [.028, .024, .016] if n != 1 else [.05, .045, .034], post, 9)
    cols = k.each([["#1c3f9a", "#24509e", "#16307a"], ["#1c3f9a", "#2f7a3a", "#8a4a1c", "#b8322c", "#d8a02c", "#5a3a7a", "#c8dcd8"], ["#3a5a24", "#5a3a18", "#2a4a2a", "#7a5a24", "#a8c0a0"]])
    for i in range(m if not k.lod else m // 2 + 2):
        a, t = i * 2.39996, (i + .5) / (m if not k.lod else m // 2 + 2)
        z, L = H * (.28 + .70 * t), .38 * (1 - .55 * t)
        o = np.array([math.cos(a), math.sin(a), 0])
        rise = .55 + .5 * t
        p, e = np.array([0, 0, z]), np.array([*(o[:2] * L), z + L * rise])
        k.tube(spline([p, (p + e) / 2 + [0, 0, -.03], e], 3), .0045, post, 5)
        d = unit(np.array([[o[0], o[1], rise + .35]]))[0]
        x = unit(np.cross([[0, 0, 1.0]], [d]))[0]
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(d, x), d, e - d * .05        # the neck over the rod
        P = [(.0135, 0), (.0150, .012), (.0140, .05), (.0150, .085), (.034, .130), (.037, .150), (.037, .285), (.030, .298), (0, .294)]
        with k.frame(M):
            k.lathe(P if not k.lod else P[::2] + [P[-1]], glaze(g.choice(cols), .04), 13 if not k.lod else 6)


@kind("insect_hotel", 3, {"yard": 1.5, "front_yard": .6, "park": .15}, "garden", scale=(.95, 1.08), budget=7800, coarse=800)
def insect_hotel(k):
    """a little house of old boards for wild bees: canes, drilled logs, cones, bark and straw in its rooms, on a post or legs"""
    n = k.n
    W, D, H, z0 = k.each([(.52, .16, .62, .85), (.80, .20, .72, .32), (.38, .15, .46, 1.05)])
    w = Mat("wood_grey", k.each(["#9a8262", "#7f6a52", "#a88e6a"]), .92, wear=.3, dirt=.4)
    g = np.random.default_rng(k.seed)
    if n == 1:
        for s in (-1, 1):
            for t in (-1, 1):
                k.box((s * (W / 2 - .04), t * (D / 2 - .03), z0 / 2), (.05, .05, z0), w, .003, grain=2)
    else:
        k.box((0, D / 2 + .03, (z0 + H * .6) / 2), (.07, .05, z0 + H * .6), w, .004, grain=2)
    t = .018
    k.box((0, D / 2 - t / 2, z0 + H / 2), (W, t, H), w, .001, grain=2)
    for s in (-1, 1):
        k.box((s * (W / 2 - t / 2), 0, z0 + H / 2), (t, D, H), w, .002, grain=2)
    rows = k.each([3, 3, 2])
    for i in range(rows + 1):
        k.box((0, 0, z0 + H * i / rows), (W, D, t), w, .002, grain=0)
    rooms = [(r, c, k.each([2, 3, 2])) for r in range(rows) for c in range(k.each([2, 3, 2]))]
    for q, (r, c, nc) in enumerate(rooms):
        cw, ch = (W - t) / nc, H / rows
        x0, z1 = -W / 2 + t / 2 + cw * (c + .5), z0 + ch * (r + .5)
        if c:
            k.box((x0 - cw / 2, 0, z1), (t * .7, D - .01, ch - t), w, .001, grain=2)
        what = ("canes", "log", "cones", "straw", "log", "canes", "bark", "canes", "bricks")[(q * 2 + n) % 9]
        a, b = cw - t * 1.4, ch - t * 1.4
        if what == "canes":
            rr = (.0085, .0150, .0085)[n] if not k.lod else .019
            for i in range(int(a / (2.1 * rr))):
                for j in range(int(b / (2.0 * rr))):
                    p = (x0 - a / 2 + rr * (1.1 + 2.1 * i), z1 - b / 2 + rr * (1 + 2 * j))
                    with k.at(p[0], -D / 2 + .012 + g.uniform(-.006, .012), p[1], rx=90):
                        k.lathe([(rr * .55, -.03), (rr * .55, 0), (rr * .98, 0), (rr * .98, -.05)], Mat("wood", g.choice(["#c8a868", "#b8965a", "#d8bc80"]), .8, wear=0, dirt=.2), 6)
            k.box((x0, 0, z1), (a, D * .5, b), Mat("wood_grey", "#2a2018", .95, wear=0), .001)
        elif what == "log" or what == "bricks":
            c = "#a07a50" if what == "log" else "#a8583a"
            k.box((x0, .005, z1), (a, D - .03, b), Mat("wood" if what == "log" else "terracotta", c, .9, wear=.1, dirt=.3), .004)
            for i in range(int(a / .028) if not k.lod and n != 1 else int(a / .04) if not k.lod else 0):
                for j in range(int(b / .028)):
                    with k.at(x0 - a / 2 + .016 + .028 * i + g.normal(0, .002), -D / 2 + .0145, z1 - b / 2 + .016 + .028 * j + g.normal(0, .002), rx=90):
                        k.lathe([(0, .0006), (g.uniform(.003, .006), .0004)], Mat("paper", "#1c140e", .95, wear=0, dirt=0), 7)
        elif what == "cones":
            for i in range(9 if not k.lod else 4):
                with k.at(x0 + g.uniform(-.38, .38) * a, -D / 2 + .035 + g.uniform(0, .02), z1 + g.uniform(-.36, .36) * b, g.uniform(0, 180), g.uniform(0, 180)):
                    k.lathe([(0, -.03), (.016, -.022), (.021, -.008), (.016, .012), (.007, .026), (0, .03)], Mat("wood", "#7a5636", .95, wear=.3, dirt=.3, var=.4, scale=.08), 9 if not k.lod else 5)
            k.box((x0, .02, z1), (a, D * .5, b), Mat("wood_grey", "#2a2018", .95, wear=0), .001)
        else:
            for i in range(60 if not k.lod else 14):
                p = np.array([x0 + g.uniform(-.48, .48) * a, -D / 2 + .018 + g.uniform(0, .02), z1 + g.uniform(-.46, .46) * b])
                d = g.normal(0, 1, 3) * [1, .3, .5 if what == "straw" else .15]
                d = d / np.linalg.norm(d) * g.uniform(.02, .05)
                q0, q1 = p - d, p + d
                q0[0], q1[0] = np.clip([q0[0], q1[0]], x0 - a / 2, x0 + a / 2)
                q0[2], q1[2] = np.clip([q0[2], q1[2]], z1 - b / 2, z1 + b / 2)
                k.tube([q0, q1], .0016 if what == "straw" else .005, Mat("wood", "#d8b868" if what == "straw" else "#6a4c34", .95, wear=0, dirt=.1), 3)
            k.box((x0, .02, z1), (a, D * .5, b), Mat("wood_grey", "#5a4426" if what == "straw" else "#2a2018", .95, wear=0), .001)
    for s in (-1, 1):                                                                      # the roof
        with k.at(0, -.01, z0 + H + .17, ry=s * 27):
            L = (W / 2 + .06) / math.cos(math.radians(27))
            k.box((s * L / 2, 0, -.005), (L, D + .08, .016), w.but(tint=w.tint * .8), .002, grain=0), k.box((s * L / 2, 0, .006), (L + .01, D + .09, .006), Mat("rubber" if n != 2 else "galv", "#3a3c3a" if n != 2 else "#8a8c88", .9, wear=.1, dirt=.4), .001)
    with k.at(0, D / 2 - .03, z0 + H, rx=90):
        k.prism([(-W / 2, 0), (W / 2, 0), (0, .16)], -.008, .008, w, .001)


@kind("bath_planter", 3, {"yard": 1.5, "front_yard": .7}, "plants", scale=(.96, 1.04), budget=8200, coarse=1200)
def bath_planter(k):
    """an old bath full of flowers: white on lion's feet, one painted by its owner, one without feet let into the soil"""
    n = k.n
    c = k.each(["#ece8dc", "#3a8a9a", "#d8d4c4"])
    L, B, H, z0 = 1.52, .70, .46, k.each([.13, .13, -.06])
    m, inn = Mat("ceramic", c, .22, wear=.5, dirt=.5), Mat("ceramic", "#ece8dc", .2, wear=.3, dirt=.6)

    def shell_(q, z, t=36 if not k.lod else 16):
        a = np.arange(t) / t * TAU
        r = 1 / (np.abs(np.cos(a)) ** 3.2 + np.abs(np.sin(a)) ** 3.2) ** (1 / 3.2)
        return np.column_stack([r * np.cos(a) * L / 2 * q[0] + q[2], r * np.sin(a) * B / 2 * q[1], np.full(t, z) + (.10 * np.clip(-np.cos(a) - .2, 0, 1) ** 1.5 if q[3] else 0)])
    R = [shell_((.60, .45, .02, 0), z0), shell_((.78, .72, .01, 0), z0 + .04), shell_((.90, .88, 0, 0), z0 + .20), shell_((.965, .95, 0, 1), z0 + H - .02), shell_((1.0, 1.0, 0, 1), z0 + H), shell_((1.0, 1.0, 0, 1), z0 + H + .025), shell_((.95, .92, 0, 1), z0 + H + .02), shell_((.90, .86, 0, 0), z0 + H - .12)]
    k.loft(R, m, caps=(True, False))
    k.parts[-1]["firm"] = True                                                             # with 16 corners it is coarse enough
    k.add(shell_((.91, .87, 0, 0), z0 + H - .07), [list(range(36 if not k.lod else 16))], SOIL)
    if z0 > 0:
        for s in (-1, 1):
            for t in (-1, 1):
                k.tube(spline([(s * L * .30, t * B * .30, z0 + .09), (s * L * .35, t * B * .40, z0 + .02), (s * L * .34, t * B * .37, .03), (s * L * .36, t * B * .42, .006)], 4), [.034] * 4 + [.026] * 4 + [.018] * 4 + [.026], Mat("steel", "#8a8478" if n else "#caa24a", .5, wear=.4, dirt=.5), 8)
    for s in (-1, 1):                                                                      # taps
        k.tube(spline([(-L / 2 + .02, s * .07, z0 + H + .08), (-L / 2 - .03, s * .07, z0 + H + .11), (-L / 2 - .03, s * .07, z0 + H + .02)], 4), .012, CHROME, 7, detail=True)
        k.lathe([(0, .045), (.022, .04), (.022, .03), (.006, .022), (.006, 0)], CHROME, 10, c=(-L / 2 - .01, s * .07, z0 + H + .10), detail=True)
    if n == 1:                                                                             # dots and waves by hand
        for i in range(16 if not k.lod else 0):
            a = i / 16 * TAU
            p = np.array([math.cos(a) * L / 2 * .91, math.sin(a) * B / 2 * .90])
            with k.at(p[0] * 1.012, p[1] * 1.012, z0 + .24 + .04 * math.sin(i * 1.7), rz=math.degrees(a) + 90, rx=78):
                k.lathe([(0, .003), (.030, .002), (.032, -.006)], Mat("paint", ("#f0c22c", "#f0ece0", "#e0602c")[i % 3], .4, wear=.2), 12)
    z = z0 + H - .06
    pal = k.each([("#e8508a", "#f0a0c0", "#f4f0ea"), ("#f0c22c", "#e8762c", "#f4e8b0"), ("#7a5ac8", "#a890e0", "#f0ecf4")])
    flowers(k, (0, 0), (L * .47, B * .46), z, pal, 150, .24, "#6f8f4a", 3)
    g = np.random.default_rng((k.seed, 8))
    for i in range(26 if not k.lod else 8):                                                 # tall grass in the middle, trailing ones over the rim
        a = g.uniform(0, 360)
        blade(k, (g.normal(0, .12), g.normal(0, .06), z), a, g.uniform(5, 30), g.uniform(.3, .55), .008 if not k.lod else .02, Mat("blade", g.choice(["#8a9a4a", "#6a8a4a", "#b8a86a"]), .7, wear=0), 0, .8, .2, 5 if not k.lod else 3)
    for i in range(9 if not k.lod else 4):
        t = g.uniform(0, TAU)
        q = 1 / (abs(math.cos(t)) ** 3.2 + abs(math.sin(t)) ** 3.2) ** (1 / 3.2)
        e = np.array([math.cos(t) * L * .5 * q, math.sin(t) * B * .5 * q, z + .06])
        P = spline([e * [.8, .8, 1], e * [.99, 1.0, 1] + [0, 0, .06], e * [1.03, 1.05, 1] - [0, 0, .06], e * [1.01, 1.03, 1] - [0, 0, g.uniform(.12, .24)]], 4)
        k.tube(P, .0025, Mat("leaf", "#6a8a4a", .8, wear=0), 3, detail=True)
        q = np.linspace(0, len(P) - 1, 9).astype(int)
        blooms(k, P[q] + g.normal(0, .008, (9, 3)), np.tile([math.cos(t), math.sin(t), .5], (9, 1)) + g.normal(0, .3, (9, 3)), .016, 4, ("#7a9a5a", "#8aa86a", pal[i % 3]), cup=.1, wide=1.1, seed=30 + i, share=.4)


@kind("hose_reel", 3, {"yard": 2, "driveway": 1, "front_yard": .8}, "garden", scale=(.95, 1.05), budget=7600, coarse=900)
def hose_reel(k):
    """a garden hose wound on a cart, on a drum in a box, on a stand of iron"""
    n = k.n
    g = np.random.default_rng(k.seed)
    hc = Mat("rubber", k.each(["#2f7a3a", "#3a3c3e", "#5a8a5a"]), .6, wear=.1, dirt=.4)
    z, w, r0 = k.each([(.42, .34, .13), (.27, .30, .11), (.78, .24, .12)])
    fr = k.each([Mat("paint", "#2a5a3a", .4, wear=.5, dirt=.4), Mat("plastic", "#8a7a62", .6, wear=.3, dirt=.4), Mat("rust", "#4a3a30", .8, wear=.3, dirt=.3)])
    layers = 3 if n != 1 else 2
    P = []
    for l in range(layers):                                                                # wound to and fro
        t = np.linspace(0, 1, (int(w / .0175)) * (14 if not k.lod else 6) + 1)
        a = t * TAU * int(w / .0175) + l * 2
        x = (t - .5) * (w - .02) * (1 if l % 2 == 0 else -1)
        P.append(np.column_stack([x, (r0 + .0155 * l) * np.cos(a), z + (r0 + .0155 * l) * np.sin(a)]))
    if not k.lod:
        k.tube(P[-1], .0085, hc, 5, simplify=False)
    with k.at(0, 0, z, ry=90):
        k.lathe([(0, -w / 2 + .01), (r0 + .0155 * (layers - 1) + (.004 if k.lod else -.003), -w / 2 + .01), (r0 + .0155 * (layers - 1) + (.004 if k.lod else -.003), w / 2 - .01), (0, w / 2 - .01)], hc.but(tint=hc.tint * .7), 20)
        for s in (-1, 1):
            hoop(k, [(r0 + .085, s * w / 2 - .006), (r0 + .085, s * w / 2 + .006), (r0 + .065, s * w / 2 + .006), (r0 + .065, s * w / 2 - .006)], fr, 26 if not k.lod else 12)
            for i in range(5):
                a = i / 5 * TAU
                k.tube([(0, 0, s * w / 2), ((r0 + .07) * math.cos(a), (r0 + .07) * math.sin(a), s * w / 2)], .007, fr, 5)
    x = w / 2 + .04
    k.tube([(-x, 0, z), (x + .06, 0, z)], .010, STEEL, 7), k.tube([(x + .06, 0, z), (x + .06, .10, z + .08)], .008, fr, 6), k.tube([(x + .06, .10, z + .08), (x + .14, .10, z + .08)], .013, BLACK, 8)
    if n == 0:
        for s in (-1, 1):
            k.tube(spline([(s * x, -.20, .02), (s * x, -.02, z - .02), (s * x, .20, .78), (s * x, .30, .98)], 5), .013, fr, 8), k.tube([(s * x, 0, z - .1), (s * x, .22, .12)], .012, fr, 7)
            with k.at(s * (x + .035), .22, .13, ry=90):
                k.lathe([(0, -.02), (.07, -.02), (.075, -.012), (.08, -.02), (.13, -.018), (.13, .018), (.08, .02), (.075, .012), (.07, .02), (0, .02)], BLACK, 20)
        k.tube([(-x, .30, .98), (x, .30, .98)], .014, BLACK, 8), k.tube([(-x, -.20, .02), (x, -.20, .02)], .012, fr, 7)
    elif n == 1:                                                                           # a box around it, its lid open
        W, D = w + .20, .50
        for s in (-1, 1):
            k.box((s * W / 2, 0, .25), (.02, D, .44), fr, .006), k.box((0, s * D / 2, .25 if s > 0 else .17), (W, .02, .44 if s > 0 else .28), fr, .006)
        k.box((0, 0, .035), (W, D, .02), fr, .004)
        with k.at(0, D / 2, .47, rx=-68):
            k.box((0, -D / 2, 0), (W + .02, D + .02, .022), fr, .008)
    else:
        for s in (-1, 1):
            k.tube(spline([(s * x, -.24, 0), (s * x, 0, .72), (s * x, 0, z)], 5), .010, fr, 7), k.tube(spline([(s * x, .24, 0), (s * x, 0, .72)], 5), .010, fr, 7)
            k.tube(spline([(s * x, 0, z), (s * x, .02, z + .26), (s * x, .10, z + .30), (s * x, .12, z + .24), (s * x, .08, z + .22)], 5), .008, fr, 6)
        k.tube([(-x, 0, z + .16), (x, 0, z + .16)], .008, fr, 6)
    # the end lies on the ground
    q = np.array([P[-1][-1], [w * .3, -r0 - .12, z * .5], [w * .2, -.42, .012], [-.12, -.62, .010], [-.42, -.46, .010], [-.52, -.22, .010], [-.36, -.10, .024]])
    k.tube(spline(q, 7 if not k.lod else 3), .0085 if not k.lod else .011, hc, 6 if not k.lod else 4)
    with k.at(-.36, -.10, .024, rz=38, ry=-8):
        k.tube([(0, 0, 0), (.05, 0, 0), (.055, 0, 0), (.12, 0, .01)], [.012, .012, .016, .012], Mat("plastic", "#e0a01c" if n else "#c23a2c", .4, wear=.4, dirt=.3), 9), k.tube([(.12, 0, .01), (.17, 0, .045)], [.014, .019], BLACK, 9)


@kind("garden_totem", 3, {"front_yard": .7, "yard": 1}, "garden", scale=(.9, 1.12), budget=7000, coarse=800)
def garden_totem(k):
    """balls, discs and cups of glazed clay threaded on a rod, made in somebody's evening class"""
    n = k.n
    g = np.random.default_rng(k.seed)
    cols = k.each([["#2f6f8f", "#e0a83a", "#c85a3a", "#e8e0cc", "#4f8a6a"], ["#3a3c44", "#e8e4d8", "#c8b89a", "#8a3a2c"], ["#e0508a", "#f0c22c", "#3aa0b8", "#8ac04a", "#f0ece0", "#7a4ab0"]])
    z, H = .02, k.each([1.35, 1.60, 1.15])
    k.lathe([(0, 0), (.10, 0), (.09, .03), (0, .035)], Mat("concrete", "#9a968a", .95), 16)
    k.tube([(0, 0, 0), (0, 0, H)], .007, STEEL, 6)
    i, last = 0, None
    while z < H - .08:
        s = g.choice([q for q in ("ball", "disc", "cup", "cyl", "star", "egg") if q != last])
        last, m, r = s, Mat("ceramic", cols[i % len(cols)], g.choice([.12, .3, .5]), wear=.15, dirt=.35, var=.12), g.uniform(.045, .085) * (1.15 - .35 * z / H)
        seg = 20 if not k.lod else 9
        if s in ("ball", "egg"):
            h = 2 * r * (1 if s == "ball" else 1.4)
            a = np.linspace(-math.pi / 2, math.pi / 2, 12 if not k.lod else 6)
            warped(k, "lathe", bulge((2 * r, 2 * r, h), .004, i), np.column_stack([r * np.cos(a), z + h / 2 + h / 2 * np.sin(a)]), m, seg)
        elif s == "disc":
            h, r = .026, r * 1.45
            k.lathe([(0, z), (r * .9, z), (r, z + h / 2), (r * .9, z + h), (0, z + h)], m, seg)
        elif s == "cup":
            h = .075
            k.lathe([(0, z), (r * .5, z), (r * .75, z + h * .3), (r * 1.15, z + h), (r * 1.05, z + h), (r * .6, z + h * .45), (0, z + h * .4)], m, seg)
            z -= h * .45
        elif s == "cyl":
            h = g.uniform(.06, .12)
            k.lathe([(0, z), (r * .62, z), (r * .66, z + .006), (r * .66, z + h - .006), (r * .62, z + h), (0, z + h)], m, seg)
            for j in range(3 if not k.lod else 0):
                q = z + h * (.25 + .25 * j)
                k.lathe([(r * .66, q - .006), (r * .69, q), (r * .66, q + .006)], Mat("ceramic", cols[(i + 2) % len(cols)], .2, wear=.1), 18)
        else:
            h, m2 = .032, 7
            a = np.arange(m2 * 2) / (m2 * 2) * TAU
            q = r * np.where(np.arange(m2 * 2) % 2, .72, 1.4)
            k.prism(np.column_stack([q * np.cos(a), q * np.sin(a)]), z, z + h, m, .004)
        z += h + .002
        i += 1
    a = np.linspace(-math.pi / 2, math.pi / 2, 10)
    k.lathe([*np.column_stack([.030 * np.cos(a), z + .030 + .030 * np.sin(a)])[:-2], (.008, z + .066), (0, z + .10)], Mat("ceramic", cols[1], .12, wear=.1), 14)


@kind("bounce_house", 3, {}, "play", scale=(1, 1), budget=8400, coarse=1700)
def bounce_house(k):
    """a castle full of air for somebody's birthday: 4 m wide, four towers, nets between them, a ramp, the blower behind it"""
    n = k.n
    a, b, c = k.each([("#d8342c", "#f0c22c", "#2f6fb0"), ("#7a4ab0", "#e878a8", "#5ac0c8"), ("#2f8f5a", "#e8762c", "#f0c22c")])
    vin = lambda c: Mat("plastic", c, .42, wear=.05, dirt=.35, var=.06)  # noqa: E731
    S, seg = 1.75, 20 if not k.lod else 9

    def tubes(p, q, r, m, bulgy=.10, nb=7):                                                # a beam of air: thick between its seams
        t = np.linspace(0, 1, nb * 4 + 1 if not k.lod else nb + 1)
        p, q = np.asarray(p, float), np.asarray(q, float)
        k.tube(p + (q - p) * t[:, None], r * (1 + bulgy * (np.abs(np.sin(t * nb * math.pi)) ** .6 - .6)), m, seg if not k.lod else 8, simplify=False)
    for i in range(8):                                                                     # the floor
        x = -S + .22 + i * (2 * S - .44) / 7
        tubes((x, -S, .30), (x, S, .30), .285, vin((a, b)[i % 2]), .06, 5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m = 5
            for j in range(m):                                                             # towers
                z0 = .40 + j * .44
                with k.at(sx * S, sy * S, z0):
                    k.lathe([(0, 0), (.24, .01), (.31, .10), (.33, .22), (.31, .34), (.24, .43), (0, .44)], vin((c, b)[j % 2]), seg)
            with k.at(sx * S, sy * S, .40 + m * .44):
                k.lathe([(0, 0), (.36, .02), (.40, .10), (.33, .18), (.22, .42), (.09, .72), (0, .78)], vin(a), seg)
                k.tube([(0, 0, .74), (0, 0, 1.0)], .01, CHROME, 5, detail=True)
                with k.at(0, 0, .95, rz=20 * sx):
                    k.grid(lambda u, v: np.column_stack([.02 + .24 * u, .02 * np.sin(u * 5), (v - .5) * .13 * (1 - u) + .01]), 5, 1, vin(b), thick=.002)
    for s, axis in ((1, "y"), (-1, "x"), (1, "x")):                                        # walls: a beam below and above, a net between
        f = lambda t, z: (t * S, S, z) if axis == "y" else (s * S, t * S, z)  # noqa: E731
        tubes(f(-.85, .74), f(.85, .74), .17, vin(c), .10, 6), tubes(f(-.85, 2.12), f(.85, 2.12), .17, vin(b), .10, 6)
        for i in range(22 if not k.lod else 7):
            t = -.80 + 1.6 * i / (21 if not k.lod else 6)
            k.tube([f(t, .90), f(t, 1.97)], .006 if not k.lod else .012, BLACK, 3)
        for i in range(12 if not k.lod else 4):
            z = .95 + .97 * i / (11 if not k.lod else 3)
            k.tube([f(-.80, z), f(.80, z)], .006 if not k.lod else .012, BLACK, 3)
    tubes((-S * .85, -S, 2.12), (S * .85, -S, 2.12), .19, vin(b), .10, 6)
    for s in (-1, 1):                                                                      # the front, open in the middle
        tubes((s * S * .62, -S, .55), (s * S * .62, -S, 2.05), .16, vin(c), .10, 4)
    k.grid(lambda u, v: np.column_stack([(u - .5) * 1.7, -S - .25 - 1.15 * v, .52 * (1 - v) ** 1.1 + .05 + .05 * np.abs(np.sin(u * 5 * math.pi))]), 30 if not k.lod else 10, 5, vin(a), thick=.03)
    with k.at(0, -S - .175, 2.12):
        words(k, k.each(["JUMP CASTLE", "HAPPY BIRTHDAY", "BOING"]), "ArchivoBlack", .20, "#f4f0e4", 0, -.045, 0, 2.2, deep=.004)
    with k.at(.7, S + .95, 0):                                                             # what keeps it up
        k.lathe([(0, 0), (.24, 0), (.24, .02), (0, .02)], BLACK, 16), warped(k, "lathe", lambda V: V[:, [2, 0, 1]] * [1, 1, 1] + [0, 0, .26], [(0, -.13), (.22, -.13), (.24, -.10), (.24, .10), (.22, .13), (0, .13)], vin("#e8762c" if n != 2 else "#2f6fb0"), 20)
        k.tube([(0, -.10, .30), (-.1, -.55, .30), (-.1, -.85, .34)], .13, vin(c), 10), k.box((0, 0, .53), (.10, .06, .06), BLACK, .01)
        k.tube(spline([(.1, .1, .1), (.4, .3, .012), (.9, .2, .010), (1.2, .5, .010)], 5), .007, Mat("rubber", "#e8a01c", .7, wear=0), 5, detail=True)


@kind("small_stage", 2, {}, "music", scale=(1, 1), budget=8400, coarse=1800, lit=True)
def small_stage(k):
    """a stage for an afternoon on a square: decks 45 cm high under an arch of truss, speakers on poles, microphones, lamps, steps"""
    n = k.n
    W, D, H = 4.8, 3.2, .45
    ply, tr = Mat("plywood", "#3a3634", .85, wear=.5, dirt=.5), Mat("steel", "#c4c8ca", .3, wear=.1, dirt=.2)
    for i in range(4):
        for j in range(2):
            k.box((-W / 2 + W / 8 + i * W / 4, -D / 4 + j * D / 2, H - .03), (W / 4 - .012, D / 2 - .012, .06), ply, .003)
    skirt = Mat("canvas", "#1a1b1d", .97, wear=0, dirt=.3)
    k.grid(lambda u, v: np.column_stack([(u - .5) * W, 0 * u - D / 2 - .008 - .012 * np.sin(u * 90) * v, (H - .06) * (1 - v) + .01]), 90 if not k.lod else 10, 2, skirt)
    for s in (-1, 1):
        k.grid(lambda u, v: np.column_stack([0 * u + s * (W / 2 + .008), (u - .5) * D, (H - .06) * (1 - v) + .01]), 8, 1, skirt)

    def truss(p, q, r=.13):
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = q - p
        L = np.linalg.norm(d)
        d /= L
        x = np.array([0, 1.0, 0])
        y = np.cross(d, x)
        C = [(x * i + y * j) * r for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for c in C:
            k.tube([p + c, q + c], .022, tr, 7 if not k.lod else 4)
        m = int(L / .42)
        for i in range(m):
            for j in range(4):
                k.tube([p + d * L * i / m + C[(j + i) % 4 if j % 2 else j], p + d * L * (i + 1) / m + C[(j + 1) % 4]], .009, tr, 4, detail=True)
    Z = 3.5
    for s in (-1, 1):
        truss((s * (W / 2 + .25), D / 2 - .5, 0), (s * (W / 2 + .25), D / 2 - .5, Z)), k.box((s * (W / 2 + .25), D / 2 - .5, .015), (.7, .7, .03), tr, .003)
        with k.at(s * (W / 2 + .45), -D / 2 + .1, 0):                                      # speakers
            for a in (0, 2.1, 4.2):
                k.tube([(0, 0, .75), (.5 * math.cos(a), .5 * math.sin(a), .01)], .013, BLACK, 6)
            k.tube([(0, 0, .5), (0, 0, 1.7)], .018, BLACK, 7)
            with k.at(0, 0, 2.02, rz=s * 8):
                k.box((0, 0, 0), (.38, .36, .64), Mat("plastic_grain", "#1c1d1f", .7, wear=.3, dirt=.3), .02), k.box((0, -.181, 0), (.34, .004, .60), Mat("steel", "#26282a", .6, wear=.1), .002)
    truss((-W / 2 - .25, D / 2 - .5, Z), (W / 2 + .25, D / 2 - .5, Z))
    for i in range(6):                                                                     # lamps on the truss
        x = -W / 2 + .5 + i * (W - 1) / 5
        with k.at(x, D / 2 - .72, Z - .26, rx=-38, rz=(i - 2.5) * 9):
            k.lathe([(0, -.13), (.05, -.12), (.085, -.05), (.09, .10), (.082, .10), (0, .06)], BLACK, 14), k.lathe([(0, .092), (.08, .092)], Mat("ceramic", ("#ff7a5a", "#7ac0ff", "#ffe0a0")[i % 3], .3, wear=0, dirt=0, glow=True), 14)
    bc = k.each(["#24406a", "#6a2a4a"])                                                     # a cloth at the back
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .2), D / 2 - .50 + .05 * np.sin(u * 60) * (.5 + .5 * v), Z - .2 - (Z - .2 - H) * v]), 70 if not k.lod else 12, 3, Mat("canvas", bc, .95, wear=0, dirt=.1), thick=.004)
    with k.at(0, D / 2 - .62, 2.35):
        k.box((0, 0, 0), (3.0, .01, .75), Mat("canvas", "#e8e2d0", .9, wear=0, dirt=.1), .002), words(k, k.each(["SUNDAY SOUNDS", "PLAZA NIGHTS"]), "ArchivoBlack", .26, bc, 0, -.0065, .08, 2.8), words(k, k.each(["music in the park  free", "every thursday  5 to 8"]), "ArchivoBlack", .09, "#c8602c", 0, -.0065, -.22, 2.4)
    for i, (x, y) in enumerate(((-1.1, -.9), (.2, -1.05), (1.4, -.8))):                    # microphones
        with k.at(x, y, H):
            k.lathe([(0, 0), (.13, 0), (.13, .012), (.02, .022), (0, .022)], BLACK, 16), k.tube([(0, 0, 0), (0, 0, 1.45)], .009, BLACK, 6), k.tube([(0, 0, 1.45), (0, -.09, 1.52)], .012, BLACK, 7)
            k.lathe([(0, -.03), (.022, -.018), (.026, .004), (.018, .022), (0, .028)], STEEL, 10, c=(0, -.105, 1.535))
    for i in range(3):                                                                     # monitors, wedges on the floor
        with k.at(-1.2 + 1.25 * i, -D / 2 + .35, H, rz=180 + (i - 1) * 8):
            k.loft([[(-.25, -.17, 0), (.25, -.17, 0), (.25, .17, 0), (-.25, .17, 0)], [(-.25, -.05, .32), (.25, -.05, .32), (.25, .17, .15), (-.25, .17, .15)]], Mat("plastic_grain", "#1c1d1f", .7, wear=.4, dirt=.3))
    for i in range(2):
        k.box((W / 2 + .20 + .24 * i, .4, .30 - .15 * i), (.28, .9, .04), ply, .004), k.box((W / 2 + .30 + .24 * i, .4, (.30 - .15 * i) / 2), (.03, .8, .30 - .15 * i), BLACK, .003)
    k.box((-W / 2 + .6, .5, H + .32), (.62, .34, .56), Mat("leather", "#2a2420", .7, wear=.4), .015), k.box((-W / 2 + .6, .325, H + .27), (.54, .006, .40), Mat("canvas", "#6a5a42", .95, wear=.1), .001), k.box((-W / 2 + .6, .322, H + .53), (.54, .006, .07), Mat("steel", "#c8a24a", .35, wear=.2), .001)


@kind("agility_set", 3, {}, "park", scale=(1, 1), budget=7800, coarse=900)
def agility_set(k):
    """for dogs that like to work: a jump with stripes, a tunnel of cloth on rings, a ramp up and down"""
    n = k.n
    a, b = k.each([("#e0a01c", "#2f6fb0"), ("#c23a2c", "#e0a01c"), ("#2f6fb0", "#f0c22c")])
    pvc = Mat("plastic", "#ece8dc", .4, wear=.3, dirt=.4)
    if n == 0:
        for q in range(2):
            with k.at(0, (q - .5) * 1.5, 0, rz=(q - .5) * 10):
                for s in (-1, 1):
                    k.tube([(s * .62, -.30, .02), (s * .62, .30, .02)], .021, pvc, 8), k.tube([(s * .62, 0, .02), (s * .62, 0, .95)], .021, pvc, 9), k.tube([(s * .62, 0, .95), (s * .95, 0, .72), (s * .95, 0, .30), (s * .62, 0, .22)], .017, pvc, 7)
                    k.grid(lambda u, v: np.column_stack([s * (.64 + .29 * u), 0 * u + .004 * np.sin(v * 9), .26 + (.66 - .20 * u) * v]), 3, 3, Mat("canvas", a if q else b, .9, wear=0, dirt=.3), thick=.002)
                for j, z in enumerate((.35 + .1 * q, .55 + .1 * q)):
                    for i in range(6):
                        k.tube([(-.62 + i * 1.24 / 6, -.028, z), (-.62 + (i + 1) * 1.24 / 6, -.028, z)], .019, pvc if i % 2 else Mat("plastic", a, .4, wear=.2, dirt=.3), 8, caps=False)
    elif n == 1:
        m = 60 if not k.lod else 20
        t = np.linspace(0, 1, m + 1)
        C = np.column_stack([-1.9 + 3.8 * t, .75 * np.sin(t * math.pi * .9) - .3, np.full(m + 1, .31)])
        tan = np.gradient(C, axis=0)
        tan /= np.linalg.norm(tan, axis=1)[:, None]
        nrm = np.column_stack([-tan[:, 1], tan[:, 0], 0 * t])
        r = .30 * (1 - .06 * (np.arange(m + 1) % 2))
        q = np.arange(20 if not k.lod else 9) / (20 if not k.lod else 9) * TAU
        R = [C[i] + r[i] * (np.cos(q)[:, None] * nrm[i] + np.sin(q)[:, None] * np.array([0, 0, 1.0])) for i in range(m + 1)]
        inner = [C[i] + (r[i] - .012) * (np.cos(q)[:, None] * nrm[i] + np.sin(q)[:, None] * np.array([0, 0, 1.0])) for i in range(m, -1, -1)]
        k.loft(R + inner, Mat("canvas", a, .8, wear=0, dirt=.4), caps=(False, False), sharp=80)
        for i in (0, m):
            k.tube(R[i], .012, Mat("plastic", b, .5), 5, closed=True)
        for i in (int(m * .25), int(m * .72)):                                             # bags of sand hold it
            for s in (-1, 1):
                with k.at(*(C[i] + nrm[i] * s * .36)[:2], .06, rz=math.degrees(math.atan2(tan[i][1], tan[i][0]))):
                    k.pillow((0, 0, 0), (.30, .13, .12), Mat("canvas", b, .95, wear=0, dirt=.5), .04, (4, 3, 3), puff=.01, noise=.006)
            k.tube([C[i] + .32 * (math.cos(p) * nrm[i] + math.sin(p) * np.array([0, 0, 1.0])) for p in np.linspace(0, math.pi, 10)], .008, BLACK, 4)
    else:
        for s in (-1, 1):
            L, H = 1.75, 1.15
            with k.at(s * L / 2 * .86, 0, H / 2, ry=s * math.degrees(math.atan2(H, L * .86)) * 1):
                l = math.hypot(L * .86, H)
                k.box((-s * l / 4 * 0, 0, 0), (l, .88, .035), Mat("wood_paint", a, .8, wear=.5, dirt=.4), .003, grain=0)
                k.box((s * l * .36, 0, .0185), (l * .28, .88, .004), Mat("wood_paint", b, .8, wear=.6, dirt=.4), .001)
                for i in range(7):
                    k.box((-l / 2 + .15 + i * (l - .3) / 6, 0, .026), (.022, .88, .014), Mat("wood", "#c8a878", .8, wear=.3), .002)
        for y in (-.36, .36):
            k.beam((-.62, y, .60), (.62, y, .60), .05, .03, Mat("wood", "#a8875a", .85, wear=.3, dirt=.3)), k.tube([(-.62, y, .62), (.62, y, .62)], .004, CHROME, 4, detail=True)


@kind("storage_pod", 4, {}, "street", scale=(1, 1), budget=8300, coarse=1300)
def storage_pod(k):
    """a box that a removal firm sets down at the kerb and fetches again: steel corners, a roll door, a name; its door shut, half open with things inside, tarp on its roof"""
    n = k.n
    L, W, H = k.each([(2.44, 2.13, 2.35), (4.88, 2.35, 2.45), (2.13, 1.52, 2.20), (3.66, 2.35, 2.40)])
    c, c2 = k.each([("#ece8de", "#2f6fb0"), ("#ece8de", "#c8502c"), ("#b8905c", "#3a3024"), ("#2f6a4f", "#f0ece0")])
    z0 = .12
    body = Mat("paint", c, .5, wear=.25, dirt=.55, scale=2.0) if n != 2 else Mat("plywood", c, .85, wear=.3, dirt=.5)
    fr = Mat("steel", "#8a8e90", .5, wear=.3, dirt=.5) if n != 2 else Mat("wood", "#8a6a44", .85, wear=.3, dirt=.4)
    for s in (-1, 1):
        if s > 0:
            k.box((L / 2 - .02, 0, z0 + H / 2), (.03, W - .06, H - .06), body, .003)
        k.box((0, s * (W / 2 - .02), z0 + H / 2), (L - .06, .03, H - .06), body, .003)
        for t in (-1, 1):
            k.box((s * (L / 2 - .035), t * (W / 2 - .035), z0 + H / 2), (.07, .07, H), fr, .006), k.box((0, s * (W / 2 - .035), z0 + (.035 if t < 0 else H - .035)), (L - .1, .07, .07), fr, .005), k.box((s * (L / 2 - .035), 0, z0 + (.035 if t < 0 else H - .035)), (.07, W - .1, .07), fr, .005)
            k.box((s * (L / 2 - .25), t * (W / 2 - .2), z0 / 2), (.32, .16, z0), Mat("wood", "#a08058", .9, wear=.3, dirt=.5), .004, grain=0)
    k.box((0, 0, z0 + H - .01), (L - .04, W - .04, .03), Mat("film", "#d8dad6", .5, wear=0, dirt=.5) if n != 2 else body, .004), k.box((0, 0, z0 + .06), (L - .08, W - .08, .03), Mat("plywood", "#a8865a", .85), .002)
    if n != 2:
        for s in (-1, 1):                                                                  # ribs of the skin
            for i in range(int(L / .42)):
                k.box((-L / 2 + .3 + i * .42, s * (W / 2 + .001), z0 + H / 2), (.03, .010, H - .18), body, .002, detail=True)
    # the end with the door: -x
    X, up = -L / 2 + .02, (0, .62, 0, 0)[n]
    dw, dh = W - .22, H - .20
    if n != 2:
        m = 13
        for i in range(m):
            z = z0 + .10 + (i + .5) * dh / m
            if z < z0 + .10 + up * dh:
                continue
            k.box((X, 0, z), (.022, dw, dh / m - .006), Mat("paint", c2 if n != 1 else "#d8d6cc", .45, wear=.3, dirt=.5), .005)
        if up:
            k.box((X - .012, 0, z0 + .10 + up * dh + .02), (.03, dw, .04), STEEL, .003)
        k.box((X - .02, 0, z0 + .13 + up * dh), (.02, .22, .05), STEEL, .004)
    else:
        for s in (-1, 1):
            k.box((X, s * dw / 4, z0 + H / 2), (.022, dw / 2 - .01, dh), Mat("plywood", "#c09a66", .85, wear=.2, dirt=.4), .002), k.tube([(X - .02, s * .06, z0 + .3), (X - .02, s * .06, z0 + H - .3)], .010, STEEL, 6)
    if up:                                                                                 # what one sees inside
        g = np.random.default_rng(k.seed)
        z = z0 + .08
        for i in range(11 if not k.lod else 5):
            w, h = g.uniform(.38, .5), g.uniform(.3, .45)
            y = -dw / 2 + .28 + (i % 4) * dw / 4
            k.box((X + .45 + .1 * g.random(), y, z + .22 + .43 * (i // 4)), (.45, w, .42), Mat("cardboard", g.choice(["#b08a5c", "#a88050", "#c09a68"]), .9, wear=.2, dirt=.2), .006)
        k.box((X + .30, dw / 2 - .20, z + .62), (.10, .32, 1.2), Mat("quilt", "#3a5a7a", .95, wear=0, dirt=.2), .03)
    name, sub = k.each([("STOWAWAY", "box to your door"), ("HILLTOP MOVERS", "555-0148"), ("CRATE & KEEP", "555-0163"), ("PACK MULE", "we carry  you wave")])
    for s in (-1, 1):
        with k.at(0, s * (W / 2 + .0045 + (.0025 if n != 2 else -.009)), 0, rz=0 if s < 0 else 180):
            words(k, name, "ArchivoBlack", .30 if L > 2.2 else .20, c2, 0, 0, z0 + H * .62, L * .80), words(k, sub, "ArchivoBlack", .11, c2, 0, 0, z0 + H * .42, L * .62)
    for s in (-1, 1):                                                                      # strips that shine
        for t in (-1, 1):
            k.box((s * (L / 2 - .30), t * (W / 2 + .004), z0 + .16), (.40, .004, .05), Mat("film", "#e8c02c", .3, wear=.1, dirt=.4), .001)
            k.box((s * (L / 2 + .002), t * (W / 2 - .30), z0 + .16), (.004, .30, .05), Mat("film", "#c23a2c", .3, wear=.1, dirt=.4), .001)
    if n == 3:
        k.grid(lambda u, v: np.column_stack([(u - .5) * (L + .06), (v - .5) * (W + .06), z0 + H + .02 + .02 * vnoise(np.column_stack([u * L, v * W, 0 * u]), .3, 3) - .24 * np.clip(np.abs(2 * u - 1) * 24 - 23, 0, 1) - .24 * np.clip(np.abs(2 * v - 1) * 16 - 15, 0, 1)]), 26, 18, Mat("film", "#3a6a9a", .5, wear=0, dirt=.4))


@kind("bike_corral", 3, {}, "street", scale=(1, 1), budget=5200, coarse=900)
def bike_corral(k):
    """racks for eight bicycles where a car stood: hoops on two rails, kerbs of rubber and posts that shine at both ends"""
    n = k.n
    L = k.each([4.6, 5.0, 4.4])
    m = k.each([GALV, Mat("paint", "#2f6fa8", .4, wear=.6, dirt=.4), Mat("paint", "#26282a", .4, wear=.5, dirt=.4)])
    for s in (-1, 1):
        k.box((0, s * .40, .02), (L - .5, .065, .04), m, .006)
    q = k.each([5, 6, 5])
    for i in range(q):
        x = -L / 2 + .55 + i * (L - 1.1) / (q - 1)
        with k.at(x, 0, 0, rz=k.each([0, 32, 0])):
            if n == 2:                                                                     # rings
                k.tube(np.array([(0, .36 * math.cos(a), .46 + .36 * math.sin(a)) for a in np.linspace(0, TAU, 25)[:-1]]), .024, m, 9, closed=True), k.tube([(0, 0, .02), (0, 0, .11)], .024, m, 9)
            else:
                k.tube(fillet([(0, -.40, .02), (0, -.40, .86), (0, .40, .86), (0, .40, .02)], .16, 6), .024, m, 10)
                k.tube([(0, -.40, .45), (0, .40, .45)], .015, m, 7) if n == 1 else None
    for s in (-1, 1):
        with k.at(s * (L / 2 - .04), 0, 0):
            k.prism([(-.075, -.85), (.075, -.85), (.075, .85), (-.075, .85)], 0, .10, Mat("rubber", "#1f2022", .9, wear=.1, dirt=.6), .02)
            for i in range(4):
                k.box((0, -.6 + .4 * i, .1015), (.13, .12, .003), Mat("film", "#e8c02c", .35, wear=.2, dirt=.4), .0005)
            for y in (-.70, .70):
                k.lathe([(0, .10), (.05, .10), (.045, .13), (.040, .15), (.040, .98), (.034, 1.0), (0, 1.0)], Mat("plastic", "#ece8dc", .5, wear=.3, dirt=.5), 14, c=(0, y, 0))
                for z in (.78, .90):
                    k.lathe([(.0405, z - .035), (.0415, z - .033), (.0415, z + .033), (.0405, z + .035)], Mat("film", "#f4f4f0", .25, wear=0, dirt=.2), 14, c=(0, y, 0))
    with k.at(-L / 2 + .06, -.70, 0) if n == 0 else k.at(L / 2 - .06, .70, 0):
        k.tube([(.12, 0, 0), (.12, 0, 1.75)], .024, GALV, 8), k.box((.12, -.03, 1.55), (.30, .004, .30), Mat("paint", "#1f7a4a", .4, wear=.1, dirt=.2), .001)
        words(k, "BIKE", "ArchivoBlack", .075, "#f4f4f0", .12, -.0335, 1.59, .24), words(k, "PARKING", "ArchivoBlack", .045, "#f4f4f0", .12, -.0335, 1.49, .24)


@kind("emergency_phone", 2, {"parking_lot": .5, "park": .08}, "street", scale=(1, 1), budget=4200, coarse=600, lit=True)
def emergency_phone(k):
    """a pillar with a button and a blue lamp above it"""
    n = k.n
    m = Mat("paint", k.each(["#24508a", "#c4c8ca"]), .35, wear=.2, dirt=.35)
    H = 2.55
    k.box((0, 0, .04), (.42, .36, .08), Mat("concrete", "#a09c92", .95), .01)
    k.box((0, 0, .08 + H / 2), (.28, .22, H), m, .02)
    k.box((0, -.113, 1.30), (.21, .006, .42), INOX, .004)
    with k.at(0, -.116, 1.20, rx=90):
        k.lathe([(.046, 0), (.046, .006), (.036, .008), (.034, .004), (.032, .018), (0, .020)], Mat("plastic", "#c8261e", .3, wear=.3), 20)
    for i in range(5 if not k.lod else 0):
        for j in range(5):
            with k.at(-.04 + .02 * i, -.1165, 1.37 + .02 * j, rx=90):
                k.lathe([(0, .0005), (.004, .0003)], Mat("paper", "#141516", .9, wear=0), 6)
    for s in (-1, 1):
        with k.at(0, 0, 0, rz=0 if s < 0 else 180):
            for i, ch in enumerate("EMERGENCY"):
                words(k, ch, "ArchivoBlack", .078, "#f4f4f0" if n == 0 else "#c8261e", 0, -.1118, 2.50 - i * .098, .12)
    k.lathe([(0, 0), (.075, 0), (.075, .02), (0, .02)], INOX, 18, c=(0, 0, H + .08))
    k.lathe([(0, .16), (.045, .15), (.066, .11), (.070, .02), (0, .02)], Mat("ceramic", "#3a7aff", .2, wear=0, dirt=.1, glow=True), 18, c=(0, 0, H + .08))


@kind("water_refill", 3, {"park": .25, "playground": .5, "bus_stop": .3, "waterfront": .5}, "park", scale=(1, 1), budget=5200, coarse=700)
def water_refill(k):
    """fill a bottle here: a pillar with a niche and a spout, a bowl to drink from at its side, a low one for dogs"""
    n = k.n
    m = Mat("paint", k.each(["#2f7fb0", "#3a7a5a", "#d8dadc"]), .4, wear=.35, dirt=.4)
    k.box((0, 0, .02), (.52, .46, .04), Mat("concrete", "#a4a098", .95), .008)
    P = [(-.17, -.13), (.17, -.13), (.17, .13), (-.17, .13)]
    k.prism(rrect(.34, .26, .05, 4), .04, .86, m, .006), k.prism(rrect(.34, .26, .05, 4), 1.28, 1.52, m, .008)
    k.box((0, .055, 1.07), (.33, .13, .42), m, .004)                                       # the back of the niche
    for s in (-1, 1):
        k.box((s * .157, -.02, 1.07), (.022, .20, .42), m, .003)
    k.box((0, -.03, .872), (.28, .17, .022), INOX, .003), k.tube([(0, -.02, 1.285), (0, -.02, 1.22)], .014, CHROME, 9), k.box((0, .0, 1.07), (.27, .008, .40), INOX, .002)
    with k.at(.09, -.006, 1.14, rx=90):
        k.lathe([(.020, 0), (.020, .008), (0, .010)], CHROME, 12)
    words(k, k.each(["REFILL", "TAP WATER", "FILL UP"]), "ArchivoBlack", .055, "#f4f4f0" if n != 2 else "#2f6fa8", 0, -.1315, 1.42, .27)
    words(k, k.each(["straight from the mountains", "bring your bottle", "it is good and it is free"]), "ArchivoBlack", .017, "#f4f4f0" if n != 2 else "#2f6fa8", 0, -.1315, 1.345, .27, detail=True)
    with k.at(0, -.1312, .52, rx=90):                                                      # a drop
        k.prism([(.075 * math.cos(t), .075 * math.sin(t)) for t in np.linspace(math.pi * .86, math.pi * 2.14, 18)] + [(0, .17)], 0, .0014, Mat("paint", "#f4f4f0" if n != 2 else "#2f7fb0", .5, wear=.2))
    for s, z, r in ((1, .88, .145), (-1, .42, .13)) if n != 1 else ((1, .88, .145),):
        with k.at(s * .30, 0, z):
            k.lathe([(0, -.05), (.05, -.05), (r - .02, -.02), (r, .022), (r - .006, .026), (r - .03, -.008), (.03, -.036), (0, -.036)], INOX, 22), k.tube([(-s * .16, 0, -.03), (0, 0, -.045)], .032, INOX, 9)
            if s > 0:
                k.tube(spline([(-.07, .06, .01), (-.07, .06, .06), (-.045, .035, .075)], 4), .009, CHROME, 7), k.lathe([(.014, 0), (.014, .010), (0, .012)], CHROME, 10, c=(.06, -.115, .012))


@kind("security_robot", 2, {"parking_lot": .5, "office_lobby": .4}, "street", scale=(1, 1), budget=5600, coarse=600, lit=True)
def security_robot(k):
    """a machine that rolls round a car park all night: a white cone as tall as a child, a band of light, cameras behind dark glass; or a box on six wheels with a mast"""
    n = k.n
    wh, dk = Mat("plastic", "#e8eaea", .25, wear=.15, dirt=.35), glaze("#14171a", .06)
    if n == 0:
        P = spline([(.40, .05), (.405, .22), (.375, .55), (.31, .92), (.23, 1.20), (.14, 1.36), (0, 1.42)], 4)
        k.lathe([(0, .05), *P], wh, 32 if not k.lod else 14, sy=.92)
        for z0, z1, q in ((.98, 1.10, dk), (.30, .335, Mat("ceramic", "#5ac8ff", .2, wear=0, dirt=0, glow=True))):
            z = np.linspace(z0, z1, 5)
            r = np.interp(z, P[:, 1], P[:, 0]) + .004
            k.lathe([(r[0] - .008, z0), *np.column_stack([r, z]), (r[-1] - .008, z1)], q, 32 if not k.lod else 14, sy=.92)
        for a in (-60, -20, 20, 60) if not k.lod else ():
            with k.at(0, 0, .72, rz=a):
                k.box((0, -.330 + .015 * abs(a) / 60, 0), (.036, .02, .036), dk, .008)
        for i in range(6 if not k.lod else 3):
            with k.at(0, 0, .10 + .028 * i):
                k.lathe([(.404, 0), (.409, .006), (.404, .012)], BLACK, 28 if not k.lod else 12, sy=.92)
        words(k, "P-7", "ArchivoBlack", .060, "#26415e", 0, -.353, .60, .12)
        for s in (-1, 1):
            with k.at(s * .30, 0, .10, ry=90):
                k.lathe([(0, -.04), (.10, -.04), (.10, .04), (0, .04)], BLACK, 16)
    else:
        k.prism(rrect(.58, .92, .12, 5), .20, .58, wh, .035), k.box((0, -.455, .42), (.42, .02, .12), dk, .008), k.box((0, 0, .60), (.44, .70, .02), dk, .008)
        for s in (-1, 1):
            for y in (-.30, 0, .30):
                with k.at(s * .29, y, .12, ry=90):
                    k.lathe([(0, -.05), (.07, -.05), (.075, -.035), (.115, -.05), (.12, -.03), (.12, .03), (.115, .05), (.075, .035), (.07, .05), (0, .05)], BLACK, 18)
        with k.at(-.2915, 0, .40, rz=-90):
            words(k, "NIGHT OWL SECURITY", "ArchivoBlack", .060, "#26415e", 0, -.0005, 0, .74)
        with k.at(.2915, 0, .40, rz=90):
            words(k, "NIGHT OWL SECURITY", "ArchivoBlack", .060, "#26415e", 0, -.0005, 0, .74)
        k.tube([(0, .12, .60), (0, .12, 1.18)], .022, BLACK, 9), k.box((0, .12, 1.22), (.24, .10, .10), wh, .02), k.box((0, .068, 1.22), (.20, .01, .07), dk, .004)
        k.lathe([(0, .06), (.028, .055), (.032, 0), (0, 0)], Mat("ceramic", "#ffb03a", .3, wear=0, dirt=0, glow=True), 14, c=(0, .12, 1.27))
        k.tube([(.22, .38, .58), (.22, .42, 1.35)], .003, BLACK, 4)
        for s in (-1, 1):
            k.box((s * .20, -.463, .34), (.08, .012, .03), Mat("ceramic", "#fff0d0", .3, wear=0, dirt=0, glow=True), .004)


@kind("wrapped_piano", 2, {"loading_dock": .5}, "street", scale=(1, 1), budget=5200, coarse=700)
def wrapped_piano(k):
    """an upright piano in quilts and film on a board with four castors, waiting for the ramp; one with its lid of keys peeping out"""
    n = k.n
    W, D, H, z0 = 1.48, .60, 1.18, .15
    wood = Mat("wood_finish", "#2a1c16" if n == 0 else "#6a3a1e", .3, wear=.3, dirt=.2)
    k.box((0, 0, z0 - .03), (1.20, .46, .04), Mat("plywood", "#a8865a", .85, wear=.4), .004), k.box((0, 0, z0 - .008), (1.20, .46, .010), Mat("rug", "#5a4a3a", .98, wear=0), .002)
    for s in (-1, 1):
        for t in (-1, 1):
            caster(k, s * .5, t * .17, z0 - .05, .048, k.u(0, 360))
    q = Mat("quilt", k.each(["#34507a", "#6a6e72"]), .95, wear=0, dirt=.35)
    g = lambda V: V + np.column_stack([vnoise(V, .22, 3) - .5, vnoise(V, .22, 9) - .5, 0 * V[:, 0]]) * .035  # noqa: E731
    with k.warp(g):
        k.box((0, .06, z0 + H / 2), (W, .40, H), q, .03, (10, 3, 9)), k.box((0, -.17, z0 + .66), (W - .02, .26, .20), q if n == 0 else wood, .03 if n == 0 else .006, (10, 2, 2))
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .02), -.16 - .02 * np.sin(u * 20) * v, z0 + .57 - .30 * v]), 20, 3, q, thick=.012) if n == 0 else None
    for s in (-1, 1):
        k.box((s * (W / 2 - .07), -.24, z0 + .30), (.075, .075, .58), wood, .012)
    if n == 1:
        k.box((0, -.235, z0 + .772), (W - .16, .13, .02), Mat("plastic", "#ece6d2", .3, wear=.2, dirt=.2), .001)
        for i in range(36 if not k.lod else 0):
            if i % 7 not in (2, 6):
                k.box((-W / 2 + .10 + (i + .95) * (W - .20) / 36, -.21, z0 + .788), (.013, .085, .014), BLACK, .002)
    for z in (1.02,):                                                             # straps
        k.tube([(s * (W / 2 + .010), y, z0 + z) for s, y in ((-1, -.15 if z < .5 else -.16), (1, -.15 if z < .5 else -.16), (1, .29), (-1, .29))], .010, Mat("canvas", "#d8602c", .9, wear=0, dirt=.3), 4, closed=True, flat=.3) if z > .9 else None
        k.box((0, .268, z0 + z), (W + .02, .004, .045), Mat("canvas", "#d8602c", .9, wear=0, dirt=.3), .001)
        for s in (-1, 1):
            k.box((s * (W / 2 + .010), .06, z0 + z), (.004, .43, .045), Mat("canvas", "#d8602c", .9, wear=0, dirt=.3), .001)
    for s in (-1, 1):
        k.box((s * .42, .06, z0 + H + .012), (.045, .46, .004), Mat("canvas", "#d8602c", .9, wear=0, dirt=.3), .001), k.box((s * .42, -.156, z0 + H * .88), (.045, .004, H * .24), Mat("canvas", "#d8602c", .9, wear=0, dirt=.3), .001)
    k.box((-.30, -.162, z0 + 1.02), (.34, .003, .20), Mat("paper", "#f0ece0", .85, wear=.1), .0005), words(k, k.each(["PIANO", "HEAVY"]), "PermanentMarker", .085, "#c23a2c", -.30, -.1640, z0 + 1.03, .30)


@kind("grocery_drop", 4, {"stoop": 5, "sidewalk_home": .6}, "deliveries", scale=(1, 1), budget=8000, coarse=900)
def grocery_drop(k):
    """somebody's shopping, left at the door: bags of paper with bread and leeks, a box of vegetables, water, milk in glass, a cool box of foam, flowers in paper"""
    n = k.n
    g = np.random.default_rng(k.seed)
    kraft = Mat("paper", "#b08a5c", .9, wear=.2, dirt=.2)

    def sackful(x, y, rz, h=.33, w=.30, d=.17, what="bread"):
        with k.at(x, y, 0, rz=rz):
            def f(V):
                t = np.clip(V[:, 2] / h, 0, 1)
                return V + np.column_stack([.004 * np.sin(V[:, 2] * 21 + V[:, 1] * 9), .007 * np.sin(V[:, 2] * 17 + V[:, 0] * 11) * t, 0 * t]) + (vnoise(V, .09, k.seed % 91)[:, None] - .5) * .012 * t[:, None]
            with k.warp(f):
                for s in (-1, 1):
                    k.box((0, s * d / 2, h / 2), (w, .0014, h), kraft, 0, (6, 1, 6), inset=0), k.box((s * w / 2, 0, h / 2), (.0014, d, h), kraft, 0, (1, 4, 6), inset=0)
                k.box((0, 0, h * .80), (w - .01, d - .01, .01), Mat("paper", "#3a2c1c", .95, wear=0), 0)
            z = h * .80
            if what == "bread":
                for i in range(2):
                    with k.at(-.07 + .05 * i, .01 - .03 * i, z - .08, ry=6 + 8 * i, rx=-8):
                        k.tube([(0, 0, 0), (0, 0, .10), (0, 0, .30), (0, 0, .36)], [.030, .034, .032, .010], Mat("wood", "#c08a48", .8, wear=0, dirt=0, var=.3, scale=.2), 9)
                k.box((.07, 0, z + .05), (.095, .065, .20), Mat("plastic", "#e8ecec", .4, wear=0), .003), k.box((.07, -.0335, z + .06), (.08, .002, .07), Mat("paper", "#3a7ab0", .6, wear=0), .0004)
            elif what == "leek":
                for i in range(3):
                    a = np.array([-.08 + .028 * i, .02 - .02 * i, z - .06])
                    k.tube([a, a + [.01, 0, .20]], [.015, .013], Mat("plastic", "#e4ecd0", .5, wear=0), 8)
                    for j in range(5 if not k.lod else 2):
                        blade(k, a + [.01, 0, .19], g.uniform(0, 360), g.uniform(5, 28), g.uniform(.16, .26), .030, Mat("leaf", "#4f7a4a", .6, wear=0), 0, .5, .35, 4)
                for i in range(5 if not k.lod else 2):
                    q = np.linspace(-math.pi / 2, math.pi / 2, 7)
                    k.lathe(np.column_stack([.036 * np.cos(q), .034 * np.sin(q)]), Mat("plastic", g.choice(["#a82c20", "#8fae38", "#d89a2c"]), .3, wear=0, dirt=0), 11, c=(.03 + .06 * (i % 3), -.035 + .06 * (i // 3), z + .03))
    if n == 0:
        sackful(-.17, .02, 6, what="bread"), sackful(.18, -.02, -8, .35, what="leek")
    elif n == 1:                                                                           # a farm box
        W, D, H = .46, .34, .22
        cb = Mat("cardboard", "#b8905c", .9, wear=.2, dirt=.25)
        for s in (-1, 1):
            k.box((0, s * D / 2, H / 2), (W, .006, H), cb, .001), k.box((s * W / 2, 0, H / 2), (.006, D, H), cb, .001)
        k.box((0, 0, H * .62), (W - .01, D - .01, .01), Mat("paper", "#4a3a24", .95, wear=0), 0)
        words(k, "GREEN VALLEY FARM BOX", "ArchivoBlack", .032, "#2f6a3a", 0, -D / 2 - .0035, H * .55, W * .86)
        for i in range(16 if not k.lod else 6):
            x, y = g.uniform(-.19, .19), g.uniform(-.13, .13)
            q, r = np.linspace(-math.pi / 2, math.pi / 2, 7), g.uniform(.026, .040)
            k.lathe(np.column_stack([r * np.cos(q), r * g.uniform(.9, 1.5) * np.sin(q)]), Mat("plastic", g.choice(["#c23a24", "#d8862c", "#8a2f4a", "#c8b070", "#4a2a4a", "#a8b84a"]), .45, wear=0, dirt=.15), 10 if not k.lod else 6, c=(x, y, H * .66 + r * .7))
        for i in range(22 if not k.lod else 6):
            blade(k, (g.uniform(-.2, -.02), g.uniform(-.12, .12), H * .66), g.uniform(0, 360), g.uniform(8, 55), g.uniform(.14, .26), .055, Mat("leaf", g.choice(["#4f7a3a", "#6a9a4a", "#3a5a34"]), .6, wear=0), g.uniform(-30, 30), .6, .3, 5 if not k.lod else 3)
        sackful(.44, .02, 10, .30, .26, .15, "bread")
    elif n == 2:                                                                           # foam box, water, flowers
        f = Mat("foam", "#ecece6", .9, wear=.1, dirt=.25)
        k.box((-.14, 0, .13), (.42, .32, .26), f, .012), k.box((-.14, 0, .28), (.43, .33, .045), f, .012)
        k.box((-.14, -.1665, .15), (.24, .002, .10), Mat("paper", "#f4f0e4", .8, wear=0), .0004), words(k, "KEEP COLD", "ArchivoBlack", .032, "#2f6fb0", -.14, -.1685, .16, .21), k.box((-.14, 0, .3032), (.055, .335, .001), Mat("film", "#c8a86a", .3, wear=0), 0)
        for i in range(6):
            x, y = .24 + .068 * (i % 3), -.05 + .068 * (i // 3)
            k.lathe([(0, 0), (.030, 0), (.032, .01), (.031, .06), (.032, .12), (.028, .155), (.013, .185), (.013, .205), (0, .205)], Mat("plastic", "#c4dcE8".lower(), .1, wear=0, dirt=.05), 11 if not k.lod else 6, c=(x, y, 0)), k.lathe([(0, .222), (.0145, .222), (.0145, .200), (0, .2)], Mat("plastic", "#2f6fb0", .4), 9, c=(x, y, 0))
        k.box((.308, -.016, .10), (.215, .148, .07), Mat("film", "#dfe9ee", .15, wear=0), .012)
        with k.at(-.12, -.02, .345, rz=24, ry=0):
            warped(k, "lathe", lambda V: V[:, [2, 0, 1]], [(0, -.24), (.020, -.24), (.035, -.10), (.095, .10), (.090, .10), (.02, -.06), (0, -.06)], Mat("paper", "#c8a878", .85, wear=0), 14)
            for i in range(17 if not k.lod else 7):
                q = np.array([.10 + g.uniform(0, .05), g.normal(0, .045), .01 + abs(g.normal(0, .035))])
                blooms(k, np.array([q]), np.array([[.9, g.normal(0, .4), .5]]), .030, 7, ("#e8a0b8", "#f0d8a8", "#e07a5a", "#f4ecec"), cup=.35, wide=.7, seed=40 + i, share=1.0, eye="#e8c83a", eye_r=.25)
    else:                                                                                  # milk in a carrier of wire, eggs, a paper
        w = Mat("steel", "#b8bcbe", .3, wear=.3, dirt=.3)
        for z in (.02, .10):
            k.tube([(s * .125, t * .085, z) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))], .003, w, 5, closed=True)
        k.tube(spline([(-.125, 0, .10), (-.11, 0, .30), (0, 0, .34), (.11, 0, .30), (.125, 0, .10)], 4), .0035, w, 5)
        for i in range(6):
            x, y = -.08 + .08 * (i % 3), -.042 + .084 * (i // 3)
            k.lathe([(0, .012), (.032, .012), (.035, .02), (.035, .14), (.017, .19), (.017, .215), (.020, .22), (0, .222)], Mat("ceramic", "#f0eee6", .08, wear=0, dirt=.05), 14 if not k.lod else 7, c=(x, y, 0)), k.lathe([(0, .232), (.021, .230), (.021, .216)], Mat("steel", ("#d8c04a", "#3a6ab0", "#c23a2c")[i % 3], .3), 10, c=(x, y, 0), detail=True)
        with k.at(.32, .02, 0, rz=-12):
            k.box((0, 0, .035), (.30, .105, .07), Mat("cardboard", "#a8a49a", .95, wear=0, dirt=.1), .012), k.box((0, 0, .0715), (.18, .075, .001), Mat("paper", "#f0e4b8", .7, wear=0), .0002), words(k, "EGGS", "ArchivoBlack", .02, "#8a4a1c", 0, -.0535, .035, .09)
        sackful(-.36, .03, -7, .33, .28, .16, "leek")


@kind("photo_booth", 3, {"cafe_inside": .5, "sidewalk_shop": .15}, "street", scale=(1, 1), budget=8000, coarse=1200, lit=True)
def photo_booth(k):
    """four pictures while you wait: a cabin with a stool behind a curtain, strips of old faces beside the slot"""
    n = k.n
    W, D, H = 1.62, .78, 1.98
    c, c2 = k.each([("#a8281e", "#f0e4c4"), ("#2a5a6a", "#f0ece0"), ("#e8e0cc", "#26282a")])
    m = Mat("paint", c, .3, wear=.35, dirt=.3)
    trim = Mat("steel", "#d0d2d4", .25, wear=.2, dirt=.2)
    k.box((-W * .26, 0, .08 + (H - .08) / 2), (W * .48, D, H - .08), m, .012), k.box((0, 0, .04), (W, D, .08), BLACK, .006), k.box((0, 0, H + .02), (W, D, .06), m, .010)
    k.box((0, D / 2 - .015, H / 2), (W, .03, H), m, .006), k.box((W / 2 - .02, 0, H / 2), (.04, D, H), m, .010), k.box((W * .24, 0, .09), (W * .50, D - .05, .02), Mat("rubber", "#26282a", .8), .002)
    k.box((W * .235, D / 2 - .034, H * .56), (W * .48, .008, H * .78), Mat("canvas", "#b8bcb0" if n else "#8a9ab0", .95, wear=0), .001)
    with k.at(0, -D / 2 - .02, H + .17):                                                   # the name, lit from behind
        k.box((0, .04, 0), (W * .96, .13, .26), trim, .010), k.box((0, -.028, 0), (W * .92, .010, .22), Mat("ceramic", "#fff2d4", .3, wear=0, dirt=0, glow=True), .002), words(k, k.each(["PHOTOS", "4 POSES", "PHOTO BOOTH"]), "ArchivoBlack", .14, c if n != 2 else "#a8281e", 0, -.0345, 0, W * .84)
    k.tube([(.02, -D / 2 + .03, H - .06), (W / 2 - .04, -D / 2 + .03, H - .06)], .010, CHROME, 7)
    cu = Mat("fleece", k.each(["#26282e", "#c8862c", "#a8281e"]), .97, wear=0, dirt=.1)       # the curtain, drawn halfway
    k.grid(lambda u, v: np.column_stack([W * .25 + (W / 2 - .05 - W * .25) * u, -D / 2 + .03 + .035 * np.sin(u * 34) * (.6 + .4 * v), H - .07 - (H - .75) * v]), 56 if not k.lod else 12, 4, cu, thick=.004)
    k.tube([(W * .20, .05, .10), (W * .20, .05, .50)], .024, CHROME, 9), k.lathe([(0, 0), (.16, 0), (.17, .02), (.165, .05), (0, .055)], Mat("leather", "#2a2826", .6, wear=.4), 20, c=(W * .20, .05, .50))
    x0, y = -W * .26, -D / 2 - .001
    for i in range(3):                                                                     # strips of faces under glass
        k.box((x0 - .20 + .13 * i, y, 1.36), (.085, .006, .40), Mat("paper", "#ece8e0", .4, wear=0), .001)
        for j in range(4):
            z = 1.36 + .143 - .095 * j
            k.box((x0 - .20 + .13 * i, y - .0036, z), (.070, .001, .082), Mat("paper", ("#8a8c8c", "#a49a8c", "#6a6e74")[(i + j) % 3], .4, wear=0), .0002)
            with k.at(x0 - .20 + .13 * i + .006 * math.sin(i * 3 + j * 5), y - .0042, z, rx=90):
                k.lathe([(0, .0008), (.015, .0008)], Mat("paper", "#d8cfc4", .5, wear=0), 9, c=(0, .010, 0), sy=1.25, detail=True), k.prism([(-.028, -.040), (.028, -.040), (.024, -.018), (.008, -.008), (-.008, -.008), (-.024, -.018)], 0, .0008, Mat("paper", ("#2a2c30", "#4a3a3a", "#e4dccc")[(i * 2 + j) % 3], .5, wear=0), detail=True)
                k.prism([(-.017, .010), (.017, .010), (.016, .026), (.006, .033), (-.006, .033), (-.016, .026)], .0008, .0011, Mat("paper", ("#2a201a", "#6a4a2a", "#1c1a1a")[(i + 2 * j) % 3], .6, wear=0), detail=True)
    k.box((x0 + .24, y - .002, 1.30), (.12, .010, .26), trim, .003), k.box((x0 + .24, y - .008, 1.24), (.050, .004, .09), BLACK, .002), k.box((x0 + .24, y - .008, 1.37), (.060, .004, .012), BLACK, .001)
    words(k, k.each(["$6", "$5", "$8"]), "ArchivoBlack", .045, "#f4f0e0" if n != 2 else "#a8281e", x0 + .24, y - .003, 1.50, .1)
    k.box((x0, y, .72), (.60, .004, .30), Mat("paper", c2, .6, wear=.1), .001), words(k, k.each(["4 FOR YOU", "SIT  SMILE  WAIT", "MAKE A FACE"]), "ArchivoBlack", .075, c if n != 2 else "#f0ece0", x0, y - .0035, .72, .54)


@kind("ticket_booth", 3, {"waterfront": .35}, "street", scale=(1, 1), budget=8200, coarse=1500, lit=True)
def ticket_booth(k):
    """a cabin where boat trips and tours are sold: windows on three sides with a counter, a board with the hours, bunting"""
    n = k.n
    W, D, H = k.each([(1.8, 1.5, 2.35), (1.5, 1.5, 2.45), (2.1, 1.5, 2.30)])
    c, c2 = k.each([("#24507a", "#f0ece0"), ("#c8502c", "#f0ece0"), ("#ece8da", "#24507a")])
    m, t = Mat("wood_paint", c, .5, wear=.5, dirt=.35), Mat("wood_paint", c2, .5, wear=.5, dirt=.35)
    zc = 1.02
    for i in range(8):
        z = .10 + (i + .5) * (zc - .10) / 8
        k.box((0, 0, z), (W, D, (zc - .10) / 8 - .006), m.but(tint=m.tint * k.u(.94, 1.05)), .004, grain=0)
    k.box((0, 0, .05), (W + .04, D + .04, .10), Mat("wood_grey", "#6a5e50", .9), .006), k.box((0, D / 2 - .02, (zc + H) / 2), (W, .04, H - zc), m, .004, grain=2)
    for s in (-1, 1):
        for q in (-1, 1):
            k.box((s * (W / 2 - .04), q * (D / 2 - .04), (zc + H) / 2), (.08, .08, H - zc), t, .005, grain=2)
        k.box((s * (W / 2 - .03), 0, zc + .02), (.06, D, .05), t, .004), k.box((s * (W / 2 - .02), .22, (zc + H) / 2), (.04, .06, H - zc), t, .003), k.box((s * (W / 2 - .02), 0, H - .18), (.05, D, .30), t, .004)
    k.box((0, -D / 2 - .10, zc + .02), (W + .06, .34, .04), t, .008), k.box((0, -D / 2 + .02, H - .18), (W, .05, .30), t, .004), k.box((0, -D / 2 + .03, (zc + H - .33) / 2 + .02), (.05, .04, H - .33 - zc), t, .003)
    k.box((0, 0, H + .04), (W + .44, D + .44, .07), m, .010)
    k.loft([[(-W / 2 - .24, -D / 2 - .24, H + .075), (W / 2 + .24, -D / 2 - .24, H + .075), (W / 2 + .24, D / 2 + .24, H + .075), (-W / 2 - .24, D / 2 + .24, H + .075)], [(-W * .16, -D * .10, H + .46), (W * .16, -D * .10, H + .46), (W * .16, D * .10, H + .46), (-W * .16, D * .10, H + .46)]], Mat("wood_grey", "#5a5650", .95, wear=0, dirt=.4))
    words(k, k.each(["BAY CRUISES", "TOURS", "TICKETS"]), "ArchivoBlack", .19, c if n != 2 else c2.replace("#24507a", "#f0ece0"), 0, -D / 2 - .0055, H - .18, W * .84) if n != 2 else words(k, "TICKETS", "ArchivoBlack", .19, "#f0ece0", 0, -D / 2 - .0055, H - .18, W * .84)
    k.box((0, 0, H - .02), (W - .2, D - .2, .02), Mat("ceramic", "#ffeccc", .3, wear=0, dirt=0, glow=True), .002)
    k.box((-.30, .10, zc + .26), (.42, .04, .28), BLACK, .008), k.box((-.30, .13, zc + .06), (.14, .12, .12), BLACK, .006), k.box((.35, .2, zc + .16), (.4, .3, .22), Mat("cardboard", "#b08a5c", .9), .006), k.box((0, .05, zc + .03), (W - .1, .8, .03), t, .003)
    for i in range(3):                                                                     # leaflets on the counter
        for j in range(4):
            k.box((-W / 2 + .18 + .13 * i, -D / 2 - .17 + .03 * j, zc + .115 + .012 * j), (.10, .004, .15), Mat("paper", ("#3a8ab0", "#e0a83a", "#c8502c")[(i + n) % 3], .5, wear=0), .0005, detail=j > 0)
    with k.at(W / 2 - .28, -D / 2 - .004, .60):                                              # the hours
        k.box((0, 0, 0), (.44, .010, .62), Mat("wood_paint", "#26282a", .8, wear=.2), .002)
        for i, a in enumerate(k.each([["ALCATRAZ LOOP", "10:15", "12:30", "3:45"], ["CITY BY VAN", "9  11  2", "MURALS ON FOOT", "1 PM"], ["SUNSET SAIL", "6:30 PM", "WHALES", "8 AM SAT"]])):
            words(k, a, "PermanentMarker", .052, "#f0ece0" if i % 2 else "#f0c85a", 0, -.0065, .22 - .145 * i, .38)
    y, z = -D / 2 - .23, H - .01
    for _ in (0,):                                                                         # small flags along the eave
        for i in range(22 if not k.lod else 9):
            x = -W / 2 - .18 + (i + .5) * (W + .36) / (22 if not k.lod else 9)
            w = (W + .36) / (22 if not k.lod else 9) * .5
            k.add([(x - w * .8, y, z + .012), (x + w * .8, y, z + .012), (x, y - .01, z - .075)], [[0, 2, 1]], Mat("canvas", ("#c8502c", "#e8b83a", "#3a8ab0", "#f0ece0")[i % 4], .9, wear=0, dirt=.1, cut=True), sharp=20, solid=False)
