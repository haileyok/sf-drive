"""The ninth set, second part: windows of cleaners, bakers, ice cream shops, restaurants, laundries, barbers, galleries, corner stores, bars and bookshops. Fronts look at the street (-y)."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import book, bottle
from recipes_corner import IRON, PINE
from recipes_fauna import ball, flesh
from recipes_goods import BLACK, BRASS, CHROME, OAK, PALE, WHITE, disc, tag, words
from recipes_panes import SILK, WALNUT, WIN, felt, glaze, paint, ring, skirt, table
from recipes_shift import hang


# ------------------------------------------------------------------ cleaners, laundries
@kind("bagged_clothes", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def bagged_clothes(k):
    """what is ready to be fetched: shirts, suits and a long dress in film on a rail, with tickets"""
    n = k.n
    W, H = 1.25, 1.62
    for s in (-1, 1):
        k.tube([(s * W / 2, 0, .06), (s * W / 2, 0, H)], .016, CHROME, 9), k.tube([(s * W / 2, -.24, .06), (s * W / 2, .24, .06)], .014, CHROME, 8)
    k.tube([(-W / 2 - .03, 0, H), (W / 2 + .03, 0, H)], .016, CHROME, 9)
    C = [["#e4e6e8", "#a8c0d8", "#1f2430", "#e8dcc8", "#d8a8b0", "#3a3f48", "#e4e6e8"], ["#1f2430", "#4a4238", "#6a6e72", "#2a3a5a", "#1c1d20", "#8a7a64", "#2f3f36"], ["#a8242a", "#e8e0d0", "#2a5a7a", "#d8a83a", "#1f2023", "#c8708a", "#5a7a5a"], ["#ece8e0", "#ece8e0", "#e0e6ea", "#ece8e0", "#e8e0e4", "#ece8e0", "#e0e6ea"]][n]
    g = np.random.default_rng(n)
    for i in range(7):
        x, turn = -.50 + .167 * i, g.uniform(58, 74)
        L, w = [.78, 1.02, .82, 1.22, .80, 1.05, .78][(i + n) % 7], .23
        with k.at(x, 0, H, rz=turn):
            k.tube([(0, .0, -.075), (0, 0, -.03), (.012, 0, .012), (0, 0, .024), (-.013, 0, .010)], .0022, CHROME, 5)
            seed, c = i * 3 + n, lin(C[i])

            def f(u, v, L=L, seed=seed):      # shoulders that slope, sides that fall; the film clings and stands off again
                a = u * TAU
                s = np.clip(v / .16, 0, 1)
                hw = .045 + (w - .045) * s ** .8 + .035 * v + .012 * np.sin(v * 9 + seed)
                d = (.018 + .045 * s) * (1 + .25 * np.sin(v * 7 + seed)) + .006 * np.sin(a * 6 + seed + v * 4)
                q = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8
                return np.column_stack([np.cos(a) * hw, q * d, -.075 - .10 * (1 - np.abs(1 - 2 * ((u * 2) % 1))) * 0 - L * v])

            def film(u, v, c=c, seed=seed):
                t = .16 + .22 * np.clip(np.sin(u * 37 + v * 5 + seed) * np.sin(v * 13 + u * 9 + seed), 0, 1)
                return np.clip(c * (1 - t)[:, None] + lin("#dfe6ea") * t[:, None], 0, .85)
            k.grid(f, 22 if k.lod == 0 else 10, 14 if k.lod == 0 else 5, Mat("film", "#ffffff", .14, wear=0, dirt=0), closed_u=True, thick=0, tint=film, solid=True)
            k.box((.0, -.052, -.21), (.055, .001, .085), Mat("paper", ["#f0d86a", "#e8a0a8", "#a8d0b0"][i % 3], .8, wear=0, dirt=0), 0), k.box((0, -.053, -.20), (.040, .0006, .006), BLACK, 0, detail=True)


@kind("folding_table", 4, WIN, "laundry", scale=(1, 1), budget=7000, coarse=800)
def folding_table(k):
    """the table of a laundry: towels in stacks, a basket with washing, soap, socks without a partner"""
    n = k.n
    g = np.random.default_rng(n + 1)
    k.box((0, 0, .845), (1.30, .60, .035), paint(["#e6e2d6", "#3a7a8a", "#d8b85a", "#e6e2d6"][n], .3), .006)
    for s in (-1, 1):
        k.box((s * .52, 0, .42), (.05, .44, .82), IRON, .004), k.box((s * .52, 0, .015), (.07, .56, .03), IRON, .004)
    cols = [["#e8e4da", "#a8c0cc", "#7a94a8"], ["#d8a08a", "#e8d8c0", "#a85a4a"], ["#8aa088", "#e6e2d4", "#5a7060"], ["#3a4a6a", "#c8ccd0", "#e8e4da"]][n]
    for i, (x, m, w, d) in enumerate(((-.46, 9, .24, .32), (-.18, 6, .22, .28), (.50, 7, .20, .30))):
        z = .8625
        for j in range(m):
            t = g.uniform(.022, .032)
            k.pillow((x + g.uniform(-.006, .006), .05 + g.uniform(-.008, .008), z + t / 2), (w, d, t), felt(cols[(j // 2 + i) % 3]), t * .48, (4, 5, 1), puff=.002, noise=.004)
            z += t
    with k.at(.17, .04, .8625):      # the basket
        c = glaze(["#d8d4c8", "#c8402c", "#e6e2d6", "#2a6a9a"][n], .4)
        k.loft([np.column_stack([rrect(.34 * s, .30 * s, .06, 4), np.full(20, z)]) for s, z in ((.80, 0), (1, .22), (1.05, .225), (1.05, .24), (.97, .24), (.95, .20), (.78, .012))], c, (True, True), sharp=50)
        for i in range(9):
            a, r = i * 2.4, .085 * math.sqrt((i + .5) / 9)
            k.pillow((r * math.cos(a), r * math.sin(a), .20 + .02 * (i % 3)), (.13, .10, .07), felt((cols + ["#c8a03a", "#8a3a4a"])[i % 5]), .03, (5, 4, 2), puff=.012, noise=.006)
    for i in range(3):
        x, c = .02 + .10 * i - .26, ["#d8702a", "#2a5a9a", "#e8e4da"][(i + n) % 3]
        k.lathe(fillet([(0, .8625), (.036, .8625), (.036, 1.0), (.016, 1.03), (.016, 1.045), (0, 1.045)], .008), glaze(c, .3), 16, c=(x, -.17, 0)), k.lathe([(0, 1.045), (.021, 1.045), (.021, 1.075), (0, 1.078)], glaze("#e8e4da" if i != 2 else "#2a5a9a", .3), 12, c=(x, -.17, 0)), k.box((x, -.2065, .935), (.045, .002, .07), Mat("paper", "#f0ece0", .5, wear=0), 0)
    for i in range(5):
        k.pillow((.30 + .055 * (i % 3), -.18 + .06 * (i // 3), .871), (.045, .13, .016), felt(SILK[(i * 5 + n) % 16]), .007, (2, 5, 1), noise=.006)


# ------------------------------------------------------------------ bakers, ice cream
@kind("wedding_cake", 4, WIN, "window", scale=(.95, 1.05), budget=8200, coarse=900)
def wedding_cake(k):
    """a cake of four tiers on a round table with a cloth: white with pearls, one with flowers down its side, one bare with berries, chocolate"""
    n = k.n
    cloth = Mat("canvas", ["#e6e2d8", "#d8b0b0", "#8a9a8a", "#e6e2d8"][n], .9, wear=0, dirt=.03)
    if n == 2:
        k.lathe(fillet([(0, 0), (.20, 0), (.20, .03), (.04, .06), (.04, .54), (.30, .57), (.30, .60), (0, .60)], .008), WALNUT, 30)
    else:
        def fall(u, v):
            a = u * TAU
            r = .30 + (.05 * v + .028 * v * np.sin(a * 9 + np.sin(a * 2)))
            return np.column_stack([r * np.cos(a), r * np.sin(a), .60 - .585 * v])
        k.grid(fall, 72 if k.lod == 0 else 20, 4, cloth, closed_u=True, sharp=70), k.lathe([(0, .604), (.297, .604), (.302, .598)], cloth, 40)
    k.lathe(fillet([(0, .604), (.06, .604), (.05, .62), (.03, .66), (.21, .68), (.225, .69), (0, .69)], .006), WHITE if n != 3 else BRASS, 32)
    ice = [glaze("#efeae0", .5), glaze("#e8c8c4", .5), Mat("foam", "#c89a5a", .8, wear=0, dirt=0), glaze("#3a1f14", .3)][n]
    z = .69
    g = np.random.default_rng(n)
    for i, (r, h) in enumerate(((.185, .13), (.140, .12), (.100, .11), (.062, .09))):
        if n == 2:
            for j in range(3):
                k.lathe(fillet([(0, z + h * j / 3), (r, z + h * j / 3), (r, z + h * (j + .78) / 3), (0, z + h * (j + .78) / 3)], .004), ice, 34), k.lathe([(0, z + h * (j + .78) / 3), (r * .985, z + h * (j + .78) / 3), (r * .985, z + h * (j + 1) / 3), (0, z + h * (j + 1) / 3)], glaze("#efe8da", .6), 34)
        else:
            k.lathe(fillet([(0, z), (r, z), (r, z + h), (0, z + h)], .006), ice, 40)
        m = int(TAU * r / .026)
        if n in (0, 3) and k.lod == 0:
            for j in range(m):
                a = j * TAU / m
                ball(k, (r * math.cos(a), r * math.sin(a), z + .007), .0088, WHITE if n == 0 else BRASS, 5)
        if n == 0:
            for j in range(8):      # garlands
                a = np.linspace(j, j + 1, 6) * TAU / 8
                k.tube(np.column_stack([(r + .003) * np.cos(a), (r + .003) * np.sin(a), z + h - .012 - .035 * np.sin(np.linspace(0, math.pi, 6))]), .0042, ice, 4)
        z += h
    def rose(p, r, c, out=None):      # petals round a heart; `out` = where it looks to
        with k.at(*p, rz=0 if out is None else math.degrees(out)), k.at(ry=0 if out is None else 68):
            k.lathe([(0, r * .75), (r * .25, r * .82), (r * .42, r * .5), (r * .38, 0)], felt(lin(c) * .62), 6)
            for q in range(5 if k.lod == 0 else 3):
                a = q * TAU / 5
                with k.at(r * .52 * math.cos(a), r * .52 * math.sin(a), r * .36, rz=math.degrees(a)), k.at(ry=-32):
                    k.pillow((0, 0, 0), (r * .72, r * .95, r * .16), glaze(np.clip(lin(c) * k.u(.85, 1.15), 0, .9), .7), r * .07, (1, 2, 1))
    if n == 1:
        for i in range(17):
            t = i / 16
            a, zz = -1.9 + 2.0 * t, .70 + .42 * t
            r = np.interp(zz, [.69, .82, .821, .94, .941, 1.05, 1.051, 1.14], [.185, .185, .140, .140, .100, .100, .062, .062]) + .012
            rose((r * math.cos(a), r * math.sin(a), zz), g.uniform(.020, .031), ["#e8dcd0", "#d88a90", "#a84a5a", "#e8c8b0"][i % 4], a)
    if n == 2:
        for i in range(26):
            j = i % 4
            r, zz = [(.165, .82), (.122, .94), (.083, 1.05), (.03, 1.14)][j]
            a = i * 2.4
            ball(k, (r * math.cos(a), r * math.sin(a), zz + .010), .012, glaze(["#a81a2a", "#2a1f4a", "#c83a4a"][i % 3], .2), 8)
        for i in range(5):
            rose((.03 * math.cos(i * 1.3), .03 * math.sin(i * 1.3), z + .0), .022, "#e8dcc8")
    if n in (0, 1):
        for i in range(4):
            rose((.022 * math.cos(i * 1.57), .022 * math.sin(i * 1.57), z), .024, ["#efe8dc", "#d88a90"][n])
    if n == 3:
        for i in range(7):
            a = i * TAU / 7
            k.tube([(.03 * math.cos(a), .03 * math.sin(a), z), (.05 * math.cos(a), .05 * math.sin(a), z + .09 + .03 * (i % 2))], [.004, .002], BRASS, 5), ball(k, (.05 * math.cos(a), .05 * math.sin(a), z + .092 + .03 * (i % 2)), .010, BRASS, 8)


@kind("gelato_case", 4, WIN, "counter", scale=(1, 1), budget=8300, coarse=900)
def gelato_case(k):
    """an ice cream counter with an open front: two rows of tubs, each heaped and combed, with a flag that says what it is"""
    n = k.n
    W, D = 1.30, .74
    c = [paint("#e6e2d8", .25), paint("#2a6a6a", .25), Mat("wood_finish", "#7a4a2c", .35, wear=.05), paint("#d8909a", .25)][n]
    k.box((0, .04, .44), (W, D - .08, .80), c, .02, (2, 1, 2)), k.box((0, .06, .03), (W - .06, D - .16, .06), BLACK, .004)
    if n in (0, 3):
        for i in range(12):
            k.box((-W / 2 + .06 + i * (W - .12) / 11, -.336, .44), (.05, .012, .70), paint(["#d8909a", 0, 0, "#efe6d8"][n], .3), .004)
    if n in (0, 3):
        k.box((0, -.3405, .54), (.76, .006, .20), c, .002)
    words(k, ["GELATO", "gelato", "Artigianale", "Soft & Slow"][n], "PlayfairDisplay" if n else "Limelight", .10, ["#7a2a2a", "#e8d8a8", "#e8d8a8", "#7a2a3a"][n], 0, -.3445 if n in (0, 3) else -.3315, .52, .62, deep=.004)
    k.box((0, .01, .86), (W + .02, D + .02, .035), CHROME, .006)
    F = ["#f0e6cc", "#d8748a", "#5a3420", "#a8c06a", "#f0d46a", "#e8a04a", "#b8d8c8", "#8a4a6a", "#e8dcc8", "#c89a6a", "#c8d8e8", "#e86a4a"]
    for j in range(2):
        for i in range(6):
            x, y, z = -.525 + .21 * i, -.15 + .30 * j, .885 + .05 * j
            f = lin(F[(i * 5 + j * 7 + n * 3) % 12])
            k.box((x, y, z), (.205, .285, .02), CHROME, .003)

            def heap(u, v, x=x, y=y, z=z, s=i + 7 * j):
                a, b = u * 2 - 1, v * 2 - 1
                h = .085 * np.clip(1 - a ** 4, 0, 1) ** .5 * np.clip(1 - b ** 4, 0, 1) ** .5
                h = h * (1 + .16 * np.sin(b * 11 + 2.2 * np.sin(a * 2.4 + s)) + .20 * vnoise(np.column_stack([a, b, 0 * a + s]), .5, s))
                return np.column_stack([x + a * .097, y + b * .137, z + .010 + h])
            k.grid(heap, 10 if k.lod == 0 else 4, 18 if k.lod == 0 else 5, glaze(f, .35), tint=lambda u, v, f=f, s=i + 7 * j: np.clip(f * (.86 + .28 * vnoise(np.column_stack([u * 2, v * 9, 0 * u + s]), .5, s + 9))[:, None], 0, .9), solid=True, sharp=80)
            if (i + j) % 3 == 0:
                for q in range(6):
                    k.box((x - .05 + .02 * q, y - .04 + .035 * (q % 3), z + .088), (.012, .009, .008), glaze(["#3a1f14", "#a81a2a", "#e8d8a8"][(i + n) % 3], .3), .002, detail=True)
            k.tube([(x + .06, y - .10, z + .06), (x + .06, y - .10, z + .15)], .0016, CHROME, 4), k.box((x + .06, y - .1025, z + .155), (.075, .002, .042), Mat("paper", "#f4f0e4", .7, wear=0, dirt=0), 0), k.box((x + .06, y - .1040, z + .158), (.050, .0006, .007), BLACK, 0, detail=True)
    # the glass: only its edges and its light show
    for s in (-1, 1):
        k.tube(spline([(s * W / 2, -.36, .875), (s * W / 2, -.30, 1.14), (s * W / 2, -.05, 1.26), (s * W / 2, .30, 1.27)], 5), .009, CHROME, 7), k.tube([(s * W / 2, .33, .875), (s * W / 2, .33, 1.27)], .010, CHROME, 7)
    k.tube([(-W / 2, -.355, .90), (W / 2, -.355, .90)], .006, CHROME, 6), k.box((0, .17, 1.275), (W + .02, .36, .014), glaze("#9fb0b0", .04), .003), k.box((0, .12, 1.262), (W - .06, .02, .012), Mat("plastic", "#fff2dc", .4, wear=0, dirt=0, glow=True), 0)
    for i in range(5):
        k.lathe([(.0, 1.285), (.036, 1.285), (.044, 1.335), (.040, 1.335), (.033, 1.29), (0, 1.29)], glaze(["#e8c23a", "#e8e4da", "#d8748a"][i % 3], .3), 14, c=(-.50 + .13 * i, .18, 0))
    for i in range(6):      # cones in a stand
        k.lathe([(0, 1.30), (.026, 1.41), (.023, 1.41), (0, 1.31)], Mat("foam", "#c98f4a", .8, wear=0, dirt=0), 11, c=(.28 + .06 * i, .18 + .04 * (i % 2), 0))
    k.box((.43, .20, 1.33), (.40, .16, .008), CHROME, .002)


# ------------------------------------------------------------------ restaurants
@kind("pasta_rack", 3, WIN, "window", scale=(1, 1), budget=8300, coarse=900)
def pasta_rack(k):
    """fresh pasta over the arms of a wooden rack, nests on a floured board, a machine with a crank"""
    n = k.n
    table(k, 1.10, .52, .56, [OAK, WALNUT, PALE][n])
    P = [Mat("foam", c, .8, wear=0, dirt=0) for c in ("#e0c074", "#a8b070", "#d89a5a", "#e8d49a")]
    k.box((.02, 0, .572), (.92, .42, .024), PALE, .004, grain=0), k.pillow((.14, -.05, .586), (.62, .28, .006), Mat("foam", "#efeae0", .95, wear=0, dirt=0), .002, (6, 4, 1), noise=.02)
    k.lathe(fillet([(0, .584), (.07, .584), (.07, .60), (.012, .61), (.012, 1.10), (0, 1.11)], .005), PALE, 18, c=(-.28, .04, 0))
    for i in range(6):
        a = i * TAU / 6 + .3
        d = np.array([math.cos(a), math.sin(a)])
        z = 1.05 - .045 * (i % 3)
        o = np.array([-.28, .04])
        k.tube([(*o, z), (*(o + d * .24), z)], .006, PALE, 6)
        for j in range(17 if k.lod == 0 else 7):
            t = .05 + .185 * j / (16 if k.lod == 0 else 6)
            e = np.array([-d[1], d[0]])
            q, L, w = o + d * t, k.u(.27, .33), .0036 if k.lod == 0 else .008
            Q = [np.array([*(q + e * s * .008), z + h]) for s, h in ((-1, -L), (-1, 0), (-.5, .008), (.5, .008), (1, 0), (1, -L * k.u(.85, 1)))]
            k.tube([v + [*(e * s * .004 * math.sin(j * 2.1)), 0] for v, s in zip(Q, (-3, -1, 0, 0, 1, 3))], w, P[(i + n) % 4], 4, flat=.4, up=(*d, 0), simplify=False)
    for i in range(9):      # nests
        x, y = .02 + .115 * (i % 4), -.13 + .115 * (i // 4) + .02 * (i % 2)
        if i == 8:
            x = .20
        for j in range(5 if k.lod == 0 else 2):
            r = .038 - .004 * j
            k.tube([(x + r * math.cos(a + j) * (1 + .1 * math.sin(3 * a + j)), y + r * math.sin(a + j), .592 + .006 * j + .003 * math.sin(2 * a + j * 2)) for a in np.linspace(0, TAU, 12, endpoint=False)], .0055, P[(i // 3 + n) % 4], 4, closed=True, up=(0, 0, 1), flat=.7)
    with k.at(.37, .13, .56):
        if n != 1:
            k.box((0, 0, .09), (.20, .07, .15), CHROME, .008), k.box((0, 0, .012), (.21, .15, .02), CHROME, .004), k.tube([(-.095, -.045, .125), (.095, -.045, .125)], .013, CHROME, 12), k.tube([(-.095, -.045, .075), (.095, -.045, .075)], .013, BRASS, 12)
            k.tube([(.10, 0, .10), (.135, 0, .10), (.135, -.07, .16)], .005, CHROME, 6), k.tube([(.135, -.07, .16), (.175, -.07, .16)], .011, BLACK, 9)
        else:
            for i in range(3):
                with k.at(-.12 + .12 * i, 0, 0):
                    bottle(k, "wine", "#4a5a1a", None, "#7a2a1a")


@kind("wine_crates", 4, WIN, "window", scale=(1, 1), budget=7500, coarse=800)
def wine_crates(k):
    """crates with the names of vineyards burnt in, one open with bottles in straw, bottles before them"""
    n = k.n
    T = [("DOMAINE DU MERLE", "TANAGER HILL"), ("CASA ALBORADA", "RIBERA 2019"), ("STONEGULL", "PINOT NOIR"), ("CANTINA SERPEGGI", "ROSSO")]
    ink = "#4a2a18"

    def crate(w, d, h, t, open_=False):
        m = Mat("wood", lin("#cdb084") * k.u(.85, 1.1), .75, wear=.15, dirt=.2)
        for s in (-1, 1):
            k.box((0, s * (d / 2 - .006), h / 2), (w, .012, h), m, .002, grain=0), k.box((s * (w / 2 - .006), 0, h / 2), (.012, d - .024, h), m, .002, grain=1)
        k.box((0, 0, .008), (w - .02, d - .02, .012), m, 0)
        if open_:
            k.pillow((0, 0, h * .60), (w - .03, d - .03, h * .35), Mat("straw", "#c8a860", .95, wear=0), .02, (8, 6, 2), noise=.03)
            for i in range(4):
                with k.at(-w / 2 + .075 + i * (w - .15) / 3, -.05, h * .80 + .012 * (i % 2), rx=4):
                    bottle(k, "wine", ["#1f2a18", "#3a1a1a", "#4a5a2a", "#1f2a18"][i], None, ["#7a1f24", "#c9a24a", "#2a2a2c", "#7a1f24"][i], lie=k.u(-5, 5))
        else:
            k.box((0, 0, h - .006), (w - .026, d - .026, .010), m, .001, grain=0)
        words(k, t[0], "PlayfairDisplay", h * .20, ink, 0, -d / 2 - .001, h * .62, min(w * .82, len(t[0]) * h * .15), deep=.0008), words(k, t[1], "Oswald", h * .11, ink, 0, -d / 2 - .001, h * .36, w * .4, deep=.0008)
        for s in (-1, 1):
            k.box((0, -d / 2 - .0006, h * (.5 + s * .40)), (w * .9, .001, .003), Mat("paint", ink, .7), 0)
    L = [[(-.27, .04, 0, .50, 0), (.26, .03, 0, .50, 1), (-.25, .04, .19, .50, 2), (.27, .04, .19, .48, 3), (-.02, .03, .38, .50, 0)], [(0, .05, 0, .52, 1), (.02, .05, .19, .50, 3), (-.01, .05, .38, .50, 1)], [(-.27, .04, 0, .50, 2), (.27, .02, 0, .50, 2), (-.26, .04, .19, .48, 0), (.28, .02, .19, .50, 2)], [(-.30, .04, 0, .46, 3), (.22, .04, 0, .54, 1), (-.28, .05, .19, .48, 3), (-.27, .05, .38, .46, 2), (.22, .04, .19, .50, 0)]][n]
    top = {(l[0], l[2]) for l in L}
    for x, y, z, w, i in L:
        up = not any(abs(x - a) < .3 and b > z for a, b in top)
        with k.at(x, y, z + .20, rz=k.u(-3, 3)):
            crate(w, .34, .188, T[i], up and (x > 0 or len(L) < 4))
    for s in (-1, 1):
        for t in (-1, 1):
            k.box((s * .44, t * .14, .10), (.05, .05, .20), OAK, .003, grain=2)
    k.box((0, .02, .187), (1.10, .44, .026), OAK, .003, grain=0)
    for i in range(3 if n != 1 else 5):
        with k.at((-.42 + .42 * i) if n != 1 else -.45 + .15 * i + (.30 if i > 1 else 0), -.155, .20):
            bottle(k, "wine", ["#1f2a18", "#3a1a1a", "#c8c49a", "#4a5a2a", "#7a2a3a"][(i + n) % 5], None, ["#7a1f24", "#c9a24a", "#2a2a2c"][i % 3]), k.lathe([(.0378, .055), (.0378, .125)], Mat("paper", ["#e9e2cf", "#1f2226", "#d8c49a"][(i + n) % 3], .8, wear=0, dirt=.05), 18)


@kind("sake_barrels", 3, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def sake_barrels(k):
    """barrels wrapped in straw mats and rope, each with the sign of its brewer; a row of bottles"""
    n = k.n
    straw, rop = Mat("straw", "#cdb478", .95, wear=0, dirt=.05), Mat("canvas", "#d8c48a", .95, wear=0, dirt=.05)

    def barrel(c, sign):
        r, h = .165, .33
        k.lathe([(0, 0), (r * .90, 0), (r * .98, h * .12), (r, h * .5), (r * .98, h * .88), (r * .90, h), (0, h)], Mat("canvas", c, .85, wear=0, dirt=.03), 26, sharp=60)
        for z in (.02, .055, h - .055, h - .02):
            ring(k, r * (.93 if z in (.02, h - .02) else 1.0), z, .010, rop, 26)
        for i in range(10):
            a = i * TAU / 10
            k.tube([(r * 1.0 * math.cos(a + s), r * 1.0 * math.sin(a + s), z) for s, z in ((0, .055), (.31, h * .20))], .005, rop, 4), k.tube([(r * math.cos(a + s), r * math.sin(a + s), z) for s, z in ((0, h - .055), (.31, h * .80))], .005, rop, 4)
        k.lathe([(0, h + .006), (r * .86, h + .002)], straw, 22)
        for a in (0, 1.05, 2.1):
            k.tube([(r * .88 * math.cos(a), r * .88 * math.sin(a), h), (0, 0, h + .02), (-r * .88 * math.cos(a), -r * .88 * math.sin(a), h)], .009, rop, 5)
        # the sign: strokes of a brush, laid round the front
        with k.warp(lambda V: np.column_stack([(r + .0015 + V[:, 1]) * np.sin(V[:, 0] / r), -(r + .0015 + V[:, 1]) * np.cos(V[:, 0] / r), V[:, 2]])):
            ink = Mat("paint", ["#1c1a18", "#a81f1f", "#1f3a6a"][sign % 3], .8, wear=0, dirt=0)
            if sign % 4 == 0:      # a mountain in a ring
                k.tube([(.062 * math.cos(a), 0, h / 2 + .062 * math.sin(a)) for a in np.linspace(0, TAU, 22, endpoint=False)], .006, ink, 4, closed=True, up=(0, 1, 0), flat=.4), k.tube([(-.045, 0, h / 2 - .03), (0, 0, h / 2 + .032), (.045, 0, h / 2 - .03)], .008, ink, 4, flat=.3, up=(0, 1, 0))
            elif sign % 4 == 1:      # a wave
                for j in range(3):
                    k.tube([(x, 0, h / 2 - .035 + .034 * j + .012 * math.sin(x * 70 + j)) for x in np.linspace(-.07, .07, 14)], .0065, ink, 4, flat=.3, up=(0, 1, 0))
            elif sign % 4 == 2:      # a crane in the sun
                k.tube([(.055 * math.cos(a), 0, h / 2 + .01 + .055 * math.sin(a)) for a in np.linspace(0, TAU, 20, endpoint=False)], .016, Mat("paint", "#a81f1f", .8, wear=0, dirt=0), 4, closed=True, up=(0, 1, 0), flat=.12), k.tube(spline([(-.05, 0, h / 2 - .06), (0, 0, h / 2 - .02), (.01, 0, h / 2 + .03), (.03, 0, h / 2 + .06)], 5), .007, ink, 4, flat=.4, up=(0, 1, 0)), k.tube(spline([(0, 0, h / 2 - .02), (.04, 0, h / 2 - .01), (.075, 0, h / 2 + .03)], 5), .009, ink, 4, flat=.4, up=(0, 1, 0))
            else:      # three strokes and a stem
                for zz, w in ((.045, .05), (.01, .038), (-.03, .062)):
                    k.box((0, 0, h / 2 + zz), (w * 2, .002, .013), ink, 0, (4, 1, 1))
                k.box((0, 0, h / 2 + .008), (.013, .0022, .13), ink, 0)
    k.box((0, .02, .22), (1.14 if n != 1 else .80, .42, .44), paint(["#7a1f1c", "#2a2420", "#d8cdb4"][n], .5), .006)
    rows = {0: [[-.36, 0, .36], [-.18, .18]], 1: [[-.18, .18], [0]], 2: [[-.36, 0, .36]]}[n]
    for j, row in enumerate(rows):
        for i, x in enumerate(row):
            with k.at(x, .03, .44 + .335 * j, rz=k.u(-10, 10)):
                barrel(["#ece6d6", "#d8c89a", "#ece6d6"][(i + j) % 3], i + j * 3 + n)
    if n == 2:
        k.box((0, .10, .785), (1.0, .18, .02), WALNUT, .003)
        for i in range(6):
            with k.at(-.38 + .15 * i, .10, .795):
                bottle(k, "wine", ["#2a4a5a", "#5a7a4a", "#c8d0d0"][i % 3], None, "#2a2a2c"), k.lathe([(.0378, .04), (.0378, .15)], Mat("paper", ["#ece6d6", "#1f2226", "#a81f1f"][i % 3], .8, wear=0), 18)


@kind("food_models", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=900)
def food_models(k):
    """dishes made of wax on steps with a red or white cloth, a price before each: bowls of noodles, sushi, fried things, desserts in glasses"""
    n = k.n
    c = Mat("canvas", ["#8a1f22", "#e6e0d2", "#23324a", "#8a1f22"][n], .9, wear=0, dirt=.03)
    for i in range(3):
        k.box((0, .17 - .17 * i, (.88 - .15 * i) / 2), (1.06, .17, .88 - .15 * i), c, .006)
    g = np.random.default_rng(n + 11)
    wax = lambda c, r=.25: glaze(c, r)  # noqa: E731

    def ramen(s):
        b = wax(["#1f2023", "#a81f1f", "#e8e2d4", "#2a4a6a"][s % 4], .15)
        k.lathe([(0, 0), (.035, 0), (.038, .010), (.075, .052), (.072, .052), (.066, .042), (0, .040)], b, 18, sharp=60, least=14), k.lathe([(0, .0455), (.068, .0455)], wax(["#b8783a", "#e0c08a", "#8a4a22"][s % 3], .1), 16, least=12)
        for i in range(6 if k.lod == 0 else 3):
            a = i * 1.05 + g.uniform(-.3, .3)
            k.tube([(.045 * math.cos(a + t) * (1 - .2 * t), .045 * math.sin(a + t) * (1 - .2 * t), .049 + .004 * math.sin(t * 4 + i)) for t in np.linspace(0, 1.8, 5)], .0030, wax("#ead29a"), 4, caps=False)
        for a in (.6, 1.6):
            k.lathe([(0, .004), (.012, .003), (.018, -.003), (0, -.004)], wax("#f0ece0"), 11, c=(.032 * math.cos(a), .032 * math.sin(a), .056)), k.lathe([(0, .0052), (.009, .0045)], wax("#e08a1a", .15), 9, c=(.032 * math.cos(a), .032 * math.sin(a), .056))
        k.box((-.035, .042, .070), (.045, .003, .055), wax("#14201a", .5), .001), k.lathe(fillet([(0, .050), (.022, .050), (.022, .056), (0, .056)], .002), wax("#a86a4a"), 13, c=(-.030, -.024, 0))
        for i in range(8):
            a = i * 2.4
            k.box((.012 * math.sqrt(i) * math.cos(a), .012 * math.sqrt(i) * math.sin(a), .057), (.004, .004, .003), wax("#4a9a3a"), 0, detail=True)

    def sushi(s):
        k.box((0, 0, .012), (.20, .115, .012), WALNUT, .002)
        for t in (-1, 1):
            k.box((t * .07, 0, .004), (.012, .10, .008), WALNUT, 0)
        for i in range(5):
            x = -.076 + .038 * i
            k.pillow((x, .020, .028), (.024, .058, .020), wax("#f2eee2", .6), .008, (2, 4, 1)), k.pillow((x, .018, .042), (.028, .072, .012), wax(["#e0603a", "#b8242a", "#f0d8c0", "#e8b83a", "#e8a08a"][(i + s) % 5], .15), .005, (2, 5, 1), puff=.003)
        for i in range(4):
            k.lathe(fillet([(0, .018), (.013, .018), (.013, .040), (0, .040)], .002), wax("#14201a", .5), 12, c=(-.070 + .032 * i, -.036, 0)), k.lathe([(0, .0408), (.011, .0406)], wax("#f2eee2", .6), 10, c=(-.070 + .032 * i, -.036, 0)), k.lathe([(0, .0415), (.005, .0412)], wax(["#e0603a", "#4a9a3a"][i % 2]), 7, c=(-.070 + .032 * i, -.036, 0))
        ball(k, (.072, -.036, .024), .010, wax("#8ab04a", .6), 8)

    def plate(s):
        k.lathe([(0, .004), (.055, .004), (.088, .014), (.090, .016), (.055, 0), (0, 0)][::-1], WHITE, 18, least=14)
        if s % 2:      # fried prawns, a heap of cabbage
            for i in range(4):
                k.tube(spline([(-.045 + .024 * i, -.035, .016), (-.045 + .024 * i, .0, .024), (-.040 + .024 * i, .040, .018)], 3), [.010, .012, .012, .011, .010, .009, .007][:7], wax("#c98a34", .8), 7), k.pillow((-.038 + .024 * i, .052, .018), (.014, .018, .005), wax("#d8502a"), .002, (2, 2, 1))
            k.pillow((.052, .0, .022), (.045, .06, .025), wax("#c8d89a", .7), .01, (4, 5, 2), noise=.006)
        else:      # curry with rice
            k.pillow((-.032, 0, .020), (.060, .095, .030), wax("#f2eee2", .7), .013, (4, 5, 2), puff=.006, noise=.003), k.pillow((.034, 0, .012), (.070, .100, .014), wax("#8a4a1c", .12), .006, (4, 5, 1), noise=.002)
            for i in range(5):
                k.box((.015 + .014 * (i % 3), -.03 + .018 * i, .022), (.014, .013, .012), wax(["#e07a1a", "#d8b85a", "#5a2a14"][i % 3]), .003)

    def glass(s):
        k.lathe([(0, 0), (.030, 0), (.028, .006), (.006, .014), (.006, .035), (.030, .070), (.036, .135), (.034, .135), (0, .12)], wax(["#c8d8d4", "#e8c8c0"][s % 2], .04), 16, least=12)
        for i, q in enumerate((["#e8dcc0", "#8a2a3a", "#e8dcc0"], ["#5a7a2a", "#f0ece0", "#7aa03a"])[s % 2]):
            k.lathe([(.0315 + .0018 * i, .072 + .02 * i), (.0338 + .0018 * i, .090 + .02 * i)], wax(q, .3), 18)
        for i in range(3):
            ball(k, (.014 * math.cos(i * 2.1), .014 * math.sin(i * 2.1), .142), .019, wax(["#f0e4c8", "#d88a9a", "#6a3a22"][(i + s) % 3], .5), 10)
        ball(k, (0, 0, .166), .008, wax("#b81a24", .1), 8), k.tube([(.016, .004, .15), (.040, .010, .215)], .0035, wax("#c98f4a", .7), 6)
    D = [[ramen, ramen, plate], [sushi, sushi, plate], [ramen, sushi, plate], [plate, glass, glass]][n]
    for i in range(3):
        for j in range(4):
            f = D[(j + i) % 3]
            x, y, z = -.38 + .25 * j + .02 * (i % 2), .17 - .17 * i + .01, .88 - .15 * i
            with k.at(x, y, z, rx=8 if f is not glass else 0, rz=k.u(-12, 12), s_=.92):
                f(i * 4 + j)
            k.box((x + .10, y - .065, z + .012), (.055, .010, .024), Mat("paper", "#f2ecdc", .8, wear=0, dirt=0), 0), k.box((x + .10, y - .0705, z + .014), (.036, .0006, .006), BLACK, 0, detail=True)


@kind("host_stand", 4, WIN, "window", scale=(1, 1), budget=5000, coarse=600)
def host_stand(k):
    """where a restaurant asks its guests to wait: a lectern with a lamp, a book and menus, a sign or a vase"""
    n = k.n
    m = [WALNUT, paint("#1f2e2a"), OAK, paint("#5a1f22")][n]
    W, D, H = .56, .42, 1.06
    k.box((0, 0, H / 2), (W, D, H), m, .008), k.box((0, 0, .04), (W + .04, D + .04, .08), m, .006), k.box((0, 0, H - .02), (W + .05, D + .05, .03), m, .008)
    for s in (-1, 1):
        k.box((s * W * .25, -D / 2 - .003, .55), (W * .40, .012, .74), m, .006), k.box((s * W * .25, -D / 2 - .010, .55), (W * .30, .008, .62), m.but(tint=m.tint * .85), .004)
    k.loft([[(-W / 2, -D / 2, H), (W / 2, -D / 2, H), (W / 2, -D / 2, H + .13), (-W / 2, -D / 2, H + .13)], [(-W / 2, D / 2, H), (W / 2, D / 2, H), (W / 2, D / 2, H + .02), (-W / 2, D / 2, H + .02)]], m, sharp=20)
    with k.at(-.08, .02, H + .082, rx=-14.7):      # the book of tables lies on the slope that looks to who stands behind it
        k.box((0, 0, .008), (.34, .24, .012), Mat("paper", "#ece6d6", .9, wear=0), .003), k.box((0, 0, .003), (.36, .26, .005), Mat("leather", "#3a1f1a", .5), .001)
    k.tube(fillet([(.20, -.13, H + .11), (.20, -.13, H + .34), (.12, -.04, H + .38)], .03), .007, BRASS, 8), k.lathe([(.012, .045), (.05, 0), (.047, 0), (.009, .040)], BRASS, 18, c=(.115, -.03, H + .345)), k.lathe([(0, .010), (.028, .014), (0, .03)], Mat("plastic", "#ffdfae", .5, wear=0, dirt=0, glow=True), 10, c=(.115, -.03, H + .345))
    for i in range(6):
        k.box((-W / 2 - .035 - .012 * i * .3, .0, H - .30 + .0), (.006, .22, .32), Mat("leather", ["#5a1f22", "#1f2e2a", "#3a2a1a", "#23324a"][n], .5), .001) if i == 0 else k.box((-W / 2 - .010 - .008 * i, .0, H - .30), (.006, .22, .32), Mat("leather", ["#5a1f22", "#1f2e2a", "#3a2a1a", "#23324a"][n], .5), .001)
    k.box((-W / 2 - .035, 0, H - .42), (.07, .24, .10), m, .003)
    if n % 2 == 0:
        with k.at(.47, -.02, 0):
            k.lathe(fillet([(0, 0), (.13, 0), (.13, .015), (.012, .03), (.012, 1.05), (0, 1.05)], .004), BRASS, 24)
            k.box((0, -.01, 1.20), (.30, .018, .34), BRASS, .004), k.box((0, -.0195, 1.20), (.27, .002, .31), Mat("paint", "#17181a", .5), 0)
            for i, t in enumerate(("PLEASE", "WAIT TO BE", "SEATED")):
                words(k, t, "PlayfairDisplay", .032, "#e8d8a8", 0, -.0208, 1.275 - .072 * i, [.14, .21, .14][i], deep=.0008)
    else:
        with k.at(.16, .06, H + .045):
            k.lathe([(0, 0), (.035, 0), (.05, .05), (.022, .12), (.026, .14), (.021, .14), (0, .10)], glaze("#d8d0c0" if n == 1 else "#2a4a5a", .2), 18, sharp=180)
            for i in range(7):
                a = i * 2.4
                p = np.array([.07 * math.cos(a), .06 * math.sin(a), .26 + .03 * (i % 3)])
                k.tube([(0, 0, .10), p * [.4, .4, .75], p], .002, Mat("blade", "#4a6a3a", .7, wear=0), 4), ball(k, p, .022, felt(["#d8a83a", "#a83a4a", "#e6dfd0"][(i + n) % 3]), 8, sz=.7)


# ------------------------------------------------------------------ barbers, nails, tattoos
@kind("wig_heads", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=900)
def wig_heads(k):
    """three heads of white foam with hair for sale: a bob, long and dark, curls, pink; on posts of different height"""
    n = k.n
    C = ["#1c1512", "#6a3a1e", "#c8a05a", "#b8405a", "#7a7a80", "#3a5a8a"]
    for i, x in enumerate((-.34, 0, .34)):
        h, c = [.62, .80, .68][(i + n) % 3], lin(C[(i * 2 + n) % 6])
        style = (i + n) % 4
        k.lathe(fillet([(0, 0), (.11, 0), (.11, .02), (.02, .035), (.02, h - .02), (.06, h - .01), (.06, h), (0, h)], .005), [WALNUT, CHROME, BRASS, BLACK][n], 20, c=(x, 0, 0))
        with k.at(x, 0, h, rz=k.u(-16, 16)):
            J = [((0, .012, .0), (0, .010, .085), .052, .044), ((0, .015, .19), (0, -.022, .205), .080, .073), ((0, -.030, .125), (0, -.048, .105), .046, .030), ((0, -.088, .175), (0, -.102, .152), .010, .013)]
            foam = lin("#e8e2d6")

            def skin(V, c=c):      # above the line of the hair the head is dark, so that nothing shines through
                line = np.where(V[:, 1] < -.02, .232 + .12 * np.abs(V[:, 0]) * -4, .150)
                return np.where((V[:, 2] > line)[:, None] & ((V[:, 1] > -.02) | (V[:, 2] > .232))[:, None], c * .55, foam)
            flesh(k, J, Mat("foam", "#ffffff", .6, wear=0, dirt=0), skin, cell=.017, melt=.02, seed=i)
            for s in (-1, 1):
                k.tube([(s * (.031 + .013 * t), -.0865 + .005 * abs(t) + .006 * (s * t > 0) * abs(t), .172 - .004 * (1 - t * t)) for t in (-1, -.4, .4, 1)], .0014, Mat("paint", "#2a1f1c", .6), 4), k.tube([(s * (.032 + .016 * t), -.0900 + .007 * abs(t), .191 + .004 * (1 - t * t)) for t in (-1, -.3, .4, 1)], .0015, Mat("paint", "#4a3428", .7), 4)
            k.pillow((0, -.0840, .1265), (.027, .006, .009), Mat("paint", "#a83a40", .5), .002, (3, 1, 1))
            # hair: strands from the parting over the skull and down; those in front are combed to the side
            m = Mat("canvas", c, .42, wear=0, dirt=0, scale=.6)
            L, N = [.05, .30, .10, .20][style], 46 if k.lod == 0 else 14
            for j in range(N):
                a = -math.pi / 2 + (j + .5) / N * TAU
                front = math.cos(a + math.pi / 2)
                e = np.array([math.cos(a), math.sin(a)])
                b = 1 + .08 * math.sin(j * 2.7)
                top = np.array([.012 * e[0], .0 + .02 * e[1], .286])
                if front > .55 and style == 0:      # a fringe
                    P = [top, np.array([e[0] * .062, -.062, .274]), np.array([e[0] * .088, -.090 * front - .010, .236]), np.array([e[0] * .092, -.096 * front - .006, .206])]
                else:
                    P = [top]
                    if front > .30:
                        s, t = 1 if e[0] > 0 else -1, (front - .30) / .70
                        P += [np.array([s * (.030 + .02 * (1 - t)), -.052 - .022 * t, .272 - .006 * t]), np.array([s * (.072 + .004 * (1 - t)), -.066 - .008 * t, .240 - .008 * t]), np.array([s * .100, -.030 - .020 * t, .190])]
                        q = np.array([s, -.25 - .30 * t])
                    else:
                        P += [np.array([e[0] * .062 * b, .003 + e[1] * .066 * b, .268]), np.array([e[0] * .097 * b, .003 + e[1] * .100 * b, .205])]
                        q = e
                    w = .010 * math.sin(j * 3.3)
                    P += [np.array([q[0] * (.100 + (.03 if style == 2 else .006)) * b, .003 + q[1] * .100 * b + w, .15 - L * .3]), np.array([q[0] * (.092 + (.05 if style == 2 else 0)) * b, .012 + q[1] * .088 * b, .13 - L])]
                P = spline(P, 4)
                if style == 2:
                    t = np.arange(len(P))
                    P = P + np.column_stack([np.cos(t * 1.9 + j) * .010, np.sin(t * 1.9 + j) * .010, 0 * t]) * np.clip(t / 6, 0, 1)[:, None]
                k.tube(P, np.linspace(.0125, .0085, len(P)), m.but(tint=np.clip(c * k.u(.75, 1.3), 0, .85)), 5, flat=.6, simplify=False)


@kind("polish_rack", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=800)
def polish_rack(k):
    """nail polish in a hundred colours on steps of clear plastic, with a hand that shows them; a round stand of colours; creams"""
    n = k.n
    table(k, .84, .42, .56, [paint("#e8c8cc", .3), paint("#e6e2da", .3), WALNUT, paint("#2a2a2e", .3)][n])

    def polish(c, r=.013):
        k.lathe([(0, 0), (r, 0), (r, .030), (r * .5, .036)], glaze(c, .06), 7 if k.lod == 0 else 4, least=4, sharp=60), k.lathe([(r * .55, .034), (r * .55, .066), (0, .067)], BLACK if n != 1 else WHITE, 6 if k.lod == 0 else 4, least=4)
    if n < 3:
        for j in range(5):
            k.box((0, .13 - .060 * j, .56 + (.30 - .055 * j) / 2), (.74, .058, .30 - .055 * j), glaze("#aeb6ba", .06), .002)
            for i in range(16):
                a = lin(SILK[(i + 3 * n) % 16]) * (.35 + .22 * j) + lin("#ffffff") * max(0, j - 2) * .10
                with k.at(-.345 + .046 * i, .13 - .060 * j, .86 - .055 * j):
                    polish(np.clip(a, 0, .9))
        for i in range(3):
            k.lathe([(0, .56), (.028, .56), (.028, .60), (0, .60)], glaze(["#e8c8cc", "#d8c49a", "#a8c0b8"][i], .3), 14, c=(-.30 + .30 * i, -.17, 0)), k.lathe([(0, .60), (.030, .60), (.030, .618), (0, .62)], BRASS, 14, c=(-.30 + .30 * i, -.17, 0))
    else:
        k.lathe(fillet([(0, .56), (.12, .56), (.12, .575), (.01, .585), (.01, 1.16), (0, 1.17)], .004), CHROME, 24, c=(-.16, 0, 0))
        for j in range(5):
            z, r = .62 + .11 * j, .165 - .018 * j
            k.lathe([(0, z - .006), (r, z - .006), (r, z), (0, z)], glaze("#aeb6ba", .06), 26, c=(-.16, 0, 0))
            for i in range(17 - 2 * j):
                a = i * TAU / (17 - 2 * j)
                with k.at(-.16 + (r - .018) * math.cos(a), (r - .018) * math.sin(a), z):
                    polish(np.clip(lin(SILK[(i + j * 2) % 16]) * (.6 + .15 * j), 0, .9))
        # a hand of wax with red nails
        with k.at(.22, 0, .56):
            skin = lin("#d8a888")
            J = [((0, 0, .0), (0, 0, .16), .034, .028), ((0, 0, .17), (0, 0, .235), .036, .040)] + [((-.030 + .020 * i, 0, .25), (-.040 + .027 * i, -.004, .25 + [.075, .092, .088, .068][i]), .0105, .0078) for i in range(4)] + [((.030, -.004, .20), (.066, -.016, .262), .013, .009)]
            flesh(k, J, Mat("ceramic", "#ffffff", .35, wear=0, dirt=0), lambda V: np.tile(skin, (len(V), 1)), cell=.0115, melt=.014, seed=1)
            for i in range(4):
                k.pillow((-.0405 + .0272 * i, -.0105, .252 + [.075, .092, .088, .068][i]), (.011, .004, .019), glaze("#a8121f", .05), .002, (1, 1, 2))
            k.lathe(fillet([(0, 0), (.06, 0), (.06, .02), (0, .02)], .004), WHITE, 20)


@kind("towel_tower", 3, WIN, "window", scale=(1, 1), budget=8400, coarse=800)
def towel_tower(k):
    """rolled towels in a pyramid or on shelves, jars with combs in blue water, lotions"""
    n = k.n
    C = [["#e6e2da"], ["#e6e2da", "#b89a84", "#8a6a54"], ["#1f2226", "#e6e2da"]][n]

    def roll(x, y, z, c, r=.045, L=.26):
        k.tube([(x, y - L / 2, z), (x, y + L / 2, z)], r, felt(c), 10, simplify=False)
        if k.lod == 0:
            S = np.array([((.006 + .0062 * a) * math.cos(a), 0, (.006 + .0062 * a) * math.sin(a)) for a in np.linspace(0, 6.1, 10)])
            k.tube(S + [x, y - L / 2 - .001, z], .0028, felt(lin(c) * .45), 3, simplify=False, caps=False)
    if n == 0:
        table(k, .86, .40, .50, PALE)
        for j in range(5):
            for i in range(6 - j):
                roll((i - (5 - j) / 2) * .093 - .10, .02, .546 + .080 * j, C[0])
        for i in range(2):
            x = .26 + .10 * i
            k.lathe([(0, .50), (.036, .50), (.036, .64), (.034, .67)], glaze(["#1a4a9a", "#2a8a7a"][i], .05), 18, c=(x, -.04, 0)), k.lathe(fillet([(0, .665), (.040, .665), (.040, .685), (.01, .70), (0, .70)], .003), CHROME, 18, c=(x, -.04, 0))
            for q in range(4):
                k.box((x - .015 + .010 * q, -.04, .72 + .008 * q), (.004, .022, .09), BLACK, .001)
    else:
        W = .72
        for s in (-1, 1):
            k.box((s * W / 2, 0, .74), (.025, .32, 1.48), WALNUT if n == 1 else BLACK, .003, grain=2)
        for j in range(5):
            z = .20 + .31 * j
            k.box((0, 0, z), (W, .32, .022), WALNUT if n == 1 else BLACK, .003, grain=0)
            if j == 4:
                break
            if (j + n) % 2 == 0:
                for q in range(2):
                    for i in range(7 - q):
                        roll((i - (6 - q) / 2) * .092, -.01, z + .057 + .079 * q, C[(i + j) % len(C)])
            else:
                for i in range(3):
                    zz = z + .011
                    for q in range(5):
                        k.pillow((-.22 + .22 * i, 0, zz + .016), (.19, .27, .032), felt(C[(i + q // 3) % len(C)]), .015, (2, 2, 1), puff=.002, noise=.003)
                        zz += .033
                for i in range(4):
                    k.lathe([(0, z + .177), (.022, z + .177), (.022, z + .25), (.008, z + .262), (.008, z + .28), (0, z + .28)], glaze(["#6a4a2a", "#e6e2da", "#2a4a3a", "#c9a24a"][i], .2), 12, c=(-.24 + .16 * i, -.05, 0))


@kind("hood_dryer", 3, WIN, "window", scale=(1, 1), budget=7000, coarse=800)
def hood_dryer(k):
    """a chair with a hood that blows warm air, as they had them in salons: mint, pink, black"""
    n = k.n
    c, seat = [(paint("#8ac0b0", .2), "#e6e2d6"), (paint("#d88a9a", .2), "#d88a9a"), (paint("#1f2023", .2), "#a8242a")][n]
    m = Mat("leather", seat, .35, wear=.08, dirt=.08)
    k.lathe(fillet([(0, 0), (.27, 0), (.27, .02), (.05, .05), (.05, .36), (0, .36)], .008), CHROME, 28)
    k.pillow((0, -.02, .42), (.54, .52, .13), m, .05, (7, 7, 2), puff=.02)
    with k.at(0, .24, .47, rx=-12):
        k.pillow((0, .02, .26), (.52, .12, .56), m, .05, (7, 2, 7), puff=.02)
        for i in range(3):
            for j in range(3):
                ball(k, (-.13 + .13 * i, -.052, .13 + .13 * j), .010, BLACK if n == 2 else CHROME, 7)
    for s in (-1, 1):
        k.tube(fillet([(s * .25, .18, .40), (s * .31, .18, .44), (s * .31, .16, .64), (s * .31, -.20, .64), (s * .31, -.23, .44), (s * .25, -.18, .40)], .05), .013, CHROME, 8), k.pillow((s * .31, -.03, .665), (.075, .34, .035), m, .015, (2, 5, 1))
    k.tube(spline([(0, .33, .46), (0, .42, .80), (0, .40, 1.15), (0, .30, 1.36)], 5), .018, CHROME, 9)
    with k.at(0, .02, 1.12, rx=-14):
        P = [(.20, -.10), (.21, -.02), (.20, .08), (.155, .18), (.08, .235), (0, .25)]
        k.lathe(P, c, 30, sharp=180), k.lathe([(.186, -.10), (.190, .06), (.10, .19), (0, .21)][::-1], Mat("steel", "#8a8e90", .3), 24, sharp=180), ring(k, .195, -.10, .010, CHROME, 30)
        k.lathe([(.206, .02), (.212, .025), (.206, .035)], CHROME, 30)
        for i in range(8):
            a = i * TAU / 8
            k.box((.12 * math.cos(a), .12 * math.sin(a), .205), (.02, .02, .008), CHROME, .002, detail=True)
        k.box((.13, .15, .10), (.05, .05, .07), c, .008), k.lathe([(0, 0), (.014, 0), (.014, .012), (0, .012)], BLACK, 12, c=(.13, .15, .135))
    k.tube([(-.16, -.26, .20), (.16, -.26, .20)], .012, CHROME, 8)
    for s in (-1, 1):
        k.tube([(s * .16, -.26, .20), (s * .12, -.10, .34)], .010, CHROME, 7)
    k.box((0, -.10, .507), (.21, .28, .006), Mat("paper", "#d8a83a", .5, wear=0), .001), k.box((0, -.06, .5105), (.16, .12, .001), Mat("paper", "#23407a", .5, wear=0), 0)


@kind("flash_board", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def flash_board(k):
    """drawings for the skin in frames on an easel: hearts, stars, anchors, moons, snakes, daggers"""
    n = k.n
    z0, W, H = .58, .82, .96
    for s in (-1, 1):
        k.beam((s * .30, .02, 0), (s * .30, .08, z0 + H), .04, .025, BLACK, (0, 1, 0)), k.beam((s * .30, .38, 0), (s * .30, .10, z0 + H * .7), .035, .022, BLACK, (0, 1, 0))
    red, blk, blu, yel, grn = (Mat("paint", c, .8, wear=0, dirt=0) for c in ("#a81f24", "#1b1a1c", "#23508a", "#d8a02a", "#3a7a4a"))
    flat = lambda P, m, z=0.0: k.prism(np.asarray(P), .001 + z, .0022 + z, m, 0)  # noqa: E731
    line = lambda P, m=blk, r=.0022: k.tube([(p[0], p[1], .003) for p in P], r, m, 4, simplify=False, flat=.4, up=(0, 0, 1))  # noqa: E731
    pol = lambda a, r: (r * math.cos(a), r * math.sin(a))  # noqa: E731

    def heart(s=1.0, m=red):
        a = np.linspace(0, TAU, 26, endpoint=False)
        P = np.column_stack([.0034 * 16 * np.sin(a) ** 3, .0034 * (13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))])[::-1] * s
        flat(P, m), line(np.vstack([P, P[:1]]))

    def draw(i):
        if i == 0:
            heart(), flat([(-.062, -.014), (.062, .010), (.062, .030), (-.062, .006)], yel, .001), line([(-.062, -.014), (.062, .010), (.062, .030), (-.062, .006), (-.062, -.014)])
        elif i == 1:
            for j, (x, y, r) in enumerate(((0, .0, .050), (-.045, .050, .018), (.046, -.045, .018), (.045, .048, .012))):
                P = [(x + pol(math.pi / 2 + q * TAU / 10, r if q % 2 == 0 else r * .42)[0], y + pol(math.pi / 2 + q * TAU / 10, r if q % 2 == 0 else r * .42)[1]) for q in range(10)]
                flat(P, [blu, yel, red, yel][j]), line([*P, P[0]])
        elif i == 2:
            line([(0, .055), (0, -.045)], blk, .005), line([pol(a, .044) for a in np.linspace(math.pi * 1.08, math.pi * 1.92, 12)], blk, .005), line([(-.026, .032), (.026, .032)], blk, .005), line([(pol(a, .010)[0], .064 + pol(a, .010)[1]) for a in np.linspace(0, TAU, 9)]), line([(.017 * math.sin(t * 9 + .5), .034 - .072 * t) for t in np.linspace(0, 1, 13)], yel, .0032)
        elif i == 3:
            P = [pol(a, .056) for a in np.linspace(.9, TAU - .9, 16)] + [(.022 + pol(a, .044)[0], pol(a, .044)[1]) for a in np.linspace(TAU - 1.35, 1.35, 13)]
            flat(P, yel), line([*P, P[0]])
            for q in range(5):
                flat([(.045 + .012 * (q % 2) + .005 * math.cos(b), -.04 + .02 * q + .005 * math.sin(b)) for b in np.arange(4) * TAU / 4], blk)
        elif i == 4:
            t = np.linspace(0, 1, 26)
            P = np.column_stack([.036 * np.sin(t * 13) * (1 - .3 * t), -.062 + .118 * t])
            line(P, grn, .0062), flat([(P[-1][0] + a, P[-1][1] + b) for a, b in ((-.008, 0), (.008, 0), (.010, .012), (0, .022), (-.010, .012))], grn), line([(P[-1][0], P[-1][1] + .02), (P[-1][0] + .004, P[-1][1] + .032)], red, .0014)
        elif i == 5:
            flat([(-.009, .012), (0, -.066), (.009, .012)], blu), line([(-.009, .012), (0, -.066), (.009, .012)]), flat([(-.030, .012), (.030, .012), (.030, .020), (-.030, .020)], yel), flat([(-.006, .020), (.006, .020), (.006, .052), (-.006, .052)], red), flat([pol(a, .009) + np.array([0, .058]) for a in np.arange(8) * TAU / 8], yel)
            line([(.012, -.03), (.022, -.045)], red, .003)
        elif i == 6:
            for q in range(3):      # a rose
                a = np.linspace(0, TAU, 14, endpoint=False)
                r = .044 - .014 * q
                P = np.column_stack([r * (1 + .10 * np.sin(5 * a + q)) * np.cos(a), .014 + r * (1 + .10 * np.sin(5 * a + q)) * np.sin(a)])
                flat(P, red if q % 2 == 0 else Mat("paint", "#c8505a", .8, wear=0, dirt=0), .0008 * q), line(np.vstack([P, P[:1]]), blk, .0015)
            for s in (-1, 1):
                flat([(0, -.030), (s * .030, -.026), (s * .052, -.046), (s * .020, -.050)][::s], grn)
        elif i == 7:      # an eye
            a = np.linspace(0, math.pi, 12)
            P = np.vstack([np.column_stack([.060 * np.cos(a), .030 * np.sin(a)]), np.column_stack([-.060 * np.cos(a), -.030 * np.sin(a)])[1:-1]])
            line(np.vstack([P, P[:1]]), blk, .003), flat([pol(b, .022) for b in np.arange(16) * TAU / 16], blu), flat([pol(b, .010) for b in np.arange(12) * TAU / 12], blk, .001)
            for q in range(7):
                b = math.radians(30 + 20 * q)
                line([(.066 * math.cos(b), .040 * math.sin(b)), (.082 * math.cos(b), .062 * math.sin(b))], blk, .0018)
        else:      # a swallow
            P = [(-.064, .030), (-.020, .020), (0, .034), (.018, .030), (.026, .022), (.014, .014), (.060, -.022), (.012, -.012), (.004, -.056), (-.006, -.022), (-.020, -.050), (-.016, -.006)]
            flat(P, blu), line([*P, P[0]]), flat([(.006, .022), (.018, .026), (.014, .014)], red, .001)
    with k.at(0, .010, z0, rx=-2.3):
        k.box((0, 0, H / 2), (W, .014, H), paint(["#1f2023", "#7a1f22", "#1f3a3a", "#e6dfd0"][n], .5), .003)
        words(k, ["FLASH", "WALK INS WELCOME", "GOOD LUCK", "SMALL ONES 60"][n], "Rye" if n in (0, 2) else "ArchivoBlack", .050, ["#e6dfd0", "#e6dfd0", "#d8a83a", "#a81f24"][n], 0, -.008, H - .05, [.24, .56, .36, .5][n])
        for j in range(4):
            for i in range(4):
                x, z = -.30 + .20 * i, .11 + .205 * j
                k.box((x, -.010, z), (.178, .008, .182), BLACK if n in (1, 3) else WALNUT, .002), k.box((x, -.0145, z), (.158, .002, .162), Mat("paper", "#ece2c8", .85, wear=0, dirt=.08), 0)
                with k.at(x, -.0150, z, rx=90):
                    draw(((j * 4 + i) * 2 + n * 3) % 9)


# ------------------------------------------------------------------ corner stores, bars
@kind("cigar_boxes", 3, WIN, "window", scale=(1, 1), budget=8000, coarse=800)
def cigar_boxes(k):
    """open boxes of cigars before closed ones, pipes on a rack, lighters"""
    n = k.n
    table(k, .92, .44, .56, WALNUT)
    T = [("DON OSTRA", "#a8242a"), ("LA GAVIOTA", "#2a5a3a"), ("Old Pilot", "#23407a"), ("CORONEL MIRTO", "#c9a24a")]
    cedar = Mat("wood", "#a8683a", .6, wear=.05, dirt=.05)
    for i in range(3):
        for j in range(2):
            x, z = -.30 + .30 * i, .56 + (.06 + .062 * j)
            k.box((x, .13, z + .001), (.27, .15, .060), cedar if (i + j) % 2 else paint(T[(i + j + n) % 4][1], .4), .002), k.box((x, .0545, z), (.18, .001, .034), Mat("paper", "#ece2c8", .8, wear=0), 0), words(k, T[(i + j + n) % 4][0], "PlayfairDisplay", .016, "#5a2a1a", x, .0535, z, .15, deep=.0006)
        k.box((-.30 + .30 * i, .13, .575), (.27, .15, .03), cedar, .002)
    for i in range(3):
        x = -.30 + .30 * i
        with k.at(x, -.09, .56, rz=k.u(-4, 4)):
            for s in (-1, 1):
                k.box((s * .120, 0, .026), (.008, .17, .052), cedar, .001), k.box((0, s * .083, .026), (.248, .008, .052), cedar, .001)
            k.box((0, 0, .015), (.236, .16, .022), cedar, 0)
            for j in range(12):
                y = -.0
                k.tube([(-.106 + .0193 * j, -.070, .036), (-.106 + .0193 * j, .055, .036), (-.106 + .0193 * j, .070, .036)], [.0085, .0085, .006], Mat("leather", lin("#6a3a1e") * k.u(.75, 1.2), .7, wear=0), 7), k.tube([(-.106 + .0193 * j, -.040, .036), (-.106 + .0193 * j, -.022, .036)], .0091, Mat("paper", T[(i + n) % 4][1], .4, .3, wear=0), 7, caps=False)
            with k.at(0, .087, .052, rx=-72):      # the lid with its picture
                k.box((0, .080, .004), (.248, .16, .008), cedar, .001), k.box((0, .080, -.0008), (.22, .135, .0016), Mat("paper", "#e8d8a8", .7, wear=0), 0), k.box((0, .092, -.0020), (.20, .05, .0010), Mat("paper", T[(i + n) % 4][1], .7, wear=0), 0)
    if n != 1:
        k.box((0, .13, .721), (.86, .10, .016), WALNUT, .002)
        for i in range(6):
            with k.at(-.35 + .128 * i, .13, .729, rz=20):
                k.lathe([(0, 0), (.014, .002), (.018, .02), (.016, .042), (.012, .042), (.011, .01), (0, .01)], Mat("wood_finish", ["#4a2414", "#7a3a1c", "#1f1512"][i % 3], .25), 13), k.tube(spline([(.012, 0, .012), (.04, 0, .020), (.075, 0, .050), (.10, 0, .058)], 4), [.008, .007, .0065, .006, .0055, .005, .005, .0045, .004, .004, .004, .004, .004][:len(spline([(0, 0, 0)] * 4, 4))], BLACK, 7)
    else:
        for i in range(5):
            k.lathe(fillet([(0, .713), (.045, .713), (.045, .815), (0, .815)], .004), glaze(["#7a1f22", "#2a3a2a", "#c9a24a", "#23324a", "#5a3a22"][i], .2), 18, c=(-.32 + .16 * i, .13, 0)), k.lathe([(.0455, .735), (.0455, .785)], Mat("paper", "#ece2c8", .8, wear=0), 18, c=(-.32 + .16 * i, .13, 0)), k.lathe([(0, .815), (.047, .815), (.047, .830), (0, .833)], BRASS, 18, c=(-.32 + .16 * i, .13, 0))


@kind("pool_table", 3, WIN, "bars", scale=(1, 1), budget=8000, coarse=800)
def pool_table(k):
    """a bar's pool table with a game on it, cues leaning on the rail"""
    n = k.n
    L, W, H = 2.05, 1.12, .80
    w = [WALNUT, Mat("wood_finish", "#2a1c16", .35, wear=.1), OAK][n]
    f = Mat("fleece", ["#1f6a4a", "#1f4a7a", "#7a1f28"][n], .9, wear=0, dirt=.05)
    k.box((0, 0, H - .055), (L - .16, W - .16, .03), f, 0), k.box((0, 0, H - .16), (L - .08, W - .08, .18), w, .01)
    for s in (-1, 1):
        k.box((0, s * (W / 2 - .045), H - .02), (L, .09, .07), w, .014, grain=0), k.box((s * (L / 2 - .045), 0, H - .02), (.09, W - .17, .07), w, .014, grain=1)
        for t in (-1, 1):      # cushions between the pockets
            k.box((t * (L / 4 - .015), s * (W / 2 - .115), H - .012), (L / 2 - .24, .05, .038), f, .010), k.lathe(fillet([(0, 0), (.055, 0), (.075, .10), (.06, .30), (.085, H - .24), (0, H - .24)], .02), w, 16, c=(s * (L / 2 - .17), t * (W / 2 - .17), 0))
            disc_ = np.array([s * (L / 2 - .085), t * (W / 2 - .085)])
            k.lathe([(0, 0), (.055, 0)], BLACK, 16, c=(*disc_, H + .0158)), ring(k, .058, H + .015, .006, BLACK, 16, disc_)
        k.box((s * (L / 2 - .115), 0, H - .012), (.05, W - .36, .038), f, .010), k.lathe([(0, 0), (.050, 0)], BLACK, 14, c=(0, s * (W / 2 - .075), H + .0158))
        for i in range(6):
            k.lathe([(0, 0), (.006, 0)], WHITE, 4, c=(-L * .39 + i * L * .156, s * (W / 2 - .03), H + .0155))
    B = ["#d8a82a", "#23408a", "#b8242a", "#4a2a6a", "#d8702a", "#1f6a3a", "#6a1f24", "#17181a"]
    z, r = H - .040 + .0285, .0285
    P = [(.42 + .0495 * i, .0286 * 2 * (j - i / 2)) for i in range(5) for j in range(i + 1)] if n != 1 else [(.5, .2), (-.3, .25), (.1, -.28), (.72, -.1), (-.6, -.2), (.3, .05), (-.05, .12), (.62, .30), (-.75, .1)]
    for i, (x, y) in enumerate(P):
        ball(k, (x, y, z), r, glaze(B[(i * 5 + 1) % 8] if i != 4 else B[7], .05), 11)
        if (i * 5 + 1) % 3 == 0:
            k.lathe([(r * .99, -.006), (r * 1.01, 0), (r * .99, .006)], WHITE, 11, c=(x, y, z))
    ball(k, (-.52, .06, z), r, WHITE, 12)
    cue = lambda a, b: k.tube([a, np.asarray(a) + (np.asarray(b) - a) * .55, b], [.0135, .010, .0062], Mat("wood_finish", "#b8864a", .3), 8)  # noqa: E731
    cue((-.40, -W / 2 - .20, .012), (-.30, -W / 2 + .138, 1.43)) if n != 2 else None, cue((-1.05, -.22, H + .030), (.35, -.02, H + .012))
    k.box((.70, W / 2 - .04, H + .026), (.022, .022, .022), glaze("#2a6aa8", .9), .002)


@kind("pinball", 4, WIN, "bars", scale=(1, 1), budget=7500, coarse=800, lit=True)
def pinball(k):
    """a pinball machine: the box with its legs, the field under glass, the lit head"""
    n = k.n
    a, b, c, name = [("#23307a", "#d8702a", "#e8d060", "LUNAR TIDE"), ("#7a1f24", "#e8c23a", "#f0e6d0", "RODEO MOON"), ("#1f5a4a", "#e86a4a", "#e8e0c0", "DEEP DIVER"), ("#3a1f4a", "#3ab0b8", "#e88ab0", "NEON FALCON")][n]
    W, L, z0 = .56, 1.30, .78
    A = paint(a, .3)
    side = [(-L / 2, z0 - .16), (L / 2, z0 - .16), (L / 2, z0 + .26), (-L / 2, z0 + .06)]
    for s in (-1, 1):
        with k.frame(np.array([[0, 0, 1., s * (W / 2 - .01)], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])):
            k.prism(side, -.01, .01, A, .002)
            for i in range(5):
                q = -.45 + .22 * i
                k.prism([(q, z0 - .13), (q + .10, z0 - .13), (q + .16, z0 + .06), (q + .06, z0 + .06)], s * .0105 - .0008, s * .0105 + .0008, paint([b, c][i % 2], .3), 0)
        for t in (-1, 1):
            k.beam((s * (W / 2 - .005), t * (L / 2 - .03), 0), (s * (W / 2 - .005), t * (L / 2 - .03), z0 + (.02 if t < 0 else .1)), .045, .012, CHROME, (0, 1, 0)), k.lathe([(0, 0), (.022, 0), (.018, .02), (0, .02)], BLACK, 10, c=(s * (W / 2 - .005), t * (L / 2 - .03), 0))
    k.box((0, -L / 2 + .008, z0 - .05), (W - .02, .016, .22), A, .002), k.box((0, L / 2 - .008, z0 + .05), (W - .02, .016, .42), A, .002), k.box((0, 0, z0 - .15), (W - .03, L - .03, .012), BLACK, 0)
    k.box((-.10, -L / 2 - .006, z0 - .06), (.16, .012, .14), CHROME, .004), k.box((-.10, -L / 2 - .014, z0 - .03), (.05, .004, .03), Mat("plastic", "#e8a030", .3, wear=0, glow=True), 0), k.lathe([(0, 0), (.012, 0), (.012, .05), (0, .05)], CHROME, 10, c=(.20, -L / 2 - .025, z0 - .02))
    for s in (-1, 1):
        with k.at(s * (W / 2 + .006), -L / 2 + .10, z0 - .02, ry=90 * s):
            k.lathe([(0, 0), (.013, 0), (.013, .010), (0, .012)], paint("#c8242a"), 12)
    # the field
    sl = math.degrees(math.atan(.20 / L))
    with k.at(0, 0, z0 + .06, rx=sl):
        k.box((0, .02, 0), (W - .04, L - .06, .012), Mat("wood_finish", lin(c) * .7, .15, wear=0), 0)
        g = np.random.default_rng(n)
        for i in range(7):
            x, y, r = g.uniform(-.18, .16), g.uniform(-.35, .45), g.uniform(.05, .11)
            k.lathe([(0, .0068), (r, .0068)], paint([b, a, "#e8e0d0"][i % 3], .2), 22, c=(x, y, 0))
        for i in range(3):
            x, y = [(-.10, .22), (.08, .26), (-.01, .10)][i]
            k.lathe([(.022, .006), (.022, .045), (.045, .050), (.045, .058), (.02, .066), (0, .066)], glaze([b, c, "#c8242a"][i], .15), 18, c=(x, y, 0)), k.lathe([(0, .0665), (.028, .0665)], Mat("plastic", lin("#fff0c8") * .8, .3, wear=0, glow=True), 14, c=(x, y, 0))
        for s in (-1, 1):
            k.tube([(s * .10 - .02, -.42, .022), (s * .025 - .02, -.47, .022)], [.012, .007], glaze("#e8e0d0", .3), 8), k.tube([(s * .19 - .02, -.20, .020), (s * .19 - .02, -.34, .020), (s * .11 - .02, -.41, .020)], .004, CHROME, 5), k.tube([(s * .15 - .02, -.18, .025), (s * .15 - .02, -.30, .025), (s * .10 - .02, -.33, .025)], .006, paint("#c8242a"), 5, closed=True, up=(0, 0, 1))
        k.tube(spline([(-.21, .10, .02), (-.22, .35, .06), (-.10, .52, .10), (.10, .52, .10), (.17, .35, .06), (.17, .15, .025)], 5), .014, glaze(c, .08), 6, flat=.5)
        for i in range(12):
            k.lathe([(0, .0085), (.010, .0078)], Mat("plastic", [b, "#f0d060", "#c8242a"][i % 3], .3, wear=0, glow=True), 8, c=(-.14 + .055 * (i % 6) + .01, -.10 - .10 * (i // 6), 0))
        ball(k, (.235, -.46, .022), .0135, CHROME, 10), k.box((.212, .0, .015), (.004, L * .72, .03), WALNUT, 0)
        for i in range(9):
            k.lathe([(0, 0), (.004, .0), (.004, .032), (0, .034)], WHITE, 6, c=(g.uniform(-.2, .18), g.uniform(-.3, .5), .006))
        for s in (-1, 1):
            k.box((s * (W / 2 - .012), 0, .075), (.022, L, .012), CHROME, .002)
        k.box((0, -L / 2 + .02, .072), (W, .05, .02), CHROME, .004)
    # the head
    k.box((0, L / 2 - .10, z0 + .62), (W + .06, .20, .62), A, .008), k.box((0, L / 2 - .10, z0 + .28), (W - .08, .16, .08), BLACK, .004)
    y = L / 2 - .2005
    k.box((0, y, z0 + .66), (W - .02, .006, .48), Mat("plastic", lin(a) * .8 + lin(c) * .12, .1, wear=0, dirt=0, glow=True), .002)
    disc(k, .12, Mat("plastic", lin(c) * .8, .15, wear=0, dirt=0, glow=True), (.08, y - .004, z0 + .70), 30)
    for i in range(4):
        with k.at(-.16 + .05 * i, y - .006, z0 + .56 + .03 * i, rx=90):
            k.prism([(-.10, -.03), (.10, 0), (.12, .035), (-.06, .02)], 0, .002, paint(b, .2), 0)
    words(k, name, "Righteous", .062, c, 0, y - .009, z0 + .84, .46, glow=True, deep=.002)
    k.box((0, y - .004, z0 + .385), (W - .02, .008, .10), BLACK, .002)
    for i in range(4):
        k.box((-.195 + .13 * i, y - .009, z0 + .39), (.105, .002, .035), Mat("plastic", "#e87a20", .3, wear=0, glow=True), 0)


# ------------------------------------------------------------------ books, thrift, gifts
@kind("reading_chair", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=900)
def reading_chair(k):
    """a wing chair with a lamp and a small table with books: green, red leather, patched, blue velvet"""
    n = k.n
    m = [Mat("fleece", "#3a5a44", .9, wear=.05, dirt=.08), Mat("leather", "#6a2620", .45, wear=.2, dirt=.1), Mat("canvas", "#b89a6a", .95, wear=.05, dirt=.1), Mat("fleece", "#2a4468", .8, wear=.02, dirt=.05)][n]
    with k.at(-.22, .04, 0, rz=14):
        k.box((0, .03, .27), (.64, .60, .20), m, .03, (3, 3, 1)), k.pillow((0, -.04, .43), (.50, .56, .15), m, .055, (7, 8, 2), puff=.022, noise=.004)
        with k.at(0, .28, .38, rx=-10):
            k.pillow((0, 0, .36), (.60, .14, .76), m, .06, (7, 2, 9), puff=.02)
            for s in (-1, 1):      # the ears
                k.pillow((s * .30, -.10, .52), (.075, .24, .40), m, .034, (2, 5, 6), puff=.006)
            for i in range(3):
                for j in range(4):
                    if n in (1, 3):
                        ball(k, (-.15 + .15 * i + .0, -.088, .22 + .13 * j), .010, m.but(tint=m.tint * .6), 7)
        for s in (-1, 1):
            k.pillow((s * .32, -.02, .46), (.12, .60, .24), m, .055, (3, 7, 3), puff=.006), k.tube([(s * .33, -.30, .575), (s * .33, .24, .575)], .062, m, 12)
            for y in (-.26, .30):
                k.tube([(s * .27, y, .19), (s * .28, y * 1.05, 0)], [.024, .016], WALNUT, 8)
        k.pillow((.06, .10, .58), (.36, .12, .34), Mat("canvas", ["#d8a83a", "#e0d6c0", "#8a3a2a", "#d8c8b0"][n], .95, wear=0), .05, (6, 2, 6), puff=.03)
    with k.at(.42, -.02, 0):
        k.lathe(fillet([(0, 0), (.14, 0), (.14, .02), (.018, .05), (.018, .50), (.19, .515), (.19, .535), (0, .535)], .006), WALNUT, 28)
        z = .535
        for i in range(4):
            t = k.u(.020, .036)
            book(k, i * 5 + n, .145, .21, t, k.u(-.01, .01), k.u(-.01, .01), z, k.u(-22, 22) + 90, True)
            z += t
        k.lathe([(0, 0), (.032, 0), (.038, .062), (.034, .062), (.030, .008), (0, .008)], WHITE, 16, c=(.12, -.08, .535)), k.tube([(.156, -.08, .588), (.178, -.08, .575), (.170, -.08, .550), (.152, -.08, .548)], .004, WHITE, 6)
    with k.at(.40, .30, 0):
        k.lathe(fillet([(0, 0), (.13, 0), (.13, .018), (.010, .035), (.010, 1.42), (0, 1.42)], .005), BRASS if n != 3 else BLACK, 24)
        k.lathe([(.10, 1.60), (.175, 1.38), (.172, 1.38), (.097, 1.60)], Mat("canvas", ["#e8dcc0", "#d8c49a", "#e8dcc0", "#c8a86a"][n], .8, wear=0, dirt=0, glow=False), 28), k.lathe([(0, 1.44), (.028, 1.46), (0, 1.51)], Mat("plastic", "#ffdca8", .5, wear=0, glow=True), 12)


@kind("coat_stand", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def coat_stand(k):
    """a stand of bent wood with a coat, a hat, a scarf and an umbrella; one bare but for hats, one with bags"""
    n = k.n
    w = [Mat("wood_finish", "#4a2616", .3, wear=.1), BLACK, OAK, Mat("wood_finish", "#4a2616", .3, wear=.1)][n]
    k.tube([(0, 0, .22), (0, 0, 1.70)], .018, w, 10), ball(k, (0, 0, 1.725), .030, w, 12)
    for i in range(4):
        a = i * TAU / 4 + .5
        d = np.array([math.cos(a), math.sin(a), 0])
        k.tube(spline([[0, 0, .62], d * .06 + [0, 0, .42], d * .19 + [0, 0, .22], d * .24 + [0, 0, .015]], 5), .013, w, 7), k.tube(spline([[0, 0, 1.40], d * .07 + [0, 0, 1.52], d * .16 + [0, 0, 1.56], d * .20 + [0, 0, 1.66], d * .16 + [0, 0, 1.72]], 4), .010, w, 7), ball(k, d * .155 + [0, 0, 1.725], .014, w, 8)
        k.tube(spline([d * .035 + [0, 0, 1.36], d * .11 + [0, 0, 1.33], d * .13 + [0, 0, 1.39]], 4), .008, w, 6)
    ring(k, .20, .33, .010, w, 28)
    dirs = [np.array([math.cos(i * TAU / 4 + .5), math.sin(i * TAU / 4 + .5), 0]) for i in range(4)]

    def hat(p, c, r=.085, brim=.055):
        k.lathe([(r + brim, .012), (r + brim * .5, .0), (r, .004), (r * .98, .05), (r * .86, .10), (r * .5, .108), (0, .098)], felt(c), 26, c=p, sharp=60, sy=1.12), k.lathe([(r * 1.015, .010), (r * 1.01, .034)], Mat("canvas", lin(c) * .3, .6, wear=0), 26, c=p, sy=1.12)

    def coat(d, c, L):
        o = d * .17 + [0, 0, 1.655]
        m = Mat("canvas", c, .95, wear=.03, dirt=.05)
        e = np.array([-d[1], d[0], 0])

        def f(u, v):
            a = u * TAU
            t = np.clip(v / .22, 0, 1)
            hw, dp = .035 + .165 * t ** .7 + .05 * v, .030 + .055 * t + .025 * v
            q = 1 + .10 * np.sin(a * 5 + v * 2) * v
            return o + np.outer(np.cos(a) * hw * q, e) + np.outer(np.sin(a) * dp * q + .035 * t, d) + np.column_stack([0 * u, 0 * u, -L * v - .015 * np.sin(a * 3) * v])
        k.grid(f, 34 if k.lod == 0 else 12, 12 if k.lod == 0 else 5, m, closed_u=True, thick=.006, sharp=80)
        for s in (-1, 1):
            k.tube(spline([o + e * s * .13 + d * .04 - [0, 0, .20], o + e * s * .225 + d * .05 - [0, 0, .40], o + e * s * .235 + d * .06 - [0, 0, .68]], 4), [.052, .054, .052, .050, .048, .046, .044, .042, .042][:len(spline([(0, 0, 0)] * 3, 4))], m, 9)
        for i in range(4):
            ball(k, o + d * (.155 + .012 * i) - [0, 0, .30 + .16 * i], .010, BLACK, 7, sy=1)
    C = [("#8a7a5a", "#3a2a22"), ("#23262a", "#7a1f24"), ("#5a6a5a", "#c89a4a"), ("#a8683a", "#23324a")][n]
    if n != 1:
        coat(dirs[3], C[0], 1.02 if n != 2 else .80)
    if n == 1:
        for i, c in enumerate(("#23262a", "#8a6a4a", "#7a1f24", "#c8b89a")):
            hat(dirs[i] * .16 + [0, 0, 1.735], c)
        hat(np.array([0, 0, 1.745]), "#4a5a4a", .08, .045)
    else:
        hat(dirs[1] * .16 + [0, 0, 1.735], C[1])
    sc = dirs[2 if n != 1 else 0]
    e = np.array([-sc[1], sc[0], 0])
    for s, L in ((-1, .62), (1, .50)):      # a scarf
        k.grid(lambda u, v, s=s, L=L: sc * .135 + np.outer((u - .5) * .10 * (.6 + .4 * v) + s * .035, e) + np.outer(.022 + .012 * np.sin(u * 9 + s) * v, sc) + np.column_stack([0 * u, 0 * u, 1.40 - L * v]), 7, 10, Mat("fleece", ["#a8402c", "#d8a83a", "#2a5a7a", "#a8a08a"][n], .95, wear=0), thick=.008, tint=lambda u, v: np.where(((v * 12).astype(int) % 3 == 0)[:, None], lin("#e6dfd0"), lin(["#a8402c", "#d8a83a", "#2a5a7a", "#a8a08a"][n])))
    u = dirs[0] * .165
    k.tube([u + [0, 0, .06], u * .98 + [0, 0, .16], u * .96 + [0, 0, .62], u * .95 + [0, 0, .70]], [.006, .026, .034, .012], Mat("canvas", ["#1f2226", "#2a4a3a", "#7a1f24", "#1f2226"][n], .6, wear=0), 9), k.tube(spline([u * .95 + [0, 0, .70], u * .95 + [0, 0, .84], u * 1.1 + [0, 0, .885], u * 1.25 + [0, 0, .85]], 4), .009, WALNUT, 7)


@kind("candle_table", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=900, lit=True)
def candle_table(k):
    """candles: pillars and tapers in brass, some lit; jars with labels; a tower of colours; saints and flowers of wax"""
    n = k.n
    g = np.random.default_rng(n)
    if n in (0, 2):
        skirt(k, .92, .44, .56, Mat("canvas", ["#3a2a4a", 0, "#d8cdb8"][n], .9, wear=0, dirt=.02), .03, n)
    else:
        table(k, .92, .44, .56, [0, OAK, 0, PALE][n])
    wax = lambda c: glaze(c, .45)  # noqa: E731

    def flame(p):
        k.tube([p, p + np.array([0, 0, .008])], .0012, BLACK, 4), k.lathe([(0, .004), (.0042, .012), (.0025, .024), (0, .034)], Mat("plastic", "#ffc860", .5, wear=0, dirt=0, glow=True), 7, c=p, sharp=180)
    cols = [["#e8dcc0", "#d8c49a", "#7a1f24", "#e8dcc0"], ["#e6dfd0"] * 4, SILK, ["#e8e0d0", "#d88a9a", "#a8b88a", "#d8a83a"]][n]
    if n == 0:
        for i in range(11):
            x, y, r, h = -.38 + .076 * i, .10 * math.sin(i * 2.4) + .02, g.uniform(.022, .038), g.uniform(.09, .24)
            k.lathe([(0, .565), (r, .565), (r, .565 + h - .004), (r * .8, .565 + h), (r * .5, .565 + h - .006), (0, .565 + h - .010)], wax(cols[i % 4]), 16, c=(x, y, 0))
            for q in range(3):
                a = g.uniform(0, TAU)
                k.tube([(x + r * math.cos(a), y + r * math.sin(a), .565 + h - .003), (x + r * 1.04 * math.cos(a), y + r * 1.04 * math.sin(a), .565 + h * g.uniform(.4, .8))], [.003, .0045], wax(cols[i % 4]), 5)
            if i % 2 == 0:
                flame(np.array([x, y, .565 + h - .010]))
        for s in (-1, 1):
            k.lathe(fillet([(0, .565), (.05, .565), (.045, .58), (.008, .60), (.008, .86), (.03, .87), (.012, .88), (.012, .90), (0, .90)], .003), BRASS, 18, c=(s * .16, -.13, 0)), k.lathe([(.0095, .88), (.008, 1.12), (0, 1.125)], wax("#e8dcc0"), 9, c=(s * .16, -.13, 0)), flame(np.array([s * .16, -.13, 1.122]))
    elif n == 1:
        for j in range(2):
            for i in range(5):
                for q in range(2 if j else 1):
                    x, y, z = -.34 + .17 * i, .10 - .17 * j, .56 + .094 * q
                    c = ["#8a6a4a", "#3a4a3a", "#c8c0b0", "#6a2a2a", "#23324a"][(i + j + q) % 5]
                    k.lathe(fillet([(0, z), (.042, z), (.042, z + .085), (.038, z + .085), (.037, z + .065), (0, z + .065)], .003), glaze(c, .1), 18, c=(x, y, 0)), k.lathe([(.0427, z + .018), (.0427, z + .062)], Mat("paper", "#ece6d6", .85, wear=0), 18, c=(x, y, 0))
                    if not j:
                        flame(np.array([x, y, z + .065]))
        k.box((0, -.196, .592), (.34, .006, .062), Mat("paper", "#ece6d6", .85, wear=0), .001), words(k, "COAL HOLLOW CANDLES", "PlayfairDisplay", .020, "#3a2a1a", 0, -.1995, .592, .29, deep=.0008)
    elif n == 2:
        for j in range(4):
            k.lathe([(0, .565 + .085 * j), (.20 - .042 * j, .565 + .085 * j), (.20 - .042 * j, .575 + .085 * j), (0, .575 + .085 * j)], PALE, 28)
            m = 16 - 3 * j
            for i in range(m):
                a, r = i * TAU / m, .175 - .042 * j
                k.lathe([(.0105, .575 + .085 * j), (.0085, .575 + .085 * j + .20), (0, .575 + .085 * j + .208)], wax(cols[(i + j * 2) % 16]), 7, c=(r * math.cos(a), r * math.sin(a), 0))
        for s in (-1, 1):
            for q in range(4):
                k.lathe([(0, .565 + .034 * q), (.040, .565 + .034 * q), (.040, .597 + .034 * q), (0, .597 + .034 * q)], wax(cols[(q * 3 + (s > 0) * 5) % 16]), 16, c=(s * .33, -.05, 0))
    else:
        for i in range(5):
            x, y = -.34 + .17 * i, .08 * (-1) ** i
            c = cols[i % 4]
            k.lathe([(.02, .56), (.018, .60), (0, .60)], wax("#a8b88a"), 10, c=(x, y, 0))
            for q in range(3):
                for p in range(6):
                    a = p * TAU / 6 + q * .5
                    with k.at(x + (.012 + .016 * q) * math.cos(a), y + (.012 + .016 * q) * math.sin(a), .625 - .008 * q, rz=math.degrees(a), ry=-58 + 22 * q):
                        k.pillow((.012, 0, 0), (.044, .032, .006), wax(np.clip(lin(c) * (1.1 - .12 * q), 0, .85)), .0028, (2, 1, 1))
            if i % 2 == 0:
                flame(np.array([x, y, .632]))
        for i in range(4):
            x = -.27 + .18 * i
            k.lathe([(0, .56), (.030, .56), (.030, .76), (.027, .76), (.026, .72), (0, .72)], glaze(["#c8d8d8", "#e8d0a0", "#d8a0a8", "#a8c8b0"][i], .08), 16, c=(x, -.15, 0), least=12), k.box((x, -.1815, .655), (.036, .002, .10), Mat("paper", ["#23407a", "#a8242a", "#c9a24a", "#2a5a3a"][i], .6, wear=0), 0), k.lathe([(0, .012), (.012, .0), (0, -.012)], BRASS, 10, c=(x, -.183, .675), sy=.1)


@kind("crystal_tray", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def crystal_tray(k):
    """stones that people collect: halves of geodes, points of quartz, slices, tumbled ones in dishes, on steps of slate or wood"""
    n = k.n
    g = np.random.default_rng(n + 21)
    m = [WALNUT, Mat("concrete", "#3a3c40", .8, wear=.1), PALE, WALNUT][n]
    for i in range(3):
        k.box((0, .14 - .14 * i, (.86 - .13 * i) / 2), (.94, .14, .86 - .13 * i), m, .004)
    V = ["#6a3a9a", "#d8dcdc", "#d88a9a", "#3a8a7a", "#d8a02a", "#2a4a9a", "#e8e4da", "#7a5a3a"]

    def point(p, L, r, c, tilt=0.0, az=0.0):
        with k.at(*p, rz=az), k.at(ry=tilt):
            k.lathe([(r, -r * .5), (r * .94, L * .72), (0, L)], glaze(np.clip(lin(c) * g.uniform(.7, 1.35), 0, .9), .05), 6, sharp=20, least=5, a0=g.uniform(0, 60))
    for i in range(3):
        for j in range(5):
            x, y, z = -.37 + .185 * j, .14 - .14 * i, .86 - .13 * i
            t, c = (i * 5 + j * 3 + n) % 5, V[(i * 3 + j * 2 + n) % 8]
            if t == 0:      # a geode, its hollow to the street
                R = g.uniform(.055, .070)
                with k.at(x, y + .01, z + R * .88, rx=78, rz=0):
                    k.lathe([(R * .80, .0), (R, .004), (R * .98, -R * .35), (R * .6, -R * .75), (0, -R * .85)], Mat("concrete", "#6a6258", .95, wear=0, dirt=.2), 18, sharp=180, sy=.92), k.lathe([(0, -R * .45), (R * .5, -R * .25), (R * .80, .0)], glaze(lin(c) * .5, .15), 16, sy=.92)
                    for q in range(26 if k.lod == 0 else 7):
                        a, r = q * 2.4, R * .72 * math.sqrt((q + .5) / 26 if k.lod == 0 else (q + .5) / 7)
                        point((r * math.cos(a), r * math.sin(a) * .92, -R * .42 + r * .42), g.uniform(.014, .024), .0052, c, -30 * r / R, math.degrees(a))
            elif t == 1:      # a cluster
                for q in range(9):
                    a = q * 2.4
                    point((x + .014 * math.sqrt(q) * math.cos(a), y + .012 * math.sqrt(q) * math.sin(a), z), g.uniform(.05, .10) * (1 - .05 * q), g.uniform(.007, .012), c, 7 * math.sqrt(q), math.degrees(a))
            elif t == 2:      # a tower that somebody cut
                k.loft([np.column_stack([np.array(circle(.026 * s, 6))[:, :2] + [x, y], np.full(6, z + h)]) for s, h in ((1.05, 0), (.85, .13), (0.02, .175))], glaze(c, .04), sharp=20)
                point((x + .055, y - .01, z), .07, .014, V[(j + 4) % 8])
            elif t == 3:      # a slice on a stand
                a = np.linspace(0, TAU, 22, endpoint=False)
                for q, (s, cc) in enumerate(((1, "#6a5a4a"), (.90, c), (.68, "#e0d8c8"), (.48, c), (.22, "#e8e4da"))):
                    r = .058 * s * (1 + .10 * np.sin(2 * a + j) + .06 * np.sin(3 * a))
                    with k.at(x, y - .0012 * q, z + .066, rx=80):
                        k.prism(np.column_stack([r * np.cos(a), r * np.sin(a)]), -.003, .003 + .0004 * q, glaze(np.clip(lin(cc) * (1 + .2 * q), 0, .85), .06), 0)
                k.tube([(x - .03, y - .02, z + .003), (x - .02, y + .02, z + .03), (x + .02, y + .02, z + .03), (x + .03, y - .02, z + .003)], .0022, BRASS, 5)
            else:      # a dish of tumbled ones
                k.lathe([(0, z), (.040, z), (.060, z + .022), (.057, z + .022), (.038, z + .006), (0, z + .005)], Mat("wood", "#8a5a34", .4), 18, c=(x, y, 0))
                for q in range(12 if k.lod == 0 else 4):
                    a, r = q * 2.4, .038 * math.sqrt((q + .5) / 12)
                    ball(k, (x + r * math.cos(a), y + r * math.sin(a), z + .016 + .006 * (q % 2)), g.uniform(.009, .013), glaze(np.clip(lin(V[(q + j) % 8]) * g.uniform(.8, 1.2), 0, .85), .08), 7, sz=.75)
            if (i + j) % 2 == 0:
                k.box((x + .055, y - .058, z + .010), (.045, .008, .020), Mat("paper", "#f0ead8", .85, wear=0), 0), k.box((x + .055, y - .0625, z + .011), (.028, .0006, .004), BLACK, 0, detail=True)


@kind("mask_stand", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=900)
def mask_stand(k):
    """masks on poles: with a beak, a cat, sun and moon, foxes; ribbons and feathers"""
    n = k.n
    g = np.random.default_rng(n)
    C = [("#e8e0d0", "#c9a24a"), ("#1f2023", "#c9a24a"), ("#a8242a", "#e8dcc0"), ("#2a5a7a", "#c9a24a"), ("#e8e0d0", "#a8242a")]

    def mask(sort, c, d):
        base, gold = glaze(c, .3), Mat("paint", d, .3, .4, wear=.05)

        def f(u, v):      # half an ellipsoid with a brow, a nose and cheeks
            a, b = (u - .5) * 2.7, (v - .5) * 2.5
            z = .118 * np.sin(b * 1.12)
            x = .090 * np.sin(a) * np.sqrt(np.clip(1.03 - (z / .118) ** 2, 0, 1)) ** .8
            y = -.070 * np.clip(np.cos(a), 0, 1) ** .8 * np.clip(np.cos(b), .0, 1) ** .6
            nose = np.exp(-((x / .014) ** 2) - ((z + .005) / .034) ** 2)
            eye = np.exp(-(((np.abs(x) - .033) / .014) ** 2) - ((z - .025) / .010) ** 2)
            return np.column_stack([x, y - .020 * nose + .012 * eye, z])
        k.grid(f, 18 if k.lod == 0 else 8, 20 if k.lod == 0 else 8, base, thick=.004, sharp=80, tint=lambda u, v: np.where(((np.abs(u - .5) < .10) & (v > .72))[:, None], lin(d), lin(c)))
        for s in (-1, 1):
            with k.at(s * .033, -.0645 + .012, .025, rx=90, rz=0), k.at(rz=-s * 8, ry=-s * 24):
                k.lathe([(0, .0035), (.0145, .0035)], Mat("paint", "#0c0b0b", .9, wear=0), 12, sy=.55), k.tube([(.0165 * math.cos(a), .0092 * math.sin(a), .0035) for a in np.linspace(0, TAU, 14, endpoint=False)], .0018, gold, 4, closed=True, up=(0, 0, 1))
        if sort == 0:      # the beak
            k.tube(spline([(0, -.070, .004), (0, -.120, -.004), (0, -.170, -.030), (0, -.200, -.070)], 4), [.024, .022, .020, .018, .016, .014, .012, .010, .008, .007, .006, .004, .003][:len(spline([(0, 0, 0)] * 4, 4))], base, 10)
        elif sort in (1, 3):      # ears; whiskers
            for s in (-1, 1):
                k.lathe([(.030, 0), (.022, .03), (0, .078 if sort == 3 else .055)], base, 10, c=(s * .046, -.022, .092), sy=.45), k.lathe([(.018, 0), (0, .05 if sort == 3 else .036)], paint(d), 8, c=(s * .046, -.030, .094), sy=.4)
                for q in range(3):
                    k.tube([(s * .020, -.070, -.030 - .006 * q), (s * .085, -.080, -.022 - .014 * q)], .0014, gold, 4)
            k.pillow((0, -.090, -.012), (.018, .010, .012), BLACK, .004, (2, 1, 1))
        elif sort == 2:      # rays
            for q in range(15):
                a = q * TAU / 15
                k.loft([[(math.cos(a + t) * .080 * 1.0, -.006 + y, math.sin(a + t) * .112) for t, y in ((-.12, 0), (.12, 0), (.12, .006), (-.12, .006))], [(math.cos(a + t) * (.125 + .02 * (q % 2)), -.004 + y, math.sin(a + t) * (.155 + .02 * (q % 2))) for t, y in ((-.01, 0), (.01, 0), (.01, .004), (-.01, .004))]], gold, sharp=30)
        k.tube([(-.020, -.078, -.055), (0, -.082, -.060), (.020, -.078, -.055)], .0045, paint("#a8242a" if c != "#a8242a" else "#e8dcc0"), 6)
        if sort in (0, 4):      # feathers over the brow
            for q in range(7):
                a = -.9 + .3 * q
                p = np.array([.055 * math.sin(a), -.020, .10])
                e = np.array([.17 * math.sin(a), .02, .10 + .15 * math.cos(a)])
                k.tube(spline([p, (p + e) / 2 + [0, -.015, .01], e], 4), [.006, .012, .016, .018, .018, .016, .012, .008, .003][:len(spline([(0, 0, 0)] * 3, 4))], felt([d, "#7a1f4a", "#23407a"][q % 3]), 5, flat=.16, up=(0, 1, 0))
    for i, x in enumerate((-.36, -.12, .12, .36)):
        h = [.92, 1.14, .98, 1.18][(i + n) % 4]
        k.lathe(fillet([(0, 0), (.10, 0), (.10, .015), (.010, .03), (.010, h), (0, h)], .004), BLACK, 18, c=(x, .05 * (-1) ** i, 0))
        with k.at(x, .05 * (-1) ** i, h, rz=-x * 26):
            mask((i + n) % 5, *C[(i * 2 + n) % 5])
            for s in (-1, 1):
                if (i + n) % 2:
                    k.tube(spline([(s * .078, .0, .02), (s * .100, .010, -.12), (s * .080, .015, -.28), (s * .105, .010, -.40)], 4), .008, felt(C[(i * 2 + n) % 5][1]), 4, flat=.12, up=(0, 1, 0))


@kind("pet_bed", 4, WIN, "window", scale=(1, 1), budget=6000, coarse=700)
def pet_bed(k):
    """beds for animals on a box: round and shaggy, a basket, a small sofa, a tent; bones, balls, a leash"""
    n = k.n
    k.box((0, 0, .24), (.92, .60, .48), [PALE, paint("#2a5a5a"), PALE, paint("#d8c8a8")][n], .006)
    with k.at(-.06, .03, .48):
        if n == 0:
            m = felt("#b8aca0")
            def fur(u, v):      # long pile: hummocks that lie anyhow
                a, b = u * TAU, v * TAU
                p = np.column_stack([np.cos(a) * 3.2, np.sin(a) * 3.2, b])
                q = .070 + .020 * vnoise(np.column_stack([np.cos(a) * (3 + np.cos(b)), np.sin(a) * (3 + np.cos(b)), np.sin(b)]), .5, 3) + .008 * np.sin(a * 41 + 5 * np.sin(b * 3))
                return np.column_stack([(.215 + q * np.cos(b)) * np.cos(a), (.215 + q * np.cos(b)) * np.sin(a), .072 + q * np.sin(b)])
            k.grid(fur, 90 if k.lod == 0 else 20, 18 if k.lod == 0 else 7, m, closed_u=True, solid=True, sharp=100, tint=lambda u, v: np.clip(lin("#b8aca0") * (.70 + .5 * vnoise(np.column_stack([np.cos(u * TAU) * (3 + np.cos(v * TAU)), np.sin(u * TAU) * (3 + np.cos(v * TAU)), np.sin(v * TAU)]), .35, 5))[:, None], 0, .85))
            k.pillow((0, 0, .045), (.34, .34, .07), felt("#d8cfc2"), .03, (6, 6, 1), noise=.006)
        elif n == 1:
            for i in range(6):
                r = .235 + .008 * i
                k.tube([(r * 1.15 * math.cos(a), r * math.sin(a) * .88, .02 + .028 * i - (.05 * i / 5 * max(0, -math.sin(a)) ** 2)) for a in np.linspace(0, TAU, 30, endpoint=False)], .017, Mat("straw", "#a8804a", .9, wear=0), 6, closed=True, up=(0, 0, 1))
            k.lathe(fillet([(0, .012), (.225, .012), (.235, .075), (.10, .100), (0, .100)], .012), Mat("canvas", "#c8402c", .95, wear=0), 26, sy=.76, sharp=180)
        elif n == 2:
            m = Mat("fleece", "#4a5a7a", .9, wear=0)
            k.box((0, 0, .06), (.58, .38, .08), m, .015), k.pillow((0, -.02, .125), (.44, .32, .07), m, .028, (7, 5, 1), puff=.01), k.pillow((0, .165, .20), (.56, .07, .24), m, .03, (7, 1, 3), puff=.006)
            for s in (-1, 1):
                k.pillow((s * .265, -.01, .16), (.075, .36, .15), m, .032, (1, 5, 2)), [k.tube([(s * .25, y, .02), (s * .25, y, 0)], .014, WALNUT, 7) for y in (-.15, .15)]
            k.pillow((.14, .09, .20), (.15, .06, .13), Mat("canvas", "#d8a83a", .9, wear=0), .025, (3, 1, 3), puff=.012)
        else:
            P = [(s * .23, t * .20) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for i, p in enumerate(P):
                k.tube([(*p, 0), (-p[0] * .10, -p[1] * .10, .62)], .007, PALE, 6)
            c = Mat("canvas", "#e0d6c0", .95, wear=0, cut=False)
            for i in (1, 2, 3):
                a, b = np.array([*P[i], .01]), np.array([*P[(i + 1) % 4], .01])
                k.grid(lambda u, v, a=a, b=b: (a[None] * (1 - u)[:, None] + b[None] * u[:, None]) * (1 - v)[:, None] * [1, 1, 0] + np.column_stack([0 * u, 0 * u, .01 + .54 * v]), 4, 6, c, thick=.003)
            for s in (-1, 1):      # the front is drawn aside
                a, b = np.array([s * .23, -.20, .01]), np.array([s * .15, -.21, .02])
                k.grid(lambda u, v, a=a, b=b: (a[None] * (1 - u)[:, None] + b[None] * u[:, None]) * (1 - v)[:, None] * [1, 1, 0] + np.column_stack([0 * u, .012 * np.sin(u * 14), .01 + .54 * v]), 6, 6, c, thick=.003)
            k.pillow((0, 0, .04), (.40, .34, .07), felt("#8a9a8a"), .03, (6, 5, 1), puff=.01)
    with k.at(.32, -.20, .492, rz=25):      # a bone
        b = Mat("foam", "#e8dcc4", .8, wear=0)
        k.tube([(-.05, 0, .010), (.05, 0, .010)], .010, b, 8), [ball(k, (s * .058, t * .010, .011), .013, b, 8) for s in (-1, 1) for t in (-1, 1)]
    ball(k, (.36, -.02, .512), .032, felt("#c8d83a"), 12), ball(k, (-.40, -.22, .505), .025, glaze("#c8242a", .4), 12)
    k.tube(spline([(.38, .16, .485), (.30, .22, .485), (.36, .26, .486), (.42, .20, .487), (.34, .15, .489), (.29, .20, .491)], 5), .006, Mat("canvas", "#23407a", .8, wear=0), 4, flat=.3, up=(0, 0, 1))
