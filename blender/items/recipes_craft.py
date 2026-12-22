"""The thirteenth set, second part: what one sees at work through the panes of small shops: an oven, a machine for soft ice, a counter for tea with pearls, meat and fish on ice, spits, sacks of spice, a cooler full of flowers;
chairs for feet and for teeth, a potter's wheel, a sewing table, a loom, strings and a grand piano, amplifiers, glass tanks with moss, white models of houses. Which shop has what: SHOWS in pipeline/items_windows.py."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise
from itemparts import card, sprig
from recipes_corner import PINE, ROPE
from recipes_life import ball
from recipes_goods import BLACK, BRASS, CHROME, OAK, PALE, words
from recipes_panes import WALNUT, felt, glaze, ring, table

WIN = {"shop_window": 0}
STEEL = Mat("steel", "#b4b7b6", .32, wear=.12, dirt=.15)
RUB = Mat("rubber", "#1c1c1d", .8, wear=0, dirt=.2)
paint = lambda c, r=.4: Mat("paint", c, r, wear=.03, dirt=.08)  # noqa: E731


def edges(k, w, d, z0, z1, m, r=.008, y=0.0):
    """the frame of a glass box: glass itself can't be drawn, its edges tell of it"""
    for s in (-1, 1):
        for t in (-1, 1):
            k.box((s * w / 2, y + t * d / 2, (z0 + z1) / 2), (r * 2, r * 2, z1 - z0), m, .002)
        k.box((s * w / 2, y, z1), (r * 2, d, r * 2), m, .002), k.box((0, y + s * d / 2, z1), (w, r * 2, r * 2), m, .002)


@kind("pizza_oven", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=1100, lit=True)
def pizza_oven(k):
    """a dome with small tiles, fire behind its mouth, logs below and a peel that leans on it"""
    c = k.each(["#a83a26", "#d8d2c2", "#2f4a4a", "#c98a2c"])
    T, R = glaze(c, .22), .62
    k.box((0, .08, .43), (1.30, 1.20, .06), Mat("concrete", "#a59d90", .8, wear=.1, dirt=.2), .006)
    for s in (-1, 1):
        k.box((s * .58, .08, .20), (.12, 1.16, .40), Mat("terracotta", "#8a5a44", .9, wear=.1, dirt=.25), .006)
    k.box((0, .64, .20), (1.1, .06, .40), Mat("terracotta", "#7a4c3a", .9, dirt=.25), .004)
    for i in range(9):
        x, z = -.40 + .20 * (i % 5) + (.10 if i > 4 else 0), .07 + .125 * (i // 5)
        with k.at(x, -.05, z, rx=90):
            k.lathe([(0, -.42), (.062, -.42), (.064, -.40), (.064, .36), (.060, .38), (0, .38)], Mat("wood", k.pick("#8a6a48 #7a5a3a #9a7a54"), .95, wear=0, dirt=.2), 11), k.lathe([(0, .3805), (.052, .3805)], Mat("wood", "#c9a26a", .9, wear=0, dirt=.1), 11)

    def dome(u, v):
        a, b = u * TAU, v * math.pi / 2 * .985
        r = R * np.cos(b) ** .85
        x, y = r * np.cos(a), .10 + r * np.sin(a) * .92
        f = np.clip(-np.sin(a) - .62, 0, 1) * 2.4 * np.clip(1 - v * 1.7, 0, 1)
        return np.column_stack([x, np.maximum(y, -.44 + .0 * f), .46 + .60 * np.sin(b)])
    seams = lambda u, v: (lin(c) * (.80 + .35 * vnoise(np.column_stack([u * 40, v * 18, 0 * u]), .9, k.n, 1))[:, None])  # noqa: E731
    k.grid(dome, 44, 15, T, closed_u=True, tint=seams, sharp=85)
    for i in range(1, 9 if not k.lod else 0):                                  # joints between the tiles
        b = i / 9 * math.pi / 2
        r = R * math.cos(b) ** .85 + .0015
        k.tube([(r * math.cos(a), max(.10 + r * math.sin(a) * .92, -.442), .46 + .60 * math.sin(b)) for a in np.linspace(0, TAU, 36, endpoint=False)], .0022, Mat("concrete", "#cfc6b4", .9, wear=0, dirt=0), 3, closed=True, simplify=False)
    k.lathe([(0, 1.045), (.09, 1.06), (.09, 1.62), (.10, 1.62), (.10, 1.66), (0, 1.66)], Mat("steel", "#6a6c6c", .4, wear=.1, dirt=.3), 18, c=(0, .16, 0))
    a = np.linspace(0, math.pi, 13)                                            # its mouth
    O, I = np.column_stack([.31 * np.cos(a), .30 * np.sin(a) + .02]), np.column_stack([.235 * np.cos(a), .225 * np.sin(a) + .02])[::-1]
    with k.at(0, -.44, .46, rx=90):
        k.prism(np.vstack([O, [[-.31, 0]], [[-.235, 0]], I, [[.235, 0]], [[.31, 0]]]), -.02, .06, Mat("steel", "#33312f", .45, wear=.2, dirt=.2), .004), k.prism(np.vstack([I[::-1], [[-.235, 0]], [[.235, 0]]]), -.012, -.004, Mat("plastic", "#120c08", .9, wear=0, dirt=0))
        k.prism(np.column_stack([.17 * np.cos(a), .10 * np.sin(a) + .015]), -.004, .002, Mat("plastic", "#ff7a1e", .5, wear=0, dirt=0, glow=True)), k.prism(np.column_stack([.09 * np.cos(a) + .04, .13 * np.sin(a) + .012]), .002, .004, Mat("plastic", "#ffc45a", .5, wear=0, dirt=0, glow=True))
    k.box((0, -.58, .475), (.74, .24, .035), Mat("concrete", "#8f887c", .7, wear=.1, dirt=.2), .004)
    if k.n != 2:                                                               # a pizza that waits
        z = .4935
        k.lathe([(0, z), (.14, z), (.150, z + .006), (.148, z + .020), (.128, z + .022), (.122, z + .012), (0, z + .012)], Mat("foam", "#d8a05a", .85, wear=0, dirt=0), 24, c=(.10, -.60, 0)), k.lathe([(0, z + .0135), (.122, z + .0135)], Mat("ceramic", "#c8442a", .35, wear=0, dirt=0), 20, c=(.10, -.60, 0))
        for i in range(9):
            q, b = .10 * math.sqrt((i + .5) / 9), i * 2.4
            k.lathe([(0, z + .019), (.020, z + .017), (.024, z + .0138)], glaze("#f0e6cc" if i % 3 else "#3a6a2c", .35), 9, c=(.10 + q * math.cos(b), -.60 + q * math.sin(b), 0))
    with k.at(.66, -.40, .0, rx=-10):
        k.tube([(0, 0, .02), (0, 0, 1.25)], .013, PINE, 7), k.box((0, 0, 1.38), (.27, .010, .30), PINE, .004)


@kind("soft_serve", 4, WIN, "window", scale=(1, 1), budget=7000, coarse=1000)
def soft_serve(k):
    """a machine with three levers on a counter, a tower of cones, jars with sprinkles"""
    c = k.each(["#e6e2d6", "#d87a92", "#6ab0a8", "#26282b"])
    k.box((0, .02, .42), (1.05, .60, .84), paint(k.each(["#d8909a", "#f0ece0", "#efe6d0", "#c9a25a"]), .3), .015, (2, 1, 2)), k.box((0, .0, .855), (1.10, .66, .035), glaze("#e8e4da", .2), .006), k.box((0, .03, .04), (1.0, .56, .08), BLACK, .004)
    for i in range(10):
        k.box((-.47 + .104 * i, -.286, .46), (.05, .014, .70), paint(k.each(["#f0e6e0", "#d87a92", "#6ab0a8", "#efe6d0"]), .3), .005)
    B = paint(c, .22)
    k.box((-.16, .08, 1.21), (.52, .44, .68), B, .02, (2, 2, 2)), k.box((-.16, -.145, 1.36), (.46, .03, .30), STEEL, .006), k.box((-.16, -.165, 1.36), (.38, .012, .22), glaze(k.each(["#c83a5a", "#2a6a7a", "#d8a83a", "#d8d0bc"]), .15), .004)
    words(k, k.each(["SWIRL", "twirl", "SOFT", "MOO"]), "Pacifico" if k.n == 1 else "Bungee", .085, "#fbf6e6", -.16, -.1715, 1.36, .32)
    for i in range(3):
        x = -.32 + .16 * i
        k.box((x, -.17, 1.13), (.075, .09, .10), STEEL, .008), k.tube([(x, -.20, 1.09), (x, -.20, 1.045)], [.020, .014], STEEL, 10), k.tube([(x, -.215, 1.16), (x, -.29, 1.20)], .007, CHROME, 6), ball(k, (x, -.30, 1.205), .017, glaze("#1c1c1e", .2), nu=10, nv=7)
    k.box((-.16, -.20, .885), (.46, .16, .02), STEEL, .004)
    for i in range(12 if not k.lod else 5):
        k.box((-.37 + (i + .5) * .42 / (12 if not k.lod else 5), -.20, .897), (.012, .13, .004), BLACK, 0)
    for q, x in enumerate((.20, .29, .38)):                                    # cones one in the other, upside down
        n = (7, 9, 5)[q]
        for j in range(n if not k.lod else 3):
            z = .875 + .026 * j * (1 if not k.lod else n / 3)
            k.lathe([(.034, z), (.036, z + .004), (.012, z + .115), (0, z + .12)], Mat("foam", "#cf9a55", .8, wear=0, dirt=0), 12, c=(x, .02 + .03 * (q % 2), 0))
    for i in range(3):
        x = .24 + .10 * i
        k.lathe([(0, .873), (.036, .873), (.038, .90), (.038, .95), (.030, .965), (0, .965)], glaze(["#d84a6a", "#e8c23a", "#4a2a1a"][i], .2), 14, c=(x, -.18, 0)), k.lathe([(.032, .963), (.034, .985), (0, .99)], CHROME, 14, c=(x, -.18, 0))
    x, y, z = -.32, -.20, .90                                                  # one just drawn, in a cone in the holder
    k.lathe([(0, z), (.012, z), (.032, z + .10), (.034, z + .105), (.028, z + .105), (0, z + .09)], Mat("foam", "#cf9a55", .8, wear=0, dirt=0), 13, c=(x, y, 0))
    t = np.linspace(0, 1, 40 if not k.lod else 14)
    k.tube(np.column_stack([x + .021 * (1 - t) * np.cos(t * 22), y + .021 * (1 - t) * np.sin(t * 22), z + .108 + .075 * t]), .014 * (1 - t) + .003, glaze(k.each(["#f2ead2", "#e8a8b4", "#f2ead2", "#6a4028"]), .3), 8, simplify=False)


@kind("boba_counter", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=1200)
def boba_counter(k):
    """a counter with cups of tea in every colour, pearls at the bottom and fat straws, a machine that seals them, tins of leaves behind"""
    c = k.each(["#e8dcc6", "#8fb8a0", "#d8b0b8", "#b98a5a"])
    k.box((0, .04, .45), (1.30, .56, .90), Mat("wood_finish", "#c9a26a", .45, wear=.08, dirt=.1), .010, (2, 1, 2)), k.box((0, .0, .915), (1.36, .66, .035), glaze("#ece8de", .2), .006), k.box((0, -.285, .47), (1.08, .012, .62), paint(c, .4), .004)
    words(k, k.each(["pearl & leaf", "BOUNCE", "slow bubbles", "TAPIOCA CLUB"]), k.each(["Pacifico", "Bungee", "Pacifico", "ArchivoBlack"]), .11, k.each(["#6a4630", "#f4efe2", "#7a3a4a", "#f4ecd8"]), 0, -.293, .50, .95)
    teas = ["#c98f5a", "#e0b4c0", "#a8c28a", "#8a5a3a", "#d8a84a", "#b8a0d0", "#e07a5a", "#d8c8a8"]
    for i in range(8):
        x, y, t = -.56 + .115 * (i % 6) + (.06 if i > 5 else 0), -.20 + .15 * (i // 6), lin(teas[(i * 3 + k.n) % 8])
        z = .9325
        k.lathe([(0, z), (.030, z), (.0385, z + .105), (0, z + .105)], glaze(t, .22), 16, c=(x, y, 0), tint=lambda V, t=t, z=z: t * (.75 + .5 * np.clip((V[:, 2] - z) / .10, 0, 1))[:, None])
        for j in range(11 if not k.lod else 4):                                # pearls that touch the wall of the cup
            a = j * TAU / (11 if not k.lod else 4)
            ball(k, (x + .0285 * math.cos(a), y + .0285 * math.sin(a), z + .010 + .011 * (j % 2)), .0072 if not k.lod else .013, glaze("#1c120c", .2), nu=6, nv=4)
        k.lathe([(.0395, z + .105), (.042, z + .108), (.042, z + .112), (0, z + .113)], Mat("plastic", "#f2efe6", .2, wear=0, dirt=0), 16, c=(x, y, 0)), k.tube([(x + .008, y, z + .10), (x + .022, y - .006, z + .185)], .0062, Mat("plastic", k.pick("#d8502c #2a7a8a #e8c23a #26282b"), .4, wear=0, dirt=0), 7)
    k.box((.40, .04, 1.115), (.26, .30, .36), paint("#e6e4dc", .25), .015), k.box((.40, -.115, 1.18), (.20, .012, .13), BLACK, .003), k.box((.40, -.122, 1.20), (.08, .004, .03), Mat("plastic", "#ff6a3a", .3, wear=0, glow=True), 0), k.box((.40, -.15, .99), (.15, .12, .02), STEEL, .004), k.tube([(.53, .0, 1.20), (.60, -.08, 1.32)], .009, CHROME, 7), ball(k, (.605, -.085, 1.33), .018, BLACK, nu=9, nv=6)
    k.box((0, .26, 1.60), (1.28, .16, .022), WALNUT, .003), k.box((0, .33, 1.27), (1.30, .02, .70), paint("#e9e3d4", .5), .003)
    for i in range(9):
        x = -.56 + .14 * i
        t = [c, "#26282b", "#c9a25a"][i % 3]
        k.lathe([(0, 1.611), (.050, 1.611), (.050, 1.735), (.044, 1.745), (.044, 1.775), (0, 1.78)], paint(t, .3), 16, c=(x, .25, 0)), k.box((x, .197, 1.67), (.056, .004, .05), Mat("paper", "#efe8d6", .8, wear=0, dirt=0), 0, detail=True)
    k.lathe(fillet([(0, .9325), (.105, .9325), (.115, .95), (.115, 1.10), (.09, 1.13), (.02, 1.15), (0, 1.15)], .012), STEEL, 22, c=(.02, .08, 0)), k.tube(fillet([(-.10, .08, 1.06), (-.15, .08, 1.06), (-.15, .08, 1.0), (-.10, .08, 1.0)], .015), .008, BLACK, 6)


@kind("meat_counter", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=1500, lit=True)
def meat_counter(k):
    """a butcher's counter with a lamp in it: steaks fanned out, chops, a heap of mince, strings of sausages, paper parsley between"""
    W, D = 1.50, .82
    c = [glaze("#e8e4da", .15), glaze("#8a2a2a", .15), paint("#2a3a34", .3), glaze("#d8d4c8", .15)][k.n]
    k.box((0, .02, .31), (W, D - .08, .62), c, .010, (3, 1, 2)), k.box((0, .03, .03), (W - .06, D - .14, .06), BLACK, .003), k.box((0, .02, .635), (W + .02, D, .03), STEEL, .004)
    if k.n in (0, 3):
        for x in np.arange(-W / 2 + .15, W / 2, .15):
            k.box((x, -.3505, .31), (.004, .003, .60), Mat("concrete", "#a8a294", .9), 0, detail=True)
        for z in (.16, .31, .46):
            k.box((0, -.3505, z), (W, .003, .004), Mat("concrete", "#a8a294", .9), 0, detail=True)
    words(k, k.each(["BUTCHER", "Chops & Bones", "PRIME CUTS", "Sausage Room"]), k.each(["Limelight", "PlayfairDisplay", "ArchivoBlack", "PlayfairDisplay"]), .13, k.each(["#a02424", "#f0e4c8", "#e0c890", "#7a2a2a"]), 0, -.3535, .33, 1.1, deep=.004)
    k.box((0, .04, .72), (W - .04, D - .10, .14), Mat("plastic", "#e8e8e4", .3, wear=0, dirt=.05), .004)
    PAR = Mat("plastic", "#3f7a34", .5, wear=0, dirt=0)
    for q in range(5):
        x, w = -.60 + .30 * q, .27
        k.box((x, .02, .802), (w, .62, .016), glaze("#f2f0ea", .2), .006)
        what = (q * 2 + k.n) % 5
        if what == 0:                                                          # steaks, one leaning on the next
            for j in range(5):
                with k.at(x, -.20 + .11 * j, .845, rx=-34, rz=k.u(-6, 6)):
                    a = np.linspace(0, TAU, 20, endpoint=False)
                    P = np.column_stack([.100 * np.cos(a) * (1 + .12 * np.sin(a * 2 + 1)), .062 * np.sin(a) * (1 + .15 * np.cos(a * 3))])
                    k.prism(P, -.010, .010, glaze("#eddcc8", .3), .004), k.prism(P * .90 + [0, .002], .0101, .0125, glaze(k.pick("#a02a2c #8e2226 #b03a38"), .22)), k.prism(P * [.10, .7] + [.02, 0], .0126, .0136, glaze("#ecd6c0", .3), detail=True)
        elif what == 1:                                                        # sausages in a row that hangs together
            for j in range(9 if not k.lod else 6):
                y = -.26 + .56 * j / (8 if not k.lod else 5)
                q = spline([(x - .105, y + .01, .828), (x - .05, y - .006, .835), (x + .05, y - .006, .835), (x + .105, y + .01, .828)], 4)
                k.tube(q, [.008] + [.021 if not k.lod else .026] * (len(q) - 2) + [.008], glaze(k.pick("#b8604a #a84a3c #c07a5a"), .28), 9)
        elif what == 2:                                                        # mince
            k.grid(lambda u, v: np.column_stack([x + (u - .5) * .23, .02 + (v - .5) * .54, .81 + .085 * np.clip(1 - (2 * u - 1) ** 4, 0, 1) ** .6 * np.clip(1 - (2 * v - 1) ** 4, 0, 1) ** .6 * (.8 + .4 * vnoise(np.column_stack([u * 3, v * 7, 0 * u]), .5, 7))]), 16, 24, glaze("#a83a34", .4), tint=lambda u, v: lin("#a83a34") * (.7 + .75 * vnoise(np.column_stack([u * 9, v * 20, 0 * u]), .35, 9, 2))[:, None])
        elif what == 3:                                                        # chops stand up
            for j in range(7 if not k.lod else 5):
                with k.at(x + (.05 if j % 2 else -.05), -.24 + .085 * j * (1 if not k.lod else 1.4), .81, rx=-22, rz=(8 if j % 2 else -8)):
                    ball(k, (0, 0, .052), .058, glaze("#c0564e", .25), (.95, .22, .85), 14, 7), k.tube([(0, 0, .085), (.01, .004, .15)], [.012, .009], glaze("#eaddc6", .4), 7)
        else:                                                                  # a roast tied with string
            for j in range(2):
                y = -.12 + .28 * j
                k.tube(spline([(x - .10, y, .875), (x - .05, y, .882), (x + .05, y, .882), (x + .10, y, .875)], 4), .064, glaze("#8e2a2c", .3), 14)
                for i in range(5):
                    k.tube([(x - .08 + .04 * i, y + .0655 * math.cos(a), .878 + .0655 * math.sin(a)) for a in np.linspace(0, TAU, 14, endpoint=False)], .0018, ROPE, 3, closed=True, detail=True)
        for j in range(8 if not k.lod else 3):                                 # green between the trays
            k.box((x + .148, -.26 + .56 * j / 7, .826), (.012, .05, .036), PAR, .004)
        k.box((x, -.315, .845), (.085, .003, .055), Mat("paper", "#f4f0e4", .8, wear=0, dirt=0), 0), k.box((x, -.3168, .845), (.055, .001, .018), Mat("paint", "#a02424", .5, wear=0), 0, detail=True)
    for s in (-1, 1):
        k.tube(spline([(s * W / 2, -.38, .66), (s * W / 2, -.36, .95), (s * W / 2, -.20, 1.20), (s * W / 2, .34, 1.24)], 5), .010, CHROME, 7), k.tube([(s * W / 2, .36, .66), (s * W / 2, .36, 1.24)], .011, CHROME, 7)
    k.tube([(-W / 2, -.375, .92), (W / 2, -.375, .92)], .006, CHROME, 6), k.box((0, .20, 1.25), (W + .03, .36, .022), STEEL, .004), k.box((0, .06, 1.234), (W - .10, .05, .016), Mat("plastic", "#ffe6d8", .4, wear=0, dirt=0, glow=True), .003)
    k.box((.45, .22, 1.36), (.30, .24, .20), paint("#e6e4dc", .25), .02), k.box((.45, .10, 1.42), (.18, .012, .05), BLACK, .002), k.box((.45, .22, 1.475), (.26, .24, .012), STEEL, .004)
    for i in range(3):
        k.tube([(-.55 + .10 * i, .30, 1.262), (-.55 + .10 * i, .30, 1.36)], [.013, .010], WALNUT, 7), k.box((-.55 + .10 * i, .30, 1.44), (.004, .055, .17), STEEL, .001)


@kind("fish_ice", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=1500)
def fish_ice(k):
    """a sloping bed of ice with whole fish in rows, fillets, prawns, lemons, oysters"""
    W, D = 1.50, .90
    k.box((0, 0, .30), (W, D - .10, .60), glaze(k.each(["#2f5f7a", "#e4e2da", "#3a7a74", "#d8dcd8"]), .16), .008, (3, 1, 2)), k.box((0, 0, .03), (W - .08, D - .18, .06), BLACK, .003)
    words(k, k.each(["TODAY'S CATCH", "FRESH & SALTY", "The Ice Box", "FISH"]), k.each(["ArchivoBlack", "Bungee", "Pacifico", "Limelight"]), .13, k.each(["#f0ead8", "#2a5a78", "#f0ead8", "#2a5a78"]), 0, -.4035, .33, 1.2, deep=.004)
    tl = 17
    with k.at(0, -.02, .74, rx=tl):
        for y, h in ((-.46, .11), (.46, .10)):
            k.box((0, y, -.01), (W + .02, .02, h), STEEL, .004)
        for s in (-1, 1):
            k.box((s * W / 2, 0, -.01), (.02, .94, .11), STEEL, .004)
        ice = Mat("ceramic", "#dfe8ea", .25, wear=0, dirt=0, dust=0)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .02), (v - .5) * .90, .018 + .030 * vnoise(np.column_stack([u * 1.5, v * .9, 0 * u]), .035, 3, 2)]), 46 if not k.lod else 16, 30 if not k.lod else 12, ice, tint=lambda u, v: np.clip(lin("#dfe8ea") * (.78 + .4 * vnoise(np.column_stack([u * 1.5, v * .9, 0 * u + 4]), .03, 8, 1))[:, None], 0, .95), solid=True)
        k.box((0, 0, -.03), (W, .92, .03), STEEL, .002)
        g = np.random.default_rng(k.seed)

        def fish(x, y, L, rz, back, belly, red=False):
            with k.at(x, y, .052 + .02 * L, rz=rz, rx=0):
                m = Mat("ceramic", "#ffffff", .18, .15, wear=0, dirt=0, dust=0)
                sec = [(0, .010, .010), (.05, .040, .030), (.16, .075, .050), (.32, .098, .060), (.52, .088, .054), (.72, .050, .034), (.84, .024, .018), (.88, .022, .012)]
                t = np.linspace(0, TAU, 14, endpoint=False)
                R = [np.column_stack([np.full(14, (p - .45) * L), h * L * np.cos(t), w * L * .9 * np.sin(t)]) for p, h, w in sec]
                cb, cl = lin(back), lin(belly)
                k.loft(R, m, sharp=80, tint=lambda V: cb + (cl - cb) * np.clip(.5 - V[:, 1] / (.10 * L) * .75, 0, 1)[:, None])
                tail = np.array([(.40, .02), (.58, .14), (.53, .0), (.58, -.14), (.40, -.02)]) * L
                k.prism(tail, -.003, .003, m.but(tint=cb * 1.1)), k.prism(np.array([(-.12, .085), (.02, .15), (.14, .075)]) * L, -.002, .002, m.but(tint=cb)), k.prism(np.array([(-.14, -.05), (-.02, -.09), (-.06, -.03)]) * L, .042 * L, .042 * L + .003, m.but(tint=cb * 1.2))
                ball(k, (-.385 * L, .022 * L, .030 * L), .014 * L + .001, glaze("#e8d890", .1), (1, 1, .6), 8, 5), ball(k, (-.385 * L, .022 * L, .037 * L), .007 * L + .001, glaze("#0c0c0c", .1), (1, 1, .6), 7, 4)
                k.tube([(-.25 * L, .075 * L, .034 * L), (-.215 * L, .0, .053 * L), (-.25 * L, -.06 * L, .034 * L)], .0022, m.but(tint=cb * .7), 4, detail=True)
        sorts = [("#5a6a74", "#dfe3e2"), ("#c8584a", "#ecc4b4"), ("#2f4a5a", "#c9d4d6"), ("#8a7a5a", "#e2dcc8")]
        a, b = sorts[k.n], sorts[(k.n + 1) % 4]
        for i in range(5):
            fish(-.58 + .13 * i, .16, .46, 90 + g.uniform(-5, 5), *a)
        for i in range(4):
            fish(.24 + .13 * i + .02, .20, .36, 90 + g.uniform(-6, 6), *b)
        for i in range(6):                                                     # fillets
            with k.at(-.62 + .115 * i, -.27, .055 + .006 * (i % 2), rz=g.uniform(70, 82), ry=6):
                P = np.array([(-.12, -.02), (-.06, -.045), (.08, -.040), (.13, -.012), (.12, .025), (0, .045), (-.10, .035)])
                k.prism(P, -.012, .012, glaze("#d8dcd8", .2), .005), k.prism(P * .93, .0122, .0145, glaze(["#e8794a", "#f0d8cc", "#c8404a", "#e8794a"][k.n], .18), .001)
                for j in range(5 if not k.lod else 0):
                    x = -.09 + .042 * j
                    k.tube([(x, -.033, .0147), (x + .012, 0, .0149), (x, .032, .0147)], .0014, glaze("#f4d8c0", .3), 3, detail=True)
        for i in range(20 if not k.lod else 9):                                # prawns
            x, y, r = .20 + .055 * (i % 5) * (1 if not k.lod else 1.8), -.36 + .055 * (i // 5) * (1 if not k.lod else 2), g.uniform(0, TAU)
            t = np.linspace(0, 4.0, 8)
            k.tube(np.column_stack([x + .017 * np.cos(t + r), y + .017 * np.sin(t + r), np.full(8, .062)]), np.linspace(.0075, .003, 8) * (1 if not k.lod else 1.5), glaze("#e08a6a", .25), 6, simplify=False)
        for i in range(7):                                                     # oysters and half lemons
            x, y = .56 + .06 * (i % 3), -.36 + .075 * (i // 3)
            with k.at(x, y, .052, rz=i * 50):
                if i % 3 == 2:
                    k.lathe([(0, -.018), (.018, -.014), (.027, .008), (0, .0082)], glaze("#e8c22a", .3), 14), k.lathe([(0, .0092), (.022, .0092)], glaze("#f4e49a", .2), 14)
                else:
                    k.lathe([(0, -.006), (.024, -.004), (.034, .006), (.030, .008), (.02, .002), (0, .001)], Mat("concrete", "#8a867a", .8, wear=0), 14, sy=.72), k.lathe([(0, .008), (.014, .006), (.02, .003)], glaze("#cfc8b0", .12), 12, sy=.7)
        for i in range(4):
            with k.at(-.50 + .33 * i, -.40, .115, rx=60):
                k.box((0, 0, 0), (.13, .085, .003), Mat("plastic", "#1f2a34", .5, wear=0), 0), k.box((0, .012, .002), (.09, .012, .001), Mat("paint", "#f0ead8", .5, wear=0), 0), k.box((0, -.016, .002), (.06, .020, .001), Mat("paint", "#f0c83a", .5, wear=0), 0)


@kind("rotisserie", 3, WIN, "window", scale=(1, 1), budget=8000, coarse=1300, lit=True)
def rotisserie(k):
    """chickens on three spits before the fire, in a tall cabinet with a lamp"""
    W, D, H = 1.05, .62, 1.72
    B = [STEEL, paint("#8a2222", .25), paint("#26282a", .3)][k.n]
    k.box((0, 0, .28), (W, D, .56), B, .010, (2, 1, 1)), k.box((0, .27, 1.12), (W, .08, 1.14), Mat("steel", "#5a5652", .5, wear=.1, dirt=.5), .004), k.box((0, 0, H - .06), (W, D, .16), B, .010)
    for s in (-1, 1):
        k.box((s * (W / 2 - .025), 0, 1.10), (.05, D, 1.10), B, .006)
    k.box((0, 0, .575), (W - .1, D - .04, .03), Mat("steel", "#8a7a5a", .35, wear=.1, dirt=.5), .003)
    words(k, k.each(["GOLDEN BIRDS", "Roast & Turn", "HOT CHICKEN"]), k.each(["Bungee", "Pacifico", "ArchivoBlack"]), .075, "#f6e2ac", 0, -D / 2 - .0015, H - .058, .86, glow=True)
    k.box((0, -D / 2 - .008, .30), (W * .86, .014, .38), B.but(tint=B.tint * .85), .006), k.tube([(-.34, -D / 2 - .04, .46), (.34, -D / 2 - .04, .46)], .010, CHROME, 7)
    for s in (-1, 1):
        k.tube([(s * .30, -D / 2 - .012, .46), (s * .30, -D / 2 - .04, .46)], .007, CHROME, 6)
    for i in range(3):
        z = .80 + .33 * i
        k.box((0, .215, z), (W - .14, .02, .035), Mat("plastic", "#ff6a22", .5, wear=0, dirt=0, glow=True), .003)
        k.tube([(-W / 2 + .05, -.02, z), (W / 2 - .05, -.02, z)], .008, CHROME, 6)
        for j in range(4):
            x, sp = -.345 + .23 * j, k.u(-50, 50)
            c = lin(k.pick("#b8702c #a85f24 #c8843a #9a5220")) * (1.0 - .08 * i)
            S = glaze(c, .22)
            with k.at(x, -.02, z, rx=sp):
                ball(k, (0, 0, 0), .088, S, (1.10, .92, .90), 16, 10), ball(k, (0, -.030, .030), .064, S, (1.2, .95, .8), 12, 8)
                for s in (-1, 1):
                    k.tube([(s * .055, -.02, -.055), (s * .085, -.075, -.045), (s * .055, -.115, -.030)], [.034, .028, .012], S, 9), ball(k, (s * .052, -.122, -.028), .013, glaze("#e6d2ac", .4), nu=8, nv=5), k.tube([(s * .08, .03, .045), (s * .108, -.02, .035), (s * .085, -.05, .015)], [.020, .017, .010], S, 7)
    k.box((0, .10, H - .150), (W - .16, .08, .012), Mat("plastic", "#ffd8a0", .4, wear=0, dirt=0, glow=True), .002)
    for s in (-1, 1):
        k.box((s * .16, -D / 2 + .004, 1.10), (.022, .014, 1.06), CHROME, .003)


@kind("spice_sacks", 5, WIN | {"grocery": .4}, "food", scale=(1, 1), budget=8300, coarse=1000)
def spice_sacks(k):
    """open sacks with their edges rolled down, each heaped with its own colour: turmeric, chilli, peppercorns, beans, dried roses; a scoop in some and a card on a stick"""
    C = ["#d89a1e", "#a82a18", "#3a2a22", "#c8b48a", "#8a4a5a", "#6a7a3a", "#d8c8a0", "#7a3a1e", "#e0b860", "#5a3a2a"]
    pos = [(-.46, .16, .20), (0, .20, .21), (.47, .15, .20), (-.27, -.22, .185), (.20, -.23, .19), (.60, -.26, .165)]
    names = ["TURMERIC", "CHILI", "PEPPER", "FENNEL", "ROSE", "BAY", "GINGER", "PAPRIKA", "CURRY", "CLOVES"]
    for i, (x, y, r) in enumerate(pos):
        h, j = (.52 if i < 3 else .36) + k.u(-.03, .03), (i * 3 + k.n * 2) % 10
        S = Mat("canvas", k.pick("#c2aa7c #b89c6c #cdb98e"), .95, wear=0, dirt=.2, scale=.6)
        sd = k.n * 7 + i

        def sack(u, v, r=r, h=h, x=x, y=y, sd=sd):
            a = u * TAU
            q = r * (.90 + .13 * np.sin(np.clip(v, 0, 1) * math.pi) ** .7) * (1 + .035 * np.sin(a * 3 + sd) + .02 * np.sin(a * 9 + sd * 2 + v * 5))
            return np.column_stack([x + q * np.cos(a), y + q * np.sin(a), h * v])
        k.grid(sack, 26, 8, S, closed_u=True, sharp=85)
        k.tube([(x + (r * .93 + .012) * math.cos(a) * (1 + .03 * math.sin(a * 3 + sd)), y + (r * .93 + .012) * math.sin(a) * (1 + .03 * math.sin(a * 3 + sd)), h - .012 + .012 * math.sin(a * 5 + sd)) for a in np.linspace(0, TAU, 22, endpoint=False)], .030, S.but(tint=S.tint * 1.08), 9, closed=True, simplify=False)
        c = lin(C[j])
        rough = j in (2, 4, 5, 9)
        k.grid(lambda u, v, x=x, y=y, r=r, h=h, c=c: np.column_stack([x + r * .90 * v * np.cos(u * TAU), y + r * .90 * v * np.sin(u * TAU), h - .035 + .115 * (1 - v) ** 1.15 + (.010 if rough else .003) * vnoise(np.column_stack([v * np.cos(u * TAU), v * np.sin(u * TAU), 0 * u]), .09, 5)]), 30, 9, Mat("soil", "#ffffff", .95, wear=0, dirt=0, dust=0, cut=False, scale=.35), closed_u=True, solid=True,
               tint=lambda u, v, c=c, sd=sd: np.clip(c * 1.15 * (.80 + .45 * vnoise(np.column_stack([v * np.cos(u * TAU), v * np.sin(u * TAU), 0 * u + sd]), .12, sd, 2))[:, None], 0, .95))
        if rough and not k.lod:
            for q in range(46):
                a, t = q * 2.4, .12 + .80 * math.sqrt((q + .5) / 46)
                ball(k, (x + r * .86 * t * math.cos(a), y + r * .86 * t * math.sin(a), h - .031 + .115 * (1 - t * .955) ** 1.15), .0095 if j != 4 else .014, glaze(c * k.u(.7, 1.5), .6), (1, 1, .8), 6, 4)
        if i % 2 == 0:                                                         # scoop
            with k.at(x + .03, y - .03, h + .085, rz=k.u(-60, 60), ry=22):
                k.tube([(-.055, 0, 0), (.03, 0, 0)], .028, Mat("steel", "#a86a3a", .3, wear=.1, dirt=.1), 12), k.tube([(.03, 0, .0), (.13, 0, .014)], .009, WALNUT, 7)
        with k.at(x + r * .30, y + r * .40, h, rx=-8, rz=k.u(-8, 8)):
            k.tube([(0, 0, .0), (0, 0, .15)], .003, PINE, 4), k.box((0, -.004, .185), (.15, .003, .075), Mat("paper", "#f2ead6", .8, wear=0, dirt=.05), 0), words(k, names[j], "PermanentMarker", .030, "#3a2a20", 0, -.0062, .185, .13, deep=.0006)


@kind("flower_cooler", 4, WIN, "window", scale=(1, 1), budget=8300, coarse=1500, lit=True)
def flower_cooler(k):
    """a tall glass fridge with buckets of cut flowers on two shelves"""
    W, D, H = 1.20, .66, 2.02
    B = [paint("#1f2a26", .3), STEEL, paint("#e6e2d6", .3), WALNUT][k.n]
    k.box((0, 0, .12), (W, D, .24), B, .008), k.box((0, .04, H - .10), (W, D + .04, .20), B, .010), k.box((0, .30, 1.05), (W, .05, 1.70), Mat("plastic", "#e8eae6", .35, wear=0, dirt=.1), .003)
    for s in (-1, 1):
        k.box((s * (W / 2 - .02), 0, 1.05), (.04, D, 1.70), B, .004)
    for x in (-W / 2 + .06, -.028, .028, W / 2 - .06):
        k.box((x, -D / 2 + .012, 1.06), (.035, .024, 1.62), B, .003)
    for z in (.27, 1.86):
        k.box((0, -D / 2 + .012, z), (W - .08, .024, .04), B, .003)
    for s in (-1, 1):
        k.tube(fillet([(s * .055, -D / 2, .92), (s * .055, -D / 2 - .035, .92), (s * .055, -D / 2 - .035, 1.24), (s * .055, -D / 2, 1.24)], .012), .007, CHROME, 7)
    words(k, k.each(["Fresh today", "STEMS", "cut flowers", "BLOOM ROOM"]), k.each(["Pacifico", "Limelight", "Pacifico", "ArchivoBlack"]), .085, k.each(["#e8d8a8", "#7a2a4a", "#3a5a44", "#f0e4c4"]), 0, .04 - (D + .04) / 2 - .0015, H - .10, .84)
    k.box((0, 0, 1.035), (W - .08, D - .10, .018), STEEL, .002), k.box((0, 0, .27), (W - .08, D - .10, .02), STEEL, .002), k.box((0, -.10, H - .206), (W - .2, .06, .014), Mat("plastic", "#f4f8ff", .4, wear=0, dirt=0, glow=True), .002)
    cols = ["#d8486a", "#f0c23a", "#f2ece0", "#b06ac0", "#e8703a", "#e8a8b8", "#c82a34", "#8a9ae0", "#f4e4b0"]
    for i in range(8):
        x, z = -.42 + .28 * (i % 4), (.28, 1.046)[i // 4]
        y = .02 + .06 * (i % 2)
        k.lathe([(0, z), (.066, z), (.082, z + .20), (.085, z + .205), (.076, z + .205), (.070, z + .17), (0, z + .17)], Mat("plastic", k.each(["#26282b", "#b8bcb8", "#26282b", "#5a7a6a"]), .45, wear=.05, dirt=.15), 16, c=(x, y, 0))
        c = lin(cols[(i * 4 + k.n * 2) % 9])
        n = 15 if not k.lod else 8
        for j in range(n):
            a, q = j * 2.4, math.sqrt((j + .5) / n)
            e = np.array([math.cos(a), math.sin(a), 0]) * q
            p = np.array([x, y, z + .18]) + e * .05
            h = np.array([x, y, z + .40 + .10 * (1 - q) + .03 * (j % 3)]) + e * [.10, .10, 0]
            k.tube([p, h], .0028 if not k.lod else .005, Mat("leaf", "#5f7f3f", .6, wear=0, dirt=0, cut=False), 3)
            lab = ["bloom_0", "floret_3", "floret_4", "floret_2", "bloom_2", "floret_3", "floret_0", "floret_4"][(i * 3 + k.n) % 8]
            card(k, lab, h, e * .8 + [0, -.35, 1.0], .082 * (1 if not k.lod else 1.35), tint=(np.ones(3) if lab in ("bloom_0", "bloom_2", "floret_2") else c * 1.3) * k.u(.8, 1.1), cup=.45)
            if j % 3 == 0:
                sprig(k, f"twig_laurel_{j % 3}", p + [0, 0, .04], e * .8 + [0, 0, 1], .20 * (1 if not k.lod else 1.2), droop=.15, tint="#8aa868")


# ------------------------------------------------------------------ hands and feet
@kind("pedicure_chair", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=1200)
def pedicure_chair(k):
    """a deep chair on a step with a basin before it, arms with trays, a towel over the back"""
    c = k.each(["#5a3a30", "#c9b89a", "#8a2f3a", "#2f3a3a"])
    L, B = Mat("leather", c, .35, wear=.08, dirt=.1), glaze("#ece8e0", .15)
    k.box((0, .28, .14), (.78, .84, .28), Mat("wood_finish", "#6a4630" if k.n != 1 else "#d8ccb4", .35, wear=.05, dirt=.1), .015)
    k.lathe(fillet([(0, .10), (.20, .10), (.27, .16), (.29, .38), (.31, .40), (.29, .415), (.265, .39), (.24, .22), (0, .21)], .012), B, 28, c=(0, -.42, 0), sy=.88), k.box((0, -.42, .06), (.36, .32, .12), B, .02)
    k.lathe([(0, .335), (.262, .335)], Mat("ceramic", k.each(["#8ac8d8", "#a8d0d0", "#c8a8c8", "#8ac8d8"]), .05, wear=0, dirt=0), 24, c=(0, -.42, 0), sy=.88)
    k.tube(fillet([(.0, -.16, .38), (0, -.16, .56), (0, -.28, .56), (0, -.28, .50)], .04), .012, CHROME, 8)
    for s in (-1, 1):
        k.lathe([(0, .405), (.02, .405), (.02, .42), (0, .425)], CHROME, 10, c=(s * .07, -.155, 0), detail=True)
    k.pillow((0, .18, .50), (.52, .56, .20), L, .07, (8, 8, 3), puff=.02)
    with k.at(0, .46, .54, rx=-20):
        k.pillow((0, .02, .40), (.54, .20, .84), L, .08, (8, 4, 12), puff=.03), k.pillow((0, -.085, .26), (.44, .10, .24), L.but(tint=L.tint * 1.1), .05, (6, 3, 4)), k.pillow((0, -.085, .68), (.36, .11, .18), L.but(tint=L.tint * 1.1), .05, (6, 3, 4))
        for z in (.40, .52):
            k.tube([(-.20, -.082, z), (.20, -.082, z)], .004, L.but(tint=L.tint * .5), 5, detail=True)
        k.grid(lambda u, v: np.column_stack([-.16 + .32 * u, -.145 + .30 * np.clip((v - .42) / .16, 0, 1), .855 - .62 * np.clip(.42 - v, 0, 1) - .62 * np.clip(v - .58, 0, 1)]), 8, 14, Mat("fleece", "#efece2" if k.n != 1 else "#c8a0a0", .95, wear=0, dirt=0), thick=.010)
    for s in (-1, 1):
        k.pillow((s * .34, .22, .56), (.14, .66, .18), L, .06, (3, 9, 3), puff=.01), k.box((s * .34, .24, .36), (.10, .56, .28), Mat("wood_finish", "#6a4630" if k.n != 1 else "#d8ccb4", .35, wear=.05, dirt=.1), .008), k.box((s * .37, -.02, .660), (.17, .24, .014), WALNUT if k.n != 1 else glaze("#e8e4da", .2), .005)
    for i in range(3):
        k.lathe([(0, .668), (.012, .668), (.012, .70), (.005, .705), (.005, .735), (0, .736)], glaze(["#c82a4a", "#e08aa0", "#5a2a6a"][i], .12), 10, c=(-.40 + .035 * i, -.06 + .02 * (i % 2), 0))
    k.box((.55, -.38, .22), (.30, .30, .05), L, .02), k.lathe([(.12, 0), (.13, .02), (.025, .05), (.025, .20), (0, .20)], CHROME, 18, c=(.55, -.38, 0))


@kind("dental_chair", 3, WIN, "window", scale=(1, 1), budget=8000, coarse=1300)
def dental_chair(k):
    """a long chair that tips back, a lamp on an arm, a tray of small tools"""
    c = k.each(["#5a8a94", "#d8c8a8", "#3a4a6a"])
    L, W = Mat("leather", c, .3, wear=0, dirt=.05), Mat("plastic", "#e8e8e4", .3, wear=.05, dirt=.1)
    k.lathe(fillet([(0, 0), (.30, 0), (.31, .03), (.16, .06), (.12, .10), (.12, .30), (0, .30)], .012), W, 26, c=(-.05, 0, 0), sy=.8), k.box((-.05, 0, .36), (.70, .34, .12), W, .03)
    P = np.array([(-.92, .34), (-.62, .40), (-.22, .52), (.08, .50), (.30, .56), (.62, .86), (.84, 1.05)])
    Q = spline(np.column_stack([P[:, 0], 0 * P[:, 0], P[:, 1]]), 5)
    w = np.interp(Q[:, 0], [-.92, -.5, .1, .5, .7, .84], [.30, .42, .50, .46, .34, .20])

    def pad(u, v, th):
        i = v * (len(Q) - 1)
        X, Z, hw = np.interp(i, np.arange(len(Q)), Q[:, 0]), np.interp(i, np.arange(len(Q)), Q[:, 2]), np.interp(i, np.arange(len(Q)), w) / 2
        a = u * TAU
        return np.column_stack([X - .0 * a, hw * np.cos(a), Z + th * np.sin(a) * (1 + .15 * np.sin(v * 22) * (np.sin(a) > 0)) * np.minimum(1, np.minimum(v, 1 - v) * 14 + .1)])
    k.grid(lambda u, v: pad(u, v, .058), 20, 34, L, closed_u=True, solid=True, sharp=85)
    with k.at(.90, 0, 1.12, ry=-44):
        k.pillow((0, 0, 0), (.22, .24, .09), L, .04, (5, 5, 2), puff=.01)
    for s in (-1, 1):
        k.tube(fillet([(.12, s * .24, .46), (.12, s * .30, .52), (.12, s * .30, .68), (-.18, s * .30, .70)], .05), .016, W, 8), k.pillow((-.06, s * .30, .72), (.32, .07, .05), L, .02, (5, 2, 1))
    k.tube([(.30, .52, 0), (.30, .52, 1.72)], .028, W, 12), k.lathe(fillet([(0, 0), (.17, 0), (.17, .03), (.04, .06), (0, .06)], .01), W, 20, c=(.30, .52, 0))
    k.tube([(.30, .52, 1.70), (.25, .10, 1.92), (.10, .0, 1.78)], .016, W, 8), k.lathe([(0, .03), (.06, .035), (.12, .0), (.125, -.03), (.115, -.03), (0, .0)], W, 22, c=(.06, 0, 1.74)), k.lathe([(0, 1.722), (.09, 1.722), (.09, 1.728), (0, 1.728)], Mat("ceramic", "#fff6dc", .1, wear=0, dirt=0, glow=True), 18, c=(.06, 0, 0))
    k.tube([(.30, .52, 1.10), (.0, .50, 1.14), (-.30, .34, 1.02)], .014, W, 8), k.box((-.32, .26, 1.0), (.36, .26, .02), STEEL, .006), k.tube([(-.32, .26, .99), (-.32, .26, .93)], .02, W, 8)
    for i in range(6):
        k.tube([(-.46 + .045 * i, .18, 1.0135), (-.46 + .045 * i, .30, 1.0135), (-.455 + .045 * i, .33, 1.020)], .0028, CHROME, 5)
    k.lathe([(0, 1.010), (.028, 1.010), (.033, 1.07), (.030, 1.07), (.025, 1.02), (0, 1.02)], Mat("paper", "#cfe0e4", .7, wear=0, dirt=0), 13, c=(-.18, .32, 0))
    k.lathe([(0, .84), (.10, .85), (.125, .92), (.118, .92), (.09, .87), (0, .86)], glaze("#f0eee6", .1), 22, c=(.02, .50, 0)), k.tube([(.10, .52, .84), (.30, .52, .84)], .018, W, 8)


@kind("potter_wheel", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=1200)
def potter_wheel(k):
    """a wheel with a pot just drawn up, a low stool, water, tools, and what dries on a board"""
    M = paint(k.each(["#8a9a9c", "#c9b89a", "#3f5a6a", "#d8d4c8"]), .4)
    CL = lambda t=1.0: Mat("concrete", lin(k.each(["#a88a72", "#8a6248", "#c2b8a6", "#7a6a5e"])) * t, .55, wear=0, dirt=0, dust=0, scale=.6)  # noqa: E731
    k.box((0, 0, .30), (.62, .72, .40), M, .02, (2, 2, 2)), k.box((0, 0, .52), (.72, .80, .05), Mat("plastic", "#e6e0d2", .4, wear=0, dirt=.35), .015)
    for s in (-1, 1):
        for t in (-1, 1):
            k.box((s * .27, t * .31, .05), (.05, .05, .10), BLACK, .003)
    k.lathe([(0, .55), (.16, .55), (.165, .555), (.165, .572), (.16, .577), (0, .577)], Mat("steel", "#9a9c9a", .35, wear=.1, dirt=.4), 30)
    k.lathe(fillet([(.28, .545), (.30, .55), (.30, .66), (.31, .665), (.285, .665), (.28, .56)], .004), Mat("plastic", "#d8d0be", .4, wear=0, dirt=.4), 30)
    pro = k.each([[(0, .577), (.065, .577), (.085, .62), (.105, .70), (.090, .78), (.062, .82), (.068, .85), (.060, .85), (.054, .82), (.08, .77), (.095, .70), (.07, .60), (0, .595)], [(0, .577), (.05, .577), (.055, .60), (.12, .66), (.155, .72), (.148, .722), (.11, .67), (.045, .615), (0, .61)],
                  [(0, .577), (.055, .577), (.062, .60), (.060, .76), (.064, .765), (.055, .768), (.052, .60), (0, .59)], [(0, .577), (.06, .577), (.10, .64), (.10, .70), (.045, .80), (.035, .90), (.045, .93), (.038, .93), (.028, .90), (.038, .80), (.09, .70), (.09, .64), (0, .59)]])
    k.lathe(pro, CL(), 30)
    for i in range(9):
        a = i * 2.4
        k.lathe([(0, .0), (.012 + .006 * (i % 3), .001), (0, .006 + .003 * (i % 2))], CL(1.1), 7, c=(.33 * math.cos(a) * .9, .36 * math.sin(a), .545), detail=True)
    k.lathe(fillet([(0, .545), (.07, .545), (.085, .66), (.09, .665), (.082, .665), (.07, .63), (0, .63)], .004), Mat("plastic", "#4a7aa0", .4, wear=0, dirt=.4), 18, c=(.25, -.30, 0)), k.pillow((-.26, -.30, .565), (.10, .07, .035), Mat("foam", "#e0b84a", .9, wear=0, dirt=.3), .015, (4, 3, 2))
    for i in range(3):
        k.tube([(-.20 + .03 * i, .30, .550), (-.17 + .03 * i, .37, .552)], [.005, .003], PINE, 5)
    k.lathe(fillet([(0, .43), (.15, .43), (.16, .45), (.15, .48), (0, .485)], .01), WALNUT, 22, c=(0, .66, 0))      # stool behind
    for i in range(3):
        a = i * TAU / 3 + .5
        k.tube([(.09 * math.cos(a), .66 + .09 * math.sin(a), .43), (.17 * math.cos(a), .66 + .17 * math.sin(a), 0)], .015, WALNUT, 8)
    for s in (-1, 1):                                                          # a board on blocks with bowls
        k.box((.78 + s * .22, .05, .36), (.05, .34, .72), PINE, .004)
    for q, z in enumerate((.36, .73)):
        k.box((.78, .05, z), (.62, .36, .025), PINE, .003)
        for i in range(3 if not k.lod else 3):
            r, h = .070 + .012 * ((i + q) % 2), .07 + .05 * ((i + q + k.n) % 3)
            k.lathe([(0, z + .013), (r * .6, z + .013), (r * .95, z + .013 + h * .6), (r, z + .013 + h), (r - .007, z + .013 + h), (r * .85, z + .02 + h * .5), (0, z + .025)], CL(1.18 if q else 1.0), 20, c=(.58 + .20 * i, .02 + .06 * (i % 2), 0))
    k.pillow((-.55, .10, .14), (.24, .30, .26), Mat("film", "#c8c4bc", .25, wear=0, dirt=.2, cut=False), .06, (5, 6, 5), puff=.02, noise=.01)


@kind("sewing_table", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=1200)
def sewing_table(k):
    """a machine on its table with half a jacket under the needle, a lamp, spools, a tape measure"""
    c, m = k.each([("#1c1d1f", "iron"), ("#d8d4c4", "mod"), ("#3a6a5a", "iron"), ("#e2dcd0", "mod")])
    table(k, 1.10, .56, .74, k.each([OAK, PALE, WALNUT, PALE]))
    z = .74
    B = glaze(c, .15)
    k.box((.08, .02, z + .025), (.42, .19, .05), Mat("wood_finish", "#6a4026", .3, wear=.1, dirt=.1) if m == "iron" else B, .010), k.box((.08, .02, z + .055), (.40, .17, .012), B, .004)
    k.loft([np.column_stack([.235 + .045 * np.cos(t) * q, .02 + .045 * np.sin(t) * q, np.full(12, z + .06 + h)]) for t in [np.linspace(0, TAU, 12, endpoint=False)] for h, q in ((0, 1.1), (.06, .85), (.14, .85), (.20, 1.0), (.235, .9))], B, sharp=60)
    k.tube(spline([(.235, .02, z + .245), (.12, .02, z + .262), (-.02, .02, z + .250), (-.075, .02, z + .240)], 5), np.linspace(.044, .034, 16), B, 12), k.box((-.075, .02, z + .195), (.065, .070, .125), B, .015), k.tube([(-.075, .02, z + .14), (-.075, .02, z + .075)], .005, CHROME, 7), k.box((-.075, .008, z + .070), (.022, .04, .006), CHROME, .001)
    with k.at(.285, .02, z + .245, ry=90):
        k.lathe(fillet([(0, 0), (.066, 0), (.072, .006), (.072, .020), (.060, .026), (0, .026)], .003), CHROME if m == "iron" else B, 24)
    for i in range(2):
        k.lathe([(0, z + .285), (.016, z + .285), (.016, z + .289), (.012, z + .291), (.012, z + .325), (.016, z + .327), (.016, z + .331), (0, z + .331)], glaze(["#c8322c", "#e8c23a"][i], .5), 12, c=(.17 - .10 * i, .02, 0))
    if m == "iron":
        k.box((.10, -.0365 + .018, z + .262), (.16, .003, .022), BRASS, 0, detail=True)
    F = Mat("canvas", k.each(["#4a5a78", "#b8743a", "#8a8c8e", "#7a2f3a"]), .95, wear=0, dirt=0)

    def cloth(u, v):
        x = -.50 + .62 * u
        y = -.46 + .62 * v
        over = np.clip(-.29 - y, 0, 1)
        return np.column_stack([x + .02 * np.sin(v * 7), np.maximum(y, -.292 - .018 * np.sin(u * 14) - .01), z + .0665 + .013 * np.sin(u * 9 + v * 4) ** 2 + .010 * np.sin(v * 13 + u * 3) ** 2 - over * 1.9 - .058 * np.clip((-.05 - x) * 8, 0, 1) * (over <= 0)])
    k.grid(cloth, 24, 22, F, thick=.004)
    for i in range(6):
        x = .36 + .045 * (i % 3) + .01, .12 - .05 * (i // 3)
        k.lathe([(0, z), (.015, z), (.015, z + .004), (.011, z + .006), (.011, z + .040), (.015, z + .042), (.015, z + .046), (0, z + .046)], Mat("canvas", ["#c8322c", "#2f5a8a", "#e0b03a", "#3a7a4a", "#efe8d8", "#26282b"][i], .8, wear=0, dirt=0), 12, c=(*x, 0))
    k.tube(spline([(.32, -.18, z + .003), (.42, -.12, z + .012), (.50, -.20, z + .003), (.44, -.26, z + .010), (.36, -.24, z + .003)], 5), .008, Mat("canvas", "#e8d05a", .7, wear=0, dirt=0), 5, flat=.12, up=(0, 0, 1))
    k.lathe(fillet([(0, z), (.07, z), (.07, z + .015), (.012, z + .025), (0, z + .025)], .003), BLACK, 18, c=(-.42, .18, 0)), k.tube([(-.42, .18, z + .02), (-.45, .20, z + .30), (-.28, .10, z + .45)], .007, BRASS, 7)
    with k.at(-.26, .085, z + .425, ry=30, rx=14):
        k.lathe([(.016, .05), (.022, .045), (.062, -.03), (.058, -.03), (.018, .035), (0, .04)], paint(k.each(["#2f5a4a", "#c8502c", "#e6e2d6", "#26282b"]), .3), 20), k.lathe([(0, -.028), (.02, -.022), (.022, .0), (0, .02)], Mat("ceramic", "#fff0cc", .2, wear=0, dirt=0, glow=True), 10)
    k.box((0, .55, .43), (.42, .40, .045), k.each([OAK, PALE, WALNUT, PALE]), .008)
    for s in (-1, 1):
        for t in (-1, 1):
            k.tube([(s * .17, .55 + t * .16, .42), (s * .20, .55 + t * .19, 0)], .014, k.each([OAK, PALE, WALNUT, PALE]), 7)


@kind("floor_loom", 3, WIN, "window", scale=(1, 1), budget=8300, coarse=1600)
def floor_loom(k):
    """a loom with a cloth half done: threads, heddles, treadles, a bench with shuttles"""
    m = k.each([PALE, OAK, WALNUT])
    W, D = 1.25, 1.05
    for s in (-1, 1):
        x = s * W / 2
        k.box((x, 0, .10), (.055, D, .07), m, .004), k.box((x, 0, .72), (.055, D, .07), m, .004)
        for y, h in ((-D / 2 + .05, .92), (.05, 1.62), (D / 2 - .05, .92)):
            k.box((x, y, h / 2), (.055, .07, h), m, .004, (1, 1, 4), grain=2)
    for y, z in ((-D / 2 + .05, .16), (D / 2 - .05, .16), (.05, 1.60), (.05, .10)):
        k.box((0, y, z), (W, .055, .07), m, .004, grain=0)
    k.tube([(-W / 2, -D / 2 + .02, .90), (W / 2, -D / 2 + .02, .90)], .032, m, 14), k.tube([(-W / 2, D / 2 - .02, .90), (W / 2, D / 2 - .02, .90)], .032, m, 14)
    cols = k.each([["#c8502c", "#e8dcc0", "#2f4a5a", "#e8dcc0"], ["#5a7a5a", "#e8e0cc", "#d8b04a", "#e8e0cc"], ["#8a2f3a", "#26282b", "#d8c8a8", "#26282b"]])
    w = W - .30
    cy = -D / 2 + .02
    k.grid(lambda u, v: np.column_stack([(u - .5) * w, cy - .034 * np.cos(np.clip(v * 4, 0, 1) * math.pi / 2) + .40 * np.clip(v - .25, 0, 1), np.where(v < .25, .62 + .28 * v * 4, .934 - 0 * v)]), 2, 48, Mat("canvas", "#ffffff", .95, wear=0, dirt=0, dust=0), thick=.004, tint=lambda u, v: np.array([lin(cols[int(q)]) for q in np.floor(v * 23) % 4]))
    y1, y2 = cy + .30, D / 2 - .02
    n = 54 if not k.lod else 16
    for i in range(n):
        x = (i / (n - 1) - .5) * w
        zz = 1.0 if i % 2 else .885
        k.tube([(x, y1, .934), (x, .05 + (.04 if i % 2 else -.02), zz), (x, y2, .934)], .0012 if not k.lod else .003, Mat("canvas", cols[1] if i % 7 else cols[0], .9, wear=0, dirt=0), 3, simplify=False)
    for j in range(4):                                                         # four shafts with their heddles
        y, dz = -.03 + .045 * j, (.06 if j % 2 else -.04)
        for z in (.78 + dz, 1.12 + dz):
            k.box((0, y, z), (w + .16, .012, .032), PALE, .002)
        for i in range(27 if not k.lod else 9):
            k.box((((i + .5) / (27 if not k.lod else 9) - .5) * w, y, .95 + dz), (.0016 if not k.lod else .004, .003, .32), STEEL, 0)
        k.tube([(-.3, y, 1.13 + dz), (-.3, y, 1.57)], .0025, ROPE, 4), k.tube([(.3, y, 1.13 + dz), (.3, y, 1.57)], .0025, ROPE, 4)
    k.box((0, -.17, .88), (w + .2, .04, .045), m, .004), k.box((0, -.17, 1.06), (w + .2, .04, .045), m, .004)      # beater
    for i in range(40 if not k.lod else 12):
        k.box((((i + .5) / (40 if not k.lod else 12) - .5) * w, -.17, .97), (.002, .012, .14), STEEL, 0)
    for s in (-1, 1):
        k.box((s * (w / 2 + .08), -.17, .58), (.035, .04, 1.0), m, .003, grain=2)
    for j in range(6):
        k.box((-.25 + .10 * j, -.05, .13 + .012 * (j % 3)), (.045, .62, .022), m, .003, grain=1)
    k.box((0, -.86, .50), (.80, .26, .035), m, .006, grain=0)
    for s in (-1, 1):
        k.box((s * .36, -.86, .24), (.035, .24, .48), m, .004, grain=2)
    for i in range(3):
        with k.at(-.22 + .21 * i, -.86, .537, rz=k.u(-20, 20)):
            k.loft([np.column_stack([np.full(8, x), .020 * q * np.cos(t), .012 * q * np.sin(t)]) for t in [np.linspace(0, TAU, 8, endpoint=False)] for x, q in ((-.13, .1), (-.09, .8), (0, 1.0), (.09, .8), (.13, .1))], WALNUT, sharp=70), k.tube([(-.045, 0, .012), (.045, 0, .012)], .010, Mat("canvas", cols[i], .9, wear=0, dirt=0), 8)


# ------------------------------------------------------------------ music
@kind("strings_group", 5, WIN, "window", scale=(1, 1), budget=8300, coarse=1300)
def strings_group(k):
    """a cello on its spike, a double bass, violins on a rail, a harp"""
    V = lambda c="#8a4a22": Mat("wood_finish", c, .18, wear=.04, dirt=.06, var=.12)  # noqa: E731
    EB = Mat("wood_finish", "#1c1614", .3, wear=.05, dirt=.05)

    def fiddle(L, c, rib=.17):
        """a body of length L from z = 0, front to -y, with neck and scroll"""
        t = np.unique(np.r_[np.linspace(0, 1, 30 if not k.lod else 9), [.025, .335, .365, .385, .61, .63, .965]])
        w = np.interp(t, [0, .025, .08, .17, .27, .335, .365, .385, .44, .50, .56, .61, .63, .66, .74, .83, .91, .965, 1], [.03, .16, .255, .295, .283, .250, .262, .205, .172, .163, .172, .205, .238, .222, .235, .228, .19, .11, .035])
        z = t * L
        P = np.vstack([np.column_stack([w * L, z]), np.column_stack([-w * L, z])[::-1]])
        with k.at(rx=90):
            k.prism(P, -rib * L * .5, rib * L * .5, V(c), .012 * L, steps=2)
            k.prism((P - [0, L * .5]) * .93 + [0, L * .5], rib * L * .5, rib * L * .5 + .010 * L, V(lin(c) * 1.3), .006 * L)
        y = -rib * L * .5 - .012 * L
        for s in (-1, 1):                                                      # the holes shaped like an f
            q = np.linspace(0, 1, 7)
            k.tube(np.column_stack([s * L * (.105 + .030 * np.sin((q - .5) * 4.2)), np.full(7, y - .001), L * (.36 + .17 * q)]), .0065 * L, EB, 5, flat=.25, up=(0, 1, 0))
        k.box((0, y - .030 * L, L * .445), (.12 * L, .012 * L, .070 * L), V("#c9a26a"), .003), k.beam((0, y - .030 * L, .06 * L), (0, y - .050 * L, .34 * L), .085 * L, .018 * L, EB, (0, 1, 0), .003)
        top = L * 1.62
        k.beam((0, y - .035 * L, L * .60), (0, y + .010 * L, L * 1.40), .050 * L, .020 * L, EB, (0, 1, 0), .003), k.beam((0, y + .0, L * .97), (0, y + .030 * L, L * 1.42), .045 * L, .045 * L, V(c), (0, 1, 0), .006)
        k.beam((0, y + .025 * L, L * 1.40), (0, y + .055 * L, top - .05 * L), .050 * L, .045 * L, V(c), (0, 1, 0), .005)
        with k.at(0, y + .050 * L, top - .02 * L, ry=90):
            k.lathe([(0, -.040 * L), (.030 * L, -.036 * L), (.042 * L, -.02 * L), (.042 * L, .02 * L), (.030 * L, .036 * L), (0, .040 * L)], V(c), 14)
        for i in range(4):
            x = (i - 1.5) * .018 * L
            k.tube([(x, y - .055 * L, .32 * L), (x, y - .072 * L, .48 * L), (x * .7, y - .004 * L, L * 1.40)], .0016 + .0006 * L, STEEL, 3, simplify=False), k.tube([((1 if i % 2 else -1) * .025 * L, y + .035 * L, L * (1.44 + .028 * i)), ((1 if i % 2 else -1) * .095 * L, y + .035 * L, L * (1.445 + .028 * i))], [.009 * L, .013 * L], EB, 6)
    if k.n in (0, 3):                                                          # cello on a stand
        with k.at(-.20, .05, .16, rx=-9):
            fiddle(.75, "#6a3214" if k.n == 0 else "#54240f"), k.tube([(0, 0, .0), (0, .0, -.16)], .005, STEEL, 6)
        k.tube([(-.42, -.02, .012), (-.20, .26, .012), (.02, -.02, .012)], .010, BLACK, 7), k.tube([(-.20, .26, .012), (-.20, .24, .80)], .011, BLACK, 7), k.tube([(-.34, .10, .80), (-.20, .24, .80), (-.06, .10, .80)], .010, BLACK, 7)
        with k.at(.36, .10, 0):                                                # and a music stand with a sheet
            for i in range(3):
                a = i * TAU / 3 + .5
                k.tube([(0, 0, .16), (.22 * math.cos(a), .22 * math.sin(a), .008)], .007, BLACK, 6)
            k.tube([(0, 0, .12), (0, 0, 1.08)], .008, BLACK, 7)
            with k.at(0, -.01, 1.16, rx=-24):
                k.box((0, 0, 0), (.46, .006, .30), BLACK, .002), k.box((0, -.02, -.15), (.46, .045, .006), BLACK, .001)
                for s in (-1, 1):
                    k.box((s * .115, -.005, .0), (.21, .002, .28), Mat("paper", "#f2ecdc", .8, wear=0, dirt=.03), 0)
                    for j in range(6):
                        k.box((s * .115, -.0066, .11 - .043 * j), (.18, .0006, .011), Mat("paint", "#6a665e", .8, wear=0, dirt=0), 0, detail=True)
    elif k.n == 1:                                                             # a double bass and its stool
        with k.at(0, .08, .14, rx=-8):
            fiddle(1.12, "#5f3014", .17), k.tube([(0, 0, 0), (0, 0, -.14)], .008, STEEL, 7)
        k.box((0, .46, .02), (.6, .10, .04), BLACK, .004), k.tube([(0, .46, .02), (0, .40, 1.05)], .014, BLACK, 8), k.box((0, .33, 1.05), (.5, .06, .05), felt("#7a2a2a"), .015)
        k.lathe(fillet([(0, .66), (.16, .66), (.17, .69), (.16, .72), (0, .725)], .01), Mat("leather", "#26201e", .4), 22, c=(.68, .06, 0))
        for i in range(4):
            a = i * TAU / 4 + .7
            k.tube([(.68 + .10 * math.cos(a), .06 + .10 * math.sin(a), .66), (.68 + .19 * math.cos(a), .06 + .19 * math.sin(a), 0)], .013, WALNUT, 7)
    elif k.n in (2, 4):                                                        # violins on a rail
        for s in (-1, 1):
            k.box((s * .60, .10, .75), (.045, .045, 1.5), WALNUT, .003, grain=2), k.box((s * .60, .02, .02), (.05, .40, .04), WALNUT, .004)
        for z in (1.46, .80):
            k.box((0, .10, z), (1.24, .035, .05), WALNUT, .003)
            for i in range(4):
                x = -.45 + .30 * i
                with k.at(x, .02, z - .60 + .03, rx=-3, rz=k.u(-5, 5)):
                    fiddle(.36 * (1 if (i + k.n) % 3 else .92), ["#7c4018", "#5a2610", "#8a5420", "#44200f"][(i + (z > 1) + k.n) % 4])
                k.tube([(x - .03, .07, z), (x - .03, .0, z + .0), (x + .03, .0, z + .0), (x + .03, .07, z)], .005, BRASS, 6)


@kind("grand_piano", 3, WIN, "window", scale=(1, 1), budget=8300, coarse=1800)
def grand_piano(k):
    """a small grand with its lid up, keys to the window, and a bench"""
    m = Mat("wood_finish", k.each(["#121214", "#5a2f1a", "#e6e2d8"]), .08, wear=.02, dirt=.06, dust=.12)
    gold = Mat("steel", "#b8944a", .35, wear=0, dirt=.05)
    W, L = 1.46, 1.52
    P = [(-W / 2, 0), (W / 2, 0), (W / 2, .42)] + [tuple(p[:2]) for p in spline([(W / 2, .42, 0), (.58, .72, 0), (.28, .92, 0), (.10, 1.24, 0), (-.22, 1.50, 0), (-.52, 1.46, 0), (-W / 2, 1.22, 0)], 4)[1:]]
    P = np.array(P) - [0, L / 2]
    q = P.mean(0)
    k.prism(P, .60, .64, m, .004), k.prism(P, .64, .93, m, .006, holes=[q + (P - q) * .945], steps=2)
    k.prism(q + (P - q) * .945, .80, .81, gold), k.box((0, -L / 2 + .30, .85), (W * .93, .05, .08), felt("#7a1f24"), .004)
    for i in range(34 if not k.lod else 12):                                   # strings
        x = -.62 + 1.2 * i / (33 if not k.lod else 11)
        y1 = np.interp(x, [-.7, -.4, -.2, .1, .3, .6], [1.15, 1.38, 1.40, 1.12, .82, .60]) - L / 2
        k.tube([(x, -L / 2 + .33, .848), (x - .10 * (1 - x), y1 - .06, .848)], .0016 if not k.lod else .004, gold.but(tint=lin("#d8c8a0")), 3)
    for x, y in ((-.62, -L / 2 + .14), (.62, -L / 2 + .14), (-.30, .52)):
        k.tube([(x, y, .60), (x, y, .52), (x, y, .10)], [.055, .045, .026], m, 12), k.lathe([(0, .0), (.03, 0), (.03, .045), (0, .05)], gold, 10, c=(x, y, 0)), k.box((x, y, .56), (.13, .13, .09), m, .008)
    y0 = -L / 2
    k.box((0, y0 - .06, .645), (W, .30, .06), m, .006), k.box((0, y0 - .012, .755), (W * .93, .025, .16), m, .004)
    for s in (-1, 1):
        k.box((s * (W / 2 - .03), y0 - .06, .72), (.06, .30, .12), m, .015)
    wk = 1.24 / 52
    k.box((0, y0 - .115, .688), (1.24, .15, .022), glaze("#f0ece0", .15), .001)
    for i in range(51 if not k.lod else 0):
        k.box((-.62 + (i + 1) * wk, y0 - .115, .6995), (.0012, .15, .001), BLACK, 0, detail=True)
    for o in range(8):
        for d in (1, 2, 4, 5, 6):
            x = -.62 + (o * 7 + d + 2) * wk
            if x < .61:
                k.box((x, y0 - .085, .708), (.011, .092, .018), glaze("#0c0c0d", .15), .002)
    with k.at(0, y0 + .26, .95, rx=-18):
        k.box((0, 0, .12), (.72, .014, .24), m, .004)
        for s in (-1, 1):
            k.box((s * .11, -.012, .13), (.20, .003, .26), Mat("paper", "#f2ecdc", .8, wear=0, dirt=.03), 0)
    with k.at(-W / 2, 0, .935, ry=-36):                                        # the lid stands open to the right
        k.prism((P + [W / 2, 0])[[i for i in range(len(P))]] * [1, 1], .0, .022, m, .004)
    k.tube([(.52, -.10, .92), (.30, -.10, 1.68)], .012, m, 8)
    k.box((0, y0 + .04, .42), (.16, .05, .36), m, .006), k.box((0, y0 + .0, .24), (.24, .12, .04), m, .006)
    for i in range(3):
        k.box((-.06 + .06 * i, y0 - .07, .225), (.024, .10, .010), gold, .004)
    k.box((0, y0 - .62, .44), (.76, .34, .05), m, .006), k.pillow((0, y0 - .62, .49), (.74, .32, .07), Mat("leather", "#1c1a1a", .35), .03, (8, 4, 2), puff=.01)
    for s in (-1, 1):
        for t in (-1, 1):
            k.tube([(s * .34, y0 - .62 + t * .13, .42), (s * .34, y0 - .62 + t * .13, 0)], [.026, .017], m, 8)


@kind("amp_stack", 4, WIN, "window", scale=(1, 1), budget=7500, coarse=1200)
def amp_stack(k):
    """amplifiers one on the other, knobs and a cloth front, a cable in a heap, an electric guitar that leans on them"""
    TX = Mat("leather", k.each(["#1c1c1e", "#c9a878", "#5a1f24", "#2a3a3a"]), .7, wear=.25, dirt=.2)
    GR = Mat("canvas", k.each(["#2a2a2c", "#7a5a3a", "#c8b890", "#8a8c8c"]), .95, wear=0, dirt=.15, scale=.5)

    def cab(x, z, w, h, d, head=False):
        k.box((x, 0, z + h / 2), (w, d, h), TX, .012, (2, 1, 2))
        top = .085 if not head else h - .07
        k.box((x, -d / 2 - .001, z + (h - top) / 2 + .005), (w - .06, .012, h - top - .05), GR, .003) if not head else None
        k.box((x, -d / 2 - .002, z + h - top / 2 - .012 if not head else z + h / 2), (w - .06, .012, top - .02), Mat("steel", k.each(["#b89a4a", "#b8bbbc", "#1c1c1e", "#b8bbbc"]), .35, wear=.1, dirt=.1), .002)
        zk = z + h - top / 2 - .012 if not head else z + h / 2
        for i in range(8):
            with k.at(x - w / 2 + .10 + i * (w - .22) / 7, -d / 2 - .008, zk, rx=90):
                k.lathe([(.014, 0), (.0135, .012), (.009, .020), (0, .021)], glaze("#141415" if k.n != 2 else "#e8dcc0", .3), 12)
        k.lathe([(0, 0), (.006, 0), (.004, .007), (0, .008)], Mat("plastic", "#ff3a2a", .2, wear=0, glow=True), 8, c=(x + w / 2 - .055, -d / 2 - .016, zk))
        words(k, k.each(["GRUMBLE", "Honey", "VOLT", "Moss"]), k.each(["Bungee", "Pacifico", "ArchivoBlack", "Pacifico"]), .055, "#e8e0cc" if k.n != 2 else "#2a1a14", x, -d / 2 - .0075, z + (h - top) * .80, .26) if not head else None
        for s in (-1, 1):
            for t in (0, 1):
                k.box((x + s * (w / 2 - .016), -d / 2 + .014, z + .018 + t * (h - .036)), (.044, .044, .044), CHROME if k.n != 1 else BRASS, .008)
        k.tube(fillet([(x - .11, 0, z + h), (x - .10, 0, z + h + .035), (x + .10, 0, z + h + .035), (x + .11, 0, z + h)], .015), .010, BLACK, 7, flat=.5)
    if k.n in (0, 3):
        cab(-.05, .02, .74, .74, .34), cab(-.05, .775, .70, .24, .26, True)
    else:
        cab(-.12, .02, .64, .52, .28), cab(-.08, .555, .46, .40, .24), cab(.50, .02, .38, .36, .22)
    for x in (-.36, .26) if k.n in (0, 3) else (-.38, .14, .36, .64):
        k.box((x, -.06, .01), (.05, .05, .02), RUB, .003)
    P = [(.10 + .16 * math.cos(t) * (1 + .12 * math.sin(t * 3)), -.42 + .13 * math.sin(t), .012 + .010 * (i % 3)) for i, t in enumerate(np.linspace(0, TAU * 3.2, 46))]
    k.tube(P, .0045, RUB, 5, simplify=False)
    with k.at(.46 if k.n in (0, 3) else .28, -.22 if k.n in (0, 3) else -.30, .03, rx=-15, ry=-6):      # the guitar
        a = np.linspace(0, TAU, 40, endpoint=False)
        r = .165 * (1 + .16 * np.cos(2 * (a - .1)) + .10 * np.sin(a * 3 + .6) - .08 * np.cos(a * 4))
        B = np.column_stack([r * np.cos(a) * .92, .20 + r * np.sin(a) * 1.18])
        c = k.each(["#a82a22", "#2f5a7a", "#e8dcc0", "#d89a2a"])
        with k.at(rx=90):
            k.prism(B, -.020, .020, glaze(c, .08), .008, steps=2), k.prism((B - [0, .2]) * [.55, .60] + [.035, .19], .0201, .0225, glaze("#f0ece0" if k.n != 2 else "#26282b", .2), .001)
        for z in (.15, .21, .27):
            k.box((0, -.026, z), (.085, .010, .020), BLACK, .003)
        k.box((0, -.026, .09), (.080, .010, .030), CHROME, .002), k.box((0, -.012, .62), (.046, .022, .62), Mat("wood_finish", "#c99a5a", .25, wear=.05), .006, grain=2), k.box((0, -.0245, .60), (.044, .005, .58), Mat("wood_finish", "#3a2418", .4), .001, grain=2)
        with k.at(rx=90):
            k.prism([(-.028, .93), (.028, .93), (.045, 1.09), (-.02, 1.10), (-.036, 1.04)], .0, .016, Mat("wood_finish", "#c99a5a", .25), .003)
        for i in range(6):
            x = (i - 2.5) * .0062
            k.tube([(x, -.033, .09), (x, -.0285, .93)], .0007 if not k.lod else .0018, STEEL, 3), k.tube([(-.035, -.012, .95 + .024 * i), (-.058, -.012, .95 + .024 * i)], .006, CHROME, 6)
        for i in range(14):
            k.box((0, -.0275, .88 - .56 * (1 - .944 ** i)), (.042, .0012, .0022), CHROME, 0, detail=True)


# ------------------------------------------------------------------ quiet things
@kind("glass_gardens", 5, WIN, "window", scale=(1, 1), budget=8300, coarse=1300, grown=True)
def glass_gardens(k):
    """moss, ferns and stones under bells and in tanks, on a table"""
    table(k, 1.15, .52, .72, k.each([PALE, WALNUT, OAK, PALE, WALNUT]), shelf=.22)
    z = .72
    MO = lambda: Mat("fleece", lin(k.pick("#5f7f34 #4f7030 #7a9440")) * 1.0, .98, wear=0, dirt=0, dust=0)  # noqa: E731
    big = {0: 1, 1: 1.35, 2: 1.7}[k.lod]

    def inside(x, y, r, h, sd):
        k.lathe([(0, z + .004), (r, z + .004), (r, z + .05), (0, z + .055)], Mat("soil", "#4a3a2c", .95, wear=0, dirt=0, cut=False), 18, c=(x, y, 0)), k.lathe([(r + .001, z + .004), (r + .001, z + .022)], Mat("concrete", "#a8a090", .9, wear=0), 18, c=(x, y, 0))
        for i in range(4):
            a = i * 1.7 + sd
            ball(k, (x + r * .5 * math.cos(a), y + r * .5 * math.sin(a), z + .055), r * .42, MO(), (1, 1, .45), 11, 6)
        k.box((x + r * .3, y - r * .35, z + .072), (r * .4, r * .3, r * .3), Mat("concrete", "#8a8880", .9, wear=0), .008)
        for i in range({0: 11, 1: 6, 2: 4}[k.lod]):
            a = i * 2.4 + sd
            sprig(k, f"fern_{i % 2}", (x + r * .2 * math.cos(a), y + r * .2 * math.sin(a), z + .06), (math.cos(a) * .8, math.sin(a) * .8, 1.1), min(h * .55, r * 1.1) * k.u(.7, 1.0) * big, droop=.35, tint=lin("#a8cc78") * k.u(.8, 1.1))
    G = Mat("ceramic", "#c4d4cc", .05, wear=0, dirt=0)
    spots = k.each([[(-.36, .02, .13, .34, 0), (.0, -.04, .10, .26, 0), (.36, .04, .15, .30, 1)], [(-.30, .0, .16, .32, 1), (.12, .05, .11, .36, 0), (.42, -.08, .08, .20, 0)], [(-.38, .05, .10, .28, 0), (-.08, -.03, .13, .38, 0), (.32, .02, .17, .30, 1)], [(-.32, .02, .17, .36, 1), (.12, -.06, .09, .24, 0), (.40, .04, .12, .30, 0)], [(-.36, -.02, .12, .30, 0), (.04, .04, .15, .40, 0), (.42, -.04, .10, .26, 0)]])
    for i, (x, y, r, h, box) in enumerate(spots):
        inside(x, y, r * (.92 if not box else .95), h, i + k.n)
        if box:
            with k.at(x, y, 0):
                edges(k, r * 2.1, r * 2.1, z, z + h, BLACK if k.n != 3 else BRASS, .0045), k.box((0, 0, z + .003), (r * 2.1, r * 2.1, .006), BLACK if k.n != 3 else BRASS, .001)
        else:                                                                  # a bell: rings and a knob are all one sees of it
            k.lathe([(0, z), (r + .03, z), (r + .032, z + .008), (r + .03, z + .012), (0, z + .012)], WALNUT if i % 2 else PALE, 24, c=(x, y, 0))
            ring(k, r + .003, z + .015, .0028, G, 26, (x, y)), ring(k, r * .72, z + h * .93, .0022, G, 20, (x, y))
            for s in range(4 if not k.lod else 2):
                a = s * TAU / 4 + .5
                k.tube(spline([(x + r * math.cos(a), y + r * math.sin(a), z + .015), (x + r * 1.0 * math.cos(a), y + r * math.sin(a), z + h * .65), (x + r * .72 * math.cos(a), y + r * .72 * math.sin(a), z + h * .93), (x, y, z + h)], 4), .0011, G, 3)
            ball(k, (x, y, z + h + .016), .016, G, nu=12, nv=8)
    for i in range(3):
        x = -.36 + .34 * i
        k.lathe(fillet([(0, .231), (.09, .231), (.12, .29), (.115, .37), (.105, .37), (.105, .29), (0, .25)], .006), glaze(["#d8d2c2", "#5a6a5a", "#b8743a"][(i + k.n) % 3], .3), 20, c=(x, .02, 0)), ball(k, (x, .02, .37), .095, MO(), (1, 1, .55), 12, 7)


@kind("house_models", 5, WIN, "window", scale=(1, 1), budget=8300, coarse=1500)
def house_models(k):
    """an architect's window: a white model of a block on a plinth, trees of wire, a tower of balsa, rolls of plans"""
    WH = Mat("paper", "#eceae2", .7, wear=0, dirt=.04)
    BA = Mat("wood", "#d8b888", .75, wear=0, dirt=.05, scale=.5)
    k.box((0, 0, .40), (1.10, .62, .80), paint(k.each(["#e4e2da", "#26282b", "#e4e2da", "#b8bab4", "#26282b"]), .5), .004, (2, 1, 2)), k.box((0, 0, .812), (1.14, .66, .024), k.each([BA, WH, BA, WH, BA]), .002)
    z = .824
    g = np.random.default_rng(k.seed)

    def block(x, y, w, d, h, m, win=True):
        k.box((x, y, z + h / 2), (w, d, h), m, .0008)
        n = max(2, int(h / .036))
        for i in range(n):
            for t in range(max(2, int(w / .032))):
                q = max(2, int(w / .032))
                if win:
                    k.box((x - w / 2 + (t + .5) * w / q, y - d / 2 - .0002, z + (i + .55) * h / n), (.013, .0016, .019), Mat("plastic", "#5a6266", .4, wear=0, dirt=0), 0, detail=True)
        k.box((x, y, z + h + .003), (w + .006, d + .006, .005), m, 0)
    if k.n in (0, 3):
        x = -.50
        while x < .46:                                                         # a row of houses with bays and gables
            w, h, d = g.uniform(.085, .115), g.uniform(.13, .22), .19
            m = BA if g.random() < .12 else WH
            block(x + w / 2, .13, w * .96, d, h, m)
            k.box((x + w * .33, .13 - d / 2 - .012, z + h * .58), (w * .38, .026, h * .62), m, .001)
            if g.random() < .5:
                with k.at(x + w / 2, .13, z + h, rz=90):
                    with k.at(rx=90):
                        k.prism([(-d / 2, 0), (d / 2, 0), (0, .05)], -w * .48, w * .48, m)
            for s in range(4):
                k.box((x + w * .78, .13 - d / 2 - .006 - .008 * s, z + .010 * (4 - s) / 2), (w * .26, .008, .010 * (4 - s)), m, 0)
            x += w
        for i in range(8):
            k.box((-.44 + .13 * i, -.12, z + .006), (.075, .032, .012), WH, .004)      # cars
    elif k.n in (1, 4):
        block(-.20, .05, .17, .17, .52 if k.n == 1 else .40, WH if k.n == 1 else BA), block(.08, .12, .22, .14, .22, WH), block(.36, .02, .16, .30, .14, WH if k.n == 1 else BA), block(-.42, -.10, .10, .22, .10, WH)
        for i in range(12):
            k.box((-.20, .05, z + .05 + .038 * i), (.182, .182, .003), BA if k.n == 1 else WH, 0)
    else:                                                                      # one house cut open
        for s, x in ((1, -.30), (1, .02), (1, .30)):
            k.box((x, .08, z + .16), (.010, .36, .32), BA, .0005)
        for i in range(3):
            k.box((0, .08, z + .005 + .105 * i), (.62, .36, .010), BA, .0005)
        k.box((0, .26, z + .16), (.62, .010, .32), WH, .0005)
        with k.at(0, .08, z + .32, rz=90):
            with k.at(rx=90):
                k.prism([(-.20, 0), (-.19, 0), (0, .15), (.19, 0), (.20, 0), (0, .165)], -.32, .32, WH)
        for i in range(9):
            k.box((-.27 + .013 * i, -.02, z + .012 + .011 * i), (.013, .07, .006), WH, 0)
        for x, y, a, b, h in ((.12, .10, .08, .05, .03), (.20, .16, .05, .05, .05), (-.16, .20, .10, .05, .03), (.12, .18, .04, .04, .06)):
            k.box((x, y, z + .010 + h / 2), (a, b, h), WH, .001), k.box((x - .10, y - .06, z + .115 + h / 2), (a * .8, b, h), WH, .001)
    for i in range(9 if not k.lod else 6):                                     # trees: a ball of foam on a pin
        x, y = -.50 + 1.0 * i / 8 + g.uniform(-.02, .02), -.20 - .06 * (i % 2)
        k.tube([(x, y, z), (x, y, z + .05)], .0016, BA, 4), ball(k, (x, y, z + .068), .026, Mat("foam", lin(k.each(["#8a9a6a", "#d8d4c8", "#8a9a6a", "#b8a070", "#d8d4c8"])), .95, wear=0, dirt=0), nu=10, nv=7)
    for i in range(6):                                                         # a basket of rolls next to it
        a = i * TAU / 6
        k.tube([(.74 + .05 * math.cos(a), .06 + .05 * math.sin(a), .03), (.74 + .085 * math.cos(a), .06 + .085 * math.sin(a), .80 + .06 * (i % 3))], .021, Mat("paper", ["#eae6da", "#b8ccd8", "#eae6da"][i % 3], .8, wear=0, dirt=.05), 10)
    k.lathe([(0, 0), (.13, 0), (.145, .40), (.138, .40), (.122, .02), (0, .02)], Mat("wicker", "#b8925a", .9, wear=0, dirt=.1) if k.n % 2 else BLACK, 22, c=(.74, .06, 0))
