"""The fifth set, second part: tacos from a hot plate, tables for records, drums, a net on the lawn, barrels as tables; banners on side walls; and birds that aren't pigeons: geese, herons, the parrots of Telegraph Hill, sparrows, an owl of plastic."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, spline, vnoise
from recipes_block import bulbs
from recipes_corner import BLACK, IRON, ORANGE, PINE, ROPE, RUB, STEEL, WHITE, rope
from recipes_deck import bird
from recipes_fauna import EYE, P3, ball, flesh
from recipes_goods import words
from recipes_shift import CORD, tripod
from recipes_street import netting

HOT = Mat("steel", "#a4a8a9", .35, wear=.3, dirt=.55)
FEATHER = Mat("fleece", "#ffffff", .75, wear=0, dirt=.05, var=.02, dust=0, scale=.6)


# ------------------------------------------------------------------ food, music, games
@kind("taco_stand", 3, {}, "food", scale=(1, 1), budget=16000, coarse=2600, lit=True)
def taco_stand(k):
    """tacos on the pavement: a hot plate with meat, a spit that turns, bowls of salsa and limes, a roof of canvas with bulbs. 3 m along x, the cook behind (+y)"""
    n = k.n
    al = Mat("steel", "#c4c7c8", .35, wear=.2, dirt=.35)
    roof = Mat("canvas", k.each(["#c8322c", "#2f6a4a", "#e0a01c"]), .85, wear=0, dirt=.3, cut=True)
    R, S = 1.46, 1.10
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * R, y * S, 1.06), (.034, .034, 2.12), al, .003), k.box((x * R, y * S, .004), (.12, .12, .008), al, .002)
        k.box((x * R, 0, 2.10), (.028, 2 * S, .028), al, .002), k.box((0, x * S, 2.10), (2 * R, .028, .028), al, .002)

    def top(u, v):
        a = u * 4
        i = np.minimum(a.astype(int), 3)
        t = a - i
        P = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], float) * [R + .06, S + .06]
        q = P[i] * (1 - t)[:, None] + P[i + 1] * t[:, None]
        return np.column_stack([q * v[:, None], 2.14 + .72 * (1 - v) ** 1.15 - .035 * np.sin(t * math.pi) * np.sin(v * math.pi)])

    def flap(u, v):
        P = top(u, np.ones_like(u))
        P[:, 2] -= v * (.24 + .05 * np.abs(np.sin(u * 28 * math.pi))) + .008 * np.sin(u * 60) * v
        return P
    k.grid(top, 24, 7, roof, closed_u=True), k.grid(flap, 112 if not k.lod else 24, 1, roof, closed_u=True)
    words(k, k.each(["TACOS EL FARO", "LA LUNA TACOS", "TACOS DON BETO"]), "ArchivoBlack", .13, "#f4f0e4" if n != 2 else "#7a1f1a", 0, -S - .075, 2.01, 1.9, deep=.001)
    bulbs(k, [(-R, -S + .05, 1.92), (0, -S + .05, 1.90), (R, -S + .05, 1.92)], .36, .05)

    def table(x, y, L, D, z=.86, cl=None):
        k.box((x, y, z), (L, D, .03), HOT, .004), k.box((x, y, z * .30), (L - .08, D - .08, .02), HOT, .003)
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.tube([(x + sx * (L / 2 - .05), y + sy * (D / 2 - .05), 0), (x + sx * (L / 2 - .05), y + sy * (D / 2 - .05), z)], .018, HOT, 8)
        if cl:
            k.box((x, y, z + .017), (L + .02, D + .02, .005), Mat("canvas", cl, .8, dirt=.25), .001)
            k.grid(lambda u, v: np.column_stack([x + (u - .5) * (L + .02), y - D / 2 - .012 - .012 * np.sin(u * 40) * v, z + .017 - .52 * v]), 60 if not k.lod else 12, 3, Mat("canvas", cl, .85, wear=0, dirt=.3), thick=.002)
        return z + .02
    z = table(-.62, -.55, 1.5, .62)                                                        # the plate, meat on it, tortillas
    k.box((-.62, -.55, z + .07), (1.30, .56, .13), HOT, .008), k.box((-.62, -.55, z + .138), (1.24, .50, .012), Mat("steel", "#2c2826", .35, wear=.2, dirt=.7), .003)
    g = np.random.default_rng(n + 9)
    for i, c in enumerate(("#7a3418", "#a8562a", "#5a3820")):
        for j in range(62 if not k.lod else 9):
            with k.at(-1.08 + i * .30 + g.normal(0, .06), -.52 + g.normal(0, .07), z + .152 + .03 * g.random(), rz=g.uniform(0, 180), rx=g.uniform(-25, 25)):
                s = 1 if not k.lod else 2.4
                k.box((0, 0, 0), (.032 * s, .016 * s, .013), Mat("leather", lin(c) * g.uniform(.7, 1.35), .5, wear=0, dirt=.1), .003)
    for i in range(9):
        k.lathe([(0, .006), (.06, .005), (.064, 0), (0, 0)][::-1], Mat("foam", ["#e6cf98", "#dcc088", "#ecdcb0"][i % 3], .85, wear=0, dirt=.12), 16, c=(-.25 + .13 * (i % 3), -.70 + .14 * (i // 3), z + .146 + .004 * g.random()))
    with k.at(-1.02, .62, 0):                                                              # the spit before its glowing bars
        zz = table(0, 0, .62, .56, .80)
        k.tube([(0, 0, zz), (0, 0, zz + .86)], .008, STEEL, 7), k.lathe([(0, zz + .02), (.17, zz + .02), (.18, zz + .035), (0, zz + .035)], STEEL, 22)
        with k.warp(lambda V: V + np.column_stack([(vnoise(V, .03, 4, 2) - .5) * .03, (vnoise(V + 7, .03, 5, 2) - .5) * .03, 0 * V[:, 0]])):
            k.lathe([(0, zz + .10), (.065, zz + .10), (.10, zz + .25), (.135, zz + .45), (.15, zz + .60), (.13, zz + .68), (0, zz + .70)], Mat("leather", "#ffffff", .45, wear=0, dirt=.1), 30 if not k.lod else 14, tint=lambda V: lin("#b8481c") * (.55 + .8 * vnoise(V * [1, 1, 3], .035, 8, 2))[:, None])
        k.lathe([(0, zz + .69), (.05, zz + .70), (.065, zz + .74), (.045, zz + .80), (0, zz + .81)], Mat("foam", "#d8a42a", .7, wear=0, dirt=.1), 14)
        k.box((0, .22, zz + .40), (.36, .05, .70), HOT, .008)
        for i in range(4):
            k.box((0, .192, zz + .15 + i * .165), (.30, .006, .10), Mat("ceramic", "#e0641c", .4, wear=0, dirt=0, glow=True), 0)
    z = table(.92, -.55, 1.10, .62, .80, k.each(["#e6e2d4", "#c8322c", "#3a6a9a"]))        # salsa, limes, napkins
    for i, c in enumerate(("#8a1f14", "#4f7a2a", "#c8641c", "#e6e2d0", "#6a8a3a", "#a82a1c")):
        at = (.52 + .17 * (i % 3), -.70 + .20 * (i // 3), 0)
        k.lathe(fillet([(0, z), (.045, z), (.070, z + .06), (.064, z + .06), (.05, z + .02)], .004), Mat("ceramic", ["#3a3634", "#e6e2d6"][i % 2], .3, wear=0, dirt=.15), 18, c=at), k.lathe([(.062, z + .047), (.03, z + .049), (0, z + .050)], Mat("ceramic", c, .35, wear=0, dirt=.1, var=.25), 16, c=at)
    k.lathe(fillet([(0, z), (.09, z), (.14, z + .08), (.132, z + .08), (.09, z + .015)], .004), STEEL, 20, c=(1.18, -.62, 0))
    for i in range(14):
        a, q = i * 2.4, .10 * math.sqrt((i + .4) / 14)
        ball(k, (1.18 + q * math.cos(a), -.62 + q * math.sin(a), z + .065 + .02 * (i % 3)), .026, Mat("leather", "#6f9a34", .4, wear=0, dirt=.05), 9)
    k.box((1.36, -.40, z + .06), (.12, .10, .12), BLACK, .008), k.box((1.36, -.40, z + .125), (.10, .07, .02), Mat("paper", "#f0eee6", .9, wear=0), .002)
    with k.at(1.0, .62, 0, rz=8):                                                          # a cooler
        k.box((0, 0, .21), (.62, .38, .36), Mat("plastic", "#c8322c" if n != 0 else "#2f5f8a", .45, wear=.3, dirt=.4), .03), k.box((0, 0, .42), (.64, .40, .07), Mat("plastic", "#e8e6de", .45, wear=.3, dirt=.4), .02)
    with k.at(.25, -1.04, 0, rz=-4):                                                       # the board with what there is
        q = Mat("wood_paint", "#1f2422", .85, wear=.2, dirt=.3)
        for s in (-1, 1):
            with k.at(0, s * .16, 0, rx=s * 11):
                k.box((0, 0, .42), (.52, .018, .84), q, .003)
        with k.at(0, -.160, 0, rx=-11):
            for i, t in enumerate(("TACOS $4", "al pastor", "asada", "pollo", "hongos")):
                words(k, t, "CaveatBrush", .095 if not i else .065, ("#f0d878", "#f2efe6", "#f2efe6", "#f2efe6", "#b8d89a")[i], 0, -.0102, .74 - i * .115 - (.02 if i else 0), .40 if i == 0 else None, deep=.0005)


@kind("dj_table", 3, {}, "leisure", scale=(1, 1), budget=9000, coarse=1100)
def dj_table(k):
    """music in the park: a folding table with two decks and a mixer, a speaker on a stand at each side, crates of records"""
    n = k.n
    W = 1.52
    cl = Mat("canvas", k.each(["#7a2a5a", "#d8a01c", "#1f4a5a"]), .9, wear=0, dirt=.25)
    k.box((0, 0, .80), (W, .62, .03), Mat("plastic_grain", "#d6d4cc", .6, dirt=.3), .004), k.box((0, 0, .8175), (W + .04, .65, .005), cl, .001)
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .04), -.325 - .018 * np.sin(u * 46) * v, .822 - .70 * v]), 70 if not k.lod else 14, 3, cl, thick=.003)
    for s in (-1, 1):
        k.tube(fillet([(s * W * .40, -.26, .79), (s * W * .44, -.26, .01), (s * W * .44, .26, .01), (s * W * .40, .26, .79)], .03), .013, BLACK, 7)
        with k.at(s * .48, .02, .82):
            k.box((0, 0, .045), (.44, .35, .07), Mat("steel", "#8a8d8f" if n != 1 else "#23252a", .35, wear=.2, dirt=.2), .01)
            k.lathe(fillet([(0, .08), (.15, .08), (.155, .085), (.155, .098), (0, .10)], .003), BLACK, 30, c=(-.05, 0, 0)), k.lathe([(.151, .100), (.15, .1025), (0, .103)], Mat("plastic", "#0e0e10", .15, wear=0, dirt=0), 30, c=(-.05, 0, 0)), k.lathe([(.05, .104), (0, .1045)], Mat("paper", ["#c8402c", "#e0b02a"][s > 0], .7, wear=0), 18, c=(-.05, 0, 0))
            k.tube(spline([(.17, .13, .12), (.17, .02, .125), (.13, -.06, .115), (.07, -.09, .108)], 4), .0045, STEEL, 6), k.lathe(fillet([(0, .08), (.028, .08), (.028, .13), (0, .13)], .003), STEEL, 14, c=(.17, .13, 0))
        with k.at(s * 1.28, .10, 0, rz=-s * 12):
            tripod(k, .62, .46, BLACK, RUB, .024, .5, .02, .024), k.tube([(0, 0, .30), (0, 0, 1.22)], .018, BLACK, 9)
            q = fillet(np.array([(-.19, -.16, 0), (.19, -.16, 0), (.13, .16, 0), (-.13, .16, 0)]), .02, 2, closed=True)[:, :2]
            with k.at(0, 0, 1.50):
                k.prism(q, -.30, .30, Mat("plastic_grain", "#1d1e20", .55, wear=.3, dirt=.3), .008)
                for zz, r in ((-.10, .135), (.18, .06)):
                    with k.at(0, -.162, zz, rx=90):
                        k.lathe([(0, -.03), (r * .3, -.022), (r * .85, -.002), (r, .006), (r * 1.06, 0)][::-1], Mat("rubber", "#26282b", .6, wear=0, dirt=.2), 22)
            rope(k, [(0, .16, 1.30), (.05 * s, .30, .60), (-.2 * s, .40, .02), (-.7 * s, .35, .014)], .006, CORD, 5, 5)
    k.box((0, .02, .865), (.30, .34, .08), BLACK, .008)
    for i in range(16 if not k.lod else 0):
        k.lathe([(.009, .905), (.008, .922), (0, .923)], [STEEL, WHITE, ORANGE][i % 3], 8, c=(-.10 + .065 * (i % 4), .13 - .055 * (i // 4), 0), detail=i % 2 == 1)
    for x in (-.06, .06):
        k.box((x, -.11, .907), (.018, .07, .003), STEEL, 0), k.box((x, -.10, .914), (.022, .014, .014), WHITE, .002)
    for i in range(1 + n):
        with k.at(-.45 + i * .46, .62, 0, rz=k.u(-8, 8)):
            cr = Mat("plastic", ["#2f5f8a", "#c8322c", "#3a3c3e"][i % 3], .5, wear=.4, dirt=.4)
            k.box((0, 0, .012), (.36, .36, .02), cr, .003)
            for s in (-1, 1):
                k.box((s * .174, 0, .15), (.012, .36, .27), cr, .003), k.box((0, s * .174, .15), (.36, .012, .27), cr, .003)
            m = 26 if not k.lod else 6
            for j in range(m):
                with k.at(0, -.150 + j * .300 / m, .175, rx=-6):
                    k.box((0, 0, 0), (.31, .0045 if not k.lod else .03, .31), Mat("paper", ["#c8a03a", "#b8322c", "#e4e0d2", "#2f4a6a", "#3a3a3c", "#6a8a5a"][(j * 5 + i) % 6], .7, wear=.2, dirt=.15), 0)


@kind("drum_set", 4, {}, "leisure", scale=(1, 1), budget=9000, coarse=1200)
def drum_set(k):
    """who plays on the corner: a small drum kit, pails and pans turned over, two congas and a box to sit on, a steel pan on its stand"""
    n = k.n
    ch = Mat("steel", "#c6c9ca", .16, wear=.1, dirt=.2)
    brass = Mat("steel", "#c8a048", .25, wear=.1, dirt=.3)
    skin = Mat("plastic", "#e9e6dc", .5, wear=.3, dirt=.3)

    def hoop(r, z, h=.012):
        k.lathe(fillet([(r - .002, z - h), (r + .010, z - h), (r + .010, z + h), (r - .002, z + h)], .003), ch, 28)

    def drum(r, h, m, lugs=8):
        k.lathe([(0, -h / 2 - .004), (r * .98, -h / 2 - .004)], skin, 28), k.lathe([(r, -h / 2), (r, h / 2)], m, 28), k.lathe([(r * .98, h / 2 + .004), (0, h / 2 + .004)], skin, 28), hoop(r, -h / 2), hoop(r, h / 2)
        for i in range(lugs if not k.lod else 0):
            c, s = (r + .012) * math.cos(i * TAU / lugs), (r + .012) * math.sin(i * TAU / lugs)
            k.tube([(c, s, -h / 2), (c, s, h / 2)], .004, ch, 5, detail=True)

    def legs(x, y, z, r, a0=.5, t=.007):
        for i in range(3):
            a = a0 + i * TAU / 3
            k.tube([(x, y, z), (x + r * math.cos(a), y + r * math.sin(a), .008)], t, ch, 6)

    def cymbal(x, y, z, r, rx):
        legs(x, y, .32, .24), k.tube([(x, y, .12), (x, y, z)], .010, ch, 7)
        with k.at(x, y, z, rx=rx):
            k.lathe([(0, .024), (.04, .006), (r * .6, -.001), (r, -.008), (r * .6, .002), (.045, .010), (.02, .030), (0, .030)], brass, 32)
    if n == 0:
        shell = Mat("paint", "#8a1f22", .25, .2, wear=.2, dirt=.2)
        with k.at(0, -.18, .27, rx=90):
            drum(.26, .36, shell, 8)
        words(k, "the low tides", "PermanentMarker", .060, "#1b1b1b", 0, -.367, .30, .36, deep=.0005)
        for s in (-1, 1):
            k.tube([(s * .24, -.30, .30), (s * .36, -.40, .01)], .007, ch, 6)
            with k.at(s * .19, -.16, .68, rx=16, ry=-s * 8):
                drum(.14 + .005 * s, .21, shell, 6)
        k.tube([(0, -.16, .50), (0, -.16, .70)], .012, ch, 7), k.tube([(-.10, -.16, .68), (.08, -.16, .68)], .010, ch, 6)
        with k.at(.50, .20, .36):
            drum(.19, .36, shell, 6)
        for i in range(3):
            c, s = math.cos(i * TAU / 3), math.sin(i * TAU / 3)
            k.tube([(.50 + .20 * c, .20 + .20 * s, .40), (.50 + .22 * c, .20 + .22 * s, .008)], .007, ch, 6)
        with k.at(-.38, .22, .56, rx=6):
            drum(.17, .14, Mat("steel", "#b8bcbd", .2, wear=.1, dirt=.2), 8)
        legs(-.38, .22, .40, .24, 0), k.tube([(-.38, .22, .20), (-.38, .22, .50)], .010, ch, 6)
        cymbal(-.62, -.10, 1.02, .22, 14), cymbal(.62, -.22, 1.10, .25, 18), cymbal(-.72, .30, .80, .17, 0)
        k.lathe(fillet([(0, .48), (.15, .48), (.16, .53), (.14, .56), (0, .565)], .015), BLACK, 20, c=(.04, .62, 0)), legs(.04, .62, .42, .22, .4, .010), k.tube([(.04, .62, .30), (.04, .62, .49)], .014, ch, 7)
    elif n == 1:
        for x, y, r, h, c in ((-.42, 0, .15, .37, "#e4e2da"), (-.05, -.16, .15, .37, "#d8701c"), (.32, .0, .15, .37, "#e4e2da"), (.60, .32, .12, .24, "#3f6a9a")):
            k.lathe(fillet([(r, 0), (r + .008, .0), (r + .008, .03), (r - .004, .04), (r * .86, h), (0, h + .002)], .005), Mat("plastic", c, .45, wear=.5, dirt=.5), 26, c=(x, y, 0))
        for x, y, r in ((-.66, .34, .16), (.02, .26, .13)):
            k.lathe([(r, .0), (r * .8, .055), (0, .055)], Mat("steel", "#8a8d8e", .35, wear=.5, dirt=.5), 22, c=(x, y, 0)), k.beam((x + r * .8, y, .05), (x + r * 1.9, y + .05, .03), .028, .012, BLACK, (0, 1, 0), .003)
        with k.at(-.02, .62, .0, rz=6):
            for s in (-1, 1):
                for t in (-1, 1):
                    k.box((s * .16, t * .15, .15), (.025, .025, .30), BLACK, .003)
            k.box((0, 0, .31), (.36, .34, .03), Mat("plastic", "#2f5f8a", .5, wear=.5, dirt=.5), .008)
        for s in (-1, 1):
            k.tube([(-.10 + s * .03, -.26, .381), (.0 + s * .05, .02 - .06, .381)], .007, PINE, 6)
        k.lathe(fillet([(.0, 0), (.13, 0), (.15, .20), (.142, .20), (.12, .02), (0, .02)], .004), Mat("plastic", "#d8b01e", .5, wear=.4, dirt=.5), 22, c=(.0, -.62, 0)), k.box((0, -.62, .06), (.16, .14, .004), Mat("paper", "#8fae7a", .85, wear=0), 0)
    elif n == 2:
        for x, r, h, c in ((-.24, .150, .74, "#a8481c"), (.20, .162, .74, "#7a2a18")):
            with k.at(x, 0, 0):
                k.lathe([(r * .62, .0), (r * .78, .10), (r * 1.12, .34), (r * 1.10, .48), (r, h)], Mat("wood_finish", c, .3, wear=.3, dirt=.25), 28), k.lathe([(r * 1.03, h - .005), (r * .96, h + .012), (0, h + .012)], Mat("leather", "#d8c49a", .6, wear=.3, dirt=.3), 28), hoop(r * 1.05, h - .035)
                for i in range(6 if not k.lod else 0):
                    c_, s_ = math.cos(i * TAU / 6), math.sin(i * TAU / 6)
                    k.tube([(r * 1.10 * c_, r * 1.10 * s_, h - .04), (r * 1.16 * c_, r * 1.16 * s_, h - .24)], .005, ch, 5, detail=True)
                for q, w in ((.16, .88), (.56, 1.08)):
                    k.lathe([(r * w, q - .012), (r * (w + .03), q), (r * w, q + .012)], ch, 28)
        k.box((.0, .56, .24), (.32, .32, .48), Mat("plywood", "#c08a4c", .6, wear=.3, dirt=.3), .006)
    else:
        pan = Mat("steel", "#b8bcbe", .14, wear=.1, dirt=.2)
        k.lathe([(0, .775), (.10, .78), (.20, .80), (.28, .895), (.29, .72), (.297, .72), (.297, .908), (.285, .912), (.20, .815), (.10, .795), (0, .790)], pan, 34)
        for i in range(9):
            a = i * TAU / 9
            k.lathe([(.040, .001), (.03, .010), (0, .012)], pan.but(tint=pan.tint * 1.2), 14, c=(.19 * math.cos(a), .19 * math.sin(a), .808))
        for s in (-1, 1):
            for t in (-1, 1):
                k.tube([(s * .34, t * .24, 0), (s * .34, .0, .86)], .010, ch, 7)
            k.tube([(s * .34, 0, .86), (s * .29, 0, .88)], .007, ch, 6), k.tube([(-.34, s * .20, .14), (.34, s * .20, .14)], .008, ch, 6), k.tube([(s * .05, -.16, .835), (s * .09, .16, .925)], .006, PINE, 6)
        with k.at(.55, -.30, 0, rz=20):
            k.box((0, 0, .10), (.34, .22, .20), Mat("plastic_grain", "#1d1e20", .55, wear=.3, dirt=.3), .02)


@kind("volleyball_net", 3, {}, "sport", scale=(1, 1), budget=6000, coarse=500)
def volleyball_net(k):
    """a net between two poles with guy ropes, 5 or 7 m along x; the ball or the rackets and what they took off lie there"""
    n = k.n
    L, H, d = k.each([7.0, 5.2, 7.0]), k.each([2.35, 1.6, 2.35]), k.each([.90, .62, .90])
    pole = Mat("paint", k.each(["#c8322c", "#3a3c3e", "#e0a01c"]), .4, wear=.3, dirt=.3)
    for s in (-1, 1):
        k.tube([(s * L / 2, 0, 0), (s * (L / 2 + .03), 0, H + .06)], .022, pole, 9)
        for t in (-1, 1):
            k.tube([(s * (L / 2 + .03), 0, H), (s * (L / 2 + .95), t * .75, .02)], .0035, Mat("canvas", "#e0b01c", .8), 4), k.tube([(s * (L / 2 + .95), t * .75, .008), (s * (L / 2 + .92), t * .73, .12)], .006, STEEL, 5)
    f = lambda t, z: np.array([-L / 2 + L * t, 0, z - .10 * math.sin(t * math.pi)])  # noqa: E731
    m, tape, cord = 6 if not k.lod else 3, Mat("canvas", "#eeeae0", .8, wear=0, dirt=.25), Mat(label="wiremesh", rough=.85, metal=0, wear=0, dirt=.2, tint="#3a3c40")
    for i in range(m):
        a, b = i / m, (i + 1) / m
        netting(k, [f(a, H - d), f(b, H - d), f(b, H), f(a, H)], "wiremesh", cord)
        k.beam(f(a, H), f(b, H), .012, .06, tape, (0, 1, 0), .002), k.beam(f(a, H - d), f(b, H - d), .012, .035, tape, (0, 1, 0), .002)
    if n != 1:
        with k.at(1.1, -.9, .105, rx=20, ry=30):
            ball(k, (0, 0, 0), .105, Mat("leather", "#e6dfa8" if n == 0 else "#e8e6de", .5, wear=.2, dirt=.3), 18)
            for i in range(4):
                t = np.linspace(0, TAU, 24, endpoint=False)
                with k.at(rx=45 * i, rz=30 * i):
                    k.tube(np.column_stack([.1055 * np.cos(t), .1055 * np.sin(t), 0 * t]), .0014, Mat("rubber", "#2f5f8a", .7), 4, closed=True, up=(0, 0, 1), simplify=False, detail=True)
    else:
        t = np.linspace(0, TAU, 20, endpoint=False)
        for x, y in ((.6, -.7), (-.9, .5)):
            with k.at(x, y, .012, rz=k.u(0, 360)):
                k.tube(np.column_stack([.12 * np.cos(t) + .40, .10 * np.sin(t), 0 * t]), .005, Mat("steel", "#c8322c", .3), 5, closed=True, up=(0, 0, 1), simplify=False), k.tube([(-.10, 0, 0), (.28, 0, 0)], .006, BLACK, 5)
    k.pillow((-L * .30, 1.0, .06), (.46, .34, .13), Mat("canvas", "#3a5a4a", .95, dirt=.3), .05, (6, 5, 1), noise=.04), k.pillow((-L * .30 + .5, 1.1, .035), (.34, .30, .07), Mat("fleece", "#a8322c", .95, dirt=.2), .03, (6, 5, 1), noise=.05)


@kind("barrel_table", 5, {}, "café", scale=(1, 1), budget=6500, coarse=700)
def barrel_table(k):
    """a wine barrel on end as a table before a bar, with stools or without"""
    from recipes_flora import fol
    n = k.n
    oak = Mat("wood_finish", k.each(["#8a5a30", "#6a4426", "#9a6a3c", "#4a3526", "#8a5a30"]), .6, wear=.4, dirt=.35)
    old = n in (1, 4)
    iron = Mat("rust" if old else "steel", "#6a625a" if old else "#8f9496", .5, wear=.3, dirt=.5)
    r = lambda z: .285 + .065 * np.sin(math.pi * np.clip(np.asarray(z) / .90, 0, 1))  # noqa: E731
    N = 22 if not k.lod else 12

    def stave(u, v, i):
        a = (i + .02 + .96 * u) * TAU / N
        return np.column_stack([r(v * .90) * np.cos(a), r(v * .90) * np.sin(a), v * .90])
    for i in range(N):                                                                     # each stave of its own shade
        k.grid(lambda u, v, i=i: stave(u, v, i), 1, 6 if not k.lod else 3, oak.but(tint=oak.tint * k.u(.78, 1.2)), sharp=30)
    for z in (.06, .22, .68, .84):
        k.lathe([(r(z - .02) + .003, z - .02), (r(z) + .006, z), (r(z + .02) + .003, z + .02)], iron, 30, least=12)
    top = Mat("wood", k.each(["#b8925c", "#a87c48", "#8a6a44", "#c8a468", "#6a4a30"]), .5, wear=.25, dirt=.25)
    R = k.each([.36, .30, .40, .36, .30])
    k.lathe(fillet([(0, .90), (R, .90), (R, .935), (0, .936)], .005), top, 34, least=14)
    g = np.random.default_rng(n)
    q = [(math.cos(b), math.sin(b)) for b in (math.pi / 4 + i * math.pi / 2 for i in range(4))]
    for a in {0: (40, 200), 2: (20, 140, 265), 3: (40, 200)}.get(n, ()):
        st = IRON if n != 3 else oak
        with k.at(.68 * math.cos(math.radians(a)), .68 * math.sin(math.radians(a)), 0, rz=a):
            for c, s in q:
                k.tube([(.13 * c, .13 * s, .70), (.20 * c, .20 * s, 0)], .012, st, 7)
            k.tube([(.175 * c, .175 * s, .25) for c, s in q], .008, st, 6, closed=True, up=(0, 0, 1), simplify=False)
            k.lathe(fillet([(0, .70), (.16, .70), (.17, .715), (.16, .735), (0, .738)], .006), top if n != 2 else Mat("leather", "#6a2a1c", .5, wear=.3, dirt=.2), 22)
    z = .937
    if n in (0, 4):
        k.lathe(fillet([(0, z), (.045, z), (.04, z + .06), (.032, z + .06), (.036, z + .01)], .003), Mat("ceramic", "#c8d8d0", .1, wear=0, dirt=.05), 16, c=(.05, .06, 0)), ball(k, (.05, .06, z + .03), .018, Mat("ceramic", "#f0c878", .3, wear=0, dirt=0, glow=True), 8)
    elif n in (1, 2):
        k.lathe(fillet([(0, z), (.05, z), (.06, z + .09), (.052, z + .09), (.04, z + .02)], .004), Mat("terracotta", "#a8623c", .9, dirt=.3), 16, c=(-.04, .02, 0))
        m = 60
        a = g.uniform(0, TAU, m)
        fol(k, np.column_stack([-.04 + .03 * np.cos(a), .02 + .03 * np.sin(a), z + .08 + .05 * g.random(m)]), np.column_stack([np.cos(a), np.sin(a), g.uniform(.3, 1.4, m)]), .055, .28, ("#6f8a68", "#5d7a5c", "#8fa07a"), seed=6 + n, share=.4)
    else:
        k.box((0, 0, z + .001), (.21, .28, .002), Mat("paper", "#e8e2d0", .8, wear=0, dirt=.1), 0)


# ------------------------------------------------------------------ on walls
BAN = [("NOW LEASING", "studios · 1 & 2 bedrooms", "#23508a", "#f2efe6", 4.2, 1.2), ("SPACE FOR LEASE", "ground floor  2,400 sq ft", "#c8281e", "#f2efe6", 3.6, 1.2), ("GRAND OPENING", "come in and say hello", "#e0b02a", "#1c1c1c", 3.6, .95),
       ("ENROLL NOW", "after school · grades K to 5", "#3a7a4a", "#f2efe6", 3.2, 1.1), ("SUMMER CONCERTS", "sundays at 2 on the green", "#6a3a7a", "#f4e6b0", 4.0, 1.2), ("WE ARE HIRING", "cooks  servers  bakers", "#1f2a3a", "#f0c23a", 3.0, .9),
       ("SAVE OUR LIBRARY", "speak up  tuesday 6 pm", "#e6e2d6", "#a8261e", 3.4, 1.0), ("STORAGE", "first month free", "#d8641c", "#f6f2e8", 3.6, 1.4)]


@kind("wall_banner", 8, {}, "sign", scale=(1, 1), budget=5200, coarse=700, mount=(3.6, 6.5))
def wall_banner(k):
    """a sheet of vinyl on a side wall, 3 to 4.2 m wide, tied at its eyelets and slack between them. Origin: middle of its lower edge"""
    k.centre = False
    a, b, back, ink, W, H = BAN[k.n]
    ph = np.random.default_rng(k.n).uniform(0, 6, 3)
    m, c = Mat("film", back, .42, wear=.15, dirt=.35, fade=.25), round(W / .6)

    def sag(x, z):
        e = np.sin(np.clip(x / W + .5, 0, 1) * math.pi) * np.sin(np.clip(z / H, 0, 1) * math.pi)
        return -.012 - .035 * e * (1 + .5 * np.sin(x * 2.1 + ph[0])) - .006 * np.sin(x * 5 + z * 3 + ph[1]) * e - .0018 * np.sin((x + z) * 11 + ph[2]) * e

    def f(u, v):
        x, z = (u - .5) * W, v * H
        return np.column_stack([x, sag(x, z), z - .016 * np.abs(np.sin(u * math.pi * c)) * (np.abs(v - .5) > .49) * np.sign(v - .5)])
    k.grid(f, 48 if not k.lod else 10, 12 if not k.lod else 3, m, thick=.0015)
    with k.warp(lambda V: V + np.column_stack([0 * V[:, 0], sag(V[:, 0], V[:, 2]) - .009, 0 * V[:, 0]])):
        words(k, a, "ArchivoBlack", H * .30, ink, 0, 0, H * .60, W * .86, deep=.0006), words(k, b, "ArchivoBlack", H * .11, ink, 0, 0, H * .24, W * .66, deep=.0006)
        for z in (.07, .93):
            k.box((0, 0, H * z), (W * .95, .001, H * .018), Mat("paint", ink, .45), 0, (24 if not k.lod else 8, 1, 1), detail=True)
    for i in range(c + 1 if not k.lod else 0):
        for z, s in ((.045, -1), (H - .045, 1)):
            x = (i / c - .5) * (W - .08)
            y = float(sag(x, z)) - .003
            with k.at(x, y, z, rx=90):
                k.lathe([(.018, 0), (.016, .001), (.009, 0)], STEEL, 10, detail=True)
            if i % 2 == 0 or i == c:
                k.tube([(x, y, z), (x * 1.01, -.002, z + s * .105)], .003, ROPE, 4)


# ------------------------------------------------------------------ birds
@kind("owl_decoy", 3, {"roof": .8}, "roof", scale=(.95, 1.05), budget=3600, coarse=300)
def owl_decoy(k):
    """an owl of plastic on a parapet, against pigeons; a hawk with open wings on a spring; an owl that has lost its colour"""
    n = k.n
    if n == 1:
        c = lin("#5a4632")
        m = Mat("plastic", "#ffffff", .6, wear=.2, dirt=.4)
        k.tube([(0, 0, 0), (.01, 0, .20), (0, 0, .44)], .005, STEEL, 6), k.box((0, 0, .01), (.14, .14, .02), Mat("galv", "#a3a7a8", .5), .002)
        with k.at(0, 0, .46, rx=78):
            k.lathe([(0, -.17), (.028, -.15), (.05, -.05), (.046, .06), (.034, .12), (.028, .17), (0, .20)], m, 14, tint=c)
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: np.column_stack([s * (.03 + .50 * u), -.06 + .20 * v * (1 - .55 * u) + .05 * u, .48 + .10 * np.sin(u * 2.2) - .02 * v]), 12, 3, m, thick=.004, tint=lambda u, v: np.outer(.6 + .8 * (np.sin(u * 26) > 0) * (v > .5) + .3 * v, c))
        k.grid(lambda u, v: np.column_stack([(u - .5) * (.06 + .12 * v), .14 + .16 * v, .46 - .01 * v]), 4, 2, m, thick=.004, tint=lambda u, v: np.outer(.7 + .5 * v, c))
        return
    c = lin("#6a5236" if n == 0 else "#a89e88")
    m = Mat("plastic", "#ffffff", .5, wear=.1, dirt=.5)
    k.lathe(fillet([(0, 0), (.085, 0), (.09, .02), (.105, .12), (.10, .26), (.078, .31), (.085, .36), (.075, .43), (.04, .46), (0, .465)], .012), m, 22, sy=.86, tint=lambda V: c * (.65 + .7 * (np.sin(V[:, 2:3] * 120 + 4 * np.sin(np.arctan2(V[:, 1:2], V[:, 0:1]) * 9)) > .1)))
    for s in (-1, 1):
        with k.at(s * .034, -.066, .385, rx=90):
            k.lathe([(.032, 0), (.026, .004), (0, .006)], m, 16, tint=c * 1.5), k.lathe([(.016, .004), (.014, .009), (0, .013)], Mat("ceramic", "#e0a01c" if n == 0 else "#c8b888", .15, wear=0), 14), k.lathe([(.007, .0125), (0, .0145)], EYE, 10)
        k.lathe([(.022, 0), (.010, .03), (0, .05)], m, 8, c=(s * .055, -.01, .435), tint=c * .8)
        k.grid(lambda u, v, s=s: np.column_stack([s * (.095 + .016 * np.sin(v * math.pi)) * np.cos((u - .5) * 1.4), -.10 * np.sin((u - .5) * 1.4) + .01, .30 - .24 * v]), 6, 6, m, thick=.006, tint=lambda u, v: np.outer(.5 + .6 * (np.sin(v * 26) > 0), c))
    k.beam((0, -.070, .375), (0, -.088, .345), .014, .012, BLACK, (1, 0, 0), .002)


def body(k, H):
    """a list of limbs in lengths of H, and what adds to it"""
    J = []
    return J, lambda a, b, r, s: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H))


def neck(add, N, rr):
    for a, b, r, s in zip(N, N[1:], rr, rr[1:]):
        add(a, b, r, s)


@kind("geese", 5, {}, "bird", scale=(.95, 1.05), budget=12000, coarse=1500)
def geese(k):
    """Canada geese on a lawn, one to four of them: some graze, one keeps watch, two rest"""
    n = k.n
    who = k.each([[(0, 0, 20, 0), (.75, .35, 70, 1)], [(0, 0, 200, 1), (-.6, .5, 150, 1), (.62, .25, 240, 0)], [(0, 0, 90, 2), (.8, -.2, 60, 2)], [(0, 0, 330, 1), (.7, .3, 10, 1), (-.55, .55, 300, 1), (.3, .95, 350, 0)], [(0, 0, 45, 0)]])
    lg = Mat("leather", "#1c1b1a", .6, wear=0, dirt=.2)
    H = .62
    cb, breast, dark, pale = lin("#6f6152"), lin("#b8a890"), lin("#141313"), lin("#eeeae0")
    for j, (x, y, rz, pose) in enumerate(who):
        with k.at(x, y, 0, rz=rz):
            J, add = body(k, H)
            lie = -.20 if pose == 2 else 0
            add((.20, .42 + lie), (-.12, .42 + lie), .150, .170), add((-.12, .42 + lie), (-.52, .40 + lie), .150, .035)
            N = spline({0: [(.27, .50, 0), (.36, .68, 0), (.33, .92, 0), (.36, 1.14, 0)], 1: [(.27, .46, 0), (.44, .50, 0), (.56, .30, 0), (.62, .11, 0)], 2: [(.27, .30, 0), (.36, .44, 0), (.32, .60, 0), (.36, .74, 0)]}[pose], 4)
            neck(add, N, np.interp(np.linspace(0, 1, len(N)), [0, .25, .7, 1], [.085, .052, .038, .036]))
            hd = N[-1]
            d = np.array([1.0, -.10]) if pose != 1 else np.array([.55, -.85])
            d /= np.linalg.norm(d)
            add((hd[0], hd[1]), (hd[0] + d[0] * .06, hd[1] + d[1] * .06), .048, .034)
            Q = np.array([P3(*p) * H for p in N])

            def coat(V, Q=Q, hd=hd, d=d, lie=lie, j=j):
                f, u, e = -V[:, 1] / H, V[:, 2] / H, np.abs(V[:, 0]) / H
                dn = np.min([np.linalg.norm(V - q, axis=1) for q in Q[2:]], 0) / H
                t, low, fr = (np.clip(a, 0, 1)[:, None] for a in ((.074 - dn) * 60, (.44 + lie - u) * 9, (f - .10) * 6))
                q = cb * (.75 + .5 * vnoise(V * [1, .5, 1], .03, n + j, 2))[:, None] * (1 - low) + breast * (.95 + .2 * vnoise(V, .03, 5)[:, None]) * low
                q = q * (1 - fr) + breast * fr
                q = np.where((f < -.36)[:, None], np.where((u < .39 + lie)[:, None], pale, dark), q)
                q = q * (1 - t) + dark * t
                ck = np.linalg.norm((V - P3(hd[0] - d[0] * .012, hd[1] - .022) * H) * [.0, 1, 1], axis=1) / H
                return np.where(((ck < .040) & (dn < .08) & (e > .012))[:, None], pale, q)
            flesh(k, J, FEATHER, coat, cell=.0205 if len(who) < 3 else .023, melt=.022, seed=n * 7 + j)
            for s in (-1, 1):                                                              # wings folded, their feathers in rows
                def wing(u, v, s=s, lie=lie):
                    return np.column_stack([s * (.115 + .062 * np.sin(np.clip(v * 1.2, 0, 1) * math.pi) * (1 - .35 * u ** 2) - .06 * v) * H, -(.17 - .74 * v) * H, (.545 + lie - .05 * v - u * .20 * (1 - .75 * v)) * H + .003 * np.sin(u * 30)])
                k.grid(wing, 7, 10, FEATHER, thick=.010, tint=lambda u, v: cb * (.50 + .42 * (np.sin(v * 44 + u * 6) > -.2) + .38 * (np.sin(v * 44 + u * 6) > .8) - .25 * v)[:, None])
                ball(k, P3(hd[0] + d[0] * .030, hd[1] + d[1] * .030 + .014, s * .037) * H, .0052, EYE, 7)
                if pose != 2:
                    k.tube([P3(-.04, .30, s * .07) * H, P3(-.02, .14, s * .075) * H, P3(.0, .02, s * .075) * H], [.016, .009, .008], lg, 7)
                    k.grid(lambda u, v, s=s: np.column_stack([(s * .075 + (u - .5) * .13 * v ** .7) * H, -(-.02 + .13 * v) * H, .006 + 0 * u]), 3, 3, lg, thick=.005)
            o = P3(hd[0] + d[0] * .085, hd[1] + d[1] * .085) * H
            k.tube([o, o + P3(*(d * .05)) * H, o + P3(*(d * .085)) * H], [.0135, .0105, .005], Mat("plastic", "#151414", .4, wear=0, dirt=.1), 8, flat=.7)


@kind("heron", 4, {}, "bird", scale=(.95, 1.05), budget=7000, coarse=560)
def heron(k):
    """a great blue heron upright, the same hunched, a white egret, a night heron with a black cap"""
    n, stout = k.n, k.n == 3
    H, leg = k.each([1.12, .92, .90, .56]), k.each([.42, .46, .44, .34])
    cb, cn, cc = map(lin, k.each([("#6f7d88", "#a89c92", "#1d2024"), ("#66747f", "#9a8e84", "#1d2024"), ("#eeece6", "#eeece6", "#eeece6"), ("#a8adb0", "#dcdcd6", "#1a1f24")]))
    J, add = body(k, H)
    add((.06, leg + .16), (-.14, leg + .05), .082, .075), add((-.14, leg + .05), (-.30, leg - .05), .06, .02)
    N = spline([(f, leg + u if u < .6 else u, 0) for f, u in {0: [(.09, .20), (.20, .24), (.13, .38), (.08, .50), (.13, .97)], 1: [(.08, .18), (.17, .20), (.14, .30), (.07, .36), (.12, .44)], 2: [(.09, .18), (.20, .24), (.14, .36), (.12, .46), (.18, .97)], 3: [(.06, .22), (.10, .30), (.08, .38), (.09, .42), (.12, .46)]}[n]], 4)
    neck(add, N, np.interp(np.linspace(0, 1, len(N)), [0, .25, .7, 1], [.050, .030, .024, .026] if not stout else [.085, .080, .070, .058]))
    hd = N[-1]
    add((hd[0], hd[1]), (hd[0] + .07, hd[1] - .004), .030 if not stout else .055, .018 if not stout else .03)
    Q = np.array([P3(*p) * H for p in N])

    def coat(V):
        dn = np.min([np.linalg.norm(V - q, axis=1) for q in Q[1:]], 0) / H
        t = np.clip((.060 if not stout else .10) - dn, 0, .02)[:, None] * 50
        q = cb * (.78 + .45 * vnoise(V * [1, .4, 1], .035, n, 2))[:, None]
        q = q * (1 - t) + cn * t
        cap = np.linalg.norm(V - P3(hd[0] - .01, hd[1] + .022) * H, axis=1) < (.034 if not stout else .058) * H
        return np.where((cap & (V[:, 2] > (hd[1] + .006) * H))[:, None], cc, q)
    flesh(k, J, FEATHER, coat, cell=.0125 * H + .003, melt=.018 * H, seed=n)
    lg = Mat("leather", k.each(["#5a5648", "#5a5648", "#1c1c1b", "#b8a04a"]), .55, wear=0, dirt=.15)
    cw = cb if not stout else lin("#1f252b")
    for s in (-1, 1):
        def wing(u, v, s=s):
            return np.column_stack([s * (.060 + .030 * np.sin(np.clip(v * 1.2, 0, 1) * math.pi) - .035 * v) * H, -(.10 - .44 * v) * H, (leg + .225 - .22 * v - u * .13 * (1 - .7 * v)) * H + .002 * np.sin(u * 26)])
        k.grid(wing, 8, 10, FEATHER, thick=.008, tint=lambda u, v: cw * (.70 + .35 * (np.sin(u * 24 + v * 3) > -.2) - .22 * v * (n != 2))[:, None])
        a, kn, p = P3(-.03, leg + .02, s * .035) * H, P3(.01, leg * .52, s * .035) * H, P3(-.02, .010, s * .035) * H
        k.tube([a, kn], [.010 * H + .002, .006 * H + .001], lg, 7), k.tube([kn, p], .006 * H + .001, lg, 7), ball(k, kn, .009 * H, lg, 7)
        for b in (-28, 0, 28, 180):
            c = math.radians(b)
            k.tube([p, p + np.array([math.sin(c), -math.cos(c), -.004]) * (.075 if b != 180 else .045) * H], [.0045 * H + .001, .002], lg, 5)
        e = (.021, .0235) if not stout else (.040, .0435)
        ball(k, P3(hd[0] + .034, hd[1] + .010, s * e[0]) * H, .0050, Mat("ceramic", "#e0c02a" if not stout else "#b8281c", .08, wear=0, dirt=0), 8), ball(k, P3(hd[0] + .035, hd[1] + .010, s * e[1]) * H, .0028, EYE, 6)
    o = P3(hd[0] + .075, hd[1] - .002) * H
    k.tube([o, o + P3(.07, -.006) * H, o + P3(.15 if not stout else .10, -.018) * H], [.0125 * H + .002, .009 * H + .001, .0015], Mat("plastic", k.each(["#c8a03a", "#b89a4a", "#d8a01c", "#1d1f21"]), .4, wear=0, dirt=.05), 8, flat=.7)
    if n != 2:
        k.tube([P3(hd[0] - .03, hd[1] + .02) * H, P3(hd[0] - .13, hd[1] - .01) * H, P3(hd[0] - .19, hd[1] - .06) * H], [.004, .003, .001], Mat("fleece", "#1d2024" if not stout else "#eeece6", .8, wear=0), 5)


@kind("parrots", 4, {}, "bird", scale=(.95, 1.05), budget=11000, coarse=1300)
def parrots(k):
    """the wild parrots of the hill: green with red heads, three to six in a row along y, close together, on whatever is under them"""
    n, m = k.n, k.each([4, 6, 3, 5])
    g = np.random.default_rng(n + 5)
    y = np.cumsum([0] + [.105 if g.random() < .6 else g.uniform(.16, .42) for _ in range(m - 1)])
    for i in range(m):
        with k.at(g.uniform(-.01, .01), y[i] - y[-1] / 2, 0, rz=(0 if g.random() < .7 else 180) + g.uniform(-18, 18)):
            bird(k, .30 * g.uniform(.94, 1.05), "#4a7a2c", "#33641f", "#3c6626", "#a8301f" if i % 4 != 3 else "#4a7a2c", "#d8c8a4", "#8a7a6a", None, g.uniform(.5, 1.1), g.uniform(-1.2, 1.2), g.uniform(-.10, -.02), g.uniform(.95, 1.12), .75)


# body, wing, tail, head, beak, leg
SMALL = [(.155, 6, [("#a89a84", "#7a5a3c", "#5a4a3a", "#8a7a6a", "#3a342e", "#a8806a"), ("#b0a48e", "#8a6a48", "#6a5a48", "#7a5a40", "#2a2622", "#a8806a")]), (.24, 2, [("#121318", "#14151b", "#101114", "#15161f", "#141414", "#1a1a1a"), ("#4a4038", "#3f362f", "#3a322c", "#54493f", "#1c1a18", "#2a2624")]),
         (.145, 4, [("#b8a48e", "#7a6650", "#5a4c3e", "#b8382c", "#4a4238", "#6a5a4c"), ("#a89a86", "#7a6a56", "#5a4e42", "#94836e", "#4a4238", "#6a5a4c")]), (.28, 1, [("#8a96a4", "#2f5a9a", "#2a4f8a", "#23467e", "#17181a", "#1c1d20")]),
         (.25, 2, [("#b8502a", "#5a5650", "#3a3834", "#2a2826", "#d8a83a", "#6a5a4a")]), (.25, 1, [("#c4c2ba", "#7a7a76", "#4a4a48", "#8f8f8a", "#1c1c1c", "#4a4a48")])]


@kind("small_birds", 6, {"park": 2, "cafe": 1.2, "front_yard": .6, "yard": 1}, "bird", scale=(.95, 1.05), budget=9000, coarse=1000)
def small_birds(k):
    """sparrows that wait for crumbs, a pair of blackbirds, finches with a red breast, a jay, two robins, a mockingbird"""
    g = np.random.default_rng(k.n + 50)
    L, m, looks = SMALL[k.n]
    R, P = L * (1.0 + m * .42), []
    while len(P) < m:
        p = g.uniform(-R, R, 2) * [1, .7]
        if all(np.hypot(*(p - q)) > L * 1.15 for q in P):
            P.append(p)
    for i, p in enumerate(P):
        with k.at(*p, 0, rz=g.uniform(0, 360)):
            bird(k, L * g.uniform(.94, 1.06), *looks[i % len(looks)], None, g.uniform(-.5, .4), g.uniform(-.9, .9), g.uniform(-.12, -.02), g.uniform(.95, 1.10), .62 if L < .2 else .8)
