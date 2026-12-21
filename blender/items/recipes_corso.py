"""The sixth set, second part, what neighbourhoods have: pinatas, mahjong, ices from a cart, figures that a shop puts out, seedlings; ponds with fish, clipped trees, ovens, houses for dogs and birds;
ducks, rushes and water lilies; mounds of gophers; old gravestones, a mission bell, cannon and anchors; signs and mirrors at the mouths of garages."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import blade, caster, leaf, pot, rosette, sprig, wheel
from recipes_corner import BLACK, IRON, PINE, ROPE, RUB, STEEL, ring, rope
from recipes_fauna import EYE, P3, ball, flesh
from recipes_goods import words
from recipes_leisure import FEATHER, body, neck
from recipes_reno import heap
from recipes_works import GALV

STONE = Mat("concrete", "#9a968a", .95, wear=.2, dirt=.55)
MARBLE = Mat("terracotta", "#c9c6ba", .75, wear=.2, dirt=.6)
POND = Mat("ceramic", "#1c2a22", .035, wear=0, dirt=0)
BRONZE = Mat("paint", "#4c4a38", .5, .6, wear=.3, dirt=.45)
FIBRE = dict(rough=.28, wear=.25, dirt=.4)


# ------------------------------------------------------------------ feasts and the street
@kind("pinatas", 4, {}, "trade", scale=(1, 1), budget=16000, coarse=2200)
def pinatas(k):
    """a rail before a shop for feasts, hung with pinatas: stars with seven points, donkeys, a ball, a fish, all in fringes of paper"""
    n = k.n
    W, H = 1.9, 1.95
    for s in (-1, 1):
        k.tube([(s * W / 2, 0, .03), (s * W / 2, 0, H)], .016, GALV, 9), k.tube([(s * W / 2, -.33, .07), (s * W / 2, .33, .07)], .016, GALV, 8)
        for y in (-.31, .31):
            caster(k, s * W / 2, y, .06, .028)
    k.tube([(-W / 2, 0, H), (W / 2, 0, H)], .016, GALV, 9), k.tube([(-W / 2, 0, .22), (W / 2, 0, .22)], .013, GALV, 8)
    pal = [["#e0368a", "#f0b41c", "#2f9ad8", "#5ab04a", "#e8582c"], ["#f4f0ea", "#d8281c", "#2f7a3a", "#f0b41c", "#d8281c"], ["#7a4ab0", "#2fb0b0", "#f0b41c", "#e0368a", "#f4f0ea"], ["#e8582c", "#f0b41c", "#5ab04a", "#2f9ad8", "#e0368a"]][n]
    pap = Mat("paper", "#ffffff", .85, wear=0, dirt=.08, var=.03)

    def bands(cols, axis, step, o=0.0):
        """rows of fringe, each a colour, the tips darker"""
        C = np.array([lin(c) for c in cols])

        def fn(V):
            t = V @ np.asarray(axis, float) / step + o
            i = np.floor(t).astype(int) % len(C)
            f = t - np.floor(t)
            return C[i] * (.62 + .5 * f)[:, None] * (.85 + .3 * vnoise(V, .012, 3))[:, None]
        return fn

    def skirts(prof, step, o=0.0, out=.011):
        """a profile in rows of paper that stand off at their lower ends, like the colours of `bands`"""
        P = np.array(prof, float)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        z0, z1 = P[:, 1].min(), P[:, 1].max()
        if k.lod or np.any(np.diff(P[:, 1]) < 0):
            return prof
        r = lambda z: float(np.interp(z, P[:, 1], P[:, 0]))  # noqa: E731
        q = [(0, z0)]
        for i in range(math.floor(z0 / step + o), math.ceil(z1 / step + o)):
            a, b = max(z0, (i - o) * step + .0004), min(z1, (i + 1 - o) * step - .0004)
            if b > a:
                q += [(r(a) + out, a), (r(b), b)]
        return q + [(0, z1)]

    def star(x, z, r, a0, cols):
        k.tube([(x, 0, H), (x, 0, z + r * .6)], .003, ROPE, 4)
        with k.at(x, 0, z):
            k.lathe(skirts([(r * .62 * math.cos(a), r * .62 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 13)], .042), pap, 22, tint=bands(cols, (0, 0, 1), .042), sharp=30)
            for i in range(7):
                a = a0 + i * TAU / 7
                with k.at(0, 0, 0, ry=math.degrees(a)):
                    k.lathe(skirts([(r * .27, r * .50), (r * .18, r * .82), (r * .09, r * 1.12), (0, r * 1.36)], .055, 0, .008), pap, 10, tint=bands([cols[i % len(cols)], cols[(i + 2) % len(cols)]], (0, 0, 1), .055), sharp=30)
                    for j in range(6 if not k.lod else 2):                                # streamers at the point
                        k.tube(spline([(0, 0, r * 1.33), (.02 * math.cos(j), .02 * math.sin(j), r * 1.42), (.05 * math.cos(j * 1.3) + .03, .03 * math.sin(j), r * 1.40 - .0)], 3), .003, pap.but(tint=lin(cols[(i + j) % len(cols)])), 3, flat=.3)

    def donkey(x, z, s, cols, rz=0):
        k.tube([(x, 0, H), (x, 0, z + .30 * s)], .003, ROPE, 4)
        t = bands(cols, (0, 0, 1), .055 * s, .3)
        with k.at(x, 0, z, rz=rz, s_=s):
            with k.at(-.24, 0, .10, ry=90):
                k.lathe(skirts([(.115, 0), (.125, .24), (.115, .48)], .06, 0, .007), pap, 18, tint=t, sharp=30)
            for lx in (-.17, .17):
                for y in (-.065, .065):
                    k.lathe(skirts([(.047, -.24), (.044, -.10), (.048, .10)], .055, .3, .010), pap, 11, c=(lx, y, 0), tint=t, sharp=30), k.lathe([(0, -.262), (.054, -.262), (.054, -.235), (0, -.235)], pap.but(tint=lin("#2a2624")), 12, c=(lx, y, 0))
            k.tube([(-.20, 0, .14), (-.30, 0, .33)], [.082, .070], pap, 14, tint=t), k.tube([(-.27, 0, .36), (-.46, 0, .27)], [.078, .058], pap, 14, tint=t)
            for y in (-.045, .045):
                k.tube([(-.26, y, .40), (-.24, y * 1.5, .56)], [.024, .010], pap, 8, tint=lin(cols[0]))
                k.lathe([(0, 0), (.016, .001), (0, .004)], pap.but(tint=lin("#f4f0ea")), 10, c=(-.36, y * 1.32, .345)), ball(k, (-.365, y * 1.5, .345), .010, EYE, 7)
            k.tube([(.24, 0, .16), (.31, 0, .08), (.32, 0, -.06)], [.018, .022, .030], pap, 8, tint=lin(cols[1]))
            for i in range(5):
                k.box((-.235 + .028 * i - .02, 0, .40 - .05 * i + .02), (.03, .02, .07), pap.but(tint=lin(cols[i % len(cols)])), .002)
    if n in (0, 1):
        star(-.55, 1.32, .27, .2, pal), donkey(.10, 1.30, 1.0, pal, 14), star(.68, 1.24, .21, .5, pal[::-1])
        if n == 0:
            donkey(.62, .62, .72, pal[::-1], -12)
    elif n == 2:
        for i, (x, z) in enumerate(((-.66, 1.40), (-.05, 1.30), (.60, 1.42), (-.36, .74), (.30, .72))):
            star(x, z, (.22, .27, .20, .19, .21)[i], i * .3, pal[i:] + pal[:i])
    else:
        donkey(-.52, 1.34, .95, pal, 10), donkey(.42, 1.36, 1.0, pal[2:] + pal[:2], -8)
        x, z = -.20, .72                                                                   # a fish and a ball
        k.tube([(x, 0, H), (x, 0, z + .2)], .003, ROPE, 4)
        with k.at(x - .30, 0, z, ry=90):
            k.lathe([(0, 0), (.10, .05), (.17, .20), (.15, .36), (.07, .50), (.03, .54), (0, .55)], pap, 18, sy=.55, tint=bands(pal[2:], (0, 0, 1), .06)), k.lathe([(0, .52), (.04, .54), (.15, .68), (0, .64)], pap, 12, sy=.25, tint=lin(pal[0]))
        for s in (-1, 1):
            ball(k, (x - .20, s * .072, z + .05), .016, EYE, 8)
        k.tube([(.62, 0, H), (.62, 0, .9)], .003, ROPE, 4), k.lathe(skirts([(.21 * math.cos(a), .21 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 15)], .045), pap, 24, c=(.62, 0, .70), tint=lambda V, f=bands([pal[0], pal[4]], (0, 0, 1), .045): f(V - [.62, 0, .70]), sharp=30)


@kind("mahjong_table", 2, {}, "seating", scale=(1, 1), budget=9000)
def mahjong_table(k):
    """a folding table in a square of Chinatown with a game that somebody has just got up from, stools and a crate round it"""
    n = k.n
    g = np.random.default_rng(n + 3)
    k.box((0, 0, .72), (.88, .88, .028), Mat("wood_finish", "#7a4a2c", .5, wear=.4, dirt=.3), .006), k.box((0, 0, .7355), (.80, .80, .004), Mat("fleece", ["#2f6a48", "#3a5a7a"][n], .95, wear=0, dirt=.25), .001)
    for s in (-1, 1):
        for t in (-1, 1):
            k.tube([(s * .38, t * .38, .71), (s * .40, t * .40, .01)], .013, GALV, 8)
        k.tube([(s * .39, -.39, .30), (s * .39, .39, .30)], .009, GALV, 6)
    ivory, back = Mat("ceramic", "#e8e2cc", .25, wear=.05, dirt=.1), Mat("plastic", ["#2f7a52", "#c8a030"][n], .3, wear=.1, dirt=.1)

    def tile(x, y, rz, up=False, face=0):
        with k.at(x, y, .738, rz=rz):
            if up:
                k.box((0, .004, .0165), (.0245, .011, .033), ivory, .0015), k.box((0, -.0045, .0165), (.0245, .006, .033), back, .0015)
            else:
                k.box((0, 0, .0045), (.0245, .033, .007), back, .001), k.box((0, 0, .0125), (.0245, .033, .010), ivory, .0015)
                if face and not k.lod:
                    k.box((0, 0, .0177), (.010, .018, .0004), Mat("paint", ["#a8261e", "#2f6a48", "#2f4a8a"][face % 3], .5, wear=0, dirt=0), 0)
    for side in range(4):                                                                  # the walls and the hands
        with k.at(0, 0, 0, rz=90 * side):
            for i in range(17 if not k.lod else 0):
                if i < (17, 9, 13, 15)[side]:
                    tile((i - 8) * .0252, -.235, 0), None
            for i in range(13 if not k.lod else 0):
                tile((i - 6) * .0252 + g.normal(0, .001), -.33, g.normal(0, 1.2), True)
    for i in range(34 if not k.lod else 8):
        a, r = g.uniform(0, TAU), .15 * math.sqrt(g.uniform(0, 1))
        tile(r * math.cos(a), r * math.sin(a), g.uniform(0, 360), False, 1 + i)
    for a in (35, 215):                                                                    # tea, a tin for the ash
        with k.at(.36 * math.cos(math.radians(a)), .36 * math.sin(math.radians(a)), .738):
            k.lathe(fillet([(0, 0), (.026, 0), (.036, .07), (.033, .07), (.026, .05), (0, .05)], .002), Mat("ceramic", "#dcd8cc" if a < 90 else "#3a5a4a", .2, wear=0, dirt=.15), 16)
    for i in range(4):
        with k.at(0, 0, 0, rz=90 * i + g.uniform(-12, 12)):
            with k.at(g.uniform(-.05, .05), -.74 - .1 * (i == 2), 0, rz=g.uniform(-25, 25)):
                if i == 3 and n == 0:                                                      # a crate with a cushion
                    for z in (.03, .12, .21, .30):
                        for t in (-1, 1):
                            k.box((0, t * .16, z), (.40, .012, .06), PINE, .002, grain=0), k.box((t * .19, 0, z), (.012, .32, .06), PINE, .002, grain=1)
                    k.box((0, 0, .335), (.40, .33, .012), PINE, .002), k.pillow((0, 0, .37), (.38, .32, .06), Mat("fleece", "#8a3a3a", .95, wear=0, dirt=.35), .025, (4, 4, 1))
                else:
                    c = Mat("plastic", (["#c8281e", "#2f5a8a", "#c8281e", "#3f7a4a"] if n == 0 else ["#2f6a8a", "#e6e2d6", "#2f6a8a", "#c8281e"])[i], .4, wear=.3, dirt=.4)
                    k.lathe(fillet([(0, .43), (.15, .43), (.155, .445), (.15, .455), (0, .452)], .006), c, 24)
                    for q in range(4):
                        a = q * TAU / 4 + .78
                        k.beam((.11 * math.cos(a), .11 * math.sin(a), .435), (.165 * math.cos(a), .165 * math.sin(a), .0), .045, .014, c, (math.cos(a), math.sin(a), 0), .004)
                    ring(k, (0, 0, .20), .135, .007, c, 22, 1, 6)


@kind("paleta_cart", 4, {}, "food", scale=(1, 1), budget=11000)
def paleta_cart(k):
    """ices from a push cart with bells on its handle and an umbrella; the seller stands at +x"""
    n = k.n
    c = Mat("paint", k.each(["#e8e6de", "#f0c8d0", "#bfe0d8", "#f2e2a0"]), .3, wear=.25, dirt=.35)
    st = Mat("paint", k.each(["#2f6ab0", "#c8306a", "#d8582c", "#c8281e"]), .4, wear=.2, dirt=.3)
    k.box((0, 0, .68), (.92, .60, .60), c, .03), k.box((0, 0, 1.0), (.96, .64, .05), Mat("steel", "#c4c8ca", .3, wear=.2, dirt=.3), .012), k.box((-.20, 0, 1.04), (.36, .44, .035), Mat("steel", "#aeb2b4", .3, wear=.3, dirt=.3), .008), k.box((.24, 0, 1.04), (.36, .44, .035), Mat("steel", "#aeb2b4", .3, wear=.3, dirt=.3), .008)
    for x in (-.20, .24):
        k.tube(fillet([(x - .06, -.12, 1.055), (x - .06, -.12, 1.09), (x + .06, -.12, 1.09), (x + .06, -.12, 1.055)], .012), .007, BLACK, 6)
    k.box((0, 0, .42), (.94, .62, .06), st, .01)
    for s in (-1, 1):
        wheel(k, (-.26, s * .34, .25), .25, RUB, STEEL, STEEL, 14, "y", .022)
        k.beam((.36, s * .24, .40), (.40, s * .24, .02), .03, .03, GALV, (1, 0, 0), .003)
        k.tube(fillet([(.44, s * .26, .72), (.72, s * .26, .96), (.80, s * .22, 1.02)], .06), .015, GALV, 9)
        words(k, k.each(["PALETAS LA NIEVE", "HELADOS ROSITA", "PALETAS EL OSO", "LA MICHELLE"]), "PermanentMarker", .10, k.each(["#2f6ab0", "#c8306a", "#d8582c", "#c8281e"]), 0, -.303, .86, .78) if s < 0 else None
    k.tube([(.80, -.22, 1.02), (.80, .22, 1.02)], .018, BLACK, 9), k.tube([(-.26, -.36, .25), (-.26, .36, .25)], .011, STEEL, 7)
    k.tube([(.70, -.24, .985), (.70, .24, .985)], .007, STEEL, 6)
    for i in range(5):                                                                     # bells
        with k.at(.70, -.18 + .09 * i, .975, rx=k.u(-12, 12)):
            k.lathe([(.004, 0), (.012, -.006), (.017, -.028), (.026, -.045), (.022, -.045), (0, -.02)], Mat("steel", "#c8a23a", .25, wear=.2, dirt=.2), 12), ball(k, (0, 0, -.042), .006, BLACK, 6)
    g = np.random.default_rng(n + 6)
    ice = ["#e0368a", "#f0b41c", "#7ab84a", "#e8582c", "#8a5a3a", "#f4efe0", "#a02a4a", "#f2a0b0"]
    for i in range(8):                                                                     # pictures of what there is, on its side
        x, z = -.33 + .22 * (i % 4), .66 - .19 * (i // 4)
        with k.at(x, -.302, z, rz=0, ry=g.uniform(-14, 14)):
            k.box((0, 0, 0), (.15, .002, .16), Mat("paper", "#f4f1e8", .5, wear=0, dirt=.15), .001), k.box((0, -.0015, .018), (.056, .003, .085), Mat("ceramic", ice[(i + n) % 8], .3, wear=0, dirt=0), .012), k.box((0, -.0015, -.045), (.014, .003, .045), Mat("wood", "#dcc08a", .8, wear=0, dirt=0), .003)
    # the umbrella
    k.tube([(.0, .22, 1.0), (.0, .22, 2.18)], .014, STEEL, 9)
    C = [lin(x) for x in k.each([("#2f6ab0", "#f0ece0"), ("#c8306a", "#f6e6ea"), ("#d8582c", "#f0c83a"), ("#c8281e", "#f0ece0")])]
    m = Mat("canvas", "#ffffff", .85, wear=0, dirt=.25, cut=True)
    N = 8

    def top(u, v):
        a = u * TAU
        s = np.abs(np.sin(a * N / 2))
        r = .92 * v * (1 - .045 * s * v)
        return np.column_stack([r * np.cos(a), .22 + r * np.sin(a), 2.20 - .36 * v ** 1.7 - .035 * s * v ** 2])
    seg = lambda u: np.floor(np.clip(u, 0, .9999) * N).astype(int) % 2  # noqa: E731
    k.grid(top, 64, 7, m, closed_u=True, tint=lambda u, v: np.where(seg(u + 1e-4)[:, None], C[0], C[1]))
    k.grid(lambda u, v: top(u, 1 + 0 * u) + np.column_stack([0 * u, 0 * u, -.11 * v * (1 - .3 * np.abs(np.sin(u * TAU * N)))]), 64, 1, m, closed_u=True, tint=lambda u, v: np.where(seg(u + 1e-4)[:, None], C[1], C[0]))
    for i in range(N):
        a = i / N * TAU
        k.tube([(0, .22, 1.86), (.45 * math.cos(a), .22 + .45 * math.sin(a), 2.06), (.90 * math.cos(a), .22 + .90 * math.sin(a), 1.835)], .004, STEEL, 4)
    k.lathe([(0, 2.19), (.014, 2.2), (.018, 2.23), (0, 2.26)], BLACK, 9, c=(0, .22, 0))
    k.box((.36, .24, 1.13), (.10, .07, .20), Mat("plastic", "#e6e2d6", .5, wear=.2, dirt=.3), .012)


@kind("giant_food", 8, {}, "trade", scale=(1, 1), budget=8000)
def giant_food(k):
    """figures of glass fibre that a shop puts before its door: a cone of ice cream, a cup of coffee, a hot dog, a doughnut on a stand, a tooth, a slice of pizza, a boot, an artichoke"""
    n = k.n
    base = lambda r=.26: k.lathe(fillet([(0, 0), (r, 0), (r, .05), (0, .055)], .012), Mat("paint", "#2a2c2e", .5, wear=.4, dirt=.5), 28)  # noqa: E731
    P = lambda c, **q: Mat("paint", c, **{**FIBRE, **q})  # noqa: E731
    if n == 0:
        base(.24)
        def net(V):
            a = np.arctan2(V[:, 1], V[:, 0]) * .16
            q = np.minimum(np.abs(((V[:, 2] * .5 + a) / .075) % 1 - .5), np.abs(((V[:, 2] * .5 - a) / .075) % 1 - .5))
            return lin("#d8a050") * (.45 + 1.1 * np.clip(q * 6, 0, .55))[:, None]
        k.lathe([(.05, .05), (.08, .10), *[(.08 + .19 * t, .10 + .80 * t) for t in np.linspace(0, 1, 26)]], P("#ffffff"), 44, tint=net), k.lathe(fillet([(.265, .90), (.30, .90), (.30, .97), (.24, .98)], .01), P("#c8904a"), 36)
        for i in range(5):                                                                 # soft ice in its turns
            r, z = .275 - .048 * i, 1.0 + .098 * i
            pts = [((r - .006 * j / 3) * math.cos(a), (r - .006 * j / 3) * math.sin(a), z + .098 * a / TAU) for j, a in enumerate(np.linspace(0, TAU, 22))]
            k.tube(pts, .078 - .008 * i, P("#f4ecdc"), 12, simplify=False)
        k.lathe([(0, .96), (.24, .96), (.20, 1.2), (.10, 1.42), (.05, 1.52), (.012, 1.62), (0, 1.625)], P("#f4ecdc"), 26)
    elif n == 1:
        base(.27)
        k.lathe([(0, .05), (.20, .05), (.285, 1.04), (.30, 1.05), (.30, 1.075), (.285, 1.08)], P("#efeade"), 40), k.lathe([(.224, .30), (.268, .80)], P("#8a5a34"), 40) if k.lod else k.lathe([(.2245, .30), (.2275, .302), (.2715, .80), (.268, .802)], P("#8a5a34"), 40)
        k.lathe(fillet([(.30, 1.05), (.315, 1.06), (.31, 1.12), (.27, 1.13), (.265, 1.16), (0, 1.165)], .008), P("#26282a"), 40), k.box((.05, -.19, 1.17), (.06, .03, .012), P("#3a3c3e"), .005)
        with k.warp(lambda V: np.column_stack([.252 * np.sin(V[:, 0] / .252) * (1 + .0), -.252 * np.cos(V[:, 0] / .252) + V[:, 1], V[:, 2]])):
            words(k, "COFFEE", "ArchivoBlack", .15, "#f4ecdc", 0, 0, .56, .50, deep=.004)
        for i in range(3):
            k.tube(spline([(-.10 + .1 * i, 0, 1.17), (-.13 + .1 * i, 0, 1.28), (-.07 + .1 * i, 0, 1.38), (-.10 + .1 * i, 0, 1.50)], 5), np.linspace(.022, .006, 16)[:16], P("#dcdcd8"), 7)
    elif n == 2:
        base(.28), k.tube([(0, 0, .05), (0, 0, .30)], .04, STEEL, 12)
        with k.at(0, 0, .95, rz=0):
            for s in (-1, 1):
                k.pillow((s * .125, .03, 0), (.20, .27, 1.16), P("#c8843c"), .095, (2, 3, 8), puff=.02)
            k.tube([(0, -.05, -.70), (0, -.055, -.62), (0, -.05, 0), (0, -.055, .62), (0, -.05, .70)], [.03, .092, .098, .092, .03], P("#a83a22"), 18, simplify=False)
            k.tube([(.055 * math.sin(i * .62), -.152, -.56 + i * .0225) for i in range(50)], .019, P("#e8b41c"), 8, simplify=False)
        k.lathe([(0, .28), (.12, .28), (.14, .33), (0, .36)], STEEL, 20)
    elif n == 3:
        base(.26), k.tube([(0, 0, .05), (0, 0, .62)], .032, STEEL, 12)
        R, r = .33, .155
        a = np.linspace(0, TAU, 40, endpoint=False)
        with k.at(0, 0, 1.05, rx=90):
            ring(k, (0, 0, 0), R, r, P("#c8904a"), 40, 1, 18)
            def icing(u, v):
                t = u * TAU
                w = 1.35 + .16 * np.sin(t * 9) + .10 * np.sin(t * 5 + 1)
                b = (v - .5) * 2 * w
                q = r * 1.045
                return np.column_stack([(R + q * np.sin(b)) * np.cos(t), (R + q * np.sin(b)) * np.sin(t), q * np.cos(b)])
            k.grid(icing, 90 if not k.lod else 24, 10, P("#e87aa0"), closed_u=True, solid=True)
            g = np.random.default_rng(3)
            for i in range(90 if not k.lod else 0):
                t, b = g.uniform(0, TAU), g.uniform(-1.0, 1.0)
                with k.at((R + r * 1.05 * math.sin(b)) * math.cos(t), (R + r * 1.05 * math.sin(b)) * math.sin(t), r * 1.055 * math.cos(b), rz=g.uniform(0, 180)):
                    k.tube([(-.017, 0, 0), (.017, 0, 0)], .006, P(["#f4f0e4", "#2f9ad8", "#f0b41c", "#5ab04a"][i % 4]), 6)
    elif n == 4:
        base(.27)
        q = lambda a: rrect(.50 * a, .40 * a, .15 * a, 7)  # noqa: E731
        k.loft([np.column_stack([q(a), np.full(len(q(a)), z)]) for a, z in ((.86, .50), (.98, .62), (1.04, .80), (1.0, .98), (.93, 1.08), (.78, 1.12), (.5, 1.10), (.2, 1.075))], P("#f0eee6"), (True, True), sharp=100)
        for x in (-1, 1):
            for y in (-1, 1):
                k.lathe([(0, 1.08), (.10, 1.085), (.075, 1.15), (0, 1.17)], P("#f0eee6"), 16, c=(x * .115, y * .085, 0), sharp=100)
                k.tube(spline([(x * .13, y * .09, .58), (x * .155, y * .10, .34), (x * .12, y * .075, .055)], 5), np.linspace(.105, .045, 11), P("#ece4cc"), 14, sharp=100)
        for s in (-1, 1):
            ball(k, (s * .09, -.206, .86), .022, EYE, 10)
        k.tube([(.10 * math.sin(t), -.208 + .004 * abs(t), .80 - .07 * math.cos(t)) for t in np.linspace(-1.1, 1.1, 9)], .010, P("#a83a3a"), 6)
        with k.at(.36, -.05, .55, ry=-14):
            k.box((0, 0, .28), (.035, .03, .62), P("#2f8ab0"), .012), k.box((-.045, 0, .52), (.06, .035, .20), P("#f0eee6"), .008)
    elif n == 5:
        base(.26), k.tube([(0, .02, .05), (0, .02, .5)], .03, STEEL, 12)
        k.loft([np.column_stack([np.array([(-.46, 0, 0), (.46, 0, 0), (0.0, 0, -1.05)])[:, 0] * a, np.full(3, y), 1.45 + np.array([0, 0, -1.05]) * a - .02 * (1 - a)]) for a, y in ((.98, .055), (1.0, .03), (1.0, -.02), (.985, -.045))], P("#d8a04a"))
        with k.at(0, -.046, 1.43, rx=90):
            e = [(-.42, 0), (.42, 0), (.10, -.76), (.07, -.90), (.03, -.84), (0, -1.03), (-.05, -.86), (-.09, -.92), (-.11, -.74)]
            k.prism(e, 0, .022, P("#ecbc48"), .006)
            for x, y in ((-.22, -.14), (.12, -.10), (.02, -.34), (.17, -.38), (-.10, -.52), (.03, -.68)):
                k.lathe(fillet([(0, .036), (.070, .036), (.075, .03), (.075, .01), (0, .01)], .004), P("#b83a26"), 18, c=(x, y, 0))
            for x, y in ((-.04, -.18), (.26, -.18), (-.14, -.32), (.07, -.52)):
                ring(k, (x, y, .028), .026, .010, P("#3a3a30"), 12, 1, 6)
        k.tube([(-.47, 0, 1.46), (-.2, -.01, 1.485), (.2, .01, 1.48), (.47, 0, 1.46)], .062, P("#c07a34"), 14, simplify=False)
    elif n == 6:
        base(.24)
        c = P("#7a4422", rough=.4)
        O = [(0, .05), (.0, .16), (.0, .34), (.02, .60), (.02, 1.05), (.02, 1.10)]
        rr = [(.44, .20), (.42, .185), (.26, .15), (.21, .145), (.25, .17), (.255, .172)]
        xs = [-.10, -.095, -.01, .02, .02, .02]
        a = np.linspace(0, TAU, 28, endpoint=False)
        k.loft([np.column_stack([x + p * .62 * np.cos(a) * (1 + .18 * (np.cos(a) < 0) * (z < .3)), q * .72 * np.sin(a), np.full(28, z)]) for (_, z), (p, q), x in zip(O, rr, xs)], c, (True, False), sharp=100), k.loft([np.column_stack([.02 + .155 * s * np.cos(a), .122 * s * np.sin(a), np.full(28, z)]) for s, z in ((1.02, 1.10), (.92, 1.10), (.88, .95))], P("#3a2012"), (False, True))
        k.loft([np.column_stack([-.10 + .29 * np.cos(a) * (1 + .18 * (np.cos(a) < 0)), .150 * np.sin(a), np.full(28, z)]) for z in (.045, .075)], P("#2a1a10")), k.box((.12, 0, .055), (.14, .20, .06), P("#2a1a10"), .02)
        for i in range(7):
            z = .34 + i * .095
            x = float(np.interp(z, [.34, .60, 1.05], [-.168, -.108, -.132]))
            k.tube([(x + .035, -.075, z), (x - .006, 0, z + .02), (x + .035, .075, z)], .010, P("#e0c890"), 6)
    else:
        base(.25)
        k.tube([(0, 0, .05), (0, 0, .42)], .055, P("#7a8a4a"), 14)
        N = 11
        for i in range(N):
            f = i / (N - 1)
            z, r, m = .36 + .62 * f, .335 * math.sin(min(1, .22 + f * .92) * math.pi * .92 + .12) + .02, max(4, int(13 - 7 * f))
            for j in range(m):
                a = (j + .5 * (i % 2)) / m * 360
                with k.at(0, 0, z, rz=a):
                    leaf(k, (r * .72, 0, -.05), (.55 - .5 * f, 0, 1), .27 - .09 * f, .21 - .10 * f, P(["#7f9450", "#768a48", "#8a9c5a"][(i + j) % 3], rough=.5), up=(1, 0, 0), curl=.22, nv=4, fold=-.25)
        k.lathe([(0, .40), (.20, .44), (.25, .62), (.20, .84), (.10, 1.0), (0, 1.06)], P("#6a7a3a"), 24)


@kind("seedling_table", 3, {}, "garden", scale=(1, 1), budget=16000, coarse=2000)
def seedling_table(k):
    """a table before a garden shop or on the market with young plants in trays: herbs, lettuce, tomatoes, succulents in small pots, with their prices"""
    n = k.n
    g = np.random.default_rng(n + 14)
    W, D, H = 1.55, .72, .74
    if n != 1:
        k.box((0, 0, H), (W, D, .03), Mat("wood_grey", "#8f8474", .9, wear=.5, dirt=.5), .003)
        for s in (-1, 1):
            k.beam((s * .6, -.28, H), (s * .6, .28, .02), .07, .03, PINE, (1, 0, 0), .003), k.beam((s * .6 + .035, .28, H), (s * .6 + .035, -.28, .02), .07, .03, PINE, (1, 0, 0), .003)
    else:
        for y in (-.18, .18, 0):
            k.box((0, y, H), (W, .16, .025), PINE, .003, grain=0)
        for x in (-.6, .6):
            for z in (.03 + .15 * i for i in range(5)):
                k.box((x, -.27, z + .06), (.30, .02, .10), PINE, .002, grain=0), k.box((x, .27, z + .06), (.30, .02, .10), PINE, .002, grain=0), k.box((x - .14, 0, z + .06), (.02, .52, .10), PINE, .002, grain=1), k.box((x + .14, 0, z + .06), (.02, .52, .10), PINE, .002, grain=1)
    tray, earth = Mat("plastic", "#1c1d1f", .55, wear=.2, dirt=.4), Mat("soil", "#33261a", 1, wear=0, dirt=0, cut=False)
    top = H + .015
    lf = lambda c: Mat("blade", c, .55, wear=0, dirt=.05, var=.12, dust=.1)  # noqa: E731
    for t in range(6):
        tx, ty = -.50 + .50 * (t % 3), -.17 + .35 * (t // 3)
        k.box((tx, ty, top + .008), (.47, .32, .010), tray, .002)
        for e in (-1, 1):
            k.box((tx + e * .235, ty, top + .03), (.005, .32, .055), tray, .001), k.box((tx, ty + e * .16, top + .03), (.47, .005, .055), tray, .001)
        what = (t * 5 + n * 2) % 6
        for i in range(5):
            for j in range(3):
                x, y = tx - .185 + .0925 * i, ty - .10 + .10 * j
                p = (x, y, top + .012)
                if n == 1 or what == 5:
                    k.lathe([(0, 0), (.028, 0), (.038, .062), (.034, .062), (.032, .054)], Mat("terracotta", "#a8623e", .9, wear=.2, dirt=.3), 12, c=p), k.lathe([(0, .056), (.033, .054)][::-1], earth, 9, c=p)
                    rosette(k, (x, y, p[2] + .056), .036 * g.uniform(.8, 1.15), ["#8aa088", "#9a8a90", "#a8b48a", "#6f8a7a"][(i + j + t) % 4], 9 if not k.lod else 4, .5, "#b86a6a" if (i + t) % 3 == 0 else None, 60, 2)
                    continue
                k.box((x, y, p[2] + .028), (.082, .082, .056), tray, .004, taper=1.12), k.box((x, y, p[2] + .055), (.078, .078, .003), earth, 0)
                if g.random() < .06:
                    continue
                q = (x + g.normal(0, .006), y + g.normal(0, .006), p[2] + .056)
                m = 5 if not k.lod else 2
                if what in (0, 3):                                                         # lettuce, green and red
                    for a in range(m + 2):
                        leaf(k, q, (math.cos(a * 1.05 + i), math.sin(a * 1.05 + i), .8), .062 * g.uniform(.8, 1.2), .05, lf(["#8fae4a", "#7a3a3a"][what == 3]), curl=.35, nv=3, fold=.2)
                else:
                    h = (.0, .10, .17, 0, .08)[what] * g.uniform(.8, 1.2)
                    k.tube([q, (q[0] + g.normal(0, .008), q[1] + g.normal(0, .008), q[2] + h)], .0022, lf("#6a8a3a"), 4)
                    for a in range(m + 3 if not k.lod else 3):
                        z = q[2] + h * (.35 + .65 * a / (m + 2))
                        leaf(k, (q[0], q[1], z), (math.cos(a * 2.4), math.sin(a * 2.4), .35), (.036, .040, .055, 0, .045)[what] * (1.25 - .5 * a / 8) * (1.6 if k.lod else 1), (.022, .026, .03, 0, .012)[what] * (1.6 if k.lod else 1), lf(["#5a8a3a", "#4f7a34", "#5a7f3a", "#5a8a3a", "#8a9a8a"][what]), curl=.25, nv=2, fold=.2)
        with k.at(tx, ty - .172, top + .075, rx=-8):                                      # a card for each tray
            k.box((0, 0, 0), (.11, .002, .075), Mat("paper", "#f3efe2", .8, wear=0, dirt=.05), 0), words(k, [("LETTUCE", "SUCCULENT", "TOMATO")[n] if t == 0 else "BASIL", "MINT", "CHARD", "RED LEAF", "SAGE", "SEDUM"][what] if n != 1 else ["SEDUM", "AEONIUM", "HAWORTHIA"][t % 3], "CaveatBrush", .024, "#1b1b1b", 0, -.0012, .014, .10, deep=.0003), words(k, ["3.50", "4 for 12", "2.95"][t % 3], "PermanentMarker", .022, "#b8261e", 0, -.0012, -.016, .08, deep=.0003)


# ------------------------------------------------------------------ gardens
@kind("koi_pond", 3, {"yard": 1.2}, "garden", scale=(1, 1), budget=12000)
def koi_pond(k):
    """a small pond with fish: stones round it, pads on it; one is a square of timbers, one has a spout of bamboo"""
    n = k.n
    g = np.random.default_rng(n + 23)
    A, B = k.each([(1.05, .72), (.85, .85), (.95, .62)])
    if n == 1:
        for z in (.05, .155):
            for s in (-1, 1):
                k.box((0, s * .88, z), (1.90, .10, .10), Mat("wood_grey", "#7a6e5c", .9, wear=.4, dirt=.6), .006, grain=0), k.box((s * .90, 0, z), (.10, 1.66, .10), Mat("wood_grey", "#7a6e5c", .9, wear=.4, dirt=.6), .006, grain=1)
        k.box((0, 0, .165), (1.72, 1.68, .004), POND, 0)
        zw = .168
        inside = lambda x, y: max(abs(x), abs(y)) < .76  # noqa: E731
    else:
        zw = .055
        rim = lambda a: 1 + .10 * math.sin(2 * a + n) + .07 * math.sin(3 * a + 1.3)  # noqa: E731
        k.grid(lambda u, v: np.column_stack([A * v * np.cos(u * TAU) * (1 + .10 * np.sin(2 * u * TAU + n) + .07 * np.sin(3 * u * TAU + 1.3)), B * v * np.sin(u * TAU) * (1 + .10 * np.sin(2 * u * TAU + n) + .07 * np.sin(3 * u * TAU + 1.3)), zw + 0 * u]), 36, 3, POND, closed_u=True, solid=True)
        i, a = 0, 0.0
        while a < TAU - .06:                                                               # stones, no two alike
            s = g.uniform(.10, .19)
            q = rim(a) * 1.05
            x, y = A * q * math.cos(a), B * q * math.sin(a)
            with k.at(x, y, s * .22, rx=g.uniform(-12, 12), ry=g.uniform(-12, 12), rz=g.uniform(0, 360)):
                with k.warp(lambda V, s=s, i=i: V + vnoise3(V, s * .9, i + 50 * n) * s * .32):
                    k.lathe([(s * math.cos(t), s * .55 * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 7)], Mat("concrete", ["#8d877a", "#77736a", "#a39a88", "#6a6a66"][i % 4], .9, wear=.1, dirt=.4), 11, sy=.75, sharp=60)
            a += s * 1.75 / math.hypot(A * math.sin(a), B * math.cos(a))
            i += 1
        inside = lambda x, y: math.hypot(x / A, y / B) < .72  # noqa: E731
    for i in range(7):                                                                     # fish just under the surface
        while True:
            x, y = g.uniform(-A, A), g.uniform(-B, B)
            if inside(x, y):
                break
        L, c = g.uniform(.16, .28), [("#d8581c", "#e8e0d0"), ("#e8e0d0", "#c83a1c"), ("#d89a2c", "#d89a2c"), ("#c83a1c", "#1f1f20"), ("#e8e0d0", "#d8581c")][i % 5]
        cc = [lin(q) * .62 for q in c]
        with k.at(x, y, zw + .001, rz=g.uniform(0, 360)):
            def fish(u, v, L=L):
                w = .16 * L * np.sin(np.clip(u * 1.12, 0, 1) * math.pi) ** .7 * (1 - .4 * u) + .006
                tail = np.clip((u - .82) * 6, 0, 1)
                w = w * (1 - tail) + tail * .10 * L * (.4 + tail)
                return np.column_stack([(u - .5) * L, (v - .5) * 2 * w + .06 * L * np.sin(u * 5), .003 * np.sin(v * math.pi)])
            k.grid(fish, 12, 3, Mat("ceramic", "#ffffff", .12, wear=0, dirt=0), solid=True, tint=lambda u, v, cc=cc, i=i: np.where((vnoise(np.column_stack([u * 3, v, 0 * u]), .6, i) > .52)[:, None], cc[0], cc[1]))
    for i in range((9, 6, 5)[n]):
        while True:
            x, y = g.uniform(-A, A), g.uniform(-B, B)
            if inside(x, y) and math.hypot(x, y) > .15:
                break
        _pad(k, x, y, zw + .003 + .001 * i, g.uniform(.06, .11), g.uniform(0, 360), flower=i % 5 == 0)
    for i in range(3 if n != 1 else 2):                                                    # rushes at the edge
        a = (1.0, 2.6, 4.4)[i]
        x, y = (A * 1.02 * math.cos(a), B * 1.02 * math.sin(a)) if n != 1 else ((-.62, .62)[i], .62)
        for j in range(16 if not k.lod else 5):
            blade(k, (x + g.normal(0, .035), y + g.normal(0, .035), zw), g.uniform(0, 360), g.uniform(3, 20), g.uniform(.35, .75), .010, Mat("blade", ["#5f7a3a", "#6f8a44"][j % 2], .55, wear=0, dirt=.1), 0, .25, .1, 4)
    if n == 2:                                                                             # the spout
        bam = Mat("wood", "#a89a5a", .6, wear=.2, dirt=.3)
        k.tube([(-.85, .52, 0), (-.85, .52, .62)], .032, bam, 12), k.tube([(-.92, .56, .55), (-.40, .22, .47)], .020, bam, 11), k.tube([(-.40, .22, .47), (-.385, .21, .40), (-.38, .205, zw)], .005, Mat("ceramic", "#c8d8dc", .04, wear=0, dirt=0), 6)


def _pad(k, x, y, z, r, rz, flower=False, c="#4f7a3a"):
    """a leaf of a water lily with its cleft, and a flower"""
    with k.at(x, y, z, rz=rz):
        t = lin(c) * k.u(.8, 1.2)
        k.grid(lambda u, v: np.column_stack([r * v * np.cos(.12 + u * (TAU - .30)), r * v * np.sin(.12 + u * (TAU - .30)), .006 * v ** 4 * np.sin(u * 17) + .002 * v]), 18, 3, Mat("leaf", "#ffffff", .3, wear=0, dirt=.05, var=.1), solid=True, tint=lambda u, v: np.outer(.75 + .35 * v + .10 * (np.abs(np.sin(u * TAU * 5)) > .97), t), uv01=False)
        if flower:
            f = k.pick("#f0ecea #e8a8c0 #f0e6b0").strip()
            for ringn, (m, L, el) in enumerate(((8, .8, 25), (7, .62, 50), (5, .45, 72))):
                for i in range(m if not k.lod else 4):
                    a = (i + .5 * ringn) / (m if not k.lod else 4) * TAU
                    e = math.radians(el)
                    leaf(k, (r * .4, 0, .012), (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)), r * L, r * .26, Mat("blade", f, .5, wear=0, dirt=0), curl=-.15, nv=2, fold=.25)
            ball(k, (r * .4, 0, .02), r * .12, Mat("fleece", "#e0b02a", .9, wear=0, dirt=0), 8)


def clipped(k, c, r, n, sh=(1, 1, 1), tone="#a8bd90", low=-.95):
    """box that shears keep in shape: a green body with a relief of small leaves, single short twigs lying on it"""
    T = ["twig_box_0", "twig_box_1", "twig_box_2", "twig_box_3"]
    c, sh = np.asarray(c, float), np.asarray(sh, float) * r
    sd, g = int(k.r.integers(9999)), lin("#4a5c2e")
    d = lambda u, v: np.column_stack([np.cos(u * TAU) * np.sin(v * math.pi), np.sin(u * TAU) * np.sin(v * math.pi), np.cos(v * math.pi)])  # noqa: E731
    m = max(8, int(r * 16.5) * 4) if not k.lod else 8
    def small(u, v):                                                                       # some leaves in every cell, turned over in the next one: the card can't count far enough for all of them
        i, j = np.indices(u.shape)
        a = max(2, round(TAU * r / (u.shape[1] - 1) / .042))
        return a * (j % 2.), a * (i % 2.)
    k.grid(lambda u, v: c + d(u, v) * sh * (.93 + .10 * vnoise(d(u, v) * r, .035, sd))[:, None], m, max(6, int(m * .55)), Mat("leaf", "#ffffff", .8, wear=0, dirt=0, var=.05, cut=False), solid=True, closed_u=True, uvfn=small, sharp=180,
           tint=lambda u, v: g * (.25 + 1.35 * vnoise(d(u, v) * r, .022, sd + 1, 2) ** 1.5)[:, None] * (.62 + .38 * d(u, v)[:, 2:3]))
    n, L = (int(n * .92), .044) if not k.lod else (n // 5, .09)
    for i in range(n):
        z = 1 - (1 - low) * (i + .5) / n
        a, q = i * 2.39996 + k.u(-.4, .4), math.sqrt(max(0, 1 - z * z))
        o = np.array([math.cos(a) * q, math.sin(a) * q, z])
        e = np.cross(o, k.r.normal(0, 1, 3))
        e = e / np.linalg.norm(e) + o * k.u(.15, .8)
        sprig(k, T[int(k.r.integers(4))], c + o * sh * .97 - e / np.linalg.norm(e) * L * .4, e, L * k.u(.75, 1.2), o + k.r.normal(0, .3, 3), .05, .2, np.clip(lin(tone) * k.u(.5, 1.1) * (.7 + .3 * z), 0, 1.2), wide=1.15, nv=1)


@kind("topiary", 6, {"front_yard": .8, "yard": .4, "restaurant": .7}, "plants", scale=(.95, 1.08), budget=8000)
def topiary(k):
    """box and cypress cut into shape: a spiral in a pot, three plates, a cone, a bear, a high ball on a stem, a bird"""
    n = k.n
    tone = k.each(["#a8bd90", "#b9c9a0", "#9fb088", "#aebf94", "#b9c9a0", "#a8bd90"])
    ball_ = lambda c, r, m, sh=(1, 1, .97): clipped(k, c, r, int(m * 1.25), sh, tone)  # noqa: E731
    bark = Mat("wood", "#6a5a48", .95, wear=0, dirt=.3)
    zs = 0.0
    if n in (0, 1, 4):
        zs, _ = pot(k, .21, .36, k.each(["square", "terracotta", None, None, "cylinder", None]) or "square", k.each(["#3a3c3e", None, None, None, "#d9d4c6", None]))
    if n == 0:                                                                             # a ramp of leaves round a stem
        k.tube([(0, 0, zs - .02), (0, 0, zs + 1.35)], .016, bark, 7)
        m = 22 if not k.lod else 9
        for i in range(m):
            f = i / (m - 1)
            r = .23 * (1 - f * .82)
            a = f * 3.1 * TAU
            ball_((r * .55 * math.cos(a), r * .55 * math.sin(a), zs + .12 + 1.22 * f), .125 * (1 - .55 * f) + .012, int(70 * (1 - .5 * f)), (1, 1, .72))
    elif n == 1:
        k.tube([(0, 0, zs - .02), (.005, 0, zs + 1.15)], .015, bark, 7)
        for z, r in ((.17, .27), (.56, .21), (.90, .15)):
            ball_((0, 0, zs + z), r, int(3300 * r * r) + 90, (1, 1, .48))
    elif n == 2:
        for i in range(7):
            f = i / 6
            clipped(k, (0, 0, .20 + 1.32 * f), .36 * (1 - f * .84), int(310 * (1 - .74 * f)), (1, 1, .74 + .5 * f), tone, -.75)
    elif n == 3:                                                                           # a bear that sits
        for c, r, m, sh in (((0, 0, .34), .31, 300, (1, .92, 1.05)), ((0, -.02, .82), .20, 170, (1, .95, .95)), ((0, -.20, .78), .085, 45, (1, 1, .85)), ((-.15, 0, 1.0), .075, 40, (1, .7, 1)), ((.15, 0, 1.0), .075, 40, (1, .7, 1)),
                            ((-.20, -.32, .14), .13, 75, (.9, 1.35, .95)), ((.20, -.32, .14), .13, 75, (.9, 1.35, .95)), ((-.30, -.14, .50), .10, 55, (.85, 1.3, 1)), ((.30, -.14, .50), .10, 55, (.85, 1.3, 1))):
            ball_(c, r, m, sh)
    elif n == 4:
        k.tube(spline([(0, 0, zs - .02), (.012, .005, zs + .45), (0, 0, zs + .95)], 5), .017, bark, 8), ball_((0, 0, zs + 1.12), .27, 420)
    else:                                                                                  # a bird on a plinth
        k.box((0, 0, .02), (.01, .01, .04), bark, 0)
        for i in range(5):
            clipped(k, ((i % 2 - .5) * .22 * (i < 4), (i // 2 - .5) * .22 * (i < 4), .24), .25, 100, (1, 1, 1), tone, -.7)
        ball_((0, .02, .60), .20, 190, (.85, 1.35, .85)), ball_((0, -.25, .86), .09, 60), ball_((0, -.19, .74), .11, 55, (.8, 1, 1.25)), ball_((0, -.34, .85), .035, 14, (.8, 1.6, .7))
        for i in range(5):
            ball_((0, .24 + .068 * i, .66 + .062 * i), .115 - .010 * i, 46, (1.25, .85, .8))


@kind("dog_house", 4, {"yard": .7}, "garden", scale=(1, 1), budget=5000)
def dog_house(k):
    """a house for a dog: boards and shingles with a name over the door, painted like the house, of plastic, with a flat roof to lie on"""
    n = k.n
    if n == 2:
        m, r = Mat("plastic", "#b8a88c", .55, wear=.3, dirt=.45), Mat("plastic", "#5a3f30", .55, wear=.3, dirt=.45)
        k.box((0, 0, .06), (.72, .86, .12), r, .03), k.box((0, .02, .34), (.66, .80, .46), m, .04, taper=.95)
        for i in range(5):
            k.box((0, .02, .18 + .075 * i), (.672 - .008 * i, .812 - .008 * i, .008), m.but(tint=m.tint * .7), .003)
        with k.at(0, .46, .57, rx=90):
            k.prism(fillet([(-.42, 0), (.42, 0), (.38, .06), (0, .24), (-.38, .06)], .04, closed=True), 0, .92, r, .02)
        door = np.array([(-.15, 0), (.15, 0), (.15, .24), (.10, .32), (0, .35), (-.10, .32), (-.15, .24)])
        with k.at(0, -.386, .13, rx=86):
            k.prism(fillet(door, .02, closed=True), -.004, .012, BLACK.but(tint=lin("#0c0b0a"), rough=.95), .002)
            k.tube([(x, y, .010) for x, y in door], .013, r, 7)
        return
    c = Mat("wood_paint", k.each(["#8a3a2e", "#c9c4b0", "#fff", "#5a7a72"]), .7, wear=.45, dirt=.45) if n != 3 else Mat("wood", "#a8764a", .85, wear=.3, dirt=.4)
    w = Mat("wood_paint", "#e4e0d4", .6, wear=.4, dirt=.4)
    W, D, H, R = .62, .80, .46, .30
    for x in (-.24, .24):
        k.box((x, 0, .025), (.05, D, .05), PINE, .003, grain=1)
    for i in range(6):
        z = .065 + i * .077
        for s in (-1, 1):
            k.box((s * W / 2, 0, z + .01), (.016, D, .080), c, .002, grain=1)
        k.box((0, D / 2, z + .01), (W, .016, .080), c, .002, grain=0)
        for s in (-1, 1):
            k.box((s * .235, -D / 2, z + .01), (.15, .016, .080), c, .002, grain=0) if z < .40 else None
        if z >= .40:
            k.box((0, -D / 2, z + .01), (W, .016, .080), c, .002, grain=0)
    k.box((0, D / 2 - .03, .26), (W - .04, .004, .40), BLACK.but(tint=lin("#120f0c"), rough=.95), 0), k.box((0, 0, .07), (W - .03, D - .03, .02), PINE, .002)
    for y in (-D / 2, D / 2):
        if n != 3:
            with k.at(0, y + .008, .50, rx=90):
                k.prism([(-W / 2, 0), (W / 2, 0), (0, R)], 0, .016, c, .002)
    for s in (-1, 1):
        k.box((s * .16, -D / 2 - .010, .25), (.028, .018, .40), w, .003)
        k.box((s * (W / 2 - .01), -D / 2 - .010, .27), (.03, .018, .46), w, .003)
    k.box((0, -D / 2 - .010, .455), (.35, .018, .035), w, .003)
    if n == 3:
        k.box((0, -.03, .55), (.76, .98, .03), c, .004, (3, 5, 1), grain=1), k.box((0, -.03, .53), (.72, .94, .02), PINE, .002), k.pillow((0, .05, .595), (.60, .70, .06), Mat("fleece", "#6a7a8a", .95, wear=0, dirt=.3), .025, (4, 5, 1), noise=.02)
        for i in range(3):
            k.box((.46, -.28 + 0 * i, .10 + .16 * i), (.14, .26, .02), c, .003) if i < 3 else None
        for y in (-.40, -.16):
            k.beam((.54, y, .0), (.40, y, .52), .05, .02, c, (0, 1, 0), .003)
    else:
        sh = Mat("concrete", k.each(["#4a4c4e", "#6a4a3a", "#fff", "#4a4c4e"]), .95, wear=.1, dirt=.45)
        al = math.atan2(R, W / 2)
        L = math.hypot(R, W / 2) + .07
        for s in (-1, 1):
            for i in range(6):                                                             # rows of shingle
                f = (i + .5) / 6
                x, z = s * L * math.cos(al) * (1 - f), .50 + R - L * math.sin(al) * (1 - f)
                for j in range(5):
                    y = (j - 2 + .25 * (i % 2)) * .185
                    with k.at(x, y - .02, z + .016, ry=s * (math.degrees(al) - 4)):
                        k.box((0, 0, 0), (L / 6 + .025, .178, .009), sh.but(tint=sh.tint * k.u(.8, 1.2)), .001)
            k.beam((s * .02, -.49, .50 + R - .005), (s * (W / 2 + .05), -.49, .50 - .055), .045, .018, w, (0, 1, 0), .003)
        k.box((0, -.01, .50 + R + .018), (.09, .96, .012), sh, .003)
        k.box((0, -D / 2 - .012, .605), (.26, .014, .075), w, .003), words(k, k.each(["BISCUIT", "OTIS", "", ""]), "ArchivoBlack", .045, "#2a2624", 0, -D / 2 - .020, .605, .20)
    k.lathe(fillet([(0, 0), (.10, 0), (.085, .05), (.078, .05), (.07, .02), (0, .018)], .004), STEEL, 22, c=(.42, -.62, 0)), k.lathe([(0, .038), (.076, .038)][::-1], Mat("ceramic", "#7a8a8c", .04, wear=0, dirt=0), 18, c=(.42, -.62, 0))


@kind("garden_oven", 5, {"yard": 1.3, "roof": .15}, "garden", scale=(1, 1), budget=8000)
def garden_oven(k):
    """fire in the garden: a chiminea of clay, a dome for pizza on its brick foot, a smoker of steel with its fire box, a bowl of cast iron, the dome tiled in blue"""
    n = k.n
    ash = Mat("soil", "#2a2725", 1, wear=0, dirt=0, cut=False)
    if n == 0:
        t = Mat("terracotta", "#a8603c", .9, wear=.3, dirt=.45)
        for a in (0, 120, 240):
            k.tube([(.17 * math.cos(math.radians(a)), .17 * math.sin(math.radians(a)), .20), (.22 * math.cos(math.radians(a)), .22 * math.sin(math.radians(a)), .01)], .011, IRON, 7)
        ring(k, (0, 0, .20), .175, .011, IRON, 24)
        q = [(.0, .16), (.12, .165), (.215, .26), (.25, .40), (.235, .55), (.16, .70), (.095, .82), (.075, 1.0), (.082, 1.14), (.105, 1.17), (.09, 1.18), (.065, 1.12)]
        a = np.linspace(0, TAU, 48)
        def shell(u, v):
            i = v * (len(q) - 1)
            r, z = np.interp(i, range(len(q)), [p[0] for p in q]), np.interp(i, range(len(q)), [p[1] for p in q])
            t_ = u * TAU
            return np.column_stack([r * np.cos(t_), r * np.sin(t_), z])
        hole = lambda u, v: ~((np.abs(((u * TAU + math.pi / 2 + math.pi) % TAU) - math.pi) < .56) & (v > .215) & (v < .378))  # noqa: E731
        k.grid(shell, 44, 28, t, keep=hole, closed_u=True, solid=True, sharp=90), k.grid(lambda u, v: shell(u, v) * [.90, .90, 1] + [0, 0, .003], 28, 18, Mat("terracotta", "#2c211c", .95, wear=0, dirt=.6), closed_u=True, keep=hole, solid=True)
        lip = [( .245 * math.sin(b) * 1.0, 0, 0) for b in (0,)]
        k.tube([(.150 * math.cos(b), -math.sqrt(max(.02, .245 ** 2 - (.150 * math.cos(b)) ** 2)) - .004, .425 + .145 * math.sin(b)) for b in np.linspace(0, TAU, 25)[:-1]], .018, t, 8, closed=True)
        heap(k, (0, -.06, .235), .15, .035, ash, 3, .8, (14, 3))
        for i in range(4):
            k.tube([(-.10 + .05 * i, -.16, .29 + .02 * (i % 2)), (.06 - .04 * i, .06, .31)], .018, Mat("wood", "#3a2c22", .95, wear=0, dirt=.5), 8)
        for i in range(12):
            b = i / 12 * TAU
            ball(k, (.242 * math.cos(b), .242 * math.sin(b), .555), .010, t, 6)
    elif n in (1, 4):
        br = Mat("concrete", "#8f4f38", .95, wear=.3, dirt=.45)
        for lay in range(9):
            for i in range(5):
                x = (i - 2) * .212 + .05 * (1 if lay % 2 else -1)
                for y in (-.44, .44):
                    if y < 0 and abs(x) < .28 and lay < 7:
                        continue
                    k.box((x, y, .035 + lay * .073), (.202, .10, .064), br.but(tint=br.tint * k.u(.82, 1.2)), .004)
            for i in range(4):
                for x in (-.50, .50):
                    k.box((x, (i - 1.5) * .212, .035 + lay * .073), (.10, .202, .064), br.but(tint=br.tint * k.u(.82, 1.2)), .004)
        k.box((0, .40, .30), (.92, .01, .56), Mat("concrete", "#1c1917", 1, wear=0, dirt=.3), 0), k.box((0, -.03, .70), (1.20, 1.12, .09), STONE, .012)
        for i in range(9):                                                                 # wood under it
            k.tube([(-.24 + .10 * (i % 5) + .05 * (i // 5), -.40, .055 + .085 * (i // 5)), (-.24 + .10 * (i % 5) + .05 * (i // 5), .05, .055 + .085 * (i // 5))], .044, Mat("wood", ["#8a6a48", "#7a5c3e"][i % 2], .95, wear=0, dirt=.35), 9)
        m = Mat("concrete", "#cfc4ac", .95, wear=.2, dirt=.4) if n == 1 else None
        pr = [(.50 * math.cos(a), .745 + .46 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 15)]
        if n == 1:
            k.lathe(pr, m, 40, sharp=90)
        else:
            k.lathe([(r * .985, z - .004) for r, z in pr], Mat("concrete", "#c8c2b2", .95, wear=0, dirt=.3), 40, sharp=90)
            for i in range(13):                                                            # small tiles
                a = (i + .5) / 13 * math.pi / 2
                c = max(4, int(math.cos(a) * 48))
                for j in range(c if not k.lod else 0):
                    b = (j + .5 * (i % 2)) / c * TAU
                    if abs((b + math.pi / 2 + math.pi) % TAU - math.pi) < .5 and i < 7:
                        continue
                    with k.at(.497 * math.cos(a) * math.cos(b), .497 * math.cos(a) * math.sin(b), .745 + .457 * math.sin(a), rz=math.degrees(b)):
                        with k.at(ry=90 - math.degrees(a)):
                            k.box((0, 0, 0), (.050, .058, .007), Mat("ceramic", ["#1f5a8a", "#2f7aa8", "#e0dccc", "#1f4a6a", "#3a8a9a"][(i * 3 + j * 7) % 5], .15, wear=.05, dirt=.2), .001)
        with k.at(0, -.36, .745, rx=90):                                                   # the mouth
            arch = [(-.21, 0), *[(.21 * math.cos(a), .10 + .14 * math.sin(a)) for a in np.linspace(math.pi, 0, 11)], (.21, 0)]
            inn = [(-.155, 0), *[(.155 * math.cos(a), .085 + .10 * math.sin(a)) for a in np.linspace(math.pi, 0, 11)], (.155, 0)]
            k.prism(arch + inn[::-1], -.05, .16, br, .006), k.prism(inn, .148, .152, Mat("soil", "#0f0c0a", 1, wear=0, dirt=0, cut=False))
        k.tube([(0, -.30, 1.02), (0, -.30, 1.52)], .055, Mat("steel", "#5c5a56", .5, wear=.4, dirt=.6), 16), k.lathe([(.10, 1.55), (.09, 1.56), (0, 1.60)], Mat("steel", "#5c5a56", .5, wear=.4, dirt=.6), 16, c=(0, -.30, 0))
        for b in (0, 120, 240):
            k.tube([(.05 * math.cos(b), -.30 + .05 * math.sin(b), 1.51), (.06 * math.cos(b), -.30 + .06 * math.sin(b), 1.56)], .004, STEEL, 4)
        k.tube([(.40, -.52, .755), (-.35, -.56, .76)], .012, PINE, 8), k.box((-.50, -.56, .757), (.30, .28, .006), STEEL, .002)
    elif n == 2:
        bk = Mat("paint", "#1f2021", .55, wear=.45, dirt=.5)
        with k.at(-.45, 0, .86, ry=90):
            k.lathe(fillet([(0, 0), (.235, 0), (.235, .95), (0, .95)], .008), bk, 30)
        with k.at(.52, 0, .70, ry=90):
            k.lathe(fillet([(0, 0), (.20, 0), (.20, .40), (0, .40)], .008), bk, 26)
        k.box((0, -.225, .87), (.90, .02, .012), bk, .002), k.tube(fillet([(-.30, -.22, .96), (-.30, -.30, .98), (.26, -.30, .98), (.26, -.22, .96)], .03), .011, STEEL, 8), k.tube([(-.36, .05, 1.06), (-.36, .05, 1.55)], .038, bk, 14), k.lathe([(0, 1.565), (.055, 1.56), (.055, 1.575), (0, 1.58)], bk, 14, c=(-.36, .05, 0))
        with k.at(-.02, -.172, 1.02, rx=46):
            k.lathe(fillet([(0, 0), (.038, 0), (.038, .014), (0, .014)], .003), Mat("ceramic", "#e6e4dc", .2, wear=0, dirt=.1), 18)
        for x in (-.38, .42):
            for s in (-1, 1):
                k.beam((x, s * .14, .70), (x, s * .26, .02), .035, .035, bk, (1, 0, 0), .003)
        for s in (-1, 1):
            wheel(k, (-.38, s * .29, .13), .13, RUB, bk, STEEL, 8, "y", .035)
        k.box((0, -.02, .28), (.80, .44, .02), bk, .003), k.box((-.02, -.38, .80), (.80, .24, .022), PINE, .004, grain=0)
        for i in range(7):
            k.tube([(-.30 + .10 * (i % 5) + .04 * (i // 5), -.20, .335 + .085 * (i // 5)), (-.30 + .10 * (i % 5) + .04 * (i // 5), .18, .335 + .085 * (i // 5))], .043, Mat("wood", ["#8a6a48", "#7a5c3e"][i % 2], .95, wear=0, dirt=.35), 9)
    else:
        m = Mat("rust", "#6a4632", .9, wear=.2, dirt=.4)
        k.lathe([(0, .14), (.20, .16), (.34, .26), (.43, .40), (.455, .41), (.45, .43), (.42, .42), (.32, .29), (.18, .20), (0, .185)], m, 40)
        for a in (30, 150, 270):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            k.tube(spline([(.30 * c, .30 * s, .25), (.36 * c, .36 * s, .12), (.33 * c, .33 * s, .01)], 5), .014, m, 8)
        heap(k, (0, 0, .20), .27, .07, ash, 5, 1, (20, 4))
        for i in range(5):
            a = i * 1.26
            k.tube([(.20 * math.cos(a), .20 * math.sin(a), .29), (-.05 * math.cos(a), -.05 * math.sin(a), .40)], [.032, .026], Mat("wood", ["#2a2220", "#5c4634"][i % 2], .95, wear=0, dirt=.4), 9)
        with k.at(0, 0, .43):
            ring(k, (0, 0, .0), .44, .010, IRON, 36, 1, 7)
        k.tube([(.50, .30, .012), (.95, -.05, .012)], .009, IRON, 6)


@kind("sundial", 4, {"yard": .5, "park": .25, "front_yard": .2}, "ornament", scale=(.95, 1.05), budget=5000)
def sundial(k):
    """a dial of bronze on a stone, rings of the sky on a pillar, a ball that mirrors the garden, a compass laid on a millstone"""
    n = k.n
    st = [STONE, MARBLE, STONE.but(tint=lin("#7f7a6e")), STONE][n]
    if n < 3:
        k.lathe(fillet([(0, 0), (.20, 0), (.20, .06), (.15, .08), (.11, .14), (.085, .30), (.095, .55), (.12, .66), (.17, .70), (.18, .76), (0, .765)], .012), st, 28 if n != 1 else 8, sharp=30 if n == 1 else 42)
    if n == 0:
        k.lathe(fillet([(0, .765), (.145, .765), (.145, .775), (0, .776)], .002), BRONZE, 36), k.lathe([(.10, .7765), (.128, .7765), (.128, .778), (.10, .778)], BRONZE.but(tint=BRONZE.tint * 1.7), 36)
        with k.at(0, 0, .776, rx=90):
            k.prism([(-.09, 0), (.08, 0), (.08, .11), (.03, .055)], -.002, .002, BRONZE, 0)
        for i in range(13):
            a = math.radians(-15 * i)
            k.beam((.100 * math.cos(a), .1 * math.sin(a), .7785), (.127 * math.cos(a), .127 * math.sin(a), .7785), .003, .001, BRONZE.but(tint=BRONZE.tint * .4), bev=0)
    elif n == 1:
        with k.at(0, 0, 1.03, rx=0, ry=38):
            for q in ((0, 0), (90, 0), (90, 90)):
                with k.at(rx=q[0], rz=0):
                    with k.at(ry=q[1]):
                        R = .235 - .008 * (q[0] > 0) - .008 * (q[1] > 0)
                        k.lathe([(R, -.014), (R + .005, -.014), (R + .005, .014), (R, .014), (R, -.014)], BRONZE, 44)
            k.tube([(0, 0, -.33), (0, 0, .34)], .006, BRONZE, 7), k.lathe([(.022, .33), (.0, .40)], BRONZE, 8), k.lathe([(0, .33), (.022, .33)], BRONZE, 8)
            for s in (-1, 1):
                k.box((s * .025, 0, -.35), (.05, .003, .06), BRONZE, .001)
            ball(k, (0, 0, 0), .035, Mat("steel", "#c8a23a", .25, wear=.2, dirt=.2), 14)
        k.lathe([(.05, .765), (.03, .79), (.02, .80), (0, .80)], BRONZE, 12)
    elif n == 2:
        k.lathe([(.155 * math.cos(a), .92 + .155 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 19)], Mat("steel", "#4a7a9a", .06, wear=0, dirt=.05), 40, sharp=180), k.lathe([(.07, .765), (.05, .78), (.045, .79)], BRONZE, 18)
    else:
        k.lathe(fillet([(.10, 0), (.52, 0), (.52, .13), (.10, .135)], .015), st, 40), k.lathe([(0, .10), (.10, .10)], BLACK, 16)
        for i in range(16):
            a = i / 16 * 360
            with k.at(rz=a):
                k.box((.31, 0, .1345), (.38, .012, .004), st.but(tint=st.tint * .6), 0)
        with k.at(0, 0, .137):
            for i in range(8):
                L = .40 if i % 2 == 0 else .24
                with k.at(rz=45 * i):
                    k.prism([(0, 0), (.055, .055), (L, 0), (.055, -.055)], 0, .003 + .001 * (i % 2 == 0), BRONZE.but(tint=BRONZE.tint * (1.5 if i % 2 == 0 else .9)))


@kind("bird_house", 5, {"yard": 1, "park": .2, "front_yard": .4}, "garden", scale=(.97, 1.03), budget=3500)
def bird_house(k):
    """nesting boxes on their posts: plain cedar, a painted cottage, a tower with six doors for martins, a box for bats, one of a row in a meadow with a number"""
    n = k.n
    ced = Mat("wood", "#9a6f4a", .9, wear=.3, dirt=.4)
    H = k.each([1.65, 1.8, 2.6, 2.5, 1.45])
    if n in (0, 4):
        k.box((0, .10, H * .5), (.05, .03, H), Mat("galv", "#8f9294", .5) if n == 4 else PINE, .003, grain=2)
    else:
        k.box((0, 0 if n != 3 else .06, H * .5), (.075, .075, H), PINE.but(tint=PINE.tint * .8), .005, grain=2)
    if n in (0, 4):
        m = ced if n == 0 else Mat("wood_grey", "#8d8474", .95, wear=.3, dirt=.4)
        for x in (-.07, .07):
            k.box((x, 0, H), (.018, .15, .26), m, .002, grain=2)
        k.box((0, -.075, H - .015), (.158, .018, .23), m, .002, grain=2), k.box((0, .075, H + .01), (.158, .018, .34), m, .002, grain=2)
        with k.at(0, -.02, H + .145, rx=12):
            k.box((0, 0, 0), (.20, .25, .02), m, .003, grain=0)
        with k.at(0, -.0845, H + .035, rx=90):
            k.lathe([(0, .0005), (.019, .0005), (.019, 0)], Mat("rubber", "#070605", 1, wear=0, dirt=0), 16)
        if n == 4:
            words(k, "14", "ArchivoBlack", .05, "#e6e2d6", 0, -.085, H - .07, .06), k.lathe([(.042, H - .55), (.11, H - .75), (.112, H - .75)], GALV, 20, c=(0, .10, 0))
    elif n == 1:
        c, r = Mat("wood_paint", "#5a8a92", .6, wear=.35, dirt=.35), Mat("wood_paint", "#b8432e", .6, wear=.35, dirt=.35)
        k.box((0, 0, H + .01), (.34, .30, .018), r, .003), k.box((0, 0, H + .12), (.22, .20, .20), c, .003)
        for y in (-.10, .092):
            with k.at(0, y + .004, H + .22, rx=90):
                k.prism([(-.11, 0), (.11, 0), (0, .11)], 0, .008, c, .001)
        for s in (-1, 1):
            with k.at(s * .068, 0, H + .278, ry=s * 45):
                k.box((0, 0, 0), (.205, .27, .012), r, .002)
        for x, z, q in ((0, .19, .020), (-.055, .09, .016), (.055, .09, .016)):
            with k.at(x, -.1008, H + z, rx=90):
                k.lathe([(0, .001), (q, .001), (q, 0)], Mat("rubber", "#070605", 1, wear=0, dirt=0), 14), k.lathe([(q, .0), (q + .008, .0), (q + .008, .003), (q, .003)], Mat("wood_paint", "#e6e0cc", .6, wear=.2, dirt=.3), 16)
            k.tube([(x, -.10, H + z - .035), (x, -.135, H + z - .035)], .004, PINE, 5)
    elif n == 2:
        w, r = Mat("wood_paint", "#e0ddd2", .6, wear=.35, dirt=.4), Mat("wood_paint", "#3f6a4a", .6, wear=.3, dirt=.35)
        a6 = np.arange(6) / 6 * TAU + TAU / 12
        hexa = lambda R: np.column_stack([R * np.cos(a6), R * np.sin(a6)])  # noqa: E731
        for f in range(2):
            z = H + f * .20
            k.prism(hexa(.30), z, z + .016, r, .003), k.prism(hexa(.21), z + .016, z + .20, w, .003)
            for i in range(6):
                a = i / 6 * TAU + math.pi / 6 * (0)
                with k.at(rz=math.degrees(a) + 90 + 0):
                    with k.at(0, -.1828, z + .09, rx=90):
                        k.lathe([(0, .001), (.028, .001), (.028, 0)], Mat("rubber", "#070605", 1, wear=0, dirt=0), 14)
        k.loft([np.column_stack([hexa(R), np.full(6, z)]) for R, z in ((.31, H + .40), (.31, H + .41), (.02, H + .60))], r), k.lathe([(.012, H + .59), (.022, H + .62), (0, H + .68)], Mat("steel", "#c8a23a", .3, wear=.2, dirt=.2), 10)
    else:
        k.box((0, 0, H), (.36, .07, .62), ced.but(tint=ced.tint * .6), .004, grain=2), k.box((0, -.036, H - .10), (.34, .006, .38), ced.but(tint=ced.tint * .5), .001, grain=2), k.box((0, -.01, H + .325), (.42, .14, .02), Mat("steel", "#5c5a56", .5, wear=.3, dirt=.5), .003)
        for x in (-.09, 0, .09):
            k.box((x, -.002, H - .306), (.075, .055, .016), Mat("rubber", "#0a0908", 1, wear=0, dirt=0), 0)
        k.box((0, -.040, H + .16), (.10, .002, .06), Mat("paper", "#dcd8c8", .6, wear=.1, dirt=.2), 0), words(k, "BATS", "ArchivoBlack", .026, "#2a2624", 0, -.0415, H + .16, .08)


# ------------------------------------------------------------------ old iron and stones
@kind("cannon", 3, {}, "ornament", scale=(1, 1), budget=7900)
def cannon(k):
    """an old gun at a fort or on a quay: on a carriage of oak, on two wheels, on blocks of stone. Its mouth looks at -x"""
    n = k.n
    ir = Mat("paint", ["#23262a", "#4c5a4a", "#23262a"][n], .55, .4, wear=.35, dirt=.5)
    L = (2.1, 1.75, 2.4)[n]
    z = (.86, .92, .78)[n]
    with k.at(.55, 0, z, ry=-87 if n != 2 else -90):                                       # breech at +x, the axis of the lathe runs to -x
        k.lathe([(0, -.17), (.035, -.165), (.045, -.13), (.03, -.10), (.05, -.08), (.13, -.05), (.17, -.03), (.175, 0), (.165, .02), (.16, L * .30), (.168, L * .305), (.168, L * .33), (.145, L * .335), (.135, L * .55), (.142, L * .555), (.142, L * .575), (.125, L * .58), (.105, L * .90), (.115, L * .905),
                 (.115, L * .92), (.108, L * .93), (.135, L * .975), (.135, L * .99), (.115, L), (.062, L), (.060, L - .25), (0, L - .26)], ir, 32, sharp=35)
        k.tube([(0, -.24, L * .40), (0, .24, L * .40)], .055, ir, 14)
    oak = Mat("wood", "#5c4a36", .9, wear=.4, dirt=.5) if n == 0 else Mat("wood_paint", "#4a5a4a", .7, wear=.4, dirt=.5)
    tx = .55 - L * .40
    if n == 0:
        for s in (-1, 1):
            with k.at(0, s * .22 + .045, 0, rx=90):
                k.prism([(tx - .30, .20), (.85, .20), (.85, .40), (.62, .40), (.62, .52), (.40, .52), (.40, .64), (.18, .64), (.18, .76), (tx + .12, .80), (tx + .07, .84), (tx, .80), (tx - .07, .84), (tx - .30, .78)], 0, .09, oak, .006, grain=0)
            for x, r in ((tx - .12, .20), (.62, .17)):
                with k.at(x, s * .34 + .05, r, rx=90):
                    k.lathe(fillet([(0, 0), (r, 0), (r, .10), (0, .10)], .01), oak, 24), k.lathe([(r + .001, .01), (r + .006, .01), (r + .006, .09), (r + .001, .09)], ir, 24), k.lathe([(0, -.03), (.035, -.03), (.035, .13), (0, .13)], ir, 12)
        for x, r in ((tx - .12, .20), (.62, .17)):
            k.box((x, 0, r), (.12, .84, .12), oak, .008, grain=1)
        k.box((.45, 0, .55), (.30, .22, .05), oak, .005), k.box((.35, 0, .62), (.24, .12, .09), oak, .005, taper=.8)
        for i, (x, y, zz) in enumerate(((0, 0, 0), (.13, 0, 0), (.065, .113, 0), (.065, .04, .105))):
            ball(k, (.85 + x, .55 + y, .066 + zz), .065, ir, 16)
    elif n == 1:
        for s in (-1, 1):
            with k.at(tx, s * .62, .66, rx=90):
                k.lathe(fillet([(.555, -.035), (.655, -.035), (.655, .035), (.555, .035), (.555, -.035)], .006), oak, 40), k.lathe([(.655, -.037), (.668, -.037), (.668, .037), (.655, .037)], ir, 40), k.lathe(fillet([(0, -.12), (.055, -.11), (.10, -.05), (.10, .05), (.055, .11), (0, .12)], .01), oak, 18)
                for i in range(12):
                    a = i / 12 * TAU
                    k.beam((.09 * math.cos(a), .09 * math.sin(a), 0), (.57 * math.cos(a), .57 * math.sin(a), 0), .045, .038, oak, (0, 0, 1), .004)
            k.beam((tx - .25, s * .17, .82), (1.55, s * .07, .16), .20, .07, oak, (0, 1, 0), .008)
        k.box((tx, 0, .66), (.12, 1.20, .12), oak, .01, grain=1), k.box((1.62, 0, .13), (.30, .20, .18), oak, .02), ring(k, (1.86, 0, .16), .075, .014, ir, 18)
        k.tube([(.62, 0, .50), (.60, 0, .80)], .022, ir, 10)
    else:
        for x in (.35, -.85):
            k.box((x, 0, .16), (.42, .80, .32), STONE, .02), k.box((x, 0, .42), (.34, .56, .22), STONE, .02)
            for s in (-1, 1):
                k.box((x, s * .19, .59), (.30, .14, .16), STONE, .02)
        k.box((.35, -.405, .20), (.26, .012, .16), BRONZE, .004)


@kind("anchor", 4, {}, "ornament", scale=(1, 1), budget=7000)
def anchor(k):
    """anchors on the quays: one of the old kind that leans on its stock, a stockless one lying, a small one on a stone with a plate, one with its chain"""
    n = k.n
    ir = Mat("rust", "#4a3e36", .85, wear=.35, dirt=.5) if n in (0, 3) else Mat("paint", ["#1f2124", "#1f2124", "#e0ddd2", ""][n], .5, wear=.45, dirt=.5)

    def admiralty(S=1.0, stock=True):
        """standing upright in the plane x-z, its crown at the origin"""
        H, R = 2.1 * S, .82 * S
        k.tube([(0, 0, .02 * S), (0, 0, H)], [.085 * S, .055 * S], ir, 12)
        a = np.radians(np.linspace(-62, 62, 21))
        k.tube(np.column_stack([R * np.sin(a), 0 * a, R - R * np.cos(a)]), np.interp(np.abs(a), [0, 1.1], [.095, .045]) * S, ir, 12, simplify=False)
        for s in (-1, 1):                                                                 # flukes
            t = math.radians(56) * s
            p = np.array([R * math.sin(t), 0, R - R * math.cos(t)])
            with k.at(*p, ry=-math.degrees(t) + 90 * s):
                k.prism(np.array([(0, -.15), (.26, -.03), (.32, 0), (.26, .03), (0, .15)]) * S, -.018 * S, .018 * S, ir, .006)
            k.lathe([(.05 * S, 0), (0, .16 * S)], ir, 9, c=tuple(np.array([R * math.sin(math.radians(62) * s), 0, R - R * math.cos(math.radians(62))])))
        ring_ = [(.13 * S * math.cos(b), 0, H + .06 * S + .13 * S * math.sin(b)) for b in np.linspace(0, TAU, 26)[:-1]]
        k.tube(ring_, .022 * S, ir, 8, closed=True)
        if stock:
            k.tube([(0, -.95 * S, H - .16 * S), (0, 0, H - .16 * S), (0, .95 * S, H - .16 * S)], [.03 * S, .055 * S, .03 * S], ir, 11, simplify=False)
            for s in (-1, 1):
                ball(k, (0, s * .97 * S, H - .16 * S), .055 * S, ir, 12)

    def chain(P, r=.022, L=.17):
        P = spline(np.asarray(P, float), 14)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        for i, s in enumerate(np.arange(L * .5, d[-1], L * .74)):
            p = np.array([np.interp(s, d, P[:, j]) for j in range(3)])
            q = np.array([np.interp(min(s + .02, d[-1]), d, P[:, j]) for j in range(3)])
            rz = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
            with k.at(*p, rz=rz, ry=-math.degrees(math.asin(np.clip((q - p)[2] / max(1e-6, np.linalg.norm(q - p)), -1, 1)))):
                with k.at(rx=80 if i % 2 else 12):
                    o = rrect(L, L * .62, L * .30, 4)
                    k.tube(np.column_stack([o, 0 * o[:, 0]]), r, ir, 7 if not k.lod else 4, closed=True)
    if n in (0, 3):
        with k.at(0, 0, .10, rx=-58 if n == 0 else -64, rz=0):
            admiralty(1.0 if n == 0 else .82)
        if n == 3:
            chain([(0, 1.75, .85), (.35, 1.95, .35), (.75, 1.6, .04), (.95, .9, .04), (.55, .35, .04), (1.05, -.1, .04)])
    elif n == 1:
        with k.at(0, 0, .19):
            k.box((-.35, 0, 0), (1.7, .20, .17), ir, .03, taper=1.0), k.box((.62, 0, 0), (.36, .95, .30), ir, .05)
            for s in (-1, 1):
                with k.at(.62, s * .40, .02, ry=16):
                    k.loft([np.array([(.10, -.10, -.09), (.10, .10, -.09), (.10, .10, .09), (.10, -.10, .09)]), np.array([(-.35, -.11, -.06), (-.35, .11, -.06), (-.35, .11, .06), (-.35, -.11, .06)]), np.array([(-.78, -.03, -.02), (-.78, .03, -.02), (-.78, .03, .02), (-.78, -.03, .02)])], ir, sharp=30)
            o = [(-1.26 + .13 * math.cos(b), .13 * math.sin(b), 0) for b in np.linspace(0, TAU, 24)[:-1]]
            k.tube(o, .028, ir, 9, closed=True)
        for x in (-.9, .55):
            k.box((x, 0, .045), (.14, 1.1, .09), PINE.but(tint=PINE.tint * .6), .008, grain=1)
    else:
        k.box((0, 0, .22), (1.0, .55, .44), STONE, .03), k.box((0, 0, .03), (1.15, .70, .06), STONE, .012)
        with k.at(0, 0, .46):
            admiralty(.62)
        k.box((0, -.280, .26), (.44, .012, .22), BRONZE, .004)
        words(k, "TO THOSE WHO", "ArchivoBlack", .032, "#c8b88a", 0, -.288, .295, .36, deep=.0008), words(k, "WENT DOWN TO THE SEA", "ArchivoBlack", .026, "#c8b88a", 0, -.288, .245, .38, deep=.0008), words(k, "1906", "ArchivoBlack", .026, "#c8b88a", 0, -.288, .20, .10, deep=.0008)


@kind("gravestone", 27, {}, "ornament", scale=(.9, 1.12), budget=2600)
def gravestone(k):
    """stones of an old churchyard, names nobody bore: round heads, a cross, an obelisk, a small lying one, a gothic one, a broken one on the ground, a slab with a kerb of stone, wood"""
    n, who = k.n % 9, k.n // 9      # nine sorts, each for three people
    m = k.each([MARBLE, STONE, MARBLE.but(tint=lin("#b8b4a6")), STONE.but(tint=lin("#83807a")), MARBLE, MARBLE.but(tint=lin("#a8a090")), MARBLE.but(tint=lin("#aaa698")), STONE, Mat("wood_grey", "#8a8070", .95, wear=.5, dirt=.6)])
    names = [("JOHN DERWENT", "1822 - 1859"), ("MARIA L. SOTOVAL", "1831 - 1866"), ("HANNAH", "1851 - 1853"), ("T. O'BRANNIG", "1819 - 1871"), ("ELLEN KIRKHAUGH", "1840 - 1862"), ("P. J. LAMOREUX", "1815 - 1858"), ("CHARLES VENN", "1829 - 1856"), ("JOSEFA ARMENDARO", "1808 - 1849"), ("UNKNOWN", ""),
             ("PATRICK DUNLEAVITT", "1826 - 1855"), ("CATHERINE HOLLOWEN", "1799 - 1861"), ("LITTLE ROSE", "1856 - 1857"), ("CAPT. A. MARCHETTO", "1804 - 1868"), ("IGNACIO BELTRANO", "1788 - 1846"), ("SARAH ANN PELLOW", "1833 - 1854"), ("M. FITZGARRON", "1820 - 1857"), ("LOUISE DELACROY", "1812 - 1853"), ("J. M.", ""),
             ("BRIDGET O'SHANNON", "1837 - 1859"), ("SAMUEL T. WICKERS", "1810 - 1858"), ("WILLIE", "1849 - 1852"), ("THE FAMILY GARRISOL", "1847 - 1870"), ("TOMAS DE LA VEGUA", "1795 - 1851"), ("ANNIE CORRIGAM", "1843 - 1862"), ("H. STROMBERK", "1824 - 1860"), ("MANUEL QUINTERRA", "1801 - 1855"), ("AT REST", "")][k.n]
    ink = "#4f4b42"

    def head(W, H, T, prof, z=0.0):
        with k.at(0, T / 2, z, rx=90):
            k.prism(np.array(prof) * [W, H], 0, T, m, .008)
    dome = [(-.5, 0), (.5, 0), (.5, .78), *[(.5 * math.cos(a), .78 + .22 * math.sin(a)) for a in np.linspace(.15, math.pi - .15, 13)], (-.5, .78)]

    def text(y, z, s=1.0, w=.4):
        words(k, "SACRED TO THE MEMORY OF", "ArchivoBlack", .016 * s, ink, 0, y, z + .10 * s, w * .8, deep=.0004), words(k, names[0], "ArchivoBlack", .034 * s, ink, 0, y, z + .03 * s, w, deep=.0004), words(k, names[1], "ArchivoBlack", .024 * s, ink, 0, y, z - .04 * s, w * .7, deep=.0004)
        for i in range(3):
            k.box((0, y, z - .10 * s - .035 * i * s), (w * (.8 - .15 * i), .0008, .006), Mat("paint", ink, .8, wear=.3, dirt=.3), 0)
    lean = k.u(-3.5, 3.5) * (1 + .6 * who) if n not in (3, 6, 7) else 0
    with k.at(0, 0, -.02, rx=lean, ry=k.u(-2.5, 2.5) if n not in (3, 6, 7) else 0):
        if n == 0:
            head(.52, 1.05, .07, dome), text(-.0355, .66)
        elif n == 1:                                                                       # shoulders
            head(.60, 1.20, .08, [(-.5, 0), (.5, 0), (.5, .74), (.40, .77), (.36, .80), *[(.36 * math.cos(a), .80 + .20 * math.sin(a)) for a in np.linspace(.1, math.pi - .1, 11)], (-.36, .80), (-.40, .77), (-.5, .74)]), text(-.0405, .70, 1.1, .46)
            k.box((0, 0, .06), (.78, .24, .12), m, .012)
        elif n == 2:                                                                       # a child's, with a lamb
            k.box((0, 0, .06), (.42, .26, .12), m, .012), head(.32, .42, .09, dome, .10), words(k, names[0], "ArchivoBlack", .036, ink, 0, -.0455, .30, .22, deep=.0004), words(k, names[1], "ArchivoBlack", .02, ink, 0, -.0455, .24, .2, deep=.0004)
            with k.at(0, 0, .52, rz=90):
                flesh(k, [((-.07, 0, .045), (.07, 0, .045), .042, .046), ((-.08, 0, .06), (-.115, 0, .085), .028, .024), ((-.05, .03, .015), (-.10, .035, .012), .016, .014), ((.06, .03, .015), (.02, .045, .012), .016, .014)], m, lambda V: np.tile(m.tint, (len(V), 1)), cell=.011, melt=.02)
        elif n == 3:
            for a, z, h in ((.62, 0, .16), (.50, .16, .14), (.40, .30, .34)):
                k.box((0, 0, z + h / 2), (a, a, h), m, .012)
            q = lambda a: np.array([(-a, -a), (a, -a), (a, a), (-a, a)])  # noqa: E731
            k.loft([np.column_stack([q(a), np.full(4, z)]) for a, z in ((.145, .64), (.10, 1.85), (.0, 2.02))], m, (True, False), sharp=20), text(-.2005, .50, .8, .32)
        elif n == 4:                                                                       # a cross on steps
            for a, z in ((.60, 0), (.44, .13)):
                k.box((0, 0, z + .065), (a, a * .8, .13), m, .012)
            k.box((0, 0, .85), (.13, .10, 1.20), m, .012), k.box((0, 0, 1.12), (.62, .10, .13), m, .012)
            words(k, names[0], "ArchivoBlack", .030, ink, 0, -.177, .20, .36, deep=.0004), words(k, names[1], "ArchivoBlack", .022, ink, 0, -.177, .155, .24, deep=.0004)
        elif n == 5:                                                                       # gothic
            arc = [(.5 - 1.0 * (1 - math.cos(a)), .62 + .44 * math.sin(a) / math.sin(math.pi / 3)) for a in np.linspace(0, math.pi / 3, 8)]
            head(.50, 1.05, .08, [(-.5, 0), (.5, 0), *arc, *[(-x, y) for x, y in arc[::-1][1:]]]), text(-.0405, .55, .95, .40)
        elif n == 6:                                                                       # broken: the foot stands, the head lies before it
            head(.54, .38, .08, [(-.5, 0), (.5, 0), (.5, .78), (.2, .92), (-.05, .70), (-.3, 1.0), (-.5, .86)])
            with k.at(.06, -.16, .045, rx=-2, rz=189):
                k.prism(np.array([(-.5, 0), (-.3, .12), (-.05, -.16), (.2, .04), (.5, -.08), (.5, .52), *[(.5 * math.cos(a), .52 + .22 * math.sin(a)) for a in np.linspace(.15, math.pi - .15, 11)], (-.5, .52)]) * [.54, 1.0], -.04, .04, m, .008)
        elif n == 7:
            for s in (-1, 1):
                k.box((s * .42, -.15, .09), (.10, 1.9, .18), m, .012), k.box((0, -.15 + s * .95, .09), (.94, .10, .18), m, .012)
            k.box((0, -.15, .10), (.76, 1.82, .02), Mat("soil", "#7a7058", 1, wear=0, dirt=0, cut=False), .004, (6, 12, 1))
            with k.at(0, .82, .16):
                head(.56, .72, .09, dome), text(-.0455, .46, .95, .42)
        else:
            k.box((0, 0, .48), (.10, .035, .98), m, .004, grain=2), k.box((0, -.02, .72), (.52, .025, .10), m, .004, grain=0), words(k, names[0], "ArchivoBlack", .045, "#3a362e", 0, -.0335, .72, .05 * len(names[0]), deep=.0004)
    for i in range(9 if not k.lod else 0):                                                 # grass at its foot
        blade(k, (k.u(-.30, .30), k.u(-.10, .06), 0), k.u(0, 360), k.u(8, 40), k.u(.08, .20), .006, Mat("blade", k.pick("#6f7f42 #8a8a52 #5f7038"), .6, wear=0, dirt=.1), 0, .4, .1, 3)


@kind("mission_bell", 1, {}, "ornament", scale=(1, 1), budget=5000)
def mission_bell(k):
    """a bell of iron on a crook of pipe beside the old road of the missions, 3.4 m"""
    m = Mat("paint", "#4a5a4e", .55, .3, wear=.3, dirt=.45)
    k.lathe(fillet([(0, 0), (.30, 0), (.30, .10), (0, .11)], .02), STONE, 28), k.lathe(fillet([(0, .10), (.09, .10), (.075, .22), (0, .23)], .01), m, 18)
    k.tube(spline([(0, 0, .12), (0, 0, 1.6), (0, 0, 2.75), (.06, 0, 3.10), (.30, 0, 3.30), (.56, 0, 3.18), (.62, 0, 2.98)], 8), .034, m, 12, simplify=False)
    k.tube(spline([(0, 0, 2.55), (.14, 0, 2.72), (.20, 0, 2.95), (.12, 0, 3.10), (.05, 0, 3.02)], 6), .014, m, 8)
    k.lathe([(.022, 3.0), (.03, 2.95), (.02, 2.90), (.055, 2.885), (.10, 2.86), (.125, 2.78), (.135, 2.66), (.155, 2.57), (.20, 2.51), (.205, 2.49), (.19, 2.49), (.14, 2.55), (.11, 2.70), (0, 2.80)], BRONZE, 34, c=(.62, 0, 0), sharp=60)
    ball(k, (.62, 0, 2.52), .032, m, 12), k.tube([(.62, 0, 2.75), (.62, 0, 2.54)], .009, m, 6)
    with k.at(.0, -.040, 1.75):
        k.box((0, 0, 0), (.46, .014, .20), Mat("paint", "#e4dfcc", .5, wear=.3, dirt=.4), .004), words(k, "THE KING'S ROAD", "ArchivoBlack", .04, "#2a2a22", 0, -.008, .035, .40), words(k, "TO THE MISSIONS  1769", "ArchivoBlack", .024, "#2a2a22", 0, -.008, -.035, .36)


# ------------------------------------------------------------------ ponds and lawns
@kind("ducks", 5, {}, "bird", scale=(.95, 1.05), budget=11000, coarse=1300)
def ducks(k):
    """mallards on the water, the lowest point 6 cm under it: a pair, a drake, a duck with her young, coots, three together"""
    n = k.n
    who = k.each([[(0, 0, 20, "drake"), (.55, .30, 50, "duck")], [(0, 0, 0, "drake")], [(0, 0, 200, "duck"), *[(.34 + .15 * i, .10 + .09 * ((i * 7) % 3), 195 + 11 * (i % 3), "young") for i in range(5)]], [(0, 0, 90, "coot"), (.5, -.35, 130, "coot"), (-.3, -.6, 60, "coot")], [(0, 0, 310, "drake"), (.6, .2, 290, "duck"), (.15, .65, 330, "drake")]])
    for j, (x, y, rz, w) in enumerate(who):
        H = {"drake": .50, "duck": .47, "coot": .36, "young": .17}[w]
        cb, br, hd_c, tail, bill = map(lin, {"drake": ("#a6a49c", "#4a2c1e", "#16402c", "#e6e2d8", "#c8b03a"), "duck": ("#8a6a48", "#94744e", "#8a7250", "#a89272", "#b87a3a"), "coot": ("#2c2e32", "#2c2e32", "#17181a", "#26282a", "#e8e4d8"), "young": ("#8a7238", "#d0b45a", "#8a6a34", "#6a5228", "#4a4038")}[w])
        with k.at(x, y, 0, rz=rz):
            J, add = body(k, H)
            add((.22, .17), (-.18, .17), .155, .165), add((-.18, .17), (-.50, .25), .14, .035)
            N = spline([(.27, .24, 0), (.36, .38, 0), (.33, .52, 0), (.36, .60, 0)] if w != "young" else [(.20, .24, 0), (.27, .34, 0), (.27, .42, 0), (.29, .46, 0)], 4)
            neck(add, N, np.interp(np.linspace(0, 1, len(N)), [0, .3, .7, 1], [.105, .072, .056, .062]))
            hd = N[-1]
            add((hd[0], hd[1]), (hd[0] + .055, hd[1] - .012), .068 if w != "young" else .085, .046)

            def coat(V, H=H, j=j, w=w, cb=cb, br=br, hd_c=hd_c, tail=tail):
                f, u, e = -V[:, 1] / H, V[:, 2] / H, np.abs(V[:, 0]) / H
                sp = vnoise(V * [1, .45, 1], .012 * (H / .5), n + j, 2)[:, None]
                q = cb * ((.55 + .95 * sp) if w in ("duck", "young") else (.88 + .24 * sp))
                a = np.clip((f - .10) * 9, 0, 1)[:, None]
                q = q * (1 - a) + br * (.8 + .4 * sp) * a
                q = np.where((f < -.36)[:, None], tail if w != "drake" else np.where((u > .27)[:, None], lin("#1c1c1b"), tail), q)
                up = np.clip((u - .37) * 60, 0, 1)[:, None] * (f > .18)[:, None]
                if w == "drake":
                    q = np.where(((u > .335) & (u < .375) & (f > .18))[:, None], lin("#e8e5dc"), q)
                q = q * (1 - up) + hd_c * (.85 + .3 * sp) * up
                if w == "duck":
                    q = np.where(((np.abs(u - hd[1] - .008) < .012) & (f > .30) & (e > .02))[:, None], lin("#3a2a1c"), q)
                return q
            flesh(k, J, FEATHER, coat, cell=.0135 if w != "young" else .008, melt=.014, seed=n * 5 + j)
            for s in (-1, 1):
                cw = lin({"drake": "#8a8478", "duck": "#6f5438", "coot": "#26282c", "young": "#7a6230"}[w])

                def wing(u, v, s=s, H=H):
                    return np.column_stack([s * (.122 + .050 * np.sin(np.clip(v * 1.2, 0, 1) * math.pi) * (1 - .35 * u ** 2) - .075 * v) * H, -(.15 - .60 * v) * H, (.315 - .02 * v - u * .15 * (1 - .75 * v)) * H + .002 * np.sin(u * 30)])
                k.grid(wing, 6, 9, FEATHER, thick=.006 * H / .5, tint=lambda u, v, cw=cw, w=w: np.where(((v > .52) & (v < .70) & (u > .45) & (w in ("drake", "duck")))[:, None], lin("#2a4a9a"), cw * (.6 + .5 * (np.sin(v * 40 + u * 6) > -.1) - .2 * v)[:, None]))
                ball(k, P3(hd[0] + .035, hd[1] + .018, s * .050) * H, .0125 * H, EYE, 7)
            o = P3(hd[0] + .085, hd[1] - .018) * H
            if w == "coot":
                k.tube([o, o + P3(.09, -.02) * H], [.026 * H, .008 * H], Mat("plastic", "#e8e4d8", .4, wear=0, dirt=.1), 8), ball(k, P3(hd[0] + .085, hd[1] + .02) * H, .02 * H, Mat("plastic", "#e8e4d8", .4, wear=0, dirt=.1), 8)
            else:                                                                          # a flat bill
                k.box(tuple(o + P3(.055, -.015) * H), (.050 * H, .13 * H, .020 * H), Mat("plastic", "#ffffff", .4, wear=0, dirt=.05), .008 * H, tint=bill)


@kind("cattails", 4, {}, "greens", scale=(.85, 1.2), budget=7000, coarse=900, grown=True)
def cattails(k):
    """rushes at the edge of water: with their brown heads, tules without, a thin stand, an old one half broken"""
    n = k.n
    m = [Mat("blade", c, .55, wear=0, dirt=.05, var=.12, dust=.1) for c in k.each([("#5f7a3a", "#74884a", "#8a8a52"), ("#4f7044", "#5f7f4c", "#6f8a52"), ("#6a8040", "#7a8a4a", "#a0945a"), ("#a8965e", "#8a7a48", "#6f7f42")])]
    N = k.each([64, 95, 34, 58])
    R = k.each([.42, .45, .40, .46])
    for i in range([N, N // 4, N // 7][k.lod]):
        a, r = k.u(0, TAU), R * math.sqrt(k.u(0, 1))
        p = (r * math.cos(a), r * .8 * math.sin(a), 0)
        L = k.u(1.0, 1.9) * (1 if n != 1 else 1.05)
        if n == 1:                                                                         # round stems with a tuft
            q = np.array(p) + [k.u(-.22, .22), k.u(-.22, .22), L]
            k.tube(spline([p, (np.array(p) + q) / 2 + [0, 0, .04], q], 3), [.007, .0065, .006, .005, .004, .003, .002][:len(spline([p, q, q], 3))], m[i % 3], 4 if not k.lod else 3)
            if i % 2 == 0:
                for j in range(3):
                    k.tube([q, q + [k.u(-.05, .05), k.u(-.05, .05), k.u(-.03, .03)]], .004, Mat("fleece", "#7a5a34", .95, wear=0, dirt=0), 3)
            continue
        blade(k, p, k.u(0, 360), k.u(1, 13) if n != 3 or i % 3 else k.u(30, 65), L, [.014, .034, .055][k.lod], m[i % 3], k.u(-60, 60), k.u(.05, .35) + (.5 if n == 3 and i % 4 == 0 else 0), .1, 6 if k.lod < 2 else 4, (.8, .4))
    for i in range({0: 9, 1: 0, 2: 5, 3: 7}[n]):
        a, r = k.u(0, TAU), R * .8 * math.sqrt(k.u(0, 1))
        x, y, h = r * math.cos(a), r * .8 * math.sin(a), k.u(1.35, 1.9)
        dx, dy = k.u(-.10, .10), k.u(-.10, .10)
        k.tube([(x, y, 0), (x + dx, y + dy, h)], [.006, .004], m[0], 5), k.tube([(x + dx * .92, y + dy * .92, h * .90), (x + dx, y + dy, h - .02)], .014, Mat("fleece", "#5c3a22" if n != 3 else "#8a7452", .95, wear=0, dirt=0), 9), k.tube([(x + dx, y + dy, h - .02), (x + dx * 1.04, y + dy * 1.04, h + .13)], [.004, .002], m[2], 4)


@kind("lily_pads", 4, {}, "greens", scale=(.9, 1.15), budget=6500, coarse=700)
def lily_pads(k):
    """water lilies on a pond: a dense group, one with flowers, a loose one, small round leaves"""
    n = k.n
    g = np.random.default_rng(n + 61)
    P = []
    R, m, r0, r1 = k.each([(.95, 34, .09, .16), (.85, 26, .09, .15), (1.0, 17, .08, .15), (.7, 60, .025, .05)])
    for i in range(m * 12):
        a, r, s = g.uniform(0, TAU), R * math.sqrt(g.uniform(0, 1)), g.uniform(r0, r1)
        x, y = r * math.cos(a), r * .8 * math.sin(a)
        if all(math.hypot(x - q[0], y - q[1]) > (s + q[2]) * .86 for q in P):
            P.append((x, y, s))
        if len(P) == m:
            break
    for i, (x, y, s) in enumerate(P):
        _pad(k, x, y, .001 + .0009 * (i % 7), s, g.uniform(0, 360), n == 1 and i % 4 == 0 or n == 0 and i == 3, ["#4f7a3a", "#5a7f3a", "#7a6a3a" if i % 4 == 0 else "#4f7040", "#6f8f42"][n])


@kind("gopher_mounds", 5, {}, "wild", scale=(.85, 1.2), budget=2600, coarse=300, grown=True)
def gopher_mounds(k):
    """fresh soil that gophers have pushed up through a lawn: fans with a plug, two or three together, dry ones and wet ones"""
    n = k.n
    g = np.random.default_rng(n + 71)
    c = k.each(["#6a5238", "#7a6244", "#574430", "#8a7454", "#6a5238"])
    m = Mat("soil", c, 1, wear=0, dirt=0, cut=False)
    for j, (x, y, r, h) in enumerate(k.each([[(0, 0, .24, .10)], [(-.20, 0, .22, .10), (.24, .10, .17, .07)], [(0, 0, .28, .12), (.42, -.12, .18, .08), (-.36, .22, .15, .06)], [(0, 0, .20, .07)], [(-.25, .05, .20, .09), (.12, -.10, .24, .11), (.45, .18, .14, .06)]])):
        heap(k, (x, y, 0), r, h, m, 7 * n + j, .85, (26, 7))
        for i in range(34 if not k.lod else 5):                                            # crumbs
            a, q, s = g.uniform(0, TAU), r * g.uniform(.3, 1.25), g.uniform(.006, .020)
            z = max(0, h * (1 - (q / r) ** 1.6)) if q < r else 0
            with k.at(x + q * math.cos(a), y + q * .85 * math.sin(a), z + s * .2, rx=g.uniform(0, 90), rz=g.uniform(0, 90)):
                k.box((0, 0, 0), (s * 1.3, s, s * .8), m.but(tint=m.tint * g.uniform(.8, 1.25)), s * .2)


# ------------------------------------------------------------------ the mouths of garages, on the wall
@kind("exit_warning", 6, {}, "wall", scale=(1, 1), budget=3000, mount=(2.45, 2.9), lit=True)
def exit_warning(k):
    """beside a garage door: an amber lamp in its cage with a sign, a round mirror, a sign alone, a bell with a red lamp, a box with two lights, a horn"""
    n = k.n
    y = Mat("paint", "#e0a81c", .45, wear=.3, dirt=.4)
    dk = Mat("paint", "#26282a", .5, wear=.3, dirt=.4)

    def lamp_(x, z, c, r=.055, on=True):
        with k.at(x, 0, z, rx=90):
            k.lathe(fillet([(0, 0), (r * 1.2, 0), (r * 1.2, .035), (0, .035)], .006), dk, 20), k.lathe([(r, .035), (r, .07), (r * .8, .105), (r * .4, .125), (0, .13)], Mat("ceramic", c, .15, wear=0, dirt=.15, glow=on), 20, sharp=80)
            for i in range(5):
                a = i / 5 * TAU
                k.tube(spline([(r * 1.12 * math.cos(a), r * 1.12 * math.sin(a), .035), (r * 1.12 * math.cos(a), r * 1.12 * math.sin(a), .09), (r * .5 * math.cos(a), r * .5 * math.sin(a), .142), (0, 0, .150)], 4), .003, STEEL, 5)

    def sign(z, w, h, lines, bg="#e0a81c", fg="#1b1b1b"):
        k.box((0, -.006, z), (w, .010, h), Mat("paint", bg, .45, wear=.3, dirt=.4), .003)
        for i, (t, s) in enumerate(lines):
            words(k, t, "ArchivoBlack", s, fg, 0, -.0115, z + h * (.5 - (i + .5) / len(lines)) * .84, w * .86)
        for x in (-1, 1):
            for q in (-1, 1):
                k.lathe([(0, 0), (.005, 0), (0, .003)], STEEL, 6, c=(x * (w / 2 - .015), -.013, z + q * (h / 2 - .015)), detail=True)
    if n == 0:
        lamp_(0, .19, "#e0781a"), sign(-.02, .42, .22, (("CAUTION", .055), ("CAR EXITING", .042)))
    elif n == 1:                                                                           # a mirror on an arm
        k.tube(fillet([(0, 0, -.05), (0, -.16, -.05), (0, -.22, .02)], .04), .014, GALV, 8), k.box((0, -.005, -.05), (.10, .01, .14), GALV, .003)
        with k.at(.02, -.24, .06, rx=66, rz=18):
            k.lathe([(0, .055), (.12, .045), (.22, .012), (.27, -.012)], Mat("steel", "#aab6bc", .03, wear=0, dirt=.05), 34, sharp=180), k.lathe(fillet([(.262, -.02), (.295, -.02), (.295, .012), (.268, .016)], .005), Mat("plastic", "#d8581c", .5, wear=.3, dirt=.4), 34), k.lathe([(0, -.05), (.20, -.04), (.27, -.018)], dk, 26)
    elif n == 2:
        sign(0, .46, .34, (("LOOK", .075), ("BOTH WAYS", .050), ("DRIVEWAY", .050)), "#e6e2d6", "#a8261e")
    elif n == 3:
        lamp_(.0, .16, "#c8281e", .045)
        with k.at(0, 0, -.02, rx=90):
            k.lathe([(0, .03), (.03, .06), (.095, .05), (.115, .015), (.115, .008)], Mat("paint", "#a8261e", .35, wear=.35, dirt=.4), 28), k.lathe([(0, 0), (.05, 0), (.05, .03), (0, .03)], dk, 14)
        k.box((0, -.03, -.17), (.09, .06, .08), dk, .006), k.tube([(0, -.03, -.21), (0, -.03, -.42)], .008, GALV, 6)
    elif n == 4:
        k.box((0, -.055, .02), (.18, .11, .40), y, .012)
        for z, c in ((.11, "#c8281e"), (-.07, "#2f9a4a")):
            with k.at(0, -.110, z, rx=90):
                k.lathe([(.064, 0), (.05, .012), (0, .02)], Mat("ceramic", c, .15, wear=0, dirt=.15, glow=c == "#c8281e"), 20)
            k.grid(lambda u, v, z=z: np.column_stack([.074 * np.cos(u * math.pi), -.110 - .10 * v * (.55 + .45 * np.sin(u * math.pi)), z + .074 * np.sin(u * math.pi)]), 12, 1, dk, thick=.003)
        words(k, "GARAGE", "ArchivoBlack", .03, "#1b1b1b", 0, -.1115, .195, .15)
    else:
        with k.at(0, -.02, .02, rx=90):
            k.lathe([(.04, 0), (.045, .09), (.055, .12), (.085, .16), (.13, .185), (.135, .185), (.09, .15), (.04, .11), (0, .10)], Mat("paint", "#8a8f92", .4, wear=.3, dirt=.45), 26)
        k.box((0, -.02, .02), (.12, .04, .12), dk, .006), lamp_(0, .20, "#e0781a", .045), sign(-.25, .36, .16, (("SOUND HORN", .045), ("WHEN LEAVING", .034)))
