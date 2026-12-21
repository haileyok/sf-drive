"""Things on wheels that stay where they are: food trucks with their hatch open, cars under a cover, trailers for loads, boats and nights out."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, fillet, kind, lin, rrect, spline, vnoise
from itemparts import lump
from recipes_goods import words
from recipes_scrub import cards
from recipes_ship import deck, hull
from recipes_street import netting
from recipes_works import CHROME, GALV, GLASS, STEEL, TYRE, lamp, road_wheel, side_words

BLACK = Mat("paint", "#1c1d1f", .5, .1, wear=.4, dirt=.5)
ALU = Mat("galv", "#b9bcbd", .38, wear=.2, dirt=.35)
WARM = Mat("ceramic", "#ffe2ae", .3, wear=0, dirt=0, glow=True)


def arch(x, z, r, n=9):
    a = np.linspace(math.pi, 0, n)
    return [(x + r * math.cos(b), z + r * math.sin(b)) for b in a]


# ------------------------------------------------------------------ food
TRUCKS = [  # name, what, font, body, lower band, letters, menu
    ("La Gaviota", "TACOS - BURRITOS - ELOTES", "Lobster", "#e8e6de", "#2f7a48", "#b3261e", ["al pastor 4", "carnitas 4", "pescado 5", "elote 6", "horchata 3"]),
    ("MOON BUN", "steamed & fried", "Righteous", "#2f8a86", "#1f5f62", "#f4e6c4", ["pork bun 5", "tofu bun 5", "duck bun 7", "lotus chips 4", "plum soda 3"]),
    ("SMOKE & PINE", "slow barbecue", "Rye", "#26272a", "#15161a", "#e0b468", ["brisket 14", "half rack 16", "jackfruit 12", "slaw 4", "corn bread 3"]),
    ("Dulce y Sal", "CHURROS - ICE CREAM", "Pacifico", "#eda0ae", "#d8687e", "#fff4e4", ["churro 4", "filled churro 6", "two scoops 6", "salted corn 5", "lime ice 4"]),
    ("MASALA MILE", "curries over rice", "Bungee", "#e08426", "#a8321f", "#fff1d2", ["chickpea 11", "butter chicken 13", "paneer 12", "samosa 4", "mango lassi 5"]),
    ("Groundswell", "COFFEE FROM A SMALL ROASTER", "Shrikhand", "#a9b79c", "#e6dfca", "#2f4236", ["drip 3", "cortado 4", "oat latte 6", "cold brew 5", "banana bread 4"]),
    ("DAILY LUNCH", "SANDWICHES - SOUP - PIE", "Limelight", "#bfc3c4", "#8a9092", "#1f3f6a", ["club 9", "tuna melt 9", "soup 6", "pie 5", "coffee 2"]),
    ("LITTLE FISH", "fish & chips, mostly", "Chango", "#3a6fa8", "#e8e4d8", "#f2efe4", ["cod & chips 14", "prawns 15", "chowder 9", "chips 5", "lemonade 4"]),
]


@kind("food_truck", 8, {}, "food trucks", scale=(1, 1), budget=16000, coarse=1500, lit=True)
def food_truck(k):
    """an old step van with a kitchen in it, along x, its nose at +x; the hatch is on the front (-y), the side of the kerb"""
    said = []
    with k.mirror():      # drawn with the nose at -x
        _truck(k, lambda *a, rz=0, **kw: said.append((rz, a, kw)))
    for rz, (text, font, size, c, x, *a), kw in said:
        with k.at(rz=rz):
            words(k, text, font, size, c, -x, *a, **kw)


def _truck(k, say):
    name, what, font, body, low, ink, menu = TRUCKS[k.n]
    metal = k.n == 6
    m = Mat("paint" if not metal else "galv", body, .35, .05 if not metal else None, wear=.25, dirt=.4, fade=.08)
    band = Mat("paint", low, .4, .05, wear=.3, dirt=.5)
    dk = Mat("paint", "#1d1e20", .6, .2, wear=.4, dirt=.7)
    W, top, bot, xf, xr, R = 1.14, 2.98, .46, -2.30, 1.95, .50
    a0, a1, z0, z1 = -.95, 1.35, 1.52, 2.34                                           # the hatch
    low_edge = [(-1.62, bot)] + arch(xr, bot, R)
    wall = low_edge + [(3.40, bot), (3.40, top - .14), (3.26, top), (-1.62, top)]
    hole = [(a0, z0), (a1, z0), (a1, z1), (a0, z1)]
    with k.at(rx=90):
        k.prism(wall, W - .05, W, m, .004, holes=[hole]), k.prism(wall, -W, -W + .05, m, .004)
        nose = [(-3.46, bot + .04)] + arch(xf, bot, R) + [(-1.60, bot), (-1.60, top)] + [tuple(q) for q in fillet([(-1.70, top), (-2.44, top), (-2.98, 1.70), (-3.36, 1.58), (-3.49, 1.40), (-3.49, bot + .12)], [0, .16, .05, .10, .10, 0], 4)]
        k.prism(nose, -W, W, m, .045)
    k.box((.87, 0, top - .03), (4.94, 2 * W - .04, .05), m, .01), k.box((.87, 0, .82), (4.94, 2 * W - .1, .06), dk, 0), k.box((3.37, 0, (top + bot) / 2 - .02), (.05, 2 * W - .04, top - bot - .1), m, .01)
    k.box((.3, 0, .60), (5.6, 1.5, .20), dk, .01)
    for x in (xf, xr):
        for s in (-1, 1):
            road_wheel(k, (x, s * (W - .16), .39), .39, .24, "#d8d6cc" if k.n != 2 else "#26282a", side=-s, nuts=8, dish=.4)
        k.box((x, 0, .75), (.95, 1.7, .30), Mat("paint", "#0b0b0c", 1, wear=0, dirt=0), 0)
    # lower band
    for s in (0, 180):
        with k.at(rz=s):
            x0, x1 = (-1.75, 1.40) if s == 0 else (-1.40, 1.75)
            k.box(((x0 + x1) / 2, -W - .003, bot + .16), (x1 - x0, .008, .30), band, .002)
            y0, y1 = (2.50, 3.38) if s == 0 else (-3.38, -2.50)
            k.box(((y0 + y1) / 2, -W - .003, bot + .16), (y1 - y0, .008, .30), band, .002)
            k.box((.9 if s == 0 else -.9, -W - .008, bot + .325), (4.9, .014, .028), ALU, .002)
    # the face of the van
    k.beam((-2.985, 0, 1.755), (-2.555, 0, top - .19), 1.94, .02, GLASS, (1, 0, 0), .004), k.beam((-2.985, 0, 1.755), (-2.555, 0, top - .19), .04, .035, m, (1, 0, 0), 0)
    for s in (-1, 1):
        k.beam((-2.75, s * .5 + .22, 2.02), (-2.96, s * .5 - .2, 1.80), .012, .012, BLACK, (1, 0, 0), 0, detail=True)
        with k.at(rz=0 if s < 0 else 180):
            q = np.array([(-2.80, 1.72), (-1.92, 1.72), (-1.92, 2.52), (-2.50, 2.52)]) * ([1, 1] if s < 0 else [-1, 1])
            with k.at(0, -W - .004, 0, rx=90):
                k.prism(q, 0, .006, GLASS, 0)
            x = -1.92 if s < 0 else 1.92
            k.box((x + (.16 if s < 0 else -.16), -W - .012, 1.45), (.16, .02, .03), CHROME, .004, detail=True), k.box((x + (.27 if s < 0 else -.27), -W - .002, 1.6), (.012, .006, 2.1), dk, 0, detail=True)
        with k.at(-3.475, s * .78, 1.12, ry=-90):
            k.lathe(fillet([(0, 0), (.115, 0), (.115, .02), (.095, .03), (0, .036)], .006), CHROME, 20), k.lathe([(.09, .034), (.05, .046), (0, .05)], Mat("ceramic", "#e6e8e4", .1, wear=0, dirt=.2), 18)
        lamp(k, (-3.47, s * .98, 1.12), (.07, .14), "#d8841c", (-1, 0, 0)), lamp(k, (3.405, s * .98, .95), (.10, .22), "#a81c18", (1, 0, 0))
        k.tube([(-2.72, s * (W + .0), 1.80), (-2.80, s * (W + .20), 1.86), (-2.80, s * (W + .20), 2.30), (-2.62, s * W, 2.34)], .012, BLACK, 6), k.box((-2.79, s * (W + .20), 2.09), (.05, .16, .32), BLACK, .012)
    for i in range(5):
        k.box((-3.485, 0, .92 + i * .085), (.015, 1.15, .035), dk if not metal else ALU, .003)
    k.box((-3.56, 0, .60), (.12, 2.15, .17), CHROME if k.n in (5, 6, 7) else BLACK, .02), k.box((3.50, 0, .52), (.20, 2.1, .06), dk, .006), k.box((-3.63, 0, .60), (.006, .32, .16), Mat("paint", "#e6e4da", .4, wear=.1, dirt=.3), 0, detail=True)
    # kitchen
    st = Mat("steel", "#b9bdbf", .3, wear=.15, dirt=.25)
    k.box((.87, W - .30, 1.27), (4.7, .5, .86), st, .008), k.box((.87, W - .075, 2.15), (4.7, .02, .85), st, 0), k.box((.2, W - .33, 2.62), (1.9, .5, .36), st, .02)
    for x, c in ((-.7, "#3a3c3e"), (-.2, "#8a2a22"), (.25, "#c9cbcc"), (.62, "#c9cbcc"), (1.1, "#3a3c3e")):
        k.lathe(fillet([(0, 0), (.13, 0), (.13, .17), (.12, .17), (.115, .02), (0, .02)], .008), Mat("steel" if c != "#8a2a22" else "paint", c, .35, wear=.2, dirt=.3), 14, c=(x, W - .32, 1.70), least=6)
    for i in range(12):
        k.lathe(fillet([(0, 0), (.035, 0), (.035, .11), (.014, .15), (.014, .18), (0, .18)], .005), Mat("plastic", ["#b3261e", "#d8b03a", "#e6e2d6", "#4a6a2f", "#8a4a22"][i % 5], .35, wear=0, dirt=.2), 8, c=(-.8 + i * .17, -W + .17, z0 + .012), detail=True)
    for i in range(6):
        k.box((-.62 + i * .33, W - .12, 2.12 + .0), (.24, .10, .03), st, .003, detail=True), k.box((-.62 + i * .33, W - .13, 2.20), (.20, .12, .13), Mat("paper", ["#e6e0d0", "#c9a878", "#d8d2c4"][i % 3], .8, wear=0, dirt=.2), .006, detail=True)
    k.tube([(-1.2, 0, top - .10), (2.4, 0, top - .10)], .022, WARM, 6), k.tube([(a0 + .1, -W + .12, z1 + .03), (a1 - .1, -W + .12, z1 + .03)], .014, WARM, 5)
    # the hatch, held up by struts, and its shelf
    up = np.array([0, -.94, .24])
    p = np.array([(a0 + a1) / 2, -W - .015, z1 + .04])
    k.beam(p, p + up, a1 - a0 + .06, .035, m, (0, .3, 1), .006)
    k.box((*(p + up)[:2], (p + up)[2] - .02), (a1 - a0 + .08, .02, .10), band, .004)
    for x in (a0 + .05, a1 - .05):
        e, f = np.array([x, -W + .0, z0 + .30]), np.array([x, -W - .62, z1 + .16])
        k.tube([e, e + (f - e) * .55], .014, BLACK, 6), k.tube([e + (f - e) * .5, f], .008, CHROME, 5)
    k.box(((a0 + a1) / 2, -W - .17, z0 - .035), (a1 - a0 + .1, .34, .03), st, .006)
    for x in (a0 + .15, a1 - .15):
        k.beam((x, -W, z0 - .25), (x, -W - .28, z0 - .05), .03, .02, st, detail=True)
    for i in range(9 if not k.lod else 5):      # bulbs along the edge
        x = a0 + (a1 - a0) * (i + .5) / (9 if not k.lod else 5)
        k.lathe([(0, -.055), (.022, -.04), (.026, -.02), (.012, 0), (0, 0)], WARM, 8, c=(x, -W - .93, z1 + .16), least=4)
    k.tube([(a0, -W - .93, z1 + .17), (a1, -W - .93, z1 + .17)], .006, BLACK, 4)
    # letters
    big = min(.42, .30 if len(name) > 10 else .36)
    say(name, font, big, ink, (a0 + a1) / 2 - .05, -W - .002, 1.18, 2.35, deep=.004)
    say(what, "BarlowCondensed-Bold", .085, ink if k.n not in (0, 7) else "#2a2c2e", (a0 + a1) / 2 - .05, -W - .002, .915, 2.0, deep=.004)
    say(name, font, .20, ink, .2, -W - .002, top - .24, 1.7, deep=.004)
    say(name, font, .62, ink, -.7, -W - .002, 1.95, 3.9, deep=.004, rz=180), say(what, "BarlowCondensed-Bold", .15, ink if k.n not in (0, 7) else "#2a2c2e", -.7, -W - .002, 1.42, 3.2, deep=.004, rz=180)
    with k.at(rz=180):
        for i, r in enumerate((.42, .30) if k.n in (1, 3, 5) else ()):
            with k.at(2.0, -W - .003 - i * .003, 2.1, rx=90):
                k.lathe([(r, 0), (r, .004), (0, .004)], band if not i else Mat("paint", ink, .5, wear=.2, dirt=.3), 26, least=10)
    if k.n == 0:
        for s in (0, 180):
            with k.at(rz=s):
                for z, c in ((top - .06, "#2f7a48"), (top - .11, "#b3261e")):
                    k.box((.85 if s == 0 else -.85, -W - .003, z), (4.9, .006, .035), Mat("paint", c, .45, wear=.3, dirt=.4), 0)
    # menu
    k.box((2.42, -W - .015, 1.94), (1.02, .02, .92), Mat("paint", "#1b1d1c" if k.n != 5 else "#e9e4d4", .8, wear=.1, dirt=.2), .004)
    c = "#eeeae0" if k.n != 5 else "#2a3a30"
    say("MENU", font if k.n not in (0, 3, 5) else "BarlowCondensed-Bold", .075, "#e6c35a" if k.n != 5 else "#a8502a", 2.42, -W - .026, 2.31, .6, detail=False, deep=.001)
    for i, t in enumerate(menu):
        a, b = t.rsplit(" ", 1)
        say(a, "CaveatBrush", .062, c, 2.42 + .10, -W - .026, 2.18 - i * .125, .62, detail=True, deep=.001), say(b, "CaveatBrush", .062, "#e6c35a" if k.n != 5 else "#a8502a", 2.02, -W - .026, 2.18 - i * .125, .2, detail=True, deep=.001)
    # behind: gas, generator; on the roof the vent
    for s in (-1, 1):
        k.lathe(fillet([(0, 0), (.15, .0), (.15, .42), (.10, .50), (.05, .52), (.05, .58), (0, .58)], .02), Mat("paint", "#d9d8d0", .45, wear=.4, dirt=.5), 16, c=(3.60, s * .22 - .4, .56), least=8)
    k.box((3.62, .55, .82), (.36, .70, .50), Mat("paint", "#a8261e" if k.n % 2 else "#d8a01c", .5, wear=.3, dirt=.5), .03), k.box((3.62, .55, .82), (.38, .5, .3), dk, .01)
    k.lathe(fillet([(0, 0), (.20, 0), (.20, .16), (.30, .20), (.30, .34), (.10, .42), (0, .42)], .015), ALU, 18, c=(.2, .35, top), least=8), k.box((1.9, .0, top + .10), (.7, .9, .22), Mat("paint", "#d9d8d0", .5, wear=.2, dirt=.5), .03)


# ------------------------------------------------------------------ at home
CARS = [  # outline from the side (x, z), width, wheels at, cloth, looks
    ([(-2.28, .55), (-2.10, .74), (-1.05, .93), (-.30, 1.40), (.10, 1.45), (.75, 1.41), (1.55, 1.05), (2.15, .98), (2.28, .62)], .88, (-1.38, 1.36), "#8f9698"),
    ([(-2.32, .70), (-2.18, .95), (-1.20, 1.10), (-.62, 1.66), (.0, 1.74), (1.50, 1.70), (2.10, 1.45), (2.28, 1.05), (2.32, .70)], .93, (-1.42, 1.42), "#b5a888"),
    ([(-2.02, .52), (-1.85, .74), (-1.35, .90), (-.72, 1.02), (-.30, 1.38), (.15, 1.44), (.70, 1.30), (1.40, .98), (1.85, .72), (2.02, .5)], .80, (-1.20, 1.18), "#3a5f8f"),
    ([(-2.22, .50), (-2.05, .66), (-.95, .84), (-.25, 1.20), (.25, 1.25), (.85, 1.16), (1.70, .92), (2.12, .86), (2.22, .6)], .90, (-1.33, 1.33), "#33363a"),
    ([(-2.34, .62), (-2.15, .90), (-1.10, 1.06), (-.55, 1.62), (.35, 1.68), (.62, 1.60), (.78, 1.14), (2.25, 1.10), (2.36, .7)], .94, (-1.45, 1.50), "#7d8a78"),
]


@kind("car_cover", 6, {"driveway": 5}, "wheels", scale=(1, 1), budget=6500, coarse=700)
def car_cover(k):
    """a car nobody has driven for a while, along x, its nose at -x: 0 a grey one, 1 a tall one, sand-coloured, 2 a small round one, blue, 3 a low one, black, 4 a pickup, green, 5 under a blue tarp with ropes"""
    prof, W, axles, c = CARS[k.n % 5]
    tarp = k.n == 5
    P = np.array(prof)
    hem = .17 if not tarp else .34
    m = Mat("canvas" if not tarp else "film", c if not tarp else "#2f62a8", .8 if not tarp else .45, wear=0, dirt=.5, fade=.25, var=.04, cut=False)
    L = P[-1, 0] - P[0, 0]
    xs = np.concatenate([[P[0, 0] - .025] * 3, np.linspace(P[0, 0], P[-1, 0], 34 if not k.lod else 13), [P[-1, 0] + .025] * 3])
    hs = np.concatenate([[hem, .32, .48], np.interp(np.linspace(P[0, 0], P[-1, 0], 34 if not k.lod else 13), P[:, 0], P[:, 1]), [.52, .34, hem]])
    if not k.lod:      # cloth doesn't follow every corner, it hangs from the high places
        g = np.exp(-np.linspace(-1.6, 1.6, 7) ** 2)
        mid = np.convolve(np.pad(hs[3:-3], 3, "edge"), g / g.sum(), "valid")
        hs[3:-3] = np.maximum(mid, hs[3:-3] - .015)
    n = 30 if not k.lod else 12
    sd = k.n * 13 + 5
    v = np.linspace(-1, 1, n + 1)
    V = []
    for x, h in zip(xs, hs):
        t = (x - (P[0, 0] + P[-1, 0]) / 2) / (L / 2)
        w = W * (1 - .13 * abs(t) ** 4 - .05 * max(0, abs(t) - .97) / .03)
        belt = min(h * .97, .92 if k.n % 5 in (1, 4) else .80)
        roof = w * (1 - .30 * np.clip((h - belt) / .55, 0, 1))
        for q in v:
            a, s = abs(q), np.sign(q)
            if a < .5:      # over the top
                y, z = roof * a / .5 * .96, h - .055 * (a / .5) ** 3 * min(1, (h - hem) * 2)
            elif a < .66:
                f = (a - .5) / .16
                y, z = roof * .96 + (w - roof * .96) * f ** .8, h - .055 * min(1, (h - hem) * 2) + (belt - h + .055 * min(1, (h - hem) * 2)) * f
            else:
                f = (a - .66) / .34
                y, z = w * (1 + .03 * math.sin(f * math.pi)) - .05 * f ** 3, belt + (hem - belt) * f
            V.append((x, s * y, z))
    V = np.array(V)
    side = np.clip((np.abs(np.tile(v, len(xs))) - .55) / .3, 0, 1)
    fold = (vnoise(V * [1, .3, .18], .16, sd, 2) - .5)
    V[:, 1] += np.sign(V[:, 1]) * side * fold * .085
    V[:, 2] += (1 - side) * (vnoise(V * [1, 1, 0], .30, sd + 1, 2) - .5) * .035
    for s in (-1, 1):      # mirrors
        q = np.exp(-(((V[:, 0] - (prof[3][0] - .12)) / .13) ** 2 + ((V[:, 2] - .98) / .10) ** 2)) * (np.sign(V[:, 1]) == s)
        V[:, 1] += s * .10 * q
    ends = np.clip((np.abs(V[:, 0]) - (L / 2 - .05)) / .06, 0, 1)
    V[:, 0] += np.sign(V[:, 0]) * ends * (vnoise(V * [0, 1, .2], .18, sd + 2, 2) - .5) * .09 * (V[:, 2] < .8)
    low = V[:, 2] < hem + .03
    V[low, 2] += (vnoise(V[low] * [1, 1, 0], .5, sd + 3, 1) - .5) * (.07 if not tarp else .22)
    w_ = n + 1
    F = [[i * w_ + j, (i + 1) * w_ + j, (i + 1) * w_ + j + 1, i * w_ + j + 1] for i in range(len(xs) - 1) for j in range(n)]
    uv = [(V[i, 0], V[i, 1] + np.sign(V[i, 1]) * (1.4 - V[i, 2])) for f in F for i in f]
    tint = lambda q: m.tint * (.86 + .28 * vnoise(q, .5, sd, 2))[:, None] * (1 - .25 * np.clip((.5 - q[:, 2]) / .4, 0, 1))[:, None]  # noqa: E731
    k.add(V, F, m, uv, sharp=70, solid=False, tint=tint)
    k.box((0, 0, .30), (L - .25, W * 1.7, .22), Mat("paint", "#0c0c0d", 1, wear=0, dirt=0), 0)
    for x in axles:
        for s in (-1, 1):
            road_wheel(k, (x, s * (W - .13), .315), .315, .20, "#8d8f90", side=-s, nuts=0)
    rope = Mat("canvas" if not tarp else "straw", "#26282a" if not tarp else "#d8cfae", .9, wear=0)
    if tarp:
        for x in (-1.1, .3, 1.2):
            h = float(np.interp(x, xs[3:-3], hs[3:-3]))
            k.tube([(x, -W * .8, .25), (x, -W - .035, .75), (x, -W * .72, h + .0), (x, 0, h + .022), (x, W * .72, h), (x, W + .035, .75), (x, W * .8, .25)], .007, rope, 5)
    elif k.n in (0, 3):      # a strap under its belly
        k.tube([(.05, -W * .9, .16), (.05, -W * 1.01, .40), (.05, -W * 1.045, .72)], .016, rope, 4, flat=.25, up=(0, 1, 0))
    k.touch((0, 0, 1.4), .5, .3, dirt=True)


def tongue(k, x0, x1, z=.42, half=.55, jack=True):
    """the frame's point at -x, with the coupler and a small wheel"""
    fr = Mat("paint", "#232527", .5, .2, wear=.5, dirt=.6)
    for s in (-1, 1):
        k.beam((x0, s * half, z), (x1, s * .03, z), .07, .05, fr)
    k.box((x1 - .06, 0, z + .03), (.22, .08, .08), STEEL, .012), k.lathe(fillet([(0, -.03), (.05, -.03), (.05, .05), (0, .06)], .015), STEEL, 12, c=(x1 - .15, 0, z + .03))
    if jack:
        x = x1 + .28
        k.tube([(x, 0, .12), (x, 0, z + .42)], .025, GALV, 8), k.tube([(x, 0, z + .42), (x + .12, 0, z + .42)], .009, STEEL, 5), road_wheel(k, (x, 0, .09), .09, .05, "#8d8f90", nuts=0)
    k.tube([(x1, .02, z), (x1 - .25, .06, .10), (x1 - .32, -.02, .02), (x1 - .2, -.10, .012)], .008, Mat("rubber", "#1a1a1b", .7), 5, detail=True)


def fender(k, x, y, r=.38, w=.24, m=None, z=.31):
    a = np.linspace(math.pi + .1, -.1, 9)
    o = [(x + r * math.cos(b), z + r * math.sin(b)) for b in a]
    q = [(x + (r - .012) * math.cos(b), z + (r - .012) * math.sin(b)) for b in a[::-1]]
    with k.at(0, y, 0, rx=90):
        k.prism(o + q, -w / 2, w / 2, m or BLACK, .002)


@kind("utility_trailer", 4, {"driveway": 1, "construction": 2}, "wheels", scale=(1, 1), budget=7000, coarse=700)
def utility_trailer(k):
    """an open trailer, along x, its tongue at -x: 0 empty, with mesh sides, 1 the gardener's, full of branches and tools, 2 planks and a load of mulch, 3 an old one of wood with a washing machine and a sofa's cushions"""
    L, W, z = 2.75, 1.45, .56
    fr = Mat("paint", k.each(["#232527", "#3a4a3c", "#232527", "#6a3a28"]), .5, .2, wear=.6, dirt=.65)
    tongue(k, -L / 2 + .2, -L / 2 - .95, .46, .5)
    for s in (-1, 1):
        road_wheel(k, (.18, s * (W / 2 + .14), .31), .31, .19, "#d8d6cc", side=-s, nuts=5), fender(k, .18, s * (W / 2 + .14), .37, .23, fr)
        k.box((0, s * (W / 2 - .03), z - .05), (L, .05, .09), fr, .004)
        lamp(k, (L / 2 + .012, s * (W / 2 - .1), z - .05), (.12, .06), "#a81c18")
    k.tube([(.18, -W / 2 - .1, .31), (.18, W / 2 + .1, .31)], .03, fr, 8)
    for i in range(8 if not k.lod else 3):
        w = (W - .06) / (8 if not k.lod else 3)
        k.box((0, -W / 2 + .03 + w * (i + .5), z), (L - .02, w - .006, .03), Mat("wood_grey", "#8a7e6a", .92, wear=.5, dirt=.6, var=.1), .002, (5, 1, 1), grain=0)
    if k.n in (0, 1):
        net = Mat(label="wiremesh", tint="#26282a", rough=.7, metal=.2, wear=0, dirt=.3)
        for s in (-1, 1):
            for zz in (.32, .62) if k.n else (.32,):
                k.tube([(-L / 2, s * (W / 2 - .02), z + zz), (L / 2, s * (W / 2 - .02), z + zz)], .018, fr, 6)
            for x in np.linspace(-L / 2 + .02, L / 2 - .02, 5):
                k.box((x, s * (W / 2 - .02), z + (.31 if k.n else .16)), (.035, .035, .62 if k.n else .32), fr, .003)
            netting(k, ((-L / 2, s * (W / 2 - .02), z + .02), (L / 2, s * (W / 2 - .02), z + .02), (L / 2, s * (W / 2 - .02), z + (.62 if k.n else .32)), (-L / 2, s * (W / 2 - .02), z + (.62 if k.n else .32))), "wiremesh", net)
        k.tube([(-L / 2, -W / 2, z + .32), (-L / 2, W / 2, z + .32)], .018, fr, 6)
        for y in (-W / 2 + .03, W / 2 - .03, 0):      # the ramp stands upright behind
            k.box((L / 2 + .03, y, z + .55), (.035, .035, 1.1), fr, .003)
        for zz in (.05, .55, 1.08):
            k.box((L / 2 + .03, 0, z + zz), (.03, W - .04, .035), fr, .003)
        netting(k, ((L / 2 + .03, -W / 2, z + .04), (L / 2 + .03, W / 2, z + .04), (L / 2 + .03, W / 2, z + 1.08), (L / 2 + .03, -W / 2, z + 1.08)), "wiremesh", net)
    if k.n == 1:
        bark, leaf = Mat("wood", "#5a4a36", .95, wear=0, dirt=.3), ["#4a5f2c", "#5c6f34", "#6f7a3c"]
        for i in range(46 if not k.lod else 14):
            x, y = k.u(-1.15, 1.0), k.u(-.55, .55)
            d = np.array([k.u(-.8, .8), k.u(-.35, .35), k.u(-.05, .45)])
            a = np.array([x, y, z + k.u(.08, .5)])
            k.tube(spline([a, a + d * .5 + [0, 0, .05], a + d], 3), np.linspace(.013, .004, 7) if not k.lod else .010, bark, 5, least=3)
        top = lambda x, y: z + .10 + .36 * (1 - (x / 1.3) ** 4) * (1 - (y / .72) ** 4) + .10 * (vnoise(np.column_stack([x, y, 0 * x]), .4, 5, 2) - .5)
        k.grid(lambda u, v: np.column_stack([(u - .5) * 2.6, (v - .5) * 1.36, top((u - .5) * 2.6, (v - .5) * 1.36)]), 12, 7, Mat("straw", "#4a5030", .95, wear=0, dirt=.3, cut=False), solid=True)
        g = np.random.default_rng((k.seed, 7))
        for l, n in zip(("twig_coffeeberry_0", "twig_coffeeberry_1", "twig_toyon_0", "twig_coyote_1"), (150, 130, 110, 90) if not k.lod else (26, 22, 18, 14)):      # what was cut off lies crosswise, and hangs over the sides
            x, y = g.uniform(-1.25, 1.2, n), g.uniform(-.68, .68, n)
            E = np.column_stack([g.normal(0, 1, n), g.normal(0, .6, n) + y, g.uniform(-.15, .45, n)])
            cards(k, l, np.column_stack([x, y, top(x, y) - .04 + g.uniform(-.06, .08, n)]), E, np.column_stack([g.normal(0, .5, (n, 2)), np.ones(n)]), LABELS[l]["m"][1] * g.uniform(.7, 1.1, n) * (1 if not k.lod else 1.7), np.ones((n, 3)) * g.uniform(.6, 1.0, (n, 1)), 2 if not k.lod else 1, .25)
        for i in range(3):      # rakes and a shovel
            k.tube([(-1.35, -.45 + i * .12, z + .55), (.55, -.35 + i * .2, z + .72 + .04 * i)], .014, Mat("wood", "#b08a58", .7), 6)
        k.lathe(fillet([(0, 0), (.21, 0), (.26, .55), (.27, .56), (.25, .56), (.20, .02), (0, .02)], .008), Mat("plastic", "#2a4a34", .6, wear=.3, dirt=.6), 18, c=(1.05, .35, z + .02))
    if k.n in (2, 3):
        b = Mat("wood" if k.n == 2 else "plywood", "#a98a5c", .9, wear=.4, dirt=.5, var=.08)
        for s in (-1, 1):
            for zz in (.13, .33):
                k.box((0, s * (W / 2 - .02), z + zz), (L, .03, .18), b, .003, (5, 1, 1), grain=0)
            for x in (-L / 2 + .05, 0, L / 2 - .05):
                k.box((x, s * (W / 2 + .02), z + .20), (.07, .045, .46), b, .003, grain=2)
        for x in (-L / 2 + .02, L / 2 - .02):
            for zz in (.13, .33):
                k.box((x, 0, z + zz), (.03, W - .06, .18), b, .003, grain=1)
    if k.n == 2:
        s_ = Mat("soil", "#4a3222", .95, wear=0, dirt=0, cut=False)
        k.grid(lambda u, v: ((u - .5) * (L - .08), (v - .5) * (W - .08), z + .10 + .52 * np.sin(u * math.pi) ** .6 * np.sin(v * math.pi) ** .6 + .05 * (vnoise(np.column_stack([u * 3, v * 1.6, 0 * u]), .14, 4, 3) - .5)), 26, 14, s_, solid=True)
        k.tube([(-.2, .1, z + .5), (.35, .5, z + 1.45)], .015, Mat("wood", "#a5855a", .7), 7), k.tube([(.31, .47, z + 1.45), (.39, .53, z + 1.45)], .016, Mat("plastic", "#26282a", .5), 7)
    if k.n == 3:
        w = Mat("paint", "#dcdad2", .35, wear=.3, dirt=.5)
        k.box((-.75, .05, z + .47), (.62, .64, .88), w, .02), k.box((-1.065, .05, z + .84), (.012, .58, .12), Mat("plastic", "#3a3c40", .4), .003)
        with k.at(-1.067, .05, z + .42, ry=-90):
            k.lathe(fillet([(0, 0), (.21, 0), (.21, .03), (.17, .04), (.15, .015), (0, .01)], .006), Mat("plastic", "#8d9092", .3), 22)
        for i in range(4):
            k.pillow((.35 + .06 * (i % 2), -.05 + k.u(-.05, .05), z + .12 + i * .17), (1.05, .72, .18), Mat("fleece", ["#7a6a52", "#7a6a52", "#8a7a60", "#5a6a72"][i], .9, wear=0, dirt=.5), .06, (6, 5, 2), puff=.03, noise=.012)
        k.tube([(-.75, -W / 2 - .02, z + .2), (-.75, -.36, z + .95), (-.75, .42, z + .95), (-.75, W / 2 + .02, z + .2)], .014, Mat("canvas", "#c8501c", .8), 4, flat=.25, up=(1, 0, 0))


@kind("cargo_trailer", 5, {"construction": 2}, "wheels", scale=(1, 1), budget=7500, coarse=700)
def cargo_trailer(k):
    """a closed one, along x, its tongue at -x: 0 white, 1 orange, for rent, 2 black, a band's, 3 dented and tagged, 4 a cleaner's, blue"""
    L, W, H, z = 3.35, 1.72, 1.92, .42
    c = Mat("paint", k.each(["#dcdbd5", "#d8641e", "#222326", "#c9c6ba", "#2f6f9a"]), .4, .05, wear=.35, dirt=.5, fade=.1)
    fr = Mat("paint", "#232527", .5, .2, wear=.5, dirt=.6)
    tongue(k, -L / 2 + .1, -L / 2 - 1.0, .40, .6)
    with k.warp(lump(.05 if k.n == 3 else .006, .6, 5 + k.n)):
        k.prism(fillet([(-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2), (-L / 2 - .42, 0)] if k.n != 1 else [(-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2)], .06, 3, closed=True), z, z + H, c, .025)
    for s in (-1, 1):
        for zz in (z + .02, z + H - .03):
            k.box((0, s * (W / 2 + .004), zz), (L - .06, .02, .05), ALU, .003)
        k.box((L / 2 + .003, s * (W / 2 - .03), z + H / 2), (.02, .06, H - .02), ALU, .003)
        road_wheel(k, (.25, s * (W / 2 + .13), .31), .31, .19, "#d8d6cc", side=-s, nuts=5), fender(k, .25, s * (W / 2 + .13), .38, .24, ALU if k.n in (0, 2) else fr)
        lamp(k, (L / 2 + .015, s * (W / 2 - .12), z + .22), (.09, .16), "#a81c18")
        k.box((-L / 2 + .2, s * (W / 2 + .012), z + .12), (.09, .014, .04), Mat("plastic", "#d8841c", .25), .003)
    for s in (-1, 1):      # doors behind
        k.box((L / 2 + .012, s * .40, z + H / 2), (.03, .78, H - .22), c.but(tint=c.tint * .95), .006), k.tube([(L / 2 + .04, s * .12, z + .12), (L / 2 + .04, s * .12, z + H - .12)], .011, STEEL, 6), k.box((L / 2 + .05, s * .26, z + .75), (.012, .26, .03), STEEL, .003)
        for zz in (.35, 1.0, 1.6):
            k.box((L / 2 + .03, s * .80, z + zz), (.012, .08, .05), STEEL, .002, detail=True)
    k.box((-.95, -W / 2 - .012, z + .88), (.72, .02, 1.60), c.but(tint=c.tint * .95), .006), k.box((-.66, -W / 2 - .028, z + .86), (.05, .02, .14), BLACK, .004)      # side door
    k.box((-.2, 0, z + H + .05), (.4, .4, .12), Mat("plastic", "#d9d8d0", .5, wear=.1, dirt=.5), .03)
    if k.n == 1:
        side_words(k, L, z + 1.35, W / 2 + .002, "HAULWELL", "ArchivoBlack", .34, "#f2efe6", 2.1, .55), side_words(k, L, z + .92, W / 2 + .002, "from $19 a day", "BarlowCondensed-Bold", .13, "#26282a", 1.2, .55)
    if k.n == 2:
        side_words(k, L, z + 1.25, W / 2 + .002, "THE LOW TIDES", "Anton", .36, "#d8d2c0", 2.0, .55), side_words(k, L, z + .85, W / 2 + .002, "loud since 2009", "PermanentMarker", .10, "#d8d2c0", 1.0, .55)
    if k.n == 3:
        for s in (0, 180):
            with k.at(rz=s):
                words(k, "NOKTU" if s else "VESP", "SedgwickAveDisplay-Regular", .85, "#1c1c1e", .45 if s == 0 else 0, -W / 2 - .004, z + 1.02, 2.0, deep=.001), words(k, "NOKTU" if s else "VESP", "SedgwickAveDisplay-Regular", .82, "#c43a6a" if s else "#3a8a5a", .43 if s == 0 else -.02, -W / 2 - .008, z + 1.04, 1.95, deep=.001)
    if k.n == 4:
        side_words(k, L, z + 1.30, W / 2 + .002, "Bright & Early", "Pacifico", .30, "#f2efe6", 2.0, .55), side_words(k, L, z + .90, W / 2 + .002, "WINDOWS - AWNINGS - STEPS", "BarlowCondensed-Bold", .11, "#cfe3ee", 1.7, .55)


@kind("boat_trailer", 4, {"driveway": 1}, "wheels", scale=(1, 1), budget=6500, coarse=700)
def boat_trailer(k):
    """a boat on its trailer, along x, the bow and the tongue at -x: 0 a runabout, 1 the same under a blue cover, 2 a skiff of aluminium with a motor, 3 a dinghy with its mast laid down"""
    L, B = k.each([(4.9, 1.9), (4.9, 1.9), (4.2, 1.6), (4.1, 1.55)])
    fr = GALV
    tongue(k, -L / 2 + .3, -L / 2 - .75, .44, .40)
    for s in (-1, 1):
        k.beam((-L / 2 + .3, s * .40, .44), (L / 2 - .5, s * .55, .44), .08, .05, fr)
        road_wheel(k, (.55, s * (B / 2 + .0), .30), .30, .18, "#c9cbcc", side=-s, nuts=5), fender(k, .55, s * (B / 2), .37, .22, fr)
        k.box((.45, s * .42, .60), (2.4, .10, .06), Mat("fleece", "#3a3c40", .95, wear=0, dirt=.4), .01)
        for x in (-.5, 1.4):
            k.box((x, s * .42, .52), (.05, .05, .14), fr, .003)
        lamp(k, (L / 2 - .45, s * .72, .47), (.16, .07), "#a81c18")
    for x in (-.7, .55, L / 2 - .6):
        k.box((x, 0, .42), (.07, 1.1 if x != .55 else B, .06), fr, .004)
    k.beam((-L / 2 - .25, 0, .46), (-L / 2 - .15, 0, 1.02), .06, .06, fr), k.lathe(fillet([(0, -.05), (.06, -.05), (.06, .05), (0, .05)], .01), Mat("rubber", "#26282a"), 12, c=(-L / 2 - .10, 0, 1.0))
    m = Mat("paint" if k.n != 2 else "galv", k.each(["#e2e0d8", "#e2e0d8", "#b4b8ba", "#d8d5c6"]), .3, wear=.2, dirt=.35)
    bot = Mat("paint", k.each(["#e2e0d8", "#26476f", "#b4b8ba", "#8a2f24"]), .4, wear=.3, dirt=.4) if k.n != 2 else m
    with k.at(0, 0, .98, rz=-90):      # hull() lies along y, the bow at -y
        b, topz, y, V, F = hull(k, L, B, .42, .36, m, bot, full=.38, stern=.92, sheer=.35, rake=.12)
        if k.n in (0, 2, 3):
            deck(k, V, F, Mat("paint" if k.n != 2 else "galv", "#d5d2c6" if k.n != 2 else "#9da2a4", .5, wear=.2, dirt=.4), .14)
        for s in (-1, 1):      # rubbing strake
            k.tube([(s * (b(t) + .012), y(t, topz(t)), topz(t) - .01) for t in np.linspace(.03, 1, 9)], .018, Mat("rubber", "#26282a" if k.n != 3 else "#7a5a34", .6), 6)
        if k.n == 0:
            k.beam((0, -.45, .38), (0, -.18, .74), 1.35, .012, GLASS, (0, 1, 0), 0), k.box((0, .25, .34), (1.5, .10, .05), BLACK, .01)
            for x in (-.42, .42):
                k.pillow((x, .55, .42), (.46, .46, .14), Mat("leather", "#d9d5c8", .5, dirt=.3), .05, (4, 4, 2), puff=.02), k.pillow((x, .80, .66), (.46, .12, .42), Mat("leather", "#d9d5c8", .5, dirt=.3), .05, (4, 2, 4), puff=.02)
            for s in (-1, 1):
                q = [(s * (b(t) + .004), y(t, .16), .20) for t in np.linspace(.12, .98, 7)]
                k.tube(q, .055, Mat("paint", "#2a4f7a", .3), 6, flat=.12, up=(0, 0, 1))
        if k.n == 1:      # the cover, held down all round
            c = Mat("canvas", "#2b5a8c", .8, wear=0, dirt=.4, fade=.2, cut=False)
            ts = np.linspace(.0, 1, 15 if not k.lod else 7)
            P = np.array([[(q * (b(t) + .035), y(t, topz(t)) + (-.03 if t == 0 else .03 if t == 1 else 0), topz(t) + (.03 - .10 * (abs(q) == 1)) + (1 - q * q) * (.10 + .32 * math.exp(-((t - .52) / .16) ** 2))) for q in np.linspace(-1, 1, 11 if not k.lod else 5)] for t in ts])
            n = P.shape[1]
            V2 = P.reshape(-1, 3)
            V2[:, 2] += (vnoise(V2, .3, 3, 2) - .5) * .03
            k.add(V2, [[i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(len(ts) - 1) for j in range(n - 1)], c, solid=False, sharp=60)
            for t in np.linspace(.15, .95, 6):
                for s in (-1, 1):
                    k.tube([(s * (b(t) + .03), y(t, 0), topz(t) - .06), (s * b(t) * .8, y(t, 0), -.30)], .006, BLACK, 4, detail=True)
        if k.n in (0, 1, 2):      # the motor, tilted up
            with k.at(0, L / 2 + .10, .36, rx=-38):
                k.box((0, .10, .34), (.34, .46, .40), Mat("paint", ["#1f2123", "#1f2123", "#c9cbcc"][k.n], .3, .1, wear=.2, dirt=.3), .07), k.box((0, .08, -.12), (.14, .20, .60), Mat("paint", "#26282a", .4, .2), .03), k.box((0, .10, -.42), (.26, .34, .02), Mat("paint", "#26282a", .4, .2), .003)
                with k.at(0, .02, -.52, rx=90):
                    k.lathe(fillet([(0, -.32), (.05, -.16), (.05, .06), (0, .10)], .02), Mat("paint", "#26282a", .4, .2), 12)
                    for i in range(3):
                        with k.at(0, 0, -.22, rz=i * 120):
                            k.box((0, .10, 0), (.09, .15, .012), STEEL, .003)
        if k.n == 2:
            for t in (.35, .6, .82):
                k.box((0, -L / 2 + L * t, .30), (B * .86, .24, .03), Mat("galv", "#a4a9ab", .45, wear=.4, dirt=.4), .004)
        if k.n == 3:
            w = Mat("wood_finish", "#8a5a30", .4, wear=.3, dirt=.3)
            for t in (.42, .68):
                k.box((0, -L / 2 + L * t, .28), (B * .84, .20, .025), w, .003, grain=0)
            k.tube([(.12, -L / 2 - .75, .62), (.12, L / 2 + .95, .60)], .032, Mat("galv", "#c2c6c8", .35), 9), k.tube([(-.02, -L / 2 + .3, .60), (-.02, L / 2 + .3, .58)], .026, Mat("galv", "#c2c6c8", .35), 8)
            sail = [(.05 + .015 * math.sin(i * 1.7), -L / 2 + .5 + i * .36, .70 + .012 * math.sin(i * 2.3)) for i in range(10)]
            k.tube(sail, [.05, .09, .10, .085, .10, .095, .10, .09, .08, .05], Mat("canvas", "#d8d4c6", .8, wear=0, dirt=.3), 10)
            for i in (1, 3, 5, 7):
                k.tube([(.05 + .11 * math.cos(a), -L / 2 + .5 + i * .36, .70 + .11 * math.sin(a)) for a in np.linspace(0, TAU, 9)], .006, Mat("straw", "#b03a2a", .8), 4, detail=True)


@kind("camper", 4, {"driveway": 1}, "wheels", scale=(1, 1), budget=8000, coarse=900)
def camper(k):
    """small caravans, along x, the tongue at -x: 0 a teardrop of aluminium, 1 an egg of white plastic, 2 a boxy one with a stripe, 3 a teardrop of wood"""
    small = k.n in (0, 3)
    L, W, H, z = (3.0, 1.55, 1.32, .38) if small else (3.7, 1.95, 2.02, .40) if k.n == 1 else (4.2, 2.05, 2.15, .42)
    m = Mat(*k.each([("galv", "#c2c6c8"), ("paint", "#e4e1d6"), ("paint", "#ded9c8"), ("wood_finish", "#9a6236")]), .3, wear=.2, dirt=.35)
    if small:
        a = np.linspace(0, 1, 9)
        o = [(-L / 2, 0), (L / 2 - .1, 0), (L / 2, .12)] + [(L / 2 - 1.55 * t ** 1.25 - .02, .12 + (H - .12) * math.sin(t * math.pi / 2) ** .85) for t in a[1:]] + [(-.55, H), (-1.05, H * .93), (-1.36, H * .72), (-L / 2, H * .38)]
    elif k.n == 1:
        o = [(-L / 2 + .15, 0), (L / 2 - .15, 0), (L / 2 - .02, .5), (L / 2 - .05, 1.15), (L / 2 - .30, 1.72), (L / 2 - .85, H), (-L / 2 + .95, H), (-L / 2 + .40, 1.75), (-L / 2 + .06, 1.15), (-L / 2, .5)]
    else:
        o = [(-L / 2 + .25, 0), (L / 2 - .45, 0), (L / 2, .42), (L / 2, 1.45), (L / 2 - .28, H), (-L / 2 + .42, H), (-L / 2, 1.30), (-L / 2, .35)]
    r = .04 if small else .30 if k.n == 1 else .10
    q = np.array(fillet(o, r, 4, closed=True))
    with k.at(0, 0, z, rx=90):
        k.prism(q, -W / 2, W / 2, m, .10 if k.n == 1 else .03 if not small else .015)
        for s in (-1, 1):
            if small or k.n == 2:
                e = np.vstack([q, q[:1]])
                k.tube(np.column_stack([e[:-1], np.full(len(q), s * (W / 2 - .004))]), .014, ALU, 6, closed=True, simplify=False, least=3)
    tongue(k, -L / 2 + .3, -L / 2 - .95, .40, .5)
    xw = .25 if small else .15
    for s in (-1, 1):
        road_wheel(k, (xw, s * (W / 2 + (.10 if small else -.10)), .32), .32, .19, "#e6e2d6", side=-s, nuts=5)
        if small:
            fender(k, xw, s * (W / 2 + .10), .40, .24, m if k.n == 0 else BLACK, .32)
        else:
            with k.at(xw, s * (W / 2 + .001), .32, rx=90):
                k.lathe([(.41, -.004), (.41, .004), (0, .004)] if s < 0 else [(0, -.004), (.41, -.004), (.41, .004)], Mat("paint", "#0d0d0e", 1, wear=0, dirt=0), 20)
            road_wheel(k, (xw, s * (W / 2 - .05), .32), .32, .16, "#e6e2d6", side=-s, nuts=5)
        lamp(k, (L / 2 - (.04 if small else .10), s * (W / 2 - .15), z + .22), (.09, .13), "#a81c18")
    def pane(x, zz, w, h, s, rr=.06):
        with k.at(x, 0, zz, rx=90):
            lo = W / 2 if s < 0 else -W / 2 - .012
            k.prism(rrect(w + .05, h + .05, rr + .02, 3), lo, lo + .012, ALU, .003), k.prism(rrect(w, h, rr, 3), lo + (.004 if s < 0 else -.004), lo + (.016 if s < 0 else .008), GLASS, 0)
    if small:
        for s in (-1, 1):
            with k.at(-.50, 0, z + .58, rx=90):
                lo = W / 2 if s < 0 else -W / 2 - .014
                k.prism(rrect(.72, .92, .10, 4), lo, lo + .014, m.but(tint=m.tint * .92), .004)
            pane(-.50, z + .78, .42, .34, s, .10), k.box((-.20, s * (W / 2 + .025), z + .52), (.05, .025, .10), STEEL, .006)
            pane(.72 if k.n == 0 else .66, z + .76, .26, .22, s, .10)
        k.lathe(fillet([(0, 0), (.16, 0), (.18, .03), (.12, .08), (0, .09)], .01), Mat("plastic", "#d9d8d0", .5, dirt=.5), 14, c=(-.4, 0, z + H - .01))
        k.box((-L / 2 - .30, 0, .62), (.50, .85, .36), Mat("galv", "#a9adae", .4, wear=.3, dirt=.4), .02)
    else:
        door = -.95 if k.n == 2 else -.75
        with k.at(door, 0, z + .92, rx=90):
            k.prism(rrect(.66, 1.66, .10 if k.n == 1 else .04, 4), W / 2, W / 2 + .016, m.but(tint=m.tint * .96), .004)
        pane(door, z + 1.35, .40, .36, -1, .05), k.box((door + .26, -W / 2 - .03, z + .85), (.05, .025, .10), STEEL, .006), k.box((door, -W / 2 - .16, z - .08), (.55, .28, .03), GALV, .004)
        pane(.55, z + 1.32, .95, .50, -1), pane(-.65, z + 1.32, .80, .50, 1), pane(.85, z + 1.32, .70, .50, 1)
        k.beam((-L / 2 + (.10 if k.n == 1 else .06), 0, z + 1.18), (-L / 2 + (.36 if k.n == 1 else .30), 0, z + 1.64), 1.15, .03, GLASS, (1, 0, 0), .006)
        k.box((L / 2 - .02 if k.n == 2 else L / 2 - .10, 0, z + 1.25), (.03, 1.1, .45), GLASS, .006)
        for x in (-.8, .7):
            k.box((x, 0, z + H + .05), (.42, .42, .12), Mat("plastic", "#d9d8d0", .5, dirt=.5), .03)
        if k.n == 2:
            for s in (0, 180):
                with k.at(rz=s):
                    for zz, h, c in ((z + .72, .22, "#c8752a"), (z + .53, .07, "#8a3f22")):
                        k.box((0, -W / 2 - .003, zz), (L - .03, .008, h), Mat("paint", c, .4, wear=.3, dirt=.4), .001)
            for i in range(1, 9):
                for s in (-1, 1):
                    k.box((0, s * (W / 2 + .004), z + .05 + i * .235), (L - .3, .006, .012), m.but(tint=m.tint * .85), 0, detail=True)
        else:
            for s in (-1, 1):
                k.box((0, s * (W / 2 + .002), z + .98), (L - .22, .014, .035), ALU, .003)
        for s in (-1, 1):
            k.lathe(fillet([(0, 0), (.14, .0), (.14, .36), (.09, .44), (.05, .46), (.05, .50), (0, .50)], .02), Mat("paint", "#d9d8d0", .45, wear=.4, dirt=.5), 14, c=(-L / 2 - .32, s * .16, .46), least=7)
    for s in (-1, 1):      # stands
        k.beam((L / 2 - .45, s * (W / 2 - .15), z), (L / 2 - .30, s * (W / 2 - .15), .02), .035, .02, GALV), k.box((L / 2 - .30, s * (W / 2 - .15), .012), (.10, .10, .02), GALV, .002)
