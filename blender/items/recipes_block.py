"""What the shops of a block put out: decks in the parking lane, flower stands, tents of a market, and what waits for the van: kegs, bread trays, linen, water, flattened boxes."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline
from itemparts import bag, blade, bulge, bush, card, carton, caster, lump, sprig
from recipes_plants import _planting
from recipes_street import netting
from recipes_trade import FRUIT, heap
from recipes_wall import GLASS

BLACK = Mat("plastic_grain", "#1b1b1d", .5, wear=.4, dirt=.4)
IRON = Mat("paint", "#1e1f20", .5, wear=.6, dirt=.45)
STEEL = Mat("steel", "#b4b7b8", .3, wear=.2, dirt=.35)
CORD = Mat("rubber", "#1a1a1b", .6, dirt=.4)


def boards(k, m, a, b, z0, z1, n, t=.02, gap=.01, vary=.14, bev=.002, lean=0.0):
    """horizontal boards one above the other from a to b (x, y)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L, h = np.hypot(*(b - a)), (z1 - z0) / n
    c, deg = (a + b) / 2, math.degrees(math.atan2(*(b - a)[::-1]))
    for i in range(n):
        with k.at(c[0], c[1], z0 + h * (i + .5), rz=deg):
            k.box((k.u(-.003, .003), k.u(-.0015, .0015), 0), (L, t, h - gap), m.but(tint=m.tint * k.u(1 - vary, 1 + vary)), bev, (max(1, round(L / .9)), 1, 1), grain=0)


def grasses(k, a, b, z, n, h, tint="#7f9a4c", w=.007, wide=.12):
    m = Mat("blade", tint, .5, wear=.05, dirt=.1, var=.2)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.hypot(*(b - a))
    for _ in range(n if not k.lod else max(8, n // 4)):
        p = a + (b - a) * k.u(0, 1) + np.array([-d[1], d[0]]) * k.u(-wide, wide)
        blade(k, (p[0], p[1], z), k.u(0, 360), k.u(3, 26), h * k.u(.6, 1.15), w * (1 if not k.lod else 2.4), m, droop=k.u(.2, .7), nv=4, nu=1)


def corrugated(k, m, x0, x1, y0, y1, z0, z1, pitch=.15, amp=.014):
    """a roof of wavy sheets, the waves run along y, from height z0 at y0 to z1 at y1"""
    n = int((x1 - x0) / pitch) * 4
    k.grid(lambda u, v: np.column_stack([x0 + (x1 - x0) * u, y0 + (y1 - y0) * v, z0 + (z1 - z0) * v + amp * np.sin((x1 - x0) * u / pitch * TAU)]), n, 1, m, thick=.003, sharp=80)


def bulbs(k, pts, step=.42, sag=.07):
    """a string of bulbs from point to point"""
    for p, q in zip(pts, pts[1:]):
        p, q = np.asarray(p, float), np.asarray(q, float)
        L = np.linalg.norm(q - p)
        n = max(2, round(L / step))
        t = np.linspace(0, 1, 9)
        f = lambda t: p + (q - p) * t - np.array([0, 0, 4 * sag * t * (1 - t)])  # noqa: E731
        k.tube([f(s) for s in t], .0035, CORD, 5, simplify=False)
        for i in range(n):
            c = f((i + .5) / n)
            with k.at(*c):
                k.lathe([(0, .002), (.0125, 0), (.0135, -.034), (0, -.035)][::-1], CORD, 8, detail=True), k.lathe([(0, -.104), (.0245, -.082), (.021, -.058), (.012, -.034), (0, -.034)], GLASS("#ffdf9e", .1, .6), 9, sharp=100, least=5)


# ------------------------------------------------------------------ parklets
@kind("parklet", 9, {"sidewalk_shop": 0}, "café", scale=(1, 1), budget=15000, coarse=2600, lit=True)
def parklet(k):
    """The deck a cafe builds in the parking lane before its door. The road is z = 0, the deck is level with the walk (.15), the front (-y) is the side of the traffic; the other side is open.
    0 cedar with a roof, 1 black steel with mesh, 2 open deck between planters, 3 painted plywood under cloth, 4 old boards with a bar, 5 white pergola, 6 green shed roof, 7 bare timber, 8 left behind and painted on"""
    k.centre = (0, 0)
    L = k.each([6.0, 6.0, 5.6, 6.0, 5.4, 5.8, 6.2, 5.0, 5.6])
    D, F, top = 1.96, -.98, .15
    deck = k.each([Mat("wood", "#94714a", .8, wear=.7, dirt=.6, var=.1), Mat("wood_grey", "#7c756a", .9, wear=.4, dirt=.6), Mat("wood", "#a5855c", .8, wear=.6, dirt=.55), Mat("plywood", "#8f7f66", .8, wear=.7, dirt=.7), Mat("wood_grey", "#83776a", .9, wear=.5, dirt=.6),
                   Mat("wood_grey", "#928b7f", .9, wear=.4, dirt=.55), Mat("wood_paint", "#4b4f4e", .7, wear=1, dirt=.6), Mat("wood", "#b08a58", .8, wear=.4, dirt=.4), Mat("plywood", "#7d705c", .9, wear=.8, dirt=.85)])
    n = 14
    for i in range(n):  # the floor: long boards, cut somewhere
        y, cut = F + D * (i + .5) / n, k.u(-.3, .3) * L
        for a, b in ((-L / 2, cut), (cut, L / 2)):
            k.box(((a + b) / 2, y, top - .014 + k.u(-.0012, .0012)), (b - a - .004, D / n - .007, .028), deck.but(tint=deck.tint * k.u(.84, 1.14)), .002, (3, 1, 1), grain=0)
    under = Mat("wood", "#6b5236", .9, wear=.3, dirt=.8)
    k.box((0, F + .02, -.03), (L, .036, .30), under, .002, (6, 1, 2), grain=0)
    for s in (-1, 1):
        k.box((s * (L / 2 - .02), 0, -.03), (.036, D - .05, .30), under, .002, (1, 3, 2), grain=1)
    k.box((0, .06, .05), (L - .1, D - .2, .12), Mat("soil", "#17140f", 1, wear=0, dirt=0), 0)
    k.box((0, D / 2 + .012, top - .002), (L, .07, .005), Mat("steel", "#8a8c8c", .5, wear=.7, dirt=.6), .001)  # plate over the gutter
    # stops for wheels and white posts at the corners, as the city asks for
    for s in (-1, 1):
        with k.warp(lump(.004, .3, 3)):
            k.box((s * (L / 2 + .24), .06, .05), (.15, 1.5, .10), Mat("rubber", "#1d1d1e", .85, wear=.5, dirt=.8), .02, (1, 4, 1))
        for y in (-.45, .1, .62):
            k.box((s * (L / 2 + .24), y, .1005), (.10, .16, .002), Mat("paint", "#d9b32c", .7, wear=.8, dirt=.6), 0, detail=True)
        q = (s * (L / 2 + .24), F + .02, 0)
        k.lathe(fillet([(0, 0), (.09, 0), (.095, .012), (.045, .03), (.04, .06), (.038, .9), (.03, .92), (0, .92)], .006), Mat("plastic", "#e4e4de", .5, wear=.5, dirt=.7), 14, c=q)
        for z in (.62, .76):
            k.lathe([(.0386, z), (.0392, z + .002), (.0392, z + .07), (.0386, z + .072)], Mat("paint", "#c9ccd0", .25, wear=.3, dirt=.4), 14, c=q)
    xs = np.linspace(-L / 2 + .05, L / 2 - .05, 4)
    y0 = F + .05

    def posts(m, h0, h1, w=.09, rows=(y0, D / 2 - .06)):
        for x in xs:
            for y in rows:
                k.box((x, y, (top + (h0 if y < 0 else h1)) / 2), (w, w, (h0 if y < 0 else h1) - top), m, .004, (1, 1, 5), grain=2)

    def bench(m, a, b, back=0):
        """along the wall towards the road"""
        for i in range(3):
            k.box(((a + b) / 2, y0 + .12 + i * .145, top + .44), (b - a, .135, .034), m.but(tint=m.tint * k.u(.88, 1.12)), .004, (max(1, int((b - a) / .8)), 1, 1), grain=0)
        boards(k, m, (a, y0 + .47), (b, y0 + .47), top + .03, top + .42, 3, .018, .012)
        for x in (a, b):
            k.box((x, y0 + .27, top + .21), (.03, .42, .42), m, .003, grain=2)
    if k.n == 0:
        m = Mat("wood_finish", "#87664a", .5, wear=.5, dirt=.35, var=.1)
        posts(m, 2.36, 2.58)
        boards(k, m, (-L / 2 + .05, y0 - .035), (L / 2 - .05, y0 - .035), top, 1.08, 8, .018, .012)
        for s in (-1, 1):
            boards(k, m, (s * (L / 2 - .035), y0), (s * (L / 2 - .035), D / 2 - .1), top, 1.08, 8, .018, .012)
        k.box((0, y0, 1.1), (L - .06, .15, .03), m, .004, (6, 1, 1), grain=0)
        for y, z in ((y0, 2.34), (D / 2 - .06, 2.56)):
            k.box((0, y, z), (L + .1, .045, .14), m, .004, (6, 1, 1), grain=0)
        for x in np.linspace(-L / 2 + .05, L / 2 - .05, 9):
            k.beam((x, y0 - .15, 2.40), (x, D / 2 + .08, 2.65), .04, .09, m, bev=.003)
        corrugated(k, Mat("galv", "#a9adab", .45, wear=.3, dirt=.45), -L / 2 - .1, L / 2 + .1, y0 - .2, D / 2 + .12, 2.47, 2.73)
        bench(m, -L / 2 + .12, -.35), bench(m, .35, L / 2 - .12)
        bulbs(k, [(x, D / 2 - .1, 2.50) for x in xs]), bulbs(k, [(x, y0 + .06, 2.28) for x in xs])
        for i in range(4):  # boxes of flowers on the rail, towards the road
            x = -L / 2 + L * (i + .5) / 4
            k.box((x, y0 - .13, 1.0), (1.05, .17, .17), m.but(tint="#54402f"), .004, (2, 1, 1), grain=0)
            with k.at(x, y0 - .13, 0):
                _planting(k, 1.0, .17, 1.07, i % 2)
    elif k.n == 1:
        posts(IRON, 2.42, 2.42, .05)
        for y in (y0, D / 2 - .06):
            k.box((0, y, 2.40), (L - .05, .05, .05), IRON, .003, (6, 1, 1)), k.box((0, y, 1.02), (L - .05, .04, .03), IRON, .003, (6, 1, 1)) if y < 0 else None
        for x in xs:
            k.box((x, 0, 2.40), (.05, D - .15, .05), IRON, .003, (1, 3, 1))
        dark = Mat("wood_paint", "#26292b", .6, wear=.7, dirt=.5)
        boards(k, dark, (-L / 2 + .05, y0 - .04), (L / 2 - .05, y0 - .04), top, 1.0, 5, .02, .006)
        for s in (-1, 1):
            boards(k, dark, (s * (L / 2 - .03), y0), (s * (L / 2 - .03), D / 2 - .1), top, 1.0, 5, .02, .006)
            netting(k, ((s * (L / 2 - .05), y0, 1.02), (s * (L / 2 - .05), D / 2 - .08, 1.02), (s * (L / 2 - .05), D / 2 - .08, 2.38), (s * (L / 2 - .05), y0, 2.38)), "wiremesh")
        for a, b in zip(xs, xs[1:]):
            netting(k, ((a, y0, 1.02), (b, y0, 1.02), (b, y0, 2.38), (a, y0, 2.38)), "wiremesh")
        for x in np.linspace(-L / 2 + .2, L / 2 - .2, 15):  # slats of the roof
            k.box((x, 0, 2.45), (.12, D + .1, .022), Mat("wood_finish", "#75583f", .5, wear=.4, dirt=.4), .003, (1, 3, 1), grain=1)
        bench(Mat("wood_finish", "#75583f", .5, wear=.6, dirt=.35), -L / 2 + .1, L / 2 - .1)
        bulbs(k, [(xs[0], y0 + .05, 2.34), (xs[1], D / 2 - .1, 2.34), (xs[2], y0 + .05, 2.34), (xs[3], D / 2 - .1, 2.34)], .36, .12)
        for i in range(3):  # ivy has begun to climb the mesh
            x = (xs[i] + xs[i + 1]) / 2 + k.u(-.4, .4)
            for _ in range(60 if not k.lod else 16):
                z = 1.05 + 1.1 * k.u(0, 1) ** 1.6
                sprig(k, f"ivyleaf_{k.pick([0, 1, 2, 3])}", (x + k.r.normal(0, .3) * (1.4 - z * .4), y0 + k.u(-.03, .02), z), (k.u(-1, 1), k.u(-.8, .2), k.u(-.4, .8)), k.u(.07, .11) * (1 if not k.lod else 1.6), (0, -1, .3), .3, .2, lin("#b7cba0") * k.u(.5, 1), 2)
    elif k.n == 2:
        m = Mat("wood_finish", "#8a5a34", .55, wear=.6, dirt=.4, var=.1)
        for i in range(4):
            x, w = -L / 2 + L * (i + .5) / 4, L / 4 - .06
            boards(k, m, (x - w / 2, y0 - .02), (x + w / 2, y0 - .02), top, .78, 5, .02, .008), boards(k, m, (x - w / 2, y0 + .32), (x + w / 2, y0 + .32), top, .78, 5, .02, .008)
            for s in (-1, 1):
                k.box((x + s * (w / 2 - .01), y0 + .15, top + .31), (.022, .32, .62), m, .002, (1, 1, 3), grain=2)
            k.box((x, y0 + .15, .72), (w - .03, .31, .02), Mat("soil", "#3b2d22", 1, wear=0), 0, (4, 2, 1))
            grasses(k, (x - w / 2 + .1, y0 + .15), (x + w / 2 - .1, y0 + .15), .73, 170, .55 if i % 2 else .42, "#8c9a56" if i % 2 else "#5f7f48")
        for s in (-1, 1):
            boards(k, m, (s * (L / 2 - .02), y0 + .36), (s * (L / 2 - .02), D / 2 - .15), top, .62, 4, .02, .008)
            for i in range(3):  # a seat at each end
                k.box((s * (L / 2 - .12 - i * .145), .1, .61), (.135, 1.15, .034), m.but(tint=m.tint * k.u(.88, 1.12)), .004, (1, 2, 1), grain=1)
            k.box((s * (L / 2 - .47), .1, .37), (.02, 1.1, .43), m, .003, (1, 2, 1), grain=1)
    elif k.n == 3:
        a, b = Mat("paint", "#2f7f86", .55, wear=1, dirt=.45), Mat("paint", "#e0a63a", .55, wear=1, dirt=.45)
        for i in range(12):  # sloping stripes on the plywood
            x = -L / 2 + L * (i + .5) / 12
            k.box((x, y0 - .03, top + .46), (L / 12, .018, .92), (a, b, a.but(tint="#e8e0cc"))[i % 3], .001, (1, 1, 3))
        for s in (-1, 1):
            k.box((s * (L / 2 - .03), 0, top + .46), (.018, D - .16, .92), a, .001, (1, 3, 3)), k.box((s * (L / 2 - .03), 0, top + .93), (.06, D - .1, .03), b, .003, (1, 3, 1))
        k.box((0, y0 - .02, top + .94), (L, .16, .03), Mat("wood_finish", "#a8743f", .5, wear=.5, dirt=.4), .004, (6, 1, 1), grain=0)
        w = Mat("wood_paint", "#ddd6c4", .6, wear=.7, dirt=.45)
        posts(w, 2.5, 2.5, .07)
        for y in (y0, D / 2 - .06):
            k.box((0, y, 2.47), (L, .05, .09), w, .003, (6, 1, 1), grain=0)
        c = Mat("canvas", "#e6dcc4", .9, wear=0, dirt=.35, var=.04, cut=True, fade=.1)
        for i in range(3):  # three sails that sink between the beams
            x0, x1 = xs[i], xs[i + 1]
            k.grid(lambda u, v: np.column_stack([x0 + .03 + (x1 - x0 - .06) * u, y0 + (D - .13) * v, 2.53 - .13 * np.sin(v * math.pi) * (1 + .25 * np.sin(u * 5 + i)) + .012 * np.sin(u * 21 + v * 3)]), 8, 10, c)
        for x in xs:
            k.box((x, 0, 2.5), (.05, D - .1, .07), w, .003, (1, 3, 1), grain=1)
        bench(Mat("wood_paint", "#2f7f86", .5, wear=1, dirt=.4), -L / 2 + .1, L / 2 - .1)
        for i in range(7):
            with k.at(-L / 2 + .5 + i * .84 + k.u(-.1, .1), y0 + .08, top + .60, rx=-14, rz=k.u(-8, 8)):
                k.pillow((0, 0, 0), (.42, .11, .40), Mat("canvas", ("#c4502e", "#e0a63a", "#e6dcc4", "#24474f")[i % 4], .9, wear=.1, dirt=.3), .05, (4, 2, 4), .03, .012)
        bulbs(k, [(x, D / 2 - .1, 2.42) for x in xs])
    elif k.n == 4:
        cols = ["#8a7a68", "#6f5a44", "#a39482", "#5a6d70", "#93674a", "#b5aa98", "#7a4a3a"]
        for i in range(int(L / .14)):  # upright boards from an old barn, none as high as the next
            x, h = -L / 2 + .07 + i * .14, .96 + k.u(-.03, .05)
            k.box((x, y0 - .03, top + h / 2), (.134, .02, h), Mat("wood_grey" if k.chance(.7) else "wood_paint", k.pick(cols), .9, wear=1, dirt=.6), .002, (1, 1, 2), grain=2)
        for s in (-1, 1):
            for i in range(12):
                h = .96 + k.u(-.03, .05)
                k.box((s * (L / 2 - .02), y0 + .07 + i * .14, top + h / 2), (.02, .134, h), Mat("wood_grey" if k.chance(.7) else "wood_paint", k.pick(cols), .9, wear=1, dirt=.6), .002, (1, 1, 2), grain=2)
        m = Mat("wood_finish", "#7a5230", .4, wear=.6, dirt=.35)
        k.box((0, y0 + .13, 1.23), (L - .06, .36, .05), m, .006, (7, 1, 1), grain=0)  # the bar
        for x in np.linspace(-L / 2 + .5, L / 2 - .5, 5):
            k.tube(fillet([(x, y0, 1.0), (x, y0 + .02, 1.0), (x, y0 + .22, 1.2)], .03), .011, IRON, 7)
        for s in (-1, 1):
            k.tube([(s * (L / 2 - .1), y0 + .02, top), (s * (L / 2 - .1), y0 + .02, 2.75)], .03, IRON, 10)
            for y in (y0 + .02,):
                k.lathe(fillet([(0, 2.75), (.036, 2.75), (.036, 2.78), (0, 2.79)], .004), IRON, 10, c=(s * (L / 2 - .1), y, 0))
        bulbs(k, [(-L / 2 + .1, y0 + .02, 2.68), (0, y0 + .04, 2.5), (L / 2 - .1, y0 + .02, 2.68)], .40, .1)
        for s in (-1, 1):
            with k.at(s * (L / 2 - .3), D / 2 - .42, top):
                k.lathe(fillet([(0, .01), (.21, .01), (.215, 0), (.27, .4), (.285, .41), (.285, .45), (.26, .45), (.25, .40), (0, .40)], .006), Mat("rust", "#7a4a2e", .85, .4, dirt=.4), 24)
                bush(k, (0, 0, .62), .27, ["twig_olive_0", "twig_olive_1"], 260, .12, (1, 1, 1.15), "#cdd2ba", low=-.5, start=.4, nv=2)
        for x, c in ((-1.4, "#c9702c"), (.6, "#e4e2da"), (1.7, "#3f6f8a")):  # cups that were left on the bar
            k.lathe(fillet([(0, .004), (.028, .004), (.03, 0), (.038, .09), (.0355, .09), (.028, .012), (0, .012)], .002), Mat("ceramic", c, .2, wear=.05, dirt=.2), 14, c=(x, y0 + .16 + k.u(-.05, .05), 1.255))
    elif k.n == 5:
        w = Mat("wood_paint", "#e4e0d4", .5, wear=.8, dirt=.5, var=.03)
        posts(w, 2.45, 2.45, .1)
        for y in (y0 - .04, y0 + .04, D / 2 - .1, D / 2 - .02):
            k.box((0, y, 2.40), (L + .3, .034, .14), w, .004, (6, 1, 1), grain=0)
        for x in np.linspace(-L / 2, L / 2, 15):
            k.box((x, 0, 2.52), (.036, D + .45, .11), w, .004, (1, 3, 1), grain=1)
        for y, a, b in ((y0, -L / 2, L / 2),):
            k.box((0, y, 1.0), (L, .08, .04), w, .004, (6, 1, 1), grain=0), k.box((0, y, top + .1), (L, .05, .05), w, .004, (6, 1, 1), grain=0)
            for x in np.linspace(a + .1, b - .1, int(L / .115)):
                k.box((x, y, .61), (.034, .034, .74), w, .002, grain=2)
        for s in (-1, 1):
            x = s * (L / 2 - .05)
            k.box((x, 0, 1.0), (.08, D - .2, .04), w, .004, (1, 3, 1), grain=1), k.box((x, 0, top + .1), (.05, D - .2, .05), w, .004, (1, 3, 1), grain=1)
            for y in np.linspace(y0 + .11, D / 2 - .17, 14):
                k.box((x, y, .61), (.034, .034, .74), w, .002, grain=2)
        g = Mat("wood", "#5b4a34", .9, wear=.2, dirt=.4)
        for x, s in ((xs[0], 1), (xs[3], -1), (xs[1], 1)):  # a vine up the posts and over the rafters
            P = spline([(x + .06, y0 + .06, top), (x - .07, y0 - .06, .9), (x + .07, y0 + .06, 1.7), (x + .05 * s, y0, 2.6), (x + s * .8, y0 + .5, 2.63), (x + s * 1.7, y0 + .9 + .3 * s, 2.62)], 6)
            k.tube(P, np.linspace(.016, .006, len(P)), g, 6)
            for _ in range(210 if not k.lod else 50):
                t = k.u(.12, 1) ** .7 * (len(P) - 1)
                p = P[int(t)] + k.r.normal(0, 1, 3) * [.13, .13, .07]
                sprig(k, f"heart_{k.pick([0, 1, 2])}", p, (k.u(-1, 1), k.u(-1, 1), k.u(-.7, .3)), k.u(.09, .15) * (1 if not k.lod else 1.7), (k.u(-.3, .3), -.3, 1), .4, .2, lin("#b3c98c") * k.u(.5, 1.05), 2)
        bulbs(k, [(x, 0, 2.44) for x in xs], .4, .1)
    elif k.n == 6:
        g = Mat("wood_paint", "#2c4a3c", .5, wear=.8, dirt=.45, var=.04)
        posts(g, 2.62, 2.34)
        for i in range(int(L / .12)):  # tongue and groove, upright
            k.box((-L / 2 + .06 + i * .12, y0 - .045, top + .47), (.117, .018, .94), g.but(tint=g.tint * k.u(.93, 1.07)), .003, (1, 1, 2), grain=2)
        for s in (-1, 1):
            for i in range(14):
                k.box((s * (L / 2 - .02), y0 + .06 + i * .12, top + .47), (.018, .117, .94), g.but(tint=g.tint * k.u(.93, 1.07)), .003, (1, 1, 2), grain=2)
            k.box((s * (L / 2 - .02), -.02, top + .955), (.09, D - .1, .03), g, .004, (1, 3, 1), grain=1)
        k.box((0, y0 - .03, top + .955), (L, .11, .03), g, .004, (6, 1, 1), grain=0)
        cream = Mat("wood_paint", "#d8ccb0", .5, wear=.7, dirt=.4)
        for a, b in zip(xs, xs[1:]):  # window frames without glass, with a bar across
            for z in (1.32, 2.4):
                k.box(((a + b) / 2, y0, z), (b - a - .08, .04, .05), cream, .003, (2, 1, 1), grain=0)
            for x in (a + .08, (a + b) / 2, b - .08):
                k.box((x, y0, 1.86), (.045, .036, 1.04), cream, .003, grain=2)
        for x in np.linspace(-L / 2 + .05, L / 2 - .05, 8):
            k.beam((x, y0 - .22, 2.70), (x, D / 2 + .1, 2.38), .04, .09, g, bev=.003)
        k.box((0, y0 - .24, 2.70), (L + .2, .025, .16), cream, .003, (6, 1, 1), grain=0)
        corrugated(k, Mat("rust", "#7d5a44", .75, .4, wear=.4, dirt=.5), -L / 2 - .1, L / 2 + .1, y0 - .25, D / 2 + .15, 2.80, 2.44, .12, .012)
        bench(cream, -L / 2 + .1, -.4), bench(cream, .4, L / 2 - .1)
        for x in (-L / 4, L / 4):  # enamel shades
            k.tube([(x, 0, 2.52), (x, 0, 2.28)], .004, CORD, 5)
            k.lathe([(.02, 2.30), (.05, 2.28), (.16, 2.17), (.162, 2.165), (.05, 2.272), (.02, 2.29)], Mat("paint", "#2c4a3c", .3, wear=.3, dirt=.3), 22, c=(x, 0, 0)), k.lathe([(0, 2.15), (.026, 2.17), (.028, 2.2), (.014, 2.25), (0, 2.25)], GLASS("#ffe2a8", .2, .7), 10, c=(x, 0, 0), sharp=100)
        k.box((0, y0 - .14, .98), (1.6, .19, .2), cream, .004, (3, 1, 1), grain=0)
        with k.at(0, y0 - .14, 0):
            _planting(k, 1.5, .18, 1.06, 2)
    elif k.n == 7:  # new timber, simple: posts, two rails, a wide shelf
        m = Mat("wood", "#c09a66", .75, wear=.2, dirt=.25, var=.08)
        for x in np.linspace(-L / 2 + .05, L / 2 - .05, 5):
            k.box((x, y0, .68), (.09, .09, 1.06), m, .004, (1, 1, 3), grain=2)
        boards(k, m, (-L / 2, y0 - .055), (L / 2, y0 - .055), top + .06, 1.12, 5, .036, .09)
        for s in (-1, 1):
            k.box((s * (L / 2 - .05), D / 2 - .1, .68), (.09, .09, 1.06), m, .004, (1, 1, 3), grain=2)
            boards(k, m, (s * (L / 2 + .008), y0), (s * (L / 2 + .008), D / 2 - .06), top + .06, 1.12, 5, .036, .09)
        k.box((0, y0 - .02, 1.215), (L + .1, .29, .038), m, .005, (6, 1, 1), grain=0)
        for i in range(3):  # troughs on the floor behind the rail
            x = -L / 2 + L * (i + .5) / 3
            boards(k, m, (x - .55, y0 + .10), (x + .55, y0 + .10), top, .52, 2, .03, .006), boards(k, m, (x - .55, y0 + .42), (x + .55, y0 + .42), top, .52, 2, .03, .006)
            for s in (-1, 1):
                k.box((x + s * .56, y0 + .26, top + .185), (.03, .35, .37), m, .003, grain=1)
            k.box((x, y0 + .26, .46), (1.08, .3, .02), Mat("soil", "#3b2d22", 1, wear=0), 0, (4, 2, 1))
            for j in range(3):
                bush(k, (x + (j - 1) * .34, y0 + .26, .62), .19, ["twig_box_0", "twig_box_1", "twig_box_2"], 120, .09, (1, .85, .95), "#c9d6b4", low=-.6, start=.5, nv=2)
    else:  # nobody has looked after this one for a year
        m = Mat("plywood", "#96805c", .85, wear=.9, dirt=.85, var=.1)
        for i in range(5):
            with k.warp(lump(.008, .6, i)):
                k.box((-L / 2 + L * (i + .5) / 5, y0 - .03, top + .5), (L / 5 - .006, .018, 1.0), m.but(tint=m.tint * k.u(.8, 1.12)), .001, (3, 1, 3), grain=2)
        for s in (-1, 1):
            k.box((s * (L / 2 - .02), 0, top + .5), (.018, D - .15, 1.0), m.but(tint=m.tint * k.u(.8, 1.1)), .001, (1, 4, 3), grain=2)
        t = Mat("wood", "#8d6f4a", .9, wear=.6, dirt=.75)
        posts(t, 2.3, 2.42, .085)
        for y, z in ((y0, 2.28), (D / 2 - .06, 2.4)):
            k.box((0, y, z), (L, .04, .09), t, .004, (6, 1, 1), grain=0)
        for x in np.linspace(-L / 2 + .05, L / 2 - .05, 7):
            k.beam((x, y0 - .08, 2.36), (x, D / 2 + .02, 2.49), .038, .07, t, bev=.003)
        k.box((-L / 4 + .02, .0, 2.475), (L / 2 - .05, D, .012), m, .001, (4, 3, 1), grain=0)  # half of the roof is gone
        for i in range(5):
            k.decal(f"flyer_{i}", (-2.4 + i * 1.15 + k.u(-.2, .2), y0 - .039, 1.0 + k.u(-.1, .04)), (0, -1, 0), w=.2, rot=k.u(-7, 7), rough=.7, wear=.4, dirt=.5)
        for i in range(3):
            with k.at(k.u(-2.3, 2.3), k.u(-.4, .5), top, rz=k.u(0, 180)):
                k.box((0, 0, .02), (1.1 + k.u(0, .7), .09, .036), t, .003, (2, 1, 1), grain=0)


# ------------------------------------------------------------------ for the van
@kind("keg_stack", 4, {"alley": 5, "restaurant": 1, "loading_dock": 3}, "deliveries", scale=(1, 1), budget=6000)
def keg_stack(k):
    """empty kegs that wait at the bar's back door"""
    al = Mat("steel", "#a9acad", .42, wear=.7, dirt=.55)

    def keg(x, y, z, r=.2, h=.59, band=None, lie=False):
        with k.at(x, y, z + (r if lie else 0), rx=90 if lie else 0, rz=k.u(0, 360) if not lie else k.u(-6, 6)):
            with k.at(0, 0, -h / 2 if lie else 0):
                k.lathe(fillet([(r * .86, 0), (r * .93, 0), (r * .93, .05), (r * .80, .062), (r * .95, .10), (r * .97, .17), (r * 1.01, .185), (r * 1.01, .215), (r * .97, .23), (r * .97, h - .23), (r * 1.01, h - .215), (r * 1.01, h - .185), (r * .97, h - .17), (r * .95, h - .10),
                                (r * .80, h - .062), (r * .93, h - .05), (r * .93, h - .006), (r * .90, h), (r * .87, h), (r * .87, h - .055), (r * .6, h - .066), (0, h - .062)], .007), al, 28, least=10)
                k.lathe([(r * .86, 0), (r * .86, .045), (0, .05)][::-1], al, 20, detail=True)
                if band:
                    k.lathe([(r * .965, h * .5 - .041), (r * .97 + .005, h * .5 - .038), (r * .97 + .005, h * .5 + .038), (r * .965, h * .5 + .041)], Mat("paint", band, .4, wear=.9, dirt=.4), 28, least=10)
                k.lathe(fillet([(.0, h - .061), (.034, h - .061), (.034, h - .038), (.024, h - .032), (0, h - .036)], .003), al, 14)
                for s in (-1, 1):  # holes to grip
                    with k.at(0, s * r * .93, h - .028, rx=90):
                        k.box((0, 0, 0), (.10, .022, .008), Mat("soil", "#1a1a1a", .9, wear=0, dirt=0), .003, detail=True)
    if k.n == 0:
        for x, y, z, c in ((-.42, 0, 0, "#8a2a22"), (0, .02, 0, "#8a2a22"), (.43, -.02, 0, "#274a7a"), (-.21, .01, .595, "#8a2a22"), (.22, 0, .595, None)):
            keg(x, y, z, band=c)
    elif k.n == 1:  # slim ones
        for i, (x, y) in enumerate(((-.27, 0), (0, .03), (.27, -.01), (-.13, -.25), (.15, -.26))):
            keg(x, y, 0, .118, .59, ("#2f6b46", None, "#d09a2c")[i % 3])
        keg(-.02, .02, .595, .118, .59, "#2f6b46")
    elif k.n == 2:
        keg(-.23, 0, 0, band="#1f1f21"), keg(.22, .03, 0), keg(.02, -.45, 0, band="#1f1f21", lie=True)
    else:
        for i in range(3):
            for j in range(2):
                keg((i - 1) * .43 + k.u(-.01, .01), (j - .5) * .43, 0, band=("#d09a2c", None)[(i + j) % 2])
        for i in range(2):
            keg((i - .5) * .43, .21, .595, band="#d09a2c")


@kind("bread_trays", 4, {"alley": 3, "grocery": 3, "cafe": 2, "loading_dock": 3}, "deliveries", scale=(1, 1), budget=6500, coarse=1800, own=True)
def bread_trays(k):
    """stacked trays from the bakery, empty by noon"""
    N = k.each([9, 5, 12, 7])
    W, D, H = .69, .56, .15

    def tray(m, z, x=0.0, y=0.0, a=0.0, loaves=False):
        with k.at(x, y, z, rz=a):
            k.box((0, 0, .008), (W - .02, D - .02, .008), m, .001)
            for s in (-1, 1):
                for zz, t in ((.012, .024), (H - .014, .026)):
                    k.box((0, s * (D / 2 - .008), zz), (W, .016, t), m, .003, inset=0), k.box((s * (W / 2 - .008), 0, zz), (.016, D - .03, t), m, .003, inset=0)
                for q in np.linspace(-.5, .5, 7):  # bars, only what shows of them
                    k.add([(q * (W - .03) + a * .014, s * (D / 2 - .004), z) for a, z in ((-1, .024), (1, .024), (1, H - .026), (-1, H - .026))], [[0, 1, 2, 3][::s]], m.but(cut=True))
                for q in np.linspace(-.5, .5, 6)[1:-1]:
                    k.add([(s * (W / 2 - .004), q * (D - .03) + a * .014, z) for a, z in ((-1, .024), (1, .024), (1, H - .026), (-1, H - .026))], [[0, 1, 2, 3][::-s]], m.but(cut=True))
            if loaves:
                for i in range(4):
                    for j in range(2):
                        with k.warp(lump(.008, .08, i + j)):
                            k.pillow(((i - 1.5) * .155, (j - .5) * .26, .07), (.135, .23, .10), Mat("foam", k.pick(["#a86a34", "#96582a", "#b87a42"]), .85, wear=.1, dirt=.2, var=.12), .045, (2, 3, 1), .01, .01)
    c = k.each([("#2f5f9a", "#2f5f9a", "#28518a"), ("#8a3a22", "#93422a", "#8a3a22"), ("#5a5d60", "#c9a03a", "#5a5d60"), ("#1f5a46", "#1f5a46", "#c04a2a")])
    with k.at(0, 0, 0):
        for x in (-1, 1):
            for y in (-1, 1):
                caster(k, x * .28, y * .21, .055, .032, k.u(0, 90))
        k.box((0, 0, .075), (W - .02, D - .02, .03), Mat("plastic_grain", "#232425", .6, wear=.5, dirt=.6), .006)
    x = y = 0.0
    for i in range(N):
        x, y = x * .6 + k.u(-.006, .006), y * .6 + k.u(-.006, .006)
        tray(Mat("plastic_grain", c[i % 3], .5, wear=.6, dirt=.45, fade=.2), .09 + i * (H - .012), x, y, k.u(-.8, .8), loaves=k.n in (1, 3) and i == N - 1)


@kind("linen_bags", 4, {"alley": 4, "restaurant": 2, "loading_dock": 2}, "deliveries", budget=6000)
def linen_bags(k):
    """tablecloths and aprons for the laundry"""
    c = k.each(["#2b4f8f", "#d8d4c8", "#a8322c", "#2f6a50"])
    m = Mat("canvas", c, .75, wear=.1, dirt=.4, var=.04)
    tie = Mat("straw", "#d9d4c4", .9)
    spots = k.each([[(-.33, 0, .30, .62), (.32, .05, .29, .58), (.0, -.36, .27, .44)], [(-.02, .05, .31, .68), (.56, 0, .27, .5)], [(0, 0, .32, .7)], [(-.55, .02, .29, .6), (.02, .06, .31, .66), (.6, 0, .29, .55), (.25, -.42, .26, .42)]])
    for i, (x, y, r, h) in enumerate(spots):
        bag(k, (x, y, 0), r, h, m.but(tint=m.tint * k.u(.88, 1.1)), seed=k.n * 7 + i + 3, folds=9, neck=.035, lean=(k.u(-.15, .15), k.u(-.1, .1)), n=(36, 20), full=.7, tuft=.11, tie=tie)
    if k.n == 1:  # clean ones, folded and wrapped
        for i in range(5):
            k.pillow((.56, -.48, .04 + i * .075), (.42, .32, .072), Mat("canvas", "#ece9e0", .9, wear=.05, dirt=.2), .02, (3, 2, 1), .004)


@kind("water_jugs", 4, {"sidewalk_shop": 1, "stoop": 1, "loading_dock": 2, "alley": 1}, "deliveries", scale=(1, 1), budget=6000)
def water_jugs(k):
    """bottles of 19 litres for the office"""
    full, empty = Mat("ceramic", "#6f9fbe", .12, wear=.15, dirt=.2, var=.02, dust=.1), Mat("plastic", "#a9c4d2", .18, wear=.2, dirt=.25, var=.02)

    def jug(m, cap=True):
        prof = [(0, .012), (.10, .012), (.118, 0), (.128, .006), (.135, .03)]
        for i in range(4):
            z = .05 + i * .075
            prof += [(.135, z + .008), (.1275, z + .02), (.1275, z + .03), (.135, z + .042)]
        prof += [(.135, .345), (.128, .385), (.09, .425), (.04, .447), (.029, .455), (.029, .495), (0, .495)]
        k.lathe(fillet(prof, .006), m, 22, least=9)
        if cap:
            k.lathe(fillet([(.03, .452), (.0325, .452), (.0325, .5), (0, .502)], .003), Mat("plastic", "#2456a8", .4, wear=.2), 14)
        k.wrap("water_0", .1356, .20, .30, 20, -40, 60, rough=.35)
    if k.n in (0, 3):
        for i, (x, y) in enumerate(((-.29, .02), (0, 0), (.29, .03), (-.14, -.27), (.16, -.28))[:5 if k.n == 0 else 2]):
            with k.at(x, y, 0, rz=k.u(0, 360)):
                jug(full if i % 3 else empty)
        if k.n == 3:
            with k.at(.1, -.36, .135, rx=90, rz=20):
                jug(empty, False)
    else:  # lying in a rack
        rows = 3 if k.n == 1 else 2
        for x in (-.33, 0, .33):
            for y in (-.17, .2):
                k.tube([(x, y, 0), (x, y, .06 + rows * .31)], .011, IRON, 7)
        for j in range(rows + 1):
            z = .05 + j * .31
            for y in (-.17, .2):
                k.tube([(-.33, y, z), (.33, y, z)], .008, IRON, 6)
            for x in (-.33, 0, .33):
                k.tube([(x, -.17, z), (x, .2, z)], .008, IRON, 6)
        for j in range(rows):
            for x in (-.165, .165):
                if j == rows - 1 and x > 0:
                    continue
                with k.at(x, .27, .05 + j * .31 + .145, rx=90, rz=0):
                    with k.at(rz=k.u(0, 360)):
                        jug(full)


@kind("cardboard_bundle", 5, {"kerb_bulk": 4, "alley": 6, "grocery": 2, "loading_dock": 4, "sidewalk_shop": 1}, "deliveries", budget=5000)
def cardboard_bundle(k):
    """boxes trodden flat and tied for the collection"""
    cb = ["#a98658", "#b5946a", "#9c7a4c", "#c2a57c", "#d8cfbe", "#8f6f48"]
    tw = Mat("straw", "#d8d2bd", .9)
    n = k.each([16, 11, 24, 9, 13])
    stand = k.n in (1, 3)

    def pile():
        z = 0.0
        w0, d0 = k.each([(.75, .52), (.95, .62), (.9, .6), (.6, .45), (1.1, .55)])
        for i in range(n):
            w, d, t = w0 * k.u(.72, 1.08), d0 * k.u(.75, 1.08), k.u(.006, .015)
            with k.at(k.u(-.05, .05), k.u(-.04, .04), z + t / 2, k.u(-.8, .8), k.u(-.8, .8), k.u(-7, 7)):
                with k.warp(lump(.006, .25, i)):
                    m = Mat("cardboard", k.pick(cb), .85, wear=.7, dirt=.35, var=.05)
                    k.box((0, 0, 0), (w, d, t), m, .001, (4, 3, 1), inset=0)
                    if k.chance(.45):  # a flap that stands off
                        s = k.pick([-1, 1])
                        k.grid(lambda u, v: np.column_stack([s * (w / 2 + v * .13), (u - .5) * d * .92, t * .3 + .05 * v ** 1.5]), 3, 3, m, thick=.004)
            z += t + .002
        k.tube(fillet([(-w0 * .22, -d0 * .56, -.002), (-w0 * .22, -d0 * .56, z + .006), (-w0 * .22, d0 * .56, z + .006), (-w0 * .22, d0 * .56, -.002)], .02, 2, True), .003, tw, 5, closed=True, up=(1, 0, 0))
        k.tube(fillet([(-w0 * .56, .02, -.002), (-w0 * .56, .02, z + .008), (w0 * .56, .02, z + .008), (w0 * .56, .02, -.002)], .02, 2, True), .003, tw, 5, closed=True, up=(0, 1, 0))
        k.decal("ink_box_0" if k.n % 2 else "ship_1", (w0 * .12, -.1, z), (0, 0, 1), up=(0, 1, 0), w=.18, rot=k.u(-9, 9))
        return z
    if stand:  # on edge, leaning on something
        with k.at(0, .10, .31 if k.n == 1 else .24, rx=78):
            pile()
    else:
        pile()


@kind("stock_cart", 4, {"grocery": 3, "alley": 2, "loading_dock": 4}, "deliveries", scale=(1, 1), budget=6500)
def stock_cart(k):
    """narrow carts that go through the aisles, half unpacked"""
    m = k.each([Mat("paint", "#4a5054", .5, wear=.8, dirt=.5), STEEL, Mat("paint", "#2f5a8a", .5, wear=.9, dirt=.5), Mat("paint", "#6b6e70", .5, wear=.8, dirt=.5)])
    W, D = 1.5, .42
    k.box((0, 0, .2), (W, D, .035), m, .004, (4, 2, 1))
    for x in (-1, 1):
        k.tube(fillet([(x * W / 2, -D / 2 + .03, .2), (x * W / 2, -D / 2 + .03, 1.55), (x * W / 2, D / 2 - .03, 1.55), (x * W / 2, D / 2 - .03, .2)], .08, 4), .014, m, 9)
        k.tube([(x * W / 2, -D / 2 + .03, .95), (x * W / 2, D / 2 - .03, .95)], .011, m, 7)
        for y in (-1, 1):
            caster(k, x * (W / 2 - .12), y * .13, .085, .055, k.u(0, 90))
    z = .22
    lay = k.each([4, 3, 5, 2])
    for j in range(lay):
        x, h = -W / 2 + .05, k.u(.17, .25)
        while x < W / 2 - .3:
            w = min(k.u(.28, .46), W / 2 - .05 - x)
            if not (j == lay - 1 and k.chance(.45)):
                with k.at(x + w / 2, k.u(-.02, .02), z, rz=k.u(-3, 3) + (180 if k.chance(.5) else 0)):
                    carton(k, w - .012, k.u(.32, .39), h, Mat("cardboard", k.pick(["#a98658", "#b5946a", "#9c7a4c", "#cfc4ae"]), .85, wear=.6, dirt=.3), flaps="open" if j == lay - 1 and k.chance(.5) else "closed")
            x += w
        z += h + .003


# ------------------------------------------------------------------ stands and tents
def full(k, what, W, D, z, more=.3):
    """a crate full of fruit: what lies below is a relief, some whole ones lie on it"""
    r, _, cols, rough, _ = FRUIT[what]
    nx, ny = max(2, round(W / (r * 2.05))), max(2, round(D / (r * 1.8)))

    def f(u, v):
        x, y = u * nx, v * ny
        j = np.minimum(y.astype(int), ny - 1)
        x = (x + .5 * (j % 2)) % 1 - .5
        q = np.clip(1 - (x * 1.85) ** 2 - ((y - j - .5) * 1.85) ** 2, 0, 1) ** .5
        return np.column_stack([(u - .5) * W, (v - .5) * D, z + r * (.1 + 1.0 * q)])

    def col(u, v):
        x, y = u * nx, v * ny
        j = np.minimum(y.astype(int), ny - 1)
        i = (x + .5 * (j % 2)).astype(int)
        h = np.modf(np.abs(np.sin(i * 12.9 + j * 78.2)) * 43758.5)[0]
        c = np.array([lin(c) for c in cols])[(h * len(cols)).astype(int) % len(cols)]
        e = np.abs((x + .5 * (j % 2)) % 1 - .5) + np.abs(y - j - .5)
        return c * (.75 + .4 * h)[:, None] * np.clip(1.5 - 1.3 * e, .22, 1)[:, None]
    k.grid(f, nx * 3, ny * 3, Mat("ceramic" if rough < .6 else "terracotta", "#ffffff", rough, wear=0, dirt=.1, var=.03, dust=0), tint=col, solid=True)
    heap(k, what, W, D, z + r * .55, 0, more, 6)


def bunch(k, p, r, tints, h=.26, n=16, lab="bloom", leaves=True):
    """cut flowers: heads close together in a dome over a cone of leaves and stems"""
    p = np.asarray(p, float)
    f = n if not k.lod else max(5, n // 3)
    k.lathe([(r * .42, -.02), (r * .5, h * .3), (r * .82, h * .72), (r * .5, h * .93), (0, h * .97)], Mat("leaf", "#3f5f2c", .6, wear=0, dirt=0, dust=0, var=.2, cut=False), 9, c=p, least=6)
    for i in range(f):
        a, q = i * 2.39996 + k.u(-.2, .2), math.sqrt((i + .5) / f)
        c = p + [r * q * math.cos(a), r * q * math.sin(a), h * (1.02 - .34 * q ** 2) + k.u(-.012, .022)]
        card(k, f"{lab}_{i % 4}", c, (math.cos(a) * q * 1.1, math.sin(a) * q * 1.1 - .2, 1.05 - .6 * q), k.u(.062, .085) * (1 if not k.lod else 1.7), cup=.5, tint=lin(tints[i % len(tints)]) * k.u(.8, 1.12))
    if leaves:
        for i in range(8 if not k.lod else 4):
            a = i * TAU / 8 + k.u(-.3, .3)
            sprig(k, f"laurel_{i % 3}", p + [r * .42 * math.cos(a), r * .42 * math.sin(a), h * .05], (math.cos(a) * .55, math.sin(a) * .55, 1), h * k.u(.8, 1.1), (math.cos(a), math.sin(a), .2), .2, .25, lin("#8ea37c") * k.u(.45, .9), 2)


@kind("flower_stand", 3, {"sidewalk_shop": 0}, "stall", scale=(1, 1), budget=15000, coarse=2600, lit=True)
def flower_stand(k):
    """The flower stands of the downtown corners: a painted box that opens in the morning, steps of buckets before it."""
    k.centre = (0, 0)
    W, D, H = 2.7, 1.25, 2.55
    g = k.each([Mat("paint", "#23483a", .45, wear=.7, dirt=.45), Mat("paint", "#23483a", .45, wear=.7, dirt=.45), Mat("paint", "#37424d", .45, wear=.7, dirt=.45)])
    k.box((0, .42, .06), (W, .8, .12), g, .004, (4, 2, 1))
    k.box((0, .80, H / 2), (W, .03, H), g, .003, (5, 1, 5))
    for s in (-1, 1):
        k.box((s * (W / 2 - .02), .40, H / 2), (.035, .8, H), g, .003, (1, 3, 5)), k.box((s * (W / 2 - .03), .0, H / 2), (.06, .05, H), g, .004, (1, 1, 5))
        for z in (.7, 1.5):
            k.box((s * (W / 2 + .002), .4, z), (.012, .6, .62), g.but(tint=g.tint * .86), .004)  # panels
    k.box((0, .40, H + .03), (W + .16, 1.0, .06), g, .012, (5, 2, 1)), k.box((0, -.06, H - .10), (W, .04, .24), g, .004, (4, 1, 1))
    k.lathe(fillet([(0, H + .3), (.03, H + .27), (.05, H + .2), (.03, H + .15), (.2, H + .10), (.22, H + .06), (0, H + .06)][::-1], .01), g, 14, c=(0, .4, 0), detail=True)
    st = [lin("#e9e4d4"), lin(k.each(["#2f6b4c", "#a8322c", "#d8a83a"]))]
    aw = Mat("canvas", "#ffffff", .9, wear=0, dirt=.35, var=.02, cut=True)
    n = 18
    col = lambda u, v: np.where(((u * n + 1e-6).astype(int) % 2 == 0)[:, None], st[0], st[1])  # noqa: E731
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .1), -.08 - .95 * v, H - .08 - .42 * v - .03 * np.sin(v * math.pi)]), n * 2, 4, aw, tint=col)
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .1), -1.03 - .01 * v, H - .50 - v * (.12 + .035 * np.abs(np.sin(u * n * math.pi)))]), n * 4, 1, aw, tint=col)
    for s in (-1, 1):
        k.tube([(s * W / 2, -.05, H - .55), (s * W / 2, -1.02, H - .5)], .01, IRON, 6)
    # three steps with buckets
    b = Mat("galv", "#9da09f", .5, wear=.4, dirt=.4, scale=.5) if k.n != 2 else Mat("plastic_grain", "#1f2021", .5, wear=.3, dirt=.4)
    wood = Mat("wood_paint", "#d8ccb0" if k.n == 2 else "#2c4f41", .5, wear=1, dirt=.5)
    cols = [["#c8202c", "#d8323a"], ["#eab8c4", "#e488a4"], ["#e8b21c", "#f0c93a"], ["#efeae0", "#f4f0e8"], ["#7a4fae", "#9a70c4"], ["#e8772a", "#f0a05a"], ["#f0ece4", "#e488a4", "#c8202c"], ["#5f6fc0", "#e9e4f2"]]
    for j, (y, z) in enumerate(((-.62, .16), (-.25, .52), (.12, .88))):
        k.box((0, y, z - .012), (W - .12, .38, .024), wood, .003, (5, 1, 1), grain=0), k.box((0, y - .185, z / 2 + (0 if j == 0 else .17)), (W - .12, .018, z if j == 0 else z - .36), wood, .002, (5, 1, 1), grain=0)
        for i in range(8):
            x = (i - 3.5) * .315 + k.u(-.02, .02)
            r, h = .105, .24
            k.lathe([(0, .004), (r * .78, .004), (r * .8, 0), (r, h), (r + .006, h), (r + .004, h + .004), (r - .004, h), (r * .74, .02), (0, .02)], b, 16, c=(x, y, z), least=7)
            c = cols[(i * 3 + j * 5 + k.n) % 8]
            bunch(k, (x, y, z + h - .04), .135, c, .25 + .05 * (i % 2), 16, ("bloom", "bloom", "floret")[(i + j) % 3])
    for i in range(5):  # small ones hang from the roof
        x = (i - 2) * .5
        k.tube([(x, -.3, H - .22), (x, -.3, H - .5)], .003, IRON, 4)
        bush(k, (x, -.3, H - .62), .15, ["fern_0", "fern_1"], 34, .2, (1, 1, .8), "#bcd09a", low=-.9, start=.2, droop=.6, nv=2)
    for x in (-.7, .7):
        k.lathe([(0, H - .20), (.03, H - .19), (.034, H - .15), (.015, H - .11), (0, H - .11)], GLASS("#ffe6b4", .2, .7), 10, c=(x, .1, 0), sharp=100)
    k.box((.95, .45, 1.0), (.55, .5, .9), wood, .004, (2, 1, 2))  # where the paper and the till are
    k.box((.95, .42, 1.47), (.6, .55, .03), Mat("wood_finish", "#7a5230", .4, wear=.7, dirt=.3), .004, (2, 2, 1), grain=0)


@kind("market_tent", 6, {"market": 6}, "stall", scale=(1, 1), budget=15000, coarse=2200)
def market_tent(k):
    """a stall of the farmers' market: a tent of 3 x 3 m, tables on two sides. 0 fruit, 1 vegetables, 2 flowers, 3 bread, 4 pots, 5 honey and jars"""
    c0 = k.each(["#e8e6de", "#2f5a8a", "#e8e6de", "#3a6a4a", "#a8322c", "#e8e6de"])
    al, R = Mat("steel", "#c4c7c8", .35, wear=.2, dirt=.3), 1.46
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * R, y * R, 1.06), (.034, .034, 2.12), al, .003), k.box((x * R, y * R, .004), (.12, .12, .008), al, .002)
            with k.at(x * (R + .02), y * (R - .16), 0):  # a weight on every foot, or the wind takes it
                if k.n % 2:
                    k.lathe(fillet([(0, 0), (.09, 0), (.09, .3), (.02, .31), (0, .31)], .01), Mat("plastic", "#e4e2da", .5, wear=.4, dirt=.5), 14)
                else:
                    k.pillow((0, 0, .13), (.2, .16, .26), Mat("canvas", "#1f2021", .9, dirt=.5), .06, (2, 2, 2), .02, .02)
    for s in (-1, 1):  # scissors of the frame
        for t in (0, 1):
            for i in range(2):
                a, b = -R + i * R, -R + (i + 1) * R
                for z0, z1 in ((1.78, 2.08), (2.08, 1.78)):
                    p, q = ((a, s * R, z0), (b, s * R, z1)) if t == 0 else ((s * R, a, z0), (s * R, b, z1))
                    k.tube([p, q], .009, al, 5)
    m = Mat("canvas", c0, .8, wear=0, dirt=.3, var=.02, cut=True)
    E = R + .06

    def roof(u, v):  # four sides that rise to a point, slack between
        a = u * 4
        i = np.minimum(a.astype(int), 3)
        t = a - i
        P = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], float) * E
        q = P[i] * (1 - t)[:, None] + P[i + 1] * t[:, None]
        z = 2.14 + 1.02 * (1 - v) ** 1.18 - .035 * np.sin(t * math.pi) * np.sin(v * math.pi)
        return np.column_stack([q * v[:, None], z])
    k.grid(roof, 24, 7, m, closed_u=True)

    def flap(u, v):
        P = roof(u, np.ones_like(u))
        P[:, 2] -= v * .24 + .008 * np.sin(u * 60) * v
        P[:, :2] *= 1 + .006 * np.sin(u * 47)[:, None] * v[:, None]
        return P
    k.grid(flap, 40, 1, m, closed_u=True)
    k.tube([(0, 0, 2.1), (0, 0, 3.12)], .016, al, 6)

    def table(x, y, L, D, rz=0, cloth="#d9d3c4", top=.74):
        with k.at(x, y, 0, rz=rz):
            k.box((0, 0, top), (L, D, .03), Mat("plastic_grain", "#d6d4cc", .6, dirt=.3), .004)
            cm = Mat("canvas", cloth, .9, wear=0, dirt=.3, var=.03, cut=True)
            k.box((0, 0, top + .017), (L + .02, D + .02, .006), cm.but(cut=False), .002, (4, 2, 1))
            per = 2 * (L + D + .04)

            def skirt(u, v):
                s = u * per
                a, b = L + .02, D + .02
                x_ = np.where(s < a, -a / 2 + s, np.where(s < a + b, a / 2, np.where(s < 2 * a + b, a / 2 - (s - a - b), -a / 2)))
                y_ = np.where(s < a, -b / 2, np.where(s < a + b, -b / 2 + (s - a), np.where(s < 2 * a + b, b / 2, b / 2 - (s - 2 * a - b))))
                w = 1 + v ** 1.3 * (.035 + .022 * np.sin(s * 19 + 1.5 * np.sin(s * 2.3)) + .008 * np.sin(s * 37 + 1))      # folds, each at least four cells wide
                return np.column_stack([x_ * (1 + (w - 1) / a), y_ * (1 + (w - 1) / b * 1.2), top + .02 - v * (top - .06)])
            k.grid(skirt, 160 if not k.lod else 60, 3, cm, closed_u=True, sharp=80)
        return top + .021

    def crate(x, y, z, w, d, h, rx=0, tint="#a8875a"):
        wd = Mat("wood", tint, .85, wear=.4, dirt=.4, var=.1)
        with k.at(x, y, z, rx=rx):
            k.box((0, 0, .006), (w, d, .008), wd, .001, grain=0)
            for s in (-1, 1):
                for j in range(2):
                    k.box((0, s * d / 2, h * (.28 + .46 * j)), (w, .008, h * .38), wd.but(tint=wd.tint * k.u(.85, 1.12)), .001, grain=0)
                k.box((s * w / 2, 0, h / 2), (.014, d, h), wd, .001, grain=1)
    if k.n in (0, 1):
        what = (["peach", "apple", "green_apple", "orange", "melon", "mango"], ["tomato", "eggplant", "avocado", "red_onion", "sweet_potato", "lemon"])[k.n]
        z = table(0, -1.0, 2.7, .75, 0, ("#3f6b4c", "#cfc4a8")[k.n])
        for i in range(6):
            x = (i - 2.5) * .44
            w, d = .41, .62
            crate(x, -1.02, z + .02, w, d, .12, 12)
            with k.at(x, -1.02, z + .02, rx=12):
                k.box((0, 0, .05), (w - .03, d - .03, .06), Mat("cardboard", "#8a6a44", .9), .001)
                full(k, what[i], w - .03, d - .03, .075, .22)
        z = table(-1.05, .35, 1.7, .7, 90, ("#3f6b4c", "#cfc4a8")[k.n])
        for i in range(3):
            crate(-1.05, -.15 + i * .5, z, .6, .42, .13, 0)
            with k.at(-1.05, -.15 + i * .5, z):
                k.box((0, 0, .05), (.56, .38, .08), Mat("cardboard", "#8a6a44", .9), .001)
                full(k, what[(i + 2) % 6], .57, .39, .085, .2)
    elif k.n == 2:
        z = table(0, -.55, 2.6, .7, 0, "#d9d3c4")
        b = Mat("galv", "#a2a5a4", .5, .95, wear=.4, dirt=.4, scale=.5)
        cols = [["#c8202c"], ["#eab8c4", "#e488a4"], ["#e8b21c"], ["#efeae0"], ["#7a4fae"], ["#e8772a"], ["#f0ece4", "#e488a4", "#c8202c"]]
        for y, z1, n in ((-.55, z, 7), (-1.12, 0, 8)):
            for i in range(n):
                x = (i - (n - 1) / 2) * .35 + k.u(-.02, .02)
                k.lathe([(0, .004), (.082, 0), (.105, .26), (.111, .262), (.102, .26), (.08, .02), (0, .02)], b, 16, c=(x, y, z1), least=7)
                bunch(k, (x, y, z1 + .22), .15, cols[(i * 2 + (n == 8)) % 7], .28 + .06 * (i % 2), 20)
    elif k.n == 3:
        z = table(0, -.95, 2.6, .75, 0, "#7a5a3a")
        for i in range(4):
            crate(-.98 + i * .65, -.95, z + .015, .58, .56, .1, 10, "#8a6a44")
            for j in range(9 if i % 2 else 5):
                with k.at(-.98 + i * .65 + ((j % 3 - 1) * .18 if i % 2 else (j - 2) * .105), -.95 + ((j // 3 - 1) * .17 if i % 2 else 0), z + .075 + (.03 * (j // 3) if i % 2 else 0), rx=8, rz=k.u(-25, 25) if i % 2 else k.u(-4, 4)):
                    with k.warp(lump(.008, .07, j)):
                        cr = Mat("foam", k.pick(["#a4622c", "#8f5224", "#b87a42"]), .8, wear=.05, dirt=.1, var=.16)
                        k.pillow((0, 0, .03), (.165, .15, .10) if i % 2 else (.085, .5, .07), cr, .045, (2, 2, 1) if i % 2 else (1, 5, 1), .01, .008)
        k.box((1.0, .2, .4), (.5, .7, .8), Mat("cardboard", "#a98658", .85, wear=.6), .002, (2, 2, 2))
    elif k.n == 4:
        z = table(0, -.95, 2.6, .75, 0, "#2c3a40")
        for i in range(24):
            x, y = -1.15 + (i % 8) * .33 + k.u(-.03, .03), -1.17 + (i // 8) * .23
            r, h = k.u(.045, .09), k.u(.06, .2)
            t = k.pick(["#d8cfbe", "#4a6a78", "#8a5a3c", "#2f3a3c", "#b9a88a", "#7a8f7a"])
            k.lathe(fillet([(0, 0), (r * .6, 0), (r, h * .45), (r * k.u(.6, 1.05), h), (r * .55, h), (r * .8, h * .5), (0, .02)], .008), Mat("ceramic", t, k.u(.15, .5), wear=.05, dirt=.15, var=.08), 18, c=(x, y, z), least=7)
        for j in range(3):
            k.box((.0, .25 + j * .0, .3 + j * .42), (2.2, .32, .025), Mat("wood", "#a8875a", .8, dirt=.3), .003, (4, 1, 1), grain=0)
            for i in range(7):
                r, h = k.u(.05, .1), k.u(.1, .24)
                k.lathe(fillet([(0, 0), (r * .7, 0), (r, h * .5), (r * k.u(.4, .9), h), (r * .3, h), (0, h * .5)], .01), Mat("ceramic", k.pick(["#d8cfbe", "#4a6a78", "#8a5a3c", "#2f3a3c", "#b9a88a"]), k.u(.15, .5), wear=.05, dirt=.15, var=.08), 16, c=((i - 3) * .3, .25, .315 + j * .42), least=7)
        for s in (-1, 1):
            k.box((s * 1.08, .25, .62), (.03, .34, 1.24), Mat("wood", "#a8875a", .8, dirt=.3), .003, grain=2)
    else:
        z = table(0, -.95, 2.6, .75, 0, "#e0c98a")
        for row in range(3):
            k.box((0, -.75 + row * .0 - .2 * row, z + .10 - .05 * row), (2.4, .2, .20 - .10 * row + .002), Mat("wood", "#8a6a44", .8, dirt=.3), .003, (4, 1, 1), grain=0) if row < 2 else None
            for i in range(17 if not k.lod else 9):
                x = (i - (8 if not k.lod else 4)) * (.14 if not k.lod else .28)
                zz = z + (.2, .1, 0)[row]
                r, h = .036 if not k.lod else .06, .10
                k.lathe(fillet([(0, 0), (r, 0), (r, h * .85), (r * .8, h), (0, h)], .004), Mat("ceramic", ("#b8701c", "#d89a2c", "#7a3a12", "#8a1f24", "#c8b06a")[(i // 3 + row) % 5], .08, wear=0, dirt=.05, var=.03), 12, c=(x, -.75 - .2 * row, zz), least=6)
                k.lathe([(r * .86, h), (r * .88, h + .002), (r * .88, h + .016), (0, h + .018)], Mat("paint", "#c9a83a", .35, .8, wear=.2), 12, c=(x, -.75 - .2 * row, zz), detail=True)
                k.wrap(f"jar_{(i // 3 + row) % 8}", r + .0004, zz + .02, zz + .07, 12, 215, 325, c=(x, -.75 - .2 * row), rough=.5)
        with k.at(1.0, .3, 0):
            k.box((0, 0, .4), (.6, .8, .8), Mat("wood_paint", "#e9e4d4", .6, wear=.6, dirt=.3), .004, (2, 2, 2))
    # behind: a stool, boxes, a can of drink
    for i in range(3):
        k.box((.4 + k.u(-.1, .2), .95 + k.u(-.1, .2), .14 + i * .285), (.45, .36, .28), Mat("cardboard", k.pick(["#a98658", "#b5946a", "#cfc4ae"]), .85, wear=.6, dirt=.3), .003, (2, 2, 2))
    k.box((-.35, .9, .43), (.32, .32, .03), Mat("wood", "#8a6a44", .7, dirt=.3), .004)
    for x in (-1, 1):
        for y in (-1, 1):
            k.beam((-.35 + x * .12, .9 + y * .12, .42), (-.35 + x * .16, .9 + y * .16, 0), .03, .03, Mat("wood", "#8a6a44", .7, dirt=.3))


# ------------------------------------------------------------------ on the stoop
@kind("stoop_bench", 6, {"stoop": 5, "sidewalk_home": 3, "cafe": 4, "sidewalk_shop": 4, "restaurant": 2, "front_yard": 1}, "seating", back=True, budget=5000)
def stoop_bench(k):
    """a small bench at the wall: 0 slats, 1 a church pew, 2 a plank on blocks, 3 painted, 4 steel and wood, 5 a storage box"""
    if k.n == 0:
        m = Mat("wood_grey", "#8d8272", .9, wear=.4, dirt=.5, var=.1)
        for i in range(4):
            k.box((0, -.18 + i * .105, .44), (1.15, .092, .024), m.but(tint=m.tint * k.u(.88, 1.12)), .003, (3, 1, 1), grain=0)
        for x in (-.48, .48):
            for y in (-.17, .15):
                k.box((x, y, .215), (.055, .045, .43), m, .003, grain=2)
            k.box((x, -.01, .40), (.05, .3, .06), m, .003, grain=1), k.box((x, .2, .62), (.055, .04, .5), m, .003, grain=2)
        for i in range(3):
            k.box((0, .175, .58 + i * .11), (1.15, .02, .09), m.but(tint=m.tint * k.u(.88, 1.12)), .003, (3, 1, 1), grain=0)
    elif k.n == 1:
        m = Mat("wood_finish", "#6a3f22", .4, wear=.8, dirt=.35, var=.07)
        for x in (-.72, .72):
            pts = [(-.20, 0), (.24, 0), (.27, .9), (.24, .94), (.19, .92), (.12, .62), (-.10, .60), (-.17, .56), (-.2, .48), (-.15, .2)]
            V = np.array([[x + s * .019, y, z] for s in (-1, 1) for y, z in pts])
            n = len(pts)
            k.add(V, [list(range(n))[::-1], list(range(n, 2 * n))] + [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)], m, grain=2, sharp=30)
        k.box((0, .0, .43), (1.42, .40, .03), m, .006, (3, 1, 1), grain=0), k.beam((-.71, .205, .66), (.71, .205, .66), .02, .44, m, (0, .12, 1), .004), k.box((0, .235, .9), (1.44, .05, .045), m, .008, (3, 1, 1), grain=0), k.box((0, .16, .2), (1.42, .02, .16), m, .003, (3, 1, 1), grain=0)
    elif k.n == 2:
        for x in (-.42, .44):
            for z in (.095, .29):
                with k.at(x + k.u(-.01, .01), k.u(-.01, .01), z, rz=k.u(-3, 3)):
                    k.box((0, 0, 0), (.195, .39, .19), Mat("concrete", "#a5a198", .95, wear=.4, dirt=.55), .006, (1, 2, 1))
        with k.at(rz=1.2):
            k.box((0, 0, .407), (1.45, .29, .042), Mat("wood", "#9a7a50", .85, wear=.7, dirt=.55), .005, (4, 1, 1), grain=0)
    elif k.n == 3:
        c = Mat("wood_paint", "#c9503a", .5, wear=1, dirt=.4)
        k.box((0, 0, .435), (1.0, .32, .03), c, .006, (3, 1, 1), grain=0)
        for x in (-.4, .4):
            k.beam((x, -.12, .42), (x * 1.08, -.14, 0), .05, .04, c), k.beam((x, .12, .42), (x * 1.08, .14, 0), .05, .04, c), k.box((x, 0, .38), (.04, .26, .06), c, .003, grain=1)
        k.box((0, 0, .2), (.8, .03, .05), c, .003, grain=0)
    elif k.n == 4:
        m = Mat("wood_finish", "#9a6a3c", .45, wear=.5, dirt=.35, var=.08)
        k.box((0, 0, .44), (1.4, .36, .05), m, .008, (4, 1, 1), grain=0)
        for x in (-.56, .56):
            k.tube(fillet([(x, -.15, .415), (x, -.15, .012), (x, .15, .012), (x, .15, .415)], .015), .012, IRON, 6)
    else:
        m = Mat("plastic_grain", "#6f6a5f", .7, wear=.3, dirt=.45)
        with k.warp(bulge((1.2, .5, .5), .006, 2)):
            for i in range(4):
                k.box((0, 0, .06 + i * .118), (1.18, .48, .112), m, .008, (4, 2, 1))
        k.box((0, -.005, .545), (1.24, .53, .05), m.but(tint=m.tint * .9), .014, (4, 2, 1))
        k.pillow((.02, 0, .60), (1.1, .44, .07), Mat("canvas", "#33566a", .9, wear=.1, dirt=.35), .03, (6, 3, 1), .006, .006)
    if k.n in (1, 3, 4):
        with k.at(-.38, .05, {1: .55, 3: .515, 4: .53}[k.n], rx=-68 if k.n == 1 else -4, rz=k.u(-14, 14)):
            k.pillow((0, 0, .07 if k.n == 1 else 0), (.4, .38, .1), Mat("canvas", ("#d8cfb8", "#c9a03a", "#3f6f6a")[k.n % 3], .9, wear=.1, dirt=.3), .045, (4, 4, 1), .03, .01)


@kind("walker", 3, {"stoop": 1, "kerb_bulk": 1, "bus_stop": 1}, "seating", scale=(1, 1), budget=5000)
def walker(k):
    """0 a frame with tennis balls on its feet, 1 one with wheels and a seat, 2 folded"""
    al = Mat("steel", "#c4c6c6", .35, wear=.3, dirt=.3)
    g = Mat("plastic_grain", "#6d6f70", .6, wear=.4)
    if k.n in (0, 2):
        q = 1 if k.n == 0 else .12
        for s in (-1, 1):
            y = lambda t: s * .0 + t * q  # noqa: E731
            k.tube(fillet([(s * .29, -.24 * q - (.02 * s if q < 1 else 0), .03), (s * .265, -.17 * q - (.02 * s if q < 1 else 0), .86), (s * .265, .14 * q - (.02 * s if q < 1 else 0), .86), (s * .29, .22 * q - (.02 * s if q < 1 else 0), .03)], .05, 4), .0125, al, 9)
            k.tube([(s * .265, -.10 * q - (.02 * s if q < 1 else 0), .8605), (s * .265, .08 * q - (.02 * s if q < 1 else 0), .8605)], .017, g, 9)
            for t in (-.235, .215):
                k.lathe([(0, 0), (.022, .004), (.032, .022), (.03, .046), (.014, .06), (0, .06)], Mat("fleece", "#c3cf3a", .95, wear=.2, dirt=.4), 12, c=(s * .29, t * q - (.02 * s if q < 1 else 0), 0), sharp=100)
            k.tube([(s * .275, -.2 * q, .35), (s * .275, .18 * q, .35)], .009, al, 6)
        for z in (.38, .7):
            k.tube([(-.27, -.2 * q, z), (.27, -.2 * q, z)], .010, al, 7)
    else:
        r = Mat("paint", "#8a1f2c", .35, wear=.5, dirt=.3)
        for s in (-1, 1):
            k.tube(fillet([(s * .27, -.3, .11), (s * .25, -.02, .55), (s * .24, .18, .92), (s * .24, .32, .95)], .06, 4), .013, r, 9), k.tube([(s * .25, -.02, .55), (s * .27, .26, .11)], .013, r, 9)
            k.tube([(s * .24, .2, .925), (s * .24, .33, .952)], .018, g, 9)
            for y in (-.3, .26):
                with k.at(s * .27, y, .1, ry=90):
                    k.lathe(fillet([(0, -.016), (.07, -.016), (.1, -.014), (.1, .014), (.07, .016), (0, .016)], .005), Mat("rubber", "#2a2a2b", .8, dirt=.6), 20)
            k.tube([(s * .24, .3, .93), (s * .25, .2, .7), (s * .262, .27, .22)], .003, CORD, 4, detail=True)
        k.box((0, .0, .57), (.46, .24, .03), g, .01), k.tube(fillet([(-.24, .1, .82), (-.2, -.06, .84), (.2, -.06, .84), (.24, .1, .82)], .06, 4), .014, g, 8)
        k.box((0, -.07, .42), (.36, .16, .2), Mat("canvas", "#1f2021", .9, dirt=.4), .02, (2, 1, 1))
