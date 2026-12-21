"""The seventh set, second part, what this city has and few others: rings of brick over the cisterns of the fire department, alarm boxes on posts, public toilets and kiosks on the sidewalk;
then trailers with cameras, appliances at the kerb, the carts and mowers of the parks, compactors behind supermarkets, tables of the farmers' markets, pedestals with power on the docks.
recipes_coast.py has the plants of this set."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, spline, vnoise
from itemparts import bag, note, wheel
from recipes_corner import ALU, BLACK, IRON, PINE, RUB, STEEL, WHITE, ring
from recipes_goods import tag, words
from recipes_flora import blooms, fol
from recipes_scrub import cards
from recipes_works import CHROME, GALV, TYRE, lamp, road_wheel

GLASS = Mat("ceramic", "#141c1f", .07, wear=0, dirt=.15, cut=False)
DARK = Mat("rubber", "#0c0c0d", 1, wear=0, dirt=0)


def knob(k, p, r, h, m, n=12):
    """a round thing on a front that faces -y"""
    with k.at(*p, rx=90):
        k.lathe(fillet([(0, 0), (r, 0), (r * .92, h), (0, h * 1.1)], min(r, h) * .2), m, n)


# ------------------------------------------------------------------ the fire department
RING = 4.45                                          # radius of a ring, to the middle of the bricks; items_trades.py lays 24 of these in a circle


@kind("cistern_ring", 6, {}, "paving", scale=(1, 1), budget=2400, coarse=260)
def cistern_ring(k):
    """a 24th of the ring of brick that shows where a cistern lies under a crossing: two rows set radially, worn by tyres. The middle of the circle is RING metres towards +y.
    0 to 2 red brick, 3 with a patch of asphalt, 4 dark with tar in the joints, 5 with bricks that are gone"""
    n = k.n
    g = np.random.default_rng(n + 7)
    A = TAU / 24
    out = lambda r, a: np.array([r * math.sin(a), RING - r * math.cos(a)])  # noqa: E731
    m = 8
    F = np.array([[2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2][::-1] for i in range(m)])
    V = np.array([[*out(RING + s * .222, a), .0022] for a in np.linspace(-A / 2 * 1.004, A / 2 * 1.004, m + 1) for s in (-1, 1)])
    bed = Mat("concrete", "#6e6a63" if n != 4 else "#2a2a2b", .95, wear=0, dirt=.6, cut=False) if k.lod < 2 else Mat("terracotta", "#7a4a3a" if n != 4 else "#5a3a32", .9, wear=0, dirt=.5, cut=False)
    k.add(V + [0, 0, .003 * (k.lod == 2)], F, bed, V[:, :2][F].reshape(-1, 2), sharp=60, solid=False)
    if k.lod == 2:
        return
    c = ["#8a4c3a", "#7d4636", "#95573f", "#84503f", "#5f3a31", "#8a4c3a"][n]
    q = 13
    for row in (-1, 1):
        for i in range(q):
            a = -A / 2 + A * (i + .5) / q
            if n == 5 and g.random() < .14:
                continue
            p, h, w = out(RING + row * .108, a), g.uniform(.0050, .0085), RING * A / q - .010
            tone = lin(c) * g.uniform(.42, .78) * g.uniform(.94, 1.06, 3)
            tone = tone * .68 + .32 * (tone @ [.2126, .7152, .0722]) * np.array([1.05, 1.0, .93])      # tyres and dust have been over them for a hundred years
            with k.at(p[0], p[1], 0, rx=g.normal(0, .25), ry=g.normal(0, .25), rz=math.degrees(a)):
                k.box((0, 0, h / 2), (w * g.uniform(.94, 1.0), .205, h), Mat("terracotta", c, .9, wear=0, dirt=.3, var=.06).but(tint=tone), .003 if not k.lod else 0)
    if n == 3:                                                                             # somebody has dug here
        x = np.linspace(0, TAU, 15)[:-1]
        k.prism(np.column_stack([.20 + .23 * np.cos(x) * g.uniform(.85, 1.1, 14), .02 + .26 * np.sin(x) * g.uniform(.85, 1.1, 14)]), .002, .0105, Mat("rubber", "#2b2b2c", .95, wear=0, dirt=.5), .003)


@kind("cistern_lid", 3, {}, "paving", scale=(1, 1), budget=5000, coarse=300)
def cistern_lid(k):
    """the iron in the middle of the ring: a lid of 90 cm with the word cast into it, one with a pattern of studs, two halves with handles"""
    n = k.n
    I = Mat("rust" if n == 1 else "steel", "#4a4744" if n != 1 else "#4d4038", .6, .8, wear=.5, dirt=.6)
    k.lathe(fillet([(0, .001), (.50, .001), (.50, .008), (.455, .009), (.455, .004), (0, .004)], .0015), I, 48, least=16)
    if n < 2:
        k.lathe(fillet([(0, .003), (.448, .003), (.448, .008), (0, .008)], .002), I, 48, least=16)
        ring(k, (0, 0, .0085), .42, .0028, I, 40, n=5)
        if n == 0:
            with k.at(0, 0, .0086):
                k.letters("CISTERN", "ArchivoBlack", .13, .003, I, 0, .10, 0, width=.60), k.letters("WATER", "ArchivoBlack", .09, .003, I, 0, -.16, 0, width=.34)
            for i in range(24):
                a = i * TAU / 24
                k.box((.365 * math.cos(a), .365 * math.sin(a), .0095), (.022, .022, .004), I, .001, detail=True, rot=math.degrees(a))
        else:
            for i in range(-6, 7):
                for j in range(-6, 7):
                    if math.hypot(i, j) < 6.2:
                        k.box((i * .062, j * .062, .0098), (.030, .030, .004), I, .001, detail=(i + j) % 2 != 0)
    else:
        for s in (-1, 1):
            a = np.linspace(-math.pi / 2, math.pi / 2, 19) + (0 if s > 0 else math.pi)
            k.prism(np.column_stack([.446 * np.cos(a) + s * .004, .446 * np.sin(a)]), .003, .009, I, .0015)
            for i in range(1, 7):
                k.box((s * i * .062, 0, .0105), (.012, 2 * math.sqrt(.42 ** 2 - (i * .062) ** 2), .004), I, .001)
            k.lathe([(0, .012), (.028, .012), (.028, .0125), (0, .0125)], DARK, 12, c=(s * .21, .15, 0))
    for a in (.4, 3.5):
        k.lathe([(0, .0088), (.016, .0088), (.016, .0126), (0, .0126)], DARK, 10, c=(.33 * math.cos(a), .33 * math.sin(a), 0))


@kind("fire_alarm", 5, {}, "box", scale=(1, 1), budget=6500)
def fire_alarm(k):
    """the red boxes at the corners that call the fire engines without a telephone: on a fluted iron post with a lamp, on a plain grey pipe, with the blue box of the police under it, an old one that has lost its paint, a new one.
    The door is at -y"""
    n = k.n
    red = Mat("paint", ["#b0201c", "#a81e1c", "#a8231e", "#8a2a22", "#c0241e"][n], .38, .1, wear=[.5, .4, .55, 1, .2][n], dirt=.5, fade=[.1, 0, .2, .4, 0][n])
    post = Mat("paint", ["#a81e1c", "#6d7476", "#4d6a80", "#6d7476", "#c8ccca"][n], .45, .2, wear=.5, dirt=.6)
    zb, W, H, D = 1.28, .27, .38, .17
    if n in (0, 3):                                                                        # cast: a foot with steps, flutes, a collar
        k.lathe(fillet([(0, 0), (.17, 0), (.17, .05), (.14, .07), (.14, .22), (.105, .27), (.075, .32), (.068, .60), (.062, zb - .10), (.085, zb - .06), (.10, zb), (0, zb)], .008), post, 24, least=8)
        for i in range(10):
            a = i * TAU / 10
            k.tube([(.073 * math.cos(a), .073 * math.sin(a), .36), (.064 * math.cos(a), .064 * math.sin(a), zb - .12)], .008, post, 5, detail=True)
        for i in range(4):
            a = i * TAU / 4 + .78
            k.lathe([(0, .05), (.016, .05), (.016, .068), (0, .072)], STEEL, 6, c=(.150 * math.cos(a), .150 * math.sin(a), 0), detail=True, least=4)
    else:
        k.tube([(0, 0, 0), (0, 0, zb + (.55 if n == 1 else .0))], .043, post, 14), k.lathe(fillet([(0, 0), (.11, 0), (.11, .018), (.05, .022), (.05, .05), (0, .05)], .004), post, 16)
        if n == 1:
            k.lathe([(0, 0), (.046, 0), (.046, .02), (0, .035)], post, 14, c=(0, 0, zb + .55))
    yb = -.045 - D / 2 if n == 1 else 0
    f, w = -D / 2, "#f0ece0"
    with k.at(0, yb, zb):                                                                  # the box: a gable on top, a door with a handle under a plate
        k.box((0, 0, H / 2), (W, D, H), red, .012, (2, 2, 3))
        with k.at(0, 0, H, rx=90):
            k.prism(fillet([(-W / 2 - .015, -.004), (W / 2 + .015, -.004), (W / 2 + .010, .018), (0, .085), (-W / 2 - .010, .018)], .004, closed=True), -D / 2 - .015, D / 2 + .015, red, .004)
        k.box((0, f - .008, H * .47), (W * .84, .020, H * .80), red, .008)
        words(k, "FIRE", "ArchivoBlack", .062, w, 0, f - .019, H * .66, W * .62), words(k, "ALARM", "ArchivoBlack", .036, w, 0, f - .019, H * .545, W * .60)
        words(k, "PULL HANDLE", "BarlowCondensed-Bold", .022, w, 0, f - .019, H * .175, W * .6, deep=.0008), words(k, ["2146", "3317", "5241", "1428", "7163"][n], "BarlowCondensed-Bold", .030, w, 0, f - .019, H * .10, W * .4, deep=.0008)
        k.box((0, f - .022, H * .365), (.105, .010, .050), Mat("paint", "#e6e2d6", .4, wear=.6, dirt=.4), .003), k.tube([(-.030, f - .028, H * .375), (-.030, f - .044, H * .355), (.030, f - .044, H * .355), (.030, f - .028, H * .375)], .0045, CHROME, 6)
        for z in (.18, .78):
            k.tube([(-W * .43, f - .012, H * z - .02), (-W * .43, f - .012, H * z + .02)], .008, red, 7)
        if n == 0:                                                                         # a lamp on its roof
            k.lathe(fillet([(0, H + .055), (.032, H + .055), (.028, H + .10), (0, H + .10)], .003), post, 14), k.lathe(fillet([(0, H + .10), (.030, H + .10), (.040, H + .14), (.030, H + .175), (0, H + .19)], .01), Mat("ceramic", "#c8281e", .15, wear=0, dirt=.3, glow=True), 14)
    if n == 2:                                                                             # the police box below
        blue = Mat("paint", "#24486e", .4, .1, wear=.6, dirt=.5)
        with k.at(0, -.010, .74):
            k.box((0, -.035, .20), (.25, .15, .40), blue, .012, (2, 1, 3)), k.box((0, -.115, .20), (.215, .012, .35), blue, .006)
            words(k, "POLICE", "ArchivoBlack", .042, w, 0, -.122, .29, .18), k.box((0, -.126, .16), (.05, .014, .024), CHROME, .003), k.tube([(.085, -.124, .10), (.085, -.124, .14)], .006, STEEL, 6)
    if n in (1, 4):
        y = -.045 if n == 1 else -.050
        k.box((0, y, zb - .16), (.20, .006, .10), WHITE, .002), words(k, "FALSE ALARMS", "ArchivoBlack", .020, "#b0201c", 0, y - .0032, zb - .135, .17, deep=.0006), words(k, "COST LIVES", "ArchivoBlack", .020, "#b0201c", 0, y - .0032, zb - .175, .15, deep=.0006)
    k.touch((0, -.1, zb + .15), .14, .7)


# ------------------------------------------------------------------ on wide sidewalks
@kind("street_toilet", 4, {}, "street", scale=(1, 1), budget=15000, coarse=1300, lit=True)
def street_toilet(k):
    """public toilets on the sidewalk: the green oval with a dome and flutes, a new one of brushed steel with grass on its roof, a plain steel hut with louvres, the trailer of the city's attendants. The door is at -y"""
    n = k.n
    if n == 0:
        G = Mat("paint", "#1f3d30", .4, .15, wear=.3, dirt=.5)
        A, B, H = 1.72, 1.06, 2.55                                                          # half axes
        a = np.linspace(0, TAU, 73)[:-1]
        oval = lambda s, q=0.0: np.column_stack([(A + q) * s * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8, (B + q) * s * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8])  # noqa: E731
        k.prism(oval(1, .05), 0, .16, Mat("concrete", "#7a7871", .9, wear=.4, dirt=.7), .008), k.prism(oval(1), .16, H, G, .004), k.prism(oval(1, .035), .16, .42, G, .01)
        for i in range(0, 72, 2):                                                           # flutes
            p = oval(1, .008)[i]
            if abs(p[0]) > .52 or p[1] > 0:
                k.tube([(p[0], p[1], .44), (p[0], p[1], H - .16)], .017, G, 6, detail=i % 4 == 2)
        for q, z0, z1 in ((.04, H - .14, H - .02), (.13, H - .02, H + .07), (.08, H + .07, H + .22)):
            k.prism(oval(1, q), z0, z1, G, .012)
        k.loft([np.column_stack([oval(s), 0 * a + z]) for s, z in ((1.02, H + .22), (1.0, H + .28), (.90, H + .46), (.70, H + .62), (.42, H + .73), (.14, H + .78))], Mat("paint", "#27493a", .38, .3, wear=.3, dirt=.5), sharp=40)
        k.lathe(fillet([(0, H + .76), (.10, H + .76), (.07, H + .84), (.10, H + .92), (.05, H + 1.0), (.015, H + 1.12), (0, H + 1.12)], .008), G, 14)
        for i in range(0, 72, 6):                                                           # leaves of iron round the cornice
            p = oval(1, .15)[i]
            k.lathe([(0, 0), (.028, .01), (.022, .05), (0, .09)], G, 6, c=(p[0], p[1], H + .06), detail=True)
        k.box((0, -B - .012, 1.22), (.92, .06, 2.04), G, .01), k.box((0, -B - .046, 1.20), (.80, .012, 1.92), STEEL.but(tint=lin("#8a9092")), .004), k.box((.30, -B - .056, 1.1), (.05, .02, .22), CHROME, .006)
        with k.at(.62, -B * .97, 1.32, rz=16):
            k.box((0, -.01, 0), (.22, .05, .46), BLACK, .008), k.box((0, -.038, .10), (.16, .006, .10), Mat("ceramic", "#1c5a3a", .1, wear=0, dirt=.1, glow=True), .001), words(k, "FREE", "BarlowCondensed-Bold", .055, "#e8f4e8", 0, -.0415, .10, .12, deep=.0006)
            knob(k, (0, -.036, -.06), .02, .012, CHROME)
        words(k, "PUBLIC TOILET", "BarlowCondensed-Bold", .085, "#d8c890", 0, -B - .1305, H + .025, .80)
        return
    if n in (1, 2):
        W, D, H = ((2.6, 1.9, 2.65), (2.5, 1.7, 2.75))[n - 1]
        S = Mat("steel", "#b4b9bb" if n == 1 else "#8f9698", .30 if n == 1 else .42, wear=.15, dirt=.45, scale=2.7)
        if n == 1:                                                                         # rounded ends, a skin of bent plates, a planted roof
            k.prism(rrect(W + .06, D + .06, D * .5, 10), 0, .10, Mat("concrete", "#85827a", .9, wear=.3, dirt=.6), .006), k.prism(rrect(W, D, D * .49, 10), .10, H, S, .006)
            for z in (.72, 1.34, 1.96):
                k.prism(rrect(W + .010, D + .010, D * .495, 10), z, z + .012, BLACK, 0)
            k.prism(rrect(W + .16, D + .16, D * .54, 10), H, H + .14, S, .03), k.prism(rrect(W - .1, D - .1, D * .44, 10), H + .13, H + .17, Mat("soil", "#4a3c2c", 1, wear=0, dirt=0), 0)
            g = np.random.default_rng(3)
            m = 260 if not k.lod else 50
            t, r = g.uniform(0, TAU, m), np.sqrt(g.uniform(0, 1, m))
            P = np.column_stack([r * np.cos(t) * (W / 2 - .14), r * np.sin(t) * (D / 2 - .14), 0 * t + H + .16])
            E = np.column_stack([g.normal(0, .35, m), g.normal(0, .35, m), np.ones(m)])
            E = E / np.linalg.norm(E, axis=1, keepdims=True) * g.uniform(.14, .34, (m, 1))
            x = np.cross(E, g.normal(0, 1, (m, 3)))
            x = x / np.linalg.norm(x, axis=1, keepdims=True) * (.008 if not k.lod else .025)
            k.add(np.stack([P - x, P + x, P + E], 1).reshape(-1, 3), np.arange(3 * m).reshape(-1, 3), Mat("blade", "#7f9a56", .6, wear=0, dirt=.05, cut=True), np.tile([[0, 0], [1, 0], [.5, 1.0]], (m, 1)), solid=False, tint=np.repeat(lin("#7f9a56") * g.uniform(.6, 1.2, (m, 1)), 3, 0))
        else:
            k.box((0, 0, .05), (W + .06, D + .06, .10), Mat("concrete", "#85827a", .9, wear=.3, dirt=.6), .006), k.box((0, 0, H / 2 + .05), (W, D, H - .10), S, .012, (3, 2, 3)), k.box((0, 0, H + .04), (W + .24, D + .30, .08), Mat("paint", "#3a4346", .5, .2, wear=.3, dirt=.5), .015)
            for s in (-1, 1):                                                              # louvres above and below: one sees whether somebody is inside
                for z in (.34, 2.30):
                    k.box((s * (W / 2 + .001), 0, z), (.008, D * .78, .34), DARK, 0)
                    for i in range(7):
                        with k.at(s * (W / 2 + .006), 0, z - .14 + i * .047, ry=s * 35):
                            k.box((0, 0, 0), (.030, D * .78, .005), S, .001, detail=i % 2 == 1)
        x0 = -.42
        k.box((x0, -D / 2 - .004, 1.18), (.98, .03, 2.12), S.but(tint=lin("#7d8486")), .008), k.box((x0, -D / 2 - .022, 1.17), (.90, .012, 2.04), Mat("paint", "#2f6a8a" if n == 1 else "#4a5558", .4, .1, wear=.25, dirt=.4), .004)
        k.tube([(x0 + .33, -D / 2 - .030, .98), (x0 + .33, -D / 2 - .070, 1.0), (x0 + .33, -D / 2 - .070, 1.26), (x0 + .33, -D / 2 - .030, 1.28)], .010, CHROME, 8), k.box((x0 + .33, -D / 2 - .031, 1.44), (.10, .008, .05), Mat("ceramic", "#1c6a3a", .2, wear=0, dirt=.1, glow=True), .001)
        words(k, "RESTROOM", "ArchivoBlack", .11, "#f0eee6", x0, -D / 2 - .0285, 1.86, .74), words(k, "OPEN 24 HOURS", "BarlowCondensed-Bold", .06, "#f0eee6", x0, -D / 2 - .0285, 1.72, .5)
        with k.at(.52 if n == 1 else .72, -D / 2 - .002, 1.12):                            # tap and mirror outside
            k.box((0, -.02, 0), (.42, .10, .50), S, .012), k.box((0, -.075, .02), (.34, .012, .36), DARK.but(tint=lin("#2a2d2e")), .004), k.tube([(0, -.07, .12), (0, -.13, .12), (0, -.14, .09)], .009, CHROME, 7)
            k.lathe(fillet([(0, -.16), (.12, -.13), (.15, -.09), (.14, -.09), (.11, -.12), (0, -.145)], .006), S, 18, c=(0, -.10, 0))
        if n == 2:
            note(k, 6, (.72, -D / 2 - .004, 1.62), (0, -1, 0), w=.21)
        return
    # the trailer of the attendants: two cabins on wheels, steps, a sink, a box for needles
    W, D, H = 4.1, 2.0, 2.65
    P = Mat("paint", "#e8e6df", .4, .05, wear=.3, dirt=.55)
    k.box((0, 0, .42 + (H - .42) / 2), (W, D, H - .42), P, .025, (4, 2, 3)), k.box((0, 0, .36), (W * .98, D * .8, .10), IRON, .006), k.box((0, 0, H + .02), (W + .04, D + .04, .05), P, .012)
    for x in (.36, 1.02):
        road_wheel(k, (x, D / 2 - .02, .33), .33, .20, side=1), road_wheel(k, (x, -D / 2 + .30, .33), .33, .20, side=-1)
    k.box((.69, D / 2 + .012, .70), (1.56, .22, .10), IRON, .01)
    for s in (-1, 1):
        k.beam((-W / 2, s * .5, .36), (-W / 2 - 1.0, 0, .40), .09, .08, IRON)
    k.tube([(-W / 2 - .85, 0, .02), (-W / 2 - .85, 0, .62)], .03, STEEL, 9), k.lathe([(0, 0), (.09, 0), (.09, .02), (0, .03)], STEEL, 12, c=(-W / 2 - .85, 0, 0))
    k.box((1.14, -D / 2 - .004, 1.32), (1.76, .008, .46), Mat("paint", "#2a7a8a", .4, wear=.25, dirt=.4), .001), words(k, "REST STOP", "ArchivoBlack", .22, "#f0eee6", 1.14, -D / 2 - .0095, 1.32, 1.52)
    for x in (-1.45, -.35):
        k.box((x, -D / 2 - .010, 1.52), (.80, .03, 1.94), GALV, .006), k.box((x, -D / 2 - .028, 1.52), (.72, .012, 1.86), P, .004), k.tube([(x + .28, -D / 2 - .036, 1.44), (x + .28, -D / 2 - .075, 1.44), (x + .28, -D / 2 - .075, 1.58), (x + .28, -D / 2 - .036, 1.58)], .009, CHROME, 7)
        k.box((x, -D / 2 - .037, 1.98), (.17, .003, .17), Mat("paint", "#1f5a8a", .4, wear=.1, dirt=.2), .002), words(k, "WC", "ArchivoBlack", .08, "#f0eee6", x, -D / 2 - .0395, 1.98, .13, deep=.0006), k.box((x, -D / 2 - .06, 2.56), (.22, .10, .06), Mat("ceramic", "#f0ead0", .2, wear=0, dirt=.2, glow=True), .006)
        for i in range(2):
            y, z = -D / 2 - .18 - .28 * (1 - i), .18 + .18 * i
            k.box((x, y, z), (.86, .29, .03), GALV, .003)
            for s in (-.40, .40):
                k.box((x + s, y, z / 2), (.03, .26, z), GALV, .002)
        k.tube([(x + .43, -D / 2 - .50, .05), (x + .43, -D / 2 - .50, 1.02), (x + .43, -D / 2 - .05, 1.42)], .018, STEEL, 8)
    k.box((1.62, -D / 2 - .30, .52), (.42, .42, 1.02), Mat("plastic", "#4a6a7a", .5, wear=.3, dirt=.4), .03), k.lathe(fillet([(0, 0), (.12, 0), (.15, .05), (.16, .05), (.13, -.01), (0, -.012)], .004), WHITE, 18, c=(1.62, -D / 2 - .30, 1.04)), k.tube([(1.62, -D / 2 - .14, 1.03), (1.62, -D / 2 - .14, 1.22), (1.62, -D / 2 - .27, 1.22)], .010, CHROME, 7)
    with k.at(1.18, -D / 2 - .30, 0):
        k.box((0, 0, .45), (.24, .24, .90), Mat("paint", "#b0261e", .4, wear=.4, dirt=.4), .01), words(k, "SHARPS", "ArchivoBlack", .05, "#f0eee6", 0, -.1215, .68, .2), k.box((0, -.122, .56), (.14, .006, .03), DARK, 0)


def bunch(k, c, r, h, q, seed, back=False):
    """cut flowers of one sort in a bucket whose rim is at c, r wide, their heads h above it: daisies, roses, small carnations, sprays, lilies; back: those that stand inside, simpler"""
    if back and k.lod == 2:
        return
    g = np.random.default_rng((seed, 5))
    s = seed % 5
    a, d = np.arange(q) * 2.39996, np.sqrt((np.arange(q) + .5) / q)
    P = np.asarray(c, float) + np.column_stack([np.cos(a) * d * r * 1.25, np.sin(a) * d * r * 1.25, h * (1.08 - .42 * d ** 2) * g.uniform(.88, 1.1, q)])
    N = np.column_stack([np.cos(a) * d * .8, np.sin(a) * d * .8 - .25, 0 * a + .8])
    if not k.lod and not back:
        for p, b, e in zip(P, a, d):
            k.tube([np.asarray(c) + [math.cos(b) * e * r * .4, math.sin(b) * e * r * .4, -.02], p - [0, 0, .006]], .0022, Mat("straw", "#5f7f42", .8, wear=0, dirt=0), 3, detail=True)
    m = 2 * q if not back else q
    b = np.arange(m) * 2.39996 + .7
    f = np.sqrt((np.arange(m) + .5) / m)
    if not k.lod:
        fol(k, np.asarray(c) + np.column_stack([np.cos(b) * f * r * .9, np.sin(b) * f * r * .9, h * .30 * g.uniform(.2, 1.4, m)]), np.column_stack([np.cos(b) * f, np.sin(b) * f, 0 * b + .9]), h * .55, .17, ("#4d7a3a", "#5f8a46", "#3f6a34"), nt=2, seed=seed, share=.4)
    pal = [[("#f0ece4",), "#d8a01c"], [("#c8243a", "#b01c30"), None], [("#e8a0b8", "#d87a9c", "#f0c4d0"), None], [("#8a5ab0", "#7a4aa0", "#a880c8"), "#e0d8b0"], [("#f0c83a", "#e8762c", "#f0a040"), "#8a4a1c"], [("#f0b8a0", "#e89a80"), None], [("#f0ece4", "#f4f0dc"), None]][(seed * 3 + seed // 5) % 7]
    big = min(1.0, r / .11)
    if s in (1, 2):                                                                        # full ones: petals round petals
        for i, (o, w) in enumerate([(.036, .35), (.029, .85), (.018, 1.5)][back:] if not k.lod else [(.040, .5)]):
            blooms(k, P + N * .004 * i, N, o * (1 if s == 1 else .85) * (.7 + .3 * big), 6 - i, pal[0], cup=w, wide=.95, seed=seed + i, share=.6, dark=.62, fine=False)
    elif s == 3:
        blooms(k, np.repeat(P, 2, 0) + g.normal(0, .02, (2 * q, 3)), np.repeat(N, 2, 0) + g.normal(0, .3, (2 * q, 3)), .017, 5, pal[0], cup=.25, wide=.8, seed=seed, share=.5, eye=pal[1] or "#c8b060")
    else:
        blooms(k, P, N, (.040 if s == 0 else .050) * (.7 + .3 * big), (11 if not back else 7) if s == 0 else 6, pal[0], cup=.12 if s == 0 else .55, wide=.72, seed=seed, share=.6, eye=pal[1] or "#7a8a3a", eye_r=.26 if s == 0 else .14, fine=not back)


@kind("street_kiosk", 5, {}, "street", scale=(1, 1), budget=14000, coarse=1200)
def street_kiosk(k):
    """green kiosks with a dome at the wide sidewalks: open with papers and sweets, shut with a roller, turned into one for coffee, one for flowers, one that is let to nobody. The counter is at -y"""
    n = k.n
    G = Mat("paint", ["#1f3d30", "#1f3d30", "#23303a", "#27493a", "#1f3d30"][n], .4, .15, wear=[.3, .5, .15, .3, .8][n], dirt=.5)
    R, H, A = 1.32, 2.45, math.pi / 8
    cor = np.array([(R * math.cos(A + i * TAU / 8), R * math.sin(A + i * TAU / 8)) for i in range(8)])
    k.prism(cor * 1.04, 0, .12, Mat("concrete", "#7a7871", .9, wear=.4, dirt=.7), .008)
    for x, y in cor:
        k.tube([(x, y, .12), (x, y, H)], .052, G, 10), k.lathe(fillet([(0, .12), (.085, .12), (.085, .24), (.06, .28), (0, .28)], .006), G, 10, c=(x, y, 0)), k.lathe(fillet([(0, H - .16), (.06, H - .16), (.09, H - .06), (.09, H), (0, H)], .006), G, 10, c=(x, y, 0))
    side = lambda i: ((cor[i] + cor[(i + 1) % 8]) / 2, np.linalg.norm(cor[(i + 1) % 8] - cor[i]) - .08)  # noqa: E731
    face = lambda m: dict(rz=math.degrees(math.atan2(m[1], m[0])) + 90)  # noqa: E731
    front = (4, 5, 6)                                                                      # the three sides that open: towards -y
    g = np.random.default_rng(n)
    for i in range(8):
        m, w = side(i)
        with k.at(m[0], m[1], 0, **face(m)):
            k.box((0, 0, .60), (w, .05, .92), G, .006), k.box((0, -.028, .60), (w * .78, .012, .66), G.but(tint=G.tint * 1.25), .006), k.box((0, 0, H - .22), (w, .06, .40), G, .008)
            if i not in front:
                k.box((0, .004, 1.55), (w, .03, 1.0), G, .004), k.box((0, -.015, 1.55), (w * .84, .008, .84), GLASS.but(tint=lin("#20282a")), .003)
                if n in (0, 2):                                                             # a poster behind the pane
                    k.box((0, -.0205, 1.55), (w * .74, .003, .76), Mat("paper", ["#c8a83a", "#8a2a3a", "#2f5a7a", "#d8d2c0", "#3f6a4a"][i % 5], .5, wear=0, dirt=.15), 0), knob(k, (0, -.022, 1.46), .16, .0006, Mat("paper", ["#23303a", "#e8c84a", "#e8e2d0", "#c8412c", "#f0ece0"][i % 5], .5, wear=0, dirt=.1), 24)
                    words(k, ["BAY OPERA", "NIGHT PIER", "SALT & FOG", "HARBOR DAYS", "HILL RUN"][i % 5], "ArchivoBlack", .10, "#f0ece0" if i % 5 != 3 else "#23303a", 0, -.0225, 1.76, w * .62, deep=.0006)
            elif n in (1, 4):                                                               # shutters down
                for z in np.arange(1.06, 2.06, .072):
                    k.box((0, .004, z + .034), (w, .022, .066), Mat("galv" if n == 1 else "paint", "#9aa09c" if n == 1 else "#3a5a4a", .5, wear=.5, dirt=.6), .006)
            else:                                                                           # open: counter, inside, awning
                k.box((0, -.10, 1.08), (w + .02, .30, .035), Mat("wood_finish", "#6a4a30", .4, wear=.3, dirt=.3), .006), k.box((0, .30, 1.55), (w * .9, .02, 1.0), DARK.but(tint=lin("#1c1a18")) if n != 3 else Mat("wood", "#8a8468", .8, wear=.2, dirt=.4), 0)
                if n == 3:                                                                  # two steps with buckets, bunches in paper that hang under a lamp
                    k.box((0, .10, 1.05), (w - .06, .34, .03), G, .004), k.box((0, .20, 1.36), (w - .06, .20, .03), G, .004)
                    for j in range(6):
                        x, y, z = (j % 3 - 1) * w * .29 + (.05 if j > 2 else 0), .02 + .17 * (j // 3), 1.10 + .275 * (j // 3)
                        k.lathe(fillet([(0, 0), (.055, 0), (.075, .17), (.079, .17), (.07, .16), (0, .15)], .003), Mat("galv" if (i + j) % 3 else "plastic", ["#2f3a34", "#a3a7a8", "#9aa09c"][(i + j) % 3], .45, wear=.2, dirt=.3), 12, c=(x, y, z))
                        bunch(k, (x, y, z + .165), .085, .15, 7, i * 6 + j, back=True)
                    for j in range(4):
                        x = (j - 1.5) * w * .22
                        k.lathe([(0, -.13), (.012, -.13), (.060, .06), (.052, .06), (0, -.02)], Mat("paper", ["#d8c8a0", "#f0ece0", "#c8a87a", "#e0d0c8"][(i + j) % 4], .8, wear=0, dirt=.05), 10, c=(x, .16, 1.80)), bunch(k, (x, .16, 1.85), .05, .05, 5, i * 4 + j + 50, back=True)
                    k.box((0, .02, 2.03), (w * .5, .05, .03), Mat("ceramic", "#ffe6bc", .3, wear=0, dirt=0, glow=True), .004)
                with k.at(0, -.03, 2.08, rx=28):
                    k.box((0, -.30, 0), (w, .62, .012), Mat("canvas", ["#a82a24", "", "#e6e0d0", "#d87a94"][n], .8, wear=.1, dirt=.35), .002), k.box((0, -.61, -.035), (w, .006, .08), Mat("canvas", ["#e6e0d0", "", "#23303a", "#e6e0d0"][n], .8, wear=.1, dirt=.35), .001)
                if n == 0:                                                                  # magazines and papers in rows, sweets
                    for r in range(3):
                        for j in range(4):
                            c = ["#b8302a", "#2f5a8a", "#e0b83a", "#3f7a4a", "#d8d2c4", "#7a3a7a", "#e07a2c", "#1f2a33"][int(g.integers(8))]
                            with k.at((j - 1.5) * w / 4, .22 - .09 * (2 - r), 1.24 + .21 * r, rx=-14):
                                k.box((0, 0, 0), (w / 4 - .02, .008, .255), Mat("paper", c, .35, wear=0, dirt=.05), .001), k.box((0, -.0046, .085), (w / 4 - .05, .001, .045), Mat("paper", "#f0ece0", .4, wear=0, dirt=0), 0)
                                k.box((0, -.0046, -.02), ((w / 4 - .05) * .7, .001, .11), Mat("paper", ["#e8c8a8", "#8ab0c8", "#c8b8a0", "#6a4a3a"][int(g.integers(4))], .4, wear=0, dirt=0), 0, detail=True)
                    for j in range(5):
                        with k.at((j - 2) * w / 5.4, -.12, 1.10, rz=g.uniform(-4, 4)):
                            k.box((0, 0, .02 + .01 * (j % 3)), (.115, .17, .04 + .02 * (j % 3)), Mat("paper" if j % 2 else "plastic", ["#d8d4c8", "#c8302a", "#e0b83a", "#d8d4c8", "#2f7a5a"][j], .6, wear=.1, dirt=.1), .004)
    yf = -R * math.cos(A) - .0305
    if n in (0, 2, 3):
        words(k, ["NEWS", "", "FOG CUP", "FLOWERS"][n], ["ArchivoBlack", "", "Pacifico", "ArchivoBlack"][n], [.20, 0, .22, .16][n], "#e0d0a0", 0, yf, H - .22, [.62, 0, .78, .74][n])
    if n == 2:                                                                             # an espresso machine and cups
        y = yf + .42
        k.box((.05, y, 1.31), (.52, .34, .42), Mat("steel", "#b4b9bb", .2, wear=.1, dirt=.15), .02), k.box((.05, y - .16, 1.20), (.44, .06, .05), BLACK, .006)
        for s in (-.10, .20):
            k.tube([(s, y - .17, 1.30), (s, y - .30, 1.28)], .012, BLACK, 7), k.lathe([(0, 0), (.032, 0), (.032, .03), (0, .03)], CHROME, 12, c=(s, y - .17, 1.29))
        for j in range(7):
            k.lathe([(0, 0), (.028, 0), (.040, .10), (0, .10)], Mat("paper", "#f0ece4", .6, wear=0, dirt=.05), 12, c=(-.36 + .085 * (j % 3), yf + .10 - .09 * (j // 3), 1.10))
        tag(k, "Drip", "3.00", .38, yf - .12, 1.17, .17, "#262a2d")
    if n == 3:                                                                             # flowers in buckets round the front
        for j in range(9):
            t, r = -math.pi / 2 + (j - 4) * .27, R + .30 + .16 * (j % 2)
            x, y = r * math.cos(t), r * math.sin(t)
            k.lathe(fillet([(0, 0), (.095, 0), (.125, .30), (.13, .30), (.118, .29), (.09, .02), (0, .02)], .003), Mat("galv", "#a3a7a8", .45, wear=.2, dirt=.3), 16, c=(x, y, 0))
            bunch(k, (x, y, .30), .135, .22, 13 if j % 3 else 19, j)
    if n == 4:
        k.box((0, yf + .013, 1.60), (.62, .006, .44), WHITE, .002), words(k, "FOR LEASE", "ArchivoBlack", .09, "#b0201c", 0, yf + .0098, 1.68, .52, deep=.0006), words(k, "555-0148", "ArchivoBlack", .08, "#1d1f20", 0, yf + .0098, 1.53, .46, deep=.0006), note(k, 1, (-.24, yf + .012, 1.27), (0, -1, 0), w=.2, rot=8)
    k.prism(cor * 1.10, H, H + .08, G, .012), k.prism(cor * 1.20, H + .08, H + .16, G, .016)
    t = np.linspace(0, TAU, 33)[:-1]
    fl = 1 + .025 * np.abs(np.sin(t * 8))
    k.loft([np.column_stack([R * s * fl * np.cos(t), R * s * fl * np.sin(t), 0 * t + z]) for s, z in ((1.12, H + .16), (1.08, H + .28), (.94, H + .50), (.70, H + .72), (.40, H + .88), (.14, H + .95))], Mat("paint", "#3f6a56" if n != 2 else "#2a3a44", .4, .3, wear=.3, dirt=.5), sharp=35)
    k.lathe(fillet([(0, H + .93), (.13, H + .93), (.09, H + 1.02), (.12, H + 1.12), (.05, H + 1.22), (.012, H + 1.42), (0, H + 1.42)], .01), G, 14)


# ------------------------------------------------------------------ lots, yards and docks
@kind("camera_trailer", 3, {"parking_lot": .8}, "site", scale=(1, 1), lit=True, budget=9000)
def camera_trailer(k):
    """a mast with cameras and a blue light that watches a car park: with solar panels, a dark one with a box on its mast, one with the mast let down. The tongue is at -x"""
    n = k.n
    m = Mat("paint", ["#e6e4dc", "#2b3033", "#d8d4c6"][n], .4, .05, wear=.3, dirt=.5)
    L, W, z = 1.9, 1.05, .46
    k.box((0, 0, z), (L, W, .09), IRON, .006)
    for s in (-1, 1):
        road_wheel(k, (.20, s * (W / 2 + .13), .30), .30, .18, side=s), k.box((.20, s * (W / 2 + .13), z + .19), (.78, .22, .025), IRON, .006)
        for x in (-L * .42, L * .42):                                                      # legs that carry it
            k.tube([(x, s * (W / 2 + .02), z), (x, s * (W / 2 + .30), z)], .025, GALV, 8), k.tube([(x, s * (W / 2 + .30), .02), (x, s * (W / 2 + .30), z + .16)], .020, GALV, 8), k.box((x, s * (W / 2 + .30), .010), (.16, .16, .02), GALV, .002)
        k.beam((-L / 2, s * .32, z), (-L / 2 - .85, 0, z), .07, .07, IRON)
    k.box((-L / 2 - .92, 0, z + .03), (.18, .08, .08), STEEL, .008), k.box((.12, 0, z + .36), (1.34, W * .86, .62), m, .02, (3, 2, 2))
    for s in (-1, 1):
        k.box((.12, s * (W * .43 + .004), z + .36), (1.12, .010, .46), m.but(tint=m.tint * .85), .004), k.box((.62, s * (W * .43 + .012), z + .36), (.03, .016, .08), CHROME, .003)
    words(k, "SITE WATCH", "ArchivoBlack", .11, "#1f4a7a" if n != 1 else "#e8c83a", .02, -(W * .43 + .0095), z + .42, .84), words(k, "VIDEO RECORDING IN PROGRESS", "BarlowCondensed-Bold", .055, "#1d1f20" if n != 1 else "#e6e4dc", .02, -(W * .43 + .0095), z + .27, .84)
    x0 = -L * .34 - .02
    zs = [z, 2.1, 3.7, 5.3] if n != 2 else [z, 2.0, 2.15, 2.3]
    for i in range(3):
        w = .11 - .022 * i
        k.box((x0, 0, (zs[i] + zs[i + 1]) / 2), (w, w, zs[i + 1] - zs[i]), GALV, .004, (1, 1, 3), grain=2), k.box((x0, 0, zs[i + 1] - .03), (w + .03, w + .03, .05), BLACK, .003, detail=True)
    h = zs[-1]
    k.box((x0, 0, h + .02), (.07, 1.0, .06), BLACK, .004)
    for y in (-.42, -.16, .16, .42):                                                       # domes and tubes
        k.tube([(x0, y, h), (x0, y, h - .10)], .014, WHITE, 7)
        if abs(y) > .3:
            k.lathe(fillet([(0, h - .17), (.060, h - .17), (.055, h - .10), (0, h - .10)], .006), WHITE, 16, c=(x0, y, 0)), k.lathe([(0, h - .23), (.028, h - .225), (.050, h - .20), (.055, h - .17), (0, h - .17)], GLASS, 16, c=(x0, y, 0))
        else:
            with k.at(x0, y, h - .14, rx=8, rz=90 if y > 0 else -60):
                k.box((0, -.02, 0), (.07, .22, .07), WHITE, .012), k.box((0, -.132, 0), (.05, .004, .05), GLASS, .002)
    k.lathe(fillet([(0, h + .05), (.07, h + .05), (.066, h + .15), (0, h + .17)], .012), Mat("ceramic", "#2a56d8", .12, wear=0, dirt=.1, glow=True), 16, c=(x0, 0, 0))
    if n != 1:                                                                             # the panels lean back
        t = 20 if n == 0 else 0
        with k.at(.38, 0, z + 1.06, ry=t):
            k.box((0, 0, 0), (1.20, W * 1.45, .035), ALU, .003), k.box((0, 0, .019), (1.15, W * 1.40, .004), Mat("ceramic", "#10182a", .10, wear=0, dirt=.35), 0)
            for i in range(-2, 3):
                k.box((i * .23, 0, .0212), (.006, W * 1.4, .001), ALU, 0, detail=True)
            for y in (-.38, 0, .38):
                k.box((0, y, .0212), (1.15, .006, .001), ALU, 0, detail=True)
        for x in (-.02, .76):
            for y in (-.3, .3):
                k.tube([(x, y, z + .66), (x, y, z + 1.05 - (x - .38) * math.tan(math.radians(t)))], .018, GALV, 7)
    else:
        k.box((x0 - .12, 0, 2.6), (.16, .26, .34), WHITE, .02)


@kind("old_appliance", 7, {"alley": 1.6, "kerb_bulk": 1.4, "encampment": .3}, "electronics", scale=(1, 1), budget=5500)
def old_appliance(k):
    """what stands at the kerb when a kitchen is done: a gas stove, a large refrigerator, a boiler, a dishwasher, an oven for the wall, a yellow stove from the seventies, a refrigerator on its back without a door"""
    n = k.n
    E = Mat("paint", ["#e8e5dc", "#e6e3da", "#d8d4c6", "#e8e5dc", "#1f2022", "#c8a23a", "#dcd8c8"][n], .3, wear=.6, dirt=.7, fade=.15)

    def bar(w, y, z, r=.010, out=.035):
        k.tube([(-w, y, z), (-w, y - out, z), (w, y - out, z), (w, y, z)], r, CHROME, 8)
    if n in (0, 5):
        W, D, H = .76, .66, .91
        k.box((0, 0, .08 + (H - .08) / 2), (W, D, H - .08), E, .010, (3, 2, 3)), k.box((0, .02, .04), (W - .04, D - .06, .08), BLACK, .004), k.box((0, -D / 2 - .014, .50), (W - .03, .03, .46), E, .008), k.box((0, -D / 2 - .030, .52), (W * .56, .004, .22), GLASS, .002), bar(W * .38, -D / 2 - .03, .705)
        k.box((0, -D / 2 - .012, .17), (W - .03, .026, .15), E, .006), k.box((0, D / 2 - .035, H + .09), (W, .07, .20), E, .010), k.box((0, D / 2 - .072, H + .11), (.16, .006, .08), BLACK, .003)
        for i in range(5):
            knob(k, ((i - 2) * .135, -D / 2 - .002, H - .055), .021, .022, BLACK if n == 0 else CHROME)
        for x in (-.18, .18):
            for y in (-.16, .14):
                k.lathe([(0, 0), (.090, 0), (.095, .004), (0, .005)], DARK.but(tint=lin("#2a2623")), 18, c=(x, y, H)), k.lathe([(0, .004), (.032, .004), (.032, .016), (0, .018)], ALU, 12, c=(x, y, H)), ring(k, (x, y, H + .020), .088, .005, IRON, 18, n=5)
                for j in range(4):
                    a = j * TAU / 4 + .4
                    with k.at(x + .055 * math.cos(a), y + .055 * math.sin(a), H + .022, rz=math.degrees(a)):
                        k.box((0, 0, 0), (.075, .008, .010), IRON, .001)
        k.tube(spline([(.2, D / 2, .3), (.24, D / 2 + .08, .2), (.05, D / 2 + .12, .05), (-.2, D / 2 + .10, .02)], 5), .010, Mat("steel", "#c8b45a", .35, wear=.3), 7), note(k, 0, (-.18, -D / 2 - .032, .66), (0, -1, 0), w=.17, rot=4)
    elif n == 1:
        W, D, H = .80, .74, 1.72
        k.box((0, .03, H / 2 + .02), (W, D - .08, H - .04), E, .012, (2, 2, 4)), k.box((0, -.02, .03), (W - .05, D - .16, .06), BLACK, .004)
        for z0, z1 in ((.10, 1.10), (1.125, H - .005)):
            k.box((0, -D / 2 + .035, (z0 + z1) / 2), (W, .07, z1 - z0), E, .016, (2, 1, 3))
        for z0, z1 in ((.72, 1.05), (1.17, 1.42)):
            k.tube([(-W * .40, -D / 2 + .002, z0), (-W * .40, -D / 2 - .042, z0 + .02), (-W * .40, -D / 2 - .042, z1 - .02), (-W * .40, -D / 2 + .002, z1)], .012, E.but(tint=E.tint * .9), 8)
        k.box((0, -D / 2 - .002, .80), (W + .006, .003, .05), Mat("film", "#b8b0a0", .3, wear=0, dirt=.2, cut=False), .001)
        for x, z, c in ((.12, 1.50, "#c8302a"), (.22, 1.44, "#e0b83a"), (.05, 1.38, "#2f5a8a"), (.20, .92, "#3f7a4a")):
            k.box((x, -D / 2 - .001, z), (.045, .005, .035), Mat("plastic", c, .4, wear=.1, dirt=.2), .001)
        note(k, 0, (.08, -D / 2 - .001, 1.27), (0, -1, 0), w=.18, rot=-6)
    elif n == 6:                                                                           # on its back, open; its door beside it
        W, L, H, t = .80, 1.72, .60, .055
        for c, s in (((0, 0, t / 2), (W, L, t)), ((-W / 2 + t / 2, 0, H / 2), (t, L, H)), ((W / 2 - t / 2, 0, H / 2), (t, L, H)), ((0, -L / 2 + t / 2, H / 2), (W, t, H)), ((0, L / 2 - t / 2, H / 2), (W, t, H)), ((0, .28, H / 2), (W - .02, .05, H - .03))):
            k.box(c, s, E, .006)
        for y in (-.42, -.08):
            k.box((0, y, H * .45), (W - .12, .010, H * .74), Mat("ceramic", "#8fa09a", .15, wear=0, dirt=.4), .002)
        for i in range(9):
            k.box(((i - 4) * .055, -.62, H * .60), (.030, .34, .010), WHITE, .002, detail=i % 2 == 1)
        with k.at(.62, -.1, .0, rz=6):
            k.box((.20, 0, .035), (W, L * .60, .07), E, .014, (2, 3, 1)), k.tube([(-.10, .42, .07), (-.10, .42, .11), (-.10, .05, .11), (-.10, .05, .07)], .012, E, 7)
    elif n == 2:
        k.lathe(fillet([(0, .05), (.235, .05), (.255, .07), (.255, 1.42), (.235, 1.45), (0, 1.47)], .012), E, 30)
        for z in (.30, 1.22):
            ring(k, (0, 0, z), .2555, .003, E.but(tint=E.tint * .8), 30, n=5)
        for i in range(3):
            a = i * TAU / 3 + .4
            k.box((.2 * math.cos(a), .2 * math.sin(a), .03), (.05, .05, .06), IRON, .004)
        k.lathe(fillet([(0, 1.47), (.05, 1.47), (.05, 1.50), (.10, 1.50), (.052, 1.55), (.052, 1.62), (0, 1.62)], .003), GALV, 16)
        for x in (-.12, .12):
            k.tube([(x, 0, 1.45), (x, 0, 1.56), (x + .03, .05, 1.64)], .012, Mat("steel", "#a8683a", .4, wear=.4, dirt=.4), 8), k.lathe([(0, 1.46), (.02, 1.46), (.02, 1.49), (0, 1.49)], STEEL, 8, c=(x, 0, 0))
        k.box((0, -.262, .30), (.16, .06, .13), BLACK, .008), k.box((0, -.296, .31), (.045, .014, .045), Mat("plastic", "#b0261e", .4, wear=.2), .008), k.box((0, -.250, .15), (.26, .02, .11), IRON, .004)
        k.box((0, -.2545, .92), (.12, .008, .26), Mat("paper", "#e8dc9a", .6, wear=.2, dirt=.3), .001), words(k, "GAS 40 GAL", "BarlowCondensed-Bold", .028, "#1d1f20", 0, -.2587, 1.0, .10, deep=.0004)
        for i in range(5):
            k.box((0, -.2587, .95 - i * .022), (.09, .001, .005), BLACK, 0, detail=True)
    elif n == 3:
        W, D, H = .60, .60, .86
        for s in (-1, 1):
            k.box((s * (W / 2 - .01), .02, H / 2 + .02), (.02, D - .04, H - .04), GALV, .003)
        k.box((0, D / 2 - .01, H / 2 + .02), (W, .02, H - .04), GALV, .003), k.box((0, .02, .05), (W, D - .04, .08), GALV, .003), k.box((0, .02, H - .01), (W + .004, D - .06, .03), Mat("quilt", "#8a8a86", .95, wear=.1, dirt=.4), .006), k.box((0, .1, .48), (W - .05, .01, .74), DARK.but(tint=lin("#4a4d4e")), 0)
        with k.at(0, -D / 2 + .01, .12, rx=22):                                            # its door hangs open a little
            k.box((0, -.015, .34), (W, .04, .62), E, .010, (2, 1, 2)), k.box((0, -.017, .685), (W, .05, .075), BLACK, .008), k.box((-.05, -.044, .685), (.22, .006, .03), CHROME, .003)
        for i in range(8):
            k.tube([(-.24 + i * .069, -.36, .56), (-.24 + i * .069, .08, .56)], .003, STEEL, 4, detail=i % 2 == 1), k.tube([(-.24 + i * .069, -.36, .56), (-.24 + i * .069, -.36, .66)], .003, STEEL, 4, detail=True)
        k.tube(spline([(.2, D / 2, .12), (.24, D / 2 + .12, .06), (.0, D / 2 + .22, .02), (-.3, D / 2 + .14, .02), (-.36, D / 2 - .1, .02)], 5), .013, Mat("rubber", "#8a8d8f", .7, dirt=.5), 7)
    else:
        W, D, H = .74, .60, 1.28
        k.box((0, .02, H / 2), (W - .04, D - .04, H), GALV, .004, (2, 2, 3)), k.box((0, -D / 2 + .004, H / 2), (W, .02, H + .01), E, .006)
        for z in (.34, .88):
            k.box((0, -D / 2 - .018, z), (W - .03, .035, .48), E, .008), k.box((0, -D / 2 - .037, z - .02), (W * .66, .004, .26), GLASS, .002), bar(W * .38, -D / 2 - .03, z + .19, .011, .04)
        k.box((0, -D / 2 - .008, H - .07), (W - .04, .010, .10), GLASS, .003)
        for x in (-.2, -.1, .1, .2):
            knob(k, (x, -D / 2 - .012, H - .07), .018, .018, CHROME)
        k.tube(spline([(.1, D / 2, 1.0), (.14, D / 2 + .1, .9), (.3, D / 2 + .1, .3), (.36, D / 2 - .1, .02), (.52, 0, .012)], 5), .012, Mat("steel", "#8f9698", .5, wear=.2, dirt=.3), 7)
    k.touch((0, -.3, .3), .35, .9, dirt=True)


@kind("utility_cart", 5, {}, "wheels", scale=(1, 1), budget=14000, coarse=900)
def utility_cart(k):
    """the small electric trucks of the gardeners in the parks and of the porters on the piers: with a bed full of tools and a barrel, a white one for passengers, a three-wheeler with a box, a green one with branches, one for bags. The front looks at -x"""
    n = k.n
    m = Mat("plastic" if n != 2 else "paint", ["#e6e3da", "#e8e6df", "#2f6a4a", "#2f5a3a", "#d8a81e"][n], .35, wear=.35, dirt=.55, fade=.1)
    three = n == 2
    L, W, wb = (3.1, 1.22, 2.1) if n != 1 else (2.7, 1.2, 1.75)
    xf, xr = -wb / 2 - .1, wb / 2 - .1
    for x in (xf, xr):
        for s in (-1, 1) if not (three and x < 0) else (0,):
            road_wheel(k, (x, s * (W / 2 - .11), .245), .245, .19, rim="#c8c8c2", side=s, nuts=5)
    k.box((-.05, 0, .33), (L - .25, W - .46, .12), IRON, .008), k.box((-.40, 0, .43), (1.05, W - .06, .06), RUB, .008)
    with k.at(0, 0, 0, rx=90):                                                             # nose
        k.prism(fillet([(-L / 2, .34), (-L / 2 + .50, .40), (-L / 2 + .56, .46), (-L / 2 + .50, .96), (-L / 2 + .40, .96), (-L / 2 + .06, .80), (-L / 2 - .02, .62)], .05, closed=True), -W / 2 + .07, W / 2 - .07, m, .03)
    for s in (-1, 1):
        with k.at(-L / 2 - .008, s * W * .30, .66, ry=-90):
            k.lathe(fillet([(0, 0), (.062, 0), (.062, .012), (0, .02)], .004), Mat("ceramic", "#e8ecec", .08, wear=0, dirt=.15), 16)
        k.box((-L / 2 + .04, s * W * .40, .56), (.06, .05, .08), Mat("plastic", "#e0861c", .3, wear=0, dirt=.2), .006)
        if not three:
            k.tube(spline([(xf - .30, s * (W / 2 - .04), .36), (xf - .18, s * (W / 2 - .04), .54), (xf + .18, s * (W / 2 - .04), .54), (xf + .30, s * (W / 2 - .04), .36)], 4), .022, BLACK, 6)
    k.box((-L / 2 - .03, 0, .38), (.06, W * .82, .11), BLACK, .02)
    skin = Mat("leather", "#26282a" if n != 1 else "#c8bca0", .5, wear=.3, dirt=.35)
    for x in ((-.10,) if n != 1 else (-.18, .55)):
        k.box((x, 0, .60), (.50, W - .16, .26), m, .03), k.pillow((x, 0, .77), (.48, W - .18, .10), skin, .04, (4, 6, 2), puff=.01)
        with k.at(x + .26, 0, .98, ry=12):
            k.pillow((0, 0, 0), (.09, W - .20, .34), skin, .035, (2, 6, 3), puff=.01)
    with k.at(-L / 2 + .74, -.26, 1.02, ry=-38):
        ring(k, (0, 0, 0), .17, .012, BLACK, 22, n=7), k.box((0, 0, -.01), (.30, .03, .015), BLACK, .004), k.lathe([(0, -.03), (.035, -.03), (.035, .01), (0, .012)], BLACK, 10)
    k.tube([(-L / 2 + .74, -.26, 1.0), (-L / 2 + .46, -.26, .78)], .017, BLACK, 7)
    top, x1 = 1.86, (.34 if n != 1 else 1.10)
    pole = BLACK if n != 2 else m
    for s in (-1, 1):
        k.tube([(-L / 2 + .46, s * (W / 2 - .10), .90), (-L / 2 + .72, s * (W / 2 - .09), top)], .016, pole, 8), k.tube([(x1, s * (W / 2 - .09), .52), (x1, s * (W / 2 - .09), top)], .016, pole, 8)
    k.box(((-L / 2 + .66 + x1) / 2, 0, top + .03), (x1 + L / 2 - .50, W + .04, .055), m, .022, (3, 2, 1))
    k.beam((-L / 2 + .47, 0, .95), (-L / 2 + .58, 0, 1.40), W - .24, .006, Mat("ceramic", "#9fadaf", .05, wear=0, dirt=.3), (1, 0, .3))      # the lower half of the windscreen: glass is grey here, it can't be looked through
    g = np.random.default_rng(n + 3)
    if n == 1:
        k.box((L / 2 - .22, 0, .60), (.40, W - .14, .30), m, .04)
    else:                                                                                  # the bed
        x0, x2, z = .42, L / 2 - .02, .62
        xm = (x0 + x2) / 2
        if n == 2:
            k.box((xm, 0, z + .42), (x2 - x0, W - .02, .92), m, .02, (2, 2, 2)), k.box((x2 + .004, 0, z + .42), (.012, W - .14, .78), m.but(tint=m.tint * .85), .004), k.box((x2 + .014, 0, z + .42), (.02, .10, .03), CHROME, .003), words(k, "PARK CREW", "ArchivoBlack", .12, "#f0ece0", xm, -W / 2 + .0085, z + .52, .80)
        else:
            k.box((xm, 0, z), (x2 - x0, W - .04, .035), Mat("steel", "#5a6062", .5, wear=.6, dirt=.7), .003)
            for s in (-1, 1):
                k.box((xm, s * (W / 2 - .03), z + .14), (x2 - x0, .025, .27), m, .006)
            for x in (x0, x2):
                k.box((x, 0, z + .14), (.025, W - .06, .27), m, .006)
        if n == 0:
            k.lathe(fillet([(0, 0), (.20, 0), (.22, .30), (.20, .58), (0, .58)], .01), Mat("plastic", "#5a6266", .5, wear=.4, dirt=.6), 20, c=(x2 - .28, .28, z + .02))
            for i, (l, t) in enumerate(((1.5, "#a8764a"), (1.45, "#c8a06a"), (1.35, "#2f6fae"), (1.5, "#a8764a"))):
                k.tube([(x0 + .12, -.34 + i * .10, z + .10 + .05 * i), (x0 + .12 + l * .55, -.34 + i * .12, z + .22 + .09 * i), (x0 + .12 + l * .86, -.36 + i * .13, z + .28 + .12 * i)], .015, Mat("wood", t, .7, wear=.3, dirt=.4), 7)
            k.box((x0 + .24, .30, z + .14), (.40, .30, .24), Mat("plastic", "#c8302a", .45, wear=.4, dirt=.4), .02)
        if n == 3:                                                                         # cut branches
            m_ = 120 if not k.lod else 24
            P = np.column_stack([g.uniform(x0 + .1, x2, m_), g.uniform(-W * .38, W * .38, m_), z + .12 + .42 * g.random(m_) ** .8])
            D = np.column_stack([g.normal(.35, .7, m_), g.normal(0, .7, m_), g.normal(.15, .4, m_)])
            for i, l in enumerate(("twig_laurel_0", "twig_coffeeberry_0", "twig_box_0")):
                q = np.arange(m_) % 3 == i
                cards(k, l, P[q], D[q], g.normal(0, .5, (q.sum(), 3)) + [0, 0, 1], g.uniform(.30, .46, q.sum()) * (1 if not k.lod else 1.8), np.ones(3) * g.uniform(.6, 1.05, (q.sum(), 1)), 2, .25)
            for i in range(9):
                p = np.array([g.uniform(x0 + .1, x0 + .6), g.uniform(-.4, .4), z + .1 + .04 * i])
                k.tube([p, p + [g.uniform(.5, .95), g.uniform(-.15, .15), g.uniform(-.02, .12)]], g.uniform(.010, .022), Mat("wood_grey", "#7a6a55", .95, wear=0, dirt=.3), 6)
        if n == 4:
            for i, (x, y) in enumerate(((x0 + .26, -.27), (x0 + .26, .27), (x0 + .72, -.25), (x0 + .74, .28))):
                bag(k, (x, y, z + .03), .24, .46, Mat("film", ["#1c1d1f", "#26282b", "#1c1d1f", "#dcdcd8"][i], .3, wear=0, dirt=.15, cut=False), seed=i + 3, n=(26, 14))
        for s in (-1, 1):
            lamp(k, (x2 + .015, s * (W / 2 - .12), z - .06), (.10, .06), "#a8201c")
    if n in (0, 4):
        k.lathe(fillet([(0, 0), (.055, 0), (.050, .07), (0, .085)], .008), Mat("ceramic", "#e08a1c", .12, wear=0, dirt=.15), 14, c=(.1, 0, top + .058))


@kind("ride_mower", 4, {}, "garden", scale=(1, 1), budget=11000, coarse=800)
def ride_mower(k):
    """mowers one sits on: with a hood and a wheel, one that turns on the spot with two levers, a wide one with three decks for the meadows, an old one under its tarpaulin. The front looks at -x"""
    n = k.n
    m = Mat("paint", ["#b8261e", "#d8a01c", "#2f6a3a", "#b8261e"][n], .35, .1, wear=.4, dirt=.6)
    skin = Mat("leather", "#1f2022", .5, wear=.3, dirt=.3)
    if n == 3:
        def shell(u, v):
            t = u * TAU
            f = np.clip(v / .3125, 0, 1)
            down = np.clip((v - .3125) / .6875, 0, 1)
            x, y = .84 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .55 * f, .47 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .55 * f
            top = np.interp(x, [-.9, -.35, -.2, .15, .45, .9], [.60, .74, 1.02, 1.0, .98, .55]) - .10 * (np.abs(y) / .47) ** 3
            q = 1 + (.12 + .035 * np.sin(t * 13 + 2 * np.sin(t * 3))) * down ** .8
            return np.column_stack([x * q, y * q, top * (1 - down) + .012 + .02 * vnoise(np.column_stack([x, y, down]), .12, 5) * (1 - down)])
        k.grid(shell, 60, 18, Mat("film", "#2f5f8a", .45, wear=.2, dirt=.5, cut=False), closed_u=True, solid=True, sharp=60)
        t = np.linspace(0, TAU, 25)[:-1]
        k.tube(spline(np.column_stack([.92 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .55, .52 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .55, .20 + .012 * np.sin(5 * t)]), 2, closed=True), .006, Mat("canvas", "#d8a83a", .8), 5)
        return
    rim = "#d8c83a" if n != 1 else "#2a2c2e"
    if n in (0, 1):
        rr, rf = (.26, .17) if n == 0 else (.29, .14)
        for s in (-1, 1):
            road_wheel(k, (.48, s * .40, rr), rr, .22, rim=rim, side=s, nuts=5), road_wheel(k, (-.62, s * .36, rf), rf, .14, rim=rim, side=s, nuts=4)
        with k.at(-.02, 0, .10):                                                           # the deck with the knives
            k.prism(rrect(.62, 1.10, .22, 5), .0, .13, m, .02), k.box((.05, 0, .16), (.42, .74, .05), m, .015), k.box((0, .60, .07), (.34, .16, .10), BLACK, .02)
        k.box((0, 0, .30), (1.30, .30, .10), IRON, .008)
        if n == 0:
            with k.at(0, 0, 0, rx=90):
                k.prism(fillet([(-.88, .32), (-.16, .32), (-.16, .70), (-.22, .76), (-.80, .68), (-.90, .56)], .04, closed=True), -.24, .24, m, .03)
            for s in (-1, 1):
                k.box((-.885, s * .13, .52), (.03, .13, .08), Mat("ceramic", "#e8ecec", .08, wear=0, dirt=.2), .01), k.box((-.52, s * .2435, .52), (.40, .004, .12), BLACK, .002), k.box((.48, s * .40, .60), (.60, .24, .04), m, .015)
            k.box((-.885, 0, .42), (.02, .30, .10), BLACK, .003), k.tube([(-.18, 0, .72), (-.06, 0, .92)], .016, BLACK, 7), k.box((.40, 0, .50), (.46, .50, .24), m, .02)
            with k.at(-.05, 0, .93, ry=-32):
                ring(k, (0, 0, 0), .17, .012, BLACK, 20, n=7), k.box((0, 0, 0), (.30, .03, .015), BLACK, .003)
        else:
            k.box((.10, 0, .40), (.80, .62, .10), m, .02), k.box((.62, 0, .56), (.44, .56, .34), BLACK, .03, (2, 2, 2)), k.box((.84, 0, .58), (.03, .44, .24), Mat("steel", "#6a6f70", .5, wear=.3, dirt=.5), .006), k.box((.32, 0, .56), (.30, .40, .22), BLACK, .02)
            for s in (-1, 1):
                k.tube(fillet([(.10, s * .30, .44), (.02, s * .32, .92), (-.02, s * .06, .94)], .05), .014, BLACK, 7), k.tube([(.60, s * .36, .44), (.62, s * .36, 1.42)], .022, BLACK, 8), k.box((.30, s * .33, .60), (.60, .10, .16), m, .03)
            k.tube([(.62, -.36, 1.42), (.62, .36, 1.42)], .022, BLACK, 8)
        x, z = (.36 if n == 0 else .30), .70
    else:
        for x, r, y in ((-.55, .36, .62), (.72, .25, .52)):
            for s in (-1, 1):
                road_wheel(k, (x, s * y, r), r, .26, rim=rim, side=s, nuts=5)
        k.box((.05, 0, .46), (1.65, .52, .16), m, .02), k.box((.72, 0, .74), (.72, .66, .44), m, .05, (2, 2, 2)), k.box((1.085, 0, .74), (.012, .50, .32), BLACK, .003)
        for y, x in ((0, -1.12), (-.92, -.55), (.92, -.55)):                               # three decks
            with k.at(x, y, .09):
                k.prism(rrect(.60, .92 if not y else .62, .16, 4), 0, .12, m, .02), k.box((0, 0, .15), (.30, .30, .08), BLACK, .02)
            k.beam((x + .1, y * .9, .24), (-.45, y * .35, .48), .06, .05, IRON)
        k.box((.10, 0, .66), (.44, .44, .24), BLACK, .02), k.tube([(-.55, 0, .54), (-.38, 0, 1.02)], .03, BLACK, 8)
        with k.at(-.36, 0, 1.04, ry=-30):
            ring(k, (0, 0, 0), .19, .013, BLACK, 20, n=7), k.box((0, 0, 0), (.34, .03, .015), BLACK, .003)
        for s in (-1, 1):
            k.tube([(.44, s * .38, .54), (.44, s * .38, 2.05)], .026, BLACK, 8)
        k.box((.12, 0, 2.08), (1.20, 1.02, .05), m, .025), k.lathe(fillet([(0, 0), (.055, 0), (.050, .07), (0, .085)], .008), Mat("ceramic", "#e08a1c", .12, wear=0, dirt=.15), 14, c=(.4, .3, 2.10))
        x, z = .10, .84
    k.pillow((x, 0, z), (.46, .48, .11), skin, .04, (4, 4, 2), puff=.012)
    with k.at(x + .23, 0, z + .21, ry=10):
        k.pillow((0, 0, 0), (.09, .46, .38), skin, .035, (2, 4, 3), puff=.012)
    k.touch((0, -.4, .1), .4, 1, dirt=True)


@kind("trash_compactor", 3, {"loading_dock": 1.2}, "bins", scale=(1, 1), budget=8000, coarse=700)
def trash_compactor(k):
    """what presses the rubbish of a supermarket: a long green box with a ram, a press for cardboard with a bale in it, an upright one with steps"""
    n = k.n
    P = Mat("paint", ["#2f5a42", "#d8d2c0", "#5a6266"][n], .5, .1, wear=.8, dirt=.85, fade=.2)
    R = Mat("rust", "#6a4a34", .9, wear=.3, dirt=.5)
    if n == 0:
        L, W, H = 5.2, 2.2, 2.3
        k.box((-.75, 0, .22 + (H - .22) / 2), (L - 1.5, W, H - .22), P, .02, (5, 3, 3)), k.box((L / 2 - .78, 0, .22 + .62), (1.5, W * .92, 1.24), P, .02, (2, 3, 2)), k.box((-.75, 0, .11), (L - 1.6, W * .5, .22), R, .01)
        for i in range(6):
            x = -L / 2 + .10 + i * (L - 1.7) / 5
            for s in (-1, 1):
                k.box((x, s * (W / 2 + .045), .22 + (H - .22) / 2), (.09, .09, H - .24), P, .008)
            k.box((x, 0, H + .035), (.09, W + .12, .07), P, .008)
        k.box((L / 2 - .74, 0, 1.75), (.90, W * .80, .62), P, .012), k.box((L / 2 - .74, -W * .40 - .006, 1.72), (.76, .012, .46), DARK, 0), k.box((L / 2 + .02, -.45, .95), (.12, .46, .66), Mat("paint", "#8a8f90", .5, wear=.4, dirt=.6), .01)
        for i, c in enumerate(("#2f8a3a", "#c02a1e", "#e0b02a")):
            k.box((L / 2 + .085, -.58 + i * .13, 1.12), (.02, .05, .05), Mat("plastic", c, .3, wear=.1, dirt=.3), .012)
        for i in range(2):
            k.tube(spline([(L / 2 - .05, .2 + i * .12, .9), (L / 2 + .24, .25 + i * .12, .55), (L / 2 + .18, .3 + i * .1, .10), (L / 2 - .2, .4 + i * .1, .30)], 5), .022, RUB, 7)
        for t, z, w, c in (("KEEP HANDS CLEAR", 1.72, 1.7, "#e8c83a"), ("BAY HAUL 0417", 1.32, 1.4, "#e6e2d6")):
            words(k, t, "ArchivoBlack", .14, c, -L / 2 + .10 + 2.5 * (L - 1.7) / 5, -W / 2 - .0015, z, min(w, (L - 1.7) / 5 - .24))
    else:
        W, D, H = (1.85, .95, 2.75) if n == 1 else (1.5, 1.3, 2.3)
        k.box((0, D / 2 - .04, H / 2), (W, .08, H), P, .006), k.box((0, 0, .06), (W, D, .12), P, .008)
        for s in (-1, 1):
            k.box((s * (W / 2 - .05), 0, H / 2), (.10, D, H), P, .010, (1, 2, 4))
        k.box((0, 0, H - .28), (W, D, .56), P, .012), k.lathe(fillet([(0, H), (.09, H), (.09, H + .55), (.06, H + .58), (0, H + .58)], .006), Mat("paint", "#d8a01c", .45, wear=.5, dirt=.6), 16)
        if n == 1:                                                                         # a bale behind a grid
            g = np.random.default_rng(3)
            k.box((0, 0, 1.55), (W - .24, D - .1, .16), R, .01), k.tube([(0, 0, 1.6), (0, 0, H - .5)], .05, CHROME, 12), k.box((0, .02, .58), (W - .24, D - .14, .92), DARK.but(tint=lin("#3a2f24")), 0)
            t = 1 if not k.lod else 3
            for i in range(24 // t):
                k.box((g.uniform(-.1, .1), -.40 + g.uniform(-.02, .02), .16 + i * .036 * t), (W - .28 - g.uniform(0, .2), .04, .026 * t), Mat("cardboard", ["#a8804f", "#b18a5c", "#98713f"][i % 3], .95, wear=.2, dirt=.4), .003)
            for i in range(6):
                k.box((-W / 2 + .22 + i * .28, -D / 2 - .01, .58), (.025, .03, .98), P, .004)
            for z in (.12, .60, 1.06):
                k.box((0, -D / 2 - .01, z), (W - .1, .035, .04), P, .004)
            words(k, "CARDBOARD ONLY", "ArchivoBlack", .14, "#b0261e", 0, -D / 2 - .0015, H - .26, 1.4)
        else:
            k.box((0, -D / 2 - .01, .87), (W - .16, .05, 1.50), P, .012, (2, 1, 2)), k.box((W * .34, -D / 2 - .04, .8), (.05, .03, .30), STEEL, .006)
            for i in range(3):
                k.box((-W / 2 - .30 + .0 * i, .30 - .25 * i, .66 - .22 * i), (.50, .26, .04), GALV, .004)
                for s in (-1, 1):
                    k.box((-W / 2 - .30 + s * .23, .30 - .25 * i, .33 - .11 * i), (.03, .03, .64 - .22 * i), GALV, .003)
            for s in (-1, 1):
                k.tube([(-W / 2 - .52, .42, .66), (-W / 2 - .52, .42, 1.5), (-W / 2 - .52, -.30, .95), (-W / 2 - .52, -.30, 0)], .02, GALV, 7) if s < 0 else None
            words(k, "TRASH ONLY", "ArchivoBlack", .14, "#e8c83a", 0, -D / 2 - .0015, H - .26, 1.0)
        k.box((W / 2 + .06, -.2, 1.45), (.12, .28, .42), Mat("paint", "#8a8f90", .5, wear=.4, dirt=.6), .01)
        for i, c in enumerate(("#2f8a3a", "#c02a1e")):
            k.box((W / 2 + .125, -.2, 1.52 - i * .13), (.02, .06, .06), Mat("plastic", c, .3, wear=.1, dirt=.3), .012)
    k.touch((0, -.8, .3), .8, 1, dirt=True)


@kind("shore_power", 4, {}, "harbour", scale=(1, 1), budget=4500, coarse=260)
def shore_power(k):
    """what stands at the head of a berth: a white pedestal with sockets, a light and a coiled yellow cable, a box for ropes, both, a cart for luggage. The walk is at -y"""
    n = k.n
    W = Mat("plastic", "#eceae2", .35, wear=.25, dirt=.4)

    def pillar(x):
        with k.at(x, 0, 0):
            k.box((0, 0, .03), (.28, .28, .06), W, .008), k.box((0, 0, .52), (.21, .21, .94), W, .02), k.box((0, 0, 1.04), (.24, .24, .11), Mat("ceramic", "#f4ecc8", .2, wear=0, dirt=.15, glow=True), .02), k.box((0, 0, 1.12), (.26, .26, .05), W, .02)
            for s in (-1, 1):
                k.box((s * .110, 0, .74), (.03, .13, .15), Mat("plastic", "#3a4a5a", .4, wear=.2, dirt=.3), .008)
            k.tube([(0, -.10, .40), (0, -.15, .40), (0, -.155, .36)], .010, CHROME, 7), k.box((0, -.108, .88), (.10, .006, .06), BLACK, .002)
            with k.at(0, -.13, .30, rx=80):                                                # the cable in loops
                for i in range(5):
                    ring(k, (.004 * i, 0, .013 * i), .145 + .006 * (i % 2), .0095, Mat("rubber", "#d8b81e", .6, wear=.1, dirt=.4), 22, n=5)

    def chest(x):
        with k.at(x, 0, 0):
            k.box((0, 0, .24), (.98, .52, .46), W, .03, (3, 2, 2)), k.box((0, 0, .50), (1.02, .56, .07), W, .03), k.box((0, 0, .535), (.86, .42, .03), W, .014), k.box((0, -.282, .46), (.09, .012, .06), CHROME, .003)
            for s in (-.3, .3):
                k.box((s, .27, .47), (.07, .02, .06), STEEL, .003)
    if n in (0, 2):
        pillar(-.62 if n == 2 else 0)
    if n in (1, 2):
        chest(.15 if n == 2 else 0)
    if n == 3:
        with k.at(0, 0, 0, rx=90):
            k.prism(fillet([(-.55, .34), (.48, .34), (.60, .78), (-.68, .78)], .05, closed=True), -.34, .34, Mat("plastic", "#4a5a5e", .5, wear=.4, dirt=.45), .03)
        k.box((-.04, 0, .776), (1.16, .60, .012), DARK.but(tint=lin("#1d2224")), 0)
        for s in (-1, 1):
            wheel(k, (0, s * .40, .28), .28, TYRE, CHROME, CHROME, 14, axis="y"), k.tube([(.45, s * .25, .02), (.45, s * .25, .40)], .015, STEEL, 7), k.tube([(.55, s * .28, .72), (.86, s * .26, .86)], .014, STEEL, 7)
        k.tube([(.86, -.26, .86), (.86, .26, .86)], .014, STEEL, 8), k.tube([(0, -.42, .28), (0, .42, .28)], .012, STEEL, 7)


# ------------------------------------------------------------------ the farmers' market
@kind("farm_table", 7, {"market": 3, "grocery": .5}, "market", scale=(1, 1), budget=12000)
def farm_table(k):
    """a table of the market with one thing on it: honey, eggs, mushrooms in baskets, nuts in boxes, olive oil, pots of jam, soap and lavender. Who buys stands at -y"""
    n = k.n
    g = np.random.default_rng(n + 11)
    W, D, H = 1.5, .74, .76
    cloth = Mat("canvas", ["#e8dcb0", "#7f9a8a", "#6a4a3a", "#b83a2c", "#4a5a3a", "#e6e2d6", "#b8a8d0"][n], .9, wear=0, dirt=.12, cut=False)
    a = np.linspace(0, TAU, 65)
    per = np.array([np.clip(1.32 * np.cos(a), -1, 1) * W / 2, np.clip(1.32 * np.sin(a), -1, 1) * D / 2]).T
    k.box((0, 0, H), (W + .01, D + .01, .012), cloth, .004)

    def skirt(u, v):
        i = np.round(u * 64).astype(int) % 64
        f = 1 + .045 * np.sin(u * TAU * 17 + 1.5 * np.sin(u * TAU * 5)) * v
        return np.column_stack([per[i, 0] * f + np.sign(per[i, 0]) * .006, per[i, 1] * f + np.sign(per[i, 1]) * .006, H - .002 - v * (.60 + .03 * np.sin(u * TAU * 9))])
    k.grid(skirt, 64, 4, cloth.but(cut=True), closed_u=True, sharp=60)
    for x in (-W * .45, W * .45):
        for y in (-D * .40, D * .40):
            k.tube([(x, y, 0), (x, y, H - .01)], .014, IRON, 6)
    z, lid = H + .008, Mat("steel", "#c8a83a", .3, wear=.1, dirt=.1)
    soft = lambda c: Mat("foam", c, .7, wear=0, dirt=.05)  # noqa: E731

    def jar(x, y, z, r, h, c, top=lid, band="#f0ece0"):
        s = 12 if n == 5 else 14
        k.lathe([(0, 0), (r * .94, 0), (r, h * .05), (r, h * .78), (r * .82, h * .87), (0, h * .87)], Mat("ceramic", c, .08, wear=0, dirt=0), s, c=(x, y, z)), k.lathe([(0, h * .87), (r * .90, h * .87), (r * .90, h), (0, h)], top, s, c=(x, y, z))
        k.lathe([(r * 1.01, h * .22), (r * 1.01, h * .62)], Mat("paper", band, .7, wear=0, dirt=.02), s, c=(x, y, z), detail=True)
    if n == 0:
        for i in range(3):                                                                 # steps with jars
            k.box((-.28, .22 - i * .15, z + .045 * (2 - i)), (.86, .15, .09 * (2 - i) + .004), PINE, .003)
            for j in range(8):
                jar(-.28 - .36 + j * .103, .22 - i * .15, z + .09 * (2 - i), .034 + .006 * (i == 0), (.13, .11, .09)[i], ["#c87a1c", "#a85a12", "#d89a2c", "#7a3a0c"][(i + j // 3) % 4])
        k.box((.46, .10, z + .15), (.30, .05, .30), PINE, .004), k.box((.46, .072, z + .15), (.24, .012, .24), soft("#d8a03a"), .003)      # a comb in its frame
        for i in range(9):
            k.lathe(fillet([(0, 0), (.022, 0), (.022, .05), (.010, .075), (0, .08)], .004), Mat("plastic", "#d08a24", .2, wear=0, dirt=0), 10, c=(.30 + .07 * (i % 5), -.12 - .08 * (i // 5), z))
        tag(k, "HONEY", "12.00", -.05, -.30, z + .10, .19), tag(k, "Comb", "18.00", .50, -.02, z + .07, .15)
    elif n == 1:                                                                           # eggs
        for i in range(4):
            x, y = -.50 + (i % 2) * .40, -.16 + (i // 2) * .32
            k.box((x, y, z + .012), (.34, .29, .024), Mat("cardboard", "#8f8a80", .95, wear=0, dirt=.1), .006)
            for u in range(6):
                for v in range(5):
                    c = [("#c8906a", "#b87f58"), ("#ece4d8", "#e4dccc"), ("#9fb8ac", "#c8a888"), ("#c8906a", "#ece4d8")][i][int(g.integers(2))]
                    k.lathe([(0, 0), (.017, .008), (.0215, .024), (.016, .044), (0, .055)], Mat("ceramic", c, .5, wear=0, dirt=0), 8, c=(x - .14 + u * .056, y - .115 + v * .056, z + .016), sharp=180, least=5)
        for i in range(6):
            k.box((.42 + .16 * (i % 2 - .5) * 2, .16 - .02 * i, z + .035 + .07 * (i // 2)), (.29, .11, .068), Mat("cardboard", "#9a948a", .95, wear=0, dirt=.1), .012)
        tag(k, "Pasture eggs", "9 / doz", .40, -.28, z + .09, .22), tag(k, "Blue & brown", "10.00", -.30, -.33, z + .06, .16)
    elif n == 2:                                                                           # mushrooms
        S = {0: ("#d8942c", [(0, -.04), (.006, -.035), (.010, -.01), (.028, .012), (.022, .010), (0, -.002)]), 1: ("#7a5236", [(0, -.03), (.008, -.03), (.008, 0), (.026, .002), (.022, .016), (0, .022)]),
             2: ("#a8a49a", [(0, -.02), (.005, -.02), (.034, .008), (.030, .012), (0, .004)]), 3: ("#e8dcc4", [(0, -.05), (.010, -.045), (.012, 0), (.024, .004), (.018, .03), (0, .036)])}
        for i in range(6):
            x, y = -.50 + (i % 3) * .48, -.17 + (i // 3) * .33
            k.lathe(fillet([(0, 0), (.14, 0), (.185, .09), (.19, .09), (.15, .008), (0, .008)], .003), Mat("wicker", "#a8804a", .8, wear=.1, dirt=.2), 20, c=(x, y, z), sy=.80)
            c, prof = S[(0, 1, 2, 3, 0, 1)[i]]
            for j in range(24 if not k.lod else 9):
                b, r, s = j * 2.39996, .155 * math.sqrt((j + .5) / 24), g.uniform(.8, 1.25)
                with k.at(x + r * math.cos(b), y + .8 * r * math.sin(b), z + .075 + .055 * (1 - (r / .16) ** 2), rx=g.uniform(-60, 60), ry=g.uniform(-60, 60), rz=g.uniform(0, 360)):
                    k.lathe([(p * s, q * s) for p, q in prof], soft(c if i != 5 else "#e0d8c8"), 8, sharp=80)
        for i, t in enumerate((("Chanterelle", "28 / lb"), ("Shiitake", "16 / lb"), ("Oyster", "14 / lb"))):
            tag(k, *t, -.50 + i * .48, -.335, z + .075, .17)
    elif n == 3:                                                                           # nuts and dried fruit
        for i in range(8):
            x, y = -.58 + (i % 4) * .385, -.16 + (i // 4) * .33
            c = ["#a8683a", "#8a5a34", "#c8a878", "#5a2a24", "#d8a03a", "#b88a54", "#3a2420", "#c86a2c"][i]
            k.box((x, y, z + .05), (.35, .28, .10), PINE.but(tint=PINE.tint * g.uniform(.8, 1.1)), .004), k.box((x, y, z + .10), (.32, .25, .01), Mat("soil", c, .8, wear=0, dirt=0, cut=False), 0)
            for j in range(34 if not k.lod else 9):
                s = g.uniform(.8, 1.2) * (.011 if i not in (1, 6) else .016) * (1 if not k.lod else 1.8)
                with k.at(x + g.uniform(-.145, .145), y + g.uniform(-.11, .11), z + .106 + g.uniform(0, .012), rx=g.uniform(-90, 90), rz=g.uniform(0, 360)):
                    k.lathe([(0, -s * 1.3), (s * .8, -s * .5), (s * .85, s * .4), (0, s * 1.4)], Mat("wood", c, .6, wear=0, dirt=0, var=.15), 6, sharp=180, least=4)
        for i, t in enumerate((("Almonds", "11 / lb"), ("Walnuts", "10 / lb"), ("Pistachio", "15 / lb"), ("Dates", "8 / lb"))):
            tag(k, *t, -.58 + i * .385, -.335, z + .085, .16)
    elif n == 4:                                                                           # oil
        for i in range(26):
            p = (-.62 + (i % 13) * .082, .20 - (i // 13) * .13, z)
            k.lathe(fillet([(0, 0), (.030, 0), (.030, .17), (.012, .215), (.012, .26), (0, .262)], .006), Mat("ceramic", "#3a4a1c" if i % 3 else "#26321a", .08, wear=0, dirt=0), 12, c=p), k.lathe([(0, .25), (.014, .25), (.014, .285), (0, .287)], Mat("plastic", "#1d1d1e" if i % 2 else "#a8823a", .4, wear=0), 10, c=p), k.lathe([(.0304, .04), (.0304, .13)], Mat("paper", "#ece4cc", .7, wear=0, dirt=.02), 12, c=p, detail=True)
        for i in range(5):
            k.lathe([(0, -.004), (.052, -.004), (.066, .022), (.060, .022), (.050, .010), (0, .010)], Mat("ceramic", "#ece8dc", .2, wear=0, dirt=.05), 14, c=(-.30 + i * .19, -.18, z + .005)), k.lathe([(0, .0105), (.049, .0105), (.049, .013), (0, .013)], Mat("ceramic", "#a8a02c", .04, wear=0, dirt=0), 14, c=(-.30 + i * .19, -.18, z + .005))
        k.box((-.56, -.18, z + .03), (.22, .15, .06), PINE, .004)
        for i in range(10):
            k.box((-.64 + .018 * i, -.18, z + .072), (.013, .09, .05), soft("#d8b478"), .004)
        tag(k, "Olio nuovo", "24.00", .52, -.24, z + .09, .21), tag(k, "Taste!", "free", .10, -.32, z + .05, .13)
    elif n == 5:                                                                           # jam in rows
        for i in range(4):
            for j in range(10):
                jar(-.63 + j * .092, .26 - i * .13, z, .036, .085, ["#8a1424", "#d8761c", "#4a1a3a", "#c8a02c"][i], [WHITE, lid, WHITE, lid][i])
        for i in range(8):
            for q in range(2):
                jar(.40 + (i % 4) * .092, .20 - (i // 4) * .12, z + .086 * q, .036, .085, ("#8a1424", "#d8761c")[q])
        k.lathe(fillet([(0, -.004), (.115, -.004), (.155, .07), (.15, .07), (.11, .004), (0, .004)], .002), Mat("wicker", "#b08a54", .8, wear=.1, dirt=.1), 18, c=(.55, -.18, z + .005))
        tag(k, "JAMS", "3 for 25", -.20, -.31, z + .08, .22), tag(k, "Apricot", "9.00", .30, -.30, z + .06, .14)
    else:                                                                                  # soap and bunches of lavender
        from recipes_flora import fol
        for i in range(5):
            for j in range(4):
                for h in range(2 if j % 2 == 0 else 1):
                    p = (-.60 + i * .125, .24 - j * .115, z + .018 + .036 * h)
                    k.box(p, (.085, .06, .034), soft(["#d8cca8", "#b8a8d0", "#a8b89a", "#e0b8a8", "#ece4d8"][(i + j) % 5]), .004), k.box(p, (.030, .0615, .0355), Mat("paper", "#ece4cc", .8, wear=0, dirt=.02), .001)
        for i in range(8):
            b = np.array([.16 + .145 * (i % 4), .14 - .24 * (i // 4), z])
            q = 34 if not k.lod else 8
            t, r = np.arange(q) * 2.39996, .032 * np.sqrt((np.arange(q) + .5) / q)
            E = np.column_stack([np.cos(t) * r * 4, np.sin(t) * r * 4, np.ones(q)])
            for s in range(0, q, 2):
                k.tube([b + [r[s] * math.cos(t[s]) * .5, r[s] * math.sin(t[s]) * .5, 0], b + E[s] * .17], .0012, Mat("straw", "#8a9a72", .8, wear=0, dirt=0), 3, detail=True)
            fol(k, b + E * [.17, .17, .15], E, .055, .13, ("#6a5aa0", "#7a6ab4", "#5a4a90"), curl=0, nt=2, seed=20 + i, share=.6), ring(k, b + [0, 0, .07], .020, .004, Mat("canvas", "#c8b48a", .9, wear=0, dirt=0), 12, n=4)
        tag(k, "SOAP", "7.00", -.36, -.32, z + .07, .17), tag(k, "Lavender", "10 a bunch", .38, -.31, z + .07, .2)
