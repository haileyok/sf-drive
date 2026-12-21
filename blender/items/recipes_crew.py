"""The tenth set: what crews leave standing where they open a street or put up a house. Steel boxes for a trench, forms, beams, blocks, hoses with their meter, saws and pumps, the tent over a splice,
lamp posts that wait to be set up, trees in their boxes, sacks of sand as large as a man's reach, kerbs, straw round a drain, and the cooler everybody drinks from."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import bush, crumple, lump, screw
from recipes_corner import BLACK, PINE
from recipes_goods import words
from recipes_site import GALV, PLY, STEEL, STUD, pallet_boards, trailer, tyre, wd

SITE = {"construction": 4, "street_work": 4}
CEMENT = Mat("concrete", "#a9a69c", .92, wear=.3, dirt=.5)
DARK = Mat("paint", "#232527", .5, wear=.4, dirt=.6)
YELLOW, ORANGE = Mat("paint", "#dba61e", .45, wear=.55, dirt=.6, fade=.2), Mat("paint", "#d8641c", .45, wear=.5, dirt=.6, fade=.2)
RUSTY = Mat("rust", "#6e4a34", .85, .3, wear=.2, dirt=.4)


def hose(k, P, r, m, seg=9, n=6, **kw):
    k.tube(spline(P, n if not k.lod else 3), r, m, seg, simplify=False, **kw)


def ibeam(k, a, b, h, w, t, m, web=.7):
    """a rolled beam between two points, its web upright"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    with k.at(*((a + b) / 2), rz=math.degrees(math.atan2(d[1], d[0]))):
        for s in (-1, 1):
            k.box((0, 0, s * (h - t) / 2), (L, w, t), m, .003, grain=0)
        k.box((0, 0, 0), (L, t * web, h - 2 * t), m, 0, grain=0)


def dunnage(k, xs, W, h=.09, m=STUD):
    for x in xs:
        k.box((x, 0, h / 2), (.09, W, h), wd(k, m), .003, grain=1)
    return h


def brush(k, text, size, c, x, y, z, width=None, font="PermanentMarker"):
    words(k, text, font, size, c, x, y, z, width, True, deep=.0006)


# ------------------------------------------------------------------ in the trench
@kind("trench_shield", 3, SITE, "roadwork", scale=(1, 1), budget=5500, coarse=620)
def trench_shield(k):
    """what keeps the walls of a trench apart: a steel box with four spreaders, two plates laid down with their pipes between them, a light one of aluminium with rams"""
    n = k.n
    L, H, W = k.each([(3.05, 1.52, 1.05), (3.05, 1.22, .9), (2.1, 1.35, .85)])
    m = k.each([YELLOW, Mat("paint", "#3a6a92", .5, wear=.8, dirt=.7, fade=.3), Mat("steel", "#b9bcbd", .5, wear=.25, dirt=.6)])
    soiled = lambda V: np.clip((.10 + 1.0 * vnoise(V * [1, 1, .15], .45, 5, 3) - V[:, 2]) / .30, 0, 1)[:, None] * (.72 + .28 * vnoise(V, .06, 9, 2))[:, None]  # noqa: E731
    mud = lambda V: m.tint * (1 - soiled(V)) + lin("#806a50") * soiled(V)  # noqa: E731

    def wall(s):      # s: the side of the earth
        k.box((0, 0, H / 2), (L, .012 if n == 2 else .035, H), m, .003, (14, 1, 9), grain=0, tint=mud)
        for z in ((.12, H * .5, H - .06) if n != 2 else np.linspace(.10, H - .05, 5)):
            k.box((0, -s * .035, z), (L - .02, .06, .10 if n != 2 else .05), m, .006, (5, 1, 1), grain=0, tint=mud)
        for x in (-L / 2 + .06, L / 2 - .06):
            k.box((x, -s * .035, H / 2), (.12, .075, H), m, .006, (1, 1, 5), grain=2, tint=mud)
        for x in (-L * .31, 0, L * .31):      # stiffeners on the side of the earth
            k.box((x, s * (.026 if n != 2 else .012), H * .5), (.07, .018, H - .04), m, .004, (1, 1, 6), grain=2, tint=mud)
        if n != 2:      # eyes to lift it
            for x in (-L * .36, L * .36):
                with k.at(x, 0, H + .02, rx=90):
                    k.lathe([(.035, -.012), (.07, -.012), (.07, .012), (.035, .012), (.035, -.012)], m, 14)
    if n == 1:
        z = dunnage(k, (-1.1, 0, 1.1), 1.5, .10)
        for i in range(2):
            with k.at(.06 * i, .04 * i, z + .05 + i * .20, rx=-90, rz=1.5 * i):
                with k.at(0, 0, -H / 2):
                    wall(1)
            if i == 0:
                for x in (-1.0, 1.0):
                    k.box((x, 0, z + .135), (.09, 1.3, .06), wd(k), .003, grain=1)
        for i in range(4):
            with k.at(-.9 + .05 * i, -.30 + .17 * i, z + .37, ry=90):
                k.lathe([(.040, -.42), (.052, -.42), (.052, .42), (.040, .42)], STEEL if i % 2 else m, 12), k.lathe([(0, -.40), (.04, -.40)], DARK, 12), k.lathe([(.04, .40), (0, .40)], DARK, 12)
    else:
        for s in (-1, 1):
            with k.at(0, s * W / 2, 0):
                wall(s)
        for x in (-L * .40, L * .40):
            for z in (H * .28, H * .80):
                with k.at(x, 0, z, rx=90):
                    if n == 0:
                        k.lathe([(.052, -W / 2 + .06), (.052, W / 2 - .06)], STEEL.but(tint="#77797a"), 14)
                        for s in (-1, 1):
                            k.lathe(fillet([(0, -.004), (.085, -.004), (.085, .02), (.064, .03), (.064, .13), (0, .13)], .004) if s < 0 else fillet([(0, -.13), (.064, -.13), (.064, -.03), (.085, -.02), (.085, .004), (0, .004)], .004), m, 14, c=(0, 0, s * (W / 2 - .07)))
                            k.tube([(0, -.10, s * (W / 2 - .16)), (0, .10, s * (W / 2 - .16))], .010, STEEL, 6, detail=True)
                    else:
                        k.lathe([(0, -W / 2 + .03), (.045, -W / 2 + .03), (.045, .05), (.028, .05), (.028, W / 2 - .03), (0, W / 2 - .03)], STEEL, 14)
        if n == 2:
            hose(k, [(L * .40, -.1, H * .80 + .05), (L * .30, .0, H * .95), (0, .05, H * .72), (-L * .30, .0, H * .95), (-L * .40, -.1, H * .80 + .05)], .009, BLACK, 6)
        k.box((-L * .1, -W / 2 - .021, H * .66), (.46, .004, .20), Mat("paint", "#e9e6dc", .5, wear=.5, dirt=.5), 0)
        words(k, k.each(["TALUS", "", "TALUS LITE"]), "ArchivoBlack", .085, "#1c1d1f", -L * .1, -W / 2 - .0235, H * .685, .40), words(k, "SHORING RENTAL", "Oswald", .035, "#1c1d1f", -L * .1, -W / 2 - .0235, H * .605, .40, True)
    if n == 0:      # a ladder down into it
        with k.at(.35, .10, 0, rx=9):
            for s in (-1, 1):
                k.box((s * .20, 0, 1.15), (.028, .065, 2.3), ORANGE, .003, (1, 1, 5), grain=2)
            for i in range(7):
                k.tube([(-.20, 0, .22 + i * .30), (.20, 0, .22 + i * .30)], .015, STEEL, 7)


# ------------------------------------------------------------------ stores
@kind("form_panels", 5, SITE, "building material", scale=(1, 1), budget=5500, coarse=620)
def form_panels(k):
    """forms for concrete: a pack of panels in steel frames, some leaned together, boards with stakes for a new kerb, round tubes of cardboard for columns, a stack of boards grey with old concrete"""
    n = k.n
    face = Mat("plywood", "#7a5a38", .55, wear=.2, dirt=.6)
    grey = Mat("wood_grey", "#9a9184", .95, wear=.2, dirt=.7)

    def panel(W, H, t=.063):
        """standing on its edge, seen from behind at -y: the ribs"""
        fr = Mat("paint", "#4a6f9c" if n == 0 else "#c23a2a", .5, wear=1, dirt=.7)
        k.box((0, t / 2 - .008, H / 2), (W - .01, .013, H - .01), face, .001, (3, 1, 4), grain=2)
        for x in (-W / 2 + .004, W / 2 - .004):
            k.box((x, 0, H / 2), (.007, t, H), fr, .001, grain=2)
        for z in np.append(np.linspace(.004, H - .004, 5), []):
            k.box((0, -.002, z), (W - .016, t - .006, .007), fr, .001, grain=0)
        for i in range(5 if not k.lod else 0):      # drops of concrete
            with k.at(k.u(-.4, .4) * W, -t / 2 + .010, k.u(.1, .9) * H):
                k.lathe([(k.u(.02, .05), 0), (.01, .012), (0, .013)], CEMENT, 7, sy=.7)
    if n == 0:
        z = dunnage(k, (-.8, .8), .75)
        for i in range(7):
            with k.at(k.u(-.012, .012), -.02, z + .035 + i * .066, rx=-90 if i % 2 else 90, rz=k.u(-.8, .8)):
                with k.at(0, 0, -.30, ry=0):
                    with k.at(0, 0, .30, ry=90):
                        with k.at(0, 0, -1.22):
                            panel(.60, 2.44)
        for x in (-.7, .7):
            k.tube([(x, -.32, z), (x, -.325, z + .47), (x, .325, z + .47), (x, .32, z)], .009, Mat("canvas", "#d8b02a", .8, wear=0, dirt=.4), 4, flat=.12, up=(1, 0, 0))
    elif n == 1:
        for i in range(4):
            with k.at(-.35 + .62 * (i % 2) + .05 * (i // 2), .32 - .11 * i, .0, rx=-(12 + 1.8 * i), rz=k.u(-3, 3)):
                panel(.61, 1.22 if i % 2 else 1.52)
        k.box((0, .47, .55), (1.7, .06, .10), wd(k), .003, grain=0)
        for x in (-.75, .75):
            k.beam((x, .50, .02), (x, .50, 1.05), .09, .045, wd(k), (0, 1, 0), .003), k.beam((x, .52, .75), (x, 1.05, .03), .09, .04, wd(k), (1, 0, 0), .003)
    elif n == 2:      # a kerb is to be here: two boards on edge, stakes, spreaders, the string
        for y, h in ((-.10, .16), (.10, .30)):
            k.box((0, y, h / 2), (3.0, .038, h), wd(k, grey if y > 0 else STUD), .003, (8, 1, 1), grain=0)
            for x in (-1.3, -.45, .42, 1.3):
                s = 1 if y > 0 else -1
                k.box((x, y + s * .036, .22), (.04, .034, .46 + k.u(-.04, .06)), wd(k), .003, (1, 1, 2), grain=2)
        for x in (-.9, .1, 1.0):
            k.box((x, 0, .30 if x == .1 else .175), (.04, .30, .035), wd(k), .003, grain=1)
        k.tube([(-1.45, .15, .42), (0, .15, .414), (1.45, .15, .42)], .0016, Mat("canvas", "#e0408a", .8, wear=0), 3)
        for y in np.linspace(-1.35, 1.35, 3):
            k.tube([(y - .45, 0, .08), (y + .45, .01, .09)], .008, RUSTY, 6)
    elif n == 3:
        card = Mat("cardboard", "#a98556", .75, wear=.1, dirt=.35)
        for x, y, r, L, lie in ((-.30, .12, .20, 2.4, 0), (.18, .20, .15, 2.4, 0), (.05, -.28, .20, 1.2, 0), (.62, -.10, .15, 1.6, 0)):
            with k.at(x, y, 0, rx=k.u(-1, 1), ry=k.u(-1, 1), rz=k.u(0, 90)):
                k.lathe([(r - .007, L), (r - .007, .01), (r, .0), (r, L), (r - .007, L)], card, 24), k.lathe([(0, .3), (r - .007, .3)], Mat("soil", "#1a140e", dirt=0, wear=0), 16, detail=True)
                a = np.linspace(0, 1, 26)
                for q in (0, .5):      # the seam that winds round it
                    k.tube(np.column_stack([(r + .0006) * np.cos((a * 1.6 + q) * TAU), (r + .0006) * np.sin((a * 1.6 + q) * TAU), a * (L - .02) + .01]), .0022, card.but(tint=card.tint * .72), 3, caps=False, simplify=False, detail=True)
                with k.at(rz=-90):
                    words(k, "COLUMN FORM", "Oswald", r * .34, "#2a4f7a", 0, -r * 1.01, L * .62, r * 1.05, True)
    else:
        z = dunnage(k, (-1.0, 0, 1.0), .8, .09)
        for j in range(6):
            for i in range(3):
                h, w = .038, .235
                L = 2.4 + k.u(-.25, .15)
                if j == 5 and i == 2:
                    continue
                m = wd(k, grey if k.chance(.7) else STUD)
                scum = lambda V, m=m, s=j * 3 + i: m.tint * (1 + (vnoise(V * [1, 1, 3], .25, s, 2) > .58)[:, None] * (lin("#b7b3a8") / np.maximum(m.tint, .02) - 1) * .8)  # noqa: E731
                k.box((k.u(-.06, .06), (i - 1) * .25 + k.u(-.006, .006), z + .02 + j * .041), (L, w, h), m, .003, (9, 2, 1), grain=0, tint=scum)
        for i in range(7):      # a heap of stakes on them
            with k.at(k.u(-.5, .5), k.u(-.18, .18), z + .275 + .02 * (i % 3), rz=k.u(-14, 14), ry=k.u(-2, 2)):
                k.box((0, 0, 0), (.62, .036, .022), wd(k), .002, grain=0)


@kind("steel_beams", 5, SITE, "building material", scale=(1, 1), budget=4500, coarse=560)
def steel_beams(k):
    """beams on blocks: with red primer, rusty, galvanised channels, square tubes with their numbers in chalk, one large one alone"""
    n = k.n
    red, L = Mat("paint", "#7c2f26", .75, wear=.45, dirt=.5), k.each([3.6, 3.4, 3.0, 3.4, 4.2])
    m = k.each([red, RUSTY, GALV.but(tint=lin("#c6caca"), dirt=.2), red.but(tint="#8a8d8f"), RUSTY.but(tint="#5a4438")])
    z = dunnage(k, (-L * .34, L * .34), k.each([.95, 1.0, .8, .8, .55]), .10)
    if n in (0, 1):
        h, w = (.25, .15) if n == 0 else (.20, .20)
        for j, c in enumerate((4, 3) if n == 0 else (4, 2)):
            for i in range(c):
                q = m.but(tint=m.tint * k.u(.85, 1.12))
                e = k.u(-.12, .12)
                ibeam(k, (-L / 2 + e, (i - (c - 1) / 2) * (w + .03), z + h / 2 + j * (h + .045)), (L / 2 + e, (i - (c - 1) / 2) * (w + .03) + k.u(-.01, .01), z + h / 2 + j * (h + .045)), h, w, .013, q)
                if n == 0:
                    i or brush(k, ["B2-14", "B2-15", "B3-02", "B3-07"][(i + j) % 4], .055, "#efece2", k.u(-.6, .6), (i - (c - 1) / 2) * (w + .03) - .0055, z + h / 2 + j * (h + .045) - .02, .32)
            if j == 0:
                dz = z + h
                for x in (-L * .3, L * .3):
                    k.box((x, 0, dz + .022), (.07, .8, .042), wd(k), .003, grain=1)
    elif n == 2:      # channels, nested
        for j in range(3):
            for i in range(4):
                y, q, e = (i - 1.5) * .19, z + .006 + j * .085, k.u(-.05, .05)
                k.box((e, y, q), (L, .15, .007), m, .001, grain=0)
                for s in (-1, 1):
                    k.box((e, y + s * .073, q + .036), (L, .007, .07), m, .001, grain=0)
        for x in (-L * .2, L * .22):
            k.tube([(x, -.38, z), (x, -.38, z + .27), (x, .38, z + .27), (x, .38, z)], .012, STEEL, 4, flat=.1, up=(1, 0, 0))
    elif n == 3:
        for j in range(3):
            for i in range(5 - j):
                w, y, q, e = .125, (i - (4 - j) / 2) * .13, z + .063 + j * .127, k.u(-.10, .10)
                p = rrect(w, w, .014, 2)
                with k.at(e, y, q, ry=90):
                    k.prism(p, -L / 2, L / 2, m.but(tint=m.tint * k.u(.8, 1.1)), 0, [rrect(w - .016, w - .016, .008, 2)[::-1]], grain=2)
                    k.box((0, 0, 0), (w - .017, w - .017, L - .5), Mat("soil", "#0b0b0b", dirt=0, wear=0), 0, detail=True)
        brush(k, "COL. A-4", .07, "#f2efe6", -.4, -.327, z + .042, .42), brush(k, "3RD FL", .06, "#f2efe6", .75, -.327, z + .042, .30)
    else:
        ibeam(k, (-L / 2, 0, z + .23), (L / 2, 0, z + .23), .46, .19, .02, m)
        for x in (-L / 2 + .012, -.6, .75, L / 2 - .012):      # end plates and stiffeners
            k.box((x, 0, z + .23), (.018 if abs(x) > 1 else .012, .186, .42), m, .001)
        for s in (-1, 1):
            for y in (-.06, .06):
                for q in (.10, .23, .36):
                    screw(k, (s * (L / 2 - .002), y, z + q), (s, 0, 0), .012, STEEL)
        brush(k, "T/STL 41'-6\"", .09, "#f2efe6", -1.25, -.0072, z + .20, .85), brush(k, "G7", .13, "#e8d23a", .1, -.0072, z + .19, .26)


@kind("old_beams", 4, {"construction": 4, "alley": 1}, "building material", scale=(1, 1), budget=4200, coarse=520)
def old_beams(k):
    """heavy timber: beams taken out of an old house with their nails, new ones in the maker's film, sleepers, short blocks for shoring"""
    n = k.n
    g = np.random.default_rng((k.seed, 1))
    if n == 0:
        z = dunnage(k, (-1.0, 1.0), .95, .09)
        m = Mat("wood_grey", "#7a5c40", .9, wear=.3, dirt=.55, var=.14)
        for j, c in enumerate((4, 3, 1)):
            for i in range(c):
                w = .19
                q, e, y = wd(k, m), g.uniform(-.25, .25), (i - (c - 1) / 2) * .215 + g.uniform(-.01, .01)
                L = 2.9 + g.uniform(-.5, .3)
                with k.at(e, y, z + w / 2 + j * (w + .004), rz=g.uniform(-1, 1)):
                    with k.warp(lump(.010, .3, int(g.integers(99)))):
                        k.box((0, 0, 0), (L, w, w), q, .010, (9, 2, 2), grain=0)
                    k.box((g.uniform(-.8, .8), -w / 2 - .002, 0), (.09, .012, .07), Mat("soil", "#1e150c", dirt=0, wear=0), 0, detail=True)      # a mortise
                    for h in range(4):
                        x = g.uniform(-1.2, 1.2)
                        k.tube([(x, 0, w / 2 - .004), (x + .01, .004, w / 2 + .035), (x + .03, .01, w / 2 + .05)], .0022, RUSTY, 4, detail=True)
    elif n == 1:
        z = dunnage(k, (-1.1, 0, 1.1), .75, .09)
        wrap = Mat("film", "#dfe3e0", .35, wear=0, dirt=.35)
        for i, y in enumerate((-.24, 0, .24)):
            h = [.40, .40, .30][i]
            k.box((.05 * i, y, z + h / 2), (3.2, .135, h), Mat("wood_finish", "#c89a5c", .5, wear=0, dirt=.2), .006, (6, 1, 2), grain=0)
            with k.warp(lump(.006, .22, i)):
                k.box((.05 * i - .15, y, z + h / 2), (2.7, .147, h + .012), wrap, .006, (16, 1, 3))
            for q in np.linspace(.05, h - .04, 7) if not k.lod else ():
                k.box((.05 * i + 1.601, y, z + q), (.0012, .134, .003), Mat("wood", "#5a3c1e", dirt=0, wear=0), 0, detail=True)
        for x in (-.95, .15):
            words(k, "GRANDFIR LAMINATED", "ArchivoBlack", .075, "#2f6a4a", x, -.3165, z + .20, .98), words(k, "KEEP DRY   THIS SIDE UP", "Oswald", .035, "#2f6a4a", x, -.3165, z + .11, .7, True)
    elif n == 2:
        m = Mat("wood_grey", "#4a3c30", .95, wear=.25, dirt=.6, var=.16)
        for j, c in enumerate((4, 3, 2)):
            for i in range(c):
                with k.at(g.uniform(-.07, .07), (i - (c - 1) / 2) * .27 + g.uniform(-.015, .015), .09 + j * .182, rz=g.uniform(-2, 2)):
                    with k.warp(lump(.014, .25, int(g.integers(99)))):
                        k.box((0, 0, 0), (2.45, .23, .178), wd(k, m), .012, (9, 2, 2), grain=0)
                    for x in (-.72, .72):
                        k.box((x, 0, .090), (.20, .19, .010), RUSTY, .003, detail=True)
    else:      # a crib of short blocks
        m = Mat("wood_grey", "#a58a62", .9, wear=.25, dirt=.55, var=.14)
        for j in range(5):
            for i in (-1, 1):
                with k.at(rz=90 * (j % 2)):
                    k.box((g.uniform(-.03, .03), i * .30 + g.uniform(-.01, .01), .07 + j * .141), (.92, .14, .14), wd(k, m), .005, (3, 1, 1), grain=0)
        with k.at(.70, -.15, .07, rz=24):
            k.box((0, 0, 0), (.92, .14, .14), wd(k, m), .005, (3, 1, 1), grain=0), k.box((.05, .20, 0), (.88, .14, .14), wd(k, m), .005, (3, 1, 1), grain=0), k.box((.02, .10, .141), (.80, .14, .14), wd(k, m), .005, (3, 1, 1), grain=0)


@kind("block_pallet", 5, SITE, "building material", scale=(1, 1), budget=6500, coarse=560)
def block_pallet(k):
    """a pallet of concrete blocks, red bricks in straps, split stone, blocks half used with the film torn off, white bricks"""
    n = k.n
    pallet_boards(k)
    z0 = .1285
    film = Mat("film", "#e2e6e4", .28, wear=0, dirt=.3)
    if n in (0, 3):
        c, w, d, h = Mat("concrete", "#a7a49b", .95, wear=.25, dirt=.45), .397, .194, .194
        for j in range(5 if n == 0 else 3):
            for a in range(3):
                for b in range(5):
                    if n == 3 and j == 2 and (b < 2 or a == 2 and b < 4):
                        continue
                    x, y, q = (a - 1) * .402, (b - 2) * .198, c.but(tint=c.tint * k.u(.88, 1.1))
                    if j == (4 if n == 0 else 2) or n == 3 and j == 1 and b < 3:      # the holes show from above only
                        k.prism([(-w / 2 + x, -d / 2 + y), (w / 2 + x, -d / 2 + y), (w / 2 + x, d / 2 + y), (-w / 2 + x, d / 2 + y)], z0 + j * .197, z0 + j * .197 + h, q, .003,
                                [rrect(.155, .125, .02, 2, x + s * .092, y)[::-1] for s in (-1, 1)] if not k.lod else ())
                    else:
                        k.box((x, y, z0 + j * .197 + h / 2), (w, d, h), q, .003)
        if n == 3:
            with k.at(.98, -.12, 0, rz=20):
                k.box((0, 0, .097), (w, d, h), c, .003)
            with k.warp(lump(.03, .2, 4)):
                k.grid(lambda u, v: ((u - .5) * 1.28, -.51 - .05 * np.sin(v * 4) - .05 * v, z0 + .30 * (1 - v) * (1 + .3 * np.sin(u * 9)) + .01), 22, 5, film, thick=.0012)
    else:
        c, w, d, h, a, b, J = [None, (Mat("terracotta", "#8c5244", .9, wear=.15, dirt=.4, var=.1), .203, .092, .057, 5, 10, 12), (Mat("concrete", "#b7a488", .95, wear=.35, dirt=.4, var=.12), .30, .20, .10, 4, 5, 7), None,
                               (Mat("terracotta", "#d9d3c6", .85, wear=.1, dirt=.4, var=.05), .203, .092, .057, 5, 10, 11)][n]
        for j in range(J):
            for i in range(a):
                for l in range(b):
                    if 0 < i < a - 1 and 0 < l < b - 1 and j < J - 1:      # what nobody sees
                        continue
                    if n == 1 and j == J - 1 and i + l * .3 > 5.2:
                        continue
                    k.box(((i - (a - 1) / 2) * (w + .006) + k.u(-.003, .003), (l - (b - 1) / 2) * (d + .004), z0 + (j + .5) * (h + .0015)), (w, d, h), c.but(tint=c.tint * k.u(.78, 1.16)), 0 if n != 2 else .008)
        X, Y, Z = a * (w + .006) / 2, b * (d + .004) / 2, z0 + J * (h + .0015) + .002
        k.box((0, 0, (z0 + Z) / 2), (X * 2 - .02, Y * 2 - .02, Z - z0 - .02), c.but(tint=c.tint * .5), 0)
        if n != 2:
            for x in (-.3, .3):
                k.tube([(x, -Y - .001, z0 - .02), (x, -Y - .001, Z), (x, Y + .001, Z), (x, Y + .001, z0 - .02)], .009, Mat("plastic", "#2a4f8a" if n == 1 else "#1d1e20", .4, wear=0, dirt=.2), 4, flat=.12, up=(1, 0, 0))
        k.box((X * .45, -Y - .002, z0 + .48), (.22, .002, .15), Mat("paper", "#ece9df", .8, wear=0, dirt=.2), 0), words(k, k.each(["", "KILN 9", "ASHLAR", "", "CHALK"]), "ArchivoBlack", .04, "#23262a", X * .45, -Y - .0035, z0 + .485, .18, True)


@kind("window_crate", 4, {"construction": 5, "loading_dock": 1}, "building material", scale=(1, 1), budget=5500, coarse=620)
def window_crate(k):
    """new windows on an A of timber: in film with stickers, bare frames with crosses of tape, one large pane alone, doors in cardboard corners"""
    n = k.n
    for x in (-.85, .85):      # the stand
        k.box((x, 0, .05), (.09, 1.0, .09), wd(k), .003, grain=1)
        for s in (-1, 1):
            k.beam((x, s * .20, .09), (x, s * .035, 1.55), .09, .04, wd(k), (1, 0, 0), .003)
        k.box((x, 0, .75), (.04, .22, .09), wd(k), .003, grain=1)
    for z in (.62, 1.48):
        for s in (-1, 1):
            k.box((0, s * (.20 - (z - .09) / 1.46 * .165 + .032), z), (1.95, .035, .09), wd(k), .003, grain=0)
    glass = Mat("ceramic", "#3c4a50", .06, wear=0, dirt=.05, var=.02)
    lean = math.degrees(math.atan(.165 / 1.46))

    def pane(w, h, t, c, tape=False, bars=0, door=False):
        fr = Mat("paint", c, .35, wear=.05, dirt=.25)
        f = .07 if not door else .11
        for s in (-1, 1):
            k.box((s * (w / 2 - f / 2), 0, h / 2), (f, t, h), fr, .003, grain=2), k.box((0, 0, h / 2 + s * (h / 2 - f / 2)), (w - 2 * f, t, f), fr, .003, grain=0)
        k.box((0, 0, h / 2), (w - 2 * f + .01, t * .4, h - 2 * f + .01), glass, 0)
        for i in range(bars):
            k.box((0, 0, h * (i + 1) / (bars + 1)), (w - 2 * f, t * .8, .03), fr, .002)
        if tape:
            for s in (-1, 1):
                a = math.degrees(math.atan2(h - 2 * f, w - 2 * f))
                with k.at(0, -t * .2 - .0012, h / 2, ry=s * a):
                    k.box((0, 0, 0), (math.hypot(w - 2 * f, h - 2 * f) * .97, .0008, .035), Mat("paper", "#4a86b8", .7, wear=0, dirt=.1), 0)
        else:
            k.box((w * .12, -t * .2 - .0016, h * .66), (.20, .001, .26), Mat("paper", "#eceae2", .7, wear=0, dirt=.1), 0)
            words(k, k.each(["LUMEN", "", "LUMEN", "THRESH"]), "ArchivoBlack", .036, "#c43a22", w * .12, -t * .2 - .0024, h * .66 + .07, .16, True)
            for i in range(4):
                k.box((w * .12 - .01 * (i % 2), -t * .2 - .0024, h * .66 + .02 - .03 * i), (.15 - .03 * (i % 3), .0006, .006), Mat("paint", "#33373b", .6, wear=0), 0, detail=True)
    for s in (1, -1):
        N = k.each([3, 3, 1, 2])
        with k.at(0, 0, 0, rz=0 if s < 0 else 180):
            for i in range(N):
                with k.at(k.u(-.05, .05), -.268 - i * .085, .098, rx=-lean):
                    if n == 0:
                        w, h = [1.5, 1.2, 1.35][i], [1.35, 1.5, 1.2][i]
                        pane(w, h, .07, "#e8e6de")
                        with k.warp(lump(.010, .3, i + 5 * (s > 0))):
                            k.box((0, 0, h / 2), (w + .012, .082, h * .45), Mat("film", "#cfd8d8", .2, wear=0, dirt=.1), .004, (12, 1, 6))
                    elif n == 1:
                        pane([.9, 1.1, .75][i], [1.5, 1.45, 1.3][i], .07, "#2a2d2f", True, i % 2)
                    elif n == 2:
                        pane(1.9, 1.62, .05, "#8f9294", True)
                    else:
                        pane(.86 + .04 * i, 1.62, .045, ["#a3401f", "#2f4f5a"][i], False, 2, True)
                        for a in (-1, 1):
                            for z in (.0, 1.62):
                                k.box((a * .40, 0, z + (.07 if z == 0 else -.065)), (.17, .062, .16), Mat("cardboard", "#b08a5a", .85, wear=0, dirt=.2), .003)


# ------------------------------------------------------------------ water, saws, paint
@kind("hydrant_meter", 4, {"street_work": 4}, "roadwork", scale=(1, 1), budget=6000, coarse=560)
def hydrant_meter(k):
    """water for a site: a meter on a stand with a check valve, its hose laid along the kerb; one with a coil of hose on it; a standpipe with four taps; a roll of blue hose with its brass"""
    n = k.n
    brass, blue = Mat("steel", "#b48a3c", .35, wear=.2, dirt=.4), Mat("canvas", k.each(["#c9b98a", "#b8402c", "#4a6a86", "#3a5f8a"]), .8, wear=.2, dirt=.6)

    def coil(x, y, z, r0, turns, r=.030, flat=.45):
        a = np.linspace(0, turns * TAU, int(turns * 18) + 1)
        k.tube(np.column_stack([x + (r0 + a / TAU * r * 2.15 * flat) * np.cos(a), y + (r0 + a / TAU * r * 2.15 * flat) * np.sin(a), np.full(len(a), z + r)]), r, blue, 7, flat=flat, up=(0, 0, 1), simplify=False)
        q = r0 + turns * r * 2.15 * flat
        with k.at(x + q, y + .02, z + r, rx=90):
            k.lathe(fillet([(0, -.10), (.034, -.10), (.034, -.05), (.045, -.045), (.045, .02), (0, .02)], .004), brass, 12)
    if n in (0, 1):
        z = .52
        for a in range(3):
            t = a * TAU / 3 + .5
            k.tube([(.06 * math.cos(t), .06 * math.sin(t), z - .06), (.32 * math.cos(t), .32 * math.sin(t), .015)], .014, GALV, 7), k.box((.33 * math.cos(t), .33 * math.sin(t), .008), (.09, .09, .014), GALV, .003)
        with k.at(0, 0, z, ry=90):      # the pipe with its flanges
            k.lathe([(0, -.42), (.032, -.42), (.032, -.30), (.062, -.30), (.062, -.27), (.036, -.27), (.036, -.14), (.062, -.14), (.062, -.11), (.040, -.10), (.040, .10), (.062, .11), (.062, .14), (.036, .14), (.036, .40), (0, .40)], brass, 16)
        k.lathe(fillet([(0, -.055), (.085, -.055), (.085, .06), (.070, .085), (0, .085)], .012), Mat("paint", "#2f5a86" if n == 0 else "#5a6a3a", .4, wear=.4, dirt=.4), 20, c=(-.0, 0, z + .03))
        k.lathe([(0, .117), (.055, .117), (.055, .121), (0, .121)], Mat("ceramic", "#e6e8e4", .1, wear=0, dirt=.1), 18, c=(0, 0, z))
        with k.at(-.33, 0, z + .03):      # the wheel of the valve
            k.tube([(0, 0, 0), (0, 0, .14)], .008, STEEL, 6), k.tube(circle(.065, 16, .14), .009, Mat("paint", "#b8281c", .4, wear=.5, dirt=.3), 6, closed=True)
            for a in (0, 90):
                with k.at(0, 0, .14, rz=a):
                    k.box((0, 0, 0), (.12, .012, .008), Mat("paint", "#b8281c", .4, wear=.5, dirt=.3), .002)
        k.box((.0, -.088, z + .02), (.09, .003, .05), Mat("steel", "#b9bcbd", .3), .001), words(k, "MTR 0417", "RobotoCondensed", .018, "#1c1d1f", 0, -.0905, z + .012, .07, True)
        if n == 0:
            hose(k, [(.42, 0, z), (.60, -.02, z - .05), (.82, -.05, .16), (1.10, -.02, .034), (1.6, .06, .032), (2.2, -.05, .032), (2.8, .03, .032)], .030, blue, 8, flat=.75, up=(0, 0, 1))
            hose(k, [(-.42, 0, z), (-.58, .03, z - .06), (-.72, .10, .14), (-1.0, .08, .034), (-1.5, .0, .032)], .030, blue, 8)
        else:
            coil(.62, .12, 0, .10, 5), hose(k, [(.42, 0, z), (.52, .0, z - .04), (.60, -.10, .2), (.74, -.22, .034), (.95, .10, .032)], .030, blue, 8)
    elif n == 2:
        k.box((0, 0, .02), (.5, .5, .04), GALV, .004), k.tube([(0, 0, .04), (0, 0, 1.05)], .030, GALV, 12), k.lathe(fillet([(0, 1.05), (.036, 1.05), (.036, 1.09), (0, 1.10)], .006), GALV, 12)
        for a, z in ((0, .80), (90, .88), (180, .80), (270, .88)):
            with k.at(0, 0, z, rz=a):
                k.tube(fillet([(0, 0, 0), (.13, 0, 0), (.15, 0, -.07)], .02), .013, brass, 8), k.tube([(.09, 0, .012), (.09, 0, .045)], .006, brass, 6), k.box((.09, 0, .05), (.018, .07, .010), Mat("paint", "#b8281c", .4, wear=.4), .003)
        g = Mat("rubber", "#2f7a4a", .5, wear=0, dirt=.4)
        for j, (a0, tilt) in enumerate(((0, 0), (2, .008), (4, .016))):
            t = np.linspace(0, TAU * 1.9, 40)
            k.tube(np.column_stack([.42 + (.23 + .012 * j) * np.cos(t + a0), -.10 + (.22 + .01 * j) * np.sin(t + a0), .014 + .016 * j + .012 * (t / TAU)]), .011, g, 6, simplify=False)
        hose(k, [(.15, 0, .73), (.17, 0, .55), (.24, -.06, .2), (.34, -.2, .03), (.52, -.3, .06)], .011, g, 6)
    else:
        coil(0, 0, 0, .06, 8, .034, .30)
        with k.at(.30, -.36, 0, rz=30):
            coil(0, 0, .0, .05, 6, .034, .30)
        k.box((-.33, -.30, .02), (.26, .034, .03), Mat("paint", "#b8281c", .4, wear=.6, dirt=.4), .006), k.box((-.45, -.27, .02), (.05, .09, .03), Mat("paint", "#b8281c", .4, wear=.6, dirt=.4), .008)


@kind("concrete_saw", 4, {"street_work": 4}, "roadwork", scale=(1, 1), budget=7500, coarse=700)
def concrete_saw(k):
    """a saw that is walked along a line in the road, blade under a guard, water tank; look 2 a grinder with its vacuum, look 3 a drill on a post for cores with three cores beside it"""
    n = k.n
    m = Mat("paint", k.each(["#d8641c", "#2f62a0", "#dba61e", "#c23a2a"]), .4, wear=.5, dirt=.7, fade=.15)
    if n < 3:
        for x, r in ((-.26, .10), (.30, .075)):
            for s in (-1, 1):
                tyre(k, (x, s * .19, r), r, .05, "#3a3c3e", "y", 18)
        k.box((0, 0, .21), (.86, .34, .05), m, .008, (4, 2, 1))
        k.box((-.02, .0, .37), (.40, .30, .26), DARK, .02), k.box((-.02, 0, .52), (.34, .26, .08), Mat("paint", "#d6d3ca" if n != 1 else "#c23a2a", .35, wear=.3, dirt=.5), .02)
        for i in range(7):
            k.box((-.12 + .035 * i, -.152, .38), (.010, .008, .15), Mat("steel", "#8a8c8c", .5), 0, detail=True)
        k.lathe(fillet([(0, 0), (.032, 0), (.032, .025), (0, .03)], .005), BLACK, 12, c=(.08, .05, .56))
        if n != 2:
            with k.at(.24, -.24, .26, rx=90):      # the guard and as much of the blade as shows
                k.prism([(.27 * math.cos(t), .27 * math.sin(t)) for t in np.linspace(-.25, math.pi + .25, 20)], -.035, .035, m, .010)
                k.lathe([(0, -.003), (.255, -.003), (.255, .003), (0, .003)], STEEL.but(rough=.25), 32)
                k.lathe(fillet([(0, -.05), (.05, -.05), (.05, .05), (0, .05)], .006), STEEL, 12)
            k.box((.24, -.24, .003), (.62, .006, .004), Mat("soil", "#1c1a18", dirt=0, wear=0), 0)
            hose(k, [(.24, -.24, .55), (.20, -.10, .62), (.0, .02, .70), (-.16, .04, .74)], .008, Mat("rubber", "#3a7ab0", .4, wear=0), 6)
        else:
            k.lathe(fillet([(0, .012), (.17, .012), (.17, .07), (.12, .13), (0, .13)], .012), m, 22, c=(.42, 0, 0))
            hose(k, [(.42, .10, .11), (.45, .35, .30), (.10, .52, .42), (-.35, .62, .55)], .028, BLACK, 9)
            with k.at(-.45, .70, 0):
                k.lathe(fillet([(0, .10), (.19, .10), (.19, .52), (.20, .53), (.20, .62), (.12, .74), (0, .74)], .012), Mat("steel", "#b9bcbd", .35, wear=.2, dirt=.4), 24)
                for a in range(3):
                    t = a * TAU / 3
                    k.lathe([(0, -.03), (.035, -.03), (.035, .03), (0, .03)], BLACK, 12, c=(.17 * math.cos(t), .17 * math.sin(t), .04))
        if n != 2:
            k.loft([np.column_stack([rrect(.20 * s, .28 * s, .04, 3), np.full(16, z)]) for z, s in ((.58, .95), (.60, 1), (.82, 1), (.84, .9))], Mat("plastic", "#e6e4da", .4, wear=0, dirt=.35), sharp=50)
        for s in (-1, 1):
            k.tube(fillet([(-.30, s * .15, .24), (-.52, s * .17, .74), (-.92, s * .19, .98)], .07), .015, m, 9), k.tube([(-.80, s * .183, .91), (-.94, s * .191, .99)], .021, BLACK, 9)
        k.box((-.55, 0, .77), (.05, .36, .12), DARK, .008), k.lathe([(0, 0), (.016, 0), (.016, .02), (0, .022)], Mat("plastic", "#c81e14", .3, wear=0), 10, c=(-.57, .10, .83))
        if n == 0:      # the wheel in front that keeps to the line
            k.tube([(.42, 0, .24), (.92, 0, .20)], .010, STEEL, 7), tyre(k, (.95, 0, .05), .05, .02, "#8a8c8c", "y", 14)
    else:
        k.box((0, 0, .03), (.42, .26, .03), m, .004), k.box((-.05, 0, .55), (.05, .07, 1.04), GALV, .003, grain=2)
        for x in (-.17, .17):
            for y in (-.09, .09):
                k.lathe([(0, .0), (.012, .0), (.012, .07), (0, .07)], STEEL, 8, c=(x, y, 0))
        k.box((.05, 0, .72), (.15, .12, .14), DARK, .012)
        with k.at(.16, 0, 0):
            k.lathe(fillet([(0, .62), (.055, .62), (.062, .66), (.062, .92), (.05, .97), (0, .97)], .012), m, 18), k.lathe([(0, .13), (.050, .13), (.050, .56), (.03, .57), (.03, .62), (0, .62)], STEEL.but(rough=.3), 20)
            for a in (0, 1):
                k.lathe([(.0502, .13 + a * .02), (.0512, .135 + a * .02), (.0502, .14 + a * .02)], YELLOW, 20, detail=True)
        for a in range(3):
            with k.at(-.05, -.07, .80, rx=90):
                t = a * TAU / 3 + .3
                k.tube([(0, 0, 0), (.17 * math.cos(t), .17 * math.sin(t), .03)], .008, STEEL, 6), k.lathe([(0, -.0), (.017, 0), (.017, .06), (0, .06)], BLACK, 9, c=(.17 * math.cos(t), .17 * math.sin(t), .03))
        for i, (x, y, L, up) in enumerate(((.44, -.16, .24, 1), (.56, .02, .17, 1), (.48, .16, .26, 0))):
            q = Mat("concrete", ["#9a958a", "#a8a295", "#8f8a80"][i], .9, wear=0, dirt=.1, var=.2)
            with k.at(x, y, 0 if up else .048, rx=0 if up else 90, rz=0 if up else 25):
                k.lathe(fillet([(0, 0), (.047, 0), (.047, L), (0, L)], .002), q, 18, tint=lambda V, q=q: q.tint * (.72 + .55 * (vnoise(V, .018, 3, 2) > .5)[:, None]))
        hose(k, [(.2, .05, .60), (.25, .22, .5), (.1, .42, .06), (-.3, .46, .012), (-.7, .40, .012)], .010, Mat("rubber", "#d8b02a", .5, wear=0, dirt=.3), 6)


@kind("line_striper", 3, {"street_work": 3}, "roadwork", scale=(1, 1), budget=7000, coarse=700)
def line_striper(k):
    """the machine that paints lines, with its pail and gun; look 1 a kettle on wheels for hot paint; look 2 stencils of an arrow and a bicycle leaning at a stack of white pails"""
    n = k.n
    if n == 2:
        st = Mat("plastic", "#cfc8ac", .55, wear=0, dirt=.8, dust=.5, cut=False)
        for x, z in ((-.30, 0), (.02, 0), (.33, 0), (-.14, .375), (.18, .375)):
            with k.at(x, .20 + k.u(-.02, .02), z, rz=k.u(0, 360)):
                k.lathe(fillet([(0, 0), (.135, 0), (.148, .345), (.153, .345), (.153, .365), (0, .368)], .003), Mat("plastic", "#e8e6df", .4, wear=0, dirt=.3), 22)
                k.lathe([(.1395, .10), (.1455, .27)], Mat("paper", ["#d8a81e", "#2f6a4a", "#d8a81e", "#e0ddd2", "#d8a81e"][int(abs(x) * 10) % 5], .6, wear=0, dirt=.2), 22, detail=True)
        arrow = [(-.10, .15), (-.10, .78), (-.27, .78), (0, 1.12), (.27, .78), (.10, .78), (.10, .15)]
        with k.at(-.12, -.04, .008, rx=80):
            k.prism([(-.40, 0), (.40, 0), (.40, 1.25), (-.40, 1.25)], -.003, .003, st, 0, [np.array(arrow)[::-1]])
        with k.at(.36, -.12, .008, rx=78, rz=9):
            ring = lambda x, r: np.column_stack([x + r * np.cos(np.linspace(0, TAU, 18)[:-1]), .34 + r * np.sin(np.linspace(0, TAU, 18)[:-1])])  # noqa: E731
            k.prism([(-.42, 0), (.42, 0), (.42, .92), (-.42, .92)], -.003, .003, st, 0, [ring(-.20, .13), ring(.20, .13), np.array([(-.16, .50), (.0, .50), (.05, .62), (.13, .62), (.13, .66), (.02, .66), (-.03, .54), (-.16, .54)])])
        return
    m = Mat("paint", k.each(["#2f62a0", "#dba61e"]), .4, wear=.5, dirt=.7, fade=.15)
    if n == 0:
        for s in (-1, 1):
            tyre(k, (-.28, s * .26, .20), .20, .08, "#3a3c3e", "y", 24)
        tyre(k, (.52, 0, .14), .14, .07, "#3a3c3e", "y", 20)
        for s in (-1, 1):
            k.tube(fillet([(.52, s * .055, .14), (.42, s * .08, .34), (.0, s * .16, .32), (-.40, s * .18, .34), (-.74, s * .20, .96)], .06), .015, m, 9), k.tube([(-.66, s * .195, .82), (-.76, s * .20, .99)], .021, BLACK, 9)
        k.box((-.05, 0, .35), (.62, .34, .025), m, .004)
        k.box((-.18, 0, .52), (.28, .28, .28), DARK, .025), k.box((-.18, 0, .69), (.24, .22, .07), Mat("paint", "#c23a2a", .35, wear=.3, dirt=.4), .02)
        with k.at(.17, .0, .365):
            k.lathe(fillet([(0, 0), (.135, 0), (.148, .33), (.153, .33), (.153, .35), (.140, .35), (.128, .02), (0, .02)], .003), Mat("plastic", "#e8e6df", .4, wear=0, dirt=.35), 24)
            k.lathe([(0, .25), (.139, .25)], Mat("paint", "#f2f1ec", .2, wear=0, dirt=0), 20)
            hose(k, [(.02, 0, .25), (.02, 0, .45), (-.10, .02, .52), (-.28, .0, .36)], .013, STEEL, 8)
        k.tube([(.10, -.17, .33), (.10, -.38, .30)], .010, STEEL, 7), k.box((.10, -.38, .22), (.05, .04, .20), STEEL, .006), k.lathe([(0, 0), (.012, .0), (.018, .05), (0, .05)], BLACK, 8, c=(.10, -.38, .07))
        hose(k, [(-.2, -.10, .6), (-.05, -.26, .72), (.10, -.36, .52), (.10, -.38, .33)], .007, BLACK, 6)
        k.box((-.05, -.38, .0032), (1.9, .10, .002), Mat("paint", "#edece6", .6, wear=.1, dirt=.1), 0)
        k.tube([(.58, 0, .30), (.95, 0, .30)], .006, STEEL, 5), k.tube([(.95, 0, .30), (.95, 0, .03)], .003, Mat("canvas", "#e0408a", .7), 4)
    else:
        trailer(k, 1.7, .9, m, .40, .7)
        k.box((0, 0, .47), (1.6, .8, .05), DARK, .004)
        with k.at(-.25, 0, .5):
            k.lathe(fillet([(0, 0), (.36, 0), (.36, .72), (.33, .78), (0, .80)], .02), Mat("steel", "#9a9c9a", .45, wear=.3, dirt=.7), 28), k.lathe([(.362, .16), (.372, .18), (.372, .22), (.362, .24)], m, 28)
            k.lathe(fillet([(0, .80), (.14, .80), (.14, .86), (0, .87)], .008), DARK, 18), k.tube([(.1, 0, .87), (.16, 0, .92), (.22, 0, .87)], .008, STEEL, 5)
            k.tube([(-.2, .2, .76), (-.2, .2, 1.18)], .045, Mat("rust", "#5a4a40", .8), 12)
            drip = Mat("paint", "#f0efe8", .5, wear=0, dirt=.15)
            for i in range(6):
                t = -1.9 + .16 * i + k.u(-.05, .05)
                k.tube([(.362 * math.cos(t), .362 * math.sin(t), .74), (.365 * math.cos(t), .365 * math.sin(t), .74 - k.u(.1, .4))], .012, drip, 5, flat=.4)
        for y in (-.2, .12):
            with k.at(.48, y, .5):
                k.lathe(fillet([(0, 0), (.14, 0), (.15, .06), (.15, .46), (.09, .56), (.05, .58), (0, .58)], .02), Mat("paint", "#d9d6cc", .45, wear=.4, dirt=.6), 20), k.lathe([(.05, .58), (.08, .58), (.08, .68), (.05, .68)], Mat("paint", "#d9d6cc", .45, wear=.4), 14)
        for i in range(5):
            k.box((.05 + .015 * (i % 2), -.31, .53 + .055 * i), (.36, .22, .05), Mat("film", "#e9e8e2", .5, wear=0, dirt=.3), .02, (2, 1, 1))
        for s in (-1, 1):
            k.tube([(-.80, s * .38, .5), (-.80, s * .38, .95), (.80, s * .38, .95), (.80, s * .38, .5)], .014, m, 7)


@kind("trash_pump", 4, {"street_work": 4, "construction": 2}, "roadwork", scale=(1, 1), budget=7000, coarse=700)
def trash_pump(k):
    """a pump in its cage with a ribbed hose in and a flat one out; one on wheels; a small one in a bucket; hoses thrown in a heap"""
    n = k.n
    rib = Mat("rubber", k.each(["#33553f", "#1c1d1f", "#1c1d1f", "#33553f"]), .55, wear=0, dirt=.6)
    flat = Mat("canvas", k.each(["#3d6490", "#a84a38", "#3d6490", "#c9b98a"]), .75, wear=.1, dirt=.6)

    def ribbed(P, r):
        S = spline(P, 7)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
        N = max(8, int(L[-1] / (.022 if not k.lod else .1)))
        t = np.linspace(0, L[-1], N)
        Q = np.column_stack([np.interp(t, L, S[:, i]) for i in range(3)])
        k.tube(Q, r * (1 + (.07 * (np.arange(N) % 2) if not k.lod else 0)), rib, 9, simplify=False)
        return Q
    if n < 2:
        m = k.each([ORANGE, Mat("paint", "#dba61e", .4, wear=.4, dirt=.6)])
        W, D, H, z = (.70, .50, .56, .0) if n == 0 else (1.0, .6, .7, .30)
        for y in (-D / 2, D / 2):
            k.tube(fillet([(-W / 2, y, z + .03), (-W / 2, y, z + H), (W / 2, y, z + H), (W / 2, y, z + .03)], .06, 3, closed=True), .016, DARK, 8, closed=True)
        for x in (-W / 2 + .08, W / 2 - .08):
            for q in (.03, H):
                k.tube([(x, -D / 2, z + q), (x, D / 2, z + q)], .014, DARK, 7)
        k.box((W * .16, 0, z + H * .45), (W * .42, D * .62, H * .55), Mat("paint", "#d6d3ca", .4, wear=.3, dirt=.5), .03), k.box((W * .16, 0, z + H * .80), (W * .38, D * .55, H * .18), m, .025)
        k.lathe(fillet([(0, 0), (.03, 0), (.03, .02), (0, .024)], .004), BLACK, 12, c=(W * .22, .05, z + H * .89))
        with k.at(-W * .20, 0, z + H * .40, ry=90):
            k.lathe(fillet([(0, -.10), (.15, -.10), (.17, -.06), (.17, .05), (.12, .09), (0, .09)], .015), m, 22)
        with k.at(-W * .20 - .10, 0, z + H * .40, ry=-90):
            k.lathe([(0, 0), (.05, 0), (.05, .10), (.058, .10), (.058, .13), (0, .13)], STEEL, 14)
        k.tube([(-W * .20, 0, z + H * .6), (-W * .20, 0, z + H * .98)], .045, m, 12)
        a, b = (-W * .20 - .22, 0, z + H * .40), (-W * .20, 0, z + H * .98)
        ribbed([a, (a[0] - .25, .02, a[2] - .03), (a[0] - .55, .12, .14), (a[0] - .85, .10, .06), (a[0] - 1.25, -.06, .055)], .050)
        hose(k, [b, (b[0], -.10, b[2] + .10), (b[0] + .06, -.34, b[2] - .15), (b[0] + .10, -.52, .16), (b[0] + .3, -.60, .02), (b[0] + .9, -.52, .018), (b[0] + 1.6, -.60, .018)], .050, flat, 10, flat=.42, up=(0, 0, 1))
        if n == 1:
            for s in (-1, 1):
                tyre(k, (.15, s * (D / 2 + .08), .20), .20, .09, "#d6d3ca", "y", 22)
            k.tube([(.15, -D / 2 - .08, .20), (.15, D / 2 + .08, .20)], .018, DARK, 7), k.box((-.35, 0, .16), (.04, .05, .30), DARK, .003)
            for s in (-1, 1):
                k.tube(fillet([(W / 2, s * .2, z + .30), (W / 2 + .28, s * .2, z + .42), (W / 2 + .42, s * .2, z + .42)], .05), .014, DARK, 7)
    elif n == 2:
        k.lathe(fillet([(0, 0), (.135, 0), (.150, .35), (.155, .35), (.155, .37), (.142, .37), (.128, .015), (0, .015)], .003), Mat("plastic", "#e0702a", .45, wear=0, dirt=.6), 24)
        with k.at(.02, .01, .05, ry=7):
            k.lathe(fillet([(0, 0), (.085, 0), (.095, .03), (.095, .22), (.07, .30), (.04, .32), (0, .32)], .008), Mat("steel", "#8d9092", .4, wear=.3, dirt=.5), 18), k.tube([(-.05, 0, .32), (-.05, 0, .42), (.05, 0, .42), (.05, 0, .32)], .008, BLACK, 6)
            k.tube([(.06, .04, .28), (.09, .05, .42)], .028, STEEL, 10)
        hose(k, [(.13, .06, .46), (.22, .08, .56), (.36, .05, .34), (.46, -.02, .06), (.75, -.10, .020), (1.3, .02, .018), (1.9, -.06, .018)], .036, flat, 9, flat=.45, up=(0, 0, 1))
        hose(k, [(-.02, .02, .40), (-.10, .0, .50), (-.26, -.04, .30), (-.32, -.16, .02), (-.6, -.12, .010), (-.8, .15, .010), (-1.1, .1, .010)], .007, Mat("rubber", "#d8901c", .5, wear=0, dirt=.3), 6)
    else:
        g = np.random.default_rng((k.seed, 1))
        for j in range(3):
            t = np.linspace(0, TAU * 1.45, 9)
            r = .42 - .05 * j
            P = np.column_stack([r * np.cos(t + j * 2.1) * (1 + .08 * g.normal(size=9)) + .05 * j, r * .8 * np.sin(t + j * 2.1) * (1 + .08 * g.normal(size=9)), .052 + .098 * j + .045 * np.linspace(0, 1, 9)])
            Q = ribbed(P, .046)
            for e, d in ((Q[0], Q[0] - Q[2]), (Q[-1], Q[-1] - Q[-3])):
                d = d / np.linalg.norm(d)
                k.tube([e - d * .02, e + d * .05, e + d * .051, e + d * .10], [.052, .052, .062, .062], STEEL, 12)
