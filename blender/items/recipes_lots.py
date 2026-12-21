"""Parking lots and petrol stations: wheel stops, pumps, price signs, machines that take the money, booths, arms and height bars; and what stands in squares: sculptures, painted hearts, telescopes, maps."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise3
from itemparts import lump

GALV = Mat("galv", "#a5a8a8", .5, wear=.3, dirt=.45)
STEEL = Mat("steel", "#b4b7b8", .3, wear=.2, dirt=.35)
BLACK = Mat("paint", "#17181a", .45, wear=.4, dirt=.4)
CONCRETE = Mat("concrete", "#a09c94", .9, wear=.3, dirt=.6)
RUBBER = Mat("rubber", "#1c1c1d", .85, wear=.4, dirt=.7)
GLASS = Mat("plastic", "#0d1113", .06, wear=0, dirt=.07)      # the smoothest surface there is: what mirrors shows every wave


def pc(c, rough=.4, wear=.35, fade=.2):
    return Mat("paint", c, rough, wear=wear, dirt=.42, fade=fade)


def bolts(k, w, d, z=.012, r=.009):
    for x in (-w, w):
        for y in (-d, d):
            k.lathe(fillet([(0, 0), (r, 0), (r, .012), (0, .014)], .002), GALV, 7, c=(x, y, z), detail=True)


def screen(k, x, z, w, h, y, c="#a9d4dc"):
    """a lit display on a front that faces -y"""
    k.box((x, y - .004, z), (w + .03, .01, h + .03), Mat("plastic", "#121315", .25, wear=.1, dirt=.3), .003)
    k.box((x, y - .0095, z), (w, .002, h), Mat("ceramic", lin(c) * .30, .08, wear=0, dirt=.2, glow=True), 0)


def words(k, text, font, size, c, x, y, z, width=None, detail=False, glow=False, deep=.0015):
    """raised words on a front that faces -y; y is the front"""
    with k.at(x, y, z, rx=90):
        k.letters(text, font, size, deep, Mat("paint", c, .45, wear=.3, dirt=.3, glow=glow), width=width, detail=detail)


@kind("wheel_stop", 5, {}, "parking", scale=(1, 1), budget=900, coarse=90)
def wheel_stop(k):
    """what a tyre rolls up to: 0 concrete, 1 yellow once, 2 rubber with yellow bands, 3 broken, the iron shows, 4 a timber"""
    if k.n == 4:
        k.box((0, 0, .075), (1.9, .15, .15), Mat("wood_grey", "#6f6558", .95, wear=.5, dirt=.7, var=.1), .01, (6, 1, 1), grain=0)
        return
    m = [CONCRETE, Mat("paint", "#c79a1e", .7, wear=.95, dirt=.6), RUBBER, CONCRETE.but(tint="#948f86")][k.n]
    L = 1.83
    P = [(-.075, 0), (.075, 0), (.075, .035), (.045, .105), (-.045, .105), (-.075, .035)]
    pieces = [(-L / 2, L / 2)] if k.n != 3 else [(-L / 2, .28), (.33, L / 2)]
    for i, (a, b) in enumerate(pieces):
        q = np.array(fillet(P, .012, 2, closed=True))
        n = max(2, int((b - a) / .16))
        ring = []
        for t in np.linspace(0, 1, n):
            e = 1 - .10 * (t in (0, 1))
            ring.append(np.column_stack([np.full(len(q), a + (b - a) * t), q[:, 0] * e, q[:, 1] * e]))
        with k.at(0, 0, 0, rz=0 if not i else 7), k.warp(lump(.006 if k.n != 2 else .001, .1, k.n * 3 + i)):
            k.loft(ring, m)
    if k.n == 3:
        for y, z in ((-.03, .04), (.03, .055)):
            k.tube([(.2, y, z), (.31, y + .01, z + .012), (.42, y, z - .004)], .006, Mat("rust", "#6a3a22", .9), 6)
    if k.n == 2:
        for x in (-.62, 0, .62):
            for s in (-1, 1):
                with k.at(x, 0, 0):
                    k.add(np.array([(-.10, s * .0765, .036), (.10, s * .0765, .036), (.10, s * .0465, .1055), (-.10, s * .0465, .1055)]) + [0, s * .0015, .0006], [[0, 1, 2, 3] if s < 0 else [3, 2, 1, 0]], Mat("paint", "#d8a81c", .5, wear=.6, dirt=.5), solid=False)
    for x in (-.6, .6):
        k.lathe([(.014, .1), (.014, .108), (0, .110)], Mat("rust", "#5a3a2a", .8), 8, c=(x, 0, 0), detail=True)


@kind("gas_pump", 4, {}, "petrol", scale=(1, 1), budget=8000, coarse=620)
def gas_pump(k):
    """a dispenser on its island, both sides alike: 0 and 1 of today, 2 old and boxy, 3 out of order with a hood over the handles"""
    a, b, name = k.each([("#e8e6e0", "#1f5d8c", "BAYLINE"), ("#2b2e33", "#d9831c", "SUNDOG"), ("#c9c4b6", "#a8322a", "HALYARD"), ("#e8e6e0", "#1f5d8c", "BAYLINE")])
    A, B = pc(a), pc(b)
    k.prism(fillet([(-.95, -.46), (.95, -.46), (.95, .46), (-.95, .46)], .42, 8, closed=True), 0, .14, CONCRETE, .012)
    k.prism(fillet([(-.955, -.465), (.955, -.465), (.955, .465), (-.955, .465)], .42, 8, closed=True), .02, .12, Mat("paint", "#c9a227", .6, wear=.8, dirt=.6), 0)
    with k.at(0, 0, .14):
        H = 1.75 if k.n != 2 else 1.42
        k.box((0, 0, .45), (.92, .50, .9), A, .02, (3, 2, 3))
        k.box((0, 0, .9 + (H - .9) / 2), (.92, .40, H - .9), B if k.n != 2 else A, .025, (3, 2, 3))
        if k.n != 2:
            for s in (-1, 1):
                k.box((s * .53, 0, (H + .36) / 2), (.14, .46, H + .36), A, .025, (1, 2, 4))
            k.box((0, 0, H + .27), (1.2, .46, .26), B, .03, (4, 2, 1))
        else:
            k.box((0, 0, H + .12), (.94, .44, .22), B, .02, (4, 2, 1))
        for f in (0, 180):
            with k.at(rz=f):
                words(k, name, "ArchivoBlack", .10, "#f3efe4", 0, -.2305 if k.n != 2 else -.2205, H + (.27 if k.n != 2 else .12), .85, glow=True)
                screen(k, -.16, 1.42 if k.n != 2 else 1.18, .36, .20, -.2, "#c9d8b0")
                for i, t in enumerate(("31.07", "6.214")):
                    words(k, t, "Inter", .042, "#0c0e0c", -.13, -.2105, (1.46 if k.n != 2 else 1.22) - i * .075, detail=True)
                k.box((.24, -.203, 1.30 if k.n != 2 else 1.1), (.22, .012, .34), BLACK, .006)          # the card reader and its keys
                for i in range(4):
                    for j in range(3):
                        k.box((.24 + (j - 1) * .045, -.212, (1.36 if k.n != 2 else 1.16) - i * .04), (.034, .01, .028), STEEL, .003, detail=True)
                k.box((.24, -.214, 1.19 if k.n != 2 else .99), (.09, .02, .03), Mat("plastic", "#c8c5bc", .4), .004)
                for i, (c, t, pr) in enumerate((("#2f6b3c", "87", "4.89"), ("#24477a", "89", "5.09"), ("#9a2b24", "91", "5.29"))):
                    x = -.29 + i * .2
                    k.box((x, -.255, 1.08 if k.n != 2 else .84), (.17, .012, .12), Mat("paint", c, .35, wear=.3, dirt=.3), .004)
                    words(k, t, "ArchivoBlack", .055, "#f1eee4", x, -.2615, 1.095 if k.n != 2 else .855)
                    words(k, pr, "Inter", .02, "#f1eee4", x, -.2615, 1.04 if k.n != 2 else .80, detail=True)
                # the nozzles hang at the side in their boots, the hoses fall in a loop
                n = 1 if k.n != 2 else 2
                for i in range(n):
                    x = (.53 if k.n != 2 else .38 - .76 * i)
                    z = 1.05 if k.n != 2 else .72
                    k.box((x, -.25, z), (.10, .05, .26), BLACK, .015)
                    with k.at(x, -.30, z + .02, rx=-22):
                        k.box((0, -.01, .03), (.035, .05, .16), Mat("plastic", ["#2f6b3c", "#1a1b1d"][i], .5, wear=.5, dirt=.5), .014)
                        k.tube(spline([(0, .0, -.05), (0, .015, -.12), (0, .055, -.19)], 3), .011, STEEL, 8)
                        k.tube(fillet([(0, -.045, .10), (0, -.09, .06), (0, -.085, -.03), (0, -.03, -.05)], .02), .007, STEEL, 6)
                    e = -1 if i else 1
                    top = H + .1 if k.n != 2 else 1.15
                    k.tube(spline([(x, -.315, z + .12), (x + e * .06, -.36, z + .02), (x + e * .11, -.42, .42), (x + e * .16, -.36, .22), (x + e * .12, -.27, .55), (x + e * .04, -.25, top)], 6), .0125, RUBBER, 8)
                if k.n == 3:
                    with k.at(.53, -.31, 1.06):
                        k.pillow((0, 0, 0), (.17, .16, .30), Mat("film", "#c9a21c", .5, wear=0, dirt=.3), .04, (4, 4, 5), puff=.02, noise=.012)
                    words(k, "SORRY", "PermanentMarker", .04, "#1d1d1d", .53, -.395, 1.08, .13)
                    with k.at(-.16, -.214, 1.42, ry=-4):
                        k.box((0, 0, 0), (.21, .002, .28), Mat("paper", "#e9e5d8", .9, wear=0, dirt=.25), 0)
                    words(k, "OUT OF", "Inter", .03, "#a02a22", -.16, -.2155, 1.46, .16), words(k, "ORDER", "Inter", .03, "#a02a22", -.16, -.2155, 1.41, .16)
    for s in (-1, 1):  # posts at the ends of the island
        k.tube(fillet([(s * .78, -.30, .1), (s * .78, -.30, .78), (s * .78, .30, .78), (s * .78, .30, .1)], .10, 5), .045, Mat("paint", "#c9a227", .5, wear=.7, dirt=.5), 11)


@kind("price_sign", 3, {}, "petrol", scale=(1, 1), budget=14000, coarse=560, lit=True)
def price_sign(k):
    """the board with the prices: 0 a slab at the street, 1 on two posts, 2 high on one post, both sides alike"""
    a, b, name = k.each([("#1f5d8c", "#f0ede4", "BAYLINE"), ("#d9831c", "#2b2e33", "SUNDOG"), ("#a8322a", "#ece7d8", "HALYARD")])
    W, H, z0 = k.each([(1.5, 3.4, .25), (2.0, 2.3, 1.5), (2.3, 2.5, 4.4)])
    A, B = pc(a), pc(b)
    if k.n == 0:
        k.box((0, 0, .13), (1.8, .6, .26), CONCRETE, .02)
    for x in ((), (-.7, .7), (0,))[k.n]:
        r = .07 if k.n == 1 else .13
        k.lathe([(r, 0), (r, z0 + .02)], GALV if k.n == 1 else pc("#d9d6cc"), 16, c=(x, 0, 0))
        k.box((x, 0, .02), (r * 4, r * 4, .04), GALV, .004)
    k.box((0, 0, z0 + H / 2), (W, .30, H), B, .035, (3, 1, 5))
    k.box((0, 0, z0 + H - .36), (W + .012, .312, .70), A, .036, (3, 1, 1))
    for f in (0, 180):
        with k.at(rz=f):
            words(k, name, "ArchivoBlack", .24, "#f6f2e6", 0, -.1575, z0 + H - .36, W * .84, glow=True, deep=.006)
            rows = [("REGULAR", "4.89"), ("PLUS", "5.09"), ("PREMIUM", "5.29"), ("DIESEL", "5.49")][:4 if k.n == 0 else 3]
            step = (H - .84) / len(rows)
            for i, (t, p) in enumerate(rows):
                z = z0 + H - .80 - step * (i + .5)
                k.box((W * .19, -.152, z), (W * .52, .012, step * .74), Mat("plastic", "#0e0f10", .2, wear=.05, dirt=.3), .006)
                words(k, p, "ArchivoBlack", step * .48, "#d8452a" if k.n != 1 else "#e8e4d2", W * .17, -.1585, z, W * .42, glow=True, deep=.003)
                words(k, "9", "Inter", step * .16, "#d8452a" if k.n != 1 else "#e8e4d2", W * .415, -.1585, z + step * .22, detail=True, glow=True)
                words(k, t, "Inter", .07, "#23262a" if k.n != 1 else "#e8e4d2", -W * .29, -.1515, z, W * .32)


@kind("air_water", 2, {}, "petrol", scale=(1, 1), budget=3600, coarse=420)
def air_water(k):
    """air and water for the tyres, a coin or a card starts it"""
    c = pc(k.each(["#c23b2b", "#2f6d9a"]))
    k.box((0, 0, .05), (.7, .6, .1), CONCRETE, .012), k.box((0, 0, .72), (.46, .36, 1.25), c, .025, (2, 2, 4)), k.box((0, 0, 1.42), (.52, .42, .16), pc("#e6e3da"), .02)
    words(k, "AIR", "ArchivoBlack", .15, "#f3efe4", 0, -.1815, 1.12), words(k, "+ WATER", "ArchivoBlack", .055, "#f3efe4", 0, -.1815, .985), words(k, "$2.50", "Inter", .06, "#23262a", 0, -.2115, 1.42)
    k.box((.0, -.182, .80), (.20, .012, .16), STEEL, .004), k.box((-.03, -.19, .83), (.06, .008, .006), BLACK, .001, detail=True)
    for s, col in ((-1, "#1d1e20"), (1, "#8a2a22")):  # the hoses in rings over a hook
        k.box((s * .25, 0, 1.12), (.06, .05, .08), GALV, .008)
        n = 4 if not k.lod else 2
        for i in range(n):
            r = .19 + .012 * i
            t = np.linspace(0, TAU, 22, endpoint=False)
            k.tube(np.column_stack([np.full(22, s * (.27 + .024 * i)), r * np.sin(t), .98 - .05 * i * .3 + (r * 1.25) * np.cos(t) - .08]), .010, Mat("rubber", col, .7, wear=.4, dirt=.5), 6, closed=True, up=(1, 0, 0))
        k.tube(spline([(s * .30, .18, .85), (s * .34, .1, .45), (s * .30, -.10, .3), (s * .28, -.2, .55)], 5), .010, Mat("rubber", col, .7, wear=.4, dirt=.5), 6)
        k.tube([(s * .28, -.2, .55), (s * .275, -.22, .68)], .012, STEEL, 7)
    k.box((0, .22, .3), (.06, .06, .5), GALV, .006)


@kind("squeegee_stand", 2, {}, "petrol", scale=(1, 1), budget=2600, coarse=280)
def squeegee_stand(k):
    """a bin with towels on its lid and a tub for the windscreen"""
    c = pc(k.each(["#1f5d8c", "#2b2e33"]))
    k.box((0, 0, .55), (.44, .40, 1.05), c, .03, (2, 2, 4)), k.box((0, 0, 1.13), (.47, .43, .14), pc("#d9d6cc"), .03)
    k.box((0, -.205, .88), (.26, .014, .15), BLACK, .02), k.box((0, -.217, 1.13), (.24, .006, .05), BLACK, .004), k.grid(lambda u, v: np.column_stack([(u - .5) * .18, -.222 - .03 * v, 1.13 - .10 * v + .012 * np.sin(u * 9)]), 6, 3, Mat("paper", "#4a86b8", .95, wear=0, dirt=.1, cut=True))
    k.box((.32, -.02, .72), (.18, .24, .26), Mat("plastic", "#23262a", .45, wear=.3, dirt=.5), .02), k.box((.32, -.02, .845), (.15, .21, .004), Mat("ceramic", "#3f6f86", .05, wear=0, dirt=.3), 0)
    for i, y in enumerate((-.06, .04)):
        with k.at(.32, y, .74, ry=k.u(8, 16) * (1 if i else -1), rx=k.u(-6, 6)):
            k.tube([(0, 0, 0), (0, 0, .50)], .010, Mat("wood", "#a5814d", .7, wear=.4, dirt=.4), 7), k.box((0, 0, .02), (.03, .15, .03), RUBBER, .005)


@kind("pay_station", 4, {}, "parking", scale=(1, 1), budget=5600, coarse=420, lit=True)
def pay_station(k):
    """the machine that takes the money for a lot: 0 with a short wide panel of solar cells close above the head, 1 grey, 2 old yellow, 3 a slim one with a light on top.
    In front a screen, keys, a slot for cards, one for coins, one for the ticket and a bowl for change; behind a door for the man who empties it"""
    a = k.each(["#2f4a5f", "#8d9294", "#c79a1e", "#3a3d42"])
    A = pc(a)
    k.box((0, 0, .04), (.5, .42, .08), CONCRETE, .01)
    H = k.each([1.62, 1.5, 1.45, 1.75])
    w = .36 if k.n != 3 else .28
    k.box((0, 0, .08 + H / 2), (w, .30, H), A, .03, (2, 2, 5))
    k.box((0, -.01, .08 + H + .015), (w + .05, .36, .03), A, .008)                        # the hood over it all
    f = -.151
    k.box((0, f, .08 + H * .70), (w - .06, .012, H * .42), pc("#d8d6ce") if k.n != 1 else BLACK, .008)
    k.box((0, f - .03, .08 + H * .905), (w - .04, .07, .012), A, .003)                     # a peak over the screen against the sun
    sz = .08 + H * .80                                                                     # the screen: a dim page of the lot's own, or asleep and dark in daylight
    k.box((0, f - .010, sz), (.215, .01, .145), Mat("plastic", "#0c0d0e", .3, wear=.15, dirt=.35), .004)
    if k.n in (1, 2):
        k.box((0, f - .0155, sz), (.17, .002, .10), Mat("plastic", "#0b0d0f", .06, wear=0, dirt=.25), 0)
    else:
        bg, ink = k.each([("#8fa886", "#16201a"), None, None, ("#9eb2c4", "#131a24")])
        k.box((0, f - .0155, sz), (.17, .002, .10), Mat("ceramic", lin(bg) * .16, .08, wear=0, dirt=.2, glow=True), 0)
        k.box((0, f - .0167, sz + .039), (.17, .0004, .022), Mat("plastic", ink, .3, wear=0, dirt=0), 0, detail=True)          # a bar along the top
        words(k, "ZONE 4172", "Inter", .0085, bg, -.045, f - .0171, sz + .038, .07, detail=True, deep=.0003)
        words(k, "ENTER PLATE", "Inter", .016, ink, 0, f - .0167, sz + .005, .15, detail=True, deep=.0003)
        words(k, "$3.50 / HOUR   MAX 4 HRS", "Inter", .0085, ink, 0, f - .0167, sz - .026, .15, detail=True, deep=.0003)
    for i in range(4):
        for j in range(3):
            k.box(((j - 1) * .034 - .04, f - .012, .08 + H * .70 - i * .03), (.025, .01, .021), STEEL, .003)
    k.box((-.04, f - .012, .08 + H * .70 + .035), (.10, .006, .02), Mat("plastic", "#2e6b3a", .4, wear=.2), .002)   # green key and red key below the others
    k.box((.085, f - .015, .08 + H * .67), (.06, .03, .045), BLACK, .006), k.box((.085, f - .031, .08 + H * .672), (.042, .003, .004), Mat("plastic", "#0b0b0c", .3), 0)       # card reader and its slot
    k.box((.085, f - .015, .08 + H * .62), (.035, .02, .03), STEEL, .004), k.box((.085, f - .026, .08 + H * .62), (.005, .002, .02), BLACK, 0)        # the coins go in here
    k.box((0, f - .008, .08 + H * .52), (.16, .03, .07), BLACK, .008), k.box((0, f - .024, .08 + H * .53), (.11, .002, .006), Mat("plastic", "#050505", .3), 0)       # the ticket comes out here
    k.box((0, f - .02, .08 + H * .25), (.12, .05, .07), STEEL, .006), k.box((0, f - .046, .08 + H * .245), (.10, .002, .05), Mat("plastic", "#09090a", .4), 0)        # bowl for the change
    words(k, "PAY HERE", "ArchivoBlack", .034, "#f3efe4", 0, f + .0002, .08 + H * .40, w * .8), words(k, "ZONE 4172", "Inter", .026, "#f3efe4", 0, f + .0002, .08 + H * .355, w * .7)
    words(k, "1 TICKET  2 PAY  3 TAKE IT", "Inter", .014, "#f3efe4", 0, f + .0002, .08 + H * .31, w * .78, detail=True)
    b = .151                                                                               # behind: the service door, its lock and hinges, a grille and the number of the machine
    with k.at(rz=180):
        k.box((0, -b - .003, .08 + H * .48), (w - .07, .006, H * .74), A, .004, (1, 1, 3))
        for z in (.2, .78):
            k.tube([(-(w - .07) / 2 - .004, -b - .008, .08 + H * z - .04), (-(w - .07) / 2 - .004, -b - .008, .08 + H * z + .04)], .009, STEEL, 8)
        with k.at((w - .07) / 2 - .04, -b - .007, .08 + H * .55, rx=90):
            k.lathe([(0, 0), (.016, 0), (.016, .008), (.006, .012), (0, .012)], STEEL, 12)
        k.box(((w - .07) / 2 - .04, -b - .0195, .08 + H * .55), (.003, .002, .012), BLACK, 0)
        for i in range(6):
            k.box((0, -b - .008, .08 + H * .16 + i * .022), (w * .5, .01, .008), A.but(tint=lin(a) * .6), .002, detail=i % 2 == 1)
        k.box((0, -b - .0065, .08 + H * .82), (.09, .002, .04), Mat("steel", "#bdbdb6", .4, wear=.2), 0)
        words(k, "No. 0%d%d" % (3 + k.n, 7 - k.n), "Inter", .014, "#1a1a1a", 0, -b - .0078, .08 + H * .82, .08)
        words(k, "SERVICE", "ArchivoBlack", .024, "#f3efe4", 0, -b - .0062, .08 + H * .68, w * .5)
    if k.n == 0:                                                                           # the panel: a frame round dark cells, close over the head, turned to the south
        for s in (-1, 1):
            k.box((s * .13, .05, H + .152), (.03, .04, .125), GALV, .004)
        with k.at(0, .05, H + .24, rx=22):                                                   # its cells to the front, where one stands
            W, L = .38, .27                                                          # a little narrower than the hood
            fr = Mat("steel", "#b0b2b2", .4, wear=.2, dirt=.4)
            for s in (-1, 1):
                k.box((s * (W / 2 - .012), 0, 0), (.024, L, .032), fr, .002, grain=1), k.box((0, s * (L / 2 - .012), 0), (W - .048, .024, .032), fr, .002, grain=0)
            k.box((0, 0, -.006), (W - .04, L - .04, .006), Mat("plastic", "#d9d9d4", .6, dirt=.3), 0)
            k.decal("solar", (0, 0, .011), (0, 0, 1), (0, 1, 0), w=W - .046, h=L - .046, mat=Mat(label="solar", rough=.12, wear=0, dirt=.2, dust=.35), flat=True, nu=3, nv=2)
    if k.n in (1, 2):
        k.box((0, 0, H + .24), (.30, .06, .30), pc("#24599a"), .02)
        k.box((0, 0, H + .105), (.04, .04, .05), A, .004)
        for q in (0, 180):
            with k.at(rz=q):
                words(k, "P", "ArchivoBlack", .20, "#f3efe4", 0, -.031, H + .24, glow=True)
    if k.n == 3:
        k.lathe(fillet([(.05, 0), (.05, .10), (0, .11)], .02), Mat("ceramic", lin("#7fd0ff") * .4, .2, wear=0, dirt=.2, glow=True), 16, c=(0, 0, H + .11))


@kind("gate_arm", 3, {}, "parking", scale=(1, 1), budget=2600, coarse=320)
def gate_arm(k):
    """a barrier across the way in: the arm goes to the right of the box; 0 down, 1 up, 2 broken off"""
    k.centre = (0, 0)
    c = pc(k.each(["#c9a21c", "#d9d6cc", "#c9a21c"]))
    k.box((0, 0, .05), (.5, .5, .1), CONCRETE, .012), k.box((0, 0, .60), (.32, .34, 1.0), c, .025, (2, 2, 4)), k.box((0, 0, 1.12), (.34, .36, .05), BLACK, .012)
    words(k, "MOVES BY ITSELF", "Inter", .026, "#a02a22", 0, -.1715, .85, .26, detail=True)
    L = k.each([3.0, 3.0, .55])
    with k.at(0, -.20, .92, ry=k.each([0, -84, -14])):
        with k.at(rx=90):
            k.lathe(fillet([(0, -.04), (.07, -.04), (.07, .05), (0, .055)], .01), BLACK, 16)
        n = int(L / .35)
        for i in range(max(1, n)):
            q = L / max(1, n)
            k.box((.10 + q * (i + .5), 0, 0), (q, .03, .10), Mat("paint", "#e6e3da" if i % 2 else "#b8322a", .4, wear=.3, dirt=.4), 0 if 0 < i < n - 1 else .003)
        k.box((-.22, 0, 0), (.34, .05, .12), BLACK, .01)
        if k.n < 2:
            k.lathe(fillet([(0, 0), (.02, 0), (.018, .03), (0, .034)], .004), Mat("ceramic", lin("#ff5a3a") * .4, .2, wear=0, dirt=.1, glow=True), 10, c=(L + .02, 0, .05))


@kind("lot_booth", 2, {}, "parking", scale=(1, 1), budget=8000, coarse=700, lit=True)
def lot_booth(k):
    """where somebody sits all day and takes the keys: 0 of metal and glass, 1 of boards, painted often"""
    m = k.each([pc("#d8d5ca"), Mat("wood_paint", "#4f6f7a", .6, wear=.7, dirt=.5)])
    tr = k.each([pc("#24599a"), Mat("wood_paint", "#e2ddcc", .6, wear=.7, dirt=.5)])
    W, D, H = 1.5, 1.25, 2.3
    k.box((0, 0, .07), (W + .16, D + .16, .14), CONCRETE, .015)
    k.box((0, 0, .60), (W, D, .95), m, .01, (5, 4, 3))
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * (W / 2 - .045), y * (D / 2 - .045), 1.65), (.09, .09, 1.2), tr, .006)
    k.box((0, 0, H - .06), (W, D, .16), tr, .01)
    k.box((0, 0, H + .07), (W + .5, D + .5, .10), tr if k.n == 0 else m, .02, (4, 4, 1)), k.box((0, 0, H + .135), (W + .42, D + .42, .04), GALV, .01)
    for (x, y, w, d) in ((0, -D / 2 + .05, W - .18, .012), (0, D / 2 - .05, W - .18, .012), (-W / 2 + .05, 0, .012, D - .18), (W / 2 - .05, 0, .012, D - .18)):
        k.box((x, y, 1.62), (w, d, 1.10), GLASS, 0)
    k.box((0, -D / 2 - .10, 1.09), (W * .7, .24, .035), STEEL, .008), k.box((0, -D / 2 + .04, 1.62), (.03, .03, 1.1), tr, .004)
    k.box((W / 2 + .004, .1, 1.1), (.02, .62, 1.94), tr, .006), k.box((W / 2 + .017, .1, 1.62), (.006, .46, .74), GLASS, 0), k.lathe([(0, 0), (.022, .005), (.022, .03), (0, .035)], STEEL, 10, c=(W / 2 + .03, -.14, 1.0))
    words(k, "ATTENDANT", "ArchivoBlack", .11, "#f3efe4" if k.n == 0 else "#a8322a", 0, -D / 2 - .001, H - .06, W * .86)
    for i, (t, p) in enumerate((("EACH 20 MIN", "5"), ("ALL DAY", "38"), ("AFTER 5 PM", "15"))):
        words(k, t, "Inter", .05, "#23262a" if k.n == 0 else "#efe9d8", -.25, -D / 2 - .001, .92 - i * .13, .6, detail=True), words(k, "$" + p, "ArchivoBlack", .075, "#a8322a" if k.n == 0 else "#efe9d8", .42, -D / 2 - .001, .92 - i * .13)
    k.box((.3, -.1, 1.28), (.36, .4, .5), Mat("canvas", "#3a3228", .95), .04), k.box((0, 0, H - .16), (.8, .12, .03), Mat("ceramic", lin("#fff1d0") * .45, .2, wear=0, dirt=0, glow=True), .004)


@kind("lot_sign", 6, {}, "parking", scale=(1, 1), budget=6000, coarse=300)
def lot_sign(k):
    """a board at the way into a lot, on one or two posts; both the prices and the threats are invented"""
    W, H, z = k.each([(1.2, 1.6, 1.4), (.9, 1.2, 1.5), (1.5, 1.0, 2.0), (.61, .91, 1.3), (1.2, 1.5, 1.2), (.75, .75, 2.1)])
    bg, fg, hi = k.each([("#1f4f8a", "#f3efe4", "#f0c23a"), ("#e9e5d8", "#1d1f22", "#b8322a"), ("#d9a21c", "#1d1f22", "#1d1f22"), ("#e9e5d8", "#a8281f", "#a8281f"), ("#2a2c2f", "#f0ece0", "#7fc24a"), ("#1f5f46", "#f3efe4", "#f3efe4")])
    for x in (-W / 2 + .1, W / 2 - .1) if W > 1 else (0,):
        k.lathe([(.03, 0), (.03, z + H - .02), (0, z + H - .01)], GALV, 11, c=(x, .045, 0))
    with k.at(0, 0, z, rx=90):
        k.prism(fillet([(-W / 2, 0), (W / 2, 0), (W / 2, H), (-W / 2, H)], .05, 4, closed=True), -.006, .006, pc(bg), .0015)
    lines = k.each([
        [("P", .42, "hi", .78), ("PUBLIC", .13, "fg", .50), ("PARKING", .13, "fg", .36), ("$6 / hour   $32 max", .05, "fg", .20), ("open all night", .04, "fg", .09)],
        [("EARLY BIRD", .10, "hi", .86), ("$18", .28, "fg", .60), ("in by 9:30", .055, "fg", .34), ("out by 6", .055, "fg", .24), ("no in and out", .035, "hi", .10)],
        [("EVENT PARKING", .14, "fg", .78), ("$40", .34, "hi", .40), ("cash or card", .05, "fg", .10)],
        [("NO", .13, "fg", .84), ("PARKING", .085, "fg", .68), ("you will be towed", .032, "fg", .52), ("at your own cost", .032, "fg", .45), ("day and night", .032, "fg", .38), ("555-0148", .05, "fg", .20)],
        [("MONTHLY", .15, "hi", .82), ("SPACES", .15, "fg", .66), ("ask Marguerite", .06, "fg", .48), ("555-0119", .10, "hi", .32), ("small cars only", .045, "fg", .14)],
        [("LOT FULL", .15, "fg", .62), ("try Folsom St.", .06, "fg", .30)],
    ])
    for t, s, c, at in lines:
        words(k, t, "ArchivoBlack" if s > .06 else "Inter", s, {"fg": fg, "hi": hi}[c], 0, -.0065, z + H * at, W * .86 if len(t) > 3 else None, detail=s < .04)
    if k.n == 3:  # somebody has bent it
        k.box((0, .03, .2), (.02, .02, .4), GALV, .003)


@kind("pipe_bollard", 6, {}, "parking", scale=(.96, 1.04), budget=900, coarse=110)
def pipe_bollard(k):
    """a steel pipe full of concrete: 0 yellow, 1 yellow with black bands, 2 white and red, 3 hit by a car, 4 bare, 5 with a sleeve of plastic"""
    H, r = k.each([1.05, 1.1, .95, 1.0, 1.0, 1.1]), .058
    c = ["#cba11d", "#cba11d", "#e2dfd5", "#cba11d", "#8f9292", "#d8b01e"][k.n]
    m = Mat("paint", c, .5, wear=.75, dirt=.55) if k.n not in (4, 5) else GALV if k.n == 4 else Mat("plastic", c, .4, wear=.2, dirt=.5, fade=.3)
    with k.at(rx=9 if k.n == 3 else 0, ry=5 if k.n == 3 else 0):
        k.lathe(fillet([(r, 0), (r, H), (r * .8, H + .025), (0, H + .04)], .012, 3), m, 16)
        for i in range({1: 3, 2: 3}.get(k.n, 0)):
            z = .30 + i * .27
            k.lathe([(r + .0008, z), (r + .0008, z + .12)], Mat("paint", "#1a1b1d" if k.n == 1 else "#b8322a", .5, wear=.7, dirt=.5), 16)
        if k.n == 5:
            for z in (.75, .88):
                k.lathe([(r + .0008, z), (r + .0008, z + .05)], Mat("paint", "#d8d9d4", .25, wear=.2, dirt=.3), 16)
        if k.n in (0, 3):  # where bumpers rub
            for i in range(3):
                k.box((k.u(-.01, .01), -r + .0005, .42 + i * .05), (.06, .004, .02), Mat("paint", k.pick(["#1b1c1e", "#8a2a22", "#d8d6ce"]), .5, wear=.6, dirt=.3), .001, detail=True)
    k.lathe(fillet([(r, .0), (.12, 0), (.11, .012), (r, .02)], .003), CONCRETE, 14)


@kind("lot_lamp", 3, {}, "parking", scale=(1, 1), budget=2400, coarse=300, lit=True)
def lot_lamp(k):
    """light over a lot: 0 one flat head, 1 two, 2 an old one with a bowl; the foot is a drum of concrete that cars know"""
    k.centre = (0, 0)
    H = k.each([6.5, 7.5, 6.0])
    k.lathe(fillet([(0, 0), (.29, 0), (.29, .74), (.27, .76), (0, .76)], .015), CONCRETE if k.n != 1 else Mat("paint", "#c79a1e", .7, wear=.9, dirt=.6), 22)
    p = pc(k.each(["#3a3126", "#8b8f90", "#5a6a62"]))
    k.box((0, 0, .78), (.28, .28, .03), GALV, .004), bolts(k, .10, .10, .795)
    if k.n != 2:
        k.beam((0, 0, .78), (0, 0, H), .12, .12, p, (0, 1, 0), .008)
        for s in (-1, 1) if k.n == 1 else (-1,):
            k.box((0, s * .28, H - .08), (.07, .45, .07), p, .008), k.box((0, s * .72, H - .06), (.36, .56, .10), p, .02)
            k.box((0, s * .72, H - .1115), (.28, .46, .004), Mat("ceramic", lin("#fff0d2") * .5, .2, wear=0, dirt=.15, glow=True), 0)
    else:
        k.lathe([(.075, .78), (.05, H)], p, 14), k.tube(spline([(0, 0, H - .2), (0, -.3, H + .15), (0, -.95, H + .2)], 6), .03, p, 9)
        k.lathe(fillet([(0, .16), (.10, .15), (.21, .05), (.22, 0)], .02), p, 18, c=(0, -1.05, H + .1)), k.lathe([(.205, .02), (.16, -.06), (.08, -.10), (0, -.11)], Mat("ceramic", lin("#ffdca0") * .45, .2, wear=0, dirt=.3, glow=True), 18, c=(0, -1.05, H + .1))


@kind("height_bar", 2, {}, "parking", scale=(1, 1), budget=5000, coarse=260)
def height_bar(k):
    """a bar on chains over the way into a lot or a garage"""
    W, H = 3.2, 2.5
    m = pc(k.each(["#c9a21c", "#d8d5ca"]))
    k.tube(fillet([(-W / 2, 0, 0), (-W / 2, 0, H), (W / 2, 0, H), (W / 2, 0, 0)], .2, 5), .05, m, 12)
    for s in (-1, 1):
        k.box((s * W / 2, 0, .012), (.24, .24, .024), GALV, .003)
        k.tube([(s * 1.1, 0, H - .04), (s * 1.1 + .01, .01, H - .26)], .005, STEEL, 5)
    with k.at(0, .01, H - .33, ry=k.u(-1.5, 1.5)):
        with k.at(ry=90):
            k.lathe(fillet([(0, -1.4), (.055, -1.4), (.055, 1.4), (0, 1.4)], .01), pc("#e2dfd5"), 14)
        for f in (0, 180):
            with k.at(rz=f):
                k.box((0, -.058, 0), (1.9, .005, .105), pc("#e9e5d8"), .001), words(k, "CLEARANCE 6 FT 8 IN", "ArchivoBlack", .065, "#b8322a", 0, -.0607, 0, 1.75)


@kind("speed_bump", 2, {}, "parking", scale=(1, 1), budget=900, coarse=110)
def speed_bump(k):
    """rubber pieces screwed to the ground, black and yellow; continues along x, 3 m"""
    for i in range(6):
        c = "#1d1d1e" if (i + k.n) % 2 else "#c79a1e"
        q = np.array(fillet([(-.15, 0), (.15, 0), (.12, .02), (.05, .05), (-.05, .05), (-.12, .02)], .012, 2, closed=True))
        x = -1.5 + i * .5
        k.loft([np.column_stack([np.full(len(q), x + e), q]) for e in (.004, .25, .496)], Mat("rubber", c, .8, wear=.5, dirt=.65))
        for y in (-.06, .06):
            k.lathe([(0, 0), (.014, 0), (.014, .003)][::-1], STEEL, 8, c=(x + .25, y, .044), detail=True)


# ------------------------------------------------------------------ squares and lookouts
@kind("sculpture", 9, {}, "art", scale=(1, 1), budget=8000, coarse=1000)
def sculpture(k):
    """what a firm or the city has put before a house: 0 a bent ribbon of steel, 1 stones in a stack, 2 a ring, 3 a red beam thing, 4 a bronze figure that sits, 5 columns of tiles, 6 a knot, 7 a bear of facets, 8 leaves that turn"""
    n = k.n
    base = Mat("concrete", "#8f8b84", .8, wear=.2, dirt=.5)
    if n not in (3, 7):
        k.box((0, 0, .14), k.each([(1.5, 1.5, .28), (1.2, 1.2, .28), (1.7, 1.0, .28), (1, 1, .28), (1.3, 1.1, .28), (1.6, 1.6, .28), (1.3, 1.3, .28), (1, 1, .28), (1.0, 1.0, .28)]), base, .02, (3, 3, 1))
    if n == 0:
        t = np.linspace(0, 1, 40)
        P = np.column_stack([.55 * np.sin(t * TAU * 1.25), .42 * np.cos(t * TAU * 1.25) * (1 - .3 * t), .28 + 2.6 * t])
        N = np.column_stack([np.cos(t * 5), np.sin(t * 5), .4 * np.sin(t * 7)])
        w = .30 * np.sin(np.pi * np.clip(t, .06, .97))[:, None] + .05
        k.grid(lambda u, v: np.stack([np.interp(v, t, (P + 0)[:, a]) + (u - .5) * np.interp(v, t, (N * w)[:, a]) for a in range(3)], -1), 4, 44 if not k.lod else 16, Mat("steel", "#c3c7c8", .16, wear=.1, dirt=.25), thick=.03, sharp=50)
    elif n == 1:
        z = .28
        for i, r in enumerate((.42, .34, .37, .25, .17)):
            h = r * k.u(.75, 1.0)
            with k.warp(lump(.05 * r / .3, .35, i * 7)):
                k.lathe([(r * math.sin(a), h - h * math.cos(a)) for a in np.linspace(0, math.pi, 11)], Mat("concrete", ["#6e6a64", "#8f8478", "#5c5f60", "#97806a", "#77726b"][i], .85, wear=.3, dirt=.45, var=.12), 20, c=(k.u(-.05, .05), k.u(-.05, .05), z - .03), sy=k.u(.8, 1))
            z += h * 2 - .07
    elif n == 2:
        t = np.linspace(0, TAU, 44, endpoint=False)
        k.tube(np.column_stack([1.0 * np.cos(t), 0 * t, 1.28 + 1.0 * np.sin(t)]), .115 + .035 * np.sin(t * 1 + 1), Mat("rust", "#7a3f22", .85, wear=0, dirt=.3), 14, closed=True, up=(0, 1, 0), simplify=False)
    elif n == 3:
        m = pc("#c0301f", .4, .3)
        for a, b, w in (((-1.1, -.6, 0), (.5, .4, 3.1), .24), ((1.2, -.5, 0), (-.5, .2, 2.7), .24), ((.1, 1.1, 0), (0, -.2, 3.0), .24), ((-1.0, .2, 1.7), (1.3, .1, 2.2), .20)):
            a, b = np.array(a), np.array(b)
            k.beam(a, b, .05, w, m, (0, 1, 0), .004)
            for s in (-1, 1):
                d = np.array([0, 0, 0]) + np.cross((b - a) / np.linalg.norm(b - a), (0, 1, 0)) * 0
                k.beam(a + d + [0, s * w * .5, 0], b + d + [0, s * w * .5, 0], w * .9, .035, m, (0, 1, 0), .004)
    elif n == 4:
        m = Mat("steel", "#5a4a32", .45, wear=.35, dirt=.45)
        with k.at(0, 0, .28):
            k.box((0, .12, .22), (.55, .50, .44), base.but(tint="#6d6963"), .02)
            for s in (-1, 1):
                k.tube(spline([(s * .10, .05, .50), (s * .13, -.32, .52), (s * .12, -.38, .30), (s * .12, -.36, .06)], 4), [.085] * 4 + [.075] * 4 + [.055] * 5, m, 12), k.box((s * .12, -.43, .035), (.09, .24, .07), m, .025)
                k.tube(spline([(s * .19, .06, 1.02), (s * .27, -.06, .80), (s * .12, -.26, .66 + (.12 if s > 0 else 0))], 5), [.055, .053, .05, .05, .048, .045, .043, .04, .038, .036, .034], m, 10)
            k.loft([np.column_stack([a * np.cos(q), y + b * np.sin(q), np.full(16, z)]) for a, b, y, z in ((.19, .15, .08, .44), (.18, .14, .08, .58), (.155, .115, .08, .74), (.19, .125, .06, .92), (.21, .11, .05, 1.03), (.10, .08, .04, 1.10), (.055, .06, .02, 1.13), (.05, .055, .01, 1.19)) for q in [np.linspace(0, TAU, 16, endpoint=False)]], m)
            with k.warp(lump(.008, .06, 3)):
                k.lathe([(.098 * math.sin(a) * (1 if a < 1.9 else .92), .125 - .125 * math.cos(a)) for a in np.linspace(0, math.pi, 12)], m, 16, c=(0, -.02, 1.16), sy=1.15)
            k.box((.02, -.30, .76), (.26, .20, .02), m, .004), k.box((.02, -.30, .775), (.24, .18, .012), m.but(rough=.6), .003)
    elif n == 5:
        for i, (x, y, h) in enumerate(((-.42, -.3, 2.3), (.4, -.1, 1.7), (-.02, .42, 2.8))):
            for j in range(int(h / .2)):
                c = [("#1f6f8a", "#e0b43c", "#d8d2c2"), ("#b8432c", "#e6d9b8", "#274a6a"), ("#3f7a4c", "#d98a2c", "#e3ddcc")][i][(j * 2 + i) % 3]
                r = .17 + .02 * math.sin(j * 1.1 + i)
                k.lathe(fillet([(0, 0), (r, 0), (r, .194), (0, .194)], .008), Mat("ceramic", c, .22, wear=.15, dirt=.4), 14, c=(x, y, .28 + j * .2))
            k.lathe([(.17 * math.sin(a), -.17 * math.cos(a)) for a in np.linspace(0, math.pi, 9)], Mat("ceramic", "#e0b43c", .15, wear=.1, dirt=.3), 16, c=(x, y, .28 + int(h / .2) * .2 + .12))
    elif n == 6:
        t = np.linspace(0, TAU, 96 if not k.lod else 36, endpoint=False)
        P = np.column_stack([(1 + .42 * np.cos(3 * t)) * np.cos(2 * t), .8 * np.sin(3 * t) * .55, (1 + .42 * np.cos(3 * t)) * np.sin(2 * t)]) * .72
        k.tube(P + [0, 0, 1.42], .10, Mat("steel", "#b98a3a", .25, wear=.1, dirt=.3), 14, closed=True, simplify=False)
    elif n == 7:  # a bear out of flat faces, standing at a wall of glass as everybody does
        m = pc("#2f5fa8", .3, .1, .1)
        R = lambda a, b, y, z, q=8: np.column_stack([a * np.cos(np.arange(q) / q * TAU + .39), y + b * np.sin(np.arange(q) / q * TAU + .39), np.full(q, z)])  # noqa: E731
        k.loft([R(.42, .40, .1, .75), R(.62, .55, .08, 1.05), R(.60, .52, .02, 1.6), R(.46, .40, -.05, 2.15), R(.33, .32, -.14, 2.5)], m, sharp=10)
        for s in (-1, 1):
            k.loft([R(.24, .30, -.1, 0, 6) + [s * .32, 0, 0], R(.20, .24, -.02, .28, 6) + [s * .32, 0, 0], R(.27, .30, .04, .85, 6) + [s * .30, 0, 0]], m, sharp=10)
            k.tube([(s * .34, -.06, 2.10), (s * .58, -.36, 1.86), (s * .44, -.66, 2.20), (s * .40, -.72, 2.42)], [.19, .17, .145, .11], m, 6, sharp=10, simplify=False)
            k.loft([R(.10, .07, 0, 0, 6) + [s * .2, -.12, 2.88], R(.06, .05, 0, 0, 6) + [s * .24, -.12, 3.02]], m, sharp=10)
        k.loft([R(.30, .30, -.16, 2.45), R(.33, .34, -.2, 2.66), R(.24, .27, -.18, 2.92)], m, sharp=10)
        k.loft([np.column_stack([a * np.cos(np.arange(6) / 6 * TAU), np.full(6, y), z + b * np.sin(np.arange(6) / 6 * TAU)]) for a, b, y, z in ((.19, .16, -.42, 2.62), (.15, .12, -.66, 2.57), (.10, .08, -.72, 2.57))], m, sharp=10)
    else:
        k.lathe([(.05, .28), (.035, 2.9)], Mat("steel", "#b9bcbc", .25), 12)
        for i in range(9):
            a, z = i * 2.4, 1.2 + i * .2
            with k.at(0, 0, z, rz=math.degrees(a), rx=k.u(-14, 14)):
                k.grid(lambda u, v: np.column_stack([.05 + .62 * v, (u - .5) * .42 * np.sin(np.pi * np.clip(v, .03, .98)) ** .8, .12 * np.sin(v * np.pi) + .05 * np.cos((u - .5) * 3)]), 4, 8, Mat("steel", ["#c9b06a", "#a8b4b8", "#b5704a"][i % 3], .28, wear=.1, dirt=.3), thick=.008)


@kind("heart_sculpture", 8, {}, "art", scale=(1, 1), budget=13000, coarse=1500, own=True)
def heart_sculpture(k):
    """a heart as tall as a child on a block, each painted by somebody else: 0 the bay at dusk, 1 squares, 2 dots, 3 stripes like a poncho, 4 poppies, 5 gold, 6 hills with houses, 7 night with stars"""
    k.box((0, 0, .24), (1.1, .75, .48), Mat("concrete", "#a39f97", .8, wear=.2, dirt=.5), .015, (3, 2, 1)), k.box((0, -.376, .26), (.34, .006, .16), Mat("steel", "#8a6a3a", .4, wear=.2, dirt=.3), .002)
    n, m = (124, 50) if not k.lod else (88, 34)   # grid halves it

    def shape(u, v):
        a, b = u * TAU, v * math.pi                                              # round the outline, and through the thickness from front to back
        x, z = 16 * np.sin(a) ** 3, 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)
        r = np.sin(b) ** .62
        s = np.clip(r * 1.15 - .15, 0, 1) ** 1.6                                 # round in the middle, so that the notch runs out on the belly
        x, z = (x * s + 13 * np.sin(a) * (1 - s)) * r / 17 * .72, ((z + 2.2) * s + 12 * np.cos(a) * (1 - s)) * r / 17 * .72
        return np.column_stack([x, -np.cos(b) * .32 * (1 + .1 * np.cos(a) * r), .48 + .60 + z])

    H = lambda *c: np.array([lin(q) for q in c])  # noqa: E731
    g = np.random.default_rng(k.n + 3)
    dots = g.uniform((-.8, .3), (.8, 1.8), (60, 2))

    def paint(u, v):
        P = shape(u, v)
        x, y, z = P.T
        if k.n == 0:
            S = H("#1f2f55", "#5a3f7a", "#d9674a", "#f0b45a", "#f3d58a")
            q = (1.78 - z) * 4.6
            c = np.column_stack([np.interp(q, range(5), S[:, i]) for i in range(3)])
            c = np.where((np.hypot(x - .15, z - 1.10) < .13)[:, None], H("#fff0c0")[0], c)
            c = np.where((z < 1.06 + .10 * np.sin(x * 4.2 + 1) + .05 * np.sin(x * 11))[:, None], H("#3a2f4f")[0], c)
            c = np.where((z < .93)[:, None], H("#1d4a66", "#2f6a86", "#d98a5a")[np.where(np.sin(z * 95 + 2 * np.sin(x * 9)) > .55, np.where(np.abs(x - .15) < .14, 2, 1), 0)], c)
        elif k.n == 1:
            i = (np.floor(x * 5) * 7 + np.floor(z * 5) * 13).astype(int) % 6
            c = H("#c23b2b", "#2f6da8", "#e0b43c", "#3f7a4c", "#e6dfcc", "#23262a")[i]
        elif k.n == 2:
            d = np.min(np.hypot(x[:, None] - dots[:, 0], z[:, None] - dots[:, 1]), 1)
            c = np.where((d < .06)[:, None], H("#f0ece0")[0], H("#d9437a")[0])
        elif k.n == 3:
            c = H("#c2571f", "#e0b43c", "#1f6f8a", "#e6dfcc", "#8a2a4a", "#3f7a4c")[(np.floor(z * 14 + .5 * np.abs(x * 4 % 1 - .5) * 2)).astype(int) % 6]
        elif k.n == 4:
            d = np.min(np.hypot(x[:, None] - dots[:40, 0], (z[:, None] - dots[:40, 1])), 1)
            c = np.where((d < .03)[:, None], H("#f0c23a")[0], np.where((d < .085)[:, None], H("#e2701c")[0], np.where((z > 1.35 + .05 * np.sin(x * 6))[:, None], H("#7fb4cc")[0], H("#4c7f3c")[0])))
        elif k.n == 5:
            c = np.tile(H("#c79a3a")[0], (len(x), 1))
        elif k.n == 6:
            c = np.where((z > 1.32 + .1 * np.sin(x * 5))[:, None], H("#9cc6d8")[0], H("#d8c9a0", "#c2714a", "#e6dfcc", "#7a9ab0", "#d9a0a0")[(np.floor(x * 9) * 3 + np.floor(z * 11) * 5).astype(int) % 5])
            c = np.where((z < .72 + .04 * np.sin(x * 9))[:, None], H("#3f6f45")[0], c)
        else:
            d = np.min(np.hypot(x[:, None] - dots[:, 0], z[:, None] - dots[:, 1]), 1)
            c = np.where((d < .022)[:, None], H("#f6edc8")[0], H("#14203f")[0] * (1 + .8 * vnoise3(P, .4, 3)[:, :1]))
        return c
    m_ = Mat("paint", "#ffffff", .22, wear=.05, dirt=.25) if k.n != 5 else Mat("steel", "#ffffff", .2, wear=.05, dirt=.2)
    k.grid(shape, n, m, m_, closed_u=True, tint=paint, sharp=80)


@kind("telescope", 2, {}, "lookout", scale=(1, 1), budget=2600, coarse=320)
def telescope(k):
    """for a coin the bay comes close: 0 the round-eyed one, 1 a slim tube"""
    m = k.each([Mat("steel", "#a9adae", .35, wear=.3, dirt=.4), pc("#2c4f7a")])
    k.lathe(fillet([(0, 0), (.17, 0), (.16, .03), (.07, .07), (.055, .2), (.05, 1.0), (.07, 1.06), (0, 1.07)], .012), m, 18), bolts(k, .10, .10, .028)
    if k.n == 0:
        with k.at(0, 0, 1.24, rx=4):
            k.box((0, .02, 0), (.27, .30, .24), m, .06, (3, 3, 2)), k.lathe(fillet([(0, 0), (.09, 0), (.09, .1), (0, .1)], .01), m, 14, c=(0, 0, -.2))
            for s in (-1, 1):
                with k.at(s * .068, -.13, .03, rx=90):
                    k.lathe(fillet([(.034, 0), (.046, 0), (.05, .05), (.036, .055)], .004), BLACK, 14), k.lathe([(0, .02), (.034, .02)][::-1], GLASS, 12)
                with k.at(s * .068, .17, .02, rx=-90):
                    k.lathe(fillet([(.05, 0), (.062, 0), (.062, .06), (.05, .06)], .004), m, 16), k.lathe([(0, .03), (.05, .03)][::-1], GLASS, 14)
                k.tube([(s * .135, -.04, -.05), (s * .20, -.12, -.09)], .012, BLACK, 7)
            k.box((0, -.135, -.075), (.07, .02, .05), Mat("steel", "#c0a050", .4), .004)
    else:
        with k.at(0, 0, 1.22, rx=94):
            k.lathe(fillet([(0, -.34), (.028, -.34), (.032, -.22), (.045, -.20), (.05, .26), (.06, .27), (.06, .36), (.048, .36)], .006), m, 18), k.lathe([(0, .30), (.048, .30)][::-1], GLASS, 14)
        k.box((0, 0, 1.12), (.13, .10, .14), m, .02), k.box((.0, -.054, 1.12), (.012, .006, .035), BLACK, .001)


@kind("park_sign", 5, {}, "sign", scale=(1, 1), budget=7000, coarse=320)
def park_sign(k):
    """names of small parks and rules, all invented: 0 a routed board between posts, 1 low on stone, 2 rules on a post, 3 dogs, 4 a board with a map under a small roof"""
    wood, cream = Mat("wood", "#5f452c", .8, wear=.4, dirt=.4), "#efe6cc"
    if k.n == 0:
        for s in (-1, 1):
            k.box((s * .95, 0, .75), (.14, .14, 1.5), wood, .012, grain=2), k.box((s * .95, 0, 1.52), (.18, .18, .05), wood, .012)
        k.box((0, 0, 1.0), (1.78, .07, .62), wood.but(tint="#4d5a38"), .015, (5, 1, 1), grain=0)
        for f in (0, 180):
            with k.at(rz=f):
                words(k, "HOLLYHOCK", "DMSerifDisplay", .16, cream, 0, -.0355, 1.10, 1.4), words(k, "MINI PARK", "DMSerifDisplay", .10, cream, 0, -.0355, .87, .9)
    elif k.n == 1:
        with k.warp(lump(.02, .3, 5)):
            k.box((0, .02, .35), (1.9, .42, .72), Mat("concrete", "#8f8674", .9, wear=.3, dirt=.5, var=.1), .05, (7, 2, 3))
        k.box((0, -.215, .40), (1.45, .03, .40), Mat("steel", "#5f4a2c", .45, wear=.3, dirt=.4), .008), words(k, "TERRACE GARDEN", "PlayfairDisplay", .13, "#d9b46a", 0, -.2305, .45, 1.25), words(k, "kept by its neighbours", "PlayfairDisplay", .06, "#d9b46a", 0, -.2305, .29, .8)
    elif k.n in (2, 3):
        k.box((0, .04, 1.0), (.09, .06, 2.0), wood if k.n == 3 else GALV, .006, grain=2)
        W, H = (.46, .61) if k.n == 2 else (.36, .46)
        with k.at(0, 0, 1.75 - H / 2, rx=90):
            k.prism(fillet([(-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, H / 2), (-W / 2, H / 2)], .03, 4, closed=True), -.004, .004, pc("#2f5a3f" if k.n == 2 else "#6a4526"), .001)
        L = [("PARK HOURS", .042), ("6 am - 10 pm", .032), ("no fires", .026), ("no loud music", .026), ("be kind", .026)] if k.n == 2 else [("DOGS", .06), ("on a leash", .032), ("please pick up", .026)]
        for i, (t, s) in enumerate(L):
            words(k, t, "Inter", s, cream, 0, -.0045, 1.75 - .09 - i * .095, W * .8)
    else:
        for s in (-1, 1):
            k.box((s * .62, 0, 1.1), (.11, .11, 2.2), wood, .01, grain=2)
            with k.at(0, s * .22, 2.27, rx=-s * 28):
                k.box((0, 0, 0), (1.62, .50, .03), wood.but(tint="#4a3a2a"), .006, (4, 1, 1), grain=0)
        k.box((0, 0, 1.42), (1.15, .06, .92), wood, .008), k.box((0, -.032, 1.42), (1.04, .004, .81), pc("#e9e2cc"), 0)
        P = lambda c: Mat("paint", c, .6, wear=.2, dirt=.2)  # noqa: E731
        with k.at(0, -.034, 1.40, rx=90):  # lawns, a pond, paths and the building
            for c, x, y, a, b in (("#a9bf86", -.22, .06, .24, .19), ("#a9bf86", .27, .12, .20, .15), ("#8fae6c", .12, -.20, .30, .11), ("#8fb7cf", -.28, -.23, .15, .08)):
                q = np.linspace(0, TAU, 18, endpoint=False)
                e = 1 + .14 * np.sin(q * 3 + x * 9) + .08 * np.sin(q * 2 + y * 20)
                k.prism(np.column_stack([x + a * e * np.cos(q), y + b * e * np.sin(q)]), 0, .0008, P(c), 0)
            for x, y, w, h in ((.36, -.12, .10, .07), (-.02, .24, .08, .05)):
                k.prism([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)], 0, .0014, P("#6d5a48"), 0)
            for q in ([(-.50, -.10), (-.2, -.12), (.02, -.03), (.2, -.05), (.50, .0)], [(.02, -.03), (.03, .14), (-.02, .22)], [(.0, -.34), (-.06, -.2), (.02, -.03)], [(.2, -.05), (.3, -.1), (.36, -.12)]):
                s = spline(q, 4)
                k.tube([(x, y, .0012) for x, y in s], .0085, P("#d8c08a"), 4, simplify=False)
            k.prism([(.02 + .016 * math.cos(a), -.03 + .016 * math.sin(a)) for a in np.linspace(0, TAU, 14, endpoint=False)], 0, .010, P("#c0301f"), 0)
        words(k, "YOU ARE HERE", "Inter", .026, "#b8322a", .165, -.036, 1.395, detail=True), words(k, "WHERE THINGS ARE", "DMSerifDisplay", .055, "#2f3a2c", 0, -.0345, 1.76, .8)


@kind("backflow_cage", 3, {}, "cabinet", scale=(1, 1), budget=4200, coarse=460)
def backflow_cage(k):
    """pipes with a valve of the water supply in a cage of steel mesh: 0 the cage locked, 1 bare pipes painted blue, 2 under a green cover"""
    W, D, H = 1.05, .40, .78
    k.box((0, 0, .04), (W + .15, D + .15, .08), CONCRETE, .01)
    if k.n < 2:
        p = pc(["#3a6f9a", "#3a6f9a"][k.n]) if k.n else Mat("steel", "#8a6a3a", .4, wear=.2, dirt=.4)
        k.tube(fillet([(-.36, 0, .05), (-.36, 0, .48), (.36, 0, .48), (.36, 0, .05)], .07, 4), .034, p, 12)
        for x in (-.18, .18):
            k.lathe(fillet([(0, -.05), (.05, -.05), (.05, .06), (.02, .08), (0, .08)], .01), p, 14, c=(x, 0, .50)), k.box((x, -.02, .60), (.13, .02, .012), pc("#b8322a"), .003)
        with k.at(0, 0, .40):
            k.lathe(fillet([(0, -.09), (.05, -.09), (.075, -.02), (.075, .05), (0, .06)], .012), p, 16)
        for i in range(3):
            k.tube([(-.10 + i * .1, -.02, .51), (-.10 + i * .1, -.05, .53)], .008, Mat("steel", "#b98a3a", .35), 6)
    if k.n == 0:
        c = pc("#3f5a44")
        for x in (-W / 2, W / 2):
            for y in (-D / 2, D / 2):
                k.box((x, y, .08 + H / 2), (.025, .025, H), c, .002)
        for z in (.10, .08 + H):
            k.box((0, -D / 2, z), (W, .025, .025), c, .002), k.box((0, D / 2, z), (W, .025, .025), c, .002), k.box((-W / 2, 0, z), (.025, D, .025), c, .002), k.box((W / 2, 0, z), (.025, D, .025), c, .002)
        nx, ny, nz = (14, 6, 11) if not k.lod else (7, 3, 5)
        for i in range(1, nx):
            x = -W / 2 + W * i / nx
            for y in (-D / 2, D / 2):
                k.tube([(x, y, .10), (x, y, .08 + H)], .004, c, 4, caps=False)
            k.tube([(x, -D / 2, .08 + H), (x, D / 2, .08 + H)], .004, c, 4, caps=False)
        for i in range(1, ny):
            y = -D / 2 + D * i / ny
            for x in (-W / 2, W / 2):
                k.tube([(x, y, .10), (x, y, .08 + H)], .004, c, 4, caps=False)
        for i in range(1, nz):
            z = .10 + (H - .02) * i / nz
            k.tube([(-W / 2, -D / 2, z), (W / 2, -D / 2, z)], .004, c, 4, caps=False), k.tube([(-W / 2, D / 2, z), (W / 2, D / 2, z)], .004, c, 4, caps=False)
        k.box((W / 2 - .06, -D / 2 - .02, .5), (.04, .02, .05), Mat("steel", "#b98a3a", .35), .006)
    if k.n == 2:
        q = [(-W / 2 - .02, .08), (W / 2 + .02, .08), (W / 2 + .02, H - .06), (W / 2 - .12, H + .08), (-W / 2 + .12, H + .08), (-W / 2 - .02, H - .06)]
        with k.at(rx=90):
            k.prism(fillet(q, .04, 3, closed=True), -D / 2 - .02, D / 2 + .02, Mat("plastic_grain", "#4f6a4a", .7, wear=.3, dirt=.5, fade=.3), .015)
        words(k, "WATER", "Inter", .05, "#e6e3da", 0, -D / 2 - .0205, .5)


@kind("canopy_post", 2, {}, "petrol", scale=(1, 1), budget=900, coarse=120)
def canopy_post(k):
    """what holds up the roof over the pumps, 5 m; its top goes into the roof"""
    k.box((0, 0, .06), (.62, .62, .12), CONCRETE, .012)
    k.box((0, 0, 2.5), (.30, .30, 5.0), pc(k.each(["#e2dfd6", "#6d7073"])), .015, (1, 1, 8)), k.box((0, 0, .68), (.33, .33, 1.12), pc("#c9a227", wear=.6), .012, (1, 1, 3))
    k.box((.155, 0, 1.75), (.02, .16, .22), pc("#a8281f"), .004), k.box((0, -.158, 1.72), (.18, .012, .26), pc("#e6e3da"), .003)
    words(k, "NO SMOKING", "Inter", .02, "#a8281f", 0, -.1645, 1.78, .15, detail=True), words(k, "ENGINE OFF", "Inter", .02, "#23262a", 0, -.1645, 1.71, .15, detail=True)


@kind("canopy_light", 2, {}, "petrol", scale=(1, 1), budget=300, coarse=60, lit=True)
def canopy_light(k):
    """a flat light under a roof: the origin is the underside of the roof, it hangs below it"""
    k.ground, k.centre = False, (0, 0)
    w = k.each([.62, .95])
    k.box((0, 0, -.03), (w, .62, .06), pc("#d9d7cf"), .008), k.box((0, 0, -.0615), (w - .10, .52, .004), Mat("ceramic", lin("#f4f1e6") * .55, .2, wear=0, dirt=.12, glow=True), 0)
