"""Lorries at the kerb: deliveries, removals, builders' tippers, refuse, breakdown and tree crews, the fire brigade. All names on them are invented.
Along x, the nose at -x; the street side is the front (-y), the kerb behind. Origin: on the road, the middle of the length. items_wheels.py leaves them in free stretches of the parking lane."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import lump
from recipes_goods import words
from recipes_walk import art
from recipes_wheels import ALU, BLACK, arch
from recipes_works import CHROME, GALV, GLASS, STEEL, TYRE, lamp, road_wheel, side_words

FRAME = Mat("paint", "#1b1c1e", .6, .2, wear=.4, dirt=.8)
AMBER, RED = Mat("plastic", "#d8841c", .22, wear=0, dirt=.2), Mat("plastic", "#a81c18", .22, wear=0, dirt=.25)
WHITE = Mat("plastic", "#e4e6e4", .18, wear=0, dirt=.25)
RUB = Mat("rubber", "#1a1a1b", .85, wear=.1, dirt=.6)


def coat(c, wear=.08, dirt=.4, rough=.32, **kw):
    return Mat("paint", c, rough, .05, wear=wear, dirt=dirt, scale=2.2, **kw)


def slab(k, P, y0, y1, m, bev=.0, **kw):
    """an outline in x and z, from y0 to y1"""
    with k.at(rx=90):
        k.prism(P, -y1, -y0, m, bev, **kw)


def cab(k, P, W, m, r=.075):
    """pressed steel: the outline's corners and both rims are round"""
    P = np.asarray(P, float)
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    c = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    if k.lod < 2:
        P = np.array(fillet(P, np.where(c < .88, r, 0), 3 if not k.lod else 1, closed=True))
    slab(k, P, -W, W, m, r, steps=3)


def both(k, fn):
    """the street side as it is, the kerb side by a half turn: fn(sign of x)"""
    for s in (1, -1):
        with k.at(rz=0 if s > 0 else 180):
            fn(s)


def running(k, x0, x1, xf, rears, R, W, z, rim="#a3a39b", tank=True, w=.24):
    """rails, axles, wheels, flaps, tank, bar and lamps behind. z = top of the rails"""
    for s in (-1, 1):
        k.box(((x0 + x1) / 2, s * .42, z - .11), (x1 - x0, .08, .22), FRAME, .004)
        road_wheel(k, (xf, s * (W - .15), R), R, w, rim, side=-s, nuts=8, dish=.5)
        for x in rears:
            road_wheel(k, (x, s * (W - .15), R), R, w, rim, side=-s, nuts=8, dish=-.35)
            with k.at(x, s * (W - .15 - w * 1.18), R, rx=90):
                k.lathe([(R * .62, -w * .43), (R * .95, -w * .48), (R, -w * .36), (R, w * .36), (R * .95, w * .48), (R * .62, w * .43)], TYRE, 18, least=10)
        xm = max(rears) + R * 1.25
        k.box((xm, s * (W - .27), R * 1.05), (.012, .46, R * 1.05), RUB, 0)
        lamp(k, (x1 + .004, s * (W - .22), z - .12), (.24, .09), "#a81c18"), lamp(k, (x1 + .004, s * (W - .42), z - .12), (.09, .09), "#e4e6e4")
        k.box((x1 - .06, s * .42, z - .38), (.06, .06, .36), FRAME, .004)
    for x in (xf, *rears):
        k.tube([(x, -W + .3, R), (x, W - .3, R)], .06, FRAME, 8)
        if x != xf:
            k.lathe([(0, -.17), (.17, -.10), (.20, 0), (.17, .10), (0, .17)], FRAME, 12, c=(x, 0, R), sy=1.0, detail=True)
    for i in range(3 if len(rears) else 0):
        a, b = xf + .4 + i * (min(rears) - xf - .8) / 3, xf + .4 + (i + 1) * (min(rears) - xf - .8) / 3 - .06
        k.tube([(a, 0, z - .28), (b, 0, z - .30)], .045, FRAME, 8, detail=True)
    k.box((x1 - .04, 0, z - .56), (.08, 2 * W - .30, .10), FRAME, .006), k.box((x1 + .003, 0, z - .15), (.006, .30, .15), Mat("paper", "#e6e3d6", .5, wear=.1, dirt=.4), 0)
    if tank:
        c = (xf + min(rears)) / 2 + .1
        with k.at(c, -W + .34, z - .34, ry=90):
            k.lathe(fillet([(0, -.42), (.24, -.42), (.24, .42), (0, .42)], .03), ALU, 18)
        for e in (-.25, .25):
            k.tube([(c + e, -W + .34 + .245 * math.cos(a), z - .34 + .245 * math.sin(a)) for a in np.linspace(0, TAU, 17)[:-1]], .008, FRAME, 4, closed=True, flat=.3, detail=True)
        k.box((c, W - .32, z - .33), (.62, .40, .40), FRAME, .02)      # batteries
        for e in range(3):
            k.box((c - .2 + e * .2, W - .115, z - .33), (.02, .01, .34), GALV, 0, detail=True)


def mirrors(k, x, W, z, h=.42):
    for s in (-1, 1):
        k.tube([(x, s * W, z + h + .10), (x - .05, s * (W + .24), z + h + .08), (x - .05, s * (W + .24), z - .05), (x, s * W, z - .08)], .011, BLACK, 6)
        k.box((x - .05, s * (W + .24), z + h * .62), (.055, .19, h * .62), BLACK, .014), k.box((x - .05, s * (W + .24), z + h * .10), (.055, .19, h * .30), BLACK, .014)
        k.box((x - .021, s * (W + .24), z + h * .62), (.002, .16, h * .54), Mat("steel", "#c3cbd0", .05, wear=0, dirt=.1), 0, detail=True), k.box((x - .021, s * (W + .24), z + h * .10), (.002, .16, h * .23), Mat("steel", "#c3cbd0", .05, wear=0, dirt=.1), 0, detail=True)


def seam(k, P, W, m=None):
    """the gap round a door on both sides: a line of points in x and z"""
    for s in (-1, 1):
        for a, b in zip(P[:-1], P[1:]):
            k.beam((a[0], s * (W + .0005), a[1]), (b[0], s * (W + .0005), b[1]), .011, .003, m or Mat("paint", "#0d0e0f", .9, wear=0, dirt=0), up=(0, 1, 0), bev=0, detail=True)


def well(k, x, R, W, z0, f=1.28):
    """the dark of a wheel's arch on a flat side that comes down lower than the arch goes up, and its lip"""
    t = math.asin(min(.98, (z0 - R) / (R * f)))
    P = [(x + R * f * math.cos(a), R + R * f * math.sin(a)) for a in np.linspace(math.pi - t, t, 13)]
    for s in (-1, 1):
        slab(k, P, *sorted((s * (W - .002), s * (W + .003))), Mat("paint", "#0b0c0d", .95, wear=0, dirt=.2))
        k.tube([(a, s * (W + .006), b) for a, b in P], .024, BLACK, 5)


def pane(k, P, W, s, m=GLASS, wheel=False):
    """a side window; what one makes out behind it (P goes round from the sill's front end): the back of a seat with its headrest and, where somebody drives, the upper half of the wheel"""
    slab(k, P, *((W + .001, W + .006) if s > 0 else (-W - .006, -W - .001)), m)
    if m is not GLASS:
        return
    (a, z), b, top = P[0], P[1][0], P[2][1]
    dim = lambda d: (W + .006, W + .006 + d) if s > 0 else (-W - .006 - d, -W - .006)  # noqa: E731
    seat, x, h = Mat("plastic", "#1c2225", .2, wear=0, dirt=.05), b - .10 - .20 * (b - a), top - z
    if b - a > .5:
        slab(k, [(x - .15, z + .004), (x + .17, z + .004), (x + .19, z + h * .44), (x + .14, z + h * .56), (x - .06, z + h * .56), (x - .12, z + h * .46)], *dim(.0006), seat)
        slab(k, [(x - .05, z + h * .60), (x + .12, z + h * .60), (x + .13, z + h * .80), (x + .09, z + h * .86), (x - .01, z + h * .86), (x - .05, z + h * .80)], *dim(.0006), seat)
    if wheel:
        o, r = a + .30, .19
        A = np.linspace(.15, math.pi - .15, 11)
        ring = [(o + (r * math.cos(t)) * .62 + r * math.sin(t) * .30, z + .006 + r * math.sin(t)) for t in A]
        inner = [(o + ((r - .026) * math.cos(t)) * .62 + (r - .026) * math.sin(t) * .30, z + .006 + (r - .026) * math.sin(t)) for t in A]
        slab(k, ring + inner[::-1], *dim(.0006), seat)


def cabover(k, xf, W, R, m, H=2.28, L=1.72, z0=.48, ax=1.0, bumper=BLACK, crew=False, visor=None, marks=3):
    """a cab over its engine: flat face, large pane, doors behind the wheels' arch"""
    X = lambda x: xf + x  # noqa: E731
    b = z0 + (H - z0) * .53                      # the sill
    cab(k, [(X(.06), z0)] + arch(X(ax), z0, R * 1.26, 11) + [(X(L), z0), (X(L), H), (X(.50), H), (X(.30), H - .05), (X(.05), b), (X(0), b - .12), (X(0), z0 + .12)], W, m)
    for s in (-1, 1):                            # lips of the arches, steps
        k.tube([(x, s * (W + .004), z) for x, z in arch(X(ax), z0, R * 1.27, 11)], .022, BLACK, 5)
        k.box((X(ax + R * 1.45 + .12), s * (W - .06), z0 - .06), (.34, .14, .03), GALV, .003) if L > ax + R * 1.26 + .3 else None
    p, q = np.array([X(.058), 0, b + .03]), np.array([X(.285), 0, H - .085])
    k.beam(p, q, 2 * W - .18, .014, GLASS, (1, 0, 0), .004)
    n = np.array([-(q - p)[2], 0, (q - p)[0]]) / np.linalg.norm(q - p)
    for y in (-.42, .36):                        # wipers
        k.beam(p + [0, y + .20, .02] + n * .014, p + (q - p) * .16 + [0, y - .30, 0] + n * .014, .014, .012, BLACK, (1, 0, 0), 0, detail=True)
    for s in (-1, 1):
        pane(k, [(X(.20), b + .04), (X(1.16), b + .04), (X(1.16), H - .13), (X(.41), H - .13)], W, s, wheel=True)
        if crew:
            pane(k, [(X(1.36), b + .04), (X(L - .18), b + .04), (X(L - .18), H - .13), (X(1.36), H - .13)], W, s)
        k.box((X(1.06), s * (W + .014), b - .10), (.16, .022, .035), BLACK, .006, detail=True)
        k.box((X(.012), s * (W - .19), z0 + .36), (.04, .42, .23), BLACK, .02), k.box((X(.0), s * (W - .20), z0 + .36), (.05, .30, .16), CHROME, .02), k.box((X(-.026), s * (W - .20), z0 + .36), (.012, .25, .12), WHITE, .005), k.box((X(-.004), s * (W - .05), z0 + .36), (.05, .08, .15), AMBER, .01)
        k.tube([(X(1.24), s * (W + .02), b - .02), (X(1.24), s * (W + .03), H - .30)], .011, BLACK, 6, detail=True)
    seam(k, [(X(.17), z0 + .40), (X(.17), b - .02), (X(.40), H - .09), (X(1.21), H - .09), (X(1.21), z0 + .10)], W)
    if crew:
        seam(k, [(X(1.31), z0 + .10), (X(1.31), H - .09), (X(L - .12), H - .09), (X(L - .12), z0 + .10), (X(1.31), z0 + .10)], W)
    for i in range(3):
        k.box((X(-.004), 0, z0 + .30 + i * .075), (.02, 2 * W - .95, .030), BLACK, .003)
    k.box((X(-.03), 0, z0 + .04), (.12, 2 * W + .02, .22), bumper, .025), k.box((X(-.094), .0, z0 + .03), (.006, .30, .15), Mat("paper", "#e6e3d6", .5, wear=.1, dirt=.4), 0)
    for y in np.linspace(-W * .7, W * .7, marks) if marks else ():
        k.box((X(.56), y, H + .014), (.09, .06, .030), AMBER, .006)
    if visor:
        k.beam((X(.18), 0, H - .06), (X(.40), 0, H + .03), 2 * W - .10, .03, visor, (0, 0, 1), .006)
    mirrors(k, X(.26), W, b)
    return X(L)


def hooded(k, xf, W, R, m, H=2.55, hood=1.35, L=2.95, z0=.62, ax=1.05, bumper=CHROME, crew=False, stack=True, marks=5, grille=CHROME, low=0.0):
    """a cab behind its engine: bonnet, two wings, steps, a pipe that stands up"""
    X = lambda x: xf + x  # noqa: E731
    hz = z0 + .98 - low
    slab(k, [(X(.05), z0 + .08), (X(hood + .1), z0 + .08), (X(hood + .1), hz + .03), (X(hood * .55), hz - .02), (X(.22), hz - .10), (X(.06), hz - .22)], -W * .72, W * .72, m, .05)
    for s in (-1, 1):
        P = [(X(.10), z0 - .06)] + arch(X(ax), z0 - .06, R * 1.18, 11) + [(X(hood + .16), z0 - .06), (X(hood + .16), z0 + .50), (X(ax + R * 1.0), z0 + .72 - low * .5), (X(.38), z0 + .74 - low * .5), (X(.12), z0 + .56 - low * .5)]
        slab(k, P, *sorted((s * W * .66, s * W * .985)), m, .04)
        k.box((X(.085), s * W * .83, z0 + .30), (.05, W * .24, .17), CHROME, .02), k.box((X(.055), s * W * .83, z0 + .30), (.012, W * .19, .12), WHITE, .006), k.box((X(.10), s * W * .965, z0 + .30), (.06, .05, .14), AMBER, .008)
        k.box((X(hood + .55), s * (W - .10), z0 - .10), (.70, .22, .03), GALV, .003), k.box((X(hood + .55), s * (W - .06), z0 - .36), (.60, .20, .03), GALV, .003), k.box((X(hood + .55), s * (W - .20), z0 - .22), (.66, .04, .30), FRAME, .003)
    cab(k, [(X(hood), z0), (X(L), z0), (X(L), H), (X(hood + .62), H), (X(hood + .42), H - .05), (X(hood + .06), hz + .05), (X(hood), hz)], W, m)
    p, q = np.array([X(hood + .070), 0, hz + .09]), np.array([X(hood + .405), 0, H - .085])
    k.beam(p, q, 2 * W - .20, .014, GLASS, (1, 0, 0), .004)
    n = np.array([-(q - p)[2], 0, (q - p)[0]]) / np.linalg.norm(q - p)
    for y in (-.42, .36):
        k.beam(p + [0, y + .20, .0] + n * .014, p + (q - p) * .16 + [0, y - .30, 0] + n * .014, .014, .012, BLACK, (1, 0, 0), 0, detail=True)
    e = X(hood + 1.30) if crew else X(L - .26)
    for s in (-1, 1):
        pane(k, [(X(hood + .20), hz + .10), (e, hz + .10), (e, H - .14), (X(hood + .51), H - .14)], W, s, wheel=True)
        if crew:
            pane(k, [(e + .18, hz + .10), (X(L - .20), hz + .10), (X(L - .20), H - .14), (e + .18, H - .14)], W, s)
        k.box((e - .10, s * (W + .014), hz - .02), (.16, .022, .035), BLACK, .006, detail=True)
    seam(k, [(X(hood + .17), z0 + .12), (X(hood + .17), hz + .06), (X(hood + .50), H - .10), (e + .05, H - .10), (e + .05, z0 + .12), (X(hood + .17), z0 + .12)], W)
    if crew:
        seam(k, [(e + .13, z0 + .12), (e + .13, H - .10), (X(L - .14), H - .10), (X(L - .14), z0 + .12), (e + .13, z0 + .12)], W)
    k.box((X(.045), 0, z0 + .42 - low * .5), (.05, W * 1.10, .62 - low), grille, .02)
    for i in range(7):
        k.box((X(.016), 0, z0 + .17 + i * (.083 - low * .13)), (.012, W * 1.00, .028), FRAME, .002)
    k.box((X(-.02), 0, z0 - .12), (.14, 2 * W - .02, .26), bumper, .03), k.box((X(-.094), .0, z0 - .12), (.006, .30, .15), Mat("paper", "#e6e3d6", .5, wear=.1, dirt=.4), 0)
    for y in np.linspace(-W * .7, W * .7, marks) if marks else ():
        k.box((X(hood + .72), y, H + .014), (.09, .06, .030), AMBER, .006)
    if stack:
        k.tube([(X(L + .10), W - .20, z0), (X(L + .10), W - .20, H + .42), (X(L + .16), W - .20, H + .54)], .055, CHROME, 12)
        k.lathe([(.075, z0 + .6), (.078, z0 + .62), (.078, H - .15), (.075, H - .13)], Mat("steel", "#b0b3b4", .3, wear=.1), 14, c=(X(L + .10), W - .20, 0))
    mirrors(k, X(hood + .34), W, hz + .10, .46)
    return X(L)


def strips(k, x0, x1, y, z):
    red = Mat("plastic", "#b0201c", .25, wear=0, dirt=.3)
    for i, x in enumerate(np.arange(x0 + .1, x1 - .3, .62)):
        k.box((x + .14, y, z), (.28, .004, .045), red if i % 2 else WHITE, 0, detail=i % 2 == 0)


def shutter(k, x, W, z0, z1, m, slats=11):
    """a door that rolls up, closed, seen from +x"""
    k.box((x - .010, 0, (z0 + z1) / 2), (.02, 2 * W, z1 - z0), m, 0)
    for i in range(1, slats):
        k.box((x + .001, 0, z0 + (z1 - z0) * i / slats), (.004, 2 * W, .012), Mat("paint", lin("#3a3c3e"), .8, wear=0), 0)
    k.box((x + .012, 0, z0 + .28), (.02, .34, .05), STEEL, .004), k.box((x + .012, -W * .25, z0 + .07), (.02, .16, .04), STEEL, .003, detail=True), k.box((x + .012, 0, z0 + .10), (.03, .9, .03), STEEL, .004, detail=True)


def box(k, x0, x1, W, z0, H, m, alu=ALU, ribs=False, back=None, lift=True, dents=0):
    """a closed body: skin, posts of aluminium, rail, small lamps, a door that rolls"""
    top = z0 + H
    k.box(((x0 + x1) / 2, 0, z0 + H / 2), (x1 - x0 - .03, 2 * W - .03, H - .02), m, .02, (8, 2, 4) if dents else (2, 1, 1))
    for s in (-1, 1):
        k.box(((x0 + x1) / 2, s * (W - .02), z0 + .05), (x1 - x0, .05, .15), alu, .006), k.box(((x0 + x1) / 2, s * (W - .025), top - .04), (x1 - x0, .06, .10), alu, .015)
        for x in (x0 + .04, x1 - .04):
            k.box((x, s * (W - .035), z0 + H / 2), (.09, .08, H), alu, .02)
        strips(k, x0 + .1, x1 - .1, s * (W + .0065), z0 + .05)
        for x in (x0 + .12, x1 - .12):
            k.box((x, s * (W + .008), top - .04), (.08, .014, .035), AMBER if x < 0 else RED, .003)
        if ribs:
            for x in np.arange(x0 + .5, x1 - .2, .5):
                k.box((x, s * (W - .012), z0 + H / 2), (.04, .010, H - .28), m.but(tint=m.tint * .94), 0)
    for x in (x0 + .03, x1 - .03):
        k.box((x, 0, top - .04), (.07, 2 * W, .10), alu, .02), k.box((x, 0, z0 + .02), (.07, 2 * W, .16), alu, .008)
    shutter(k, x1 + .008, W - .12, z0 + .10, top - .10, back or m.but(tint=m.tint * .95))
    for y in (-.25, 0, .25):
        k.box((x1 + .012, y, top - .04), (.014, .08, .035), RED, .003)
    if lift:
        k.box((x1 + .16, 0, z0 - .60), (.34, 2 * W - .5, .07), GALV, .006), k.box((x1 + .06, 0, z0 - .04), (.12, 2 * W - .1, .06), FRAME, .006)


def heap(k, x0, x1, W, z0, z1, m, seed=0, big=.10, n=26):
    """a load in an open body: higher in the middle"""
    def f(u, v):
        x, y = x0 + (x1 - x0) * u, (v - .5) * 2 * W
        e = (1 - (2 * u - 1) ** 4) * (1 - (2 * v - 1) ** 4)
        return np.column_stack([x, y, z0 + (z1 - z0) * e + big * (vnoise(np.column_stack([x, y, 0 * x]), .4, seed, 3) - .5) * 1.6 * np.minimum(1, e * 3)])
    k.grid(f, n, 14, m, sharp=70)


def beacon(k, x, y, z, m=AMBER, r=.06):
    k.lathe(fillet([(0, 0), (r * 1.1, 0), (r * 1.1, .02), (r, .02), (r, .11), (0, .13)], .008), m, 12, c=(x, y, z)), k.lathe([(0, .0), (r * 1.2, 0), (r * 1.2, .02), (0, .02)], BLACK, 12, c=(x, y, z - .01), detail=True)


def bar(k, x, W, z, m1, m2):
    """a bar of lights across the roof"""
    k.box((x, 0, z + .03), (.20, 2 * W, .04), BLACK, .008)
    for i in range(6):
        k.box((x, (i - 2.5) * W / 3, z + .095), (.18, W / 3 - .02, .09), (m1, m1, WHITE, WHITE, m2, m2)[i], .015)


# ------------------------------------------------------------------ deliveries
BOX = [  # cab, body, name, font, size, letters, line below, drawing
    ("#e6e4dc", "#e2e0d8", "TWO TIRED MOVERS", "Righteous", .46, "#2f4a63", "WE CARRY - YOU POINT", "hills"),
    ("#2f5a3a", "#e6e2d2", "LEAF & LADLE", "Shrikhand", .60, "#2f5a3a", "PRODUCE FOR KITCHENS", "sun"),
    ("#d8d5ca", "#cfccc0", None, None, 0, None, None, None),
    ("#e4e4e0", "#e9eae6", "SALT PIER FISH CO.", "AlfaSlabOne", .44, "#1f4a6a", "ON ICE SINCE FOUR THIS MORNING", "crab"),
    ("#e2792a", "#ece9de", "HAUL IT YOURSELF", "Bungee", .44, "#d9611c", "$29 A DAY - 415 555 0142", None),
    ("#e6e6e2", "#dfe3e4", "NORTHWIND LINENS", "AbrilFatface", .50, "#3a5a86", "table cloths - towels - aprons", None),
    ("#3a4a5a", "#dcd9ce", "THE LONG COUCH CO.", "Limelight", .46, "#8a2f28", "", None),
    ("#1f2124", "#26282c", "NIGHT SHIFT BAKERY", "Lobster", .62, "#e9cf96", "bread before six", None),
]


@kind("box_truck", 8, {}, "trucks", scale=(1, 1), budget=17000, coarse=1600)
def box_truck(k):
    """0 movers, 1 vegetables, 2 a plain one covered in tags, 3 fish, with a cooler over the cab, 4 one for hire, 5 linen, 6 open behind, its ramp out, half full, 7 a black one of a bakery"""
    n = k.n
    cab, body, name, font, size, ink, line, pic = BOX[n]
    W, R, z = 1.02, .40, .98
    long = [5.0, 4.6, 4.3, 4.6, 4.9, 4.6, 4.7, 4.3][n]
    L = 1.80 + long + .12
    xf = -L / 2
    m = coat(body, .05 if n != 2 else .2, .4 if n != 2 else .6)
    running(k, xf + .3, xf + L - .04, xf + 1.0, (xf + 1.0 + (L - 1.0) * .66,), R, W, z - .02)
    cabover(k, xf, W, R, coat(cab, .06 if n != 2 else .25, .45), H=2.26, bumper=BLACK if n % 2 else Mat("paint", "#d9d7cf", .4, wear=.3, dirt=.5))
    x0, x1, B, H = xf + 1.82, xf + 1.82 + long, 1.18, [2.45, 2.20, 2.15, 2.15, 2.40, 2.25, 2.35, 2.10][n]
    if n != 6:
        box(k, x0, x1, B, z, H, m, ribs=n in (2, 4), dents=n == 2, lift=n != 4)
    else:                                        # open: walls, floor, roof, what is in it, the ramp
        for s in (-1, 1):
            k.box(((x0 + x1) / 2, s * (B - .02), z + H / 2), (long, .04, H), m, .006), k.box(((x0 + x1) / 2, s * (B - .02), z + .05), (long, .06, .15), ALU, .006), k.box(((x0 + x1) / 2, s * (B - .025), z + H - .04), (long, .07, .10), ALU, .015)
            strips(k, x0 + .1, x1 - .1, s * (B + .012), z + .05)
            for x in (x0 + .04, x1 - .04):
                k.box((x, s * (B - .03), z + H / 2), (.09, .09, H), ALU, .02)
            for q in (.7, 1.3):
                k.box(((x0 + x1) / 2, s * (B - .055), z + q), (long - .1, .03, .07), Mat("wood", "#b08a5c", .8, wear=.4), .003)
        k.box(((x0 + x1) / 2, 0, z + .02), (long, 2 * B - .06, .06), Mat("wood_grey", "#8a7a62", .9, wear=.5, dirt=.5), .003), k.box(((x0 + x1) / 2, 0, z + H - .02), (long, 2 * B - .06, .04), m, .006), k.box((x0 + .02, 0, z + H / 2), (.04, 2 * B - .06, H), m, .003)
        k.tube([(x1 - .30, -B + .1, z + H - .16), (x1 - .30, B - .1, z + H - .16)], .10, m, 12), k.box((x1 - .02, 0, z + H - .06), (.09, 2 * B, .13), ALU, .015), k.box((x1 - .02, 0, z + .0), (.09, 2 * B, .13), ALU, .006)
        box_c = ("#b58f60", "#c09a6a", "#a98252")
        for i in range(17):                      # boxes, a settee on its end, a lamp, a rolled rug
            a, r = i % 5, i // 5
            s = k.u(.40, .48)
            k.box((x0 + .55 + (r % 2) * .55 + k.u(-.03, .03), -B + .32 + a * .42, z + .05 + (r // 2) * .47 + s / 2), (.5, .40, s), Mat("cardboard", box_c[i % 3], .85, wear=.15, dirt=.2), .003)
        with k.at(x0 + 1.95, .45, z + .05, ry=0):
            c = Mat("fleece", "#7a4a3a", .95, wear=0, dirt=.2)
            k.pillow((0, 0, .92), (.42, .85, 1.75), c, .10, (3, 6, 10), puff=.02), k.pillow((.26, .0, .92), (.24, .62, 1.35), c.but(tint=c.tint * 1.15), .08, (2, 4, 8), puff=.03)
        k.tube([(x0 + 2.4, -.75, z + .05), (x0 + 2.35, -.80, z + 1.95)], .09, Mat("rug", "#a8604a", .95, wear=0), 12)
        M = Mat("cardboard", "#b58f60", .85, wear=.15, dirt=.2)
        for x, y, zz, s in ((x1 - .75, .55, z + .05, .5), (x1 - .72, .55, z + .55, .42), (x1 - 1.35, -.35, z + .05, .46)):
            k.box((x, y, zz + s / 2), (s, s * .95, s), M, .003), k.box((x, y, zz + s + .001), (.06, s * .95, .002), Mat("film", "#c9b088", .3), 0, detail=True)
        a, b = np.array([x1 + .02, -.30, z + .02]), np.array([x1 + 2.75, -.30, .03])
        k.beam(a, b, .72, .035, ALU, (0, 0, 1), .004)
        for y in (-.35, .35):
            k.beam(a + [0, y, .03], b + [0, y, .03], .03, .05, ALU, (0, 0, 1), .003)
        for i in range(1, 12):
            k.box(a + (b - a) * i / 12 + [0, 0, .020], (.03, .66, .012), ALU, 0, detail=True)
        k.box((x1 + 1.0, .75, .27), (.5, .45, .54), M, .003), k.box((x1 + 1.02, .72, .77), (.42, .42, .46), Mat("cardboard", "#c09a6a", .85, wear=.15, dirt=.2), .003)
        for y in (-.25, .0, .25):
            k.box((x1 + .03, y, z + H - .05), (.014, .08, .035), RED, .003)
    mid, y = (x0 + x1) / 2, B + {4: -.004, 6: .001}.get(n, -.012)      # over the ribs, on the wall
    if name:
        side_words(k, L, z + H * (.60 if n != 3 else .50), y, name, font, size, ink, long - (.7 if not pic else 1.9), mid + (.55 if pic else 0))
        if line:
            side_words(k, L, z + H * (.60 if n != 3 else .50) - size * .92, y, line, "BarlowCondensed-Bold", .17, ink if n != 4 else "#2f3a44", long - 1.7, mid + (.55 if pic else 0))
        side_words(k, L, 1.20, W, ("PH 555 0119", "555 0173", "", "555 0166", "NO. 47", "555 0128", "555 0151", "555 0109")[n], "BarlowCondensed-Medium", .075, ink if n not in (1, 4, 6, 7) else "#e9e6dc", .7, xf + .75) if n != 2 else None
    if pic:
        for s in (0, 180):
            with k.at(rz=s):
                q = {"hills": ("#c86a3c", "#e3a83c", "#2f5a7a"), "sun": ("#d9782c", "#e3b33c", "#4a8a4a"), "crab": ("#c8452c", "#c8452c", "#c8452c")}[pic]
                art(k, pic, (x0 + .82) * (1 if s == 0 else -1), z + H * .52, 1.25, lambda a, b: -y - .001, *q)
    if n == 5:
        for s in (-1, 1):
            for i in range(3):
                k.box((mid, s * (B - .010), z + .34 + i * .10), (long - .22, .004, .055), Mat("paint", ("#3a5a86", "#8fb0c8", "#3a5a86")[i], .35, wear=.1, dirt=.3), 0)
    if n == 4:
        for s in (-1, 1):
            k.box((mid, s * (B - .004), z + .42), (long - .22, .004, .42), Mat("paint", "#d9611c", .35, wear=.1, dirt=.3), 0)
        side_words(k, L, z + .42, y + .004, "AND YOU WILL FEEL IT TOMORROW", "BarlowCondensed-Bold", .20, "#f3ead0", long - .8, mid)
    if n == 3:                                   # the cooler over the cab, a tank for it
        g = Mat("paint", "#e6e5e0", .4, wear=.1, dirt=.4)
        k.box((x0 - .24, 0, z + H - .42), (.46, 1.75, .72), g, .10)
        for i in range(6):
            k.box((x0 - .475, 0, z + H - .66 + i * .085), (.012, 1.35, .035), BLACK, .002)
    if n == 2:                                   # everybody has written on it
        T = (("ROZE", -.75, 1.10, .95, "#2f6f9a"), ("KELPO", .95, .95, .80, "#c0392b"), ("snag", 1.0, 1.75, .30, "#1c1c1e"), ("omen", -1.2, 1.80, .34, "#5a2f7a"), ("WET", .1, 1.78, .28, "#1c1c1e"), ("tj + v", -.2, .42, .20, "#1c1c1e"))
        for s in (0, 180):
            with k.at(rz=s):
                f = 1 if s == 0 else -1
                for i, (t, x, zz, h, c) in enumerate(T[::f]):
                    xx = mid * f + x * (1 if s == 0 else -.9)
                    if h > .5:
                        words(k, t, "SedgwickAveDisplay-Regular", h * 1.06, "#17181a", xx + .03, -B + .004, z + zz - .03, 1.75, deep=.001), words(k, t, "SedgwickAveDisplay-Regular", h, c, xx, -B + .000, z + zz, 1.7, deep=.001)
                    else:
                        words(k, t, ("PermanentMarker", "RockSalt-Regular")[i % 2], h, c, xx, -B + .001, z + zz, 1.2, deep=.001)
        with k.at(rz=90):
            words(k, "SNAG", "SedgwickAveDisplay-Regular", .8, "#d9b32c", 0, -x1 - .021, z + 1.0, 1.7, deep=.001), words(k, "wash me", "RockSalt-Regular", .16, "#4a4844", .3, -x1 - .021, z + 1.75, .9, deep=.001)
    elif n not in (4, 6):
        with k.at(rz=90):
            words(k, ("555 0119", "555 0173", "", "FRESH FISH", "", "CLEAN & PRESSED", "", "BREAD")[n], "BarlowCondensed-Bold", .20, ink, 0, -x1 - .021, z + H * .62, 1.5, deep=.002)


# ------------------------------------------------------------------ builders
@kind("dump_truck", 5, {}, "trucks", scale=(1, 1), budget=17000, coarse=1600)
def dump_truck(k):
    """0 orange, full of earth, 1 white with asphalt under a cloth, 2 an old green one, empty, 3 a small one with rubble, 4 red with sand, the body raised"""
    n = k.n
    c = ("#d8741f", "#e2e1da", "#3a5540", "#dcd9cf", "#8f2a22")[n]
    m = coat(c, .15 if n != 2 else .35, .55)
    small = n == 3
    W, R, z = (1.02, .40, .92) if small else (1.18, .51, 1.12)
    L = 5.9 if small else 7.6
    xf = -L / 2
    rears = (xf + 4.45,) if small else (xf + 5.35, xf + 6.62)
    running(k, xf + .3, xf + L - .15, xf + (1.0 if small else 1.08), rears, R, W, z, ("#d5d4cd", "#b9bbbc", "#c9a03a", "#d5d4cd", "#d5d4cd")[n])
    if small:
        xc = cabover(k, xf, W, R, coat(c, .15, .5), H=2.20)
    else:
        xc = hooded(k, xf, W, R, coat(c, .12 if n != 2 else .35, .5), H=2.62, L=2.75, z0=.74, ax=1.08, bumper=CHROME if n != 2 else BLACK, crew=False)
    x0, x1, B, H = xc + .22, xf + L + .05, W + .02, .62 if small else .95
    body = coat(c if n != 1 else "#3a3d40", .45, .75, .45)

    def bed():
        zb = z + .16
        k.box(((x0 + x1) / 2, 0, zb), (x1 - x0, 2 * B - .1, .08), body, .006)
        for s in (-1, 1):
            k.box(((x0 + x1) / 2, s * (B - .03), zb + H / 2), (x1 - x0, .05, H), body, .006), k.box(((x0 + x1) / 2, s * (B - .02), zb + H), (x1 - x0 + .04, .11, .09), body, .012)
            for x in np.linspace(x0 + .15, x1 - .2, 5 if small else 7):
                k.box((x, s * (B + .02), zb + H / 2), (.08, .07, H - .04), body, .010)
        k.box((x0 + .03, 0, zb + (H + .1) / 2), (.06, 2 * B - .1, H + .15), body, .006), k.beam((x0 + .02, 0, zb + H + .15), (x0 - (.55 if small else 1.05), 0, zb + H + .26), 2 * B - .3, .05, body, (0, 0, 1), .008)
        k.beam((x1 - .03, 0, zb + .02), (x1 + .10, 0, zb + H - .06), 2 * B - .12, .05, body, (1, 0, 0), .006)
        for y in (-.6, 0, .6):
            k.beam((x1 + .02, y, zb + .04), (x1 + .13, y, zb + H - .08), .07, .05, body, (1, 0, 0), .006)
        for s in (-1, 1):
            k.tube([(x1 - .01, s * (B - .04), zb + H + .02), (x1 + .12, s * (B - .04), zb + H - .04)], .035, FRAME, 8), lamp(k, (x1 + .16, s * (B - .2), zb + .10), (.10, .10), "#a81c18")
        zt = zb + H
        if n == 0:
            heap(k, x0 + .06, x1 - .02, B - .07, zt - .18, zt + .42, Mat("soil", "#6a4a32", .98, wear=0, dirt=.3), 3)
            for i in range(26):
                a, b = k.u(x0 + .4, x1 - .4), k.u(-.7, .7)
                k.lathe([(0, -.04), (.05, -.01), (.045, .03), (0, .05)], Mat("soil", ("#7a5a3e", "#5a3e2a")[i % 2], .98), 6, c=(a, b, zt + .16 + .16 * (1 - (b / .8) ** 2) * (1 - (2 * (a - x0) / (x1 - x0) - 1) ** 4)), sharp=60, detail=True)
        elif n == 1:                             # a cloth drawn over it, held by its frame
            k.grid(lambda u, v: np.column_stack([x0 + .02 + (x1 - x0) * u, (v - .5) * 2 * (B - .02), zt + .05 + .30 * (1 - (2 * v - 1) ** 2) + .05 * np.sin(u * 22) * (1 - (2 * v - 1) ** 2) + .02 * vnoise(np.column_stack([u * 5, v * 3, 0 * u]), .3, 2)]), 30, 12, Mat("film", "#23262a", .6, wear=.1, dirt=.5), thick=.006)
            for s in (-1, 1):
                k.tube([(x0 + .8, s * (B + .08), zb + .25), (x1 - .15, s * (B + .10), zt + .02), (x1 - .02, s * (B - .1), zt + .12)], .022, GALV, 7)
        elif n == 3:
            heap(k, x0 + .06, x1 - .02, B - .07, zt - .12, zt + .22, Mat("concrete", "#9a948a", .95, wear=0, dirt=.5), 6, .2)
            for i in range(34):
                a, b, s = k.u(x0 + .25, x1 - .25), k.u(-.75, .75), k.u(.08, .24)
                with k.at(a, b, zt + .12 + .14 * (1 - (b / .9) ** 2), k.u(-40, 40), k.u(-40, 40), k.u(0, 360)):
                    k.box((0, 0, 0), (s * 1.5, s, s * .5), Mat("concrete", ("#a8a298", "#8f8a80", "#b56a4a", "#c9c0ae")[i % 4], .95, wear=.2, dirt=.4), .008, detail=i > 16)
        elif n == 4:
            heap(k, x0 + .06, x1 - .02, B - .07, zt - .55, zt - .05, Mat("soil", "#c2a878", .98, wear=0, dirt=.1), 8, .05)
        else:                                    # two shovels and a broom left in the empty one
            for i, y in enumerate((-.3, .1)):
                k.tube([(x0 + .6, y, zb + .08), (x0 + 1.9, y + .2, zb + .10)], .016, Mat("wood", "#c0a070", .7, wear=.3), 7), k.box((x0 + .45, y - .03, zb + .08), (.30, .22, .02), STEEL, .004)
    if n == 4:
        k.box((xc + 1.4, 0, z + .3), (.16, .16, .5), STEEL, .01), k.tube([(xc + .8, 0, z - .1), (xc + 1.35, 0, z + 1.20)], .085, STEEL, 12), k.tube([(xc + .55, 0, z - .3), (xc + 1.05, 0, z + .55)], .12, FRAME, 12)
        a = 24
        px, pz = x1 - .5, z + .05
        with k.at(px, 0, pz, ry=a):
            with k.at(-px, 0, -pz):
                bed()
    else:
        bed()
    side_words(k, L, 1.40 if not small else 1.12, W, ("STEEP STREET PAVING", "HARDPAN & SONS", "O. QUILL TRUCKING", "BIG DUST DEMOLITION", "SLOPE & SHOVEL")[n], ("Oswald", "AlfaSlabOne", "Rye", "Anton", "Oswald")[n], .125 if not small else .11, "#e9e6da" if n in (2, 4) else "#24282c", 1.0 if not small else .92, xf + (2.05 if not small else .72))
    beacon(k, xc - .35, 0, 2.62 if not small else 2.20)


@kind("flat_truck", 6, {}, "trucks", scale=(1, 1), budget=17000, coarse=1600)
def flat_truck(k):
    """0 stakes and planks, 1 gardeners: brush, a mower, rakes, 2 a glazier's rack with panes, 3 tiles and bags on pallets, 4 pipes of a scaffold, 5 roofers: rolls, a kettle, ladders"""
    n = k.n
    cab = ("#e3e1d9", "#3f5f3a", "#d9dbda", "#2f4a6a", "#b8902c", "#7a2a24")[n]
    W, R, z = 1.02, .40, .94
    L = 6.6 if n != 4 else 7.2
    xf = -L / 2
    running(k, xf + .3, xf + L - .04, xf + 1.0, (xf + L * .70,), R, W, z - .02)
    xc = cabover(k, xf, W, R, coat(cab, .15, .5), H=2.24, crew=n == 1, L=1.72 if n != 1 else 2.55)
    x0, x1, B = xc + .12, xf + L, 1.14
    plank = Mat("wood_grey", "#8a7a62", .9, wear=.5, dirt=.6, var=.1)
    k.box(((x0 + x1) / 2, 0, z + .04), (x1 - x0, 2 * B, .10), FRAME, .01)
    for i in range(9):
        k.box(((x0 + x1) / 2, -B + .08 + i * (2 * B - .16) / 8, z + .105), (x1 - x0 - .04, (2 * B - .1) / 9 - .008, .035), plank.but(tint=plank.tint * k.u(.8, 1.15)), .002, grain=0)
    for s in (-1, 1):
        strips(k, x0, x1, s * (B + .003), z + .04)
    k.box((x0 + .04, 0, z + .70), (.06, 2 * B - .1, 1.2), GALV if n != 2 else FRAME, .01)
    D = z + .125
    if n in (0, 1, 5):                           # sides of stakes and boards
        st = Mat("wood", "#a8865a", .85, wear=.4, dirt=.5) if n != 5 else FRAME
        H = (.75, 1.05, .55)[(0, 1, 5).index(n)]
        for s in (-1, 1):
            for x in np.linspace(x0 + .15, x1 - .10, 6):
                k.box((x, s * (B - .03), D + H / 2), (.07, .035, H), FRAME, .004)
            for j in range(4):
                k.box(((x0 + x1) / 2, s * (B - .055), D + H * (j + .6) / 4), (x1 - x0 - .06, .022, H / 5.4), st.but(tint=st.tint * k.u(.85, 1.12)), .003, grain=0)
        for j in range(4):
            k.box((x1 - .03, 0, D + H * (j + .6) / 4), (.022, 2 * B - .15, H / 5.4), st.but(tint=st.tint * k.u(.85, 1.12)), .003, grain=1)
    if n == 0:
        for r in range(13):
            for i in range(9):
                if r == 12 and i > 4 or r < 7 and 0 < i < 8:
                    continue
                a = x0 + .15 + k.u(0, .1)
                Lp = min(4.3, x1 - a + (.5 if (i + r) % 4 == 0 else .05))
                k.box((a + Lp / 2, -.80 + i * .19 + k.u(-.01, .01), D + .04 + r * .053), (Lp, .175, .046), Mat("wood", ("#cdb184", "#d6bd92", "#c2a274")[(i * 5 + r) % 3], .8, wear=.05, dirt=.2), 0, grain=0, detail=r < 9 and i > 0)
        for x in (x0 + 1.2, x1 - 1.0):
            k.tube([(x, -B + .02, D + .1), (x, -.88, D + .73), (x, .88, D + .73), (x, B - .02, D + .1)], .022, Mat("canvas", "#d8a21c", .8, dirt=.4), 5, flat=.15, up=(0, 0, 1))
        words_ = ("YARDSTICK LUMBER", "RobotoCondensed", "#8a3a22")
    elif n == 1:
        g = Mat("coir", "#6a7440", .95, wear=0, dirt=.2)
        heap(k, x0 + .2, x1 - .1, B - .10, D + .35, D + 1.0, g, 4, .32)
        for i in range(150):
            a, b = k.u(x0 + .3, x1 - .3), k.u(-.9, .9)
            h = D + .45 + .5 * (1 - (2 * (a - x0) / (x1 - x0) - 1) ** 4) * (1 - b ** 4)
            q, r = k.u(0, TAU), k.u(.2, .55)
            k.tube([(a, b, h - .05), (a + r * .5 * math.cos(q), b + r * .4 * math.sin(q), h + .14), (a + r * math.cos(q), b + r * .7 * math.sin(q), h + .06)], (.010, .007, .003), Mat("wood_grey", ("#6a5a40", "#5f6b38", "#7a8a48")[i % 3], .9, wear=0), 3, detail=i > 60)
        k.box((xc - .45, 0, 2.36), (.9, 1.5, .03), GALV, .004)
        for i, y in enumerate((-.5, -.2, .1)):   # tools on the roof
            k.tube([(xc - 1.3, y, 2.42), (xc + 1.0, y + .1, 2.42)], .016, Mat("wood", "#c0a070", .7), 7)
            k.box((xc + 1.15, y + .1, 2.42), (.30, .20, .02), STEEL, .004)
        words_ = ("ROOT BOUND GARDENS", "Shrikhand", "#e9e2c8")
    elif n == 2:
        fr = Mat("paint", "#c9cbca", .4, wear=.2, dirt=.4)
        for x in np.linspace(x0 + .25, x1 - .15, 5):
            k.box((x, 0, D + 1.05), (.06, .10, 2.1), fr, .004)
            for s in (-1, 1):
                k.beam((x, s * .92, D + .06), (x, s * .10, D + 2.05), .05, .05, fr, (1, 0, 0), .004)
        for s in (-1, 1):
            for j in (0, 1, 2):
                h = .15 + j * .8
                y = .92 - .82 * h / 2.0
                k.box(((x0 + x1) / 2, s * (y + .03), D + h), (x1 - x0 - .1, .04, .06), fr, .004)
            k.box(((x0 + x1) / 2, s * .98, D + .06), (x1 - x0 - .1, .16, .05), Mat("rubber", "#26282a", .8), .004)
            for i, (a, w, h) in enumerate(((x0 + 1.2, 1.7, 1.75), (x0 + 3.2, 1.8, 1.4)) if s < 0 else ((x0 + 2.2, 3.0, 1.55),)):
                for j in range(3):
                    p, q = np.array([a, s * (1.00 + j * .014), D + .09]), np.array([a, s * (1.00 + j * .014 - .82 * h / 2.0), D + .09 + h * .98])
                    k.beam(p, q, w - j * .1, .007, Mat("plastic", ("#8fb3ae", "#a9c4c0", "#9dbab8")[j], .04, wear=0, dirt=.05), (0, 1, 0), .001)
                for e in (-.3, .3):
                    k.box((a + e * w, s * (1.04 - .82 * h * .5 / 2.0), D + .1 + h * .5), (.05, .03, .16), Mat("wood", "#b08a5c", .8), .003)
        words_ = ("CLEAR ENOUGH GLASS", "Righteous", "#2f4a63")
    elif n == 3:
        for i, x in enumerate((x0 + .75, x0 + 2.0, x0 + 3.3)):
            for j in range(3):
                k.box((x, -.45 + j * .45, D + .05), (1.0, .10, .09), Mat("wood", "#b99a6a", .85, wear=.3, dirt=.4), .003)
            for j in range(6):
                k.box((x - .45 + j * .18, 0, D + .11), (.11, 1.12, .022), Mat("wood", "#b99a6a", .85, wear=.3, dirt=.4), .002)
            if i == 1:                           # bags
                for r in range(5):
                    for a in range(2):
                        for b in range(2):
                            k.pillow((x - .24 + a * .48, -.27 + b * .54, D + .185 + r * .115), (.47, .52, .125), Mat("paper", ("#d9d0b8", "#c9bfa4")[(a + b + r) % 2], .85, wear=0, dirt=.3), .03, (3, 3, 1), noise=.010)
            else:                                # tiles in rows, wrapped
                c = ("#b0603c", "#8a8f90")[i // 2]
                for r in range(3):
                    for a in range(12):
                        k.box((x - .46 + a * .084, 0, D + .24 + r * .215), (.074, 1.02, .20), Mat("terracotta", c, .8, wear=.1, dirt=.2).but(tint=lin(c) * k.u(.85, 1.15)), .003, detail=r < 2)
                for a in (-.25, .25):
                    k.box((x + a, 0, D + .46), (.03, 1.045, .69), Mat("film", "#2a2c2e", .4), 0)
        words_ = ("TILE BY THE MILE", "Bungee", "#e6e2d2")
    elif n == 4:
        for i in range(34):
            y, zz = -.82 + (i % 12) * .148 + .07 * ((i // 12) % 2), D + .05 + (i // 12) * .085
            Lp = (5.0, 4.4, 5.0, 3.6)[i % 4]
            k.tube([(x0 + .12 + k.u(0, .12), y, zz), (x0 + .12 + Lp, y, zz)], .042, Mat("galv", "#a9adae", .45, wear=.3, dirt=.4), 9, caps=True)
        for i in range(7):
            k.box((x0 + 1.5, .1, D + .33 + i * .045), (2.4, .24, .038), Mat("wood", "#c2a274", .85, wear=.3, dirt=.4), .003, grain=0)
        k.box((x0 + 3.9, -.3, D + .52), (.8, .8, .45), Mat("paint", "#c8a22c", .5, wear=.4, dirt=.5), .01), k.box((x0 + 3.9, -.3, D + .70), (.72, .72, .10), Mat("rust", "#6a5a4a", .7), .02)
        for x in (x0 + 1.0, x1 - 1.2):
            k.tube([(x, -B + .02, D), (x, -.86, D + .30), (x, 0, D + .56), (x, .86, D + .30), (x, B - .02, D)], .022, Mat("canvas", "#c8452c", .8, dirt=.4), 5, flat=.15, up=(0, 0, 1))
        words_ = ("UPRIGHT SCAFFOLD", "Oswald", "#24282c")
    else:
        for i in range(12):
            x, y = x0 + .45 + (i % 4) * .32, -.55 + (i // 4) * .42
            k.lathe([(0, 0), (.13, 0), (.13, 1.0), (.03, 1.0), (.03, .98), (0, .98)], Mat("rubber", "#2b2c2e", .9, wear=.1, dirt=.4), 14, c=(x, y, D), sharp=40), k.lathe([(.1315, .3), (.1315, .55)], Mat("paper", ("#c8452c", "#e3ded0")[i % 2], .7), 14, c=(x, y, D))
        kx = x1 - 1.15                           # the kettle for the tar
        k.box((kx, 0, D + .55), (1.5, 1.1, .7), Mat("paint", "#c86a24", .6, wear=.5, dirt=.8), .04), k.box((kx, 0, D + .93), (1.4, 1.0, .08), Mat("rust", "#2c2623", .8, wear=.2, dirt=.6), .02)
        k.tube([(kx - .6, .3, D + .9), (kx - .6, .3, D + 1.55)], .07, Mat("rust", "#3a3230", .8), 12), k.box((kx, 0, D + .12), (1.3, .9, .16), FRAME, .01)
        for y in (-.75, -.98):                   # ladders on the side, over the cab
            for e in (-.13, .13):
                k.tube([(xf + .5, y, 2.45 + e + .15), (x1 - .2, y, 2.45 + e + .15)], .020, ALU, 7)
            for x in np.arange(xf + .7, x1 - .3, .33):
                k.tube([(x, y, 2.47), (x, y, 2.73)], .012, ALU, 5, detail=True)
        for x in (x0 + .05, x1 - .25):
            k.tube([(x, -B + .02, D), (x, -B + .02, 2.44), (x, B - .02, 2.44), (x, B - .02, D)], .022, FRAME, 7)
        words_ = ("DRY SIDE ROOFING", "AlfaSlabOne", "#e9e2c8")
    side_words(k, L, 1.10, W, words_[0], words_[1], .10, words_[2], .90, xf + .72)


# ------------------------------------------------------------------ the city's own
@kind("refuse_truck", 4, {}, "trucks", scale=(1, 1), budget=17500, coarse=1700)
def refuse_truck(k):
    """loaded from behind: 0 green, 1 blue for paper and glass, 2 white and worn, 3 a small one for narrow streets"""
    n = k.n
    c, body = (("#e4e3dc", "#3f7a4a"), ("#e4e3dc", "#2f5f8a"), ("#d9d6cb", "#cfccbf"), ("#3f7a4a", "#4a8a55"))[n]
    small = n == 3
    W, R, z = (1.02, .42, .92) if small else (1.20, .51, 1.10)
    L = 6.6 if small else 8.6
    xf = -L / 2
    rears = (xf + 4.35,) if small else (xf + 4.95, xf + 6.22)
    running(k, xf + .3, xf + L - 1.15, xf + (1.0 if small else 1.25), rears, R, W, z)
    m, b = coat(c, .15, .55), coat(body, .22 if n != 2 else .45, .75, .42)
    xc = cabover(k, xf, W, R, m, H=2.25 if small else 2.78, L=1.72 if small else 2.05, z0=.50 if small else .62, ax=1.0 if small else 1.25, marks=5)
    x0, x1, B, top = xc + .30, xf + L - 1.45, W + .03, (2.55 if small else 3.40)
    slab(k, [(x0, z + .04), (x1, z + .04), (x1, top), (x0 + .25, top), (x0, top - .25)], -B, B, b, .06)
    for s in (-1, 1):                            # ribs, a ladder, rails
        for x in np.linspace(x0 + .4, x1 - .15, 4 if small else 6):
            k.box((x, s * (B + .015), (z + top) / 2), (.09, .05, top - z - .30), b, .010)
        k.box(((x0 + x1) / 2, s * (B + .015), top - .16), (x1 - x0 - .3, .05, .09), b, .010), k.box(((x0 + x1) / 2, s * (B + .015), z + .16), (x1 - x0, .05, .14), b, .010)
        strips(k, x0, x1, s * (B + .044), z + .16)
    # the hopper: its side, the dark mouth, the blade in it
    e = x1 + .02
    P = [(e, z - .32), (e + 1.05, z - .42), (e + 1.36, z - .10), (e + 1.40, z + .30), (e + 1.18, z + .72), (e + .98, top - .35), (e + .70, top - .02), (e, top)]
    for s in (-1, 1):
        slab(k, P, *sorted((s * (B - .09), s * B)), b, .02)
        k.tube([(e + .10, s * (B + .07), top - .25), (e + .60, s * (B + .07), z + .85)], .055, FRAME, 10), k.tube([(e + .55, s * (B + .07), z + .95), (e + .92, s * (B + .07), z + .35)], .030, CHROME, 8)
        k.tube([(e + 1.20, s * (B + .02), z + .95), (e + 1.32, s * (B + .10), z + .95), (e + 1.32, s * (B + .10), z + .30), (e + 1.24, s * (B + .02), z + .30)], .016, Mat("paint", "#e0b32c", .5, wear=.4), 6)
        k.box((e + 1.18, s * (B - .22), z - .62), (.34, .40, .03), GALV, .003), k.box((e + 1.08, s * (B - .22), z - .50), (.04, .30, .26), FRAME, .003)
        for q in (.10, .26):
            lamp(k, (e + .96, s * (B - .16), top - .42 - q), (.12, .12), ("#a81c18", "#d8841c")[q > .2])
    k.beam((e + .66, 0, top - .03), (e + 1.17, 0, z + .74), 2 * B - .16, .06, b, (1, 0, 0), .01)
    k.beam((e - .02, 0, top - .03), (e + .70, 0, top - .05), 2 * B - .10, .06, b, (0, 0, 1), .01)
    k.beam((e + .0, 0, z - .34), (e + 1.10, 0, z - .42), 2 * B - .16, .06, b, (0, 0, 1), .01), k.beam((e + 1.05, 0, z - .42), (e + 1.38, 0, z - .06), 2 * B - .16, .06, b, (1, 0, 0), .01), k.box((e + 1.40, 0, z - .04), (.07, 2 * B - .16, .09), STEEL, .01)
    k.box((e + .30, 0, z + .2), (.04, 2 * B - .2, 1.0), Mat("rust", "#2a2624", .8, wear=.2, dirt=.7), 0), k.beam((e + .35, 0, z + .60), (e + .75, 0, z - .22), 2 * B - .22, .05, Mat("steel", "#7a7672", .5, wear=.5, dirt=.8), (1, 0, 0), .004)
    for i in range(9):                           # what lies in it
        with k.at(e + k.u(.75, 1.15), k.u(-.8, .8), z - .20 + k.u(0, .10), k.u(-20, 20), k.u(-20, 20), k.u(0, 360)):
            k.pillow((0, 0, 0), (.42, .36, .24), Mat("film", ("#1c1d1f", "#e3e0d6", "#1c1d1f", "#3a5a8a")[i % 4], .35, wear=0, dirt=.3), .10, (4, 3, 2), noise=.04)
    beacon(k, x1 - .25, 0, top + .02), k.box((e + .72, 0, top - .10), (.10, .9, .10), BLACK, .01)
    for y in (-.3, .3):
        k.box((e + .785, y, top - .10), (.02, .18, .07), AMBER, .004)
    t, f = (("FOG CITY SANITARY", "Oswald"), ("PAPER GLASS TIN", "RobotoCondensed"), ("OLD REEK REFUSE", "Rye"), ("FOG CITY SANITARY", "Oswald"))[n]
    side_words(k, L, z + (top - z) * .56, B + .043, t, f, .26 if small else .40, "#efeade" if n != 2 else "#3a4a40", (x1 - x0) - .9, (x0 + x1) / 2)
    side_words(k, L, z + (top - z) * .56 - (.30 if small else .46), B + .043, ("FOOD SCRAPS & GARDEN", "KEEP IT DRY, PLEASE", "SINCE BEFORE THE FIRE", "NARROW STREETS CREW")[n], "BarlowCondensed-Bold", .13 if small else .18, "#efeade" if n != 2 else "#3a4a40", (x1 - x0) - 1.2, (x0 + x1) / 2)
    side_words(k, L, 1.30 if small else 1.58, W, ("614", "227", "9", "38")[n], "BarlowCondensed-Bold", .15, "#24282c" if n != 3 else "#efeade", .4, xf + .75)


@kind("fire_engine", 3, {}, "trucks", scale=(1, 1), budget=18500, coarse=1750)
def fire_engine(k):
    """0 and 1 pumps with hoses and ladders, one lying open for a wash, 2 an old one kept in reserve"""
    n = k.n
    red = coat(("#a81a16", "#b01c18", "#8f2a22")[n], .03 if n != 2 else .14, .18 if n != 2 else .4, .18)
    top_ = coat("#e9e8e2", .05, .25, .25)
    gold = "#d9b04a"
    W, R, z, L = 1.22, .53, 1.10, 9.0
    xf = -L / 2
    running(k, xf + .5, xf + L - .15, xf + 2.25, (xf + 6.75,), R, W, z, "#c9cccc", tank=False)
    # the cab: a flat face, four doors, room for six
    H, z0, Lc = 2.72, .60, 3.35
    X = lambda x: xf + x  # noqa: E731
    low = [(X(.25), z0)] + arch(X(2.25), z0, R * 1.28, 13)
    slab(k, low + [(X(Lc), z0), (X(Lc), 1.72), (X(.22), 1.72), (X(.18), z0 + .4)], -W, W, red, .06, steps=3)
    cab(k, [(X(.22), 1.70), (X(Lc), 1.70), (X(Lc), H + (.18 if n != 2 else 0)), (X(1.75), H + (.18 if n != 2 else 0)), (X(1.55), H), (X(.62), H), (X(.40), H - .08)], W, top_, .07)
    p, q = np.array([X(.243), 0, 1.76]), np.array([X(.395), 0, H - .13])
    for y in (-.56, .56):
        k.beam(p + [0, y, 0], q + [0, y, 0], 1.06, .014, GLASS, (1, 0, 0), .004)
    for s in (-1, 1):
        pane(k, [(X(.40), 1.76), (X(1.38), 1.76), (X(1.38), H - .14), (X(.56), H - .14)], W, s, wheel=True), pane(k, [(X(1.62), 1.76), (X(1.95), 1.76), (X(1.95), H - .14), (X(1.62), H - .14)], W, s), pane(k, [(X(2.42), 1.76), (X(3.12), 1.76), (X(3.12), H - .14), (X(2.42), H - .14)], W, s)
        k.tube([(x, s * (W + .004), zz) for x, zz in arch(X(2.25), z0, R * 1.29, 13)], .030, CHROME, 6)
        for x in (1.48, 3.20):
            k.tube([(X(x), s * (W + .03), 1.05), (X(x), s * (W + .05), 2.30)], .016, CHROME, 7)
        k.box((X(1.30), s * (W + .014), 1.50), (.16, .022, .04), CHROME, .006), k.box((X(2.52), s * (W + .014), 1.50), (.16, .022, .04), CHROME, .006)
        k.box((X(1.05), s * (W - .05), z0 - .10), (1.0, .26, .04), Mat("steel", "#b9bcbd", .35, wear=.3), .004)
        for i, (c1, c2) in enumerate(((WHITE, AMBER), (RED, WHITE))):
            k.box((X(.155), s * (W - .24), 1.02 + i * .22), (.05, .36, .18), CHROME, .02), k.box((X(.128), s * (W - .15), 1.02 + i * .22), (.012, .13, .12), c1, .005), k.box((X(.128), s * (W - .33), 1.02 + i * .22), (.012, .13, .12), c2, .005)
        k.box((0 + X(3.35 + 2.6), s * (W + .004), 1.44), (5.1, .006, .16), Mat("plastic", "#e9e6da", .25, wear=.05, dirt=.15), 0), k.box((X(1.75), s * (W + .004), 1.60), (3.0, .006, .12), Mat("plastic", "#e9e6da", .25, wear=.05, dirt=.15), 0) if n != 2 else None
    seam(k, [(X(.38), z0 + .06), (X(.38), 1.74), (X(.54), H - .09), (X(1.44), H - .09), (X(1.44), z0 + .06)], W), seam(k, [(X(2.95), 1.20), (X(3.18), 1.20), (X(3.18), H - .09), (X(2.36), H - .09), (X(2.36), 1.72)], W)
    k.box((X(.16), 0, 1.08), (.06, .95, .62), CHROME, .02)
    for i in range(6):
        k.box((X(.122), 0, .84 + i * .095), (.02, .86, .035), FRAME, .003)
    k.box((X(-.02), 0, .66), (.52, 2 * W + .02, .26), CHROME, .05), k.box((X(.02), 0, .80), (.40, 1.9, .03), Mat("steel", "#a9adaf", .4, wear=.3), .004)
    k.tube(spline([(X(-.05), .50, .84), (X(.0), .10, .90), (X(.05), -.45, .86), (X(.08), -.70, .84)], 6), .045, Mat("canvas", "#c9a23c", .9, wear=0, dirt=.4), 10)
    k.lathe([(0, 0), (.06, 0), (.06, .10), (.075, .10), (.075, .16), (0, .17)], CHROME, 14, c=(X(-.06), .62, .79))
    with k.at(X(-.285), -.55, .66, ry=-90):      # the bell or the siren
        k.lathe([(0, 0), (.11, 0), (.13, .03), (.11, .06), (.03, .09), (0, .09)], CHROME, 18)
    mirrors(k, X(.36), W, 1.82, .44)
    bar(k, X(.95), W - .12, H, RED, RED if n else Mat("plastic", "#2a4a9a", .2, wear=0))
    # the pump, the lockers with shutters, the hose bed
    xp = X(Lc + .06)
    st, sh = Mat("paint", "#a9adaf", .30, .75, wear=.05, dirt=.25), Mat("paint", "#b9bcbd", .36, .6, wear=.05, dirt=.2)
    k.box((xp + .42, 0, 1.52), (.84, 2 * W - .04, 1.55), st, .01)
    for s in (0, 180):
        with k.at(rz=s):
            f = 1 if s == 0 else -1
            for i in range(9):
                with k.at(f * (xp + .16 + (i % 3) * .25), -W + .018, 1.62 + (i // 3) * .20, rx=90):
                    k.lathe([(0, .0), (.070, 0), (.070, .018), (.058, .020), (0, .012)], CHROME, 14), k.lathe([(0, .0135), (.055, .0145)], Mat("paper", "#eeece2", .4), 12)
            for i in range(4):
                with k.at(f * (xp + .20 + (i % 2) * .42), -W + .02, 1.00 + (i // 2) * .30, rx=90):
                    k.lathe([(0, 0), (.095, 0), (.095, .06), (.075, .06), (.075, .12), (0, .12)], CHROME, 14), k.lathe([(0, .121), (.05, .1212)], RED if i % 2 else Mat("plastic", "#d9b32c", .4), 10, detail=True)
            for i in range(5):
                k.box((f * (xp + .14 + i * .14), -W - .02, 1.43), (.05, .08, .03), (RED, AMBER, WHITE, Mat("plastic", "#2f5f9a", .3), Mat("plastic", "#3a8a4a", .3))[i], .006)
    x0, x1 = xp + .88, X(L)
    k.box(((x0 + x1) / 2, 0, 1.60), (x1 - x0, 2 * W, 1.24), red, .02)
    for s in (-1, 1):
        xr = X(6.75)
        slab(k, [(x0, z0), (xr - R * 1.3, z0), (xr - R * 1.05, 1.0), (x0, 1.0)], *sorted((s * (W - .30), s * W)), red, .01), slab(k, [(xr + R * 1.05, 1.0), (xr + R * 1.3, z0), (x1, z0), (x1, 1.0)], *sorted((s * (W - .30), s * W)), red, .01)
        for a, b_ in ((x0 + .05, x0 + 1.05), (x0 + 1.12, x0 + 2.75), (x0 + 2.82, x1 - .06)):      # shutters of aluminium
            lo = 1.62 if a == x0 + 1.12 else .78
            k.box(((a + b_) / 2, s * (W + .002), (lo + 2.16) / 2), (b_ - a, .012, 2.16 - lo), sh, .003)
            for j in range(int((2.16 - lo) / .10)):
                k.box(((a + b_) / 2, s * (W + .009), lo + .05 + j * .10), (b_ - a - .02, .006, .012), Mat("paint", "#55585a", .6, wear=0), 0, detail=j % 2 > 0)
            k.box(((a + b_) / 2, s * (W + .016), lo + .06), (b_ - a - .1, .02, .035), CHROME, .004)
        k.box(((x0 + x1) / 2, s * (W - .02), 2.29), (x1 - x0, .05, .14), top_, .008), k.box(((x0 + x1) / 2, s * (W - .16), 2.42), (x1 - x0, .03, .36), sh, .004)
        for x in (x0 + .3, x1 - .3):
            k.box((x, s * (W + .012), 2.27), (.20, .02, .09), RED, .004)
    well(k, X(6.75), R, W + .004, .985, 1.26)
    for i in range(6):                           # hose laid to and fro
        for j in range(3):
            k.box(((x0 + x1) / 2 + .1, -.72 + i * .29, 2.32 + j * .085), (x1 - x0 - .3 - .05 * (j % 2), .25, .075), Mat("canvas", ("#d9c48a", "#d9d4c4", "#c9a23c")[(i // 2) % 3], .95, wear=.05, dirt=.35), .018, (4, 1, 1), detail=j < 1)
    for e in (-.16, .16):                        # ladders on the kerb side
        k.tube([(x0 + .1, W + .11, 1.98 + e), (x1 + .1, W + .11, 1.98 + e)], .026, ALU, 7)
    for x in np.arange(x0 + .25, x1 + .05, .32):
        k.tube([(x, W + .11, 1.82), (x, W + .11, 2.14)], .014, ALU, 5, detail=True)
    for i in range(5):
        k.box((x1 + .012, -1.0 + i * .5, 1.05 + .0), (.012, .22, .55), (Mat("plastic", "#d9b32c", .25, wear=0), RED)[i % 2], 0)
    k.box((x1 + .02, 0, 1.75), (.02, 1.1, .75), st, .004), k.box((x1 + .20, 0, .62), (.40, 2 * W - .1, .05), Mat("steel", "#a9adaf", .4, wear=.3), .006)
    for s in (-1, 1):
        k.tube([(x1 + .05, s * 1.0, .75), (x1 + .10, s * 1.0, .9), (x1 + .10, s * 1.0, 2.2), (x1 + .02, s * 1.0, 2.4)], .018, CHROME, 7), beacon(k, x1 - .15, s * (W - .15), 2.34, RED, .08), lamp(k, (x1 + .02, s * .92, 1.35), (.12, .40), "#a81c18")
    num = ("9", "24", "61")[n]
    side_words(k, L, 1.08, W + .001, "FIRE", "AlfaSlabOne", .30, gold, 1.2, X(1.02)) if n == 2 else side_words(k, L, 1.12, W + .001, "ENGINE " + num, "AlfaSlabOne", .20, gold, 1.0, X(.92))
    side_words(k, L, H + .055, W, ("F I R E", "FIRE - RESCUE", "RESERVE " + num)[n], "Oswald", .11 if n != 2 else .09, "#8f1d18", 1.2, X(2.55))
    with k.at(rz=-90):
        words(k, num, "AlfaSlabOne", .16, gold, .0, xf + .165, 1.56, .5, deep=.003)


@kind("ambulance", 3, {}, "trucks", scale=(1, 1), budget=16500, coarse=1600)
def ambulance(k):
    """0 white with orange, 1 white with blue, 2 yellow; a van in front, a box behind"""
    n = k.n
    c = ("#e9e8e2", "#e9e8e2", "#d9c23a")[n]
    band = ("#d9611c", "#2f5f9a", "#2f3a44")[n]
    m = coat(c, .02, .25, .22)
    W, R, z, L = 1.0, .38, .80, 6.7
    xf = -L / 2
    running(k, xf + .4, xf + L - .1, xf + .95, (xf + 5.05,), R, W + .06, z, "#c9cccc", tank=False)
    xc = hooded(k, xf, W, R, m, H=2.12, hood=.95, L=2.35, z0=.50, ax=.95, bumper=CHROME, stack=False, marks=0, low=.22)
    x0, x1, B, H = xc + .02, xf + L, 1.16, 1.98
    k.box(((x0 + x1) / 2, 0, .70 + H / 2), (x1 - x0, 2 * B, H), m, .07, (2, 1, 2))
    slab(k, [(x0 - .10, 2.08), (x0 + .1, 2.08), (x0 + .1, .70 + H), (x0 - .02, .70 + H)], -B + .05, B - .05, m, .02)
    b = Mat("paint", band, .25, .05, wear=.03, dirt=.25)
    for s in (-1, 1):
        k.box(((x0 + x1) / 2, s * (B + .003), 1.28), (x1 - x0 - .1, .006, .26), b, 0), k.box((xf + 1.75, s * (W + .004), 1.10), (1.15, .006, .20), b, 0)
        k.box((X_ := (x0 + x1) / 2 + .55, s * (B + .003), 2.10), (.95, .008, .42), GLASS, .01) if s > 0 else k.box((x0 + 1.0, s * (B + .003), 2.10), (.75, .008, .42), GLASS, .01)
        for a, w, lo, hi in (((x0 + .45, .70, .95, 2.40), (x1 - .55, .85, .95, 1.75)) if s < 0 else ((x0 + .55, .85, .80, 2.45), (x1 - .50, .75, .95, 1.95))):
            for p, q in (((a - w / 2, lo), (a - w / 2, hi)), ((a - w / 2, hi), (a + w / 2, hi)), ((a + w / 2, hi), (a + w / 2, lo)), ((a + w / 2, lo), (a - w / 2, lo))):
                k.beam((p[0], s * (B + .001), p[1]), (q[0], s * (B + .001), q[1]), .012, .004, Mat("paint", "#0d0e0f", .9, wear=0), up=(0, 1, 0), bev=0, detail=True)
            k.box((a + w / 2 - .12, s * (B + .015), (lo + hi) / 2 - .1), (.05, .02, .14), CHROME, .005, detail=True)
        for x in (x0 + .18, (x0 + x1) / 2, x1 - .18):
            k.box((x, s * (B + .012), .70 + H - .13), (.24, .025, .13), RED if x != (x0 + x1) / 2 else WHITE, .006)
        with k.at(0, 0, 0, rz=0 if s < 0 else 180):     # a plain cross
            xx = (x0 + x1) / 2 * (1 if s < 0 else -1) + (.15 if s < 0 else -.25)
            for w, h in ((.42, .14), (.14, .42)):
                k.box((xx, -B - .004, 1.72), (w, .006, h), b, 0)
        k.box((x1 + .006, s * .56, 1.62), (.012, 1.02, 1.62), m, .006), k.box((x1 + .014, s * .56, 2.05), (.008, .62, .40), GLASS, .01), k.box((x1 + .022, s * .12, 1.45), (.02, .05, .22), CHROME, .005)
        for zz, mm in ((2.52, RED), (1.05, RED), (.92, AMBER)):
            k.box((x1 + .014, s * (B - .14), zz), (.02, .20, .10), mm, .005)
        k.box((x0 - .05, s * .70, .70 + H - .16), (.10, .42, .15), RED, .008)
    well(k, xf + 5.05, R, B + .004, .70)
    k.box((x0 - .05, 0, .70 + H - .16), (.10, .5, .15), WHITE, .008), k.box((x1 + .16, 0, .52), (.32, 2.0, .06), GALV, .006)
    bar(k, xc - .75, .62, 2.12, RED, RED)
    side_words(k, L, 1.28, B + .006, "AMBULANCE", "Oswald", .19, "#f2f0e8", 1.5, x0 + 1.72)
    side_words(k, L, 1.10, W + .007, ("FOGLINE", "BAYWATER", "ST. ODILE")[n], "BarlowCondensed-Bold", .10, "#f2f0e8", .8, xf + 1.72)
    side_words(k, L, 2.28, B, ("MEDIC 41", "MEDIC 7", "MEDIC 18")[n], "BarlowCondensed-Bold", .15, "#24282c", .8, x1 - .62)
    with k.at(rz=90):
        words(k, "AMBULANCE", "Oswald", .13, "#24282c", 0, -x1 - .014, 2.40, 1.1, deep=.002)


@kind("tow_truck", 3, {}, "trucks", scale=(1, 1), budget=16500, coarse=1600)
def tow_truck(k):
    """0 with a flat bed that slides, 1 with a crane and a yoke, 2 the bed let down behind"""
    n = k.n
    c = ("#e3e1d9", "#c8a22c", "#2f3a5a")[n]
    m = coat(c, .12, .45, .3)
    W, R, z = 1.02, .41, .92
    L = 7.6 if n != 1 else 6.0
    xf = -L / 2
    running(k, xf + .4, xf + L - .5, xf + 1.05, (xf + (5.3 if n != 1 else 4.35),), R, W, z)
    xc = hooded(k, xf, W, R, m, H=2.30, hood=1.15, L=2.55, z0=.62, ax=1.05, bumper=CHROME, stack=False, marks=5, low=.14)
    A = Mat("paint", "#dcdad2" if n != 1 else c, .4, .1, wear=.3, dirt=.6)
    if n != 1:
        x0, x1 = xc + .30, xf + L + (0 if n == 0 else 1.6)
        with k.at(*((x0 + 3.0, 0, z + .20) if n == 0 else (xf + L - .60, 0, z + .13)), ry=0 if n == 0 else 15.8):
            q, e = -(x1 - x0) / 2 + (0 if n == 0 else .3), (x1 - x0) / 2 - (.45 if n == 0 else -.10)
            k.box(((q + e) / 2, 0, .05), (e - q, 2.25, .07), Mat("steel", "#b0b4b5", .35, wear=.4, dirt=.6), .004)
            for i in range(26):
                k.box((q + .1 + i * (e - q - .2) / 25, 0, .088), (.02, 2.0, .006), STEEL, 0, detail=True)
            for s in (-1, 1):
                k.box(((q + e) / 2, s * 1.12, .09), (e - q, .08, .16), A, .01), strips(k, q, e, s * 1.163, .09)
                for x in np.linspace(q + .5, e - .6, 5):
                    k.box((x, s * 1.13, .185), (.14, .05, .03), STEEL, .004)
                lamp(k, (e + .004, s * .95, .04), (.22, .08), "#a81c18")
            k.box((q + .05, 0, .55), (.07, 2.1, .95), GALV, .01)
            k.tube([(q + .35, -.25, .22), (q + .35, .25, .22)], .09, FRAME, 12), k.tube([(q + .35, -.17, .22), (q + .35, .17, .22)], .105, Mat("steel", "#6a6c6e", .5, wear=.4, dirt=.6), 12, detail=True)
            k.tube([(q + .45, 0, .16), (e - 1.6, .05, .115)], .008, STEEL, 4)
            for s in (-1, 1):                    # chains and blocks of wood
                k.box((e - .8, s * .7, .16), (.34, .16, .14), Mat("wood", "#c0a070", .85, wear=.3), .005)
        bx = xc + .15
        k.tube([(bx, -1.0, z), (bx, -1.0, 2.42), (bx, 1.0, 2.42), (bx, 1.0, z)], .035, CHROME, 9), bar(k, bx, .95, 2.44, AMBER, AMBER)
        for s in (-1, 1):
            k.box((xc + 1.4, s * (W - .10), z - .30), (1.0, .42, .46), A, .02), k.box((xc + 1.4, s * (W + .113), z - .30), (.9, .008, .36), A.but(tint=A.tint * .93), .004), k.box((xc + 1.4, s * (W + .121), z - .19), (.14, .016, .05), CHROME, .004)
    else:
        x0, x1 = xc + .15, xf + L - .35
        for s in (-1, 1):                        # lockers, their doors
            slab(k, [(x0, .62)] + arch(xf + 4.35, .62, R * 1.25, 11) + [(x1, .62), (x1, 1.55), (x0, 1.62)], *sorted((s * .62, s * 1.12)), A, .015)
            for a, b in ((x0 + .06, x0 + .75), (x0 + .82, x0 + 1.30)):
                k.box(((a + b) / 2, s * 1.124, 1.20), (b - a, .008, .62), A.but(tint=A.tint * 1.06), .004), k.box(((a + b) / 2, s * 1.132, 1.36), (.10, .014, .05), CHROME, .004)
            lamp(k, (x1 + .004, s * .86, 1.30), (.12, .30), "#a81c18")
        k.box(((x0 + x1) / 2, 0, 1.05), (x1 - x0, 1.3, .10), FRAME, .01)
        bk = Mat("paint", "#24272a", .4, .1, wear=.35, dirt=.5)
        k.beam((x0 + .5, 0, 1.15), (x1 + .55, 0, 2.55), .22, .26, bk, bev=.01), k.beam((x1 + .30, 0, 2.38), (x1 + 1.00, 0, 2.78), .16, .18, bk, bev=.01), k.tube([(x0 + 1.5, 0, 1.05), (x0 + 1.75, 0, 1.75)], .07, STEEL, 10)
        for s in (-1, 1):
            k.tube([(x1 + 1.0, s * .09, 2.78), (x1 + 1.0, s * .09, 1.50)], .008, STEEL, 4)
            k.tube(spline([(x1 + 1.0, s * .09, 1.50), (x1 + .98, s * .09, 1.38), (x1 + 1.05, s * .09, 1.32), (x1 + 1.09, s * .09, 1.40)], 4), .016, STEEL, 6)
        k.beam((x1 - .3, 0, .70), (x1 + 1.05, 0, .58), .14, .14, bk, bev=.01), k.beam((x1 + 1.05, -.95, .56), (x1 + 1.05, .95, .56), .12, .12, bk, up=(0, 0, 1), bev=.01)
        for s in (-1, 1):
            k.beam((x1 + 1.0, s * .85, .56), (x1 + 1.5, s * .85, .52), .10, .08, bk, bev=.008), k.beam((x1 + 1.5, s * .62, .54), (x1 + 1.5, s * 1.05, .54), .08, .08, bk, up=(0, 0, 1), bev=.006)
        k.tube([(xc + .06, -.95, 1.55), (xc + .06, -.95, 2.40), (xc + .06, .95, 2.40), (xc + .06, .95, 1.55)], .03, CHROME, 8), bar(k, xc + .06, .92, 2.42, AMBER, AMBER)
    side_words(k, L, 1.20, W, ("HOOK & HEAVE", "BLUE CURB TOWING", "SORRY ABOUT THAT")[n], ("Rye", "Anton", "Righteous")[n], .12, ("#8a2a24", "#24282c", "#e9e2c8")[n], .80, xf + 1.82)
    side_words(k, L, 1.05, W, ("415 555 0196", "415 555 0133", "TOWING  555 0187")[n], "BarlowCondensed-Bold", .075, ("#24282c", "#24282c", "#e9e2c8")[n], .7, xf + 1.82)


@kind("bucket_truck", 4, {}, "trucks", scale=(1, 1), budget=17500, coarse=1650)
def bucket_truck(k):
    """an arm with a tub on it, folded: 0 of the electric company, 1 of tree cutters, with a chip box, 2 for telephone lines, 3 of those who mend street lamps, small"""
    n = k.n
    c = ("#e3e2dc", "#d8741f", "#dfe2e2", "#c8a22c")[n]
    m = coat(c, .10, .45, .3)
    big = n < 2
    W, R, z, L = (1.12, .48, 1.05, 7.8) if big else (1.02, .41, .92, 6.3)
    xf = -L / 2
    xr = xf + (5.6 if big else 4.55)
    running(k, xf + .4, xf + L - .1, xf + 1.08, (xr,), R, W, z)
    xc = hooded(k, xf, W, R, m, H=2.50 if big else 2.25, hood=1.25 if big else 1.1, L=2.65 if big else 2.45, z0=.72 if big else .60, ax=1.08, bumper=CHROME if n != 1 else BLACK, stack=False, marks=5, low=.08 if big else .16)
    x0, x1, B = xc + .12, xf + L, W + .06
    zl, zh = z - .28, z + .62
    for s in (-1, 1):                            # lockers on both sides, with a gap for the wheel
        slab(k, [(x0, zl)] + arch(xr, zl, R * 1.30, 11) + [(x1, zl), (x1, zh), (x0, zh)], *sorted((s * (B - .48), s * B)), m, .015)
        spans = ((x0 + .05, x0 + .62), (x0 + .68, xr - R * 1.35), (xr - R * 1.1, xr + R * 1.1), (xr + R * 1.38, x1 - .05))
        for i, (a, b) in enumerate(spans):
            if b - a < .25:
                continue
            lo = zl + .06 if i != 2 else zl + R * 1.36
            k.box(((a + b) / 2, s * (B + .004), (lo + zh - .06) / 2), (b - a, .010, zh - .06 - lo), m.but(tint=m.tint * 1.05), .004), k.box(((a + b) / 2, s * (B + .014), zh - .18), (.11, .016, .05), CHROME, .004)
        strips(k, x0, xr - R * 1.4, s * (B + .005), zl + .04), strips(k, xr + R * 1.4, x1, s * (B + .005), zl + .04)
        lamp(k, (x1 + .004, s * (B - .14), z), (.12, .30), "#a81c18")
        k.box((x0 + .45, s * (B - .15), z - .52), (.14, .18, .50), FRAME, .008) if big else None
    k.box(((x0 + x1) / 2, 0, z + .04), (x1 - x0, 2 * B - .9, .08), FRAME, .006), k.box((x1 + .10, 0, z - .30), (.22, 2 * B - .2, .06), GALV, .005)
    arm, white = Mat("paint", ("#e3e2dc", "#d8741f", "#dfe2e2", "#c8a22c")[n], .35, .05, wear=.12, dirt=.4), Mat("plastic", "#e6e4da", .4, wear=.05, dirt=.35)
    d, up = (-1, 0) if n != 1 else (1, 1.0)      # over the box for the chips
    # the post stands behind the cab or over the rear axle; the arm lies over the cab
    xp = x1 - .75 if n != 1 else x0 + .5
    k.lathe([(0, z), (.30, z), (.30, z + .12), (.22, z + .18), (.20, z + .75 + up), (0, z + .75 + up)], arm, 18, c=(xp, 0, 0))
    k.box((xp, 0, z + .98 + up), (.42, .46, .50), arm, .03)
    ztop = max(z + 1.62, (2.50 if big else 2.25) + .28) if n != 1 else z + 2.26
    e1 = np.array([xf + .75, 0, ztop]) if n != 1 else np.array([x1 - .2, 0, ztop])
    a = np.array([xp, 0, z + 1.12 + up])
    k.beam(a, e1, .20, .24, arm, bev=.02), k.beam(a + (e1 - a) * .05, a + (e1 - a) * .55, .27, .31, arm, bev=.02)
    k.tube([(xp + d * .2, 0, z + .75 + up), a + (e1 - a) * .30 - [0, 0, .12]], .055, STEEL, 10)
    k.box(e1 + [0, .0, .06], (.26, .56, .26), arm, .02)
    u = np.array([xp + d * .1, .27, ztop + (.34 if n != 1 else .30)])
    k.beam(e1 + [0, .27, .06], u, .15, .18, white if n in (0, 1) else arm, bev=.02)
    tub = u + [-d * .55, 0, -.55]
    k.beam(u, tub + [d * .32, 0, .55], .12, .14, arm, bev=.01)
    k.loft([np.column_stack([rrect(.60 * f, .62 * f, .08, 3) + [tub[0], tub[1]], np.full(16, tub[2] + h)]) for h, f in ((0, .90), (1.02, 1.0), (1.05, 1.06), (1.05, .94), (.10, .84))], white, (True, True), sharp=50)
    k.box(tub + [0, 0, 1.10], (.16, .5, .10), Mat("paint", "#2a2c2e", .5), .01)
    for i in range(3):                           # hoses along the arm
        k.tube(spline([a + [0, -.12 + i * .03, .15], (a + e1) / 2 + [0, -.13 + i * .03, .16], e1 + [0, -.13 + i * .03, .20]], 5), .013, RUB, 5, detail=i > 0)
    if n == 1:                                   # the box for the chips
        b0 = x0 + .95
        k.box(((b0 + x1) / 2, 0, zh + .52), (x1 - b0, 2 * B - .1, 1.10), m, .02), k.box(((b0 + x1) / 2, 0, zh + 1.10), (x1 - b0 + .03, 2 * B - .06, .08), ALU, .01)
        for s in (-1, 1):
            for x in np.linspace(b0 + .2, x1 - .1, 4):
                k.box((x, s * (B - .035), zh + .52), (.07, .05, 1.0), m, .008)
        side_words(k, L, zh + .60, B - .007, "CANOPY TREE CARE", "Shrikhand", .30, "#efe8d2", x1 - b0 - .5, (b0 + x1) / 2)
    else:
        for i, y in enumerate((-.55, -.25, .05) if n != 3 else (-.45,)):
            k.tube([(x0 + .2, y, z + .20 + .02 * i), (x1 - 1.4, y, z + .20)], .05, Mat("plastic", ("#8a8f90", "#e0852c", "#2a2c2e")[i], .6, dirt=.4), 9)
        with k.at(x0 + .8, .50, z + .10):        # a drum of cable
            with k.at(0, 0, .42, rx=90):
                k.lathe([(0, -.24), (.40, -.24), (.40, -.20), (.24, -.20), (.24, .20), (.40, .20), (.40, .24), (0, .24)], Mat("wood", "#a8865a", .85, wear=.3, dirt=.4), 20, sharp=30), k.lathe([(.241, -.19), (.33, -.18), (.33, .18), (.241, .19)], RUB, 20)
    for j in range(4):
        k.lathe([(.13, 0), (.14, .01), (.10, .10), (.035, .56), (0, .57)] if j == 3 else [(.13, 0), (.14, .01), (.13, .05), (0, .05)], Mat("plastic", "#d8641c", .55, dirt=.4), 14, c=(x1 + .11, -.75, z - .26 + j * .055)), k.box((x1 + .11, -.75, z - .27 + j * .055), (.32, .32, .025), RUB, .004)
    k.lathe([(.082, .27), (.066, .40)], WHITE, 14, c=(x1 + .11, -.75, z - .26 + 3 * .055), detail=True)
    beacon(k, xc - .4, 0, (2.50 if big else 2.25))
    t = (("BAYLINE ELECTRIC", "Oswald", "#1f4a7a"), ("CANOPY TREE CARE", "Shrikhand", "#efe8d2"), ("SPLICE & DICE TELEPHONE", "RobotoCondensed", "#8a2a5a"), ("STREET LIGHT CREW", "Oswald", "#24282c"))[n]
    side_words(k, L, 1.36 if big else 1.18, W, t[0], t[1], .115, t[2], .80, xf + (1.90 if big else 1.74))
    side_words(k, L, zh - .34, B + .009, ("KEEP BACK 20 FEET", "", "WE ARE WORKING ON IT", "CITY LAMPS DEPT.")[n], "BarlowCondensed-Bold", .11, t[2], x1 - xr - R * 1.38 - .2, (xr + R * 1.38 + x1) / 2 - .02) if n != 1 else None


@kind("mixer_truck", 3, {}, "trucks", scale=(1, 1), budget=17500, coarse=1700)
def mixer_truck(k):
    """concrete on its way: the drum in white with a stripe, in grey, in two reds"""
    n = k.n
    c = ("#e3e2dc", "#2f5a4a", "#8f2a22")[n]
    m = coat(c, .15, .6, .35)
    W, R, z, L = 1.20, .51, 1.12, 8.6
    xf = -L / 2
    running(k, xf + .4, xf + L - .5, xf + 1.12, (xf + 5.7, xf + 6.97), R, W, z)
    xc = hooded(k, xf, W, R, m, H=2.70, hood=1.35, L=2.85, z0=.76, ax=1.10, bumper=CHROME, marks=5)
    x0, x1 = xc + .35, xf + L - .55
    d1, d2 = [(lin(a), lin(b)) for a, b in (("#e6e4dc", "#c8452c"), ("#b9b8b0", "#8a8a84"), ("#a83226", "#e6dfcc"))][n]
    mid = np.array([(x0 + x1) / 2 + .1, 0, z + 1.30])
    with k.at(*mid, ry=90 - 13):                 # its axis: z → towards the back and up
        prof = [(0, -2.05), (.42, -2.03), (.62, -1.92), (1.02, -1.15), (1.17, -.60), (1.17, .10), (1.02, .75), (.60, 1.85), (.46, 2.05), (.44, 2.25), (.38, 2.25), (.36, 2.0), (0, 1.4)]
        P = []
        for a, b in zip(prof[:-1], prof[1:]):
            t = max(1, int(np.hypot(a[0] - b[0], a[1] - b[1]) / .16))
            P += [(a[0] + (b[0] - a[0]) * i / t, a[1] + (b[1] - a[1]) * i / t) for i in range(t)]
        P.append(prof[-1])

        k.lathe(P, Mat("paint", d1, .4, .05, wear=.12, dirt=.65, scale=2), 34, sharp=80)
        zz_, rr_ = np.array([q[1] for q in P[:-2]]), np.array([q[0] for q in P[:-2]])

        def band(u, v):                          # its steps are the corners of the skin, so that it lies on it
            h_ = -1.96 + 3.74 * v + (u - .5) * .34
            t_ = v * 85 * TAU / 34
            r_ = np.interp(h_, zz_, rr_) + .013
            return np.column_stack([r_ * np.cos(t_), r_ * np.sin(t_), h_])
        k.grid(band, 3, 85, Mat("paint", d2, .4, .05, wear=.12, dirt=.65, scale=2), sharp=80)
        k.lathe([(1.0, .78), (1.06, .78), (1.06, .90), (.97, .90)], STEEL, 30)
    blk = Mat("paint", "#26282b", .5, .15, wear=.35, dirt=.7)
    k.box((x0 + .05, 0, z + .55), (.35, 1.1, 1.05), blk, .03), k.beam((x1 - .75, -.8, z), (x1 - .55, -.45, z + 1.75), .14, .12, blk, bev=.01), k.beam((x1 - .75, .8, z), (x1 - .55, .45, z + 1.75), .14, .12, blk, bev=.01)
    for s in (-1, 1):
        k.box((x1 - .65, s * .70, z + .85), (.30, .20, .24), blk, .02), k.box(((xf + 6.33), s * (W - .14), 1.24), (2.6, .30, .035), blk, .01)
        k.beam((xf + 5.0, s * (W - .14), 1.23), (xf + 4.86, s * (W - .14), .85), .30, .03, blk, (1, 0, 0), .006)
    # hopper, chute, a ladder with a platform
    top = np.array([x1 + .10, 0, z + 2.05])
    k.loft([np.column_stack([rrect(a, b, .05, 2) + [top[0] + ox, 0], np.full(12, top[2] + h)]) for a, b, h, ox in ((.42, .46, -.45, .10), (.95, 1.15, .28, -.10), (.98, 1.18, .30, -.10), (.90, 1.10, .28, -.10), (.36, .40, -.42, .10))], m, (False, False), sharp=40)
    for i in range(3):                           # two bits of the chute hang at the side, one is in place
        ch = lambda L_: [(x, .20 * math.sin(a), .20 - .20 * math.cos(a) * 1.0) for x in (0, L_) for a in np.linspace(-1.35, 1.35, 7)]  # noqa: E731
        if i == 0:
            with k.at(top[0] + .05, 0, top[2] - .75, ry=38):
                k.grid(lambda u, v: np.column_stack([v * 1.5, .22 * np.sin((u - .5) * 2.7), .20 - .20 * np.cos((u - .5) * 2.7)]), 8, 2, STEEL, thick=.008)
        else:
            with k.at(xf + 3.98, -W + .02, z + .22, rx=90, rz=0):
                k.grid(lambda u, v: np.column_stack([v * 1.05, .20 * np.sin((u - .5) * 2.7), .19 - .19 * np.cos((u - .5) * 2.7)]), 8, 2, STEEL, thick=.008) if i == 1 else None
    for e in (-.17, .17):
        k.tube([(x1 + .15, .78 + e, .75), (x1 + .10, .78 + e, z + 2.35)], .018, blk, 7)
    for i in range(9):
        k.tube([(x1 + .145 - i * .005, .61, .85 + i * .27), (x1 + .145 - i * .005, .95, .85 + i * .27)], .013, blk, 6)
    k.box((x1 - .02, .62, z + 1.45), (.55, .62, .03), GALV, .004)
    k.tube([(x0 + .45, W - .28, z + .30), (x0 + .45, W - .28, z + 1.35)], .24, ALU, 16)      # water
    side_words(k, L, 1.44, W, ("POUR DECISIONS", "GRAY MATTER", "SET IN STONE")[n], ("Oswald", "AlfaSlabOne", "Righteous")[n], .13, "#24282c" if n == 0 else "#ece6d2", .84, xf + 2.02)


@kind("tank_truck", 3, {}, "trucks", scale=(1, 1), budget=17000, coarse=1650)
def tank_truck(k):
    """0 water for dust and trees, 1 one that sucks out drains, its hose on a boom, 2 one that fetches old frying oil"""
    n = k.n
    c, t = (("#e3e2dc", "#3f7f9a"), ("#d9d8d0", "#e3e2dc"), ("#5a6a3a", "#c9c6b8"))[n]
    small = n == 2
    W, R, z, L = (1.02, .41, .94, 6.2) if small else (1.18, .51, 1.12, 8.2)
    xf = -L / 2
    running(k, xf + .4, xf + L - .1, xf + 1.05, (xf + 4.4,) if small else (xf + 5.4, xf + 6.67), R, W, z)
    m, b = coat(c, .12, .5), coat(t, .15, .6, .3)
    xc = cabover(k, xf, W, R, m, H=2.25) if small else hooded(k, xf, W, R, m, H=2.66, hood=1.3, L=2.75, z0=.75, ax=1.08)
    x0, x1 = xc + .35, xf + L - .35
    r, zc = (.78, z + .92) if small else (.98, z + 1.12)
    with k.at((x0 + x1) / 2, 0, zc, ry=90):
        h = (x1 - x0) / 2
        k.lathe([(0, -h), (r * .55, -h + .02), (r * .88, -h + .10), (r, -h + .24), (r, -h * .33), (r, h * .33), (r, h - .24), (r * .88, h - .10), (r * .55, h - .02), (0, h)], b, 34, sharp=60, sy=1.12)
        for q in (-h + .30, -h * .33, h * .33, h - .30):
            k.lathe([(r + .001, q - .035), (r + .018, q - .02), (r + .018, q + .02), (r + .001, q + .035)], ALU, 34, sy=1.12)
    for s in (-1, 1):
        k.beam((x0 + .1, s * .55, z + .12), (x1 - .1, s * .55, z + .12), .10, .22, FRAME, bev=.008), k.box(((x0 + x1) / 2, s * (W - .06), z + .06), (x1 - x0, .30, .05), GALV, .004)
        strips(k, x0, x1, s * (W + .10), z + .06)
        for i in range(2 if s < 0 else 1):       # hoses in their trays
            k.tube([(x0 + .1, s * (W - .02), z + .17 + i * .15), (x1 - .2, s * (W - .02), z + .17 + i * .15)], .065, Mat("rubber", ("#2a2c2e", "#4a7a4a")[i], .7, dirt=.5), 10)
    k.box(((x0 + x1) / 2, 0, zc + r - .01), (x1 - x0 - .8, .60, .03), GALV, .004)
    for x in (x0 + .9, x1 - 1.1):
        k.lathe([(.24, 0), (.26, .02), (.26, .10), (.22, .13), (0, .14)], ALU, 18, c=(x, 0, zc + r))
    for e in (-.16, .16):
        k.tube([(x1 + .16, .45 + e, z - .1), (x1 + .16, .45 + e, zc + r + .35), (x1 - .25, .45 + e, zc + r + .35)], .016, FRAME, 7)
    for i in range(int((zc + r - z) / .28)):
        k.tube([(x1 + .16, .29, z + .1 + i * .28), (x1 + .16, .61, z + .1 + i * .28)], .012, FRAME, 6)
    with k.at(x1 + .05, -.35, z + .30, ry=90):
        k.lathe([(0, 0), (.09, 0), (.09, .12), (.13, .12), (.13, .18), (0, .18)], CHROME, 14)
    k.tube([(x1 + .30, -.35, z + .30), (x1 + .36, -.35, z + .05), (x1 + .34, -.35, z - .20)], .055, FRAME, 9)
    if n == 1:                                   # the hose from its reel over the top
        J = np.array([x0 + .3, 0, zc + r + .25])
        k.lathe([(0, -.35), (.20, -.35), (.18, .15), (0, .15)], Mat("paint", "#c8a22c", .5, wear=.2), 14, c=tuple(J)), k.beam(J + [0, 0, .1], J + [3.2, 0, .55], .16, .16, Mat("paint", "#c8a22c", .5, wear=.2), bev=.01)
        k.tube(spline([J + [-.1, .14, -.2], J + [.2, .16, .32], J + [1.8, .16, .52], J + [3.2, .1, .70], J + [3.55, .0, .45], J + [3.6, 0, -.6], J + [3.55, 0, -1.3]], 6), .11, Mat("rubber", "#5a5448", .7, dirt=.5), 12)
        with k.at(xf - .10, .35, 1.25, rx=90):
            k.lathe([(0, -.34), (.38, -.34), (.38, -.31), (.20, -.31), (.20, .31), (.38, .31), (.38, .34), (0, .34)], Mat("paint", "#2a2c2e", .5, wear=.2), 20, sharp=30), k.lathe([(.201, -.30), (.32, -.29), (.32, .29), (.201, .30)], Mat("rubber", "#d9782c", .6, dirt=.4), 20)
    txt = (("NOT FOR DRINKING", "SLOW WATER CO."), ("DEEP CLEAN DRAINS", "WE HAVE SEEN WORSE"), ("GOLDEN FRYER OIL", "WE FETCH YOUR GREASE"))[n]
    from recipes_backdoor import printed
    for s in (0, 180):
        with k.at(rz=s):
            f = 1 if s == 0 else -1
            printed(k, txt[1 if n == 0 else 0], ("Righteous", "Oswald", "Rye")[n], .34 if not small else .26, ("#eef0ea", "#1f4a6a", "#5a3a1a")[n], f * (x0 + x1) / 2, -1.12 * r - .02, zc + .10, x1 - x0 - 1.0, off=.014), printed(k, txt[0 if n == 0 else 1], "BarlowCondensed-Bold", .13, ("#eef0ea", "#1f4a6a", "#5a3a1a")[n], f * (x0 + x1) / 2, -1.12 * r - .02, zc - .24, x1 - x0 - 1.6, off=.008)
    beacon(k, xc - .4, 0, 2.25 if small else 2.66)


@kind("sweeper_truck", 2, {}, "trucks", scale=(1, 1), budget=16500, coarse=1600)
def sweeper_truck(k):
    """it cleans the gutters while everybody looks for another place to park"""
    n = k.n
    c = ("#e3e2dc", "#c8c43a")[n]
    m = coat(c, .15, .7, .4)
    W, R, z, L = 1.04, .41, .86, 5.9
    xf = -L / 2
    running(k, xf + .4, xf + L - .15, xf + 1.0, (xf + 4.75,), R, W, z)
    xc = cabover(k, xf, W, R, m, H=2.36, L=1.75, marks=3)
    x0, x1 = xc + .12, xf + L
    b = coat(("#3f7a5a", "#c8c43a")[n], .25, .8, .45)
    slab(k, [(x0, z + .02), (x1 - .25, z + .02), (x1, z + .5), (x1, 2.35), (x1 - .3, 2.62), (x0 + .5, 2.62), (x0, 2.15)], -1.10, 1.10, b, .05)
    for s in (-1, 1):
        k.box((x0 + .9, s * 1.105, 1.75), (.9, .012, .85), b.but(tint=b.tint * 1.08), .006)
        for i in range(5):
            k.box((x0 + .9, s * 1.114, 1.48 + i * .13), (.74, .010, .035), BLACK, .002)
        k.box((x1 - .75, s * 1.105, 1.70), (.75, .012, 1.05), b.but(tint=b.tint * 1.05), .006), k.box((x1 - .45, s * 1.118, 1.70), (.05, .02, .16), CHROME, .004)
        with k.at(x0 + .62, s * .98, .16, rx=s * 6):  # the round brush at the kerb
            k.lathe([(0, .20), (.18, .20), (.20, .10), (.44, -.15), (.36, -.15), (.14, .04), (0, .04)], Mat("straw", ("#3a5a8a", "#c8452c")[n], .9, wear=0, dirt=.7), 26, sharp=60), k.lathe([(0, .20), (.10, .20), (.10, .36), (0, .36)], FRAME, 12)
        k.beam((x0 + .1, s * .75, z - .05), (x0 + .62, s * .95, .50), .07, .07, FRAME, bev=.006)
        k.tube([(x0 + .95, s * .85, .10), (x0 + 1.1, s * .85, .60), (x0 + 1.25, s * .8, z + .1)], .11, RUB, 12)
        strips(k, x0, x1 - .2, s * 1.105, z + .12), lamp(k, (x1 + .004, s * .85, 1.55), (.12, .30), "#a81c18")
    with k.at(x0 + 1.6, 0, .33, rx=90):          # the long one between the wheels
        k.lathe([(0, -.75), (.28, -.75), (.28, .75), (0, .75)], Mat("straw", "#4a4a44", .95, wear=0, dirt=.8), 20)
    k.tube(spline([(x0 + .9, .3, 2.6), (x0 + 1.2, .3, 2.80), (x1 - 1.0, .3, 2.80), (x1 - .7, .3, 2.6)], 5), .10, RUB, 12)
    bar(k, xf + .75, .55, 2.36, AMBER, AMBER), beacon(k, x1 - .4, -.6, 2.63)
    side_words(k, L, 2.36, 1.10, "MOVE YOUR CAR", "AlfaSlabOne", .16, ("#efeade", "#24282c")[n], 2.4, (x0 + x1) / 2 + .1), side_words(k, L, 1.18, W, ("CLEAN STREETS 12", "CLEAN STREETS 5")[n], "BarlowCondensed-Bold", .09, "#24282c", .85, xf + .72)
    with k.at(rz=90):
        words(k, "THANK YOU", "Oswald", .20, ("#efeade", "#24282c")[n], 0, -x1 - .003, 2.05, 1.3, deep=.002)


@kind("armored_truck", 2, {}, "trucks", scale=(1, 1), budget=15500, coarse=1550)
def armored_truck(k):
    """for money: small thick panes, rivets, no handle where one looks for it"""
    n = k.n
    c = ("#c9ccc8", "#3a4a44")[n]
    m = coat(c, .10, .45, .4)
    W, R, z, L = 1.06, .43, .94, 6.1
    xf = -L / 2
    running(k, xf + .4, xf + L - .1, xf + 1.05, (xf + 4.55,), R, W, z)
    xc = hooded(k, xf, W, R, m, H=2.42, hood=1.1, L=2.35, z0=.62, ax=1.05, bumper=BLACK, stack=False, marks=3, low=.10, grille=BLACK)
    x0, x1, B, top = xc - .02, xf + L, 1.12, 2.62
    xr = xf + 4.55
    slab(k, [(x0, .98), (x1, .98), (x1, top - .10), (x1 - .1, top), (x0 + .1, top), (x0, top - .1)], -B, B, m, .03)
    k.box(((x0 + xr - R * 1.25) / 2, 0, .80), (xr - R * 1.25 - x0, 2 * B - .02, .40), m, .02), k.box(((x1 + xr + R * 1.25) / 2, 0, .80), (x1 - xr - R * 1.25, 2 * B - .02, .40), m, .02)
    well(k, xr, R, B, .975, 1.2)
    for s in (-1, 1):
        for x in np.arange(x0 + .12, x1, .52):
            if abs(x - x0 - 1.25) < .35:
                continue
            k.box((x, s * (B + .006), 1.75), (.05, .012, 1.55), m, .004)
            for j in range(8):
                k.box((x, s * (B + .014), 1.05 + j * .2), (.018, .008, .018), m, .003, detail=True)
        for x in (x0 + .48, x1 - .85):           # little panes, round flaps under them
            k.box((x, s * (B + .008), 2.12), (.46, .022, .26), BLACK, .01), k.box((x, s * (B + .021), 2.12), (.36, .006, .16), GLASS, .004)
            with k.at(x, s * (B + .004), 1.80, rx=90 * -s):
                k.lathe([(0, .02), (.05, .018), (.055, 0)], STEEL, 12)
        k.box((x0 + 1.25, s * (B + .005), 1.62), (.66, .014, 1.62), m.but(tint=m.tint * .96), .006), k.box((x0 + 1.02, s * (B + .02), 1.55), (.06, .02, .20), STEEL, .005)
        strips(k, x0, xr - R * 1.3, s * (B + .002), .74), strips(k, xr + R * 1.3, x1, s * (B + .002), .74), k.box((x0 + 1.25, s * (B + .06), .58), (.66, .22, .035), GALV, .004)
        k.box((x1 + .008, s * .52, 1.62), (.018, .98, 1.70), m.but(tint=m.tint * .97), .006), k.box((x1 + .022, s * .52, 2.10), (.012, .32, .16), GLASS, .004)
        for zz in (1.1, 1.6, 2.1):
            k.box((x1 + .02, s * 1.0, zz), (.03, .10, .07), STEEL, .004)
        lamp(k, (x1 + .012, s * .95, .82), (.20, .10), "#a81c18")
    k.box((x1 + .16, 0, .56), (.32, 2.0, .07), GALV, .006), k.box((x1 + .03, 0, 1.50), (.03, .10, .34), STEEL, .006)
    beacon(k, x1 - .3, -.6, top + .01), beacon(k, x1 - .3, .6, top + .01), k.tube([(xc - .2, .5, 2.42), (xc - .2, .5, 3.1)], .006, BLACK, 5)
    side_words(k, L, 1.42, B + .019, ("IRON KETTLE", "DULL & HEAVY")[n], ("Rye", "AlfaSlabOne")[n], .24, ("#7a1f1a", "#d9cfa8")[n], 1.45, x1 - .95), side_words(k, L, 1.20, B + .019, ("SECURE CARRIERS", "MONEY MOVERS")[n], "BarlowCondensed-Bold", .11, ("#24282c", "#d9cfa8")[n], 1.3, x1 - .95)
    side_words(k, L, 1.22, W, ("IRON KETTLE", "DULL & HEAVY")[n], ("Rye", "AlfaSlabOne")[n], .10, ("#7a1f1a", "#d9cfa8")[n], .72, xf + 1.72)


@kind("parking_cart", 4, {}, "trucks", scale=(1, 1), budget=9000, coarse=950)
def parking_cart(k):
    """three wheels and a cabin of glass: 0 and 1 of those who write tickets, 2 a gardener's one with a box behind, 3 one that brings parcels"""
    n = k.n
    c = ("#e6e5de", "#e6e5de", "#4a6a42", "#d9b32c")[n]
    m = coat(c, .06, .35, .3)
    L, W = 2.95, .66
    xf = -L / 2
    X = lambda x: xf + x  # noqa: E731
    road_wheel(k, (X(.42), 0, .24), .24, .16, "#c9cccc", nuts=5, dish=.2)
    for s in (-1, 1):
        road_wheel(k, (X(2.30), s * (W - .10), .26), .26, .17, "#c9cccc", side=-s, nuts=5, dish=.35)
    # the shell: a nose, a floor, a tail, thin posts
    zz = .30
    slab(k, [(X(.04), zz + .06), (X(.12), zz), (X(.66), zz), (X(.72), zz - .04), (X(1.95), zz - .04), (X(2.0), zz + .2), (X(2.62), zz + .2), (X(2.66), zz), (X(2.92), zz), (X(L), zz + .1), (X(L), .92), (X(1.62), .92), (X(1.55), zz + .10), (X(.86), zz + .10), (X(.70), .88), (X(.30), .84), (X(.06), .62)], -W, W, m, .03)
    for s in (-1, 1):
        k.tube([(X(.55), s * (W - .05), .86), (X(.92), s * (W - .07), 1.62), (X(1.05), s * (W - .08), 1.70)], .028, m, 8), k.tube([(X(1.75), s * (W - .06), .90), (X(1.72), s * (W - .08), 1.70)], .032, m, 8)
        k.tube([(x, s * (W + .004), q) for x, q in arch(X(2.30), .30, .33, 9)], .018, BLACK, 5)
        lamp(k, (X(L) + .004, s * .52, .74), (.14, .14), "#a81c18"), lamp(k, (X(L) + .004, s * .34, .74), (.12, .10), "#d8841c")
        with k.at(X(.10), s * .40, .68, ry=-75):
            k.lathe([(.085, 0), (.085, .03), (.065, .045), (0, .05)], CHROME, 14), k.lathe([(.066, .046), (0, .056)], WHITE, 12)
        k.tube([(X(.75), s * W, 1.10), (X(.66), s * (W + .16), 1.18)], .010, BLACK, 5), k.box((X(.65), s * (W + .20), 1.22), (.04, .15, .11), BLACK, .012)
        # doors: only panes in a frame, one slid open
        op = .55 if s < 0 and n != 1 else 0
        pane(k, [(X(.80) + op, .52), (X(1.68) + op * .3, .52), (X(1.68) + op * .3, 1.60), (X(1.02) + op, 1.60), (X(.80) + op, 1.02)], W - .035, s, Mat("plastic", "#2c3a40", .05, wear=0, dirt=.08)) if not op else None
    k.pillow((X(1.45), 0, .62), (.40, .80, .14), BLACK, .04, (3, 4, 1)), k.pillow((X(1.66), 0, .98), (.12, .78, .58), BLACK, .04, (2, 4, 3))
    k.tube([(X(.98), -.02, .80), (X(1.10), -.02, .98)], .02, BLACK, 7), k.tube([(X(1.12) + .06 * math.cos(a), -.02 + .17 * math.sin(a), 1.00 + .14 * math.cos(a)) for a in np.linspace(0, TAU, 17)[:-1]], .012, BLACK, 6, closed=True)
    p, q = np.array([X(.585), 0, .90]), np.array([X(.935), 0, 1.62])
    k.beam(p, q, 2 * W - .18, .012, Mat("plastic", "#2c3a40", .05, wear=0, dirt=.08), (1, 0, 0), .002)
    k.loft([np.column_stack([rrect(.86 * f, 2 * W * f, .10, 3) + [X(1.38), 0], np.full(16, h)]) for h, f in ((1.68, .97), (1.72, 1.0), (1.76, .92))], m, sharp=50)
    beacon(k, X(1.40), 0, 1.76, AMBER, .055)
    k.box((X(.02), 0, zz + .12), (.10, .8, .12), BLACK, .02)
    if n < 2:
        k.box((X(2.32), 0, 1.02), (1.18, 2 * W - .06, .22), m, .04), k.box((X(2.32), 0, 1.36), (1.12, 2 * W - .10, .48), Mat("plastic", "#2c3a40", .06, wear=0, dirt=.08), .05), k.box((X(2.32), 0, 1.62), (1.20, 2 * W - .06, .08), m, .03)
        for s in (-1, 1):
            k.box((X(2.32), s * (W + .004), .74), (1.1, .006, .10), Mat("plastic", ("#2f5f9a", "#3f7a4a")[n], .3, wear=0), 0)
        side_words(k, L, .74, W + .007, ("PARKING CONTROL", "METERS & CURBS")[n], "BarlowCondensed-Bold", .085, "#f2f0e8", .95, X(2.32))
        side_words(k, L, .72, W, ("118", "43")[n], "BarlowCondensed-Bold", .10, "#24282c", .3, X(.52))
    elif n == 2:
        g = Mat("wood_grey", "#8a7a62", .9, wear=.4, dirt=.5)
        for s in (-1, 1):
            k.box((X(2.30), s * (W - .03), 1.08), (1.2, .03, .32), g, .004)
        k.box((X(1.72), 0, 1.08), (.03, 2 * W - .06, .32), g, .004), k.box((X(2.90), 0, 1.08), (.03, 2 * W - .06, .32), g, .004)
        heap(k, X(1.75), X(2.88), W - .06, 1.05, 1.42, Mat("coir", "#6f7440", .95, wear=0, dirt=.3), 5, .22, 14)
        for i in range(46):
            a, b = k.u(X(1.85), X(2.8)), k.u(-.5, .5)
            q_, r = k.u(0, TAU), k.u(.12, .35)
            k.tube([(a, b, 1.2), (a + r * .5 * math.cos(q_), b + r * .5 * math.sin(q_), 1.46), (a + r * math.cos(q_), b + r * math.sin(q_), 1.42)], (.008, .005, .002), Mat("wood_grey", ("#6a5a40", "#6f7a3a", "#4f6a38")[i % 3], .9, wear=0), 3, detail=i > 20)
        k.tube([(X(1.9), .3, 1.1), (X(3.2), .35, 1.55)], .014, Mat("wood", "#c0a070", .7), 7)
        side_words(k, L, .72, W, "PARK CREW", "Shrikhand", .10, "#e9e2c8", .7, X(2.32))
    else:
        k.box((X(2.32), 0, 1.30), (1.22, 2 * W, .78), Mat("plastic", "#d9b32c", .4, wear=.08, dirt=.3), .05), k.box((X(2.32) + .62, 0, 1.30), (.01, 2 * W - .14, .66), Mat("plastic", "#cfa828", .4), .004)
        side_words(k, L, 1.38, W, "TOOT", "Chango", .26, "#24282c", .95, X(2.32)), side_words(k, L, 1.14, W, "parcels, mostly on time", "BarlowCondensed-Bold", .075, "#24282c", .95, X(2.32))
