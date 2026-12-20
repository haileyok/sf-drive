"""Wheeled bins as every San Francisco house has them: black, blue and green, 32 and 64 gallons."""
import math

import numpy as np
from itemkit import Mat, fillet, kind, rrect
from itemparts import CARD, bag, bottle, can, lump, sprig

COLS = ["#232527", "#1c4b86", "#2a6636"]
SEC = [(.012, .70, .60), (.03, .725, .625), (.30, .79, .72), (.62, .87, .84), (.915, .925, .93), (.918, 1, 1), (.975, 1.0, 1.0), (.995, .985, .985), (.996, .95, .955), (.92, .905, .91), (.35, .785, .71), (.06, .69, .59)]


def cart(k, c, big=True, lid=0.0, number=None, sticker=True, stamp=True, tired=.004):
    """c = 0 landfill, 1 recycling, 2 compost; lid = how far it is open (deg)"""
    w, d, h = (.60, .68, 1.0) if big else (.49, .53, .93)
    m = Mat("plastic_grain", COLS[c], .5, wear=.45, dirt=.65, var=.05, fade=.35 if c else .2, dust=.35)
    m2 = m.but(tint=m.tint * k.u(.85, 1.2))
    cy = lambda s: -(1 - s) * d * .16
    side = lambda z, i: float(np.interp(z / h, [a[0] for a in SEC[:5]], [a[i] for a in SEC[:5]]))
    sd = int(k.r.integers(9999))
    with k.warp(lump(tired, .35, sd)):
        k.loft([np.column_stack([rrect(w * a, d * b, .05 if z < .9 else .055, 4, 0, cy(b)), np.full(20, z * h)]) for z, a, b in SEC], m)
        for s in (-1, 1):  # stiffening ribs down the sides
            for q in (-.26, 0, .26):
                p = [(s * (w / 2 * side(z * h, 1) - .001), q * d * side(z * h, 2) + cy(side(z * h, 2)), z * h) for z in (.10, .4, .84)]
                k.tube(p, [.006, .009, .009], m, 6, flat=1, detail=True)
        # the front: a pocket with the steel bar that the lorry grabs
        yf = lambda z: -d / 2 * side(z, 2) + cy(side(z, 2))
        for z in (.66, .79):
            k.box((0, yf(z * h) - .012, z * h), (w * .56, .034, .022), m, .006)
        for s in (-1, 1):
            k.box((s * w * .275, yf(.725 * h) - .010, .725 * h), (.02, .032, .15), m, .006)
        k.tube([(-w * .27, yf(.725 * h) - .016, .725 * h), (w * .27, yf(.725 * h) - .016, .725 * h)], .0095, Mat("galv", "#9a9c9c", .45, wear=.3, dirt=.5), 8)
        if stamp:
            k.decal(f"cartstamp_{c}", (0, yf(.42 * h), .42 * h), (0, -1, 0), w=w * .52, rough=.6, reach=.09, off=.0008)
        if number is not None:
            k.decal(f"addr_{number}", (k.u(-.03, .03), yf(.86 * h), .865 * h), (0, -1, 0), w=w * .42, rot=k.u(-5, 5), rough=.7, reach=.07, off=.001)
    # wheels on an axle in the notch at the back
    r = .125 if big else .1
    y = d * .36
    k.tube([(-w * .47, y, r), (w * .47, y, r)], .009, Mat("steel", "#77797a", .5, wear=.5, dirt=.8), 8)
    ty, hu = Mat("rubber", "#1b1b1c", .85, wear=.3, dirt=.95, dust=.5), Mat("plastic", "#2a2b2d", .5, wear=.4, dirt=.9)
    for s in (-1, 1):
        with k.at(s * w * .435, y, r, ry=90):
            k.lathe(fillet([(r * .62, -.021), (r * .94, -.024), (r, -.012), (r, .012), (r * .94, .024), (r * .62, .021)], .006), ty, 26)
            k.lathe(fillet([(0, -.02), (r * .2, -.022), (r * .28, -.009), (r * .56, -.007), (r * .64, -.018), (r * .64, .018), (r * .56, .007), (r * .28, .009), (r * .2, .022), (0, .02)], .003), hu, 20)
        k.beam((s * w * .30, y - .03, r + .10), (s * w * .30, y, r - .02), .05, .05, m, (0, 1, 0), .006)
    # handle
    hy, hz = d / 2 + .062, h - .012
    for s in (-1, 1):
        k.beam((s * w * .37, d / 2 - .02, h - .07), (s * w * .37, hy + .012, hz), .034, .03, m, (1, 0, 0), .006)
    k.tube([(-w * .44, hy, hz), (w * .44, hy, hz)], .0155, m, 10)
    # lid
    L = d + .075
    with k.at(0, hy, hz + .022, rx=-lid):
        prof = [(.12, .046), (.6, .040), (.90, .024), (.975, .004), (.978, -.030), (1.0, -.032), (1.01, 0), (.995, .018), (.93, .034), (.6, .050), (.12, .056)]
        with k.warp(lump(tired, .3, sd + 1)):
            k.loft([np.column_stack([rrect((w + .035) * a, (L + .012) * a, .06 * a + .004, 4, 0, -L / 2 + .012), np.full(20, z)]) for a, z in prof], m2)
            for s in (-1, 1):
                k.tube([(s * w * .36, -.05, .044), (s * w * .36, -L * .5, .057), (s * w * .33, -L + .09, .044)], [.004, .008, .004], m2, 6, detail=True)
            k.box((0, -L - .001, -.018), (w * .3, .03, .012), m2, .005)  # lip to lift it by
        for s in (-1, 1):
            k.tube([(s * w * .37 - .035, 0, -.022), (s * w * .37 + .035, 0, -.022)], .022, m2, 10)
        if sticker:
            k.decal(f"cart_{c}", (0, -L * .46, .055), (0, 0, 1), (0, 1, 0), w=w * .56, rough=.45, rot=k.u(-2, 2), reach=.05, wear=.35, dirt=.5)
    k.touch((0, hy, hz), .25, .8), k.touch((0, -d / 2, h), .2, .5), k.touch((0, -d / 2, 0), .3, .9)
    return w, d, h


def rubbish(k, c, w, d, h):
    """what stands out of an overfull one"""
    if c == 0:
        b = Mat("film", "#121214", .3, wear=0, dirt=.3, var=.03)
        with k.at(-.03, -.04, h - .24):
            bag(k, (0, 0, 0), min(w, d) * .40, .5, b, int(k.r.integers(9999)), lean=(.1, -.1), n=(36, 20))
    elif c == 1:
        for i in range(4):
            m = Mat("cardboard", k.pick(CARD), .85, wear=.7, dirt=.4)
            with k.at(k.u(-.08, .08), -.16 + .09 * i, h - .30, rx=k.u(-16, 6), ry=k.u(-24, 24), rz=k.u(-10, 10)):
                q = (k.u(.24, .36), .005, k.u(.44, .60))
                with k.warp(lump(.012, .2, i)):
                    k.box((0, 0, q[2] / 2), q, m, .001, (5, 1, 6), inset=0, grain=2)
        with k.at(.12, -.18, h - .16, rx=18, ry=-12):
            bottle(k, "wine", "#22301c", "wine_2")
        with k.at(-.13, -.2, h - .1, rx=30, ry=20):
            can(k, "can_3")
    else:
        for i in range(26):
            a = k.u(0, 360)
            sprig(k, k.pick(["twig_citrus_0", "twig_citrus_1", "twig_olive_0", "fern_1"]), (k.u(-.14, .14), k.u(-.18, .12), h - .16), (.8 * math.cos(math.radians(a)), .8 * math.sin(math.radians(a)), k.u(.4, 1.2)),
                  k.u(.22, .38), droop=k.u(.2, .6), tint=k.pick(["#ffffff", "#cfc58c", "#d8d2a8", "#b8a878"]), nv=4)
        tw = Mat("straw", "#6a5236", .9, wear=0, dirt=.3)
        for i in range(7):
            x, y = k.u(-.12, .12), k.u(-.18, .1)
            k.tube([(x, y, h - .2), (x + k.u(-.1, .1), y + k.u(-.12, .02), h + .06), (x + k.u(-.25, .25), y + k.u(-.3, .02), h + k.u(.15, .34))], [.007, .005, .002], tw, 5)


def _bin(k, c):
    if k.n == 0:
        cart(k, c, True, 0, number=c)
    elif k.n == 1:
        cart(k, c, False, 1.5, number=(3, 4, 5)[c])
    elif k.n == 2:
        w, d, h = cart(k, c, True, (38, 30, 46)[c], sticker=True)
        rubbish(k, c, w, d, h)
    else:
        cart(k, c, c != 2, 257, number=(5, 0, 1)[c], tired=.007)  # emptied: the lid hangs down behind


P = {"sidewalk_home": 6, "kerb_bulk": 5, "alley": 5, "driveway": 5, "yard": 2, "restaurant": 1}


@kind("bin_black", 4, P, "bins")
def bin_black(k):
    _bin(k, 0)


@kind("bin_blue", 4, P, "bins")
def bin_blue(k):
    _bin(k, 1)


@kind("bin_green", 4, P, "bins")
def bin_green(k):
    _bin(k, 2)


@kind("bin_row", 4, {"sidewalk_home": 5, "kerb_bulk": 4, "alley": 4, "driveway": 4}, "bins", budget=8000)
def bin_row(k):
    order = k.each([(2, 1, 0), (1, 1, 2), (0, 1), (0, 2, 1)])
    x = 0
    for i, c in enumerate(order):
        big = k.n != 1 or i < 2
        with k.at(x, k.u(-.06, .06), 0, rz=k.u(-13, 13)):
            w, d, h = cart(k, c, big, k.each([0, 2, 0, 0]) if i else k.each([0, 0, 24, 0]), number=(i + k.n) % 6 if i != 1 else None, stamp=True)
            if k.n == 2 and i == 0:
                rubbish(k, c, w, d, h)
        x += .68 + k.u(-.03, .05)
    if k.n == 3:  # one that was blown over would be in the way: a bag beside them instead
        bag(k, (x - .12, -.05, 0), .21, .4, Mat("film", "#121214", .3, wear=0, dirt=.3, var=.03), 77, lean=(-.06, 0), n=(32, 18))


@kind("bin_fallen", 2, {"alley": 3, "kerb_bulk": 1}, "bins")
def bin_fallen(k):
    c = k.each([0, 1])
    with k.at(0, 0, 0, rz=k.each([24, -40])):
        with k.at(0, 0, .3, rx=k.each([86, 87.5])):
            cart(k, c, k.n == 0, k.each([64, 100]), number=2, tired=.007)
    if c == 0:
        bag(k, (.25, -1.32, 0), .19, .3, Mat("film", "#d9d9d6", .3, wear=0, dirt=.4, var=.03), 5, lean=(.1, -.2), n=(32, 18), thin=True)
    for i in range(4):
        can(k, f"can_{i + 1}", k.u(-.4, .5), -1.25 - k.u(0, .5), .033, rx=90, rz=k.u(0, 360), crush=k.u(0, .5))
