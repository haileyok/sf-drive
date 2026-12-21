"""What stands on flat roofs. Origin at the bottom, on the roofing."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import lump, screw, streaks

GALV = Mat("galv", "#a6a9a7", .45, wear=.3, dirt=.32, dust=.45)
TAR = Mat("rubber", "#2a2826", .95, wear=0, dirt=.6)
LEAD = Mat("steel", "#6f7375", .6, .5, wear=.1, dirt=.6)
DARK = Mat("rubber", "#0b0b0c", 1, wear=0, dirt=0)
R = {"roof": 6}


def flashing(k, r, x=0, y=0, h=.09, spread=.09):
    """a skirt of lead or tar round a pipe"""
    k.lathe(fillet([(r + spread, 0), (r + spread, .006), (r + .03, .012), (r + .004, h), (r, h)], .01), LEAD, 20, c=(x, y, 0))
    a = np.arange(26) / 26 * TAU
    q = (r + spread + .05) * (1 + .18 * (vnoise(np.column_stack([np.cos(a), np.sin(a), 0 * a + x]), .5, k.seed % 99) - .5) * 2)
    k.prism(np.column_stack([x + q * np.cos(a), y + q * np.sin(a)]), 0, .004, TAR, 0)


def grille(k, r, z, m, rings=7, c=(0, 0)):
    """a fan guard: wire rings on spokes"""
    for i in range(1, rings + 1):
        k.tube(circle(r * i / rings, 26, z + .02 * (1 - (i / rings) ** 2), *c), .0024, m, 4, closed=True, up=(0, 0, 1), detail=i % 2 == 0)
    for i in range(4):
        a = i * TAU / 8
        k.tube([(c[0] + r * math.cos(a), c[1] + r * math.sin(a), z), (c[0], c[1], z + .022), (c[0] - r * math.cos(a), c[1] - r * math.sin(a), z)], .003, m, 5)


def blades(k, r, z, m, n=4, c=(0, 0)):
    for i in range(n):
        with k.at(c[0], c[1], z, rz=i * 360 / n):
            with k.at(r * .55, 0, 0, rx=24):
                k.box((0, 0, 0), (r * .8, r * .5, .003), m, 0)
    k.lathe(fillet([(0, -.04), (r * .2, -.04), (r * .2, .03), (0, .035)], .006), m, 14, c=(*c, z))


@kind("roof_vent", 5, R | {"yard": 0}, "roof")
def roof_vent(k):
    if k.n == 0:  # soil stacks
        for x, h, r in ((0, .42, .055), (.34, .3, .04)):
            k.lathe(fillet([(r, 0), (r, h), (r - .006, h), (r - .006, h - .15), (0, h - .15)], .002), Mat("rust", "#5a463a", .85, .3, wear=.1, dirt=.5), 18, c=(x, .05 * x, 0))
            flashing(k, r, x, .05 * x)
    elif k.n == 1:  # tee top
        k.lathe([(.07, 0), (.07, .62)], GALV, 22), flashing(k, .07)
        with k.at(0, 0, .66, ry=90):
            k.lathe(fillet([(.075, -.2), (.075, .2), (.072, .2), (.072, -.2), (.075, -.2)], .001), GALV, 22)
        k.lathe(fillet([(.074, .5), (.078, .502), (.078, .56), (.074, .562)], .001), GALV, 22)
    elif k.n == 2:  # goosenecks
        for x, h, r in ((0, .5, .075), (.38, .36, .05)):
            P = fillet([(x, 0, 0), (x, 0, h), (x, -r * 3, h), (x, -r * 3, h - r * 2)], r * 1.4, 6)
            k.tube(P, r, GALV, 18, caps=False)
            k.lathe([(r * .98, h - r * 2 + .003), (0, h - r * 2 + .003)][::-1], DARK, 18, c=(x, -r * 3, 0))
            flashing(k, r, x)
    elif k.n == 3:  # hooded, square, two of them
        for x, s in ((0, .24), (.42, .18)):
            k.box((x, 0, .13), (s, s, .26), GALV, .002), k.box((x, 0, .008), (s + .16, s + .16, .012), TAR, .003)
            q = s / 2 + .05
            g = lambda a, z: [(x - a, -a, z), (x + a, -a, z), (x + a, a, z), (x - a, a, z)]
            k.loft([g(q, .30), g(q, .325), g(q * .25, .39)], GALV, sharp=20)
            for a in (-1, 1):
                for b in (-1, 1):
                    k.box((x + a * s * .45, b * s * .45, .28), (.012, .012, .06), GALV, 0)
    else:  # low slant vent, painted with the roof
        m = Mat("paint", "#b9b7ae", .6, wear=.9, dirt=.8)
        for x in (0, .5, 1.0):
            with k.at(x, 0, 0, rz=k.u(-3, 3)):
                with k.at(ry=90):
                    k.prism([(0, -.14), (-.11, -.17), (-.12, -.15), (-.03, .2), (0, .2)], -.13, .13, m, .004)
                k.box((0, -.146, .055), (.22, .02, .06), DARK, 0), k.box((0, 0, .002), (.36, .46, .004), m, 0)


@kind("turbine_vent", 3, R, "roof")
def turbine_vent(k):
    m = [GALV, Mat("galv", "#8d8f8a", .55, wear=.6, dirt=.8), Mat("paint", "#6a4a38", .5, wear=.8, dirt=.6)][k.n]
    r = k.each([.15, .18, .15])
    k.lathe(fillet([(r + .1, 0), (r + .1, .004), (r + .02, .03), (r, .05), (r, .2), (r - .004, .2), (r - .004, .05)], .004), m, 26)
    zc, Rb, H = .2 + r * 1.05, r * 1.35, r * 2.0
    n, wide = (20, .30) if not k.lod else (12, .50)
    t = np.linspace(0, 1, 7)
    for i in range(n):  # curved fins of the onion
        a0 = i / n * TAU
        prof = [(Rb * (.72 + .28 * math.sin(math.pi * (.15 + .75 * s))), .205 + H * s) for s in t]
        A = [(q * math.cos(a0 + .35 * math.sin(s * math.pi)), q * math.sin(a0 + .35 * math.sin(s * math.pi)), z) for s, (q, z) in zip(t, prof)]
        B = [((q - .035) * math.cos(a0 + wide + .35 * math.sin(s * math.pi)), (q - .035) * math.sin(a0 + wide + .35 * math.sin(s * math.pi)), z) for s, (q, z) in zip(t, prof)]
        P = np.array([A, B])
        k.grid(lambda u, v: np.array([[np.interp(b, t, P[0, :, c]) * (1 - a) + np.interp(b, t, P[1, :, c]) * a for c in range(3)] for a, b in zip(u, v)]), 1, 6, m.but(cut=False), thick=.0012 if not k.lod else 0)
    k.lathe(fillet([(0, .2 + H * 1.12), (Rb * .4, .2 + H * 1.09), (Rb * .82, .2 + H * .98), (Rb * .82, .2 + H * .965), (0, .2 + H * .965)], .004), m, 26)
    k.lathe(fillet([(Rb * .74, .2), (Rb * .78, .203), (Rb * .78, .222), (Rb * .70, .224), (.0, .224)], .002), m, 26)
    k.lathe([(Rb * .6, .225), (Rb * .62, .2 + H * .96)], DARK if not k.lod else m.but(tint=m.tint * .3), 16)


@kind("air_handler", 3, R, "roof", scale=(1, 1), budget=8000)
def air_handler(k):
    W, D, H = k.each([(1.5, 1.05, .95), (2.1, 1.2, 1.15), (1.2, .9, .8)])
    m = [Mat("paint", "#c2beb0", .5, wear=.7, dirt=.7, fade=.4), Mat("galv", "#a3a6a4", .45, wear=.3, dirt=.6), Mat("paint", "#8f9a9a", .5, wear=.8, dirt=.7)][k.n]
    z0 = .16
    k.box((0, 0, z0 / 2), (W * .94, D * .92, z0), Mat("galv", "#8d8f8e", .5, wear=.3, dirt=.8), .003), k.box((0, 0, .01), (W + .2, D + .2, .02), TAR, .005)
    k.box((0, 0, z0 + H / 2), (W, D, H), m, .006, (4, 3, 3))
    for i in range(3):  # doors with latches
        w = W / 3
        x = (i - 1) * w
        k.box((x, -D / 2 - .008, z0 + H / 2), (w - .03, .018, H - .08), m.but(tint=m.tint * k.u(.94, 1.05)), .004)
        if i == 1:
            for j in range(9):
                with k.at(x, -D / 2 - .02, z0 + H * .25 + j * .05, rx=-35):
                    k.box((0, 0, 0), (w * .8, .035, .002), m, 0, detail=j % 2 == 1)
            k.box((x, -D / 2 - .0175, z0 + H * .25 + .2), (w * .82, .002, .48), DARK, 0)
        else:
            for z in (.25, .75):
                k.box((x + w * .4, -D / 2 - .024, z0 + H * z), (.03, .02, .09), Mat("plastic", "#1c1c1d", .5), .004)
            k.decal(f"maker_{(0, 2, 3)[k.n]}" if i == 0 else "caution_0", (x, -D / 2 - .018, z0 + H * .72), (0, -1, 0), w=(.26 if i == 0 else .1), flat=True, rough=.5, wear=.5, dirt=.5)
    r = min(D, W / 2) * .36
    for x in ((-W * .24, W * .24) if k.n != 2 else (0,)):  # fans on top
        k.lathe(fillet([(r + .03, z0 + H), (r + .025, z0 + H + .07), (r, z0 + H + .075), (r, z0 + H + .005), (0, z0 + H + .005)], .004), m, 32, c=(x, 0, 0))
        k.lathe([(r * .99, z0 + H + .008), (0, z0 + H + .008)], DARK, 24, c=(x, 0, 0))
        blades(k, r * .95, z0 + H + .035, Mat("steel", "#7d807e", .5, dirt=.7), 4, (x, 0)), grille(k, r, z0 + H + .075, Mat("galv", "#8d8f8e", .5, dirt=.6), 8, (x, 0))
    # intake hood on one side, pipes on the other
    with k.at(W / 2, 0, z0 + H * .55, rz=90):
        with k.at(ry=90):
            k.prism([(-.2, 0), (.18, 0), (.18, -.3), (.14, -.32)], -D * .36, D * .36, m, .004)
    for i, (y, q) in enumerate(((.2, .02), (.08, .012))):
        k.tube(fillet([(-W / 2 + .02, y, z0 + .3), (-W / 2 - .16, y, z0 + .3), (-W / 2 - .16, y, .06), (-W / 2 - .7, y - .1, .06)], .06), q, (TAR if i == 0 else Mat("steel", "#8a5a3c", .4, dirt=.4)), 9)
    k.box((-W / 2 - .55, .1, .02), (.09, .34, .045), Mat("wood_grey", "#7d6a55", .95, dirt=.6), .003)


@kind("condenser", 4, R | {"yard": 2, "alley": 2}, "roof")
def condenser(k):
    m = Mat("paint", k.each(["#c9c6b9", "#a9a698", "#c9c6b9", "#7f8886"]), .5, wear=.7, dirt=.7, fade=.3)
    if k.n < 2 or k.n == 3:  # square with the fan on top
        W, H = k.each([.72, .8, 0, .62]), k.each([.75, .9, 0, .6])
        z = .09
        for y in (-W * .33, W * .33):
            k.box((0, y, z / 2), (W + .16, .09, z), Mat("wood_grey", "#6d5a45", .95, wear=.2, dirt=.7), .004, grain=0)
        k.prism(rrect(W, W, .06, 4), z, z + .05, m, .004), k.prism(rrect(W, W, .06, 4), z + H - .05, z + H, m, .006)
        k.prism(rrect(W - .05, W - .05, .05, 3), z + .04, z + H - .04, Mat("steel", "#4a4c4b", .7, wear=0, dirt=.8), 0)
        for q in np.arange(z + .1, z + H - .06, .06) if k.lod else ():
            for i in range(4):
                with k.at(rz=i * 90):
                    k.add([(-W / 2 + .04, -W / 2 + .004, q - .011), (W / 2 - .04, -W / 2 + .004, q - .011), (W / 2 - .04, -W / 2 + .02, q + .012), (-W / 2 + .04, -W / 2 + .02, q + .012)], np.array([[0, 1, 2, 3]]), m, solid=False)
        for q in np.arange(z + .075, z + H - .06, .03) if not k.lod else ():  # louvres all round
            k.tube(np.column_stack([rrect(W - .012, W - .012, .055, 3), np.full(16, q)]), .005, m, 4, closed=True, up=(0, 0, 1), flat=.5, simplify=False, detail=int(q * 100) % 2 == 0 and False)
        for a in (-1, 1):
            for b in (-1, 1):
                k.box((a * (W / 2 - .025), b * (W / 2 - .025), z + H / 2), (.05, .05, H - .06), m, .015)
        r = W * .4
        k.lathe([(r, z + H + .001), (0, z + H + .001)], DARK, 26), k.lathe(fillet([(r + .02, z + H), (r + .015, z + H + .025), (r, z + H + .025), (r, z + H)], .003), m, 30)
        blades(k, r * .9, z + H + .012, Mat("steel", "#7d807e", .5, dirt=.7), 3), grille(k, r, z + H + .028, Mat("paint", "#2a2b2c", .5, dirt=.5), 9)
        k.decal(f"maker_{k.each([1, 4, 0, 3])}", (0, -W / 2 - .002, z + H - .12), (0, -1, 0), w=.16, flat=True, rough=.4, wear=.4, dirt=.5)
        x = W / 2
    else:  # split unit: fan in the front
        W, D, H = .82, .3, .58
        z = .1
        for a in (-W * .32, W * .32):
            k.box((a, 0, z / 2), (.08, D + .16, z), Mat("concrete", "#a39d93", .95, dirt=.6), .004)
        k.box((0, 0, z + H / 2), (W, D, H), m, .012, (3, 2, 3))
        with k.at(-W * .14, -D / 2 - .001, z + H * .5, rx=90):
            k.lathe([(.235, .001), (0, .001)], DARK, 28), blades(k, .22, -.012 + .02, Mat("plastic", "#5a5d5c", .5, dirt=.5), 3), grille(k, .24, .02, m, 10)
        k.box((W * .36, -D / 2 - .004, z + H * .5), (W * .22, .01, H * .9), m, .003)
        k.decal("maker_1", (W * .36, -D / 2 - .0095, z + H * .78), (0, -1, 0), w=.12, flat=True, rough=.4)
        x = W / 2
    cu = Mat("rubber", "#1c1c1d", .8, dirt=.6)
    k.tube(spline([(x - .02, .05, .26), (x + .06, .05, .25), (x + .11, .06, .12), (x + .16, .1, .03), (x + .5, .14, .02), (x + .8, .12, .02)], 6), .017, cu, 9), k.tube(spline([(x - .02, .1, .24), (x + .08, .11, .22), (x + .15, .13, .03), (x + .5, .18, .012), (x + .8, .19, .012)], 6), .007, Mat("steel", "#8a5a3c", .4, dirt=.5), 7)


@kind("skylight", 4, R, "roof", scale=(1, 1))
def skylight(k):
    gl = Mat("ceramic", k.each(["#c9d3d3", "#8fa3a6", "#5f7478", "#aebbbb"]), .06, .25, wear=0, dirt=.5, dust=.5, var=.03)
    fr = Mat("steel", k.each(["#a9abab", "#5a4a3c", "#8d9190", "#3a3c3d"]), .45, wear=.3, dirt=.6)
    if k.n == 0:  # plastic dome
        W, D = .9, .9
        k.box((0, 0, .08), (W, D, .16), GALV, .003), k.box((0, 0, .008), (W + .24, D + .24, .014), TAR, .004), k.prism(rrect(W + .05, D + .05, .02), .155, .185, fr, .004)
        s = np.linspace(0, 1, 9)

        def f(u, v):
            x, y = u * 2 - 1, v * 2 - 1
            h = (1 - np.abs(x) ** 2.6) * (1 - np.abs(y) ** 2.6)
            return x * W * .5, y * D * .5, .18 + .2 * np.clip(h, 0, 1) ** .55
        k.grid(f, 18, 18, gl.but(var=.0, dirt=.28, dust=.12, rough=.08), solid=True, sharp=100, tint=lambda u, v: lin("#c9d3d3") * (1 - .55 * np.clip(1 - np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)) / .16, 0, 1) ** 2 * (.5 + vnoise(np.column_stack([u, v, 0 * u]), .1, 3)))[:, None])
        k.prism(rrect(W + .03, D + .03, .03, 3), .183, .191, gl.but(tint="#dfe4e2"), .002, holes=[rrect(W - .06, D - .06, .06, 3)])
        for s in (-1, 1):
            for t in np.linspace(-.38, .38, 5):
                screw(k, (s * (W / 2 - .008), t, .191), (0, 0, 1), .007), screw(k, (t, s * (D / 2 - .008), .191), (0, 0, 1), .007)
    elif k.n == 1:  # ridge with glazing bars
        L, W, H = 1.7, 1.0, .42
        k.box((0, 0, .09), (L, W, .18), Mat("wood_paint", "#d2cbb9", .6, wear=1, dirt=.7), .004, (3, 2, 1), grain=0), k.box((0, 0, .008), (L + .2, W + .2, .014), TAR, .004)
        with k.at(ry=90):
            k.prism([(-.18, -W / 2 + .02), (-.18 - H, 0), (-.18, W / 2 - .02)], -L / 2 + .02, L / 2 - .02, gl, 0)
        for i in range(7):
            x = -L / 2 + .02 + (L - .04) * i / 6
            for s in (-1, 1):
                k.beam((x, s * (W / 2 - .02), .185), (x, 0, .185 + H), .022, .016, fr, (0, 0, 1), .002)
        k.tube([(-L / 2, 0, .19 + H), (L / 2, 0, .19 + H)], .02, fr, 8)
        for s in (-1, 1):
            k.box((0, s * (W / 2 - .01), .19), (L, .03, .025), fr, .003)
    elif k.n == 2:  # flat, tilted on a curb
        L, W = 1.2, .8
        k.loft([[(-L / 2, -W / 2, z0), (L / 2, -W / 2, z0), (L / 2, W / 2, z1), (-L / 2, W / 2, z1)] for z0, z1 in ((0, 0), (.14, .30))], Mat("paint", "#b9b7ae", .6, wear=.9, dirt=.7), sharp=20)
        with k.at(0, 0, .225, rx=math.degrees(math.atan2(.16, .8))):
            k.box((0, 0, .02), (L - .06, W - .04, .03), gl, .002)
            for s in (-1, 1):
                k.box((0, s * W / 2, .02), (L + .04, .06, .045), fr, .005), k.box((s * L / 2, 0, .02), (.06, W, .045), fr, .005)
            k.box((0, 0, .037), (.04, W, .012), fr, .002)
    else:  # wired glass pyramid
        W = 1.2
        k.box((0, 0, .1), (W, W, .2), Mat("concrete", "#a8a196", .95, wear=.4, dirt=.7), .008)
        g = lambda a, z: [(-a, -a, z), (a, -a, z), (a, a, z), (-a, a, z)]
        k.loft([g(W / 2 - .04, .2), g(.05, .66)], gl, sharp=15)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            k.beam((a * (W / 2 - .03), b * (W / 2 - .03), .2), (a * .05, b * .05, .665), .03, .025, fr, (0, 0, 1), .003)
        for i in range(4):
            with k.at(rz=90 * i):
                for x in (-.2, .2):
                    k.beam((x, -(W / 2 - .035), .205), (x * .25, -.055 - .05, .62), .018, .014, fr, (0, 0, 1), .002)
                k.box((0, -(W / 2 - .02), .21), (W, .04, .025), fr, .003)
        k.loft([g(.08, .655), g(.07, .69), g(.01, .73)], fr, sharp=15)


def bricks(k, W, D, z0, courses, tint, var=.24, out=0.0, bl=.2, bh=.068, top=None):
    """running bond round a shaft. Old brick: brown more than red, some clinkers, no two alike, laid a little unevenly, the mortar washed
    out between them; soot below the crown (`top`) and pale lime where the rain runs"""
    top = z0 + courses * bh if top is None else top
    sd = k.seed % 997

    def weather(c):
        def fn(V):
            q = np.column_stack([V[:, 0] + V[:, 1] * 1.3, 0 * V[:, 0], V[:, 2] * .22])
            soot = np.clip(np.exp(-(top - V[:, 2]) / .22) * (.45 + .9 * vnoise(q, .16, sd)), 0, .82)[:, None]
            lime = (np.clip(vnoise(q + 7, .13, sd + 3) * 2.6 - 1.55, 0, 1) * np.clip((top - V[:, 2]) / .25, 0, 1) * .42)[:, None]
            return (c * (1 - lime) + lin("#b9ae9d") * lime) * (1 - soot) + lin("#241d19") * soot
        return fn
    mortar = Mat("concrete", "#8f8474", .97, wear=0, dirt=.7, var=.12)
    w, d = W + out * 2, D + out * 2
    if k.lod:
        m = Mat("terracotta", tint, .95, wear=0, dirt=.6, var=.1)
        k.box((0, 0, z0 + courses * bh / 2), (w, d, courses * bh), m, 0, (1, 1, 4) if k.lod == 1 else (1, 1, 2), tint=weather(lin(tint) if k.lod == 2 else lin(tint) * .35 + lin("#8f8474") * .6))
        if k.lod == 1:          # every brick a face of its own in front of the mortar: from a street away one still sees the courses
            g, V, C = np.random.default_rng((k.seed, int(z0 * 1000))), [], []
            for c in range(courses):
                for i, (a, b) in enumerate(((w, d), (d, w), (w, d), (d, w))):
                    n = max(1, round(a / bl))
                    e = np.unique(np.clip((np.arange(-1, n + 2) + .5 * ((c + i) % 2)) / n, 0, 1)) * a - a / 2
                    x0, x1, z = e[:-1] + .006, e[1:] - .006, z0 + c * bh
                    q = np.stack([np.stack([u, 0 * u - b / 2 - .002, 0 * u + h], 1) for u, h in ((x0, z + .006), (x1, z + .006), (x1, z + bh - .006), (x0, z + bh - .006))], 1)
                    r = [(1, 0), (0, 1), (-1, 0), (0, -1)][i]
                    V.append(np.stack([q[..., 0] * r[0] - q[..., 1] * r[1], q[..., 0] * r[1] + q[..., 1] * r[0], q[..., 2]], -1))
                    t = lin(tint) * g.uniform(1 - var, 1 + var, (len(q), 1)) * np.column_stack([np.ones(len(q)), g.uniform(.9, 1.12, len(q)), g.uniform(.86, 1.16, len(q))])
                    t[g.random(len(q)) < .09] = lin("#3a2a26")
                    t[g.random(len(q)) < .07] = lin("#97705a")
                    C.append(np.repeat(t, 4, 0))
            V = np.concatenate(V).reshape(-1, 3)
            k.add(V, np.arange(len(V)).reshape(-1, 4), m, tint=weather(np.concatenate(C)), solid=False)
        return z0 + courses * bh
    with k.warp(lump(.0035, .07, sd)):  # joints of uneven depth
        k.box((0, 0, z0 + courses * bh / 2), (w - .018, d - .018, courses * bh), mortar, 0, (5, 4, max(1, courses // 2)), inset=0, tint=weather(lin("#8f8474")))
    m = Mat("terracotta", tint, .95, wear=.2, dirt=.6, var=.1, scale=.6)
    nx, ny = max(1, round(w / bl)), max(1, round((d - .2) / bl))

    def one(c, size, inner):
        t = lin(tint) * k.u(1 - var, 1 + var) * np.array([1, k.u(.9, 1.12), k.u(.86, 1.16)])
        if k.chance(.09):  # burnt ones from the edge of the kiln
            t = lin("#3a2a26") * k.u(.8, 1.3)
        if k.chance(.07):
            t = lin("#97705a") * k.u(.9, 1.1)
        with k.at(*c, rx=k.u(-.5, .5), ry=k.u(-.6, .6), rz=k.u(-.7, .7)):
            h = np.asarray(size) / 2
            V = np.array([(x, y, z) for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * h
            F = {(0, -1): [0, 1, 5, 4], (1, 0): [1, 2, 6, 5], (0, 1): [2, 3, 7, 6], (-1, 0): [3, 0, 4, 7]}
            if inner in F:
                del F[inner]  # nobody sees the side that lies in the wall
            k.add(V, [*F.values(), [3, 2, 1, 0], [4, 5, 6, 7]], m, tint=lambda V: weather(t)(V + np.asarray(c)), solid=False)
    for c in range(courses):
        z = z0 + (c + .5) * bh
        for s in (-1, 1):
            off = .5 * (c % 2)
            e = np.unique(np.clip((np.arange(-1, nx + 2) + off) / nx, 0, 1))
            for a, b in zip(e[:-1], e[1:]):
                one(((a + b - 1) / 2 * w, s * (d / 2 - .045 + k.u(-.004, .003)), z + k.u(-.0015, .0015)), ((b - a) * w - k.u(.009, .014), .09, bh - k.u(.009, .013)), (0, -s))
            e = np.unique(np.clip((np.arange(-1, ny + 2) + .5 - off) / ny, 0, 1))
            for a, b in zip(e[:-1], e[1:]):
                one((s * (w / 2 - .045 + k.u(-.004, .003)), (a + b - 1) / 2 * (d - .19), z + k.u(-.0015, .0015)), (.09, (b - a) * (d - .19) - k.u(.009, .014), bh - k.u(.009, .013)), (-s, 0))
    return z0 + courses * bh


def clay(c, z1, seed, soot=.8):
    """a tint for chimney pots: black at the mouth, lichen and lime on the rest"""
    c = lin(c)

    def fn(V):
        n, l = vnoise(V, .06, seed, 3), vnoise(V + 3, .035, seed + 5, 2)
        s = np.clip(np.exp(-(z1 - V[:, 2]) / .05) * (.5 + n), 0, .9)[:, None] * soot
        g = (np.clip(l * 3.4 - 1.95, 0, 1) * .75)[:, None]
        o = np.where(vnoise(V + 9, .05, seed + 8, 1)[:, None] > .55, lin("#a9a88f"), lin("#b08a3e"))
        w = (np.clip(vnoise(V * [1, 1, .3] + 5, .05, seed + 9, 2) * 2.6 - 1.4, 0, 1) * .4)[:, None]
        a = c * (.72 + .5 * n)[:, None]
        a = a * (1 - w) + lin("#c2b7a4") * w
        a = a * (1 - g) + o * g
        return a * (1 - s) + lin("#1b1715") * s
    return fn


@kind("chimney_brick", 4, R, "roof", scale=(1, 1), budget=8000, coarse=1000, own=2)
def chimney_brick(k):
    W, D, n = k.each([(.62, .42, 17), (.95, .5, 21), (.45, .45, 13), (.8, .42, 18)])
    t = k.each(["#74473a", "#663d32", "#80594a", "#6d4a3e"])
    crown = (n + (4 if k.n != 2 else 2) - 1) * .068
    if k.lod == 2:
        z = bricks(k, W, D, 0, n, t, top=crown)
        k.box((0, 0, z + .09), (W + .08, D + .08, .18), Mat("terracotta", t, .95, wear=0, dirt=.6), 0, tint=lin(t) * .55)
        k.box((0, 0, z + .21), (W + .07, D + .07, .06), Mat("concrete", "#a39b8c", .95, wear=0, dirt=.7), 0)
        p, h = k.each([2, 3, 1, 2]), k.each([.3, .42, .22, .3])
        for i in range(p):
            k.lathe([(.09, 0), (.085, h), (0, h)], Mat("terracotta", "#8f5b45", .92, wear=0, dirt=.6) if k.n != 3 else GALV, 6, c=((i - (p - 1) / 2) * W / p * .92, 0, z + .24), least=5)
        return
    z = bricks(k, W, D, 0, n, t, top=crown)
    for i in range(2 if k.n != 2 else 1):
        z = bricks(k, W, D, z, 1, t, out=.025 * (i + 1), top=crown)
    z = bricks(k, W, D, z, 1, t, out=.02, top=crown)
    c = Mat("concrete", "#a39b8c", .95, wear=.5, dirt=.7)
    with k.warp(lump(.008, .12, 3)):
        g = lambda a, b, z: [(-a, -b, z), (a, -b, z), (a, b, z), (-a, b, z)]
        k.loft([g(W / 2 + .035, D / 2 + .035, z), g(W / 2 + .03, D / 2 + .03, z + .035), g(W / 2 - .1, D / 2 - .1, z + .075)], c, sharp=20)
    pots = k.each([2, 3, 1, 2])
    cl = Mat("terracotta", "#8f5b45", .92, wear=.2, dirt=.6, scale=.6)
    for i in range(pots):
        x = (i - (pots - 1) / 2) * W / pots * .92
        h = k.each([.3, .42, .22, .12])
        k.lathe(fillet([(.09, z + .05), (.09, z + .08), (.078, z + .09), (.074, z + .04 + h), (.09, z + .05 + h), (.09, z + .08 + h), (.07, z + .08 + h), (.062, z + .02 + h), (.06, z + .06), (0, z + .06)], .005, 1), cl, 18, c=(x, 0, 0), tint=clay(k.pick("#8f5b45 #7d4f3f #9a6a50"), z + .08 + h, k.seed % 991 + i))
        k.lathe([(.06, z + .062), (0, z + .062)], DARK, 14, c=(x, 0, 0))
        if k.n == 3 or (k.n == 1 and i == 1):  # a cowl
            for a in range(4):
                q = a * TAU / 4 + .4
                k.box((x + .075 * math.cos(q), .075 * math.sin(q), z + h + .14), (.012, .012, .14), GALV, 0)
            k.lathe(fillet([(.14, z + h + .2), (.0, z + h + .27), (0, z + h + .265), (.138, z + h + .196), (.14, z + h + .2)], .001), GALV, 22, c=(x, 0, 0))
    k.box((0, 0, .012), (W + .16, D + .16, .02), TAR, .005), k.loft([g(W / 2 + .05, D / 2 + .05, .02), g(W / 2 + .012, D / 2 + .012, .16)], LEAD, sharp=20)


@kind("chimney_stucco", 3, R, "roof", scale=(1, 1))
def chimney_stucco(k):
    W, D, H = k.each([(.7, .5, 1.35), (1.0, .55, 1.7), (.55, .55, 1.1)])
    c = k.each(["#d6cdb8", "#c4b49c", "#b4b0a6"])
    m = Mat("foam", c, .97, wear=0, dirt=.35, var=.05, scale=1.6)  # sand-finished plaster, with soot and rain below the cap
    cap = Mat("concrete", "#a8a196", .95, wear=.4, dirt=.6)
    with k.warp(lump(.007, .3, 5)):
        k.box((0, 0, H / 2), (W, D, H), m, .012, (14, 10, 9) if not k.lod else (3, 2, 4), inset=0, tint=streaks(c, H, .62, .8, .08, k.n + 3))
        k.box((0, 0, H + .03), (W + .12, D + .12, .07), cap, .014, (4, 3, 1)), k.box((0, 0, H + .08), (W + .02, D + .02, .05), cap, .012)
    n = k.each([2, 3, 1])
    for i in range(n):
        x = (i - (n - 1) / 2) * W / n * .9
        if k.n == 1:
            k.box((x, 0, H + .16), (.2, .2, .16), Mat("terracotta", "#8f5b45", .92, wear=.3, dirt=.7), .008, (4, 4, 4), tint=clay("#8f5b45", H + .24, k.n * 7 + i)), k.box((x, 0, H + .238), (.15, .15, .008), DARK, 0)
        else:
            r = .085
            k.lathe(fillet([(r, H + .08), (r, H + .3), (r - .003, H + .3), (r - .003, H + .1)], .001), GALV, 20, c=(x, 0, 0)), k.lathe([(r - .004, H + .2), (0, H + .2)], DARK, 16, c=(x, 0, 0))
            for a in range(3):
                q = a * TAU / 3
                k.box((x + r * math.cos(q), r * math.sin(q), H + .34), (.012, .012, .1), GALV, 0)
            k.lathe(fillet([(r * 1.8, H + .37), (r * 1.78, H + .375), (0, H + .44), (0, H + .435)], .001), GALV, 22, c=(x, 0, 0)), k.lathe([(0, H + .433), (r * 1.78, H + .371)], GALV, 22, c=(x, 0, 0))
    k.box((0, 0, .01), (W + .16, D + .16, .02), TAR, .005)
    k.touch((k.u(-.2, .2), -D / 2, H - .1), W * .8, .28, dirt=True)


@kind("flue_pipe", 4, R, "roof")
def flue_pipe(k):
    r, H = k.each([(.075, 1.4), (.1, 2.2), (.06, .8), (.13, 1.7)])
    m = [GALV, Mat("steel", "#b4b6b5", .35, wear=.2, dirt=.7), GALV, Mat("rust", "#6a4a3a", .85, .4, wear=.2, dirt=.5)][k.n]
    k.lathe(fillet([(r, 0), (r, H), (r - .003, H), (r - .003, H - .1)], .001), m, 24), k.lathe([(r - .004, H - .08), (0, H - .08)], DARK, 16)
    for z in np.arange(.3, H, .5):
        k.lathe(fillet([(r, z), (r + .006, z + .004), (r + .006, z + .028), (r, z + .032)], .001), m, 24)
    flashing(k, r, h=.14, spread=.12), k.lathe(fillet([(r + .05, .16), (r + .002, .19), (r + .002, .2)], .003), m, 24)
    q = r * 1.7
    for a in range(4):
        t = a * TAU / 4 + .3
        k.beam((r * math.cos(t), r * math.sin(t), H - .03), (r * 1.15 * math.cos(t), r * 1.15 * math.sin(t), H + r), .014, .002, m, (0, 0, 1), 0)
    k.lathe(fillet([(q, H + r), (q, H + r + .012), (0, H + r + .012 + q * .55), (0, H + r + .005 + q * .55), (q - .004, H + r + .003), (q, H + r)], .001), m, 26)
    if H > 1.3:  # guy wires
        for a in range(3):
            t = a * TAU / 3 + .5
            L = H * .55
            k.tube([(r * math.cos(t), r * math.sin(t), H * .82), (L * math.cos(t), L * math.sin(t), .03)], .0018, GALV, 4)
            k.box((L * math.cos(t), L * math.sin(t), .01), (.07, .07, .02), TAR, .004), k.tube(circle(.012, 8, .035, L * math.cos(t), L * math.sin(t)), .003, GALV, 4, closed=True, up=(0, 0, 1), detail=True)
        k.lathe(fillet([(r + .001, H * .82 - .012), (r + .004, H * .82 - .01), (r + .004, H * .82 + .01), (r + .001, H * .82 + .012)], .001), GALV, 24)


@kind("tv_antenna", 4, R, "aerial")
def tv_antenna(k):
    al = Mat("steel", "#a9abab", .45, wear=.2, dirt=.6)
    H = k.each([1.9, 2.4, 1.5, 2.1])
    lean = k.each([0, 3, -7, 0])
    with k.at(ry=lean):
        k.tube([(0, 0, .02), (0, 0, H)], .016, Mat("galv", "#8d8f8a", .5, wear=.5, dirt=.6), 10)
        for b in range(2 if k.n in (1, 3) else 1):
            with k.at(0, 0, H - .08 - .5 * b, rz=k.u(-60, 60)):
                L = 1.2 if b == 0 else .8
                k.box((0, 0, 0), (.02, L, .02), al, .002, grain=1)
                n = 11 if b == 0 else 8
                for i in range(n):
                    y = -L / 2 + .04 + (L - .08) * i / (n - 1)
                    w = (.32 + .55 * (i / n) ** 1.2) * (.75 if b else 1)
                    bent = k.u(-.12, .12) if k.r.random() < .3 else 0
                    for s in (-1, 1):
                        if k.n == 2 and i in (3, 7) and s > 0:
                            continue  # broken off
                        k.tube([(0, y, .012), (s * w / 2, y + bent * w, .012 - abs(bent) * .5 * w)], .0045, al, 3 if k.lod else 5, detail=i % 2 == 1)
                k.box((0, L * .1, -.03), (.06, .08, .04), Mat("plastic", "#1c1c1d", .5, dirt=.5), .004)
    if k.n in (0, 2):  # tripod
        for i in range(3):
            a = i * TAU / 3 + .5
            k.beam((0, 0, .62), (.42 * math.cos(a), .42 * math.sin(a), .01), .025, .004, GALV, (0, 0, 1), 0), k.box((.42 * math.cos(a), .42 * math.sin(a), .008), (.09, .09, .014), TAR, .003)
    else:
        for i in range(3):
            a = i * TAU / 3 + .5
            k.tube([(0, 0, H * .7), (1.0 * math.cos(a), 1.0 * math.sin(a), .02)], .0016, GALV, 4), k.box((1.0 * math.cos(a), 1.0 * math.sin(a), .008), (.06, .06, .014), TAR, .003)
        k.box((0, 0, .01), (.14, .14, .02), GALV, .003)
    bl = Mat("rubber", "#1c1c1d", .6, dirt=.5)
    k.tube(spline([(.0, .1, H - .12), (.03, .02, H - .3), (.02, 0, H * .5), (.03, .0, .2), (.1, .1, .015), (.5, .3, .01), (.8, .25, .01)], 6), .0035, bl, 5)


@kind("cell_antenna", 3, R, "aerial")
def cell_antenna(k):
    g = Mat("plastic", "#cfcfc8", .5, wear=.1, dirt=.5, fade=.3)
    H = k.each([2.2, 1.8, 2.7])
    k.tube([(0, 0, .02), (0, 0, H)], .045, GALV, 14)
    k.box((0, 0, .03), (.4, .4, .06), GALV, .004)
    for i in range(3):
        a = i * TAU / 3 + .3
        k.beam((0, 0, H * .5), (.55 * math.cos(a), .55 * math.sin(a), .03), .04, .04, GALV, (0, 0, 1), .003)
        k.box((.55 * math.cos(a), .55 * math.sin(a), .02), (.2, .2, .04), Mat("concrete", "#a39d93", .95, dirt=.6), .005)
    n = k.each([3, 1, 2])
    for i in range(n):
        a = 360 / max(n, 1) * i + 20
        with k.at(0, 0, H * .72, rz=a):
            for z in (-.3, .3):
                k.box((0, -.09, z), (.06, .14, .03), GALV, .002)
            with k.at(0, -.2, 0, rx=4):
                k.prism(rrect(.26, .11, .035, 4), -.62, .62, g, .012)
                for j in range(4):
                    k.tube([(-.08 + .053 * j, 0, -.62), (-.08 + .053 * j, 0, -.66)], .01, Mat("steel", "#a8823f", .4), 7, detail=True)
                    k.tube(spline([(-.08 + .053 * j, 0, -.65), (-.06 + .04 * j, .03, -.8), (.02 * j - .03, .15, -.95), (.0 + .015 * j, .16, -1.2)], 5), .006, Mat("rubber", "#1c1c1d", .6, dirt=.4), 6)
    with k.at(0, 0, H * .42, rz=60):
        k.box((0, -.11, 0), (.3, .12, .42), g, .01, (2, 1, 2))
        for i in range(9):
            k.box((-.13 + .0325 * i, -.18, 0), (.004, .03, .38), g, 0, detail=i % 2 == 1)


@kind("solar_panels", 4, R, "roof", scale=(1, 1))
def solar_panels(k):
    n, tilt = k.each([(3, 12), (2, 22), (4, 8), (1, 30)])
    W, L = .99, 1.65
    al = Mat("steel", "#b0b2b2", .4, wear=.2, dirt=.4)
    fr = al if k.n != 3 else Mat("steel", "#1c1d1f", .45, wear=.2, dirt=.4)
    t = math.radians(tilt)
    z0 = .16
    for i in range(n):
        x = (i - (n - 1) / 2) * (W + .02)
        with k.at(x, 0, z0 + L / 2 * math.sin(t) + .02, rx=tilt):
            for s in (-1, 1):
                k.box((s * (W / 2 - .012), 0, 0), (.024, L, .038), fr, .002, grain=1), k.box((0, s * (L / 2 - .012), 0), (W - .048, .024, .038), fr, .002, grain=0)
            k.box((0, 0, -.006), (W - .04, L - .04, .006), Mat("plastic", "#d9d9d4", .6, dirt=.3), 0)
            k.decal("solar", (0, 0, .013), (0, 0, 1), (0, 1, 0), w=W - .046, h=L - .046, mat=Mat(label="solar", rough=.07, wear=0, dirt=.2, dust=.35), flat=True, nu=6, nv=12)
            for q in np.linspace(-.42, .42, 6):  # dust gathers above the lower edge, where the rain leaves it
                k.touch((q * W, -L / 2 + .02, .013), k.u(.1, .2), k.u(.55, .9), dirt=True)
            k.box((0, L * .32, -.03), (.12, .1, .025), Mat("plastic", "#1c1c1d", .5), .003)
    X = n * (W + .02)
    for s, z in ((-.32, .5 - .32), (.32, .5 + .32)):
        h = z0 + L * z * math.sin(t)
        y = s * L * math.cos(t)
        k.box((0, y, h - .02), (X + .06, .04, .04), al, .002, grain=0)
        for i in range(n + 1):
            x = (i / n - .5) * (X - .3)
            k.box((x, y, h / 2 - .02), (.04, .04, h - .04), al, .002)
            k.box((x, y, .03), (.22, .3, .06), Mat("concrete", "#a39d93", .95, wear=.4, dirt=.6), .006)
    k.tube(spline([(X / 2 - .3, .3, z0 + .1), (X / 2 - .05, .35, .1), (X / 2 + .1, .4, .015), (X / 2 + .5, .3, .012)], 6), .012, GALV, 7)


@kind("water_tank", 3, R, "roof", scale=(1, 1))
def water_tank(k):
    if k.n == 0:  # redwood staves, hoops, a shingle hat
        R0, H, z0 = .75, 1.55, .5
        st = Mat("wood_grey", "#7a5c46", .95, wear=.2, dirt=.7, var=.1)
        n = 34
        for i in range(n):
            a0, a1 = (i - .48) / n * TAU, (i + .48) / n * TAU
            t = st.but(tint=st.tint * k.u(.75, 1.2))
            k.loft([[(q * math.cos(a), q * math.sin(a), z) for q, a in ((R0, a0), (R0 + .003, (a0 + a1) / 2), (R0, a1), (R0 - .05, a1), (R0 - .05, a0))] for z in (z0, z0 + H)], t, sharp=40)
        for z in (.08, .3, .58, .92, 1.3):
            k.tube(circle(R0 + .008, 40, z0 + z), .008, Mat("rust", "#6a4a3a", .8, .4, wear=.2), 6, closed=True, up=(0, 0, 1))
        k.lathe(fillet([(R0 + .1, z0 + H), (R0 + .1, z0 + H + .02), (0, z0 + H + .48), (0, z0 + H + .46), (R0 + .08, z0 + H)], .002), Mat("wood_grey", "#6d6258", .98, wear=.2, dirt=.6), 28, sharp=30)
        for y in (-.45, 0, .45):
            k.box((0, y, .43), (1.6, .1, .14), st, .005, grain=0)
        for x in (-.55, .55):
            for y in (-.5, .5):
                k.box((x, y, .18), (.14, .14, .36), st, .005, grain=2)
        k.tube(fillet([(R0 - .1, 0, z0), (R0 - .1, 0, .2), (R0 + .4, .0, .2), (R0 + .4, 0, .0)], .06), .025, GALV, 10)
    elif k.n == 1:  # a steel cylinder on its side
        r, L = .42, 1.5
        m = Mat("paint", "#9aa09c", .5, wear=1, dirt=.7)
        with k.at(0, 0, .75, ry=90):
            k.lathe(fillet([(0, -L / 2 - .12), (r * .55, -L / 2 - .10), (r, -L / 2), (r, L / 2), (r * .55, L / 2 + .10), (0, L / 2 + .12)], .08, 5), m, 34)
        for x in (-.5, .5):
            k.box((x, 0, .19), (.1, .7, .38), Mat("concrete", "#a39d93", .95, dirt=.7), .008)
        k.tube(fillet([(.5, 0, .3), (.5, 0, .08), (1.1, 0, .08)], .05), .02, GALV, 9), k.tube([(-.3, 0, 1.15), (-.3, 0, 1.32)], .02, GALV, 9)
        k.lathe(fillet([(.05, 1.16), (.05, 1.2), (0, 1.2)], .004), m, 14, c=(.2, 0, 0))
    else:  # plastic, ribbed
        m = Mat("plastic", "#4f6a5a", .5, wear=.2, dirt=.6, fade=.5)
        r = .52
        P = [(0, .02), (r, .02), (r, .06)]
        for i in range(6):
            z = .12 + i * .2
            P += [(r, z), (r - .025, z + .03), (r - .025, z + .07), (r, z + .1)]
        P += [(r, 1.36), (r * .7, 1.52), (.22, 1.58), (.22, 1.64), (.24, 1.645), (.24, 1.68), (0, 1.7)]
        k.lathe(fillet(P, .012), m, 36)
        k.box((0, 0, .01), (1.2, 1.2, .03), Mat("wood_grey", "#7d6a55", .95, dirt=.7), .003)
        k.tube(fillet([(0, -r + .02, .16), (0, -r - .08, .16), (0, -r - .08, .02)], .03), .016, Mat("plastic", "#e6e4dc", .5, dirt=.4), 9)


@kind("roof_hatch", 3, R, "roof", scale=(1, 1))
def roof_hatch(k):
    if k.n < 2:
        W, D = (.8, 1.0) if k.n == 0 else (.95, .95)
        m = GALV if k.n == 0 else Mat("paint", "#8a8d86", .55, wear=.9, dirt=.7)
        k.box((0, 0, .15), (W, D, .3), m, .004, (2, 2, 1)), k.box((0, 0, .01), (W + .22, D + .22, .018), TAR, .005)
        k.loft([[(-a, -b, z), (a, -b, z), (a, b, z), (-a, b, z)] for a, b, z in ((W / 2 + .09, D / 2 + .09, .02), (W / 2 + .012, D / 2 + .012, .1), (W / 2 + .008, D / 2 + .008, .12))], LEAD, sharp=20)  # flashing
        for s in (-1, 1):
            for y in np.linspace(-D / 2 + .08, D / 2 - .08, 5):
                screw(k, (s * (W / 2 + .0085), y, .112), (s, 0, 0), .006)
        with k.at(0, D / 2 + .02, .315, rx=k.each([0, -62])):
            def cross(P):  # sheet folded crosswise, so that it doesn't drum: a very flat pyramid
                q = 1 - np.maximum(np.abs(P[:, 0]) / (W / 2 + .04), np.abs(P[:, 1] + D / 2 + .02) / (D / 2 + .04))
                P = P + vnoise3(P, .3, 4) * .003
                P[:, 2] += .022 * np.clip(q, 0, 1) * (P[:, 2] > .03)
                return P
            with k.warp(cross):
                k.box((0, -D / 2 - .02, .03), (W + .08, D + .08, .05), m, .008, (4, 4, 1), sharp=4)
                k.box((0, -D / 2 - .02, .003), (W + .094, D + .094, .012), m, .002)
            k.box((0, -D - .06, .02), (.14, .03, .02), m, .003)
        if k.n == 1:
            k.box((0, 0, .3005), (W - .09, D - .09, .003), DARK, 0), k.tube([(-W / 2 + .05, .1, .3), (-W / 2 + .03, .16, .78)], .009, GALV, 7)
            for s in (-1, 1):
                k.tube(fillet([(s * .2, -D / 2 + .1, .2), (s * .2, -D / 2 + .1, .62), (s * .2, -D / 2 - .12, .62)], .05), .016, Mat("paint", "#d8a81c", .5, wear=.8), 9)
        else:
            for s in (-1, 1):
                k.box((s * .22, D / 2 + .02, .3), (.09, .05, .05), m, .003)
            k.tube(circle(.03, 12, 0) @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]) + [0, -D / 2 - .05, .27], .005, GALV, 6, closed=True, up=(0, 1, 0))
    else:  # a doghouse with a door
        W, D, H = 1.1, 1.3, 2.05
        m = Mat("wood_grey", "#9a9488", .95, wear=.3, dirt=.6)
        with k.at(ry=90):
            k.prism([(0, -D / 2), (-H, -D / 2), (-H + .35, D / 2), (0, D / 2)], -W / 2, W / 2, Mat("concrete", "#c2b9a5", .95, wear=.3, dirt=.7, scale=1.5), .006)
        with k.at(0, 0, H - .16, rx=-math.degrees(math.atan2(.35, D))):
            k.box((0, 0, .0), (W + .16, D + .2, .04), TAR, .006)
        k.box((0, -D / 2 - .012, .95), (.8, .035, 1.84), Mat("paint", "#6f7f78", .5, wear=1, dirt=.7), .004, (2, 1, 5))
        for s in (-1, 1):
            k.box((s * .435, -D / 2 - .012, .97), (.07, .05, 1.92), Mat("wood_paint", "#d2cbb9", .6, wear=1, dirt=.6), .004)
        k.box((0, -D / 2 - .012, 1.965), (.98, .058, .08), Mat("wood_paint", "#d2cbb9", .6, wear=1, dirt=.6), .004)
        with k.at(.33, -D / 2 - .03, .95, rx=90):
            k.lathe(fillet([(.028, 0), (.028, .005), (.011, .008), (.011, .03), (.026, .038), (.026, .058), (0, .062)], .004), Mat("steel", "#a8823f", .35, wear=.5), 16)


@kind("exhaust_fan", 4, R | {"alley": 0}, "roof")
def exhaust_fan(k):
    m = [Mat("steel", "#b0b2b1", .45, wear=.2, dirt=.7), GALV, Mat("steel", "#a9a89c", .5, wear=.3, dirt=1), Mat("paint", "#a39d8a", .55, wear=.8, dirt=.8)][k.n]
    s = k.each([1, .75, 1.25, .9])
    k.box((0, 0, .1 * s), (.62 * s, .62 * s, .2 * s), GALV, .003), k.box((0, 0, .01), (.86 * s, .86 * s, .02), TAR, .005)
    if k.n != 3:  # mushroom
        k.lathe(fillet([(.24, .2), (.24, .3), (.44, .36), (.45, .42), (.40, .52), (.24, .58), (.2, .6), (.2, .74), (.16, .79), (0, .8)], [0, .01, .02, .02, .05, .02, .005, .02, .02, 0], 4) * s, m, 36)
        k.lathe(np.array([(.43, .358), (.25, .298)]) * s, DARK, 30)
        for i in range(8):
            a = i * TAU / 8
            k.box((.235 * s * math.cos(a), .235 * s * math.sin(a), .67 * s), (.012, .012, .13 * s), m, 0, detail=True)
        k.decal(f"maker_{k.each([5, 0, 2, 0])}", (0, -.2 * s, .67 * s), (0, -1, 0), w=.13 * s, reach=.05, rough=.5)
        if k.n == 2:  # greasy kitchen fan: a drip tray
            k.box((.47, -.2, .22), (.22, .22, .06), m, .004)
            for i in range(9):
                a = i * .7
                k.tube([(.45 * s * math.cos(a), .45 * s * math.sin(a), .41 * s), (.445 * s * math.cos(a), .445 * s * math.sin(a), (.41 - k.u(.03, .07)) * s)], [.008, .002], Mat("ceramic", "#2a1d10", .15, wear=0), 5, detail=True)
    else:  # hooded box
        with k.at(ry=90):
            k.prism([(-.2, -.28), (-.2, .28), (-.42, .28), (-.6, .1), (-.6, -.34), (-.42, -.42), (-.3, -.42)], -.28, .28, m, .006)
        k.box((0, -.35, .296), (.5, .13, .006), DARK, 0)
    k.tube(fillet([(.24 * s, .12, .5 * s), (.44 * s, .12, .5 * s), (.44 * s, .12, .03), (.9 * s, .12, .03)], .04), .0105, GALV, 8)


@kind("roof_duct", 3, R, "roof", scale=(1, 1))
def roof_duct(k):
    def seams(p, q, w, h, m, ax):
        n = max(1, int(np.linalg.norm(np.subtract(q, p)) / .55))
        for i in range(n + 1):
            c = np.asarray(p) + (np.asarray(q) - p) * i / n
            sz = (.03, w + .03, h + .03) if ax == 0 else (w + .03, .03, h + .03)
            k.box(c, sz, m, .002)
            if 0 < i < n + 1 and ax == 0 and i % 2 == k.n % 2:  # joint wrapped in foil tape, already lifting
                k.box(c + np.array([.034, 0, 0]), (.05, w + .004, h + .004), Mat("steel", "#c2c4c3", .35, wear=0, dirt=.35), 0, detail=True)
            for s in (-1, 1):
                for t in (-1, 1):
                    e = c + (np.array([.018, s * (w / 2 + .006), t * (h / 2 + .006)]) if ax == 0 else np.array([s * (w / 2 + .006), .018, t * (h / 2 + .006)]))
                    k.tube([e - (np.array([.04, 0, 0]) if ax == 0 else np.array([0, .04, 0])), e], .006, GALV, 6, detail=True)
        for i in range(n):  # every panel is folded crosswise
            a, b = np.asarray(p) + (np.asarray(q) - p) * i / n, np.asarray(p) + (np.asarray(q) - p) * (i + 1) / n
            m_, L = (a + b) / 2, np.linalg.norm(b - a) - .03
            u, v = (np.array([1., 0, 0]), np.array([0, 1., 0])) if ax == 0 else (np.array([0, 1., 0]), np.array([1., 0, 0]))
            for n_, t_, half in ((np.array([0, 0, 1.]), v, w), (v, np.array([0, 0, 1.]), h), (-v, np.array([0, 0, 1.]), h)):
                o = m_ + n_ * ((h if n_[2] else w) / 2 + .0004)
                P = [o - u * L / 2 - t_ * half / 2, o + u * L / 2 - t_ * half / 2, o + u * L / 2 + t_ * half / 2, o - u * L / 2 + t_ * half / 2, o + n_ * .014]
                F = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
                fl = np.cross(P[1] - P[0], P[4] - P[0]) @ n_ < 0
                k.add(P, [f[::-1] for f in F] if fl else F, m, sharp=3, solid=False, detail=True)
    w, h = k.each([(.42, .3), (.3, .3), (.55, .36)])
    z = .42
    m = GALV if k.n != 2 else Mat("paint", "#b9b6aa", .55, wear=.7, dirt=.7)
    sleeper = Mat("wood_grey", "#7d6a55", .95, dirt=.7)
    if k.n != 1:
        L = 2.6
        k.box((0, 0, z), (L, w, h), m, .003, (6, 2, 2)), seams((-L / 2, 0, z), (L / 2, 0, z), w, h, m, 0)
        k.box((L / 2 - w / 2, -w / 2 - .5, z), (w, 1.0, h), m, .003, (2, 3, 2)), seams((L / 2 - w / 2, -w / 2 - .02, z), (L / 2 - w / 2, -w / 2 - 1.0, z), w, h, m, 1)
        k.box((-L / 2 + w / 2, 0, z / 2), (w * .9, w * .9, z), m, .003), k.box((-L / 2 + w / 2, 0, .01), (w + .3, w + .3, .02), TAR, .005)
        for x in (-.3, .55):
            k.box((x, 0, .05), (.09, w + .2, .1), sleeper, .003), [k.box((x, s * (w / 2 + .03), .17), (.035, .035, .16), GALV, .002) for s in (-1, 1)], k.box((x, 0, z - h / 2 - .01), (.04, w + .1, .03), GALV, .002)
    else:  # round spiral duct
        r = .16
        k.tube(fillet([(-1.3, 0, 0), (-1.3, 0, z), (1.0, 0, z), (1.0, -.8, z), (1.0, -.8, z + .5)], .3, 7), r, m, 26)
        for x in np.arange(-.9, .7, .12):
            with k.at(x, 0, z, ry=90):
                k.lathe([(r, -.004), (r + .004, 0), (r, .004)], m, 26, detail=int(x * 100) % 24 == 0 and False)
        for x in (-.6, .4):
            k.box((x, 0, .04), (.09, .5, .08), sleeper, .003), [k.box((x, s * (r + .02), .22), (.035, .02, .36), GALV, .002) for s in (-1, 1)]
        flashing(k, r, -1.3, 0)
        k.lathe(fillet([(r * 1.5, z + .56), (0, z + .72), (0, z + .715), (r * 1.5 - .003, z + .557), (r * 1.5, z + .56)], .001), m, 24, c=(1.0, -.8, 0))
        for a in range(3):
            k.box((1.0 + r * math.cos(a * 2.1), -.8 + r * math.sin(a * 2.1), z + .53), (.014, .014, .08), GALV, 0)


@kind("roof_pipes", 3, R, "roof")
def roof_pipes(k):
    """gas and drain lines laid over the roof on blocks"""
    L = k.each([2.4, 1.8, 3.0])
    n = k.each([1, 3, 2])
    cols = [Mat("paint", "#d8a81c", .5, wear=.8, dirt=.6), Mat("rust", "#6a4a3a", .85, .4, wear=.2), GALV]
    for i in range(n):
        y = (i - (n - 1) / 2) * .11
        r = (.021, .027, .013)[(i + k.n) % 3]
        P = [(-L / 2, y, .1), (L * .2, y, .1), (L * .2, y + (.5 if k.n == 2 else 0) + .01, .1), (L / 2, y + (.5 if k.n == 2 else 0) + .01, .1)] if k.n == 2 else [(-L / 2, y, .1), (L / 2, y, .1), (L / 2, y, .5 + .1 * i)]
        k.tube(fillet([np.array(p, float) for p in P], .06), r, cols[(i + k.n) % 3], 10)
        for x in (-L * .3, L * .1):
            k.tube([(x - .03, y, .1), (x + .03, y, .1)], r + .005, cols[(i + k.n) % 3], 10)
    for x in (-L * .42, -L * .05, L * .16 if k.n == 2 else L * .36):
        with k.at(x, 0, 0, rz=k.u(-8, 8)):
            k.box((0, 0, .037), (.1, .16 + .11 * n, .072), Mat("wood_grey", "#8a7a66", .95, wear=.2, dirt=.7), .004, grain=1)
            for i in range(n):
                y = (i - (n - 1) / 2) * .11
                k.tube([(0, y - .035, .072), (0, y - .034, .115), (0, y, .132), (0, y + .034, .115), (0, y + .035, .072)], .002, GALV, 4, detail=True)
