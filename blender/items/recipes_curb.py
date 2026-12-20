"""At the kerb: mopeds and motorbikes, cargo bikes, cabinets, chargers, lockers, big planters, food carts."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise
from itemparts import blade, bush, soil, streaks, wheel
from recipes_street import bicycle

BLACK = Mat("plastic", "#1b1c1e", .5, wear=.3, dirt=.5)
RUB = Mat("rubber", "#1c1c1d", .85, wear=0, dirt=.6)
CHROME = Mat("steel", "#b4b6b8", .2, wear=.1, dirt=.35)
GALV = Mat("galv", "#a0a3a0", .5, wear=.15, dirt=.55)
STEEL = Mat("steel", "#97999a", .4, wear=.2, dirt=.5)
IRON = Mat("paint", "#26292a", .5, .3, wear=.6, dirt=.5)


def tyre(k, x, r, w, rim, spokes=0, y=0.0, disc=False, n=30):
    """motor wheel standing at x, axle along y"""
    with k.at(x, y, r, rx=90):
        a = np.linspace(-1.25, 1.25, 7)
        k.lathe([(r - w * 1.15, -w * .42)] + [(r - w * .5 + w * .5 * math.cos(t), w * .5 * math.sin(t)) for t in a] + [(r - w * 1.15, w * .42)], RUB, n)
        q = r - w * 1.05
        if spokes:
            k.lathe([(q - .012, -w * .3), (q + .004, -w * .42), (q + .004, w * .42), (q - .012, w * .3), (q - .012, -w * .3)], rim, n)
            for i in range(spokes):
                b = i * TAU / spokes
                s = 1 if i % 2 else -1
                k.tube([(.035 * math.cos(b + .5 * s), .035 * math.sin(b + .5 * s), s * .03), (q * math.cos(b), q * math.sin(b), 0)], .0016, CHROME, 3, caps=False, detail=True)
        else:
            k.lathe([(q + .004, -w * .42), (q - .012, -w * .40), (q - .02, -w * .1), (.05, -w * .05), (.05, w * .05), (q - .02, w * .1), (q - .012, w * .40), (q + .004, w * .42)], rim, n, sharp=30)
            for i in range(5):
                b = i * TAU / 5
                k.lathe([(.022, 0), (0, .001)], Mat("soil", "#141414", dirt=0, wear=0), 10, c=(q * .62 * math.cos(b), q * .62 * math.sin(b), w * .09), detail=True)
        k.lathe(fillet([(0, -.055), (.03, -.055), (.042, -.03), (.042, .03), (.03, .055), (0, .055)], .004), STEEL, 14)
        if disc:
            k.lathe([(r * .30, .046), (r * .52, .046), (r * .52, .050), (r * .30, .050)], CHROME, 22, detail=True)


def plate(k, p, n, rot=0):
    k.box(p, (.003, .178, .102) if abs(n[0]) > .5 else (.178, .003, .102), Mat("paint", "#e9e6da", .4, wear=.2, dirt=.4), .001)
    k.decal(f"mplate_{(k.n + len(k.name)) % 5}", np.asarray(p, float) + np.asarray(n, float) * .0015, n, reach=.004, wear=.1, dirt=.4)


@kind("moped", 5, {"sidewalk_shop": 2, "cafe": 2, "parking_lot": 2, "sidewalk_home": 1}, "bikes", scale=(1, 1), budget=8000)
def moped(k):
    """step-through scooters of the Italian kind, along x with the front at -x; one under a cover"""
    c = k.each(["#a9c9bd", "#b8352a", "#e6dfc8", "#26303a", "#7f8a90"])
    if k.n == 4:  # cover: a shell over seat, bar and wheels
        sd = 11
        m = Mat("canvas", c, .75, wear=0, dirt=.5, fade=.3)

        def top(x):
            return np.interp(x, [-.92, -.80, -.62, -.45, -.25, .05, .45, .70, .88], [.30, .72, 1.10, 1.06, .80, .80, .84, .74, .36])

        def fn(u, v):
            t = np.clip(v * 1.02, 0, 1)
            x = -.92 + 1.80 * u
            a = (t - .5) * 2  # -1 .. 1 across
            h = top(x)
            half = np.interp(x, [-.92, -.62, -.4, 0, .6, .88], [.12, .33, .30, .20, .23, .14])
            z = np.where(np.abs(a) < .28, h, h * (1 - ((np.abs(a) - .28) / .72)) + .03)
            f = .018 * np.sin(x * 17 + 2 * vnoise(np.column_stack([x, a, 0 * a]), .3, sd)) * np.clip(np.abs(a) * 1.6 - .5, 0, 1)
            y = np.sign(a) * (half * np.clip(np.abs(a) / .28, 0, 1) ** .8 + (.05 * np.clip(np.abs(a) - .28, 0, 1) + f))
            z = z - .02 * np.cos(x * 21) * (np.abs(a) < .28) + .012 * vnoise(np.column_stack([x * 2, a, 0 * a]), .15, sd)
            return np.column_stack([x, y, np.maximum(z, .02)])
        k.grid(fn, 40, 26, m, thick=.004, sharp=75)
        tyre(k, -.62, .21, .10, STEEL), tyre(k, .62, .21, .10, STEEL)
        # the cord through its hem, with a knot, and a strap under the belly
        k.tape([(-.22, y, .012 if abs(y) < .2 else z) for y, z in ((-.262, .34), (-.268, .20), (-.262, .07), (-.2, .012), (.2, .012), (.262, .07), (.268, .20), (.262, .34))], [(0, -1, 0)] * 3 + [(0, 0, -1)] * 2 + [(0, 1, 0)] * 3, .028, Mat("canvas", "#1d1e20", .9, wear=0, dirt=.4), conform=False)
        k.box((-.22, -.272, .24), (.045, .012, .055), BLACK, .004)
        return
    m = Mat("paint", c, .22, .15, wear=.5, dirt=.4)
    cream = Mat("plastic", "#d8d2c0", .4, wear=.2, dirt=.4)
    al = STEEL
    with k.at(0, 0, 0, rx=4 if k.n != 3 else 0):
        r = .215
        tyre(k, -.62, r, .095, al), tyre(k, .60, r, .095, al)
        # rear body: two cowls over the wheel, a hump
        n = 18
        t = np.linspace(0, 1, 11)
        a = np.linspace(0, TAU, n, endpoint=False)
        xs = .02 + .86 * t
        wy = np.interp(t, [0, .15, .4, .7, 1], [.115, .17, .205, .185, .06])
        zc = np.interp(t, [0, .4, 1], [.40, .43, .50])
        hz = np.interp(t, [0, .15, .4, .7, 1], [.15, .20, .235, .19, .06])
        k.loft([np.column_stack([np.full(n, x), np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .75 * w, z + np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75 * h]) for x, w, z, h in zip(xs, wy, zc, hz)], m, sharp=70)
        for s in (-1, 1):  # trim and grille on the cowls
            k.tube([(x, s * (np.interp(x, xs, wy) + .001), np.interp(x, xs, zc) - .02) for x in np.linspace(.14, .72, 9)], .006, CHROME, 5, detail=True)
            for i in range(5):
                k.box((.50 + i * .028, s * (np.interp(.50 + i * .028, xs, wy) - .004), .36), (.012, .02, .07), BLACK, .002, detail=True)
        # floor and tunnel
        k.prism(fillet(np.array([(-.40, -.17), (.10, -.19), (.10, .19), (-.40, .17)]), .05, 3, closed=True), .215, .255, m, .012), k.box((-.14, 0, .262), (.44, .26, .008), RUB, .003, (3, 2, 1))
        for y in (-.09, -.03, .03, .09):
            k.box((-.14, y, .2685), (.42, .012, .006), BLACK, .001, detail=True)
        # leg shield, curved round the steering head
        def shield(u, v):
            y = (u - .5) * 2
            hw = np.interp(v, [0, .2, .6, .9, 1], [.17, .20, .215, .18, .10])
            return np.column_stack([-.40 - .055 * v + .075 * y ** 2 - .05 * np.sin(v * math.pi) ** 2 * 0, y * hw, .23 + v * .56])
        k.grid(shield, 10, 9, m, thick=.014, sharp=70)
        k.tube([shield(np.array([u]), np.array([v]))[0] + [-.004, 0, 0] for u, v in [(0, 0), (0, .2), (0, .5), (0, .75), (0.02, .9), (.2, 1), (.5, 1), (.8, 1), (.98, .9), (1, .75), (1, .5), (1, .2), (1, 0)]], .009, CHROME, 6)
        k.loft([np.column_stack([[-.475 + .015 * i] * 10, wy_ * np.cos(np.linspace(0, TAU, 10, endpoint=False)), z + h * np.sin(np.linspace(0, TAU, 10, endpoint=False))]) for i, (wy_, z, h) in enumerate([(.02, .55, .16), (.055, .54, .20), (.06, .54, .21)])], m, sharp=70)  # horn cover
        # column and mudguard
        k.tube([(-.455, 0, .84), (-.52, 0, .55), (-.60, 0, .25)], .032, m, 12)
        for s in (-1, 1):
            k.tube([(-.56, s * .055, .40), (-.62, s * .062, r)], .014, al, 7)
        g = np.linspace(-.35, 2.15, 13)
        k.grid(lambda u, v: np.column_stack([-.62 + (r + .035 + .02 * np.cos((v - .5) * 3.0)) * np.cos(np.interp(u, np.linspace(0, 1, 13), g)) * 1.0, (v - .5) * .16, r + (r + .035 + .02 * np.cos((v - .5) * 3.0)) * np.sin(np.interp(u, np.linspace(0, 1, 13), g))]), 14, 6, m, thick=.005, sharp=70)
        # head: lamp, bar, clock
        k.loft([np.column_stack([np.full(14, x), w * np.cos(np.linspace(0, TAU, 14, endpoint=False)), .90 + h * np.sin(np.linspace(0, TAU, 14, endpoint=False))]) for x, w, h in ((-.585, .062, .062), (-.56, .078, .076), (-.50, .085, .075), (-.42, .07, .06), (-.38, .04, .035))], m, sharp=70)
        with k.at(-.585, 0, .90, ry=-90):
            k.lathe(fillet([(.066, -.004), (.070, .004), (.064, .010), (.058, .006)], .002), CHROME, 24), k.lathe([(.058, .006), (.04, .013), (0, .016)], Mat("ceramic", "#c9ccc6", .06, wear=0, dirt=.15), 22)
        for s in (-1, 1):
            k.tube([(-.46, s * .05, .91), (-.44, s * .20, .925), (-.41, s * .25, .92)], .014, CHROME if k.n != 3 else BLACK, 8), k.tube([(-.43, s * .225, .924), (-.36, s * .335, .915)], .018, RUB, 10)
            k.tube([(-.47, s * .20, .93), (-.45, s * .32, .92)], .005, CHROME, 5, detail=True)
            k.tube([(-.44, s * .17, .93), (-.42, s * .22, 1.05), (-.41, s * .26, 1.11)], .004, CHROME, 5)
            with k.at(-.405, s * .275, 1.14, ry=80):
                k.lathe(fillet([(0, -.012), (.03, -.012), (.052, 0), (.052, .008), (0, .008)], .004), BLACK, 18), k.lathe([(0, .0085), (.048, .0085)], Mat("steel", "#b9c4c9", .05, wear=0, dirt=.1), 18)
            k.box((-.50, s * .10, .84), (.03, .05, .035), Mat("ceramic", "#d8801e", .2, wear=0, dirt=.2), .008, detail=True)
        # seat
        seat = Mat("leather", k.each(["#6a4028", "#1b1b1c", "#6a4028", "#1b1b1c"]), .55, wear=.4, dirt=.3)
        k.pillow((.30, 0, .725), (.66, .27, .12), seat, .05, (12, 6, 2), .018), k.tube([(-.02, -.13, .70), (.62, -.125, .70)], .004, cream, 4, detail=True)
        # rear: lamp, plate, rack, stand, exhaust
        k.box((.875, 0, .56), (.04, .10, .06), Mat("ceramic", "#a3201a", .15, wear=0, dirt=.2), .014), plate(k, (.875, 0, .42), (1, 0, 0)), k.beam((.86, 0, .5), (.87, 0, .4), .06, .01, BLACK, (1, 0, 0), .002)
        if k.n in (0, 1, 2):
            for s in (-1, 1):
                k.tube(fillet([(.55, s * .11, .70), (.66, s * .11, .80), (.92, s * .11, .80), (.92, 0, .80)], .03), .007, CHROME, 6)
            for x in (.70, .77, .84):
                k.tube([(x, -.11, .80), (x, .11, .80)], .005, CHROME, 5)
        if k.n in (0, 1):  # a box or a bag on the back
            bx = Mat("plastic", "#1d1e20" if k.n else "#d8d2c0", .5, wear=.5, dirt=.5)
            k.box((.79, 0, .885), (.35, .35, .15), bx, .028, (2, 2, 2)), k.box((.79, 0, 1.035), (.365, .365, .14), bx, .04, (2, 2, 2)), k.box((.79, 0, .962), (.352, .352, .012), BLACK, .002), k.box((.602, 0, .965), (.016, .06, .05), STEEL, .004)
            k.box((.79, 0, .806), (.24, .20, .014), BLACK, .003), k.decal("stick_7", (.79, -.183, 1.04), (0, -1, 0), w=.09, rot=5, wear=.4)
        for s in (-1, 1):
            k.tube([(.10, s * .06, .24), (.13, s * .16, .01)], .011, al, 7)
        k.tube([(.30, -.12, .16), (.55, -.15, .15), (.80, -.15, .20)], [.02, .045, .040], STEEL, 12)
        k.box((.45, .10, .24), (.36, .09, .13), Mat("steel", "#8a8c8c", .5, dirt=.7), .03, (2, 1, 1))
        k.touch((-.14, 0, .27), .3, .7, dirt=True), k.touch((0, 0, 0), .4, .5, dirt=True)


@kind("motorbike", 4, {"sidewalk_shop": 1, "parking_lot": 3, "cafe": 1, "driveway": 1}, "bikes", scale=(1, 1), budget=8050)
def motorbike(k):
    """parked on their side stands: a scrambler, a big twin, a naked one, a dirty old one"""
    c = k.each(["#2f4f3a", "#17181a", "#b03020", "#6a5a48"])
    m = Mat("paint", c, .15 if k.n != 3 else .5, .2, wear=.4 + .5 * (k.n == 3), dirt=.35 + .4 * (k.n == 3))
    big = k.n == 1
    fr = Mat("paint", "#1b1c1e", .35, .3, wear=.4, dirt=.4)
    R, F = .315 if not big else .30, .325 if not big else .33
    xr, xf = .70 if not big else .78, -.70 if not big else -.84
    with k.at(0, 0, 0, rx=9):
        rim = CHROME if k.n in (0, 1, 3) else BLACK
        tyre(k, xf, F, .11, rim, 0 if k.n == 2 else 22, disc=True, n=32), tyre(k, xr, R, .15, rim, 0 if k.n == 2 else 22, disc=True, n=32)
        head = np.array([-.42, 0, .86]) if not big else np.array([-.46, 0, .84])
        ax = np.array([xf, 0, F])
        d = (ax - head) / np.linalg.norm(ax - head)
        for s in (-1, 1):  # fork
            y = np.array([0, s * .10, 0])
            k.tube([head - d * .06 + y, head + d * .34 + y], .021, CHROME, 9), k.tube([head + d * .30 + y, ax + y], .028, STEEL if k.n != 1 else BLACK, 10)
        for q in (-.03, .13):
            k.beam(head + d * q + [0, -.13, 0], head + d * q + [0, .13, 0], .07, .03, fr, (1, 0, .4), .006)
        # frame
        for s in (-1, 1):
            y = np.array([0, s * .06, 0])
            k.tube(fillet([tuple(head + d * .12), (-.33, s * .09, .32), (-.18, s * .12, .20), (.22, s * .12, .20), (.34, s * .11, .40), (.30, s * .10, .72), tuple(head + [.12, 0, 0])], .07, 3), .017, fr, 7)
            k.tube([(.30, s * .11, .70), (xr + .02, s * .13, .74 if not big else .68)], .014, fr, 7), k.tube([(.30, s * .12, .34), (xr, s * .13, R)], .024, fr, 8, flat=.6, up=(0, 1, 0))
            k.tube([(.42, s * .15, .68), (xr - .02, s * .15, R + .03)], .018, CHROME, 8)  # damper
            if k.lod == 0:
                P = [(.42 + (xr - .44) * t + .028 * math.cos(t * TAU * 6), s * .15 + .028 * math.sin(t * TAU * 6), .68 + (R + .03 - .68) * t) for t in np.linspace(.1, .75, 34)]
                k.tube(P, .005, BLACK, 4, simplify=False)
        # engine: case, fins
        en = Mat("steel", "#8b8d8e" if k.n != 1 else "#3a3b3d", .45, wear=.3, dirt=.6)
        k.box((.05, 0, .33), (.44, .26, .22), en, .05, (2, 2, 2))
        for s in (-1, 1):
            with k.at(.10, s * .13, .33, rx=-90 * s):
                k.lathe(fillet([(.105, 0), (.10, .03), (.07, .04), (0, .042)], .01), CHROME if k.n != 2 else BLACK, 22)
        cyl = [(-.10, -14), (.10, 24)] if big else [(-.06, -10)]
        for x, tilt in cyl:
            with k.at(x, 0, .42, ry=tilt):
                for i in range(9 if k.lod == 0 else 4):
                    q = i / 8 if k.lod == 0 else i / 3
                    k.box((0, 0, .03 + q * .20), (.17, .21 if not big else .17, .010), en, .003, detail=False)
                k.box((0, 0, .12), (.13, .16, .24), en.but(tint=en.tint * .5), .01), k.box((0, 0, .26), (.14, .18, .05), en, .012)
        # pipes
        ch = CHROME if k.n in (0, 1) else Mat("rust", "#6a4a38", .6, .7) if k.n == 3 else BLACK
        for i, s in enumerate((-1, 1) if not big else (-1,)):
            hi = k.n == 0 and s < 0
            P = [(-.12, s * .06, .56), (-.24, s * .10, .52), (-.26, s * .13, .34), (-.10, s * .16, .20), (.25, s * .17, .20)] if not hi else [(-.12, s * .06, .56), (-.22, s * .10, .52), (-.18, s * .16, .42), (.05, s * .19, .42), (.28, s * .20, .48)]
            k.tube(spline(P, 4), .019, ch, 8), k.tube([P[-1], (P[-1][0] + .06, P[-1][1], P[-1][2] + .01), (P[-1][0] + .50, P[-1][1] + s * .01, P[-1][2] + (.10 if not hi else .13)), (P[-1][0] + .55, P[-1][1] + s * .01, P[-1][2] + (.11 if not hi else .14))], [.02, .042, .042, .032], ch, 12)
        # tank
        t = np.linspace(0, 1, 11)
        a = np.linspace(0, TAU, 18, endpoint=False)
        x0, x1 = -.36, .14
        w = np.interp(t, [0, .12, .45, .8, 1], [.05, .125, .150, .10, .06])
        h = np.interp(t, [0, .12, .45, .8, 1], [.05, .11, .125, .09, .05])
        z = np.interp(t, [0, .4, 1], [.86, .86, .79])
        k.loft([np.column_stack([np.full(18, x0 + (x1 - x0) * q), ww * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8, zz + hh * np.sin(a) * np.where(np.sin(a) < 0, .6, 1)]) for q, ww, hh, zz in zip(t, w, h, z)], m, sharp=80)
        k.lathe(fillet([(.032, 0), (.032, .012), (0, .016)], .003), CHROME, 16, c=(-.17, 0, .982))
        for s in (-1, 1):
            k.decal(f"badge_{k.n % 3}", (-.12, s * .20, .875), (0, s, .12), w=.19, h=.055, reach=.10, wear=.1, dirt=.2, tint="#ffffff" if k.n != 3 else "#d9b56a")
        # seat
        st = Mat("leather", "#3a2519" if k.n == 0 else "#161617", .5, wear=.5, dirt=.3)
        k.pillow((.42, 0, .81 if not big else .74), (.62 if not big else .52, .26, .11), st, .045, (12, 6, 2), .014)
        # mudguards
        def guard(cx, r, a0, a1, wd_):
            k.grid(lambda u, v: np.column_stack([cx + (r + .010 * np.cos((v - .5) * 3)) * np.cos(np.radians(a0 + (a1 - a0) * u)), (v - .5) * wd_, (F if cx < 0 else R) + (r + .010 * np.cos((v - .5) * 3)) * np.sin(np.radians(a0 + (a1 - a0) * u))]), 12, 4, m, thick=.004, sharp=70)
        guard(xf, F + .03, 40, 165, .13), guard(xr, R + (.05 if not big else .04), 15 if big else 40, 135, .19)
        # bar, lamp, clocks
        B = head - d * .10
        hh = .16 if k.n == 0 else .22 if big else .08
        P = [B + [0, .04, 0], B + [.02, .10, hh * .8], B + [.05, .26, hh], B + [.14, .39, hh - .04]]
        for s in (-1, 1):
            k.tube(fillet([p * [1, s, 1] for p in P], .04), .012, CHROME if k.n != 2 else BLACK, 8), k.tube([(P[3] * .72 + P[2] * .28) * [1, s, 1], P[3] * [1, s, 1]], .018, RUB, 9)
            e = P[2] * [1, s, 1]
            k.tube([e, e + [.03, s * .03, .13]], .004, BLACK, 5)
            with k.at(*(e + [.03, s * .04, .16]), ry=80):
                k.lathe(fillet([(0, -.012), (.03, -.012), (.05, 0), (.05, .008), (0, .008)], .004), BLACK, 16), k.lathe([(0, .0085), (.046, .0085)], Mat("steel", "#b9c4c9", .05, wear=0, dirt=.1), 16)
            k.tube([e + [-.035, s * .02, 0], e + [.01, s * .13, -.03]], .005, CHROME, 5, detail=True)
        L = head + [-.14, 0, .0]
        with k.at(*L, ry=-90):
            k.lathe(fillet([(0, -.09), (.05, -.08), (.088, -.02), (.092, .015), (.082, .02), (.080, .01)], .008), CHROME if k.n in (0, 1) else BLACK, 24), k.lathe([(.082, .012), (.05, .024), (0, .028)], Mat("ceramic", "#c9ccc6", .06, wear=0, dirt=.2), 22)
        for y in ((-.05, .05) if k.n != 1 else (0,)):
            with k.at(*(head + [-.06, y, .12]), ry=-28):
                k.lathe(fillet([(0, -.03), (.03, -.03), (.036, .02), (.032, .022), (0, .018)], .003), BLACK, 16)
        # tail
        k.box((xr + (.22 if not big else .30), 0, .74 if not big else .60), (.06, .08, .06), Mat("ceramic", "#a3201a", .15, wear=0, dirt=.2), .014), plate(k, (xr + (.25 if not big else .33), 0, .62 if not big else .48), (1, 0, 0)), k.beam((xr + .16, 0, .74 if not big else .62), (xr + (.245 if not big else .32), 0, .60 if not big else .46), .05, .008, BLACK, (0, 1, 0), .002)
        k.tube([(-.02, -.12, .22), (-.03, -.27, -.035)], .012, fr, 7), k.box((-.03, -.275, -.035), (.06, .04, .008), fr, .002)
        for s in (-1, 1):
            k.tube([(.12, s * .12, .27), (.12, s * .24, .28)], .014, RUB, 8)
        if k.n == 3:  # saddle bags
            for s in (-1, 1):
                k.pillow((.68, s * .22, .56), (.36, .13, .30), Mat("canvas", "#4a4a3a", .95, wear=0, dirt=.7), .05, (6, 3, 4), .02)
        k.touch((.05, 0, .25), .4, .6, dirt=True)


@kind("cargo_bike", 4, {"sidewalk_shop": 3, "cafe": 2, "sidewalk_home": 2, "park": 1}, "bikes", scale=(1, 1), budget=8050)
def cargo_bike(k):
    """longtails with a child seat, bags or a crate, and a food courier's e-bike"""
    c = k.each(["#d9742a", "#3f6a7a", "#e4dfd0", "#1d1f22"])
    p = Mat("paint", c, .35, wear=.4, dirt=.4)
    al = Mat("steel", "#a9acad", .35, wear=.2, dirt=.4)
    with k.at(rx=2.5):
        bicycle(k, p, "flat", al if k.n != 3 else BLACK, .027, True, False, False, lamp=True)
        z = .73  # deck over the back wheel
        for s in (-1, 1):
            k.tube(fillet([(.16, s * .05, .60), (.30, s * .10, z), (1.00, s * .10, z), (1.00, s * .10, z - .02)], .04), .010, p, 7), k.tube([(.51, s * .075, .335), (.86, s * .10, z)], .008, p, 6), k.tube([(.51, s * .075, .335), (.46, s * .10, z)], .008, p, 6)
            k.box((.62, s * .19, .38), (.50, .10, .012), p, .002), k.tube([(.40, s * .10, z), (.38, s * .23, .385), (.86, s * .23, .385), (.90, s * .10, z)], .008, p, 6)
        k.box((.62, 0, z + .018), (.74, .20, .022), Mat("wood", "#a9794a", .6, wear=.3, dirt=.3), .006, (5, 1, 1), grain=0)
        k.box((-.06, -.0, .47), (.10, .085, .30), BLACK, .02) if k.n else None  # battery
        with k.at(.51, 0, .335, rx=90):
            k.lathe(fillet([(0, -.055), (.07, -.055), (.095, -.035), (.095, .035), (.07, .055), (0, .055)], .008), BLACK, 22)
        if k.n in (0, 2):  # child seats with a hoop
            st = Mat("plastic", "#2b2d30" if k.n == 0 else "#7a9a8a", .5, wear=.3, dirt=.3)
            for x in ((.46, .82) if k.n == 0 else (.66,)):
                k.box((x, 0, z + .06), (.26, .26, .06), st, .02, (2, 2, 1))
                with k.at(x + .13, 0, z + .24, ry=8):
                    k.box((0, 0, 0), (.035, .28, .38), st, .015, (1, 2, 2))
                for s in (-1, 1):
                    k.box((x + .01, s * .14, z + .14), (.22, .025, .14), st, .01)
                    k.tube([(x + .115, s * .05, z + .40), (x + .05, s * .05, z + .2), (x, 0, z + .10)], .008, Mat("canvas", "#c8a02a", .9), 4, flat=.2)
            k.tube(fillet([(.30, -.17, z + .02), (.28, -.18, z + .32), (.95, -.18, z + .32), (1.0, -.17, z + .02)], .06), .011, p, 7), k.tube(fillet([(.30, .17, z + .02), (.28, .18, z + .32), (.95, .18, z + .32), (1.0, .17, z + .02)], .06), .011, p, 7)
        elif k.n == 1:  # crate and panniers
            w = Mat("wood_grey", "#a48c68", .9, wear=.1, dirt=.4)
            for y in (-.17, .17):
                for q in range(3):
                    k.box((.70, y, z + .08 + q * .09), (.46, .012, .075), w.but(tint=w.tint * k.u(.8, 1.1)), .002, grain=0)
            for x in (.47, .93):
                for q in range(3):
                    k.box((x, 0, z + .08 + q * .09), (.012, .34, .075), w.but(tint=w.tint * k.u(.8, 1.1)), .002, grain=1)
            bush(k, (.70, 0, z + .26), .17, ["twig_broad_0", "twig_broad_1"], 26, .16, (1.1, .8, .7), "#a9c07a", -.2, .5, .2, .4, "#2c3420")
        else:  # courier's cube
            k.box((.62, 0, z + .26), (.44, .44, .44), Mat("canvas", "#2f8f7d", .6, wear=.2, dirt=.5, fade=.2), .02, (3, 3, 3))
            for s in (-1, 1):
                k.box((.62, s * .222, z + .26), (.44, .004, .03), Mat("plastic", "#d9e6d8", .2, wear=.2, dirt=.3), 0)
            with k.at(.62, -.2225, z + .36, rx=90):
                k.letters("DUMPLING DASH", "ArchivoBlack", .035, .0015, Mat("paint", "#f1eee4", .4), width=.38)
        if k.n in (1, 2):
            for s in (-1, 1):
                k.pillow((.64, s * .19, .56), (.40, .13, .28), Mat("canvas", "#3a3d38" if k.n == 1 else "#b8702a", .8, wear=0, dirt=.5), .04, (6, 3, 4), .015, .01)
        k.tube([(.1, -.05, .22), (.14, -.17, -.005)], .010, BLACK, 7), k.tube([(.1, .05, .22), (.14, .17, .012)], .010, BLACK, 7)


# ------------------------------------------------------------------ boxes
def stuck(k, spots, n):
    """what gets stuck on boxes in the street: stickers, flyers, tags"""
    for i in range(n):
        p, nrm = spots[i % len(spots)]
        p, nrm = np.asarray(p, float), np.asarray(nrm, float)
        s = np.cross((0, 0, 1), nrm)
        k.decal(f"stick_{k.r.integers(12)}", p + s * k.u(-.18, .18) + [0, 0, k.u(-.25, .3)], nrm, w=k.u(.05, .09), rot=k.u(-25, 25), wear=.5, dirt=.4)


@kind("utility_cabinet", 7, {"sidewalk_shop": 3, "sidewalk_home": 2, "bus_stop": 1}, "cabinet", scale=(1, 1), back=True)
def utility_cabinet(k):
    """cabinets of the traffic signals: bare, painted by a neighbour, tagged and painted over, taped up"""
    W, D, H = k.each([(.76, .44, 1.40), (.76, .44, 1.40), (1.12, .66, 1.52), (.61, .42, 1.22), (.76, .44, 1.40), (1.12, .66, 1.52), (.61, .42, 1.22)])
    c = k.each(["#b7b6ae", "#2f6a72", "#a9aaa2", "#8f927f", "#c8a64a", "#20303f", "#b4b0a2"])
    m = Mat("paint", c, .5, .25, wear=.4, dirt=.7, var=.05, fade=.15)
    k.box((0, 0, .06), (W + .16, D + .16, .12), Mat("concrete", "#9a968a", .95, wear=.2, dirt=.6), .012, (2, 2, 1))
    k.box((0, 0, .12 + H / 2), (W, D, H), m, .006, (4, 3, 6)), k.box((0, -.01, .12 + H + .012), (W + .04, D + .06, .03), m, .008, (3, 2, 1))
    k.box((0, -D / 2 - .010, .12 + H / 2), (W - .05, .02, H - .07), m, .005, (4, 1, 6))
    f = -D / 2 - .0205
    dark = Mat("soil", "#17181a", dirt=0, wear=0)
    for i in range(8):  # louvres low in the door and high in the sides
        k.box((0, f - .003, .24 + i * .022), (W * .5, .008, .012), m, .002, (3, 1, 1)), k.box((0, f - .0005, .234 + i * .022), (W * .5, .002, .006), dark, 0, detail=True)
    k.box((W / 2 - .085, f - .004, .12 + H * .52), (.05, .012, .12), Mat("steel", "#6f7172", .5, dirt=.5), .003), k.beam((W / 2 - .085, f - .02, .12 + H * .54), (W / 2 - .085, f - .02, .12 + H * .44), .02, .012, CHROME, (0, 1, 0), .003)
    for z in (.3, .12 + H - .2):
        k.tube([(-W / 2 + .012, f + .003, z - .05), (-W / 2 + .012, f + .003, z + .05)], .009, STEEL, 7)
    if k.n == 1:  # a neighbour's mural: hills in fog all round
        k.decal("art_0", (0, f - .0004, .12 + H * .60), (0, -1, 0), w=W - .07, h=H * .72, wear=.25, rough=.45, detail=False)
        for s in (-1, 1):
            k.decal("art_6", (s * W / 2, 0, .12 + H * .52), (s, 0, 0), w=D - .02, h=H * .9, wear=.25, rough=.45)
    elif k.n == 5:
        k.decal("art_5", (0, f - .0004, .12 + H * .60), (0, -1, 0), w=W - .07, h=H * .72, wear=.25, rough=.45)
        for s in (-1, 1):
            k.decal("art_5", (s * W / 2, 0, .12 + H * .52), (s, 0, 0), w=D - .02, h=H * .9, wear=.25, rough=.45)
    elif k.n == 4:
        k.decal("art_2", (0, f - .0004, .12 + H * .60), (0, -1, 0), w=W - .07, h=H * .70, wear=.25, rough=.45)
        for s in (-1, 1):
            k.decal("art_7", (s * W / 2, 0, .12 + H * .52), (s, 0, 0), w=D - .02, h=H * .85, wear=.25, rough=.45)
    elif k.n in (2, 6):  # patches of the wrong grey over old tags, and a new tag
        for i in range(3):
            k.decal(None, (k.u(-.2, .2), f - .0004, .12 + H * k.u(.35, .8)), (0, -1, 0), w=k.u(.3, .5), h=k.u(.2, .35), layer="paint", tint=lin(c) * k.pick([.72, .85, 1.2]), wear=.1, dirt=.5, rough=.6, rot=k.u(-4, 4))
        k.decal(f"spray_{(k.n // 2) % 5}", (0, f - .0009, .12 + H * .6), (0, -1, 0), w=W * .8, tint=k.pick("#1a1a1c #b8301f #2a4f9a"), wear=.2)
        k.decal("spray_3", (W / 2 + .0003, 0, .12 + H * .5), (1, 0, 0), w=D * .9, tint="#1a1a1c", wear=.2)
    stuck(k, [((-W * .15, f - .0008, .12 + H * .6), (0, -1, 0)), ((W / 2 + .0006, 0, .12 + H * .55), (1, 0, 0)), ((-W / 2 - .0006, 0, .12 + H * .6), (-1, 0, 0))], k.each([5, 2, 6, 9, 3, 2, 4]))
    if k.n in (0, 3):
        k.decal(f"flyer_{k.n}", (-.05, f - .0012, .12 + H * .72), (0, -1, 0), wear=.4, rot=k.u(-4, 4))
    if k.n == 6:
        k.decal("tape_caution_0", (0, f - .002, .12 + H * .3), (0, -1, 0), w=W, h=.07, rot=6)
    k.touch((0, -D / 2, .1), .6, .7, dirt=True)


@kind("transformer_box", 4, {"yard": 1, "parking_lot": 3, "sidewalk_home": 1, "tree_bed": 1, "alley": 2}, "cabinet", scale=(1, 1), back=True)
def transformer_box(k):
    """green boxes of the power company on a pad"""
    W, D, H = k.each([(1.1, 1.0, .95), (.9, .8, .72), (1.5, 1.3, 1.35), (1.1, 1.0, .95)])
    m = Mat("paint", k.each(["#4b5b42", "#55624a", "#4a5a46", "#6a6f5a"]), .55, .15, wear=.5, dirt=.8, var=.06, fade=.3)
    k.box((0, 0, .05), (W + .22, D + .22, .10), Mat("concrete", "#959185", .95, wear=.2, dirt=.7), .012, (3, 3, 1))
    with k.at(rz=0):
        out = [(-D / 2, .10), (D / 2, .10), (D / 2, .10 + H), (-D / 2 + .10, .10 + H), (-D / 2, .10 + H * .80)]
        with k.frame([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]):
            k.prism(out, -W / 2, W / 2, m, .008)
    for i in range(2):
        k.box(((i - .5) * W * .49, -D / 2 - .006, .10 + H * .40), (W * .47, .014, H * .74), m, .004, (2, 1, 2))
    k.box((0, -D / 2 - .016, .10 + H * .42), (.05, .02, .09), STEEL, .004), k.lathe(fillet([(0, 0), (.018, 0), (.018, .03), (0, .03)], .003), Mat("steel", "#b39a50", .4, wear=.3), 12, c=(0, -D / 2 - .035, .10 + H * .36))
    k.decal("caution_0", (-W * .25, -D / 2 - .0135, .10 + H * .58), (0, -1, 0), w=.22, wear=.3), k.decal("caution_1", (W * .25, -D / 2 - .0135, .10 + H * .58), (0, -1, 0), w=.18, wear=.3)
    if k.n == 3:
        k.decal("spray_2", (.1, -D / 2 - .0138, .10 + H * .42), (0, -1, 0), w=W * .8, tint="#d9d6cc", wear=.2)
    stuck(k, [((W / 2 + .0006, 0, .10 + H * .5), (1, 0, 0)), ((0, -D / 2 - .0138, .4), (0, -1, 0))], k.each([2, 0, 3, 5]))
    if k.lod == 0:
        for i in range(9):  # weeds round the pad
            a = k.u(0, TAU)
            blade(k, ((W / 2 + .12) * (1 if math.cos(a) > 0 else -1) if i % 2 else k.u(-.6, .6), (D / 2 + .12) * (1 if math.sin(a) > 0 else -1) if not i % 2 else k.u(-.5, .5), 0), k.u(0, 360), k.u(5, 40), k.u(.12, .3), .012, Mat("blade", "#8a9a4a", .7, wear=0, dirt=.2), droop=.4)


@kind("relay_box", 2, {"sidewalk_shop": 1, "sidewalk_home": 2}, "cabinet", scale=(1, 1), back=True)
def relay_box(k):
    """the olive storage boxes of the mail carriers, without a slot"""
    m = Mat("paint", ("#50593f", "#5a6148")[k.n], .5, .15, wear=.7, dirt=.6, fade=.3)
    W, D, H = .52, .46, 1.10
    a = np.linspace(0, math.pi, 13)
    P = [(-W / 2, .14), (W / 2, .14), (W / 2, H - .16)] + [(W / 2 * math.cos(t), H - .16 + .20 * math.sin(t)) for t in a[1:-1]] + [(-W / 2, H - .16)]
    with k.at(0, 0, 0, rx=90):
        k.prism(P, -D / 2, D / 2, m, .008, sharp=30)
    for x in (-W / 2 + .05, W / 2 - .05):
        for y in (-D / 2 + .05, D / 2 - .05):
            k.box((x, y, .07), (.06, .06, .15), m, .006), k.box((x, y, .006), (.09, .09, .012), m, .002)
    k.box((0, -D / 2 - .006, .56), (W - .08, .014, .70), m, .004, (2, 1, 3))
    k.box((W / 2 - .09, -D / 2 - .018, .58), (.035, .014, .10), STEEL, .004)
    for z in (.32, .82):
        k.tube([(-W / 2 + .045, -D / 2 - .012, z - .04), (-W / 2 + .045, -D / 2 - .012, z + .04)], .008, m, 7)
    if k.n:
        k.decal("spray_4", (0, -D / 2 - .0135, .6), (0, -1, 0), w=.42, tint="#e6e2d8", wear=.2)
    stuck(k, [((0, -D / 2 - .0137, .62), (0, -1, 0)), ((W / 2 + .0005, 0, .55), (1, 0, 0))], 3 + 3 * k.n)


@kind("ev_charger", 4, {"parking_lot": 5, "sidewalk_shop": 1}, "cabinet", scale=(1, 1), back=True)
def ev_charger(k):
    """charging posts with one or two cables, a lit strip, one out of order"""
    a, b = k.each([("#e6e6e0", "#2c8f6b"), ("#1f2326", "#3aa0d8"), ("#dfe2e4", "#e0742a"), ("#e6e6e0", "#2c8f6b")])
    m, dk = Mat("paint", a, .35, wear=.3, dirt=.5), Mat("plastic", "#1a1c1e", .4, wear=.3, dirt=.4)
    W, D, H = k.each([(.32, .20, 1.55), (.26, .26, 1.70), (.60, .42, 1.90), (.32, .20, 1.55)])
    k.box((0, 0, .03), (W + .12, D + .12, .06), Mat("concrete", "#99958a", .95, dirt=.6), .008), k.box((0, 0, .06 + H / 2), (W, D, H), m, .03, (3, 2, 5))
    f = -D / 2 - .001
    k.box((0, f, .06 + H - .30), (W - .06, .012, .36), dk, .006)
    sc = Mat("ceramic", lin("#9fd8e0") * .35, .08, wear=0, dirt=.1, glow=k.n != 3) if k.n != 3 else Mat("ceramic", "#0c0e10", .08, wear=0, dirt=.3)
    k.box((0, f - .007, .06 + H - .24), (W - .12, .003, .17), sc, .001), k.box((0, f - .007, .06 + H - .41), (.07, .004, .09), dk, .002)
    k.box((0, 0, .06 + H + .004), (W - .02, D - .02, .014), Mat("ceramic", lin(b) * .6, .2, wear=0, dirt=.1, glow=k.n != 3), .004)
    with k.at(0, f - .0005, .06 + H * .55, rx=90):
        k.letters(k.each(["OHM STREET", "HUMMING", "PLUGHOUSE", "OHM STREET"]), "Syne", .035 if k.n != 2 else .07, .002, Mat("paint", b, .3, wear=.2), width=W - .06)
    for s in ((-1, 1) if k.n != 3 else (1,)):  # holsters with plugs and cables
        x = s * (W / 2 + .03)
        k.box((x, -.03, .06 + H * .60), (.07, .12, .13), dk, .015), k.tube([(x, -.09, .06 + H * .64), (x, -.17, .06 + H * .60), (x, -.20, .06 + H * .53)], [.028, .026, .018], dk, 10)
        k.tube(spline([(x, -.20, .06 + H * .53), (x + s * .03, -.26, .55), (x + s * .05, -.22, .12), (x + s * .02, -.10, .10), (x + s * .02, -.02, .45), (s * W / 2, 0, .75)], 7), .013, Mat("rubber", "#17181a", .6, wear=0, dirt=.5), 8)
    if k.n == 3:
        k.box((-W / 2 - .02, -.03, .06 + H * .60), (.05, .10, .12), dk, .012), k.tube(spline([(-W / 2 - .02, -.09, 1.0), (-W / 2 - .03, -.13, .82), (-W / 2 - .02, -.12, .74)], 4), .012, RUB, 7)
        k.decal("note_4", (0, f - .010, .06 + H - .24), (0, -1, 0), w=.18, rot=-5)
    stuck(k, [((0, f - .0005, .7), (0, -1, 0))], k.each([1, 0, 2, 5]))


@kind("parcel_locker", 3, {"sidewalk_shop": 1, "grocery": 2, "parking_lot": 1, "bus_stop": 1}, "cabinet", scale=(1, 1), back=True)
def parcel_locker(k):
    """a wall of lockers with a screen in the middle"""
    a, b, name = k.each([("#e9b83a", "#22252a", "OTTER & SONS"), ("#2f4f8a", "#e9e6dc", "FETCH LOCKER"), ("#d8d6cc", "#c8452c", "PARCEL PERCH")])
    n = k.each([5, 4, 3])
    w, D, H = .42, .55, 1.95
    W = n * w
    m, m2 = Mat("paint", a, .4, .1, wear=.4, dirt=.5, fade=.15), Mat("paint", b, .4, .1, wear=.4, dirt=.5)
    k.box((0, 0, .05), (W + .02, D, .10), BLACK, .004), k.box((0, .01, .10 + H / 2), (W, D - .02, H), m2, .004, (5, 2, 4)), k.box((0, -.10, .10 + H + .05), (W + .06, D + .26, .10), m2, .01, (4, 1, 1))
    f = -D / 2
    mid = n // 2
    for i in range(n):
        x = (i - (n - 1) / 2) * w
        if i == mid:
            k.box((x, f - .004, .10 + H * .69), (w - .03, .02, .60), Mat("plastic", "#17191b", .3, wear=.1, dirt=.3), .006), k.box((x, f - .0155, .10 + H * .74), (.26, .002, .20), Mat("ceramic", lin("#a9d4dc") * .35, .08, wear=0, dirt=.2, glow=True), .001)
            k.box((x, f - .016, .10 + H * .60), (.09, .004, .06), STEEL, .001)
            hs = [(.10, .80)]
        else:
            r = [.30, .46, .30, .55, .32] if (i + k.n) % 2 else [.62, .28, .28, .45, .30]
            z, hs = .10, []
            for h in r:
                h = h * H / sum(r)
                hs.append((z, z + h))
                z += h
        for z0, z1 in hs:
            k.box((x, f - .002, (z0 + z1) / 2), (w - .012, .018, z1 - z0 - .012), m, .004)
            k.box((x + w * .38, f - .0125, (z0 + z1) / 2), (.018, .006, .035), BLACK, .001, detail=True)
    with k.at(0, f - .0305 - .10 + .00, .10 + H + .05, rx=90):
        k.letters(name, "ArchivoBlack", .055, .002, Mat("paint", a if k.n != 2 else "#f1eee4", .4), width=W * .8)
    k.box((0, f - .09, .10 + H - .004), (W * .9, .05, .008), Mat("ceramic", lin("#ffe9c0") * [.5, .45, .35], .2, wear=0, dirt=.2, glow=True), .001)
    stuck(k, [((-W * .3, f - .0117, 1.1), (0, -1, 0)), ((W * .3, f - .0117, .9), (0, -1, 0))], 3 + k.n)
    k.touch((0, f, .1), .8, .6, dirt=True)


@kind("donation_bin", 3, {"parking_lot": 4, "grocery": 1, "alley": 1}, "cabinet", scale=(1, 1), back=True)
def donation_bin(k):
    """clothes banks with a pull-down hopper"""
    c, name, sub = k.each([("#c23a2e", "GOOD COAT", "clothes · shoes · bags"), ("#2f6f8a", "SECOND SLEEVE", "wear it, share it"), ("#d9a62e", "SOCK UNION", "single socks welcome")])
    m = Mat("paint", c, .45, .1, wear=.34, dirt=.6, fade=.3)
    W, D, H = 1.15, 1.05, 1.85
    out = [(-D / 2, 0), (D / 2, 0), (D / 2, H), (-D / 2 + .22, H), (-D / 2, H - .42)]
    with k.frame([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]):
        k.prism([(x, z + .06) for x, z in out], -W / 2, W / 2, m, .01)
    for x in (-.4, .4):
        k.box((x, 0, .03), (.1, D - .1, .06), IRON, .004)
    with k.at(0, -D / 2 + .11, H - .15, rx=-27.6):  # hopper in the slope
        k.box((0, -.008, 0), (.76, .03, .40), m.but(tint=m.tint * .75), .008, (2, 1, 1)), k.tube([(-.2, -.02, -.10), (-.2, -.06, -.10), (.2, -.06, -.10), (.2, -.02, -.10)], .010, STEEL, 7)
    with k.at(0, -D / 2 - .0005, .06 + .98, rx=90):
        k.letters(name, "ArchivoBlack", .13, .0015, Mat("paint", "#f3efe4", .4, wear=.5), width=.96), k.letters(sub, "Inter", .045, .0015, Mat("paint", "#f3efe4", .4, wear=.5), y=-.15, width=.9)
    k.box((.40, -D / 2 - .01, .45), (.09, .02, .14), STEEL, .004)
    for s in (-1, 1):
        k.decal(f"spray_{(k.n + s) % 5}", (s * (W / 2 + .0004), 0, .9), (s, 0, 0), w=.8, tint="#1a1a1c", wear=.2)
    stuck(k, [((-.3, -D / 2 - .0005, .6), (0, -1, 0))], 4)
    # what did not fit
    for i in range(k.each([2, 0, 3])):
        with k.at(-.35 + i * .38, -D / 2 - .28, .15, rz=k.u(-30, 30)):
            k.pillow((0, 0, 0), (.42, .34, .30), Mat("film", k.pick("#1c1d1f #e6e4dc #1c1d1f"), .35, wear=0, dirt=.3, cut=False), .12, (9, 8, 4), .02, .035)


# ------------------------------------------------------------------ things to stand around
@kind("big_planter", 6, {"sidewalk_shop": 4, "office_lobby": 2, "restaurant": 2, "cafe": 1, "parking_lot": 1}, "planter", scale=(.95, 1.1), budget=8000)
def big_planter(k):
    """concrete bowls, square tubs, steel troughs for whole streets of shops, with their plants"""
    kind_ = k.each(["bowl", "square", "trough", "round", "square", "hex"])
    c = k.each(["#a8a498", "#8d8b84", "#6a4a36", "#b4afa2", "#3b3e40", "#a59c8a"])
    sd = k.seed % 997
    m = Mat("concrete" if k.n not in (2, 4) else "rust" if k.n == 2 else "paint", c, .95 if k.n not in (2, 4) else .7, wear=.25, dirt=.8, var=.1)
    st = streaks(c, .6, .45, .5, .08, sd) if k.n not in (2, 4) else None
    if kind_ in ("bowl", "round"):
        R, H = (.62, .48) if kind_ == "bowl" else (.42, .75)
        prof = [(0, 0), (R * .55, 0), (R * .62, .04), (R * .95, H * .72), (R, H - .06), (R, H), (R - .07, H), (R - .09, H - .10), (0, H - .10)] if kind_ == "bowl" else [(0, 0), (R * .80, 0), (R * .84, .02), (R, H - .05), (R, H), (R - .06, H), (R - .08, H - .09), (0, H - .09)]
        k.lathe(fillet(prof, .015), m, 40, tint=st), soil(k, H - .085, R - .085)
        rx = ry = R - .12
    else:
        if kind_ == "hex":
            R, H = .52, .62
            P = np.array([(R * math.cos(i * TAU / 6), R * math.sin(i * TAU / 6)) for i in range(6)])
            k.prism(P, 0, H, m, .015, holes=[P * .87], tint=st)
            rx = ry = R * .72
        else:
            W, D, H = (.72, .72, .70) if kind_ == "square" else (1.7, .48, .55)
            for s in (-1, 1):
                k.box((0, s * (D / 2 - .03), H / 2), (W, .06 if k.n != 2 else .012, H), m, .012 if k.n != 2 else .002, (5, 1, 4), tint=st), k.box((s * (W / 2 - .03), 0, H / 2), (.06 if k.n != 2 else .012, D - .02, H), m, .012 if k.n != 2 else .002, (1, 3, 4), tint=st)
            rx, ry = W / 2 - .10, D / 2 - .09
        k.box((0, 0, H - .13), (rx * 2 + .06, ry * 2 + .06, .06), Mat("soil", "#33261a", .95, wear=0, dirt=0, cut=False), .01, (6, 4, 1)) if kind_ != "hex" else soil(k, H - .10, R * .80)
    z = H - .07
    if k.n == 0:  # flax with a skirt of ivy
        for i in range(56 if k.lod == 0 else 22):
            a = i * 137.5
            blade(k, (.05 * math.cos(a), .05 * math.sin(a), z), a, k.u(4, 42), k.u(.6, 1.05), k.u(.028, .045), Mat("blade", k.pick("#6a3a3a #7a4440 #8a5a48"), .55, wear=0, dirt=.15, var=.1), droop=k.u(.1, .5), fold=.3)
        bush(k, (0, 0, z - .06), rx * 1.18, ["ivyleaf_0", "ivyleaf_1", "ivyleaf_2"], 120, .10, (1, 1, .28), "#8fa86a", -.6, .8, .5, .1, None, .5)
    elif k.n == 1:  # clipped ball
        def out(P):
            d = P - np.array([0, 0, z + .34])
            return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        k.tube([(0, 0, z - .05), (.01, 0, z + .2)], .02, Mat("wood_grey", "#6a5a48", .95, wear=0, dirt=.3), 8)
        with k.rounded(out, .7):
            bush(k, (0, 0, z + .34), .40, ["twig_box_0", "twig_box_1", "twig_box_2", "twig_box_3"], 560, .115, (1, 1, .95), "#a9c07a", -.95, .84, .1, .12, "#2c3a1c", .5, wide=1.5, nv=1)
    elif k.n in (2, 4):  # grasses or an olive tree
        if k.n == 2:
            for q in range(4):
                x = (q - 1.5) * .40
                for i in range(48 if k.lod == 0 else 14):
                    a = i * 137.5
                    blade(k, (x + .06 * math.cos(a), .05 * math.sin(a), z), a, k.u(5, 38), k.u(.45, .85), k.u(.006, .010) * (1 if k.lod == 0 else 2), Mat("blade", k.pick("#a8a56a #b8a878 #8f9a5a"), .7, wear=0, dirt=.1, var=.1), droop=k.u(.4, .9), nv=5)
        else:
            tr = Mat("wood_grey", "#8a7d6a", .95, wear=0, dirt=.3)
            k.tube(spline([(0, 0, z - .05), (.03, .02, z + .35), (-.02, .0, z + .75), (.02, -.02, z + 1.05)], 4), np.linspace(.035, .018, 13), tr, 8)
            for i in range(5):
                a = i * 2.4
                k.tube(spline([(0, 0, z + .75 + .05 * i), (.16 * math.cos(a), .16 * math.sin(a), z + 1.05 + .04 * i), (.30 * math.cos(a), .30 * math.sin(a), z + 1.2 + .05 * i)], 3), [.014] * 4 + [.007] * 3, tr, 5)
            bush(k, (0, 0, z + 1.30), .52, ["twig_olive_0", "twig_olive_1"], 170, .22, (1, 1, .85), "#a9b898", -.9, .35, .25, .3, None, .5)
    elif k.n == 3:  # flowers
        from itemparts import flower_ball
        bush(k, (0, 0, z + .16), .32, ["twig_broad_0", "twig_broad_1"], 80, .15, (1, 1, .75), "#9ab36a", -.6, .5, .25, .4, "#26321a")
        for i in range(17):
            a, q = i * 2.4, math.sqrt((i + .5) / 17) * .34
            flower_ball(k, (q * math.cos(a), q * math.sin(a), z + .40 - q * .5 + k.u(-.03, .03)), k.u(.045, .062), k.pick("#c83a4a #e07a8a #f0e6e0 #c83a4a"), 12, i % 4)
    else:  # succulents, one agave
        from itemparts import rosette
        rosette(k, (0, 0, z), .46, "#7f9a90", 26, .2, "#5a4a3a", 55)
        for i in range(9):
            a = i * TAU / 9
            rosette(k, (.36 * math.cos(a), .36 * math.sin(a), z - .02), k.u(.07, .11), k.pick("#8aa88a #a08a90 #9ab07a"), 14, .5, "#b8686a", 60)
    k.touch((0, -.4, .2), .5, .6), k.touch((0, 0, 0), .8, .7, dirt=True)


@kind("food_cart", 4, {"sidewalk_shop": 1, "park": 2, "waterfront": 3, "bus_stop": 1}, "stall", scale=(1, 1), budget=8050)
def food_cart(k):
    """hot dogs with bacon, cut fruit, coffee, ice cream: a cart with an umbrella"""
    c, u1, u2, name = k.each([("#c9ccce", "#c8402c", "#f0ece0", "BACON DOGS"), ("#e9e6dc", "#e0a92e", "#3f8a5a", "FRUTA FRIA"), ("#2f4a44", "#2f4a44", "#e9dfc8", "TINY COFFEE"), ("#f1d6d0", "#d8697f", "#f6f1e6", "ONE SCOOP")])
    st = Mat("steel", c, .28, wear=.2, dirt=.4) if k.n == 0 else Mat("paint", c, .35, .1, wear=.4, dirt=.4)
    W, D = 1.35, .68
    k.box((0, 0, .62), (W, D, .52), st, .012, (4, 2, 2)), k.box((0, 0, .895), (W + .06, D + .06, .03), Mat("steel", "#b9bcbe", .25, wear=.2, dirt=.4), .005, (4, 2, 1))
    for s in (-1, 1):
        wheel(k, (s * .38, -D / 2 - .035, .24), .24, RUB, STEEL, STEEL, 12, "y", .022), wheel(k, (s * .38, D / 2 + .035, .24), .24, RUB, STEEL, STEEL, 12, "y", .022)
    k.box((0, 0, .33), (W - .1, .5, .05), IRON, .004), k.tube(fillet([(W / 2, -.22, .80), (W / 2 + .22, -.22, .86), (W / 2 + .22, .22, .86), (W / 2, .22, .80)], .05), .014, STEEL, 8)
    with k.at(0, -D / 2 - .001, .66, rx=90):
        k.letters(name, k.each(["ArchivoBlack", "Shrikhand", "DMSerifDisplay", "Pacifico"]), .13, .002, Mat("paint", k.each(["#b8281c", "#c8452c", "#e6d3a4", "#a8324a"]), .35, wear=.3), width=1.1)
    # umbrella
    k.tube([(.0, .18, .9), (.0, .18, 2.35)], .018, STEEL, 9)
    n, R = 8, 1.05
    for i in range(n):
        a0, a1 = i * TAU / n, (i + 1) * TAU / n

        def pan(u, v, a0=a0, a1=a1):
            q = v
            p0, p1 = np.array([math.cos(a0), math.sin(a0)]), np.array([math.cos(a1), math.sin(a1)])
            xy = (p0[None] * (1 - u)[:, None] + p1[None] * u[:, None]) * (R * q)[:, None]
            return np.column_stack([xy[:, 0], .18 + xy[:, 1], 2.34 - .36 * q ** 1.6 - .03 * np.sin(u * math.pi) * q])
        k.grid(pan, 3, 6, Mat("canvas", u1 if i % 2 else u2, .85, wear=0, dirt=.3, fade=.3), thick=.003, sharp=80)
        k.grid(lambda u, v, a0=a0, a1=a1: pan(u, np.ones_like(u), a0, a1) + np.column_stack([0 * u, 0 * u, -.12 * v + .02 * np.abs(np.sin(u * math.pi * 2)) * v]), 6, 1, Mat("canvas", u1 if i % 2 else u2, .85, wear=0, dirt=.3, fade=.3), thick=.002)
        k.tube([(0, .18, 2.31), (R * .98 * math.cos(a0), .18 + R * .98 * math.sin(a0), 1.965)], .004, STEEL, 4, detail=True)
    # on the counter
    if k.n == 0:
        k.box((-.25, 0, .93), (.70, .48, .04), Mat("steel", "#5f6162", .4, wear=.2, dirt=.8), .006)
        for i in range(9):
            y = -.18 + i * .045
            k.tube([(-.50, y, .966), (-.36, y + .005, .968), (-.22, y, .966)], .013, Mat("plastic", lin(k.pick("#9a4a2c #a8553a #7a3a24")), .3, wear=0, dirt=.2), 7), k.tube([(-.49, y - .002, .972), (-.36, y + .012, .978), (-.23, y, .972)], .0125, Mat("plastic", "#c8806a", .35, wear=0, dirt=0), 5, flat=.35, detail=True)
        for i in range(22):  # onions
            k.tube([(k.u(-.12, .06), k.u(-.18, .18), .955), (k.u(-.12, .06), k.u(-.18, .18), .957)], .004, Mat("plastic", "#d8b878", .3, wear=0, dirt=0), 4, detail=True)
        for x, q in ((.28, "#b8281c"), (.36, "#e0b02e"), (.44, "#d9d0b8")):
            k.lathe(fillet([(0, .91), (.03, .91), (.03, 1.05), (.012, 1.08), (.006, 1.12), (0, 1.12)], .004), Mat("plastic", q, .3, wear=.1, dirt=.2), 14, c=(x, -.18, 0))
    elif k.n == 1:
        for x in (-.60, .60):
            for y in (-.28, .28):
                k.box((x, y, 1.12), (.025, .025, .45), STEEL, .002, grain=2)
        for y in (-.28, .28):
            k.box((0, y, 1.34), (1.22, .025, .025), STEEL, .002, grain=0)
        for i in range(13):
            x, y = -.5 + (i % 5) * .25, -.18 + (i // 5) * .18
            q = k.pick(["#d8402e", "#e8a42e", "#f0cf5a", "#9ab84a", "#e87a4a"])
            k.lathe([(.040, 0), (.052, .15), (.049, .15), (.038, .005), (0, .005)], Mat("film", "#dfe6e4", .1, wear=0, dirt=0), 12, c=(x, y, .91))
            for j in range(6 if k.lod == 0 else 2):
                with k.at(x + k.u(-.02, .02), y + k.u(-.02, .02), .99 + j * .018, k.u(-20, 20), k.u(-20, 20), k.u(0, 180)):
                    k.box((0, 0, .02), (.022, .022, .12), Mat("plastic", lin(q) * k.u(.85, 1.1), .3, wear=0, dirt=0), .004)
        for i in range(5):
            k.lathe([(0, -.055), (.045, -.035), (.058, 0), (.045, .035), (0, .052)], Mat("ceramic", k.pick("#e8a42e #d86a3a #5f8a3a"), .4, wear=0, dirt=.1), 12, c=(-.45 + i * .22, .10, 1.40))
    elif k.n == 2:
        k.box((-.30, .08, 1.08), (.55, .38, .32), CHROME, .03, (2, 1, 1)), k.box((-.30, -.12, 1.17), (.55, .10, .12), Mat("paint", "#26302e", .3), .015), k.box((-.30, -.10, .94), (.52, .16, .03), STEEL, .004)
        for x in (-.44, -.18):
            k.tube([(x, -.13, 1.10), (x, -.13, 1.06)], .028, CHROME, 12), k.tube([(x, -.14, 1.075), (x, -.30, 1.06)], .012, BLACK, 8)
        for i in range(7):
            k.lathe([(.030, 0), (.040, .10), (.038, .10), (.028, .005), (0, .005)], Mat("paper", "#e9e4d8", .6, wear=0, dirt=.1), 12, c=(.15 + .09 * (i % 4), .12 - .1 * (i // 4), .91))
        for i in range(3):
            k.decal(f"cbag_{i}", (.30 + .14 * i, -.10, 1.02), (0, -1, 0), flat=True)
            k.box((.30 + .14 * i, -.066, 1.015), (.13, .06, .21), Mat("paper", ["#e8dfcc", "#1d2024", "#c8452c"][i], .6, wear=.1), .01)
    else:
        for i in range(4):
            k.lathe(fillet([(0, 0), (.085, 0), (.085, .025), (.03, .03), (0, .045)], .004), CHROME, 18, c=(-.42 + i * .24, -.05, .91))
        for i in range(8):
            k.lathe([(0, 0), (.028, .12), (.026, .12), (0, .01)], Mat("cardboard", "#c08a4a", .8, wear=0, dirt=0), 10, c=(.42 + .03 * (i % 2), .15, .94 + i * .022))
        k.decal("mboard_3", (0, .30, 1.35), (0, -1, 0), w=.62, flat=True), k.box((0, .31, 1.35), (.64, .015, .42), IRON, .003)
        k.beam((-.25, .31, .90), (-.25, .31, 1.2), .02, .02, IRON), k.beam((.25, .31, .90), (.25, .31, 1.2), .02, .02, IRON)
    with k.at(.46, -.02 if k.n != 2 else .02, .91):  # napkins
        k.box((0, .16, .05), (.12, .09, .10), CHROME, .006), k.box((0, .113, .05), (.07, .004, .06), Mat("paper", "#efece4", .8, wear=0), .001)
    k.touch((0, -.35, .4), .8, .5, dirt=True)


@kind("valet_stand", 2, {"restaurant": 2}, "stall", scale=(1, 1))
def valet_stand(k):
    m = Mat("wood_finish" if k.n == 0 else "paint", "#4a2c1c" if k.n == 0 else "#1c2024", .4, wear=.3, dirt=.3)
    k.box((0, 0, .54), (.55, .42, 1.02), m, .008, (2, 2, 3)), k.box((0, 0, .02), (.60, .47, .04), m, .006), k.box((0, -.01, 1.07), (.62, .50, .035), m, .008)
    k.box((0, -.212, .60), (.42, .012, .66), m.but(tint=m.tint * 1.25), .006)
    with k.at(0, -.219, .68, rx=90):
        k.letters("VALET", "PlayfairDisplay", .085, .004, Mat("steel", "#c9a24a", .3, wear=.2), width=.38), k.letters("ask for Bo", "PlayfairDisplay", .03, .002, Mat("steel", "#c9a24a", .3), y=-.10, width=.3)
    k.tube([(0, .12, 1.08), (0, .12, 2.10)], .016, CHROME, 9)
    for i in range(8):
        a0 = i * TAU / 8
        k.grid(lambda u, v, a0=a0: np.column_stack([v * .85 * np.cos(a0 + u * TAU / 8) * np.cos((u - .5) * TAU / 8) ** -1 * math.cos(TAU / 16), .12 + v * .85 * np.sin(a0 + u * TAU / 8) * np.cos((u - .5) * TAU / 8) ** -1 * math.cos(TAU / 16), 2.12 - .30 * v ** 1.6]), 3, 5, Mat("canvas", "#1f3a30" if k.n == 0 else "#7a1f24", .85, wear=0, dirt=.2, fade=.2), thick=.003)
    for i in range(12):  # keys on hooks inside the open back
        x, z = -.2 + (i % 4) * .13, .92 - (i // 4) * .14
        k.box((x, .213, z), (.022, .006, .05), Mat("plastic", "#17181a", .4), .002, detail=True), k.box((x, .216, z - .05), (.03, .002, .045), Mat("paper", k.pick("#e0b02e #d8452e #e9e6dc"), .7), 0, detail=True)


@kind("bike_stand", 2, {"park": 1, "sidewalk_shop": 1, "parking_lot": 1}, "cabinet", scale=(1, 1))
def bike_stand(k):
    """a repair post with tools on wires and a pump"""
    m = Mat("paint", k.each(["#d8642a", "#2f7f8a"]), .4, .15, wear=.7, dirt=.5)
    k.box((0, 0, .01), (.30, .30, .02), m, .003), k.tube([(0, 0, .02), (0, 0, 1.40)], .06, m, 18), k.lathe(fillet([(.06, 1.40), (.045, 1.43), (0, 1.44)], .008), m, 18)
    for s in (-1, 1):
        k.tube(fillet([(s * .05, 0, 1.25), (s * .34, 0, 1.25), (s * .42, 0, 1.21)], .03), .02, m, 9), k.tube([(s * .20, 0, 1.25), (s * .38, 0, 1.23)], .026, RUB, 10)
    for i in range(7):
        a = -90 + (i - 3) * 17
        x, y = .066 * math.cos(math.radians(a)), .066 * math.sin(math.radians(a))
        k.tube(spline([(x, y, 1.05), (x * 1.5, y * 1.5, .80), (x * 1.3, y * 1.3, .68)], 4), .0022, STEEL, 4), k.tube([(x * 1.3, y * 1.3, .68), (x * 1.3, y * 1.3, .53)], .006 if i % 2 else .009, k.pick([CHROME, Mat("plastic", "#c8302a", .4), BLACK]), 6)
    k.tube([(.26, 0, .02), (.26, 0, .72)], .022, STEEL, 12), k.tube([(.26, 0, .72), (.26, 0, .82)], .008, CHROME, 7), k.tube([(.17, 0, .83), (.35, 0, .83)], .014, RUB, 9), k.box((.26, 0, .012), (.22, .14, .024), IRON, .004)
    k.tube(spline([(.26, -.03, .1), (.30, -.14, .25), (.20, -.10, .55), (.09, -.06, .60)], 5), .008, BLACK, 6), k.box((0, -.063, .32), (.094, .008, .145), Mat("paint", "#e9e6dc", .4), .001), k.decal("fixit", (0, -.067, .32), (0, -1, 0), reach=.004, wear=.2)


@kind("drinking_fountain", 3, {"park": 3, "playground": 3, "waterfront": 2}, "cabinet", scale=(1, 1), back=True)
def drinking_fountain(k):
    """concrete post, steel bubbler, a green cast one with a dog bowl"""
    if k.n == 0:
        m = Mat("concrete", "#a39e92", .9, wear=.2, dirt=.8, var=.1)
        k.box((0, .02, .45), (.34, .34, .90), m, .02, (3, 3, 4), tint=streaks("#a39e92", .9, .5, .5, .06, 3)), k.box((0, -.10, .92), (.40, .56, .10), m, .025, (3, 3, 1))
        k.lathe([(.14, .972), (.11, .974), (0, .974)], Mat("steel", "#8d9090", .3, wear=.2, dirt=.6), 22, c=(0, -.14, 0))
    elif k.n == 1:
        m = Mat("steel", "#a9acad", .32, wear=.2, dirt=.5)
        k.box((0, .10, .50), (.28, .10, 1.0), m, .01, (2, 1, 3)), k.lathe(fillet([(0, .82), (.08, .83), (.17, .90), (.18, .94), (.165, .94), (.14, .91), (0, .885)], .008), m, 26, c=(0, -.12, 0)), k.beam((0, .06, .85), (0, -.06, .84), .10, .06, m, (0, 0, 1), .01)
    else:
        m = Mat("paint", "#2c4a3a", .4, .2, wear=.7, dirt=.6)
        k.lathe(fillet([(0, 0), (.17, 0), (.17, .04), (.09, .10), (.07, .2), (.065, .65), (.09, .70), (.08, .74), (.18, .84), (.19, .90), (.17, .90), (.14, .86), (0, .85)], .01), m, 26)
        k.lathe(fillet([(0, .10), (.05, .10), (.14, .16), (.145, .19), (.13, .19), (.05, .13), (0, .13)], .008), m, 20, c=(.24, -.02, 0)), k.tube([(.05, 0, .16), (.17, -.01, .13)], .025, m, 8)
    z = (.974, .90, .86)[k.n]
    y = (-.14, -.12, 0)[k.n]
    k.tube(fillet([(0, y + .11, z), (0, y + .11, z + .06), (0, y + .06, z + .075)], .02), .010, CHROME, 8), k.lathe(fillet([(0, 0), (.016, 0), (.016, .012), (0, .014)], .002), CHROME, 12, c=(.08, y + .10, z + .002))
    k.lathe([(.02, 0), (0, .001)], Mat("soil", "#101010", dirt=0, wear=0), 10, c=(0, y, z + .0012), detail=True)
    k.touch((0, 0, 0), .4, .6, dirt=True)


@kind("bag_post", 3, {"park": 4, "sidewalk_home": 1, "waterfront": 2}, "cabinet", scale=(1, 1))
def bag_post(k):
    """bags for dogs on a post, with or without a bin"""
    p = Mat("paint", "#3a5a44", .45, .2, wear=.5, dirt=.5) if k.n != 1 else Mat("wood_grey", "#8d7c62", .9, wear=.1, dirt=.5)
    k.box((0, 0, .75), (.05, .05, 1.5) if k.n != 1 else (.09, .09, 1.5), p, .004, (1, 1, 4), grain=2)
    k.box((0, -.065, 1.25), (.17, .08, .30), Mat("paint", "#2f5a40", .4, wear=.4, dirt=.4), .012, (2, 1, 2)), k.box((0, -.107, 1.13), (.06, .004, .02), BLACK, .001)
    with k.at(0, -.1062, 1.32, rx=90):
        k.letters("BAGS", "ArchivoBlack", .03, .0012, Mat("paint", "#f1eee4", .4), width=.13), k.letters("for the dog", "Inter", .012, .001, Mat("paint", "#f1eee4", .4), y=-.035)
    k.grid(lambda u, v: np.column_stack([(u - .5) * .05, -.112 - .01 * np.sin(v * 3), 1.125 - v * .13]), 3, 5, Mat("film", "#4a8a5a", .3, wear=0, cut=True), thick=0)
    if k.n != 2:
        k.lathe(fillet([(0, .42), (.13, .42), (.15, .45), (.15, .86), (.16, .87), (.16, .90), (.13, .92), (0, .93)], .008), Mat("paint", "#2f5a40", .45, .2, wear=.5, dirt=.6), 22, c=(0, -.19, 0))
    k.box((0, -.03, 1.56), (.20, .006, .14), Mat("paint", "#e9e6dc", .4, wear=.3), .001), k.decal("wsign_2", (0, -.0334, 1.56), (0, -1, 0), w=.19, h=.13)
