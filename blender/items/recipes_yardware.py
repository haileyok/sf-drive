"""Things people keep in front and back gardens: benches, baths for birds, barrels, beds, grills, mowers, sale boards."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import bush, card, lump, screw, soil, streaks

G = {"front_yard": 2, "yard": 4}
IRON = Mat("paint", "#26292a", .5, .3, wear=.6, dirt=.5)
GALV = Mat("galv", "#a0a3a0", .5, wear=.15, dirt=.55)
STONE = Mat("concrete", "#a49f92", .95, wear=.2, dirt=.8, var=.12)


def moss(c, top, seed, amount=.6, green="#5b6636"):
    """stone that is green where water stands and black below its rims"""
    c, g = lin(c), lin(green)

    def fn(V):
        a = np.clip((vnoise(V, .07, seed, 3) - .48) * 5, 0, 1) * amount * np.clip(1.25 - V[:, 2] / top, .15, 1)
        b = np.clip((vnoise(V * [1, 1, .25], .05, seed + 5, 2) - .5) * 3, 0, 1) * .45
        return (c * (1 - a[:, None]) + g * a[:, None]) * (1 - b[:, None])
    return fn


@kind("birdbath", 4, {"front_yard": 2, "yard": 3, "park": 1}, "garden", scale=(.92, 1.08))
def birdbath(k):
    c = k.each(["#aaa598", "#8f8a80", "#b98f72", "#c4c1b4"])
    r, h = k.each([(.27, .74), (.31, .62), (.24, .80), (.28, .70)])
    m = Mat("concrete" if k.n != 2 else "terracotta", c, .95, wear=.25, dirt=.8, var=.1)
    f = moss(c, h, k.seed % 991, .7)
    with k.warp(lump(.004, .12, 3)):
        k.lathe(fillet([(0, 0), (.17, 0), (.17, .05), (.12, .07), (.085, .11), (.06, .2), (.055, h * .5), (.075, h * .56), (.055, h * .62), (.05, h - .16), (.08, h - .10), (.10, h - .085), (r * .8, h - .04), (r, h), (r + .012, h + .012), (r - .012, h + .016), (r * .72, h - .022), (r * .3, h - .045), (0, h - .048)],
                       [0, .01, .01, .015, .02, .03, .02, .01, .02, .02, .01, .01, .03, .006, .004, .004, .02, .02, 0]), m, 34, tint=f)
        if k.n in (0, 3):  # flutes
            for i in range(12):
                a = i * TAU / 12
                k.tube([(.062 * math.cos(a), .062 * math.sin(a), .19), (.056 * math.cos(a), .056 * math.sin(a), h * .5)], .010, m, 5, tint=f, detail=True)
    k.lathe([(0, 0), (r * .79, 0)], Mat("ceramic", "#3a4438", .04, wear=0, dirt=.15, var=.05, dust=.4), 28, c=(0, 0, h - .016))
    for i in range(5):  # leaves in the water
        a, q = k.u(0, TAU), k.u(0, r * .65)
        card(k, f"leaf_{k.r.integers(10)}", (q * math.cos(a), q * math.sin(a), h - .012), (k.u(-.1, .1), k.u(-.1, .1), 1), k.u(.04, .06), up=k.r.normal(0, 1, 3), cup=.12)


@kind("stone_lantern", 3, {"front_yard": 2, "yard": 2}, "garden", scale=(.85, 1.1))
def stone_lantern(k):
    """Japanese garden lanterns: tall, low with three legs, a pagoda"""
    c = k.each(["#8f8d83", "#a19c8e", "#7d7f78"])
    m, sd = Mat("concrete", c, .97, wear=.25, dirt=.8, var=.12), k.seed % 997
    f = moss(c, 1.0, sd, .85)
    with k.warp(lump(.005, .09, sd)):
        if k.n == 0:
            k.lathe(fillet([(0, 0), (.21, 0), (.21, .05), (.15, .09), (.085, .12), (.08, .33), (.095, .36), (.08, .39), (.075, .60), (.12, .64), (.19, .69), (.19, .73), (0, .73)], .012), m, 22, tint=f)
            z = .73
        elif k.n == 1:
            for i in range(3):
                a = i * TAU / 3 + .5
                k.tube(spline([(.27 * math.cos(a), .27 * math.sin(a), 0), (.25 * math.cos(a), .25 * math.sin(a), .12), (.12 * math.cos(a), .12 * math.sin(a), .24)], 4), [.04] * 4 + [.05] * 5, m, 8, tint=f)
            k.lathe(fillet([(0, .20), (.17, .22), (.19, .27), (0, .27)], .01), m, 20, tint=f)
            z = .27
        else:
            k.box((0, 0, .06), (.36, .36, .12), m, .015, (3, 3, 1), tint=f)
            z = .12
        for lv in range(1 if k.n < 2 else 4):
            s = 1 if k.n < 2 else 1 - lv * .16
            hh = .20 if k.n < 2 else .13
            n = 6 if k.n < 2 else 4
            R = .155 * s if n == 6 else .17 * s
            P = [(R * math.cos(i * TAU / n + TAU / 2 / n), R * math.sin(i * TAU / n + TAU / 2 / n)) for i in range(n)]
            for i in range(n):  # posts of the light box
                x, y = P[i]
                k.box((x * .86, y * .86, z + hh / 2), (.05 * s, .05 * s, hh), m, .006, tint=f)
            k.prism([(x * .72, y * .72) for x, y in P], z, z + hh, Mat("soil", "#15140f", dirt=0, wear=0, cut=False))
            z += hh
            e = 1.95 if k.n < 2 else 1.55
            for j, (q0, q1, z0, z1) in enumerate([(e, e, 0, .028), (e, .55, .028, .13 if k.n < 2 else .075)]):  # the roof, with raised corners
                ring = lambda q, zz, up: [(x * q * (1.0), y * q, z + zz + (up if q > 1 else 0)) for x, y in P]
                pts = []
                for q, zz in ((q0, z0), ((q0 + q1) / 2, (z0 * .62 + z1 * .38)), (q1, z1)):
                    rr = []
                    for i in range(n):
                        a, b = np.array(P[i]), np.array(P[(i + 1) % n])
                        for t in (0, .25, .5, .75):
                            p = (a + (b - a) * t) * q
                            rr.append((p[0], p[1], z + zz + .035 * s * (2 * abs(t - .5)) ** 2 * (q / e) ** 2))
                    pts.append(rr)
                k.loft(pts, m, tint=f, sharp=35)
            z += .125 if k.n < 2 else .07
        k.lathe(fillet([(.0, 0), (.055, 0), (.04, .03), (.055, .055), (.035, .10), (0, .135)], .008), m, 14, c=(0, 0, z), tint=f)


@kind("garden_bench", 4, {"front_yard": 2, "yard": 3, "stoop": 1, "park": 2}, "seating", scale=(.97, 1.04), budget=7500)
def garden_bench(k):
    """teak, cast iron ends, a plank on blocks, painted"""
    W = k.each([1.2, 1.25, 1.4, 1.1])
    c = k.each(["#a08c70", "#8a5a34", "#8d8272", "#4d7a86"])
    w = Mat("wood_grey" if k.n in (0, 2) else "wood_paint" if k.n == 3 else "wood", c, .85, wear=.4 if k.n == 3 else .15, dirt=.5, var=.1, fade=.2 if k.n == 3 else 0)
    v = lambda: w.but(tint=w.tint * k.u(.8, 1.12))
    if k.n == 2:
        for s in (-1, 1):
            for z in (.095, .29):
                k.box((s * .5, 0, z), (.19, .39, .19), Mat("concrete", "#99958a", .95, wear=.2, dirt=.6), .005)
        k.box((0, 0, .41), (W, .30, .05), v(), .004, (6, 2, 1), grain=0)
        k.box((0, .165, .41), (W, .02, .05), v(), .004, (6, 1, 1), grain=0) if k.lod == 0 else None
        return
    if k.n == 1:  # cast iron scrolls
        for s in (-1, 1):
            x = s * (W / 2 - .04)
            for P, r in (([(x, -.24, 0), (x, -.22, .12), (x, -.25, .3), (x, -.22, .43)], .014), ([(x, .24, 0), (x, .17, .15), (x, .18, .40), (x, .27, .62), (x, .31, .82)], .015), ([(x, -.24, .42), (x, 0, .40), (x, .19, .41)], .013), ([(x, -.26, .43), (x, -.30, .55), (x, -.22, .63), (x, 0, .62), (x, .24, .63)], .013), ([(x, -.22, .06), (x, -.05, .17), (x, .05, .10), (x, .0, .05), (x, -.04, .10), (x, .1, .24), (x, .18, .16)], .010)):
                k.tube(spline(P, 5), r, IRON, 7, flat=1.5, up=(1, 0, 0))
            for y in (-.24, .24):
                k.lathe(fillet([(0, 0), (.032, 0), (.03, .018), (0, .02)], .004), IRON, 10, c=(x, y, 0))
        for i in range(6):
            k.box((0, -.21 + i * .073, .425 + .010 * math.cos(i)), (W, .06, .024), v(), .004, (5, 1, 1), grain=0)
        for i in range(4):
            with k.at(0, .225 + i * .028, .53 + i * .083, rx=-18):
                k.box((0, 0, 0), (W, .02, .062), v(), .004, (5, 1, 1), grain=0)
        return
    for s in (-1, 1):
        x = s * (W / 2 - .035)
        k.box((x, -.24, .31), (.06, .06, .62), v(), .005, (1, 1, 3), grain=2), k.beam((x, .22, 0), (x, .30, .92), .06, .055, v(), (1, 0, 0), .005)
        k.box((x, .0, .63), (.075, .56, .026), v(), .008, (1, 3, 1), grain=1), k.box((x, 0, .36), (.035, .46, .06), v(), .003, grain=1), k.box((x, 0, .13), (.03, .46, .04), v(), .003, grain=1)
    for y in (-.235, .23):
        k.box((0, y, .365), (W - .1, .03, .07), v(), .003, (4, 1, 1), grain=0)
    for i in range(7):
        k.box((0, -.235 + i * .073, .418), (W - .05 if i else W - .13, .06, .022), v(), .004, (4, 1, 1), grain=0)
    k.box((0, .298, .90), (W - .09, .03, .075), v(), .005, (4, 1, 1), grain=0), k.box((0, .252, .50), (W - .09, .028, .05), v(), .003, (4, 1, 1), grain=0)
    for x in np.linspace(-W / 2 + .13, W / 2 - .13, 11 if k.n == 0 else 9):
        k.beam((x, .255, .50), (x, .294, .88), .04, .014, v(), (1, 0, 0), .002)
    k.touch((0, -.24, .43), .4, .7), k.touch((0, .27, .92), .4, .5)


@kind("adirondack", 5, {"yard": 4, "front_yard": 2, "stoop": 1, "roof": 1}, "seating", scale=(.95, 1.03), budget=6500)
def adirondack(k):
    c = k.each(["#ded9cc", "#b8402c", "#8a7c68", "#3d6f7a", "#d8a83c"])
    w = Mat("wood_grey" if k.n == 2 else "wood_paint", c, .7, wear=.55 if k.n != 2 else .15, dirt=.5, var=.06, fade=.25)
    v = lambda: w.but(tint=w.tint * k.u(.88, 1.08))
    for s in (-1, 1):
        x = s * .27
        k.box((x * 1.08, -.36, .27), (.028, .09, .54), v(), .003, (1, 1, 2), grain=2)
        k.beam((x, -.40, .32), (x, .46, .05), .10, .024, v(), (1, 0, 0), .003), k.beam((x * 1.06, .22, .02), (x * 1.06, .30, .56), .07, .022, v(), (1, 0, 0), .003)
        k.prism(fillet(np.array([(-.075, -.46), (.075, -.46), (.075, -.05), (.03, .34), (-.055, .34), (-.055, -.1)]) * [s, 1] + [s * .315, 0], .03, 3, closed=True), .54, .562, v(), .004, grain=1)
        k.beam((x * 1.12, -.36, .40), (x * 1.18, -.36, .54), .05, .02, v(), (0, 1, 0), .002)
    for i in range(7):  # seat, sloping back
        t = i / 6
        with k.at(0, -.40 + .50 * t, .355 - .165 * t + (.0 if i else -.01), rx=-18.5 if i else 20):
            k.box((0, 0, 0), (.58, .072, .02), v(), .003, (3, 1, 1), grain=0)
    n = 7
    for i in range(n):  # fan back
        t = (i - (n - 1) / 2) / ((n - 1) / 2)
        L = .84 - .17 * t * t
        a = np.array([t * .22, .115, .20])
        d = np.array([t * .09, .36, .93])
        d /= np.linalg.norm(d)
        k.beam(a, a + d * L, .082, .018, v(), (0, 1, 0), .006)
    for z, y, W in ((.40, .215, .56), (.84, .385, .56)):
        k.box((0, y + .012, z), (W, .022, .06), v(), .003, (3, 1, 1), grain=0)
    k.touch((.32, -.35, .56), .2, .8), k.touch((-.32, -.35, .56), .2, .8), k.touch((0, -.42, .35), .3, .7)


@kind("picket_fence", 5, {"yard_edge": 4}, "fence", scale=(1, 1), budget=5500)
def picket_fence(k):
    """2 m pieces that tile along x, 0.85 to 1.1 m: pickets, iron hoops, bamboo, split rail, woven willow"""
    L = 2.0
    if k.n in (0, 1):
        w = Mat("wood_paint", ("#e6e2d6", "#7f9a94")[k.n], .7, wear=.7, dirt=.6, var=.04, fade=.1)
        H = (.9, 1.05)[k.n]
        for x in (-L / 2 + .045, 0):
            k.box((x, .045, H / 2 + .02), (.09, .09, H + .1), w, .005, (1, 1, 4), grain=2)
            k.lathe(fillet([(.0, 0), (.055, 0), (.055, .015), (.02, .03), (.032, .05), (.025, .08), (0, .09)], .006), w, 12, c=(x, .045, H + .07))
        for z in (.2, H - .22):
            k.box((0, .005, z), (L - .001, .035, .085), w, .002, (6, 1, 1), grain=0)
        n = 16 if k.n == 0 else 20
        for i in range(n):
            x = -L / 2 + (i + .5) / n * L
            t = k.u(-1.0, 1.0)
            h = H - (.10 * math.sin((i + .5) / n * math.pi * 2) ** 2 if k.n else 0)
            b = L / n * .32
            with k.at(x, -.022, .05, ry=t * .8, rx=90):
                k.prism([(-b, 0), (b, 0), (b, h - .1 - b * 1.1), (0, h - .1), (-b, h - .1 - b * 1.1)], -.009, .009, w.but(tint=w.tint * k.u(.9, 1.05)), .0015, grain=1)
    elif k.n == 2:  # iron with spears
        m, H = Mat("paint", "#22282a", .45, .35, wear=.6, dirt=.5), 1.0
        for z in (.14, H - .16):
            k.box((0, 0, z), (L - .001, .012, .036), m, .001, grain=0)
        n = 16
        for i in range(n):
            x = -L / 2 + (i + .5) / n * L
            big = i % 8 == 0
            k.tube([(x, 0, 0 if big else .06), (x, 0, H - .06)], .013 if big else .0075, m, 6)
            k.lathe([(.004, 0), (.016, .012), (.012, .03), (.022, .055), (.008, .11), (0, .13)] if not big else fillet([(0, 0), (.02, 0), (.03, .03), (.02, .06), (0, .065)], .01), m, 7, c=(x, 0, H - .07), sy=.5 if not big else 1)
            if i % 2 and k.lod == 0:
                t = np.linspace(0, TAU, 13)[:-1]
                k.tube(np.column_stack([x + L / n / 2 + .053 * np.cos(t), 0 * t, H - .235 + .053 * np.sin(t)]), .0045, m, 4, closed=True, up=(0, 1, 0))
    elif k.n == 3:  # bamboo
        m = Mat("wood_finish", "#b3935a", .6, wear=.1, dirt=.4, var=.1)
        n = 44 if k.lod == 0 else 22
        for i in range(n):
            x = -L / 2 + (i + .5) / n * L
            r, h = L / n * k.u(.42, .5), 1.1 + k.u(-.03, .03)
            c = m.tint * k.u(.65, 1.15)
            k.tube([(x, 0, 0), (x + k.u(-.004, .004), 0, h * .5), (x, 0, h)], r, m, 7, tint=c, detail=False)
            for z in np.arange(k.u(.1, .35), h - .05, .33):
                k.tube([(x, 0, z - .004), (x, 0, z + .004)], r * 1.13, m, 6, tint=c * .7, detail=True)
        for z in (.25, .85):
            for y in (-.03, .03):
                k.tube([(-L / 2, y, z), (L / 2, y, z)], .012, m, 7, tint=m.tint * .7)
            for x in np.arange(-L / 2 + .1, L / 2, .2):
                k.tube([(x, -.043, z - .012), (x + .02, -.045, z + .014)], .004, Mat("canvas", "#1d1a16", .9), 4, detail=True), k.tube([(x + .02, -.043, z - .012), (x, -.045, z + .014)], .004, Mat("canvas", "#1d1a16", .9), 4, detail=True)
    else:  # woven willow
        m = Mat("wood_grey", "#6f5a42", .9, wear=.1, dirt=.4, var=.15)
        H = .8
        S = np.linspace(-L / 2 + L / 14, L / 2 - L / 14, 7)
        for x in S:
            k.tube([(x, 0, 0), (x + k.u(-.01, .01), 0, H + k.u(.02, .1))], .014, m, 7, tint=m.tint * k.u(.7, 1.0))
        n = 27 if k.lod == 0 else 11
        for j in range(n):
            z = .06 + (H - .08) * j / (n - 1)
            X = np.linspace(-L / 2, L / 2, 29 if k.lod == 0 else 15)
            y = .017 * np.cos((X + L / 2) / L * 7 * math.pi + math.pi / 2 * 0) * (1 if j % 2 else -1)
            k.tube(np.column_stack([X, y, z + .006 * np.sin(X * 5 + j * 2.3) * np.sin((X / L + .5) * math.pi)]), (H - .08) / (n - 1) * .48, m, 5, simplify=False, tint=m.tint * k.u(.65, 1.35))


@kind("rain_barrel", 3, {"yard": 4, "driveway": 1, "alley": 1}, "garden", scale=(.95, 1.04))
def rain_barrel(k):
    H, R = .92, .29
    if k.n == 1:  # oak
        m = Mat("wood_grey", "#7d654a", .9, wear=.15, dirt=.6, var=.1)
        n = 22
        for i in range(n):
            a = (i + .5) * TAU / n
            t0 = m.tint * k.u(.75, 1.2)
            k.grid(lambda u, v, a=a: np.column_stack([(R - .05 + .05 * np.sin(v * math.pi) - .0) * np.cos(a + (u - .5) * TAU / n * .985), (R - .05 + .05 * np.sin(v * math.pi)) * np.sin(a + (u - .5) * TAU / n * .985), v * H]), 1, 8, m, tint=t0, thick=.02 if k.lod == 0 else 0)
        for z in (.08, .28, H - .28, H - .08):
            r = R - .05 + .05 * math.sin(z / H * math.pi) + .007
            k.lathe([(r - .01, z - .02), (r + .004, z - .02), (r + .004, z + .02), (r - .01, z + .02)], Mat("rust", "#5a4a40", .7, .5), 28)
        k.lathe([(0, H - .05), (R - .06, H - .05)], Mat("ceramic", "#1b201c", .05, wear=0, dirt=.1), 24)
    else:
        c = k.each(["#2a4f6e", None, "#3c4a40"])
        m = Mat("plastic", c, .5, wear=.3, dirt=.6, fade=.4)
        k.lathe(fillet([(0, .02), (R - .03, 0), (R, .02), (R, .28), (R + .008, .30), (R, .32), (R, .60), (R + .008, .62), (R, .64), (R, H - .04), (R - .03, H), (R - .06, H), (R - .06, H - .015), (0, H - .015)], .01), m, 34)
        k.lathe([(0, 0), (.1, 0), (.1, .006), (0, .006)], Mat("film", "#3b3d3c", .8, cut=False), 20, c=(.05, 0, H - .015))
    k.tube([(0, -R + .02, .12), (0, -R - .05, .12)], .012, Mat("steel", "#b39a50", .4, wear=.3), 9), k.tube([(0, -R - .045, .12), (0, -R - .05, .085)], .010, Mat("steel", "#b39a50", .4), 8), k.box((0, -R - .03, .145), (.045, .012, .008), Mat("paint", "#c0402a", .4), .002)
    k.tube(spline([(R - .02, .05, H - .10), (R + .06, .05, H - .11), (R + .10, .06, H - .3), (R + .06, .02, .25), (R + .16, -.10, .03), (R + .42, -.16, .025)], 6), .018, Mat("plastic", "#3f6a48", .5, wear=0, dirt=.6), 8)  # overflow


@kind("raised_bed", 5, {"yard": 5, "front_yard": 1, "roof": 1}, "garden", scale=(.95, 1.05), budget=8000)
def raised_bed(k):
    """kitchen beds: lettuces, tomatoes on canes, beans, kale, one just dug"""
    W, D, H = k.each([(1.5, .8, .3), (1.2, .9, .42), (1.8, .75, .28), (1.2, .6, .5), (1.5, .8, .3)])
    if k.n == 1:
        m = Mat("galv", "#a3a6a3", .45, wear=.1, dirt=.5)
        for s in (-1, 1):
            for P in ([(x, s * D / 2) for x in np.linspace(-W / 2, W / 2, 25 if k.lod == 0 else 7)],):
                k.grid(lambda u, v, s=s: np.column_stack([(u - .5) * W, s * (D / 2 + .008 * np.sin(u * W / .07 * TAU / 2)), v * H]), 34, 1, m, thick=.002)
            k.grid(lambda u, v, s=s: np.column_stack([s * (W / 2 + .008 * np.sin(u * D / .07 * TAU / 2)), (u - .5) * D, v * H]), 26, 1, m, thick=.002)
            for t in (-1, 1):
                k.box((s * W / 2, t * D / 2, H / 2), (.05, .05, H + .02), Mat("wood", "#a8794c", .9, dirt=.5), .003, grain=2)
        for s in (-1, 1):
            k.box((0, s * D / 2, H + .01), (W + .09, .06, .02), Mat("wood", "#a8794c", .9, dirt=.5), .003, grain=0), k.box((s * W / 2, 0, H + .011), (.06, D, .02), Mat("wood", "#a8794c", .9, dirt=.5), .003, grain=1)
    else:
        m = Mat("wood" if k.n in (0, 4) else "wood_grey", k.each(["#a5774a", "#a5774a", "#8a7a64", "#94836a", "#96683f"]), .9, wear=.15, dirt=.7, var=.1)
        n = max(1, round(H / .145))
        for j in range(n):
            for s in (-1, 1):
                k.box((0, s * D / 2, (j + .5) * H / n), (W, .04, H / n - .003), m.but(tint=m.tint * k.u(.8, 1.12)), .003, (4, 1, 1), grain=0), k.box((s * (W / 2 + .02), 0, (j + .5) * H / n), (.04, D + .04, H / n - .003), m.but(tint=m.tint * k.u(.8, 1.12)), .003, (1, 3, 1), grain=1)
    z = H - .05
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .04), (v - .5) * (D - .04), z + .03 * vnoise(np.column_stack([u * W, v * D, 0 * u]), .12, 3, 3)]), 16, 9, Mat("soil", "#33261a", .95, wear=0, dirt=0, cut=False), uvfn=lambda u, v: (u * W, v * D))
    from itemparts import leaf
    rows = {0: "lettuce lettuce carrot", 1: "tomato tomato", 2: "kale lettuce kale", 3: "bean bean", 4: "sprout"}[k.n].split()
    for j, what in enumerate(rows):
        y = ((j + .5) / len(rows) - .5) * (D - .1)
        step = {"lettuce": .22, "carrot": .10, "tomato": .4, "kale": .34, "bean": .3, "sprout": .16}[what]
        for x in np.arange(-W / 2 + step * .6, W / 2 - step * .4, step):
            if k.chance(.08):
                continue
            x, yy = x + k.u(-.02, .02), y + k.u(-.02, .02)
            if what in ("lettuce", "kale"):
                n = (13 if what == "lettuce" else 11) if k.lod == 0 else 6
                c = lin(k.pick("#8fae52 #8fae52 #7a3f3c" if what == "lettuce" else "#4f6a54 #5f7a62"))
                for i in range(n):
                    a, q = i * 2.4, i / n
                    d = np.array([math.cos(a), math.sin(a), .25 + 1.3 * (1 - q)])
                    L = (.10 + .05 * q) * (1.5 if what == "kale" else 1)
                    b = np.array([x, yy, z + .02 + (.12 * (1 - q) if what == "kale" else 0)])
                    card(k, f"bigleaf_{(i + k.n) % 4}", b, np.array([-d[0], -d[1], .9]), L * 1.25, up=d, cup=.45, tint=c * k.u(.8, 1.3) * 1.5, stalk=True, n_=3)
            elif what == "carrot":
                for i in range(3 if k.lod == 0 else 1):
                    from itemparts import sprig
                    a = k.u(0, TAU)
                    sprig(k, f"fern_{i % 2}", (x, yy, z), (math.cos(a) * .4, math.sin(a) * .4, 1), k.u(.14, .22), droop=.25, tint="#b8d08a")
            elif what in ("tomato", "bean"):
                hh = .95 if what == "tomato" else 1.35
                k.tube([(x, yy, z - .05), (x * .97, yy, z + hh)], .008, Mat("wood", "#b99a62", .8), 6)
                bush(k, (x, yy, z + hh * .47), .17, ["twig_broad_0", "twig_broad_1"], 62, .16, (1, 1, 2.7), "#8fa860", -.95, .3, .35, .1, None, .5)
                for i in range(7 if what == "tomato" else 0):
                    a, zz = k.u(0, TAU), z + k.u(.2, .8)
                    k.lathe([(0, -.022), (.018, -.018), (.026, 0), (.02, .017), (.006, .02), (0, .017)], Mat("ceramic", k.pick("#c8321e #c8321e #d8702a #8a9a3a"), .25, wear=0, dirt=.05), 9, c=(x + .125 * math.cos(a), yy + .125 * math.sin(a), zz), detail=i > 3)
            else:
                for i in range(2):
                    card(k, f"leaf_{i}", (x + k.u(-.01, .01), yy, z + .035), (k.u(-.5, .5), k.u(-.5, .5), 1), .035, cup=-.2, tint="#9ac060")
    if k.n in (0, 4):  # seed packets on sticks
        for i, x in enumerate((-W / 2 + .1, W / 2 - .12)):
            k.box((x, -D / 2 + .09, z + .08), (.012, .004, .2), Mat("wood", "#cdb58a", .8), 0), k.decal(f"tag_{(i * 5 + k.n) % 14}", (x, -D / 2 + .085, z + .15), (0, -1, .2), w=.07, flat=True)


@kind("flamingo", 3, {"front_yard": 2, "yard": 2}, "garden", scale=(.95, 1.05))
def flamingo(k):
    """plastic flamingos on wire legs, one of them pale from the sun"""
    for i, (x, y, rz, down) in enumerate(k.each([[(0, 0, 10, False)], [(-.2, 0, -10, False), (.25, .15, 35, True)], [(0, 0, 60, True)]])):
        c = lin(k.each(["#e2607a", "#e88a92", "#d84a6a"])) * (1 if not i else 1.15)
        m = Mat("plastic", c, .4, wear=.05, dirt=.3, fade=.35 if k.n != 1 else .75)
        with k.at(x, y, 0, rz=rz, rx=k.u(-6, 6), ry=k.u(-5, 5)):
            for s in (-1, 1):
                k.tube([(.02, s * .03, 0), (.02, s * .025, .47)], .0035, Mat("rust", "#6b5a50", .6, .6), 5)
            n, a = 12, np.linspace(0, TAU, 16, endpoint=False)
            t = np.linspace(0, 1, n)
            w, h = np.interp(t, [0, .12, .4, .75, 1], [.004, .055, .078, .045, .004]), np.interp(t, [0, .12, .4, .75, 1], [.004, .065, .10, .05, .004])
            k.loft([np.column_stack([np.full(16, -.17 + .40 * q), ww * np.cos(a), .52 + .04 * q + hh * np.sin(a)]) for q, ww, hh in zip(t, w, h)], m, sharp=100)
            for s in (-1, 1):  # moulded wings
                k.grid(lambda u, v, s=s: np.column_stack([-.08 + .27 * u, s * (.080 * np.sin((1 - u * .75) * 1.6) + .004 + .008 * np.sin(v * 12)) * np.cos((v - .4) * 1.1), .54 + (v - .45) * .12 * (1 - .6 * u)]), 9, 6, m, thick=.004, tint=lambda u, v: c * (1 - .25 * (np.sin(v * 12) > .4)[:, None]))
            N = spline([(-.13, 0, .55), (-.24, 0, .62), (-.22, 0, .76), (-.12, 0, .86), (-.17, 0, .955), (-.25, 0, .94)] if not down else [(-.13, 0, .53), (-.27, 0, .55), (-.33, 0, .40), (-.28, 0, .25), (-.33, 0, .15), (-.39, 0, .10)], 6)
            r = np.interp(np.linspace(0, 1, len(N)), [0, .2, .75, .88, 1], [.045, .024, .017, .030, .022])
            k.tube(N, r, m, 11, sharp=100)
            e, d = N[-1], N[-1] - N[-3]
            d /= np.linalg.norm(d)
            q = np.array([d[2] * -.0, 0, -1.0])
            k.tube([e, e + d * .035 + [0, 0, -.012], e + d * .055 + [0, 0, -.045]], [.021, .016, .004], Mat("plastic", "#e8dcc0", .4, fade=.2), 9, sharp=100), k.tube([e + d * .045 + [0, 0, -.026], e + d * .056 + [0, 0, -.05]], [.0125, .002], Mat("plastic", "#1b1a1a", .4), 8)
            for s in (-1, 1):
                k.lathe([(0, 0), (.005, 0), (0, .003)], Mat("plastic", "#17181a", .3), 8, c=(e[0] + .02, s * .024, e[2] + .012), detail=True)


@kind("grill", 4, {"yard": 4, "driveway": 1, "roof": 1, "alley": 1}, "garden", scale=(.96, 1.04), budget=7000)
def grill(k):
    """a kettle, a gas one, a covered one, a small tub"""
    if k.n in (0, 3):
        s_ = 1 if k.n == 0 else .72
        R, z = .285 * s_, .62 if k.n == 0 else .40
        m = Mat("ceramic", k.each(["#17181a", "#17181a", "#17181a", "#8a2a22"]), .18, wear=.2, dirt=.5, dust=.5)
        th = np.linspace(0, math.pi / 2, 9)
        k.lathe([(R * math.sin(a), -R * .78 * math.cos(a)) for a in th] + [(R + .008, .004), (R - .006, .008)], m, 32, c=(0, 0, z))
        with k.at(0, 0, z + .012):
            k.lathe([(R + .006, 0), (R + .009, .008)] + [(R * math.cos(a), .010 + R * .62 * math.sin(a)) for a in th], m, 32)
            top = .010 + R * .62
            k.lathe(fillet([(.045, 0), (.05, .004), (.045, .008), (0, .008)], .002), ALU := Mat("steel", "#a9abab", .4, wear=.2, dirt=.5), 14, c=(.08, 0, top - .016))
            for s in (-1, 1):
                k.tube([(s * .055, 0, top - .012), (s * .055, 0, top + .03)], .004, ALU, 6)
            k.tube([(-.075, 0, top + .035), (.075, 0, top + .035)], .013, Mat("wood", "#3a2a1c", .5, wear=.4), 9)
        for i in range(3):
            a = i * TAU / 3 + .6
            k.tube([(R * .62 * math.cos(a), R * .62 * math.sin(a), z - R * .5), (R * 1.15 * math.cos(a), R * 1.15 * math.sin(a), .0 if i else .08)], .011 * s_, ALU, 8)
        a = .6
        with k.at(R * 1.15 * math.cos(a), R * 1.15 * math.sin(a), .085 * s_ + .01, rx=90, rz=0):
            k.lathe(fillet([(0, -.02), (.075 * s_, -.02), (.08 * s_, 0), (.075 * s_, .02), (0, .02)], .006), Mat("plastic", "#1b1c1d", .7, dirt=.6), 18)
        k.lathe([(0, 0), (.14 * s_, .0), (.15 * s_, .015)], ALU, 20, c=(0, 0, z - R * .95))
        k.touch((0, 0, z - .1), .4, .6, dirt=True)
        return
    W = 1.22
    if k.n == 2:  # under its cover
        m = Mat("canvas", "#26282b", .7, wear=0, dirt=.6, fade=.5)
        sd = 5

        def fn(u, v):
            a = u * TAU
            c, s = np.cos(a), np.sin(a)
            p = 9.0
            q = (np.abs(c) ** p + np.abs(s) ** p) ** (-1 / p)
            t = np.clip((v - .72) / .28, 0, 1)
            hw, hd = W / 2 * (1 - .52 * t ** 1.6), .30 * (1 - .35 * t ** 2)
            z = np.where(v < .72, .04 + v / .72 * .86, .90 + .24 * np.sin(t * math.pi / 2))
            f = 1 + (.035 * np.sin(a * 11 + 4 * vnoise(np.column_stack([c, s, v]), .5, sd)) + .02 * np.sin(a * 23 + 2)) * (1 - v) ** .7 + .02 * (vnoise(np.column_stack([c, s, v * 3]), .4, sd) - .5)
            k0 = np.where(v > .985, 0.0, 1)
            return np.column_stack([hw * q * c * f * k0, hd * q * s * f * k0, z + .012 * np.sin(a * 5) * (v < .02)])
        k.grid(fn, 60, 22, m, closed_u=True, solid=True, sharp=75)
        return
    st, bl = Mat("steel", "#a4a6a7", .35, wear=.2, dirt=.5), Mat("paint", "#1d1f21", .45, .2, wear=.4, dirt=.5)
    k.box((0, 0, .46), (.62, .50, .62), bl, .008, (2, 1, 2))
    for s in (-1, 1):
        k.box((s * .152, -.253, .46), (.295, .012, .58), bl, .006), k.tube([(s * .03, -.275, .52), (s * .03, -.275, .70)], .007, st, 7)
        k.box((s * .47, 0, .80), (.30, .44, .025), bl if s < 0 else st, .008, (2, 2, 1)), k.tube([(s * .33, 0, .72), (s * .56, 0, .785)], .010, bl, 6)
        with k.at(s * .26, 0, .075, ry=90):
            k.lathe(fillet([(0, -.02), (.07, -.02), (.075, 0), (.07, .02), (0, .02)], .006), Mat("plastic", "#1b1c1d", .7, dirt=.6), 16)
    k.box((0, 0, .81), (.66, .50, .10), bl, .008), k.box((0, -.258, .80), (.64, .02, .10), st, .004)
    for x in (-.22, -.07, .08, .23):
        with k.at(x, -.268, .80, rx=90):
            k.lathe(fillet([(.026, 0), (.026, .006), (.019, .01), (.017, .032), (0, .032)], .002), Mat("plastic", "#1a1a1b", .4, wear=.4), 14)
    a = np.linspace(0, math.pi, 13)
    P = [(-.245 * math.cos(t) * (1 if t > 1.2 else 1), .86 + .235 * math.sin(t) ** .8) for t in a]
    with k.at(0, 0, 0, rx=90, rz=90):
        k.prism(P, -.32, .32, Mat("steel", "#8d9091", .35, wear=.3, dirt=.6), .006, sharp=50)
    k.tube([(-.24, -.285, .95), (.24, -.285, .95)], .012, st, 9)
    for x in (-.2, .2):
        k.tube([(x, -.24, .95), (x, -.285, .95)], .007, st, 6)
    k.touch((0, -.27, .8), .3, .6), k.touch((0, 0, 1.0), .3, .5, dirt=True)


@kind("fire_pit", 3, {"yard": 4, "roof": 1}, "garden", scale=(.95, 1.06))
def fire_pit(k):
    ash = Mat("soil", "#6a655c", .95, wear=0, dirt=0, cut=False)
    if k.n == 0:  # stone ring
        for j in range(2):
            for i in range(11):
                a = (i + j * .5) * TAU / 11
                with k.at(.42 * math.cos(a), .42 * math.sin(a), .07 + j * .135, rz=math.degrees(a) + 90 + k.u(-3, 3)):
                    with k.warp(lump(.010, .07, i + j * 11)):
                        k.box((0, 0, 0), (.225, .16, .132), Mat("concrete", "#9a9182", .95, wear=.2, dirt=.6, var=.1).but(tint=lin("#9a9182") * k.u(.75, 1.15)), .014, (3, 2, 2))
        R, z = .35, .10
    else:
        m = Mat("rust", "#6a3f2a" if k.n == 1 else "#3a3432", .85, .4, wear=.2, dirt=.5)
        k.lathe(fillet([(0, .16), (.16, .17), (.36, .34), (.42, .36), (.42, .366), (.35, .355), (.15, .182), (0, .172)], .01), m, 34)
        for i in range(3):
            a = i * TAU / 3
            k.tube([(.2 * math.cos(a), .2 * math.sin(a), .22), (.30 * math.cos(a), .30 * math.sin(a), 0)], .012, m, 7)
        R, z = .26, .25
    k.grid(lambda u, v: np.column_stack([R * v * np.cos(u * TAU), R * v * np.sin(u * TAU), z + .03 * (1 - v ** 2) + .03 * vnoise(np.column_stack([v * np.cos(u * TAU), v * np.sin(u * TAU), 0 * u]), .2, 4, 2)]), 20, 5, ash, closed_u=True)
    for i in range(5):  # burnt logs
        a = k.u(0, 360)
        with k.at(k.u(-.05, .05), k.u(-.05, .05), z + .06 + i * .018, rz=a, ry=90 + k.u(-14, 14)):
            with k.warp(lump(.006, .04, i)):
                k.lathe([(0, -.17), (.032, -.165), (.036, 0), (.033, .165), (0, .17)], Mat("wood_grey", "#1b1816" if i < 3 else "#5a4a3a", .95, wear=.1, dirt=.1), 10)
    if k.n == 2:
        for q in range(4):
            k.tube([(.40 * math.cos(a) * math.cos(q * TAU / 8), .40 * math.cos(a) * math.sin(q * TAU / 8), .36 + .26 * math.sin(a)) for a in np.linspace(0, math.pi, 11)], .004, m, 4)
        for zz in (.12, .21):
            k.tube(circle(math.sqrt(max(0, .16 * (1 - (zz / .26) ** 2))), 26, .36 + zz), .003, m, 4, closed=True, up=(0, 0, 1))
    k.touch((0, 0, z + .1), .42, .7, dirt=True)


@kind("lawn_mower", 3, {"yard": 3, "driveway": 2, "front_yard": 1}, "garden", scale=(.97, 1.03), budget=7000)
def lawn_mower(k):
    """a reel mower, a petrol one, an electric one"""
    bar = Mat("paint", "#2a2c2e", .45, .3, wear=.5, dirt=.5)
    c = k.each(["#a8382a", "#b83a24", "#4a8a3c"])
    rub = Mat("rubber", "#1c1c1d", .85, dirt=.7)
    if k.n == 0:
        m = Mat("paint", c, .4, .1, wear=.7, dirt=.5)
        for s in (-1, 1):
            with k.at(s * .235, 0, .125, ry=90):
                k.lathe(fillet([(.095, -.02), (.125, -.02), (.125, .02), (.095, .02)], .004), rub, 24)
                k.lathe([(.09, -.015), (.097, -.015), (.097, .015), (.09, .015)], m, 24)
                for i in range(5):
                    k.beam((0, 0, 0), (.093 * math.cos(i * TAU / 5), .093 * math.sin(i * TAU / 5), 0), .018, .008, m, (0, 0, 1), .002)
                k.lathe(fillet([(0, -.025), (.022, -.025), (.022, .025), (0, .025)], .004), m, 12)
        for i in range(5):  # the reel
            k.grid(lambda u, v, i=i: np.column_stack([(u - .5) * .42, (.055 + .02 * v) * np.cos(i * TAU / 5 + u * 1.5), .125 + (.055 + .02 * v) * np.sin(i * TAU / 5 + u * 1.5)]), 10, 1, Mat("steel", "#8a8c8c", .4, wear=.3, dirt=.5), thick=.004)
        k.tube([(-.23, 0, .125), (.23, 0, .125)], .009, bar, 7), k.box((0, .07, .03), (.43, .05, .008), Mat("steel", "#8a8c8c", .4), .001), k.tube([(-.21, .15, .035), (.21, .15, .035)], .022, Mat("wood", "#9a7a50", .9), 10)
        k.tube([(-.17, .02, .14), (0, .42, .50)], .011, bar, 8), k.tube([(.17, .02, .14), (0, .42, .50)], .011, bar, 8), k.tube([(0, .42, .50), (0, .82, .98)], .014, Mat("wood", "#b08a58", .7, wear=.4), 9)
        k.tube(fillet([(-.20, .85, 1.03), (-.05, .82, .98), (.05, .82, .98), (.20, .85, 1.03)], .03), .013, Mat("wood", "#b08a58", .7, wear=.4), 9)
        return
    m = Mat("paint" if k.n == 1 else "plastic", c, .4, wear=.5, dirt=.6)
    out = fillet(np.array([(-.25, -.33), (.25, -.33), (.27, .22), (.15, .36), (-.15, .36), (-.27, .22)]), .09, 4, closed=True)
    k.loft([np.column_stack([out * s_, np.full(len(out), z)]) for s_, z in ((1.0, .07), (1.0, .17), (.96, .20), (.62, .215), (.55, .24))], m, sharp=35)
    k.loft([np.column_stack([out * s_, np.full(len(out), z)]) for s_, z in ((.97, .068), (.97, .069))], Mat("soil", "#1d1a14", cut=False))
    for s in (-1, 1):
        for y, r in ((-.27, .09), (.27, .115 if k.n == 1 else .10)):
            with k.at(s * .285, y, r, ry=90):
                k.lathe(fillet([(0, -.018), (r * .62, -.02), (r - .008, -.022), (r, -.015), (r, .015), (r - .008, .022), (r * .62, .02), (0, .018)], .004), rub, 20), k.lathe(fillet([(0, -.024), (r * .6, -.022), (r * .6, .022), (0, .024)], .004), Mat("plastic", "#d5d3ca", .5, wear=.2, dirt=.7), 16)
        P = spline([(s * .235, .30, .16), (s * .24, .62, .52), (s * .24, .98, .98)], 4)
        k.tube(np.vstack([P, [(s * .22, 1.0, 1.0)]]), .011, bar, 8)
    k.tube([(-.23, .995, .995), (.23, .995, .995)], .016, Mat("foam", "#1c1d1e", .9), 10), k.tube([(-.22, .955, .97), (.22, .955, .97)], .005, bar, 6), k.tube([(-.235, .62, .52), (.235, .62, .52)], .008, bar, 7)
    if k.n == 1:
        dk = Mat("paint", "#1f2022", .4, .3, wear=.4, dirt=.6)
        k.lathe(fillet([(0, .24), (.105, .24), (.115, .26), (.115, .33), (.09, .36), (.03, .365), (0, .365)], .008), dk, 24), k.box((-.10, -.08, .30), (.12, .14, .09), Mat("steel", "#8f9292", .5, dirt=.7), .008)
        for i in range(6):
            k.box((-.10, -.085, .264 + i * .015), (.135, .15, .003), Mat("steel", "#8f9292", .5, dirt=.7), 0, detail=True)
        k.box((.10, .05, .30), (.10, .12, .08), Mat("plastic", "#2a2b2d", .5), .012), k.lathe(fillet([(0, 0), (.025, 0), (.025, .015), (0, .018)], .003), Mat("plastic", "#c8a02a", .5), 10, c=(.10, .05, .34))
        k.tube(spline([(0, .1, .36), (.05, .4, .45), (.2, .8, .85)], 6), .002, BL := Mat("canvas", "#1a1a1a", .9), 4)
    else:
        k.box((0, -.02, .29), (.24, .32, .11), Mat("plastic", "#1f2123", .5, wear=.3, dirt=.5), .03, (2, 2, 1)), k.decal("maker_3", (0, -.1816, .29), (0, -1, 0), w=.12)
    # grass bag
    b = Mat("canvas", "#2b2d2f", .9, wear=0, dirt=.6)
    k.pillow((0, .52, .30), (.40, .38, .30), b, .08, (8, 8, 4), .03, .01)
    k.touch((0, 0, .1), .5, .7, dirt=True)


@kind("realty_sign", 4, {"front_yard": 3, "stoop": 1}, "signs", scale=(.98, 1.02))
def realty_sign(k):
    """for sale: a white arm post, a steel frame, a board on stakes"""
    lab = f"realty_{k.n % 3}"
    w, h = LABELS[lab]["m"]
    if k.n in (0, 3):
        m = Mat("wood_paint", "#e9e6dc", .5, wear=.5, dirt=.5)
        k.box((-.38, 0, .92), (.09, .09, 1.84), m, .005, (1, 1, 5), grain=2), k.box((-.04, 0, 1.62), (.96, .07, .08), m, .004, (4, 1, 1), grain=0)
        k.lathe(fillet([(0, 0), (.065, 0), (.065, .02), (.03, .035), (.04, .06), (.02, .09), (0, .10)], .006), m, 14, c=(-.38, 0, 1.84))
        for x in (-.2, .28):
            k.tube([(x + .04, 0, 1.58), (x + .04, 0, 1.53)], .003, Mat("steel", "#8b8d8d", .4), 5)
        with k.at(.08, 0, 1.31, rx=k.u(-3, 3)):
            k.box((0, 0, 0), (w, .012, h), Mat("paint", "#e8e6df", .4, wear=.3, dirt=.3), .001)
            for s in (-1, 1):
                k.decal(lab, (0, s * .0064, 0), (0, s, 0), w=w - .002)
            if k.n == 3:
                k.box((0, 0, -h / 2 - .09), (w * .8, .008, .13), Mat("paint", "#c0392b", .4, wear=.3), .001), k.box((0, 0, -h / 2 - .012), (.3, .004, .03), Mat("steel", "#8b8d8d", .4), 0)
                with k.at(0, -.0045, -h / 2 - .09, rx=90):
                    k.letters("SALE PENDING", "Oswald", .06, .0012, Mat("paint", "#f1eee4", .4), width=w * .7)
    elif k.n == 1:
        m = Mat("paint", "#1f2123", .45, .3, wear=.5, dirt=.4)
        for s in (-1, 1):
            k.box((s * (w / 2 + .012), 0, .50), (.022, .022, 1.0), m, .002, grain=2)
        for z in (1.0, .98 - h - .03):
            k.box((0, 0, z), (w + .046, .022, .022), m, .002, grain=0)
        k.box((0, 0, .985 - h / 2 - .005), (w, .006, h), Mat("paint", "#e8e6df", .4, wear=.3), .001)
        for s in (-1, 1):
            k.decal(lab, (0, s * .0034, .985 - h / 2 - .005), (0, s, 0), w=w - .002)
    else:
        for s in (-1, 1):
            k.box((s * .2, .012, .48), (.04, .018, .96), Mat("wood", "#b8925c", .9, dirt=.5), .001, grain=2)
        k.box((0, 0, .74), (w, .005, h), Mat("plastic", "#ece9e0", .5, dirt=.3), .0008), k.decal(lab, (0, -.0028, .74), (0, -1, 0), w=w - .002)
        for s in (-1, 1):
            for z in (.62, .86):
                screw(k, (s * .2, -.003, z), (0, -1, 0), .005)


@kind("trellis", 3, {"wall_climb": 2}, "garden", scale=(.95, 1.05), budget=8000, mount=(0, 0))
def trellis(k):
    """a wooden trellis against the wall with something climbing it"""
    W, H = k.each([(.9, 1.8), (.7, 2.1), (1.2, 1.7)])
    m = Mat("wood_paint" if k.n == 1 else "wood_grey", k.each(["#8f7a5c", "#e4e0d4", "#8a8274"]), .8, wear=.5 if k.n == 1 else .1, dirt=.5)
    if k.n != 1:
        for x in np.linspace(-W / 2, W / 2, 6 if k.n == 0 else 8):
            k.box((x, -.035, .1 + H / 2), (.03, .012, H), m.but(tint=m.tint * k.u(.8, 1.1)), .001, grain=2)
        for z in np.linspace(.2, H, 9):
            k.box((0, -.022, z), (W + .06, .012, .03), m.but(tint=m.tint * k.u(.8, 1.1)), .001, grain=0)
    else:  # a fan
        for i in range(6):
            t = (i - 2.5) / 2.5
            k.beam((t * .08, -.03, .02), (t * W / 2, -.03, H - .12 * t * t), .026, .012, m, (0, 1, 0), .001)
        for z, q in ((.55, .30), (1.0, .52), (1.5, .74), (1.9, .92)):
            k.box((0, -.018, z), (W * q, .012, .026), m, .001, grain=0)
    lab, tint, fl = k.each([(["twig_vinca_0", "twig_vinca_1"], "#cfdcb4", None), (["twig_broad_0", "twig_broad_1"], "#a9bb84", "#c83a5a"), (["twig_citrus_0", "twig_citrus_1"], "#b9cc98", "#e9e4d8")])
    sd = k.seed % 991
    n = 330 if k.lod == 0 else 85
    from itemparts import flower_ball, sprig
    BARK = Mat("wood_grey", "#6d5a44", .95, wear=0, dirt=.3)
    for i in range(3):
        x = (i - 1) * W * .22
        k.tube(spline([(x * .4, -.05, 0), (x, -.05, H * .3), (x * 1.3 + .08, -.04, H * .6), (x * 1.6 - .05, -.05, H * .92)], 5), np.linspace(.014, .004, 16), BARK, 6)
    with k.rounded(lambda P: np.column_stack([P[:, 0] * .8, np.full(len(P), -1.0), .35 + 0 * P[:, 0]]), .55):
        for i in range(n):
            for _ in range(8):
                x, z = k.u(-W / 2 - .05, W / 2 + .05), k.u(.05, H + .1)
                if vnoise(np.array([[x, 0, z]]), .4, sd, 2)[0] + .22 * (z / H - .4) > (.5 if k.n else .46):
                    break
            y = -.05 - .07 * vnoise(np.array([[x, 3, z]]), .2, sd, 1)[0]
            d = np.array([k.u(-1, 1), -.45, k.u(-.6, .9)])
            sprig(k, lab[i % 2], (x, y, z), d, k.u(.10, .17) * (1 if k.lod == 0 else 1.8), (0, -1, .5) + k.r.normal(0, .35, 3), .25, .2, lin(tint) * k.u(.55, 1.15), 2)
    if fl:
        for i in range(24 if k.lod == 0 else 9):
            x, z = k.u(-W / 2, W / 2), k.u(.4, H + .05)
            for j in range(4 if k.n == 1 else 1):
                card(k, f"bloom_{(i + j) % 4}", (x + k.u(-.02, .02), -.15 - .012 * j, z + k.u(-.02, .02)), (k.u(-.5, .5), -1, k.u(-.2, .8)), k.u(.05, .085) * (1 if k.lod == 0 else 1.5), up=k.r.normal(0, 1, 3), cup=.4, tint=lin(fl) * k.u(.8, 1.2))


@kind("stepping_stones", 3, {"front_yard": 2, "yard": 3}, "garden", scale=(.95, 1.1))
def stepping_stones(k):
    """four or five flags in a row in the soil, 2 m along y"""
    n = k.each([4, 5, 5])
    for i in range(n):
        y = (i - (n - 1) / 2) * k.each([.52, .42, .45])
        c = lin(k.each(["#a29d90", "#8f8a7c", "#7f8486"])) * k.u(.82, 1.12)
        m = Mat("concrete", c, .95, wear=.2, dirt=.7, var=.14)
        with k.at(k.u(-.06, .06), y, 0, rz=k.u(-12, 12)):
            if k.n == 0:
                k.lathe(fillet([(0, -.02), (.2, -.02), (.2, .022), (.185, .03), (0, .03)], .008), m, 26)
            else:
                a = np.sort(k.r.uniform(0, 1, 7) * .11 + np.arange(7) / 7) * TAU
                P = np.column_stack([.23 * np.cos(a), .165 * np.sin(a)]) * k.r.uniform(.85, 1.1, (7, 1))
                with k.warp(lump(.006, .08, i)):
                    k.prism(fillet(P, .03, 3, closed=True), -.02, .032, m, .008)
    k.flat = True


@kind("garden_fountain", 3, {"yard": 2, "front_yard": 2, "restaurant": 1}, "garden", scale=(.95, 1.05), budget=7000)
def garden_fountain(k):
    """tiers of cast stone, a ball on gravel, a glazed jar that runs over"""
    c = k.each(["#a8a294", "#7f8280", "#3d6a74"])
    sd = k.seed % 991
    wat = Mat("ceramic", "#4a5650", .03, wear=0, dirt=.05, dust=.1)
    if k.n == 0:
        m, f = Mat("concrete", c, .95, wear=.25, dirt=.8, var=.1), moss(c, 1.1, sd, .8)
        k.lathe(fillet([(0, .0), (.42, 0), (.47, .06), (.48, .24), (.52, .27), (.52, .30), (.46, .30), (.44, .24), (0, .22)], .012), m, 40, tint=f)
        k.lathe([(0, 0), (.45, 0)], wat, 30, c=(0, 0, .265))
        for z, r in ((.72, .29), (1.08, .17)):
            k.lathe(fillet([(.05, z - .36), (.07, z - .30), (.05, z - .18), (.06, z - .09), (r * .75, z - .04), (r, z + .015), (r + .014, z + .022), (r - .012, z + .03), (r * .6, z - .012), (0, z - .02)], .012), m, 30, tint=f), k.lathe([(0, 0), (r * .93, 0)], wat, 24, c=(0, 0, z + .012))
            for i in range(8):  # drips
                a = i * TAU / 8 + .2
                k.tube([(r * 1.03 * math.cos(a), r * 1.03 * math.sin(a), z + .01), (r * 1.06 * math.cos(a), r * 1.06 * math.sin(a), z - .33)], [.0035, .0018], Mat("ceramic", "#cdd6d4", .03, wear=0, dirt=0), 4, detail=True)
        k.lathe(fillet([(.045, 1.07), (.03, 1.13), (.045, 1.17), (.055, 1.22), (.03, 1.27), (0, 1.31)], .008), m, 14, tint=f)
    else:
        for i in range(70 if k.lod == 0 else 16):  # gravel
            a, q = i * 2.4, .42 * math.sqrt((i + .5) / 70) if k.lod == 0 else .42 * math.sqrt((i + .5) / 16)
            with k.at(q * math.cos(a), q * math.sin(a), .02, rz=k.u(0, 360)):
                k.lathe([(0, -.014), (.022, -.008), (.026, .004), (.012, .014), (0, .015)], Mat("concrete", lin(k.pick("#a8a49a #7d7a74 #c4bdae #8f7f6c")) * k.u(.8, 1.1), .8, wear=.1, dirt=.4), 6, sy=.7)
        if k.n == 1:
            t = np.linspace(-math.pi / 2, math.pi / 2, 15)
            with k.warp(lump(.004, .1, sd)):
                k.lathe([(.25 * math.cos(a), .27 + .25 * math.sin(a)) for a in t], Mat("concrete", c, .25, wear=.1, dirt=.5, var=.12), 34, tint=moss(c, .5, sd, .7))
        else:
            k.lathe(fillet([(0, .02), (.13, .02), (.22, .24), (.24, .42), (.19, .60), (.13, .66), (.15, .70), (.13, .705), (.115, .67), (0, .665)], [0, .01, .08, .06, .04, .02, .005, .003, .01, 0]), Mat("ceramic", c, .12, wear=.1, dirt=.4, var=.1), 34, tint=streaks(c, .7, .5, .4, .09, sd, "#1a2c30"))
            k.lathe([(0, 0), (.125, 0)], wat, 20, c=(0, 0, .695))


@kind("compost_bin", 3, {"yard": 3, "alley": 1}, "garden", scale=(.96, 1.04))
def compost_bin(k):
    if k.n == 0:  # a tumbler
        m = Mat("plastic", "#26282a", .6, wear=.3, dirt=.6, fade=.4)
        with k.at(0, 0, .62, ry=90):
            k.prism(circle(.30, 8)[:, :2], -.38, .38, m, .015)
            for z in (-.38, .38):
                k.lathe([(.29, z - .012), (.315, z - .012), (.315, z + .012), (.29, z + .012)], m, 8, a0=0)
        k.box((0, -.281, .66), (.3, .02, .2), Mat("plastic", "#3f6a3a", .6, wear=.3, dirt=.5), .006)
        for s in (-1, 1):
            k.tube([(s * .43, -.26, 0), (s * .43, 0, .62), (s * .43, .26, 0)], .015, GALV, 8)
        k.tube([(-.43, 0, .62), (.43, 0, .62)], .015, GALV, 8)
        for y in (-.26, .26):
            k.tube([(-.43, y * .8, .12), (.43, y * .8, .12)], .010, GALV, 7)
    elif k.n == 1:  # black cone with a lid
        m = Mat("plastic", "#1f2321", .7, wear=.3, dirt=.7, fade=.5)
        k.lathe(fillet([(.36, 0), (.35, .1), (.24, .72), (.25, .74), (.25, .78), (.22, .82), (.06, .86), (.06, .89), (0, .89)], .01), m, 26)
        for i in range(14):
            a = i * TAU / 14
            k.beam((.352 * math.cos(a), .352 * math.sin(a), .1), (.262 * math.cos(a), .262 * math.sin(a), .62), .02, .012, m, (math.cos(a), math.sin(a), 0), .003, detail=True)
        k.box((0, -.345, .11), (.24, .03, .18), m, .008)
    else:  # pallets
        w = Mat("wood_grey", "#93836a", .95, wear=.1, dirt=.6, var=.1)
        for s, ax in ((-1, 0), (1, 0), (1, 1)):
            for z in np.linspace(.06, .92, 7):
                c = ((s * .5, 0, z), (.02, 1.0, .095)) if ax == 0 else ((0, s * .5, z), (1.0, .02, .095))
                k.box(*c, w.but(tint=w.tint * k.u(.75, 1.15)), .002, grain=1 - ax)
            for t in (-.46, 0, .46):
                k.box((s * .47, t, .48) if ax == 0 else (t, s * .47, .48), (.04, .04, .96), w, .002, grain=2)
        sd = 7
        k.grid(lambda u, v: np.column_stack([(u - .5) * .92, (v - .5) * .92, .12 + .42 * np.clip(v * 1.4, 0, 1) + .10 * vnoise(np.column_stack([u, v, 0 * u]), .25, sd, 3)]), 12, 12, Mat("soil", "#3d2c1c", .95, wear=0, dirt=0, cut=False))
        for i in range(40 if k.lod == 0 else 12):
            u, v = k.u(.05, .95), k.u(.1, .95)
            card(k, f"leaf_{k.r.integers(10)}", ((u - .5) * .9, (v - .5) * .9, .20 + .42 * min(1, v * 1.4) + .03), (k.u(-.5, .5), k.u(-.8, .2), 1), k.u(.06, .11), up=k.r.normal(0, 1, 3), cup=.3, tint=lin(k.pick("#ffffff #b98a55 #a7b070")))


@kind("bird_feeder", 3, {"yard": 3, "front_yard": 1}, "garden", scale=(.95, 1.05))
def bird_feeder(k):
    """on a hooked pole: a seed tube, a little house, a bowl"""
    H = 1.75
    k.tube(np.vstack([[(0, 0, 0), (0, 0, H)], spline([(0, 0, H + .02), (.06, 0, H + .14), (.18, 0, H + .15), (.24, 0, H + .04), (.22, 0, H + .01)], 4)]), .008, IRON, 7)
    k.tube([(-.09, 0, .08), (.09, 0, .08)], .006, IRON, 6), k.tube([(-.09, 0, .08), (-.09, 0, 0)], .006, IRON, 6), k.tube([(.09, 0, .08), (.09, 0, 0)], .006, IRON, 6)
    with k.at(.235, 0, H + .02):
        k.tube([(0, 0, 0), (0, 0, -.09)], .0015, GALV, 4)
        if k.n == 0:
            k.lathe(fillet([(0, -.11), (.05, -.12), (.05, -.10), (0, -.085)], .004), m := Mat("paint", "#3f6a3a", .4, .2, wear=.3), 16), k.lathe([(.032, -.42), (.032, -.12)], Mat("film", "#c9c4a8", .1, wear=0, dirt=.3), 16), k.lathe([(.029, -.41), (.029, -.20), (0, -.20)], Mat("soil", "#a58a58", .9, dirt=0, cut=False), 12)
            k.lathe(fillet([(0, -.45), (.09, -.45), (.095, -.435), (.05, -.425), (.034, -.42)], .004), m, 18)
            for i in range(4):
                a = i * TAU / 4
                k.tube([(.03 * math.cos(a), .03 * math.sin(a), -.38 + .1 * (i % 2)), (.08 * math.cos(a), .08 * math.sin(a), -.38 + .1 * (i % 2))], .003, m, 5)
        elif k.n == 1:
            w, r = Mat("wood_grey", "#9a8462", .9, wear=.1, dirt=.4), Mat("wood_paint", "#8a3a2c", .7, wear=.6, dirt=.4)
            k.box((0, 0, -.34), (.22, .22, .015), w, .002), k.box((0, 0, -.25), (.11, .12, .16), Mat("film", "#cfc9ae", .1, wear=0, dirt=.3), .001)
            for s in (-1, 1):
                k.box((s * .06, 0, -.25), (.012, .13, .17), w, .001, grain=2), k.beam((s * .005, 0, -.095), (s * .15, 0, -.20), .25, .012, r, (s * .6, 0, .8), .002)
        else:
            for i in range(3):
                a = i * TAU / 3
                k.tube([(0, 0, -.09), (.14 * math.cos(a), .14 * math.sin(a), -.36)], .0012, GALV, 3)
            k.lathe(fillet([(0, -.40), (.08, -.40), (.145, -.36), (.14, -.355), (.08, -.385), (0, -.388)], .01), Mat("ceramic", "#4a7a86", .15, wear=.1, dirt=.3), 24), k.lathe([(0, -.375), (.09, -.378)], Mat("soil", "#a58a58", .9, dirt=0, cut=False), 16)


@kind("hammock", 2, {"yard": 2, "roof": 1}, "seating", scale=(.96, 1.04), budget=6500)
def hammock(k):
    """on a wooden or steel stand"""
    L = 2.7
    m = Mat("wood", "#a5703c", .7, wear=.15, dirt=.4) if k.n == 0 else Mat("paint", "#26292b", .45, .3, wear=.5, dirt=.4)
    if k.n == 0:
        for s in (-1, 1):
            k.box((s * .75, 0, .05), (.09, 1.1, .09), m, .006, grain=1)
        P = spline([(-1.38, 0, 1.15), (-1.05, 0, .42), (-.5, 0, .13), (0, 0, .09), (.5, 0, .13), (1.05, 0, .42), (1.38, 0, 1.15)], 5)
        k.tube(P, .045, m, 10, flat=.75, up=(0, 1, 0))
    else:
        for s in (-1, 1):
            k.tube(fillet([(s * 1.36, 0, 1.12), (s * .95, 0, .05), (0, 0, .05)], .1, 4), .024, m, 10), k.tube([(s * .95, -.45, .03), (s * .95, .45, .03)], .02, m, 9)
    rope = Mat("canvas", "#d9d2bf", .9, wear=0, dirt=.3)
    c = [lin(x) for x in k.each(["#e2d6b8 #c0503a #e2d6b8 #3a6a7a", "#d9d4c6 #8a8f7a #d9d4c6"]).split()]
    z = lambda x: .52 + .42 * (x / 1.0) ** 2
    k.grid(lambda u, v: np.column_stack([(u - .5) * 1.9, (v - .5) * .95 * (1 - .12 * (2 * u - 1) ** 2), z((u - .5) * 1.9) - .10 * (1 - (2 * v - 1) ** 2) * (1 - .4 * (2 * u - 1) ** 2)]), 18 if not k.lod else 10, 16 if not k.lod else 32, Mat("canvas", "#ffffff", .9, wear=0, dirt=.3), thick=.004,
           tint=lambda u, v: np.array([c[int(q * 15.99) % len(c)] for q in v]))
    for s in (-1, 1):
        k.tube([(s * .96, -.44, z(.95)), (s * .96, .44, z(.95))], .014, Mat("wood", "#b08a58", .7), 8)
        for i in range(7):
            k.tube([(s * .96, (i - 3) * .135, z(.95)), (s * 1.30, 0, 1.06 if k.n else 1.03)], .003, rope, 4)


@kind("bistro_set", 3, {"front_yard": 2, "yard": 2, "stoop": 1, "roof": 1, "balcony": 2}, "seating", scale=(.97, 1.03), budget=8000)
def bistro_set(k):
    """a small folding table with one or two slatted chairs"""
    c = k.each(["#7fa08c", "#26292b", "#c84a2c"])
    m = Mat("paint", c, .45, .15, wear=.7, dirt=.4, fade=.2)
    r = .30
    k.lathe(fillet([(0, .70), (r, .70), (r + .006, .705), (r + .006, .722), (r, .727), (0, .727)], .003), m, 34)
    for s in (-1, 1):
        k.beam((s * .22, -.19, 0), (-s * .20, -.12, .70), .022, .010, m, (0, 1, 0), .002), k.beam((s * .22, .19, 0), (-s * .20, .12, .70), .022, .010, m, (0, 1, 0), .002), k.tube([(s * .22, -.19, .01), (s * .22, .19, .01)], .008, m, 6)
    for i, (x, y, rz) in enumerate([(-.62, .05, -80), (.55, -.25, 70)][: 1 + (k.n != 1)]):
        with k.at(x, y, 0, rz=rz):
            for s in (-1, 1):
                X = s * .19
                k.beam((X, -.22, 0), (X, .16, .84), .022, .010, m, (1, 0, 0), .002), k.beam((X * .94, .24, 0), (X * .94, -.16, .46), .022, .010, m, (1, 0, 0), .002)
            for q in range(6):
                k.box((0, -.18 + q * .066, .455 - .004 * abs(q - 2.5)), (.40, .045, .012), m, .003, (3, 1, 1), grain=0)
            for z, y_ in ((.80, .147), (.70, .102), (.60, .056)):
                with k.at(0, y_, z, rx=-24):
                    k.box((0, 0, 0), (.40, .010, .055), m, .003, (3, 1, 1), grain=0)
            k.tube([(-.19, -.21, .02), (.19, -.21, .02)], .006, m, 6), k.tube([(-.18, .235, .02), (.18, .235, .02)], .006, m, 6)
    if k.n != 2:
        k.lathe([(0, .728), (.034, .728), (.042, .80), (.04, .80), (.032, .735), (0, .735)], Mat("terracotta", "#a8684a", .9, dirt=.4), 14, c=(.05, .08, 0)), bush(k, (.05, .08, .85), .055, ["twig_box_0", "twig_box_1"], 26, .06, tint="#b8d08a", core="#2c3420")
    else:
        from itemparts import paper_cup
        k.lathe([(0, .727), (.03, .727), (.036, .80), (.033, .80), (.028, .735), (0, .733)], Mat("ceramic", "#e6e1d4", .2, dirt=.1), 16, c=(.1, -.05, 0))
