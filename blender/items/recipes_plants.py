"""Pots, troughs and barrels with what San Franciscans grow in them. Twigs and leaves are scans (labels.py)."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, spline, vnoise
from itemparts import TERRA, blade, bush, card, flower_ball, lump, pot, rosette, screw, soil, sprig

HOME = {"stoop": 5, "sidewalk_home": 3, "balcony": 3, "yard": 2}
STEM = Mat("straw", "#6d7f45", .8, wear=0, dirt=.1)
BARK = Mat("wood_grey", "#7d6a55", .95, wear=0, dirt=.3, var=.1)


def fallen(k, n, r, names=("litter_0", "laurel_0", "litter_2"), w=.05):
    for i in range(n):
        a = k.u(0, TAU)
        nm = names[i % len(names)]
        k.decal(nm, (r * k.u(1.1, 1.7) * math.cos(a), r * k.u(1.1, 1.7) * math.sin(a), 0), (0, 0, 1), rot=k.u(0, 360), w=w if nm.startswith("litter") else w * .45, nu=2, curl=.006, flat=True, detail=True)


@kind("succulent_bowl", 4, HOME | {"sidewalk_shop": 2, "window_sill": 3, "cafe": 1}, "plants")
def succulent_bowl(k):
    r, h, st, c = k.each([(.15, .1, "glazed", "#3d6470"), (.13, .12, "square", None), (.18, .1, "terracotta", None), (.09, .1, "cylinder", "#e9e6df")])
    zs, rs = pot(k, r, h, st, c, fill=.92)
    cols = [("#8fa88f", "#b8737a"), ("#a5a0a8", "#c08a98"), ("#7f9f7a", None), ("#9db3a6", "#c9a0a0"), ("#6f8f5a", "#a8433c"), ("#5a4550", "#7d3f4c")]
    n = k.each([9, 7, 11, 2])
    for i in range(n):
        a, q = i * 137.5 + 20 * k.n, rs * .82 * math.sqrt((i + .15) / n)
        s = rs * k.u(.30, .46) if n > 3 else rs * (.8 - .35 * i)
        t = cols[(i * 5 + k.n) % 6]
        rosette(k, (q * math.cos(math.radians(a)), q * math.sin(math.radians(a)), zs - .003 + k.u(0, .012)), s, t[0], 14 if n > 8 else 20, k.u(.34, .5), t[1], k.u(50, 72))
    g = Mat("concrete", "#b5ada0", .9, wear=0, dirt=.2)
    for i in range(12):
        a, q = k.u(0, TAU), rs * k.u(.4, .95)
        k.lathe([(0, 0), (.006, .001), (.007, .005), (0, .008)], g, 6, c=(q * math.cos(a), q * math.sin(a), zs), sy=k.u(.6, 1), detail=True)


@kind("lavender_pot", 3, HOME | {"sidewalk_shop": 2, "cafe": 2}, "plants")
def lavender_pot(k):
    r, h, st = k.each([(.15, .24, "terracotta"), (.13, .2, "cylinder"), (.17, .28, "glazed")])
    zs, rs = pot(k, r, h, st, k.each([None, "#b8b0a0", "#28455c"]), saucer=k.n == 0)
    R = r * 1.25
    bush(k, (0, 0, zs + R * .35), R, ["twig_olive_0", "twig_olive_1"], 110, .15, (1, 1, .75), "#aebfa6", -.25, .4, .1, .8, "#39402c", .3)
    n = k.each([60, 42, 74]) if k.lod == 0 else 24
    for i in range(n):
        a, q = i * 2.39996, math.sqrt((i + .5) / n)
        d = np.array([math.cos(a) * q * .75, math.sin(a) * q * .75, 1.0]) + k.r.normal(0, .08, 3)
        p = np.array([math.cos(a), math.sin(a), 0]) * R * .55 * q + [0, 0, zs + R * .35]
        L = k.u(.26, .38) * r / .15
        for t in (0, 1.57):  # two crossed cards make a round spike
            sprig(k, f"lavender_{i % 2}", p, d, L, (math.cos(t + i), math.sin(t + i), .1), .06, 0, k.pick(["#ffffff", "#f0e6ff", "#d8d0e8"]), 3, wide=.56 if k.lod == 0 else 1.0)
            if k.lod:
                break


@kind("fern_pot", 3, HOME | {"sidewalk_shop": 1, "office_lobby": 2, "cafe": 2}, "plants")
def fern_pot(k):
    r, h, st = k.each([(.14, .2, "glazed"), (.12, .22, "plastic"), (.16, .26, "terracotta")])
    zs, rs = pot(k, r, h, st, k.each(["#40584a", None, None]))
    n = k.each([30, 22, 36]) if k.lod == 0 else 12
    for i in range(n):
        q = (i + .5) / n
        a = i * 2.39996 + k.u(-.2, .2)
        e = 1.25 - 1.05 * q ** .8
        d = (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))
        sprig(k, f"fern_{i % 2}", (rs * .25 * math.cos(a), rs * .25 * math.sin(a), zs - .005), d, k.u(.30, .44) * (r / .14) * (.8 + .3 * q), None, .25 + .55 * q, .25,
              lin("#d2dccb") * k.u(.65, 1.05) * (.7 + .3 * q) * ([1, 1, 1] if i % 9 else [1.3, 1.0, .5]), 7)


@kind("rosemary_pot", 3, HOME | {"restaurant": 2, "grocery": 1}, "plants")
def rosemary_pot(k):
    r, h, st = k.each([(.13, .22, "terracotta"), (.15, .28, "square"), (.12, .2, "plastic")])
    zs, rs = pot(k, r, h, st)
    n = k.each([90, 120, 70]) if k.lod == 0 else 26
    for i in range(n):
        q = math.sqrt((i + .5) / n)
        a = i * 2.39996
        e = 1.5 - 1.1 * q
        d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]) + k.r.normal(0, .12, 3)
        p = np.array([math.cos(a) * rs * .6 * q, math.sin(a) * rs * .6 * q, zs + k.u(0, .14) * (1 - q * .6)])
        sprig(k, f"twig_fir_{i % 3}", p, d, k.u(.13, .26) * (1.15 - .4 * q), k.r.normal(0, 1, 3), -.12, .3, lin("#c9d6c2") * k.u(.7, 1.15), 3, wide=.55 if k.lod == 0 else 1.1)
    for i in range(6):
        a = i * 1.05
        k.tube([(0, 0, zs - .01), (rs * .3 * math.cos(a), rs * .3 * math.sin(a), zs + .08), (rs * .6 * math.cos(a), rs * .6 * math.sin(a), zs + .16)], [.006, .004, .002], BARK, 5, detail=True)


@kind("bamboo_planter", 3, {"sidewalk_home": 2, "sidewalk_shop": 2, "restaurant": 4, "cafe": 3, "roof": 2, "yard": 2}, "plants")
def bamboo_planter(k):
    W, D, H = k.each([(.9, .3, .36), (.42, .42, .45), (1.15, .32, .4)])
    if k.n == 1:
        pot(k, .21, H, "square", "#5a5c5e", fill=.92)
        zs = H * .9
    else:
        m = Mat("wood_paint", "#2b2d2f", .6, wear=.5, dirt=.6) if k.n == 0 else Mat("galv", "#8d9192", .4, wear=.2, dirt=.5)
        zs = _trough(k, W, D, H, m, boards=k.n == 0)
    n = k.each([13, 9, 18])
    for i in range(n):
        x, y = (k.u(-.42, .42) * W, k.u(-.25, .25) * D)
        t = k.u(1.3, 2.0)
        lx, ly = k.u(-.14, .14), k.u(-.1, .1)
        P = [np.array([x + lx * s ** 1.6, y + ly * s ** 1.6, zs - .02 + t * s]) for s in np.linspace(0, 1, 9)]
        c = Mat("plastic", k.pick(["#8c9a4a", "#7a8c3f", "#a8a05a", "#6d7d38"]), .4, wear=.1, dirt=.3, var=.1)
        r0 = k.u(.007, .012)
        k.tube(P, np.linspace(r0, r0 * .4, 9), c, 7)
        for s in range(1, 9):  # nodes
            k.lathe([(r0 * (1.05 - .6 * s / 9), -.003), (r0 * (1.3 - .6 * s / 9), 0), (r0 * (1.05 - .6 * s / 9), .004)], c.but(tint=c.tint * 1.25), 7, c=tuple(P[s] + [0, 0, -.06]), detail=True)
        q = (6 if k.lod == 0 else 2)
        for s in range(q):
            f = .35 + .65 * (s + k.u(0, 1)) / q
            j = P[min(8, int(f * 8.99))]
            a = k.u(0, TAU)
            sprig(k, f"twig_bamboo_{s % 2}", j, (math.cos(a), math.sin(a), k.u(-.1, .7)), k.u(.26, .40) * (1 if k.lod == 0 else 1.5), None, .45, .2, lin("#dfe8c8") * k.u(.75, 1.15), 4)


def _trough(k, W, D, H, m, boards=True, feet=True):
    """-> height of the soil in a wooden or metal trough"""
    t = .022 if boards else .004
    z0 = .03 if feet else 0
    n = 3 if boards else 1
    bh = (H - z0) / n
    for i in range(n):
        for s in (-1, 1):
            k.box((0, s * (D - t) / 2, z0 + bh * (i + .5)), (W, t, bh - (.004 if boards else 0)), m.but(tint=m.tint * k.u(.88, 1.12)), .003, (4, 1, 1), grain=0)
            k.box((s * (W - t) / 2, 0, z0 + bh * (i + .5)), (t, D - 2 * t, bh - (.004 if boards else 0)), m.but(tint=m.tint * k.u(.88, 1.12)), .003, grain=1)
    if boards:
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * (W / 2 - .03), y * (D / 2 + .009), z0 + (H - z0) / 2), (.05, .018, H - z0), m, .003, grain=2)
                for z in (.2, .5, .8):
                    screw(k, (x * (W / 2 - .03), y * (D / 2 + .018), z0 + (H - z0) * z), (0, y, 0), .004)
    if feet:
        for x in (-1, 1):
            k.box((x * (W / 2 - .06), 0, z0 / 2), (.06, D, z0), m, .003, grain=1)
    zs, sd = H - .05, int(k.r.integers(99))
    k.grid(lambda u, v: ((u - .5) * (W - 2 * t + .004), (v - .5) * (D - 2 * t + .004), zs + (vnoise(np.column_stack([u * W, v * D, 0 * u]), .08, sd) - .5) * .03), 14, 6, Mat("soil", "#43301f", dirt=0, cut=False), solid=True)
    return zs


@kind("citrus_pot", 3, HOME | {"restaurant": 2, "sidewalk_shop": 1}, "plants", budget=6500)
def citrus_pot(k):
    r, h, st = k.each([(.2, .32, "terracotta"), (.18, .34, "glazed"), (.22, .36, "square")])
    zs, rs = pot(k, r, h, st, k.each([None, "#e3ddcd", None]))
    H, R = k.each([(.42, .27), (.34, .24), (.6, .3)])
    top = np.array([k.u(-.02, .02), k.u(-.02, .02), zs + H])
    k.tube(spline([(0, 0, zs - .02), (.012, .01, zs + H * .5), top], 4), np.linspace(.017, .012, 9), BARK, 9)
    c = top + [0, 0, R * .55]
    for i in range(6):
        a = i * 1.05
        k.tube([top, top + [math.cos(a) * R * .3, math.sin(a) * R * .3, R * .4], top + [math.cos(a) * R * .65, math.sin(a) * R * .65, R * .7]], [.009, .006, .003], BARK, 5)
    bush(k, c, R, ["twig_citrus_0", "twig_citrus_1"], 170, .2, (1, 1, .88), "#cfe0b8", -.8, .5, .3, .35, "#1d2a12", .35)
    f = Mat("ceramic", k.each(["#e8b820", "#e87a14", "#e8a21a"]), .5, wear=0, dirt=.05, dust=0, var=.1)
    q, sq = k.each([(.027, 1.3), (.032, .95), (.014, 1.2)])
    for i in range(k.each([12, 11, 30])):
        z = k.u(-.75, .7)
        a = i * 2.4
        s = math.sqrt(1 - z * z)
        with k.at(*(c + np.array([math.cos(a) * s, math.sin(a) * s, z * .88 - .1]) * R * .98), k.u(-15, 15), k.u(-15, 15)):
            t = np.linspace(-math.pi / 2, math.pi / 2, 7)
            P = [(q * math.cos(b) ** (.8 if sq > 1.2 else 1), q * sq * math.sin(b)) for b in t]
            P[0], P[-1] = (0, P[0][1]), (0, P[-1][1])
            k.lathe(P, f, 10, sharp=90)
    fallen(k, 3, r)


@kind("box_ball", 4, HOME | {"restaurant": 3, "office_lobby": 1, "sidewalk_shop": 2}, "plants", budget=8000)
def box_ball(k):
    r, h, st = k.each([(.19, .34, "square"), (.17, .3, "cylinder"), (.2, .32, "terracotta"), (.18, .4, "square")])
    zs, rs = pot(k, r, h, st, k.each(["#46484a", "#2f3133", None, "#c9c3b6"]))
    T = ["twig_box_0", "twig_box_1", "twig_box_2", "twig_box_3"]
    tone = k.each(["#b9c9a0", "#a8bd90", "#c4cf9c", "#aebf94"])
    if k.n in (0, 2):
        R = k.each([.25, 0, .29, 0])
        bush(k, (0, 0, zs + R * .85), R, T, 900, .068, (1, 1, .97), tone, -.95, .80, .05, .15, "#26331a", .3, .6, nv=1)
    elif k.n == 1:  # two balls on a stem
        k.tube([(0, 0, zs - .02), (.006, 0, zs + .4), (0, 0, zs + .8)], [.015, .013, .011], BARK, 8)
        bush(k, (0, 0, zs + .2), .2, T, 520, .064, (1, 1, .95), tone, -.95, .80, .05, .15, "#26331a", .3, .6, nv=1)
        bush(k, (0, 0, zs + .72), .145, T, 320, .06, (1, 1, .97), tone, -.98, .78, .05, .15, "#26331a", .3, .6, nv=1)
    else:  # a cone
        for i in range(5):
            q = i / 4
            bush(k, (0, 0, zs + .13 + .62 * q), .2 * (1 - q * .72), T, int(235 * (1 - .68 * q)), .062, (1, 1, .85), tone, -.6, .82, .05, .4, "#26331a", .3, .6, nv=1)
    fallen(k, 2, r, ("litter_1", "litter_3"), .04)


@kind("jade_pot", 3, HOME | {"window_sill": 2, "sidewalk_shop": 2, "restaurant": 1}, "plants", budget=8000, coarse=430, own=True)
def jade_pot(k):
    r, h, st = k.each([(.13, .16, "glazed"), (.11, .17, "terracotta"), (.15, .2, "cylinder")])
    zs, rs = pot(k, r, h, st, k.each(["#2a4a7a", None, "#d9d3c4"]))
    bark = Mat("wood_grey", "#8c7a5c", .9, wear=0, dirt=.2)
    lf = Mat("plastic", "#5f8a3f", .35, wear=0, dirt=.1, var=.14, dust=.1)
    n = 0
    for b in range(k.each([6, 4, 7])):
        a = b * 2.39996
        p0 = np.array([math.cos(a) * rs * .25, math.sin(a) * rs * .25, zs - .01])
        sp, up = k.u(.06, .13) * r / .13, k.u(.13, .24) * r / .13
        p1 = p0 + [math.cos(a) * sp * .5, math.sin(a) * sp * .5, up * .6]
        if k.lod:
            k.tube([p0, p1], [.013, .009], bark, 3)
        for f in (-.5, .5) if b % 2 else (0, -.7, .7):
            tip = p1 + [math.cos(a + f) * sp * .8, math.sin(a + f) * sp * .8, up * .5]
            k.tube([p0, p1, tip] if k.lod == 0 else [p1, tip], [.011, .008, .004] if k.lod == 0 else [.008, .004], bark, 6 if k.lod == 0 else 3)
            for i in range((9, 9, 7)[k.n]):  # fat leaves in pairs, crowded at the ends
                t = 1 - .055 * (i // 2) ** 1.25
                g = a + f + (i // 2) * 1.57 + (i % 2) * math.pi
                e = .35 + .10 * (i // 2)
                q = p1 + (tip - p1) * t
                s = k.u(.018, .026) * (1 if k.lod == 0 else 1.25)
                with k.at(*q, rz=math.degrees(g)):
                    with k.at(ry=90 - math.degrees(1.25 - e)):
                        if k.lod:       # a rhomb a little folded along its middle
                            c = lf.tint * k.u(.85, 1.15)
                            if i > 5 and k.n < 2 or i > 4:
                                continue
                            k.add([(-.1 * s, 0, 0), (.12 * s, -.68 * s, 1.15 * s), (0, 0, 2 * s), (.12 * s, .68 * s, 1.15 * s)], np.array([[0, 1, 2], [0, 2, 3]]), lf.but(cut=True), sharp=180, tint=np.array([c * .8, c, c * .45 + np.array([.2, .045, .02]), c]))
                            continue
                        red = lambda P, s=s: lf.tint * (1 - np.clip((P[:, 2] / s - .55) * 2.4, 0, .75))[:, None] * k.u(.85, 1.15) + np.array([.30, .06, .03]) * np.clip((P[:, 2] / s - .55) * 2.4, 0, .75)[:, None]
                        with k.at(0, 0, s, s_=(.3, .72, 1.0)):
                            k.lathe([(0, -s), (s * .55, -s * .6), (s * .95, .1 * s), (s * .8, s * .62), (0, s)], lf, 6, sharp=120, least=4, tint=red)
                n += 1


@kind("ivy_pot", 3, HOME | {"window_sill": 3, "restaurant": 1, "sidewalk_shop": 1}, "plants")
def ivy_pot(k):
    r, h, st = k.each([(.14, .24, "terracotta"), (.13, .3, "square"), (.15, .22, "glazed")])
    zs, rs = pot(k, r, h, st, k.each([None, None, "#d8d0bd"]))
    n = k.each([20, 17, 24])
    for i in range(n):
        a = i * 2.39996
        L = k.u(.12, .34) if i % 3 else k.u(.35, .55)
        o = np.array([math.cos(a), math.sin(a), 0])
        rim = rs / .9
        P = spline([o * rs * .3 + [0, 0, zs], o * rs * .8 + [0, 0, h + .05 + k.u(0, .03)], o * (rim + .045) + [0, 0, h - .03], o * (rim + .03 + .12 * L) + [0, 0, max(.012, h - .05 - L * .6)], o * (rim + .03 + .35 * L) + [k.u(-.05, .05), k.u(-.05, .05), max(.01, h - .08 - L)]], 5)
        k.tube(P, .0016, STEM, 4, detail=True)
        m = int(6 + L * 26) if k.lod == 0 else int(3 + L * 6)
        for j in range(m):
            q = P[int((.12 + .88 * j / m) * (len(P) - 1))]
            s = 1 if j % 2 else -1
            t = np.array([-math.sin(a), math.cos(a), 0]) * s
            d = o * .7 + t * k.u(.4, 1) + [0, 0, k.u(-.2, .5)]
            sprig(k, f"ivyleaf_{(i + j) % 4}", q + t * .004, d, k.u(.034, .056) * (1 if k.lod == 0 else 1.7) * (1.1 - .35 * j / m), o * .8 + [0, 0, .8] + k.r.normal(0, .25, 3), .15, .2, lin("#d6dfca") * k.u(.6, 1.1), 2)


def _planting(k, W, D, zs, scheme):
    """a mixed bed of leaves and flowers"""
    f = lambda n: n if k.lod == 0 else max(3, n // 4)
    big = 1 if k.lod == 0 else 1.7
    for i in range(f(150)):
        p = np.array([k.u(-.46, .46) * W, k.u(-.42, .42) * D, zs + k.u(0, .07)])
        a = k.u(0, TAU)
        lab = {0: "serrate", 1: "heart", 2: "ivyleaf"}[scheme % 3] + f"_{i % 2}"
        sprig(k, lab, p, (math.cos(a), math.sin(a), k.u(.3, 1.6)), k.u(.06, .11) * big, (0, -.4, 1) + k.r.normal(0, .3, 3), k.u(.1, .5), .25, lin(("#b8cf9a", "#a8c48a", "#c9d6bd")[scheme % 3]) * k.u(.55, 1.05), 2)
    cols = [["#d8283a", "#f0ece4", "#e87a9c"], ["#7a4fc0", "#f0c23a", "#e9e4f2"], ["#ee7d1a", "#f3c83a", "#c22a2a"]][scheme % 3]
    for i in range(f(46)):
        p = np.array([k.u(-.46, .46) * W, k.u(-.45, .45) * D, zs + k.u(.08, .19)])
        n = np.array([k.u(-.6, .6), k.u(-1, .3), 1.0])
        k.tube([p * [1, 1, 0] + [0, 0, zs], p], .0012, STEM, 3, caps=False, detail=True)
        card(k, f"floret_{(0, 1, 2)[(i + scheme) % 3]}", p, n, k.u(.032, .05) * big, cup=.3, tint=lin(cols[i % 3]) * k.u(.8, 1.1))


@kind("wood_trough", 4, HOME | {"cafe": 4, "restaurant": 3, "sidewalk_shop": 3}, "plants")
def wood_trough(k):
    W, D, H = k.each([(.8, .26, .28), (1.1, .32, .42), (.65, .24, .24), (.95, .3, .5)])
    m = [Mat("wood_grey", "#8c8578", .95, wear=.3, dirt=.5), Mat("wood", "#a87c4e", .75, wear=.4, dirt=.5), Mat("wood_paint", "#4f6f63", .6, wear=1, dirt=.5), Mat("wood_finish", "#6a4128", .5, wear=.6, dirt=.5)][k.n]
    zs = _trough(k, W, D, H, m)
    if k.n == 3:  # clipped hedge between tables
        bush(k, (0, 0, zs + .12), .2, ["twig_box_0", "twig_box_1", "twig_box_2"], 420, .09, (W / .4 * .92, D / .4 * .95, 1), "#b4c69c", -.4, .8, .05, .5, "#26331a", .35, .7)
    else:
        _planting(k, W * .95, D * .9, zs, k.n)


@kind("half_barrel", 3, HOME | {"restaurant": 3, "cafe": 2, "park": 1}, "plants")
def half_barrel(k):
    H, R0, R1 = .42, .27, .335
    w = Mat("wood_grey", k.each(["#7d6146", "#8a7a66", "#6d4f38"]), .9, wear=.3, dirt=.6, var=.06)
    n = 22
    prof = lambda t: R0 + (R1 - R0) * math.sin(t * math.pi * .62) / math.sin(math.pi * .62)
    for i in range(n):  # staves
        a0, a1 = (i - .47) / n * TAU, (i + .47) / n * TAU
        rings = []
        for t in (0, .33, .66, 1):
            r = prof(t)
            rings.append([(q * math.cos(a), q * math.sin(a), H * t) for q, a in ((r, a0), (r + .002, (a0 + a1) / 2), (r, a1), (r - .024, a1), (r - .024, a0))])
        k.loft(rings, w.but(tint=w.tint * k.u(.78, 1.2)), sharp=40)
    hoop = Mat("rust", "#6a4a38", .8, .4, wear=.2, dirt=.4) if k.n != 1 else Mat("galv", "#80827f", .5, wear=.4, dirt=.5)
    for t in (.08, .36, .9):
        r = prof(t) + .003
        k.lathe([(r - .002, H * t - .018), (r + .002, H * t - .018), (prof(t + .08) + .005, H * t + .018), (prof(t + .08) + .001, H * t + .018)], hoop, 36, least=16)
    zs = H - .06
    soil(k, zs, R1 - .022)
    if k.n == 0:  # agapanthus: straps and round blue heads
        g = Mat("blade", "#5f8a42", .45, wear=.05, dirt=.1, var=.1)
        for i in range(46 if k.lod == 0 else 16):
            a, q = i * 137.5, math.sqrt(i / 46)
            blade(k, (q * .18 * math.cos(math.radians(a)), q * .18 * math.sin(math.radians(a)), zs), a, 12 + 38 * q, k.u(.3, .46), .026, g, k.u(-15, 15), .75, .3, 6)
        for i in range(6):
            a = i * 2.4
            p, t = np.array([.1 * math.cos(a), .1 * math.sin(a), zs]), np.array([.2 * math.cos(a), .2 * math.sin(a), zs + k.u(.5, .68)])
            k.tube(spline([p, (p + t) / 2 + [0, 0, .06], t], 4), .0035, STEM, 5)
            flower_ball(k, t, .062, "#5b74c8", 26, 0)
    elif k.n == 1:
        bush(k, (0, 0, zs + .2), .3, ["serrate_0", "serrate_1"], 210, .10, (1, 1, .8), "#a9c48e", -.4, .5, .3, .3, "#223016", .5)
        for i in range(8):
            a, e = i * 2.4, k.u(.3, 1.2)
            flower_ball(k, (.29 * math.cos(a) * math.cos(e), .29 * math.sin(a) * math.cos(e), zs + .22 + .26 * math.sin(e)), .072, k.pick(["#d88aa8", "#c86a90", "#e0a8bc"]), 26, 1)
    else:
        with k.warp(lump(.0, .2)):
            for i in range(4):
                q = i / 3
                bush(k, (0, 0, zs + .16 + .5 * q), .23 * (1 - .68 * q), ["twig_fir_0", "twig_fir_1", "twig_fir_2"], int(90 * (1 - .6 * q)), .17, (1, 1, 1), "#d0dcc0", -.5, .5, -.05, .9, "#1f2a18", .25, wide=.8)
        for i in range(16):
            a = i / 16 * TAU
            card(k, f"floret_{i % 2}", (.25 * math.cos(a), .25 * math.sin(a), zs + .03), (math.cos(a) * .4, math.sin(a) * .4, 1), .045, cup=.3, tint=k.pick(["#f0ece4", "#7a4fc0", "#f0c23a"]))


@kind("terracotta_stack", 4, {"yard": 5, "stoop": 2, "sidewalk_home": 2, "alley": 2, "roof": 1, "balcony": 2}, "plants")
def terracotta_stack(k):
    def empty(r, h, m):
        rb, rim, th = r * .66, h * .2, max(.006, r * .06)
        k.lathe(fillet([(rb * .16, 0), (rb, 0), (r * .9, h - rim), (r, h - rim), (r * 1.03, h), (r * 1.03 - th * 1.5, h), (r * .9 - th, h * .55), (rb - th, .012), (rb * .16, .012), (rb * .16, 0)], [0, .004, .002, .004, .005, .004, .01, .004, 0, 0]), m, 28, least=12)
    mat = lambda: Mat("terracotta", k.pick([TERRA, "#9c5a3a", "#b07048", "#8c5038"]), .92, wear=.4, dirt=.8, var=.14, dust=.35)
    if k.n == 0:  # nested, one stack
        for i in range(5):
            with k.at(k.u(-.006, .006), k.u(-.006, .006), i * .045, k.u(-2, 2), k.u(-2, 2)):
                empty(.12, .2, mat())
    elif k.n == 1:  # a nested row lying on its side
        with k.at(0, 0, .115, ry=90 + 5, rz=12):
            for i in range(6):
                with k.at(0, 0, i * .05, rz=k.u(0, 360)):
                    empty(.11, .19, mat())
        with k.at(-.14, -.26, 0):
            empty(.09, .15, mat())
    elif k.n == 2:
        for x, y, r, h in ((0, 0, .16, .27), (.29, .05, .11, .18), (.18, -.2, .075, .12)):
            with k.at(x, y):
                empty(r, h, mat())
        with k.at(.0, 0, .235, 0, 0):
            empty(.13, .2, mat())
        with k.at(-.22, -.12, .1, rx=94, rz=30):
            empty(.09, .15, mat())
    else:  # one broken, its pieces round it
        m = mat()
        with k.at(0, 0, 0, rz=30):
            k.lathe(fillet([(.0, 0), (.09, 0), (.125, .19), (.114, .19), (.08, .012), (0, .012)], [0, .004, .003, .003, .004, 0]), m, 22, a0=-20, a1=230, sharp=40)
        for i in range(7):
            with k.at(k.u(-.05, .3), k.u(-.32, -.1), .006, rx=k.u(-12, 12), ry=k.u(-10, 10), rz=k.u(0, 360)):
                s = k.u(.03, .07)
                q = [(s * k.u(.6, 1.2) * math.cos(a), s * k.u(.6, 1.2) * math.sin(a)) for a in np.linspace(0, TAU, 6, endpoint=False)]
                with k.warp(lambda P: P + np.column_stack([0 * P[:, 0], 0 * P[:, 0], -P[:, 0] ** 2 * 3])):
                    k.prism(q, 0, .009, m, .001)
        soil(k, .02, .085)
        with k.at(.33, .06):
            empty(.1, .17, mat())


@kind("cactus_pot", 4, HOME | {"sidewalk_shop": 2, "window_sill": 2, "cafe": 1}, "plants")
def cactus_pot(k):
    r, h, st = k.each([(.13, .2, "terracotta"), (.1, .14, "glazed"), (.17, .26, "terracotta"), (.09, .12, "square")])
    zs, rs = pot(k, r, h, st, k.each([None, "#c9743a", None, None]), fill=.9)
    m = Mat("plastic", k.each(["#5f7f56", "#4f7a4a", "#7f9a5f", "#6a8f6a"]), .6, wear=.05, dirt=.2, var=.12, dust=.2)
    sp = Mat("straw", "#d9cba0", .8, wear=0, dirt=0)

    def column(x, y, z, R, H, ribs, lean=(0, 0), thorns=1):
        zz = np.concatenate([np.linspace(0, .82, 7), [.92, .98, 1.0]])
        rr = np.array([.86, .97, 1, 1, .98, .97, .94, .78, .45, .08]) * R
        N = ribs * 4
        a = np.arange(N) / N * TAU
        w = .80 + .20 * np.abs(np.cos(a * ribs / 2)) ** .7
        k.loft([np.column_stack([x + lean[0] * t ** 1.4 + q * w * np.cos(a), y + lean[1] * t ** 1.4 + q * w * np.sin(a), np.full(N, z + H * t)]) for t, q in zip(zz, rr)], m, sharp=80)
        for i in range(ribs):
            b = i / ribs * TAU
            for t in np.arange(.06, .97, .028 / H):
                q = np.interp(t, zz, rr)
                p = np.array([x + lean[0] * t ** 1.4 + q * math.cos(b), y + lean[1] * t ** 1.4 + q * math.sin(b), z + H * t])
                for f in (-.7, .1, .8)[:2 + thorns]:
                    d = np.array([math.cos(b + f), math.sin(b + f), k.u(-.3, .6)])
                    k.tube([p, p + d * k.u(.010, .017)], [.0007, .0002], sp, 3, caps=False, detail=True)
    if k.n == 0:
        column(0, 0, zs - .01, .038, .52, 9), column(.065, .02, zs - .01, .03, .3, 8, (.02, 0), 0), column(-.05, -.045, zs - .01, .027, .2, 8, (-.01, -.01), 0)
    elif k.n == 1:
        column(0, 0, zs - .012, .072, .115, 14)
        for i in range(5):
            card(k, "floret_2", (.022 * math.cos(i * 1.26), .022 * math.sin(i * 1.26), zs + .102), (math.cos(i * 1.26) * .5, math.sin(i * 1.26) * .5, 1), .03, cup=.5, tint="#e85a8a")
    elif k.n == 2:  # prickly pear
        def pad(p, az, tilt, s, lv):
            with k.at(*p, rz=az):
                with k.at(rx=tilt):
                    with k.at(0, 0, s * .92, s_=(.8, .16, 1)):
                        t = np.linspace(-math.pi / 2, math.pi / 2, 9)
                        k.lathe([(max(0, s * math.cos(b)) if 0 < i < 8 else 0, s * math.sin(b)) for i, b in enumerate(t)], m.but(tint=m.tint * k.u(.85, 1.2)), 14, sharp=120)
                    for i in range(14):
                        a, q = i * 2.4, s * .85 * math.sqrt((i + .5) / 14)
                        for sg in (-1, 1):
                            c = np.array([.8 * q * math.cos(a), sg * .16 * math.sqrt(max(0, s * s - q * q)), s * .92 + q * math.sin(a)])
                            k.tube([c, c + [k.u(-.005, .005), sg * .014, k.u(-.004, .008)]], [.0007, .0002], sp, 3, caps=False, detail=True)
                    o = k.place([(0, 0, s * 1.8), (.55 * s, 0, s * 1.55), (-.55 * s, 0, s * 1.55)])
            return o
        a = pad((0, 0, zs - .02), 10, 4, .10, 0)
        for i, (q, s) in enumerate(((a[1], .075), (a[2], .082))):
            b = pad(q, 30 - 50 * i, (6, -10)[i], s, 1)
            pad(b[i], 70 * i, 8, .055, 2)
        c = pad((.05, .05, zs - .02), 80, -12, .07, 0)
        pad(c[0], 50, 10, .05, 1)
    else:
        for i in range(5):
            a = i * 2.4
            column(rs * .45 * math.cos(a) * (i > 0), rs * .45 * math.sin(a) * (i > 0), zs - .008, .026 if i else .034, (.06, .05, .045, .055, .04)[i], 10, thorns=0)
    g = Mat("concrete", "#b5a68e", .9, wear=0, dirt=.2)
    for i in range(16):
        a, q = k.u(0, TAU), rs * k.u(.5, .95)
        k.lathe([(0, 0), (.006, .001), (.007, .004), (0, .007)], g, 5, c=(q * math.cos(a), q * math.sin(a), zs), sy=k.u(.6, 1), detail=True)


@kind("hydrangea_pot", 3, HOME | {"sidewalk_shop": 3, "grocery": 1}, "plants")
def hydrangea_pot(k):
    r, h, st = k.each([(.15, .22, "glazed"), (.13, .2, "plastic"), (.18, .28, "terracotta")])
    zs, rs = pot(k, r, h, st, k.each(["#e6e1d6", None, None]))
    R = r * 1.45
    c = np.array([0, 0, zs + R * .62])
    bush(k, c, R, ["serrate_0", "serrate_1"], 105, .125, (1, 1, .85), "#a2c088", -.55, .5, .35, .3, "#223016", .4)
    col = k.each([["#6f8fd8", "#8aa4e0", "#7a86cf"], ["#d889b0", "#c66f9c", "#e3a6c2"], ["#dfe6cf", "#e9ece0", "#c9d8b0"]])
    for i in range(k.each([8, 6, 10])):
        z = .92 - .95 * i / 9
        a, s = i * 2.4, math.sqrt(1 - z * z)
        flower_ball(k, c + np.array([math.cos(a) * s, math.sin(a) * s, z * .85]) * R * .98, k.u(.058, .078) * r / .15, k.pick(col), 34, 1)


@kind("olive_pot", 3, HOME | {"restaurant": 5, "cafe": 4, "sidewalk_shop": 2, "roof": 1}, "plants", budget=6500)
def olive_pot(k):
    r, h, st = k.each([(.24, .42, "square"), (.22, .4, "cylinder"), (.25, .4, "terracotta")])
    zs, rs = pot(k, r, h, st, k.each(["#b9b1a2", "#2d2f31", None]))
    H, R = k.each([(.85, .36), (.7, .32), (1.0, .4)])
    top = np.array([.04, .02, zs + H])
    k.tube(spline([(0, 0, zs - .02), (-.03, .02, zs + H * .35), (.03, -.01, zs + H * .7), top], 5), np.linspace(.024, .014, 16), BARK.but(tint=lin("#857a68")), 9)
    c = top + [0, 0, R * .5]
    for i in range(9):
        a = i * 2.4
        e = np.array([math.cos(a), math.sin(a), k.u(.2, 1.1)]) * R * .7
        k.tube([top - [0, 0, k.u(0, .12)], top + e * .5 + [0, 0, .03], top + e], [.009, .006, .002], BARK, 5)
    bush(k, c, R, ["twig_olive_0", "twig_olive_1"], 260, .22, (1, 1, .92), "#dfe6d6", -.75, .3, .25, .4, None, .5)


@kind("herb_crate", 3, {"stoop": 2, "restaurant": 3, "grocery": 4, "market": 4, "balcony": 3, "sidewalk_shop": 2}, "plants")
def herb_crate(k):
    W, D, H = k.each([(.5, .34, .16), (.42, .3, .2), (.6, .3, .14)])
    w = Mat("wood", k.each(["#b08d5e", "#9c7a50", "#b99a6c"]), .85, wear=.4, dirt=.5, var=.1)
    for s in (-1, 1):
        for z in (.25, .75):
            k.box((0, s * (D / 2 - .005), H * z), (W, .009, H * .44), w.but(tint=w.tint * k.u(.85, 1.15)), .001, (3, 1, 1), grain=0)
        k.box((s * (W / 2 - .008), 0, H / 2), (.014, D - .02, H), w, .002, grain=1)
    k.box((0, 0, .006), (W - .02, D - .02, .008), w, 0, grain=0)
    k.decal(f"crate_{k.each([3, 0, 1])}", (0, -D / 2, H * .5), (0, -1, 0), w=min(.2, H * 1.7), rough=.8)
    n = k.each([3, 2, 4])
    big = 1 if k.lod == 0 else 1.7
    for i in range(n * 2):
        x, y = (i // 2 - (n - 1) / 2) * W / n * .94, (i % 2 - .5) * D * .46
        with k.at(x, y, .012):
            zs, rs = pot(k, min(W / n, D / 2) * .44, H * .85, "plastic", "#2b2c2e")
            t = (i + k.n) % 4
            for j in range((26, 20, 34, 24)[t] if k.lod == 0 else 7):
                a, q = j * 2.4, math.sqrt((j + .5) / 30)
                lab, tint, L = [("heart_0", "#b9d890", .055), ("twig_fir_0", "#c9d6c2", .15), ("serrate_1", "#9fc27a", .045), ("twig_box_1", "#dfe8c8", .11)][t]
                up = k.u(.5, 1.6)
                p = (q * rs * .9 * math.cos(a), q * rs * .9 * math.sin(a), zs + (k.u(.03, .15) if t in (0, 2) else 0))
                if t in (0, 2):
                    k.tube([(p[0] * .4, p[1] * .4, zs), p], .0014, STEM, 3, caps=False, detail=True)
                sprig(k, lab, p, (math.cos(a) * q, math.sin(a) * q, up), L * k.u(.8, 1.25) * big, k.r.normal(0, .3, 3) + [0, -.3, 1], .15, .25, lin(tint) * k.u(.65, 1.1), 2, wide=.6 if t == 1 else 1)


@kind("rubber_plant", 3, {"stoop": 2, "sidewalk_shop": 2, "office_lobby": 5, "kerb_bulk": 1, "cafe": 2, "balcony": 1}, "plants")
def rubber_plant(k):
    r, h, st = k.each([(.17, .3, "cylinder"), (.15, .28, "glazed"), (.14, .26, "plastic")])
    zs, rs = pot(k, r, h, st, k.each(["#ded8ca", "#46574c", None]))
    tone = k.each(["#6f8f5a", "#a8bf80", "#7a4a40"])
    for s in range(k.each([3, 1, 2])):
        a0 = s * 2.4
        H = k.each([1.0, 1.25, .7]) * k.u(.8, 1.05)
        P = spline([(rs * .35 * math.cos(a0), rs * .35 * math.sin(a0), zs - .02), (rs * .5 * math.cos(a0), rs * .5 * math.sin(a0), zs + H * .5), (rs * .7 * math.cos(a0) + .03, rs * .7 * math.sin(a0), zs + H)], 6)
        k.tube(P, np.linspace(.011, .006, len(P)), Mat("wood_grey", "#7a6a50", .9, wear=0, dirt=.2), 7)
        n = 22 if k.lod == 0 else 9
        for i in range(n):
            t = .3 + .7 * i / (n - 1)
            q = P[int(t * (len(P) - 1))]
            a, e = i * 2.4 + s, .2 + 1.1 * t ** 3
            sprig(k, f"laurel_{i % 3}", q, (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)), k.u(.2, .3) * (1.1 - .45 * t ** 4) * (1 if k.lod == 0 else 1.25), (0, 0, 1), .45, .3, lin(tone) * k.u(.8, 1.15), 5, .3, wide=1.15)


@kind("cypress_pot", 3, HOME | {"restaurant": 4, "office_lobby": 1, "sidewalk_shop": 1}, "plants")
def cypress_pot(k):
    r, h, st = k.each([(.18, .34, "terracotta"), (.17, .36, "square"), (.15, .3, "glazed")])
    zs, rs = pot(k, r, h, st, k.each([None, "#3c3e40", "#6f2f2a"]))
    H, R = k.each([(1.15, .17), (.95, .2), (.75, .15)])
    k.tube([(0, 0, zs - .02), (0, 0, zs + H * .6)], [.016, .008], BARK, 7)
    n = 330 if k.lod == 0 else 80
    sd = k.seed % 999
    k.grid(lambda u, v: np.column_stack([np.cos(u * TAU), np.sin(u * TAU), 0 * u]) * (R * .66 * np.sin(np.clip(v * 1.15 + .1, 0, 1) * math.pi) ** .6 * (1 - v * .55))[:, None] + np.column_stack([0 * u, 0 * u, zs + .05 + v * H * .93]), 10, 9, Mat("soil", "#1c2816", dirt=0, cut=False), solid=True, closed_u=True)
    for i in range(n):
        t = (i + .5) / n
        a = i * 2.39996
        q = R * (.95 * math.sin(min(1, t * 1.15 + .1) * math.pi) ** .6 * (1 - t * .55)) * (.85 + .3 * float(vnoise(np.array([[math.cos(a), math.sin(a), t * 5]]), .5, sd)[0]))
        sprig(k, f"twig_fir_{i % 3}", (q * .6 * math.cos(a), q * .6 * math.sin(a), zs + .03 + t * H * .9), (math.cos(a) * .55, math.sin(a) * .55, 1.0), k.u(.12, .19) * (1 if k.lod == 0 else 1.7), (math.cos(a), math.sin(a), .2) + k.r.normal(0, .3, 3), -.15, .3,
              lin("#cddbb8") * k.u(.65, 1.15), 2)


@kind("tomato_pot", 3, {"yard": 4, "balcony": 4, "roof": 4, "sidewalk_home": 2, "stoop": 2}, "plants")
def tomato_pot(k):
    r, h, st = k.each([(.17, .3, "plastic"), (.18, .3, "terracotta"), (.16, .36, "plastic")])
    if k.n == 2:  # a bucket does it too
        m = Mat("plastic", "#e8e6df", .4, wear=.3, dirt=.6)
        k.lathe(fillet([(0, 0), (.135, 0), (.155, .33), (.165, .335), (.165, .355), (.15, .355), (.128, .2), (0, .2)], .003), m, 28)
        zs, rs = .31, .146
        soil(k, zs, rs)
    else:
        zs, rs = pot(k, r, h, st)
    wire = Mat("galv", "#a2a5a4", .4, wear=.4, dirt=.4)
    for i in range(3):
        a = i * TAU / 3 + .4
        k.tube([(rs * .8 * math.cos(a), rs * .8 * math.sin(a), zs - .05), (.2 * math.cos(a), .2 * math.sin(a), zs + .95)], .0022, wire, 5)
    for z, q in ((.25, .145), (.55, .168), (.88, .195)):
        k.tube(circle(q, 22, zs + z), .0022, wire, 5, closed=True, up=(0, 0, 1))
    for s in range(3):
        a = s * 2.1
        P = spline([(0, 0, zs), (.05 * math.cos(a), .05 * math.sin(a), zs + .35), (.09 * math.cos(a + 1), .09 * math.sin(a + 1), zs + .7), (.1 * math.cos(a), .1 * math.sin(a), zs + k.u(.85, 1.1))], 6)
        k.tube(P, np.linspace(.006, .002, len(P)), STEM, 6)
        n = 40 if k.lod == 0 else 12
        for i in range(n):
            q = P[int((.12 + .88 * i / n) * (len(P) - 1))]
            b = i * 2.4 + s
            c = q + np.array([math.cos(b), math.sin(b), .1]) * k.u(.02, .07)
            sprig(k, f"serrate_{i % 2}", c, (math.cos(b), math.sin(b), k.u(-.2, .5)), k.u(.075, .13) * (1 if k.lod == 0 else 1.6), None, .45, .3, lin("#a3bf82") * k.u(.6, 1.05), 3)
        for i in range(6):
            q = P[int((.2 + .12 * i) * (len(P) - 1))]
            b = k.u(0, TAU)
            R, col = k.u(.02, .031), k.pick(["#c8281c", "#d4491c", "#8fa03c", "#c22018"])
            with k.at(*(q + [math.cos(b) * .06, math.sin(b) * .06, -.03]), k.u(-20, 20), k.u(-20, 20)):
                k.lathe([(0, -R * .85), (R * .7, -R * .65), (R, 0), (R * .75, R * .6), (0, R * .7)], Mat("ceramic", col, .25, wear=0, dirt=.02, dust=0), 11, sharp=120)
                for j in range(5):
                    k.tube([(0, 0, R * .72), (R * .7 * math.cos(j * 1.26), R * .7 * math.sin(j * 1.26), R * .74)], [.0015, .0006], STEM, 3, detail=True)


@kind("grass_pot", 3, HOME | {"restaurant": 3, "office_lobby": 2, "roof": 2, "cafe": 2}, "plants")
def grass_pot(k):
    r, h, st = k.each([(.17, .36, "square"), (.15, .28, "cylinder"), (.18, .3, "terracotta")])
    zs, rs = pot(k, r, h, st, k.each(["#4a4c4d", "#a5523a", None]))
    base, tip = [lin(c) for c in k.each([("#7d8f4a", "#c4b06a"), ("#6d2f34", "#8c4a44"), ("#8fa08c", "#b9c4b0")])]
    g = Mat("blade", "#ffffff", .55, wear=0, dirt=.05, var=.05)
    n = 330 if k.lod == 0 else 90
    for i in range(n):
        q = math.sqrt((i + .5) / n)
        a = i * 137.5 + k.u(-20, 20)
        s = k.u(.75, 1.1)
        blade(k, (q * rs * .7 * math.cos(math.radians(a)), q * rs * .7 * math.sin(math.radians(a)), zs - .005), a, 4 + 30 * q, k.u(.4, .68) * r / .17, k.u(.0045, .0075) * (1 if k.lod == 0 else 2), g, k.u(-60, 60), k.u(.5, 1.15), .2, 5 if k.lod == 0 else 4, (.7, .3), 1,
              tint=lambda u, v, s=s: (base * (1 - v)[:, None] + tip * v[:, None]) * s * (.6 + .4 * np.clip(v * 3, 0, 1))[:, None])
    if k.n != 2:
        for i in range(12):  # plumes
            a = i * 2.4
            p, t = np.array([.03 * math.cos(a), .03 * math.sin(a), zs]), np.array([.22 * math.cos(a), .22 * math.sin(a), zs + k.u(.62, .8)])
            P = spline([p, (p + t) / 2 + [0, 0, .12], t], 5)
            k.tube(P, .0012, STEM, 4)
            k.tube([P[-3], P[-2], P[-1], P[-1] + (P[-1] - P[-3]) * .4], [.002, .009, .007, .001], Mat("coir", "#c4a988", 1, wear=0, dirt=0), 6)
