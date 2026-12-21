"""Around the front door and on the kerb of a residential block."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import (CARD, TERRA, bend, blade, book, bottle, bulge, can, carton, caster, crumple, flower_ball, leaf, lump, panel, paper_cup, pot, screw, soil,
                       stem_leaves, wheel)


@kind("moving_box", 4, {"kerb_bulk": 5, "stoop": 2, "sidewalk_home": 2, "alley": 2}, "moving", stack=True)
def moving_box(k):
    m = Mat("cardboard", k.pick(CARD), .85, wear=.55, dirt=.4, var=.07)
    if k.n == 0:
        w, d, h = .46, .32, .32
        carton(k, w, d, h, m)
        k.decal("ink_box_0", (0, -d / 2, h * .5), (0, -1, 0), w=w * .84)
        k.decal("mark_0", (w / 2, 0, h * .55), (1, 0, 0), w=d * .82, rot=k.u(-5, 5))
        k.decal("ink_up", (w * .2, d / 2, h * .6), (0, 1, 0))
    elif k.n == 1:
        carton(k, .61, .46, .41, m, tape="tape_print")
        k.decal("ink_box_1", (0, -.23, .22), (0, -1, 0), w=.48)
        k.decal("fragile", (.17, -.23, .33), (0, -1, 0), rot=k.u(-9, 9))
        m2 = m.but(tint=k.pick(CARD))
        with k.at(k.u(-.05, .05), k.u(-.04, .04), .418, rz=k.u(6, 16)):
            carton(k, .42, .32, .27, m2)
            k.decal("mark_1", (0, -.16, .14), (0, -1, 0), w=.3, rot=k.u(-4, 4))
    elif k.n == 2:
        w, d, h = .5, .36, .3
        carton(k, w, d, h, m, "open", .012)
        k.decal("ink_box_3", (0, -d / 2, h * .48), (0, -1, 0), w=w * .8)
        for i in range(7):
            crumple(k, (k.u(-.17, .17), k.u(-.1, .1), .2 + k.u(0, .06)), k.u(.06, .085))
        book(k, 3, x=-.1, y=.03, z=.245, rz=k.u(10, 60), rx=k.u(4, 12), ry=9)
    else:  # rained on: the corners give way
        w, d, h = .46, .36, .36
        sd = k.seed % 999

        def slump(P):
            t = np.clip(P[:, 2] / h, 0, 1)
            Q = P.copy()
            Q[:, 2] -= t * (.05 + .09 * vnoise(P * [1, 1, .2], .3, sd)) + .02 * t * (P[:, 0] / w)
            Q[:, :2] *= (1 + .05 * np.sin(t * math.pi) * (vnoise(P, .16, sd + 1) * 2 - .3))[:, None]
            Q[:, 0] += .05 * t ** 2
            return Q
        with k.warp(slump):
            carton(k, w, d, h, m.but(tint="#93704a", dirt=.8, wear=.8), "open", .03)
            k.decal("mark_2", (0, -d / 2, h * .5), (0, -1, 0), w=.36, rot=k.u(-6, 6))
            for i in range(3):
                book(k, 4 + i * 2, x=k.u(-.08, .08), y=k.u(-.05, .05), z=.13 + i * .03, rz=k.u(0, 180))
        k.decal("leaf_1", (.3, -.24, 0), (0, 0, 1), rot=k.u(0, 360), w=.08, nu=4, nv=2, curl=.012)


@kind("snake_plant", 4, {"stoop": 4, "sidewalk_home": 2, "sidewalk_shop": 3, "cafe": 2, "balcony": 3, "office_lobby": 3}, "plants")
def snake_plant(k):
    r, h, st = k.each([(.13, .24, "terracotta"), (.15, .3, "cylinder"), (.11, .2, "glazed"), (.16, .3, "square")])
    zs, rs = pot(k, r, h, st, saucer=k.n == 0)
    g = Mat("blade", "#ffffff", .4, wear=.05, dirt=.15, var=.05, dust=.3)
    dark, pale, rim = [(lin(a), lin(b), lin(c)) for a, b, c in (("#3f5f38", "#7d9468", "#c9bd62"), ("#2f4a2c", "#56764a", "#4a6840"), ("#5f7f56", "#93a87e", "#d3c878"), ("#36543a", "#728f66", "#bdb35c"))][k.n]
    n = k.each([12, 16, 9, 19])
    for i in range(n):
        a, q = i * 137.5 + k.u(-15, 15), rs * .7 * math.sqrt((i + .5) / n)
        l = k.u(.36, .78) * (1.12 - .35 * i / n) * (r / .13)
        ph = k.u(0, 9)

        def tone(u, v):  # wavy cross bands between the margins
            b = np.clip(vnoise(np.column_stack([v * 6 + ph, u * .5, 0 * u]), .28, i + 40 * k.n, 2) * 2.4 - .7, 0, 1)[:, None]
            c = dark * (1 - b) + pale * b
            e = (np.abs(u - .5) > .45)[:, None]
            return np.where(e, rim, c) * (.8 + .25 * v[:, None])
        blade(k, (q * math.cos(math.radians(a)), q * math.sin(math.radians(a)), zs - .012), a + k.u(-40, 40), k.u(0, 5) + 9 * i / n, l, k.u(.046, .064), g, k.u(-50, 50), k.u(-.03, .05), .3,
              12, (.62, .5), 4, tone, lambda u: np.interp(u, [0, .25, .5, .75, 1], [0, .13, .5, .87, 1]))
    k.decal("leaf_2", (rs * .3, -rs * .4, zs + .01), (0, 0, 1), rot=k.u(0, 360), w=.05, nu=2, curl=.01, flat=True, detail=True)


@kind("doormat", 4, {"stoop": 8, "balcony": 1}, "entrance")
def doormat(k):
    w, d, t = k.each([(.75, .45, .016), (.7, .42, .015), (.9, .55, .018), (.68, .4, .015)])
    m = Mat("coir", k.each(["#a57e55", "#9b7347", "#a98a63", "#8c6a45"]), 1, wear=.5, dirt=.45, var=.12, dust=.45)
    sd = k.seed % 999
    lift = k.each([.0, .03, .0, .05])

    def fn(P):
        Q = P.copy()
        c = np.clip((P[:, 0] / w + P[:, 1] / d - .55) / .45, 0, 1)
        Q[:, 2] += lift * c ** 2 + .006 * vnoise(P * [1, 1, 0], .25, sd) * np.clip(np.abs(P[:, 0]) / w * 4 - .8, 0, 1)
        Q[:, :2] += vnoise3(P * [1, 1, 0], .2, sd)[:, :2] * .006
        return Q
    with k.warp(fn):
        k.box((0, 0, t / 2 + .002), (w, d, t), m, .004, (16, 10, 1), inset=0)
        k.box((0, 0, .0015), (w - .01, d - .01, .003), Mat("rubber", "#1c1c1c", .8), 0, (8, 5, 1), inset=0)
        k.decal(f"mat_{k.n}", (0, 0, t + .002), (0, 0, 1), (0, 1, 0), w * .92, d * .9, mat=Mat(label=f"mat_{k.n}", rough=1, wear=.2, dirt=.4, dust=.3, tint="#b9b2a6"), off=.0007)
    k.touch((k.u(-.3, .3), -d * .5, t), .16, .35, dirt=True)
    for i in range(2):
        k.decal(f"leaf_{(k.n * 2 + i) % 10}", (k.u(-.3, .3), k.u(-.18, .18), t), (0, 0, 1), rot=k.u(0, 360), w=k.u(.05, .08), nu=3, nv=2, curl=.007, flat=True, detail=True, off=.0002)


@kind("geranium_pot", 4, {"stoop": 5, "window_sill": 4, "balcony": 3, "sidewalk_home": 2, "cafe": 1}, "plants")
def geranium_pot(k):
    r, h, st = k.each([(.12, .2, "terracotta"), (.14, .22, "glazed"), (.10, .19, "terracotta"), (.13, .22, "plastic")])
    zs, rs = pot(k, r, h, st, saucer=k.n in (0, 2))
    m = Mat("leaf", "#4f7a35", .55, wear=.1, dirt=.15, var=.1, dust=.2)
    st_ = Mat("straw", "#7f9a55", .7, wear=0, dirt=.1)
    tints = [lin(a) for a in ("#ffffff", "#dfe6d2", "#f3f0c4", "#cfe0c0")]
    col = k.each(["#c81f2b", "#e06a8c", "#e9e4e0", "#d9452a"])
    n = k.each([15, 17, 12, 16])
    for i in range(n):  # inner stalks stand, outer ones hang over the rim
        a, e = i * 137.5 + k.u(-12, 12), math.sqrt((i + .5) / n)
        c, q = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0]), rs * .75 * e
        H = (k.u(.13, .21) * (1.15 - .75 * e ** 2)) * r / .12
        tip = stem_leaves(k, c * q + [0, 0, zs], H, k.u(.05, .1) * (.4 + 1.1 * e), m, st_, 7, (.046, .046), True, tints, .003, a, .3, 0)
        if i % 3 == 0 or (k.n == 3 and i % 2):
            top = tip + c * .02 + [0, 0, k.u(.04, .075)]
            k.tube([tip, top], .0016, st_, 4, detail=True)
            flower_ball(k, top, k.u(.028, .042), col, 18)
    for i in range(3):  # dropped petals and leaves
        k.decal(f"leaf_{6 + i % 3}", (k.u(-.2, .2), k.u(-.24, -.1), 0), (0, 0, 1), rot=k.u(0, 360), w=.045, nu=2, curl=.008, flat=True, tint="#b98a5a", detail=True)


@kind("agave_pot", 3, {"stoop": 4, "balcony": 2, "sidewalk_home": 3, "yard": 2, "sidewalk_shop": 1}, "plants")
def agave_pot(k):
    if k.n == 1:  # a low bowl of rosettes
        zs, rs = pot(k, .17, .11, "cylinder", "#b9b2a4", fill=.9)
        for i, (x, y, s, t) in enumerate(((0, 0, .075, "#8fa88f"), (.09, .02, .05, "#a5939f"), (-.085, .035, .055, "#7f9f7a"), (.02, -.095, .058, "#9db3a6"), (-.06, -.07, .042, "#b58f8a"), (.055, .095, .045, "#86a06a"), (-.02, .1, .04, "#9fb0a8"))):
            m = Mat("blade", t, .55, wear=.1, dirt=.1, var=.12, dust=.15)
            for j in range(18):
                a, q = j * 137.5, (j + 1) / 18
                blade(k, (x, y, zs - .004 + (1 - q) * s * .5), a, 12 + 66 * q, s * (.35 + .65 * q), s * .42, m, 0, -.18, .1, 3, (.55, .62))
        return
    r, h, st = (.17, .27, "terracotta") if k.n == 0 else (.13, .22, "glazed")
    zs, rs = pot(k, r, h, st)
    m = Mat("blade", "#7f9a8c" if k.n == 0 else "#6f8f4a", .5, wear=.15, dirt=.15, var=.1, dust=.25)
    n, L, w = (22, .36, .085) if k.n == 0 else (17, .33, .045)
    for j in range(n):
        q = (j + 1) / n
        blade(k, (0, 0, zs + .02 * (1 - q)), j * 137.5 + k.u(-8, 8), 6 + 62 * q ** .9, L * (.6 + .45 * q) * k.u(.9, 1.08), w * (.7 + .4 * q), m, k.u(-8, 8), -.1 if k.n == 0 else .1, .24, 6, (.62, .4))


@kind("dead_plant", 3, {"stoop": 2, "sidewalk_home": 2, "kerb_bulk": 2, "balcony": 2, "alley": 1}, "plants")
def dead_plant(k):
    r, h, st = k.each([(.13, .22, "terracotta"), (.12, .22, "plastic"), (.15, .26, "glazed")])
    zs, rs = pot(k, r, h, st)
    tw = Mat("straw", "#6e5a40", .9, wear=0, dirt=.2, var=.15)
    m = Mat("leaf", "#8a6a3c", .8, wear=0, dirt=.2, var=.2)
    tints = [lin("#8f6d3d"), lin("#6f5231"), lin("#a88a55"), lin("#7d6a48")]
    for i in range(k.each([6, 9, 7])):
        a = i * 137.5
        b = (rs * .4 * math.cos(a), rs * .4 * math.sin(a), zs)
        tip = stem_leaves(k, b, k.u(.16, .42), k.u(.04, .2), m, tw, int(k.r.integers(1, 6)), (.07, .03), False, tints, .0035, a * 57, 1.1)
        for j in range(3):
            q = np.asarray(b) + (tip - np.asarray(b)) * k.u(.35, .9)
            k.tube([q, q + np.array([k.u(-.06, .06), k.u(-.06, .06), k.u(.02, .09)])], [.0018, .0006], tw, 4, detail=True)
    for i in range(6):
        leaf(k, (k.u(-.8, .8) * rs, k.u(-.8, .8) * rs, zs + .012), (k.u(-1, 1), k.u(-1, 1), .1), .06, .028, m, curl=.5, tint=tints[i % 4], nv=3)
    for i in range(3):
        k.decal(f"leaf_{i + 3}", (k.u(-.26, .26), k.u(-.26, .2), 0), (0, 0, 1), rot=k.u(0, 360), w=.07, nu=3, curl=.012, flat=True, detail=True)


def _boot(k, m, sole, h=.3, L=.27, seed=0):
    """rubber boot, toe towards -y"""
    def ring(y0, y1, w, z, sq=2.3, waist=.0):
        t = np.linspace(0, TAU, 24, endpoint=False)
        c, q = np.cos(t), np.sin(t)
        x = np.sign(c) * np.abs(c) ** (2 / sq) * w / 2
        y = (y0 + y1) / 2 + np.sign(q) * np.abs(q) ** (2 / sq) * (y1 - y0) / 2
        x = x * (1 - waist * np.exp(-((y - (y0 * .35 + y1 * .65)) / (.2 * (y1 - y0))) ** 2))
        return np.column_stack([x, y, np.full(24, z)])
    b = L * .32
    f = -L + b
    k.loft([ring(f, b, .1, 0, 2.5, .16), ring(f, b, .1, .013, 2.5, .16), ring(f + .002, b - .002, .096, .016, 2.5, .16)], sole)
    k.box((0, b - .035, .009), (.07, .06, .018), sole, .004)
    R = [ring(f + .003, b - .003, .097, .014, 2.4, .14), ring(f, b - .001, .1, .03, 2.3, .12), ring(f + .012, b - .001, .098, .052, 2.2, .1), ring(f + .05, b - .002, .092, .072, 2.1), ring(f + .1, b - .004, .086, .09, 2.0),
         ring(f + .137, b - .006, .083, .108, 2), ring(b - .118, b - .008, .084, .13, 2), ring(b - .117, b - .006, .09, .17, 2)]
    for q in np.linspace(max(.35, .085 / h), 1, 6):
        R.append(ring(b - .12 - .008 * q, b - .002 + .006 * q, .094 + .016 * q, .1 + h * q, 2))
    top = R[-1]
    c = top.mean(0)
    k.loft(R + [c + (top - c) * [.965, .965, 1], c + (top - c) * [.95, .95, 1] - [0, 0, .05], c + (top - c) * [.8, .8, 1] - [0, 0, .17]], m, (False, False), sharp=50)
    k.loft([c + (top - c) * [.8, .8, 1] - [0, 0, .17], c + (top - c) * [.3, .3, 1] - [0, 0, .18]], Mat("canvas", "#2a2a2a"), (False, True), detail=True)
    for z in (.1 + h - .012, .062):  # rim and toe band
        i = R[-2] if z > .1 else None
        if i is not None:
            k.tube(np.column_stack([(c + (top - c) * 1.01)[:, :2], np.full(24, z)]), .0035, m.but(tint=sole.tint), 5, closed=True, up=(0, 0, 1), detail=True)


@kind("rain_boots", 3, {"stoop": 5, "yard": 1, "balcony": 1}, "entrance")
def rain_boots(k):
    m = Mat("rubber", k.each(["#c8a21c", "#26432f", "#7a2230"]), .3, wear=.25, dirt=.38, var=.04)
    s = Mat("rubber", k.each(["#6b4a2a", "#1c1c1b", "#1f1f20"]), .75, wear=.4, dirt=.9)
    q = k.each([.72, 1, .95])  # a child's, a man's, a woman's
    h, L = k.each([(.2, .27), (.3, .28), (.26, .27)])
    for i, (x, rz) in enumerate(((-.075, k.u(-12, 2)), (.075, k.u(0, 18)))):
        if k.n == 1 and i:  # one has fallen over
            with k.at(.14, -.02, .052, ry=88, rz=k.u(10, 40), s_=q):
                _boot(k, m, s, h, L)
        else:
            with k.at(x, 0, 0, rz=rz, s_=q):
                with k.warp(lambda P: P + np.column_stack([.12 * np.clip(P[:, 2] - .16, 0, 1) ** 2 * 4 * (1 if i else -1), 0 * P[:, 0], 0 * P[:, 0]])):
                    _boot(k, m, s, h, L)


@kind("dog_bowl", 4, {"stoop": 3, "sidewalk_shop": 3, "cafe": 2, "yard": 1}, "pets", far=False)
def dog_bowl(k):
    water = Mat("ceramic", k.each(["#7d8486", "#4d6672", "#7d8486", "#5f2a26"]), .03, wear=0, dirt=.05, dust=0)
    if k.n == 0:  # spun steel with a rubber foot
        k.lathe(fillet([(0, .004), (.085, .004), (.105, .012), (.082, .062), (.092, .066), (.0935, .063)], [0, .004, .006, .004, .002, 0]), Mat("steel", "#c4c5c4", .24, wear=.1, dirt=.5), 32, least=10)
        k.lathe(fillet([(.09, 0), (.108, 0), (.108, .012), (.1, .014)], .002), Mat("rubber", "#1f1f1f"), 32, least=10)
        k.lathe([(0, .044), (.0885, .044)], water, 24)
        k.lathe(fillet([(.080, .06), (.06, .012), (0, .01)], .01), Mat("steel", "#b0b1b0", .3), 28)
    elif k.n == 1:  # stoneware
        m = Mat("ceramic", "#3f6078", .18, wear=.25, dirt=.4)
        k.lathe(fillet([(0, .003), (.08, .003), (.084, 0), (.09, 0), (.098, .07), (.09, .072), (.082, .015), (0, .012)], [0, .001, .002, .004, .004, .004, .012, 0]), m, 34, least=10)
        k.lathe([(0, .052), (.0885, .052)], water, 24)
        k.decal("stick_10", (0, -.095, .037), (0, -1, .05), w=.05)
    elif k.n == 2:  # two bowls in a stand
        m = Mat("paint", "#1c1c1d", .5, wear=.5, dirt=.4)
        for x in (-.12, .12):
            t = np.linspace(0, TAU, 28, endpoint=False)
            k.tube(np.column_stack([x + .094 * np.cos(t), .094 * np.sin(t), 0 * t + .15]), .004, m, 6, closed=True, up=(0, 0, 1))
            k.lathe(fillet([(0, .095), (.07, .098), (.09, .153), (.104, .155), (.104, .152), (.088, .148), (.068, .093), (0, .09)], .006), Mat("steel", "#c4c5c4", .24, dirt=.4), 28, c=(x, 0, 0))
            k.lathe([(0, .135), (.0835, .135)], water if x < 0 else Mat("soil", "#6b4527", dirt=0), 20, c=(x, 0, 0))
            for s in (-1, 1):
                q = x + (.07 if x > 0 else -.07)
                k.tube(fillet([(q, s * .062, .15), (q * 1.12, s * .075, .02), (q * 1.12, s * .075 - .0 * s, 0)], .01), .004, m, 6)
        for s in (-1, 1):
            k.tube([(-.03, s * .02, .15), (.03, s * .02, .15)], .0035, m, 6)
            k.tube([(-.205, s * .078, .012), (.205, s * .078, .012)], .0035, m, 6, detail=True)
        for i in range(14):
            k.lathe(fillet([(0, 0), (.005, 0), (.005, .006), (0, .007)], .002), Mat("soil", "#7a5230", dirt=0), 6, c=(.12 + k.u(-.05, .05), k.u(-.05, .05), .134), detail=True)
    else:  # plastic, chewed
        m = Mat("plastic", "#b8302a", .4, wear=.9, dirt=.5)
        with k.warp(lump(.006, .05, 3)):
            k.lathe(fillet([(.0, .008), (.1, .008), (.112, 0), (.118, 0), (.098, .058), (.09, .06), (.072, .016), (0, .014)], [0, .002, .002, .003, .004, .004, .01, 0]), m, 30, least=10)
        k.lathe([(0, .036), (.0795, .036)], water, 22)


def _mailer(k, x, y, z, w, h, t, label, rz=0, ship="ship_4", tint="#ffffff"):
    with k.at(x, y, z, rz=rz):
        sd = int(k.r.integers(999))
        with k.warp(lambda P: P + vnoise3(P, .09, sd, 2) * np.array([.004, .004, .009])):
            k.pillow((0, 0, t / 2), (w * .97, h * .97, t), Mat("film", "#cfccc4" if label == "mailer_0" else "#a98457", .35 if label == "mailer_0" else .8, wear=.1, dirt=.25), t * .45, (9, 12, 1), puff=.012)
            k.decal(label, (0, 0, t), (0, 0, 1), (0, 1, 0), w * .9, h * .9, rough=.35 if label == "mailer_0" else .85)
        if ship:
            k.decal(ship, (w * .08, h * .1, t + .02), (0, 0, 1), (0, 1, 0), w=.09, rot=k.u(-6, 6), off=.0012)


@kind("parcels", 4, {"stoop": 8, "office_lobby": 2, "sidewalk_shop": 1, "loading_dock": 2}, "deliveries", stack=False)
def parcels(k):
    m = Mat("cardboard", k.pick(CARD), .85, wear=.45, dirt=.25, var=.05)
    if k.n == 0:
        carton(k, .38, .28, .2, m, tape="tape_print")
        k.decal("ship_0", (.03, -.05, .21), (0, 0, 1), (0, 1, 0), rot=k.u(-5, 5) + 90, w=.1)
        with k.at(k.u(-.03, .03), .02, .206, rz=k.u(-20, 20)):
            carton(k, .24, .17, .09, m.but(tint=k.pick(CARD)), soft=.004)
            k.decal("ship_1", (0, 0, .1), (0, 0, 1), (0, 1, 0), rot=k.u(-4, 4) + 90, w=.09)
    elif k.n == 1:
        with k.at(rz=8):
            carton(k, .3, .23, .14, m, tape="tape_clear")
            k.decal("ship_2", (.05, 0, .15), (0, 0, 1), (0, 1, 0), w=.1, rot=92)
        _mailer(k, -.26, -.06, .0, .23, .32, .03, "mailer_0", 24)
    elif k.n == 2:  # a tall one with a dent, and an envelope leaning on it
        carton(k, .3, .3, .52, m, soft=.011)
        k.decal("ship_3", (0, -.15, .33), (0, -1, 0), rot=k.u(-3, 3))
        k.decal("slip_1", (0, -.15, .2), (0, -1, 0), rot=-2)
        k.decal("ink_up", (.15, 0, .3), (1, 0, 0), w=.13)
        with k.at(-.05, -.24, .0, rx=0, rz=-6):
            _mailer(k, 0, 0, 0, .21, .3, .022, "mailer_1", 90)
    else:
        for i, (w, d, h) in enumerate(((.46, .33, .13), (.36, .26, .16), (.25, .2, .1))):
            z = (0, .136, .302)[i]
            with k.at(k.u(-.03, .03), k.u(-.02, .02), z, rz=k.u(-9, 9)):
                carton(k, w, d, h, m.but(tint=k.pick(CARD)), soft=.006, tape=k.pick(["tape_print", "tape_clear"]))
                k.decal(f"ship_{(i + 3) % 6}", (w * .16, 0, h + .01), (0, 0, 1), (0, 1, 0), rot=90 + k.u(-5, 5), w=.09)
                k.decal(f"slip_{i % 3}", (-w * .2, -d / 2, h * .5), (0, -1, 0), w=.085, rot=k.u(-3, 3))


@kind("watering_can", 3, {"stoop": 3, "yard": 3, "balcony": 3, "sidewalk_home": 1}, "garden")
def watering_can(k):
    if k.n != 1:
        m = Mat("galv", "#a4a7a6", .5, .9, wear=.6, dirt=.45, scale=.45) if k.n == 0 else Mat("paint", "#3f6a52", .45, wear=.8, dirt=.45)
        r, h = (.1, .19) if k.n == 0 else (.085, .22)
        k.lathe(fillet([(0, .006), (r - .004, .006), (r - .003, 0), (r, 0), (r, .012), (r + .003, .015), (r, .018), (r * .97, h - .01), (r * .97 + .003, h - .006), (r * .97, h), (r * .97 - .002, h), (r * .95, h * .6), (0, h * .55)], .0015), m, 30, least=10)
        with k.at(0, 0, 0):  # half cover at the front
            k.prism([(r * .955 * math.cos(t), r * .955 * math.sin(t)) for t in np.linspace(math.pi, TAU, 15)], h - .004, h - .001, m, .0005)
        sp = spline([(0, -r * .9, .035), (0, -r - .1, .12), (0, -r - .2, h + .05)], 6)
        k.tube(sp, np.linspace(.021, .0115, len(sp)), m, 12)
        e, d = sp[-1], (sp[-1] - sp[-2]) / np.linalg.norm(sp[-1] - sp[-2])
        with k.at(*e, rx=math.degrees(math.acos(d[2]))):
            k.lathe(fillet([(.012, -.012), (.013, 0), (.034, .035), (.036, .037), (.034, .043), (0, .049)], .002), Mat("paint", "#a5803a", .4, .8, wear=.4) if k.n == 0 else m, 20)
        k.tube([(0, -r * .95, h * .72), (0, -r - .06, h * .72 - .02)], .004, m, 6, detail=True)
        k.tube(spline([(0, -r * .55, h), (0, -r * .5, h + .075), (0, r * .2, h + .11), (0, r * .9, h + .06), (0, r * .97, h - .01)], 5), .0065, m, 8, flat=.6)
        k.tube(spline([(0, r * .97, h * .82), (0, r + .06, h * .74), (0, r + .055, h * .4), (0, r * .98, h * .24)], 5), .0065, m, 8, flat=.6)
        k.touch((0, r + .05, h * .6), .06, 1)
    else:  # moulded plastic
        m = Mat("plastic_grain", "#2f6b46", .42, wear=.4, dirt=.4, fade=.2)
        R = []
        for z, a, b, y in ((0, .075, .1, 0), (.006, .08, .105, 0), (.09, .083, .11, 0), (.15, .076, .1, .004), (.19, .055, .075, .012), (.21, .04, .052, .018), (.222, .036, .046, .02), (.2, .03, .04, .02), (.12, .03, .04, .02)):
            c = circle(a, 20, z, 0, y, b)
            R.append(c)
        k.loft(R, m, (True, True), sharp=50)
        sp = spline([(0, -.085, .05), (0, -.17, .12), (0, -.29, .25)], 6)
        k.tube(sp, np.linspace(.026, .010, len(sp)), m, 12)
        with k.at(0, -.29, .25, rx=46):
            k.lathe(fillet([(.011, -.01), (.03, .02), (.031, .026), (0, .034)], .003), Mat("plastic", "#c8781e"), 18)
        k.tube(spline([(0, -.03, .2), (0, -.02, .285), (0, .07, .3), (0, .14, .24), (0, .13, .14), (0, .1, .07)], 5), .011, m, 10, flat=.75)


@kind("garden_hose", 4, {"yard": 5, "driveway": 3, "sidewalk_home": 2, "stoop": 1}, "garden")
def garden_hose(k):
    m = Mat("rubber", k.each(["#2f5f3a", "#3f6f86", "#7d8a3a", "#23382c"]), .42, wear=.2, dirt=.3, var=.05)
    br = Mat("paint", "#a5803a", .32, .95, wear=.3, dirt=.4)
    P, r0 = [], k.each([.2, .24, .17, .22])
    loops = k.each([7, 4, 9, 6])
    ph, x, y = 0, 0, 0
    for i in range(loops * 14):
        t = i / 14 * TAU
        L = i / 14
        ring = int(L)
        if i % 14 == 0:
            x, y, e, ph = k.r.normal(0, .014), k.r.normal(0, .014), k.u(.86, 1.12), k.u(0, 3)
            rr = r0 * k.u(.86, 1.1)
        f = (L - ring)
        lift = .008 + .0145 * (ring * .55) + .004 * math.sin(t * 2 + ph)
        P.append((x + rr * math.cos(t) * e, y + rr * math.sin(t) / e, lift if k.n != 1 else .008 + .009 * (ring % 3)))
    if k.n in (1, 3):  # the free end wanders off
        a = P[-1]
        P += [(a[0] + .14, a[1] - .05, .02), (a[0] + .3, a[1] - .2, .009), (a[0] + .34, a[1] - .38, .009), (a[0] + .2, a[1] - .46, .009)]
    P = np.concatenate([spline(np.array(P), 2)[:loops * 28], spline(np.array(P), 6)[loops * 84:]])
    k.tube(P, .0095, m, 7, caps=True)
    for e, d, long in ((P[0], P[0] - P[1], False), (P[-1], P[-1] - P[-2], True)):
        d = d / np.linalg.norm(d)
        k.tube([e - d * .01, e + d * .018, e + d * .022, e + d * .04], [.0125, .0125, .0145, .0145], br, 10, sharp=40)
        if long and k.n != 1:
            g = Mat("plastic", "#d8a21c", .4)
            k.tube([e + d * .035, e + d * .07, e + d * .13], [.013, .016, .012], g, 10)
            k.tube([e + d * .06 + [0, 0, -.0], e + d * .05 + np.array([d[1], -d[0], 0]) * .09], [.011, .009], Mat("plastic", "#232323"), 8)


@kind("broom", 4, {"stoop": 3, "sidewalk_shop": 3, "alley": 1, "driveway": 1}, "cleaning", back=True)
def broom(k):
    wood = Mat("wood", k.pick("#a98a60 #8f7350"), .6, wear=.5, dirt=.35, scale=.5)
    if k.n in (0, 2):  # corn broom
        with k.at(0, 0, 0, rx=-k.u(8, 13), ry=k.u(-7, 7)):
            st = Mat("straw", "#b59a62", .85, wear=0, dirt=.5, var=.1)
            R = []
            for z, a, b in ((0, .15, .028), (.02, .148, .032), (.12, .125, .036), (.22, .085, .034), (.28, .045, .028), (.3, .026, .024)):
                c = circle(a, 22, z, 0, 0, b)
                c[:, 2] += (np.random.default_rng(k.seed).normal(0, .012, 22) + .04 * c[:, 0]) * (z < .03)
                R.append(c)
            k.loft(R, st, sharp=50)
            for z, a, b in ((.13, .1215, .0375), (.16, .11, .037), (.19, .0985, .036)):
                k.tube(circle(a + .0015, 26, z, 0, 0, b), .0016, Mat("canvas", "#b3392c" if k.n == 0 else "#2f5a7a"), 4, closed=True, up=(0, 0, 1), detail=True)
            for i in range(26):  # loose stalks
                x = k.u(-.14, .14)
                k.tube([(x * .8, k.u(-.03, .03), .08), (x * 1.05, k.u(-.036, .036), -.0 - k.u(-.01, .008))], .0012, st, 3, caps=False, detail=True)
            k.tube([(0, 0, .27), (0, 0, .36), (0, 0, 1.36), (0, 0, 1.375)], [.021, .0125, .0125, .008], wood, 10)
            k.tube([(0, 0, .285), (0, 0, .33)], [.0225, .0145], Mat("steel", "#8b8c8c"), 12, detail=True)
    else:  # push broom / plastic broom with a dustpan
        c = k.each([None, "#b8302a", None, "#2f6fa0"])
        with k.at(0, 0, 0, rx=-k.u(8, 12), ry=k.u(-6, 6)):
            br = Mat("straw", "#33302c" if k.n == 1 else "#c9c4b0", .8, wear=0, dirt=.4)
            w = .4 if k.n == 1 else .24
            with k.warp(lambda P: P + np.column_stack([P[:, 0] * .06 * np.clip(1 - P[:, 2] / .1, 0, 1), .012 * np.sin(P[:, 0] * 60) * np.clip(1 - P[:, 2] / .09, 0, 1), 0 * P[:, 0]])):
                k.box((0, 0, .045), (w, .05, .09), br, 0, (16, 1, 3), grain=2, inset=0)
            k.box((0, 0, .105), (w + .01, .06, .035), wood if k.n == 1 else Mat("plastic", c, .4, wear=.4), .006)
            k.tube([(0, 0, .11), (0, 0, .15), (0, 0, 1.3), (0, 0, 1.31)], [.02, .012, .012, .007], wood if k.n == 1 else Mat("paint", "#d8d8d4", .4, wear=.5), 10)
        if k.n == 3:
            p = Mat("plastic", c, .4, wear=.5, dirt=.5)
            with k.at(.27, -.06, 0, rx=-14, rz=k.u(-10, 10)):
                k.box((0, 0, .13), (.24, .004, .24), p, .001, inset=0)
                for s in (-1, 1):
                    k.box((s * .118, -.022, .13), (.004, .045, .24), p, .001)
                k.box((0, -.024, .25), (.24, .05, .004), p, .001)
                k.tube(spline([(0, -.02, .25), (0, -.022, .3), (0, -.012, .37)], 3), .011, p, 8, flat=.6)


@kind("paint_tins", 4, {"driveway": 3, "kerb_bulk": 2, "construction": 3, "stoop": 1, "alley": 1}, "renovation")
def paint_tins(k):
    tin = Mat("steel", "#b9bab8", .32, 1, wear=.4, dirt=.45)

    def tin_can(i, x, y, z=0, lid=True, rz=0, tilt=0):
        r, h = .083, .19
        col = ["#7fa7b9", "#f0eee6", "#7a8f6a", "#8c3b32"][i]
        with k.at(x, y, z, rz=rz, rx=tilt):
            k.lathe(fillet([(0, .004), (r - .003, .004), (r - .001, 0), (r + .0015, 0), (r + .0015, .004), (r, .006), (r, h - .008), (r + .002, h - .004), (r + .001, h), (r - .006, h + .001), (r - .012, h - .001), (r - .012, h - .006), (r - .004, h - .012), (r - .004, .02), (0, .02)], .001), tin, 32, least=10)
            k.wrap(f"paint_{i}", r, .008, h - .01, 28, 270 - 170, 270 + 170, rough=.35, dirt=.3, wear=.3)
            wet = Mat("ceramic", col, .25, wear=.0, dirt=.2, dust=.3)
            if lid:
                k.lathe(fillet([(0, h - .003), (r - .022, h - .003), (r - .018, h + .001), (r - .011, h + .001), (r - .010, h - .003)], .001), tin.but(tint=lin("#b9bab8") * .4 + lin(col) * .6, metal=.4), 28, detail=True)
            else:
                k.lathe([(0, h * .6), (r - .0045, h * .6)], wet, 24)
                for a in range(5):  # runs over the rim
                    t = math.radians(270 + k.u(-70, 70))
                    l = k.u(.02, .11)
                    k.tube([((r + .001) * math.cos(t), (r + .001) * math.sin(t), h), ((r + .002) * math.cos(t), (r + .002) * math.sin(t), h - .01), ((r + .0015) * math.cos(t), (r + .0015) * math.sin(t), h - l)], [.004, .004, .0035], wet, 6, flat=.5, up=(math.cos(t), math.sin(t), 0), detail=True)
            a = k.u(-25, 60)
            wire = [(r * math.cos(t), -math.sin(t) * .11 * math.cos(math.radians(a)) - 0, h - .03 + math.sin(t) * .11 * math.sin(math.radians(a))) for t in np.linspace(0, math.pi, 13)]
            k.tube(wire, .0018, Mat("steel", "#8f9090"), 5, detail=True)
    n = k.n
    if n == 0:
        tin_can(0, -.1, 0, rz=20), tin_can(1, .1, .03, lid=False, rz=-15)
        with k.at(.1, .03, .194, rz=35, ry=2):  # stir stick or brush across the rim
            k.box((0, 0, .008), (.3, .028, .004), Mat("wood", "#b79c72", dirt=.1), .001)
            k.box((-.11, 0, .0085), (.09, .03, .0055), Mat("ceramic", "#f0eee6", .3, dirt=0), .002)
        k.decal("splat_3", (.02, -.13, 0), (0, 0, 1), w=.2, tint="#efeee8", rough=.35, rot=k.u(0, 360))
    elif n == 1:
        tin_can(2, -.09, .0, rz=5), tin_can(3, .1, .02, rz=40), tin_can(1, .0, .01, .1925, rz=-30)
        k.decal("splat_0", (-.02, -.16, 0), (0, 0, 1), w=.26, tint="#8c3b32", rough=.4)
    elif n == 2:  # one knocked over, dried in a puddle
        tin_can(3, 0, .0, lid=False, rz=-20)
        with k.at(.2, .05, .085, rz=60):
            with k.at(0, -.1, 0, rx=-90):
                tin_can(0, 0, 0, 0, lid=False)
        k.decal("splat_2", (.02, -.1, 0), (0, 0, 1), w=.34, tint="#7fa7b9", rough=.3)
        k.lathe(fillet([(0, .002), (.06, .002), (.064, .006), (.071, .006), (.072, 0)], .001), tin.but(tint="#8a5a50", metal=.3), 26, c=(-.16, -.1, 0))
    else:
        tin_can(1, 0, 0, lid=False)
        tr = Mat("plastic", "#24262a", .4, wear=.3, dirt=.3)
        with k.at(.26, -.02, 0, rz=12):  # roller tray and roller
            def tray(u, v):
                x, y = (u - .5) * .3, (v - .5) * .38
                e = np.maximum(np.abs(u - .5) * 2, np.abs(v - .5) * 2)
                d = np.where(v < .35, .015, .015 + (v - .35) * .075)
                return x, y, np.where(e > .94, .07, np.where(e > .86, d + (e - .86) / .08 * (.07 - d), d))
            k.grid(tray, 16, 20, tr, thick=.0025)
            k.decal("splat_3", (0, -.07, .02), (0, 0, 1), w=.24, tint="#efeee8", rough=.3)
            with k.at(0, .02, .062, ry=90, rz=8):
                k.lathe(fillet([(0, -.115), (.024, -.115), (.024, .115), (0, .115)], .006), Mat("fleece", "#e8e6df", .7, wear=0, dirt=.0), 18)
            k.tube(fillet([(.12, .02, .062), (.14, .02, .062), (.14, .11, .08), (0, .13, .085), (0, .2, .095)], .012), .003, Mat("steel", "#9b9c9c"), 6)
            k.tube([(0, .19, .094), (0, .22, .098), (0, .32, .11)], [.012, .016, .013], Mat("plastic", "#c23a22", .4), 10)
        k.decal("splat_1", (.1, -.2, 0), (0, 0, 1), w=.22, tint="#efeee8", rough=.4)


def _ladder_side(k, m, a, b, w0, w1, ch=(.06, .024)):
    """two rails from the foot line a = (y, z) to the head line b, w0 apart below and w1 above"""
    for s in (-1, 1):
        k.beam((s * w0 / 2, a[0], a[1]), (s * w1 / 2, b[0], b[1]), ch[1], ch[0], m, (0, 1, 0), .003)


@kind("step_ladder", 4, {"driveway": 3, "construction": 4, "sidewalk_shop": 2, "stoop": 1, "alley": 1}, "renovation")
def step_ladder(k):
    h, dp, wide, n = k.each([(1.72, .98, .52, 5), (1.15, .7, .46, 3), (1.6, .8, .5, 5), (.68, .44, .42, 2)])
    al = Mat("steel", "#b5b7b7", .42, .95, wear=.3, dirt=.5, var=.03)
    rail = [Mat("plastic_grain", "#c24a16", .5, wear=.6, dirt=.5, fade=.25), al, Mat("wood", "#a3845c", .7, wear=.7, dirt=.6, var=.1), Mat("paint", "#d9d6cd", .4, wear=.7, dirt=.4)][k.n]
    step = [al, al, rail, Mat("rubber", "#262626", .8, wear=.5)][k.n]
    y0, y1, top = -dp * .52, dp * .48, h - .03
    f = lambda z: y0 + (-.05 - y0) * z / top
    ch = (.065, .022) if k.n != 3 else (.026, .026)
    _ladder_side(k, rail, (y0, .02), (-.05, top), wide, wide * .66, ch)
    _ladder_side(k, rail, (y1, .02), (.06, top), wide * .94, wide * .62, (ch[0] * .7, ch[1] * .9))
    for i in range(n):
        z = top * (i + 1) / (n + 1) if k.n != 3 else (.24, .47)[i]
        w = wide + (wide * .66 - wide) * z / top
        y = f(z)
        k.box((0, y + .015, z), (w - .01, .085 if k.n != 3 else .2, .022), step, .003)
        if k.n in (0, 1):
            for j in range(5):  # grooves
                k.box((0, y - .015 + j * .015, z + .0115), (w - .04, .005, .003), step, .001, detail=True)
            for s in (-1, 1):
                k.beam((s * (w / 2 - .035), y + .01, z - .01), (s * (w / 2 - .012), y + .01, z - .07), .016, .002, al, (0, 1, 0), .0005, detail=True)
        for s in (-1, 1):
            screw(k, (s * (w / 2 + ch[1] / 2 - .002), y + .01, z), (s, 0, 0), .005)
    if k.n != 3:
        k.box((0, .005, h - .012), (wide * .66 + .05, .17, .035), Mat("plastic", "#23262b" if k.n == 0 else "#2c5f8a", .5, wear=.5, dirt=.5) if k.n < 2 else rail, .006)
        for i in range(2 if k.n < 2 else 1):
            z = top * (.32 + .34 * i)
            w = wide * .94 + (wide * .62 - wide * .94) * z / top
            k.beam((-w / 2, y1 + (.06 - y1) * z / top, z), (w / 2, y1 + (.06 - y1) * z / top, z), .03, .016, step, bev=.002)
    else:
        k.tube(fillet([(-.15, -.02, .62), (-.15, 0, .95), (.15, 0, .95), (.15, -.02, .62)], .06, 4), .012, rail, 10)
        k.box((0, 0, .66), (wide * .7, .14, .02), step, .004)
    for s in (-1, 1):  # spreaders
        z = h * .5
        w = wide + (wide * .66 - wide) * z / top
        a, b = (s * w / 2 * .93, f(z), z), (s * w / 2 * .9, y1 + (.06 - y1) * z / top, z)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z - .035)
        k.beam(a, mid, .003, .018, al, (0, 0, 1), .0006), k.beam(mid, b, .003, .018, al, (0, 0, 1), .0006)
        for y in (y0, y1):
            q = wide / 2 if y == y0 else wide * .47
            k.box((s * q, y, .016), (.034, ch[0] + .012, .032), Mat("rubber", "#1b1b1b", .85, dirt=.8), .005)
    if k.n < 2:
        k.decal("caution_2", (wide / 2 + .02, f(h * .55), h * .55), (1, 0, 0), (0, .25, 1), w=.05, h=.09) if k.n == 0 else None
        k.decal("caution_1", (0, -.08, h - .012), (0, -1, 0), w=.05)
    for i in range(5 if k.n in (0, 2) else 2):
        z = top * k.pick([1, 2, 3, 4]) / 6 if k.n != 3 else .47
        j = int(k.r.integers(n))
        z = top * (j + 1) / (n + 1) if k.n != 3 else .47
        k.decal(f"splat_{i % 6}", (k.u(-.12, .12), f(z) + .01, z + .013), (0, 0, 1), w=k.u(.1, .16), tint=k.pick("#efeee8 #7fa7b9 #c9b89a"), rough=.5, detail=True, off=.002)


@kind("bucket", 4, {"driveway": 3, "yard": 2, "construction": 3, "alley": 2, "sidewalk_shop": 1, "restaurant": 1}, "cleaning", stack=True)
def bucket(k):
    if k.n == 3:
        m = Mat("galv", "#a2a5a4", .5, .95, wear=.7, dirt=.6, scale=.5)
        with k.warp(lump(.012, .12, 5)):
            k.lathe(fillet([(0, .008), (.1, .008), (.1, 0), (.103, 0), (.112, .07), (.115, .073), (.112, .077), (.142, .25), (.147, .255), (.146, .262), (.139, .258), (.1375, .25), (.101, .02), (0, .016)], .002), m, 32, least=10)
        k.tube([(.143 * math.cos(t), -.143 * math.sin(t) * .97, .235 - .02 * math.sin(t)) for t in np.linspace(0, math.pi, 17)], .0028, m, 6)
        for s in (-1, 1):
            k.box((s * .1455, 0, .235), (.006, .034, .034), m, .002)
        return
    m = Mat("plastic", k.each(["#e6e4dc", "#d8541c", "#2f5f94"]), .45, wear=.4, dirt=.6, var=.03)
    r0, r1, h = .13, .15, .365
    at = lambda z: r0 + (r1 - r0) * z / h
    p = [(0, .006), (r0 - .006, .006), (r0 - .004, 0), (r0, 0)]
    for z in (.27, .295, .32):
        p += [(at(z) + .0005, z - .003), (at(z) + .009, z - .002), (at(z) + .009, z), (at(z) + .0005, z + .001)]
    p += [(r1 + .001, h - .012), (r1 + .006, h - .009), (r1 + .006, h), (r1 - .001, h), (r0 - .002, .01), (0, .01)]
    k.lathe(fillet(p, .0015, 1), m, 34, least=10)
    if k.n == 0:
        k.decal("sack_1", (0, -.14, .15), (0, -1, .06), w=.15, h=.18, reach=.05)
        k.lathe([(0, .2), (at(.2) - .004, .2)], Mat("concrete", "#b9b5aa", .8, dirt=.3), 24)
        with k.at(.06, .03, .2, ry=12, rx=-8):
            k.box((0, 0, .16), (.03, .006, .36), Mat("wood", "#b09468", dirt=.3), .001)
    elif k.n == 1:  # weeds and a glove
        g = Mat("blade", "#7d8a45", .6, wear=0, dirt=.2, var=.25)
        k.lathe([(0, .26), (at(.26) - .004, .26)], Mat("soil", "#4a3a28", dirt=0), 20)
        for i in range(34):
            a, q = k.u(0, 360), k.u(0, .1)
            blade(k, (q * math.cos(a), q * math.sin(a), .25), k.u(0, 360), k.u(20, 75), k.u(.15, .32), k.u(.006, .016), g, k.u(-60, 60), k.u(.2, .7), .3, 4, tint=k.pick([lin("#7d8a45"), lin("#a89a5a"), lin("#5f7a3c")]))
    else:
        k.lathe([(0, .25), (at(.25) - .004, .25)], Mat("ceramic", "#6b6a60", .05, wear=0, dirt=0), 24)
        with k.warp(lump(.008, .03, 2)):
            k.pillow((.03, -.02, .26), (.13, .09, .04), Mat("foam", "#d9b54a", .9, wear=0, dirt=.2), .008, (4, 3, 1))
    a = k.u(-20, 40)
    k.tube([((r1 + .008) * math.cos(t), -math.sin(t) * .165 * math.cos(math.radians(a)), h - .06 + math.sin(t) * .165 * math.sin(math.radians(a))) for t in np.linspace(0, math.pi, 17)], .002, Mat("steel", "#9a9b9b"), 5)
    c = np.array([0, -.165 * math.cos(math.radians(a)), h - .06 + .165 * math.sin(math.radians(a))])
    k.tube([c - [.045, 0, 0], c - [.04, 0, 0], c + [.04, 0, 0], c + [.045, 0, 0]], [.006, .0095, .0095, .006], m.but(tint="#e6e4dc"), 9)


def _bike(k, paint, r=.18, training=True, basket=False):
    ty, al = Mat("rubber", "#1d1d1d", .8, wear=.4, dirt=.8), Mat("steel", "#b5b7b8", .3, dirt=.4, wear=.3)
    bk = Mat("plastic_grain", "#1c1c1e", .55, wear=.4)
    L = r * 3.6  # along y, front at -y
    fw, rw = np.array([0, -L * .5, r]), np.array([0, L * .5 - r * .35, r])
    bb = np.array([0, L * .5 - r * 1.75, r * .95])
    st, sb = np.array([0, L * .5 - r * 1.35, r * 2.5]), None
    hd, hb = fw + [0, r * .85, r * 1.75], fw + [0, r * .62, r * 1.18]
    for c in (fw, rw):
        wheel(k, c, r, ty, al if training else Mat("paint", "#1f1f22", .5), al, 14)
    t = .014
    k.tube(spline([hb + [0, .0, .02], (hb + bb) / 2 + [0, 0, -.01], bb], 4), t * 1.25, paint, 10)
    k.tube(spline([hd - [0, 0, .02], (hd + st) / 2 + [0, 0, -r * .28], st - [0, 0, r * .55]], 4), t, paint, 10)
    k.tube([bb, st], t * 1.1, paint, 10)
    for s in (-1, 1):
        k.tube(spline([bb + [s * .012, 0, 0], bb * .5 + rw * .5 + [s * .03, 0, 0], rw + [s * .042, 0, 0]], 3), t * .62, paint, 7)
        k.tube(spline([st + [s * .008, 0, -r * .5], (st + rw) / 2 + [s * .03, 0, -r * .15], rw + [s * .042, 0, 0]], 3), t * .55, paint, 7)
        k.tube(spline([hb + [s * .012, 0, -.02], hb + [s * .036, -.004, -.05], fw + [s * .044, 0, 0]], 3), t * .8, paint if training else al, 8)
        k.tube([rw + [s * .042, 0, 0], rw + [s * .056, 0, 0]], .009, al, 8, detail=True), k.tube([fw + [s * .044, 0, 0], fw + [s * .056, 0, 0]], .009, al, 8, detail=True)
    k.tube([hb - [0, 0, .02], hd + [0, 0, .02]], t * 1.35, paint, 12)
    k.tube([hd, hd + [0, .015, r * .5]], t * .85, al, 8)
    k.tube([st - [0, 0, .01], st + [0, .012, r * .4]], t * .85, al, 8)
    c = hd + [0, .015, r * .5]
    w = r * 1.25
    P = fillet([c + [-w, .06, r * .32], c + [-w * .55, .02, r * .3], c + [-.05, 0, .0], c + [.05, 0, .0], c + [w * .55, .02, r * .3], c + [w, .06, r * .32]], .04, 3)
    k.tube(P, .0105, al, 8)
    g = Mat("rubber", paint.tint * .8 + .05 if training else "#1c1c1c", .7, wear=.2)
    for s in (-1, 1):
        e = c + [s * w, .06, r * .32]
        d = np.array([s * w * .45, .04, .0036])
        d /= np.linalg.norm(d)
        k.tube([e - d * .085, e - d * .08, e - d * .004, e + d * .006], [.012, .0155, .0155, .019], g, 10)
        if training:  # streamers
            for j in range(7):
                q = e + d * .008
                k.tube(spline([q, q + d * .05 + k.r.normal(0, .012, 3), q + d * .06 + np.array([0, 0, -.1]) + k.r.normal(0, .02, 3)], 3), .0014, Mat("plastic", k.pick("#e86aa6 #f3f0ea #8a5ad0")), 3, caps=False, detail=True)
    s0 = st + [0, .012, r * .4]
    R = []
    for y, a, z in ((-.13, .012, .0), (-.11, .02, .004), (-.05, .032, .004), (.03, .062, .006), (.08, .075, .014), (.105, .06, .018), (.115, .03, .016)):
        q = circle(1, 14)
        R.append(np.column_stack([q[:, 0] * a, np.full(14, s0[1] + y), s0[2] + .02 + z + q[:, 1] * np.where(q[:, 1] > 0, .018, .026)]))
    k.loft(R, Mat("leather", "#1d1d1f" if not training else "#e9e2e0", .5, wear=.5, dirt=.4), sharp=70)
    # crank, chain guard, pedals
    with k.at(.028, *bb[1:], ry=90):
        k.lathe(fillet([(0, 0), (r * .36, 0), (r * .36, .004), (0, .004)], .001), al, 22)
    if training:
        with k.at(.036, 0, 0, ry=0):
            a, b = bb, rw
            Q = [(a[1] - .0, a[2] + r * .42), (a[1] - r * .4, a[2]), (a[1], a[2] - r * .42), (b[1], b[2] - r * .22), (b[1] + r * .2, b[2]), (b[1], b[2] + r * .22)]
            Q = fillet(np.array(Q), .05, 4, closed=True)
            with k.frame(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
                k.prism(Q, .0, .006, paint, .0015)
    for s, a in ((1, .7), (-1, .7 + math.pi)):
        e = bb + [s * .055, r * .72 * math.cos(a), r * .72 * math.sin(a)]
        k.tube([bb + [s * .048, 0, 0], e], .0065, al, 7, flat=1)
        k.box(e + [s * .045, 0, 0], (.075, .055, .018), bk, .004)
    if training:
        for s in (-1, 1):
            q = rw + [s * .13, .02, -r + .052]
            k.tube(fillet([rw + [s * .05, 0, .02], rw + [s * .075, 0, .0], q + [-s * .02, 0, .02], q], .02), .006, al, 7)
            with k.at(*q, ry=90):
                k.lathe(fillet([(0, -.012), (.04, -.012), (.052, -.007), (.052, .007), (.04, .012), (0, .012)], .003), Mat("plastic", "#e9e6e0", .5, wear=.4, dirt=.6), 20)
    if basket:
        b = Mat("wicker", "#c9a878", .7, wear=.2, dirt=.2)
        q = hd + [0, -.12, .06]
        k.loft([circle(.08, 20, q[2] - .07, 0, q[1], .06), circle(.105, 20, q[2] + .07, 0, q[1], .08), circle(.1, 20, q[2] + .07, 0, q[1], .075), circle(.076, 20, q[2] - .062, 0, q[1], .056)], b, (True, True), sharp=50)
        k.tube(circle(.106, 22, q[2] + .072, 0, q[1], .081), .007, b, 6, closed=True, up=(0, 0, 1))


@kind("kids_bike", 4, {"stoop": 2, "sidewalk_home": 3, "driveway": 3, "yard": 2, "playground": 1, "park": 1}, "children", budget=7000)
def kids_bike(k):
    P = Mat("paint", k.each(["#d9628f", "#2a62b8", "#c9a878", "#c7331f"]), .28, wear=.7, dirt=.35, var=.03)
    if k.n == 0:
        with k.at(rz=k.u(-8, 8)):
            _bike(k, P, .175, True, True)
    elif k.n == 1:
        with k.at(0, 0, .0, ry=11):  # on its stand
            _bike(k, P, .205, False)
            k.tube([(-.03, .1, .16), (-.12, .13, .0)], .007, Mat("steel", "#9a9b9b"), 7)
    elif k.n == 2:  # plywood balance bike
        w, d = Mat("plywood", "#bd9c6a", .55, wear=.4, dirt=.3), .024
        ty, hub = Mat("rubber", "#222222", .85, dirt=.7), Mat("plastic", "#d8d4c8", .5)
        for y in (-.26, .26):
            with k.at(0, y, .15, ry=90):
                k.lathe(fillet([(0, -.012), (.115, -.014), (.115, .014), (0, .012)], .002), Mat("plastic", "#c8502a", .45, wear=.4), 28)
                t = np.linspace(0, TAU, 32, endpoint=False)
                k.tube(np.column_stack([.132 * np.cos(t), .132 * np.sin(t), 0 * t]), .018, ty, 8, closed=True, up=(0, 0, 1), simplify=False)
                k.lathe(fillet([(0, -.045), (.012, -.045), (.012, .045), (0, .045)], .003), Mat("steel", "#9b9c9c"), 10)
        with k.frame(np.array([[0, 0, 1, -d / 2], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
            body = fillet(np.array([(-.17, .2), (-.12, .2), (.0, .2), (.2, .11), (.31, .11), (.31, .19), (.2, .23), (.13, .34), (.05, .36), (.02, .28), (-.09, .34), (-.17, .42), (-.22, .4)]), .03, 3, closed=True)
            k.prism(body, 0, d, w, .003)
        for s in (-1, 1):
            k.beam((s * .035, -.27, .12), (s * .035, -.19, .47), .014, .05, w, (0, 1, 0), .003)
        k.tube([(-.17, -.17, .5), (.17, -.17, .5)], .013, w, 10)
        for s in (-1, 1):
            k.tube([(s * .1, -.17, .5), (s * .175, -.17, .5), (s * .18, -.17, .5)], [.017, .017, .02], Mat("rubber", "#1f1f1f"), 10)
        k.pillow((0, .1, .385), (.09, .2, .04), Mat("leather", "#a8432c", .55, wear=.4), .018, (3, 5, 1), puff=.006)
    else:  # dropped on the grass or pavement
        with k.at(0, 0, .155, ry=78, rz=20):
            _bike(k, P, .205, False)


def _canopy(k, m, R=.5, sag=.16, scallop=.05, wild=0.0, invert=False, seed=0):
    n = 8
    r = np.random.default_rng(seed)
    kink = r.normal(0, wild, (n + 1, 2))
    kink[n] = kink[0]

    def fn(u, v):
        a, f = u * TAU, (u * n) % 1
        i = np.minimum((u * n).astype(int), n - 1)
        g = np.sin(f * math.pi)
        rr = R * v * (1 - scallop * g * v ** 2)
        k0, k1 = kink[i], kink[i + 1]
        d = k0 * (1 - f)[:, None] + k1 * f[:, None]
        z = -sag * v ** 2 * (1 + .25 * g) * (-1 if invert else 1) - .03 * g * v ** 1.5 + d[:, 0] * v ** 2 * .3
        return rr * np.cos(a + d[:, 1] * v * .4), rr * np.sin(a + d[:, 1] * v * .4), z
    k.grid(fn, 48, 7, m, closed_u=True, sharp=50)
    rib = Mat("steel", "#6e7072", .4, dirt=.2)
    for i in range(n):
        u = np.full(9, i / n + 1e-6)
        v = np.linspace(0, 1.02, 9)
        P = np.stack(fn(u, v), -1) - [0, 0, .004]
        k.tube(P, .0016, rib, 4)
        q = P[4]
        k.tube([q, np.array([0, 0, (-.24 if not invert else .02)]) + (q - [0, 0, q[2]]) * .04], .0014, rib, 4, detail=True)
        k.lathe(fillet([(0, -.004), (.0032, -.003), (.0032, .003), (0, .004)], .001), rib, 6, c=tuple(P[-1]), detail=True)


@kind("umbrella", 4, {"stoop": 2, "bus_stop": 2, "sidewalk_shop": 2, "sidewalk_home": 1, "alley": 1}, "lost things")
def umbrella(k):
    m = Mat("canvas", k.each(["#1d1e21", "#b8302a", "#23415f", "#1d1e21"]), .7, wear=0, dirt=.3, cut=True, var=.05, scale=.6)
    st = Mat("steel", "#8d8f91", .3, wear=.2)
    if k.n in (0, 1):  # blown inside out / dropped open
        inv = k.n == 0
        with k.at(0, 0, .3 if inv else .36, rx=112 if inv else 118, ry=k.u(-10, 10), rz=k.u(-30, 30)):
            _canopy(k, m, .5, .17, .07, .5 if inv else .05, inv, k.seed)
            k.tube([(0, 0, .05), (0, 0, -.62)], .005, st, 8)
            h = spline([(0, 0, -.6), (0, 0, -.7), (.02, 0, -.735), (.05, 0, -.72), (.055, 0, -.68)], 4)
            k.tube(h, .0105, Mat("wood_finish", "#6b4526", .35) if not inv else Mat("plastic", "#1b1b1c", .4), 9)
    else:  # furled, lying down
        with k.at(0, 0, .03, ry=88, rz=k.u(0, 40)):
            def furl(u, v):
                a = u * TAU
                q = .012 + .022 * np.sin(np.clip(v * 1.15, 0, 1) * math.pi) ** .7 * (1 + .32 * np.abs(np.sin(a * 4 + v * 5)))
                return q * np.cos(a), q * np.sin(a), -.3 + v * .56
            k.grid(furl, 40, 14, m.but(cut=False), closed_u=True, solid=True, sharp=50)
            k.tube([(0, 0, -.46), (0, 0, .33)], .005, st, 8)
            k.tube([(0, 0, .28), (0, 0, .345)], [.007, .003], st, 8)
            k.tube(spline([(0, 0, -.44), (0, 0, -.56), (.022, 0, -.6), (.055, 0, -.585), (.06, 0, -.54)], 4), .011, Mat("wood_finish", "#7a4f2c", .35, wear=.4) if k.n == 2 else Mat("plastic", "#1b1b1c", .4), 9)
            k.tube(circle(.031, 14, -.03), .0035, m.but(cut=False), 5, closed=True, up=(0, 0, 1))


@kind("pumpkin", 4, {"stoop": 6, "window_sill": 1, "grocery": 2, "market": 1}, "seasonal")
def pumpkin(k):
    r, sq, col = k.each([(.15, .82, "#d9701a"), (.12, 1.05, "#cf6418"), (.17, .66, "#c9b79a"), (.14, .8, "#b8641e")])
    ribs = k.each([14, 11, 16, 13])
    rot = k.n == 3
    m = Mat("ceramic", col, .46 if not rot else .62, wear=0, dirt=.35 if not rot else .8, var=.24)
    sd = k.seed % 997
    wob = np.random.default_rng(sd).uniform(-.18, .18, ribs)

    def body(u, v):
        a, p = u * TAU, .02 + v * (math.pi - .04)
        i = np.floor(u * ribs).astype(int) % ribs
        g = 1 - np.abs(np.sin((u * ribs) * math.pi + math.pi / 2)) ** 3.2 * .17 * np.sin(p) ** .5 + wob[i] * .06
        rr = r * np.sin(p) ** .82 * g
        z = -np.cos(p) * r * sq
        z = z + r * .22 * np.exp(-(rr / (r * .33)) ** 2) * np.where(p < 1.57, 1, -1)
        P = np.stack([rr * np.cos(a), rr * np.sin(a), z], -1)
        if rot:
            t = np.clip((z + r * sq) / (2 * r * sq), 0, 1)
            P[:, 2] = -r * sq + (P[:, 2] + r * sq) * (.62 + .2 * vnoise(P, .12, sd))
            P[:, :2] *= (1.12 + .12 * np.sin(t * 3.1))[:, None]
        return P
    with k.at(0, 0, r * sq - r * .1 * 1.0, rx=k.u(-5, 5), ry=k.u(-5, 5)):
        k.grid(body, ribs * 5 if k.lod == 0 else ribs * 4, 18, m, closed_u=True, solid=True, sharp=70)
        z = r * sq * (.62 if rot else 1) - r * .24 - (r * .28 if rot else 0)
        s = Mat("straw", "#8a8a55" if not rot else "#5f5238", .85, wear=0, dirt=.3)
        t = spline([(0, 0, z - .01), (.004, 0, z + .03), (.02, .008, z + .055), (.045, .012, z + .068)], 4)
        k.tube(t, np.linspace(.019, .012, len(t)) * r / .14, s, 7, sharp=30)
        if k.n in (0, 1, 3):
            k.decal(f"jack_{[0, 1, 0, 2][k.n]}", (0, -r * .97, -r * .02), (0, -1, 0), w=r * 1.35, reach=r * .6, rough=.6, wear=0, dirt=.1, off=.0006)


@kind("skateboard", 3, {"stoop": 3, "sidewalk_home": 2, "park": 2, "sidewalk_shop": 1}, "sport")
def skateboard(k):
    L, W = .8, .205

    def deck(u, v):
        a = v * 2 - 1
        t = np.clip((np.abs(a) - .55) / .45, 0, 1) * math.pi / 2
        y = np.sign(a) * np.where(t > 0, L / 2 - .1 + .1 * np.sin(t), np.abs(a) / .55 * (L / 2 - .1))
        w = np.maximum(W * np.cos(t) * (1 - .03 * np.abs(a)), .012)
        return (u - .5) * w, y, .55 * np.clip(np.abs(y) - .265, 0, 1) ** 1.4 + .012 * (np.abs(u - .5) * 2) ** 2 * np.cos(t)
    flip = k.n != 1
    with k.at(0, 0, .058 if flip else .096, ry=180 if flip else 0, rz=k.u(-30, 30)):
        with k.at(0, 0, .0 if not flip else 0):
            k.grid(deck, 8, 26, Mat("plywood", "#b48f5c", .5, wear=.3, dirt=.3), thick=.0105)
            # grip tape above, artwork below
            k.grid(lambda u, v: (lambda a: (a[0] * .985, a[1], a[2] + .0072))(deck(u, v)), 8, 26, Mat("rubber", "#1a1a1a", .95, wear=.5, dirt=.6, cut=False), solid=False)
            art = Mat(label=f"deck_{k.n}", rough=.35, wear=.3, dirt=.3)
            k.grid(lambda u, v: (lambda a: (a[0] * .985, a[1], a[2] - .0072))(deck(1 - u, v)), 8, 26, art, solid=False)
        al, wh = Mat("steel", "#aeb0b1", .4, wear=.4, dirt=.4), Mat("plastic", k.each(["#e9e4d4", "#d8d2c0", "#e6c84a"]), .45, wear=.5, dirt=.75)
        for s in (-1, 1):
            y = s * .2
            k.box((0, y, -.012), (.056, .082, .012), Mat("rubber", "#232323", .7), .002)
            k.beam((0, y - s * .02, -.017), (0, y + s * .012, -.04), .04, .03, al, (0, 1, 0), .005)
            k.tube([(-.068, y, -.044), (-.06, y, -.044), (0, y, -.041), (.06, y, -.044), (.068, y, -.044)], [.008, .010, .014, .010, .008], al, 8)
            k.tube([(-.105, y, -.044), (.105, y, -.044)], .004, al, 6)
            for q in (-1, 1):
                with k.at(q * .085, y, -.044, ry=90):
                    k.lathe(fillet([(.008, -.015), (.012, -.016), (.025, -.016), (.0265, -.009), (.0265, .009), (.025, .016), (.012, .016), (.008, .015)], .003), wh, 20)
                    k.lathe(fillet([(0, -.0185), (.006, -.0185), (.006, .0185), (0, .0185)], .001), al, 6, detail=True)
            for q in (-1, 1):
                for j in (-1, 1):
                    k.lathe([(.004, 0), (.003, .0015), (0, .0018)], al, 6, c=(q * .02, y + j * .027, .0062), detail=True)
