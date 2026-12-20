"""What stands about in the street: bikes, scooters, carts, dumpsters, barriers, signs on sticks."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import bag, book, bulge, carton, caster, crumple, lump, screw, shelf_book, wheel

CHROME = Mat("steel", "#b4b7b9", .28, wear=.2, dirt=.35)
BLACK = Mat("plastic", "#17181a", .5, wear=.4, dirt=.5)
RUB = Mat("rubber", "#1b1b1c", .85, wear=.1, dirt=.6)
GALV = Mat("galv", "#a2a5a3", .45, wear=.3, dirt=.5)


def netting(k, q, label, m=None, detail=False):
    """a net (a label that repeats) over the quad q: corners at lower left, lower right, upper right, upper left"""
    a, b, c, d = (np.asarray(p, float) for p in q)
    su, sv = LABELS[label]["m"]
    w, h = (np.linalg.norm(b - a) + np.linalg.norm(c - d)) / 2, (np.linalg.norm(d - a) + np.linalg.norm(c - b)) / 2
    eu, ev = np.unique(np.append(np.arange(0, w / su, 1), w / su)), np.unique(np.append(np.arange(0, h / sv, 1), h / sv))
    eu, ev = eu[np.append(True, np.diff(eu) > .02)], ev[np.append(True, np.diff(ev) > .02)]
    V, F, U = [], [], []
    for i in range(len(eu) - 1):
        for j in range(len(ev) - 1):
            n = len(V)
            for x, y in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                s, t = eu[x] * su / w, ev[y] * sv / h
                V.append((a * (1 - s) + b * s) * (1 - t) + (d * (1 - s) + c * s) * t)
            F.append([n, n + 1, n + 2, n + 3])
            p, r = min(1, eu[i + 1] - eu[i]), min(1, ev[j + 1] - ev[j])
            U += [(0, 0), (p, 0), (p, r), (0, r)]
    k.add(V, F, m or Mat(label=label, rough=.4, metal=.8, wear=0, dirt=.3), U, solid=False, detail=detail)


# ------------------------------------------------------------------ on two wheels
def bicycle(k, paint, style, rim, tyre=.017, fenders=False, basket=False, rack=False, front=True, saddle=True, crate=False, lock=False, lamp=False):
    """along x, front wheel at -x, wheels on z = 0"""
    r = .335
    al = CHROME if style != "fixie" else Mat("steel", "#3a3c3e", .35, wear=.6)
    ty = Mat("rubber", "#1c1c1d" if style != "city" else "#b9a98a", .85, wear=0, dirt=.6)
    R, F, BB = np.array([.51, 0, r]), np.array([-.51, 0, r]), np.array([.075, 0, .275])
    ST, HT, HB = np.array([.215, 0, .76]), np.array([-.315, 0, .80]), np.array([-.362, 0, .655])
    if style == "city":
        ST, HT, HB = np.array([.2, 0, .68]), np.array([-.30, 0, .86]), np.array([-.352, 0, .70])
    for c, on in ((R, True), (F, front)):
        if on:
            wheel(k, c, r, ty, rim, al, 20, "y", tyre)
    tr = .0165 if style != "road" else .0145
    j = lambda a, b, t: a + (b - a) * t
    k.tube([BB, ST], tr, paint, 10), k.tube([HB + [0, 0, -.01], HT + [0, 0, .01]], tr + .004, paint, 12)
    if style == "city":  # step-through: two curved tubes
        k.tube(spline([HT + [.01, 0, -.03], [-.18, 0, .58], [.0, 0, .42], [.13, 0, .45]], 5), tr * .8, paint, 9), k.tube(spline([HB + [.01, 0, .02], [-.22, 0, .42], [-.06, 0, .30], BB], 5), tr, paint, 9)
    else:
        k.tube([ST + [-.01, 0, -.02], HT + [.008, 0, -.025]], tr * .92, paint, 10), k.tube([BB, HB + [.008, 0, .03]], tr * 1.15, paint, 10)
    for s in (-1, 1):
        y = np.array([0, s, 0])
        k.tube([BB + y * .02 + [.02, 0, 0], BB + y * .045 + [.12, 0, .01], R + y * .062], .0085, paint, 7), k.tube([ST + y * .014 + [0, 0, -.03], R + y * .062], .0075, paint, 7)
        k.tube(spline([HB + y * .035 + [-.008, 0, -.03], F + y * .05 + [.09, 0, .22], F + y * .05 + [.035, 0, .06], F + y * .052], 4), .0105, paint, 8)
    k.tube([HB + [-.008, -.045, -.028], HB + [-.008, .045, -.028]], .013, paint, 8)
    # the drive: ring, cranks, pedals, chain
    a = math.radians(k.u(20, 80))
    for sd in (-1, 1):
        e = BB + np.array([math.cos(a) * .17, 0, math.sin(a) * .17]) * sd + [0, -.062 * sd, 0]
        k.beam(BB + [0, -.055 * sd, 0], e, .022, .011, al, (0, 1, 0), .003), k.box(e + [0, -.05 * sd, 0], (.085, .075, .022), BLACK, .005)
    with k.frame([[1, 0, 0, BB[0]], [0, 0, 1, -.045], [0, 1, 0, BB[2]], [0, 0, 0, 1]]):
        q = circle(.088, 30)[:, :2]
        q = q * (1 + .03 * (np.arange(30) % 2))[:, None]
        k.prism(q, -.0015, .0015, al, 0, holes=[circle(.07, 14)[:, :2]]), k.lathe(fillet([(0, -.03), (.02, -.03), (.02, .012), (0, .012)], .003), al, 12)
        for i in range(5):
            k.beam((0, 0, 0), (.074 * math.cos(i * TAU / 5), .074 * math.sin(i * TAU / 5), 0), .014, .003, al, (0, 0, 1), 0)
    ch = Mat("rust", "#4a4038", .6, .7, wear=.4, dirt=.6)
    for s, z in ((1, .088), (-1, .088)):
        k.beam(BB + [0, -.045, s * z], R + [0, -.045, s * .036], .006, .008, ch, (0, 1, 0), 0)
    with k.at(*(R + [0, -.045, 0]), rx=90):
        k.lathe(fillet([(0, -.012), (.03, -.012), (.04, .0), (.03, .008), (0, .008)], .002), ch, 16)
    # seat
    sp = j(BB, ST, 1.0) + (ST - BB) / np.linalg.norm(ST - BB) * (.16, .15, .12, .1, .14, .15)[k.n]
    k.tube([ST, sp], .0135, al, 10), k.lathe(fillet([(tr + .003, -.01), (tr + .003, .012), (.012, .012)], .002), al, 12, c=tuple(ST))
    if saddle:
        sm = Mat("leather", "#6a3f24" if style in ("city", "road") else "#1a1a1b", .5, wear=.7, dirt=.3)
        w = .19 if style == "city" else .145

        def seat(u, v):
            x = v * .27 - .15
            hw = (.022 + (w / 2 - .022) * np.clip((x + .02) / .1, 0, 1) ** 1.3) * np.sqrt(np.clip(1 - ((x - .04) / .085) ** 2 * (x > .04), .05, 1))
            a = (u - .5) * 2
            return sp[0] + x, a * hw, sp[2] + .055 - .03 * np.abs(a) ** 2.5 - .012 * np.sin((v) * math.pi) + .012 * v
        k.grid(seat, 8, 9, sm, thick=.012)
        for s in (-1, 1):
            k.tube([(sp[0] - .1, s * .012, sp[2] + .03), (sp[0] - .03, s * .02, sp[2] + .005), (sp[0] + .04, s * .022, sp[2] + .005), (sp[0] + .085, s * .035, sp[2] + .04)], .0035, al, 5)
    # bars
    up = (HT - HB) / np.linalg.norm(HT - HB)
    B = HT + up * (.05 if style != "city" else .13) + [-.07 if style != "city" else -.03, 0, 0]
    k.tube([HT, HT + up * (.05 if style != "city" else .13)], .013, al, 10), k.tube([HT + up * (.045 if style != "city" else .125), B], .014, al, 9)
    grip = Mat("leather", "#6a3f24", .6, wear=.5) if style == "city" else Mat("rubber", "#1d1d1e", .8, dirt=.3) if style != "road" else Mat("rubber", "#e4e0d6", .8, dirt=.6)
    for s in (-1, 1):
        if style == "road":
            P = spline([B, B + [0, s * .15, 0], B + [-.01, s * .2, 0], B + [-.08, s * .21, -.012], B + [-.1, s * .212, -.07], B + [-.05, s * .215, -.125], B + [.03, s * .216, -.128]], 5)
            k.tube(P[:7], .012, al, 8), k.tube(P[6:], .0155, grip, 9)
            k.tube([P[14] + [-.01, 0, .0], P[14] + [-.045, 0, .02], P[14] + [-.055, 0, -.02], P[14] + [-.045, 0, -.1]], [.013, .014, .006, .005], BLACK, 7)
            le = P[14] + [-.045, 0, .02]
        elif style == "city":
            P = spline([B, B + [-.02, s * .1, .03], B + [.03, s * .24, .05], B + [.17, s * .29, .03]], 5)
            k.tube(P, .011, al, 8), k.tube(P[-5:], .0165, grip, 9)
            k.tube([P[-6], P[-6] + [-.03, s * .02, -.015], P[-2] + [-.03, s * .035, -.02]], .004, al, 6)
            le = P[-6]
        else:
            w = .2 if style == "fixie" else .3
            k.tube([B, B + [0, s * w * .4, 0], B + [.02, s * w, .0]], .0125, al, 8), k.tube([B + [.02 * .6, s * w * .62, 0], B + [.02, s * w, 0]], .0165, grip, 9)
            le = B + [.01, s * w * .55, 0]
            k.tube([le, le + [-.035, s * .02, -.012], le + [-.03, s * .1, -.02]], .0045, BLACK, 6)
        k.tube(spline([le + [-.01, 0, 0], le + [-.09, -s * .06, .02], HB + [-.09, s * .02, .1], HB + [-.03, s * .02, -.04]], 5), .0022, BLACK, 4, detail=True)
    # brakes, reflectors
    for c, z in ((HB + [-.03, 0, -.04], 0), (ST + [.075, 0, -.1], 0)):
        k.box(c, (.02, .07, .022), al, .005, detail=True)
    k.box(R + [(r + .024) * math.cos(.5), 0, (r + .024) * math.sin(.5)] if fenders else sp + [.03, 0, -.05], (.016, .04, .046), Mat("plastic", "#b3150f", .25, wear=0), .004)
    if fenders:
        fm = paint.but(tint=paint.tint * .95)
        for c, a0, a1 in ((R, -8, 158), (F, 30, 165)):
            t = np.radians(np.linspace(a0, a1, 18))
            k.grid(lambda u, v, c=c, t=t: (c[0] + (r + .018 - .014 * (np.abs(u - .5) * 2) ** 2) * np.cos(np.interp(v, np.linspace(0, 1, 18), t)), (u - .5) * .056, c[2] + (r + .018 - .014 * (np.abs(u - .5) * 2) ** 2) * np.sin(np.interp(v, np.linspace(0, 1, 18), t))), 4, 16, fm, thick=.0012)
        for s in (-1, 1):
            k.tube([R + [0, s * .06, 0], R + [(r + .01) * math.cos(.1), s * .026, (r + .01) * math.sin(.1)]], .002, al, 4), k.tube([F + [0, s * .05, 0], F + [(r + .01) * math.cos(2.8), s * .026, (r + .01) * math.sin(2.8)]], .002, al, 4)
    if rack or crate:
        z = 2 * r + .045
        for s in (-1, 1):
            k.tube(fillet([(.27, s * .03, z - .02), (.33, s * .06, z), (.72, s * .06, z), (.72, 0, z)], .03), .005, al, 6), k.tube([(.62, s * .06, z), R + [.01, s * .065, .02]], .0045, al, 6)
        for x in (.38, .5, .62):
            k.tube([(x, -.06, z), (x, .06, z)], .004, al, 5)
    if crate:
        from recipes_shop import crate_shell
        with k.at(.52, 0, 2 * r + .05, rz=2):
            crate_shell(k, Mat("plastic", "#2b5fa0", .5, wear=.6, dirt=.5))
        k.tube([(.4, -.17, 2 * r + .2), (.52, -.05, 2 * r + .33), (.66, .16, 2 * r + .2)], .004, Mat("rubber", "#b8342a", .8), 5)
    if basket:
        w = Mat("wicker", "#a97c48", .85, wear=.3, dirt=.35)
        c = B + [-.17, 0, -.10]
        k.loft([[(c[0] + x * s, c[1] + y * s, c[2] + z) for x, y in rrect(.26, .34, .06, 3)] for s, z in ((.78, -.11), (.8, -.105), (.92, .0), (1, .1), (1.02, .115), (.98, .118), (.95, .1), (.86, 0), (.75, -.095))], w, sharp=50)
        k.tube(np.column_stack([rrect(.265, .345, .06, 3) + c[:2], np.full(16, c[2] + .115)]), .009, w, 7, closed=True, up=(0, 0, 1))
        k.decal("news_1", tuple(c + [0, 0, -.09]), (0, 0, 1), (0, 1, 0), w=.16, h=.2, flat=True, rot=20)
    if lamp:
        with k.at(*(HT + [-.075, 0, -.05]), ry=-90):
            k.lathe(fillet([(0, -.045), (.02, -.04), (.034, .0), (.036, .02), (.033, .022), (0, .018)], .004), CHROME, 18)
            k.lathe([(.032, .0215), (0, .026)], Mat("ceramic", "#e9e4d2", .08, wear=0), 14)
    if lock:  # a U-lock round the seat tube and the rear wheel
        k.tube(fillet([(.24, -.03, .56), (.24, -.09, .56), (.36, -.09, .56), (.36, .05, .56)], .03), .009, Mat("rubber", "#1a1a1c", .6), 8)


@kind("bicycle", 6, {"sidewalk_shop": 6, "cafe": 4, "sidewalk_home": 3, "stoop": 1, "alley": 2, "park": 2, "office_lobby": 1}, "bikes", scale=(1, 1), budget=8000)
def bicycle_(k):
    rim = Mat("steel", "#a9acad", .35, wear=.2, dirt=.4)
    if k.n == 0:
        with k.at(rx=7):
            bicycle(k, Mat("paint", "#7fb3a4", .3, wear=.5, dirt=.35), "city", rim, .021, True, True, True, lamp=True)
            k.tube([(.2, -.03, .28), (.26, -.13, .02)], .008, CHROME, 7)
    elif k.n == 1:
        with k.at(rx=6):
            bicycle(k, Mat("paint", "#2456a8", .25, wear=.4, dirt=.3), "road", rim, .0135, lock=True)
            k.tube([(.1, -.04, .2), (.13, -.12, .02)], .007, CHROME, 7)
    elif k.n == 2:
        with k.at(rx=6):
            bicycle(k, Mat("plastic", "#1b1c1e", .6, wear=.5, dirt=.3), "fixie", Mat("paint", "#d4451c", .3, wear=.3, dirt=.3), .0145, lock=True)
            k.tube([(.1, -.04, .2), (.13, -.12, .02)], .007, BLACK, 7)
    elif k.n == 3:  # stripped: no front wheel, no saddle, down on its fork
        with k.at(0, 0, .0, rx=5):
            with k.at(.51, 0, .335, ry=-18.5):
                with k.at(-.51, 0, -.335):
                    bicycle(k, Mat("rust", "#7a4a35", .8, .3, wear=.3, dirt=.5), "fixie", Mat("rust", "#7a6252", .8, .4), .017, front=False, saddle=False)
    elif k.n == 4:  # crate on the back
        with k.at(rx=7):
            bicycle(k, Mat("paint", "#c9a227", .35, wear=.8, dirt=.45), "flat", rim, .024, crate=True, lamp=True)
            k.tube([(.2, -.03, .28), (.26, -.13, .02)], .008, CHROME, 7)
    else:  # fallen over
        with k.at(0, 0, .19, rx=80):
            bicycle(k, Mat("paint", "#a8302a", .35, wear=.7, dirt=.4), "flat", rim, .02, fenders=True)


@kind("rental_scooter", 4, {"sidewalk_shop": 5, "sidewalk_home": 3, "bus_stop": 3, "cafe": 1, "park": 1}, "bikes", scale=(1, 1))
def rental_scooter(k):
    i = k.each([0, 1, 2, 0])
    body = Mat("plastic", ("#6bd04a", "#e9e6dd", "#1b1d20")[i], .4, wear=.6, dirt=.5, fade=.15)
    dk = Mat("plastic", ("#1c1d1f", "#d9502a", "#1c1d1f")[i], .5, wear=.6, dirt=.5)
    with k.at(**(dict(rx=9) if k.n != 3 else dict(rx=84, z=.1, rz=25))):
        for x, r in ((-.46, .125), (.42, .115)):
            with k.at(x, 0, r, rx=90):
                t = np.linspace(0, TAU, 28, endpoint=False)
                k.tube(np.column_stack([(r - .024) * np.cos(t), (r - .024) * np.sin(t), 0 * t]), .024, RUB, 9, closed=True, up=(0, 0, 1), simplify=False)
                k.lathe(fillet([(0, -.03), (.035, -.03), (.05, -.02), (r - .036, -.014), (r - .036, .014), (.05, .02), (.035, .03), (0, .03)], .004), dk, 22)
        # deck
        k.prism(fillet(np.array([(-.3, -.05), (-.2, -.085), (.24, -.085), (.33, -.05), (.33, .05), (.24, .085), (-.2, .085), (-.3, .05)]), .03, 3, closed=True), .1, .155, body, .012)
        k.prism(fillet(np.array([(-.24, -.04), (-.18, -.07), (.22, -.07), (.28, -.04), (.28, .04), (.22, .07), (-.18, .07), (-.24, .04)]), .02, 2, closed=True), .155, .1585, Mat("rubber", "#26272a", .95, wear=.4, dirt=.8), .001)
        for y in np.arange(-.05, .051, .02):
            k.box((.01, y, .1592), (.42, .008, .0016), Mat("rubber", "#1a1b1d", .95, dirt=.7), 0, detail=True)
        for s in (-1, 1):
            k.decal(f"scoot_{i}", (.02, s * .0855, .128), (0, s, 0), w=.38, flat=True, rough=.4, wear=.4)
        k.tube([(.31, 0, .13), (.42, 0, .235), (.52, 0, .23)], [.03, .022, .012], dk, 9, flat=.35, up=(0, 1, 0))
        for s in (-1, 1):
            k.beam((.3, s * .045, .125), (.42, s * .045, .115), .03, .012, dk, (0, 1, 0), .003), k.beam((-.46, s * .047, .125), (-.44, s * .047, .31), .034, .012, dk, (0, 1, 0), .003)
        # neck, stem, bar
        k.tube([(-.28, 0, .125), (-.36, 0, .18), (-.405, 0, .33)], [.045, .04, .034], body, 12), k.box((-.445, 0, .305), (.05, .115, .05), dk, .012)
        top = np.array([-.27, 0, 1.12])
        k.tube([(-.43, 0, .27), (-.408, 0, .40), (-.40, 0, .43), top], [.034, .034, .027, .026], body, 14)
        k.box((-.4, 0, .66), (.035, .055, .24), dk, .012)
        k.decal(f"scoot_{i}", (-.365 - .058 + .002, 0, .66), (-1, 0, .1), (0, 1, 0), w=.2, flat=True, rough=.4)
        k.tube([top + [0, -.24, -.005], top + [-.012, -.1, .012], top + [-.012, .1, .012], top + [0, .24, -.005]], .0125, dk, 9)
        for s in (-1, 1):
            k.tube([top + [-.004, s * .135, .005], top + [0, s * .25, -.006]], .018, RUB, 10)
            k.tube([top + [-.01, s * .12, .008], top + [-.045, s * .13, 0], top + [-.05, s * .2, -.012]], .0055, BLACK, 6)
        k.box(top + [-.02, 0, .03], (.055, .1, .04), dk, .012), k.box(top + [-.013, 0, .0515], (.035, .07, .002), Mat("ceramic", "#0d1216", .08), .0005)
        k.tube(spline([top + [-.05, .1, -.01], top + [-.12, .04, -.12], (-.42, .02, .8), (-.41, .02, .5)], 5), .003, BLACK, 5)
        with k.at(*(top + [-.05, 0, -.04]), ry=-90):
            k.lathe(fillet([(0, 0), (.02, 0), (.018, .016), (0, .02)], .003), Mat("ceramic", "#e9e6da", .1), 14)
        k.tube([(.0, -.06, .1), (-.02, -.13, .012), (-.05, -.135, .0)], .007, GALV, 7)
        k.decal(f"stick_{k.each([2, 5, 8, 9])}", (-.3 - .028, -.0265, .95), (0, -1, 0), w=.04, flat=True, rot=k.u(-20, 20))


# ------------------------------------------------------------------ carts and skips
@kind("shopping_cart", 4, {"grocery": 4, "alley": 5, "parking_lot": 6, "encampment": 3, "bus_stop": 1, "kerb_bulk": 1}, "carts", scale=(1, 1), budget=8000)
def shopping_cart(k):
    ch = Mat("steel", "#b0b3b4", .32, wear=.3, dirt=.45) if k.n != 2 else Mat("rust", "#8a6a55", .7, .6, wear=.6, dirt=.5)
    pl = Mat("plastic", k.each(["#c4261d", "#1f5fa8", "#2a7a4a", "#c4261d"]), .45, wear=.7, dirt=.4)
    net = Mat(label="wiremesh", rough=.35, metal=.85, wear=0, dirt=.35, tint="#ffffff" if k.n != 2 else "#b98a6a")
    tip = k.n == 1
    with k.at(**(dict(rx=86, z=.29, rz=18) if tip else {})):
        # basket: front end is narrower; the pusher stands at +x
        zb, zt = .50, .98
        A = lambda x, y, z: np.array([x, y, z])
        b = [A(-.44, -.17, zb + .06), A(.34, -.22, zb), A(.34, .22, zb), A(-.44, .17, zb + .06)]
        t = [A(-.56, -.20, zt - .10), A(.42, -.29, zt), A(.42, .29, zt), A(-.56, .20, zt - .10)]
        netting(k, [b[0], b[1], t[1], t[0]], "wiremesh", net), netting(k, [b[2], b[3], t[3], t[2]], "wiremesh", net)
        netting(k, [b[3], b[0], t[0], t[3]], "wiremesh", net), netting(k, [b[1], b[2], t[2] - [0, 0, .06], t[1] - [0, 0, .06]], "wiremesh", net), netting(k, [b[3], b[2], b[1], b[0]], "wiremesh", net)
        k.tube(fillet([*t, t[0]], [0, .04, .04, .06, 0]), .0055, ch, 8), k.tube([*b, b[0]], .004, ch, 6)
        for f in (.36, .7):
            q = [p + (r - p) * f for p, r in zip(b, t)]
            k.tube([q[1], q[0], q[3], q[2]], .0032, ch, 5)
        for p, q in zip(b, t):
            k.tube([p, q], .0035, ch, 5)
        # the seat flap
        netting(k, [A(.27, -.2, zt - .25), A(.27, .2, zt - .25), A(.33, .25, zt - .02), A(.33, -.25, zt - .02)], "wiremesh", net)
        k.box((.31, 0, zt - .25), (.1, .36, .004), pl, .001)
        # handle
        for s in (-1, 1):
            k.tube(fillet([A(.42, s * .285, zt), A(.52, s * .285, zt + .05), A(.53, s * .27, zt + .05)], .02), .009, ch, 8)
            k.tube(fillet([A(.42, s * .28, zt - .02), A(.44, s * .27, .52), A(.42, s * .26, .17), A(-.44, s * .13, .17), A(-.5, s * .12, .2)], .06), .0115, ch, 9)
            k.tube([A(-.40, s * .14, .17), A(-.30, s * .18, zb + .05)], .009, ch, 8)
            k.box((.53, s * .275, zt + .05), (.03, .03, .045), pl, .006)
        k.tube([A(.53, -.28, zt + .05), A(.53, .28, zt + .05)], .013, pl, 10), k.tube([A(-.5, -.12, .2), A(-.5, .12, .2)], .0115, ch, 8)
        for x in (.2, -.1, -.36):
            w = .26 - (.42 - x) * .15
            k.tube([A(x, -w, .175), A(x, w, .175)], .005, ch, 6)
        for x, y in ((.4, -.255), (.4, .255), (-.42, -.135), (-.42, .135)):
            if k.n == 1 and x < 0 and y > 0:
                continue
            with k.at(x, y, .165, rz=k.u(-50, 50) if x < 0 else 0):
                k.box((0, 0, -.012), (.05, .036, .012), GALV, .002), [k.beam((0, s * .017, -.012), (.02, s * .017, -.105), .03, .003, GALV, (0, 1, 0), 0) for s in (-1, 1)]
                with k.at(.02, 0, -.105, rx=90):
                    k.lathe(fillet([(0, -.013), (.03, -.012), (.058, -.013), (.06, -.008), (.06, .008), (.058, .013), (.03, .012), (0, .013)], .003), Mat("rubber", "#55575a", .7, dirt=.8), 18)
        k.decal("tag_4" if k.n != 3 else "stick_4", (.545, 0, zt + .05), (1, 0, .2), w=.05, flat=True, detail=True)
        if k.n in (2, 3):  # loaded
            fl = Mat("film", ("#1a1a1c", "#e4e2dc")[k.n == 3], .35, wear=0, dirt=.3)
            bag(k, (.1, 0, zb + .05), .21, .46, fl, 5 + k.n, n=(34, 18)), bag(k, (-.27, .02, zb + .08), .17, .36, Mat("film", "#3a5a78" if k.n == 2 else "#1a1a1c", .4, wear=0, dirt=.3), 9, n=(30, 16))
            k.pillow((-.05, 0, .235), (.6, .28, .1), Mat("canvas", "#6a705a" if k.n == 2 else "#8a5a4a", .95, wear=0, dirt=.5, var=.12), .045, (9, 5, 1), noise=.02)
            if k.n == 2:
                with k.at(.05, -.05, zt - .02, 10, 5, 20):
                    k.box((0, 0, .06), (.42, .3, .012), Mat("cardboard", "#b08a5a", .95, dirt=.5), 0)
                k.tube(spline([(.3, -.3, zt), (.0, -.26, zt + .12), (-.3, .0, zt + .05), (-.4, .22, zt - .05)], 5), .004, Mat("rubber", "#2a62a8", .7), 5)
            else:
                k.tube([(.38, -.2, zb + .1), (-.1, -.12, 1.32)], .012, Mat("wood", "#a5814f", .8, wear=.5), 8)
                crumple(k, (-.08, .14, zb + .42), .09, "#c9b48c")


@kind("dumpster", 4, {"alley": 8, "loading_dock": 6, "construction": 2, "parking_lot": 2}, "bins", scale=(1, 1), budget=8000, back=False)
def dumpster(k):
    W, D, H = k.each([(1.85, 1.05, 1.05), (1.85, 1.3, 1.25), (1.85, .85, .8), (1.85, 1.1, 1.1)])
    m = Mat("paint", k.each(["#2f5d8a", "#3b6a4a", "#5a4a3c", "#2b2d30"]), .5, wear=.75, dirt=.8, fade=.35, scale=1.2)
    st, zb = m.but(tint=m.tint * .85), .17
    hb = H * .84  # height of the front edge; the back is higher
    sec = lambda x, i=0.0: [(x, -D / 2 + .08 + i, zb + i), (x, D / 2 - i, zb + i), (x, D / 2 - i, zb + H), (x, -D / 2 + i, zb + hb)]
    dent = lambda P: P + np.column_stack([0 * P[:, 0], (vnoise(P * [1, 0, 1], .33, 3 + k.n, 2) - .5) * .05 * (P[:, 1] < 0) * np.clip(1 - np.abs(P[:, 0]) / (W / 2), 0, 1) ** .5, 0 * P[:, 0]])
    with k.warp(dent):  # open shell of plates
        t = .006
        for s in (-1, 1):
            with k.frame([[0, 0, 1, s * (W / 2 - t / 2)], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]):
                k.prism([(p[1], p[2]) for p in sec(0)], -t / 2, t / 2, m, 0)
        k.grid(lambda u, v: ((u - .5) * W, -D / 2 + .08 * (1 - v), zb + hb * v), 12, 5, m, thick=t), k.grid(lambda u, v: ((.5 - u) * W, D / 2 + 0 * u, zb + H * v), 6, 4, m, thick=t)
        k.box((0, .04, zb + .003), (W, D - .08, .006), m, 0, (4, 3, 1))
        e = .03
        for s in (-1, 1):  # rim and ribs
            k.beam((s * (W / 2 + .01), -D / 2, zb + hb), (s * (W / 2 + .01), D / 2, zb + H), .05, .045, st, (0, 0, 1), .004)
            for y, z in ((-D * .16, 0), (D * .2, 0)):
                k.box((s * (W / 2 + .012), y, zb + H * .44), (.03, .05, H * .82), st, .003)
        k.box((0, -D / 2 - .012, zb + hb), (W + .06, .045, .05), st, .004, (4, 1, 1)), k.box((0, D / 2 + .012, zb + H), (W + .06, .045, .05), st, .004, (4, 1, 1))
        for x in (-W * .28, 0, W * .28):
            k.beam((x, -D / 2 + .065, zb + .02), (x, -D / 2 - .006, zb + hb), .05, .03, st, (0, 1, 0), .003)
    for s in (-1, 1):  # pockets for the truck's forks
        with k.at(s * (W / 2 + .07), -.02, zb + H * .56):
            for a, b in (((0, 0, .055), (.1, D * .62, .008)), ((0, 0, -.055), (.1, D * .62, .008)), ((s * .048, 0, 0), (.008, D * .62, .11))):
                k.box(a, b, st, .001)
        for y in (-D * .3, D * .32):
            with k.at(s * (W / 2 - .15), y, zb, rz=k.u(0, 360)):
                k.box((0, 0, -.008), (.11, .1, .014), GALV, .002), [k.beam((0, q * .035, -.01), (.035, q * .035, -.1), .05, .005, GALV, (0, 1, 0), 0) for q in (-1, 1)]
                with k.at(.035, 0, -.1, rx=90):
                    k.lathe(fillet([(0, -.022), (.066, -.022), (.07, -.014), (.07, .014), (.066, .022), (0, .022)], .004), Mat("rubber", "#3a3a3a", .8, dirt=.8), 16)
    lid = Mat("plastic_grain", "#1d1e20", .55, wear=.4, dirt=.6, fade=.4)
    slope = math.degrees(math.atan2(H - hb, D))
    full = k.n in (1, 3)
    for i, s in enumerate((-1, 1)):
        op = k.each([(0, 0), (16, 9), (0, 205), (0, 24)])[i]
        with k.at(s * W / 4, D / 2 + .01, zb + H + .035, rx=slope - op):
            with k.warp(lambda P: P - np.column_stack([0 * P[:, 0], 0 * P[:, 0], .02 * np.sin(np.clip(-P[:, 1] / D, 0, 1) * math.pi) * (1 if op else .4)])):
                k.box((0, -D / 2 - .03, 0), (W / 2 - .012, D + .08, .012), lid, .004, (5, 6, 1))
                for x in (-.28, 0, .28):
                    k.box((x, -D / 2 - .03, .012), (.05, D - .1, .02), lid, .008, (1, 6, 1))
            k.tube([(-.36, 0, 0), (.36, 0, 0)], .014, GALV, 8)
    if full:
        for i in range(4):
            x = (-.62, -.2, .3, .68)[i]
            bag(k, (x, k.u(-.15, .05), zb + hb - .3), .27, .5, Mat("film", ("#19191b", "#e2e0da", "#19191b", "#24262a")[i], .35, wear=0, dirt=.3), 20 + i + k.n, n=(30, 16))
        with k.at(.52, -.2, zb + hb + .03, 14, -12, 30):
            carton(k, .42, .3, .26, Mat("cardboard", "#b08c5e", .95, wear=.4, dirt=.4), "open", .02)
    k.decal(f"cartstamp_{k.each([0, 0, 2, 0])}", (-W * .14, -D / 2 + .03, zb + hb * .6), (0, -1, -.07), w=.42, reach=.12, rough=.7, wear=.6)
    k.decal(f"mark_{(2, 5, 8, 3)[k.n]}", (W * .26, -D / 2 + .05, zb + hb * .45), (0, -1, -.07), w=.62, rot=k.u(-9, 9), reach=.15, rough=.5)
    k.decal(f"stick_{k.n * 2}", (-W * .4, -D / 2 + .03, zb + hb * .7), (0, -1, -.07), w=.1, rot=k.u(-30, 30), reach=.1)
    k.touch((0, -D / 2, zb), 1.0, .5, dirt=True), k.touch((W / 2, -D / 2, zb), .4, 1), k.touch((-W / 2, -D / 2, zb), .4, 1)


@kind("debris_box", 3, {"construction": 5, "street_work": 2}, "building material", scale=(1, 1), budget=8000)
def debris_box(k):
    L, W, H = k.each([(3.7, 1.75, 1.05), (3.7, 1.75, 1.4), (3.7, 1.75, 1.05)])
    m = Mat("paint", k.each(["#c8571c", "#2e5f86", "#a9a226"]), .5, wear=1, dirt=.9, fade=.3, scale=1.3)
    z0 = .16
    for s in (-1, 1):
        y = s * W / 2
        k.box((0, y, z0 + H / 2), (L, .008, H), m, 0, (10, 1, 4))
        for i in range(9):
            k.box((-L / 2 + .06 + i * (L - .12) / 8, y + s * .03, z0 + H / 2), (.07, .055, H), m, .004, (1, 1, 3))
        k.box((0, y + s * .02, z0 + H), (L + .04, .09, .07), m, .006, (6, 1, 1)), k.box((s * L / 2, 0, z0 + H / 2), (.008, W, H), m, 0, (1, 5, 4))
        for q in (-.55, 0, .55):
            k.box((s * (L / 2 + .03), q * W * .85 / 1.1, z0 + H / 2), (.055, .07, H), m, .004)
        k.box((s * (L / 2 + .02), 0, z0 + H), (.09, W, .07), m, .006), k.box((0, s * .42, .09), (L - .1, .07, .18), m.but(tint=m.tint * .6), .004)
        with k.at(s * (L / 2 - .2), 0, .085, rx=90):
            k.lathe(fillet([(0, -.6), (.08, -.6), (.08, .6), (0, .6)], .01), Mat("rust", "#4a3a32", .8, .5), 14)
    k.box((0, 0, z0 + .005), (L, W, .008), m, 0)
    sd = k.seed % 99
    h0 = H * k.each([.88, .62, .98])
    k.grid(lambda u, v: ((u - .5) * (L - .03), (v - .5) * (W - .03), z0 + h0 + (vnoise(np.column_stack([u * 5, v * 3, 0 * u]), .9, sd) - .5) * .45 + (vnoise(np.column_stack([u * 5, v * 3, 0 * u]), .25, sd + 1) - .5) * .14 - .12 * (np.abs(u - .5) * 2) ** 4), 26, 14, Mat("concrete", "#9c9284", .98, wear=0, dirt=.6, var=.15, cut=False), solid=True)
    for i in range(30 if k.lod == 0 else 9):  # what sticks out: studs, board, chunks
        x, y = k.u(-.45, .45) * L, k.u(-.42, .42) * W
        t = i % 5
        with k.at(x, y, z0 + h0 + k.u(-.02, .1), k.u(-30, 30), k.u(-30, 30), k.u(0, 360)):
            if t in (0, 1):
                k.box((0, 0, 0), (k.u(.5, 1.5), .089, .038), Mat("wood", k.pick("#c2a06a #a88350 #8f7a5a"), .85, wear=.3, dirt=.5), .002, grain=0)
            elif t == 2:
                k.box((0, 0, 0), (k.u(.3, .7), k.u(.2, .5), .013), Mat("paper", "#d6d0c2", .95, dirt=.5), 0)
            elif t == 3:
                with k.warp(lump(.05, .15, i)):
                    k.box((0, 0, 0), (k.u(.15, .35), k.u(.12, .3), k.u(.1, .18)), Mat("concrete", "#a59c8d", .95, wear=0, dirt=.5), .01, (3, 3, 2))
            else:
                k.tube([(-.4, 0, 0), (0, .02, .03), (.4, -.02, 0)], .012, Mat("steel", "#8a5a3c", .4), 7)
    k.decal("cartstamp_0", (-L * .28, -W / 2 - .006, z0 + H * .55), (0, -1, 0), w=.36, flat=True, wear=.6), k.decal(f"mark_{k.n * 3 + 1}", (L * .19, -W / 2 - .006, z0 + H * .5), (0, -1, 0), w=.36, flat=True)


@kind("car_tyre", 4, {"alley": 4, "kerb_bulk": 3, "driveway": 3, "loading_dock": 1}, "car parts")
def car_tyre(k):
    r = Mat("rubber", "#202021", .9, wear=.1, dirt=.8)

    def tyre(R=.315, w=.2, rim=False, seed=0):
        q = R * .63
        p = fillet([(q, -w * .36), (q + .012, -w * .44), (R * .86, -w * .52), (R - .008, -w * .43), (R, -w * .36), (R, w * .36), (R - .008, w * .43), (R * .86, w * .52), (q + .012, w * .44), (q, w * .36), (q + .03, w * .3), (R - .03, w * .3), (R - .03, -w * .3), (q + .03, -w * .3), (q, -w * .36)], .006, 1)
        k.lathe(p, r, 44, least=16)
        n = 46
        for i in range(n):  # tread blocks
            a = i / n * TAU
            for z, o in ((-w * .27, 0), (0, .5), (w * .27, 0)):
                b = a + o * TAU / n
                with k.at((R + .001) * math.cos(b), (R + .001) * math.sin(b), z, rz=math.degrees(b)):
                    k.box((0, 0, 0), (.007, R * TAU / n * .72, w * .2), r, 0, detail=True, rot=0, inset=0)
        if rim:
            m = Mat("steel", "#9a9c9d", .35, wear=.4, dirt=.6)
            k.lathe(fillet([(q + .012, -w * .4), (q - .004, -w * .38), (q - .02, -w * .2), (q - .03, w * .1), (.09, w * .18), (.07, w * .3), (.03, w * .3), (0, w * .3)][::1], .006), m, 32), k.lathe(fillet([(0, w * .22), (.085, w * .1), (q - .035, w * .02), (q - .02, w * .36), (q + .012, w * .42)][::-1], .008), m, 32)
            for i in range(5):
                a = i * TAU / 5
                k.lathe([(.012, w * .3), (.011, w * .34), (0, w * .345)], CHROME, 6, c=(.05 * math.cos(a), .05 * math.sin(a), 0))
    if k.n == 0:
        with k.at(0, 0, .104, rx=1.5):
            tyre()
    elif k.n == 1:
        for i in range(3):
            with k.at(k.u(-.02, .02), k.u(-.02, .02), .103 + i * .202, k.u(-1.5, 1.5), k.u(-1.5, 1.5), k.u(0, 90)):
                tyre(k.u(.3, .325), .2)
    elif k.n == 2:
        with k.at(0, 0, .3, ry=90 - 12):
            tyre(.315, .2, True)
    else:
        with k.at(0, 0, .1):
            tyre(.3, .19, True)


# ------------------------------------------------------------------ road works
@kind("traffic_drum", 3, {"street_work": 7, "construction": 4}, "roadwork")
def traffic_drum(k):
    o, w = Mat("plastic_grain", "#e2571a", .45, wear=.5, dirt=.6, fade=.2), Mat("plastic", "#e6e4dc", .3, wear=.5, dirt=.6)
    k.lathe(fillet([(.0, .0), (.33, .0), (.335, .05), (.28, .07), (.0, .07)], .015), RUB, 30)
    with k.at(ry=k.each([0, 3, -6])):
        with k.warp(lump(k.each([.003, .012, .03]), .3, k.n)):
            z, r = .05, .285
            for i, (h, c) in enumerate(((.17, o), (.13, w), (.13, o), (.13, w), (.13, o), (.13, w), (.13, o))):
                q = r - .012 * i
                k.lathe(fillet([(q + .002, z), (q + .004, z + .012), (q - .006, z + h - .006), (q - .012, z + h)], .003), c, 30)
                z += h
            q = r - .012 * 7
            k.lathe(fillet([(q, z), (q - .01, z + .02), (q - .09, z + .03), (0, z + .03)], .008), o, 30)
        k.tube(fillet([(-.09, 0, z + .01), (-.09, 0, z + .11), (.09, 0, z + .11), (.09, 0, z + .01)], .03), .016, o, 9)
        if k.n == 1:
            k.box((0, -.03, z + .16), (.16, .09, .1), Mat("plastic", "#d8a81c", .5, wear=.4), .012)
            with k.at(0, -.03, z + .30, rx=90):
                k.lathe(fillet([(0, -.03), (.085, -.03), (.092, -.02), (.092, .02), (.085, .03), (0, .036)], .006), Mat("ceramic", "#e58a12", .15, wear=0, dirt=.3, glow=True), 24)


@kind("water_barrier", 3, {"street_work": 5, "construction": 4}, "roadwork", scale=(1, 1))
def water_barrier(k):
    for j in range(k.each([1, 2, 1])):
        m = Mat("plastic_grain", (("#e0551a", "#e6e2d8")[j], "#e0551a", "#e6e2d8")[0 if k.n == 1 else k.n], .45, wear=.4, dirt=.7, fade=.25)
        L, H = 1.8, 1.0
        with k.at(j * 1.0 * L + j * .02, j * .06, 0, rz=j * 4 + k.u(-1, 1)):
            t = np.linspace(-1, 1, 13)
            prof = [(-.28, 0), (-.28, .14), (-.17, .36), (-.12, .72), (-.10, H - .02), (-.08, H), (.08, H), (.10, H - .02), (.12, .72), (.17, .36), (.28, .14), (.28, 0)]
            rings = []
            for i, q in enumerate(t):
                s = 1 if i not in (3, 6, 9) else .86  # grooves
                e = .92 if abs(q) == 1 else 1
                rings.append([(q * L / 2, y * s * e, z * (1 if z < .9 else (1 - (1 - e) * .3))) for y, z in prof])
            full = []
            for i in range(len(rings)):
                full.append(np.array(rings[i]) if i in (0, 12) else np.array(rings[i]))
            for i in (3, 6, 9):
                full[i] = np.array(rings[i])
            R = []
            for i, q in enumerate(full):
                if i in (3, 6, 9):
                    a = q.copy(); a[:, 0] -= .04
                    b = q.copy(); b[:, 0] += .04
                    l = np.array(rings[i - 1]); l[:, 0] = a[0, 0] - .03
                    r = np.array(rings[i - 1]); r[:, 0] = b[0, 0] + .03
                    R += [l, a, b, r]
                else:
                    R.append(q)
            k.loft(R, m, sharp=35)
            for x in (-.45, .45):
                k.lathe(fillet([(0, 0), (.055, 0), (.055, .025), (0, .03)], .005), BLACK, 16, c=(x, 0, H))
                for s in (-1, 1):  # fork holes
                    k.box((x, s * .262, .075), (.2, .045, .1), Mat("rubber", "#0c0c0c", 1, wear=0, dirt=0), .01)
            for s in (-1, 1):
                k.tube([(s * L / 2 + s * .03, 0, .25), (s * L / 2 + s * .03, 0, .85)], .02, GALV, 9) if s > 0 else None
                for z in (.3, .55, .8):
                    k.box((s * (L / 2 + .02), 0, z), (.08, .09, .03), m, .008)


@kind("fence_panel", 4, {"construction": 8, "street_work": 2, "alley": 1}, "roadwork", scale=(1, 1))
def fence_panel(k):
    W, H = 3.05, 1.83
    gal = Mat("galv", "#9da09e", .45, wear=.3, dirt=.5)
    n = 2 if k.n in (1, 3) else 1
    for j in range(n):
        with k.at(j * (W + .05), 0, 0, rz=0 if not j else k.each([0, 6, 0, -9])):
            z0 = .09
            lean = k.each([0, 0, 2.5, 0])
            with k.at(rx=lean):
                k.tube(fillet([(-W / 2, 0, z0), (-W / 2, 0, z0 + H), (W / 2, 0, z0 + H), (W / 2, 0, z0), (-W / 2, 0, z0)], [0, .07, .07, .07, 0], 3), .019, gal, 9)
                k.tube([(0, 0, z0), (0, 0, z0 + H)], .016, gal, 8), k.tube([(-W / 2, 0, z0 + H * .5), (W / 2, 0, z0 + H * .5)], .013, gal, 8) if k.n != 2 else None
                netting(k, [(-W / 2, -.004, z0), (W / 2, -.004, z0), (W / 2, -.004, z0 + H), (-W / 2, -.004, z0 + H)], "chainlink")
                for i in range(14):  # ties
                    x = (i % 7 - 3) * W / 7
                    z = z0 + (H if i < 7 else 0)
                    k.tube([(x, -.022, z - .01), (x, -.01, z + .022), (x, .018, z + .012), (x, .014, z - .02), (x, -.02, z - .016)], .0022, gal, 4, detail=True)
                if k.n in (1, 2):  # green windscreen, sagging, with a tear
                    sd = 4 + j
                    fab = Mat("canvas", "#2f5a3f" if k.n == 1 else "#26364a", .9, wear=0, dirt=.6, cut=True, scale=3.1, var=.1)
                    k.grid(lambda u, v: ((u - .5) * (W - .08), -.018 - .02 * np.sin(v * math.pi) - .03 * vnoise(np.column_stack([u * 3, v * 2, 0 * u]), .4, sd), z0 + .05 + (H - .1) * v - .03 * (1 - np.abs(np.sin(u * math.pi * 6))) * (v > .97)), 20, 8, fab)
            for s in (-1, 1):
                k.box((s * (W / 2 - .02), 0, .045), (.2, .68, .09), Mat("concrete", "#8f887c", .95, wear=.4, dirt=.6), .015, (1, 3, 1)) if k.n != 0 else (k.box((s * (W / 2 - .02), 0, .02), (.05, .7, .04), gal, .004), k.tube([(s * (W / 2 - .02), 0, .02), (s * (W / 2 - .02), 0, .12)], .024, gal, 9))
            if k.n in (0, 2) or j:
                k.decal(("caution_0", "caution_1", "potty", "caution_2")[k.n], (.5, -.03, 1.25), (0, -1, 0), w=.42, flat=True, wear=.3)
    if k.n == 0:
        from recipes_shop import sandbag
        for s in (-1, 1):
            with k.at(s * (W / 2 - .02), .16, .03, rz=90 + k.u(-15, 15)):
                k.pillow((0, 0, .06), (.42, .24, .12), Mat("canvas", "#b5a888", .95, wear=0, dirt=.5, scale=.5), .05, (7, 5, 1), puff=.02, noise=.03)


@kind("steel_plate", 3, {"street_work": 5}, "roadwork", scale=(1, 1), far=False)
def steel_plate(k):
    W, L = k.each([(1.5, 2.4), (1.2, 2.4), (1.8, 3.0)])
    m = Mat("rust", k.each(["#5a4a40", "#4a4643", "#63503f"]), .7, .6, wear=.4, dirt=.5, scale=2.7)
    with k.warp(lump(.003, .8, 3)):
        k.box((0, 0, .024), (L, W, .025), m, .004, (8, 5, 1), inset=0)
    for s in (-1, 1):  # asphalt wedge round the edge
        a = Mat("concrete", "#3a3835", .98, wear=0, dirt=.2)
        for ax, l, d in ((0, L, W), (1, W, L)):
            c = lambda u, v, s=s, ax=ax, l=l, d=d: (lambda e, o: (e, o) if ax == 0 else (o, e))((u - .5) * (l + .34 * (1 - v)), s * (d / 2 + .16 * (1 - v) * (.8 + .4 * vnoise(np.column_stack([u * l, 0 * u + s, 0 * u + ax]), .15, 5))))
            k.grid(lambda u, v: (*c(u, v), .034 * v ** .8 + .001), 14, 3, a.but(cut=False), solid=True)
    for x in (-L * .35, L * .35):
        k.lathe([(.028, .0375), (0, .0375)], Mat("rubber", "#0c0c0c", 1, wear=0), 14, c=(x, 0, 0))
    k.decal("spray_4", (0, W * .1, .0375), (0, 0, 1), (0, 1, 0), w=.7, flat=True, off=.0008, wear=.6), k.touch((0, 0, 0), 1, .4)


@kind("portable_toilet", 3, {"construction": 5, "park": 1, "street_work": 1}, "site", scale=(1, 1))
def portable_toilet(k):
    W, H = 1.12, 2.15
    m = Mat("plastic_grain", k.each(["#1f7a86", "#2f5fa8", "#4a7a3a"]), .5, wear=.5, dirt=.6, fade=.35)
    w = Mat("plastic", "#d9d7cf", .5, wear=.3, dirt=.5)
    with k.at(ry=k.each([0, 1.2, -.8])):
        k.box((0, 0, .06), (W + .06, W + .06, .1), Mat("plastic_grain", "#3a3c3e", .6, wear=.5, dirt=.8), .012)
        for s in (-1, 1):
            k.box((s * .3, 0, .012), (.1, W + .04, .024), BLACK, .004)
            k.box((s * W / 2, 0, .11 + .95), (.03, W, 1.9), m, .008, (1, 3, 4))
            for i in range(7):
                k.box((s * (W / 2 + .016), -W * .36 + i * W * .12, .95), (.02, .045, 1.4), m, .009)
            for i in range(6):
                k.box((s * (W / 2 + .012), 0, 1.72 + i * .035), (.02, W * .7, .014), m.but(tint=m.tint * .6), .003)
        k.box((0, W / 2, 1.06), (W, .03, 1.9), m, .008), k.box((0, -W / 2 + .01, 1.06), (W, .03, 1.9), m, .008, (3, 1, 4))
        for x in (-W / 2, W / 2):
            for y in (-W / 2, W / 2):
                k.box((x, y, 1.06), (.07, .07, 1.9), m, .015)
        k.box((.0, -W / 2 - .014, 1.03), (.74, .024, 1.76), m.but(tint=m.tint * 1.15), .008, (2, 1, 4))
        for a, b in (((-.16, 1.4), (.26, .7)), ((.16, 1.4), (.26, .7)), ((0, .55), (.6, .6))):
            k.box((a[0], -W / 2 - .028, a[1]), (b[0], .012, b[1]), m.but(tint=m.tint * 1.15), .008)
        k.box((.3, -W / 2 - .045, 1.05), (.05, .03, .16), w, .006), k.box((.3, -W / 2 - .034, 1.2), (.09, .012, .05), Mat("paint", "#2f8a3f", .4), .003)
        k.decal("potty", (0, -W / 2 - .0355, 1.55), (0, -1, 0), w=.4, flat=True)
        # translucent roof
        k.loft([[(x * s, y * s, z) for x, y in rrect(W + .08, W + .08, .08, 3)] for s, z in ((1, 2.0), (1.01, 2.03), (.99, 2.06), (.8, 2.13), (.35, H + .03), (.0, H + .035))], w, sharp=50)
        k.lathe(fillet([(.05, 2.1), (.05, 2.36), (.044, 2.36), (.044, 2.2)], .002), w, 16, c=(W * .34, W * .34, 0))
        k.decal(f"mark_{k.n * 2 + 1}", (W / 2 + .03, .1, 1.0), (1, 0, 0), w=.6, flat=True) if k.n else None


@kind("caution_tape", 3, {"construction": 5, "street_work": 5}, "roadwork", scale=(1, 1))
def caution_tape(k):
    """two or three stakes with tape between them"""
    n, L = k.each([(2, 1.9), (3, 1.5), (2, 2.3)])
    c = k.n % 2
    P = [(i * L - (n - 1) * L / 2, k.u(-.12, .12)) for i in range(n)]
    tops = []
    for i, (x, y) in enumerate(P):
        if k.n == 1:
            k.lathe(fillet([(0, 0), (.19, 0), (.19, .03), (.05, .06), (.022, .09), (.019, 1.05), (0, 1.05)], .006), Mat("plastic", "#e0551a", .5, wear=.5, dirt=.6), 20, c=(x, y, 0))
        else:
            with k.at(x, y, 0, k.u(-4, 4), k.u(-5, 5)):
                k.box((0, 0, .55), (.04, .04, 1.1), Mat("wood", "#b8965f", .85, wear=.4, dirt=.6), .003, (1, 1, 3), grain=2)
        tops.append(np.array([x, y - .026, .93 + k.u(-.05, .05)]))
    m = Mat(label=f"tape_caution_{c}", rough=.35, wear=.1, dirt=.3, cut=True)
    for a, b in zip(tops[:-1], tops[1:]):
        s = np.linalg.norm(b - a)
        q = max(1, round(s / .48))
        sd = int(k.r.integers(99))
        for i in range(q):
            def f(u, v, i=i):
                t = (i + u) / q
                p = a + (b - a) * t[:, None] if isinstance(t, np.ndarray) else a
                tw = 1.1 * np.sin(t * math.pi) * math.sin(sd) + .9 * np.sin(t * 5 + sd) * np.sin(t * math.pi)
                h = (v - .5) * .075
                return p + np.column_stack([0 * t, -.004 - h * np.sin(tw), -.16 * np.sin(t * math.pi) + h * np.cos(tw)])
            k.grid(f, 8, 2, m)
    for t in (tops[0], tops[-1]):
        k.grid(lambda u, v: t + np.column_stack([.03 * np.sin(u * 4) * (1 - v) + .06 * v * np.sin(3 * v), .005 - .012 * u + 0 * v, -.36 * v]) + np.column_stack([(u - .5) * .07, 0 * u, 0 * u]), 2, 6, m)
        k.box(t + [0, .026, 0], (.052, .052, .06), Mat("film", ["#d9b21c", "#c23a26"][c], .35, wear=.1, dirt=.3), .002, (2, 2, 2))


# ------------------------------------------------------------------ signs on sticks, boxes on posts
@kind("lawn_sign", 6, {"yard": 6, "tree_bed": 5, "sidewalk_home": 2}, "sign")
def lawn_sign(k):
    W, H = .6, .45
    w = Mat("steel", "#8f9291", .4, wear=.2, dirt=.5)
    z0 = .32
    with k.at(rx=k.each([2, -3, 0, 4, -2, 1]), ry=k.each([0, 3, -4, 1, 6, -2])):
        if k.n in (0, 1):  # real estate: a steel frame with a rider
            fr = Mat("paint", "#1c1d1f", .45, wear=.7, dirt=.5)
            for s in (-1, 1):
                k.box((s * (W / 2 + .012), 0, .44), (.024, .012, .88), fr, .002)
            k.box((0, 0, .88), (W + .05, .012, .024), fr, .002), k.box((0, 0, .41), (W + .02, .012, .02), fr, .002)
            z0 = .425
        i = k.each([0, 1, 2, 3, 4, 2])
        bow = k.each([0, 0, .12, -.1, .3, .2])
        with k.warp(lambda P: P + np.column_stack([0 * P[:, 0], P[:, 0] ** 2 * bow, 0 * P[:, 0]])):
            if k.n > 1:
                for x in (-.12, .12):
                    k.tube([(x, 0, .0), (x, 0, z0 + .2)], .0017, w, 5)
                for z in (.16, .27):
                    k.tube([(-.12, 0, z), (.12, 0, z)], .0017, w, 5)
            k.box((0, 0, z0 + H / 2), (W, .004, H), Mat("plastic", "#e6e4dc", .5, wear=.1, dirt=.4), 0, (6, 1, 1))
            for s in (-1, 1):
                k.grid(lambda u, v: ((u - .5) * W * -s, s * .0026 + 0 * u, z0 + H * v), 6, 3, Mat(label=f"lawn_{i}", rough=.45, wear=.15, dirt=.35, cut=False))
        if k.n == 4:
            k.tube([(-.1, -.004, z0 + H), (-.13, -.03, z0 + H + .1)], .0015, Mat("straw", "#c4b58a"), 4)
            for s in (-1, 1):
                k.grid(lambda u, v: (-.13 + s * v * .1, -.03 + .02 * np.sin(v * 5) + (u - .5) * .02, z0 + H + .1 + .1 * v - .1 * v * v), 2, 5, Mat("film", "#d8283a", .4, wear=0, cut=True), detail=True)


@kind("temp_sign", 4, {"tree_bed": 3, "sidewalk_home": 3, "street_work": 5, "construction": 3, "sidewalk_shop": 1}, "sign")
def temp_sign(k):
    i = k.n % 2
    if k.n in (0, 1):  # folded plastic board with the paper sign taped on
        m = Mat("plastic", "#e8e5db" if k.n == 0 else "#e0551a", .5, wear=.4, dirt=.6)
        for s in (-1, 1):
            with k.at(0, s * .16, 0, rx=s * 11):
                k.box((0, 0, .45), (.42, .016, .88), m, .006, (2, 1, 3)), k.box((0, 0, .02), (.44, .03, .04), m, .008)
        with k.at(0, -.16 - .0085, 0, rx=-11):
            k.grid(lambda u, v: ((u - .5) * .3, -.0015 - .012 * np.clip(u * 1.2 - .2, 0, 1) ** 3 * (1 - v), .4 + .43 * v), 5, 5, Mat(label=f"tempsign_{i}", rough=.85, wear=.1, dirt=.3, cut=True))
            for z in (.415, .815):
                for s in (-1, 1):
                    k.decal("tape_clear", (s * .13, -.004, z), (0, -1, 0), w=.09, h=.03, rot=k.u(-30, 30), flat=True, rough=.25, detail=True)
        k.tube([(-.2, 0, .885), (.2, 0, .885)], .012, m, 8)
    elif k.n == 2:  # on a stake in a cone
        o = Mat("plastic", "#e0551a", .45, wear=.5, dirt=.6)
        k.box((0, 0, .012), (.36, .36, .024), RUB, .006), k.lathe(fillet([(.135, .02), (.13, .04), (.032, .66), (.024, .67), (.02, .66), (.12, .03)], .004), o, 26)
        k.lathe([(.104, .2), (.0715, .4)], Mat("plastic", "#e8e6de", .3, dirt=.4), 26), k.box((0, 0, .85), (.035, .02, .8), Mat("wood", "#b8965f", .85, wear=.3, dirt=.4), .002, grain=2)
        k.grid(lambda u, v: ((u - .5) * .3 + .01, -.013 - .02 * np.sin(u * 3), .8 + .43 * v), 5, 4, Mat(label="tempsign_1", rough=.85, wear=.1, dirt=.3, cut=True))
    else:  # three along the kerb, on wire
        for x in (-.55, 0, .6):
            with k.at(x, k.u(-.05, .05), 0, k.u(-6, 6), k.u(-6, 6), k.u(-14, 14)):
                for s in (-1, 1):
                    k.tube([(s * .08, 0, 0), (s * .08, 0, .5)], .0018, CHROME, 5)
                k.box((0, -.004, .47), (.3, .004, .43), Mat("cardboard", "#b29064", .95, dirt=.4), 0), k.decal("tempsign_0", (0, -.0066, .47), (0, -1, 0), w=.3, flat=True, rough=.85)


@kind("news_box", 4, {"sidewalk_shop": 4, "bus_stop": 6, "cafe": 2}, "post", scale=(1, 1))
def news_box(k):
    c = k.each(["#23416a", "#c22a1c", "#d8a81c", "#1f7a5a"])
    m = Mat("plastic_grain" if k.n in (1, 3) else "paint", c, .45, wear=.42, dirt=.7, fade=.2)
    W, D, H = .46, .42, k.each([.62, .82, .6, .85])
    z0 = .42 if k.n in (0, 2) else .03
    with k.at(ry=k.each([0, 0, 1.5, 0])):
        if z0 > .1:  # steel box on a pedestal
            k.box((0, 0, .015), (.36, .36, .03), RUB, .004), k.box((0, 0, .22), (.1, .1, .4), m, .006)
        else:
            k.box((0, 0, .02), (W - .04, D - .04, .04), BLACK, .008)
        sec = [(D / 2, 0), (D / 2, H), (-D * .2, H), (-D / 2, H - .1), (-D / 2, 0)]
        with k.frame([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, z0], [0, 0, 0, 1]]):
            k.prism(sec, -W / 2, W / 2, m, .012)
        # window with today's paper behind it, a frame round it, handle, name
        wz = z0 + H * (.52 if k.n in (0, 2) else .62)
        hh = .32 if k.n in (0, 2) else .36
        k.box((0, -D / 2 - .002, wz), (W * .84, .012, hh), Mat("paint", "#17181a", .4, wear=.6), .004)
        k.decal(f"news_{k.n % 2}", (0, -D / 2 - .0085, wz), (0, -1, 0), w=W * .74, h=hh - .05, flat=True, rough=.25, wear=0)
        k.box((0, -D / 2 - .022, wz + hh / 2 + .02), (W * .5, .03, .022), m.but(tint=m.tint * .7), .006)
        k.decal(f"newsbox_{k.n}", (0, -D / 2 - .0008, wz - hh / 2 - .07 if k.n in (0, 2) else wz - hh / 2 - .1), (0, -1, 0), w=W * .86, flat=True, rough=.45, wear=.4)
        for s in (-1, 1):
            k.decal(f"newsbox_{k.n}", (s * (W / 2 + .0008), 0, z0 + H * .55), (s, 0, 0), w=D * .84, flat=True, rough=.45, wear=.4)
        if k.n == 0:
            k.box((W * .3, -D / 2 - .012, z0 + H - .12), (.09, .03, .11), GALV, .006), k.box((W * .3, -D / 2 - .0285, z0 + H - .1), (.003, .002, .025), BLACK, 0)
        k.decal(f"stick_{k.n * 3}", (W * .2, -D / 2 - .001, z0 + .06), (0, -1, 0), w=.08, flat=True, rot=k.u(-30, 30), detail=True), k.decal(f"mark_{k.n + 6}", (W / 2 + .0012, 0, z0 + H * .25), (1, 0, 0), w=.32, flat=True, rough=.5)
        k.touch((0, -D / 2, z0), .3, .8), k.touch((W / 2, -D / 2, z0 + H), .3, .8)


@kind("little_library", 3, {"sidewalk_home": 3, "yard": 3, "tree_bed": 2}, "post", scale=(1, 1))
def little_library(k):
    m = Mat("wood_paint", k.each(["#4f7f8a", "#c25a3a", "#e4ddc8"]), .55, wear=.8, dirt=.45)
    tr = Mat("wood_paint", k.each(["#e9e3d2", "#f0e9d6", "#2f5a4a"]), .55, wear=.7, dirt=.4)
    W, D, H, z0 = .56, .36, k.each([.46, .62, .42]), 1.0 if k.n != 1 else .9
    k.box((0, .02, z0 / 2), (.09, .09, z0), Mat("wood_grey", "#8a7a66", .95, wear=.2, dirt=.6), .005, (1, 1, 3), grain=2)
    for s in (-1, 1):
        k.beam((0, .02 + s * .04, z0 - .26), (0, .02 + s * .16, z0 - .01), .06, .035, Mat("wood_grey", "#8a7a66", .95, dirt=.6), (1, 0, 0), .003)
    with k.at(0, 0, z0, ry=k.each([0, 1.5, -2])):
        t = .018
        k.box((0, 0, t / 2), (W + .03, D + .03, t), m, .003), k.box((0, D / 2 - t / 2, H / 2), (W, t, H), m, .002), [k.box((s * (W / 2 - t / 2), 0, H / 2), (t, D, H), m, .002) for s in (-1, 1)]
        # gable, roof with shingles
        for y in (-D / 2 + .01, D / 2 - .01):
            with k.at(0, y, H, rx=90):
                k.prism([(-W / 2, 0), (W / 2, 0), (0, .16)], -.009, .009, m, 0)
        a = math.degrees(math.atan2(.16, W / 2))
        sh = Mat("wood_grey", k.each(["#6f655a", "#4a4e50", "#7a5a44"]), .95, wear=.2, dirt=.5, var=.12)
        for s in (-1, 1):
            with k.at(0, 0, H + .172, ry=s * a, rz=0):
                for i in range(5):
                    for q in range(6):
                        k.box((s * (.035 + i * .064), -D / 2 - .03 + (q + .5 + (.25 if i % 2 else 0)) * (D + .06) / 6, .012 - i * .0004), (.082, (D + .06) / 6 - .004, .007), sh.but(tint=sh.tint * k.u(.8, 1.2)), 0, inset=0, grain=0)
                k.box((s * W * .29, 0, .002), (W * .6, D + .05, .008), m, 0)
        nsh = 1 if k.n != 1 else 2
        z = t
        for lv in range(nsh):
            top = H * (lv + 1) / nsh - .02
            if lv:
                k.box((0, 0, z - .006), (W - .04, D - .04, .012), m, .001)
            x = -W / 2 + .035
            while x < W / 2 - .06:
                th, hh = k.u(.014, .038), min(top - z, k.u(.17, .24))
                if k.lod:  # blocks of colour
                    th = min(k.u(.05, .09), W / 2 - .05 - x)
                    k.box((x + th / 2, -D / 2 + .11, z + .1), (th, .12, .2), Mat("paper", k.pick("#a32b22 #d9d2c0 #23415a #4d6b52 #e2b13c"), .5), 0)
                    x += th + .004
                    continue
                if k.r.random() < .12:
                    x += .05
                    continue
                shelf_book(k, int(k.r.integers(12)), .13, hh, th, x + th / 2, z, -D / 2 + .05 + k.u(0, .03))
                x += th + .001
            z = H / nsh + .012
        # door: frame, glass kept clear (open air), knob; look 2 stands open
        with k.at(-W / 2 + .005, -D / 2 - .012, 0, rz=0 if k.n != 2 else -70):
            for a, b in ((.02, None), (W - .03, None)):
                k.box((a, 0, H / 2), (.045, .018, H - .01), tr, .002)
            for q in (.028, H - .028):
                k.box((W / 2 - .005, 0, q), (W - .08, .018, .045), tr, .002)
            k.box((W - .03, -.018, H / 2), (.014, .02, .014), Mat("steel", "#a8823f", .35), .005)
        k.decal("library", (0, -D / 2 - .001 - .009, H + .05), (0, -1, 0), w=.25, flat=True, rough=.6)


# ------------------------------------------------------------------ people and machines
@kind("tent_small", 3, {"encampment": 6, "park": 1}, "camp", scale=(1, 1))
def tent_small(k):
    c1, c2 = k.each([("#3d6b86", "#c9c5b8"), ("#c4622a", "#6a6a66"), ("#5a6b45", "#3f4a38")])
    L, W, H = k.each([(2.1, 1.5, 1.15), (2.0, 1.35, 1.05), (2.2, 1.6, 1.2)])
    sd = k.seed % 99
    a = Mat("canvas", c1, .62, wear=0, dirt=.45, cut=False, var=.06, scale=1.8)
    sag = k.each([.07, .13, .09])

    def dome(u, v, o=0.0):
        """two bent poles from corner to corner; the cloth between them is nearly flat and sags a little inwards"""
        th, p = u * TAU, v
        c, s = np.cos(th), np.sin(th)
        q = np.maximum(np.abs(c), np.abs(s))
        x, y = c / q, s / q
        t = np.minimum(np.abs(x), np.abs(y))  # 1 at a pole, 0 half way between two
        r = np.cos(p * math.pi / 2) ** .62
        z = H * np.sin(p * math.pi / 2) ** .95
        d = np.column_stack([x, y, p * 2])
        g = sag * (1 - t ** 2) * np.sin(np.clip(p * 1.1, 0, 1) * math.pi) ** .6 * (.8 + .5 * vnoise(d, .7, sd))
        fold = .010 * np.sin((t * 9 + p * 14) + 5 * vnoise(d, .8, sd + 3)) * np.exp(-((1 - t) / .3) ** 2) * (p < .97)  # pulls that run from the poles
        round_ = 1 - .06 * t ** 6
        f = r * (1 - g) * round_ + o + fold
        return np.column_stack([x * f * L / 2, y * f * W / 2, z * (1 - g * .4) + o * .4])
    k.grid(lambda u, v: dome(u, v), 48, 13, a, closed_u=True, solid=True, sharp=50)
    if k.n == 1:
        k.grid(lambda u, v: dome(u, .4 + v * .6, .03), 48, 8, a.but(tint=lin(c2)), closed_u=True, thick=.002, sharp=50)
    po = Mat("plastic", "#2a2b2d", .4)
    for q in (.125, .375):
        P = np.concatenate([dome(np.full(10, q), np.linspace(0, .98, 10), .012), dome(np.full(10, q + .5), np.linspace(.98, 0, 10), .012)])
        k.tube(P + [0, 0, .004], .0055, po, 6)
    # the door: a zipped arch, half open on one look
    dk = Mat("film", "#17181a", .9, wear=0, dirt=0, cut=False)
    u0 = .75
    k.grid(lambda u, v: dome(u0 + (u - .5) * .15 * np.sqrt(np.clip(1 - (v * .98) ** 3, 0, 1)), .03 + v * .55, .012), 8, 8, dk if k.n == 1 else a.but(tint=lin(c1) * .8), solid=True)
    e = np.linspace(0, math.pi, 18)
    k.tube(dome(u0 + .078 * np.cos(e), .03 + .55 * np.sin(e) ** .8, .016), .004, Mat("plastic", "#c9c5b8" if k.n != 2 else "#1c1c1c", .5), 5)
    for i in range(4):
        p = dome(np.array([.125 + i * .25]), np.array([0.0]))[0]
        d = p * [1, 1, 0] / np.linalg.norm(p[:2])
        k.tube([p + [0, 0, .02], p + d * .35 + [0, 0, .005]], .002, Mat("rubber", "#c9c5b8", .8), 4), k.box(p + d * .35 + [0, 0, .006], (.1, .06, .05), Mat("concrete", "#9a9284", .95, dirt=.4), .008)
    if k.n == 0:  # a tarp thrown over it, held up at the front
        def tarp(u, v):
            x, y = (u - .5) * L * 1.12, (v - .5) * W * 1.35 - .12
            rho = np.clip(np.maximum(np.abs(x) / (L / 2), np.abs(y) / (W / 2)), 0, 1)
            z = H * np.sin(np.arccos(rho ** (1 / .62))) ** .95
            n = vnoise(np.column_stack([x, y, 0 * x]), .35, sd, 2)
            hang = H * 1.02 - .16 * np.abs(y) ** 1.4 - .22 * np.clip(np.abs(x) - .5, 0, 1) - .035 * np.sin(u * 21) * np.abs(v - .5) * 2
            return np.column_stack([x, y, np.maximum(z + .03, hang - .12 * rho ** 3) + .03 * n])
        k.grid(tarp, 24, 18, Mat("film", "#2a62a8", .4, wear=0, dirt=.4, cut=True, scale=2.2))
        for s in (-1, 1):
            e = tarp(np.array([.5 + s * .5]), np.array([0.0]))[0]
            k.tube([e, (e[0] + s * .1, e[1] - .75, .01)], .002, Mat("rubber", "#c9c5b8", .8), 4), k.box((e[0] + s * .1, e[1] - .75, .035), (.16, .1, .07), Mat("concrete", "#9a9284", .95, dirt=.4), .01)
    k.box((.3, -W / 2 - .42, .02), (.8, .5, .03), Mat("cardboard", "#b08a5a", .95, dirt=.6), 0) if k.n != 2 else k.pillow((-.2, -W / 2 - .3, .035), (.5, .3, .06), Mat("canvas", "#6a5a4a", .95, dirt=.6), .025, (5, 3, 1), noise=.02)


@kind("robot_courier", 3, {"sidewalk_shop": 2, "sidewalk_home": 2, "cafe": 1}, "robots", scale=(1, 1), lit=True)
def robot_courier(k):
    m = Mat("plastic", k.each(["#e9e7df", "#e9c23a", "#e9e7df"]), .3, wear=.3, dirt=.4)
    dk, tr = Mat("plastic", "#1b1c1f", .45, wear=.5, dirt=.6), Mat("ceramic", "#0b0e11", .06, wear=0, dirt=.1)
    W, L, H = .5, .62, .42
    n = 3 if k.n != 1 else 2
    for s in (-1, 1):
        for i in range(n):
            y = (i - (n - 1) / 2) * (.22 if n == 3 else .36)
            r = .105 if n == 3 else .14
            with k.at(s * (W / 2 - .01), y, r, ry=90):
                k.lathe(fillet([(0, -.045), (r - .012, -.045), (r, -.035), (r, .035), (r - .012, .045), (r * .6, .045), (r * .55, .03), (0, .035)] if s > 0 else [(0, -.035), (r * .55, -.03), (r * .6, -.045), (r - .012, -.045), (r, -.035), (r, .035), (r - .012, .045), (0, .045)], .006), RUB, 26)
                k.lathe(fillet([(0, .03 * s), (r * .4, .034 * s), (0, .042 * s)] if s > 0 else [(0, .042 * s), (r * .4, .034 * s), (0, .03 * s)], .003), m, 16)
                for q in range(16):
                    a = q / 16 * TAU
                    with k.at(r * math.cos(a), r * math.sin(a), 0, rz=math.degrees(a)):
                        k.box((0, 0, 0), (.006, .016, .07), RUB, 0, detail=True)
    zb = .16
    k.loft([[(x * s, y * t, zb + z) for x, y in rrect(W, L, .1, 5)] for s, t, z in ((.80, .86, 0), (.86, .92, .02), (.9, .97, .1), (.92, 1, .2), (.90, .98, .30), (.9, .98, .305))], m, sharp=40)
    k.loft([[(x * s, y * t, zb + z) for x, y in rrect(W, L, .1, 5)] for s, t, z in ((.89, .97, .305), (.89, .97, .312), (.905, .985, .316), (.90, .98, .36), (.82, .9, .40), (.6, .7, .415), (0, 0, .42))], m if k.n != 2 else Mat("plastic", "#2a6a7a", .3, wear=.3), sharp=40)
    k.loft([[(x * s, y * t, zb + z) for x, y in rrect(W, L, .1, 5)] for s, t, z in ((.905, .985, .15), (.928, 1.004, .155), (.93, 1.006, .2), (.915, .99, .205))], dk, sharp=40, caps=(False, False))
    k.box((0, -L / 2 + .004, zb + .24), (.3, .03, .09), tr, .012)
    for s in (-1, 1):  # eyes: ring lamps
        with k.at(s * .09, -L / 2 - .012, zb + .24, rx=90):
            k.lathe(fillet([(.016, 0), (.026, 0), (.026, .003), (.016, .003)], .001), Mat("ceramic", "#bfe6ee", .2, wear=0, dirt=0, glow=True), 20)
        k.box((s * .17, -L / 2 + .02, zb + .09), (.07, .02, .02), Mat("ceramic", "#f3efe2", .15, wear=0, glow=True), .006), k.box((s * .17, L / 2 - .02, zb + .2), (.07, .02, .025), Mat("ceramic", "#a8160f", .15, wear=0, glow=True), .006)
    k.tube(spline([(.17, .24, zb + .38), (.172, .245, zb + .8), (.17, .25, 1.28)], 4), [.004, *[.003] * 7, .002][:9], Mat("plastic", "#e0551a", .5), 6)
    k.grid(lambda u, v: (.17 + .16 * u, .25 + .012 * np.sin(u * 7), 1.13 + .12 * v * (1 - .7 * u) + .04 * u), 6, 2, Mat("film", "#e0551a", .5, wear=0, cut=True))
    k.lathe(fillet([(.035, zb + .41), (.035, zb + .455), (.03, zb + .465), (0, zb + .467)], .004), dk, 20, c=(-.1, -.1, 0))
    for s in (-1, 1):
        k.decal(f"bot_{k.n % 2}", (s * (W * .93 / 2 + .004), 0, zb + .25), (s, 0, 0), w=.24, reach=.05, rough=.4)
    k.decal("stick_7", (-.1, .1, zb + .42), (0, 0, 1), w=.07, rot=30, reach=.05)
