"""More for roofs, seen against the sky from the street: masts, dishes, laundry, decks, pipes on blocks, birds."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, spline
from itemparts import bush

R = {"roof": 4}
GALV = Mat("galv", "#a0a3a0", .5, wear=.15, dirt=.55)
ALU = Mat("steel", "#abadad", .45, wear=.15, dirt=.6)
TAR = Mat("rubber", "#26231f", .9, wear=0, dirt=.5)
BLACK = Mat("rubber", "#1b1b1c", .7, wear=0, dirt=.5)
SLEEPER = Mat("wood_grey", "#857762", .95, wear=.1, dirt=.6, var=.1)


@kind("radio_mast", 4, {"roof": 2}, "aerial", scale=(.9, 1.15), budget=7000)
def radio_mast(k):
    """a ham's mast, 3 to 5.5 m, with beams, whips and guys"""
    H, lat = k.each([(4.2, 0), (5.4, 1), (3.0, 0), (4.8, 1)])
    if lat:  # three-sided lattice
        r = .11
        L = [np.array([r * math.cos(i * TAU / 3), r * math.sin(i * TAU / 3), 0]) for i in range(3)]
        for p in L:
            k.tube([p, p + [0, 0, H - .9]], .011, GALV, 6)
        n = int((H - .9) / .28)
        for j in range(n):
            for i in range(3):
                a, b = L[i], L[(i + 1) % 3]
                s = j % 2
                k.tube([(a if s else b) + [0, 0, j * .28], (b if s else a) + [0, 0, (j + 1) * .28]], .0045, GALV, 3, caps=False)
        k.tube([(0, 0, H - 1.3), (0, 0, H)], .019, ALU, 8), k.box((0, 0, H - .9), (.24, .24, .01), GALV, .002)
        k.box((0, 0, H - 1.05), (.12, .12, .16), Mat("paint", "#c9ccc8", .5, wear=.3, dirt=.4), .02)  # rotator
    else:
        for z0, z1, r in ((0, H * .5, .024), (H * .48, H, .018)):
            k.tube([(0, 0, z0), (0, 0, z1)], r, GALV, 8)
    k.box((0, 0, .012), (.32, .32, .02), GALV, .003), k.box((0, 0, .004), (.5, .5, .008), TAR, .001)
    for i in range(3):  # guys with insulators
        a = i * TAU / 3 + .3
        A, B = np.array([0, 0, H * .72]), np.array([1.35 * math.cos(a), 1.35 * math.sin(a), .03])
        k.tube([A, B], .0018, GALV, 3, caps=False)
        for t in (.3, .92):
            p = A + (B - A) * t
            k.lathe(fillet([(0, -.02), (.011, -.015), (.011, .015), (0, .02)], .004), Mat("ceramic", "#6a4a34", .2), 7, c=tuple(p), detail=True)
        k.lathe(fillet([(0, 0), (.03, 0), (.012, .04), (0, .045)], .004), GALV, 8, c=(B[0], B[1], 0))
    def beam(z, L, n, w0, w1, rz):
        with k.at(0, 0, z, rz=rz):
            k.box((0, 0, 0), (.024, L, .024), ALU, .002, grain=1), k.box((0, 0, -.02), (.09, .09, .008), ALU, .001)
            for i in range(n):
                t = i / max(1, n - 1)
                w = w0 + (w1 - w0) * t
                k.tube([(-w / 2, L * (t - .5) * .95, .016), (w / 2, L * (t - .5) * .95, .016)], .005, ALU, 5)
                k.box((0, L * (t - .5) * .95, .014), (.05, .02, .018), BLACK, .002, detail=True)
    beam(H - .1, k.each([1.7, 2.1, 1.1, 1.6]), k.each([7, 5, 9, 4]), k.each([.95, 1.9, .5, 2.3]), k.each([.7, 1.6, .36, 1.9]), k.u(-70, 70))
    if k.n in (0, 1):
        beam(H - .55, 1.0, 10, .34, .28, k.u(-70, 70))
    for i in range(k.each([2, 1, 3, 2])):  # white fibreglass whips on arms
        a, z = i * 2.4 + 1, H * (.55 + .12 * i)
        c, s = math.cos(a), math.sin(a)
        k.tube([(0, 0, z), (.32 * c, .32 * s, z)], .010, GALV, 6), k.tube([(.32 * c, .32 * s, z - .1), (.32 * c, .32 * s, z + 1.25)], [.013, .008], Mat("plastic", "#e3e1da", .5, wear=0, dirt=.4), 7)
    k.tube(spline([(.03, 0, H - .1), (.04, .01, H * .6), (.03, .02, .6), (.05, .05, .1), (.5, .2, .01), (.9, .1, .01)], 6), .006, BLACK, 5)
    for z in np.arange(.5, H - .6, .5):
        k.lathe([(.026, 0), (.03, .004), (.03, .014), (.026, .018)], BLACK, 8, c=(.004, 0, z), detail=True)


@kind("big_dish", 4, {"roof": 2, "yard": 1}, "aerial", scale=(.9, 1.1), budget=6000)
def big_dish(k):
    """satellite dishes on tripods and ballast frames: mesh, painted steel, two together"""
    Rd, el, mesh, col = k.each([(.95, 38, True, "#4a4c4e"), (.60, 45, False, "#c9cac6"), (.45, 40, False, "#8e9296"), (.75, 32, False, "#dcdad0")])
    two = k.n == 2
    for q in range(2 if two else 1):
        x0 = (q - .5) * 1.15 if two else 0
        with k.at(x0, 0, 0, rz=k.u(-30, 30)):
            H = Rd * 1.15 + .25
            fr = Mat("galv", "#8f928f", .5, wear=.1, dirt=.6)
            if k.n in (0, 3):  # ballast frame with blocks
                for s in (-1, 1):
                    k.box((0, s * .48, .03), (1.3, .05, .05), fr, .002, grain=0), k.box((s * .6, 0, .03), (.05, 1.0, .05), fr, .002, grain=1)
                    for t in (-1, 1):
                        k.box((s * .42, t * .48, .15), (.39, .19, .19), Mat("concrete", "#8f8d87", .95, wear=.15, dirt=.5), .005)
                for i in range(4):
                    a = i * TAU / 4 + TAU / 8
                    k.tube([(.62 * math.cos(a) * 1.0, .62 * math.sin(a) * .75, .05), (0, 0, H * .72)], .016, fr, 7)
            else:
                for i in range(3):
                    a = i * TAU / 3 + .5
                    k.tube([(.42 * math.cos(a), .42 * math.sin(a), .02), (0, 0, H * .66)], .013, fr, 7), k.box((.42 * math.cos(a), .42 * math.sin(a), .008), (.12, .12, .014), TAR, .002)
            k.tube([(0, 0, .2), (0, 0, H)], .03 if Rd > .7 else .022, fr, 10)
            t = math.radians(el)
            ax, up = np.array([0, -math.cos(t), math.sin(t)]), np.array([0, math.sin(t), math.cos(t)])
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = (1, 0, 0), up, ax, np.array([0, 0, H]) + ax * .08
            dep = Rd * .34
            m = Mat("paint", col, .45, .1, wear=.4, dirt=.6, fade=.15)
            with k.frame(M):
                if mesh:
                    n = 12
                    for i in range(n):
                        a = i * TAU / n
                        P = [(q_ * Rd * math.cos(a), q_ * Rd * math.sin(a), dep * q_ * q_) for q_ in np.linspace(.08, 1, 7)]
                        k.tube(P, .009, m, 5)
                    for q_ in (.3, .55, .8, 1.0):
                        k.tube(circle(q_ * Rd, 30, dep * q_ * q_), .004 if q_ < 1 else .010, m, 4, closed=True, up=(0, 0, 1))
                    net = Mat(label="wiremesh", tint="#5a5c5e", rough=.5, metal=.6, wear=0, dirt=.3)
                    Q = np.linspace(.10, 1, 6 if k.lod == 0 else 3)
                    for q0, q1 in zip(Q, Q[1:]):
                        ns = max(6, round(TAU * q1 * Rd / .36))
                        for i in range(ns):
                            c = [(q * Rd * math.cos((i + t) * TAU / ns), q * Rd * math.sin((i + t) * TAU / ns), dep * q * q) for q, t in ((q0, 0), (q0, 1), (q1, 1), (q1, 0))]
                            w1, h1 = min(1, TAU * q1 * Rd / ns / .4), min(1, (q1 - q0) * Rd * 1.1 / .3)
                            w0 = w1 * q0 / q1
                            k.add(c, np.array([[0, 1, 2, 3]]), net, [((w1 - w0) / 2, 0), ((w1 + w0) / 2, 0), (w1, h1), (0, h1)], solid=False)
                else:
                    qs = np.linspace(0, 1, 8)
                    k.lathe([(a * Rd, dep * a * a) for a in qs] + [(Rd + .008, dep + .002), (Rd + .008, dep - .012)] + [(a * Rd, dep * a * a - .006) for a in qs[::-1]], m, 30, sharp=60)
                f = Rd * .74
                for i in range(3):
                    a = i * TAU / 3 + math.pi / 2
                    k.tube([(Rd * .96 * math.cos(a), Rd * .96 * math.sin(a), dep), (.03 * math.cos(a), .03 * math.sin(a), f)], .007, ALU, 6)
                k.lathe(fillet([(0, -.05), (.045, -.05), (.03, .0), (.03, .07), (0, .07)], .006), Mat("plastic", "#d8d6cc", .5, wear=.1, dirt=.4), 12, c=(0, 0, f))
                k.box((0, 0, -.05), (.18, .22, .05), fr, .005)
            k.tube([(0, 0, H - .02), np.array([0, 0, H]) + ax * .06], .035, fr, 9)
            k.tube(spline([(.02, -.1, H - .05), (.04, .02, H * .6), (.05, .05, .1), (.4, .3, .01), (.8, .35, .01)], 5), .005, BLACK, 5)


@kind("laundry_line", 5, {"roof": 3, "yard": 3, "balcony": 1}, "laundry", scale=(.95, 1.05), budget=8000)
def laundry_line(k):
    """washing between two T posts, 2.6 m: sheets, shirts, towels, trousers, moving a little"""
    L, H = 2.6, 1.95
    post = Mat("paint", k.each(["#8f9a94", "#d9d6ca", "#4a5a50", "#8a8f94", "#b0aca0"]), .5, .2, wear=.7, dirt=.6)
    for s in (-1, 1):
        k.tube([(s * L / 2, 0, 0), (s * L / 2, 0, H)], .026, post, 10), k.tube([(s * L / 2, -.36, H), (s * L / 2, .36, H)], .02, post, 8), k.lathe(fillet([(0, 0), (.1, 0), (.1, .012), (.03, .03), (0, .03)], .004), post, 14, c=(s * L / 2, 0, 0))
    cord = Mat("canvas", "#d9d6cc", .9, wear=0, dirt=.4)
    f = lambda x, d=.05: H + .01 - d * (1 - (2 * x / L) ** 2)
    for y in (-.3, 0, .3):
        k.tube([(x, y, f(x)) for x in np.linspace(-L / 2, L / 2, 9)], .0025, cord, 4, simplify=False)
    cols = ["#e9e6dc", "#c9d6de", "#c8503c", "#2f4a6a", "#e0c98a", "#7f9a86", "#d9b0a8", "#3a3c40", "#b8c4a8"]
    sd = k.seed % 97

    def wave(P):  # wind from the front left
        q = np.clip((H - P[:, 2]) / 1.1, 0, 1.4)
        Q = P.copy()
        Q[:, 1] += q ** 1.3 * (.16 * np.sin(P[:, 0] * 2.2 + sd) + .07 * np.sin(P[:, 0] * 7 + P[:, 2] * 3 + sd) + .10)
        Q[:, 0] += .03 * q * np.sin(P[:, 0] * 5 + sd)
        Q[:, 2] += .05 * q ** 2 * np.abs(np.sin(P[:, 0] * 2.2 + sd))
        return Q
    def folds(x, v, y0, a=.020):  # hangs from pegs: deep pleats that fade in from the line and never repeat
        p = x + sd * .37 + y0 * 3
        return a * (.25 + .9 * v) * (np.sin(p * 23 + 1.7 * np.sin(p * 5) + v * 1.3) + .5 * np.sin(p * 47 + 2 * v + 1.2 * np.sin(p * 9)))

    def cloth(x, y, w, h, c, what):
        m = Mat("plastic", c, .95, wear=0, dirt=.10, var=.05, dust=.1)

        def sheet(fx, z0, z1, off, nu, nv, lo=0.0, hi=1.0):  # fx(v) -> left and right edge; v runs down
            def fn(u, v):
                l, r = fx(v)
                X = x + l + (r - l) * u
                peg = .012 * np.sin(u * math.pi) * (1 - np.clip(v * 3, 0, 1)) if off else 0
                return np.column_stack([X, y + off + folds(X, lo + (hi - lo) * v, y), f(X) - z0(u) - (z1(u) - z0(u)) * v - peg])
            k.grid(fn, nu, nv, m, thick=.0022)
        flat = lambda q: (lambda u: 0 * u + q)
        if what in ("sheet", "towel"):
            for s, hh in ((-1, h), (1, h * k.u(.55, .95))):  # folded over the line
                sheet(lambda v: (-w / 2 + .012 * v, w / 2 - .012 * v), flat(-.004), flat(hh), s * .006, max(8, int(w * 26)), 8)
        elif what == "shirt":
            q, z = w, h
            for s in (-1, 1):
                sheet(lambda v: (-q * np.interp(v, [0, .1, 1], [.23, .262, .268]), q * np.interp(v, [0, .1, 1], [.23, .262, .268])), lambda u: z * .055 * np.sin(u * math.pi) ** 8 * (1 if s < 0 else .4), flat(z * .64), s * .010, 14, 7)
                for t in (-1, 1):  # sleeves hang down from the shoulder seam
                    def slv(u, v, t=t, s=s):
                        a0, a1 = np.array([.225 * q, .012 * z]), np.array([.262 * q, .19 * z])
                        b0, b1 = np.array([.42 * q, .20 * z]), np.array([.315 * q, .285 * z])
                        P = (a0 * (1 - u)[:, None] + a1 * u[:, None]) * (1 - v)[:, None] + (b0 * (1 - u)[:, None] + b1 * u[:, None]) * v[:, None]
                        X = x + t * P[:, 0]
                        return np.column_stack([X, y + s * .010 * np.sin(u * math.pi) + .008 * np.sin(v * 9 + u * 5 + sd), f(X) - P[:, 1]])
                    k.grid(slv, 3, 4, m, thick=.0022)
            k.tube([(x + t * .075 * q, y - .013, f(x) - .055 * z * math.sin((t * .14 + .5) * math.pi) ** 8 - .002) for t in np.linspace(-1, 1, 7)], .005, m.but(tint=m.tint * .75), 4, detail=True)
        elif what == "trousers":
            for t in (-1, 1):
                for s in (-1, 1):
                    sheet(lambda v, t=t: tuple(sorted((t * w * (.004 + .075 * v), t * w * np.interp(v, [0, .3, 1], [.205, .215, .235])), key=lambda e: float(np.mean(e)))), flat(0), flat(h * k.u(.97, 1.03)), s * .012, 6, 9)
            k.box((x, y - .017, f(x) - .022), (w * .40, .006, .038), m.but(tint=m.tint * .7), .001, (4, 1, 1), detail=True)
        else:  # socks and smalls in a row
            for i in range(4):
                with k.at(x + (i - 1.5) * .11, y, f(x), rx=90, rz=0):
                    k.prism(np.array([(-.035, 0), (.035, 0), (.037, -.16), (.075, -.2), (.06, -.235), (-.02, -.225), (-.036, -.17)]) * k.u(.85, 1.1), -.004, .004, Mat("fleece", k.pick(cols), .95, wear=0, dirt=.1), .001)
        for s in ((-1, 1) if what != "small" else (-1.0, -.33, .33, 1.0)):  # pegs
            px = x + s * (w * (.44 if what != "shirt" else .20) if what != "small" else .165)
            k.box((px, y, f(px) - .012), (.009, .022, .06), Mat("wood", k.pick("#c9a878 #c9a878 #3a7ab0 #d8502c"), .7, wear=0, dirt=.2), .001, detail=True)
    sets = k.each([[(-.62, -.3, 1.15, .95, 0, "sheet"), (.55, -.3, .62, 1.0, 1, "shirt"), (.0, 0, .6, .7, 4, "towel"), (.75, 0, .9, 1.0, 3, "trousers"), (-.6, .3, .9, 1.0, 5, "shirt"), (.6, .3, 1.1, .9, 0, "sheet")],
                   [(-.8, -.3, .9, .95, 2, "shirt"), (-.05, -.3, .9, .9, 7, "shirt"), (.75, -.3, .9, .95, 6, "shirt"), (-.5, .3, .55, .7, 1, "towel"), (.3, .3, .5, 0, 0, "small")],
                   [(0, -.3, 2.2, 1.15, 0, "sheet"), (0, .3, 1.9, 1.05, 1, "sheet"), (.6, 0, .55, .6, 8, "towel")],
                   [(-.8, -.3, .9, 1.0, 3, "trousers"), (-.25, -.3, .9, 1.0, 7, "trousers"), (.35, -.3, .5, 0, 0, "small"), (.9, -.3, .5, .65, 2, "towel"), (-.4, .3, .55, .7, 4, "towel"), (.35, .3, .55, .7, 5, "towel")],
                   [(-.75, -.3, .7, .8, 6, "towel"), (.1, -.3, .5, 0, 0, "small"), (.8, -.3, .7, .75, 8, "shirt"), (-.1, .3, 1.4, 1.0, 4, "sheet")]])
    with k.warp(wave):
        for x, y, w, h, c, what in sets:
            cloth(x, y, w, h, cols[c], what)


@kind("roof_deck", 4, {"roof": 2}, "deck", scale=(1, 1), budget=8000)
def roof_deck(k):
    """a small wooden deck with a railing, 3 x 2.4 m, with what people leave on it"""
    W, D = 3.0, 2.4
    m = Mat("wood_grey" if k.n != 1 else "wood", k.each(["#94846e", "#a8734a", "#80766a", "#a08c70"]), .9, wear=.1, dirt=.5, var=.1)
    v = lambda: m.but(tint=m.tint * k.u(.82, 1.12))
    for x in np.linspace(-W / 2 + .1, W / 2 - .1, 4):
        k.box((x, 0, .07), (.05, D, .14), v(), .002, grain=1)
    n = 16
    for i in range(n):
        k.box((0, (i + .5) / n * D - D / 2, .152), (W, D / n - .007, .025), v(), .002, (3, 1, 1), grain=0)
    H = 1.0
    for x, y in [(-W / 2 + .05, -D / 2 + .05), (0, -D / 2 + .05), (W / 2 - .05, -D / 2 + .05), (-W / 2 + .05, D / 2 - .05), (W / 2 - .05, D / 2 - .05), (-W / 2 + .05, 0), (W / 2 - .05, 0)]:
        k.box((x, y, .165 + H / 2), (.09, .09, H), v(), .004, (1, 1, 3), grain=2)
        k.box((x, y, .165 + H + .03), (.12, .12, .02), v(), .003, detail=True)
    sides = [((-W / 2, -D / 2 + .05), (W / 2, -D / 2 + .05)), ((-W / 2 + .05, -D / 2), (-W / 2 + .05, D / 2)), ((W / 2 - .05, -D / 2), (W / 2 - .05, D / 2))]
    for a, b in sides:
        a, b = np.array([*a, 0.0]), np.array([*b, 0.0])
        for z in ((.165 + H, .27) if k.n != 2 else (.165 + H,)):
            k.beam(a + [0, 0, z], b + [0, 0, z], .09 if z > 1 else .04, .036, v(), (0, 0, 1), .003)
        q = np.linalg.norm(b - a)
        if k.n == 2:  # steel cables
            for z in np.linspace(.27, 1.06, 8):
                k.tube([a + [0, 0, z], b + [0, 0, z]], .0025, ALU, 4)
        else:
            for t in np.arange(.06, 1, .125 / q * (1 if k.lod == 0 else 2.2)):
                p = a + (b - a) * t
                k.box((p[0], p[1], .27 + (H - .1) / 2), (.034, .034, H - .1), v(), .001 if k.n else .002, grain=2)
    c = k.each(["#d8d2c0", "#2f5a72", "#c8502c", "#3a4a3c"])
    for i in range(2):  # low chairs
        with k.at(-.75 + i * .95, .35, .165, rz=k.u(-25, 25)):
            fr = Mat("wood", "#a87a4a", .7, wear=.15, dirt=.4) if k.n != 2 else Mat("paint", "#26282a", .5, .3, wear=.3, dirt=.4)
            for s in (-1, 1):
                k.beam((s * .27, -.32, 0), (s * .27, .36, .62), .035, .022, fr, (1, 0, 0), .003), k.beam((s * .24, .34, 0), (s * .24, -.30, .38), .035, .022, fr, (1, 0, 0), .003)
            k.tube([(-.28, .36, .8), (.28, .36, .8)], .012, fr, 7), k.tube([(-.28, -.32, .36), (.28, -.32, .36)], .012, fr, 7)
            for s in (-1, 1):
                k.beam((s * .27, .1, .38), (s * .27, .37, .82), .035, .022, fr, (1, 0, 0), .003)
            k.grid(lambda u, w: np.column_stack([(u - .5) * .52, -.32 + .68 * w, .36 + .44 * w - .16 * np.sin(w * math.pi) ** .8]), 6, 10, Mat("canvas", c, .85, wear=0, dirt=.35, fade=.4), thick=.004)
    with k.at(.95, .55, .165):  # a crate as a table
        k.box((0, 0, .2), (.42, .36, .4), Mat("wood_grey", "#9a8a70", .9, wear=.3, dirt=.5), .004)
        k.lathe([(.031, 0), (.034, .09), (.030, .09), (.028, .01), (0, .008)], Mat("ceramic", "#e8e4da", .3, wear=0, dirt=.2), 14, c=(.05, .03, .4))
    for x, y in ((W / 2 - .3, D / 2 - .3), (-W / 2 + .32, -D / 2 + .32))[: 1 + k.n % 2]:
        k.lathe([(.12, 0), (.16, .3), (.175, .3), (.175, .34), (.15, .34), (.14, .28), (0, .28)], Mat("terracotta", "#9c6248", .9, wear=.1, dirt=.4), 16, c=(x, y, .165))
        bush(k, (x, y, .165 + .5), .26, ["twig_olive_0", "twig_olive_1"], 70, .16, (1, 1, 1.1), "#b8c8a4", -.6, .45, .2, .4, "#2c3420", .4)
    if k.n in (0, 3):  # string of lamps on poles
        for x in (-W / 2 + .05, W / 2 - .05):
            k.tube([(x, -D / 2 + .05, 1.1), (x, -D / 2 + .05, 2.5)], .016, GALV, 8)
        P = [(x, -D / 2 + .05, 2.46 - .28 * (1 - (2 * x / W) ** 2)) for x in np.linspace(-W / 2 + .05, W / 2 - .05, 17)]
        k.tube(P, .004, BLACK, 4, simplify=False)
        for p in P[1::2]:
            k.lathe([(0, -.075), (.018, -.06), (.02, -.035), (.010, -.012), (.009, 0)], Mat("ceramic", lin("#ffe0a8") * [.5, .4, .26], .15, wear=0, dirt=.1, glow=True), 9, c=p, least=5)


@kind("pipes_on_blocks", 4, {"roof": 3}, "roof", scale=(.9, 1.1), budget=5500)
def pipes_on_blocks(k):
    """a run of conduit, gas and drain pipes across the roof on sleepers, 3 m, with bends and valves"""
    n = k.each([3, 5, 2, 4])
    L = 3.0
    for x in np.linspace(-L / 2 + .3, L / 2 - .3, 4):
        k.box((x, 0, .045), (.09, n * .11 + .16, .09), SLEEPER.but(tint=SLEEPER.tint * k.u(.8, 1.1)), .004, grain=1), k.box((x, 0, .003), (.18, n * .11 + .26, .006), TAR, .001)
        for i in range(n):
            y = (i - (n - 1) / 2) * .11
            k.tube([(x, y - .045, .09), (x, y - .03, .135), (x, y + .03, .135), (x, y + .045, .09)], .008, GALV, 4, flat=.25, up=(1, 0, 0), detail=True)
    for i in range(n):
        y, r = (i - (n - 1) / 2) * .11, k.pick([.011, .013, .021, .027, .034])
        m = [GALV, Mat("paint", "#c9a22c", .5, .2, wear=.5, dirt=.5), Mat("rust", "#7a5440", .8, .4), Mat("steel", "#a8643c", .4, wear=.1, dirt=.5), Mat("plastic", "#d9d7ce", .5, wear=0, dirt=.6)][(i * 2 + k.n) % 5]
        z = .09 + r + .002
        e = k.u(.1, .5)
        P = [(-L / 2, y, z), (L / 2 - e, y, z)]
        if i % 2:
            P += [(L / 2 - e, y, .02)]
        else:
            P += [(L / 2 - e, y, z), (L / 2 - e, y + .35, z), (L / 2 - e, y + .35, .02)][1:]
        k.tube(fillet(P, r * 2.2, 3), r, m, 9)
        for x in (-L * .28 + .07 * i, L * .12 + .05 * i):
            k.tube([(x - .03, y, z), (x + .03, y, z)], r * 1.28, m, 9, detail=True)
        if i == 1:  # a ball valve
            k.tube([(-.16, y, z), (-.04, y, z)], r * 1.7, Mat("steel", "#b39a50", .4, wear=.2, dirt=.4), 10), k.tube([(-.1, y, z), (-.1, y, z + .05)], .007, ALU, 6), k.box((-.05, y, z + .055), (.13, .018, .006), Mat("paint", "#c8a22c", .4, wear=.4), .002)
    if k.n in (1, 3):  # a box where conduits meet
        k.box((-L * .36, 0, .2), (.3, n * .11, .16), Mat("paint", "#9ea39f", .5, .2, wear=.5, dirt=.5), .006, (2, 2, 1)), k.decal("mark_3", (-L * .36, -n * .055 - .001, .2), (0, -1, 0), w=.09, detail=True)


@kind("mini_splits", 4, {"roof": 3, "alley": 2, "yard": 1}, "roof", scale=(.95, 1.05), budget=7500)
def mini_splits(k):
    """two or three heat pumps on a rack or on feet, with lagged pipes"""
    n, tall = k.each([(2, 0), (3, 0), (2, 1), (1, 1)])
    c = k.each(["#dedcd2", "#d2d3cc", "#e4e1d6", "#c9cac4"])
    W, D, H = .84, .31, .62
    for i in range(n):
        x = (i - (n - 1) / 2) * 1.05
        for lv in range(2 if tall else 1):
            z = .14 + lv * .78
            m = Mat("paint", c, .5, .05, wear=.3, dirt=.6, fade=.2)
            with k.at(x, 0, z):
                k.box((0, 0, H / 2), (W, D, H), m, .014, (4, 2, 3))
                with k.at(-.11, -D / 2 - .002, H / 2, rx=90):
                    k.lathe([(.262, 0), (.258, .010), (.246, .012), (.240, .002), (0, .002)][::-1], Mat("plastic", "#141516", .7, wear=0, dirt=.3), 30)
                    for b in range(3):  # fan
                        a = b * TAU / 3 + i
                        k.grid(lambda u, v, a=a: np.column_stack([(.05 + .17 * v) * np.cos(a + (u - .5) * 1.4), (.05 + .17 * v) * np.sin(a + (u - .5) * 1.4), 0.013 + (u - .5) * .016]), 4, 3, Mat("plastic", "#2b2d2f", .5, wear=0, dirt=.5), thick=.003, detail=True)
                    k.lathe(fillet([(.055, .003), (.052, .022), (0, .024)], .006), Mat("plastic", "#2b2d2f", .5), 14)
                    for r in np.linspace(.03, .24, 9 if k.lod == 0 else 4):
                        k.tube(circle(r, 28 if r > .1 else 14, .030 - .014 * (r / .24) ** 3), .0017 if k.lod == 0 else .003, m, 3, closed=True, up=(0, 0, 1), simplify=False)
                    for a in range(8):
                        k.tube([(.05 * math.cos(a * TAU / 8), .05 * math.sin(a * TAU / 8), .031), (.17 * math.cos(a * TAU / 8), .17 * math.sin(a * TAU / 8), .027), (.255 * math.cos(a * TAU / 8), .255 * math.sin(a * TAU / 8), .009)], .0026, m, 3, detail=a % 2 == 1)
                k.box((.32, -D / 2 - .003, H / 2), (.16, .008, H * .92), m, .003), k.decal("maker_4", (.32, -D / 2 - .0072, H * .8), (0, -1, 0), w=.11)
                for q in range(9):
                    k.box((-W / 2 - .002, 0, .1 + q * .05), (.006, D * .8, .008), Mat("paint", "#8f908a", .6), 0, detail=True)
            for s in (-1, 1):
                if not tall:
                    k.box((x + s * .3, 0, .07), (.09, .42, .13), BLACK, .01), k.box((x + s * .3, 0, .137), (.05, .36, .008), GALV, .001)
        if tall:
            for s in (-1, 1):
                for y in (-.2, .2):
                    k.box((x + s * .47, y, .86), (.04, .04, 1.72), GALV, .002, (1, 1, 3), grain=2)
                for z in (.12, .90):
                    k.box((x + s * .47, 0, z), (.04, .44, .04), GALV, .002, grain=1), k.box((x, s * .2, z), (.94, .04, .04), GALV, .002, grain=0)
        lag = Mat("foam", "#26272a" if k.n % 2 else "#e2dfd4", .9, wear=0, dirt=.5)
        k.tube(spline([(x + .43, .02, .3), (x + .53, .05, .28), (x + .52, .22, .1), (x + .45, .42, .04), (x - .2, .5, .035), (-1.2 * (n - 1) / 2 - .6, .55 + .06 * i, .035)], 6), .024, lag, 7)
        k.tube(spline([(x + .43, .0, .24), (x + .5, .03, .2), (x + .5, .3, .03), (x + .3, .46, .02), (-1.2 * (n - 1) / 2 - .6, .62 + .06 * i, .02)], 6), .009, BLACK, 5, detail=True)


@kind("glass_lantern", 3, {"roof": 3}, "roof", scale=(.9, 1.15))
def glass_lantern(k):
    """an old glazed roof lantern: iron bars, wired glass, putty, patches of tar"""
    W, D, H, z0 = k.each([(1.5, 1.1, .55, .3), (2.2, 1.0, .42, .25), (1.2, 1.2, .7, .35)])
    bar = Mat("wood_paint", k.each(["#d8d4c6", "#5a6b62", "#b8b4a6"]), .7, wear=1, dirt=.7)
    gl = Mat("ceramic", "#8fa39c", .12, wear=0, dirt=.6, dust=.9)
    k.box((0, 0, z0 / 2), (W, D, z0), Mat("galv", "#7f8280", .55, wear=.1, dirt=.7), .006, (4, 3, 2)), k.box((0, 0, .012), (W + .22, D + .22, .024), TAR, .008, (4, 3, 1))
    r = max(0, (W - D) / 2)
    A = [(-W / 2, -D / 2), (W / 2, -D / 2), (W / 2, D / 2), (-W / 2, D / 2)]
    T = [(-r, 0), (r, 0), (r, 0), (-r, 0)]
    pt = lambda i, z: np.array([*(np.array(A[i % 4]) * (1 - z) + np.array(T[i % 4]) * z), z0 + H * z])
    for i in range(4):
        a, b, c, d = pt(i, 0), pt(i + 1, 0), pt(i + 1, .97), pt(i, .97)
        k.grid(lambda u, v: (a[None] * (1 - u)[:, None] + b[None] * u[:, None]) * (1 - v)[:, None] + (d[None] * (1 - u)[:, None] + c[None] * u[:, None]) * v[:, None], 4 if k.lod == 0 else 1, 3 if k.lod == 0 else 1, gl, thick=.006)
        k.tube([a, d], .022, bar, 6), k.tube([a, b], .022, bar, 6)
        L = np.linalg.norm(b - a)
        n = max(2, round(L / .33))
        for j in range(1, n):
            p, q = a + (b - a) * j / n, d + (c - d) * j / n
            k.tube([p + [0, 0, .008], q + [0, 0, .008]], .011, bar, 5 if k.lod == 0 else 3, caps=False)
        k.tube([(a + d) / 2 + [0, 0, .012], (b + c) / 2 + [0, 0, .012]], .008, bar, 4, detail=True)
    k.tube([pt(0, .97), pt(1, .97)] if r else [pt(0, .97) - [.03, 0, 0], pt(1, .97) + [.03, 0, 0]], .035, bar, 7)
    for i in range(3):
        k.touch((k.u(-W / 2, W / 2), k.u(-D / 2, D / 2), z0 + .1), .3, .7, dirt=True)
    if k.n == 1:
        with k.at(.45, -.27, z0 + .22, rx=40):
            k.box((0, 0, 0), (.30, .4, .012), Mat("plywood", "#8f7a55", .9, wear=.2, dirt=.6), .001)


@kind("cooling_tower", 3, {"roof": 1}, "roof", scale=(.95, 1.05), budget=7000)
def cooling_tower(k):
    """a cooling tower on a steel frame for the bigger roofs"""
    W, D, H = k.each([(1.8, 1.6, 1.9), (2.4, 1.7, 1.7), (1.5, 1.5, 2.2)])
    m = Mat("galv", k.each(["#9a9e9c", "#a5a69f", "#8d9190"]), .5, wear=.1, dirt=.7, var=.06)
    z0 = .5
    for x in (-W / 2 + .1, W / 2 - .1):
        k.box((x, 0, z0 - .06), (.1, D + .1, .12), Mat("rust", "#6a5a50", .75, .4, wear=.1), .004, (1, 3, 1), grain=1)
        for y in (-D / 2 + .1, D / 2 - .1):
            k.box((x, y, .22), (.1, .1, .44), Mat("rust", "#6a5a50", .75, .4, wear=.1), .004), k.box((x, y, .015), (.24, .24, .03), TAR, .004)
    k.box((0, 0, z0 + H / 2), (W, D, H), m, .01, (4, 4, 5))
    for s in (-1, 1):  # louvres
        for i in range(int((H - .7) / .11)):
            with k.at(0, s * (D / 2 + .012), z0 + .25 + i * .11, rx=s * 35):
                k.box((0, 0, 0), (W * .92, .012, .11), m, .001, (4, 1, 1), grain=0)
        for x in np.linspace(-W / 2, W / 2, 4):
            k.box((x, s * (D / 2 + .006), z0 + H / 2), (.05, .03, H), m, .002, detail=True)
    r = min(W, D) * .40
    k.lathe([(r + .02, z0 + H), (r + .02, z0 + H + .28), (r + .04, z0 + H + .3), (r, z0 + H + .3), (r, z0 + H - .05), (0, z0 + H - .05)], m, 28)
    for i in range(5):
        a = i * TAU / 5
        k.grid(lambda u, v, a=a: np.column_stack([(.1 + (r - .13) * v) * np.cos(a + (u - .5) * .6), (.1 + (r - .13) * v) * np.sin(a + (u - .5) * .6), z0 + H + .12 + (u - .5) * .08]), 3, 4, Mat("steel", "#8d8f8d", .5, dirt=.5), thick=.004)
    for q in np.linspace(.2, 1, 5):
        k.tube(circle(r * q + .01, 26, z0 + H + .3), .004, ALU, 3, closed=True, up=(0, 0, 1))
    for i in range(4):
        k.tube([((r + .01) * math.cos(i * TAU / 8), (r + .01) * math.sin(i * TAU / 8), z0 + H + .3), (-(r + .01) * math.cos(i * TAU / 8), -(r + .01) * math.sin(i * TAU / 8), z0 + H + .3)], .008, ALU, 4)
    for y, q in ((-.3, .09), (.2, .075)):  # mains
        k.tube(fillet([(W / 2, y, z0 + .3), (W / 2 + .3, y, z0 + .3), (W / 2 + .3, y, .02)], .16, 4), q, Mat("paint", "#7f8f9a" if q > .08 else "#5a7a5a", .5, wear=.3, dirt=.6), 12)
        k.lathe([(q, -.02), (q * 1.6, -.02), (q * 1.6, .02), (q, .02)], Mat("rust", "#6a5a50", .7, .4), 14, c=(W / 2 + .3, y, z0 - .1))
    for i in range(7):  # ladder
        k.tube([(-W / 2 - .12, -.2, z0 + .1 + i * .3), (-W / 2 - .12, .2, z0 + .1 + i * .3)], .012, m, 6)
    for y in (-.2, .2):
        k.tube([(-W / 2 - .12, y, .1), (-W / 2 - .12, y, z0 + H + .3), (-W / 2 + .1, y, z0 + H + .3)], .014, m, 6)
    k.touch((0, -D / 2, z0), .9, .7, dirt=True), k.touch((W / 2, 0, z0 + .4), .6, .5, dirt=True)


# ------------------------------------------------------------------ birds
def bird(k, L, body, wing, tail, head, beak, leg, bars=None, pose=0.0, turn=0.0, up=.0, fat=1.0, q=1.0, tip=None):
    """a standing bird L long, looking at -x: body, folded wings, tail, eyes, legs; q: how fine, for the small ones less"""
    cb, cw, ct, ch = lin(body), lin(wing), lin(tail), lin(head)
    n, m = round(15 * q), round(14 * q)
    fine = q
    t = np.linspace(0, 1, n)
    # the spine from the breast to the root of the tail, then neck and head as a second loft
    leg_h = .125 * L
    sp = np.column_stack([-.20 * L + .52 * L * t, 0 * t, leg_h + L * (.17 + .05 * np.sin(t * math.pi) - (.02 + pose * .1) * t)])
    w = L * fat * np.interp(t, [0, .12, .35, .65, 1], [.02, .105, .145, .11, .035])
    h = L * fat * np.interp(t, [0, .12, .35, .65, 1], [.02, .115, .150, .10, .025])
    a = np.linspace(0, TAU, m, endpoint=False)
    rings = [np.column_stack([np.full(m, p[0]), p[1] + q * np.cos(a), p[2] + r * np.sin(a)]) for p, q, r in zip(sp, w, h)]
    fe = Mat("fleece", "#ffffff", .75, wear=0, dirt=.05, var=.04, dust=0)
    z0 = leg_h + .17 * L
    k.loft(rings, fe, sharp=100, tint=lambda V: np.where((V[:, 2:3] > z0 + .07 * L) & (V[:, :1] > -.10 * L), cw * .92, np.where(V[:, 2:3] > z0, cb, cb * .9)) * (1 + .1 * np.sin(V[:, :1] / L * 60)))
    # neck and head
    q0 = np.array([-.05 * L, 0, leg_h + .20 * L])
    H = np.array([-.235 * L - .03 * L * math.cos(turn), .02 * L * math.sin(turn), leg_h + (.42 + up) * L])
    N = spline([q0, (q0 + H) / 2 + [.02 * L, 0, 0], H], round(5 * fine))
    r = np.interp(np.linspace(0, 1, len(N)), [0, .3, .6, .8, 1], [.075, .118, .088, .069, .060]) * L

    def neck(V):
        z = (V[:, 2:3] - leg_h) / L
        c = ch + (cb - ch) * np.clip((.30 - z) / .08, 0, 1)
        if bars and np.ptp(body_ := lin(body)) < .1 and body_.mean() < .5:              # the gloss of a grey pigeon's neck: green above, purple below
            c = c + (lin("#3f6f58") - c) * np.clip(1 - np.abs(z - .33) / .05, 0, 1) * .75
            c = c + (lin("#6d4a6c") - c) * np.clip(1 - np.abs(z - .25) / .05, 0, 1) * .75
        return c
    k.tube(N, r, fe, round(12 * fine), sharp=100, tint=neck)
    d = np.array([-math.cos(turn), math.sin(turn), -.12])
    e = np.array([math.sin(turn), math.cos(turn), 0])
    M = np.eye(4)
    dz = d / np.linalg.norm(d)
    M[:3, 2], M[:3, 0] = dz, e
    M[:3, 1], M[:3, 3] = np.cross(dz, e), H
    hr = .062 * L
    with k.frame(M):
        k.lathe([(0, -hr * 1.05), (hr * .72, -hr * .72), (hr, 0), (hr * .82, hr * .62), (hr * .35, hr * 1.12), (0, hr * 1.2)], fe, round(14 * fine), sharp=120, tint=ch)
        k.lathe([(hr * .30, hr * 1.0), (hr * .26, hr * 1.5), (hr * .12, hr * (2.0 if bars else 2.6)), (0, hr * (2.1 if bars else 2.75))], Mat("plastic", beak, .4, wear=0, dirt=.1), 8, sharp=100)
        if bars:                                                                                  # the white knob over the beak
            k.lathe([(0, -hr * .10), (hr * .16, 0), (0, hr * .16)], Mat("ceramic", "#d8d2c8", .6, wear=0, dirt=0), 8, c=(0, hr * .24, hr * 1.12), detail=True)
        for s in (-1, 1):
            k.lathe([(0, -.004), (hr * .17, 0), (0, .004)], Mat("ceramic", "#e07a2a" if bars else "#e8d9a0", .15, wear=0, dirt=0), 8, c=(s * hr * .87, hr * .22, hr * .22), detail=True)
            k.lathe([(0, -hr * .13), (hr * .10, 0), (0, hr * .13)], Mat("ceramic", "#0c0c0c", .1, wear=0, dirt=0), 7, c=(s * hr * .93, hr * .22, hr * .22), detail=True)
    # wings: they lie on the flanks and meet over the rump
    TX = sp[:, 0]
    for s in (-1, 1):
        dense = (lambda q: np.interp(q, [0, .14, .30, .80, 1], [0, .08, .36, .78, 1])) if bars else (lambda q: np.interp(q, [0, .2, 1], [0, .1, 1]))  # more columns where the bars are

        def wg(u, v, s=s):
            u = dense(u)
            x = -.150 * L + u * .60 * L
            cz = np.interp(x, TX, sp[:, 2]) - np.clip(x - TX[-1], 0, 1) * .22
            ww, hh = np.maximum(np.interp(x, TX, w), .030 * L * (1.6 - u)), np.maximum(np.interp(x, TX, h), .030 * L * (1.6 - u))
            lo, hi = np.interp(u, [0, .12, .45, .8, 1], [30, -12, -26, 8, 50]), np.interp(u, [0, .1, .3, 1], [58, 84, 91, 90])
            a = np.radians(lo + (hi - lo) * v)
            e = 1.02 + .10 * np.sin(np.clip(u, 0, 1) * math.pi) ** .5 * (1 - v ** 4)              # it lies on the back where the two meet
            return np.column_stack([x, s * (ww * e * np.cos(a) + .002 * L), cz + hh * e * np.sin(a) + .006 * L * u])

        def col(u, v):
            u = dense(u)
            c_ = np.tile(cw, (len(u), 1)) * (1 + .12 * np.sin(v * 40 + u * 14))[:, None]
            if bars:
                b = np.maximum(1 - np.abs(u - .47 - .1 * v) / .050, 1 - np.abs(u - .63 - .1 * v) / .056) * (v < .86)
                b = np.clip(b * 2.2, 0, 1)[:, None]
                c_ = lin(bars) * b + c_ * (1 - b)
            end = np.clip((u - (.78 if tip is None else .66)) * (8 if tip is None else 14), 0, 1)[:, None]
            return c_ * (1 - end) + (ct * .6 if tip is None else lin(tip)) * end
        k.grid(wg, round(20 * fine), round((8 if not bars else 7) * fine), fe, thick=.004 * L / .3, tint=col)
    k.grid(lambda u, v: np.column_stack([.26 * L + v * .24 * L, (u - .5) * (.09 + .06 * v) * L, z0 + .02 * L - (.05 + pose * .12) * L * v - .02 * L * np.abs(u - .5) * 2]), 4, 4, fe, thick=.004, tint=lambda u, v: np.tile(ct, (len(u), 1)) * np.where(v > .78, .35 if bars else 1.0, 1)[:, None])
    lg = Mat("plastic", leg, .6, wear=0, dirt=.2)
    for s in (-1, 1):
        f = np.array([-.02 * L, s * .055 * L, 0])
        k.tube([f + [.0 * L, 0, leg_h + .08 * L], f + [.035 * L, 0, leg_h * .85], f + [0, 0, .008 * L]], .0095 * L, lg, 6)
        for q in (-.5, 0, .5, math.pi):
            k.tube([f + [0, 0, .008 * L], f + np.array([-math.cos(q), math.sin(q), 0]) * L * (.085 if q != math.pi else .035) + [0, 0, .005 * L]], .007 * L, lg, 4, detail=abs(q) == .5)


BIRD = {"roof": 3, "park": 2, "fire_escape": 2, "sidewalk_shop": 1, "bus_stop": 1}


@kind("pigeons", 6, BIRD, "bird", scale=(.94, 1.06), budget=8000)
def pigeons(k):
    """one to three pigeons, none like the next"""
    P = [("#7d858e", "#9aa2aa", "#6a727a", "#4a5a5e", "#2a2d33"), ("#5a5f66", "#6d737a", "#4a4f55", "#3a4a48", "#1d1f23"), ("#e6e3dc", "#dcd8cf", "#e6e3dc", "#dcd9d2", "#a08a78"), ("#8f6a56", "#b3958a", "#9a8478", "#7a4a3a", "#6a4030"), ("#3a3d42", "#4a4e54", "#2f3236", "#2f3f3c", "#1a1b1e")]
    for i, (x, y, rz) in enumerate(k.each([[(0, 0, 10)], [(0, 0, -30), (.34, .16, 140)], [(0, 0, 60), (-.3, .2, 20), (.22, .30, 200)], [(0, 0, -80)], [(0, 0, 0), (.02, .28, 25), (.30, .1, 100)], [(0, 0, 160), (.4, -.1, -20)]])):
        c = P[(i * 2 + k.n) % 5]
        with k.at(x, y, 0, rz=rz):
            bird(k, k.u(.29, .33), c[0], c[1], c[2], c[3], "#3a3634", "#b8443a", c[4], k.u(-.3, .5), k.u(-.9, .9), k.u(-.10, .04), k.u(.95, 1.15))


@kind("gulls", 4, {"roof": 3, "waterfront": 5, "park": 1, "parking_lot": 2}, "bird", scale=(.95, 1.06), budget=6500)
def gulls(k):
    """western gulls, one brown one of this year"""
    for i, (x, y, rz) in enumerate(k.each([[(0, 0, 15)], [(0, 0, -40), (.55, .3, 120)], [(0, 0, 70)], [(0, 0, 0)]])):
        young = k.n == 3 or (k.n == 1 and i)
        c = ("#a8937a", "#8f7a62", "#5a4a3c", "#b3a28c") if young else ("#f1efe8", "#6d747c", "#f1efe8", "#f4f2ec")
        with k.at(x, y, 0, rz=rz):
            bird(k, .58, *c, "#e8b42c" if not young else "#2a2624", "#d99a8a", None, k.u(-.2, .2), k.u(-.8, .8), k.u(-.12, -.05), .95, tip=None if young else "#1b1c1f")
