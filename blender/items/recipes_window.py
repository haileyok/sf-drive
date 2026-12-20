"""Behind the glass: what shops put in their windows, and what stands in cafes. The front looks at the street (-y)."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import book, bottle, bush, card, lump, shelf_book

WIN = {"shop_window": 5}
CAFE = {"cafe_inside": 5}
CHROME = Mat("steel", "#b9bbbd", .18, wear=.05, dirt=.1)
BRASS = Mat("steel", "#c09a50", .28, wear=.1, dirt=.2)
BLACK = Mat("plastic", "#1a1b1d", .45, wear=.1, dirt=.15)
OAK = Mat("wood", "#b08a5c", .55, wear=.15, dirt=.15)
PALE = Mat("wood", "#cdb48c", .6, wear=.1, dirt=.1)
WHITE = Mat("ceramic", "#e9e6de", .2, wear=0, dirt=.1)


def tag(k, i, p, n=(0, -1, .5), w=.075):
    """a price on a folded card"""
    k.decal(f"tag_{i % 14}", p, n, w=w, flat=True, wear=0, dirt=.05)


# ------------------------------------------------------------------ people without heads
def figure(f=1.0):
    """heights over the crotch, half widths, half depths and middles of a body; f: 1 = hers, 0 = his"""
    Z = np.array([0, .06, .14, .24, .33, .42, .50, .56, .60, .625, .66, .70])
    W = np.array([.150, .175, .178, .135 + .02 * (1 - f), .145 + .015 * (1 - f), .165 + .012 * (1 - f), .185 + .015 * (1 - f), .175 + .02 * (1 - f), .12, .068, .052, .050])
    D = np.array([.095, .110, .115, .088, .092, .108 + .012 * f, .102, .085, .07, .055, .050, .050])
    Y = np.array([.01, .012, .010, .0, -.004, -.014 * f - .004, -.006, .004, .012, .014, .010, .006])
    return Z, W, D, Y


def chest(x, z, f=1.0, side=-1):
    """y of the body's front (or back) at x, z"""
    Z, W, D, Y = figure(f)
    c = np.clip(np.abs(x) / np.interp(z, Z, W), 0, .98) ** (1 / .9)
    return np.interp(z, Z, Y) + side * np.interp(z, Z, D) * np.sqrt(1 - c * c)


def torso(k, m, z0=.0, f=1.0, top=True, tint=None, slim=1.0):
    """a body from the hips to the neck; z0 = height of the crotch. slim: how much of it is left under clothes"""
    Z, W, D, Y = figure(f)
    q = np.where(Z < .57, slim, 1)
    W, D = W * q, D * q
    n = 24
    a = np.linspace(0, TAU, n, endpoint=False)
    k.loft([np.column_stack([w * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .9, y + d * np.sin(a) * np.where(np.sin(a) < 0, 1.0, .95), np.full(n, z0 + z)]) for z, w, d, y in zip(Z, W, D, Y)], m, sharp=90, **({"tint": tint} if tint else {}))


def limb(k, pts, r, m, **kw):
    P = spline(pts, 4)
    k.tube(P, np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(r)), r), m, 12, sharp=90, **kw)


@kind("mannequin", 7, WIN, "window", scale=(.97, 1.03), budget=8000)
def mannequin(k):
    """dressed figures: coat, dress, suit, shirt and jeans, a raincoat, only a sweater, knitwear"""
    skin = Mat("plastic", k.each(["#e6e2da", "#d9d4c8", "#2a2b2d", "#e6e2da", "#c9a88a", "#2a2b2d", "#d9d4c8"]), .3, wear=0, dirt=.05).but(fixed=True)
    f = k.each([1, 1, 0, 0, 1, 1, 1])
    z0 = .84
    head = k.n % 3 != 1
    k.lathe(fillet([(0, 0), (.17, 0), (.17, .008), (0, .012)], .003), CHROME, 28), k.tube([(.05, .06, 0), (.05, .03, .45)], .007, CHROME, 7)
    # legs, one a little forward
    for s, y in ((-1, -.05), (1, .04)):
        if k.n not in (2, 3):  # no legs inside trousers
            limb(k, [(s * .085, .01, z0 + .06), (s * .095, y * .4, z0 - .30), (s * .09, y, .44), (s * .092, y + .015, .25), (s * .09, y + .02, .06)], [.084, .076, .050, .052, .030], skin)
        else:
            limb(k, [(s * .097, y + .012, .30), (s * .092, y + .02, .06)], [.040, .032], skin)
        with k.at(s * .09, y - .03, .0):  # shoes
            sh = Mat("leather", k.each(["#2a1c14", "#8a2f2a", "#17181a", "#e6e0d2", "#26343c", "#4a2f20", "#3a3a34"]), .35, wear=.1, dirt=.05)
            k.loft([np.column_stack([w * np.cos(np.linspace(0, TAU, 12, endpoint=False)), y_ + d * np.sin(np.linspace(0, TAU, 12, endpoint=False)), np.full(12, z)]) for z, w, y_, d in ((0, .040, -.03, .125), (.02, .042, -.03, .127), (.045, .040, -.015, .105), (.08, .036, .03, .055), (.11, .036, .035, .045))], sh, sharp=60)
    torso(k, skin, z0, f, slim=.79)
    if head:
        k.loft([np.column_stack([w * np.cos(np.linspace(0, TAU, 18, endpoint=False)), y + d * np.sin(np.linspace(0, TAU, 18, endpoint=False)), np.full(18, z0 + .68 + z)]) for z, w, d, y in ((0, .048, .048, .0), (.03, .050, .058, -.012), (.055, .058, .080, -.012), (.09, .068, .090, -.008), (.14, .074, .096, .0), (.18, .070, .090, .004), (.21, .054, .070, .008), (.23, .028, .036, .008), (.235, .004, .006, .008))], skin, sharp=100)
    # arms
    A = k.each([[(-.20, .0, .56), (-.27, .02, .32), (-.26, -.06, .08)], [(-.19, .0, .56), (-.30, .03, .36), (-.17, -.04, .20)], [(-.21, 0, .56), (-.26, .03, .30), (-.24, -.02, .04)]])
    B = k.each([[(.20, .0, .56), (.28, .03, .34), (.19, -.08, .16)], [(.19, 0, .56), (.25, .02, .32), (.25, -.05, .08)], [(.21, 0, .56), (.27, .02, .32), (.25, -.03, .05)], [(.21, 0, .56), (.29, .04, .36), (.14, -.12, .32)]])
    A, B = ([(p[0][0] * .55, .004, .565), (p[0][0] * .93, .002, .545), *p[1:]] for p in (A, B))  # they start inside the shoulder
    for P in (A, B):
        P = [np.array(p) + [0, 0, z0] for p in P]
        limb(k, P + [P[-1] + (P[-1] - P[-2]) * .35], [.036, .046, .040, .029, .018], skin)
    # clothes: skins over the body with folds, open at the hem
    sd = k.seed % 991

    def garment(m, zs, ws, ds, ys, folds=.008, nf=9, hem=0.0, tint=None, thick=.004, open_=None):
        zs, ws, ds, ys = (np.asarray(q, float) for q in (zs, ws, ds, ys))

        def fn(u, v):
            t = v * (len(zs) - 1)
            i = np.arange(len(zs))
            z, w, d, y = (np.interp(t, i, q) for q in (zs, ws, ds, ys))
            a = u * TAU + math.pi / 2
            if open_:
                a = math.pi * 1.5 + math.radians(open_) + u * (TAU - 2 * math.radians(open_))
            e = np.column_stack([np.cos(a), np.sin(a), z * .8])
            q = 1 + (folds * np.sin(a * nf + 3 * vnoise(e, .8, sd)) + folds * 1.6 * (vnoise(e * [1, 1, 3], .5, sd + 3) - .5)) / np.maximum(.09, w) * np.clip((zs.max() - z) / .35, .12, 1)
            return np.column_stack([w * q * np.cos(a), y + d * q * np.sin(a), z0 + z + hem * np.sin(a * 5) * (v < .03)])
        k.grid(fn, 48, 3 * (len(zs) - 1), m, thick=thick, closed_u=not open_, sharp=80, solid=True, **({"tint": tint} if tint else {}))

    def sleeve(P, r, m):
        P = [np.array(p) + [0, 0, z0] for p in P]
        Q = spline(P, 4)
        r = [r[0] * .72, *r]
        rr = np.interp(np.linspace(0, 1, len(Q)), np.linspace(0, 1, len(r)), r) * (1 + .05 * np.sin(np.arange(len(Q)) * 2.2))
        k.tube(Q, rr, m, 13, sharp=85)
    if k.n == 0:  # a long wool coat, belted
        m = Mat("fleece", "#a8763e", .95, wear=0, dirt=.05)
        garment(m, [-.42, -.2, 0, .14, .245, .30, .42, .52, .585, .625], [.27, .25, .222, .205, .150, .165, .192, .215, .16, .085], [.20, .185, .165, .15, .112, .118, .138, .132, .10, .08], [.01] * 10, .012, 7)
        for P in (A, B):
            sleeve([p * np.array([1, 1, 1]) for p in P], [.068, .058, .050], m)
        garment(m.but(tint=m.tint * .55), [.222, .262], [.171, .171], [.130, .130], [.01, .01], 0, 1), k.box((.03, -.124, z0 + .242), (.05, .012, .055), BRASS, .003)
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: np.column_stack([s * (.02 + .09 * v * (1 - .6 * u)), -.128 - .015 * u + .10 * v ** 2 * (u > .5), z0 + .36 + .26 * u + .02 * v]), 5, 4, m, thick=.007)
        for z in (.05, .16):
            k.box((.05, -.172, z0 + z), (.022, .006, .022), BLACK, .003, detail=True)
    elif k.n == 1:  # a summer dress with stripes
        c0, c1 = lin("#e4ddca"), lin("#2f5a7a")
        m = Mat("plastic", "#ffffff", .9, wear=0, dirt=.05)
        st = lambda u, v: np.where((np.sin(u * TAU * 26) > .1)[:, None], c0, c1)
        garment(m, [-.32, -.15, 0, .12, .24, .33, .43, .50, .545], [.33, .285, .235, .195, .146, .154, .176, .19, .165], [.27, .23, .185, .15, .100, .104, .128, .118, .10], [.01] * 9, .026, 12, .010, tint=st)
        for s in (-1, 1):
            k.tube([(s * .10, -.085, z0 + .54), (s * .115, .01, z0 + .605), (s * .10, .085, z0 + .54)], .008, m.but(tint=c1), 5)
    elif k.n == 2:  # a suit
        m, sh = Mat("fleece", "#2b3546", .9, wear=0, dirt=.05), Mat("plastic", "#e9e6dd", .85, wear=0, dirt=.03)
        garment(sh, [.1, .3, .45, .56, .615, .65], [.152, .156, .174, .176, .098, .064], [.110, .102, .110, .092, .073, .062], [.0] * 6, .003, 5)
        garment(m, [-.05, .05, .16, .27, .40, .51, .575, .61], [.215, .205, .192, .172, .195, .222, .185, .115], [.148, .142, .135, .120, .134, .124, .10, .082], [.006] * 8, .006, 5, open_=14)
        for P in (A, B):
            sleeve(P, [.064, .055, .046], m), k.tube([np.array(P[-1]) + [0, 0, z0] + (np.array(P[-1]) - np.array(P[-2])) * q for q in (-.05, .10)], .037, sh, 13)
        garment(m, [-.03, .05, .13, .20], [.172, .184, .180, .168], [.122, .130, .126, .112], [.008] * 4, .003, 5)
        for s in (-1, 1):  # trousers, lapels
            limb(k, [(s * .085, .012, z0 + .10), (s * .10, -.02 * s, z0 - .30), (s * .098, (-.05 if s < 0 else .04) + .005, .42), (s * .097, (-.05 if s < 0 else .04) + .012, .075)], [.112, .100, .082, .076], m)
            k.grid(lambda u, v, s=s: np.column_stack([s * (.022 + .065 * u + .02 * v), -.142 + .045 * u - .005 + .03 * v ** 3, z0 + .30 + .27 * v]), 3, 6, m.but(tint=m.tint * 1.15), thick=.005)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (.03 + .035 * v), -.118 - .016 * np.sin(v * 2.5), z0 + .60 - .30 * v]), 2, 6, Mat("plastic", "#8a2f2a", .6, wear=0), thick=.004)
    elif k.n == 3:  # open shirt over a tee, jeans
        den, sh, te = Mat("canvas", "#33475f", .9, wear=.05, dirt=.1), Mat("fleece", "#7a3a2a", .95, wear=0, dirt=.05), Mat("plastic", "#d9d6cc", .9, wear=0)
        garment(te, [-.02, .12, .28, .42, .53, .60], [.192, .188, .172, .186, .20, .105], [.128, .128, .112, .124, .108, .078], [.004] * 6, .006, 6)
        c0, c1, c2 = lin("#7a3329"), lin("#26343c"), lin("#c9b48a")
        pl = lambda u, v: np.where((np.sin(v * 60) > .55)[:, None], c1, np.where((np.sin(u * 95) > .6)[:, None], c1 * .8, np.where((np.sin(v * 60 + 1.6) > .96)[:, None], c2, c0)))
        garment(sh, [-.10, .05, .2, .33, .43, .52, .585, .62], [.215, .208, .196, .186, .202, .222, .175, .10], [.152, .148, .138, .128, .138, .126, .10, .082], [.006] * 8, .010, 7, .006, open_=26, tint=pl)
        for P in (A, B):
            q = np.array(P[2]) * .8 + np.array(P[3]) * .2
            sleeve([P[0], P[1], P[2], q], [.066, .062, .052], sh.but(tint=c0))
        garment(den, [-.03, .05, .13], [.166, .174, .165], [.114, .118, .110], [.008] * 3, .002, 5)
        for s in (-1, 1):
            limb(k, [(s * .085, .012, z0 + .10), (s * .10, -.02 * s, z0 - .30), (s * .098, (-.05 if s < 0 else .04) + .005, .42), (s * .097, (-.05 if s < 0 else .04) + .012, .09)], [.110, .096, .074, .066], den)
    elif k.n == 4:  # a yellow raincoat with its hood up
        m = Mat("rubber", "#d9a21e", .35, wear=0, dirt=.05)
        garment(m, [-.30, -.1, .08, .25, .40, .52, .59, .63], [.30, .26, .225, .195, .205, .225, .175, .11], [.23, .20, .165, .145, .15, .135, .115, .095], [.01] * 8, .012, 8)
        for P in (A, B):
            sleeve(P, [.074, .066, .060], m)

        def hood(u, v):
            a, p = (u - .5) * 2 * 2.35 + math.pi / 2, v * 1.45
            return np.column_stack([.108 * np.cos(a) * np.cos(p) ** .8, .012 + .128 * np.sin(a) * np.cos(p) ** .8 - .02 * v, z0 + .64 + .10 + .17 * np.sin(p) - .11 * (1 - v) ** 2])
        k.grid(hood, 18, 9, m, thick=.004, sharp=85)
        for i in range(5):
            k.box((0, -.165 - .012 * (i == 0), z0 + .44 - i * .13), (.02, .02, .02), BLACK, .004, detail=True)
    elif k.n == 5:  # a sweater and a pleated skirt
        m = Mat("fleece", "#c9c0ae", .98, wear=0, dirt=.05, scale=1.6)
        garment(m, [.06, .12, .25, .36, .45, .53, .59, .66], [.185, .20, .178, .182, .204, .222, .16, .070], [.13, .142, .124, .128, .146, .132, .105, .068], [.004] * 8, .007, 6, thick=.007)
        for P in (A, B):
            sleeve(P, [.070, .066, .046], m)
        sk = Mat("fleece", "#3f4a3a", .95, wear=0)
        garment(sk, [-.36, -.18, 0, .10], [.30, .255, .20, .172], [.24, .20, .155, .125], [.01] * 4, .020, 22)
    else:  # an apron dress and a scarf
        m, sc = Mat("canvas", "#6d5a7a", .95, wear=0, dirt=.05), Mat("fleece", "#d8a83c", .98, wear=0)
        garment(m, [-.40, -.2, 0, .14, .26, .36, .45, .52], [.29, .255, .215, .192, .162, .168, .182, .175], [.23, .20, .165, .145, .112, .115, .132, .10], [.01] * 8, .016, 10)
        for P in (A, B):
            sleeve(P, [.066, .056, .044], Mat("plastic", "#e4ded0", .9, wear=0))
        for q, r in ((.60, .10), (.635, .092)):
            t = np.linspace(0, TAU, 17)[:-1]
            k.tube(np.column_stack([r * np.cos(t), .005 + r * .95 * np.sin(t), z0 + q + .015 * np.sin(t)]), .030, sc, 9, closed=True, up=(0, 0, 1))
        k.grid(lambda u, v: np.column_stack([-.05 + (u - .5) * .09, -.125 - .02 * np.sin(u * 9) * v - .012 * v, z0 + .60 - .42 * v]), 6, 8, sc, thick=.010)


@kind("dress_form", 4, WIN, "window", scale=(.96, 1.04), budget=6000)
def dress_form(k):
    """a tailor's bust on a turned stand, pins, tape, a half-made jacket, hats"""
    c = k.each(["#cbb994", "#3a3f44", "#b9afa0", "#8a4a44"])
    z = .92
    m = Mat("canvas", c, .95, wear=0, dirt=.15)
    torso(k, m, z, 1)
    k.lathe(fillet([(0, .70), (.053, .70), (.056, .71), (.03, .735), (.034, .76), (.016, .79), (0, .80)], .006), OAK, 18, c=(0, .006, z))
    k.lathe([(0, .0), (.145, 0), (.15, .012)], OAK, 24, c=(0, .01, z - .012), sy=.65)
    k.tube([(0, .01, .28), (0, .01, z)], .016, OAK, 10)
    k.lathe(fillet([(.016, .52), (.030, .56), (.022, .62), (.034, .68), (.016, .72)], .01), OAK, 14, c=(0, .01, 0))
    for i in range(3):
        a = i * TAU / 3 + .4
        k.tube(spline([(0, .01, .34), (.10 * math.cos(a), .10 * math.sin(a), .30), (.20 * math.cos(a), .20 * math.sin(a), .08), (.27 * math.cos(a), .27 * math.sin(a), .015)], 4), [.018] * 6 + [.014] * 7, OAK, 8)
    seam = Mat("canvas", lin(c) * .6, .9, wear=0)
    for x in (-.07, 0, .07):  # seams
        for q in (-1, 1):
            k.tube([(x * w, chest(x * w, zz, 1, q) + q * .0006, z + zz) for zz, w in zip(np.linspace(.01, .58, 22), np.interp(np.linspace(.01, .58, 22), [0, .14, .24, .42, .58], [1.1, 1.1, .8, 1.15, .6]))], .0016, seam, 4, detail=True)
    if k.n in (0, 2):  # a tape measure round the neck
        tp = Mat("plastic", "#e8c23a", .5, wear=0)
        s_ = np.concatenate([np.linspace(0, .40, 16), np.linspace(.44, .56, 6), np.linspace(.60, 1, 16)])
        P = []
        for q in s_:  # down one side, round the neck, down the other
            zz = np.interp(q, [0, .40, .5, .60, 1], [.16, .575, .632, .575, .27])
            x = np.interp(q, [0, .3, .40, .5, .60, .7, 1], [-.085, -.092, -.070, 0, .070, .092, .080])
            P.append((x, chest(x, zz, 1, -1) - .0022 if abs(q - .5) > .11 else .012 + .066 * math.cos((q - .5) / .11 * math.pi / 2) - .02 * abs(q - .5) / .11, z + zz))
        P = np.array(P)
        N = np.array([(x * 4, -1, .15) if abs(q - .5) > .11 else (x * 9, .6, .7) for (x, _, _), q in zip(P, s_)])
        k.tape(P, N / np.linalg.norm(N, axis=1, keepdims=True), .018, tp, off=.001, conform=False)
    if k.n in (1, 2):  # half a jacket, basted in white
        w = Mat("fleece", "#4a5a6a" if k.n == 1 else "#7a6a54", .95, wear=0)

        def half(u, v):
            a = math.pi * 1.5 + .06 + u * (math.pi - .06)
            zz = v * .60
            W, D = np.interp(zz, [0, .14, .24, .42, .52, .60], [.215, .205, .165, .195, .205, .13]), np.interp(zz, [0, .14, .24, .42, .52, .60], [.15, .14, .11, .138, .118, .085])
            return np.column_stack([W * np.cos(a), .005 + D * np.sin(a), z + zz - .06])
        k.grid(half, 16, 12, w, thick=.005, sharp=85)
        for i in range(12):
            p = half(np.array([.03]), np.array([.08 + i * .07]))[0]
            k.box(p + [0, -.004, 0], (.002, .002, .022), Mat("canvas", "#f0ece0", .9, wear=0), 0, detail=True)
    if k.n == 3:  # beads
        for r, n, zc in ((.075, 34, .52), (.10, 44, .47)):
            t = np.linspace(0, TAU, n, endpoint=False)
            for a in t:
                x, y = r * math.cos(a), r * .9 * math.sin(a)
                k.lathe([(0, -.006), (.006, 0), (0, .006)], Mat("ceramic", "#d9c9a0" if r > .08 else "#2f6f6a", .1, wear=0, dirt=0), 6, c=(x, .0 + y - .045 * (y < 0), z + zc + .06 * (math.sin(a) + 1) * .6), detail=True)


@kind("cake_stand", 5, {"shop_window": 5, "cafe_inside": 4, "market": 1}, "window", scale=(.95, 1.05), budget=7000)
def cake_stand(k):
    """a layer cake, tarts, macarons, croissants under a dome, a wedding cake"""
    r = k.each([.17, .19, .15, .18, .20])
    h = k.each([.14, .10, .18, .10, .08])
    st = Mat("ceramic", k.each(["#e9e6de", "#a9c9c0", "#e9e6de", "#d9b8a8", "#e9e6de"]), .15, wear=0, dirt=.05)
    k.lathe(fillet([(0, 0), (.075, 0), (.07, .012), (.022, .03), (.018, h * .6), (.03, h - .012), (r * .97, h - .006), (r, h + .006), (r - .008, h + .006), (r - .014, h), (0, h)], .004), st, 36)
    cream = Mat("paper", "#efe6d2", .75, wear=0, dirt=0)
    if k.n in (0, 4):  # cakes with a slice out
        tiers = [(.115, .11)] if k.n == 0 else [(.15, .10), (.105, .09), (.065, .08)]
        z = h
        for j, (R, H) in enumerate(tiers):
            cut = 45 if k.n == 0 else 0
            ic = Mat("paper", "#6a3a28" if k.n == 0 else "#f1ece2", .55, wear=0, dirt=0)
            k.lathe(fillet([(0, z), (R, z), (R, z + H), (0, z + H)], [0, .002, .010, 0]), ic, 40, a0=-90 + cut / 2, a1=270 - cut / 2)
            if cut:
                for s, a in ((-1, -90 - cut / 2), (1, -90 + cut / 2)):
                    d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
                    nn = np.array([-d[1], d[0]]) * -s
                    for q in range(5):
                        z0, z1 = z + .004 + q * H * .195, z + .004 + (q + 1) * H * .195
                        off = nn * .0005
                        k.add([(*(d * 0 + off), z0), (*(d * (R - .003) + off), z0), (*(d * (R - .003) + off), z1), (*(d * 0 + off), z1)], [[0, 1, 2, 3] if s > 0 else [3, 2, 1, 0]], Mat("soil" if q % 2 == 0 else "paper", "#4a2a1a" if q % 2 == 0 else "#e8c9b0", .95, wear=0, dirt=0, cut=True))
            n = max(6, int(R * 90))
            for i in range(n):  # piped dots
                a = i * TAU / n
                if cut and abs((math.degrees(a) + 90 + 180) % 360 - 180) < cut / 2 + 5:
                    continue
                k.lathe([(.012, 0), (.013, .006), (.007, .014), (0, .020)], cream, 7, c=(R * .87 * math.cos(a), R * .87 * math.sin(a), z + H - .001), detail=i % 2 == 1)
                if k.n == 0 and i % 2 == 0:
                    k.lathe([(0, -.009), (.008, -.004), (.009, .002), (0, .008)], Mat("ceramic", "#a8182a", .15, wear=0, dirt=0), 8, c=(R * .87 * math.cos(a), R * .87 * math.sin(a), z + H + .022), detail=True)
            z += H
        if k.n == 4:
            for i in range(5):
                card(k, f"bloom_{i % 4}", (.03 * math.cos(i * 1.3), .03 * math.sin(i * 1.3), z + .02), (math.cos(i * 1.3) * .6, math.sin(i * 1.3) * .6, 1), .055, cup=.4)
    elif k.n == 1:  # tarts
        for i in range(8):
            a, q = i * TAU / 7, .125 if i < 7 else 0
            c = k.pick(["#b01e2e", "#e0a63a", "#3a2a5a", "#c84a3a"])
            with k.at(q * math.cos(a), q * math.sin(a), h):
                k.lathe(fillet([(0, 0), (.036, 0), (.046, .022), (.041, .022), (.035, .012), (0, .012)], .002), Mat("cardboard", "#c08a4a", .8, wear=0, dirt=.1), 14)
                for j in range(7):
                    b, e = j * TAU / 6, .025 if j < 6 else 0
                    k.lathe([(0, -.008), (.010, -.003), (.011, .003), (0, .010)], Mat("ceramic", lin(c) * k.u(.8, 1.2), .12, wear=0, dirt=0), 7, c=(e * math.cos(b), e * math.sin(b), .020), detail=j % 2 == 1)
    elif k.n == 2:  # a tower of macarons
        for lv in range(6):
            n = 9 - lv
            R = .105 - lv * .013
            for i in range(n):
                a = (i + lv * .5) * TAU / n
                c = lin(["#d9a0b0", "#a9c98a", "#e8cf8a", "#8a6a54", "#b8a0cf", "#e8a878"][(lv + i) % 6])
                with k.at(R * math.cos(a), R * math.sin(a), h + .012 + lv * .036, ry=0, rz=math.degrees(a)):
                    with k.at(0, 0, .012, ry=68):
                        for s in (-1, 1):
                            k.lathe([(0, s * .004), (.019, s * .004), (.021, s * .008), (.017, s * .013), (0, s * .016)], Mat("paper", c, .6, wear=0, dirt=0), 12, sharp=80)
                        k.lathe([(.017, -.004), (.018, 0), (.017, .004)], cream, 12, detail=True)
        k.lathe([(.10, h), (.02, h + .22), (0, h + .22)], Mat("paper", "#e9e4da", .8, wear=0), 14)
    else:  # croissants under glass
        for i in range(6):
            a, q, z = i * TAU / 5, .09 if i < 5 else .0, h + .026 + (.045 if i == 5 else 0)
            with k.at(q * math.cos(a), q * math.sin(a), z, rz=k.u(0, 360)):
                t = np.linspace(-1, 1, 15)
                P = np.column_stack([.052 * np.sin(t * 1.35), .030 * np.cos(t * 1.35) - .02, 0 * t])
                rr = .027 * (1 - np.abs(t) ** 2.2) + .006 + .0035 * np.abs(np.sin(t * 11))
                k.tube(P, rr, Mat("cardboard", lin("#b8752e") * k.u(.75, 1.15), .5, wear=0, dirt=.1), 9, flat=.85, simplify=False)
        gl = Mat("film", "#cfd8d6", .03, wear=0, dirt=.05)
        t = np.linspace(0, TAU, 40)[:-1]
        for zz, R in ((h + .008, r - .02), (h + .14, r - .035)):
            k.tube(np.column_stack([R * np.cos(t), R * np.sin(t), 0 * t + zz]), .0022, WHITE, 4, closed=True, up=(0, 0, 1))
        k.lathe([(.016, 0), (.012, .015), (.018, .03), (0, .036)], gl.but(cut=False), 12, c=(0, 0, h + .19))
        for i in range(6):  # highlights of the glass bell only: a full bell would hide what is under it
            a = i * TAU / 6
            k.tube([((r - .02) * math.cos(a), (r - .02) * math.sin(a), h + .008), ((r - .035) * math.cos(a), (r - .035) * math.sin(a), h + .14), (.07 * math.cos(a), .07 * math.sin(a), h + .182), (0, 0, h + .192)], .0012, WHITE, 3, caps=False)
    tag(k, k.n * 3 + 3, (0, -r - .03, .035), (0, -1, .5)), k.box((0, -r - .012, .03), (.07, .02, .002), BLACK, 0, detail=True)


@kind("pastry_case", 3, {"cafe_inside": 5, "shop_window": 2}, "counter", scale=(1, 1), budget=8050)
def pastry_case(k):
    """a glass counter with buns, slices and sandwiches on three levels, lit inside"""
    W, D, H = 1.25, .62, 1.22
    c = k.each(["#26282a", "#8a5a34", "#dcd8cc"])
    m = Mat("paint" if k.n != 1 else "wood_finish", c, .45, wear=.3, dirt=.3)
    k.box((0, 0, .24), (W, D, .40), m, .008, (3, 2, 1)), k.box((0, .02, .02), (W - .08, D - .08, .05), BLACK, .003), k.box((0, D / 2 - .012, .82), (W, .02, .78), m, .004)
    for x in (-W / 2 + .012, W / 2 - .012):
        for y, z1 in ((-D / 2 + .012, 1.0), (D / 2 - .03, H)):
            k.box((x, y, (.44 + z1) / 2), (.02, .02, z1 - .44), CHROME, .002, grain=2)
        k.beam((x, -D / 2 + .012, 1.0), (x, -.02, H), .02, .02, CHROME, (1, 0, 0), .002), k.box((x, .14, H), (.02, .32, .02), CHROME, .002, grain=1)
    for y, z in ((-D / 2 + .012, 1.0), (-.02, H), (D / 2 - .02, H)):
        k.box((0, y, z), (W, .02, .02), CHROME, .002, grain=0)
    k.box((0, .14, H + .012), (W, .34, .012), Mat("ceramic", "#c9d2d0", .05, wear=0, dirt=.05), .002)
    k.box((0, -.03, H - .025), (W - .08, .025, .02), Mat("ceramic", lin("#ffdca8") * [.6, .5, .35], .2, wear=0, dirt=0, glow=True), .003)
    glass = Mat("ceramic", "#c9d2d0", .05, wear=0, dirt=.05)
    cols = ["#b8752e", "#8a5428", "#c89a54", "#5a3420", "#d8b078", "#a86a34"]
    for lv, (z, d) in enumerate(((.45, .52), (.72, .40), (.96, .26))):
        y0 = D / 2 - .03 - d
        k.box((0, y0 + d / 2, z), (W - .05, d, .010), glass if lv else WHITE, .001)
        k.box((0, y0 - .002, z + .003), (W - .05, .006, .022), CHROME, .001)
        n = 5
        for i in range(n):
            x = (i - (n - 1) / 2) * (W - .16) / (n - 1) * 1.0
            what = (i * 2 + lv * 3 + k.n) % 5
            tray = Mat("paper", "#e9e4d8", .8, wear=0, dirt=0)
            k.box((x, y0 + d / 2, z + .009), (.20, d - .06, .006), tray if what % 2 else Mat("steel", "#a9abac", .4), .001)
            col = lin(cols[(i + lv * 2 + k.n) % 6])
            rows = max(1, int((d - .08) / .11))
            for r in range(rows):
                for q in (-1, 1):
                    X, Y, Z = x + q * .046 + k.u(-.006, .006), y0 + .07 + r * .11, z + .012
                    mm = Mat("cardboard", col * k.u(.8, 1.2), .6, wear=0, dirt=.05)
                    if what == 0:  # buns
                        k.lathe([(0, 0), (.036, 0), (.042, .014), (.032, .034), (0, .042)], mm, 11, c=(X, Y, Z), sharp=90)
                    elif what == 1:  # croissants
                        t = np.linspace(-1, 1, 9)
                        k.tube(np.column_stack([X + .040 * np.sin(t * 1.3), Y + .022 * np.cos(t * 1.3) - .015, 0 * t + Z + .018]), .020 * (1 - np.abs(t) ** 2.2) + .005, mm, 7, simplify=False)
                    elif what == 2:  # slices of cake
                        k.prism([(X - .036, Y - .040), (X + .036, Y - .040), (X, Y + .05)], Z, Z + .020, mm, 0), k.prism([(X - .036, Y - .040), (X + .036, Y - .040), (X, Y + .05)], Z + .0201, Z + .028, Mat("paper", "#efe6d2", .7, wear=0, dirt=0), 0), k.prism([(X - .036, Y - .040), (X + .036, Y - .040), (X, Y + .05)], Z + .0281, Z + .050, mm, 0)
                    elif what == 3:  # doughnuts
                        t = np.linspace(0, TAU, 12)[:-1]
                        k.tube(np.column_stack([X + .025 * np.cos(t), Y + .025 * np.sin(t), 0 * t + Z + .015]), .0155, mm, 7, closed=True, up=(0, 0, 1)), k.tube(np.column_stack([X + .025 * np.cos(t), Y + .025 * np.sin(t), 0 * t + Z + .020]), .0135, Mat("ceramic", k.pick("#d98aa0 #5a3020 #efe6d2 #8fc0c0"), .2, wear=0, dirt=0), 6, closed=True, up=(0, 0, 1), detail=True)
                    else:  # sandwiches
                        k.box((X, Y, Z + .012), (.075, .08, .020), mm, .006), k.box((X, Y, Z + .025), (.082, .086, .006), Mat("leather", "#6a9a3a", .5, wear=0, dirt=0), .002), k.box((X, Y, Z + .038), (.075, .08, .020), mm, .007)
            tag(k, i + lv * 5 + k.n, (x, y0 - .008, z + .035), (0, -1, .25), .06)


@kind("bottle_shelf", 5, {"shop_window": 5, "restaurant": 1, "cafe_inside": 2}, "shelf", scale=(1, 1), budget=8050)
def bottle_shelf(k):
    """wine lying and standing, spirits, jars of preserves, oils, coffee bags"""
    W, H, D = 1.0, 1.7, .30
    m = k.each([OAK, Mat("wood_finish", "#4a2f1f", .5, wear=.1, dirt=.1), Mat("paint", "#26292b", .5, .2, wear=.2), PALE, Mat("wood_grey", "#8d7a60", .9, wear=.05, dirt=.2)])
    for s in (-1, 1):
        k.box((s * (W / 2 - .012), 0, H / 2), (.024, D, H), m, .002, (1, 2, 5), grain=2)
    k.box((0, D / 2 - .006, H / 2), (W - .02, .010, H), m.but(tint=m.tint * .7), .001, (4, 1, 5), grain=2)
    zs = [.10, .50, .90, 1.30] if k.n != 0 else [.10, .48, .92, 1.34]
    for z in zs + [H - .012]:
        k.box((0, 0, z - .012), (W - .048, D - .01, .022), m, .002, (4, 1, 1), grain=0)
    k.box((0, 0, .045), (W - .05, D - .03, .085), m, .002, grain=0)
    for lv, z in enumerate(zs):
        if k.n == 0 and lv in (0,):  # lying wine in a lattice
            for i in range(5):
                for j in range(3):
                    x, zz = -.38 + i * .19 + (.095 if j % 2 else 0), z + .05 + j * .10
                    if x > .44:
                        continue
                    c = k.pick("#1e2a16 #22301c #151a10")
                    with k.at(x, -.13, zz, rx=-90):
                        k.lathe([(0, .27), (.036, .27), (.037, .09), (.015, .045), (.0145, 0), (0, 0)][::-1], Mat("ceramic", c, .06, wear=0, dirt=.1), 11), k.lathe([(.0162, .04), (.0165, -.001), (0, -.002)], Mat("paint", k.pick("#7a1f22 #1c1d20 #b8924a #26343c"), .35, .5, wear=0), 9)
            continue
        x = -W / 2 + .075
        while x < W / 2 - .06:
            if k.n in (0, 1):
                kd = "wine" if (k.n == 0 or lv < 2) else "spirit"
                c = k.pick("#22301c #1b2616 #4a3a1a #c9c9b0 #2a1a14") if kd == "wine" else k.pick("#a86a2a #c9b48a #d9d9d0 #6a3414 #2a3a2a #c99a4a")
                n = 1 if k.lod else 2
                with k.at(x, -.06 + k.u(-.01, .01), z):
                    h, r = (.30, .037) if kd == "wine" else (.26, .043)
                    P = [(0, 0), (r, 0), (r, h * .60), (r * .4, h * .77), (r * .36, h), (0, h)]
                    k.lathe(fillet(P, [0, .004, .02, .02, .001, 0]) if k.lod == 0 else P, Mat("ceramic", c, .05, wear=0, dirt=.05), 10)
                    k.wrap(f"wine_{k.r.integers(6)}", r + .0003, h * .14, h * .14 + .10, 8, 205, 335), k.lathe([(r * .40, h - .035), (r * .41, h + .001), (0, h + .002)], Mat("paint", k.pick("#7a1f22 #1c1d20 #b8924a #26343c #e9e4d8"), .35, .4, wear=0), 8, detail=True)
                x += .092 if kd == "wine" else .104
            elif k.n in (2, 4):  # jars
                r, h = k.pick([(.042, .11), (.05, .14), (.036, .10)])
                c = k.pick("#c8862a #8a1f2a #7a8a3a #d8a83c #5a2a3a #b8502c #c9b48a")
                st = 2 if h < .12 and k.chance(.5) else 1
                for j in range(st):
                    with k.at(x, -.05 + k.u(-.01, .01), z + j * (h + .004), rz=k.u(-12, 12)):
                        k.lathe(fillet([(0, 0), (r, 0), (r, h * .78), (r * .85, h * .86)], [0, .005, .012, 0]), Mat("ceramic", c, .06, wear=0, dirt=.05, var=.1), 12), k.lathe([(r * .9, h * .84), (r * .92, h), (0, h)], Mat("paint", k.pick("#c9a24a #e9e4d8 #1c1d20 #b8302a"), .35, .5, wear=.1), 12)
                        k.wrap(f"jar_{k.r.integers(8)}", r + .0004, h * .20, h * .20 + .050, 8, 210, 330)
                x += 2 * r + .014
            else:  # bags of coffee
                i = int(k.r.integers(6))
                with k.at(x + .02, -.05, z, rz=k.u(-5, 5)):
                    b = lin(["#e8dfcc", "#1d2024", "#c8452c", "#2f5f6b", "#e0a93c", "#d8c9d2"][i])
                    k.box((0, 0, .105), (.128, .07, .21), Mat("paper", b, .6, wear=0, dirt=.05), .012, (2, 1, 3)), k.box((0, 0, .222), (.126, .010, .035), Mat("paper", b * .8, .6, wear=0), .002)
                    k.decal(f"cbag_{i}", (0, -.0354, .105), (0, -1, 0), w=.12, wear=0, dirt=.05)
                x += .142
    if k.n in (2, 3, 4):
        for i in range(4):
            tag(k, i * 3 + k.n, (-.36 + i * .24, -D / 2 + .004, zs[(i + k.n) % 4] - .012), (0, -1, 0), .05)


@kind("book_display", 4, WIN | {"cafe_inside": 1}, "shelf", scale=(1, 1), budget=8050)
def book_display(k):
    """books face out on steps, in towers, a table of them"""
    if k.n in (0, 2):
        m = PALE if k.n == 0 else Mat("paint", "#2f3f3a", .5, wear=.2)
        for lv in range(3):
            z, y = .16 + lv * .27, -.22 + lv * .20
            k.box((0, y, z / 2), (1.15, .19, z), m, .003, (3, 1, 1), grain=0)
            for i in range(6):
                b = (i + lv * 6 + k.n * 3) % 12
                w, h = k.u(.125, .15), k.u(.19, .235)
                with k.at(-.47 + i * .188 + k.u(-.01, .01), y - .02, z, rx=0):
                    with k.at(0, 0, h / 2 + .004, rx=78):
                        book(k, b, w, h, k.u(.014, .035), hard=k.chance(.5))
                    k.beam((-.04, .03, .002), (-.04, .055, .10), .004, .004, BLACK), k.beam((.04, .03, .002), (.04, .055, .10), .004, .004, BLACK)
    else:
        m = OAK if k.n == 1 else Mat("wood_finish", "#4a2f1f", .5, wear=.1)
        k.box((0, 0, .70), (1.2, .62, .035), m, .004, (4, 2, 1), grain=0)
        for x in (-.55, .55):
            for y in (-.26, .26):
                k.box((x, y, .34), (.05, .05, .68), m, .004, grain=2)
        for i in range(10):
            x, y = -.48 + (i % 5) * .24, -.15 + (i // 5) * .30
            n = int(k.r.integers(1, 6)) if k.lod == 0 else 2
            z = .718
            for j in range(n):
                t = k.u(.016, .036)
                if k.lod:
                    t = .06
                book(k, (i * 3 + (j // 3) + k.n) % 12, .145, .215, t, x + k.u(-.006, .006), y + k.u(-.006, .006), z, 90 * 0 + k.u(-6, 6), k.chance(.5))
                z += t + .0006
        with k.at(.0, .0, .72):
            for i in range(2):
                tag(k, 7 + i, (-.24 + i * .48, -.30, .035), (0, -1, .3))


@kind("shoe_display", 4, WIN, "window", scale=(.97, 1.03), budget=8050)
def shoe_display(k):
    """single shoes on plinths and glass shelves: boots, heels, trainers, loafers"""
    kinds = k.each([["boot", "boot", "loafer", "boot", "loafer"], ["heel", "heel", "heel", "boot", "heel"], ["trainer"] * 5, ["loafer", "trainer", "boot", "loafer", "trainer"]])
    cols = k.each([["#5a3420", "#1c1a19", "#7a4a2a", "#3a3a34", "#8a2f2a"], ["#a8182a", "#17181a", "#d9b8a0", "#2a2a2c", "#c9a24a"], ["#e6e2d8", "#2f6a8a", "#d8502c", "#3a4a3a", "#e0b83a"], ["#4a2a1c", "#e6e2d8", "#7a5a3a", "#26343c", "#a83a3a"]])
    pl = Mat("paint", k.each(["#e4e0d6", "#d8c9c4", "#cfd6d8", "#3a3d3f"]), .5, wear=.15, dirt=.1)
    spots = [(-.42, -.05, .22, .26), (-.14, .06, .42, .24), (.16, -.02, .30, .26), (.44, .08, .58, .24), (.0, -.24, .08, .28)]
    for (x, y, h, w), what, c in zip(spots, kinds, cols):
        k.box((x, y, h / 2), (w, .30, h), pl, .003)
        up = Mat("leather" if what != "trainer" else "canvas", c, .28 if what in ("heel", "loafer") else .55, wear=0, dirt=.03)
        sole = Mat("rubber", "#e6e0d2" if what == "trainer" else "#2a1c14", .6, wear=0, dirt=.05)
        with k.at(x, y, h, rz=k.u(-40, 40) + 90 * (1 if x < 0 else -1) * .5):
            n = 16
            a = np.linspace(0, TAU, n, endpoint=False)
            hl = {"heel": .085, "boot": .035, "loafer": .022, "trainer": .0}[what]
            # the outline of a sole, toe to -y
            def ring(t, w_, z, y0=0.0):
                yy = -np.cos(a) * .135 * t + y0
                ww = np.interp(yy, [-.135, -.08, -.02, .05, .11, .135], [.030, .043, .038, .031, .033, .024]) * w_
                lift = hl * np.clip((yy + .03) / .12, 0, 1) ** 1.2
                return np.column_stack([np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75 * ww, yy, z + lift])
            th = .026 if what == "trainer" else .008
            k.loft([ring(1.0, 1.0, 0), ring(1.02, 1.04, th * .6), ring(1.0, 1.0, th)], sole, sharp=50)
            T = {"heel": [(1.0, 1.0, .0), (.98, .98, .018), (.90, .85, .032)], "loafer": [(1.0, 1.0, 0), (1.0, 1.02, .022), (.93, .90, .045), (.60, .72, .066)], "trainer": [(1.0, 1.0, 0), (1.0, 1.05, .028), (.92, .92, .055), (.62, .78, .085)], "boot": [(1.0, 1.0, 0), (1.0, 1.04, .028), (.92, .92, .058)]}[what]
            R = [ring(t, w_, th + z, .135 * (1 - t) * 1.0) for t, w_, z in T]
            if what == "boot":
                for z, r, yo in ((.10, .043, .078), (.16, .044, .082), (.24, .050, .080)):
                    R.append(np.column_stack([np.sin(a) * r * .86, -np.cos(a) * r + yo - .005, np.full(n, z + hl)]))
            k.loft(R, up, caps=(True, what == "boot"), sharp=70)
            if what != "boot":  # the dark inside
                k.lathe([(.0, 0), (.026, 0)], Mat("leather", "#3a2a20", .8, wear=0, dirt=0), 12, c=(0, .062, th + (.030 if what == "heel" else .062) + hl * .9), sy=1.7)
            if what == "heel":
                k.tube([(0, .112, .085), (0, .120, .04), (0, .122, 0)], [.020, .009, .006], up, 8)
            elif what in ("boot", "loafer"):
                k.box((0, .098, hl / 2), (.052, .062, hl), sole, .004)
            if what in ("trainer", "boot"):
                for i in range(5):
                    if what == "trainer":
                        yy = -.088 + i * .013
                        zz = np.interp(yy, [-.113, -.032], [th + .055, th + .085]) + .001
                    else:  # up the instep, then the shaft
                        zz = [.092, .108, .124, .152, .186][i]
                        yy = np.interp(zz, [th + .058, .10 + hl, .16 + hl, .24 + hl], [-.113, .030, .033, .025]) - .001
                    k.tube([(-.020, yy + .006, zz), (0, yy - .001, zz + .002), (.020, yy + .006, zz)], .0022, Mat("canvas", "#efece2" if what == "trainer" else "#c9a24a", .9, wear=0), 4, detail=True)
        tag(k, k.n * 3 + int(abs(x) * 10), (x + .08, y - .152, h - .03), (0, -1, 0), .05)


@kind("bag_display", 4, WIN, "window", scale=(.97, 1.03), budget=7500)
def bag_display(k):
    """handbags and rucksacks on blocks and a rail"""
    cols = k.each([["#7a3a24", "#26282a", "#c9a24a"], ["#a8182a", "#d9c9b0", "#2f4a44"], ["#3a5a7a", "#8a8f5a", "#d8702a"], ["#1c1d1f", "#6a4a34", "#b8a890"]])
    for i, (x, z, w, h, d) in enumerate(((-.36, .18, .34, .24, .12), (.05, .40, .26, .19, .10), (.40, .10, .30, .34, .13))):
        k.box((x, 0, z / 2), (.34, .28, z), Mat("paint", "#dcd7cc", .5, wear=.1, dirt=.08), .003)
        m = Mat("leather" if (k.n + i) % 3 else "canvas", cols[i], .4 if (k.n + i) % 3 else .9, wear=.08, dirt=.05)
        tr = Mat("leather", lin(cols[i]) * .6, .45, wear=.05)
        with k.at(x, -.01, z, rz=k.u(-14, 14)):
            if i == 2:  # rucksack
                k.pillow((0, 0, h / 2), (w * .9, d, h), m, .05, (7, 3, 7), .02), k.pillow((0, -d * .55, h * .32), (w * .62, d * .45, h * .42), m, .03, (5, 2, 4), .01)
                k.grid(lambda u, v: np.column_stack([(u - .5) * w * .86, -d * .58 * np.sin(v * 1.9) + d * .30 * (1 - v), h * (1.0 + .02 * np.sin(v * 3)) - h * .30 * v ** 2]), 8, 6, tr, thick=.004)
                for s in (-1, 1):
                    k.tube([(s * .05, -d * .62, h * .72), (s * .05, -d * .80, h * .52), (s * .05, -d * .82, h * .40)], .008, tr, 5, flat=.3), k.box((s * .05, -d * .80, h * .50), (.024, .006, .024), BRASS, .002)
                k.tube(spline([(-.03, d * .3, h), (0, d * .3, h + .05), (.03, d * .3, h)], 4), .006, tr, 6)
            else:
                P = [(-w / 2, 0), (w / 2, 0), (w / 2 - (.04 if i == 0 else .0), h), (-w / 2 + (.04 if i == 0 else 0), h)]
                rg = []
                for t, e in ((0, .8), (.06, 1.0), (.5, 1.0), (.85, .75), (1.0, .55)):
                    ww = w * (1 - (.22 * t if i == 0 else .0))
                    rg.append([(px, py, h * t) for px, py in rrect(ww, d * e, min(.03, d * e * .45), 3)])
                k.loft(rg, m, sharp=60)
                k.grid(lambda u, v: np.column_stack([(u - .5) * w * (.80 if i == 0 else 1.01), np.interp(v, [0, .25, .4, 1], [d * .28, -d * .2, -d * .46, -d * .56]), h * np.interp(v, [0, .25, .4, 1], [1.01, 1.03, .96, .42 if i else .62])]), 6, 9, tr if i else m, thick=.005)
                k.box((0, -d * .60, h * (.46 if i else .64)), (.036, .012, .028), BRASS, .003)
                if i == 0:
                    for y in (-d * .22, d * .22):
                        k.tube(spline([(-w * .22, y, h * .95), (-w * .20, y, h + .09), (0, y, h + .13), (w * .20, y, h + .09), (w * .22, y, h * .95)], 5), .0065, tr, 7)
                else:
                    k.tube(spline([(-w * .5, 0, h * .9), (-w * .42, .02, h + .12), (0, .03, h + .20), (w * .42, .02, h + .12), (w * .5, 0, h * .9)], 5), .004, BRASS, 6)
                for s in (-1, 1):
                    k.lathe([(0, -.002), (.007, -.002), (.007, .002), (0, .002)], BRASS, 8, c=(s * w * .22, -d * .5, h * .8), detail=True)
        tag(k, i * 4 + k.n, (x + .1, -.145, z - .035), (0, -1, 0), .055)


@kind("record_bin", 4, WIN | {"sidewalk_shop": 1}, "shelf", scale=(1, 1), budget=8000)
def record_bin(k):
    """crates of records and a wall of sleeves with a turntable"""
    m = k.each([PALE, OAK, Mat("wood_finish", "#4a2f1f", .5, wear=.1), Mat("plywood", "#c9ab7c", .8, wear=.1)])
    if k.n in (0, 3):  # two bins
        for q in range(2 if k.n == 0 else 1):
            x0 = (q - .5) * .70 if k.n == 0 else 0
            with k.at(x0, 0, .62, rx=-8):
                for s in (-1, 1):
                    k.box((s * .335, 0, .13), (.014, .52, .26), m, .002, grain=1)
                k.box((0, -.26, .09), (.67, .014, .18), m, .002, grain=0), k.box((0, .26, .16), (.67, .014, .32), m, .002, grain=0), k.box((0, 0, .006), (.67, .52, .012), m, .001)
                for c_ in range(2):
                    n = 15 if k.lod == 0 else 5
                    for i in range(n):
                        y = -.225 + i * .43 / n
                        with k.at((c_ - .5) * .325, y, .014, rx=-12 + 10 * i / n - k.u(0, 3)):
                            k.box((0, 0, .155), (.31, .004 if k.lod == 0 else .012, .31), Mat("paper", k.pick("#d9d2c0 #26282a #8a3a2a #2f5a6a #c9a24a #e9e4d8"), .6, wear=0), 0)
                            if i in (0, 5, 10):
                                k.decal(f"record_{(i + c_ * 3 + q * 5 + k.n) % 10}", (0, -.0025, .155), (0, -1, 0), w=.31, flat=True, wear=.1)
            for x in (-.30, .30):
                for y in (-.2, .2):
                    h_ = .626 - y * .1405
                    k.box((x0 + x, y, h_ / 2), (.04, .04, h_), m, .003, grain=2)
                k.box((x0 + x, 0, .20), (.025, .40, .04), m, .002, grain=1)
        tag(k, 9, (0, -.28, .70), (0, -1, 0), .09)
    else:  # a wall
        k.box((0, .10, .90), (1.35, .02, 1.40), m, .003, (4, 1, 4), grain=2)
        for r in range(3):
            z = .36 + r * .44
            k.box((0, .055, z - .008), (1.35, .07, .014), m, .002, grain=0), k.box((0, .022, z + .006), (1.35, .008, .022), m, .001, grain=0)
            for i in range(4):
                with k.at(-.50 + i * .333, .055, z, rx=-7):
                    k.box((0, 0, .155), (.31, .004, .31), Mat("paper", "#d9d2c0", .6, wear=0), 0), k.decal(f"record_{(i + r * 4 + k.n * 3) % 10}", (0, -.0025, .155), (0, -1, 0), w=.31, flat=True, wear=.1)
        k.box((0, -.10, .10), (1.35, .40, .20), m, .003, (4, 2, 1), grain=0)
        with k.at(-.3, -.12, .20):  # a turntable
            k.box((0, 0, .045), (.44, .34, .07), Mat("wood_finish", "#6a4028", .4, wear=.1), .006), k.lathe(fillet([(0, .08), (.15, .08), (.15, .094), (0, .094)], .002), CHROME, 34, c=(-.045, 0, 0)), k.lathe([(0, .0965), (.148, .0965), (.148, .094)], Mat("plastic", "#0e0e0f", .25, wear=0, dirt=.05), 34, c=(-.045, 0, 0)), k.lathe([(0, .0970), (.05, .0970)], Mat("paper", "#c8452c", .5, wear=0), 18, c=(-.045, 0, 0))
            k.lathe([(.02, .08), (.02, .11), (0, .115)], CHROME, 12, c=(.165, .10, 0)), k.tube([(.165, .10, .118), (.16, -.04, .112), (.09, -.10, .104)], .004, CHROME, 6)


@kind("guitar_stand", 5, WIN, "window", scale=(.98, 1.02), budget=7500)
def guitar_stand(k):
    """acoustic, two electric ones, a bass, a ukulele with friends"""
    ac = k.n in (0, 4)
    s_ = 1.0 if k.n != 4 else .62
    c = k.each(["#c8924a", "#a8281c", "#2f6f7a", "#17181a", "#a86a34"])
    L = {0: 1.0, 1: .97, 2: .98, 3: 1.14, 4: 1.0}[k.n]
    t = np.linspace(0, 1, 40)
    if ac:  # the figure of eight
        y = np.array([0, .03, .12, .22, .30, .38, .46, .49])
        w = np.array([.0, .10, .19, .175, .125, .145, .10, .0])
        prof = np.interp(t, np.linspace(0, 1, 8), y), np.interp(t, np.linspace(0, 1, 8), w)
        from itemkit import spline as sp
        S = sp([(w_, y_, 0) for w_, y_ in [(.0, 0), (.09, .008), (.175, .07), (.188, .15), (.15, .235), (.122, .285), (.138, .35), (.125, .43), (.06, .478), (.0, .485)]], 4)[:, :2]
        O = np.vstack([S, (S * [-1, 1])[::-1][1:-1]])
    else:
        from itemkit import spline as sp
        H = [(.0, .0), (.10, .005), (.155, .06), (.158, .14), (.118, .22), (.112, .28), (.135, .33), (.128, .40), (.085, .43), (.062, .40), (.03, .375), (-.03, .375), (-.07, .41), (-.12, .47), (-.155, .44), (-.145, .36), (-.112, .28), (-.118, .22), (-.158, .14), (-.155, .06), (-.10, .005)]
        if k.n == 2:
            H = [(x * (1.0 if x > 0 else 1.0), y - (.05 * (x < 0) * (y > .4))) for x, y in H]
        O = sp([(x, y, 0) for x, y in H], 3, closed=True)[:, :2]
    with k.at(0, .02, .10 + .02, rx=78):
        with k.at(s_=s_):
            body = Mat("wood_finish" if ac else "paint", c, .15, .0 if ac else .1, wear=.05, dirt=.05)
            d = .10 if ac else .042
            if ac:
                k.prism(O, -d, -.003, Mat("wood_finish", "#5a3018", .15, wear=.05), .004), k.prism(O * .995, -.003, .001, body, .002)
                k.lathe([(0, .0016), (.048, .0016)], Mat("soil", "#0d0a08", dirt=0, wear=0), 26, c=(0, .305, 0)), k.lathe([(.049, .002), (.060, .002), (.060, .0012)], Mat("wood", "#2a1a10", .4), 28, c=(0, .305, 0))
                k.box((0, .13, .005), (.16, .024, .009), Mat("wood_finish", "#2a1a12", .4), .003)
                neck0, nk = .40, .66
            else:
                k.prism(O, -d, .0, body, .008)
                k.prism(fillet(np.array([(.03, .32), (.055, .10), (.12, .09), (.105, .22), (.07, .32)]), .02, 3, closed=True), .0005, .0025, Mat("plastic", "#e6e0d0" if k.n != 3 else "#8a1f1a", .3, wear=0), .0005)
                for y_ in (.13, .20, .27) if k.n != 3 else (.18, .24):
                    k.box((0, y_, .006), (.085, .022, .010), Mat("plastic", "#e9e2cf" if k.n != 3 else "#111111", .4, wear=0) if y_ != .13 else CHROME, .004)
                k.box((0, .085, .008), (.08, .035, .014), CHROME, .002)
                for i in range(3):
                    k.lathe(fillet([(.011, 0), (.009, .014), (0, .015)], .002), Mat("plastic", "#e6e0d0", .3) if k.n != 3 else CHROME, 10, c=(.095, .15 - i * .035, .003))
                neck0, nk = .33, .66 if k.n != 3 else .84
            k.box((0, neck0 + nk / 2, .004), (.050, nk, .012), Mat("wood_finish", "#3a2418" if k.n != 2 else "#c9a468", .35, wear=.1), .003, grain=1)
            k.tube([(0, neck0 + .02, -.012), (0, neck0 + nk, -.010)], .021, Mat("wood_finish", "#7a4a28" if ac else "#c9a468", .3), 9)
            for i in range(17 if k.lod == 0 else 0):
                k.box((0, neck0 + nk - .02 - (nk - .05) * (1 - 2 ** (-(i + 1) / 12)) * 1.55, .0106), (.048, .0018, .0016), CHROME, 0, detail=True)
            hy = neck0 + nk
            hd = [(-.022, 0), (.022, 0), (.034, .03), (.032, .14), (-.032, .14), (-.034, .03)] if ac else [(-.021, 0), (.021, 0), (.028, .04), (.012, .17), (-.030, .19), (-.045, .15), (-.038, .04)]
            with k.at(0, hy, .0, rx=-8):
                k.prism(hd, -.012, .004, Mat("wood_finish", "#3a2010" if ac else "#c9a468", .3, wear=.05), .002)
                n = 6 if k.n not in (3, 4) else 4
                for i in range(n):
                    sx = (-1 if (i % 2 or not ac) else 1)
                    yy = .03 + (i // 2 if ac else i) * (.045 if ac else .025)
                    k.tube([(sx * .034, yy, -.004), (sx * .056, yy, -.004)], .003, CHROME, 5), k.lathe([(0, -.008), (.008, 0), (0, .008)], CHROME if not ac else WHITE, 7, c=(sx * .058, yy, -.004), detail=True), k.lathe([(.004, 0), (.004, .012), (0, .013)], CHROME, 7, c=(sx * .02, yy, .004), detail=True)
            for i in range(6 if k.n not in (3, 4) else 4):
                x = (i - (2.5 if k.n not in (3, 4) else 1.5)) * .0072
                k.tube([(x * 1.4, .10 if not ac else .13, .015), (x, hy, .013)], .0007, CHROME, 3, caps=False, detail=True)
    # the stand
    st = Mat("paint", "#17181a", .5, .2, wear=.2)
    for s in (-1, 1):
        k.tube([(s * .15 * s_, -.02, 0), (s * .11 * s_, .05, .115), (s * .11 * s_, -.055, .115), (s * .11 * s_, -.06, .15)], .007, st, 6)
    k.tube([(0, .20, 0), (0, .08, .55 * s_)], .008, st, 7), k.tube([(-.11 * s_, .05, .115), (.11 * s_, .05, .115)], .007, st, 6), k.tube([(-.05 * s_, .06, .55 * s_), (.05 * s_, .06, .55 * s_)], .008, st, 6), k.tube([(0, .19, .03), (0, .05, .115)], .006, st, 6)
    tag(k, 6 if ac else 1, (.20 * s_, -.05, .03), (0, -1, .4), .08)


@kind("lucky_cat", 4, {"shop_window": 5, "restaurant": 1, "cafe_inside": 2}, "window", scale=(.7, 1.3), budget=5000)
def lucky_cat(k):
    """waving cats in gold, white, black and pink"""
    c, e = k.each([("#d9a22e", "#a8182a"), ("#ece8df", "#a8182a"), ("#1c1b1c", "#c9a24a"), ("#e0909a", "#2f6a8a")])
    m = Mat("ceramic", c, .10 if k.n else .2, .7 if k.n == 0 else 0, wear=.05, dirt=.05)
    k.lathe([(0, 0), (.085, 0), (.095, .02), (.10, .06), (.085, .12), (.062, .155), (.05, .165)], m, 26, sharp=90)
    n = 22
    a = np.linspace(0, TAU, n, endpoint=False)
    k.loft([np.column_stack([w * np.cos(a), -.005 + d * np.sin(a), np.full(n, z)]) for z, w, d in ((.150, .05, .045), (.165, .073, .062), (.19, .086, .072), (.215, .082, .070), (.238, .062, .054), (.250, .03, .026))], m, sharp=100)
    for s in (-1, 1):
        k.lathe([(.026, 0), (.016, .022), (0, .042)], m, 10, c=(s * .052, 0, .232)), k.lathe([(.016, 0), (.009, .012), (0, .024)], Mat("ceramic", "#d87a84", .3, wear=0, dirt=0), 8, c=(s * .051, -.012, .235), detail=True)
        with k.at(s * .032, -.074, .20, rx=90):
            k.lathe([(0, 0), (.012, 0), (.008, .004), (0, .005)], Mat("ceramic", "#0f0f10" if k.n != 2 else "#e6c23a", .1, wear=0, dirt=0), 12)
        k.lathe([(0, 0), (.030, .0), (.034, .012), (.02, .026), (0, .028)], m, 14, c=(s * .055, -.07, 0), sharp=90)
        for i in (-1, 0, 1):
            k.tube([(s * .035, -.074, .182 + i * .006), (s * .072, -.072, .184 + i * .012)], .0011, Mat("plastic", "#2a2420", .5), 3, detail=True)
    k.lathe([(0, -.004), (.006, 0), (0, .004)], Mat("ceramic", "#c85a5a", .2, wear=0), 8, c=(0, -.080, .188)), k.tube([(-.013, -.077, .176), (0, -.079, .181), (.013, -.077, .176)], .0013, Mat("plastic", "#7a2020", .4), 4, detail=True)
    k.tube([(.062, -.01, .13), (.092, -.025, .18), (.088, -.045, .25), (.082, -.06, .275)], [.022, .021, .020, .022], m, 12, sharp=90)  # the paw that waves
    k.tube([(-.06, -.03, .125), (-.072, -.07, .10), (-.040, -.095, .085)], [.022, .021, .020], m, 11, sharp=90)
    t = np.linspace(0, TAU, 24, endpoint=False)
    k.tube(np.column_stack([.058 * np.cos(t), -.004 + .052 * np.sin(t), 0 * t + .157 - .008 * np.sin(-t)]), .006, Mat("ceramic", e, .3, wear=0), 7, closed=True, up=(0, 0, 1)), k.lathe([(0, -.012), (.010, -.006), (.012, .002), (0, .012)], BRASS if k.n else Mat("ceramic", "#e6c23a", .15, wear=0), 12, c=(0, -.064, .143))
    with k.at(-.018, -.108, .072, rx=78, rz=-6):  # the coin
        k.prism(circle(.034, 22, ry=.052)[:, :2], -.004, .004, Mat("steel", "#d9b24a", .25, wear=.1), .002)
    k.box((-.018, -.1135, .073), (.008, .002, .055), Mat("paint", "#3a2418", .4), 0, detail=True)


@kind("tv_wall", 4, WIN | {"restaurant": 1, "cafe_inside": 1}, "window", scale=(1, 1), budget=6000, lit=True)
def tv_wall(k):
    """screens for sale, old sets stacked, a queue display"""
    if k.n in (0, 2):
        for i, (x, z, w) in enumerate((((-.0, .62, 1.10), (-.30, 1.35, .62), (.36, 1.37, .66)) if k.n == 0 else ((0, .9, 1.25),))):
            h = w * .567
            k.box((x, 0, z), (w + .02, .035, h + .02), BLACK, .003), k.box((x, .03, z), (w * .5, .04, h * .5), BLACK, .01)
            k.box((x, -.0185, z), (w, .002, h), Mat(label=f"screen_{(i + k.n) % 3}", rough=.12, wear=0, dirt=.02, glow=True), 0) if k.n < 0 else k.decal(f"screen_{(i + k.n) % 3}", (x, -.0195, z), (0, -1, 0), w=w, h=h, flat=True, mat=Mat(label=f"screen_{(i + k.n) % 3}", rough=.1, wear=0, dirt=.02, glow=True))
            tag(k, i + 1, (x + w * .42, -.022, z - h / 2 - .035), (0, -1, 0), .07)
        k.box((0, .06, .60 if k.n == 0 else .5), (.06, .05, 1.2 if k.n == 0 else 1.0), BLACK, .003), k.box((0, .04, .02), (.8, .36, .03), BLACK, .004)
    else:
        cab = [Mat("wood_finish", "#6a4026", .4, wear=.2, dirt=.2), Mat("plastic", "#d8702a", .4, wear=.2, dirt=.2), Mat("plastic", "#d9d4c6", .5, wear=.2, dirt=.3)]
        for i, (x, z, w, h, d) in enumerate(((-.27, 0, .56, .42, .36), (.31, 0, .46, .38, .34), (-.05, .42, .44, .36, .32)) if k.n == 1 else ((0, .0, .62, .48, .40), (-.02, .48, .40, .34, .30))):
            m = cab[(i + k.n) % 3]
            k.box((x, 0, z + h / 2), (w, d, h), m, .02, (2, 2, 2)), k.box((x - w * .11, -d / 2 - .004, z + h * .52), (w * .68, .016, h * .80), BLACK, .008)
            q = (i + k.n) % 3

            def bulge_(u, v, x=x, z=z, w=w, h=h, d=d):
                return np.column_stack([x - w * .11 + (u - .5) * w * .60, -d / 2 - .013 - .018 * (1 - (2 * u - 1) ** 2) * (1 - (2 * v - 1) ** 2), z + h * .52 + (v - .5) * h * .68])
            k.grid(bulge_, 8, 6, Mat(label=f"screen_{q}", rough=.08, wear=0, dirt=.05, glow=True))
            for j in range(2):
                with k.at(x + w * .36, -d / 2 - .001, z + h * (.74 - j * .22), rx=90):
                    k.lathe(fillet([(.026, 0), (.024, .010), (.010, .012), (.009, .022), (0, .022)], .002), CHROME, 14)
            for j in range(6):
                k.box((x + w * .36, -d / 2 - .002, z + h * .30 - j * .014), (w * .16, .003, .006), BLACK, 0, detail=True)
        for s in (-1, 1):  # rabbit ears
            k.tube([(-.04, .02, .80), (-.04 + s * .22, .06, 1.20)], .0025, CHROME, 5)


@kind("ceramics_shelf", 4, WIN | {"cafe_inside": 1}, "shelf", scale=(1, 1), budget=8050)
def ceramics_shelf(k):
    """hand-made bowls, mugs, vases and plates on three boards"""
    pal = k.each([["#d9d2c0", "#7a8a84", "#3a4a5a", "#b8845a"], ["#c8d6cc", "#e6e0d2", "#8a9a7a", "#5a6a5a"], ["#2a2c2e", "#e6e0d2", "#c87a4a", "#6a5a4a"], ["#7aa0b0", "#d9c9a0", "#c86a5a", "#e9e4d8"]])
    W = 1.1
    b = [PALE, OAK, Mat("wood_finish", "#3a2418", .5, wear=.1), PALE][k.n]
    for z in (.30, .66, 1.02):
        k.box((0, 0, z - .014), (W, .28, .026), b, .003, (4, 1, 1), grain=0)
    for x in (-W / 2 + .06, W / 2 - .06):
        for y in (-.11, .11):
            k.box((x, y, .55), (.028, .028, 1.10), BLACK if k.n % 2 else b, .002, grain=2)
    for lv, z in enumerate((.30, .66, 1.02)):
        x = -W / 2 + .13
        while x < W / 2 - .10:
            m = Mat("ceramic", lin(pal[int(k.r.integers(4))]) * k.u(.85, 1.1), k.pick([.12, .5]), wear=0, dirt=.05, var=.12)
            what = k.pick(["bowls", "mug", "vase", "plates", "bottle", "mug"])
            foot = Mat("terracotta", "#a8845e", .9, wear=0, dirt=.05)
            y = k.u(-.03, .02)
            if what == "bowls":
                r, n = k.u(.06, .08), 3 if k.lod == 0 else 1
                for j in range(n):
                    k.lathe([(0, .004), (r * .45, 0), (r * .5, .008), (r * .9, .035), (r, .06), (r - .005, .06), (r * .85, .038), (0, .014)], m, 20, c=(x, y, z + j * .020), sharp=70)
                x += .19
            elif what == "mug":
                k.lathe(fillet([(0, 0), (.036, 0), (.040, .01), (.041, .088), (.037, .088), (.035, .012), (0, .012)], .003), m, 20, c=(x, y, z)), k.lathe([(.0365, 0), (.0405, .012)], foot, 18, c=(x, y, z + .0003), detail=True)
                k.tube(spline([(x + .039, y, z + .072), (x + .066, y, z + .066), (x + .066, y, z + .032), (x + .038, y, z + .022)], 4), .0055, m, 7)
                x += .135
            elif what == "vase":
                h, r = k.u(.16, .25), k.u(.045, .065)
                k.lathe(fillet([(0, 0), (r * .55, 0), (r, h * .38), (r * .85, h * .62), (r * .32, h * .84), (r * .42, h), (r * .34, h), (r * .26, h * .84), (0, h * .5)], [0, .004, .05, .04, .02, .002, .002, .01, 0]), m, 22, c=(x, y, z))
                if k.chance(.6):
                    for i in range(3):
                        a = k.u(0, TAU)
                        k.tube(spline([(x, y, z + h * .8), (x + .03 * math.cos(a), y + .03 * math.sin(a), z + h + .1), (x + .07 * math.cos(a), y + .05 * math.sin(a), z + h + .15 + .03 * i)], 3), .0016, Mat("straw", "#a8986a", .9), 4)
                        card(k, f"spike_{i}", (x + .07 * math.cos(a), y + .05 * math.sin(a), z + h + .14 + .03 * i), (math.cos(a + 1.5), math.sin(a + 1.5), .1), .12, cup=.1, tint="#e0c9a0", stalk=True) if f"spike_{i}" in LABELS else None
                x += r * 2 + .05
            elif what == "plates":
                with k.at(x + .02, y + .05, z, rx=76):
                    k.lathe([(0, .0), (.07, 0), (.105, .016), (.103, .020), (.068, .006), (0, .006)], m, 28, c=(0, .105, 0), sharp=60)
                x += .25
            else:
                h = k.u(.18, .24)
                k.lathe(fillet([(0, 0), (.036, 0), (.038, h * .55), (.012, h * .75), (.012, h * .96), (.016, h), (.009, h), (0, h * .9)], [0, .004, .02, .012, .003, .001, .001, 0]), m, 18, c=(x, y, z))
                x += .11
        tag(k, lv * 4 + k.n, (k.u(-.4, .4), -.142, z - .012), (0, -1, 0), .05)


@kind("hat_stand", 4, WIN, "window", scale=(.97, 1.03), budget=6500)
def hat_stand(k):
    """hats on poles of different heights"""
    cs = k.each([["#c9b48a", "#3a2a20", "#26343c"], ["#1c1d1f", "#a8182a", "#d9d2c0"], ["#7a8a5a", "#d8a83c", "#5a3a2a"], ["#d9c9a0", "#4a5a6a", "#8a4a34"]])
    for i, (x, h) in enumerate(((-.30, .42), (.02, .72), (.32, .30))):
        k.lathe(fillet([(0, 0), (.085, 0), (.08, .012), (.014, .03), (.010, .06), (.010, h - .03), (.05, h), (0, h + .01)], .004), OAK if k.n % 2 else BRASS, 18, c=(x, 0, 0))
        what = (i + k.n) % 4
        m = Mat("fleece" if what != 2 else "wicker", cs[i], .95, wear=0, dirt=.05)
        with k.at(x, 0, h - .02, rx=k.u(-4, 6), rz=k.u(-20, 20)):
            if what in (0, 2):  # fedora, straw
                br = .165 if what == 0 else .20
                k.lathe([(.088, .0), (br, .008 if what == 0 else -.006), (br + .002, .012 if what == 0 else -.002), (.09, .006)], m, 36, sy=1.12, sharp=80)

                def crown(u, v):
                    a = u * TAU
                    r = np.interp(v, [0, .7, .9, 1], [.090, .080, .066, 0])
                    z = np.interp(v, [0, .7, .9, 1], [0, .105, .122, .108])
                    dent = .022 * np.exp(-(np.cos(a) * r / .022) ** 2) * (v > .6) * np.clip(-np.sin(a) * .4 + .8, 0, 1)
                    pinch = 1 - .16 * np.exp(-((np.degrees(np.arctan2(np.cos(a), -np.sin(a))) - 0) / 40) ** 2) * v
                    return np.column_stack([r * np.cos(a) * pinch, r * 1.12 * np.sin(a), z - dent])
                k.grid(crown, 30, 10, m, closed_u=True, solid=True, sharp=90)
                k.lathe([(.0905, .004), (.0885, .032)], Mat("canvas", "#1c1a18" if what == 0 else "#a8281c", .8, wear=0), 32, sy=1.12)
            elif what == 1:  # beanie
                k.lathe([(.088, 0), (.094, .02), (.092, .05), (.08, .10), (.05, .14), (0, .152)], m, 28, sharp=90), k.lathe([(.088, -.002), (.099, .0), (.100, .045), (.090, .05)], m.but(tint=m.tint * .85), 28), k.lathe([(0, -.024), (.02, -.012), (.024, .004), (0, .024)], m, 12, c=(0, 0, .168))
            else:  # cap
                k.lathe([(.088, 0), (.092, .03), (.085, .075), (.055, .108), (0, .118)], Mat("canvas", cs[i], .9, wear=0), 26, sharp=90)
                k.grid(lambda u, v: np.column_stack([(u - .5) * .165 * (1 - .15 * v ** 2), -.072 - .085 * v * np.sqrt(np.clip(1 - (2 * u - 1) ** 2 * .8, 0, 1)), .010 - .018 * (2 * u - 1) ** 2 - .008 * v]), 10, 5, Mat("canvas", lin(cs[i]) * .7, .9, wear=0), thick=.003), k.lathe([(0, 0), (.007, 0), (0, .005)], Mat("canvas", cs[i], .9, wear=0), 8, c=(0, 0, .117), detail=True)
        tag(k, i * 3 + k.n + 1, (x + .06, -.09, .02), (0, -1, .6), .055)


@kind("jewel_bust", 3, WIN, "window", scale=(.95, 1.05), budget=7000)
def jewel_bust(k):
    """necklaces on velvet busts, rings on cones, a tray"""
    v = Mat("fleece", k.each(["#1c1d22", "#e4ddcf", "#3a2430"]), .98, wear=0, dirt=.03)
    n = 20
    a = np.linspace(0, TAU, n, endpoint=False)
    for j, (x, s) in enumerate(((-.20, 1.0), (.16, .78))):
        with k.at(x, .02, 0, s_=s):
            k.loft([np.column_stack([w * np.cos(a), y + d * np.sin(a), np.full(n, z)]) for z, w, d, y in ((0, .085, .05, 0), (.012, .088, .052, 0), (.06, .105, .058, 0), (.13, .112, .056, .006), (.18, .10, .046, .014), (.215, .055, .036, .02), (.245, .036, .030, .022), (.30, .034, .029, .018), (.31, .030, .026, .018))], v, sharp=90)
            for q in range(2 + k.n % 2):
                r0 = .062 + q * .020
                t = np.linspace(-2.3, 2.3, 34 if k.lod == 0 else 12)
                P = np.column_stack([r0 * np.sin(t) * .9, -.050 - .014 * np.cos(t) + .06 * (1 - np.cos(t * .5)), .175 - (.05 + q * .028) * (np.cos(t) + .1)])
                gm = Mat("steel", k.pick(["#d9b24a", "#c9ccd0"]), .15, wear=0)
                if (q + j + k.n) % 2:
                    for p in P:
                        k.lathe([(0, -.0042), (.0042, 0), (0, .0042)], Mat("ceramic", k.each(["#e6e0d4", "#2f7a74", "#a8182a"]), .1, wear=0, dirt=0), 6, c=tuple(p), detail=True)
                else:
                    k.tube(P, .0016, gm, 4, simplify=False)
                    m_ = P[len(P) // 2]
                    k.lathe([(0, -.014), (.008, -.004), (.006, .006), (0, .010)], Mat("ceramic", k.pick("#1f5a8a #1f6a4a #8a1a2a #d9d9e0"), .04, wear=0, dirt=0), 7, c=(m_[0], m_[1] - .004, m_[2] - .012))
    for i in range(5):
        x, y = -.26 + i * .125, -.14
        k.lathe([(.018, 0), (.006, .055), (0, .058)], v, 12, c=(x, y, 0))
        t = np.linspace(0, TAU, 14)[:-1]
        k.tube(np.column_stack([x + .0095 * np.cos(t), y + .0095 * np.sin(t), 0 * t + .030]), .0015, Mat("steel", "#d9b24a" if i % 2 else "#c9ccd0", .15, wear=0), 5, closed=True, up=(0, 0, 1)), k.lathe([(0, -.004), (.004, 0), (0, .003)], Mat("ceramic", k.pick("#1f5a8a #1f6a4a #8a1a2a #d9d9e0"), .04, wear=0, dirt=0), 6, c=(x, y - .012, .032), detail=True)
    k.box((.0, -.10, -.004), (.75, .34, .008), v, .002)
    tag(k, 6, (.30, -.16, .03), (0, -1, .5), .06)


@kind("lamp_group", 5, WIN | {"office_lobby": 1, "cafe_inside": 1}, "window", scale=(.95, 1.05), budget=6500, lit=True)
def lamp_group(k):
    """table and floor lamps, all switched on"""
    def shade(x, z, r0, r1, h, c, seg=30, glow=.55):
        k.lathe([(r0, z), (r1, z + h), (r1 - .003, z + h), (r0 - .003, z)], Mat("canvas", lin(c) * glow, .9, wear=0, dirt=.05, glow=True), seg, c=(x, 0, 0), sharp=70)
        for r, zz in ((r0, z), (r1, z + h)):
            k.lathe([(r - .002, zz - .003), (r + .0015, zz - .003), (r + .0015, zz + .003), (r - .002, zz + .003)], Mat("canvas", lin(c) * .5, .9, wear=0), seg, c=(x, 0, 0), detail=True)
    P = [("jug", "#4f7a84", "#f0dcb0"), ("ball", "#c9862e", "#f3e2c0"), ("arc", "#c09a50", "#f0dcb0"), ("mush", "#c8452c", "#f3c9a0"), ("stick", "#26282a", "#f0dcb0")]
    for j in range(2 if k.n not in (2,) else 1):
        what, c, sh = P[(k.n + j * 3) % 5]
        x = (j - .5) * .50 if k.n != 2 else 0
        if what == "jug":
            k.lathe(fillet([(0, 0), (.06, 0), (.095, .09), (.085, .17), (.03, .24), (.028, .27), (0, .27)], [0, .005, .05, .04, .015, .003, 0]), Mat("ceramic", c, .12, wear=0, dirt=.05, var=.12), 26, c=(x, 0, 0)), k.tube([(x, 0, .26), (x, 0, .36)], .006, BRASS, 7), shade(x, .31, .17, .12, .20, sh)
        elif what == "ball":
            k.lathe(fillet([(0, 0), (.07, 0), (.07, .012), (.02, .02), (.02, .03)], .004), BRASS, 20, c=(x, 0, 0)), k.lathe([(.02, .03), (.075, .06), (.095, .115), (.075, .17), (.02, .20), (.012, .23), (0, .23)], Mat("ceramic", c, .06, wear=0, dirt=0), 26, c=(x, 0, 0), sharp=90), k.tube([(x, 0, .23), (x, 0, .32)], .006, BRASS, 7), shade(x, .28, .19, .09, .17, sh)
        elif what == "arc":
            k.lathe(fillet([(0, 0), (.16, 0), (.16, .04), (0, .045)], .006), Mat("concrete", "#e4e0d8", .3, wear=.05), 28, c=(-.35, 0, 0))
            Q = spline([(-.35, 0, .04), (-.36, 0, .9), (-.20, 0, 1.55), (.15, 0, 1.75), (.42, 0, 1.52)], 6)
            k.tube(Q, .010, BRASS, 8), k.lathe([(.02, 1.53), (.09, 1.48), (.16, 1.36), (.155, 1.36), (.085, 1.475), (.0, 1.52)], BRASS, 28, c=(.42, 0, 0), sharp=80), k.lathe([(0, 1.375), (.04, 1.40), (.045, 1.44), (0, 1.48)], Mat("ceramic", lin("#ffdca8") * [.7, .6, .45], .2, wear=0, dirt=0, glow=True), 14, c=(.42, 0, 0))
        elif what == "mush":
            k.lathe(fillet([(0, 0), (.085, 0), (.08, .015), (.035, .05), (.032, .20), (0, .20)], .01), Mat("ceramic", c, .1, wear=0), 24, c=(x, 0, 0)), k.lathe([(.0, .285), (.08, .272), (.135, .225), (.145, .185), (.135, .18), (0, .19)], Mat("ceramic", lin(sh) * .6, .12, wear=0, dirt=0, glow=True), 30, c=(x, 0, 0), sharp=80)
        else:
            k.lathe(fillet([(0, 0), (.10, 0), (.10, .012), (0, .015)], .003), BLACK, 24, c=(x, 0, 0)), k.tube([(x, 0, .012), (x, 0, .50)], .006, BLACK, 8), k.tube([(x, 0, .50), (x - .16, 0, .62), (x + .05, 0, .78)], .007, BLACK, 7)
            with k.at(x + .08, 0, .77, ry=140):
                k.lathe([(0, -.05), (.03, -.05), (.035, 0), (.075, .08), (.072, .08), (.03, .0), (0, -.01)], BLACK, 22), k.lathe([(0, .055), (.05, .045), (0, .02)], Mat("ceramic", lin("#ffdca8") * [.7, .6, .45], .2, wear=0, dirt=0, glow=True), 14)
        tag(k, 6 if j else 13, (x + .10, -.12, .025), (0, -1, .6), .06)


@kind("toy_shelf", 4, WIN, "window", scale=(1, 1), budget=8050)
def toy_shelf(k):
    """bears, blocks, a wooden train, a robot, a rocket, stacking rings"""
    def bear(x, y, z, s, c):
        m, mu = Mat("fleece", c, .98, wear=0, dirt=.05), Mat("fleece", lin(c) * 1.5, .98, wear=0)
        with k.at(x, y, z, rz=k.u(-20, 20), s_=s):
            ball = lambda p, r, mm=m, sy=1.0, n=14: k.lathe([(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, 8)], mm, n, c=p, sy=sy, sharp=100)
            ball((0, 0, .085), .085), ball((0, -.01, .205), .066)
            for s_ in (-1, 1):
                ball((s_ * .05, .0, .262), .024, n=10), ball((s_ * .055, -.085, .035), .036, n=11), ball((s_ * .055, -.118, .038), .022, mu, .4, 9)
                k.tube([(s_ * .07, 0, .13), (s_ * .115, -.04, .09)], [.028, .026], m, 9, sharp=100), k.lathe([(0, -.006), (.006, 0), (0, .006)], BLACK, 7, c=(s_ * .025, -.070, .218), detail=True)
            ball((0, -.066, .192), .028, mu, 1, 10), k.lathe([(0, -.006), (.009, 0), (0, .006)], BLACK, 8, c=(0, -.094, .20)), k.box((0, -.066, .145), (.07, .02, .03), Mat("canvas", "#a8182a", .8, wear=0), .006)
    st = [PALE, Mat("paint", "#7fb3b0", .5, wear=.2), Mat("paint", "#e0b03a", .5, wear=.2), PALE][k.n]
    for lv in range(2):
        k.box((0, .02 + lv * .20, .10 + lv * .15), (1.05, .24, .20 + lv * .30), st, .004, (3, 1, 1), grain=0)
    z0, z1 = .20, .50
    cs = ["#a8703c", "#c9b08a", "#5a4030", "#d99aa8"]
    bear(-.36, .20, z1, 1.15, cs[k.n]), bear(.10, .05, z0, .72, cs[(k.n + 1) % 4])
    PC = ["#c8402c", "#2f6f9a", "#e0b03a", "#4a8a54", "#e4e0d4"]
    for i in range(7):  # blocks with letters
        x, z = [(.26, 0), (.33, 0), (.40, 0), (.295, 1), (.365, 1), (.33, 2), (.47, 0)][i]
        with k.at(x, .0, z0 + .031 + z * .062, rz=k.u(-12, 12)):
            k.box((0, 0, 0), (.058, .058, .058), Mat("wood_paint", PC[(i + k.n) % 5], .5, wear=.25), .004)
            with k.at(0, -.0292, 0, rx=90):
                k.letters("FOGBANK"[i], "ArchivoBlack", .032, .001, Mat("paint", "#f1ece0", .4), detail=True)
    for i in range(4):  # a train
        with k.at(-.40 + i * .115, -.045, z0):
            m = Mat("wood_paint", PC[(i * 2 + k.n) % 5], .35, wear=.2)
            k.box((0, 0, .030), (.095, .05, .028), m, .004)
            for s in (-1, 1):
                for x in (-.03, .03):
                    with k.at(x, s * .027, .013, rx=90):
                        k.lathe([(0, -.005), (.013, -.005), (.013, .005), (0, .005)], BLACK, 10)
            if i == 0:
                k.tube([(-.045, 0, .060), (.02, 0, .060)], .019, m, 11), k.box((.03, 0, .072), (.034, .05, .058), m, .003), k.lathe([(.007, 0), (.011, .03), (0, .03)], BLACK, 9, c=(-.028, 0, .076))
            elif i < 3:
                k.box((0, 0, .058), (.07, .04, .03), Mat("wood_paint", PC[(i + 3 + k.n) % 5], .35, wear=.2), .004)
    if k.n % 2 == 0:  # a tin robot
        with k.at(.14, .20, z1):
            g = Mat("paint", "#8fa0a8", .25, .4, wear=.3)
            k.box((0, 0, .13), (.10, .07, .12), g, .006), k.box((0, 0, .23), (.075, .06, .06), g, .006), k.tube([(0, 0, .26), (0, 0, .30)], .003, CHROME, 5), k.lathe([(0, -.008), (.008, 0), (0, .008)], Mat("ceramic", "#c8301c", .2), 8, c=(0, 0, .305))
            for s in (-1, 1):
                k.box((s * .028, 0, .035), (.035, .05, .07), g, .004), k.tube([(s * .055, 0, .17), (s * .085, -.01, .13), (s * .08, -.04, .10)], .011, CHROME, 8), k.lathe([(0, 0), (.011, 0), (0, .006)], Mat("ceramic", "#e0b03a", .1), 10, c=(0, 0, 0)) if k.n < 0 else k.box((s * .017, -.0315, .237), (.016, .004, .016), Mat("ceramic", "#e0b03a", .1), .003)
            for i in range(3):
                k.box((-.025 + i * .025, -.0365, .15), (.014, .005, .014), Mat("ceramic", PC[i], .2), .002)
    else:  # a rocket
        with k.at(.14, .20, z1):
            k.lathe([(0, .02), (.032, .02), (.048, .09), (.046, .17), (.028, .24), (0, .285)], Mat("wood_paint", "#e4e0d4", .35, wear=.2), 20, sharp=90), k.lathe([(.0475, .10), (.0485, .10), (.0485, .115), (.0475, .115)], Mat("wood_paint", "#c8402c", .35), 20), k.lathe([(.029, .238), (0, .287)], Mat("wood_paint", "#c8402c", .35), 16)
            for i in range(3):
                a = i * TAU / 3 + .5
                with k.at(0, 0, 0, rz=math.degrees(a)):
                    with k.at(rx=90):
                        k.prism([(.03, .03), (.035, .10), (.085, .0), (.075, 0)], -.005, .005, Mat("wood_paint", "#2f6f9a", .35, wear=.2), .001)
    for i in range(5):  # rings
        r = .055 - i * .008
        t = np.linspace(0, TAU, 20)[:-1]
        k.tube(np.column_stack([.38 + r * .8 * np.cos(t), .20 + r * .8 * np.sin(t), 0 * t + z1 + .014 + i * .024]), .0125, Mat("wood_paint", PC[i], .3, wear=.1), 8, closed=True, up=(0, 0, 1))
    k.lathe([(0, 0), (.05, 0), (.05, .006), (.008, .008), (.008, .14), (0, .15)], PALE, 14, c=(.38, .20, z1))
    tag(k, 8, (.0, -.104, .12), (0, -1, 0), .08), tag(k, 12, (-.3, .096, .42), (0, -1, 0), .07)


@kind("roast_window", 3, {"shop_window": 2, "restaurant": 1}, "window", scale=(1, 1), budget=8050, lit=True)
def roast_window(k):
    """ducks, chicken and pork on hooks above a steel counter"""
    W = 1.4
    k.box((0, .02, .45), (W, .55, .90), Mat("steel", "#9ea1a2", .3, wear=.2, dirt=.5), .004, (3, 2, 2)), k.box((0, 0, .915), (W + .04, .62, .03), Mat("steel", "#a9acad", .25, wear=.2, dirt=.4), .004)
    for x in (-W / 2 + .03, W / 2 - .03):
        k.tube([(x, .05, .92), (x, .05, 1.92)], .014, CHROME, 8)
    k.tube([(-W / 2 + .03, .05, 1.88), (W / 2 - .03, .05, 1.88)], .014, CHROME, 8)
    k.box((0, -.02, 1.95), (W, .10, .03), CHROME, .003), k.box((0, -.02, 1.93), (W - .1, .06, .012), Mat("ceramic", lin("#ffd8a0") * [.75, .6, .4], .2, wear=0, dirt=0, glow=True), .002)
    n = 7
    for i in range(n):
        x = -W / 2 + .14 + i * (W - .28) / (n - 1)
        k.tube([(x, .05, 1.90), (x, .035, 1.87), (x, .05, 1.84), (x, .05, 1.72)], .0025, CHROME, 5)
        what = ("duck", "duck", "duck", "pork", "duck", "chicken", "chicken")[(i + k.n * 2) % 7]
        with k.at(x, .05, 1.72, rz=k.u(-30, 30)):
            if what in ("duck", "chicken"):
                c = lin("#8a3414" if what == "duck" else "#c08436") * k.u(.75, 1.2)
                m = Mat("ceramic", c, .16, wear=0, dirt=.25, var=.2)
                Z = np.array([.0, -.10, -.17, -.22, -.30, -.38, -.44, -.47])
                R = np.array([.014, .016, .024, .055, .078, .070, .040, .012]) * (1 if what == "duck" else .95)
                a = np.linspace(0, TAU, 16, endpoint=False)
                k.loft([np.column_stack([r * np.cos(a), r * .85 * np.sin(a) + .01 * np.sin(z * 9), np.full(16, z)]) for z, r in zip(Z, R)], m, sharp=100, tint=lambda V, c=c: c * (.65 + .7 * vnoise(V, .06, i, 3))[:, None])
                for s in (-1, 1):
                    k.tube([(s * .06, -.02, -.25), (s * .085, -.035, -.31), (s * .062, -.05, -.36)], [.014, .012, .008], m, 7, sharp=100), k.tube([(s * .045, -.01, -.40), (s * .055, -.01, -.47), (s * .050, -.01, -.54)], [.026, .017, .008], m, 8, sharp=100)
                if what == "duck":
                    k.tube([(0, 0, 0), (.012, -.03, .008), (.012, -.07, -.004)], [.014, .017, .006], m, 8, sharp=100)
            else:
                m = Mat("ceramic", "#7a2418", .2, wear=0, dirt=.2, var=.25)
                for q in range(3):
                    with k.at((q - 1) * .045, 0, 0):
                        with k.warp(lump(.012, .05, i + q)):
                            k.box((0, 0, -.22 - q * .02), (.040, .028, .40), m, .010, (2, 1, 7))
    for i in range(3):  # trays on the counter
        x = -.42 + i * .42
        k.box((x, -.08, .938), (.34, .26, .015), CHROME, .004)
        for j in range(9 if k.lod == 0 else 4):
            with k.at(x + k.u(-.12, .12), -.08 + k.u(-.08, .08), .955 + .01 * (j % 3), k.u(-20, 20), k.u(-20, 20), k.u(0, 180)):
                k.box((0, 0, 0), (.055, .032, .018), Mat("ceramic", k.pick("#8a3414 #a8502a #c8903c #6a2418"), .2, wear=0, dirt=.1), .006)
    k.lathe([(0, 0), (.14, 0), (.15, .01), (.15, .05), (.13, .05), (0, .045)], Mat("wood", "#c9a06a", .7, wear=.3, dirt=.3), 26, c=(.52, -.16, .93)), k.box((.47, -.18, .985), (.18, .004, .08), CHROME, .001), k.box((.60, -.18, .985), (.10, .018, .024), Mat("wood", "#6a4028", .6), .004)


# ------------------------------------------------------------------ cafes
@kind("espresso_machine", 4, CAFE | {"shop_window": 1}, "counter", scale=(1, 1), budget=8050)
def espresso_machine(k):
    """two or three groups, with cups on top; an old lever machine"""
    c = k.each(["#a9acae", "#1d2022", "#b8301f", "#c9a24a"])
    W = k.each([.76, .98, .76, .60])
    m = Mat("steel", c, .2, wear=.05, dirt=.1) if k.n in (0, 3) else Mat("paint", c, .2, .1, wear=.05, dirt=.1)
    a = [(-.24, .10), (.24, .10), (.25, .22), (.23, .44), (.17, .47), (-.17, .47), (-.23, .43), (-.12, .36), (-.12, .16), (-.24, .14)]
    with k.frame([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]):
        k.prism(fillet(np.array(a), .02, 3, closed=True), -W / 2 + .02, W / 2 - .02, m, .003, sharp=35)
        for s in (-1, 1):
            k.prism(fillet(np.array([(-.26, .07), (.26, .07), (.265, .46), (.19, .50), (-.20, .50), (-.265, .44)]), .03, 3, closed=True), s * (W / 2 - .012) - .012, s * (W / 2 - .012) + .012, m if k.n != 2 else CHROME, .004)
    for x in (-W / 2 + .06, W / 2 - .06):
        for y in (-.18, .18):
            k.tube([(x, y, 0), (x, y, .09)], .018, CHROME, 10)
    k.box((0, -.185, .145), (W - .06, .14, .012), CHROME, .002)
    for i in range(int((W - .1) / .022)):
        k.box((-W / 2 + .06 + i * .022, -.185, .152), (.006, .13, .004), BLACK, 0, detail=True)
    n = 3 if k.n == 1 else 2
    for i in range(n):
        x = (i - (n - 1) / 2) * (.27 if n == 2 else .28) - .02
        k.lathe(fillet([(0, .30), (.040, .30), (.042, .345), (.036, .37), (0, .37)], .004), CHROME, 20, c=(x, -.165, 0)), k.lathe(fillet([(0, .268), (.030, .27), (.036, .28), (.036, .30), (0, .30)], .003), CHROME, 18, c=(x, -.165, 0))
        k.tube([(x, -.20, .285), (x, -.27, .278), (x, -.35, .262)], [.009, .013, .015], Mat("wood_finish", "#4a2a18", .35) if k.n != 1 else BLACK, 9)
        for s in (-1, 1):
            k.tube([(x, -.165, .268), (x + s * .016, -.165, .255), (x + s * .016, -.165, .243)], .005, CHROME, 6, detail=True)
        k.lathe([(.022, 0), (.030, .05), (.028, .05), (.020, .004), (0, .004)], WHITE, 14, c=(x, -.165, .158)), k.lathe([(0, .040), (.026, .040)], Mat("ceramic", "#5a3018", .1, wear=0, dirt=0), 12, c=(x, -.165, .158), detail=True)
        if k.n == 3:  # levers
            k.tube([(x, -.165, .37), (x, -.18, .50), (x, -.26, .72)], .009, CHROME, 8), k.tube([(x, -.24, .67), (x, -.275, .76)], .015, Mat("wood_finish", "#4a2a18", .35), 9)
        else:
            for q in range(4):
                k.box((x - .045 + q * .03, -.236, .405), (.018, .004, .018), Mat("ceramic", "#d9e6e8" if q % 2 else "#8fb8c0", .2, wear=0, glow=q == 0), .003, detail=True)
    for s in (-1, 1):  # steam wands
        k.tube(spline([(s * (W / 2 - .05), -.21, .36), (s * (W / 2 - .04), -.28, .33), (s * (W / 2 - .05), -.28, .20)], 4), .006, CHROME, 7), k.lathe(fillet([(.022, 0), (.020, .03), (0, .03)], .003), BLACK, 12, c=(s * (W / 2 - .07), -.25, .385))
    for i in range(3 if W < .7 else 5 if W < .9 else 7):  # cups on the warmer
        for j in range(2):
            x, y = -W / 2 + .10 + i * .115, -.06 + j * .12
            for q in range(1 + (i + j + k.n) % 3):
                k.lathe([(.020, 0), (.036, .045), (.034, .045), (.018, .004), (0, .004)], WHITE if k.n != 1 else Mat("ceramic", "#8aa8a0", .2, wear=0), 12, c=(x, y, .502 + q * .018), detail=q > 0)
    with k.at(0, -.2004, .4508, rx=33.7):  # on the slope below the cups
        k.letters(k.each(["FARO", "NIGHT BUS", "NONNA B.", "LEVA"]), "DMSerifDisplay", .026, .002, CHROME if k.n in (1, 2) else Mat("paint", "#8a1f1a", .3), width=W * .5)


@kind("coffee_grinder", 3, CAFE, "counter", scale=(1, 1))
def coffee_grinder(k):
    for j in range(1 + (k.n == 1)):
        x = (j - .5) * .28 if k.n == 1 else 0
        m = Mat("paint", k.each(["#1d2022", "#c9ccce", "#b8301f"]) if not j else "#1d2022", .25, .3, wear=.1, dirt=.15)
        k.box((x, .03, .03), (.20, .30, .06), m, .015), k.box((x, .08, .22), (.17, .18, .34), m, .02, (2, 2, 2)), k.lathe(fillet([(.055, .38), (.06, .40), (.095, .56), (.095, .60), (.09, .60), (.055, .41), (0, .40)], .004), Mat("ceramic", "#8fa0a0", .05, wear=0, dirt=.1), 24, c=(x, .06, 0))
        k.lathe([(0, .55), (.086, .55)], Mat("soil", "#2a1810", .7, wear=0, dirt=0), 20, c=(x, .06, 0)), k.lathe(fillet([(0, .612), (.10, .612), (.10, .60), (0, .60)][::-1], .003), BLACK, 24, c=(x, .06, 0))
        for i in range(30):  # beans
            a, q = i * 2.4, .078 * math.sqrt((i + .5) / 30)
            k.lathe([(0, -.005), (.004, 0), (0, .005)], Mat("ceramic", "#3a2014", .3, wear=0, dirt=0), 5, c=(x + q * math.cos(a), .06 + q * math.sin(a), .553), detail=True)
        k.box((x, -.03, .30), (.05, .06, .05), m, .008), k.lathe(fillet([(.034, .18), (.036, .20), (0, .20)], .002), CHROME, 16, c=(x, -.05, 0)), k.tube([(x, -.08, .19), (x, -.18, .18)], .012, BLACK, 8)
    k.lathe(fillet([(0, 0), (.05, 0), (.05, .09), (.044, .09), (.044, .01), (0, .01)], .003), BLACK, 18, c=(.17 if k.n != 1 else .32, -.05, 0)), k.tube([(.12 if k.n != 1 else .27, -.05, .085), (.22 if k.n != 1 else .37, -.05, .085)], .008, RB := Mat("rubber", "#2a2b2d", .8), 7)


@kind("cafe_counter", 4, CAFE, "counter", scale=(1, 1), budget=8050)
def cafe_counter(k):
    """2.4 m of bar: tiles, planks, corrugated steel or terrazzo, with a till, a jar of tips and cookies"""
    W, D, H = 2.4, .65, 1.05
    top = [OAK, Mat("concrete", "#d9d4c8", .25, wear=.05, dirt=.1), Mat("steel", "#a9acad", .25, wear=.2, dirt=.2), Mat("wood_finish", "#4a2c1c", .3, wear=.1)][k.n]
    k.box((0, 0, H - .02), (W, D + .06, .04), top, .005, (6, 2, 1), grain=0), k.box((0, .02, H / 2 - .02), (W - .02, D - .06, H - .06), Mat("paint", "#2a2c2e", .6, wear=0), .003), k.box((0, -.02, .05), (W - .04, D - .08, .10), BLACK, .003)
    f = -D / 2 + .012
    if k.n == 0:  # tiles
        tl = lin("#2f6a62")
        nx, nz = 30, 4  # tall ones, one above the other
        for i in range(nx):
            for j in range(nz):
                k.box((-W / 2 + (i + .5) * W / nx, f, .12 + (j + .5) * .88 / nz), (W / nx - .004, .010, .88 / nz - .004), Mat("ceramic", tl * k.u(.7, 1.25), .1, wear=0, dirt=.1), .0015 if k.lod == 0 and i % 1 == 0 else 0) if k.lod == 0 else None
        k.box((0, f + .004, .56), (W - .01, .008, .88), Mat("concrete" if k.lod == 0 else "ceramic", "#cfcabc" if k.lod == 0 else "#2f6a62", .8 if k.lod == 0 else .15, wear=0), 0)
    elif k.n == 1:  # upright boards
        n = 26
        for i in range(n):
            k.box((-W / 2 + (i + .5) * W / n, f, .56), (W / n - .003, .018, .88), PALE.but(tint=PALE.tint * k.u(.85, 1.1)), .002, grain=2)
    elif k.n == 2:
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .02), f + .008 * np.sin(u * W / .075 * TAU), .12 + v * .88]), 128 if k.lod == 0 else 64, 1, Mat("galv", "#a3a6a4", .4, wear=.1, dirt=.3), thick=.002)
    else:
        for i in range(4):
            k.box((-W / 2 + (i + .5) * W / 4, f, .56), (W / 4 - .02, .020, .88), Mat("wood_finish", "#5a3420", .35, wear=.1), .004, (2, 1, 2), grain=2), k.box((-W / 2 + (i + .5) * W / 4, f - .012, .56), (W / 4 - .16, .012, .70), Mat("wood_finish", "#6a4028", .35, wear=.1), .006, (2, 1, 2), grain=2)
        k.tube([(-W / 2 + .05, f - .12, .20), (W / 2 - .05, f - .12, .20)], .022, BRASS, 10)
    with k.at(.62, .02, H, rz=8):  # the till: a tablet on an arm
        k.lathe(fillet([(0, 0), (.07, 0), (.065, .012), (0, .014)], .003), CHROME, 20), k.tube([(0, 0, .01), (0, .02, .14)], .012, CHROME, 8)
        with k.at(0, 0, .19, rx=-25 + 0):
            k.box((0, 0, 0), (.27, .012, .19), WHITE, .006), k.decal("screen_3", (0, -.0065, 0), (0, -1, 0), w=.245, h=.165, flat=True, mat=Mat(label="screen_3", rough=.1, wear=0, dirt=0, glow=True))
    with k.at(.28, -.12, H):  # tips
        k.lathe(fillet([(0, 0), (.05, 0), (.052, .10), (.042, .125), (.044, .14), (.040, .14), (.038, .125), (.048, .10), (.046, .006), (0, .006)], .004), Mat("ceramic", "#a9b8b4", .05, wear=0, dirt=.05), 22), k.wrap("jar_3", .0525, .035, .085, 10, 215, 325)
        for i in range(5):
            with k.at(k.u(-.015, .015), k.u(-.015, .015), .12, k.u(-30, 30), k.u(-30, 30), k.u(0, 180)):
                k.box((0, 0, .015), (.04, .001, .07), Mat("paper", "#8a9a7a", .9, wear=0), 0)
    for i in range(3):
        with k.at(-.02 - i * .20, -.08, H):
            pl = WHITE
            k.lathe([(0, .002), (.09, 0), (.115, .012), (.113, .016), (.088, .006), (0, .007)], pl, 26)
            for j in range(5 if k.lod == 0 else 2):
                a, q = j * 2.4, .045
                k.lathe([(0, 0), (.036, 0), (.038, .006), (.028, .013), (0, .015)], Mat("cardboard", lin("#b07a3e") * k.u(.7, 1.15), .85, wear=0, dirt=.1), 12, c=(q * math.cos(a), q * math.sin(a), .010 + .012 * (j // 3)), sharp=80)
            tag(k, 3 + i * 4, (0, -.13, .035), (0, -1, .4), .06)
    k.decal("stick_3", (.9, f - (.0125 if k.n != 2 else .012), .8), (0, -1, 0), w=.08, flat=True)
    bush(k, (-1.0, 0, H + .20), .14, ["twig_broad_0", "twig_broad_1"], 34, .15, (1, 1, 1), "#a9c07a", -.4, .4, .3, .4, "#2c3420"), k.lathe(fillet([(0, 0), (.05, 0), (.065, .11), (.058, .11), (.05, .09), (0, .09)], .004), Mat("ceramic", "#d9d2c0", .3, wear=0), 20, c=(-1.0, 0, H))


@kind("bar_stool", 5, CAFE | {"shop_window": 1, "restaurant": 1}, "seating", scale=(.98, 1.02))
def bar_stool(k):
    """steel tube, wood, tractor seat, upholstered swivel"""
    H = .74
    m = k.each([Mat("paint", "#c8452c", .4, .2, wear=.6, dirt=.2), OAK, Mat("paint", "#26282a", .45, .3, wear=.5, dirt=.2), CHROME, Mat("paint", "#7aa89a", .4, .2, wear=.6, dirt=.2)])
    if k.n in (0, 4):  # pressed steel
        k.box((0, 0, H), (.31, .31, .03), m, .012, (3, 3, 1)), k.lathe([(0, 0), (.016, 0)], Mat("soil", "#111111", dirt=0, wear=0), 12, c=(0, 0, H + .0155))
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.beam((sx * .125, sy * .125, H - .01), (sx * .20, sy * .20, 0), .045, .022, m, (sx, -sy, 0), .006), k.lathe([(0, 0), (.02, 0), (.018, .02), (0, .02)], BLACK, 8, c=(sx * .20, sy * .20, 0))
        for s in (-1, 1):
            k.beam((-.172, s * .172, .26), (.172, s * .172, .26), .03, .012, m, (0, 0, 1), .003), k.beam((s * .172, -.172, .26), (s * .172, .172, .26), .03, .012, m, (0, 0, 1), .003)
    elif k.n == 3:
        k.lathe(fillet([(0, 0), (.21, 0), (.21, .012), (.04, .035), (.028, .06), (0, .06)], .006), CHROME, 32), k.tube([(0, 0, .05), (0, 0, H - .06)], .026, CHROME, 14)
        t = np.linspace(0, TAU, 28, endpoint=False)
        k.tube(np.column_stack([.17 * np.cos(t), .17 * np.sin(t), 0 * t + .26]), .010, CHROME, 7, closed=True, up=(0, 0, 1)), k.tube([(-.17, 0, .26), (.17, 0, .26)], .008, CHROME, 6)
        k.lathe(fillet([(0, H - .06), (.17, H - .055), (.19, H - .03), (.19, H + .02), (.17, H + .045), (0, H + .055)], .015), Mat("leather", "#8a1f22", .35, wear=.1, dirt=.1), 34), k.lathe([(.188, H - .035), (.194, H - .035), (.194, H - .015), (.188, H - .015)], CHROME, 34)
    else:
        if k.n == 1:
            k.lathe(fillet([(0, H - .035), (.165, H - .035), (.172, H - .015), (.165, H + .002), (.10, H - .006), (0, H - .010)], .006), m, 32)
        else:
            k.grid(lambda u, v: np.column_stack([(u - .5) * .40 * np.sqrt(np.clip(1 - .75 * (2 * v - 1) ** 2, 0, 1)), (v - .5) * .32, H + .035 * (2 * u - 1) ** 2 + .02 * v ** 3 + .010 * np.exp(-((u - .5) / .08) ** 2) * (v < .5)]), 16, 12, m, thick=.005, sharp=80)
        for i in range(4):
            a = i * TAU / 4 + TAU / 8
            k.tube([(.10 * math.cos(a), .10 * math.sin(a), H - .03), (.20 * math.cos(a), .20 * math.sin(a), 0)], [.017, .013] if k.n == 1 else .010, m, 9)
        t = np.linspace(0, TAU, 24, endpoint=False)
        if k.n == 2:
            k.tube(np.column_stack([.166 * np.cos(t), .166 * np.sin(t), 0 * t + .25]), .008, m, 7, closed=True, up=(0, 0, 1))
        else:
            for i in range(4):
                a, b = i * TAU / 4 + TAU / 8, (i + 1) * TAU / 4 + TAU / 8
                z = .25 + .05 * (i % 2)
                q = .10 + .10 * (1 - z / (H - .03))
                k.tube([(q * math.cos(a), q * math.sin(a), z), (q * math.cos(b), q * math.sin(b), z)], .009, m, 7)
    k.touch((0, 0, H), .2, .6), k.touch((0, 0, .26), .25, .7)


@kind("menu_board", 4, CAFE | {"shop_window": 1, "restaurant": 1}, "sign", scale=(1, 1), mount=(1.9, 2.6))
def menu_board(k):
    """on the wall behind the bar: chalk, letters on white, red with gold, screens"""
    L = LABELS[f"mboard_{k.n}"]["m"]
    w, h = L[0] * 1.35, L[1] * 1.35
    fr = [OAK, PALE, Mat("paint", "#8a1f1a", .4), BLACK][k.n]
    k.box((0, -.02, 0), (w + .06, .035, h + .06), fr, .004, (3, 1, 2), grain=0)
    lab = Mat(label=f"mboard_{k.n}", rough=.8 if k.n == 0 else .3, wear=0, dirt=.1, glow=k.n == 3)
    k.decal(f"mboard_{k.n}", (0, -.0385, 0), (0, -1, 0), w=w, h=h, flat=True, mat=lab)
    if k.n != 3:
        for s in (-1, 0, 1):  # picture lamps
            k.tube([(s * w * .33, -.02, h / 2 + .03), (s * w * .33, -.10, h / 2 + .10), (s * w * .33, -.20, h / 2 + .09)], .007, BRASS, 7)
            with k.at(s * w * .33, -.21, h / 2 + .085, rx=30):
                k.lathe([(0, .02), (.02, .015), (.05, -.05), (.047, -.05), (.0, -.01)][::-1], BRASS, 18), k.lathe([(0, -.052), (.02, -.045), (0, -.02)], Mat("ceramic", lin("#ffdca8") * [.7, .6, .45], .2, wear=0, dirt=0, glow=True), 10)


@kind("pendant_lamps", 5, CAFE | {"shop_window": 2}, "lamp", scale=(1, 1), lit=True, budget=5000)
def pendant_lamps(k):
    """three or four lamps on a ceiling rail; origin on the ceiling, everything hangs below it"""
    k.ground, k.centre = False, (0, 0)
    with k.at(z=-3.0):
        _pendants(k)


def _pendants(k):
    H = 3.0
    n = k.each([3, 4, 3, 3, 1])
    k.box((0, 0, H - .015), (1.5 if n > 1 else .2, .05, .03), BLACK, .003)
    for i in range(n):
        x, z = (i - (n - 1) / 2) * 1.35 / max(1, n - 1 + .001), 2.05 + (.12 * (i % 2) if k.n in (1, 3) else 0)
        k.tube([(x, 0, H - .03), (x, 0, z + .16)], .003, BLACK, 5)
        warm = Mat("ceramic", lin("#ffdca8") * [.75, .62, .45], .2, wear=0, dirt=0, glow=True)
        if k.n == 0:  # enamel
            k.lathe(fillet([(.0, .17), (.03, .17), (.035, .12), (.09, .09), (.17, 0), (.166, 0), (.085, .08), (0, .105)], .006), Mat("ceramic", ["#26343c", "#c8452c", "#e4dfd2"][i], .15, wear=.1, dirt=.1), 30, c=(x, 0, z)), k.lathe([(0, .0), (.03, .02), (.03, .05), (0, .08)], warm, 14, c=(x, 0, z))
        elif k.n == 1:  # bare bulbs
            k.lathe(fillet([(0, .16), (.02, .16), (.02, .10), (0, .10)], .003), BRASS, 14, c=(x, 0, z)), k.lathe([(.012, .10), (.03, .06), (.047, .02), (.03, -.02), (0, -.032)], warm, 18, c=(x, 0, z), sharp=90)
        elif k.n == 2:  # wicker
            k.lathe([(.05, .20), (.17, .10), (.20, .0), (.15, -.08), (.146, -.08), (.195, 0), (.165, .096), (.046, .196)], Mat("wicker", "#b8905a", .9, wear=0, dirt=.1), 30, c=(x, 0, z), sharp=80), k.lathe([(0, -.03), (.035, 0), (0, .05)], warm, 12, c=(x, 0, z))
        elif k.n == 3:  # milk glass balls
            k.lathe(fillet([(0, .17), (.035, .17), (.04, .13), (0, .13)], .003), BRASS, 16, c=(x, 0, z)), k.lathe([(.12 * math.cos(a), .015 + .118 * math.sin(a)) for a in np.linspace(1.28, -1.57, 17 if k.lod == 0 else 9)], Mat("ceramic", lin("#fff0d8") * [.6, .52, .4], .1, wear=0, dirt=0, glow=True), 26 if k.lod == 0 else 14, c=(x, 0, z), sharp=90)
        else:  # a paper moon
            with k.warp(lump(.006, .1, 3)):
                t = np.linspace(-1.45, 1.45, 26 if k.lod == 0 else 9)
                k.lathe([(.30 * math.cos(a) + (.004 if j % 2 else 0), .30 * math.sin(a) * .92) for j, a in enumerate(t)], Mat("paper", lin("#fff0d8") * [.6, .52, .4], .9, wear=0, dirt=0, glow=True), 30, c=(x, 0, z - .2), sharp=80)


@kind("cafe_shelf", 3, CAFE, "shelf", scale=(1, 1), budget=8050, mount=(1.1, 1.8))
def cafe_shelf(k):
    """two boards on the wall with cups, jars, bags of beans and a plant"""
    W = 1.5
    b = [OAK, PALE, Mat("wood_grey", "#8d7a60", .9, wear=.05)][k.n]
    for lv in range(2):
        z = lv * .42
        k.box((0, -.13, z - .016), (W, .24, .032), b, .003, (5, 1, 1), grain=0)
        for s in (-1, 1):
            k.tube([(s * .55, -.005, z - .20), (s * .55, -.005, z - .03), (s * .55, -.22, z - .034)], .008, BLACK, 6), k.tube([(s * .55, -.005, z - .18), (s * .55, -.19, z - .036)], .006, BLACK, 6)
        x = -W / 2 + .10
        while x < W / 2 - .08:
            what = k.pick(["bag", "jar", "cups", "cups", "jar"]) if x < .5 or lv else "plant"
            if what == "bag":
                i = int(k.r.integers(6))
                q = lin(["#e8dfcc", "#1d2024", "#c8452c", "#2f5f6b", "#e0a93c", "#d8c9d2"][i])
                k.box((x + .03, -.13, z + .105), (.128, .07, .21), Mat("paper", q, .6, wear=0, dirt=.05), .012, (2, 1, 3)), k.decal(f"cbag_{i}", (x + .03, -.1654, z + .105), (0, -1, 0), w=.12, wear=0, dirt=.05)
                x += .155
            elif what == "jar":
                k.lathe(fillet([(0, 0), (.05, 0), (.05, .13), (.04, .15)], [0, .005, .012, 0]), Mat("ceramic", k.pick("#3a2014 #c9b48a #8a9a6a #d8c9a0"), .06, wear=0, dirt=.05), 16, c=(x, -.13, z)), k.lathe([(.043, .148), (.045, .175), (0, .178)], b, 14, c=(x, -.13, z)), k.wrap(f"jar_{k.r.integers(8)}", .0504, .04, .09, 10, 215, 325, c=(x, -.13)) if lv == 0 else None
                x += .125
            elif what == "cups":
                for r in range(2):
                    c = Mat("ceramic", k.each(["#e9e6de", "#8aa8a0", "#3a4a5a"]), .2, wear=0, dirt=.05)
                    for q in range(3 if k.lod == 0 else 1):
                        k.lathe([(.022, 0), (.040, .055), (.038, .055), (.020, .004), (0, .004)], c, 13, c=(x, -.085 - r * .09, z + q * .022))
                x += .10
            else:
                k.lathe(fillet([(0, 0), (.045, 0), (.058, .10), (.052, .10), (.045, .085), (0, .085)], .004), Mat("terracotta", "#a8684a", .9, dirt=.2), 18, c=(x, -.13, z))
                for i in range(12):  # trailing shoots
                    a = i * 2.4
                    P = spline([(x, -.13, z + .09), (x + .06 * math.cos(a), -.14 + .05 * math.sin(a) - .02, z + .13), (x + .09 * math.cos(a), -.18 + .05 * math.sin(a), z - .02 - .05 * (i % 4)), (x + .09 * math.cos(a), -.19 + .04 * math.sin(a), z - .12 - .07 * (i % 4))], 3)
                    P[:, 1] = np.minimum(P[:, 1], -.02)
                    k.tube(P, .0015, Mat("straw", "#6d7f45", .8), 3, detail=True)
                    for p in P[2::2]:
                        card(k, f"ivyleaf_{i % 4}", p, (k.u(-.5, .5), -1, k.u(0, .6)), .045, up=(0, 0, -1), cup=.15, tint="#a9c07a")
                x += .2


@kind("barber_chair", 3, {"shop_window": 2}, "seating", scale=(1, 1), budget=8000)
def barber_chair(k):
    m = Mat("leather", k.each(["#8a1f22", "#1c1d1f", "#2f5a54"]), .35, wear=.2, dirt=.1)
    wh = Mat("ceramic", "#e4e0d6", .15, wear=.1, dirt=.1).but(fixed=True) if k.n != 1 else CHROME
    k.lathe(fillet([(0, 0), (.30, 0), (.31, .02), (.12, .07), (.09, .12), (.075, .34), (0, .34)], .012), wh, 40), k.lathe([(.055, .3), (.055, .42), (0, .42)], CHROME, 20)
    k.box((0, 0, .44), (.46, .44, .05), wh, .015), k.pillow((0, -.02, .53), (.50, .50, .13), m, .05, (8, 8, 2), .015)
    with k.at(0, .26, .80, rx=-14):
        k.pillow((0, 0, 0), (.50, .12, .52), m, .05, (8, 2, 8), .02), k.box((0, .062, 0), (.44, .02, .46), wh, .01)
        for i in range(3):
            for j in range(3):
                k.lathe([(0, -.004), (.010, 0), (0, .004)], m, 7, c=((i - 1) * .13, -.078, (j - 1) * .13), detail=True)
        k.tube([(-.04, .02, .24), (-.04, .02, .34)], .008, CHROME, 7), k.tube([(.04, .02, .24), (.04, .02, .34)], .008, CHROME, 7), k.pillow((0, 0, .38), (.24, .09, .13), m, .04, (4, 2, 3), .01)
    for s in (-1, 1):
        k.tube(fillet([(s * .27, .18, .46), (s * .30, .18, .74), (s * .30, -.22, .74), (s * .28, -.22, .46)], .05, 4), .016, CHROME, 9), k.pillow((s * .30, -.03, .765), (.085, .40, .05), m, .022, (2, 6, 1), .004)
        k.tube([(s * .16, -.22, .44), (s * .15, -.48, .22)], .014, CHROME, 8)
    with k.at(0, -.50, .21, rx=-28):
        k.box((0, 0, 0), (.38, .20, .02), CHROME, .006)
        for i in range(6):
            k.box((0, -.08 + i * .032, .012), (.36, .008, .005), BLACK, 0, detail=True)
    with k.at(0, -.36, .38, rx=62):
        k.pillow((0, 0, 0), (.40, .18, .07), m, .03, (6, 3, 1), .01)
    k.tube([(.10, .10, .30), (.30, .16, .28)], .010, CHROME, 8), k.tube([(.26, .15, .284), (.34, .17, .276)], .015, BLACK, 9)


@kind("window_plinth", 6, {"shop_window": 0}, "window", scale=(1, 1), budget=2500)
def window_plinth(k):
    """what small things stand on in a window, its top at 0.50 m: a painted block, a cloth over a table, crates, a bench, a trunk, a slab on bricks"""
    H, W, D = .5, 1.05, .46
    if k.n == 0:
        k.box((0, 0, H / 2), (W, D, H), Mat("paint", "#e8e5dc", .6, wear=.25, dirt=.3), .004, (4, 2, 3))
        k.box((0, 0, .02), (W - .04, D - .04, .04), Mat("plastic", "#232323", .7), .002)
    elif k.n == 1:
        cloth = Mat("fleece", "#7a2f35", .9, wear=0, dirt=.12)
        a = np.linspace(0, TAU, 72, endpoint=False)
        ring = lambda q, z: np.column_stack([np.clip(np.cos(a) * 1.5, -1, 1) * (W / 2 + q), np.clip(np.sin(a) * 1.5, -1, 1) * (D / 2 + q), np.full(72, z)])  # noqa: E731
        fold = .018 * np.sin(a * 17 + 1) + .008 * np.sin(a * 29)
        k.loft([ring(.035 * t + fold * t, H - .006 - t * (H - .03)) for t in (1, .7, .4, .15, 0)] + [ring(-.012, H)], cloth, caps=(False, True), sharp=80)
    elif k.n == 2:
        for x, t in ((-.27, 0), (.27, 4)):  # wine crates on end
            with k.at(x, 0, 0, rz=t):
                for s in (-1, 1):
                    k.box((s * .245, 0, H / 2), (.014, D - .06, H), PALE, .002, grain=2), k.box((0, 0, H / 2 + s * (H / 2 - .007)), (.476, D - .06, .014), PALE, .002, grain=0)
                for i in range(4):
                    k.box((0, -.02 - .0 + (D - .06) / 2, .065 + i * .123), (.49, .009, .116), PALE.but(tint=PALE.tint * k.u(.85, 1.1)), .001, grain=0)
                k.box((0, 0, H / 2), (.476, D - .07, .012), PALE, .001, grain=0)
    elif k.n == 3:
        k.box((0, 0, H - .02), (W, D, .04), OAK, .004, (3, 1, 1), grain=0)
        for x in (-1, 1):
            for y in (-1, 1):
                k.beam((x * (W / 2 - .08), y * (D / 2 - .06), H - .04), (x * (W / 2 - .04), y * (D / 2 - .03), 0), .034, .034, BLACK, (0, 1, 0), .003)
        k.beam((-W / 2 + .06, 0, .16), (W / 2 - .06, 0, .16), .02, .02, BLACK)
    elif k.n == 4:
        lea = Mat("leather", "#6a4630", .5, wear=.5, dirt=.35)
        k.box((0, 0, H * .36), (W - .1, D - .04, H * .72), lea, .012, (3, 2, 2)), k.box((0, 0, H * .86), (W - .09, D - .03, H * .27), lea, .02, (3, 2, 2))
        for x in (-.3, .3):
            k.box((x, 0, H / 2), (.045, D - .018, H + .002), PALE, .003, grain=2)
        for x in (-1, 1):
            for z in (.03, H * .7, H * .75, H - .03):
                k.box((x * (W / 2 - .075), -D / 2 + .035, z), (.06, .06, .05), BRASS, .006)
        k.box((0, -D / 2 + .012, H * .73), (.07, .012, .09), BRASS, .003)
    else:
        stone = Mat("concrete", "#b9b2a6", .8, wear=.1, dirt=.2)
        k.box((0, 0, H - .025), (W, D, .05), stone, .004)
        for x in (-.36, .36):
            for j in range(6):
                k.box((x + .004 * (j % 2), .01 * k.u(-1, 1), .038 + j * .0755), (.215 if j % 2 else .20, D - .12, .068), Mat("terracotta", "#a8674f", .85, wear=.1, dirt=.3), .004)
