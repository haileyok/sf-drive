"""What the grocers, bakers and gift shops of Chinatown and the Mission put out on the pavement: steps of cartons with greens, roots and fruit in them, a card with a price written by hand in each; pink
boxes tied with string; tins full of umbrellas, fans and back scratchers. Every name on a carton is invented."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import leaf, lump
from recipes_goods import words
from recipes_trade import FRUIT, banana_hand, fruit

GRASS = Mat("straw", "#27492b", .95, wear=0, dirt=.25, cut=False, scale=.5)
RED, STEEL = Mat("plastic", "#b8281e", .45, wear=.25, dirt=.4), Mat("galv", "#a9acab", .4, wear=.3, dirt=.4)
LEAF = Mat("leaf", "#ffffff", .5, wear=0, dirt=.05, dust=0)

# what is written on the card, its price, how it is drawn, and for that its colours
GOODS = {
    "bokchoy": ("BOK CHOY", "99c", "greens", ("#e9ecdc", "#4a7a34", .20, .050)), "gailan": ("GAI LAN", "1.49", "greens", ("#9ab46a", "#35602f", .27, .036)), "yuchoy": ("YU CHOY", "1.29", "greens", ("#a9bf72", "#4f8436", .25, .034)),
    "spinach": ("ONG CHOY", "1.79", "greens", ("#8fae5c", "#3f7030", .30, .022)), "napa": ("NAPA", "69c", "napa", ("#eef0dc", "#a9c266", .24, .060)), "scallion": ("SCALLION", "3/$2", "bundle", ("#f0f0e6", "#4c8a3c", .30, .0045)),
    "longbean": ("LONG BEAN", "2.49", "bundle", ("#6f9a48", "#5c8a3c", .30, .0050)), "chive": ("CHIVES", "2/$3", "bundle", ("#c6d49a", "#3c7434", .30, .0032)), "bitter": ("BITTER MELON", "1.99", "long", ("#7fae4a", .20, .029, "bumps")),
    "daikon": ("DAIKON", "79c", "long", ("#ecebdf", .28, .033, "tail")), "eggplant": ("EGGPLANT", "1.89", "long", ("#54285e", .24, .021, "bend")), "cucumber": ("CUCUMBER", "3/$2", "long", ("#3c6a30", .24, .022, "bumps")),
    "luffa": ("SILK SQUASH", "1.69", "long", ("#5f8a40", .30, .026, "ribs")), "corn": ("CORN", "4/$2", "long", ("#a9bd6a", .21, .030, "husk")), "ginger": ("GINGER", "1.99", "knobs", ("#b98e58", .030)), "taro": ("TARO", "1.59", "ball", ("#6f5140", .046, 1.75, "hair")),
    "lotus": ("LOTUS ROOT", "2.99", "links", ("#d3bd97", .030)), "lychee": ("LYCHEE", "4.99", "small", ("#a83a34", .0180)), "longan": ("LONGAN", "3.99", "small", ("#a98a5a", .0155)), "chili": ("THAI CHILI", "5.99", "long", ("#b0201a", .092, .0092, "bend")),
    "persimmon": ("PERSIMMON", "1.99", "ball", ("#d9701c", .038, .72, "cap")), "dragon": ("DRAGON FRUIT", "3.49", "ball", ("#c42a62", .052, 1.25, "scales")), "pomelo": ("POMELO", "3.99 EA", "ball", ("#c9bf52", .078, .95, "")),
    "pear": ("ASIAN PEAR", "1.79", "ball", ("#c0954f", .043, .92, "")), "durian": ("DURIAN", "2.99", "ball", ("#8f8a42", .098, 1.25, "spikes")), "tangerine": ("TANGERINES", "1.29", "ball", ("#dd7212", .032, .82, "leaf")), "papaya": ("PAPAYA", "1.49", "ball", ("#c79a35", .056, 1.75, "")),
    "guava": ("GUAVA", "2.49", "ball", ("#a9bd5a", .036, 1.05, "")), "orange": ("NAVEL ORANGE", "5/$4", "fruit", ()), "mango": ("MANGO", "3/$5", "fruit", ()), "tomato": ("TOMATO", "1.49", "fruit", ()), "avocado": ("AVOCADO", "2/$3", "fruit", ()), "sweet_potato": ("YAMS", "99c", "fruit", ()),
    "onion": ("ONIONS", "69c", "fruit", ()), "lime": ("LIMES", "6/$1", "fruit", ()), "banana": ("BANANAS", "79c", "banana", ()),
}


def piece(k, what, n):
    """one of it, along y with its head at -y, on z = 0; -> how much room it takes (x, y, z)"""
    how, c = GOODS[what][2:]
    seg, u = (5 if k.lod else 8), k.u
    if how == "greens":
        stem, green, L, w = c
        for i in range(5 if not k.lod else 2):
            a = u(-.32, .32)
            x, z = (i - 2) * w * .16, .010 + .012 * (i % 3)
            P = [(x, -L * .42, z), (x + a * L * .2, -L * .10, z + .010), (x + a * L * .42, L * .12, z + .014)]
            k.tube(P, [w * .22, w * .15, w * .07], Mat("plastic", stem, .45, wear=0, dirt=.1, dust=0), 4, least=3, flat=1.5, sharp=100)
            g = lin(green) * u(.75, 1.25)
            leaf(k, P[2], (a * .5, 1, u(-.05, .30)), L * .52, w * 1.5, LEAF, curl=u(.05, .35), nv=2, fold=.35, tint=g)
        return w * 1.5, L, .042
    if how == "napa":
        pale, green, L, r = c
        t = np.linspace(0, 1, 9 if not k.lod else 5)
        p = np.concatenate([[(0, -L * .5)], np.column_stack([r * np.interp(t, [0, .06, .3, .7, .93, 1], [.35, .62, .95, 1.05, .70, 0]), (t - .5) * L])])
        sd = int(k.r.integers(999))
        with k.at(0, 0, r * .9, rx=-90, rz=u(-6, 6)), k.warp(lambda P: P * (1 + .10 * np.sin(np.arctan2(P[:, 1], P[:, 0]) * 6 + P[:, 2] * 25)[:, None] * [1, 1, 0] * np.clip((P[:, 2] / L + .35) * 1.4, 0, 1)[:, None])):
            k.lathe(p, Mat("leather", "#ffffff", .5, wear=0, dirt=.05, dust=0), 18 if not k.lod else 9, sharp=80,
                    tint=lambda V: (lambda f: lin(pale) * (1 - f) + lin(green) * f)(np.clip((V[:, 2] / L + .30) * 1.5 + .5 * (vnoise(V, .03, sd) - .5), 0, 1)[:, None]) * (.80 + .35 * vnoise(V, .012, sd))[:, None])
        return r * 2.05, L, r * 1.7
    if how == "bundle":
        a, b, L, r = c
        m = 13 if not k.lod else 4
        for i in range(m):
            x, z, e = .0085 * (i % 5 - 2) + u(-.002, .002), .006 + .008 * (i // 5), u(-.02, .02)
            k.tube([(x, -L / 2, z), (x * .8, -L * .12, z * .9 + .002), (x * 1.6 + e, L / 2 * u(.9, 1.05), z + u(0, .012))], [r, r, r * .6] if not k.lod else r * 2.2, Mat("plastic", "#ffffff", .4, wear=0, dirt=.05, dust=0), 4, least=3, caps=False,
                   tint=lambda V: (lambda f: lin(a) * (1 - f) + lin(b) * f)(np.clip(V[:, 1] / L * 3 + .9, 0, 1)[:, None]) * u(.85, 1.15))
        k.tube([(-.024, -L * .16, .004), (-.024, -L * .16, .024), (.024, -L * .16, .024), (.024, -L * .16, .004)], .0022, RED, 4, detail=True)
        return .056, L, .026
    if how == "long":
        col, L, r, more = c
        L, col, sd = L * u(.88, 1.1), lin(col) * u(.85, 1.15), int(k.r.integers(999))
        t = np.linspace(0, 1, 9 if L > .1 and not k.lod else 4)
        q = np.interp(t, [0, .06, .2, .75, .95, 1], [.35, .75, 1, .95, .60, .12] if more != "tail" else [.55, .85, 1, .80, .30, .06])
        b = u(-.10, .10) * L if more in ("bend", "bumps") else u(-.02, .02) * L
        P = np.column_stack([b * np.sin(t * math.pi), (.5 - t) * L, r + 0 * t + .0])
        w = Mat("ceramic" if more == "bend" else "leather", "#ffffff", .22 if more == "bend" else .5, wear=0, dirt=.05, dust=0)
        fn = {"bumps": lambda V: V + vnoise3(V, r * .55, sd, 1) * r * .30, "ribs": lambda V: V, "husk": lambda V: V + vnoise3(V * [1, .25, 1], r * .5, sd, 1) * r * .22}.get(more, lambda V: V)
        with k.warp(fn):
            k.tube(P, r * q, w, seg + (3 if more in ("bumps", "ribs") else 0) if L > .1 else 3, least=3, sharp=80, tint=lambda V: col * (.72 + .5 * vnoise(V * ([1, .3, 1] if more in ("husk", "ribs") else 1), r * .6, sd, 2))[:, None])
        if more == "tail":
            for i in range(3 if not k.lod else 1):
                leaf(k, (0, L * .47, r), (u(-.5, .5), 1, u(.0, .5)), .07, .02, LEAF, curl=.2, nv=2, tint=lin("#5f8a40"))
        elif more == "bend" and L > .1:
            k.tube([(0, L * .47, r), (0, L * .53, r + .004)], [r * .75, r * .30], Mat("leather", "#4a4a2a", .7, wear=0), 6, detail=True)
        elif more == "husk" and not k.lod:
            for i in range(5):
                k.tube([(0, -L * .42, r), (u(-.02, .02), -L * .56, r + u(-.01, .012))], [.004, .0015], Mat("straw", "#8a6a3a", .9, wear=0), 3, detail=True)
        return r * 2.1, L, r * 1.8
    if how == "knobs":
        col, r = c
        col, sd = lin(col) * u(.8, 1.1), int(k.r.integers(999))
        w = Mat("leather", "#ffffff", .6, wear=0, dirt=.25, dust=0)
        P = [np.array([u(-.008, .008), (i - 1.5) * .026, .016 + u(0, .004)]) for i in range(4)]
        skin = lambda V: col * (.70 + .30 * (np.sin((V[:, 0] * .5 + V[:, 1]) * 620) > -.6) + .30 * (vnoise(V, .014, sd) - .3))[:, None]  # noqa: E731
        k.tube(P, [.010, .0175, .0165, .009], w, 6 if not k.lod else 5, least=4, sharp=100, tint=skin)
        for i in range(3 if not k.lod else 1):      # fingers to both sides
            a, q = (i % 2) * math.pi + u(-.6, .6), P[i // 2 + 1]
            e = q + np.array([math.cos(a) * .024, math.sin(a) * .024, u(-.002, .012)])
            k.tube([q, e, e + [math.cos(a) * .014, math.sin(a) * .010, u(-.004, .008)]], [.013, .0145, .006], w, 5 if not k.lod else 4, least=4, sharp=100, tint=skin, caps=False)
        return .085, .115, .034
    if how == "links":
        col, r = c
        w, cut = Mat("ceramic", "#ffffff", .45, wear=0, dirt=.3, dust=0), Mat("ceramic", "#e6d9bd", .5, wear=0, dirt=.05, dust=0)
        for i in (0, 1):
            t = np.linspace(-1, 1, 7)
            y = (i - .5) * .136
            k.tube(np.column_stack([0 * t, y + t * .068, r + 0 * t]), r * np.where((t < -.9) & (i == 0), .86, 1 - .58 * np.abs(t) ** 6), w, seg + 3, sharp=100, caps=i == 1,
                   tint=lambda V, y=y: lin(col) * (.92 - .62 * np.exp(-((np.abs(V[:, 1] - y) - .066) / .009) ** 2) * (V[:, 1] > -.12) + .30 * (vnoise(V * [1, .4, 1], .016, 3 + i) - .5))[:, None])
        with k.at(0, -.1362, r, rx=90):
            k.lathe([(0, .0006), (r * .85, .0006)], cut, 12 if not k.lod else 6)
            for i in range(8 if not k.lod else 0):
                a = i * TAU / 7
                with k.at(r * .52 * math.cos(a) * (i < 7), r * .52 * math.sin(a) * (i < 7), .0010):
                    k.lathe([(0, 0), (r * (.15 if i < 7 else .10), 0)], Mat("rubber", "#3a2c1c", .9, wear=0, dirt=0), 6, detail=True)
        return r * 2.1, .24, r * 1.8
    if how == "small":
        col, r = c
        q = r * u(.88, 1.1)
        t = np.linspace(-math.pi / 2, math.pi / 2, 4 if not k.lod else 3)
        with k.at(0, 0, q, rz=u(0, 90)):
            k.lathe(np.column_stack([q * np.cos(t), q * np.sin(t)]), Mat("terracotta", lin(col) * u(.75, 1.25), .7, wear=0, dirt=0, dust=0), 5 if not k.lod else 4, least=4, sharp=100)
        return r * 2, r * 2, r * 1.5
    if how == "ball":
        col, r, sq, more = c
        q, col, sd = r * u(.92, 1.08), lin(col) * u(.86, 1.12), int(k.r.integers(999))
        t = np.linspace(-math.pi / 2, math.pi / 2, (5 if r < .046 else 7 if more != "hair" else 9) if not k.lod else 4)
        w = Mat("ceramic" if more in ("cap", "leaf", "") and r < .07 else "leather", "#ffffff", .38 if more in ("cap", "leaf", "") else .75, wear=0, dirt=.08, dust=0)
        lie = 90 if sq > 1.2 else u(-35, 35)
        with k.at(0, 0, q * (1 if sq > 1 else sq), rx=lie + u(-8, 8), rz=u(0, 360) if sq <= 1.2 else u(-14, 14)), k.warp((lambda V: V + vnoise3(V, r * .9, sd, 1) * r * .16) if more == "hair" else (lambda V: V)):
            k.lathe(np.column_stack([q * np.cos(t), q * sq * np.sin(t) * (1 - .12 * np.exp(-((t - math.pi / 2) / .4) ** 2))]), w, (11 if r > .045 else 9 if r > .034 else 7) if not k.lod else 6, least=5, sharp=100,
                    tint=lambda V: col * ((.80 + .36 * vnoise(V, r * .5, sd, 2)) * (1 if more != "hair" else .72 + .5 * (np.sin(V[:, 2] / r * 9 + 2 * vnoise(V, r, sd)) > -.2)))[:, None])
            if not k.lod and more == "cap":
                for i in range(3):
                    a = i * TAU / 3 + .4
                    leaf(k, (0, 0, q * sq * .88), (math.cos(a), math.sin(a), .1), .026, .030, LEAF, curl=.15, nv=1, tint=lin("#7a8a4a"))
            elif not k.lod and more == "leaf" and k.chance(.35):
                leaf(k, (0, 0, q * sq * .9), (u(-1, 1), u(-1, 1), .5), .05, .022, LEAF, curl=.3, nv=2, tint=lin("#3f6a2c"))
            elif more in ("scales", "spikes") and not k.lod:
                m = 12 if more == "scales" else 84
                for i in range(m):
                    z = 1 - 2 * (i + .5) / m
                    a = i * 2.39996
                    d = np.array([math.sqrt(1 - z * z) * math.cos(a), math.sqrt(1 - z * z) * math.sin(a), z])
                    p = d * [q, q, q * sq] * .96
                    if more == "scales":
                        leaf(k, p, d * [1, 1, .4] + [0, 0, .9], .046, .026, LEAF, curl=-.25, nv=2, tint=lin("#a8bf58") * u(.8, 1.15))
                    else:
                        k.tube([p, p + d * .015], [.0165, .0012], Mat("leather", col * u(.9, 1.25), .7, wear=0, dirt=.1, dust=0), 4, least=3, caps=False)
        return r * 2.05, r * 2.05 * (sq if sq > 1.2 else 1), r * 1.6
    if how == "banana":
        with k.at(0, .06, .05, u(-10, 4), u(-6, 6), u(-14, 14)):
            banana_hand(k, 6 if not k.lod else 5, k.pick([0, 0, .3]))
        return .13, .17, .06
    r, sq = FRUIT[what][:2]
    fruit(k, what, 0, 0, r, 8 if not k.lod else 6)
    return r * 2.08, r * 2.08 * min(sq, 1.25), r * 1.5


ROOM = {}


def fill(k, what, W, D, z, H):
    """a carton W x D full of it, up to z + H and heaped above"""
    how = GOODS[what][2]
    # what isn't seen is one lump of the same colour
    c = GOODS[what][3]
    base = lin(c[1] if how in ("greens", "bundle") else c[0]) if c else lin(FRUIT[what][2][0] if what in FRUIT else "#c9a02a")
    sd = int(k.r.integers(999))
    top = z + H

    def bed(u, v):
        x, y = (u - .5) * W, (v - .5) * D
        return np.column_stack([x, y, top - .030 + .022 * (1 - (2 * u - 1) ** 4) * (1 - (2 * v - 1) ** 4) + .010 * vnoise(np.column_stack([x, y, 0 * x]), .03, sd, 1)])
    k.grid(bed, 7, 6, Mat("leather", "#ffffff", .8, wear=0, dirt=.1, dust=0), solid=True, tint=lambda u, v: base * ((.16, .5, .62)[k.lod] + .34 * vnoise(bed(u, v), .02, sd, 1))[:, None])
    size = {"greens": (max(.044, c[3] * 1.35), c[2] * .62) if how == "greens" else 0, "napa": (.122, .24), "bundle": (.058, .34), "long": (c[2] * 2.15, c[1]) if how == "long" else 0, "knobs": (.070, .088), "links": (.072, .24), "small": (c[1] * 2.0,) * 2 if how == "small" else 0,
            "ball": (c[1] * 2.05, c[1] * 2.05 * (c[2] if c[2] > 1.2 else 1)) if how == "ball" else 0, "banana": (.112, .135), "fruit": (FRUIT[what][0] * 2.1 if what in FRUIT else .1,) * 2}[how]
    a, b = size
    if k.lod:
        a, b = a * 1.35, b * (1.35 if b < .15 else 1)
    nx, ny = max(1, int(W / a)), max(1, int((D + .02) / b))
    for lay in range(2 if a < .13 else 1):
        for i in range(nx - lay):
            for j in range(ny - (lay if ny > 1 else 0)):
                if lay and k.r.random() > (.24 if how == "small" else .5 if how not in ("greens", "bundle") else .35):
                    continue
                x, y = (i - (nx - lay - 1) / 2) * W / nx, (j - (ny - (lay if ny > 1 else 0) - 1) / 2) * D / ny
                e = 1 - (2 * x / W) ** 4
                with k.at(x + k.u(-.004, .004), y + k.u(-.006, .006), top - .028 + .016 * e + lay * a * .55, rz=k.u(-9, 9), ry=k.u(-6, 6)):
                    piece(k, what, i + j)


BRANDS = [("DELTA QUEEN", "#2f7a46"), ("MARSH & SONS", "#b3261e"), ("TWO HERONS", "#2a5f9a"), ("LOW FIELD FARMS", "#3a6a34"), ("GOLDEN SLOUGH", "#c07818"), ("FOGBELT GREENS", "#2f7a6a")]


def carton(k, W, D, H, i, what=None, full=True):
    """an open box of waxed cardboard, its foot on z = 0, front at -y; with a card in it if there is something to sell"""
    kraft = (i * 7 + k.n) % 3 == 0
    c = Mat("cardboard", "#b58f62" if kraft else "#dcdcd2", .75 if kraft else .55, wear=.3, dirt=.3, var=.05)
    name, ink = BRANDS[(i * 5 + k.n * 3) % len(BRANDS)]
    t = .006
    ink_ = Mat("paint", ink, .6, wear=.3, dirt=.2)
    with k.warp(lump(.0032, .22, k.n * 11 + i)):
        for s in (-1, 1):
            k.box((s * (W / 2 - t / 2), 0, H / 2), (t, D - .008, H), c, .001, (1, 3, 2))
        k.box((0, D / 2 - t / 2, H / 2), (W - .013, t, H), c, .001, (4, 1, 2)), k.box((0, 0, .004), (W - .01, D - .01, .006), c, 0)
    k.box((0, -D / 2 + t / 2, H / 2), (W, t, H), c, .0012)      # its front is flat, for the print
    words(k, name, "Anton" if i % 2 else "ArchivoBlack", H * .22, ink, 0, -D / 2 - .0007, H * .52, W * .74, deep=.0005)
    k.box((0, -D / 2 - .0004, H * .13), (W - .013, .0012, H * .16), ink_, 0), k.box((0, -D / 2 - .0004, H * .91), (W - .013, .0012, H * .05), ink_, 0, detail=True)
    if what:
        fill(k, what, W - .02, D - .02, 0, H - .012)
        label(k, what, k.u(-.12, .12) * W, -D / 2 - .008, H + .040, i)


def label(k, what, x, y, z, i):
    """a card on a stick, written with a fat pen"""
    a, b = GOODS[what][:2]
    c = ("#f4f1e4", "#f2df62", "#b5895a", "#f4f1e4", "#f0a8b4")[(i + k.n) % 5]
    w, h = .155, .105
    with k.at(x, y, z, rx=-12, rz=k.u(-7, 7), ry=k.u(-4, 4)):
        k.box((0, 0, 0), (w, .003, h), Mat("cardboard" if c == "#b5895a" else "paper", c, .85, wear=0, dirt=.1), 0)
        k.box((0, .004, -.055), (.012, .003, .10), Mat("wood", "#c9ad7c", .8, wear=0), 0, detail=True)
        if not k.lod:
            words(k, a, "PermanentMarker", .024, "#1b1b1d", 0, -.0019, .030, w * .88, deep=.0004)
        if k.lod < 2:
            words(k, b, "PermanentMarker", .052, "#b81e1a", 0, -.0019, -.020, w * .86, deep=.0004)


SHELF = [  # looks of the steps: front row, back row, what they stand on
    (("bokchoy", "gailan", "napa"), ("orange", "persimmon", "pear"), 0), (("longbean", "eggplant", "bitter"), ("daikon", "taro", "lotus"), 1), (("lychee", "longan", "tangerine"), ("dragon", "pomelo", "mango"), 2),
    (("yuchoy", "scallion", "spinach"), ("ginger", "onion", "chili"), 0), (("tomato", "avocado", "lime"), ("mango", "papaya", "banana"), 1), (("napa", "daikon", "corn"), ("durian", "pomelo", "dragon"), 2),
    (("tangerine", "guava", "persimmon"), ("bokchoy", "chive", "luffa"), 0), (("cucumber", "tomato", "eggplant"), ("orange", "pear", "banana"), 1), (("ginger", "chili", "lime"), ("yuchoy", "gailan", "napa"), 2),
    (("sweet_potato", "taro", "onion"), ("papaya", "guava", "dragon"), 0)]


@kind("produce_tiers", 10, {"grocery": 0}, "food", back=True, scale=(1, 1), budget=13000, coarse=2000)
def produce_tiers(k):
    """two steps of cartons before a grocer's window, 1.4 m wide and 0.7 deep: 0 to 3 on crates of milk with a plank, on boxes with false grass, on a painted stand, and so on"""
    front, back, on = SHELF[k.n]
    W, cw, cd, ch = 1.40, .452, .335, .16
    if on == 0:      # crates and planks
        m = Mat("plastic", k.each(["#2f5a9a", "#c0392b", "#3a6a44", "#2b2d30"]), .5, wear=.4, dirt=.6)
        for y, h in ((-.175, 1), (.175, 2)):
            for q in range(h):
                for x in (-.46, 0, .46):
                    zz, back_ = q * .275, y > 0
                    for z in (.02, .12, .25):
                        if not (back_ and q == 0):
                            k.box((x, y - .155, zz + z), (.33, .012, .035), m, 0)
                        for s in (-1, 1):
                            if s * x >= 0 or not back_:
                                k.box((x + s * .160, y, zz + z), (.012, .31, .035), m, 0)
                    for s in (-1, 1):
                        for e in (-1, 1) if s * x > 0 else (-1,):
                            k.box((x + s * .155, y + e * .150, zz + .135), (.022, .022, .265), m, 0)
                    k.box((x, y, zz + .137), (.30, .29, .24), Mat("plastic", "#141516", .9, wear=0, dirt=.3), 0, detail=True)
            k.box((0, y, h * .275 + .012), (W, .345, .018), Mat("plywood", "#b08d5e", .85, wear=.4, dirt=.5), .002, (4, 1, 1), grain=0)
        tops = (.297, .572)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .02), 0 * u - .352 - .004 * np.sin(u * 40), .305 - v * .13]), 14, 2, GRASS, thick=.004)
    elif on == 1:      # a stand of painted boards, green or red
        p = Mat("wood_paint", k.each(["#2f5f42", "#8f2a22", "#31566e", "#2f5f42", "#c9c4b2"]), .55, wear=1, dirt=.55)
        for s in (-1, 1):
            with k.at(s * (W / 2 - .012), 0, 0, rx=90, rz=90):
                k.prism([(-.35, 0), (.35, 0), (.35, .62), (.31, .66), (.02, .60), (0, .46), (-.32, .40), (-.35, .36)], -.011, .011, p, .002, grain=1)
        for y, z in ((-.175, .275), (.175, .545)):
            k.box((0, y, z), (W - .05, .345, .018), p, .002, (4, 1, 1), grain=0)
        k.box((0, -.342, .20), (W - .05, .014, .13), p, .002, (5, 1, 1), grain=0), k.box((0, .010, .42), (W - .05, .014, .22), p, .002, (5, 1, 1), grain=0)
        tops = (.284, .554)
    else:      # tables with false grass over them
        for y, z in ((-.175, .33), (.175, .58)):
            k.box((0, y, z), (W, .345, .03), Mat("plywood", "#8a7350", .9, wear=.2, dirt=.4), .002)
            for x in (-W / 2 + .05, W / 2 - .05):
                for s in (-1, 1):
                    k.box((x, y + s * .14, z / 2), (.035, .035, z), Mat("wood", "#8a7350", .9, wear=.3, dirt=.5), .002)
            k.grid(lambda u, v, y=y, z=z: np.column_stack([(u - .5) * (W + .025), y - .180 - .010 * v * (1 + np.sin(u * 37)), z + .018 - v * .25]), 20, 3, GRASS, thick=.005)
            k.box((0, y, z + .018), (W + .02, .36, .006), GRASS, 0)
        tops = (.351, .601)
    for q, row in enumerate((front, back)):
        for i, what in enumerate(row):
            with k.at((i - 1) * (cw + .012) + k.u(-.004, .004), (-.175, .178)[q], tops[q] + .004, rx=9 if on != 2 else 6, rz=k.u(-1.5, 1.5)):
                carton(k, cw, cd, ch, i + 3 * q, what)
    k.touch((0, -.35, .3), .5, .5)


ROW = [("bokchoy", "tangerine"), ("napa", "daikon"), ("lychee", "longan"), ("dragon", "mango"), ("eggplant", "longbean"), ("orange", "banana"), ("ginger", "taro"), ("yuchoy", "persimmon")]


@kind("produce_boxes", 8, {"grocery": 0}, "food", back=True, scale=(1, 1), budget=9000, coarse=1000)
def produce_boxes(k):
    """two cartons side by side on closed ones, against the wall: 0.95 m wide and 0.4 deep"""
    H = .20
    for i, what in enumerate(ROW[k.n]):
        x, m = (i - .5) * .475, k.each([[2, 2], [2, 1], [1, 2], [2, 2], [2, 2], [1, 2], [2, 2], [2, 1]])[i]
        for q in range(m):      # closed ones underneath, taped
            with k.at(x + k.u(-.008, .008), k.u(-.008, .008), q * H, rz=k.u(-2.5, 2.5)):
                kraft = (i + q + k.n) % 2 == 0
                name, ink = BRANDS[(i * 3 + q + k.n) % len(BRANDS)]
                k.box((0, 0, H / 2), (.455, .345, H - .003), Mat("cardboard", "#b08a5c" if kraft else "#d8d8ce", .75, wear=.4, dirt=.45), .003, (4, 3, 2))
                words(k, name, "ArchivoBlack", H * .20, ink, 0, -.1738, H * .5, .34, deep=.0005)
        with k.at(x, 0, m * H + .012, rx=7, rz=k.u(-2, 2)):
            carton(k, .46, .345, .15, i, what)
    k.touch((0, -.18, .2), .4, .6)


@kind("pink_boxes", 6, {"cafe": 0}, "food", scale=(1, 1), budget=5200, coarse=420)
def pink_boxes(k):
    """boxes of a bakery, pink, tied with string, on a stool or a chair by its door"""
    n = k.n
    pink = [Mat("cardboard", c, .7, wear=.05, dirt=.08, var=.03) for c in ("#eba9b4", "#e79fac", "#efb4bd")]
    if n in (0, 3, 5):      # a stool of plastic
        c, h = Mat("plastic", k.each(["#c0322a", "#2f62a0", "#c0322a", "#2f62a0", "#c0322a", "#3a8a5a"]), .4, wear=.2, dirt=.4), .44
        k.box((0, 0, h - .012), (.31, .31, .024), c, .008)
        for x in (-1, 1):
            for y in (-1, 1):
                k.beam((x * .135, y * .135, h - .02), (x * .172, y * .172, 0), .045, .012, c, (x, y, 0)), k.beam((x * .135, y * .135, h - .02), (x * .172, y * .172, 0), .012, .045, c, (x, y, 0))
            k.box((x * .148, 0, h - .06), (.010, .27, .07), c, .002), k.box((0, x * .148, h - .06), (.27, .010, .07), c, .002)
            k.box((x * .160, 0, .16), (.012, .30, .022), c, .002), k.box((0, x * .160, .16), (.30, .012, .022), c, .002)
    elif n in (1, 4):      # a folding table, half a metre
        h = .62
        k.box((0, 0, h - .012), (.62, .42, .024), Mat("plastic", "#d9d6ca", .5, wear=.2, dirt=.4), .008)
        for x in (-1, 1):
            k.tube(fillet([(x * .24, -.17, 0), (x * .24, -.17, h - .03), (x * .24, .17, h - .03), (x * .24, .17, 0)], .03), .011, STEEL, 7), k.tube([(x * .24, -.17, .18), (x * .24, .17, .18)], .008, STEEL, 6)
    else:      # two crates
        h = .54
        m = Mat("plastic", "#2f5a9a", .5, wear=.4, dirt=.6)
        for q in (0, 1):
            for s in (-1, 1):
                for z in (.02, .12, .245):
                    k.box((0, s * .155, q * .27 + z), (.33, .012, .04), m, .002), k.box((s * .160, 0, q * .27 + z), (.012, .31, .04), m, .002)
                for e in (-1, 1):
                    k.box((s * .155, e * .150, q * .27 + .133), (.022, .022, .265), m, .003)
        k.box((0, 0, h + .002), (.33, .32, .010), Mat("plywood", "#b08d5e", .85, wear=.3, dirt=.4), .002)
    string = Mat("rubber", "#d9d3c4", .8, wear=0, dirt=.1)

    def box(x, y, z, w, d, hh, i, tied=True, open_=False):
        with k.at(x, y, z, rz=k.u(-7, 7)):
            m = pink[i % 3]
            if not open_:
                k.box((0, 0, hh / 2), (w, d, hh), m, .003, (3, 3, 1)), k.box((0, -d / 2 - .001, hh * .74), (w * .98, .002, hh * .45), m, .0005, detail=True)
                if tied:
                    for a, b, e in ((w, d, 0), (d, w, 90)):
                        with k.at(rz=e):
                            k.tube([(k.u(-.01, .01), -b / 2 - .002, .002), (0, -b / 2 - .002, hh + .002), (0, b / 2 + .002, hh + .002), (0, b / 2 + .002, .002)], .0013, string, 3, least=3, detail=True)
                    for s in (-1, 1):
                        k.tube(spline([(0, 0, hh + .002), (s * .018, .012, hh + .010), (s * .030, 0, hh + .004), (s * .008, -.008, hh + .003)], 3), .0012, string, 3, detail=True)
                if i % 3 == 1:
                    k.lathe([(0, 0), (.024, 0), (.024, .0006), (0, .0006)], Mat("paper", "#b8322a", .5, wear=0), 14, c=(w * .22, d * .18, hh + .0004), detail=True)
            else:
                for s in (-1, 1):
                    k.box((s * (w / 2 - .001), 0, hh / 2), (.002, d, hh), m, 0), k.box((0, s * (d / 2 - .001), hh / 2), (w, .002, hh), m, 0)
                k.box((0, 0, .002), (w, d, .003), m, 0)
                with k.at(0, d / 2, hh, rx=62):
                    k.box((0, d / 2, 0), (w, d, .003), m, .0005, (3, 3, 1)), k.box((0, d, -.02), (w, .003, .04), m, 0)
                for a in range(3):
                    for b in range(3):
                        with k.at((a - 1) * w * .30 + k.u(-.004, .004), (b - 1) * d * .30, .004):      # a tart of egg, or a bun with a cross of sugar
                            if n % 2 == 0:
                                k.lathe([(0, 0), (.024, 0), (.034, .022), (.031, .023), (.028, .018), (0, .021)], Mat("cardboard", "#c08a3e", .7, wear=0, dirt=0), 12, least=6), k.lathe([(0, .0215), (.027, .0190)], Mat("ceramic", "#e6b32c", .12, wear=0, dirt=0), 12, least=6)
                            else:
                                k.lathe([(0, 0), (.032, .002), (.038, .016), (.030, .034), (0, .041)], Mat("leather", "#ffffff", .5, wear=0, dirt=0), 12, least=6, tint=lambda V: lin("#e2b878") * (1 - np.clip(V[:, 2] / .04, 0, 1)[:, None]) + lin("#a8622a") * np.clip(V[:, 2] / .04, 0, 1)[:, None])
    big = n in (1, 4)
    z = h
    for i in range(k.each([6, 4, 5, 7, 5, 4])):
        w, d, hh = [(.255, .255, .098), (.255, .255, .098), (.30, .26, .075)][(i + n) % 3]
        box((-.15 if big else 0) + k.u(-.010, .010), k.u(-.012, .012), z, w, d, hh, i)
        z += hh + .001
    if big:
        z = h
        for i in range(2):
            box(.155, k.u(-.01, .01), z, .255, .255, .098, i + 1)
            z += .099
        box(.155, 0, z, .255, .255, .070, 5, open_=True)
        with k.at(.02, -.216, h - .055):
            k.box((0, 0, 0), (.34, .003, .095), Mat("paper", "#f4f1e4", .85, wear=0, dirt=.1), 0)
            if not k.lod:
                words(k, k.each(["", "EGG TARTS", "", "", "PORK BUNS", ""]), "PermanentMarker", .034, "#b81e1a", 0, -.0019, .018, .30, deep=.0004), words(k, k.each(["", "3 FOR 6", "", "", "2.25 HOT!", ""]), "PermanentMarker", .034, "#1b1b1d", 0, -.0019, -.022, .28, deep=.0004)
    k.touch((0, -.15, h), .12, .3)


@kind("souvenir_tins", 6, {"sidewalk_shop": 0}, "shop front", back=True, scale=(1, 1), budget=9000, coarse=700)
def souvenir_tins(k):
    """two or three tins in a row by the door of a gift shop: umbrellas, back scratchers, paper fans, flutes, wooden swords, rolled scrolls, with cards"""
    n = k.n
    SELL = {"umbrella": ("UMBRELLA", "9.99"), "scratcher": ("BACK SCRATCHER", "1.99"), "fan": ("FANS", "2/$5"), "sword": ("SWORD", "7.99"), "scroll": ("SCROLLS", "5.99"), "flute": ("FLUTE", "3.99"), "pinwheel": ("PINWHEEL", "1.50")}
    rows = k.each([("umbrella", "scratcher"), ("umbrella", "fan", "flute"), ("sword", "umbrella"), ("scroll", "scratcher", "umbrella"), ("pinwheel", "umbrella"), ("fan", "sword", "scroll")])
    BAMBOO = Mat("plastic", "#bd9a60", .45, wear=0, dirt=.15)
    COL = "#a8322c #2f5a8a #d8a53a #3f7a58 #7a4a8a #c85a7a #26282b #d9d2c0".split()
    w = .34
    for j, what in enumerate(rows):
        x0, R, H = (j - (len(rows) - 1) / 2) * w, .125, k.u(.42, .52)
        jar = (j + n) % 4
        with k.at(x0 + k.u(-.01, .01), k.u(-.01, .01), 0, rz=k.u(-20, 20)):
            wall = fillet([(0, 0), (R, 0), (R, .010), (R - .004, .014), (R - .004, H - .012), (R + .002, H - .008), (R + .002, H), (R - .008, H), (R - .010, .05), (0, .05)], .002)
            if jar == 0:      # enamel with gold rings
                k.lathe(wall, Mat("paint", k.pick(["#7a1c1a", "#1c3f5a", "#1c4a34"]), .25, .1, wear=.35, dirt=.35), 26, sharp=50)
                for z in (H * .16, H * .20, H * .84):
                    k.lathe([(R - .003, z - .004), (R - .0015, z), (R - .003, z + .004)], Mat("steel", "#b8924a", .3, wear=.3, dirt=.2), 26, detail=True)
            elif jar == 1:      # china, white, blue bands and a wave
                k.lathe(wall, Mat("ceramic", "#e6e6df", .12, wear=0, dirt=.15), 26, sharp=50)
                blue = Mat("ceramic", "#274a8a", .15, wear=0, dirt=.05)
                for z, h in ((.030, .012), (.052, .004), (H - .030, .012), (H - .052, .004)):
                    k.lathe([(R - .0032, z - h / 2), (R - .0032, z + h / 2)], blue, 26, detail=True)
                for q in range(14 if not k.lod else 0):      # a ring of small lozenges
                    a0 = q * TAU / 14
                    c_, s_ = math.cos(a0) * (R - .0030), math.sin(a0) * (R - .0030)
                    k.add([(c_, s_, H * .5 - .022), (c_ - s_ * .11, s_ + c_ * .11, H * .5), (c_, s_, H * .5 + .022), (c_ + s_ * .11, s_ - c_ * .11, H * .5)], [(0, 1, 2, 3), (3, 2, 1, 0)], blue, detail=True)
            elif jar == 2:      # a bucket of zinc
                k.lathe([(0, 0), (R * .82, 0), (R * .84, .012), (R * .93, H * .52), (R * .95, H * .54), (R * .95, H * .57), (R, H - .012), (R + .004, H - .006), (R + .002, H), (R - .006, H - .004), (R * .80, .04), (0, .04)], STEEL, 24, sharp=35)
            else:      # a drum of a wine box covered with red paper
                k.lathe(wall, Mat("paper", "#a02622", .7, wear=.25, dirt=.35), 24, sharp=50)
                k.lathe([(R - .0030, H * .30), (R - .0030, H * .72)], Mat("paper", "#d8b04a", .6, wear=.2, dirt=.2), 24, detail=True)
            m = {"umbrella": 8, "scratcher": 14, "fan": 9, "sword": 6, "scroll": 7, "flute": 10, "pinwheel": 8}[what] // (1 if not k.lod else 2)
            for i in range(m):
                a, q = i * 2.39996, R * .74 * math.sqrt((i + .5) / m)
                tall = {"umbrella": .75, "scratcher": .47, "fan": .32, "sword": .74, "scroll": .50, "flute": .42, "pinwheel": .56}[what]
                lx = min(q * 1.3, (q / (R * .74) * (R * .92 - (.030 if what == "umbrella" else .016)) - q * .45) * tall / (H - .055))      # it leans on the rim, not through it
                b = np.array([q * .45 * math.cos(a), q * .45 * math.sin(a), .055])
                lean = np.array([math.cos(a) * lx, math.sin(a) * lx, 0])
                col = lin(COL[(i * 3 + n + j) % 8])
                T = lambda t, L, b=b, lean=lean: b + lean * t + np.array([0, 0, L * t])  # noqa: E731
                if what == "umbrella":
                    L = k.u(.70, .80)
                    ax = T(1, L) - T(0, L)
                    ax /= np.linalg.norm(ax)
                    e1 = np.cross(ax, [0, 1, 0])
                    e1 /= np.linalg.norm(e1)
                    e2, f = np.cross(ax, e1), k.u(0, 6)

                    def closed(u_, v_, e1=e1, e2=e2, f=f, L=L):      # the cloth lies round the stick in folds
                        g = u_ * TAU
                        q_ = np.interp(v_, [0, .08, .45, .9, 1], [.004, .009, .017, .0225, .0245]) * (1 + .20 * np.cos(6 * g + 2.2 * v_ + f) + .05 * np.cos(3 * g + f))
                        return b + lean * (v_ * .80)[:, None] + np.outer(v_ * .80 * L, [0, 0, 1]) + (q_ * np.cos(g))[:, None] * e1 + (q_ * np.sin(g))[:, None] * e2
                    k.grid(closed, 19 if not k.lod else 14, 5, Mat("canvas", "#ffffff", .75, wear=0, dirt=.1, cut=False), solid=False, sharp=100,
                           tint=lambda u_, v_, col=col, f=f: (lin("#22242a") if i % 3 == 0 else col) * (.72 + .36 * np.cos(6 * u_ * TAU + 2.2 * v_ + f))[:, None] * (1 + (0 if i % 3 else .0) * v_)[:, None])
                    k.tube([T(.52, L), T(.545, L)], .0215, Mat("canvas", (lin("#22242a") if i % 3 == 0 else col) * .8, .7, wear=0, dirt=0, cut=False), 10, least=6, sharp=60, detail=True), k.tube([T(.76, L), T(.92, L)], .0045, STEEL, 5)
                    e = T(.92, L)
                    if i % 2:
                        t = np.linspace(0, math.pi, 6)
                        k.tube([*(e + np.array([.026 * (1 - math.cos(q_)) * math.cos(a + 1), .026 * (1 - math.cos(q_)) * math.sin(a + 1), .032 * math.sin(q_)]) for q_ in t)], .0085, Mat("plastic", "#4a2e1c", .35, wear=0), 8, least=4, sharp=100)
                    else:
                        k.tube([e, e + [0, 0, .010], e + [0, 0, .085], e + [0, 0, .095]], [.009, .012, .013, .008], Mat("rubber", "#26272a", .6, wear=0, dirt=.1), 9, sharp=100)
                elif what == "scratcher":
                    L = k.u(.44, .50)
                    e = T(1, L)
                    k.tube([T(0, L), T(.5, L), e, e + [.002 * math.cos(a), .002 * math.sin(a), .030], e + [.012 * math.cos(a), .012 * math.sin(a), .050], e + [.030 * math.cos(a), .030 * math.sin(a), .056]], [.0045, .005, .006, .0095, .012, .011], BAMBOO, 6, flat=1.8, sharp=100)
                    for g_ in (-1, 0, 1):      # its fingers
                        o_ = e + [.030 * math.cos(a) - g_ * .007 * math.sin(a), .030 * math.sin(a) + g_ * .007 * math.cos(a), .056]
                        k.tube([o_, o_ + [.012 * math.cos(a), .012 * math.sin(a), -.008]], [.003, .002], BAMBOO, 4, detail=True)
                elif what == "fan":      # closed ones, and two that are open
                    L = .32
                    k.tube([T(0, L), T(.75, L), T(1.35, L)], [.010, .013, .010], Mat("plastic", (lin("#5a2e1c"), lin("#1c1c1e"), lin("#c2a06a"))[i % 3], .4, wear=0), 6, flat=1.9, sharp=100)
                    if i < 2:      # they face the street
                        o, g_, p_ = np.array([(.045, -.050)[i], (.030, -.050)[i], H - .035]), (.28, -.22)[i], (lin("#c23a4a"), lin("#e6dfca"))[(i + n) % 2]
                        ex, ez = np.array([math.cos(g_), 0, -math.sin(g_)]), np.array([math.sin(g_), 0, math.cos(g_)])

                        def open_(u_, v_, o=o, ex=ex, ez=ez):
                            h_, q_ = (u_ - .5) * 2.5, .055 + .165 * v_
                            return o + np.outer(np.sin(h_) * q_, ex) + np.outer(np.cos(h_) * q_, ez) + np.outer((.0045 if not k.lod else 0) * np.where(np.round(u_ * 26) % 2 == 0, 1, -1) * (.3 + v_), [0, 1, 0])
                        k.grid(open_, 26 if not k.lod else 14, 4, Mat("paper", "#ffffff", .7, wear=0, dirt=.05), solid=False, sharp=20,
                               tint=lambda u_, v_, p_=p_, i=i: np.where((v_ > .9)[:, None], lin("#c79a3c"), p_ * (1 - .55 * (vnoise(np.column_stack([u_ * .4, v_ * .16, 0 * u_]), .05, 9 + i) > .62) * (v_ > .1))[:, None]))
                        for q in range(0, 27, 2 if not k.lod else 13):
                            h_ = (q / 26 - .5) * 2.5
                            r_ = ex * math.sin(h_) + ez * math.cos(h_)
                            k.tube([o - [0, .004, 0], o + r_ * .075 - [0, .003, 0]], .0028, Mat("plastic", "#5a2e1c", .4, wear=0, dirt=0), 4, least=3, detail=True, caps=False)
                elif what == "sword":
                    L = .74
                    k.tube([T(0, L), T(.62, L)], .012, Mat("plastic", "#c2a06a", .5, wear=0, dirt=.1), 6, flat=2.4), k.tube([T(.62, L), T(.64, L)], .036, Mat("plastic", col * .7, .4, wear=0), 12, sharp=50), k.tube([T(.64, L), T(.92, L)], .013, Mat("canvas", col * .7, .8, wear=0, cut=False), 9, sharp=100)
                elif what == "scroll":
                    L = .50
                    k.tube([T(0, L), T(1, L)], .019, Mat("paper", col, .7, wear=0, dirt=.05), 9), k.tube([T(-.02, L), T(1.05, L)], .008, Mat("wood", "#3a2418", .3, wear=0), 6), k.tube([T(.55, L), T(.57, L)], .0205, RED, 9, detail=True)
                elif what == "flute":
                    L = k.u(.38, .46)
                    k.tube([T(0, L), T(1.05, L)], .0095, Mat("plastic", ["#c2a06a", "#6a4426"][i % 2], .4, wear=0, dirt=.1), 9, sharp=100)
                    k.tube([T(.84, L), T(.87, L)], .0102, RED, 8, detail=True)
                else:
                    L = k.u(.50, .62)
                    e = T(1, L)
                    k.tube([T(0, L), e], .003, BAMBOO, 4)
                    f = np.array([math.cos(a), math.sin(a), .3]) / 1.044
                    s_ = np.array([-math.sin(a), math.cos(a), 0])
                    u_ = np.cross(f, s_)
                    for p in range(8 if not k.lod else 4):
                        g = p * TAU / (8 if not k.lod else 4)
                        r1, r2 = s_ * math.cos(g) + u_ * math.sin(g), s_ * math.cos(g + .75) + u_ * math.sin(g + .75)
                        cc = lin(COL[(p + i) % 6])
                        k.add([e + f * .008, e + r1 * .062 + f * .006, e + (r1 + r2) * .036 + f * .022], [(0, 1, 2)], Mat("film", cc, .25, wear=0, dirt=0, cut=True), None, solid=False)
        a, b = SELL[what]
        if not k.lod:
            with k.at(x0, -R - .012, H * .62, rx=-4, rz=k.u(-5, 5)):
                k.box((0, 0, 0), (.17, .003, .105), Mat("paper", ("#f4f1e4", "#f2df62", "#f0a8b4")[(j + n) % 3], .85, wear=0, dirt=.1), 0)
                words(k, a, "PermanentMarker", .024, "#1b1b1d", 0, -.0019, .028, .15, deep=.0004), words(k, b, "PermanentMarker", .046, "#b81e1a", 0, -.0019, -.020, .14, deep=.0004)
    k.touch((0, -.12, .4), .15, .4)
