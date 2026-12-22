"""Still more behind the glass: shelves of one trade each, bread, cheese, cloth, vases, old machines, tools, what stands at the back (counters), and the paper on the panes of empty shops. The front looks at the street (-y)."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import bottle, can, lump
from recipes_goods import BLACK, BRASS, CHROME, OAK, PALE, WHITE, disc, tag, words

WIN = {"shop_window": 3}
WALNUT = Mat("wood_finish", "#4a2f1f", .5, wear=.1, dirt=.1)
OBJ = "#c8342c #e0662c #e8b52a #4f9a48 #1f6d58 #2a78b8 #23407e #6a4b8c #c8688c #e9e6de #33363a #5ab0b0 #a3562f #d9c9a2 #7f8f3a".split()
SOFT = "#e8e3d8 #cfc3ab #c4774f #d9a441 #6d7f56 #37507a #8f2f33 #b58a94 #7f9cb8 #3f5a4a #e3c7bc #5d6064".split()
JARS = "#8a4a1e #c98d2a #5a6a2a #7a1f1c #d8b45a #3a2a1c #b5662a #a8a03a".split()


def frame(k, m, W, H, D, zs, back=True, foot=.05):
    """a case with shelves at zs (their tops)"""
    for s in (-1, 1):
        k.box((s * (W / 2 - .011), 0, H / 2), (.022, D, H), m, .002, (1, 2, 4), grain=2)
    if back:
        k.box((0, D / 2 - .005, H / 2), (W - .02, .008, H - .02), m.but(tint=m.tint * .75), .001, (3, 1, 4), grain=2)
    for z in zs:
        k.box((0, 0, z - .010), (W - .044, D - .008, .020), m, .002, (3, 1, 1), grain=0)
    k.box((0, 0, H - .010), (W - .044, D, .020), m, .002, grain=0), k.box((0, -.01, foot / 2), (W - .05, D - .04, foot), m.but(tint=m.tint * .6), .002, grain=0)


def row(k, z, W, y, step, fn, gaps=.06, jit=.004):
    """fn(i) at every step along a shelf"""
    n = int((W - .06) / step)
    for i in range(n):
        if k.r.random() > gaps:
            with k.at((i - (n - 1) / 2) * step + k.u(-jit, jit), y + k.u(-jit, jit), z, rz=k.u(-4, 4)):
                fn(i)


@kind("shop_shelf", 10, WIN, "shelf", scale=(1, 1), budget=8000, coarse=900)
def shop_shelf(k):
    """a shelf of one trade: 0 tins of tea, 1 spices, 2 candles, 3 bottles and soaps, 4 wool, 5 pots, 6 tins of paint, 7 boxes of shoes, 8 boxes from a chemist's, 9 games"""
    n = k.n
    m = k.each([WALNUT, OAK, PALE, Mat("plastic", "#e6e2d8", .5, wear=.03, dirt=.05), OAK, Mat("plastic", "#2b2d30", .5, .2, wear=.03, dirt=.05), Mat("plastic", "#8d9192", .5, .4, wear=.03, dirt=.05), Mat("plastic", "#e6e2d8", .5, wear=.03, dirt=.05), Mat("plastic", "#dfe5e4", .45, wear=.03, dirt=.05), WALNUT])
    W, H, D = k.each([1.0, .9, 1.0, 1.1, 1.0, 1.1, 1.0, 1.05, 1.1, 1.0]), k.each([1.75, 1.55, 1.45, 1.65, 1.7, 1.75, 1.6, 1.9, 1.75, 1.7]), .30
    lv = k.each([6, 7, 5, 6, 5, 4, 4, 9, 6, 5])
    dz = (H - .10) / lv
    zs = [.07 + dz * i for i in range(lv)]
    frame(k, m, W, H, D, zs)
    cs = [str(c) for c in k.r.permutation(OBJ)]
    for i, z in enumerate(zs):
        c = cs[i % len(cs)]
        if n == 0:
            two = Mat("steel", "#b89a56", .3, wear=.1)
            def one(j, c=c):
                q = Mat("plastic", cs[(i + j // 3) % 7], .3, .3, wear=.03, dirt=.05)
                k.lathe(fillet([(0, 0), (.040, 0), (.040, .125), (.036, .128), (.0405, .130), (.0405, .152), (0, .158)], .001, 1), q, 9), k.lathe([(.0403, .045), (.0408, .046), (.0408, .092), (.0403, .093)], Mat("paper", "#e6dcc0", .7, wear=0), 9, detail=True), k.lathe([(.008, .157), (.008, .169), (0, .170)], two, 6, detail=True)
            row(k, z, W - .04, -.05, .098, one), row(k, z, W - .04, .06, .098, one, .92)
        elif n == 1:
            def one(j):
                k.lathe(fillet([(0, 0), (.026, 0), (.026, .075), (0, .075)], .003), Mat("ceramic", JARS[(j * 3 + i) % 8], .15, wear=0, dirt=.05), 10), k.lathe(fillet([(.0275, .075), (.0275, .095), (0, .095)], .002), BLACK if n % 2 else CHROME, 10)
                k.box((0, -.0265, .036), (.030, .001, .030), Mat("paper", "#ece4cf", .8, wear=0), 0, detail=True)
            row(k, z, W - .04, -.08, .062, one), row(k, z, W - .04, -.01, .062, one, .2)
        elif n == 2:
            def one(j):
                q = Mat("plastic", SOFT[(i * 2 + j // 2) % len(SOFT)], .55, wear=0, dirt=.05)
                r, h = ((.022, .20), (.036, .10), (.045, .13), (.030, .16), (.036, .08))[(i + j // 3) % 5]
                k.lathe(fillet([(0, 0), (r, 0), (r, h), (r * .5, h - .004), (0, h - .003)], .004), q, 14), k.tube([(0, 0, h - .005), (.001, 0, h + .012)], .0012, BLACK, 4, detail=True)
            row(k, z, W - .04, -.05, .10, one), row(k, z, W - .04, .06, .10, one, .3)
        elif n == 3:
            def one(j):
                q = Mat("ceramic" if (i + j // 4) % 3 else "plastic", [c, "#e9e4d6", "#7a4a22", "#c9d6cf"][(j // 3) % 4], .15, wear=0, dirt=.05)
                r, h = ((.026, .14), (.033, .09), (.022, .17))[(i + j // 3) % 3]
                k.lathe(fillet([(0, 0), (r, 0), (r, h * .82), (r * .4, h * .88), (r * .4, h), (0, h)], .004, 1), q, 9), k.box((0, -r - .0002, h * .4), (r * 1.1, .001, h * .4), Mat("paper", "#f1ece0", .6, wear=0), 0, detail=True)
                k.lathe(fillet([(r * .42, h * .92), (r * .42, h * 1.10), (0, h * 1.10)], .001, 1), BLACK if j % 2 else BRASS, 6, detail=True)
            row(k, z, W - .04, -.07, .072, one), row(k, z, W - .04, .03, .072, one, .35)
        elif n == 4:
            def skein(j):                                                                 # wound in the works: long, hollow at both ends, with a band of paper; every third one a ball
                q = Mat("fleece", SOFT[(i * 3 + j // 2) % len(SOFT)], .95, wear=0, dirt=.05, scale=.35)
                r = .054 if (i + j // 2) % 3 else .058
                e = 1.0 if (i + j // 2) % 3 == 0 else 1.75
                with k.at(0, 0, r, rx=90 + k.u(-7, 7), rz=k.u(-12, 12)):
                    k.lathe([(0, -.62 * r * e), (.34 * r, -.80 * r * e), (.78 * r, -.58 * r * e), (r, 0), (.78 * r, .58 * r * e), (.34 * r, .80 * r * e), (0, .62 * r * e)], q, 11, sharp=150)
                    if e > 1:
                        k.lathe([(r * .985, -.024), (r * 1.015, -.022), (r * 1.015, .022), (r * .985, .024)], Mat("paper", ["#efe9da", "#d8c8a8", "#e4e0dc"][(i + j // 2) % 3], .7, wear=0, dirt=.05), 11, detail=True)
            row(k, z, W - .05, -.05, .122, skein, 0), row(k, z + .098, W - .16, -.03, .122, skein, .3)
        elif n == 5:
            def pan(j):
                q = [Mat("steel", "#b9784a", .25, wear=.1), CHROME, Mat("ceramic", c, .15, wear=0, dirt=.05), Mat("rust", "#1c1c1e", .6, .5, wear=0)][(i + j) % 4]
                r, h = ((.10, .11), (.085, .13), (.12, .09))[(i + j) % 3]
                k.lathe(fillet([(0, .004), (r * .96, 0), (r, .012), (r, h), (r + .004, h + .002), (r + .002, h + .006), (r * .5, h + .026), (0, h + .030)], .003), q, 22), k.lathe(fillet([(.006, h + .028), (.016, h + .044), (.012, h + .052), (0, h + .053)], .002), BLACK, 10, detail=True)
                for s in (-1, 1):
                    k.tube(spline([(s * r * .98, -.03, h * .72), (s * (r + .032), -.02, h * .76), (s * (r + .032), .02, h * .76), (s * r * .98, .03, h * .72)], 4), .005, q, 6)
            row(k, z, W - .02, -.01, .27, pan, 0)
        elif n == 6:
            def tin(j):
                q = Mat("steel", "#b4b6b5", .3, wear=.1, dirt=.1)
                for s in range(2 if (i + j) % 3 and dz > .34 else 1):
                    o = s * .152
                    k.lathe(fillet([(0, o), (.068, o), (.068, .145 + o), (.071, .147 + o), (.071, .150 + o), (.055, .150 + o), (.052, .145 + o), (0, .145 + o)], .001), q, 18)
                    k.lathe([(.0684, .015 + o), (.0689, .016 + o), (.0689, .13 + o), (.0684, .131 + o)], Mat("paper", ["#e6e1d3", "#2f5d86", "#a5312a", "#e9e4d8"][(i + j) % 4], .4, wear=.1), 18), k.box((0, -.0692, .075 + o), (.06, .001, .055), Mat("paint", cs[(i * 5 + j) % 14], .4, wear=0), 0)
            row(k, z, W - .02, -.04, .155, tin, .05)
        elif n == 7:
            def shoebox(j):
                q = Mat("cardboard", ["#d8502c", "#e9e4d8", "#23282c", "#2f6a8a", "#b89a6a"][(i // 2 + j) % 5], .6, wear=.15, dirt=.1)
                for s in range(1):
                    k.box((0, 0, .055), (.20, .28, .11), q, .003), k.box((0, -.001, .096), (.206, .286, .032), q.but(tint=q.tint * .85), .002), k.box((.05, -.1445, .05), (.055, .001, .03), Mat("paper", "#f1ece0", .7, wear=0), 0, detail=True)
            row(k, z, W - .02, -.005, .212, shoebox, .04, .003)
        elif n == 8:
            def pack(j):
                a = [c, "#f0efea", "#2a78b8", "#4f9a48", "#c8342c"]
                w, h, d = ((.062, .12, .045), (.075, .085, .04), (.05, .15, .05))[(i + j // 3) % 3]
                k.box((0, 0, h / 2), (w, d, h), Mat("cardboard", a[(j // 3) % 5] if (i + j // 3) % 2 else "#f0efea", .35, wear=0, dirt=.05), .001), k.box((0, -d / 2 - .0004, h * .62), (w, .001, h * .28), Mat("paint", a[(j // 3 + i + 1) % 5], .4, wear=0), 0), k.box((-w * .1, -d / 2 - .0004, h * .3), (w * .6, .001, h * .08), Mat("paint", "#4a4f55", .4, wear=0), 0, detail=True)
            row(k, z, W - .04, -.08, .083, pack), row(k, z, W - .04, .0, .083, pack, .4)
        else:
            x = -W / 2 + .05
            while x < W / 2 - .12:
                if k.r.random() < .4:
                    h = 0
                    for s in range(int(k.r.integers(2, 5))):
                        t = k.u(.035, .06)
                        if h + t > dz - .05:
                            break
                        k.box((x + .13, -.02, z + h + t / 2), (.26, .24, t), Mat("cardboard", cs[(i * 3 + s + int(x * 9)) % 15], .35, wear=.1, dirt=.05), .001), k.box((x + .13, -.1405, z + h + t / 2), (.15, .001, t * .5), Mat("paint", cs[(i + s * 4 + 5) % 15], .4, wear=0), 0, detail=True)
                        h += t + .0008
                    x += .28
                else:
                    for s in range(int(k.r.integers(2, 5))):
                        t = k.u(.035, .06)
                        k.box((x + t / 2, -.02, z + .12), (t, .22, .24), Mat("cardboard", cs[(i * 5 + s * 2 + int(x * 7)) % 15], .35, wear=.1, dirt=.05), .001), k.box((x + t / 2, -.1305, z + .15), (t * .5, .001, .13), Mat("paint", cs[(i + s + 3) % 15], .4, wear=0), 0, detail=True)
                        x += t + .001
                    x += .03


@kind("bread_table", 5, WIN, "food", scale=(1, 1), budget=8000, coarse=800)
def bread_table(k):
    """0 round loaves on boards, 1 baguettes upright in baskets, 2 trays of rolls, 3 a rack of tins, 4 a pyramid of cakes in glass domes"""
    crust = lambda c="#a5642c": Mat("foam", c, .75, wear=0, dirt=.12, var=.18, scale=.6)  # noqa: E731
    if k.n in (0, 2):
        for i in range(3):
            z, y = .38 + i * .26, -.24 + i * .22
            with k.at(0, y, z, rx=-14 if k.n == 0 else -8):
                k.box((0, 0, 0), (1.15, .27, .022), OAK, .003, (4, 1, 1), grain=0), k.box((0, -.13, .02), (1.15, .014, .05), OAK, .003, (4, 1, 1), grain=0)
                m = 5 if k.n == 0 else 9
                for j in range(m if k.n == 0 else m * 2):
                    x, yy = ((j - (m - 1) / 2) * .222, 0) if k.n == 0 else ((j % m - (m - 1) / 2) * .122, -.05 + (j // m) * .115)
                    r = (.10 if (i + j) % 3 else .085) if k.n == 0 else .053
                    t = np.linspace(-.35, math.pi / 2, 7 if k.n == 0 else 5)
                    q = crust(k.pick("#a5642c #b8753a #8a4a20 #c08a4e"))
                    with k.at(x + k.u(-.006, .006), yy, .010 + r * .25, rz=k.u(0, 360)):
                        with k.warp(lump(r * .06, r * .8, i * 20 + j)):
                            k.lathe([(0, -r * .22)] + [(r * math.cos(a), r * .62 * math.sin(a)) for a in t[:-1]] + [(0, r * .62)], q, 16 if k.n == 0 else 11, sy=.86 if k.n == 0 else 1.0, sharp=120, tint=lambda V, r=r, q=q: q.tint * (1 + .75 * np.clip(V[:, 2] / r - .35 + .5 * vnoise(V, r * .35, 3), 0, .6)[:, None]))
                        for s in (-1, 0, 1) if k.n == 0 else ():
                            k.tube(spline([(-r * .55, s * r * .3, r * .47), (0, s * r * .34, r * .66), (r * .55, s * r * .3, r * .47)], 4), r * .05, Mat("foam", "#e6cfa2", .9, wear=0, scale=.5), 5, flat=.5, detail=True)
        for s in (-1, 1):
            k.beam((s * .54, -.30, .0), (s * .54, -.30, .40), .04, .04, OAK), k.beam((s * .54, .26, 0), (s * .54, .26, .92), .04, .04, OAK), k.beam((s * .54, -.30, .34), (s * .54, .26, .84), .04, .03, OAK, (1, 0, 0))
        tag(k, *(("sourdough", "$9") if k.n == 0 else ("morning rolls", "6 for $10")), -.3, -.386, .42, .15), tag(k, *(("rye", "$8") if k.n == 0 else ("buns", "$2.50")), .32, -.16, .68, .13)
    elif k.n == 1:
        for j, x in enumerate((-.30, .30)):
            r, h = .19, .42
            with k.at(x, 0, 0):
                k.lathe(fillet([(0, .01), (r * .8, 0), (r, h), (r + .014, h + .01), (r - .012, h + .012), (r * .8 - .01, .03), (0, .03)], .004), Mat("wicker", "#a9814f", .8, wear=.1, dirt=.1), 22)
                for i in range(13):
                    a, q = i * 2.4, .042 * math.sqrt(i)
                    p = np.array([q * math.cos(a), q * math.sin(a), .06])
                    e = np.array([p[0] * 1.75, p[1] * 1.75, k.u(.62, .74)])
                    c = crust(k.pick("#b8753a #a5642c #c48a48"))
                    P = [p + (e - p) * t for t in np.linspace(0, 1, 7)]
                    k.tube(P, [.028, .032, .033, .033, .033, .031, .012], c, 9, sharp=120, tint=lambda V, c=c: c.tint * (1 + .7 * (np.sin(V[:, 2] * 72) > .62)[:, None]))
        tag(k, "baguette", "$4.50", 0, -.21, .33, .17, "#262a2d")
    elif k.n == 3:
        for x in (-.33, .33):
            for y in (-.22, .22):
                k.beam((x, y, 0), (x, y, 1.5), .02, .02, CHROME)
        for i in range(5):
            z = .18 + i * .29
            k.box((0, 0, z), (.68, .46, .008), CHROME, .001)
            for j in range(4):
                c = crust(k.pick("#a5642c #b8753a #7a4322 #c08a4e"))
                with k.at((j - 1.5) * .16, 0, z + .005):
                    w = .062
                    a = np.linspace(math.pi, 0, 8)
                    ring = lambda y, s: [(-w * .86 * s, y, 0), (w * .86 * s, y, 0)] + [(w * s * math.cos(t), y, .062 * s + .05 * s * math.sin(t)) for t in a[::-1]]  # noqa: E731
                    with k.warp(lump(.004, .05, i * 7 + j)):
                        k.loft([ring(-.17, .82), ring(-.155, 1), ring(0, 1.02), ring(.155, 1), ring(.17, .82)], c, sharp=70, tint=lambda V, c=c: c.tint * (.95 + .5 * np.clip((.085 - V[:, 2]) / .08, 0, 1))[:, None])
    else:
        k.box((0, 0, .36), (1.1, .5, .72), Mat("plastic", "#dfe3dd", .5, wear=.03, dirt=.05), .004, (3, 1, 2)), k.box((0, 0, .735), (1.16, .56, .03), Mat("concrete", "#dcd8d0", .3, wear=0, dirt=.1), .004)
        for j, (x, c, t) in enumerate(((-.36, "#5a2f1c", "#3a1c10"), (0, "#e9c9c4", "#a8323a"), (.36, "#e9dfc6", "#c98d2a"))):
            h = .05 if j % 2 else .14
            k.lathe(fillet([(0, .75), (.07, .75), (.018, .765), (.018, .75 + h), (.15, .755 + h), (.15, .762 + h), (0, .762 + h)], .003), WHITE, 24, c=(x, 0, 0))
            k.lathe(fillet([(0, .762 + h), (.115, .762 + h), (.115, .86 + h), (0, .86 + h)], .008), Mat("foam", c, .7, wear=0, scale=.4), 26, c=(x, 0, 0)), k.lathe([(.1155, .805 + h), (.1165, .806 + h), (.1165, .816 + h), (.1155, .817 + h)], Mat("foam", t, .7, wear=0, scale=.4), 26, c=(x, 0, 0))
            for i in range(8):
                a = i / 8 * TAU
                k.lathe([(0, 0), (.013, .001), (.011, .010), (0, .017)], Mat("ceramic", t, .25, wear=0), 9, c=(x + .088 * math.cos(a), .088 * math.sin(a), .859 + h), sharp=100)


@kind("cheese_table", 4, WIN, "food", scale=(1, 1), budget=7000, coarse=700)
def cheese_table(k):
    """wheels, halves and wedges on boards, some in wax"""
    m = k.each([OAK, WALNUT, Mat("plastic", "#e4e0d6", .5, wear=.03, dirt=.05), PALE])
    k.box((0, 0, .39), (1.05, .5, .78), m, .004, (3, 1, 2), grain=0), k.box((0, 0, .795), (1.12, .56, .03), Mat("concrete", "#d6d1c6", .3, wear=0, dirt=.1) if k.n % 2 else m, .004, (3, 1, 1), grain=0)
    rind = "#c9953f #d8b45a #8a4a1e #e6dcc0 #a8281e #3a3a36 #b8863a".split()
    paste = "#ecd28a #f0e4bc #e8b85a #f3ecd6".split()
    x = -.42
    i = 0
    while x < .42:
        r, h = k.pick([(.15, .10), (.12, .13), (.16, .075)])
        z = .81
        for s in range(int(k.r.integers(1, 4)) if h < .11 else int(k.r.integers(1, 3))):
            q = Mat("foam", k.pick(rind), .6, wear=0, dirt=.12, var=.15, scale=.7)
            cut = s and k.chance(.55)
            a0 = k.u(200, 250)
            k.lathe(fillet([(0, 0), (r, 0), (r + .004, h / 2), (r, h), (0, h)], .012), q, 26, c=(x + k.u(-.01, .01), .05 + k.u(-.01, .01), z), a0=a0 if cut else 0, a1=a0 + 250 if cut else 360)
            if cut:
                for a in (a0, a0 + 250):
                    t = math.radians(a)
                    with k.at(x, .05, z, rz=a):
                        k.box((r / 2, 0, h / 2), (r * .97, .004, h * .96), Mat("foam", paste[i % 4], .55, wear=0, scale=.5), .001)
            z += h + .001
        x += r * 2 + .03
        i += 1
    for i in range(4):
        q, a = Mat("foam", paste[(i + k.n) % 4], .5, wear=0, dirt=.05, scale=.5), .42
        with k.at(-.38 + i * .25 + k.u(-.02, .02), -.18, .811, rz=k.u(40, 130)):
            k.prism([(0, 0), (.13, 0), (.13 * math.cos(a / 2), .13 * math.sin(a / 2)), (.13 * math.cos(a), .13 * math.sin(a))], 0, .055, q, .002)
            k.prism([(.131, 0), (.135, 0), (.135 * math.cos(a), .135 * math.sin(a)), (.131 * math.cos(a), .131 * math.sin(a))], 0, .055, Mat("foam", rind[(i * 2 + k.n) % 7], .7, wear=0), .001)
        tag(k, k.pick(["aged", "goat", "from Marin", "smoked", "blue"]), k.pick(["$14/lb", "$22/lb", "$18/lb", "$9 ea"]), -.36 + i * .25, -.262, .845, .085)


@kind("fabric_bolts", 5, WIN, "window", scale=(.97, 1.03), budget=6000, coarse=500)
def fabric_bolts(k):
    """rolls of cloth: 0 upright in a bin, 1 stacked, lying, 2 leaning at a rack, 3 flat bolts on a shelf, 4 a table with folded cloth"""
    cs = [str(c) for c in k.r.permutation(SOFT)]
    cl = lambda i: Mat("canvas" if i % 3 else "fleece", cs[i % 12], .9, wear=0, dirt=.05, scale=.6, cut=False)  # noqa: E731

    def roll(i, L, r):
        """along z"""
        with k.warp(lump(.003, .12, i)):
            k.lathe(fillet([(.022, 0), (r, 0), (r, L), (.022, L)], .006, 1), cl(i), 16)
        k.lathe([(.024, -.02), (.024, L + .02), (.018, L + .02), (.018, L - .02), (0, L - .02)], Mat("cardboard", "#a9865a", .9, wear=0), 12)
        for a in np.arange(.6, 7, 1.1 if k.n != 1 else 2.2):       # the end shows the turns
            q = .024 + (r - .024) * a / 7
            k.tube([(q * math.cos(t), q * math.sin(t), L + .0005) for t in np.linspace(0, TAU, 14, endpoint=False)], .0012, Mat("canvas", np.asarray(cl(i).tint) * .5, .9, wear=0, cut=False), 3, closed=True, simplify=False, detail=True)
    if k.n in (0, 2):
        for i in range(9 if k.n == 0 else 7):
            if k.n == 0:
                x, y = -.32 + (i % 5) * .16 + (i // 5) * .08, -.09 + (i // 5) * .17
                with k.at(x, y, .05, rx=k.u(-4, 2), ry=k.u(-5, 5)):
                    roll(i, k.u(1.0, 1.42), k.u(.05, .068))
            else:
                with k.at(-.45 + i * .15, -.16, .03, rx=-14, ry=k.u(-3, 3)):
                    roll(i, k.u(1.1, 1.5), k.u(.052, .066))
        if k.n == 0:
            for y in (-.21, .21):
                k.box((0, y, .21), (.95, .018, .42), OAK, .003, (3, 1, 1), grain=0)
            for x in (-.466, .466):
                k.box((x, 0, .21), (.018, .42, .42), OAK, .003, grain=1)
            k.box((0, 0, .025), (.93, .40, .02), OAK, .002)
        else:
            k.tube([(-.56, .13, 0), (-.56, .13, 1.12), (.56, .13, 1.12), (.56, .13, 0)], .014, BLACK, 8), k.box((0, -.16, .012), (1.2, .2, .024), BLACK, .004)
    elif k.n == 1:
        for lv, n in enumerate((6, 5, 4, 3)):
            for i in range(n):
                with k.at((i - (n - 1) / 2) * .145, .50, .075 + lv * .128, rx=90):
                    roll(lv * 7 + i, 1.0 + k.u(-.03, .03), .068)
        k.box((0, 0, .004), (1.0, .9, .008), OAK, .002, grain=0)
    else:
        m = PALE if k.n == 3 else WALNUT
        if k.n == 3:
            frame(k, m, 1.1, 1.6, .34, [.07, .57, 1.07])
        else:
            k.box((0, 0, .73), (1.15, .6, .04), m, .004, (3, 1, 1), grain=0)
            for x in (-.52, .52):
                for y in (-.25, .25):
                    k.box((x, y, .355), (.06, .06, .71), m, .004, grain=2)
        for lv in range(3 if k.n == 3 else 1):
            if k.n == 3:
                x = -.50
                j = 0
                while x < .44:
                    t = k.u(.035, .055)
                    k.pillow((x + t / 2, -.02, .072 + lv * .5 + .20), (t, .27, .40), cl(lv * 5 + j), .014, (2, 4, 6), .1)
                    x += t + .002
                    j += 1
            else:
                for x in (-.38, -.02, .36):
                    z = .752
                    for j in range(int(k.r.integers(4, 8))):
                        t = k.u(.022, .04)
                        k.pillow((x + k.u(-.006, .006), k.u(-.006, .006), z + t / 2), (.30, .42, t), cl(int(x * 10) + j), .010, (5, 6, 1), .1)
                        z += t + .001


@kind("vase_group", 8, WIN, "window", scale=(.95, 1.05), budget=6500, coarse=520)
def vase_group(k):
    """vases and bowls on a table, some with dry stems"""
    m = k.each([OAK, WHITE, WALNUT, Mat("plastic", "#d9d2c4", .6, wear=.03, dirt=.05), PALE, BLACK, OAK, WALNUT])
    if k.n % 2:
        k.box((0, 0, .32), (.9, .42, .64), m, .004, (2, 1, 2), grain=0)
        top = .64
    else:
        k.lathe(fillet([(0, 0), (.20, 0), (.20, .015), (.03, .03), (.026, .62), (.10, .63), (.42, .635), (.42, .66), (0, .66)], .004), m, 30)
        top = .66
    glaze = k.each([["#e4ddcd", "#c9b48e", "#7a5a3c"], ["#2f5d7a", "#dfe3e0", "#8fb0b8"], ["#1f3a34", "#4a7a62", "#c9d0b0"], ["#a5432c", "#d98a5a", "#ead9c0"], ["#23262a", "#e9e6de", "#8a8d8c"], ["#c9a24a", "#ece4d0", "#5a4a2c"], ["#b58a94", "#e6d2cf", "#6a4a55"], ["#3a4a7a", "#a8b4d0", "#e8e4da"]])
    P = [[(.03, 0), (.07, .04), (.09, .12), (.05, .22), (.022, .27), (.030, .31)], [(.05, 0), (.062, .10), (.06, .24), (.05, .26)], [(.035, 0), (.10, .06), (.12, .13), (.09, .18), (.06, .19)], [(.04, 0), (.05, .02), (.13, .08), (.15, .10)], [(.028, 0), (.05, .08), (.03, .18), (.018, .26), (.018, .38), (.026, .40)], [(.05, 0), (.085, .05), (.085, .12), (.04, .16), (.034, .19), (.045, .20)]]
    for i, (x, y) in enumerate(((-.25, .06), (.02, .10), (.26, .05), (-.12, -.12), (.14, -.13)) if k.n % 2 else ((-.18, .10), (.16, .12), (0, -.05), (-.20, -.14), (.21, -.12))):
        j = int(k.r.integers(0, 6)) if i else 4 - 4 * (k.n % 2)
        f = k.u(.8, 1.25) if i < 2 else k.u(.6, .85)
        p = np.array(spline([(a, b, 0) for a, b in P[j]], 4))[:, :2] * f
        c = lin(glaze[i % 3])
        c2, h = lin(glaze[(i + 1) % 3]), p[-1, 1]
        q = Mat("ceramic", glaze[i % 3], k.pick([.12, .3, .65]), wear=0, dirt=.05)
        two = k.chance(.45)
        with k.at(x, y, top):
            k.lathe([(0, 0)] + [tuple(a) for a in p] + [tuple(a - (.005, 0)) for a in p[::-3]], q, 22, sharp=70, tint=(lambda V, c=c, c2=c2, h=h: np.where((V[:, 2] + .012 * np.sin(5 * np.arctan2(V[:, 1], V[:, 0])) > h * .55)[:, None], c2, c)) if two else None)
            if i < 2 and p[-1, 0] < .06:
                for s in range(7):
                    a, L = k.u(0, TAU), k.u(.25, .45)
                    e = np.array([.17 * math.cos(a), .10 * math.sin(a), h + L])
                    k.tube([(0, 0, h * .5), (e[0] * .25, e[1] * .25, h + L * .4), e], .0016, Mat("straw", "#a08a5c", .9, wear=0), 4)
                    k.tube([e - (0, 0, .02), e + (e[0] * .06, e[1] * .06, .045), e + (e[0] * .15, e[1] * .15, .09)], [.006, .011, .002], Mat("fleece", k.pick(["#d9c9a2", "#b58a6a", "#e6dcc6"]), .95, wear=0, scale=.4), 6)


@kind("old_machine", 7, WIN, "window", scale=(.97, 1.03), budget=8000, coarse=620)
def old_machine(k):
    """curiosities on a small table: 0 typewriter, 1 sewing machine, 2 a gramophone, 3 a radio, 4 a camera on three legs, 5 a globe, 6 a cash register"""
    dark, gold = Mat("paint", "#17181a", .2, .2, wear=.35, dirt=.15), BRASS
    top = 0
    if k.n not in (4,):
        w, d, top = k.each([.62, .8, .6, .7, .5, .55, .6]), .45, k.each([.70, .74, .62, .60, .7, .55, .68])
        m = k.each([OAK, WALNUT, WALNUT, PALE, OAK, WALNUT, OAK])
        k.box((0, 0, top - .014), (w, d, .028), m, .004, (3, 2, 1), grain=0), k.box((0, 0, top - .065), (w - .07, d - .07, .075), m, .003, (2, 1, 1), grain=0)
        for x in (-1, 1):
            for y in (-1, 1):
                k.beam((x * (w / 2 - .05), y * (d / 2 - .05), top - .05), (x * (w / 2 - .035), y * (d / 2 - .035), 0), .035, .035, m, (0, 1, 0))
    with k.at(0, 0, top):
        if k.n == 0:
            k.loft([[(-.17, -.17, 0), (.17, -.17, 0), (.17, .15, 0), (-.17, .15, 0)], [(-.17, -.17, .03), (.17, -.17, .03), (.17, .15, .05), (-.17, .15, .05)], [(-.15, -.02, .07), (.15, -.02, .07), (.16, .14, .13), (-.16, .14, .13)], [(-.13, .02, .13), (.13, .02, .13), (.14, .12, .15), (-.14, .12, .15)]], dark, sharp=25)
            for r in range(4):
                for i in range(10):
                    x, y, z = (i - 4.5) * .028 + r * .007 - .01, -.15 + r * .030, .043 + r * .016
                    k.lathe(fillet([(0, 0), (.010, 0), (.010, .004), (0, .005)], .001), WHITE if r != 3 else dark, 9, c=(x, y, z)), k.tube([(x, y, z), (x, y + .02, z - .02)], .0015, CHROME, 4, detail=True)
            k.box((0, -.155, .035), (.17, .018, .010), dark, .003)
            with k.at(0, .11, .165, ry=90):
                k.lathe(fillet([(0, -.19), (.021, -.19), (.021, .19), (0, .19)], .002), Mat("rubber", "#1c1c1d", .7, wear=0), 18)
                for s in (-1, 1):
                    k.lathe(fillet([(0, s * .19), (.018, s * .19), (.018, s * .215), (0, s * .215)], .003), dark, 14)
            k.box((0, .125, .25), (.215, .0012, .20), Mat("paper", "#efeadb", .85, wear=0), 0), k.tube([(-.19, .07, .165), (-.23, .03, .175), (-.25, -.01, .18)], .004, CHROME, 6)
            for i in range(5):
                k.box((-.02, .1240, .32 - i * .017), (.15 - .03 * (i % 3), .0004, .004), Mat("paint", "#33363a", .8, wear=0), 0, detail=True)
        elif k.n == 1:
            k.box((0, 0, .02), (.44, .19, .04), WALNUT, .004, grain=0), k.box((0, 0, .048), (.40, .165, .016), dark, .003)
            k.loft([[(x, y * w, z + zz * h) for y, zz in np.array(circle(1, 14))[:, :2]] for x, z, w, h in ((.20, .20, .035, .045), (.12, .235, .030, .034), (0, .245, .024, .028), (-.12, .24, .026, .034), (-.17, .225, .028, .045))], dark, sharp=80)
            k.loft([[(.15 + a * .040, b * .032, z) for a, b in np.array(circle(s, 14))[:, :2]] for z, s in ((.05, 1.4), (.09, 1.0), (.16, .95), (.22, 1.1))], dark, sharp=80), k.box((-.155, 0, .15), (.03, .035, .12), dark, .004), k.tube([(-.155, 0, .10), (-.155, 0, .058)], .003, CHROME, 6)
            with k.at(.235, 0, .20, ry=90):
                k.tube([(x, y, 0) for x, y in np.array(circle(.062, 24))[:, :2]], .007, CHROME, 8, closed=True, simplify=False)
                for i in range(4):
                    k.beam((0, 0, 0), (.06 * math.cos(i * TAU / 4), .06 * math.sin(i * TAU / 4), 0), .008, .006, CHROME, (0, 0, 1))
                k.lathe([(.016, -.03), (.016, .006), (0, .008)], CHROME, 12)
            k.tube([(.02, 0, .27), (.02, 0, .33)], .002, CHROME, 5), k.lathe(fillet([(.012, .275), (.014, .28), (.010, .285), (.010, .315), (.014, .32), (0, .32)], .001), Mat("fleece", "#a8323a", .7, wear=0, scale=.3), 12, c=(.02, 0, 0))
            words(k, "Hollis", "Lobster", .035, "#c9a24a", .0, -.0305, .235, .16, detail=True, deep=.0006)
        elif k.n == 2:
            k.box((0, 0, .075), (.38, .38, .15), WALNUT, .006, (2, 2, 1), grain=0), k.box((0, 0, .155), (.40, .40, .014), WALNUT, .004), k.lathe(fillet([(0, .163), (.145, .163), (.145, .172), (0, .172)], .002), Mat("fleece", "#3a4a3a", .95, wear=0), 30), k.lathe([(.14, .1725), (.14, .175), (.045, .175), (0, .175)], Mat("plastic", "#101112", .25, wear=0), 30), k.lathe([(.045, .1752), (.045, .1758), (0, .1758)], Mat("paper", "#a8281e", .6, wear=0), 20)
            P = np.array(spline([(.13, .15, .17), (.13, .19, .30), (.05, .16, .42), (-.03, .02, .52), (-.06, -.14, .60)], 5))
            r = np.interp(np.linspace(0, 1, len(P)), [0, .4, .7, .88, 1], [.012, .020, .055, .115, .20])
            T = np.gradient(P, axis=0)
            T /= np.linalg.norm(T, axis=1)[:, None]
            R = []
            for p, t, q in zip(P, T, r):
                a = np.cross(t, (1, 0, 0))
                a /= np.linalg.norm(a)
                b = np.cross(t, a)
                w = np.linspace(0, TAU, 25)[:-1]
                R.append(p + (a[None] * np.cos(w)[:, None] + b[None] * np.sin(w)[:, None]) * (q * (1 + (.05 if q > .05 else 0) * np.cos(8 * w)))[:, None])
            k.loft(R, gold.but(cut=True), caps=(False, False), sharp=50), k.tube([(.19, 0, .08), (.25, 0, .08), (.25, 0, .02), (.28, 0, .02)], .006, CHROME, 7)
        elif k.n == 3:
            with k.at(rx=90):
                k.prism(fillet([(-.24, .01), (.24, .01), (.24, .24), (-.24, .24)], .05, 6, closed=True), -.10, .10, WALNUT, .006)
            k.box((-.075, -.101, .135), (.24, .004, .16), Mat("canvas", "#b89a62", .9, wear=0, cut=False), .002)
            for i in range(6):
                k.box((-.075 - .10 + i * .04, -.105, .135), (.010, .006, .165), WALNUT, .002, grain=2)
            disc(k, .055, Mat("paper", "#efe3bd", .5, wear=0, glow=True), (.14, -.100, .165), 26, .001), k.beam((.14, -.104, .165), (.17, -.104, .195), .002, .001, Mat("paint", "#a8281e", .4), (0, 1, 0))
            for x in (.10, .18):
                with k.at(x, -.10, .065, rx=90):
                    k.lathe(fillet([(.020, 0), (.017, .022), (0, .023)], .003), Mat("plastic", "#e6d9b8", .3), 14)
        elif k.n == 4:
            for i in range(3):
                a = i / 3 * TAU + .5
                k.beam((.03 * math.cos(a), .03 * math.sin(a), 1.10), (.36 * math.cos(a), .36 * math.sin(a), 0), .035, .02, OAK, (math.cos(a), math.sin(a), 0)), k.beam((.20 * math.cos(a), .20 * math.sin(a), .56), (.36 * math.cos(a), .36 * math.sin(a), 0), .045, .012, OAK, (math.cos(a), math.sin(a), 0))
            k.box((0, 0, 1.115), (.16, .16, .03), gold, .004), k.box((0, .02, 1.14), (.14, .32, .02), OAK, .003)
            k.box((0, .14, 1.26), (.23, .05, .23), WALNUT, .004), k.box((0, -.12, 1.25), (.19, .03, .19), WALNUT, .004)
            q = lambda y, s: [(-s, y, 1.255 - s), (s, y, 1.255 - s), (s, y, 1.255 + s), (-s, y, 1.255 + s)]  # noqa: E731
            k.loft([q(-.105 + i * .0165, (.075 if i % 2 else .088) + i * .0012) for i in range(14)], Mat("leather", "#5a1f1a", .7, wear=.1), sharp=20)
            with k.at(0, -.135, 1.255, rx=90):
                k.lathe(fillet([(.045, 0), (.045, .02), (.036, .025), (.036, .07), (.030, .07), (.027, .05), (0, .05)], .002), gold, 24), k.lathe([(.027, .052), (.018, .058), (0, .061)], Mat("ceramic", "#0c1014", .04, wear=0), 18)
        elif k.n == 5:
            k.lathe(fillet([(0, 0), (.11, 0), (.11, .012), (.03, .03), (.018, .09), (.026, .10), (0, .10)], .004), WALNUT, 24)
            with k.at(0, 0, .27, rx=0, ry=23):
                sea, land = lin("#7a9a9c"), lin("#c9b27a")
                t = np.linspace(-math.pi / 2, math.pi / 2, 19)
                k.lathe([(max(.14 * math.cos(a), 0), .14 * math.sin(a)) for a in t], Mat("paper", "#7a9a9c", .4, wear=0, dirt=.1), 36, sharp=120, tint=lambda V: np.where((vnoise(V, .09, 11) + .4 * vnoise(V, .03, 5) > .72)[:, None], land, sea))
                k.tube([(0, .152 * math.cos(a), .152 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 16)], .004, gold, 6), k.tube([(0, 0, -.16), (0, 0, -.14)], .004, gold, 6), k.tube([(0, 0, .16), (0, 0, .14)], .004, gold, 6)
            k.tube([(0, .02, .10), (0, .06, .115), (-.0, .14, .16)], .006, gold, 6)
        else:
            q = Mat("steel", "#a8813f", .35, wear=.35, dirt=.3)
            k.box((0, .02, .05), (.42, .38, .10), WALNUT, .004, grain=0), k.box((0, .04, .20), (.38, .30, .20), q, .008)
            k.loft([[(-.18, -.14, .11), (.18, -.14, .11), (.18, .02, .11), (-.18, .02, .11)], [(-.18, -.10, .20), (.18, -.10, .20), (.18, .02, .30), (-.18, .02, .30)]], q, sharp=20), k.box((0, .09, .36), (.34, .10, .14), q, .006), k.box((0, .038, .365), (.28, .004, .085), Mat("ceramic", "#0f1214", .1), .001)
            for i, t in enumerate(("4", "2", "0")):
                k.box((-.075 + i * .075, .034, .365), (.050, .003, .07), Mat("paint", "#efe9d8", .4, wear=0), .001), words(k, t, "ArchivoBlack", .05, "#1b1b1b", -.075 + i * .075, .0318, .365, detail=True)
            for r in range(3):
                for i in range(8):
                    x, z = (i - 3.5) * .04, .135 + r * .032
                    y = -.133 + (z - .11) * .44
                    k.tube([(x, y + .02, z), (x, y - .02, z + .006)], .002, CHROME, 4, detail=True), k.lathe(fillet([(0, -.003), (.0105, -.003), (.0105, .003), (0, .003)], .001), WHITE if r else Mat("plastic", "#a8281e", .3), 8, c=(x, y - .022, z + .008))
            k.tube([(.20, .05, .17), (.25, .05, .17), (.25, -.02, .23)], .006, CHROME, 6)


@kind("tool_board", 4, WIN, "window", scale=(1, 1), budget=7500, coarse=600)
def tool_board(k):
    """tools on a board with holes, on feet: 0 a joiner's, 1 a mechanic's, 2 a gardener's, 3 brushes and rollers"""
    m = k.each([PALE, Mat("plastic", "#c8432c", .5, wear=.03, dirt=.05), Mat("plastic", "#3f5a48", .5, wear=.03, dirt=.05), Mat("plastic", "#e9e6dc", .5, wear=.03, dirt=.05)])
    W, H = 1.1, 1.65
    k.box((0, 0, H / 2 + .12), (W, .02, H - .24), m, .003, (4, 1, 5))
    for s in (-1, 1):
        k.beam((s * W / 2, 0, 0), (s * W / 2, 0, H), .04, .035, OAK), k.beam((s * W / 2, -.22, .02), (s * W / 2, .22, .02), .05, .035, OAK)
    for i in range(11):
        for j in range(9):
            k.box((-.45 + i * .09, -.0104, .35 + j * .15), (.006, .0006, .006), Mat("rubber", "#0c0c0c", 1, wear=0), 0, detail=True)
    st, grip, red = CHROME, Mat("wood_finish", "#a8703c", .5, wear=.2), Mat("plastic", k.each(["#e0a92c", "#a8281e", "#d8622c", "#2a5f8f"]), .4, wear=.1)

    def handle(L, r=.013, mm=grip):
        k.lathe([(0, -L), (r * 1.1, -L), (r * 1.25, -L * .8), (r * .8, -L * .3), (r, 0), (0, 0)], mm, 10, sharp=60)

    def hammer():
        handle(.28), k.box((0, 0, .012), (.10, .026, .028), st, .004), k.beam((-.05, 0, .012), (-.09, -.0, -.012), .024, .010, st)

    def saw():
        with k.at(rx=90):
            k.prism([(-.06, 0), (.05, 0), (.022, -.42), (-.03, -.42)], -.001, .001, st, 0), k.prism(rrect(.13, .11, .03, 4, 0, .05), -.010, .010, grip, .004, holes=[rrect(.06, .045, .02, 4, 0, .05)])

    def wrench(L=.24):
        with k.at(rx=90):
            k.prism([(-.010, 0), (.010, 0), (.010, -L), (-.010, -L)], -.003, .003, st, .001), k.prism([(-.024, 0), (.024, 0), (.024, .035), (.010, .035), (.010, .014), (-.010, .014), (-.010, .035), (-.024, .035)], -.005, .005, st, .001)
            k.prism(np.array(circle(.020, 14))[:, :2] + (0, -L), -.005, .005, st, .001, holes=[np.array(circle(.011, 6))[:, :2] + (0, -L)])

    def pliers():
        for s in (-1, 1):
            k.tube([(s * .008, 0, .05), (s * .010, 0, .01), (-s * .010, 0, -.02)], .008, st, 7)
            k.tube(spline([(-s * .010, 0, -.02), (-s * .032, 0, -.08), (-s * .024, 0, -.17)], 4), .0085, red, 7)

    def driver():
        k.tube([(0, 0, 0), (0, 0, -.13)], .0035, st, 6), k.lathe(fillet([(0, 0), (.013, 0), (.015, .05), (.011, .09), (0, .092)], .003), red, 8)

    def spade():
        k.tube([(0, 0, 0), (0, 0, -.55)], .013, grip, 8)
        with k.at(0, 0, -.55, rx=90):
            k.prism([(-.075, 0), (.075, 0), (.075, -.14), (0, -.21), (-.075, -.14)], -.0015, .0015, Mat("paint", "#3f5a48", .4, .4, wear=.2), .0005)
        k.tube([(-.05, 0, .005), (.05, 0, .005)], .014, grip, 8)

    def shears():
        for s in (-1, 1):
            k.beam((0, 0, -.10), (s * .02, 0, .10), .022, .003, st, (0, 1, 0)), k.tube([(0, 0, -.10), (-s * .055, 0, -.22), (-s * .05, 0, -.30)], .010, red, 7)

    def can_():
        k.lathe(fillet([(0, -.20), (.075, -.20), (.065, 0), (.060, 0), (.070, -.19), (0, -.19)], .002), Mat("galv", "#a3a7a8", .4, wear=.2), 18, c=(0, -.08, 0)), k.tube([(.06, -.08, -.17), (.15, -.08, -.02), (.17, -.08, .0)], [.012, .008, .008], Mat("galv", "#a3a7a8", .4), 8), k.tube(spline([(-.06, -.08, -.01), (-.02, -.08, .07), (.05, -.08, .05), (.06, -.08, -.02)], 4), .005, Mat("galv", "#a3a7a8", .4), 6)

    def brush():
        k.box((0, 0, -.045), (.07, .018, .03), st, .002), k.box((0, 0, -.09), (.066, .016, .06), Mat("fleece", k.pick(["#1c1c1d", "#d9c39a"]), .95, wear=0, scale=.3), .003), k.lathe([(0, -.03), (.014, -.03), (.010, .03), (.012, .09), (0, .095)], k.pick([grip, red]), 9, sy=.6, sharp=60)

    def roller():
        with k.at(0, 0, 0, ry=90):
            k.lathe(fillet([(0, -.11), (.028, -.11), (.028, .11), (0, .11)], .006), Mat("fleece", "#e9e3d2", .95, wear=0, scale=.4), 16)
        k.tube([(.11, 0, 0), (.14, 0, 0), (.14, 0, -.10), (0, 0, -.12), (0, 0, -.16)], .0035, st, 6), k.lathe(fillet([(0, -.28), (.014, -.28), (.012, -.16), (0, -.16)], .003), red, 9)
    sets = k.each([[hammer, saw, driver, driver, hammer, pliers, saw, driver], [wrench, wrench, pliers, driver, wrench, wrench, pliers, hammer], [spade, shears, can_, spade, shears], [brush, roller, brush, brush, roller, brush]])
    step = k.each([.21, .18, .27, .22])
    for lv in range(k.each([3, 4, 2, 3])):
        for i in range(int((W - .1) / step)):
            if k.chance(.1):
                continue
            x = (i - (int((W - .1) / step) - 1) / 2) * step + (.03 if lv % 2 else 0)
            z = k.each([1.42 - lv * .42, 1.45 - lv * .32, 1.42 - lv * .62, 1.42 - lv * .40])
            with k.at(x, -.034, z, ry=k.u(-3, 3)):
                sets[(i + lv * 3) % len(sets)]()
            k.tube([(x, -.01, z + .02), (x, -.03, z + .02)], .002, st, 4, detail=True)


@kind("trophies", 3, WIN, "window", scale=(.97, 1.03), budget=5000, coarse=420)
def trophies(k):
    """cups on three steps"""
    m = k.each([WALNUT, Mat("fleece", "#23315a", .95, wear=0), Mat("fleece", "#7a1f26", .95, wear=0)])
    for i in range(3):
        k.box((0, -.18 + i * .18, .10 + i * .11), (1.0, .18, .20 + i * .22), m, .004, (3, 1, 1), grain=0)
        for j in range(5 - i % 2):
            x = (j - (4 - i % 2) / 2) * .20
            s = k.u(.7, 1.15) * (1 + .15 * i)
            q = k.pick([BRASS, CHROME, Mat("steel", "#a5673c", .3, wear=.1)])
            with k.at(x, -.18 + i * .18, .20 + i * .22, s_=s):
                k.box((0, 0, .02), (.07, .07, .04), k.pick([BLACK, WALNUT, WHITE]), .003), k.box((0, -.0355, .02), (.045, .001, .018), BRASS, 0, detail=True)
                k.lathe(fillet([(0, .04), (.026, .04), (.008, .055), (.007, .085), (.012, .09), (.030, .11), (.042, .15), (.046, .185), (.043, .185), (.036, .14), (0, .115)], .002), q, 18)
                for t in (-1, 1):
                    k.tube(spline([(t * .043, 0, .17), (t * .066, 0, .172), (t * .062, 0, .135), (t * .036, 0, .118)], 4), .003, q, 6)


@kind("basket_group", 5, WIN | {"market": 1}, "window", scale=(.95, 1.05), budget=6000, coarse=460)
def basket_group(k):
    """woven baskets, nested, piled and hanging over each other, one with rolls of cloth"""
    cs = k.each([["#a9814f", "#c9a877"], ["#8a6236", "#d9c39a"], ["#c9b48e", "#3a3532"], ["#b58a55", "#a8573a"], ["#d2bd92", "#5a6f78"]])
    for i, (x, y, r, h) in enumerate(((-.30, .05, .22, .30), (.25, .08, .26, .38), (-.02, -.22, .16, .20), (.42, -.20, .13, .16))):
        z = 0
        for s in range(1 if i == 1 else int(k.r.integers(1, 4))):
            q, r_ = Mat("wicker", cs[(i + s) % 2], .85, wear=.05, dirt=.1), r * (1 - .10 * s)
            band = lin(cs[(i + s + 1) % 2])
            with k.at(x, y, z, rz=k.u(0, 360)):
                k.lathe(fillet([(0, 0), (r_ * .78, 0), (r_ * .95, h * .4), (r_, h), (r_ + .008, h + .008), (r_ - .012, h + .010), (r_ * .93, h * .4), (r_ * .74, .02), (0, .02)], .006, 1), q, 22, sharp=60, tint=lambda V, q=q, band=band, h=h: np.where((np.abs(V[:, 2] - h * .72) < h * .1)[:, None], band, q.tint))
                for t in (-1, 1):
                    k.tube(spline([(t * r_, -.05, h), (t * r_ * 1.03, -.035, h + .07), (t * r_ * 1.03, .035, h + .07), (t * r_, .05, h)], 4), .008, q, 6)
            z += h * .42 if i % 2 == 0 else h
        if i == 1:
            for j in range(6):
                a = j * 1.05
                with k.at(x + .11 * math.cos(a), y + .11 * math.sin(a), .10, rx=k.u(-8, 8), ry=k.u(-8, 8)):
                    k.lathe(fillet([(0, 0), (.055, 0), (.055, .42), (0, .42)], .012), Mat("fleece", SOFT[(j + k.n * 2) % 12], .95, wear=0, scale=.6), 14)


@kind("luggage_stack", 4, WIN, "window", scale=(.97, 1.03), budget=6000, coarse=460)
def luggage_stack(k):
    """old trunks and cases on top of each other"""
    z = 0
    for i, (w, d, h) in enumerate(((.92, .50, .42), (.72, .44, .22), (.58, .38, .18), (.42, .30, .14))[: k.each([4, 3, 4, 3])]):
        c = k.pick(["#6a3f22", "#8a5a30", "#3a4a3c", "#a8885c", "#5a2420", "#2f3a4a"])
        m, e = Mat("leather", c, .55, wear=.45, dirt=.2), Mat("leather", "#3a2416" if i % 2 else "#c09a64", .5, wear=.4)
        with k.at(k.u(-.03, .03), k.u(-.02, .02), z, rz=k.u(-7, 7)):
            k.box((0, 0, h / 2), (w, d, h), m, .012, (4, 2, 2)), k.box((0, 0, h * .62), (w + .004, d + .004, .010), Mat("steel", "#8a7a52", .4, wear=.3), .001)
            for x in (-1, 1):
                for y in (-1, 1):
                    for q in (.03, h - .03):
                        k.box((x * (w / 2 - .024), y * (d / 2 - .024), q), (.056, .056, .056), e, .010)
                k.box((x * w * .27, 0, h / 2), (.032, d + .010, h + .010), e, .004), k.box((x * w * .27, -d / 2 - .010, h * .62), (.03, .012, .045), BRASS, .003)
            k.tube(spline([(-.06, -d / 2, h * .55), (-.05, -d / 2 - .035, h * .55), (.05, -d / 2 - .035, h * .55), (.06, -d / 2, h * .55)], 4), .008, e, 7), k.box((0, -d / 2 - .006, h * .62), (.05, .010, .05), BRASS, .002)
        z += h + .004


@kind("orchid_pots", 5, WIN, "window", scale=(.95, 1.05), budget=7500, coarse=520)
def orchid_pots(k):
    """orchids in pots on a bench"""
    m = k.each([OAK, WHITE, WALNUT, PALE, BLACK])
    k.box((0, 0, .46), (1.05, .34, .03), m, .004, (3, 1, 1), grain=0)
    for s in (-1, 1):
        k.box((s * .46, 0, .225), (.03, .30, .45), m, .004, grain=2)
    col = k.each([["#f1ede6", "#e6c23a"], ["#b8488c", "#6a1f4a"], ["#f0d9e0", "#c8487a"], ["#d8c23a", "#8a2f1c"], ["#7a4a9c", "#f0e6f0"]])
    for i in range(4):
        x = (i - 1.5) * .255 + k.u(-.02, .02)
        c = col[0] if i % 3 != 2 else "#f1ede6"
        q = Mat("leaf", c, .55, wear=0, dirt=0)
        with k.at(x, k.u(-.03, .03), .475):
            k.lathe(fillet([(0, 0), (.048, 0), (.062, .11), (.057, .11), (.050, .09), (0, .09)], .003), Mat("ceramic", k.each(["#e9e4d8", "#5a7f8a", "#2b2d30", "#c98d6a", "#e9e4d8"]), .25, wear=0), 18)
            for j in range(5):
                a = j * 2.5 + i
                k.tube([(0, 0, .09), (.06 * math.cos(a), .06 * math.sin(a), .14), (.15 * math.cos(a), .15 * math.sin(a), .10)], [.010, .026, .004], Mat("plastic", "#2f5a2c", .35, wear=0, dirt=.1), 7, flat=.18, sharp=100)
            for s in range(1 + (i + k.n) % 2):
                a, h = k.u(0, TAU), k.u(.38, .50)
                D = np.array([math.cos(a), math.sin(a) * .5, 0])
                P = spline([(0, 0, .09), D * .02 + (0, 0, h * .6), D * .06 + (0, 0, h), D * .17 + (0, 0, h + .05), D * .27 + (0, 0, h - .02)], 6)
                k.tube(P, .0028, Mat("plastic", "#5a6a34", .5, wear=0), 5)
                for j in range(6):
                    p = np.asarray(P[int(len(P) * (.52 + .09 * j)) - 1])
                    with k.at(*(p + (0, -.012, -.014)), rx=k.u(-20, 10), rz=k.u(-35, 35), s_=1 - .07 * j):
                        for t, w, L in ((90, .020, .032), (215, .019, .031), (325, .019, .031), (22, .033, .034), (158, .033, .034)):
                            b = math.radians(t)
                            e, n = np.array([math.cos(b), 0, math.sin(b)]), np.array([-math.sin(b), 0, math.cos(b)])
                            V = [e * .002, e * L * .5 + n * w * .5 + (0, -.004, 0), e * L + (0, .002, 0), e * L * .5 - n * w * .5 + (0, -.004, 0)]
                            k.add(V, [[0, 1, 2], [0, 2, 3]], Mat("canvas", c, .6, wear=0, dirt=0, cut=True), solid=False, sharp=180)
                        k.box((0, -.007, -.004), (.010, .012, .012), Mat("plastic", col[1], .5, wear=0), .003)


@kind("shop_counter", 6, WIN, "counter", scale=(1, 1), budget=7000, coarse=700)
def shop_counter(k):
    """the till: a counter with a screen, a card reader, bags, a plant, a bell. Its back stands to the wall of the shop."""
    m = k.each([OAK, Mat("plastic", "#e4e0d6", .5, wear=.03, dirt=.05), WALNUT, Mat("plastic", "#2f4a44", .5, wear=.03, dirt=.05), Mat("plywood", "#d2b483", .6, wear=.1), Mat("plastic", "#2a2c2f", .5, wear=.03, dirt=.05)])
    top = k.each([WHITE, OAK, Mat("concrete", "#b9b5ad", .4, wear=0), OAK, Mat("plastic", "#e9e6dc", .3), OAK])
    W, D, H = k.each([1.7, 1.5, 1.6, 1.4, 1.8, 1.5]), .55, .98
    k.box((0, 0, H / 2 - .01), (W, D, H - .02), m, .004, (4, 2, 3), grain=2 if k.n in (0, 4) else 0), k.box((0, -.02, H + .015), (W + .06, D + .06, .04), top, .005, (4, 1, 1), grain=0), k.box((0, 0, .04), (W + .01, D + .01, .08), BLACK, .002)
    if k.n in (0, 3, 5):
        n = 14 if k.n == 0 else 5
        for i in range(n):
            k.box(((i - (n - 1) / 2) * W / n, -D / 2 - .008, .52), (W / n * ((.55 if k.n == 0 else .82) if not k.lod else .98), .016, .80), m, .003, (1, 1, 2), grain=2)      # far away without gaps: the points of the front behind them are all in the dark, and the gaps would be black
    z = H + .035
    with k.at(k.u(-.2, .2), .02, z, rz=180 + k.u(-12, 12)):       # the screen looks at who works here
        k.box((0, 0, .012), (.18, .16, .024), WHITE, .006), k.beam((0, .02, .02), (0, .05, .16), .05, .012, WHITE)
        with k.at(0, .03, .19, rx=-22):
            k.box((0, 0, 0), (.30, .012, .21), WHITE if k.n % 2 else BLACK, .005), k.box((0, -.0065, 0), (.28, .001, .19), Mat("ceramic", "#a9c4d4", .1, wear=0, glow=True), 0)
    with k.at(.38, -.17, z, rz=k.u(-15, 15)):
        k.box((0, 0, .02), (.075, .15, .035), BLACK, .008), k.box((0, .03, .038), (.06, .05, .003), Mat("ceramic", "#8fb0a8", .1, wear=0, glow=True), .001)
    k.box((-W / 2 + .17, .10, z + .17), (.24, .09, .34), Mat("paper", ["#b8946a", "#efeadc", "#2b2d30"][k.n % 3], .85, wear=.05), .002, (2, 1, 3))
    with k.at(W / 2 - .18, .04, z):
        if k.n % 2:
            k.lathe(fillet([(0, 0), (.055, 0), (.07, .12), (.064, .12), (.058, .10), (0, .10)], .003), Mat("terracotta", "#a8623f", .9, wear=.1), 18)
            for i in range(11):
                a, L = i * 2.4, k.u(.10, .22)
                k.tube([(0, 0, .10), (L * .4 * math.cos(a), L * .4 * math.sin(a), .16 + L * .4), (L * math.cos(a), L * math.sin(a), .13 + L * .35)], [.004, .018, .002], Mat("plastic", k.pick(["#3f6a34", "#547f3c", "#2f5530"]), .5, wear=0, dirt=.1), 6, flat=.15, sharp=100)
        else:
            k.lathe(fillet([(0, 0), (.06, 0), (.06, .17), (0, .17)], .008), Mat("ceramic", "#c9d6d3", .08, wear=0), 18)
            for i in range(14):
                k.lathe([(0, 0), (.013, .005), (.010, .02), (0, .022)], Mat("plastic", OBJ[(i * 3 + k.n) % 15], .3, wear=0), 7, c=(.035 * math.cos(i * 2.4), .035 * math.sin(i * 2.4), .155 + .004 * (i % 4)))
    with k.at(.10, -.20, z):
        k.lathe(fillet([(0, 0), (.036, 0), (.036, .008), (0, .008)], .002), BLACK, 16), k.lathe(fillet([(.032, .008), (.026, .028), (.004, .038), (.004, .044), (0, .046)], .003), BRASS, 18)
    tag(k, *k.each([("back in", "5 min"), ("we fix", "zippers"), ("no cash", "thanks!"), ("ask us", "anything"), ("gift", "cards here"), ("students", "10% off")]), -.12, -.27, z + .055, .13)


@kind("window_paper", 8, WIN, "window", scale=(1, 1), budget=3500, coarse=260)
def window_paper(k):
    """what covers the panes of an empty shop, 1.5 m wide: 0, 1 brown paper, 2 newspapers, 3 white paper with OPENING SOON, 4 brown paper with a hole to look through, 5 FOR LEASE, 6 plastic sheet, 7 whitewash wiped on in curls"""
    W, H = 1.5, k.each([2.1, 1.9, 2.0, 2.1, 2.1, 0, 2.2, 0])
    if H:
        m = {0: Mat("paper", "#b08a5a", .85, wear=0, dirt=.1), 1: Mat("paper", "#a5804f", .85, wear=0, dirt=.15), 2: None, 3: Mat("paper", "#e9e4d8", .85, wear=0, dirt=.1), 4: Mat("paper", "#b8925f", .85, wear=0, dirt=.1), 6: Mat("film", "#cfd6d8", .3, wear=0, dirt=.2)}[k.n]
        n = 2 if k.n != 2 else 0
        for i in range(n):
            w = W / n + .03
            x = (i - (n - 1) / 2) * W / n
            z1 = H - k.u(0, .06)
            hole = (lambda u, v: np.hypot((u - .4) * .78, (v - .68) * 2.05) > .085) if k.n == 4 and i == 1 else None
            s = k.u(0, 99)
            k.grid(lambda u, v, x=x, w=w, z1=z1, s=s, i=i: (x + (u - .5) * w, -.004 * i + .006 * np.sin(u * 7 + s) * np.sin(v * 5 + s) + .012 * np.exp(-((v - .02) / .05) ** 2) * (np.sin(u * 9 + s) + 1), .05 + v * (z1 - .05)), 10 if k.n != 4 else 16, 14 if k.n != 4 else 40, m, thick=.0008, keep=hole)
            for u in (.08, .5, .92):
                with k.at(x + (u - .5) * w, -.012 - .004 * i, z1 - .01, ry=k.u(-12, 12)):
                    k.box((0, 0, 0), (.09, .001, .05), Mat("paper", "#7a9ab8" if k.n % 2 else "#d8cfa8", .7, wear=0), 0)
        if k.n == 2:
            for i in range(4):
                for j in range(4):
                    x, z = (i - 1.5) * .39 + k.u(-.02, .02), .28 + j * .53 + k.u(-.02, .02)
                    with k.at(x, -.0016 * ((i + j) % 3), z, ry=k.u(-3, 3) + (90 if (i * 3 + j) % 5 == 0 else 0)):
                        k.box((0, 0, 0), (.42, .0008, .58), Mat("paper", "#cfc9b8", .9, wear=0, dirt=.15), 0), k.box((0, -.0008, .235), (.36, .0005, .045), Mat("paint", "#3a3a3a", .9, wear=0), 0, detail=True)
                        for q in range(5 if k.lod else 0):      # from across the street a column of print is a grey patch
                            a, b, c, d = (-.18, .18, .2125, .2575) if q == 4 else ((q - 1.5) * .092 - .04, (q - 1.5) * .092 + .04, -.22, .196)
                            k.add([(a, -.0012, c), (b, -.0012, c), (b, -.0012, d), (a, -.0012, d)], [[0, 1, 2, 3]], Mat("paint", "#3a3a3a" if q == 4 else "#a39e92", .9, wear=0), solid=False)
                            k.parts[-1]["text"] = .1
                        for c in range(4):
                            for r in range(9):
                                if (c + r * 2 + i + j) % 7:
                                    k.box(((c - 1.5) * .092, -.0008, .18 - r * .048), (.080, .0005, .032), Mat("paint", "#8a867c" if (c + r) % 3 else "#77736a", .9, wear=0), 0, detail=True)
        if k.n == 3:
            words(k, "OPENING", "ArchivoBlack", .20, "#1b1c1e", 0, -.018, 1.52, 1.15), words(k, "SOON", "ArchivoBlack", .20, "#a8281e", 0, -.018, 1.26, .72), words(k, "good things take a while", "CaveatBrush", .085, "#1b1c1e", 0, -.018, 1.06, 1.0)
        if k.n == 0:
            words(k, "WE HAVE MOVED", "PermanentMarker", .10, "#1b1c1e", .1, -.016, 1.5, .95), words(k, "thank you for 31 years", "CaveatBrush", .08, "#1b1c1e", .1, -.016, 1.34, .85)
    elif k.n == 5:
        with k.at(0, 0, 1.35):
            k.box((0, 0, 0), (1.0, .006, .70), Mat("plastic", "#efeee8", .4, wear=.05), .002), k.box((0, -.0036, .20), (1.0, .001, .30), Mat("paint", "#a8281e", .4, wear=0), 0), words(k, "FOR LEASE", "ArchivoBlack", .15, "#f3efe4", 0, -.0045, .20, .86), words(k, "RETAIL  1,850 SQ FT", "ArchivoBlack", .06, "#1b1c1e", 0, -.004, -.02, .8), words(k, "TERN & HARLOW PROPERTIES", "ArchivoBlack", .04, "#1b1c1e", 0, -.004, -.14, .72), words(k, "415 555 0148", "ArchivoBlack", .085, "#a8281e", 0, -.004, -.25, .7)
        for s in (-1, 1):
            k.tube([(s * .45, 0, 1.70), (s * .45, 0, 2.15)], .002, BLACK, 4), k.box((s * .45, 0, .008), (.04, .04, .016), BLACK, .002)
    else:
        w = Mat("paper", "#e4e4de", .9, wear=0, dirt=0)
        n = 0
        for i in range(6):
            for j in range(9):
                x, z, r = (i - 2.5) * .25 + k.u(-.05, .05), .24 + j * .215 + k.u(-.05, .05), k.u(.13, .18)
                turns, a0, sy, s, n = k.u(7, 12), k.u(0, TAU), k.u(.8, 1.1), k.u(0, 99), n + 1

                def curl(u, v):
                    a = u * turns
                    q = r * (.30 + .62 * u) + (v - .5) * (.060 + .018 * np.sin(a * 3 + s)) * np.minimum(1, 5 * (1 - u) + .15)
                    return x + q * np.cos(a + a0), -.0004 * (n % 11) - .0002 * v, z + q * sy * np.sin(a + a0)
                k.grid(curl, 26 if not k.lod else 7, 1, w)


@kind("eyewear_stand", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=620)
def eyewear_stand(k):
    """glasses: 0 on a white wall of small shelves, 1 on heads of wood, 2 on three steps, 3 on a turning column"""
    cols = "#1b1b1c #6a3f22 #a8783c #2f4a6a #7a1f26 #c9a24a #4a5a48 #d9d2c4".split()

    def glasses(i):
        c = cols[(i * 3 + k.n) % 8]
        m = Mat("plastic" if i % 3 else "steel", c, .2, wear=0, dirt=.05)
        g = Mat("ceramic", "#22282c" if (i + k.n) % 3 == 0 else "#c3ced0", .05, wear=0, dirt=.02)
        w, h = ((.024, .019), (.022, .022), (.027, .017))[i % 3]
        for t in (-1, 1):
            R = [(t * .034 + w * np.sign(math.cos(a)) * abs(math.cos(a)) ** (.6 if i % 3 != 1 else 1), 0, h * math.sin(a)) for a in np.linspace(0, TAU, 14, endpoint=False)]
            k.tube(R, .0021 if i % 3 else .0012, m, 5, closed=True, simplify=False), k.add(R, [list(range(14))], g, solid=False), k.tube([(t * .060, 0, .008), (t * .068, .012, .008), (t * .069, .10, .006), (t * .066, .135, -.018)], .0018, m, 4)
        k.tube([(-.012, 0, .006), (0, -.002, .010), (.012, 0, .006)], .0018, m, 4)
    paint = Mat("plastic", "#efece4", .4, wear=.03, dirt=.05)
    if k.n == 0:
        frame(k, paint, 1.05, 1.65, .20, [.45 + i * .16 for i in range(7)])
        for r in range(7):
            for i in range(5):
                with k.at((i - 2) * .19, -.03, .475 + r * .16):
                    glasses(r * 5 + i)
        k.box((0, -.085, .24), (1.0, .02, .36), Mat("plastic", "#dcd8ce", .4, wear=.03, dirt=.05), .003)
    elif k.n == 1:
        k.box((0, 0, .40), (1.0, .36, .80), paint, .004, (2, 1, 2))
        for i in range(4):
            with k.at((i - 1.5) * .24, 0, .80, rz=k.u(-14, 14)):
                m = OAK if i % 2 else PALE
                k.lathe(fillet([(0, 0), (.055, 0), (.050, .012), (.032, .03), (.030, .09), (0, .09)], .004), m, 18)
                t = np.linspace(-1.2, math.pi / 2, 9)
                k.lathe([(0, .07)] + [(.076 * math.cos(a), .19 + .115 * math.sin(a)) for a in t[:-1]] + [(0, .305)], m, 20, sharp=120, sy=1.12)
                with k.at(0, -.092, .205):
                    glasses(i)
    elif k.n == 2:
        for i in range(3):
            k.box((0, -.15 + i * .15, .30 + i * .09), (.95, .15, .60 + i * .18), OAK if i == 1 else paint, .004, (3, 1, 2), grain=0)
            for j in range(4):
                with k.at((j - 1.5) * .22 + (.05 if i % 2 else 0), -.17 + i * .15, .625 + i * .18, rz=k.u(-8, 8)):
                    glasses(i * 4 + j)
        tag(k, "2 pairs", "$129", 0, -.228, .5, .22)
    else:
        k.lathe(fillet([(0, 0), (.19, 0), (.19, .03), (.03, .045), (.03, .30), (0, .30)], .004), BLACK, 26), k.box((0, 0, 1.0), (.20, .20, 1.40), paint, .006, (1, 1, 4))
        for s in range(4):
            with k.at(rz=90 * s):
                for i in range(7):
                    with k.at(0, -.112, .42 + i * .185):
                        glasses(i + s * 2)


@kind("device_table", 4, WIN, "window", scale=(1, 1), budget=5000, coarse=420)
def device_table(k):
    """what a repair shop shows: telephones on stands, tablets, cases on hooks"""
    k.box((0, 0, .42), (1.0, .42, .84), Mat("plastic", k.each(["#eceae4", "#26282b", "#2f6f9a", "#e9e4d8"]), .45, wear=.03, dirt=.05), .004, (2, 1, 2)), k.box((0, 0, .85), (1.04, .46, .02), Mat("ceramic", "#e4e8e8", .1, wear=0), .002)
    glass = lambda c: Mat("ceramic", c, .05, wear=0, dirt=.03, glow=True)  # noqa: E731
    for i in range(5):
        w, h = ((.074, .152), (.070, .144), (.165, .235))[0 if i % 4 else 2 * ((i + k.n) % 2)]
        with k.at((i - 2) * .20, .02 + .03 * (i % 2), .86, rz=k.u(-8, 8)):
            k.beam((0, .04, 0), (0, .012, h * .5), .03, .003, CHROME, (0, 1, 0)), k.box((0, .025, .003), (.05, .07, .005), CHROME, .001)
            with k.at(0, 0, h / 2 + .012, rx=-16):
                k.box((0, 0, 0), (w, .008, h), Mat("plastic", k.pick(["#1a1b1d", "#d9d9d6", "#a8283a", "#3a5a7a"]), .2, wear=0), .003), k.box((0, -.0046, 0), (w * .93, .0006, h * .95), glass(k.pick(["#2a4a6a", "#6a3a5a", "#1f5a4a", "#7a5a2a"])), 0)
                for j in range(12):
                    if h < .2 and i % 2:
                        k.box(((j % 4 - 1.5) * w * .21, -.0052, h * .30 - (j // 4) * h * .13), (w * .13, .0004, w * .13), Mat("plastic", OBJ[(j * 5 + i) % 15], .4, wear=0), 0, detail=True)
    for r in range(3):
        for i in range(8):
            with k.at((i - 3.5) * .115, .19, 1.62 - r * .20):
                k.box((0, 0, 0), (.078, .010, .155), Mat("plastic", OBJ[(i * 4 + r * 3 + k.n) % 15], .35, wear=0), .004), k.tube([(0, .02, .09), (0, -.03, .09)], .002, CHROME, 4, detail=True)
    k.box((0, .215, 1.38), (1.0, .012, 1.05), Mat("plastic", "#f0eee8", .5, wear=.03, dirt=.05), .002)
    words(k, k.each(["CRACKED? WE FIX IT", "SCREENS WHILE YOU WAIT", "BATTERY  20 MIN", "UNLOCK - REPAIR - CASES"]), "ArchivoBlack", .055, k.each(["#c8322c", "#2f6f9a", "#1f5a4a", "#1b1b1c"]), 0, .208, 1.80, .9)


@kind("pet_goods", 4, WIN, "window", scale=(1, 1), budget=8000, coarse=560)
def pet_goods(k):
    """0, 2 beds, 1, 3 a tree for cats; sacks of food, bowls"""
    if k.n in (0, 2):
        for i, (x, y, z, r) in enumerate(((-.18, .05, 0, .33), (.34, -.12, 0, .24), (-.12, .03, .17, .27))):
            q = Mat("fleece", k.pick(SOFT), .95, wear=0, dirt=.08, scale=.7)
            with k.warp(lump(.012, .12, i)):
                k.tube([(x + r * math.cos(a), y + r * .82 * math.sin(a), z + .085) for a in np.linspace(0, TAU, 22, endpoint=False)], .078 - .01 * (i > 0), q, 10, closed=True, simplify=False, sharp=120)
                k.pillow((x, y, z + .05), (r * 1.7, r * 1.4, .09), Mat("fleece", k.pick(["#efe8da", "#d9cbb0"]), .95, wear=0, scale=.6), .04, (8, 7, 2), .2)
    else:
        m = Mat("wood_finish", "#a8783c", .6, wear=.1)
        carpet, cord = Mat("fleece", k.each(["#b8a88a", "#b8a88a", "#8a8d8f", "#8a8d8f"]), .97, wear=0, dirt=.08), Mat("coir", "#b89a68", .95, wear=0)
        k.box((-.12, .02, .02), (.62, .46, .04), carpet, .01)
        for x, y, h in ((-.32, .12, 1.25), (.08, .10, .85), (-.10, -.10, .48)):
            k.lathe([(.045, .04), (.045, h), (0, h)], m, 14, c=(x, y, 0))
            for j in range(12) if not k.lod else ():      # the posts are wound with cord
                k.tube([(x + .049 * math.cos(a), y + .049 * math.sin(a), .06 + j * .03) for a in np.linspace(0, TAU, 9, endpoint=False)], .012, cord, 4, closed=True, simplify=False)
            k.box((x, y, h + .015), (.32, .28, .03), carpet, .012), k.tube([(x + a, y + b, h + .045) for a, b in np.array(rrect(.30, .26, .10, 3))[:, :2]], .022, carpet, 6, closed=True, simplify=False)
    for i, h in enumerate((.52, .40)):
        c = OBJ[(i * 8 + k.n * 3) % 15]
        with k.at(.36 + .04 * i, .20 - .30 * i, 0, rz=k.u(-14, 14)):
            k.pillow((0, 0, h / 2), (.30, .13, h), Mat("plastic", c, .4, wear=.05, dirt=.05), .04, (6, 3, 8), .15), k.box((0, -.071, h * .58), (.19, .004, .15), Mat("paper", "#f1ece0", .6, wear=0), .001), words(k, k.pick(["WAG", "GOOD DOG", "MRROW", "KIBBLE"]), "ArchivoBlack", .038, c, 0, -.0735, h * .60, .16)
    for i in range(3):
        k.lathe(fillet([(0, .012), (.055, .012), (.068, .045), (.078, .045), (.092, 0), (.088, 0), (0, .002)], .003), k.pick([CHROME, Mat("ceramic", k.pick(OBJ), .2, wear=0)]), 20, c=(-.42 + i * .20, -.36, 0))


@kind("donut_trays", 4, WIN, "food", scale=(1, 1), budget=8000, coarse=620)
def donut_trays(k):
    """0 rings with glaze on slanted trays, 1 small cakes on a stand of three floors, 2 pies with a lattice, 3 mooncakes in wooden trays"""
    if k.n in (0, 3):
        leg = CHROME if k.n == 0 else OAK
        for i in range(3):
            with k.at(0, -.22 + i * .20, .42 + i * .17, rx=-12):
                k.box((0, 0, 0), (1.05, .24, .016), CHROME if k.n == 0 else Mat("wood", "#c9a866", .7, wear=.05), .003, (3, 1, 1), grain=0)
                for j in range(9):
                    c = ["#7a3f1c", "#e9a9b4", "#f0e4cc", "#4a2414"][(i + j // 3) % 4]
                    for v in (-.055, .055):
                        with k.at((j - 4) * .113, v, .010, rz=k.u(0, 360)):
                            if k.n == 0:
                                a = np.linspace(0, TAU, 13)[:-1]
                                k.tube([(.030 * math.cos(t), .030 * math.sin(t), .018) for t in a], .019, Mat("foam", "#b8783a", .7, wear=0, scale=.4), 6, closed=True, simplify=False, sharp=120), k.tube([(.030 * math.cos(t), .030 * math.sin(t), .0225) for t in a[::2]], .0175, Mat("ceramic", c, .2, wear=0, dirt=.02), 6, closed=True, simplify=False, sharp=120)
                            else:
                                k.lathe(fillet([(0, 0), (.042, 0), (.044, .022), (.036, .030), (.026, .027), (0, .029)], .003), Mat("foam", ["#b8702c", "#e6d2a2", "#8a4a20"][(i + j // 3) % 3], .6, wear=0, scale=.4), 13)
        for s in (-1, 1):
            k.beam((s * .5, -.26, 0), (s * .5, -.26, .42), .03, .03, leg), k.beam((s * .5, .22, 0), (s * .5, .22, .78), .03, .03, leg), k.beam((s * .5, -.26, .38), (s * .5, .22, .75), .03, .02, leg, (1, 0, 0))
        tag(k, *(("a dozen", "$26") if k.n == 0 else ("lotus seed", "2 for $7")), -.25, -.345, .47, .13)
        return
    k.box((0, 0, .35), (1.0, .46, .70), Mat("plastic", "#d9c9b0" if k.n == 1 else "#7a2f2a", .5, wear=.03, dirt=.05), .004, (2, 1, 2)), k.box((0, 0, .715), (1.06, .52, .03), WHITE, .004)
    if k.n == 1:
        for x in (-.27, .27):
            for q, (r, z) in enumerate(((.19, .75), (.145, .92), (.10, 1.09))):
                k.lathe(fillet([(0, z), (r, z), (r + .006, z + .010), (0, z + .006)], .002), WHITE, 26, c=(x, 0, 0)), k.lathe([(.008, z), (.006, z + .17)], BRASS, 8, c=(x, 0, 0))
                n = (9, 6, 4)[q]
                for j in range(n):
                    a = j / n * TAU + q
                    with k.at(x + (r - .042) * math.cos(a), (r - .042) * math.sin(a), z + .009):
                        k.lathe([(0, 0), (.020, 0), (.027, .026), (0, .028)], Mat("paper", ["#e6dcc6", "#c8a070"][j % 2], .8, wear=0), 10), k.lathe([(.028, .025), (.030, .034), (.020, .046), (.009, .057), (0, .062)], Mat("foam", ["#e9b8c0", "#f0e6d2", "#5a3018", "#c9d6b0"][(j + q) % 4], .6, wear=0, scale=.3), 10, sharp=90)
    else:
        for i, x in enumerate((-.32, .02, .34)):
            z = .73 + (.10 if i == 1 else 0)
            if i == 1:
                k.lathe(fillet([(0, .73), (.07, .73), (.016, .745), (.016, .82), (.14, .826), (.14, .832), (0, .832)], .002), WHITE, 24, c=(x, 0, 0))
            cr = Mat("foam", "#c98f4e", .75, wear=0, scale=.4)
            k.lathe(fillet([(0, 0), (.095, 0), (.13, .035), (.138, .042), (.122, .044), (.115, .036), (0, .038)], .004), cr, 26, c=(x, 0, z)), k.lathe([(.118, .0375), (0, .040)], Mat("ceramic", ["#8a1f22", "#5a3a6a", "#c98a2a"][i], .2, wear=0), 24, c=(x, 0, z))
            for d in (0, 1):
                for j in range(5):
                    o = (j - 2) * .044
                    l = math.sqrt(max(.118 ** 2 - o ** 2, 0))
                    a, b = ((-l, o), (l, o)) if d else ((o, -l), (o, l))
                    k.beam((x + a[0], a[1], z + .042 + d * .003), (x + b[0], b[1], z + .042 + d * .003), .018, .005, cr, (0, 0, 1), .002)


@kind("magazine_rack", 4, WIN | {"sidewalk_shop": 1}, "shelf", scale=(1, 1), budget=5500, coarse=520)
def magazine_rack(k):
    """papers and magazines, invented ones"""
    m = k.each([Mat("plastic", "#26282b", .45, .2, wear=.03, dirt=.05), OAK, CHROME, Mat("plastic", "#8a1f1c", .45, wear=.03, dirt=.05)])
    W, rows = 1.0, k.each([5, 4, 5, 4])
    for s in (-1, 1):
        k.beam((s * W / 2, -.16, 0), (s * W / 2, -.16, .30), .03, .03, m), k.beam((s * W / 2, .16, 0), (s * W / 2, .16, 1.60), .03, .03, m), k.beam((s * W / 2, -.17, .28), (s * W / 2, .15, 1.56), .03, .02, m, (1, 0, 0)), k.box((s * W / 2, 0, .015), (.04, .40, .03), m, .003)
    for r in range(rows):
        t = (r + .1) / rows
        z, y, n = .30 + t * 1.22, -.165 + t * .32, 5 if r % 2 else 4
        k.box((0, y - .012, z), (W, .045, .012), m, .002, (3, 1, 1), grain=0), k.box((0, y - .034, z + .025), (W, .005, .05), m, .001, (3, 1, 1), grain=0)
        for i in range(n):
            c = OBJ[(i * 7 + r * 4 + k.n * 3) % 15]
            with k.at((i - (n - 1) / 2) * (W - .04) / n, y - .006, z + .010, rx=-14):
                for q in range(2 if k.n != 2 else 1):
                    k.box((q * .006, .006 * q, .13), (.195, .005, .255), Mat("paper", c, .3, wear=.05, dirt=.03), 0)
                k.decal(f"cover_{(i * 5 + r * 3 + k.n * 7) % 12}", (0, -.0028, .13), (0, -1, 0), w=.194, h=.254, flat=True, rough=.28, wear=0, dirt=0, off=.0004)


@kind("gown", 4, WIN, "window", scale=(.98, 1.02), budget=7000, coarse=560)
def gown(k):
    """long dresses on forms: 0 a white one with a wide skirt, 1 a white narrow one, 2 red, 3 dark blue with a train"""
    from recipes_window import figure, torso
    c = k.each(["#f1ece2", "#ece5d8", "#a5242c", "#22304f"])
    q = Mat("canvas", c, .55 if k.n != 1 else .4, wear=0, dirt=.02, scale=.4, cut=False)
    z0 = .84
    torso(k, Mat("canvas", "#d9cfba", .8, wear=0, cut=False), z0, slim=.86)
    k.lathe(fillet([(.052, z0 + .70), (.055, z0 + .715), (.012, z0 + .73), (.016, z0 + .75), (0, z0 + .765)], .003), OAK, 16)
    Z, W, D, Y = figure(1.0)
    n = 40
    a = np.linspace(0, TAU, n, endpoint=False)
    f, wide, back = k.each([12, 9, 10, 11]), k.each([.46, .24, .36, .34]), k.each([.06, .02, .05, .22])
    rings = []
    for z in np.linspace(.015, z0 + .24, 12):
        t = np.clip((z0 + .24 - z) / (z0 + .22), 0, 1)
        g = t ** (1.15 if k.n != 1 else 2.2)
        w, d = .137 + (wide - .137) * g, .092 + (wide * .92 - .092) * g
        if z > z0:      # round the hips
            w, d = max(w, np.interp(z - z0, Z, W) + .010), max(d, np.interp(z - z0, Z, D) + .012)
        fold = 1 + .085 * g * np.sin(f * a + 1.7 * np.sin(2 * a + k.n)) + .03 * g * np.sin(2.3 * f * a)
        rings.append(np.column_stack([w * np.cos(a) * fold, d * np.sin(a) * fold + back * g ** 3 * np.clip(np.sin(a), 0, 1) * 2, np.full(n, z)]))
    k.loft(rings, q, caps=(False, False), sharp=90)
    top = []
    for z in np.linspace(z0 + .22, z0 + (.50 if k.n != 3 else .56), 7):
        w, d, y = (np.interp(z - z0, Z, v) for v in (W, D, Y))
        top.append(np.column_stack([(w + .006) * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .9, y + (d + .006) * np.sin(a), z + (.018 * np.abs(np.cos(a)) if z > z0 + .48 else 0) + np.zeros(n)]))
    k.loft(top, q, caps=(False, False), sharp=90), k.loft([r * [1.02, 1.03, 1] + [0, 0, d] for r, d in ((top[0], -.01), (top[1], .0))], q.but(tint=lin(c) * .82), caps=(False, False), sharp=90)
    if k.n in (0, 3):
        for s in (-1, 1):
            k.tube(spline([(s * .10, -.085, z0 + .50), (s * .125, -.02, z0 + .60), (s * .10, .06, z0 + .53)], 5), .009, q, 6)


@kind("sock_rack", 3, WIN, "window", scale=(1, 1), budget=6500, coarse=500)
def sock_rack(k):
    """socks in pairs on a wall of pegs: striped and plain"""
    k.box((0, .10, .80), (1.05, .02, 1.60), k.each([PALE, Mat("plastic", "#e9e4d8", .5, wear=.03, dirt=.05), OAK]), .003, (3, 1, 4)), k.box((0, .02, .02), (1.05, .34, .04), OAK, .004, grain=0)
    P = [(-.030, 0), (.030, 0), (.030, -.165), (.040, -.195), (.092, -.215), (.098, -.245), (.080, -.262), (.0, -.262), (-.026, -.235), (-.030, -.19)]
    for r in range(4):
        for i in range(6):
            x = (i - 2.5) * .165 - .02
            c, d = (Mat("fleece", s, .95, wear=0, dirt=.03, scale=.5) for s in (SOFT[(i * 5 + r * 3 + k.n) % 12], SOFT[(i * 3 + r * 7 + 4) % 12]))
            with k.at(x, .075, 1.50 - r * .36, rx=90):
                for s in range(2):
                    k.prism(P, s * .010, s * .010 + .008, c, .002)
                k.prism([(-.031, -.004), (.031, -.004), (.031, -.028), (-.031, -.028)], .0, .0188, d, 0), k.prism([(.052, -.200), (.094, -.217), (.099, -.245), (.080, -.263), (.058, -.263)], 0, .0188, d, 0)
                for j in range(5) if (i + r + k.n) % 3 == 0 else ():
                    k.prism([(-.0305, -.045 - j * .024), (.0305, -.045 - j * .024), (.0305, -.055 - j * .024), (-.0305, -.055 - j * .024)], 0, .0186, d, 0, detail=True)
            k.tube([(x, .09, 1.505 - r * .36), (x, .03, 1.51 - r * .36)], .003, CHROME, 5, detail=True)
