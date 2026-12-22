"""More of what stands in gardens, on lawns and before doors: mushrooms after rain, painted stones, scrapers for boots, glass balls, spinners, sprinklers, bonsai, a telescope for everybody who passes."""
import math

import numpy as np
from itemkit import Mat, fillet, kind, lin, spline, vnoise
from recipes_flora import GREEN, LEAF, PETAL, TAU, blooms, fol, trunk, unit

IRON = Mat("paint", "#23262a", .5, .5, wear=.45, dirt=.4)
STEEL = Mat("steel", "#a9adaf", .32, .9, wear=.3, dirt=.3)
BLACK = Mat("plastic", "#1d1e20", .6, wear=.3, dirt=.45)
HOSE = Mat("rubber", "#3f7a48", .55, wear=.3, dirt=.45)
FLAKE = lambda t: np.interp(t, [0, 1], [1.0, .5])  # noqa: E731


def egg(k, c, r, tint, mat, nu=20, nv=12, rough=.0, sd=0, rz=0.0, low=-.6):
    """a stone or a fruit: an ellipsoid with radii r, a little uneven, coloured point by point by tint(unit vector); its foot is flattened at low"""
    if k.lod:
        nu, nv = max(min(8, nu - 2), nu // 2), max(min(5, nv - 2), nv // 2)
    a, e = np.arange(nu) / nu * TAU, np.linspace(-math.pi / 2, math.pi / 2, nv + 1)[1:-1]
    D = np.concatenate([[[0, 0, -1.0]], np.stack([np.cos(e)[:, None] * np.cos(a), np.cos(e)[:, None] * np.sin(a), np.repeat(np.sin(e)[:, None], nu, 1)], -1).reshape(-1, 3), [[0, 0, 1.0]]])
    P = D * (1 + rough * (vnoise(D + 7.7 * sd, .9, sd) - .5))[:, None]
    P[:, 2] = np.maximum(P[:, 2], low)
    P = P * np.asarray(r)
    q, s = math.cos(rz), math.sin(rz)
    P = np.column_stack([P[:, 0] * q - P[:, 1] * s, P[:, 0] * s + P[:, 1] * q, P[:, 2]]) + np.asarray(c)
    m, n = nv - 1, len(P) - 1
    F = [[0, 1 + (i + 1) % nu, 1 + i] for i in range(nu)] + [[n, 1 + (m - 1) * nu + i, 1 + (m - 1) * nu + (i + 1) % nu] for i in range(nu)]
    F += [[1 + j * nu + i, 1 + j * nu + (i + 1) % nu, 1 + (j + 1) * nu + (i + 1) % nu, 1 + (j + 1) * nu + i] for j in range(m - 1) for i in range(nu)]
    T = np.array([lin(t) if isinstance(t, str) else t for t in ([tint] * len(D))], float) if not callable(tint) else np.asarray(tint(D), float)
    k.add(P, F, mat, sharp=80, tint=T)


@kind("mushrooms", 8, {"front_yard": .5, "yard": 1, "tree_bed": .35, "park": .5}, "nature", scale=(.8, 1.25), budget=7600, coarse=500)
def mushrooms(k):
    """after the first rain: fly agaric, shaggy manes, a ring of small brown ones, chanterelles, ink caps in a tuft, puffballs, a porcini, honey fungus on a root"""
    g, n = np.random.default_rng((k.seed, 3)), k.n
    pale, flesh = Mat("ceramic", "#ddd2bf", .7, wear=0, dirt=.35, var=.08), lambda c, r=.5: Mat("ceramic", c, r, wear=0, dirt=.2, var=.12)  # noqa: E731

    def one(x, y, h, r, R, cap, stem=pale, dome=.55, lip=.12, funnel=False, bell=0.0, spots=0, tilt=9):
        with k.at(x, y, 0, rx=g.normal(0, tilt), ry=g.normal(0, tilt), rz=g.uniform(0, 360)):
            k.lathe([(0, -.02), (r * 1.35, -.015), (r * 1.25, h * .15), (r, h * .5), (r * .9, h)], stem, 10, sharp=95)
            if funnel:                                                                    # a chanterelle: one trumpet with a wavy brim
                f = lambda u, v: np.column_stack([(r + (R - r) * v ** 1.8) * (1 + .16 * v * np.sin(u * TAU * 3 + x * 90)) * np.cos(u * TAU), (r + (R - r) * v ** 1.8) * (1 + .16 * v * np.sin(u * TAU * 3 + x * 90)) * np.sin(u * TAU), h * (.5 + .55 * v) + .10 * R * v * np.sin(u * TAU * 4 + y * 70)])  # noqa: E731
                k.grid(f, 18, 5, cap, thick=.003, closed_u=True, solid=True)
                return
            if bell:
                prof = [(r * .9, h * (1 - bell)), (R, h * (1 - bell)), (R * 1.02, h * (1 - bell * .75)), (R * .92, h * (1 - bell * .35)), (R * .62, h), (R * .25, h + R * .28), (0, h + R * .32)]
            else:
                t = np.linspace(0, math.pi / 2, 7)
                prof = [(r * .9, h - .1 * R), (R * .93, h - lip * R), (R, h - lip * R * .4)] + [(R * math.cos(a), h + R * dome * math.sin(a)) for a in t[1:]]
            k.lathe(prof, cap, 22, sharp=95)
            if not bell:                                                                  # gills, darker towards the stem
                k.lathe([(r * .9, h - .1 * R + .001), (R * .90, h - lip * R - .0012)], stem.but(tint=stem.tint * .8), 18, detail=True)
            for i in range(spots):
                a, e = g.uniform(0, TAU), math.asin(min(1, .25 + .72 * math.sqrt((i + .5) / spots)))
                d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e) * dome])
                k.pillow(d * R * 1.0 + [0, 0, h], (.012 * R / .05, .012 * R / .05, .006 * R / .05), Mat("fleece", "#f1eadc", .9, wear=0, dirt=.1, scale=.4), .003, (2, 2, 2), detail=True)
    spread = lambda m, R: [(R * math.sqrt((i + .5) / m) * math.cos(i * 2.4 + 1), R * math.sqrt((i + .5) / m) * math.sin(i * 2.4 + 1)) for i in range(m)]  # noqa: E731
    if n == 0:
        for i, (x, y) in enumerate(spread(5, .19)):
            s = (1.0, .75, .5, .9, .35)[i]
            one(x, y, .125 * s, .011 * s + .002, .062 * s, flesh("#c0281c", .32), dome=(.42, .6, .95, .35, 1.0)[i], spots=int(13 * s) + 3)
    elif n == 1:
        for i, (x, y) in enumerate(spread(6, .14)):
            s = g.uniform(.65, 1.15)
            one(x, y, .17 * s, .010, .024 * s + .004, Mat("fleece", "#ddd2bd", .9, wear=0, dirt=.3, scale=.35), bell=.68 if i % 3 else .42, tilt=5)
    elif n == 2:                                                                          # part of a fairy ring
        for i in range(19):
            a, q = i / 19 * TAU + g.normal(0, .06), .42 + g.normal(0, .025)
            s = g.uniform(.6, 1.15)
            one(q * math.cos(a), q * math.sin(a), .055 * s, .0032, .021 * s, flesh(("#b98a58", "#c79c6a", "#a87a4a")[i % 3], .55), dome=.38, lip=.2)
    elif n == 3:
        for x, y in spread(9, .17):
            s = g.uniform(.6, 1.2)
            one(x, y, .062 * s, .009 * s, .038 * s, flesh(("#d8932a", "#e0a43c", "#cc8420")[int(g.integers(0, 3))], .6), flesh("#dca050", .7), funnel=True, tilt=14)
    elif n == 4:                                                                          # ink caps
        for x, y in spread(17, .075):
            s = g.uniform(.6, 1.2)
            one(x, y, .085 * s, .0045, .021 * s, flesh(("#8d7f70", "#9d8f7e", "#7a6c5e")[int(g.integers(0, 3))], .6), bell=.42, tilt=11)
    elif n == 5:
        for i, (x, y) in enumerate(spread(7, .17)):
            s = g.uniform(.5, 1.2)
            egg(k, (x, y, .026 * s), (.032 * s, .032 * s, .034 * s), lambda D: lin("#e4dccb") * (.8 + .3 * vnoise(D, .3, i))[:, None], Mat("fleece", "#ffffff", .9, wear=0, dirt=.25, scale=.4), 14, 9, .2, i, low=-.9)
    elif n == 6:
        for i, (x, y) in enumerate(((0, 0), (.13, .05), (-.07, .11))):
            s = (1.0, .6, .42)[i]
            one(x, y, .10 * s, .028 * s, .085 * s, flesh("#8a5a34", .42), dome=.5, lip=.22, tilt=5)
    else:                                                                                 # out of a dead root
        r = Mat("wood_grey", "#6a5848", .95, wear=.2, dirt=.5, var=.1)
        k.tube(spline([(-.26, .03, -.03), (-.1, 0, .035), (.08, .01, .045), (.27, -.05, -.02)], 6), .035, r, 9)
        for i in range(24):
            x, y = g.uniform(-.17, .17), g.normal(0, .045)
            s = g.uniform(.6, 1.15)
            one(x, y, .085 * s, .0045, .024 * s, flesh(("#c08a3c", "#b47a34", "#cc9a50")[i % 3], .5), flesh("#cbb088", .7), dome=.45, lip=.18, tilt=16)


@kind("painted_rocks", 6, {"stoop": .8, "front_yard": .6, "sidewalk_home": .8, "yard": .6}, "children", scale=(.85, 1.2), budget=7200, coarse=500)
def painted_rocks(k):
    """stones from the beach that a family has painted: ladybirds, rings of dots, fish, rainbows, a snake of stones, one word"""
    g, n = np.random.default_rng((k.seed, 3)), k.n
    m = Mat("ceramic", "#ffffff", .38, wear=.1, dirt=.25, var=.05)
    C = [lin(c) for c in ("#d23b30", "#e98a2c", "#f0c93a", "#4f9a50", "#2f7fb8", "#6a4f9a", "#e27aa0", "#3aa6a0")]
    grey = lambda D, i: lin(("#8b8780", "#7c7a78", "#9c948a", "#6e6c6c")[i % 4]) * (.75 + .5 * vnoise(D + i, .25, i))[:, None]  # noqa: E731

    def lady(i):
        def t(D):
            q = np.repeat(C[(0, 1, 2, 4)[i % 4]][None], len(D), 0)
            dark = (D[:, 1] < -.62) | (np.abs(D[:, 0]) < .055)
            for a, b in ((.5, .3), (-.5, .3), (.42, -.25), (-.42, -.25), (.2, .68), (-.2, .68)):
                dark |= np.hypot(D[:, 0] - a, D[:, 1] - b) < .15
            q[dark] = .012
            q[D[:, 2] < -.05] = .02
            return q
        return t

    def dots(i):
        def t(D):
            q, r, a = grey(D, i) * .35, np.hypot(D[:, 0], D[:, 1]), np.arctan2(D[:, 1], D[:, 0])
            for j, (r0, w, m_) in enumerate(((0, .12, 1), (.26, .085, 6), (.48, .085, 10), (.70, .075, 14))):
                on = (np.hypot(r - r0, (np.angle(np.exp(1j * a * m_)) / m_ * max(r0, .01))) < w) & (D[:, 2] > 0)
                q[on] = C[(i + j * 3) % 8]
            return q
        return t

    def bands(i):
        def t(D):
            q, r = np.repeat(lin("#dfe8ee")[None], len(D), 0), np.hypot(D[:, 0], D[:, 1] + .55)
            for j in range(6):
                q[(r > .55 + .11 * (5 - j)) & (r <= .55 + .11 * (6 - j))] = C[(0, 1, 2, 3, 4, 5)[j]]
            q[D[:, 2] < 0] = lin("#7fb4d8")
            return q
        return t

    def fish(i):
        def t(D):
            q = np.repeat(C[(1, 4, 7, 6)[i % 4]][None], len(D), 0)
            q[np.sin(D[:, 0] * 11) > .35] = lin("#f2efe6")
            q[(np.hypot(D[:, 0] - .62, np.abs(D[:, 1]) - .3) < .13)] = .01
            return q
        return t
    what = [lady, dots, fish, bands, None, None][n]
    if what:
        N = (5, 7, 5, 4)[n]
        for i in range(N):
            a, q = i * 2.4 + 1, .155 * math.sqrt((i + .3) / N) * 1.25
            r = g.uniform(.036, .056)
            egg(k, (q * math.cos(a), q * math.sin(a), r * .33), (r * g.uniform(.8, .95), r * 1.15, r * .58), what(i), m, 28, 18, .10, i, g.uniform(0, TAU), low=-.6)
    elif n == 4:                                                                          # a snake: everybody adds a stone
        L = 15
        for i in range(L):
            x, y = (i - L / 2) * .088, .055 * math.sin(i * .85)
            r = .040 - .012 * (i / L)
            c = C[(i * 3) % 8]
            egg(k, (x, y, r * .4), (r * 1.05, r * .92, r * .66), (lambda D, c=c, i=i: np.where((np.hypot(D[:, 0], D[:, 1]) % .42 < .19)[:, None], c * .35 + .4, c)) if i else (lambda D: np.where((np.hypot(np.abs(D[:, 1]) - .4, D[:, 0] + .3) < .17)[:, None], .01, C[3])), m, 18, 11, .08, i, low=-.6)
    else:
        egg(k, (0, 0, .040), (.155, .098, .068), lambda D: grey(D, 1), Mat("concrete", "#ffffff", .7, wear=0, dirt=.3, var=.05), 26, 14, .12, 5, low=-.6)
        with k.at(0, -.004, .1075, rx=0):
            k.letters("be kind", "Caveat", .030, .0024, Mat("paint", "#f0ece0", .5, wear=.3, dirt=.2), width=.17)
        for i in range(3):
            r = .034
            egg(k, (.21 + .02 * i, -.05 + .075 * i, r * .35), (r, r * 1.1, r * .6), (lady, dots, fish)[i](i), m, 26, 16, .08, 9 + i, i, low=-.6)


@kind("boot_scraper", 5, {"stoop": 1.2}, "ornament", scale=(.9, 1.1), budget=3000, coarse=350)
def boot_scraper(k):
    """iron beside the steps from the days of mud: scrolls let into a stone, a dachshund, a bar between two balls, one with brushes, a plain blade"""
    n = k.n
    old = Mat("rust", "#4a382e", .75, .4, wear=.5, dirt=.5)
    if n in (0, 2, 4):
        s = Mat("concrete", ("#8f8b84", "#8f8b84", "#9a9284", "#8f8b84", "#7d7a76")[n], .85, wear=.3, dirt=.6)
        k.box((0, 0, .028), (.36, .20, .056), s, .008, (3, 2, 1))
    if n == 0:
        for e in (-1, 1):
            k.tube(spline([(e * .115, 0, .05), (e * .115, 0, .17), (e * .10, 0, .225), (e * .068, 0, .225), (e * .065, 0, .195), (e * .085, 0, .19)], 5), .0085, old, 8)
        k.box((0, 0, .125), (.232, .006, .042), old, .001)
    elif n == 1:                                                                          # the dog's back is the blade
        P = [(-.23, .105), (-.21, .135), (-.17, .14), (-.155, .175), (-.135, .165), (-.125, .125), (.15, .125), (.19, .135), (.235, .185), (.243, .18), (.21, .115), (.18, .095), (.18, .0), (.145, .0), (.142, .06), (-.10, .06), (-.103, .0), (-.14, .0), (-.142, .075), (-.165, .095), (-.215, .095)]
        with k.at(0, 0, 0, rx=90):
            k.prism(P, -.007, .007, IRON, .002)
        for x in (-.12, .163):
            k.box((x, 0, .004), (.05, .16, .008), IRON, .002)
    elif n == 2:
        for e in (-1, 1):
            k.lathe(fillet([(0, .05), (.022, .05), (.022, .066), (.010, .075), (.009, .18), (.015, .186), (.024, .205), (.015, .226), (0, .231)], .004), IRON, 14, c=(e * .12, 0, 0))
        k.box((0, 0, .135), (.234, .006, .05), old, .001)
    elif n == 3:
        k.box((0, 0, .016), (.34, .26, .012), IRON, .003)
        for e in (-1, 1):
            k.box((e * .155, 0, .085), (.012, .24, .14), IRON, .002)
            k.box((e * .128, 0, .075), (.030, .22, .10), Mat("wood", "#8f6f48", .8, wear=.4, dirt=.6), .003)
            k.box((e * .100, 0, .075), (.034, .205, .085), Mat("straw", "#6f5c3a", .95, wear=0, dirt=.5), .004, (1, 6, 3), grain=0)
        k.box((0, 0, .044), (.28, .20, .034), Mat("straw", "#6f5c3a", .95, wear=0, dirt=.6), .004, (6, 4, 1), grain=2)
        k.box((0, -.115, .10), (.31, .006, .055), old, .001)
    else:
        for e in (-1, 1):
            k.box((e * .13, 0, .115), (.012, .045, .14), IRON, .002)
        k.box((0, 0, .15), (.26, .008, .055), old, .001)


@kind("garden_orb", 7, {"front_yard": .7, "yard": .9, "stoop": .2}, "ornament", scale=(.9, 1.12), budget=3200, coarse=420)
def garden_orb(k):
    """a ball of coloured mirror glass on a stand"""
    n = k.n
    c = ("#3f7fc0", "#b8bcc0", "#5f9a58", "#b06a9a", "#c8963c", "#5a4a9a", "#a83a34")[n]
    R, H = (.125, .15, .10, .125, .14, .11, .10)[n], (.62, .50, .74, .0, .58, .82, .40)[n]
    glass = Mat("steel", c, .07, 1.0, wear=0, dirt=.12, var=.02, dust=.12)
    a = np.linspace(-math.pi / 2, math.pi / 2, 17)
    z = H + R * .93 if n != 3 else R * .8
    k.lathe([(max(0, R * math.cos(q)), z + R * math.sin(q)) for q in a], glass, 30, sharp=80)
    k.lathe([(.013, z - R * 1.02), (.017, z - R * .97), (.016, z - R * .96)], IRON, 10)
    if n in (0, 4):                                                                       # a column of cast stone
        s = Mat("concrete", ("#c4bdae", "", "", "", "#a9a294")[n], .85, wear=.2, dirt=.6, var=.08)
        k.lathe(fillet([(0, 0), (.13, 0), (.13, .05), (.105, .062), (.075, .10), (.062, H * .45), (.072, H * .78), (.10, H * .87), (.105, H), (.075, H), (.070, H - .02), (0, H - .02)], .006), s, 22)
    elif n in (1, 5):                                                                     # three legs of iron, curled at the foot
        for i in range(3):
            q = i * TAU / 3 + .4
            d = np.array([math.cos(q), math.sin(q), 0])
            k.tube(spline([d * .16 + [0, 0, .03], d * .185 + [0, 0, .006], d * .20 + [0, 0, .03], d * .17 + [0, 0, .06], d * .06 + [0, 0, H * .5], d * .085 + [0, 0, H * .92], d * .095 + [0, 0, H + .005]], 5), .0065, IRON, 7)
        for h, r in ((H * .5, .064), (H - .002, .094)):
            q = np.arange(26) / 26 * TAU
            k.tube(np.column_stack([r * np.cos(q), r * np.sin(q), 0 * q + h]), .005, IRON, 6, closed=True)
    elif n in (2, 6):                                                                     # a stake with a cup
        k.tube([(0, 0, -.05), (0, 0, H - .01)], .008, IRON, 8)
        for i in range(4):
            q = i * TAU / 4
            d = np.array([math.cos(q), math.sin(q), 0])
            k.tube(spline([d * .006 + [0, 0, H - .09], d * .055 + [0, 0, H - .045], d * R * .75 + [0, 0, H + R * .16], d * (R * 1.0) + [0, 0, H + R * .42]], 4), .004, IRON, 6)


@kind("wind_spinner", 6, {"front_yard": .8, "yard": 1}, "ornament", scale=(.88, 1.12), budget=5200, coarse=700)
def wind_spinner(k):
    """wheels of copper and painted tin on a stake that turn in the wind"""
    n = k.n
    H, R = (1.45, 1.25, 1.35, 1.10, 1.55, 1.20)[n], (.24, .20, .22, .17, .26, .19)[n]
    cop, ver = Mat("steel", "#b87048", .32, .9, wear=.4, dirt=.35), Mat("rust", "#6f9a86", .75, .3, wear=.4, dirt=.3)
    k.tube([(0, .03, -.05), (0, .03, H + (.02 if n != 3 else -R))], .0075, IRON, 8)
    for e in (-1, 1):
        k.tube(spline([(e * .10, .03, -.04), (e * .10, .03, .05), (e * .05, .03, .085), (0, .03, .09)], 4), .005, IRON, 6)

    def wheel(y, r, m, mats, way, w=.30, wide=.38, r0=.14):
        for i in range(m):
            a = i / m * TAU
            with k.at(0, y, H, rx=90):
                with k.at(0, 0, 0, rz=math.degrees(a)):
                    def leaf(u, v, w=w):
                        s = np.sin(np.clip(v * .94 + .06, 0, 1) * math.pi) ** .7
                        b = (u - .5) * wide * r * s
                        q = way * (w + .55 * v)
                        return np.column_stack([r * (r0 + (1 - r0) * v), b * np.cos(q) + .10 * r * way * v ** 2, b * np.sin(q) + .05 * r * (1 - 4 * (u - .5) ** 2)])
                    k.grid(leaf, 4, 7, mats[i % len(mats)], thick=.0012, solid=True)
        with k.at(0, y, H, rx=90):
            k.lathe(fillet([(0, -.012), (r * .17, -.010), (r * .17, .006), (r * .08, .016), (0, .018)], .003), mats[0], 16)
    if n in (0, 4):
        wheel(-.035, R, 12, [cop] if n == 0 else [cop, ver], 1)
        wheel(.0, R * .78, 10, [ver] if n == 0 else [Mat("steel", "#c89a50", .35, .9, wear=.3, dirt=.3)], -1)
    elif n == 1:                                                                          # a flower of painted tin
        wheel(-.03, R, 8, [Mat("paint", "#d8502c", .4, .2, wear=.6, dirt=.3)], 1, wide=.62, w=.2)
        wheel(-.045, R * .55, 8, [Mat("paint", "#e8b830", .4, .2, wear=.6, dirt=.3)], -1, wide=.60, w=.2)
    elif n == 2:                                                                          # half balls that catch the wind
        for i in range(6):
            a = i * TAU / 6 + .3
            c = np.array([R * math.cos(a), 0, H + R * math.sin(a)])
            k.tube([(0, 0, H), c], .0035, IRON, 6)
            with k.at(*c, ry=-math.degrees(a)):
                q = np.linspace(0, math.pi / 2, 6)
                k.lathe([(.052 * math.sin(b), -.052 * math.cos(b)) for b in q] + [(.050 * math.sin(b), -.050 * math.cos(b)) for b in q[::-1]], (cop, ver)[i % 2], 14, sharp=80)
        with k.at(0, 0, H, rx=90):
            k.lathe([(0, -.012), (.022, -.012), (.022, .012), (0, .012)], IRON, 12)
    elif n == 3:                                                                          # a twisted ribbon
        c = [Mat("paint", q, .4, .3, wear=.4, dirt=.3) for q in ("#2f7fb8", "#d8d4c8")]
        for j in range(2):
            f = lambda u, v, j=j: np.column_stack([(R * np.sin(v * math.pi) ** .6 * (2 * u - 1)) * np.cos(v * 2.6 * TAU / 2 + j * math.pi / 2), (R * np.sin(v * math.pi) ** .6 * (2 * u - 1)) * np.sin(v * 2.6 * TAU / 2 + j * math.pi / 2) + .03, H - R + v * 2.6 * R])  # noqa: E731
            k.grid(f, 4, 24, c[j], thick=.0014, solid=True)
    else:                                                                                 # a sun with a face of brass
        wheel(-.02, R, 14, [Mat("steel", "#c8923c", .3, .9, wear=.3, dirt=.3), cop], 1, wide=.30, r0=.42)
        with k.at(0, -.03, H, rx=90):
            k.lathe(fillet([(0, 0), (R * .44, 0), (R * .44, .006), (R * .36, .020), (0, .030)], .004), Mat("steel", "#c8923c", .3, .9, wear=.3, dirt=.3), 24)


@kind("lawn_sprinkler", 6, {"yard": .9, "front_yard": .5, "park": .4}, "garden", scale=(.95, 1.05), budget=4600, coarse=500)
def lawn_sprinkler(k):
    """a sprinkler left on the grass with the end of its hose"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    brass, y = Mat("steel", "#b8924c", .35, .9, wear=.4, dirt=.4), Mat("plastic", ("#e0b428", "#2f7f4a", "#d8a020", "#3f7f3a", "#c8402c", "#2a6fa0")[n], .45, wear=.4, dirt=.4)
    m = HOSE if n % 3 else HOSE.but(tint=lin("#8a8f3a")) if n == 0 else HOSE.but(tint=lin("#3a3d3a"))
    e = np.array([0, .13, .028]) if n != 1 else np.array([-.19, 0, .035])
    d = np.array([0, 1.0]) if n != 1 else np.array([-1.0, 0])
    P, h = [e, e + [d[0] * .10, d[1] * .10, -.014]], math.atan2(d[0], d[1])
    q = P[-1].copy()
    for i in range(16):
        h += .34 * math.sin(i * .55 + n) + g.normal(0, .06)
        q = q + [.085 * math.sin(h), .085 * math.cos(h), 0]
        q[2] = .010
        P.append(q.copy())
    k.tube(spline(P, 3), .0085, m, 7)
    k.tube([e - [d[0] * .02, d[1] * .02, 0], e + [d[0] * .035, d[1] * .035, 0]], .014, brass, 12)
    if n == 0:                                                                            # the kind that ticks, on a spike
        k.tube([(0, 0, -.05), (0, 0, .15)], .010, y, 8)
        k.tube([(0, 0, .03), e], .012, y, 8)
        k.lathe(fillet([(0, .15), (.018, .15), (.018, .185), (.013, .20), (0, .20)], .003), brass, 12)
        k.beam((0, 0, .185), (0, -.075, .215), .018, .016, brass)
        k.beam((0, .06, .205), (0, -.10, .222), .010, .008, brass)
        k.tube([(0, .055, .20), (0, .075, .20)], .012, brass, 8)
    elif n == 1:                                                                          # one that sways: an arc with holes on a frame
        k.tube(spline([(-.17, 0, .035), (-.09, 0, .058), (0, 0, .066), (.09, 0, .058), (.17, 0, .035)], 5), .0085, Mat("galv", "#c4c8c8", .3, .9, wear=.2, dirt=.3), 9)
        for s in (-1, 1):
            k.tube(spline([(-.17, s * .02, .03), (-.18, s * .10, .008), (0, s * .115, .008), (.18, s * .10, .008), (.17, s * .02, .03)], 4), .007, y, 8)
        k.box((-.185, 0, .04), (.05, .05, .055), y, .008)
        k.box((.18, 0, .035), (.03, .04, .04), y, .006)
        for x in np.linspace(-.14, .14, 14):
            k.lathe([(0, .0), (.003, .0), (.002, .006)], brass, 6, c=(x, 0, .066 - .28 * abs(x) ** 1.35 + .004), detail=True)
    elif n in (2, 5):                                                                     # three arms on a ring
        a = np.arange(28) / 28 * TAU
        k.tube(np.column_stack([.115 * np.cos(a), .115 * np.sin(a), 0 * a + .012]), .009, y, 8, closed=True)
        for i in range(3):
            q = i * TAU / 3
            k.tube([(.115 * math.cos(q), .115 * math.sin(q), .012), (0, 0, .045)], .007, y, 6)
            c, s = math.cos(q + .5), math.sin(q + .5)
            k.tube(spline([(0, 0, .10), (.05 * c, .05 * s, .112), (.115 * c - .010 * s, .115 * s + .010 * c, .114), (.135 * c - .035 * s, .135 * s + .035 * c, .118)], 4), .0055, brass, 7)
        k.lathe(fillet([(0, .03), (.021, .03), (.017, .085), (.022, .09), (.022, .112), (.010, .120), (0, .120)], .003), y, 14)
        k.tube([(0, 0, .035), e], .011, y, 8)
    elif n == 3:                                                                          # a ring lying flat
        a = np.arange(26) / 26 * TAU
        k.tube(np.column_stack([.085 * np.cos(a), .085 * np.sin(a) + .03, 0 * a + .014]), .013, y, 9, closed=True)
        for q in a[::2]:
            k.lathe([(0, .0), (.0028, .0), (.002, .004)], brass, 5, c=(.082 * math.cos(q), .082 * math.sin(q) + .03, .026), detail=True)
    else:                                                                                 # the tractor that pulls itself along its hose
        k.box((0, 0, .075), (.075, .20, .05), y, .012, (2, 4, 2))
        k.box((0, .055, .125), (.07, .085, .055), y, .014, (2, 2, 2))
        for s in (-1, 1):
            with k.at(s * .062, .055, .062, ry=90):
                k.lathe(fillet([(0, -.014), (.060, -.014), (.062, 0), (.060, .014), (0, .014)], .004), Mat("rust", "#4a4644", .7, .4, wear=.3, dirt=.5), 20)
                for i in range(12):
                    q = i * TAU / 12
                    k.box((.062 * math.cos(q), .062 * math.sin(q), 0), (.012, .012, .024), Mat("rust", "#4a4644", .7, .4, wear=.3, dirt=.5), .001, detail=True)
        with k.at(0, -.085, .032, ry=90):
            k.lathe(fillet([(0, -.016), (.030, -.016), (.030, .016), (0, .016)], .004), Mat("rust", "#4a4644", .7, .4, wear=.3, dirt=.5), 14)
        k.tube([(0, -.02, .09), (0, -.02, .20)], .007, brass, 7)
        for s in (-1, 1):
            k.tube(spline([(0, -.02, .20), (s * .07, -.02, .205), (s * .16, -.02, .20), (s * .185, -.02 + s * .025, .205)], 4), .0055, brass, 7)


def tree(k, C, h, r, pads, green, seed, lean=.0, needle=False, flower=None, droop=0.0):
    """a small old tree in a pot: a bent stem that tapers, and flat clouds of leaves"""
    g = np.random.default_rng((k.seed, seed))
    C, a = np.asarray(C, float), g.uniform(0, TAU)
    S = [C]
    for i in range(1, 6):
        a += 2.2
        S.append(C + [lean * h * i / 5 + .10 * h * math.cos(a) * (1 - i / 7), .08 * h * math.sin(a) * (1 - i / 7), h * .86 * i / 5 * (1 - droop * i / 5)])
    Q = trunk(k, S, .10 * h + .006, .018 * h + .001, Mat("wood_grey", "#7a6856", .95, wear=0, dirt=.3, var=.1, scale=.35), 9)
    Q = spline(S, 5)
    for i in range(pads):
        t = .42 + .58 * (i + .3) / pads
        p = Q[min(len(Q) - 1, int(t * (len(Q) - 1)))]
        b = i * 2.4 + seed
        q = r * (1.15 - .62 * t) * (.85 if i < pads - 1 else 0)
        c = p + [q * math.cos(b), q * math.sin(b), .05 * h - .10 * h * droop]
        k.tube(spline([p, (p + c) / 2 + [0, 0, -.01 * h], c], 3), .011 * h + .0008, Mat("wood_grey", "#7a6856", .95, wear=0, dirt=.3, scale=.35), 5)
        R = r * g.uniform(.50, .66) * (1.1 - .35 * t)
        m = (74 if not needle else 96) if k.n in (0, 2, 4) else 52 if not needle else 66
        u, w = g.uniform(0, TAU, m), np.sqrt(g.random(m))
        P = c + np.column_stack([R * w * np.cos(u), R * w * np.sin(u), .42 * R * (1 - w ** 2) * g.random(m)])
        D = np.column_stack([np.cos(u) * w, np.sin(u) * w, (.9 if needle else .45) - .6 * w + g.normal(0, .15, m)])
        fol(k, P, D, (.030 if needle else .024) * (h / .34) ** .5, .13 if needle else .40, green, curl=.1, fold=.2, nt=1, shape=FLAKE, seed=seed * 20 + i, share=.45, light=.62 + .45 * (P[:, 2] - c[2]) / (.42 * R) + .1)
        if flower:
            blooms(k, P[:9] + [0, 0, .008], D[:9] + [0, 0, .6], .012, 5, flower, cup=.25, seed=seed * 20 + 60 + i, fine=False)


@kind("bonsai_bench", 5, {"yard": 1, "roof": .3, "shop_window": 0}, "plants", scale=(.95, 1.08), budget=7000, coarse=1100)
def bonsai_bench(k):
    """a bench of weathered planks with somebody's bonsai on it"""
    g, n = np.random.default_rng((k.seed, 3)), k.n
    w = Mat("wood_grey", ("#8f8372", "#7a5f46", "#9a8a72", "#6a5a4a", "#a08a68")[n], .9, wear=.4, dirt=.5, var=.08)
    L, two = (1.35, 1.10, 1.50, .95, 1.30)[n], n in (1, 3)
    shelves = [(.62, 0, .32)] if not two else [(.36, -.13, .26), (.76, .13, .26)]
    for z, y, d in shelves:
        for i in range(3):
            k.box((0, y + (i - 1) * d / 3, z - .015), (L, d / 3 - .010, .030), w.but(tint=w.tint * g.uniform(.85, 1.15)), .003, (5, 1, 1), grain=0)
        for e in (-1, 1):
            if n in (0, 2) and not two:                                                   # on concrete blocks
                for j in range(3):
                    k.box((e * L * .36, y, .10 + .20 * j - .003), (.19, .30, .194), Mat("concrete", "#a5a29a", .9, wear=.3, dirt=.5, var=.08), .004)
            else:
                k.box((e * (L / 2 - .10), y, z - .055), (.045, d, .05), w, .003, grain=1)
                for s in (-1, 1):
                    k.box((e * (L / 2 - .10), y + s * (d / 2 - .03), (z - .03) / 2), (.045, .045, z - .03), w, .003, grain=2)
    pots = [Mat("ceramic", c, r_, wear=.1, dirt=.35) for c, r_ in (("#5a4438", .6), ("#2f5a7a", .2), ("#7a5a44", .65), ("#3a5a48", .2), ("#8f8a7a", .3))]
    kinds = [dict(green=("#5a7a44", "#4f6f3e", "#6a8a4c"), needle=True, droop=.0), dict(green=("#a8482c", "#b85a30", "#94402a"), droop=0), dict(green=("#7f9c4a", "#8fac56"), droop=0), dict(green=("#5f7f3e", "#6f8f48"), flower=("#d85a8a", "#e88aac"), droop=0), dict(green=("#4a6a3e", "#587a48"), needle=True, droop=.55)]
    j = 0
    for z, y, d in shelves:
        m = (4, 3, 4, 2, 3)[n]
        for i in range(m):
            x = (i - (m - 1) / 2) * (L - .16) / m + g.normal(0, .012)
            t = (j * 2 + n) % 5
            h, pw, ph = g.uniform(.24, .40), g.uniform(.17, .23), g.uniform(.045, .075)
            mat = pots[(j + n) % 5]
            if j % 2:                                                                     # oval
                k.lathe(fillet([(0, .008), (pw * .40, .008), (pw * .48, ph), (pw * .52, ph), (pw * .52, ph + .008), (pw * .46, ph + .008), (pw * .45, ph - .004), (0, ph - .004)], .002), mat, 22, c=(x, y, z), sy=.70)
            else:
                k.box((x, y, z + .008 + ph / 2), (pw, pw * .68, ph), mat, .006, taper=1.06)
                k.box((x, y, z + ph + .010), (pw * 1.10, pw * .78, .010), mat, .003)
            for e in (-1, 1):
                k.box((x + e * pw * .33, y, z + .005), (.03, pw * .45, .010), mat, .002)
            moss = Mat("fleece", "#4f6a2e", .95, wear=0, dirt=.3, var=.15, scale=.4)
            egg(k, (x, y, z + ph + .010), (pw * .47, pw * .32, .016), lambda D: lin("#5a6a34") * (.7 + .6 * vnoise(D, .3, j))[:, None], moss.but(tint=lin("#ffffff")), 16, 8, .2, j, low=-.2)
            tree(k, (x + pw * .08 * (-1) ** j, y, z + ph + .015), h, h * .46, (4, 5, 4, 5, 4)[t], seed=3 + j, lean=(.12, -.1, .05, .1, .42)[t], **kinds[t])
            j += 1


@kind("star_telescope", 4, {"sidewalk_home": .25, "park": .35, "yard": .3}, "leisure", scale=(.97, 1.05), budget=6500, coarse=900, own=False)
def star_telescope(k):
    """a telescope that somebody sets up on the sidewalk for everybody who passes, with a step for children and a sign"""
    n = k.n
    ply = Mat("plywood", ("#c49a62", "#2a2c30", "#b08850", "#c49a62")[n], .6, wear=.4, dirt=.35)
    if n in (0, 2):                                                                       # a fat tube on a turning box
        R, L, up = (.155, .19)[n // 2], (1.35, 1.60)[n // 2], 52
        c = Mat("paint", ("#2f5a8a", "", "#d8d4c6")[n], .35, .1, wear=.35, dirt=.3)
        k.lathe(fillet([(0, .025), (.27, .025), (.27, .045), (0, .045)], .003), ply, 28)
        k.lathe([(0, 0), (.03, 0), (.03, .025), (0, .025)], BLACK, 10, c=(.2, 0, 0)), k.lathe([(0, 0), (.03, 0), (.03, .025), (0, .025)], BLACK, 10, c=(-.1, .17, 0)), k.lathe([(0, 0), (.03, 0), (.03, .025), (0, .025)], BLACK, 10, c=(-.1, -.17, 0))
        k.lathe(fillet([(0, .050), (.26, .050), (.26, .068), (0, .068)], .003), ply, 28)
        H = .62
        for e in (-1, 1):
            with k.at(e * (R + .045), 0, .068, rx=90, rz=0):
                with k.at(0, 0, 0, ry=90):
                    P = [(-.20, 0), (.20, 0), (.20, H * .5), (.10, H - .06), (.055, H - .045), (0, H - .10), (-.055, H - .045), (-.10, H - .06), (-.20, H * .5)]
                    k.prism(P, -.009, .009, ply, .002)
        k.box((0, -.19, .068 + .14), (2 * R + .08, .018, .28), ply, .002)
        z = .068 + H + .01
        with k.at(0, 0, z, rx=90 - up):
            t = R
            k.lathe([(t - .005, L * .66 - .10), (t - .005, -L * .34), (0, -L * .34), (t, -L * .34 - .001), (t, L * .66), (t - .005, L * .66), (t - .005, L * .66 - .10)][3:6] + [(t - .005, -.1)], c, 30, sharp=50)
            k.lathe([(0, -L * .34), (t, -L * .34), (t, -L * .34 + .01)], BLACK, 30)
            k.lathe([(0, -L * .2), (t - .006, -L * .2)], Mat("plastic", "#0c0c0d", .9, wear=0, dirt=0), 24)
            for a in (L * .66, -L * .34):
                k.lathe(fillet([(t, a - .012), (t + .006, a - .012), (t + .006, a + .012), (t - .004, a + .012)], .002), BLACK, 30)
            for e in (-1, 1):
                with k.at(e * t, 0, 0, ry=90 * e):
                    k.lathe(fillet([(0, 0), (.07, 0), (.07, .040), (0, .040)], .004), BLACK, 22)
            with k.at(0, -t, L * .52, rx=90):                                             # the eyepiece
                k.lathe(fillet([(.0, 0), (.040, 0), (.040, .02), (.027, .024), (.027, .075), (.020, .078), (.020, .115), (0, .115)], .003), STEEL, 18)
            with k.at(-t * .55, -t * 1.02, L * .40):
                k.lathe(fillet([(0, -.11), (.016, -.11), (.016, .06), (.025, .09), (.025, .13), (0, .13)], .003), Mat("paint", "#e4e2da", .4, wear=.3, dirt=.3), 14)
        step = (.52, .10)
    else:                                                                                 # on a tripod
        z = 1.12
        for i in range(3):
            q = i * TAU / 3 + .5
            d = np.array([math.cos(q), math.sin(q), 0])
            k.beam(d * .46, d * .27 + [0, 0, z * .46], .028, .018, STEEL), k.beam(d * .27 + [0, 0, z * .42], d * .055 + [0, 0, z - .06], .042, .026, STEEL)
            k.beam(d * .24 + [0, 0, z * .48], [0, 0, z * .44], .02, .006, BLACK)
            k.pillow(d * .465 + [0, 0, .012], (.04, .04, .024), BLACK, .008, (3, 3, 2))
        k.lathe(fillet([(0, z * .43), (.12, z * .43), (.12, z * .445), (0, z * .445)], .003), BLACK, 18)
        k.lathe(fillet([(0, z - .09), (.055, z - .09), (.055, z), (.035, z + .03), (.035, z + .09), (0, z + .09)], .004), BLACK, 18)
        up = 38
        with k.at(0, 0, z + .13, rx=90 - up):
            if n == 1:                                                                    # a long lens
                c = Mat("paint", "#e8e6de", .3, .1, wear=.2, dirt=.25)
                k.lathe(fillet([(0, -.36), (.030, -.36), (.030, -.30), (.043, -.28), (.043, .40), (.056, .42), (.056, .56), (.050, .56), (.050, .45), (0, .45)], .003), c, 22)
                k.lathe([(0, .452), (.049, .452)], Mat("steel", "#223044", .08, .9, wear=0, dirt=.05), 20)
                k.lathe([(.0302, -.34), (.032, -.34), (.032, -.30), (.0302, -.30)], BLACK, 18)
                with k.at(0, 0, -.36, rx=48):
                    k.lathe(fillet([(0, -.05), (.018, -.05), (.018, .02), (0, .02)], .002), BLACK, 14), k.lathe(fillet([(0, -.12), (.020, -.12), (.020, -.05), (0, -.05)], .002), STEEL, 14)
            else:                                                                         # short and thick
                c = Mat("paint", "#c8642c", .35, .2, wear=.25, dirt=.25)
                k.lathe(fillet([(0, -.20), (.10, -.20), (.108, -.18), (.108, .20), (.112, .20), (.112, .235), (.098, .235), (.098, .20), (0, .20)], .003), c, 28)
                k.lathe([(0, .202), (.097, .202)], Mat("steel", "#1f2a36", .06, .9, wear=0, dirt=.05), 26), k.lathe([(0, .204), (.034, .204), (.034, .212), (0, .212)], BLACK, 16)
                k.lathe([(.1082, -.20), (.112, -.20), (.112, -.17), (.1082, -.17)], BLACK, 26)
                with k.at(0, 0, -.20, rx=0):
                    k.lathe(fillet([(0, -.07), (.022, -.07), (.022, 0), (0, 0)], .002), STEEL, 14)
                    k.tube(spline([(0, 0, -.07), (0, -.02, -.105), (0, -.085, -.115)], 4), .018, BLACK, 12)
            with k.at(0, -.075 if n == 1 else -.14, -.10):
                k.lathe(fillet([(0, -.09), (.011, -.09), (.011, .04), (.018, .06), (.018, .09), (0, .09)], .002), BLACK, 12)
        k.beam((0, 0, z - .02), (0, .12, z - .16), .018, .018, STEEL)
        k.lathe(fillet([(0, 0), (.045, 0), (.045, .05), (0, .05)], .004), BLACK, 16, c=(0, .13, z - .22))
        step = (.55, -.18)
    x, y = step                                                                           # a step stool and a sign on the ground
    s = Mat("wood_paint", ("#b8402c", "#3a7a5a", "#2f6a9a", "#c8963c")[n], .6, wear=.7, dirt=.4)
    for h, dy, d in ((.20, -.10, .18), (.38, .09, .20)):
        k.box((x, y + dy, h - .011), (.36, d, .022), s, .004)
    for e in (-1, 1):
        with k.at(x + e * .15, y, 0, rx=90):
            with k.at(0, 0, 0, ry=90):
                k.prism([(-.18, 0), (.18, 0), (.18, .36), (0, .36), (0, .18), (-.18, .18)], -.009, .009, s, .002)
    b = Mat("wood_paint", "#1f2326", .85, wear=.3, dirt=.35)
    with k.at(-.62, -.22, 0, rx=-14):
        k.box((0, 0, .30), (.44, .014, .56), b, .002)
        k.box((0, -.004, .575), (.47, .022, .022), Mat("wood", "#a5835a", .7, wear=.3), .002), k.box((0, -.004, .022), (.47, .022, .022), Mat("wood", "#a5835a", .7, wear=.3), .002)
        with k.at(0, -.0072, 0, rx=90):
            ch = Mat("paper", "#f0ede2", .95, wear=.1, dirt=0)
            T = [("LOOK AT", "SATURN", "it's free"), ("THE MOON", "IS OUT", "have a look"), ("see the", "RINGS", "free!"), ("tonight:", "JUPITER", "4 moons")][n]
            k.letters(T[0], "Caveat", .060, .0012, ch, 0, .47, 0, width=.36), k.letters(T[1], "Caveat", .085, .0012, ch, 0, .32, 0, width=.38), k.letters(T[2], "Caveat", .050, .0012, ch.but(tint=lin("#f0c860")), 0, .16, 0, width=.34)
    with k.at(-.62, .062, 0, rx=14):
        k.box((0, 0, .29), (.42, .012, .56), b, .002)


@kind("pressure_washer", 4, {"driveway": 1.2, "sidewalk_home": .4, "alley": .5, "car_repair": 1}, "tools", scale=(.97, 1.04), budget=6000, coarse=800)
def pressure_washer(k):
    """a washer on two wheels, its lance and its hose"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    c = Mat("plastic", ("#d8b020", "#b8342a", "#2f6a4a", "#2f5a9a")[n], .4, wear=.4, dirt=.4)
    if n in (0, 2):                                                                       # electric, upright
        k.box((0, 0, .36), (.26, .22, .46), c, .045, (3, 3, 4), taper=.86)
        k.box((0, -.116, .30), (.17, .012, .22), BLACK, .005)
        k.box((0, 0, .11), (.29, .26, .08), BLACK, .02)
        for e in (-1, 1):
            with k.at(e * .165, .06, .105, ry=90):
                k.lathe(fillet([(0, -.022), (.10, -.022), (.105, -.012), (.105, .012), (.10, .022), (0, .022)], .004), BLACK, 22), k.lathe(fillet([(0, -.026), (.055, -.026), (.055, .026), (0, .026)], .003), c, 16)
            k.tube([(e * .10, .09, .55), (e * .10, .12, .92)], .012, Mat("galv", "#b4b8b8", .4, .9, wear=.3, dirt=.3), 10)
        k.tube(spline([(-.10, .12, .92), (-.09, .125, .965), (0, .125, .975), (.09, .125, .965), (.10, .12, .92)], 4), .015, BLACK, 10)
        with k.at(0, -.118, .50, rx=90):
            k.lathe(fillet([(0, 0), (.030, 0), (.030, .014), (0, .014)], .003), Mat("plastic", "#c8302a", .4), 16)
        reel = (0, .19, .42)
    else:                                                                                 # an engine on a frame of pipe
        f = Mat("paint", "#26282a", .4, .5, wear=.5, dirt=.4)
        for e in (-1, 1):
            k.tube(spline([(e * .24, -.24, .02), (e * .24, -.24, .16), (e * .24, -.16, .20), (e * .24, .18, .20), (e * .24, .26, .30), (e * .23, .34, .88), (e * .20, .35, .95)], 5), .014, f, 10)
            with k.at(e * .30, .20, .13, ry=90):
                k.lathe(fillet([(.06, -.035), (.115, -.035), (.13, -.018), (.13, .018), (.115, .035), (.06, .035)], .006), Mat("rubber", "#232426", .85, wear=.3, dirt=.5), 24), k.lathe(fillet([(0, -.03), (.062, -.03), (.062, .03), (0, .03)], .003), STEEL, 16)
        k.tube([(-.20, .35, .95), (.20, .35, .95)], .016, BLACK, 10), k.tube([(-.30, .20, .13), (.30, .20, .13)], .010, f, 8)
        k.box((0, 0, .212), (.44, .38, .012), f, .003)
        k.box((0, .02, .32), (.24, .26, .20), Mat("steel", "#8f9294", .5, .8, wear=.3, dirt=.5), .015)                         # the engine
        for i in range(6):
            k.box((-.145, .02, .25 + i * .026), (.055, .20, .006), Mat("steel", "#8f9294", .5, .8, wear=.3, dirt=.5), .001, detail=True)
        with k.at(0, .02, .42):
            k.lathe(fillet([(0, 0), (.135, 0), (.135, .05), (.10, .075), (0, .080)], .008), c, 26)
            k.lathe(fillet([(0, .080), (.055, .080), (.055, .088), (0, .088)], .002), BLACK, 18)
        k.box((.14, .04, .46), (.13, .22, .12), c, .03, (3, 3, 3)), k.lathe(fillet([(0, 0), (.028, 0), (.028, .022), (0, .022)], .003), BLACK, 14, c=(.14, .04, .52))
        k.box((0, -.17, .27), (.13, .12, .11), Mat("steel", "#b8a060", .4, .9, wear=.3, dirt=.4), .010)
        k.tube([(-.14, -.06, .33), (-.14, -.13, .33)], .035, Mat("rust", "#6a5a50", .7, .5, wear=.4, dirt=.5), 14)
        reel = (0, .37, .66)
    h = Mat("rubber", ("#2b2b2d", "#2b2b2d", "#c8a030", "#2b2b2d")[n], .55, wear=.3, dirt=.4)
    for i in range(4):                                                                    # the hose wound up on its hook, and its end on the ground
        a = np.arange(22) / 22 * TAU
        r = .13 + .008 * i + g.normal(0, .004)
        k.tube(np.column_stack([reel[0] + r * np.cos(a), 0 * a + reel[1] + .012 * i, reel[2] - .04 + r * 1.15 * np.sin(a)]), .0062, h, 6, closed=True)
    k.tube(spline([(reel[0] + .13, reel[1], reel[2] - .04), (.27, reel[1] + .05, .25), (.36, .18, .012), (.48, -.08, .010), (.40, -.32, .010), (.16, -.36, .03)], 6), .0062, h, 6)
    G = Mat("plastic", "#1f2022", .5, wear=.3, dirt=.3)                                   # gun and lance lie before it
    k.tube([(.16, -.36, .03), (.05, -.375, .035)], .016, G, 9), k.tube([(.05, -.375, .035), (-.52, -.42, .022)], .0075, STEEL, 9), k.lathe([(0, 0), (.012, 0), (.012, .05), (0, .05)], G, 9, c=(-.52, -.42, 0))
    k.box((.13, -.40, .016), (.03, .09, .022), G, .006)


@kind("shepherd_hook", 7, {"front_yard": .9, "yard": 1.2}, "ornament", scale=(.9, 1.1), budget=6000, coarse=700, grown=True)
def shepherd_hook(k):
    """a tall crook of iron in a bed, and from it a feeder for hummingbirds, a lantern, a basket of flowers, a bell, bottles, a cage of suet"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    H, two = (1.55, 1.45, 1.75, 1.35, 1.6, 1.5, 1.65)[n], n in (2, 5)
    ends = []
    for e in ((-1, 1) if two else (1,)):
        P = spline([(0, 0, -.06), (0, 0, H * .72), (0, 0, H - .06), (e * .05, 0, H + .03), (e * .15, 0, H + .045), (e * .225, 0, H - .03), (e * .215, 0, H - .085), (e * .245, 0, H - .10), (e * .27, 0, H - .075)], 6)
        k.tube(P, .0062, IRON, 8)
        ends.append(np.array([e * .235, 0, H - .098]))
    for e in (-1, 1):
        k.tube(spline([(0, 0, .10), (e * .06, 0, .095), (e * .085, 0, .05), (e * .085, 0, -.05)], 4), .005, IRON, 6)
    for j, p in enumerate(ends):
        what = [0, 1, 2, 3, 4, 0, 5][n] if not (two and j) else {2: 2, 5: 1}[n]
        k.tube([p, p - [0, 0, .06]], .0014, IRON, 4)
        q = p - [0, 0, .06]
        if what == 0:                                                                     # red sugar water
            k.lathe(fillet([(0, -.012), (.020, -.012), (.024, -.03), (.024, -.036), (0, -.036)], .002), IRON, 14, c=q)
            k.lathe(fillet([(0, -.036), (.028, -.036), (.036, -.06), (.036, -.13), (.018, -.165), (0, -.165)], .004), Mat("ceramic", "#b8261c", .08, wear=0, dirt=.08), 18, c=q)
            k.lathe(fillet([(0, -.200), (.060, -.200), (.066, -.185), (.060, -.172), (.018, -.160), (0, -.160)], .004), Mat("plastic", "#c4241c", .35, wear=.2, dirt=.3), 22, c=q)
            for i in range(5):
                a = i * TAU / 5
                blooms(k, [q + [.050 * math.cos(a), .050 * math.sin(a), -.170]], [[math.cos(a) * .6, math.sin(a) * .6, 1]], .011, 5, ("#f0c838",), cup=.2, seed=30 + i, fine=False)
        elif what == 1:                                                                   # a lantern
            for i in range(4):
                a = i * TAU / 4 + .785
                k.box(q + [.045 * math.cos(a), .045 * math.sin(a), -.13], (.008, .008, .15), IRON, .001)
            k.lathe([(0, -.005), (.012, -.012), (.070, -.055), (.066, -.058), (0, -.050)], IRON, 4, c=q, a0=45, sharp=20), k.box(q + [0, 0, -.21], (.088, .088, .012), IRON, .002)
            k.lathe([(0, -.205), (.022, -.205), (.022, -.145), (.004, -.143), (0, -.14)], Mat("ceramic", "#efe6d0", .5, wear=0, dirt=.1), 12, c=q)
        elif what == 2:                                                                   # flowers in coir
            C = q - [0, 0, .24]
            a = np.linspace(-math.pi / 2, 0, 6)
            k.lathe([(.125 * math.cos(b), .11 * math.sin(b)) for b in a] + [(.112, -.012), (0, -.012)], Mat("coir", "#7a5a3a", .95, wear=0, dirt=.3), 18, c=C)
            for i in range(3):
                b = i * TAU / 3
                k.tube([q, C + [.122 * math.cos(b), .122 * math.sin(b), 0]], .0012, IRON, 4)
            m = 150
            b, w = g.uniform(0, TAU, m), np.sqrt(g.random(m))
            P = C + np.column_stack([.17 * w * np.cos(b), .17 * w * np.sin(b), .085 * (1 - w ** 2) * g.random(m) * 1.6 - .13 * np.clip(w - .72, 0, 1) * 3.2 * g.random(m)])
            D = np.column_stack([np.cos(b) * w, np.sin(b) * w, .9 - 1.4 * w + g.normal(0, .2, m)])
            fol(k, P, D, .038, .36, ("#6f9a48", "#7fa856", "#5f8a40"), curl=.3, nt=1, shape=FLAKE, seed=9, share=.5)
            f = P[::4] + unit(D[::4]) * .02
            blooms(k, f, D[::4] + [0, -.2, .3], .018, 5, (("#8a3aa8", "#a858c0"), ("#e8e4ee", "#f0c8d8"), ("#d8481c", "#f0a030"))[(n + j) % 3], cup=.3, wide=.9, seed=12, share=.6, fine=False)
        elif what == 3:
            k.lathe([(0, -.01), (.014, -.012), (.022, -.05), (.030, -.10), (.048, -.13), (.045, -.13), (.027, -.10), (.018, -.05), (0, -.025)], Mat("steel", "#a87a3c", .4, .9, wear=.3, dirt=.4), 20, c=q)
            k.tube([q + [0, 0, -.03], q + [0, 0, -.20]], .0014, IRON, 4), k.box(q + [0, 0, -.23], (.045, .002, .065), Mat("steel", "#a87a3c", .4, .9, wear=.3, dirt=.4), .0006)
        elif what == 4:                                                                   # three bottles
            for i in range(3):
                b, l = i * TAU / 3, (.10, .20, .30)[i]
                o = q + [.035 * math.cos(b), .035 * math.sin(b), -l]
                k.tube([q, o], .0010, IRON, 4)
                k.lathe(fillet([(0, 0), (.012, 0), (.012, -.045), (.030, -.085), (.031, -.20), (.026, -.205), (0, -.200)], .003), Mat("ceramic", ("#2f5aa8", "#3f8a5a", "#a8702c")[i], .07, wear=0, dirt=.08), 14, c=o)
        else:
            for i in range(5):
                for s in (-1, 1):
                    k.tube([q + [-.055 + .0275 * i, s * .022, -.05], q + [-.055 + .0275 * i, s * .022, -.17]], .0014, IRON, 4), k.tube([q + [-.055, s * .022, -.05 - .03 * i], q + [.055, s * .022, -.05 - .03 * i]], .0014, IRON, 4)
            k.box(q + [0, 0, -.11], (.10, .038, .105), Mat("foam", "#c8b088", .9, wear=.4, dirt=.4), .005)
            for e in (-1, 1):
                k.tube([q, q + [e * .055, 0, -.05]], .0012, IRON, 4)


@kind("garden_trug", 7, {"yard": 1.2, "front_yard": .5, "stoop": .7, "sidewalk_home": .4}, "garden", scale=(.92, 1.1), budget=7000, coarse=1300, grown=True, own=True)
def garden_trug(k):
    """a basket put down in the middle of the work: lemons, tomatoes, lettuces, cut flowers, bulbs with a trowel, apples, artichokes"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    ring = (12, 8) if n != 4 or not k.lod else (7, 6)
    if n in (0, 3, 5):                                                                    # a shallow one of thin boards
        w = Mat("wood", ("#b8935c", "", "", "#8f6f48", "", "#c4a468")[n], .8, wear=.35, dirt=.4, var=.08)
        A, B, H = .23, .145, .085
        for i in range(7):
            t0, t1 = (i / 7 - .5) * 2.0 * 1.25, ((i + 1) / 7 - .5) * 2.0 * 1.25
            f = lambda u, v, t0=t0, t1=t1: np.column_stack([A * (2 * u - 1) * (1 - .10 * (t0 + (t1 - t0) * v) ** 2), B * np.sin(t0 + (t1 - t0) * v), .012 + H * (1 - np.cos(t0 + (t1 - t0) * v)) * 1.25 + .035 * (2 * u - 1) ** 4])  # noqa: E731
            k.grid(f, 8, 2, w.but(tint=w.tint * g.uniform(.85, 1.15)), thick=.005, solid=True, grain=0)
        k.tube(spline([(0, -B * .97, .03), (0, -B * 1.02, .12), (0, -.06, .25), (0, .06, .25), (0, B * 1.02, .12), (0, B * .97, .03)], 5), .010, w, 8, flat=.5)
        for e in (-1, 1):
            k.box((e * .13, 0, .006), (.03, .16, .012), w, .002)
        z0, R = .035, (.17, .10)
    else:                                                                                 # round, woven
        w = Mat("wicker", ("", "#a5804c", "#c0a068", "", "#6f5236", "", "#b08a54")[n], .8, wear=.15, dirt=.35, var=.08)
        k.lathe([(0, .004), (.125, .004), (.155, .05), (.172, .125), (.166, .125), (.148, .055), (.118, .012), (0, .012)], w, 26)
        a = np.arange(30) / 30 * TAU
        k.tube(np.column_stack([.170 * np.cos(a), .170 * np.sin(a), .124 + 0 * a]), .0085, w, 7, closed=True)
        k.tube(spline([(-.165, 0, .11), (-.165, 0, .20), (-.09, 0, .30), (.09, 0, .30), (.165, 0, .20), (.165, 0, .11)], 6), .009, w, 8)
        z0, R = .075, (.125, .125)

    def heap(m, r, tint, mat, squash=1.0, layers=2, leaf=None):
        i = 0
        for l in range(layers):
            for _ in range(m if l == 0 else m // 2):
                a, q = i * 2.4 + l, math.sqrt((i % max(1, m) + .5) / m) * (1 - .35 * l)
                rr = r * g.uniform(.88, 1.12)
                c = (R[0] * q * math.cos(a), R[1] * q * math.sin(a), z0 + r * (.55 + 1.25 * l) + .03 * q * q * (n in (0, 3, 5)))
                egg(k, c, (rr, rr, rr * squash), lambda D, i=i: lin(tint[i % len(tint)]) * (.88 + .24 * vnoise(D, .5, i))[:, None], mat, *ring, .06, i, g.uniform(0, 6), low=-2)
                if leaf and i % 2 == 0:
                    fol(k, [np.array(c) + [0, 0, rr * squash]] * 5, np.column_stack([np.cos(np.arange(5) * TAU / 5), np.sin(np.arange(5) * TAU / 5), .25 + 0 * np.arange(5)]), r * .55, .2, leaf, nt=1, shape=FLAKE, seed=70 + i, share=1)
                i += 1
    skin = Mat("ceramic", "#ffffff", .42, wear=.05, dirt=.1, var=.05)
    if n == 0:
        heap(11, .030, ("#e8c23a", "#e0b430", "#dcb82c"), skin, 1.2)
        fol(k, [(.06, .02, .12), (.02, -.04, .125), (-.08, .03, .115), (-.05, -.03, .12), (.10, -.02, .11), (.0, .05, .125)], g.normal(0, 1, (6, 3)) * [1, 1, .3] + [0, 0, .3], .075, .24, ("#3f6a34", "#4f7a3c"), nt=3, seed=5, share=1)
    elif n == 1:
        heap(12, .030, ("#c8301c", "#d8401c", "#b82818", "#d87a24"), skin.but(rough=.25), .82, leaf=("#4f7a34",))
    elif n == 2:                                                                          # three lettuces
        for i, (x, y) in enumerate(((-.055, -.04), (.06, -.03), (0, .065))):
            m = 34
            a, q = np.arange(m) * 2.39996, np.sqrt((np.arange(m) + .5) / m)
            D = np.column_stack([np.cos(a) * q, np.sin(a) * q, 1.15 - .95 * q])
            fol(k, np.array([x, y, z0 + .01]) + D * [.02, .02, .02], D, .085, .46, (("#8fb84a", "#a4c85c"), ("#7a3a3a", "#8f9a48"), ("#7fae48", "#94c058"))[i], curl=-.25, fold=.3, nt=2, seed=5 + i, share=.6)
    elif n == 3:                                                                          # cut flowers, all heads at one end
        m = 34
        a = g.normal(0, .16, m)
        S = np.column_stack([-.20 + g.uniform(0, .06, m), g.normal(0, .035, m), .07 + g.uniform(0, .05, m)])
        E = S + np.column_stack([np.cos(a), np.sin(a) * .9, .16 + .22 * g.random(m)]) * g.uniform(.36, .48, m)[:, None]
        for i in range(m):
            k.tube([S[i], E[i]], .0022, GREEN, 4 if not k.lod else 3)
        fol(k, (S[:, None] + (E - S)[:, None] * np.linspace(.35, .9, 5)[None, :, None]).reshape(-1, 3), np.repeat(E - S, 5, 0) * 1.6 + g.normal(0, .25, (5 * m, 3)), .05, .2, ("#5f8a3e", "#74984c"), nt=1, shape=FLAKE, seed=6, share=.4)
        for i, c in enumerate((("#e8e0ea", "#f0eaf0"), ("#c8386a", "#d85a84"), ("#e8a030", "#f0b850"), ("#7a4aa8", "#9060b8"))):
            blooms(k, E[i::4], (E - S)[i::4] + [0, 0, .25], (.026, .034, .030, .020)[i], (8, 12, 9, 6)[i], c, cup=.35, wide=.6, eye="#6a4a20" if i % 2 else "#d8b040", seed=20 + i, share=1)
    elif n == 4:                                                                          # bulbs, gloves and a trowel
        heap(14, .021, ("#8f6a44", "#a07a50", "#7a5638"), Mat("paper", "#ffffff", .85, wear=0, dirt=.3, var=.1), 1.25)
        for i in range(12):                                                               # dry skins and a few that lie on top
            egg(k, (g.normal(0, .05), g.normal(0, .05), .135 + .012 * (i % 3)), (.018, .018, .024), lambda D, i=i: lin(("#a07a50", "#b08a5c", "#8f6a44")[i % 3]) * (.8 + .4 * vnoise(D, .4, i))[:, None], Mat("paper", "#ffffff", .85, wear=0, dirt=.3, var=.1), *ring, .1, 30 + i, g.uniform(0, 6), low=-2)
        with k.at(-.02, .03, .172, rx=9, rz=35):
            k.tube([(0, -.17, 0), (0, -.06, 0)], .012, Mat("wood_finish", "#a8743c", .5, wear=.4, dirt=.3), 10), k.tube([(0, -.06, 0), (0, .0, -.008)], .004, STEEL, 7)
            k.grid(lambda u, v: np.column_stack([(u - .5) * .07 * (1 - .8 * v ** 2.5), v * .15, -.008 + .05 * (u - .5) ** 2 * 4 * .3]), 4, 6, STEEL, thick=.0016, solid=True)
    elif n == 5:
        heap(10, .036, ("#b8302c", "#c84a30", "#a8b04a", "#c03a30"), skin.but(rough=.3), .9)
    else:                                                                                 # artichokes
        for i in range(7):
            a, q = i * 2.4, .085 * math.sqrt((i % 5 + .5) / 5)
            c = np.array([q * math.cos(a), q * math.sin(a), z0 + .035 + (.062 if i > 4 else 0)])
            m = 46
            b, e = np.arange(m) * 2.39996, np.linspace(1.35, -.55, m)
            D = np.column_stack([np.cos(b) * np.cos(e), np.sin(b) * np.cos(e), np.sin(e)])
            fol(k, c + D * [.026, .026, .030] - [0, 0, .008], D * [.55, .55, .3] + [0, 0, .75], .034, .42, ("#7f9a5a", "#8fa868", "#748c54"), curl=-.35, fold=.3, nt=2, seed=5 + i, share=.5, tip="#7a5a6a")


@kind("chiminea", 5, {"yard": 1.4, "roof": .3}, "garden", scale=(.95, 1.1), budget=5000, coarse=650)
def chiminea(k):
    """a stove of clay with a belly and a chimney, on a stand of iron"""
    n = k.n
    c = Mat("terracotta", ("#b0663e", "#8a4a34", "#c08a5c", "#4a4440", "#a8583a")[n], .85, wear=.3, dirt=.55, var=.12)
    H, R, z = (1.10, .95, 1.22, 1.05, .85)[n], (.24, .22, .26, .23, .20)[n], .20
    dark = Mat("concrete", "#141210", 1, wear=0, dirt=.2)
    prof = lambda t: R * float(np.interp(t, [0, .06, .16, .28, .38, .48, .58, .70, .90, 1.0], [.45, .72, .95, 1.0, .94, .72, .46, .36, .36, .42]))  # noqa: E731
    T = np.linspace(0, 1, 27)
    h = (H - z)
    lo, hi, g0 = .13, .40, 74 / 2
    P = [(prof(t), z + t * h) for t in T]
    A, B, C = [p for p, t in zip(P, T) if t <= lo + .001], [p for p, t in zip(P, T) if lo - .04 <= t <= hi + .04], [p for p, t in zip(P, T) if t >= hi - .001]
    A, B, C = [(0, z)] + A + [(prof(lo), z + lo * h)], [(prof(lo), z + lo * h)] + [p for p in B if z + lo * h < p[1] < z + hi * h] + [(prof(hi), z + hi * h)], [(prof(hi), z + hi * h)] + [p for p in C if p[1] > z + hi * h]
    k.lathe(A, c, 28, sharp=70), k.lathe(C + [(prof(1) - .03, z + h), (prof(.9) - .03, z + .85 * h), (0, z + .85 * h)], c, 28, sharp=70)
    k.lathe(B, c, 24, a0=-90 + g0, a1=270 - g0, sharp=70)
    inner = lambda Q: [(max(0, r - .022), q) for r, q in Q] + [(max(0, r - .032), q) for r, q in Q[::-1]]  # noqa: E731     black with soot inside
    k.lathe([(0, z + .012)] + [(r - .022, q + .012) for r, q in A[1:]] + [(r - .032, q + .012) for r, q in A[:0:-1]] + [(0, z + .024)], dark, 18, sharp=70), k.lathe(inner(C), dark, 18, sharp=70), k.lathe(inner(B), dark, 18, a0=-90 + g0, a1=270 - g0, sharp=70)
    b = np.linspace(-g0, g0, 11)                                                          # a thick lip round the mouth
    rim = [(prof(lo) * math.sin(math.radians(q)), -prof(lo) * math.cos(math.radians(q)), z + lo * h) for q in b] + [(prof(t) * math.sin(math.radians(g0)), -prof(t) * math.cos(math.radians(g0)), z + t * h) for t in np.linspace(lo, hi, 6)[1:]] + [(prof(hi) * math.sin(math.radians(q)), -prof(hi) * math.cos(math.radians(q)), z + hi * h) for q in b[::-1][1:]] + [(prof(t) * math.sin(math.radians(-g0)), -prof(t) * math.cos(math.radians(-g0)), z + t * h) for t in np.linspace(hi, lo, 6)[1:-1]]
    k.tube(rim, .014, c, 8, closed=True)
    for t, w in ((.62, .012), (.97, .014)):
        a = np.arange(26) / 26 * TAU
        k.tube(np.column_stack([prof(t) * np.cos(a), prof(t) * np.sin(a), 0 * a + z + t * h]), w, c, 7, closed=True)
    if n in (1, 4):                                                                       # leaves pressed into its belly
        for i in range(9):
            a = math.radians(-90 + g0 + 20 + i * (360 - 2 * g0 - 40) / 8)
            with k.at(prof(.3) * .985 * math.cos(a), prof(.3) * .985 * math.sin(a), z + .3 * h, rz=math.degrees(a) + 90):
                k.pillow((0, 0, 0), (.055, .012, .10), c.but(tint=c.tint * 1.15), .006, (3, 2, 4), detail=True)
    for i in range(3):                                                                    # the stand
        a = i * TAU / 3 + .52
        d = np.array([math.cos(a), math.sin(a), 0])
        k.tube(spline([d * R * .72 + [0, 0, z + .035], d * R * .78 + [0, 0, z - .03], d * R * .88 + [0, 0, .05], d * R * 1.02 + [0, 0, .008]], 4), .008, IRON, 7)
    a = np.arange(26) / 26 * TAU
    k.tube(np.column_stack([R * .74 * np.cos(a), R * .74 * np.sin(a), 0 * a + z + .02]), .008, IRON, 7, closed=True)
    w = Mat("wood_grey", "#6a5038", .95, wear=.3, dirt=.5)
    k.tube([(-.07, -R * .70, z + lo * h + .03), (.05, R * .2, z + lo * h + .06)], .022, w, 8), k.tube([(.08, -R * .74, z + lo * h + .028), (.0, R * .2, z + lo * h + .05)], .019, w, 8)


@kind("tiki_torches", 5, {"yard": 1.1, "roof": .4}, "garden", scale=(.95, 1.08), budget=4800, coarse=700)
def tiki_torches(k):
    """torches of bamboo in a row, one leaning"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    b = Mat("wood_finish", ("#c4a058", "#a87c3c", "#7a5a34", "#c8b070", "#8f6a3c")[n], .45, wear=.3, dirt=.35, var=.1)
    w = Mat("wicker", ("#b8904c", "#94683a", "#5f4630", "#c0a468", "#7a5636")[n], .8, wear=.1, dirt=.35)
    m = (3, 4, 2, 3, 5)[n]
    for i in range(m):
        with k.at((i - (m - 1) / 2) * .62, g.normal(0, .06), 0, rx=g.normal(0, 2.4), ry=g.normal(0, 2.4) + (9 if i == m - 1 and n != 2 else 0)):
            H = 1.42
            P = [(.0125, -.1)]
            for j in range(5):
                h = .02 + .29 * j
                P += [(.0125, h), (.0150, h + .004), (.0150, h + .010), (.0125, h + .014)]
            k.lathe(P + [(.0125, H - .18)], b, 9)
            for s in range(5):                                                            # split at the top to hold the cup
                a = s * TAU / 5
                k.tube(spline([(.011 * math.cos(a), .011 * math.sin(a), H - .26), (.018 * math.cos(a), .018 * math.sin(a), H - .16), (.046 * math.cos(a), .046 * math.sin(a), H - .02), (.050 * math.cos(a), .050 * math.sin(a), H + .015)], 4), .0040, b, 5)
            if n != 3:
                k.lathe([(.016, H - .17), (.030, H - .11), (.049, H - .02), (.053, H + .012), (.048, H + .012), (.044, H - .02), (0, H - .03)], w, 16)
            else:                                                                         # copper
                k.lathe(fillet([(0, H - .10), (.030, H - .10), (.050, H - .05), (.050, H - .01), (.036, H + .012), (.014, H + .016), (0, H + .016)], .004), Mat("steel", "#b87048", .35, .9, wear=.3, dirt=.35), 18)
            k.lathe(fillet([(0, H - .06), (.036, H - .06), (.036, H + .012), (.012, H + .018), (.012, H + .026), (0, H + .026)], .002), Mat("galv", "#8f9290", .5, .8, wear=.3, dirt=.5), 14)
            k.tube([(0, 0, H + .02), (.002, 0, H + .042)], .0055, Mat("canvas", "#2a2420", .95, wear=0, dirt=.4), 7)


@kind("egg_chair", 4, {"yard": 1.1, "roof": .7}, "seating", scale=(.98, 1.04), budget=8000, coarse=1200)
def egg_chair(k):
    """a wicker egg that hangs from a bow of steel, with cushions"""
    n = k.n
    w = Mat("wicker", ("#6a5038", "#cfc6b4", "#2e2c2b", "#a8824e")[n], .75, wear=.1, dirt=.3, var=.05)
    f = Mat("paint", ("#2a2826", "#d8d4c8", "#26282a", "#3a332c")[n], .45, .5, wear=.25, dirt=.3)
    a = np.arange(34) / 34 * TAU                                                          # the foot is a ring, the bow rises behind
    k.tube(np.column_stack([.50 * np.cos(a), .50 * np.sin(a), 0 * a + .022]), .022, f, 10, closed=True)
    k.tube([(-.50, 0, .022), (.50, 0, .022)], .018, f, 8)
    k.tube(spline([(0, .50, .03), (0, .56, .35), (0, .60, 1.0), (0, .50, 1.62), (0, .28, 1.90), (0, .06, 1.95), (0, .0, 1.92)], 7), .024, f, 12)
    C, A, B, D = np.array([0, .02, 1.02]), .44, .40, .62
    k.tube([(0, .0, 1.92), (0, .0, 1.76)], .006, STEEL, 6), k.lathe(fillet([(0, 1.72), (.022, 1.72), (.022, 1.79), (0, 1.79)], .004), f, 10)

    def at(u, v):
        e, q = (v - .5) * math.pi, u * TAU - math.pi / 2
        s = 1 + .10 * np.sin(e)
        return np.column_stack([A * np.cos(e) * np.cos(q) / s, B * np.cos(e) * np.sin(q) / s, D * np.sin(e)]) + C
    def shell(u, v):                                                                      # v = 0 on the rim of the mouth, 1 on the seam behind
        c, q = np.cos(u * TAU), np.sin(u * TAU)
        m = np.maximum(np.abs(c), np.abs(q))
        U, V = .5 * c / m, .52 + np.where(q > 0, .48, .52) * q / m
        return at((1.02 / TAU * c * (1 - v) + U * v) % 1, np.clip((.52 + .30 * q) * (1 - v) + V * v, 0, 1))
    k.grid(shell, 48, 15, w, thick=.012, closed_u=True, solid=True, sharp=75)
    t = np.arange(44) / 44 * TAU
    k.tube(at((1.02 * np.cos(t)) / TAU % 1, .52 + .30 * np.sin(t)), .017, w, 8, closed=True)
    for j in range(9):                                                                    # the ribs show through the weave
        u = .22 + .56 * j / 8
        k.tube((at(np.full(13, u), np.linspace(.04, .96, 13)) - C) * 1.02 + C, .008, w, 5, detail=True)
    c = Mat("canvas", ("#d8cbb0", "#4a6a7a", "#8a8f8c", "#c8583a")[n], .95, wear=.15, dirt=.3)
    k.pillow((0, .0, .62), (.66, .60, .15), c, .06, (9, 9, 4), puff=.25, noise=.012)
    with k.at(0, .24, .98, rx=-12):
        k.pillow((0, 0, 0), (.60, .15, .62), c, .06, (9, 4, 9), puff=.25, noise=.012)
    with k.at(.14, .10, .80, rx=-24, ry=14):
        k.pillow((0, 0, 0), (.36, .12, .34), Mat("canvas", ("#8a4a34", "#e8e0cc", "#c8a040", "#ecdcc0")[n], .95, wear=.1, dirt=.25), .05, (7, 4, 7), puff=.4, noise=.010)


@kind("bbq_smoker", 5, {"yard": 1.3, "driveway": .5, "roof": .25}, "garden", scale=(.97, 1.04), budget=6500, coarse=900)
def bbq_smoker(k):
    """for somebody who takes meat seriously: an egg of ceramic, a barrel with a firebox, an upright drum, a kettle with a cover, a box with a hopper"""
    n = k.n
    iron, blk, wood = Mat("paint", "#26282a", .6, .5, wear=.4, dirt=.5), Mat("paint", "#1c1d1e", .55, .4, wear=.5, dirt=.55), Mat("wood_finish", "#9a6a3c", .6, wear=.4, dirt=.4)
    wheel = lambda x, y, r, w=.035: _wheel(k, x, y, r, w)  # noqa: E731
    if n == 0:
        c = Mat("ceramic", "#8a2a22", .22, wear=.1, dirt=.3, var=.08)
        k.lathe(fillet([(0, .42), (.15, .42), (.23, .56), (.262, .74), (.262, .80), (0, .80)], .01), c, 32), k.lathe([(.262, .806), (.262, .84), (.235, .96), (.17, 1.05), (.075, 1.09), (0, 1.095)], c, 32, sharp=70)
        for z in (.788, .816):
            k.lathe(fillet([(.258, z - .010), (.270, z - .010), (.270, z + .010), (.258, z + .010)], .002), STEEL, 32)
        k.lathe(fillet([(0, 1.09), (.050, 1.09), (.050, 1.13), (.060, 1.135), (.060, 1.15), (0, 1.155)], .003), iron, 18)
        k.box((0, -.215, .50), (.13, .05, .07), STEEL, .004)
        k.tube(spline([(-.10, -.255, .845), (-.10, -.32, .87), (.10, -.32, .87), (.10, -.255, .845)], 4), .014, wood, 9)
        for i in range(4):
            a = i * TAU / 4 + .785
            d = np.array([math.cos(a), math.sin(a), 0])
            k.tube([d * .30 + [0, 0, .04], d * .27 + [0, 0, .70]], .013, iron, 8), k.lathe(fillet([(0, 0), (.026, 0), (.026, .045), (0, .045)], .004), BLACK, 12, c=d * .30)
        a = np.arange(28) / 28 * TAU
        for z, r in ((.40, .285), (.66, .272)):
            k.tube(np.column_stack([r * np.cos(a), r * np.sin(a), 0 * a + z]), .010, iron, 7, closed=True)
        for e in (-1, 1):
            for j in range(3):
                k.box((e * .46, (j - 1) * .105, .74), (.30, .095, .020), wood, .003, grain=0)
            k.tube([(e * .28, 0, .66), (e * .44, 0, .728)], .009, iron, 7)
    elif n == 1:                                                                          # smoke goes from the firebox through the barrel to the chimney
        for x0, x1, r, z in ((-.36, .46, .20, .86), (-.70, -.37, .155, .72)):
            with k.at(0, 0, z, ry=90):
                k.lathe(fillet([(0, x0), (r, x0), (r, x1), (0, x1)], .006), blk, 26)
            for x in (x0 + .015, x1 - .015):
                with k.at(x, 0, z, ry=90):
                    k.lathe([(r, -.008), (r + .006, -.008), (r + .006, .008), (r, .008)], iron, 26)
        k.box((.05, -.196, .92), (.62, .02, .012), iron, .002), k.tube([(-.16, -.235, .84), (.26, -.235, .84)], .012, wood, 9)
        for x in (-.16, .26):
            k.tube([(x, -.19, .85), (x, -.235, .84)], .006, STEEL, 6)
        k.tube([(.40, .06, 1.0), (.40, .06, 1.42)], .042, blk, 14), k.lathe([(0, 1.45), (.055, 1.44), (.055, 1.43), (0, 1.43)], blk, 14, c=(.40, .06, 0))
        with k.at(.05, -.205, .98, rx=62):
            k.lathe(fillet([(0, 0), (.034, 0), (.034, .012), (0, .012)], .002), STEEL, 18), k.lathe([(0, .0125), (.029, .0125)], Mat("paper", "#ece8dc", .5, wear=0), 16)
        k.box((.05, -.31, .69), (.80, .20, .02), wood, .003, grain=0)
        for x in (-.30, .40):
            for y in (-.17, .17):
                k.box((x, y, .36), (.035, .035, .70), iron, .002)
            k.box((x, 0, .20), (.03, .34, .03), iron, .002)
        k.box((.05, 0, .21), (.74, .34, .012), iron, .002)
        for y in (-.21, .21):
            wheel(-.30, y, .13)
        k.tube([(-.53, -.16, .74), (-.53, -.20, .74)], .010, STEEL, 7)
        for i in range(5):                                                                # wood for it
            k.tube([(-.18, -.10 + .055 * i, .245), (.20, -.105 + .055 * i, .245)], .026, Mat("wood_grey", "#7a5c40", .95, wear=.3, dirt=.4, var=.1), 7)
    elif n == 2:
        c = Mat("paint", "#2f4a5a", .4, .3, wear=.7, dirt=.5)
        R = .285
        prof = [(0, .10), (R, .10)]
        for z in (.38, .68):
            prof += [(R, z - .02), (R + .010, z), (R, z + .02)]
        k.lathe(prof + [(R, .97), (R + .006, .975), (R + .006, .99), (0, .985)], c, 32)
        k.lathe(fillet([(R + .008, .985), (R + .008, 1.0), (R - .02, 1.02), (0, 1.045)], .004), blk, 32)
        k.lathe(fillet([(0, 1.04), (.030, 1.04), (.030, 1.17), (0, 1.17)], .003), blk, 14, c=(.12, .08, 0)), k.tube(spline([(-.07, 0, 1.04), (-.07, 0, 1.085), (.03, 0, 1.085), (.03, 0, 1.04)], 3), .008, STEEL, 7)
        for i in range(3):
            a = i * TAU / 3 + .3
            k.tube(spline([(R * math.cos(a), R * math.sin(a), .19), ((R + .06) * math.cos(a), (R + .06) * math.sin(a), .19), ((R + .07) * math.cos(a), (R + .07) * math.sin(a), .30)], 3), .013, STEEL, 8)
            k.lathe(fillet([(0, 0), (.022, 0), (.022, .10), (0, .10)], .004), BLACK, 10, c=((R - .05) * math.cos(a), (R - .05) * math.sin(a), 0))
        with k.at(0, -R - .002, .80, rx=90):
            k.lathe(fillet([(0, 0), (.036, 0), (.036, .014), (0, .014)], .002), STEEL, 18), k.lathe([(0, .0145), (.031, .0145)], Mat("paper", "#ece8dc", .5, wear=0), 16)
    elif n == 3:                                                                          # under a cover that has seen some winters
        c = Mat("canvas", "#34373a", .8, wear=.2, dirt=.5, var=.1)
        k.grid(lambda u, v: np.column_stack([(.10 + .24 * np.minimum(1, v * 3.2) ** .5 + .035 * np.sin(u * TAU * 9 + 3 * v) * v) * np.cos(u * TAU) * (1 + .06 * v), (.10 + .24 * np.minimum(1, v * 3.2) ** .5 + .035 * np.sin(u * TAU * 9 + 3 * v) * v) * np.sin(u * TAU), 1.02 - .80 * v - .02 * np.sin(u * TAU * 5) * v]), 54, 12, c, thick=.004, closed_u=True, solid=True)
        k.lathe([(0, 1.028), (.06, 1.024), (.105, 1.015)], c, 18)
        for i in range(3):
            a = i * TAU / 3 + .5
            k.tube([(.12 * math.cos(a), .12 * math.sin(a), .55), (.30 * math.cos(a), .30 * math.sin(a), .03)], .012, Mat("galv", "#a8acac", .4, .9, wear=.3, dirt=.4), 8)
        wheel(.0, .285, .075), wheel(-.26, -.12, .075)
    else:                                                                                 # wood pellets run from the hopper
        c = Mat("paint", "#3a2f2a", .4, .4, wear=.3, dirt=.45)
        with k.at(0, 0, .88, ry=90):
            k.lathe(fillet([(0, -.36), (.235, -.36), (.235, .36), (0, .36)], .012), c, 28)
        k.box((-.47, 0, .90), (.22, .34, .44), blk, .010), k.box((-.47, 0, 1.13), (.24, .36, .018), blk, .004)
        k.box((-.47, -.172, .98), (.12, .006, .06), Mat("plastic", "#0f1418", .2, wear=0, dirt=.1), .002), k.lathe(fillet([(0, 0), (.020, 0), (.020, .016), (0, .016)], .002), STEEL, 14, c=(-.47, 0, 1.14))
        k.tube([(-.22, -.285, .92), (.22, -.285, .92)], .013, STEEL, 9)
        for x in (-.22, .22):
            k.tube([(x, -.225, .93), (x, -.285, .92)], .007, STEEL, 6)
        k.tube([(.26, .12, 1.05), (.26, .12, 1.36)], .038, blk, 14), k.lathe([(0, 1.40), (.052, 1.385), (.052, 1.375), (0, 1.375)], blk, 14, c=(.26, .12, 0))
        k.box((0, -.32, .72), (.70, .16, .018), STEEL, .003)
        for x in (-.30, .30):
            for s in (-1, 1):
                k.beam((x, s * .24, .03), (x, s * .10, .70), .04, .03, iron)
        k.box((0, 0, .26), (.60, .34, .014), iron, .003)
        for y in (-.27, .27):
            wheel(.30, y, .10)
        k.tube([(.10, .0, .66), (.10, -.06, .50)], .004, STEEL, 5), k.lathe(fillet([(0, .37), (.05, .37), (.062, .49), (.058, .49), (.047, .375), (0, .375)], .002), STEEL, 16, c=(.10, -.06, 0))


def _wheel(k, x, y, r, w):
    with k.at(x, y, r, rx=90):
        k.lathe(fillet([(r * .62, -w / 2), (r * .94, -w / 2), (r, -w / 4), (r, w / 4), (r * .94, w / 2), (r * .62, w / 2)], .003), Mat("rubber", "#232426", .85, wear=.3, dirt=.5), 22)
        k.lathe(fillet([(0, -w * .4), (r * .64, -w * .4), (r * .64, w * .4), (0, w * .4)], .003), STEEL, 16)


@kind("garden_obelisk", 6, {"yard": 1, "front_yard": .8}, "flowers", scale=(.92, 1.12), budget=8600, coarse=1000, grown=True)
def garden_obelisk(k):
    """four rods that meet in a point, for what climbs: sweet peas, runner beans, morning glory, a clematis, one still empty, a rose"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    H, R = (1.75, 1.95, 1.55, 1.70, 1.60, 1.85)[n], (.20, .24, .19, .21, .18, .23)[n]
    m = IRON if n in (0, 3, 4) else Mat("wood", "#a58258", .85, wear=.3, dirt=.45, var=.08) if n != 1 else Mat("wood_finish", "#c0a05c", .5, wear=.3, dirt=.35)
    legs = 4 if n != 1 else 6
    for i in range(legs):
        a = i * TAU / legs + .785
        d = np.array([math.cos(a), math.sin(a), 0])
        k.tube([d * R - [0, 0, .06], d * .022 + [0, 0, H]], .0065 if m is IRON else .011, m, 7)
    for t in (.16, .38, .58, .76):
        r = R + (.022 - R) * t
        if m is IRON:
            a = np.arange(24) / 24 * TAU
            k.tube(np.column_stack([r * np.cos(a), r * np.sin(a), 0 * a + t * H]), .0045, m, 6, closed=True)
        elif n != 1:
            for i in range(4):
                a, b = i * TAU / 4 + .785, (i + 1) * TAU / 4 + .785
                k.beam((r * math.cos(a), r * math.sin(a), t * H), (r * math.cos(b), r * math.sin(b), t * H), .020, .010, m)
    if n == 1:
        k.tube([(.03 * math.cos(q), .03 * math.sin(q), H - .06 + .003 * q) for q in np.linspace(0, 4 * TAU, 40)], .004, Mat("canvas", "#a8905c", .9), 5)
    else:
        k.lathe(fillet([(0, H - .02), (.028, H - .02), (.028, H + .01), (.012, H + .02), (.030, H + .05), (.012, H + .08), (0, H + .085)], .004), m, 14)
    if n == 4:                                                                            # only sown
        fol(k, g.normal(0, .12, (40, 3)) * [1, 1, 0] + [0, 0, .01], g.normal(0, .6, (40, 3)) * [1, 1, 0] + [0, 0, 1], .07, .3, ("#7f9c50", "#8fac5c"), nt=1, shape=FLAKE, seed=5, share=.6)
        return
    green, top = [("#7f9a6a", "#8fa878"), ("#5f8a3a", "#6f9a44"), ("#5f8a44", "#74a054"), ("#5a7a40", "#6a8a4a"), 0, ("#4a6a34", "#5a7a3c")][n], (.92, 1.02, .85, .80, 0, .95)[n]
    for i in range(5):                                                                    # stems that wind up
        q = np.linspace(0, 1, 16)
        a = i * TAU / 5 + q * (2.2 + .5 * i) * (-1) ** i
        r = (R + (.022 - R) * q * top) * 1.03
        k.tube(np.column_stack([r * np.cos(a), r * np.sin(a), q * top * H]), .0032, GREEN, 4)
    N = 430 if n else 560
    q = (np.arange(N) + .5) / N
    a = np.arange(N) * 2.39996
    q = q ** 1.15 * top * (.92 + .12 * vnoise(np.column_stack([np.cos(a), np.sin(a), 0 * a]), .6, k.seed % 97))
    r = (R + (.022 - R) * np.minimum(q, 1)) * g.uniform(.80, 1.22, N) + .012
    P = np.column_stack([r * np.cos(a), r * np.sin(a), q * H])
    D = np.column_stack([np.cos(a), np.sin(a), g.normal(.1, .45, N)]) + g.normal(0, .35, (N, 3))
    fol(k, P, D, (.050, .085, .070, .058, 0, .050)[n], (.22, .42, .46, .30, 0, .34)[n], green, curl=.35, fold=.2, nt=1, shape=FLAKE, seed=7, share=.42, light=.72 + .4 * g.random(N))
    s = g.permutation(N)[:(80, 60, 46, 54, 0, 40)[n]]
    O = P[s] + unit(D[s]) * .035
    c = [("#c85a9a", "#e8a0c0", "#8a4aa0", "#f0e4ec", "#b83a5a"), ("#d8341c", "#e04a28"), ("#3a4ac0", "#5a5ad0"), ("#7a3aa8", "#8f50b8"), 0, ("#d88aa0", "#e8a8b8")][n]
    blooms(k, O, D[s] * [1, 1, .4] + [0, 0, .2], (.021, .013, .036, .042, 0, .034)[n], (5, 3, 5, 6, 0, 11)[n], c, cup=(.35, .5, .55, .1, 0, .6)[n], wide=(1.0, .8, 1.15, .55, 0, .8)[n], eye=(None, None, "#f0ead0", "#e8dcae", 0, None)[n], seed=8, share=.6)
    if n == 1:                                                                            # beans
        for p in P[g.permutation(N)[:26]]:
            k.tube(spline([p, p + [0, 0, -.05], p + [.006, 0, -.15]], 3), [.0030, .0042, .0042, .0045, .0042, .0036, .0018][:7], Mat("leather", "#6f9a44", .6, wear=0, dirt=.1), 5, detail=True)


@kind("marker_flags", 7, {"front_yard": .9, "tree_bed": .7, "park": .5, "yard": .3}, "roadwork", scale=(.92, 1.1), budget=2600, coarse=420, own=False)
def marker_flags(k):
    """small flags on wire that say what runs under the grass: gas is yellow, power red, telephone orange, water blue, sewers green, white where somebody is going to dig"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    C = [("#e0b81c",), ("#d8301c", "#d8301c", "#e0b81c"), ("#e8701c",), ("#2a68b8", "#2f8a48"), ("#f0eee6", "#f0eee6", "#e85a9a"), ("#e8701c", "#d8301c", "#2a68b8", "#e0b81c"), ("#2f8a48",)][n]
    m = (5, 7, 4, 6, 6, 9, 5)[n]
    L = .42 * (m - 1)
    for i in range(m):
        x, y = -L / 2 + .42 * i + g.normal(0, .05), .10 * math.sin(i * .9 + n) + g.normal(0, .03)
        with k.at(x, y, 0, rx=g.normal(0, 7), ry=g.normal(0, 7), rz=g.uniform(-60, 60)):
            H = .46 + g.uniform(-.03, .03)
            k.tube([(0, 0, -.05), (0, 0, H)], .0013, STEEL, 4, least=3)
            a, b, c = g.uniform(.05, .22), g.uniform(0, 6), g.uniform(-.05, .02)
            f = lambda u, v, H=H, a=a, b=b, c=c: np.column_stack([u * .100, .100 * a * np.sin(u * 4 + b) * u, H - .002 - v * .076 + c * u ** 2 * .6])  # noqa: E731
            k.grid(f, 6, 2, Mat("film", C[i % len(C)], .5, wear=.1, dirt=.25, var=.04, fade=.2), solid=False, uv01=False)


@kind("log_stools", 5, {"yard": .9, "park": .5, "playground": .5}, "seating", scale=(.95, 1.08), budget=7600, coarse=900)
def log_stools(k):
    """sections of a trunk as seats round a place for a fire, or in a row for children to step on"""
    n, g = k.n, np.random.default_rng((k.seed, 3))
    ring = n in (0, 2, 4)
    m = (5, 6, 4, 7, 3)[n]
    bark, pale = lin(("#5f4a3a", "#7a6a5a", "#4f4036", "#8f7a64", "#6a5444")[n]), lin(("#b8925f", "#a8916c", "#b08450", "#c0a070", "#9a7c58")[n])
    for i in range(m):
        a = i / m * TAU + .4
        r = (.17, .15, .20, .13, .22)[n] * g.uniform(.86, 1.14)
        h = (.42, .20, .40, .18, .38)[n] * g.uniform(.85, 1.15) if n != 3 else .12 + .06 * (i % 4)
        x, y = (((.78, 0, .72, 0, .55)[n]) * math.cos(a), ((.78, 0, .72, 0, .55)[n]) * math.sin(a)) if ring else ((i - (m - 1) / 2) * .40, .10 * math.sin(i * 1.7))
        sd = i * 7 + n
        rad = lambda q, sd=sd, r=r: r * (.93 + .14 * vnoise(np.column_stack([np.cos(q), np.sin(q), 0 * q]), .8, sd))  # noqa: E731
        wall = lambda u, v, x=x, y=y, h=h, rad=rad, sd=sd: np.column_stack([x + (rad(u * TAU) + .006 * np.sin(u * TAU * 17 + 3 * v)) * np.cos(u * TAU), y + (rad(u * TAU) + .006 * np.sin(u * TAU * 17 + 3 * v)) * np.sin(u * TAU), v * h])  # noqa: E731
        k.grid(wall, 26, 4, Mat("wood_grey", "#ffffff", .95, wear=0, dirt=.35, var=.04), closed_u=True, sharp=70, solid=True, tint=lambda u, v, sd=sd: bark * (.55 + .85 * vnoise(np.column_stack([np.cos(u * TAU) * 2, np.sin(u * TAU) * 2, v * .7]), .22, sd, 2))[:, None])
        top = lambda u, v, x=x, y=y, h=h, rad=rad: np.column_stack([x + rad(u * TAU) * v * np.cos(u * TAU), y + rad(u * TAU) * v * np.sin(u * TAU), h + .002 * np.sin(u * 40) * v])  # noqa: E731
        k.grid(top, 26, 7, Mat("wood_grey", "#ffffff", .85, wear=0, dirt=.35, var=.03), closed_u=True, solid=True, tint=lambda u, v, sd=sd, r=r: pale * (.70 + .34 * (.5 + .5 * np.sin(v * r * 300 + 5 * vnoise(np.column_stack([np.cos(u * TAU) * v, np.sin(u * TAU) * v, 0 * v]), .5, sd))) - .30 * (v > .93))[:, None])
    if ring and n != 4:                                                                   # stones round ash
        for i in range(11):
            a = i / 11 * TAU
            egg(k, (.27 * math.cos(a), .27 * math.sin(a), .035), (.075 * g.uniform(.8, 1.1), .055, .055 * g.uniform(.8, 1.3)), lambda D, i=i: lin("#8a857c") * (.55 + .6 * vnoise(D, .4, i))[:, None], Mat("concrete", "#ffffff", .9, wear=0, dirt=.4), 10, 7, .25, i, a + 1.57, low=-.7)
        k.lathe([(.0, .022), (.16, .016), (.25, .004)], Mat("soil", "#3a3632", 1, wear=0, dirt=.4), 18)
        for i in range(4):
            a = i * 1.7
            k.tube([(.15 * math.cos(a), .15 * math.sin(a), .03), (-.09 * math.cos(a + .4), -.09 * math.sin(a + .4), .07)], .020, Mat("wood_grey", "#1e1a18", .95, wear=.4, dirt=.3), 7)
