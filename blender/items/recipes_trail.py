"""Hills, parks and schools, and the flags of the houses: signs of trails, rocks, logs, stumps, fences of split rails, grills, boards with a map, games painted on the yard of a school, ramps, dugouts,
hives and potting benches. What is written on them is invented."""
import math

import numpy as np
from itemkit import TAU, Mat, _decimate, circle, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import screw
from recipes_goods import BLACK, CHROME, OAK, words

GALV = Mat("galv", "#a5a8a8", .5, wear=.3, dirt=.45)
IRON = Mat("paint", "#1d1e1f", .45, .3, wear=.4, dirt=.4)
REDWOOD = Mat("wood_grey", "#7d5a44", .85, wear=.35, dirt=.45, var=.1)
POSTWOOD = Mat("wood", "#8b7355", .85, wear=.4, dirt=.5, var=.1)


# ------------------------------------------------------------------ cloth with things sewn on
def normal(fn, u, v, e=1e-3):
    n = np.cross(fn(u + e, v) - fn(u - e, v), fn(u, v + e) - fn(u, v - e))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def sewn(k, fn, P, m, off=.0012, sides=(1, -1), any_shape=False, **kw):
    """a shape given as (u, v) points round its middle, on both faces of the sheet fn; star shaped, or any_shape"""
    P = np.asarray(P, float)
    c = P.mean(0)
    Q = np.concatenate([[c], (P + c) / 2, P])
    n = len(P)
    a, b = np.arange(n), (np.arange(n) + 1) % n
    F = np.concatenate([np.stack([0 * a, 1 + a, 1 + b], -1), np.stack([1 + a, 1 + n + a, 1 + n + b], -1), np.stack([1 + a, 1 + n + b, 1 + b], -1)])
    if any_shape:      # cut into triangles, each of them into four so that it follows the folds
        from mapbox_earcut import triangulate_float64
        T = triangulate_float64(P.copy(), np.array([n], np.uint32)).reshape(-1, 3).astype(int)
        d1, d2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
        T = np.where((d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0)[:, None], T[:, ::-1], T)
        mid = np.concatenate([(P[T[:, i]] + P[T[:, (i + 1) % 3]]) / 2 for i in range(3)])
        m0 = n + np.arange(len(T))
        m1, m2 = m0 + len(T), m0 + 2 * len(T)
        Q = np.concatenate([P, mid])
        F = np.concatenate([np.stack(q, -1) for q in ((T[:, 0], m0, m2), (m0, T[:, 1], m1), (m2, m1, T[:, 2]), (m0, m1, m2))])
        if (np.roll(P, -1, 0)[:, 1] @ P[:, 0] - np.roll(P, -1, 0)[:, 0] @ P[:, 1]) < 0:
            F = F[:, ::-1]      # turned the way the outline was given, as above
    X, N = fn(Q[:, 0], Q[:, 1]), normal(fn, Q[:, 0], Q[:, 1])
    for s in sides:
        k.add(X + N * off * s * (4 if k.lod else 1), F if s > 0 else F[:, ::-1], m.but(cut=False), solid=False, sharp=180, **kw)


def star(cx, cy, r, ry, n=5, inner=.4, a0=90):
    a = np.radians(a0 + np.arange(2 * n) * 180 / n)
    q = np.where(np.arange(2 * n) % 2 == 0, 1, inner)
    return np.column_stack([cx + r * q * np.cos(a), cy + ry * q * np.sin(a)])


def ring(cx, cy, r, ry, n=16):
    a = np.arange(n) / n * TAU
    return np.column_stack([cx + r * np.cos(a), cy + ry * np.sin(a)])


def lettered(k, fn, W, H, t, font, size, c, u, v, width, sides=(1, -1)):
    """words on a sheet of cloth, W x H metres, middle at (u, v), readable from both faces"""
    for s in sides:
        def on(P, s=s):
            a, b = P[:, 0] / W, P[:, 2] / H
            return fn(a, b) + normal(fn, a, b) * (.0016 * (3 if k.lod else 1) * s - P[:, 1:2])
        with k.warp(on), k.at(u * W, 0, v * H, rz=0 if s > 0 else 180):
            words(k, t, font, size, c, 0, 0, 0, width, deep=.0006)


def cloth(k, fn, bands, m, upright=False, nu=16, nv=14):
    """a flag of plain strips; each its own piece of cloth, so the seams are sharp"""
    e = np.concatenate([[0], np.cumsum([w for w, _ in bands])]) / sum(w for w, _ in bands)
    for (_, c), a, b in zip(bands, e, e[1:]):
        if upright:
            k.grid(lambda u, v: fn(a + (b - a) * u, v), max(2, round(nu * (b - a))), nv, m.but(tint=c))
        else:
            k.grid(lambda u, v: fn(u, 1 - b + (b - a) * v), nu, max(1, round(nv * (b - a))), m.but(tint=c))


PRIDE = [(1, c) for c in ("#c8202c", "#ea7a1e", "#f0cf24", "#1c8038", "#22489c", "#6a2a82")]
FLAGS = [[(1, "#a82230" if i % 2 == 0 else "#ece8de") for i in range(13)], PRIDE, PRIDE, [(1, c) for c in ("#5cc4e8", "#eda6b8", "#f2efe8", "#eda6b8", "#5cc4e8")],
         [(1, c) for c in ("#c8381e", "#e8894e", "#f2efe8", "#c8649c", "#92306a")], [(1, c) for c in ("#1c8a52", "#f2efe8", "#ec8630")], [(1, c) for c in ("#1c8446", "#f2efe8", "#c22a34")], [(1, c) for c in ("#2a62b4", "#f0cd2a")],
         [(1, "#16243f")], [(1, "#3f8a9c")], [(1, c) for c in ("#c8202c", "#ea7a1e", "#f0cf24", "#1c8038", "#4aa8d8", "#22489c", "#6a2a82")], [(1, "#1c4e9c")], [(5.2, "#f0ece0"), (1, "#a8283a")], [(1, "#f3d9dc")]]


@kind("house_flag", 14, {"wall_door": 4, "wall_high": 3}, "flag", mount=(2.5, 3.6), budget=7000, coarse=620)
def house_flag(k):
    """a big flag on a pole beside the door: 0 stars and stripes, 1 six colours, 2 the same with the arrow, 3 to 7 stripes of all sorts, 8 the ball team, 9 sunflowers, 10 peace, 11 the earth, 12 the bear, 13 hearts"""
    n = k.n
    br = Mat("steel", "#b9bbba", .35, wear=.3, dirt=.5) if n % 2 else Mat("steel", "#b8924a", .35, wear=.4, dirt=.4)
    k.box((0, -.005, 0), (.06, .010, .13), br, .002)
    th, yaw = math.radians(k.each([44, 38, 50, 41, 47])), math.radians(k.each([14, -18, 8, -10, 20]))
    d = np.array([math.sin(yaw) * math.cos(th), -math.cos(yaw) * math.cos(th), math.sin(th)])
    k.tube([d * .0, d * .14], .018, br, 12)
    L = 1.75
    k.tube([d * .03, d * L], .0125, Mat("wood_finish", "#8a5a32", .4, wear=.4, dirt=.3) if n % 3 == 0 else Mat("paint", "#e9e6dd", .35, wear=.3, dirt=.3), 9)
    with k.at(*(d * (L + .02))):
        k.lathe([(0, -.022), (.018, -.012), (.022, 0), (.018, .012), (0, .022)], br, 12, sharp=100)
    W, H, ph, sd = 1.45, .88, k.u(0, 6), k.seed % 997
    side = np.array([math.cos(yaw), math.sin(yaw), 0])

    def fn(u, v):      # the hoist runs along the pole; the cloth drops from its upper end and gathers
        u, v = np.asarray(u, float), np.asarray(v, float)
        s = 1 - v
        a = d * (L - .05) - np.outer(s * H, d)
        open_ = np.maximum(u, 0) ** .8      # the normals look a little beyond the hoist
        fold = np.sin(u * 5.5 + s * 6.5 + ph) * .055 * np.clip(u * 2.2, 0, 1) + (vnoise(np.column_stack([u * 1.4, s * 1.6, 0 * u]), .5, sd, 2) - .5) * .12 * u
        drop = u * W * (.93 - .07 * np.sin(s * 3 + ph) * u)
        return a + np.outer(fold + (.5 - s) * .10 * u, side) + np.column_stack([0 * u, .16 * open_ * (s - .45) - .03 * u, -drop])
    m = Mat("canvas", "#ffffff", .8, wear=0, dirt=.12, var=.02, fade=.1, dust=.05, cut=True, scale=.7)
    up = 5 <= n <= 6
    cloth(k, fn, FLAGS[n], m, up, 18, 26 if n == 0 else 18)
    if n == 0:
        b = 7 / 13
        k.grid(lambda u, v: fn(u * .4, 1 - b + b * v) + normal(fn, u * .4, 1 - b + b * v) * .003, 7, 9, m.but(tint="#1d2c54", cut=False), thick=.0062)
        for i in range(9):
            for j in range(6 if i % 2 == 0 else 5):
                sewn(k, fn, star((j + (.5 if i % 2 == 0 else 1)) * .4 / 6, 1 - b * (i + 1) / 10, .017, .028), m.but(tint="#f0ede4"), .0075, detail=True)
    if n == 2:
        for q, c in enumerate(("#1a1a1c", "#6a4326", "#5cc4e8", "#eda6b8", "#f2efe8")):
            w = .46 - q * .075
            for s in (1, -1):      # a triangle from the hoist, cut into two so that it follows the folds
                sewn(k, fn, [(0, .5 - w * 1.08), (w * .5, .5 - w * .54), (w, .5), (w * .5, .5 + w * .54), (0, .5 + w * 1.08), (0, .5)], m.but(tint=c), .0015 + q * .0009, (s,))
    if n == 8:
        lettered(k, fn, W, H, "GO", "Shrikhand", .20, "#f0e3c0", .5, .72, .5), lettered(k, fn, W, H, "FOGHORNS", "ArchivoBlack", .22, "#e8762a", .5, .34, 1.15)
    if n == 9:
        for q, (x, y, r) in enumerate([(.22, .62, .085), (.52, .40, .105), (.80, .66, .08)]):
            for s in range(3):
                sewn(k, fn, [(x + .01 * s, 0), (x + .012 + .01 * s, 0), (x + .006, y), (x - .006, y)], m.but(tint="#2f6a34"), .001, detail=s > 0)
            sewn(k, fn, star(x, y, r, r * W / H, 13, .62, 7 * q), m.but(tint="#f0b622"), .002), sewn(k, fn, ring(x, y, r * .48, r * .48 * W / H, 14), m.but(tint="#5a3418"), .003)
    if n == 10:
        lettered(k, fn, W, H, "PEACE", "ArchivoBlack", .30, "#f4f1ea", .5, .5, 1.2)
    if n == 11:
        sewn(k, fn, ring(.5, .5, .20, .20 * W / H, 26), m.but(tint="#3f8ed0"))
        for x, y, r, ry, c in ((.44, .60, .075, .11, "#3a8a4a"), (.47, .38, .045, .12, "#3a8a4a"), (.585, .58, .055, .13, "#4a944e"), (.60, .39, .035, .05, "#4a944e")):
            a = np.arange(12) / 12 * TAU
            q = 1 + .3 * np.sin(a * 3 + x * 40) + .15 * np.sin(a * 5 + y * 30)
            sewn(k, fn, np.column_stack([x + r * q * np.cos(a), y + ry * q * np.sin(a)]), m.but(tint=c), .0022)
        for y, r in ((.655, .10), (.47, .13)):
            sewn(k, fn, ring(.5 + (y - .55) * .3, y, r, .016, 10), m.but(tint="#eef0ee"), .003)
    if n == 12:
        bear = np.array([(.30, .36), (.31, .50), (.29, .60), (.33, .71), (.42, .76), (.52, .73), (.60, .78), (.66, .77), (.685, .82), (.70, .775), (.745, .72), (.76, .665), (.70, .64), (.665, .60), (.67, .50), (.655, .36), (.60, .36), (.605, .47), (.55, .52), (.45, .51), (.40, .46), (.37, .36)])
        sewn(k, fn, [(.24, .315), (.80, .315), (.78, .37), (.62, .355), (.45, .375), (.27, .36)], m.but(tint="#3f7a3a"), .001, any_shape=True)
        sewn(k, fn, bear, m.but(tint="#6a4122"), .0024, any_shape=True)
        sewn(k, fn, star(.13, .84, .055, .09), m.but(tint="#a8283a"))
        lettered(k, fn, W, H, "GOLDEN COAST REPUBLIC", "Rye", .085, "#5a2c1c", .5, .235, 1.12)
    if n == 13:
        a = np.linspace(0, TAU, 20, endpoint=False)
        hx, hy = np.sin(a) ** 3, (13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)) / 16
        for x, y, r, c in ((.24, .62, .11, "#c22a40"), (.52, .42, .14, "#d8506a"), (.79, .66, .10, "#a81f38"), (.80, .26, .06, "#e07a90"), (.22, .22, .06, "#d8506a")):
            sewn(k, fn, np.column_stack([x + r * hx, y + r * hy * W / H]), m.but(tint=c))
    for f in (.0, .97):
        k.tube(circle(.016, 7) @ np.eye(3) + d * (L - .06 - f * H), .0018, br, 4, closed=True, up=(0, 0, 1), detail=True)


@kind("garden_flag", 10, {"yard": 1, "front_yard": 4, "tree_bed": 3}, "flag", scale=(.95, 1.08), budget=3600, coarse=320)
def garden_flag(k):
    """a small flag on a stand of wire between the flowers"""
    n = k.n
    W, H, top = .305, .44, .92
    w = Mat("steel", "#1b1c1d", .5, wear=.3, dirt=.4)
    with k.at(rz=k.u(-12, 12), rx=k.u(-4, 4), ry=k.u(-4, 4)):
        k.tube(spline([(-.19, 0, -.02), (-.19, 0, top - .05), (-.175, 0, top - .005), (-.15, 0, top), (.15, 0, top)], 5), .0042, w, 6)
        k.lathe([(0, 0), (.007, .004), (.007, .010), (0, .014)], w, 8, c=(.155, 0, top - .007), detail=True)
        k.tube([(-.19, 0, .10), (-.10, 0, .10), (-.10, 0, -.02)], .0038, w, 5)
        ph = k.u(0, 6)

        def fn(u, v):
            u, v = np.asarray(u, float), np.asarray(v, float)
            s = 1 - v
            return np.column_stack([(u - .5) * W, .022 * np.sin(u * 5 + ph + s * 2) * s + .05 * s ** 2 * math.sin(ph), top - .012 - s * H])
        c, t, f, ink, z = k.each([("#e9dfc4", "WELCOME", "Lobster", "#5a2c1c", .30), ("#2f5a6a", "hello", "Pacifico", "#f3ead2", .50), ("#f0e6c8", "GARDEN CLUB", "Righteous", "#2f5a34", .20), ("#e8b83a", "bee kind", "Lobster", "#2a2018", .28), ("#d8e4dc", "FOG AGAIN", "BebasNeue", "#4a5a62", .28),
                                  ("#26303a", "go around back", "CaveatBrush", "#e9dfc4", .25), ("#f2efe6", "THE CAT IS FINE", "Righteous", "#2a2a2c", .20), ("#8a2a34", "WINE O'CLOCK", "Limelight", "#f0dcb0", .30), ("#cfe0c4", "grow, please", "Pacifico", "#2f5a34", .24), ("#ffffff", "", "Lobster", "#ffffff", .3)])
        m = Mat("canvas", c, .8, wear=0, dirt=.2, var=.02, fade=.15, cut=True, scale=.6)
        if n == 9:
            cloth(k, fn, PRIDE, m, False, 6, 12)
        else:
            k.grid(fn, 7, 10, m)
        q = W / H
        dot = lambda x, y, r, c, o=.0014, e=1.0, N=12: sewn(k, fn, ring(x, y, r, r * q * e, N), m.but(tint=c), o)      # noqa: E731
        if n == 0:
            for i in range(3):
                x, y = .25 + .25 * i, .64 + .07 * (i % 2)
                sewn(k, fn, [(x - .01, .42), (x + .01, .42), (x + .008, y), (x - .008, y)], m.but(tint="#3f6a34"), .001)
                sewn(k, fn, star(x, y, .13, .13 * q, 8, .55, 10 * i), m.but(tint=("#c8452e", "#d99a2e", "#b8506a")[i]), .002), dot(x, y, .045, "#5a3418", .003)
        elif n == 1:
            dot(.5, .74, .19, "#e8b83a"), sewn(k, fn, star(.5, .74, .30, .30 * q, 12, .66), m.but(tint="#d98a2a"), .0008)
        elif n in (2, 8):
            for i in range(4):
                x = .2 + .2 * i
                sewn(k, fn, [(x - .012, .34), (x + .012, .34), (x + .010, .60 + .05 * (i % 2)), (x - .010, .60 + .05 * (i % 2))], m.but(tint="#5f8a3f"), .001)
                for s in (-1, 1):
                    sewn(k, fn, np.array(ring(x + s * .055, .56 + .06 * (i % 2), .06, .035, 8)), m.but(tint="#4f7a38"), .0016)
            if n == 2:
                for i in range(4):
                    dot(.2 + .2 * i, .70 + .05 * (i % 2), .065, ("#c8372c", "#e8762a", "#8a3a6a", "#d9a92e")[i], .002)
        elif n == 3:
            for x, y, r in ((.32, .72, .15), (.68, .58, .12), (.62, .86, .09)):
                dot(x, y, r, "#2a2018", .0014, .72), dot(x - r * .1, y, r * .55, "#f0d060", .002, .95), dot(x + r * .3, y + r * .6, r * .6, "#eef2f2", .0026, .6), dot(x - r * .3, y + r * .6, r * .55, "#e2eaea", .0026, .6)
        elif n == 4:
            for i, (x, y, r) in enumerate(((.35, .66, .20), (.60, .72, .24), (.78, .62, .16), (.22, .58, .14))):
                dot(x, y, r, ("#f4f4f0", "#eceeec", "#f4f4f0", "#e2e6e6")[i], .001 + .0006 * i, .8)
        elif n == 6:
            dot(.5, .60, .19, "#2a2a2c", .0012, 1.15), dot(.5, .77, .13, "#2a2a2c", .0018)
            for s in (-1, 1):
                sewn(k, fn, [(.5 + s * .11, .80), (.5 + s * .13, .90), (.5 + s * .04, .85)], m.but(tint="#2a2a2c"), .0018), dot(.5 + s * .05, .78, .022, "#c8d050", .0026)
        elif n in (5, 7):
            dot(.5, .70, .20, "#e9dfc4" if n == 5 else "#6a1420", .001, 1.0), dot(.58, .74, .17, c, .0018, 1.0) if n == 5 else sewn(k, fn, [(.47, .50), (.53, .50), (.515, .60), (.485, .60)], m.but(tint="#f0dcb0"), .002)
        if t:
            ww = t.split() if len(t) > 9 else [t]
            for j, l in enumerate(ww[:4]):
                lettered(k, fn, W, H, l, f, (.075, .062, .045, .032)[len(ww[:4]) - 1], ink, .5, z + (len(ww) / 2 - .5 - j) * (0, .185, .135, .088)[len(ww[:4]) - 1], W * .84)


# ------------------------------------------------------------------ on the hills
def routed(k, t, font, s, x, y, z, w=None, c="#e8dcb8"):
    """letters cut into wood and painted"""
    words(k, t, font, s, c, x, y, z, w, deep=.0008)


@kind("trail_sign", 9, {}, "trail", scale=(1, 1), budget=5200, coarse=420)
def trail_sign(k):
    """0 to 2 posts of redwood with a name and an arrow, 3 the board at the gate, 4 a slat of brown plastic with pictures, 5 stay on the trail, 6 three arms on a post, 7 poison oak, 8 coyotes"""
    n = k.n
    if n in (0, 1, 2):
        H, a = k.each([1.15, .95, 1.3]), .14
        t = k.each([("QUAIL LOOP", "0.6 MI"), ("RIDGE TRAIL", "SUMMIT"), ("EUCALYPTUS STEPS", "GLEN")])
        with k.at(rz=k.u(-6, 6), rx=k.u(-2.5, 2.5)):
            k.box((0, 0, H / 2), (a, a, H), REDWOOD, .006, taper=1.0)
            k.prism([(-a / 2, -a / 2), (a / 2, -a / 2), (a / 2, a / 2), (-a / 2, a / 2)], H - .001, H + .012, REDWOOD.but(tint="#6a4a38"), .004)
            for i, c in enumerate(t[0].replace(" ", "") if n != 2 else "STEPS"):
                routed(k, c, "BarlowCondensed-Bold", .070, 0, -a / 2 - .001, H - .10 - i * .075)
            for s, e in ((-1, 0), (1, 0)):
                with k.at(rz=90 * s):
                    routed(k, t[1], "BarlowCondensed-Bold", .045, 0, -a / 2 - .001, H - .12, .12)
                    with k.at(0, -a / 2 - .0014, H - .22, rx=90):
                        k.prism(np.array([(-.045, -.012), (.01, -.012), (.01, -.034), (.05, 0), (.01, .034), (.01, .012), (-.045, .012)]) * [-s, 1], 0, .0016, Mat("paint", "#e8dcb8", .6, wear=.3), 0)
    elif n == 3:
        W, H = 1.7, .62
        for s in (-1, 1):
            k.box((s * W * .42, .06, .82), (.12, .12, 1.64), REDWOOD, .008)
        for i in range(3):
            k.box((k.u(-.008, .008), -.015, .86 + i * H / 3), (W + k.u(-.02, .02), .05, H / 3 - .006), REDWOOD.but(tint=("#7a5540", "#81604a", "#745040")[i]), .006)
        routed(k, "GOAT HILL", "AlfaSlabOne", .17, 0, -.042, 1.27, 1.45), routed(k, "OPEN SPACE", "BarlowCondensed-Bold", .13, 0, -.042, 1.065, 1.2)
        routed(k, "DOGS ON LEASH  ·  NO FIRES  ·  CLOSES AT 10", "BarlowCondensed-Bold", .055, 0, -.042, .86, 1.45, "#d8c48a")
        for s in (-1, 1):
            for z in (.86, 1.27):
                screw(k, (s * W * .42, -.041, z), (0, -1, 0), .011, GALV)
    elif n == 4:
        with k.at(rx=k.u(-3, 3)):
            m = Mat("plastic", "#5a3a26", .6, wear=.2, dirt=.4, fade=.3)
            k.grid(lambda u, v: np.column_stack([(u - .5) * .095, .010 * (1 - (2 * u - 1) ** 2) * -1, v * 1.12]), 6, 6, m, thick=.005)
            for i, (c, t) in enumerate((("#e9e6dc", "walk"), ("#e9e6dc", "bike"), ("#c8372c", "NO"))):
                with k.at(0, -.0142, 1.0 - i * .115, rx=90):
                    k.box((0, 0, 0), (.072, .085, .0012), Mat("plastic", ("#e9e6dc", "#e9e6dc", "#e9e6dc")[i], .5, wear=0, dirt=.2), 0)
                with k.at(0, -.0155, 1.0 - i * .115):
                    if i == 0:
                        k.lathe([(0, 0), (.008, .001), (0, .002)], BLACK, 10, c=(0, 0, .027)), k.tube([(0, -.001, .016), (0, -.001, -.004), (-.014, -.001, -.032)], .0042, BLACK, 4), k.tube([(0, -.001, -.004), (.012, -.001, -.032)], .0042, BLACK, 4), k.tube([(-.013, -.001, .0), (0, -.001, .014), (.014, -.001, .002)], .003, BLACK, 4)
                    elif i == 1:
                        for s in (-1, 1):
                            k.tube(circle(.013, 12) @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]) + [s * .018, -.001, -.012], .0024, BLACK, 4, closed=True, up=(0, 1, 0))
                        k.tube([(-.018, -.001, -.012), (-.006, -.001, .010), (.012, -.001, .010), (0, -.001, -.012), (-.006, -.001, .010)], .0026, BLACK, 4)
                    else:
                        words(k, "NO", "ArchivoBlack", .026, "#1b1b1d", 0, 0, .014, .05), words(k, "FIRES", "ArchivoBlack", .017, "#c8372c", 0, 0, -.018, .06)
            words(k, "1.2 MI", "BarlowCondensed-Bold", .03, "#e9e6dc", 0, -.0145, .61, .075)
    elif n in (5, 7, 8):
        W, H, c, z = {5: (.34, .42, "#4a3020", 1.02), 7: (.30, .40, "#e8c21e", 1.1), 8: (.42, .46, "#5a3a22", 1.35)}[n]
        with k.at(rx=k.u(-3, 3), rz=k.u(-5, 5)):
            k.box((0, .028 if n != 8 else .049, (z + H / 2) / 2), (.05, .05, z + H / 2) if n != 8 else (.09, .09, z + H / 2), GALV if n == 7 else POSTWOOD, .004)
            with k.at(0, 0, z, rx=90):
                k.prism(rrect(W, H, .018), 0, .003, Mat("paint", c, .45, .2, wear=.25, dirt=.35, fade=.2), .0006)
                k.prism(rrect(W - .018, H - .018, .012), .0031, .0034, Mat("paint", "#efe7d2" if n != 7 else "#1b1b1d", .5, wear=.1), 0), k.prism(rrect(W - .026, H - .026, .010), .0033, .0038, Mat("paint", c, .45, wear=.15, dirt=.3, fade=.2), 0)
            L = {5: [("STAY ON", .05), ("THE TRAIL", .05), ("tiny butterflies are", .024), ("trying to live here", .024)], 7: [("POISON", .06), ("OAK", .07), ("leaves of three", .025), ("let it be", .025)], 8: [("COYOTES", .066), ("LIVE HERE TOO", .042), ("keep dogs on a leash", .026), ("don't feed, don't run", .026), ("go away LOUD", .034)]}[n]
            y = H / 2 - .055
            for t, s in L:
                words(k, t, "BarlowCondensed-Bold" if s > .03 else "BarlowCondensed-Medium", s * 1.3, "#efe7d2" if n != 7 else "#1b1b1d", 0, -.0046, z + y - s * .4, W * .86)
                y -= s * 1.42 + .008
            for s in (-1, 1):
                screw(k, (0, -.005, z + s * (H / 2 - .02)), (0, -1, 0), .006, GALV)
    else:
        H = 2.25
        k.box((0, 0, H / 2), (.13, .13, H), REDWOOD, .008), k.lathe([(.075, 0), (.05, .035), (0, .055)], REDWOOD, 4, c=(0, 0, H), a0=45, sharp=20)
        for i, (t, a, z) in enumerate((("LOOKOUT", 12, 1.98), ("GLEN ST GATE", 160, 1.78), ("SPRING HOUSE", -62, 1.58))):
            with k.at(0, 0, z, rz=a):
                with k.at(.36, -.082, 0, rx=90):
                    k.prism([(-.36, -.075), (.30, -.075), (.39, 0), (.30, .075), (-.36, .075)], -.018, .018, REDWOOD.but(tint=("#81604a", "#765440", "#7c5a46")[i]), .004)
                routed(k, t, "BarlowCondensed-Bold", .085, .32, -.101, .002, .60)
                with k.at(.36, -.064, 0, rz=180):
                    routed(k, t, "BarlowCondensed-Bold", .085, .04, -.0012, .002, .60)


SPHERE = {}


def sphere(n):
    """a ball of 20 n n triangles that are all about as large"""
    if n not in SPHERE:
        g = (1 + 5 ** .5) / 2
        P = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)])
        T = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        V, F = [], []
        ix = {(i, j): i * (n + 1) - i * (i - 1) // 2 + j for i in range(n + 1) for j in range(n + 1 - i)}
        for t in T:
            o = len(V) * len(ix)
            V.append(np.array([(P[t[0]] * (n - i - j) + P[t[1]] * i + P[t[2]] * j) / n for i, j in ix]))
            F += [(o + ix[i, j], o + ix[i + 1, j], o + ix[i, j + 1]) for i in range(n) for j in range(n - i)]
            F += [(o + ix[i + 1, j], o + ix[i + 1, j + 1], o + ix[i, j + 1]) for i in range(n - 1) for j in range(n - 1 - i)]
        V = np.concatenate(V)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        _, one, all_ = np.unique(np.round(V, 5), axis=0, return_index=True, return_inverse=True)
        SPHERE[n] = V[one], all_.reshape(-1)[np.array(F)]
    return SPHERE[n]


def rock(k, size, seed, tones, beds=0.0, tilt=0.0, sharp=40, tris=1500, worn=0.0, layer="soil"):
    """a rock: a lump that broke along flat faces, each of them again in steps, and then weathered; a third of it lies in the ground.
    beds: how thick the layers of a chert are, in metres; worn: 1 = rolled round by a river"""
    r = np.random.default_rng(seed)
    size = np.asarray(size, float)
    N = r.normal(0, 1, (22, 3))
    N[:, 2] = N[:, 2] * .7 + .25
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    far = r.uniform(.60, .95, 22) + .25 * worn
    ti, az = math.radians(tilt), r.uniform(0, TAU)
    bed = np.array([math.sin(ti) * math.cos(az), math.sin(ti) * math.sin(az), math.cos(ti)])
    D, F = sphere(26 if k.lod else 52 if tris > 2500 else 36)
    warp = D + .22 * vnoise3(D, .9, seed + 3, 2)
    q = np.maximum(warp @ N.T, 1e-6)
    step = np.stack([np.floor(4 * vnoise(D + 9 * i, .55, seed + 40 + i, 2)) for i in range(4)], -1)[:, np.arange(22) % 4]      # a face is a flight of low steps
    R = np.minimum(1.0, (far * (1 + (1 - worn) * (.055 if beds else .028) * (step - 1.5)) / q).min(1))
    P = D * R[:, None] * size / 2
    m = size.max()

    def layers(P):
        """number of the bed, and how far into it 0..1"""
        s = (P @ bed) / max(beds, 1e-3) + .9 * vnoise(P, m * .45, seed + 5, 2) * m * .2 / max(beds, 1e-3)
        i = np.floor(s)
        return i, s - i
    if beds:       # some layers are harder than others: they stand out, with a joint between them
        i, f = layers(P)
        w = vnoise(np.column_stack([i * 3.7, i * 0, P @ np.cross(bed, [0, 1, .2]) * 1.4]), 1.0, seed + 8, 1)
        P = P * (1 + (.11 * (w - .5) - .035 * np.exp(-(np.minimum(f, 1 - f) / .10) ** 2)) * np.minimum(1, .9 / m))[:, None]
    P += D * ((vnoise(P, .30, seed + 6, 3) - .5) * .075 * (1 - .6 * worn) * m ** .5 + (vnoise(P, .07, seed + 7, 2) - .5) * .022 * (1 - .8 * worn))[:, None]
    P[:, 2] += size[2] * .20
    flat = P[:, 2] > -.12 * size[2] - .06                                                                                   # what lies deeper nobody sees
    F = F[flat[F].any(1)]
    use = np.unique(F)
    ix = np.zeros(len(P), int)
    ix[use] = np.arange(len(use))
    P, F = P[use], ix[F]
    n = tris if not k.lod else max(120, tris // 6)
    V, T, _ = _decimate(P, F, None, min(1.0, n / len(F)))
    C = [lin(c) for c in tones]

    def tint(V):
        a, b = vnoise(V, m * .3, seed + 11, 3), vnoise(V, .09, seed + 12, 2)
        if beds:
            i, f = layers(V - [0, 0, size[2] * .20])
            h = np.modf(np.abs(np.sin(i * 12.9898 + seed % 97) * 43758.5453))[0]
            c = C[0] * (1 - h[:, None]) + C[1] * h[:, None]
            c = c * (1 - .45 * np.exp(-(np.minimum(f, 1 - f) / .14) ** 2))[:, None]
        else:
            h = np.clip((a - .40) * 4, 0, 1)[:, None]
            c = C[0] * (1 - h) + C[1] * h
        li = (np.clip((vnoise(V, .11, seed + 21, 3) - .56) * 14, 0, 1) * np.clip(V[:, 2] / size[2] * 3 - .3, 0, 1) * (vnoise(V, m * .4, seed + 23) > .42) * (1 - .7 * worn))[:, None]      # lichen, on top
        c = c * (.70 + .5 * a + .22 * b)[:, None] * (1 - li * .7) + C[2] * li * .7
        low = np.clip(1 - V[:, 2] / (.09 * size[2] + .03), 0, 1)[:, None] * .6
        return c * (1 - low) + lin("#4a3f30") * low
    k.add(V, T, Mat(layer, "#ffffff", .92, wear=0, dirt=.2, var=.04, scale=1.5), sharp=sharp, tint=tint)


@kind("boulder", 12, {}, "rock", scale=(.8, 1.25), budget=6500, coarse=620)
def boulder(k):
    """rocks of the hills here: 0 to 3 red chert in thin beds, 4 to 6 greenish serpentine, 7 to 9 grey sandstone with lichen, 10 round river boulders of a garden, 11 a flat one to sit on"""
    n, r = k.n, k.r
    kindof = 0 if n < 4 else 1 if n < 7 else 2 if n < 10 else 3
    tones = [("#573a30", "#79594b", "#8f8a70"), ("#5e655c", "#7f867a", "#a09c78"), ("#8a857a", "#a39c8c", "#a8a878"), ("#8f8b82", "#a8a298", "#8f9478")][kindof]
    for i in range(k.each([1, 2, 1, 3, 1, 2, 1, 1, 3, 2, 3, 1])):
        s = k.each([1.5, 1.2, 2.1, 1.0, 1.4, 1.1, 1.9, 1.6, .95, 1.3, .7, 1.7]) * (.62 ** i) * r.uniform(.9, 1.1)
        a = 2.4 * i + n
        d = 0 if i == 0 else s * 1.25 + .35 * i
        with k.at(d * math.cos(a), d * math.sin(a), 0, rz=r.uniform(0, 360)):
            f = k.each([.75, .7, .62, .8, .7, .8, .62, .66, .8, .7, .72, .34])
            rock(k, (s, s * r.uniform(.62, .85), s * f), int(r.integers(1 << 20)), tones, k.each([.09, .06, .11, .07, 0, 0, 0, 0, 0, 0, 0, 0]), r.uniform(12, 65), 34 if kindof < 3 else 80,
                 5200 // (1, 2, 3)[k.each([1, 2, 1, 3, 1, 2, 1, 1, 3, 2, 3, 1]) - 1] if i == 0 else 1300, 0 if kindof < 3 else .9 if n % 12 == 10 else .45, "concrete" if n % 12 == 10 else "soil")


@kind("tree_stump", 6, {}, "wood", scale=(.85, 1.15), budget=5200, coarse=420)
def tree_stump(k):
    """what is left of a cypress, a pine or a gum: rings on the cut, a step where the wood broke, roots that run out"""
    n, sd = k.n, k.seed % 9973
    R, H = k.each([.36, .28, .46, .24, .40, .32]), k.each([.34, .52, .26, .20, .62, .40])
    bark = lin(k.each(["#6a5444", "#5a4a3e", "#8f7f70", "#6a5444", "#7a6a5c", "#4f4238"]))
    roots = [(a + k.u(-.3, .3), k.u(.5, 1.0)) for a in np.linspace(0, TAU, k.each([5, 4, 6, 4, 5, 5]), endpoint=False)]

    def prof(a, z):
        d = np.zeros_like(a)
        for q, w in roots:
            d += w * np.exp(-(np.angle(np.exp(1j * (a - q))) / .30) ** 2)
        P = np.column_stack([np.cos(a), np.sin(a), z * 1.2])
        return R * (.90 + .16 * vnoise(P, .7, sd, 2) + .035 * np.sin(a * 23 + 4 * vnoise(P, .5, sd + 1)) + .75 * d * np.exp(-z / .10) + .16 * np.exp(-z / .22))

    def wall(u, v):
        a, z = u * TAU, v ** 1.5 * H
        q = prof(a, z)
        return np.column_stack([q * np.cos(a), q * np.sin(a), z + (v > .99) * .012 * np.sin(a * 2 + n)])
    k.grid(wall, 46, 9, Mat("wood_grey", "#ffffff", .95, wear=0, dirt=.3, var=.04), closed_u=True, sharp=70, solid=True, tint=lambda u, v: bark * (.6 + .75 * vnoise(wall(u, v), .07, sd + 3, 2))[:, None])

    def cut(u, v):
        a = u * TAU
        q = prof(a, np.full_like(a, H)) * v * .985
        return np.column_stack([q * np.cos(a), q * np.sin(a), H + .012 * np.sin(a * 2 + n) * v - .004 * (v > .96)])
    pale = lin(k.each(["#b8925f", "#a8906a", "#a08a72", "#c09a62", "#94836c", "#b0844f"]))

    def rings(u, v):
        P = cut(u, v)
        w = vnoise(P, .16, sd + 4, 2)
        g = .5 + .5 * np.sin(v * R * 330 + 5 * w)
        ray = np.clip((vnoise(np.column_stack([u * 40, 0 * u, v * .8]), .6, sd + 6) - .66) * 6, 0, 1) * v
        return pale * (.72 + .3 * g * .5 + .25 * w - .45 * ray)[:, None]
    k.grid(cut, 40, 15, Mat("wood_grey", "#ffffff", .9, wear=0, dirt=.35, var=.03), closed_u=True, solid=True, tint=rings)
    if n in (0, 4):      # fungi on one side
        for i in range(6):
            a, z = k.u(-.5, .6) + n, H * k.u(.2, .85)
            q = float(prof(np.array([a]), np.array([z]))[0])
            with k.at(q * math.cos(a) * .97, q * math.sin(a) * .97, z, rz=math.degrees(a)):
                k.lathe([(0, .014), (.05, .010), (.062, .0), (.04, -.008), (0, -.010)], Mat("fleece", k.pick(["#c9a878", "#b08a58", "#d8c4a0"]), .8, wear=0, dirt=.1, scale=.4), 12, sy=.8, sharp=80)


@kind("fallen_log", 7, {}, "wood", scale=(.9, 1.1), budget=5200, coarse=460)
def fallen_log(k):
    """a trunk that lies about: some sawn at both ends and laid along a path, one worn smooth by children, one old and hollow"""
    n, sd = k.n, k.seed % 9973
    L, R = k.each([2.8, 3.4, 1.7, 2.2, 3.0, 1.3, 2.4]), k.each([.24, .19, .30, .26, .21, .22, .33])
    bark = lin(k.each(["#6a5444", "#8f7f70", "#a48c70", "#5a4a3e", "#7a6a5c", "#94836c", "#5f5044"]))
    bare = n in (2, 5)
    P = spline([(-L / 2, 0, 0), (-L * .2, k.u(-.08, .08), 0), (L * .2, k.u(-.10, .10), 0), (L / 2, k.u(-.04, .04), 0)], 7)

    def body(u, v):
        a, i = u * TAU, v * (len(P) - 1)
        c = np.column_stack([np.interp(i, np.arange(len(P)), P[:, j]) for j in range(3)])
        q = np.column_stack([np.cos(a) * 1.0, v * L * 2.0, np.sin(a)])
        rr = R * (1 - .16 * v) * (.92 + .16 * vnoise(q, .8, sd, 2) + (0 if bare else .05) * np.abs(np.sin(a * 9.5 + 5 * vnoise(q, .6, sd + 1))) + (0 if bare else .05) * (vnoise(q * [1, .25, 1], .16, sd + 6, 2) - .5) + (.10 * np.exp(-((np.angle(np.exp(1j * (a - sd))) / .5) ** 2 + ((v - .35 - .3 * (sd % 2)) * L / .16) ** 2))))
        z = rr * np.sin(a)
        return c + np.column_stack([0 * a, rr * np.cos(a), np.maximum(z, -R * .82) + R * .82])
    k.grid(body, 66 if not bare else 40, 26, Mat("wood_grey" if not bare else "wood", "#ffffff", .92 if not bare else .7, wear=0, dirt=.35, var=.04), closed_u=True, solid=True, sharp=75,
           tint=lambda u, v: bark * (.62 + .7 * vnoise(body(u, v) * [.35, 1, 1], .08, sd + 3, 2))[:, None])
    pale = lin(k.each(["#b8925f", "#a08a72", "#b89a70", "#8a6a48", "#94836c", "#b0905f", "#6a5038"]))
    for e in (0, 1):
        def end(u, v, e=e):
            p = body(u, np.full_like(u, float(e)))
            c = p.mean(0)
            q = c + (p - c) * v[:, None] * .99
            q[:, 0] += (1 if e else -1) * (.006 * np.sqrt(1 - v) - (.10 * (1 - v) ** 2 if n == 6 else 0))
            return q
        k.grid(end, 66 if not bare else 40, 6, Mat("wood_grey", "#ffffff", .9, wear=0, dirt=.35, var=.03), closed_u=True, solid=True, tint=lambda u, v, end=end: pale * (.70 + .22 * (.5 + .5 * np.sin(v * R * 330 + 4 * vnoise(end(u, v), .12, sd))) + .25 * vnoise(end(u, v), .1, sd + 9))[:, None])
    for i in range(k.each([2, 3, 0, 3, 2, 0, 1])):      # stubs of branches
        x, a = k.u(-.35, .35) * L, k.u(.3, 2.6)
        c = np.array([x, R * math.cos(a) * .8, R * .82 + R * math.sin(a) * .8])
        d = np.array([k.u(-.4, .4), math.cos(a), math.sin(a)])
        k.tube([c, c + d * k.u(.12, .28)], np.array([.05, .038]) * k.u(.7, 1.2), Mat("wood_grey", bark * .9, .95, wear=0, dirt=.3), 9)


@kind("split_rail", 5, {}, "fence", scale=(1, 1), budget=5200, coarse=460)
def split_rail(k):
    """3 m of fence along a path: two rails of split cedar in a post, x along it, a post at each end only on the left (the next piece brings the other)"""
    L, n = 3.0, k.n
    c = k.each(["#8f8271", "#7d6f5e", "#9a8d7c", "#80664f", "#8a8272"])
    m = Mat("wood_grey", c, .95, wear=0, dirt=.4, var=.12)

    def rail(a, b, w, t, sd):
        def fn(u, v):
            q = u * TAU
            sh = np.sign(np.cos(q)) * np.abs(np.cos(q)) ** .55, np.sign(np.sin(q)) * np.abs(np.sin(q)) ** .55
            s = 1 - .55 * np.clip(np.abs(2 * v - 1) - .86, 0, 1) / .14
            c = a + np.outer(v, b - a)
            j = vnoise(np.column_stack([np.cos(q), v * 5, np.sin(q)]), .7, sd, 2) - .5
            return c + np.column_stack([0 * v, sh[0] * t / 2 * s * (1 + .5 * j), sh[1] * w / 2 * s * (1 + .6 * j) + .05 * np.sin(v * 2.6 + sd) * .5 - .012 * np.sin(v * math.pi)])
        k.grid(fn, 10, 10, m, closed_u=True, solid=True, sharp=38)
    H = 1.0
    k.box((-L / 2, 0, H / 2), (.13, .14, H), m, .012, div=(1, 1, 3), taper=.94)
    for i, z in enumerate((.40, .80) if n != 3 else (.28, .55, .84)):
        rail(np.array([-L / 2 - .07, k.u(-.02, .02), z + k.u(-.02, .02)]), np.array([L / 2 + .06, k.u(-.02, .02), z + k.u(-.03, .03)]), .125, .065, i * 7 + n * 31 + k.seed % 97)
    if n == 4:      # one rail has come down
        rail(np.array([-L * .30, -.10, .60]), np.array([L * .42, -.28, .05]), .11, .06, 77)


@kind("park_grill", 4, {"park": 3}, "park", scale=(1, 1), budget=4800, coarse=420)
def park_grill(k):
    """a box of thick steel on a post, black from many Sundays"""
    n = k.n
    m = Mat("rust", "#3a322c", .75, .5, wear=.5, dirt=.6)
    k.tube([(0, 0, -.02), (0, 0, .72)], .037, m, 12), k.box((0, 0, .73), (.18, .18, .012), m, .002)
    k.prism(circle(.17, 18)[:, :2], -.01, .035, Mat("concrete", "#a09c94", .9, wear=.3, dirt=.6), .008)
    with k.at(0, 0, .74, rz=k.u(0, 360)):
        W, D, H = .50, .38, .25
        for x, y, w, d in ((0, D / 2, W, .006), (-W / 2, 0, .006, D), (W / 2, 0, .006, D)):
            k.box((x, y, H / 2), (w + .004, d, H), m, .001)
        k.box((0, 0, .003), (W, D, .006), m, 0), k.box((0, -D / 2, .05), (W, .006, .10), m, .001)
        k.box((0, 0, .012), (W * .92, D * .9, .014), Mat("soil", "#6a6660", .95, wear=0, dirt=0), .004)      # ash
        z = .17 + .03 * (n % 2)
        for x in np.linspace(-W / 2 + .03, W / 2 - .03, 13):
            k.tube([(x, -D / 2 - .01, z), (x, D / 2 - .01, z)], .005, m, 5, detail=int(x * 100) % 2 == 0)
        for y in (-D / 2 - .008, D / 2 - .02):
            k.tube([(-W / 2 + .01, y, z - .006), (W / 2 - .01, y, z - .006)], .006, m, 5)
        for s in (-1, 1):
            k.tube([(s * .15, -D / 2 - .01, z), (s * .15, -D / 2 - .16, z + .02)], .006, m, 5), k.tube(np.array([(0, 0, 0), (0, -.10, .012)]) + [s * .15, -D / 2 - .07, z + .009], .013, CHROME.but(rough=.5, dirt=.6), 7)
        if n in (1, 3):
            for i in range(7):
                with k.at(k.u(-.16, .16), k.u(-.1, .1), .032, rx=k.u(0, 90), rz=k.u(0, 90)):
                    k.box((0, 0, 0), (.045, .045, .03), Mat("soil", k.pick(["#1b1a1a", "#8f8b86", "#2a2826"]), .95, wear=0, dirt=0), .010)
        if n == 2:      # somebody's paper plate
            k.lathe([(0, .002), (.08, .003), (.115, .016), (.113, .018), (.08, .006), (0, .005)], Mat("paper", "#efece4", .8, wear=0, dirt=.3), 20, c=(.02, -.02, z + .006))


@kind("dog_station", 5, {"park": 2}, "park", scale=(1, 1), budget=4600, coarse=420)
def dog_station(k):
    """bags for dogs on a post, with a bin or without"""
    n = k.n
    c = Mat("paint", k.each(["#1f4a34", "#1f4a34", "#22508a", "#6a4a2c", "#2a2c2e"]), .4, wear=.3, dirt=.4)
    k.box((0, .03, 1.0), (.05, .05, 2.0), GALV if n % 2 else c, .002)
    with k.at(0, 0, 1.72, rx=90):
        k.prism(rrect(.30, .42, .02), 0, .0025, c, .0005), k.prism(rrect(.28, .40, .016), .0026, .003, Mat("paint", "#eef0ea", .5, wear=.1, dirt=.2), 0)
    ink = "#1f4a34" if n < 2 else "#22508a" if n == 2 else "#4a3018"
    with k.at(0, -.0034, 1.80):      # a dog, in a few strokes
        d = Mat("paint", ink, .5, wear=.1)
        with k.at(rx=90):
            k.prism([(-.075, -.03), (-.075, .02), (-.085, .05), (-.07, .035), (.045, .035), (.055, .062), (.07, .066), (.10, .048), (.10, .034), (.072, .026), (.062, -.03), (.046, -.03), (.044, -.004), (-.05, -.004), (-.058, -.03)], 0, .0008, d, 0)
    words(k, "PLEASE", "ArchivoBlack", .036, ink, 0, -.0034, 1.70, .22), words(k, "PICK UP", "ArchivoBlack", .048, ink, 0, -.0034, 1.65, .25), words(k, k.each(["thank you!", "every time", "no, really", "all of it", "we can see you"]), "CaveatBrush", .036, ink, 0, -.0034, 1.59, .24)
    k.box((0, -.05, 1.33), (.17, .10, .30), c, .008), k.box((0, -.102, 1.24), (.11, .006, .022), BLACK, .001)
    k.grid(lambda u, v: np.column_stack([(u - .5) * .07 * (1 + .3 * np.sin(v * 5)), -.108 - .01 * np.sin(v * 4 + u * 3), 1.24 - v * .10]), 3, 5, Mat("film", "#3f7a4a" if n < 3 else "#1d1e20", .4, wear=0, dirt=.05, cut=True))
    words(k, "BAGS", "ArchivoBlack", .04, "#eef0ea", 0, -.1012, 1.37, .12)
    if n != 3:
        z0 = .34
        k.lathe([(0, 0), (.175, 0), (.19, .02), (.19, .52), (.196, .53), (.196, .56), (.12, .60), (0, .61)], c, 22, c=(0, -.18, z0))
        k.box((0, -.02, z0 + .3), (.12, .08, .04), GALV, .002)
        k.lathe([(0, .0), (.09, .004), (.09, .012), (0, .012)], BLACK, 18, c=(0, -.18, z0 + .598))


@kind("map_board", 6, {"park": 1}, "park", scale=(1, 1), budget=6500, coarse=620)
def map_board(k):
    """the board at the way in: a map of the park under a little roof or on two posts, and what is on this week"""
    n = k.n
    W, H, z = k.each([1.5, 1.2, 1.8, 1.1, 1.4, 1.6]), k.each([1.0, .85, 1.0, .75, .9, 1.0]), 1.42
    roof = n in (0, 2, 5)
    wood = REDWOOD.but(tint=k.each(["#7d5a44", "#5a4a3a", "#6a4a34", "#3a3c3e", "#4a5a48", "#80644a"])) if n != 3 else IRON
    for s in (-1, 1):
        top = 1.12 if n in (1, 3) else z + H / 2 + .25
        k.box((s * (W / 2 + .06), .03, top / 2), (.11, .11, top), wood, .006)
    if n in (1, 3):      # it leans back like a desk
        fr = k.at(0, 0, .98, rx=-48)
    else:
        fr = k.at(0, 0, z)
    with fr:
        k.box((0, .02, 0), (W, .05, H), wood, .005)
        k.box((0, -.007, 0), (W - .10, .008, H - .10), Mat("paper", "#e9e2cc", .6, wear=0, dirt=.15), 0)
        w, h = (W - .14) * (.62 if n in (0, 2, 5) else 1), H - .14
        x0 = -(W - .14) / 2 + w / 2
        r = np.random.default_rng(40 + n)

        def blot(cx, cy, a, b, c, o, sd):
            t = np.arange(26) / 26 * TAU
            q = 1 + .28 * np.sin(t * 2 + sd) + .16 * np.sin(t * 3 + 2 * sd) + .06 * np.sin(t * 7 + sd)
            P = np.column_stack([np.clip(cx + a * q * np.cos(t), -w / 2, w / 2), np.clip(cy + b * q * np.sin(t), -h / 2, h / 2)])
            with k.at(x0, -.0113 - o, 0, rx=90):
                k.prism(P, 0, .0004, Mat("paper", c, .6, wear=0, dirt=.1), 0)
        blot(0, 0, w * .42, h * .40, "#b9cc98", 0, n + .4), blot(w * .1, h * .06, w * .24, h * .22, "#a3bd84", .0006, n + 1.3), blot(w * .12, h * .1, w * .13, h * .11, "#8fae74", .0012, n + 2)
        if n % 2 == 0:
            blot(-w * .22, -h * .20, w * .11, h * .08, "#8fc0d4", .0018, 3)
        for i, c in enumerate(("#c8372c", "#2f5f9c", "#d98a2a")):      # the trails
            t = np.linspace(0, 1, 26)
            P = np.column_stack([x0 + w * (-.36 + .72 * t), 0 * t - .0135 - .0003 * i, h * (.24 - .2 * i) * np.cos(t * 3 + i) + h * .08 * np.sin(t * 11 + i * 2 + n)])
            k.tube(P, .0026, Mat("paint", c, .5, wear=0, dirt=.05), 3, flat=.3, caps=False)
        for i in range(7):
            k.box((x0 + w * r.uniform(-.34, .34), -.0142, h * r.uniform(-.3, .3)), (.022, .001, .022), Mat("paint", k.pick(["#2a4a34", "#c8372c", "#1f3d6a"]), .5, wear=0), 0)
        words(k, k.each(["Goat Hill Park", "THE GLEN", "Quail Commons", "STAIRS 1 TO 114", "Wind Meadow", "CYPRESS GREEN"]), k.each(["Lobster", "BebasNeue", "DMSerifDisplay"]), .085, "#2a4a34", x0, -.0142, h / 2 - .05, w * .8, deep=.0006)
        with k.at(x0 + w * .40, -.0142, -h * .38, rx=90):
            k.prism([(0, .05), (.016, -.02), (0, -.008), (-.016, -.02)], 0, .0006, Mat("paint", "#1b1b1d", .5, wear=0), 0)
        words(k, "you are here, probably", "CaveatBrush", .045, "#c8372c", x0 - w * .12, -.0142, -h * .42, w * .5, deep=.0005)
        if w < W - .2:      # notices beside the map
            xs = x0 + w / 2 + (W - .14 - w) / 2 + .01
            for i, (c, t) in enumerate((("#f4f1e8", "WEED PULL SAT 9"), ("#f3dc6a", "LOST: one glove"), ("#cfe0ea", "OWL WALK FRI"), ("#f4f1e8", "FOUND: same glove"))):
                y = h / 2 - .13 - i * .19
                if y < -h / 2 + .06:
                    break
                with k.at(xs + r.uniform(-.02, .02), -.0128, y, ry=r.uniform(-4, 4)):
                    k.box((0, 0, 0), (.20, .0012, .16), Mat("paper", c, .8, wear=0, dirt=.15), 0)
                    a, b = t.split(" ", 1)
                    words(k, a, "ArchivoBlack", .030, "#26282a", 0, -.0008, .034, .17, deep=.0004), words(k, b, "CaveatBrush", .034, "#26282a", 0, -.0008, -.022, .17, deep=.0004)
    if roof:
        zt = z + H / 2 + .22
        for s in (-1, 1):
            with k.at(0, .03, zt + .10, rx=s * 32):
                k.box((0, s * .24, 0), (W + .42, .50, .03), Mat("wood_grey", "#6f6456", .95, wear=0, dirt=.5, var=.12), .004, div=(6, 1, 1))


# ------------------------------------------------------------------ in the allotments
@kind("bee_hive", 6, {"roof": .2, "yard": .5}, "garden", scale=(1, 1), budget=5200, coarse=460)
def bee_hive(k):
    """boxes stacked on blocks: white, pastel, or one left as wood; two of them stand in a pair"""
    n = k.n
    for j in range(2 if n in (2, 5) else 1):
        with k.at((j - .5) * .75 if n in (2, 5) else 0, k.u(-.04, .04), 0, rz=k.u(-4, 4)):
            for s in (-1, 1):
                k.box((s * .15, 0, .10), (.20, .40, .20), Mat("concrete", "#9a968c", .95, wear=.3, dirt=.5), .006)
            z = .20
            k.box((0, -.03, z + .02), (.42, .58, .04), OAK, .003), k.box((0, -.257, z + .053), (.30, .004, .014), Mat("rubber", "#0b0b0b", 1, wear=0, dirt=0), 0)
            z += .04
            cols = k.each([["#e9e6da"] * 4, ["#c9d8c0", "#e8d9a8", "#c0d0dc", "#e4c4b8"], ["#e9e6da", "#dfe3d0", "#e9e6da"], ["#b0905f"] * 4, ["#8fb0b8", "#e9e6da", "#8fb0b8"], ["#e8c25a", "#e9e6da", "#e8c25a", "#e9e6da"]])
            for i in range(k.each([3, 4, 2, 3, 3, 3]) - j):
                h = .245 if i < 2 else .17
                m = Mat("wood_paint", cols[(i + j) % len(cols)], .55, wear=.45, dirt=.35)
                k.box((0, 0, z + h / 2), (.41, .51, h - .003), m, .003)
                for s, a in ((-1, 0), (1, 0)):
                    k.box((0, s * .2565, z + h * .66), (.11, .003, .022), Mat("rubber", "#2a2420", 1, wear=0, dirt=0), .001)
                z += h
            k.box((0, 0, z + .025), (.45, .55, .05), Mat("steel", "#b4b7b8", .45, wear=.2, dirt=.4), .004)
            with k.at(.05, .04, z + .05, rz=20):
                k.box((0, 0, .035), (.19, .10, .06), Mat("terracotta", "#94523c", .9, wear=.3, dirt=.4), .004)
            for i in range(5):      # a few at the door
                with k.at(k.u(-.13, .13), -.30 + k.u(-.02, .05), .243, rz=k.u(0, 360)):
                    k.box((0, 0, .003), (.012, .005, .005), Mat("fleece", "#8a5a1c", .8, wear=0, dirt=0), .001, detail=True)


@kind("potting_bench", 5, {"yard": 3}, "garden", scale=(.97, 1.03), budget=7600, coarse=700)
def potting_bench(k):
    """a bench for work with pots: shelf below, board with hooks behind, soil spilt on it"""
    n = k.n
    W, D, H = k.each([1.15, 1.35, .95, 1.2, 1.1]), .52, .88
    m = Mat("wood_grey", k.each(["#8f8271", "#a08a6a", "#7d6f5e", "#6f7f78", "#94806a"]), .9, wear=.1, dirt=.45, var=.1)
    for x in (-1, 1):
        for y in (-1, 1):
            h = H if y < 0 else H + .62
            k.box((x * (W / 2 - .04), y * (D / 2 - .035), h / 2), (.07, .045, h), m, .003)
    for i in range(5):
        k.box((k.u(-.004, .004), -D / 2 + .05 + i * (D - .10) / 4, H + .011), (W + .04, .098, .022), m, .002)
    for i in range(4):
        k.box((0, -D / 2 + .08 + i * (D - .16) / 3, .22), (W - .06, .09, .018), m, .002)
    for z in (H + .25, H + .52):
        k.box((0, D / 2 - .02, z), (W, .02, .09), m, .002)
    k.box((0, D / 2 - .10, H + .60), (W + .02, .17, .02), m, .002)
    ter = Mat("terracotta", "#a0573a", .9, wear=.2, dirt=.5)

    def pot(x, y, z, r, lie=None, c=ter, fill=False):
        with k.at(x, y, z, rx=90 if lie is not None else 0, rz=lie or 0) if lie is None else k.at(x, y, z + r, rz=lie, rx=90):
            h = r * 1.9
            k.lathe([(0, 0), (r * .68, 0), (r * .93, h * .8), (r * 1.06, h * .8), (r * 1.06, h), (r * .95, h), (r * .60, h * .1), (0, h * .1)], c, 14)
            if fill:
                k.lathe([(0, h * .86), (r * .96, h * .84)], Mat("soil", "#3a2a1c", .98, wear=0, dirt=0), 12)
    for i in range(4):      # a pile of pots in each other
        pot(-W * .36, D * .02, .23 + i * .035, .085)
    for i in range(3):
        pot(-W * .12, .05, .23 + i * .03, .065, c=ter.but(tint="#8f4a34"))
    k.box((W * .26, 0, .33), (.38, .30, .20), Mat("plastic", "#23262a", .6, wear=.3, dirt=.4), .01)
    pot(W * .34, .10, H + .022, .075, fill=True), pot(W * .18, .12, H + .022, .055, fill=True), pot(-W * .30, .02, H + .022, .07, lie=k.u(40, 130))
    r = np.random.default_rng(n + 5)
    a = np.linspace(0, TAU, 15)[:-1]
    k.grid(lambda u, v: np.column_stack([-W * .06 + .17 * v * np.cos(u * TAU) * (1 + .3 * np.sin(u * TAU * 3 + n)), -.06 + .11 * v * np.sin(u * TAU), H + .023 + .045 * (1 - v ** 2) * (.7 + .5 * vnoise(np.column_stack([u * 5, v * 3, 0 * u]), .5, n))]), 16, 5, Mat("soil", "#3a2a1c", .98, wear=0, dirt=0), closed_u=True, solid=True)
    with k.at(-W * .02, -.10, H + .055, rz=k.u(-60, 40), rx=0):      # trowel
        k.tube([(0, 0, 0), (.13, 0, .012)], .012, Mat("wood", "#a8763a", .6, wear=.3), 8), k.grid(lambda u, v: np.column_stack([-.02 - .15 * v, (u - .5) * .075 * (1 - v ** 3), -.012 * (1 - (2 * u - 1) ** 2) + .004]), 4, 5, CHROME.but(rough=.45, dirt=.6), thick=.002)
    for i in range(4):      # tools on hooks
        x = -W * .36 + i * W * .22
        k.tube([(x, D / 2 - .035, H + .50), (x, D / 2 - .055, H + .495), (x, D / 2 - .055, H + .51)], .002, IRON, 4, detail=True)
        k.tube([(x, D / 2 - .052, H + .49), (x + k.u(-.01, .01), D / 2 - .048, H + .38)], .011, Mat("wood", k.pick(["#a8763a", "#8a5a32", "#c8372c", "#3f7a4a"]), .6, wear=.4), 7)
        k.tube([(x, D / 2 - .048, H + .38), (x, D / 2 - .048, H + .29)], .0035, CHROME.but(rough=.5, dirt=.5), 5)
        if i % 2 == 0:
            for s in (-1, 0, 1):
                k.tube([(x, D / 2 - .048, H + .29), (x + s * .022, D / 2 - .052, H + .27), (x + s * .022, D / 2 - .062, H + .20)], .003, CHROME.but(rough=.5, dirt=.5), 4)
        else:
            k.grid(lambda u, v: np.column_stack([x + (u - .5) * .07 * (1 - v ** 3), D / 2 - .05 - .010 * (1 - (2 * u - 1) ** 2), H + .29 - .12 * v]), 4, 4, CHROME.but(rough=.45, dirt=.6), thick=.002)


@kind("cold_frame", 4, {"yard": 2}, "garden", scale=(.97, 1.03), budget=5200, coarse=520)
def cold_frame(k):
    """a low box with old windows as its lid, lettuce inside"""
    n = k.n
    W, D, a, b = k.each([1.3, 1.6, 1.1, 1.5]), .75, .26, .42
    m = Mat("wood_paint" if n % 2 else "wood_grey", k.each(["#8a7b68", "#dfe0d4", "#7a6a58", "#7f9a94"]), .8, wear=.5, dirt=.5)
    k.box((0, -D / 2, a / 2), (W, .035, a), m, .003), k.box((0, D / 2, b / 2), (W, .035, b), m, .003)
    with k.frame(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
        for s in (-1, 1):
            k.prism([(-D / 2, 0), (D / 2, 0), (D / 2, b), (-D / 2, a)], s * W / 2 - .018, s * W / 2 + .018, m, .002)
    k.box((0, 0, .10), (W - .04, D - .04, .20), Mat("soil", "#3a2a1c", .98, wear=0, dirt=0), 0)
    g = np.random.default_rng(n)
    for i in range(6 if W < 1.4 else 8):
        x, y = -W / 2 + .16 + (i % 4) * (W - .32) / 3, (-.16, .16)[i // 4]
        c = lin(("#7fa04a", "#6a8f3a", "#8a4a4a", "#9ab45a")[g.integers(4)])
        for q in range(9):
            t, r = q * 2.4, .05 + .008 * q
            with k.at(x, y, .20, rz=math.degrees(t)):
                k.grid(lambda u, v: np.column_stack([.01 + r * v * 1.5, (u - .5) * .075 * np.sin(np.clip(v, .08, 1) * 2.6) * (1 + .1 * np.sin(v * 20)), .012 + r * (1.1 - q * .06) * v ** .7 + .006 * np.sin(u * 18 + v * 9)]), 5, 4, Mat("leaf", "#ffffff", .55, wear=0, dirt=.02, cut=True), sharp=180, tint=lambda u, v: c * (.45 + .65 * v - .18 * np.exp(-((u - .5) * 14) ** 2))[:, None])
    th = math.degrees(math.atan2(b - a, D))
    for j in range(2):
        w = W / 2 - .01
        with k.at((j - .5) * W / 2, D / 2, b + .012, rx=th + (0 if j == n % 2 or n == 2 else -34)):
            f = m.but(tint=k.each(["#e4e2d6", "#c9d3cc", "#dcd4c0", "#e8e6dc"]))
            for x in (-w / 2 + .025, w / 2 - .025, 0):
                k.box((x, -D / 2 - .02, .018), (.05 if x else .022, D + .06, .032), f, .003)
            for y in (0.0, -D - .02, -D / 2):
                k.box((0, y - (.02 if y == 0 else 0), .018), (w, .05 if y != -D / 2 else .022, .032), f, .003)
            k.box((0, -D / 2 - .02, .018), (w - .06, D - .02, .004), Mat("film", "#aebcb8", .12, wear=0, dirt=.3), 0)


# ------------------------------------------------------------------ in the yards of schools
@kind("lunch_table", 5, {"playground": 2}, "school", scale=(1, 1), budget=6500, coarse=620)
def lunch_table(k):
    """the long table of a schoolyard with its seats on arms, coated wire or grey board; two have a chess board in them"""
    n = k.n
    L = k.each([2.4, 1.8, 2.4, 1.2, 1.2])
    c = Mat("plastic", k.each(["#22508a", "#1f5a3a", "#8a8c8c", "#a8281e", "#3a5a78"]), .45, wear=.35, dirt=.4, fade=.2)
    leg = GALV if n != 1 else IRON
    if L > 1.5:
        for s in (-1, 1):
            x = s * L * .32
            k.tube([(x, -.70, .02), (x, .70, .02)], .021, leg, 8), k.tube([(x, 0, .02), (x, 0, .72)], .026, leg, 10), k.tube([(x, -.30, .71), (x, .30, .71)], .018, leg, 7)
            for t in (-1, 1):
                k.tube(spline([(x, t * .66, .02), (x, t * .66, .30), (x, t * .64, .42)], 4), .021, leg, 8)
        k.box((0, 0, .745), (L, .75, .035), c, .010)
        for t in (-1, 1):
            k.box((0, t * .64, .44), (L, .26, .030), c, .010)
        for s in (-1, 1):
            k.box((s * L * .32, 0, .727), (.05, .6, .004), leg, 0)
    else:
        k.tube([(0, 0, 0), (0, 0, .72)], .05, leg, 14), k.lathe([(.24, 0), (.24, .008), (.05, .02)], leg, 18)
        k.lathe([(0, .72), (.55, .72), (.565, .735), (.55, .755), (0, .755)], c, 32) if n == 3 else k.box((0, 0, .738), (1.0, 1.0, .035), c, .012)
        for i in range(4):
            a = math.radians(45 + 90 * i)
            d = np.array([math.cos(a), math.sin(a), 0])
            k.tube(spline([d * .04 + [0, 0, .22], d * .5 + [0, 0, .20], d * .80 + [0, 0, .24], d * .82 + [0, 0, .42]], 5), .021, leg, 8)
            with k.at(*(d * .82), .425):
                k.lathe([(0, 0), (.16, 0), (.17, .012), (.16, .026), (0, .03)], c, 18)
        for i in range(8 if not k.lod else 0):
            for j in range(8):
                if (i + j) % 2 == 0:
                    k.box((-.175 + i * .05, -.175 + j * .05, .7565 if n == 4 else .7560), (.05, .05, .0016), Mat("paint", "#e9e6dc", .5, wear=.3, dirt=.3), 0, detail=i > 0)
        k.box((0, 0, .7552 if n == 3 else .7556), (.42, .42, .0014), Mat("paint", "#1b1c1e" if not k.lod else "#94928c", .5, wear=.3, dirt=.3), 0)


@kind("yard_games", 9, {}, "school", scale=(1, 1), back=True, budget=6500, coarse=900, own=True)
def yard_games(k):
    """paint on the asphalt of a schoolyard, worn by feet: 0 four squares, 1 hopscotch, 2 a snake of numbers, 3 a compass, 4 a hundred squares, 5 rings to jump, 6 the alphabet, 7 a sun with its planets, 8 a road for tricycles"""
    n, r = k.n, k.r
    C = ["#e9e6da", "#e8c22c", "#c8402c", "#2f6fb0", "#3f8a4a", "#e08a2c", "#7a4a90"]
    m = lambda c: Mat("paint", C[c], .8, wear=.45, dirt=.5, fade=.25, var=.06)      # noqa: E731
    z = .010

    def flat(P, c, up=0.0, holes=()):
        k.prism(P, 0, z + up, m(c), 0, holes=holes, detail=False)

    def line(P, w=.05, c=0, closed=False, up=.0):
        P = [np.asarray(p, float) for p in P]
        for a, b in zip(P, P[1:] + (P[:1] if closed else [])) if closed else zip(P, P[1:]):
            d = b - a
            L = np.hypot(*d)
            q = np.array([-d[1], d[0]]) / L * w / 2
            e = d / L * w / 2
            flat([a - q - e, b - q + e, b + q + e, a + q - e], c, up)

    def digit(t, x, y, s, c=0, up=.0012, turn=0):
        with k.at(x, y, z + up - .001, rz=turn):
            k.letters(t, "ArchivoBlack", s, .0014, m(c))
    if n == 0:
        S = 2.4
        line([(-S, -S), (S, -S), (S, S), (-S, S)], .07, 0, True), line([(-S, 0), (S, 0)], .07), line([(0, -S), (0, S)], .07)
        for t, x, y in (("A", -1, 1), ("B", 1, 1), ("C", 1, -1), ("D", -1, -1)):
            digit(t, x * S * .82, y * S * .82, .38, 1)
    elif n == 1:
        rows = [1, 1, 2, 1, 2, 1, 2]
        y, i, s = -2.4, 1, .62
        for q in rows:
            for x in ([0] if q == 1 else [-.5, .5]):
                line([(x * s - s / 2, y), (x * s + s / 2, y), (x * s + s / 2, y + s), (x * s - s / 2, y + s)], .045, 0, True)
                flat([(x * s - s / 2 + .03, y + .03), (x * s + s / 2 - .03, y + .03), (x * s + s / 2 - .03, y + s - .03), (x * s - s / 2 + .03, y + s - .03)], 1 + i % 6, -.001)
                digit(str(i), x * s, y + s / 2, .30)
                i += 1
            y += s
        flat([(math.cos(a) * s, y + .03 + math.sin(a) * s * .8) for a in np.linspace(0, math.pi, 14)], 3), digit("10", 0, y + .24, .26)
    elif n == 2:
        t = np.linspace(0, 1, 21)
        P = np.column_stack([-3.2 + 6.4 * t, .85 * np.sin(t * 10.5)])
        d = np.gradient(P, axis=0)
        q = np.column_stack([-d[:, 1], d[:, 0]]) / np.linalg.norm(d, axis=1)[:, None]
        w = np.interp(t, [0, .06, .85, 1], [.10, .30, .28, .08])[:, None]
        for i in range(20):
            flat([P[i] - q[i] * w[i], P[i + 1] - q[i + 1] * w[i + 1], P[i + 1] + q[i + 1] * w[i + 1], P[i] + q[i] * w[i]], (4, 1, 3, 5)[i % 4])
            digit(str(i + 1), *((P[i] + P[i + 1]) / 2), .22, 0)
        h = P[0] + [-.25, .05]
        flat([h + [.34 * math.cos(a), .27 * math.sin(a)] for a in np.linspace(0, TAU, 16)[:-1]], 4, .0004), flat([h + [-.10 + .05 * math.cos(a), .10 + .05 * math.sin(a)] for a in np.linspace(0, TAU, 8)[:-1]], 0, .001), line([h + [-.32, 0], h + [-.52, .02]], .035, 2, up=.0004), line([h + [-.50, .02], h + [-.62, .09]], .025, 2), line([h + [-.50, .02], h + [-.62, -.05]], .025, 2)
    elif n == 3:
        flat(circle(1.75, 40)[:, :2], 3, -.002), flat(circle(1.55, 40)[:, :2], 0, -.0014)
        for i in range(8):
            a = math.radians(45 * i)
            R, b = (1.42, .20) if i % 2 == 0 else (.95, .16)
            for s in (-1, 1):
                flat([(0, 0), (b * math.cos(a + s * .75), b * math.sin(a + s * .75)), (R * math.cos(a), R * math.sin(a))][::s], (2 if s > 0 else 1) if i % 2 == 0 else (4 if s > 0 else 5), 0)
        for t, a in (("N", 90), ("E", 0), ("S", 270), ("W", 180)):
            digit(t, 2.0 * math.cos(math.radians(a)), 2.0 * math.sin(math.radians(a)), .42)
    elif n == 4:
        s = .42
        for i in range(10):
            for j in range(10):
                if (i + j) % 2 == 0:
                    flat([((i - 5) * s, (j - 5) * s), ((i - 4) * s, (j - 5) * s), ((i - 4) * s, (j - 4) * s), ((i - 5) * s, (j - 4) * s)], (3, 1, 4, 5)[(i * 3 + j) % 4])
                if (i + 10 * (9 - j)) % (1 if not k.lod else 3) == 0:
                    with k.at((i - 4.5) * s, (j - 4.5) * s, z):
                        k.letters(str(i + 1 + 10 * (9 - j)), "BebasNeue", .20, .0014, m(0) if (i + j) % 2 == 0 else m(0), width=.28)
        line([(-5 * s, -5 * s), (5 * s, -5 * s), (5 * s, 5 * s), (-5 * s, 5 * s)], .06, 0, True)
    elif n == 5:
        for i, (x, y) in enumerate(((-2.0, -.3), (-1.2, .35), (-.4, -.35), (.4, .35), (1.2, -.35), (2.0, .30))):
            c = np.array([x, y])
            flat([c + p for p in circle(.38, 24)[:, :2]], 1 + i % 6), flat([c + p for p in circle(.25, 20)[:, :2]], 0, .0008), digit(str(i + 1), x, y, .24, 3, .0018)
    elif n == 6:
        for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
            x, y = (i % 9 - 4) * .52 + (.26 if i // 9 % 2 else 0), .55 - (i // 9) * .55
            flat([np.array([x, y]) + p for p in circle(.235, 14)[:, :2]], 1 + i % 6), digit(c, x, y, .26, 0)
    elif n == 7:
        for i, R in enumerate((.95, 1.45, 1.95, 2.5)):
            P = [(R * math.cos(a), R * .8 * math.sin(a)) for a in np.linspace(0, TAU, 41)]
            line(P, .022, 0)
        flat([p for p in star(0, 0, .62, .62, 14, .74)], 1), flat(circle(.40, 24)[:, :2], 5, .0006)
        for R, a, s, c in ((.95, 40, .09, 0), (1.45, 200, .14, 3), (1.45, 310, .12, 2), (1.95, 100, .28, 5), (2.5, 20, .24, 1), (2.5, 230, .19, 4)):
            p = np.array([R * math.cos(math.radians(a)), R * .8 * math.sin(math.radians(a))])
            flat([p + q for q in circle(s, 18)[:, :2]], c, .0008)
            if s == .24:
                flat([p + [.40 * math.cos(b), .10 * math.sin(b) + .12 * math.cos(b)] for b in np.linspace(0, TAU, 20)[:-1]], 0, .0004)
    else:
        a = np.linspace(0, TAU, 49)
        for R, w, c in ((2.35, .05, 0), (1.25, .05, 0)):
            line([(R * 1.35 * math.cos(b), R * math.sin(b)) for b in a], w, c)
        for i in range(0, 48, 2):
            line([(1.8 * 1.35 * math.cos(b), 1.8 * math.sin(b)) for b in a[i:i + 2]], .045, 1)
        for i in range(6):
            x = -2.35 * 1.35 + .16 + i * .20 - .02
            line([(x, -.28), (x, .28)], .10, 0) if x < -1.25 * 1.35 else None
        with k.at(0, 1.8, z, rz=0):
            k.letters("SLOW", "BebasNeue", .42, .0014, m(0), y=0)


@kind("skate_ramp", 7, {}, "sport", scale=(1, 1), budget=5200, coarse=520)
def skate_ramp(k):
    """things to ride on: 0 and 1 quarter pipes, 2 a wedge, 3 a box with two slopes and a rail, 4 a rail on feet, 5 a ledge of concrete with an edge of steel waxed black, 6 a board on two pallets that somebody built"""
    n = k.n
    ply = Mat("plywood", "#a8854f" if n % 2 else "#7f7a70", .7, wear=.3, dirt=.5)
    skin = Mat("wood_paint", k.each(["#6f6a62", "#8f8a7c", "#7a7266", "#6a6660"]), .6, wear=.5, dirt=.5)
    if n < 3:
        W, H = k.each([2.4, 1.8, 1.2]), k.each([1.05, .75, .30])
        L = H * (1.55 if n < 2 else 3.4)
        t = np.linspace(0, 1, 15)
        R = (L ** 2 + H ** 2) / (2 * H)
        P = np.column_stack([-L / 2 + L * t, R - np.sqrt(np.maximum(R ** 2 - (L * t) ** 2, 0))]) if n < 2 else np.column_stack([-L / 2 + L * t, H * t])
        top = .55 if n < 2 else 0
        with k.frame(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):      # profile in (y, z), x is the width
            Q = [*P, *([(L / 2 + top, H)] if top else []), (L / 2 + top, 0)]
            k.prism(Q, -W / 2, W / 2, ply, 0)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .01), np.interp(v, t, P[:, 0]), np.interp(v, t, P[:, 1]) + .006]), 4, 14, skin, thick=.010)
        if top:
            k.tube([(-W / 2, L / 2 + .005, H + .006), (W / 2, L / 2 + .005, H + .006)], .028, CHROME.but(rough=.35, dirt=.5), 10), k.box((0, L / 2 + top / 2, H + .008), (W + .01, top, .014), skin, .002)
        k.grid(lambda u, v: np.column_stack([(u - .5) * W, -L / 2 - .16 + v * .20, .003 + .010 * v]), 2, 2, Mat("steel", "#8f9294", .45, wear=.4, dirt=.6), thick=.004)
    elif n == 3:
        W, H, a = 1.5, .42, 1.3
        with k.frame(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
            k.prism([(-a - .9, 0), (a + .9, 0), (a, H), (-a, H)], -W / 2, W / 2, ply, 0)
        for y0, z0, y1, z1 in ((-a - .92, .006, -a, H + .006), (-a, H + .006, a, H + .006), (a, H + .006, a + .92, .006)):
            k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .01), y0 + (y1 - y0) * v, z0 + (z1 - z0) * v]), 3, 4, skin, thick=.010)
        for y in (-1.0, 0, 1.0):
            k.tube([(.45, y, H), (.45, y, H + .28)], .021, IRON, 7)
        k.tube([(.45, -1.25, H + .28), (.45, 1.25, H + .28)], .024, CHROME.but(rough=.4, dirt=.4), 9)
    elif n == 4:
        k.tube([(-1.5, 0, .32), (1.5, 0, .32)], .026, Mat("paint", "#c8a21e", .4, .3, wear=.8, dirt=.4), 16)
        for s in (-1, 1):
            k.tube([(s * 1.1, 0, .31), (s * 1.1, 0, .01)], .021, IRON, 12), k.tube([(s * 1.1, -.30, .012), (s * 1.1, .30, .012)], .020, IRON, 7)
    elif n == 5:
        k.box((0, 0, .21), (2.4, .55, .42), Mat("concrete", "#a39e94", .85, wear=.4, dirt=.6), .012)
        for s in (-1, 1):
            k.box((0, s * .262, .405), (2.40, .034, .034), Mat("steel", "#6f7072", .35, wear=.6, dirt=.4), .003)
            k.box((.1, s * .235, .4212), (1.7, .06, .001), Mat("rubber", "#26221e", .5, wear=0, dirt=.2), 0)
    else:
        for s in (-1, 1):
            for z in (.02, .125):
                for i in range(5):
                    k.box((-.4 + i * .2 + s * .52, 0, z), (.09, .95, .018), Mat("wood", "#a08560", .9, wear=.3, dirt=.5), .002)
            for y in (-.44, 0, .44):
                k.box((s * .52, y, .072), (1.0, .04, .088), Mat("wood", "#94795a", .9, wear=.3, dirt=.5), .002)
        k.box((0, 0, .145), (2.1, .98, .018), ply, .002), k.grid(lambda u, v: np.column_stack([-1.05 - .75 * (1 - v), (u - .5) * .95, .155 * v + .004]), 2, 3, ply, thick=.014)


@kind("dugout", 4, {}, "sport", scale=(1, 1), budget=6500, coarse=700)
def dugout(k):
    """the bench of a team behind wire, under a roof, helmets and bats left on it"""
    n = k.n
    L, D, H = k.each([5.0, 4.2, 5.4, 4.6]), 1.6, 2.35
    c = Mat("paint", k.each(["#1f4a34", "#22406a", "#6a2420", "#1f4a34"]), .45, wear=.4, dirt=.4)
    for x in np.linspace(-L / 2, L / 2, 4):
        k.tube([(x, -D / 2, 0), (x, -D / 2, H)], .024, GALV, 8), k.tube([(x, D / 2, 0), (x, D / 2, H - .25)], .024, GALV, 8), k.tube([(x, -D / 2, H), (x, D / 2, H - .25)], .02, GALV, 6)
    for z in (.03, 1.0, H - .02):
        k.tube([(-L / 2, -D / 2, z), (L / 2, -D / 2, z)], .018, GALV, 6)
    net = Mat(label="wiremesh", tint="#8d9090", rough=.6, metal=.4, wear=0, dirt=.2)
    for a, b, h in (((-L / 2, -D / 2), (L * .32, -D / 2), H), ((-L / 2, D / 2), (L / 2, D / 2), H - .25), ((-L / 2, -D / 2), (-L / 2, D / 2), H - .1)):
        a, b = np.array(a), np.array(b)
        w = np.hypot(*(b - a))
        for i in range(max(1, round(w / 1.2))):
            m_ = max(1, round(w / 1.2))
            p, q = a + (b - a) * i / m_, a + (b - a) * (i + 1) / m_
            for j in range(2):
                k.grid(lambda u, v: np.column_stack([p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, .03 + (h - .05) * (j + v) / 2]), 1, 1, net)
    with k.at(0, 0, H - .10, rx=-math.degrees(math.atan2(.25, D))):
        k.grid(lambda u, v: np.column_stack([(u - .5) * (L + .4), (v - .5) * (D + .5), .014 * np.sin(u * L * 26)]), 90 if not k.lod else 24, 1, c, thick=.004)
    k.box((0, D / 2 - .32, .44), (L - .4, .28, .045), OAK.but(rough=.8, dirt=.5) if n % 2 else Mat("steel", "#b4b7b8", .4, wear=.2, dirt=.4), .004)
    for x in np.linspace(-L / 2 + .5, L / 2 - .5, 4):
        k.box((x, D / 2 - .32, .21), (.06, .22, .42), GALV, .002)
    for i in range(4):      # helmets on the bench
        with k.at(-L * .3 + i * .42 + k.u(-.05, .05), D / 2 - .32, .465, rz=k.u(0, 360)):
            k.lathe([(.115 * math.cos(a), .12 * math.sin(a) + .02) for a in np.linspace(-.15, math.pi / 2, 8)], c.but(rough=.2, wear=.2), 16, sharp=80), k.box((0, -.13, .03), (.15, .09, .010), c.but(rough=.2), .003)
    for i in range(5):      # bats against the wire
        x = L * .02 + i * .11
        k.tube([(x, -D / 2 + .30, .03), (x + .02, -D / 2 + .06, .84)], [.032, .014], k.pick([OAK, Mat("paint", "#1b1c1e", .3, wear=.3), Mat("paint", "#b8281e", .3, wear=.3), CHROME]), 9)
    with k.at(L * .36, D / 2 - .30, 0):
        k.box((0, -.42, .16), (.42, .28, .32), Mat("plastic", "#22508a", .5, wear=.3, dirt=.3), .02), k.box((0, -.42, .335), (.44, .30, .05), Mat("plastic", "#e9e6de", .5, wear=.3, dirt=.3), .015)


@kind("scoreboard", 4, {}, "sport", lit=True, scale=(1, 1), budget=6500, coarse=700)
def scoreboard(k):
    """the board at the end of a ball field"""
    n = k.n
    W, H, z = k.each([4.2, 3.4, 4.8, 3.8]), k.each([1.5, 1.3, 1.7, 1.4]), 2.6
    c = Mat("paint", k.each(["#1f4a34", "#1c2c4a", "#1b1c1e", "#6a2420"]), .5, wear=.25, dirt=.4, fade=.25)
    for s in (-1, 1):
        k.box((s * W * .34, .10, (z + H) / 2), (.13, .13, z + H), GALV, .004)
    k.box((0, 0, z + H / 2), (W, .14, H), c, .006), k.box((0, .0, z + H + .22), (W * .62, .10, .40), c.but(tint="#e9e3d0"), .006)
    words(k, k.each(["GLEN FIELD", "Home of the Newts", "PIGEON PARK", "WAVELAND LITTLE LEAGUE"]), k.each(["AlfaSlabOne", "Lobster", "ArchivoBlack"]), .24, "#7a1f1c", 0, -.052, z + H + .22, W * .54)
    lamp = Mat("ceramic", "#ffb43a", .3, wear=0, dirt=0, glow=True)
    off = Mat("paint", "#1a1712", .5, wear=0, dirt=.2)
    seg = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcfgd"}
    box_ = dict(a=(0, 1, 1), b=(1, .5, 0), c=(1, -.5, 0), d=(0, -1, 1), e=(-1, -.5, 0), f=(-1, .5, 0), g=(0, 0, 1))

    def num(d, x, zc, h):
        k.box((x, -.072, zc), (h * .72, .006, h * 1.16), Mat("paint", "#0f0f10", .6, wear=0, dirt=.15), 0)
        for s, (a, b, lie) in box_.items():
            on = s in seg[d]
            if on or not k.lod:
                m = len(k.parts)
                k.box((x + a * h * .22, -.077, zc + b * h * .44), (h * .34, .006, h * .09) if lie else (h * .09, .006, h * .34), lamp if on else off, 0)
                for p in k.parts[m:] if k.lod else ():      # the score is read from across the field
                    p["text"] = float(h)
    r = np.random.default_rng(n)
    for t, x in (("HOME", -W * .33), ("GUEST", W * .33)):
        words(k, t, "BebasNeue", .20, "#f0ece0", x, -.0705, z + H - .18, W * .24)
        num(str(r.integers(0, 2)), x - H * .20, z + H * .42, H * .42), num(str(r.integers(0, 10)), x + H * .16, z + H * .42, H * .42)
    words(k, "INNING", "BebasNeue", .13, "#f0ece0", 0, -.0705, z + H - .17, W * .16), num(str(r.integers(1, 8)), 0, z + H * .55, H * .30)
    for i, t in enumerate(("BALL", "STRIKE", "OUT")):
        x = -W * .10 + i * W * .10
        words(k, t, "BebasNeue", .075, "#f0ece0", x, -.0705, z + .29, W * .085)
        for j in range(2):
            with k.at(x - .05 + j * .10, -.070, z + .17, rx=90):
                k.lathe([(0, .004), (.03, .004), (.034, 0)], lamp if j <= r.integers(-1, 2) else off, 12)


# ------------------------------------------------------------------ on the road
@kind("slow_street", 5, {}, "roadwork", scale=(1, 1), budget=4600, coarse=420)
def slow_street(k):
    """what stands at the end of a street that belongs to people on foot: signs on a barricade or on a post in a heavy foot, one hung with paper flowers"""
    n = k.n
    pur = Mat("paint", "#4a3a7a", .45, wear=.2, dirt=.35, fade=.2)
    if n in (0, 1, 4):
        W, H = 1.2, 1.05
        leg = Mat("plastic", "#e9e6de" if n != 1 else "#e8641b", .5, wear=.4, dirt=.5)
        for s in (-1, 1):
            for t in (-1, 1):
                with k.at(s * (W / 2 - .05), t * .20, H / 2, rx=t * 20):
                    k.box((0, 0, 0), (.06, .025, H * 1.05), leg, .004)
            k.box((s * (W / 2 - .05), 0, .30), (.03, .32, .02), leg, .002)
        for t in (-1, 1):
            for z, h in ((.90, .20), (.55, .20)):
                y = t * (.025 + (H - z) * math.tan(math.radians(20)) * .95)
                with k.at(0, y + t * .014, z, rx=t * 20, rz=0 if t < 0 else 0):
                    k.box((0, 0, 0), (W, .018, h), Mat("plastic", "#efece4", .5, wear=.3, dirt=.4), .003)
                    for i in range(6):
                        with k.frame(np.array([[1, .0, .7, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])):
                            k.box((-W * .42 + i * W * .165, t * .0095, 0), (.10, .001, h * .98), Mat("plastic", "#e85a1b", .4, wear=.2, dirt=.3), 0)
        with k.at(0, -.21, .98, rx=-6):
            with k.at(rx=90):
                k.prism(rrect(.62, .62, .03), 0, .004, pur, .0008)
            words(k, "SLOW", "ArchivoBlack", .15, "#f6f3ea", 0, -.0052, .16, .54), words(k, "STREET", "ArchivoBlack", .12, "#f6f3ea", 0, -.0052, .02, .54), words(k, "neighbors first · local cars ok", "BarlowCondensed-Medium", .05, "#f0d060", 0, -.0052, -.11, .54)
            for x in (-.12, .12):      # a walker and a rider in a few strokes
                k.tube(circle(.028, 10) @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]) + [x, -.006, -.215], .004, Mat("paint", "#f6f3ea", .5, wear=0), 4, closed=True, up=(0, 1, 0))
        if n == 4:
            for i in range(9):
                x, z = -.55 + i * .137, 1.07 + .03 * math.sin(i * 1.9)
                c = k.pick(["#d8506a", "#e8b83a", "#e8762a", "#8a5aa8", "#4aa0b8"])
                with k.at(x, k.u(-.05, .03), z, rx=k.u(-40, 60), ry=k.u(-30, 30)):
                    for q in range(7):
                        with k.at(rz=q * 51):
                            k.grid(lambda u, v: np.column_stack([.012 + .06 * v, (u - .5) * .05 * np.sin(np.clip(v, .1, 1) * 2.7), .035 * v ** 1.5]), 2, 3, Mat("paper", c, .8, wear=0, dirt=.05, cut=True))
                    k.lathe([(0, .012), (.012, .008), (.014, 0)], Mat("paper", "#f0d060", .8, wear=0), 8)
    else:
        k.lathe([(0, 0), (.30, 0), (.31, .02), (.29, .055), (.10, .075), (.05, .10), (0, .10)], Mat("rubber", "#1c1c1d", .85, wear=.3, dirt=.7), 8 if n == 2 else 24, sharp=30)
        k.tube([(0, 0, .08), (0, 0, 1.45)], .024, GALV, 9)
        with k.at(0, -.03, 1.22, rx=90):
            k.prism(rrect(.46, .62, .03), 0, .004, pur if n == 2 else Mat("paint", "#1f7a4a", .45, wear=.2, dirt=.3, fade=.2), .0008)
            k.prism(rrect(.44, .60, .024), .0041, .0045, Mat("paint", "#f6f3ea", .5, wear=0), 0), k.prism(rrect(.42, .58, .02), .0044, .0049, pur if n == 2 else Mat("paint", "#1f7a4a", .45, wear=.2, dirt=.3, fade=.2), 0)
        for t, s, dz in (("SLOW", .13, .17), ("STREET", .105, .05), ("15 MPH", .08, -.09), ("kids, dogs, everyone", .04, -.20)) if n == 2 else (("PLAY", .13, .17), ("STREET", .105, .05), ("SUNDAY", .08, -.09), ("no cars 9 to 4", .05, -.20)):
            words(k, t, "ArchivoBlack" if s > .06 else "BarlowCondensed-Medium", s, "#f6f3ea", 0, -.0352, 1.22 + dz, .36)


@kind("radar_sign", 3, {}, "road", lit=True, scale=(1, 1), budget=3800, coarse=360)
def radar_sign(k):
    """tells a driver how fast it goes; a panel for the sun on top. Hangs at a pole of its own"""
    n = k.n
    k.tube([(0, .06, 0), (0, .06, 3.3)], .032, GALV, 10)
    z = 2.55
    k.box((0, 0, z), (.66, .07, .80), Mat("paint", ("#e9e6de", "#e8c21e", "#e9e6de")[n], .4, wear=.15, dirt=.35), .012)
    ink = "#1b1b1d"
    words(k, "YOUR", "BarlowCondensed-Bold", .12, ink, 0, -.0362, z + .32, .56), words(k, "SPEED", "BarlowCondensed-Bold", .12, ink, 0, -.0362, z + .20, .56)
    k.box((0, -.036, z - .14), (.56, .006, .42), Mat("ceramic", "#101113", .15, wear=0, dirt=.2), .002)
    font = {"1": ["010", "110", "010", "010", "111"], "2": ["111", "001", "111", "100", "111"], "4": ["101", "101", "111", "001", "001"], "8": ["111", "101", "111", "101", "111"], "7": ["111", "001", "010", "010", "010"]}
    lamp = Mat("ceramic", "#ffb02a", .3, wear=0, dirt=0, glow=True)
    for d, x in zip(("24", "28", "17")[n], (-.13, .13)):
        for r, row in enumerate(font[d]):
            for c, b in enumerate(row):
                if b == "1":
                    for q in range(4 if not k.lod else 1):
                        k.box((x + (c - 1) * .066 + ((q % 2 - .5) * .032 if not k.lod else 0), -.0405, z - .14 + (2 - r) * .070 + ((q // 2 - .5) * .034 if not k.lod else 0)), (.018, .004, .018) if not k.lod else (.05, .004, .05), lamp, 0)
    with k.at(0, .10, 3.36, rx=32):
        k.box((0, 0, 0), (.62, .42, .03), Mat("steel", "#9a9c9d", .4, wear=.1, dirt=.3), .002), k.box((0, 0, .0156), (.58, .38, .002), Mat("ceramic", "#141c2c", .12, wear=0, dirt=.3), 0)
    k.box((0, .13, z - .1), (.22, .10, .30), Mat("paint", "#c9cbca", .45, wear=.2, dirt=.4), .006)


@kind("crash_barrels", 4, {}, "road", scale=(1, 1), budget=5200, coarse=520)
def crash_barrels(k):
    """yellow drums full of sand before the end of a wall: a wedge of them, one lid gone"""
    n = k.n
    rows = k.each([(1, 2, 2), (1, 1, 2, 2), (1, 2, 3), (1, 2)])
    y = -1.05 * len(rows) / 2
    for i, q in enumerate(rows):
        for j in range(q):
            with k.at((j - (q - 1) / 2) * 1.02 + k.u(-.04, .04), y + k.u(-.05, .05), 0, rz=k.u(0, 360)):
                c = Mat("plastic", "#e0b41e", .5, wear=.35, dirt=.55, fade=.3)
                hit = (i == 0 and n == 1)
                R = .45
                k.lathe([(0, 0), (R * .92, 0), (R * .96, .10), (R, .12), (R, .86), (R * 1.03, .88), (R * 1.03, .92), (R * .98, .93)], c, 24, sharp=35)
                k.lathe([(R * 1.05, .90), (R * 1.05, .95), (R * .9, .985), (0, 1.0)], Mat("plastic", "#1d1e20" if (i + j + n) % 3 else "#e0b41e", .5, wear=.3, dirt=.6), 24, sharp=35) if not hit else k.lathe([(0, .62), (R * .97, .60)], Mat("soil", "#b09a72", .98, wear=0, dirt=0), 18)
                for z in (.30, .60):
                    k.lathe([(R + .001, z), (R + .004, z + .004), (R + .004, z + .096), (R + .001, z + .10)], Mat("film", "#ecebe2", .3, wear=.2, dirt=.4), 24)
        y += 1.05


@kind("flex_posts", 5, {}, "road", scale=(1, 1), budget=3200, coarse=320)
def flex_posts(k):
    """posts of plastic between the lane of the bicycles and the cars: a run of three, 0 and 1 white, 2 green, 3 one flattened, 4 with a low kerb of rubber"""
    k.centre = (0, 0)
    n = k.n
    for i in range(3):
        c = Mat("plastic", ("#e6e4dc", "#e6e4dc", "#2f8a4a", "#e6e4dc", "#e6e4dc")[n], .5, wear=.4, dirt=.6)
        with k.at((i - 1) * 2.4, 0, 0, rz=k.u(-20, 20)):
            k.lathe([(0, 0), (.10, 0), (.10, .012), (.055, .035), (0, .035)], Mat("rubber", "#1c1c1d" if n != 2 else "#2f6a3a", .85, wear=.3, dirt=.7), 16)
            with k.at(0, 0, .02, rx=k.u(-4, 4) if not (n == 3 and i == 1) else 78, ry=k.u(-4, 4)):
                k.lathe([(.040, 0), (.040, .80), (.034, .84), (.024, .86), (0, .862)] if n != 1 else [(.05, 0), (.034, .20), (.034, .86), (0, .865)], c, 14)
                for z in (.58, .70):
                    k.lathe([(.0405, z), (.0412, z + .002), (.0412, z + .07), (.0405, z + .072)], Mat("film", "#f2f1ea", .25, wear=.3, dirt=.3), 14)
        if n == 4:
            for s in (-1, 1):
                k.box(((i - 1) * 2.4 + s * .60, 0, .045), (.95, .16, .09), Mat("rubber", "#1f1f20", .85, wear=.3, dirt=.7), .02), k.box(((i - 1) * 2.4 + s * .60, -.0815, .05), (.16, .002, .05), Mat("film", "#e8c21e", .3, wear=.3, dirt=.3), 0)
