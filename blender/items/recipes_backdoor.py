"""The eighth set, second part: what comes and goes by the back door. Boxes of foam from the fish market, nets of onions, pallets in film, bundles of papers, tables chained up for the night,
trays of eggs, racks of glasses, sacks of coffee, mats that dry; signs and barriers of whoever works in the street; and who comes for the scraps at night."""
import math

import numpy as np
from itemkit import TAU, BVHTree, Mat, Vector, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import crumple
from recipes_corner import ALU, BLACK, KRAFT, PINE, RUB, STEEL
from recipes_fauna import EYE, FUR, NOSE, P3, ball, flesh
from recipes_goods import words
from recipes_works import GALV

FOAM = Mat("foam", "#e9e8e2", .85, wear=.25, dirt=.45)


def printed(k, text, font, size, c, x, y, z, width=None, off=.0026):
    """letters printed on what is built already, seen from -y: each of them lies on the skin behind it, however that bends"""
    O, D = k.place([(x, y, z), (x, y + 1, z)])
    D = D - O
    ops, k.ops = k.ops, []
    V, _, F = k.solids()
    k.ops = ops
    tree = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(int(i) for i in t) for t in F])

    def onto(P):
        out = P.copy()
        for i, q in enumerate(P):
            t = (q - O) @ D
            q = q - D * t
            h = tree.ray_cast(Vector(q - D * .08), Vector(D), .2)
            out[i] = (np.array(h[0]) if h[0] is not None else q) + D * (t - off - .0012 * k.lod)
        return out
    k.ops.insert(0, onto)
    words(k, text, font, size, c, x, y, z, width, deep=.0008)
    k.ops.pop(0)


@kind("fish_boxes", 5, {"grocery": 2, "restaurant": 2, "alley": 1, "market": 1}, "deliveries", scale=(1, 1), budget=5500)
def fish_boxes(k):
    """boxes of white foam: a tower, one open with ice in it, three thrown down wet, some with a band of tape"""
    n = k.n
    ice = Mat("ceramic", "#d9e4e8", .12, wear=0, dirt=0)

    def one(h=.20, lid=True, w=.60, d=.40, open_=False):
        q = lambda s, z, r=.03: np.column_stack([rrect(w * s, d * s, r, 3), np.full(16, z)])  # noqa: E731
        if open_:
            k.loft([q(.94, 0), q(.95, .008), q(1, h), q(.90, h), q(.86, .03)], FOAM, (True, True), sharp=45)
            for i in range(70 if k.lod == 0 else 14):
                a, b = k.u(-.41, .41) * w, k.u(-.39, .39) * d
                with k.at(a, b, h - .045 + .03 * vnoise(np.array([[a, b, 0]]), .15, 3)[0] + k.u(0, .015), k.u(0, 90), k.u(0, 90), k.u(0, 90)):
                    k.box((0, 0, 0), (.024, .020, .015), ice, .003, detail=True)
            k.box((0, 0, h - .05), (w * .85, d * .80, .03), ice, .01, (3, 2, 1))
        else:
            k.loft([q(.94, 0), q(.95, .008), q(1, h)], FOAM, (True, True), sharp=45)
        if lid and not open_:
            k.loft([q(1.0, h + .003), q(1.01, h + .006), q(1.01, h + .034), q(.99, h + .042)], FOAM, sharp=45)
            t = Mat("film", ["#4a7ab0", "#c9a84a", "#4a9a6a"][n % 3], .3, wear=0, dirt=.2)
            if k.chance(.6):
                k.box((0, 0, (h + .042) / 2), (.05, d + .010, h + .046), t, .002)
            if k.chance(.7):      # a slip in a plastic sleeve
                with k.at(k.u(-.15, .15), -d / 2 * .976 - .0016, h * .5, rx=math.degrees(math.atan(.045 * d / 2 / h))):
                    k.box((0, 0, 0), (.13, .002, .085), Mat("paper", "#eeece2", .8, wear=0, dirt=.2), 0)
                    for i in range(5):
                        k.box((-.01, -.0014, .026 - .013 * i), (.085 - .02 * (i % 3), .0008, .004), Mat("paint", "#23262a", .6, wear=0), 0, detail=True)
        return h + .042 if lid else h
    lid = lambda: k.loft([np.column_stack([rrect(.60 * s, .40 * s, .03, 3), np.full(16, z)]) for z, s in ((0, 1), (.03, 1), (.038, .98))], FOAM, sharp=45)  # noqa: E731
    if n in (0, 3):
        z = 0
        for i in range(5 if n == 0 else 3):
            with k.at(k.u(-.012, .012), k.u(-.012, .012), z, rz=k.u(-2.5, 2.5) + (180 if k.chance(.5) else 0)):
                z += one([.20, .16, .24][i % 3])
        if n == 3:
            with k.at(.66, .02, 0, rz=8):
                z = one(.24)
            with k.at(.65, .0, z, rz=-3):
                one(.16)
    elif n == 1:
        one(.22)
        with k.at(0, -.01, .262, rz=2):
            one(.20, open_=True)
        with k.at(.36, -.02, .30, ry=-80):
            lid()
    elif n == 2:
        with k.at(-.38, .02, 0, rz=12):
            one(.20)
        with k.at(.30, .16, .20, rx=90, rz=-20):
            one(.20, lid=False)
        with k.at(.10, -.34, 0, rz=35):
            lid()
        crumple(k, (-.02, .26, .06), .06, "#d9d6cc")
    else:
        for i, x in enumerate((-.32, .32)):
            z = 0
            for j in range(3 - i):
                with k.at(x + k.u(-.01, .01), k.u(-.01, .01), z, rz=k.u(-2, 2)):
                    z += one([.16, .24, .20][(i + j) % 3], open_=i == 1 and j == 1)


@kind("mesh_sacks", 6, {"grocery": 2, "restaurant": 2, "alley": 1, "market": 2, "loading_dock": .5}, "food", scale=(1, 1), budget=8300, coarse=900)
def mesh_sacks(k):
    """onions, potatoes, oranges, lemons, shallots and cabbages in sacks of net, tied at the ear"""
    n = k.n
    fruit, net, r = k.each([(["#c98a3a", "#a8662a", "#d8a65a"], "#c8402c", .040), (["#a88a5c", "#8a6f46", "#bfa070"], "#c9a84a", .044), (["#e08a26", "#d2741c", "#e89a34"], "#d8402a", .039),
                            (["#d8b83a", "#e0c44a", "#bfa42c"], "#d8c03a", .034), (["#8a3a4a", "#6a2a3a", "#a2606a"], "#7a4a9a", .027), (["#8fae6a", "#a9c086", "#76965a"], "#4a8a4a", .078)])
    m = Mat("canvas", net, .7, wear=0, dirt=.2)
    near = k.lod == 0

    def sack(L, w, h, sd):
        """lying along x, its ear at +x; what is in it bulges through the net"""
        q = np.random.default_rng(sd)

        def at(a, t):      # a point of the skin: angle, 0..1 along
            f = np.clip(np.sin(np.clip(t * 1.02 + .02, 0, 1) * math.pi), 0, 1) ** .42 * np.where(t > .86, np.clip((1 - t) / .14, 0, 1) ** .8 * .9 + .10, 1)
            y, z = np.cos(a) * w / 2 * f, np.sin(a) * h / 2 * f
            return np.column_stack([(t - .5) * L, y * (1 + .12 * np.maximum(0, -np.sin(a))), np.maximum(z, -h * .36) + h * .36])
        N = int(L * w * 2.1 / (r * r * 3.1))
        t, a = (np.arange(N) + .5 + q.uniform(-1.5, 1.5, N)) / N * .86 + .04, np.arange(N) * 2.39996 + q.uniform(-.35, .35, N) * r / .04
        P = at(a, np.clip(t, .03, .93))
        for i in np.nonzero(np.sin(a) > -.50)[0]:      # the outer layer only, and of each the half that shows
            c = lin(fruit[int(q.integers(3))]) * q.uniform(.82, 1.18)
            rr = r * q.uniform(.78, 1.16)
            mid = np.array([np.clip(P[i, 0], -L * .3, L * .3), 0, h * .30])
            d = (P[i] - mid) / max(np.linalg.norm(P[i] - mid), 1e-6)
            e = np.cross([1., 0, 0] if abs(d[0]) < .8 else [0, 1., 0], d)
            e /= np.linalg.norm(e)
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = e, np.cross(d, e), d, P[i] - d * rr * q.uniform(.80, 1.12)
            with k.frame(M):
                k.lathe([(rr * .98, -rr * .25), (rr * .84, rr * .55), (0, rr)] if near else [(rr, 0), (0, rr)], Mat("ceramic", c, .5 if n not in (1, 5) else .8, wear=0, dirt=.12, var=.12), 8 if near else 4,
                        sharp=180, sy=q.uniform(.8, 1.25) if n in (1, 3) else 1)
        k.loft([[(x, y * f, z) for x, y in rrect(L * .84 * f, w * .84 * f, .08, 3)] for z, f in ((.004, .8), (h * .18, 1), (h * .45, .75))], m.but(tint=lin(fruit[1]) * .35), sharp=180)      # what one sees between them
        S, R = np.linspace(0, 1, 11 if near else 5), 12 if near else 5
        for j in range(R):      # the net: two families of slanting threads
            for s in (-1, 1):
                p = at(j / R * TAU + s * S * 2.6, S)
                k.tube(p + (p - [0, 0, h * .36]) * [0, .035, .035] + [0, 0, .002], .0012 if near else .0024, m, 3, caps=False, simplify=False)
        e = at(np.array([0.]), np.array([1.0]))[0]
        k.tube([e - [.02, 0, 0], e + [.02, 0, .004], e + [.05, 0, .012]], [.010, .018, .034], m, 7, flat=.6)
        k.tube(circle(.013, 8) @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]) + e - [.012, 0, 0], .0025, ALU, 4, closed=True, up=(1, 0, 0), detail=True)
    H, place = .20 if n != 5 else .28, [2, 3, 2, 3, 1, 2][n]
    for i in range(place):
        with k.at(.02 * (i % 2), (-.19 + .38 * (i % 2)) if place > 1 and i < 2 else 0, i // 2 * H * .80, rx=k.u(-3, 3), rz=(180 if i % 2 else 0) + k.u(-7, 7)):
            sack(.62 if n != 4 else .46, .36 if n != 4 else .28, H, n * 9 + i)


@kind("wrapped_pallet", 5, {"loading_dock": 3, "alley": 1.5, "construction": .5}, "deliveries", scale=(1, 1), budget=5000, coarse=600)
def wrapped_pallet(k):
    """a pallet as the lorry left it: cartons, sacks or tins in stretch film, which hangs loose where somebody has cut it"""
    n = k.n
    W, D = 1.16, .98
    wd = Mat("wood", "#a88a5c", .85, wear=.4, dirt=.55)
    for y in (-.44, 0, .44):
        k.box((0, y, .065), (W + .04, .04, .09), wd, .003, grain=0)
    for x in np.linspace(-.54, .54, 7):
        k.box((x, 0, .121), (.10, D + .04, .018), wd, .002, grain=1)
    for x in (-.54, 0, .54):
        k.box((x, 0, .010), (.10, D + .04, .018), wd, .002, grain=1)
    z0 = .131
    if n in (0, 1, 4):
        bw, bd, bh = [(.385, .325, .28), (.58, .49, .22), 0, 0, (.29, .245, .33)][n]
        nx, ny, nz = round(W / bw), round(D / bd), {0: 4, 1: 6, 4: 3}[n]
        m = {0: KRAFT, 1: KRAFT.but(tint=lin("#c4a478")), 4: KRAFT.but(tint=lin("#dcd8cc"))}[n]
        for kz in range(nz if n == 0 else 1):
            kz = kz if n == 0 else nz - 1      # the others are hidden behind the film
            for i in range(nx):
                for j in range(ny):
                    if 0 < i < nx - 1 and 0 < j < ny - 1 and kz < nz - 1:
                        continue
                    if kz == nz - 1 and n == 0 and (i, j) in ((0, 0), (1, 0)):
                        continue      # taken already
                    with k.at((i - (nx - 1) / 2) * bw + k.u(-.004, .004), (j - (ny - 1) / 2) * bd + k.u(-.004, .004), z0 + kz * bh, rz=k.u(-.8, .8)):
                        k.box((0, 0, bh / 2), (bw - .006, bd - .006, bh - .003), m, .004)
                        if j == 0:
                            k.box((0, -bd / 2 + .0025, bh * .5), (.05, .001, bh - .006), Mat("film", "#b89a62", .3, wear=0, dirt=.1), 0), k.box((-bw * .28, -bd / 2 + .0023, bh * .32), (bw * .24, .0015, bh * .26), Mat("paper", "#e9e6da", .85, wear=0, dirt=.1), 0)
        H = nz * bh
    elif n == 2:      # sacks
        m = Mat("paper", "#d9d2bf", .9, wear=.05, dirt=.35)
        for kz in range(6):
            for i in range(4):
                with k.at((-.29 + .58 * (i % 2)), (-.245 + .49 * (i // 2)), z0 + .125 * kz + .06, rz=k.u(-2, 2)):
                    k.pillow((0, 0, 0), (.57, .47, .125), m if kz % 3 else m.but(tint=m.tint * .92), .05, (6, 5, 2), puff=.014, noise=.012)
        H = .76
        for x in (-.29, .29):
            printed(k, "RICE FLOUR", "ArchivoBlack", .035, "#a8322a", x, -.500, z0 + .435, .32)
    else:      # big tins on trays
        for kz in range(3):
            k.box((0, 0, z0 + kz * .225 + .02), (W - .02, D - .02, .04), KRAFT, .003)
            for i in range(7):
                for j in range(6):
                    if 0 < i < 6 and 0 < j < 5 and (kz < 2 or k.lod):
                        continue
                    with k.at((i - 3) * .160, (j - 2.5) * .160, z0 + kz * .225 + .04):
                        k.lathe([(.077, 0), (.077, .178), (.072, .178), (.070, .173), (0, .173)], ALU, 12, sharp=40)
                        k.lathe([(.0776, .012), (.0776, .166)], Mat("paper", "#b8322a" if kz % 2 == 0 else "#d9d2bf", .5, wear=0, dirt=.12), 12)
        H = .67
    pol = Mat("plastic", ["#1f2a3a", 0, "#2a2c2f", "#d8d6cc", 0][n] or "#2a2c2f", .35, wear=.1, dirt=.25)
    if n in (1, 4):      # film of the kind that hides: black, or milky; stretched round and round, drawn over the edge of the top
        q = rrect(W + .040, D + .040, .035, 4)
        q = np.vstack([q, q[:1]])
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        fm = Mat("film", "#17191b" if n == 1 else "#c2c9ca", .22, wear=0, dirt=.3)

        def skin(u, v):
            a = u * L[-1]
            b = np.column_stack([np.interp(a, L, q[:, 0]), np.interp(a, L, q[:, 1])])
            g = np.column_stack([a * 3, v * 5 + a * .35, 0 * a])
            top = np.clip((v - .90) / .10, 0, 1)
            f = 1 - .012 * vnoise(np.column_stack([a, v * H * 3 + a * .5, 0 * a]), .16, 3 + n) - .006 * np.abs(np.sin(g[:, 1] * 4.5)) * (1 - top) - .16 * top
            z = z0 - .045 + (H + .049) * np.minimum(v / .90, 1) + .006 * top * vnoise(g, .4, 5)
            return np.column_stack([b * f[:, None], z])
        k.grid(skin, 56 if k.lod == 0 else 14, 18 if k.lod == 0 else 5, fm, sharp=75)
        P = spline([(W / 2 + .004, -.20, z0 + H * .62), (W / 2 + .03, -.24, z0 + H * .40), (W / 2 + .03, -.22, .16), (W / 2 + .12, -.32, .02), (W / 2 + .26, -.29, .012)], 5)
        k.tube(P, [.05, *([.035] * (len(P) - 2)), .06], fm, 5, flat=.10, simplify=False)
    else:      # corner boards and bands
        hh = H - (.28 if n == 0 else 0)
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = sx * (W / 2 + .003), sy * (D / 2 + .003)
                k.box((x, y - sy * .025, z0 + hh / 2), (.005, .055, hh), KRAFT, .001), k.box((x - sx * .025, y, z0 + hh / 2), (.055, .005, hh), KRAFT, .001)
        for z in (.25, .72):
            k.tube([(x, y, z0 + hh * z) for x, y in rrect(W + .014, D + .014, .012, 2)], .008, pol, 4, closed=True, up=(0, 0, 1), flat=.16)
        for y in (-.27, .27):
            if n != 0:
                k.tube([(-W / 2 - .005, y, .10), (-W / 2 - .005, y, z0 + H + .012), (W / 2 + .005, y, z0 + H + .012), (W / 2 + .005, y, .10)], .008, pol, 4, flat=.16, up=(0, 1, 0), simplify=False)
        for x in ((.10, .40) if n == 0 else (-.30, .30)):
            k.tube([(x, -D / 2 - .005, .10), (x, -D / 2 - .005, z0 + H + .003), (x, D / 2 + .005, z0 + H + .003), (x, D / 2 + .005, .10)], .008, pol, 4, flat=.16, up=(1, 0, 0), simplify=False)
    y = -D / 2 - .016
    k.box((-.20, y, z0 + H * .55), (.21, .002, .15), Mat("paper", "#f0ede2", .8, wear=0, dirt=.1), 0), words(k, "FRAGILE", "ArchivoBlack", .030, "#b8281e", -.20, y - .0015, z0 + H * .55 + .03, .17, deep=.001)
    words(k, "DO NOT STACK", "ArchivoBlack", .016, "#1f2226", -.20, y - .0015, z0 + H * .55 - .03, .17, deep=.001)


@kind("news_bundles", 3, {"sidewalk_shop": .7, "grocery": 1, "cafe": .5}, "paper", scale=(1, 1), budget=3500, coarse=360)
def news_bundles(k):
    """the papers of the day in bundles with a strap, dropped before the door"""
    n = k.n
    st = Mat("plastic", "#e4e2da", .4, wear=0, dirt=.2)

    def bundle(m, w=.30, d=.38):
        z = 0
        for i in range(m):
            t = k.u(.010, .016)
            with k.at(k.u(-.005, .005), k.u(-.005, .005), z, rz=k.u(-1.5, 1.5) + (180 if i % 4 > 1 else 0)):
                k.box((0, 0, t / 2), (w, d, t - .001), Mat("paper", ["#d8d3c4", "#cdc8b8", "#e0dbcc"][i % 3], .95, wear=0, dirt=.25), .0035)
            z += t
        with k.at(0, 0, z):
            k.box((0, 0, .0006), (w - .01, d - .01, .0012), Mat("paper", "#dcd7c8", .95, wear=0, dirt=.15), 0)
            for y, h, x, wd, c in ((.150, .040, 0, .26, "#1e2022"), (.112, .010, 0, .25, "#8a8a86"), (.040, .11, -.055, .13, "#6f7378"), (.040, .11, .085, .10, "#a8a69e"), (-.085, .11, .06, .15, "#8f8d86"), (-.085, .11, -.085, .09, "#a8a69e")):
                k.box((x, y, .0014), (wd, h, .0010), Mat("paper", c, .95, wear=0, dirt=.1), 0)
        for x in (-.05, .06):
            k.tube([(x, -d / 2 - .002, .001), (x, -d / 2 - .002, z + .003), (x, d / 2 + .002, z + .003), (x, d / 2 + .002, .001)], .005, st, 4, flat=.25, simplify=False)
        return z
    if n == 0:
        z = bundle(17)
        with k.at(.02, .01, z + .003, rz=9):
            bundle(13)
        with k.at(.40, -.05, 0, rz=24):
            bundle(15)
    elif n == 1:
        with k.at(rz=-8):
            bundle(21)
    else:
        for i in range(4):
            with k.at(-.36 + .34 * (i % 3), .03 * (i % 2), .215 * (i // 3), rz=k.u(-14, 14)):
                bundle(17 if i == 0 else 15 + 2 * (i % 2))


@kind("chained_tables", 4, {"cafe": 2, "restaurant": 2}, "café", scale=(1, 1), budget=7500, coarse=900, back=True)
def chained_tables(k):
    """before and after hours: tables on top of one another and chairs in a pile, a chain through all of them"""
    n = k.n
    st = Mat("paint", k.each(["#2a2c2f", "#b8bbbb", "#1f3a30", "#7a2a22"]), .4, .2, wear=.4, dirt=.4)
    top = [Mat("steel", "#b9bcbe", .3, wear=.3, dirt=.3), Mat("wood", "#9a6a40", .55, wear=.3, dirt=.35), Mat("paint", "#26463a", .4, wear=.4, dirt=.35), Mat("ceramic", "#d9d4c8", .25, wear=.05, dirt=.3)][n]
    R, H = .31, .72

    def table():
        k.lathe(fillet([(0, H - .02), (R - .01, H - .024), (R, H - .012), (R - .004, H), (0, H)], .005), top, 30), k.lathe(fillet([(0, H - .035), (.09, H - .035), (.09, H - .022), (0, H - .022)], .003), st, 14)
        k.tube([(0, 0, .05), (0, 0, H - .03)], .024, st, 11)
        for i in range(4):
            a = i * TAU / 4 + .78
            c, s = math.cos(a), math.sin(a)
            k.tube([(0, 0, .085), (.10 * c, .10 * s, .06), (.27 * c, .27 * s, .015)], [.018, .016, .011], st, 7), k.lathe([(0, 0), (.02, 0), (.018, .014), (0, .014)], BLACK, 9, c=(.27 * c, .27 * s, 0))
    X = (-.62, 0) if n != 3 else (-.40,)
    for i, x in enumerate(X):
        with k.at(x, .02 * i, 0):
            table()
        with k.at(x + .03, .02, 2 * H + .003, rx=180, rz=20 * i):
            table()

    def chair():
        s = .205
        seat = top if n != 3 else st
        for sx in (-1, 1):
            k.tube([(sx * .20, -s, 0), (sx * .17, -s + .01, .44)], .010, st, 7), k.tube(spline([(sx * .20, s + .03, 0), (sx * .175, s - .01, .44), (sx * .17, s + .07, .84)], 4), .010, st, 7)
        k.pillow((0, 0, .45), (.38, .38, .022), seat, .01, (4, 4, 1), puff=.004), k.tube(fillet([(-.17, s + .068, .83), (-.12, s + .075, .90), (.12, s + .075, .90), (.17, s + .068, .83)], .04), .010, st, 7)
        for j in range(4):
            k.box((0, s + .012 + .014 * j, .54 + .08 * j), (.33, .010, .04), seat, .003)
    x = .62 if n != 3 else .30
    for i in range([5, 4, 4, 6][n]):
        with k.at(x, .018 * i, .085 * i, rz=k.u(-1.5, 1.5)):
            chair()
    # the chain: links, every other one turned
    a0 = [(X[0] + .034 * math.cos(a), .02 * 0 + .034 * math.sin(a), .47 + .004 * i) for i, a in enumerate((-1.2, .2, 1.6, 3.0, 4.4))]
    A = [(X[0] + .03, -.05, .465), *a0, (X[0] + .25, -.12, .36), *([(0, -.022, .50), (.25, -.12, .38)] if n != 3 else []), (x - .20, -.23, .46), (x + .19, -.23, .44), (x + .22, .02, .40)]
    A = spline(A, 10)
    ch = Mat("galv", "#a9adae", .4, wear=.2, dirt=.4)
    if k.lod == 0:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        for i in range(int(s[-1] / .036)):
            p, q = (np.array([np.interp((i + e) * .036, s, A[:, j]) for j in range(3)]) for e in (-.15, 1.15))
            d = (q - p) / np.linalg.norm(q - p)
            u = np.cross(d, [0, 0, 1]) if i % 2 else np.array([0, 0, 1.]) - d * d[2]
            u = u / np.linalg.norm(u) * .011
            k.tube([p + d * .007 + u, q - d * .007 + u, q, q - d * .007 - u, p + d * .007 - u, p], .0034, ch, 4, closed=True, up=np.cross(d, u), simplify=False)
    else:
        k.tube(A, .008, ch, 4)
    k.box(A[-1] + [0, 0, -.045], (.05, .022, .045), Mat("steel", "#b8963a", .3, wear=.2, dirt=.3), .005), k.tube([A[-1] + [-.015, 0, -.024], A[-1] + [-.015, 0, .008], A[-1] + [.015, 0, .008], A[-1] + [.015, 0, -.024]], .0045, STEEL, 6)


@kind("egg_cases", 3, {"grocery": 1.5, "restaurant": 1.5, "market": 1}, "food", scale=(1, 1), budget=8000, coarse=900)
def egg_cases(k):
    """eggs on trays of grey pulp: in their case, in a tower, with a few eggs still in the topmost"""
    n = k.n
    pulp = Mat("cardboard", "#a29c90", .95, wear=.05, dirt=.25)
    near = k.lod == 0
    W, N, s = .295, 6, .295 / 6

    def tray(z, eggs=None, top=True):
        def f(u, v):
            return np.column_stack([(u - .5) * W, (v - .5) * W, z + .010 + .037 * (.5 + .25 * np.cos(u * N * TAU) + .25 * np.cos(v * N * TAU))])
        m = N * (4 if eggs and top else 2) if near else 6
        k.grid(f, m, m, pulp, thick=.002 if near else 0, sharp=75)
        for i in range(N if eggs else 0):
            for j in range(N):
                if eggs(i, j) and (near or (i + j) % 2 == 0):
                    c = ["#c98f66", "#d8a882", "#e9e0d0", "#b87a52"][(i * 3 + j * 5 + n) % 4] if n != 1 else "#ece6da"
                    with k.at((i - 2.5) * s, (j - 2.5) * s, z + .036, k.u(-7, 7), k.u(-7, 7)):
                        k.lathe([(.0195, -.006), (.0212, .004), (.0185, .015), (.0105, .0232), (0, .026)] if near else [(.021, 0), (.013, .02), (0, .026)], Mat("ceramic", c, .55, wear=0, dirt=.04, var=.05), 9 if near else 5, sharp=180)
    if n == 0:
        k.box((0, 0, .15), (.64, .33, .30), KRAFT, .004, (4, 3, 3)), k.box((0, -.1665, .17), (.30, .001, .12), Mat("paper", "#c8402c", .8, wear=0, dirt=.1), 0)
        words(k, "FRESH EGGS", "ArchivoBlack", .040, "#f0ece0", 0, -.168, .19, .26, deep=.001), words(k, "30 DOZEN", "ArchivoBlack", .024, "#f0ece0", 0, -.168, .14, .16, deep=.001)
        for x in (-.155, .16):
            with k.at(x, 0, .302, rz=k.u(-2, 2)):
                for i in range(2 if x < 0 else 1):
                    tray(.026 * i)
                tray(.052 if x < 0 else .026, lambda i, j, x=x: (i * 7 + j * 3) % 5 > (0 if x < 0 else 2))
    elif n == 1:
        for i in range(5):
            with k.at(k.u(-.006, .006), k.u(-.006, .006), i * .062, rz=90 * (i % 2)):
                tray(0, lambda a, b, i=i: a in (0, 5) or b in (0, 5) or i == 4, i == 4)
    else:
        for x, m in ((-.17, 13), (.17, 8)):
            for i in range(m):
                with k.at(x + k.u(-.004, .004), k.u(-.004, .004), .0145 * i, rz=k.u(-1, 1)):
                    if i in (0, m - 1):
                        tray(0)
                    elif near:
                        k.tube([(a, b, .034) for a, b in rrect(W, W, .012, 2)], .004, pulp, 4, closed=True, up=(0, 0, 1))
        with k.at(.17, 0, .0145 * 8):
            tray(0, lambda i, j: (i + 2 * j) % 7 == 1)


@kind("glass_racks", 4, {"restaurant": 1.5, "alley": 1.5, "cafe": .5}, "trade", scale=(1, 1), budget=6500, coarse=750)
def glass_racks(k):
    """racks of a dishwasher, stacked on a dolly or beside the back door; glasses in the uppermost"""
    n = k.n
    cs = k.each([("#3f6a9a", "#3f6a9a", "#8f9396"), ("#7a8084", "#a8423a", "#7a8084"), ("#4a7a5a", "#3f6a9a", "#c9a84a"), ("#8f9396", "#8f9396", "#8f9396")])
    S = .50

    def rack(c, z, h=.10, top=False):
        m = Mat("plastic", c, .5, wear=.35, dirt=.45)
        for s in (-1, 1):
            for lo, hi in ((.004, .30), (.70, .99)):      # closed bands above and below, windows between them
                k.box((0, s * (S / 2 - .005), h * (lo + hi) / 2), (S, .010, h * (hi - lo)), m, .002), k.box((s * (S / 2 - .005), 0, h * (lo + hi) / 2), (.010, S - .02, h * (hi - lo)), m, .002)
            for i in range(6):
                a = (i - 2.5) * (S - .03) / 5
                k.box((a, s * (S / 2 - .006), h / 2), (.028 if i in (0, 5) else .016, .008, h * .44), m, 0), k.box((s * (S / 2 - .006), a, h / 2), (.008, .028 if i in (0, 5) else .016, h * .44), m, 0)
        if top or z < .2:
            for i in range(7 if k.lod == 0 else 0):
                a = (i - 3) * S / 7
                k.box((a, 0, .010), (.006, S - .02, .010), m, 0), k.box((0, a, .010), (S - .02, .006, .010), m, 0)
        else:
            k.box((0, 0, .008), (S - .03, S - .03, .006), m.but(tint=m.tint * .5), 0)
        return h
    z = 0
    if n in (0, 2):
        k.box((0, 0, .125), (.54, .54, .03), Mat("plastic", "#2a2c2f", .5, wear=.4, dirt=.5), .008)
        for sx in (-1, 1):
            for sy in (-1, 1):
                with k.at(sx * .21, sy * .21, .05, ry=90, rz=k.u(0, 90)):
                    k.lathe(fillet([(0, -.014), (.045, -.014), (.05, -.006), (.05, .006), (.045, .014), (0, .014)], .003), RUB, 14)
                k.box((sx * .21, sy * .21, .085), (.05, .05, .05), GALV, .004)
        z = .14
        if n == 2:
            k.tube(fillet([(-.25, .26, .13), (-.25, .30, .95), (.25, .30, .95), (.25, .26, .13)], .05), .012, ALU, 8)
    for i in range([6, 4, 7, 3][n]):
        with k.at(k.u(-.005, .005), k.u(-.005, .005), z, rz=k.u(-1.2, 1.2)):
            z += rack(cs[i % 3], z, .17 if i % 3 == 2 and n != 3 else .10) + .001
    if n != 2:
        with k.at(0, 0, z):
            rack(cs[0], z, .10, True)
        for i in range(5):
            for j in range(5):
                if (i * 3 + j * 7 + n) % 11 > 1 and (k.lod == 0 or (i + j) % 2 == 0):
                    with k.at((i - 2) * .092, (j - 2) * .092, z + .015):
                        if n == 3:
                            k.lathe(fillet([(.028, .0), (.034, .055), (.041, .10), (.039, .10), (.031, .056), (0, .012)], .003, 1), Mat("ceramic", "#e4e0d4", .15, wear=0, dirt=.1), 10, least=6)
                        else:      # upside down
                            k.lathe([(.036, 0), (.031, .10), (.029, .125), (0, .125), (0, .121), (.027, .118), (.034, .002)], Mat("ceramic", "#cfd9d8", .05, wear=0, dirt=.15), 9, least=6)


@kind("coffee_sacks", 4, {"cafe": 1.5, "loading_dock": .7, "sidewalk_shop": .15}, "food", scale=(1, 1), budget=6800, coarse=480)
def coffee_sacks(k):
    """raw coffee in jute, printed with where it comes from, on a board or leaning together"""
    n = k.n
    ju = Mat("coir", "#b0956a", .95, wear=.05, dirt=.3, scale=.6)
    T = [("FINCA ALTA", "HUILA", "#7a2a22"), ("SIERRA ROJA", "LOT 41", "#23407a"), ("KONGA HILL", "GRADE 1", "#1f5a3a"), ("DOS VOLCANES", "69 KG", "#26282a")]
    if n in (0, 1):
        for y in (-.22, .22):
            k.box((0, y, .035), (1.05, .09, .07), PINE, .003, grain=0)
        for i in range(4 if n == 0 else 2):
            with k.at(0, 0, .07 + i * .155, rz=k.u(-2, 2)):
                k.pillow((0, 0, .085), (.92, .56, .17), ju.but(tint=ju.tint * k.u(.88, 1.08)), .075, (9, 7, 2), puff=.022, noise=.02)
                for s in (-1, 1):      # sewn ears
                    for y in (-1, 1):
                        k.tube([(s * .44, y * .24, .085), (s * .50, y * .28, .075)], [.03, .012], ju, 6)
                    k.tube([(s * .455, y, .085 + .006 * math.sin(y * 90)) for y in np.linspace(-.24, .24, 13 if k.lod == 0 else 3)], .004, Mat("canvas", "#e0d8c0", .9, wear=0), 4, detail=True)
                a, b, c = T[(i + n) % 4]
                printed(k, a, "Oswald", .050, c, 0, -.32, .087, .40, .0050)
    else:
        for i in range(3 if n == 2 else 1):
            with k.at(-.50 + .52 * i if n == 2 else 0, .04 * (i % 2), 0, rx=-6 - 3 * i, rz=k.u(-10, 10)):
                w, h = .50, .72 - .06 * i
                g = lambda a, z, i=i: 1 + .035 * np.sin(3 * a + z * 6 + i) + .022 * np.sin(7 * a - z * 9 + 2 * i)  # noqa: E731

                def ring(sx, sy, z):      # a full sack is a round thing; its cloth lies in folds
                    a = np.linspace(0, TAU, 28 if k.lod == 0 else 12, endpoint=False)
                    e = lambda t: np.sign(t) * np.abs(t) ** .72  # noqa: E731
                    return np.column_stack([e(np.cos(a)) * w / 2 * sx * g(a, z), e(np.sin(a)) * .18 * sy * g(a + 1, z), z + .008 * np.sin(2 * a + i) * (z > .5)])
                k.loft([ring(*q) for q in ((.84, .82, 0), (1.0, 1.04, .05), (1.04, 1.16, .18), (1.02, 1.14, .34), (.95, 1.0, h - .13), (.92, .92, h - .07), (1.02, 1.04, h - .05), (1.05, 1.08, h - .02), (1.0, 1.02, h), (.92, .92, h - .01), (.88, .86, h - .06))],
                       ju.but(tint=ju.tint * k.u(.9, 1.06)), (True, True), sharp=75)
                bean = Mat("ceramic", "#8f9a72" if i != 1 else "#4a2a1a", .6, wear=0, dirt=.1)
                k.grid(lambda u, v, w=w, h=h: np.column_stack([(u - .5) * w * .80, (v - .5) * .27, h - .062 + .035 * np.sin(u * math.pi) * np.sin(v * math.pi) + .008 * vnoise(np.column_stack([u * 5, v * 4, 0 * u]), .5, 5)]), 10, 6, bean, sharp=60)
                for j in range(60 if k.lod == 0 else 0):
                    a, b = k.u(-.36, .36) * w, k.u(-.10, .10)
                    with k.at(a, b, h - .057 + .032 * math.cos(a / w * 3.6) * math.cos(b * 12), k.u(-30, 30), k.u(-30, 30), k.u(0, 180)):
                        k.lathe([(0, -.0045), (.0042, 0), (0, .0045)], bean.but(tint=bean.tint * k.u(.8, 1.3)), 5, sy=1.6, detail=True)
                a, b, c = T[(i + n) % 4]
                printed(k, a, "Oswald", .058, c, 0, -.22, .36, .34), printed(k, b, "Oswald", .036, c, 0, -.22, .27, .17)


@kind("floor_mats", 3, {"restaurant": 1.2, "alley": 2}, "trade", scale=(1, 1), budget=8000, coarse=800, back=True)
def floor_mats(k):
    """the rubber mats of a kitchen, hosed down and leaning to dry; one rolled up"""
    n = k.n
    m = Mat("rubber", k.each(["#1c1d1f", "#7a2f24", "#26282a"]), .7, wear=.3, dirt=.55)

    def mat(W=.90, H=1.40, bend=.10):
        """upright, its holes punched through"""
        near = k.lod == 0
        nx, nz = (9, 14) if near else (4, 6)

        def f(u, v):
            return np.column_stack([(u - .5) * W + .01 * np.sin(v * 5), -.20 * v - bend * np.sin(v * math.pi) * .4 + .008 * np.sin(u * 7 + v * 4), v * H * math.cos(.12)]) * [1, -1, 1]
        cell = lambda t, q: np.floor(t * q) % 2 == 1  # noqa: E731
        k.grid(f, nx * 2 + 1, nz * 2 + 1, m, thick=.012, sharp=40, keep=(lambda u, v: ~(cell(u, 2 * nx + 1) & cell(v, 2 * nz + 1))) if near else None)
    if n != 2:
        with k.at(-.42 if n == 0 else 0, 0, 0):
            mat()
        if n == 0:
            with k.at(.50, .02, 0, rz=-3):
                mat(.88, 1.12, .16)
    else:
        with k.at(-.30, 0, 0):
            mat(.86, 1.25)
        P = np.array([((.05 + .0125 * t) * math.cos(t * TAU), (.05 + .0125 * t) * math.sin(t * TAU)) for t in np.linspace(0, 5, 90 if k.lod == 0 else 26)])
        with k.at(.55, .02, 0, rz=30):
            k.prism(np.vstack([P, P[::-1] * .925]), 0, .88, m, 0)


SIGNS = [("ROAD", "WORK", "AHEAD"), ("LANE", "CLOSED", "AHEAD"), ("ONE LANE", "ROAD", "AHEAD"), ("SIDEWALK", "CLOSED", "AHEAD"), ("UTILITY", "WORK", "AHEAD"), ("FLAGGER", "AHEAD")]


@kind("work_sign", 6, {"street_work": 6, "construction": 1.5}, "roadwork", scale=(1, 1), budget=4500, coarse=420)
def work_sign(k):
    """a diamond of orange cloth on a stand with four legs; it gives in the wind, a sack of sand on its foot"""
    n = k.n
    c = Mat("canvas", "#e8621a", .65, wear=.05, dirt=.35, fade=.15, cut=False)
    ink = "#17181a"
    S, z0, sd = .86, 1.12, n * 7      # half a diagonal, the middle
    wind = lambda x, z: .05 * (np.asarray(x) / S) ** 2 * (1 if n % 2 else -1) + .018 * np.sin(z * 5 + sd) * np.abs(x) / S  # noqa: E731

    def cloth(u, v):
        a, b = (u - .5) * 2, (v - .5) * 2
        x, z = (a - b) / 2 * S, (a + b) / 2 * S
        return np.column_stack([x, wind(x, z), z0 + z])
    k.grid(cloth, 12, 12, c, thick=.004, sharp=60)
    blown = lambda V: V + np.column_stack([0 * V[:, 0], wind(V[:, 0], V[:, 2] - z0), 0 * V[:, 0]])  # noqa: E731
    with k.warp(blown):
        for s in (-1, 1):      # the black line along its edge
            for t in (-1, 1):
                a, b = np.array([s * S * .92, z0]), np.array([0, z0 + t * S * .92])
                for q in range(5):
                    p, e = a + (b - a) * q / 5, a + (b - a) * (q + 1) / 5
                    k.beam((p[0], -.0050, p[1]), (e[0], -.0050, e[1]), .0012, .016, Mat("paint", ink, .6, wear=0, dirt=.2), (0, 1, 0), 0)
        T = SIGNS[n]
        h = .135 if max(map(len, T)) < 8 else .115
        for i, t in enumerate(T):
            z = z0 + ((len(T) - 1) / 2 - i) * h * 1.45 - h * .5 + .02
            room = (S - abs(z + h / 2 - z0) - h * .45) * 2 * .86
            words(k, t, "RobotoCondensed", h, ink, 0, -.0055, z + h / 2, min(room, len(t) * h * .60), deep=.001)
    rod = Mat("plastic", "#d9d8d0", .4, wear=.2, dirt=.3)
    k.tube([(0, .014, .34), (0, .014, z0 + S)], .009, rod, 7), k.tube([(x, .014 + float(wind(x, 0)), z0) for x in np.linspace(-S, S, 9)], .007, rod, 6, simplify=False)
    k.box((0, .012, .30), (.06, .05, .20), ALU, .005)
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.tube([(sx * .03, .012 + sy * .025, .28), (sx * .42, sy * .42, .015)], .012, ALU, 7), k.box((sx * .42, sy * .42, .012), (.05, .05, .024), RUB, .006)
    if n % 2 == 0:
        k.pillow((.30, .30, .07), (.44, .24, .12), Mat("canvas", "#c9b48a", .95, wear=0, dirt=.5), .045, (6, 4, 2), puff=.012, noise=.025), k.pillow((-.28, -.26, .065), (.42, .24, .11), Mat("canvas", "#b8a47c", .95, wear=0, dirt=.5), .045, (6, 4, 2), puff=.012, noise=.03)
    else:      # small flags at its top
        for s in (-1, 1):
            k.tube([(0, .014, z0 + S - .01), (s * .16, .014, z0 + S + .34)], .005, PINE, 5)
            k.grid(lambda u, v, s=s: np.column_stack([s * (.075 + .085 * v + .24 * u), .014 + .03 * np.sin(u * 5 + v), z0 + S + .16 + .18 * v - .08 * u]), 5, 4, Mat("canvas", "#e8621a", .8, wear=0, dirt=.3, cut=False), thick=.002)


@kind("crowd_barrier", 5, {"street_work": 2, "construction": 1.5}, "roadwork", scale=(1, 1), budget=5000, coarse=700)
def crowd_barrier(k):
    """barriers of steel tube, hooked into one another: one, two in a line, a stack that leans, one with a board, one fallen over"""
    n = k.n
    st = Mat("galv", "#a6aaab", .42, wear=.3, dirt=.4) if n != 3 else Mat("paint", "#2f5a9a", .4, wear=.5, dirt=.4)
    W, H = 2.15, 1.08

    def one(feet=True):
        k.tube(fillet([(-W / 2, 0, .16), (-W / 2, 0, H), (W / 2, 0, H), (W / 2, 0, .16)], .09, closed=True), .019, st, 9, closed=True, up=(0, 1, 0))
        for x in np.linspace(-W / 2, W / 2, 20 if k.lod == 0 else 14)[1:-1]:
            k.tube([(x, 0, .16), (x, 0, H)], .0075, st, 5, caps=False)
        for s in (-1, 1):
            if feet:
                k.tube(fillet([(s * W * .36, -.30, .015), (s * W * .36, -.24, .035), (s * W * .36, -.04, .15), (s * W * .36, .04, .15), (s * W * .36, .24, .035), (s * W * .36, .30, .015)], .04), .015, st, 7)
            for z in (.42, .86):
                k.tube([(s * W / 2, 0, z), (s * (W / 2 + .035), 0, z), (s * (W / 2 + .035), 0, z + (.05 if s < 0 else -.05))], .007, st, 5)
    if n in (0, 3):
        one()
        if n == 3:
            k.box((0, -.024, .70), (1.15, .010, .42), Mat("plastic", "#e6e3da", .45, wear=.2, dirt=.35), .004), words(k, "PLEASE KEEP", "ArchivoBlack", .085, "#23364f", 0, -.030, .79, .95), words(k, "SIDEWALK CLEAR", "ArchivoBlack", .085, "#23364f", 0, -.030, .62, 1.0)
            for x in (-.5, .5):
                k.box((x, -.031, .895), (.012, .06, .02), BLACK, .002), k.box((x, -.031, .505), (.012, .06, .02), BLACK, .002)
    elif n == 1:
        for s, a in ((-1, 3), (1, -7)):
            with k.at(s * (W / 2 + .04), 0, 0, rz=a):
                one()
    elif n == 2:
        for i in range(5):
            with k.at(k.u(-.04, .04), .09 * i, .0, rx=-11, rz=k.u(-.8, .8)):
                one(feet=i % 2 == 0)
    else:
        with k.at(0, .5, .311, rx=105.7):
            one()


@kind("sign_stack", 3, {"construction": 2, "street_work": 2, "alley": .3}, "roadwork", scale=(1, 1), budget=5000, coarse=520, back=True)
def sign_stack(k):
    """signs that are not needed now, leaning against each other: detours, closed walks, arrows"""
    n = k.n
    org, wh = Mat("paint", "#e8661c", .35, wear=.3, dirt=.45), Mat("paint", "#e6e4dc", .35, wear=.3, dirt=.4)
    bk, ink = Mat("steel", "#a8abac", .45, wear=.2, dirt=.4), Mat("paint", "#17181a", .45, wear=.15, dirt=.2)

    def board(w, h, c, lines, arrow=0, size=.085):
        k.box((0, 0, h / 2), (w, .012, h), bk, .003)
        with k.at(0, -.0065, h / 2, rx=90):
            k.prism(rrect(w - .004, h - .004, .03, 3), 0, .0012, c, 0), k.prism(rrect(w - .03, h - .03, .025, 3), .0012, .0016, ink, 0, holes=[rrect(w - .055, h - .055, .02, 3)])
        m = len(lines) + (1.2 if arrow else 0)
        for i, t in enumerate(lines):
            words(k, t, "RobotoCondensed", size, "#17181a", 0, -.0085, h / 2 + ((m - 1) / 2 - i) * size * 1.5, min(w - .12, len(t) * size * .62), deep=.001)
        if arrow:
            with k.at(0, -.0078, h / 2 + ((m - 1) / 2 - len(lines) - .1) * size * 1.5, rx=90):
                k.prism([(arrow * x, y) for x, y in ((-.20, -.028), (.08, -.028), (.08, -.075), (.22, 0), (.08, .075), (.08, .028), (-.20, .028))][::arrow], 0, .0016, ink, 0)
    S = {0: [(.76, .61, org, ("DETOUR",), 1), (.61, .76, wh, ("SIDEWALK", "CLOSED"), 0), (.61, .61, org, ("BUMP",), 0)],
         1: [(1.22, .76, org, ("ROAD CLOSED", "TO THRU TRAFFIC"), 0), (.76, .61, org, ("DETOUR",), -1)],
         2: [(.61, .76, wh, ("PEDESTRIANS", "CROSS HERE"), -1), (.76, .76, org, ("TRENCH", "WORK"), 0), (.61, .91, wh, ("NO", "PARKING", "TODAY"), 0), (.76, .61, org, ("DETOUR",), 1)]}[n]
    for i, (w, h, c, t, a) in enumerate(S[::-1]):
        with k.at(k.u(-.16, .16) + .12 * (i - 1), .02 - .055 * i, .004, rx=-9 - 2.2 * i, rz=k.u(-3, 3)):
            board(w, h, c, t, a, .10 if w > 1 else .085)
    k.pillow((.34, -.36, .055), (.42, .24, .11), Mat("canvas", "#c4ae84", .95, wear=0, dirt=.5), .045, (6, 4, 2), puff=.012, noise=.025)
    for s in (-1, 1):
        with k.at(-.38, -.32 - .04 * s, .018, rz=70 + 9 * s):
            k.tube([(0, -.32, 0), (0, .32, 0)], .016, bk, 7)


@kind("raccoon", 4, {"alley": 1, "yard": .5, "park": .15}, "animals", scale=(.94, 1.08), budget=7000, coarse=520)
def raccoon(k):
    """who opens the bins at night: on all fours, sitting up with something in its hands, looking back, a young one"""
    n = k.n
    H = [.30, .30, .32, .22][n]
    base, pale, dark = lin(["#77706a", "#6f6a62", "#7f766a", "#7a7268"][n]), lin("#b8b0a2"), lin("#1c1a19")
    J = []
    add = lambda a, b, r, s, flat=None: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H) + ((flat,) if flat else ()))  # noqa: E731
    sit = n == 1
    if sit:
        add((-.24, .28), (-.10, .62), .33, .30), add((-.10, .62), (.04, .98), .28, .20)
        head = np.array([.12, 1.26])
        for s in (-1, 1):
            add((.02, .92, s * .17), (.16, .70, s * .20), .095, .070), add((.16, .70, s * .20), (.32, .78, s * .09), .062, .048), add((-.18, .20, s * .22), (.10, .10, s * .27), .17, .09), add((.10, .07, s * .27), (.30, .06, s * .26), .062, .058)
        tail = [(-.45, .12, 0), (-.72, .09, .16), (-.92, .08, .40), (-.96, .08, .64)]
    else:
        add((.32, .62), (-.05, .72), .26, .33, (0, 1.04)), add((-.05, .72), (-.46, .66), .33, .32, (0, 1.02)), add((.32, .62), (.54, .66), .22, .18)
        head = np.array([.66, .72])
        for s in (-1, 1):
            f = k.u(-.07, .07)
            add((.32, .50, s * .16), (.33 + f, .22, s * .17), .10, .066), add((.33 + f, .22, s * .17), (.38 + f, .055, s * .16), .058, .056)
            add((-.44, .52, s * .18), (-.36 - f, .24, s * .21), .17, .080), add((-.36 - f, .24, s * .21), (-.50 - f, .11, s * .20), .066, .052), add((-.50 - f, .08, s * .20), (-.36 - f, .055, s * .20), .052, .056)
        tail = [(-.72, .58, 0), (-1.0, .40, .05), (-1.28, .30, .10), (-1.54, .30, .16)]
    turn = k.each([.35, -.25, 1.25, -.6])
    c, sn = math.cos(turn), math.sin(turn)
    look = lambda f, u, s: (head[0] + f * c - s * sn, head[1] + u, s * c + f * sn)  # noqa: E731
    add(look(-.04, .0, 0), look(.06, -.01, 0), .185, .165), add(look(.10, -.05, 0), look(.26, -.085, 0), .095, .048)
    for s in (-1, 1):
        add(look(.02, -.05, s * .11), look(.10, -.06, s * .08), .085, .06)
    T = [P3(*p) * H for p in tail]
    for i, (a, b) in enumerate(zip(tail, tail[1:])):
        add(a, b, .115 - .010 * i, .110 - .014 * i)

    def coat(V):
        f, u, s = -V[:, 1] / H, V[:, 2] / H, V[:, 0] / H
        g = vnoise(V, .03, 7 + n, 2)
        m = np.clip(.5 + (u - (.55 if not sit else .4)) * 1.6 + (g - .5) * .9, 0, 1)[:, None]
        q = base * (.70 + .55 * m) * (1 - .25 * g[:, None]) + pale * .18
        # rings round the tail
        d = np.min([np.linalg.norm(V - a - np.clip((V - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)[:, None] * (b - a), axis=1) for a, b in zip(T, T[1:])], 0) < .13 * H
        L = np.linalg.norm(V - T[0], axis=1) / H
        w = ((d & (L > .12)) * np.clip(np.sin(L * 25) * 3, 0, 1))[:, None]
        q = q * (1 - w) + dark * w
        # the mask: black over the eyes, white above and below it, a white muzzle
        P = np.stack([(f - head[0]) * c + s * sn, u - head[1], s * c - (f - head[0]) * sn], 1)
        face = np.clip((P[:, 0] - .02) * 14, 0, 1) * (np.linalg.norm(P, axis=1) < .36)
        band = (face * np.clip((.060 - np.abs(P[:, 1] + .004 + .30 * np.maximum(0, np.abs(P[:, 2]) - .05))) * 45, 0, 1) * np.clip((np.abs(P[:, 2]) - .010) * 60, 0, 1))[:, None]
        white = (face * np.clip(np.clip((.032 - np.abs(P[:, 1] - .098 + .25 * np.abs(P[:, 2]))) * 60, 0, 1) + np.clip((-.055 - P[:, 1]) * 30, 0, 1), 0, 1))[:, None]
        q = q * (1 - white) + lin("#e6e1d6") * white
        q = q * (1 - band) + dark * band
        paw = np.clip((.10 - u) * 14, 0, 1)[:, None] * .8
        q = q * (1 - paw) + dark * 1.6 * paw
        return q * (.82 + .36 * vnoise(V * [1, 1, .5], .012, 3, 2))[:, None]
    z = H / .3
    skin, strands = flesh(k, J, FUR.but(scale=.4), coat, cell=.0190 * z, melt=.028 * z, rough=.012 * z, grain=.03, floor=0, seed=n, under=lambda P: np.full(len(P), .65))
    at = lambda f, u, s: P3(*look(f, u, s)) * H  # noqa: E731
    fr, side = at(1, 0, 0) - at(0, 0, 0), at(0, 0, 1) - at(0, 0, 0)
    fr, side = fr / np.linalg.norm(fr), side / np.linalg.norm(side)
    eyes = []
    for s in (-1, 1):
        o, t = at(-.02, .12, s * .105), at(-.03, .235, s * .150)      # round ears with a pale rim
        ear = lambda u, v, o=o, t=t: o + np.outer(v, t - o) + np.outer((u - .5) * 2 * .072 * H * np.sqrt(np.clip(1.02 - v ** 2.6, 0, 1)), side) + np.outer((1 - (2 * u - 1) ** 2) * -.028 * H * (1 - .6 * v), fr)  # noqa: E731
        k.grid(ear, 6, 5, FUR, thick=.006 * z, tint=lambda u, v: np.where(((v > .72) | (np.abs(u - .5) > .38))[:, None], lin("#cfc8ba"), base * .5))
        q = skin(at(.10, .005, s * .062), fr + side * s * .5 + [0, 0, .12], .0066 * z)
        ball(k, q, .0066 * z, EYE, 9), eyes.append((q, .009 * z))
    q = skin(at(.18, -.062, 0), fr + [0, 0, .1], .0065 * z)
    ball(k, q, .0072 * z, NOSE, 9, sz=.8), eyes.append((q, .010 * z))
    fc = at(.14, -.02, 0)
    brief = lambda P: (np.linalg.norm(P - fc, axis=1) < .15 * H) | (P[:, 2] < .16 * H)  # noqa: E731
    strands(1000, lambda P: np.where(brief(P), .013, .036) * z, eyes, 0, brief, lambda P: np.full(len(P), 2.0))
    if sit:      # a crust in its hands
        k.pillow(P3(.38, .80) * H, (.050, .030, .034), Mat("foam", "#c8954a", .9, wear=0, dirt=.2), .010, (3, 2, 2), puff=.004, noise=.01)


@kind("skunk", 3, {"yard": .5, "park": .2, "alley": .3}, "animals", scale=(.94, 1.08), budget=6500, coarse=460)
def skunk(k):
    """a striped skunk on its round: nose to the ground, tail behind it, tail up"""
    n = k.n
    H = .20
    blk, wh = lin("#171617"), lin("#dcd8cc")
    J = []
    add = lambda a, b, r, s, flat=None: J.append((P3(*a) * H, P3(*b) * H, r * H, s * H) + ((flat,) if flat else ()))  # noqa: E731
    add((.42, .60), (-.05, .74), .26, .36), add((-.05, .74), (-.60, .70), .36, .37), add((.42, .60), (.72, .50), .22, .17)
    head = (.84, .44) if n != 2 else (.86, .62)
    add((.60, .56), head, .19, .15), add(head, (head[0] + .24, head[1] - .10), .13, .055)
    for s in (-1, 1):
        f = k.u(-.10, .10)
        add((.42, .44, s * .17), (.44 + f, .07, s * .19), .11, .075), add((.44 + f, .06, s * .19), (.54 + f, .05, s * .19), .062, .05), add((-.52, .50, s * .20), (-.50 - f, .10, s * .22), .20, .085), add((-.52 - f, .06, s * .22), (-.36 - f, .05, s * .22), .068, .055)
    tail = [(-.92, .70, 0), (-1.35, .72, .06), (-1.85, .55, .16), (-2.2, .42, .30)] if n != 1 else [(-.90, .84, 0), (-1.05, 1.45, 0), (-1.10, 2.05, .02), (-1.35, 2.45, .05)]
    for i, (a, b) in enumerate(zip(tail, tail[1:])):
        add(a, b, .16 + .05 * i, .21 + .05 * i if i < 2 else .16)

    def coat(V):
        f, u, s = -V[:, 1] / H, V[:, 2] / H, V[:, 0] / H
        g = vnoise(V, .02, 7 + n, 2)
        stripe = np.clip((.075 - np.abs(np.abs(s) - (.05 + .10 * np.clip(.7 - f, 0, 1) ** .7))) * 26 + (g - .5) * 2, 0, 1) * np.clip((u - .66) * 7, 0, 1) * (f < .72)
        crown = np.clip((.10 - np.abs(s)) * 16, 0, 1) * np.clip((u - head[1] - .06) * 16, 0, 1) * (f > .56)
        nose = np.clip((.018 - np.abs(s)) * 80, 0, 1) * (f > head[0] + .02) * (u > head[1] - .05)
        t = np.clip((-f - .95) * 4, 0, 1) * np.clip((g - .42) * 6, 0, 1)
        w = np.clip(stripe + crown + nose + t, 0, 1)[:, None]
        return (blk * (1 - w) + wh * w) * (.82 + .36 * vnoise(V * [1, 1, .5], .010, 3, 2))[:, None]
    skin, strands = flesh(k, J, FUR.but(scale=.35), coat, cell=.0150, melt=.022, rough=.010, grain=.02, floor=0, seed=n, under=lambda P: np.full(len(P), .7))
    fr = P3(1, -.3) / np.linalg.norm(P3(1, -.3))
    eyes = []
    for s in (-1, 1):
        q = skin(P3(head[0] + .06, head[1] + .01, s * .05) * H, fr + np.array([s * .8, 0, .3]), .0036)
        ball(k, q, .0036, EYE, 8), eyes.append((q, .006))
        k.lathe([(0, -.004), (.009, -.002), (.008, .004), (0, .005)], FUR.but(tint=blk), 8, c=tuple(P3(head[0] - .05, head[1] + .07, s * .115) * H), sy=.5)
    q = skin(P3(head[0] + .20, head[1] - .08) * H, fr, .0042)
    ball(k, q, .0042, NOSE, 8), eyes.append((q, .006))
    brief = lambda P: (-P[:, 1] / H > .72) | (P[:, 2] < .16 * H)  # noqa: E731
    strands(1000, lambda P: np.where(brief(P), .0095, .024 + .030 * np.clip(P[:, 1] / H - .8, 0, 1)), eyes, 0, brief, lambda P: np.full(len(P), 2.0))
