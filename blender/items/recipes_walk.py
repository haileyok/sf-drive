"""What shops roll out onto the walk in the morning: racks of shirts, caps and scarves, souvenirs in tiers, bins of odds and ends, brooms in a barrel.
Everything printed on them is invented. The front looks at the street (-y); the back stands to the wall."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise
from itemparts import caster
from recipes_backdoor import printed
from recipes_escape import drape
from recipes_goods import words

OUT = {"sidewalk_shop": 0}      # only where a shop has them for sale: OUTSIDE, GOODS and LOCAL in items_place.py
CHROME = Mat("steel", "#b9bbbd", .22, wear=.1, dirt=.25)
WIRE = Mat("plastic", "#1d1e20", .4, wear=.35, dirt=.3)
CREAM = Mat("paint", "#dcd8cc", .45, wear=.35, dirt=.35)
BLACK = Mat("plastic", "#1a1b1d", .45, wear=.15, dirt=.25)
PINE = Mat("wood", "#c2a478", .65, wear=.25, dirt=.3)
DARK = Mat("wood", "#5d4330", .55, wear=.3, dirt=.3)
KRAFT = Mat("cardboard", "#b08d60", .9, wear=.2, dirt=.3)
WARES = dict(wear=0, dirt=.08, dust=.12)


def cloth(c, layer="canvas", **kw):
    return Mat(layer, c, .95, **{"wear": 0, "dirt": .08, "var": .04, "scale": .6, **kw})


def price(k, text, x, y, z, w=.16, h=.11, c="#efe6c4", ink="#b3261e", rx=0):
    """a card with a price written on it by hand"""
    with k.at(x, y, z, rx=rx):
        k.box((0, 0, 0), (w, .003, h), Mat("paper", c, .8, wear=0, dirt=.12), .0006)
        words(k, text, "PermanentMarker", h * .42, ink, 0, -.0032, 0, w * .84)


def gridwall(k, x, y, z0, z1, w, m, nx=6, nz=11, r=.0028):
    """a panel of welded wire, its face at y"""
    k.tube([(x - w / 2, y, z0), (x + w / 2, y, z0), (x + w / 2, y, z1), (x - w / 2, y, z1)], .005, m, 6, closed=True)
    for i in range(1, nx):
        a = x - w / 2 + w * i / nx
        k.tube([(a, y, z0), (a, y, z1)], r, m, 4, detail=True)
    for i in range(1, nz):
        a = z0 + (z1 - z0) * i / nz
        k.tube([(x - w / 2, y - .004, a), (x + w / 2, y - .004, a)], r, m, 4, detail=True)


def feet(k, x, y, m, D=.50, z=.0):
    """a T foot of tube under a panel"""
    k.tube([(x, y - D / 2, z + .016), (x, y + D / 2, z + .016)], .014, m, 8), k.tube([(x, y, z + .016), (x, y, z + .20)], .012, m, 8)
    for s in (-1, 1):
        k.lathe([(0, 0), (.017, 0), (.017, .022), (0, .026)], BLACK, 10, c=(x, y + s * D / 2, z), detail=True)


def tee(k, x, y, z, c, seed=0, w=.50, h=.68, long=False, dye=None, neck="#dddad0", hanger=True):
    """a shirt on a hanger, seen from the front; its chest is flat enough to print on. y = the middle of it, z = the shoulders"""
    m = cloth(c)
    n, rows = (32, 15) if dye else (28, 9)
    a = np.linspace(0, TAU, n, endpoint=False)
    R = []
    for i in range(rows):
        t = i / (rows - 1)                      # from the hem up to the neck
        d = 1 - t
        hw = np.interp(t, [0, .75, .90, .96, 1], [w * .5, w * .49, w * .485, w * .34, w * .17])
        dp = np.interp(t, [0, .35, .85, .96, 1], [.032, .044, .046, .032, .022])
        X = hw * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .75
        e = max(0, d - .42) / .58               # folds only below what is printed
        f = .018 * e * np.sin(X * 34 + seed * 1.7 + 1.2 * np.sin(X * 11 + seed)) + .012 * e * np.sin(X * 13 + seed)
        Y = dp * np.sin(a) + f
        Z = -h * d + .010 * np.sin(X * 14 + seed) * d - .05 * np.abs(X / (w * .5)) ** 1.5 * t ** 6
        R.append(np.column_stack([x + X, y + Y, z + Z]))
    if dye:
        o, cols = np.array([x + .02, y, z - .30]), np.array([lin(q) for q in dye])

        def tint(V):
            d = V - o
            r = np.hypot(d[:, 0], d[:, 2])
            s = (np.arctan2(d[:, 2], d[:, 0]) / TAU * len(cols) + r * 9 + .5 * vnoise(V, .07, seed)) % len(cols)
            i = np.floor(s).astype(int)
            f = np.clip((s - i - .55) / .45, 0, 1)[:, None]
            return cols[i] * (1 - f) + cols[(i + 1) % len(cols)] * f
        k.loft(R, m, (False, False), sharp=180, tint=tint)
    else:
        k.loft(R, m, (False, False), sharp=180)
    for s in (-1, 1):
        A = [(x + s * w * .40, y, z - .085), (x + s * w * .60, y - .004, z - .19)] + ([(x + s * w * .66, y - .012, z - .42), (x + s * w * .62, y - .016, z - .62)] if long else [])
        P = spline(A, 3) if long else np.array([A[0], np.mean(A, 0) + [0, 0, .004], A[1]])
        k.tube(P, np.linspace(.082, .052 if long else .088, len(P)), m if not dye else m.but(tint=lin(dye[s > 0])), 10, flat=.36, up=(0, 1, 0), sharp=120)
        if not long:                             # the hem of the sleeve
            k.tube([P[-1] + [-s * .010, 0, .012], P[-1]], .0895, m.but(tint=(lin(c) if not dye else lin(dye[s > 0])) * .86), 10, flat=.36, up=(0, 1, 0), detail=True, caps=False)
    k.tube(np.column_stack([x + .078 * np.cos(q := np.linspace(0, TAU, 17)[:-1]), y + .026 * np.sin(q), z - .012 - .030 * np.clip(-np.sin(q), 0, 1)]), .008, m.but(tint=lin(c) * .82 if not dye else lin(neck)), 6, closed=True)
    k.grid(lambda u, v: np.column_stack([x + (u - .5) * .13, y + .010 + 0 * u, z - .055 + .06 * v]), 1, 1, cloth(c).but(tint=lin(c) * .4))
    if hanger:
        k.tube(spline([(x, y, z + .010), (x, y, z + .035), (x + .018, y, z + .052), (x, y, z + .068), (x - .014, y, z + .056)], 4), .0017, CHROME, 5)
        k.tube([(x - w * .36, y, z - .055), (x, y, z + .010), (x + w * .36, y, z - .055)], .0065, BLACK, 6)


def chip(k, P, z0, z1, m, **kw):
    """a flat piece without its underside: a face at z1 and the edge down to z0"""
    P = np.asarray(P, float)[:, :2]
    n = len(P)
    V = np.vstack([np.column_stack([P, np.full(n, z1)]), np.column_stack([P, np.full(n, z0)])])
    k.add(V, [list(range(n))] + [[i, i + n, (i + 1) % n + n, (i + 1) % n] for i in range(n)], m, sharp=30, solid=False, **kw)


def art(k, sort, x, z, s, front, a="#c8452c", b="#e3a83c", c="#2f5a7a"):
    """a drawing of flat shapes for a chest or a bag: front(x, z) = y of what it lies on"""
    def flat(P, col, up=0.0):
        P = np.asarray(P, float) * s + [x, z]
        y = min(front(q[0], q[1]) for q in P) - .0016 - up
        V = np.column_stack([P[:, 0], np.full(len(P), y), P[:, 1]])
        k.add(V, [list(range(len(V)))], Mat("paper", col, .85, wear=0, dirt=.1), sharp=20, solid=False)
    disc = lambda r, cx=0, cz=0, n=18: [(cx + r * math.cos(t), cz + r * math.sin(t)) for t in np.linspace(0, TAU, n, endpoint=False)]  # noqa: E731
    box = lambda x0, z0, x1, z1: [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]  # noqa: E731
    if sort == "sun":           # a sun over three waves
        flat(disc(.40, 0, .10, 22), a)
        for i, (q, col) in enumerate(((-.12, b), (-.28, c), (-.44, c))):
            X = np.linspace(-.52, .52, 13)
            for j in range(12):
                f = lambda t: q + .045 * math.sin(t * 12 + i)  # noqa: E731
                flat([(X[j], f(X[j]) - .05), (X[j + 1], f(X[j + 1]) - .05), (X[j + 1], f(X[j + 1]) + .05), (X[j], f(X[j]) + .05)], col, .0006)
    elif sort == "bridge":      # two towers, a deck, cables
        flat(disc(.44, 0, 0, 24), b)
        flat(box(-.44, -.17, .44, -.12), a, .0006)
        for t in (-.22, .22):
            flat(box(t - .035, -.36, t + .035, .28), a, .0010)
        cable = lambda t: -.10 + .36 * (min(abs(t + .22), abs(t - .22)) / .22 - 1) ** 2 if abs(t) < .22 else -.10 + .36 * (1 - (abs(t) - .22) / .22) ** 2  # noqa: E731
        X = np.linspace(-.42, .42, 17)
        for j in range(16):
            flat([(X[j], cable(X[j]) - .014), (X[j + 1], cable(X[j + 1]) - .014), (X[j + 1], cable(X[j + 1]) + .014), (X[j], cable(X[j]) + .014)], a, .0012)
    elif sort == "car":         # the car of a cable line, from the side
        flat(box(-.46, -.20, .46, .02), a), flat(box(-.42, .02, .42, .22), b), flat([(-.50, .22), (.50, .22), (.38, .31), (-.38, .31)], a, .0006)
        for i in range(5):
            flat(box(-.38 + i * .16, .05, -.27 + i * .16, .19), c, .0008)
        for t in (-.24, .24):
            flat(disc(.075, t, -.24, 12), "#1f2022", .0008)
    elif sort == "heart":
        t = np.linspace(0, TAU, 26, endpoint=False)
        X, Z = 16 * np.sin(t) ** 3 / 34, (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 34
        for j in range(26):
            flat([(0, 0), (X[j], Z[j]), (X[(j + 1) % 26], Z[(j + 1) % 26])], a)
    elif sort == "hills":       # houses on a steep street
        for i in range(5):
            h, col = -.42 + i * .13, (a, b, c, "#e6e0cf", "#6f8f7a")[i]
            flat(box(-.46 + i * .185, -.46, -.285 + i * .185, h + .34), col)
            flat([(-.46 + i * .185, h + .34), (-.285 + i * .185, h + .34), (-.3725 + i * .185, h + .46)], "#3a3230", .0002)
            flat(box(-.415 + i * .185, h + .14, -.33 + i * .185, h + .26), "#22262b", .0006)
    elif sort == "crab":
        flat([(.30 * math.cos(t), .19 * math.sin(t)) for t in np.linspace(0, TAU, 18, endpoint=False)], a)
        for e in (-1, 1):
            for i in range(3):
                flat([(e * .26, -.04 - i * .05), (e * .46, .02 - i * .10), (e * .50, -.16 - i * .09), (e * .47, -.06 - i * .09)][::e], a, .0002)
            flat(disc(.10, e * .38, .26, 10), a, .0004), flat([(e * .24, .08), (e * .30, .05), (e * .40, .22), (e * .34, .24)][::e], a, .0002)


@kind("tee_wall", 6, OUT, "shop goods", scale=(1, 1), budget=8400, coarse=1100, back=True)
def tee_wall(k):
    """0 a panel of souvenir shirts, 1 shirts dyed in spirals, 2 hooded sweaters for people who came without one, 3 black shirts, 4 small ones for children, 5 a rail with one shirt turned to the street"""
    n = k.n
    if n == 5:
        L, H = 1.15, 1.42
        for s in (-1, 1):
            k.tube([(s * L / 2, -.24, .09), (s * L / 2, .24, .09)], .012, CHROME, 8), k.tube([(s * L / 2, 0, .09), (s * L / 2, 0, H)], .012, CHROME, 9)
            for y in (-.21, .21):
                caster(k, s * L / 2, y, .085, .025, k.u(0, 360))
        k.tube([(-L / 2, 0, H), (L / 2, 0, H)], .0125, CHROME, 9), k.tube([(-L / 2, 0, .20), (L / 2, 0, .20)], .008, CHROME, 7)
        pal = ["#b9443a", "#2f4a63", "#d8d2c2", "#43574a", "#d39a3e", "#25272b", "#8fa7b4", "#e6e1d5", "#6a3f55", "#c9b48c", "#34586b"]
        for i, c in enumerate(pal):
            with k.at(-L / 2 + .10 + i * .092, 0, H - .055, rz=90 + k.u(-7, 7)):
                m = cloth(c)
                q = np.linspace(0, TAU, 12, endpoint=False)
                k.loft([np.column_stack([w * np.sign(np.cos(q)) * np.abs(np.cos(q)) ** .6, d * np.sin(q) + .012 * f * np.sin(np.cos(q) * 7 + i), np.full(12, z)]) for w, d, z, f in ((.25, .020, -.66, 1), (.245, .024, -.35, .6), (.24, .022, -.12, 0), (.10, .014, -.03, 0))], m, (False, True), sharp=120)
                for s in (-1, 1):
                    k.tube([(s * .20, 0, -.09), (s * .29, 0, -.23)], (.070, .075), m, 7, flat=.3, up=(0, 1, 0))
                k.tube([(0, 0, -.02), (0, 0, .040), (.012, 0, .062)], .0016, CHROME, 4, detail=True)
        with k.at(0, -.375, 0):                  # on an arm in front of the others
            tee(k, 0, 0, H - .06, "#e4dfd1", 3)
            k.tube([(0, .375, H + .010), (0, -.02, H + .010), (0, -.03, H + .022)], .005, CHROME, 6)
            art(k, "sun", 0, H - .31, .23, lambda x, z: -.046)
            printed(k, "FOG CITY", "Righteous", .034, "#2f4a63", 0, -.05, H - .48, .22)
        price(k, "2 FOR 20", -L * .36, -.03, H + .085, .21, .12)
        return
    W, H = k.each([1.42, 1.42, 1.50, 1.20, 1.30, 1]), 1.86
    m = k.each([WIRE, CREAM, WIRE, CREAM, CREAM, WIRE])
    gridwall(k, 0, 0, .20, H, W, m, 12, 14)
    for s in (-1, 1):
        feet(k, s * W * .38, 0, m)
    long, small = n == 2, n == 4
    w, h = (.55, .66) if long else (.33, .43) if small else (.50, .68)
    step = W / (4 if small else 3 if n == 1 or n == 3 else 3)
    rows = [H - .06, H - .60, H - 1.14] if small else [H - .07, H - .88]
    C = k.each([["#e4dfd1", "#2f4a63", "#b9443a", "#8fa7b4", "#e4dfd1", "#25272b"], ["#ffffff"] * 6, ["#2b3a4f", "#7a2f2c", "#8b8d8f", "#3c4a3e", "#25272b", "#b9a98a"],
                ["#222326"] * 6, ["#e6c14e", "#d98a9a", "#8fb8c4", "#e4dfd1", "#c8553c", "#7fa07a", "#e4dfd1", "#6d86b0", "#d9a0b0", "#e0b04a", "#9ab8a0", "#c86a4a"], []])
    T = k.each([["FOG CITY", "49 HILLS", "I WALKED UP", "COLD IN JULY", "HILLS\u2009&\u2009FOG", "BAY RAT"], [""] * 6, ["FOG CITY", "FRISKY BAY", "I FORGOT MY COAT", "SEA LEVEL ISH", "49 HILLS", "FOG CITY"],
                ["NIGHT HERON", "STATIC GULLS", "LOW TIDE", "THE ANCHORITES", "SALT WIFE", "WET CEMENT"], ["SMALL FRY", "TINY CRAB", "FOG CUB", "HILL KID"] * 3, []])
    A = k.each([["bridge", "car", "heart", "hills", "crab", "sun"], [None] * 6, ["bridge", None, None, "sun", None, "car"], ["sun", "crab", "heart", "bridge", "sun", "hills"], ["crab", "crab", "sun", "hills", "car", "heart"] * 2, []])
    dyes = [["#c8452c", "#e3a83c", "#5a8f5a", "#2f6a9a", "#6a4a8a"], ["#2f6a9a", "#dfe6e6", "#4a9aa0", "#dfe6e6"], ["#6a4a8a", "#d06a9a", "#e8d9c0", "#d06a9a"], ["#e3a83c", "#c8452c", "#f0e0b0"], ["#2a2c30", "#8a8d92", "#d9d9d6", "#54575c"], ["#4a8a5a", "#e4c84a", "#2f5a4a"]]
    fonts = ["Righteous", "Shrikhand", "PermanentMarker", "AlfaSlabOne", "Bungee", "Righteous"]
    i = 0
    for r, z in enumerate(rows):
        for q in range(4 if small else 3):
            if not (n == 3 and i >= 6) and i < len(C):
                x = (q - (1.5 if small else 1)) * step * (.93 if small else .94)
                y = -.075 - .014 * ((q + r) % 2)
                tee(k, x, y, z, C[i], i + n * 7, w, h, long, dyes[i] if n == 1 else None)
                k.tube([(x, .002, z + .055), (x, y - .02, z + .055)], .003, m, 5)
                light = sum(lin(C[i])) > .8
                front = lambda a, b, y=y: y - .0475  # noqa: E731
                s = w * .42
                if A[i]:
                    ink = ("#c8452c", "#e3a83c", "#2f5a7a") if light else ("#d8d2c2", "#c86a3c", "#8fa7b4") if n == 3 else ("#d9543a", "#ecc25a", "#e8e2d2")
                    art(k, A[i], x, z - h * .33, s, front, *ink)
                if T[i]:
                    printed(k, T[i], fonts[(i * (1 if n != 3 else 5) + n) % 6], .036 * w / .5 * (1.35 if small else 1), "#23303f" if light else "#e9e2cf", x, y - .06, z - h * (.60 if A[i] else .34), w * .56)
                if long:                         # the pouch, the hood behind the neck, its cords
                    M = cloth(C[i])
                    with k.at(x, y - .047, z - h * .80):
                        k.box((0, 0, 0), (.28, .010, .14), M.but(tint=lin(C[i]) * .88), .006)
                    k.pillow((x, y + .012, z + .005), (.25, .085, .13), M.but(tint=lin(C[i]) * .92), .04, (4, 2, 3), noise=.008)
                    for s_ in (-1, 1):
                        k.tube([(x + s_ * .035, y - .040, z - .05), (x + s_ * .040, y - .054, z - .19)], .0028, Mat("canvas", "#ddd8cc", .9, wear=0), 4, detail=True)
            i += 1
    price(k, k.each(["3 / $25", "DYED HERE", "WARM! $29", "TOUR LEFTOVERS", "KIDS $9", ""]), W * .30, -.035, .32, .27, .15)


@kind("cap_spinner", 5, OUT, "shop goods", scale=(1, 1), budget=8100, coarse=1000)
def cap_spinner(k):
    """0 caps on a turning stand, 1 knitted hats, 2 sun hats and visors, 3 sunglasses on four sides with a mirror, 4 keyrings and pins"""
    n = k.n
    m = k.each([CHROME, WIRE, CREAM, Mat("paint", "#e3e0d8", .4, wear=.3, dirt=.3), WIRE])
    k.lathe(fillet([(0, 0), (.24, 0), (.24, .018), (.05, .045), (0, .045)], .006, 2), m, 28)
    H = (1.76, 1.62, 1.70, 1.62, 1.58)[n]
    k.tube([(0, 0, .04), (0, 0, H)], .016, m, 12)
    if n < 3:
        tiers = 5 if n < 2 else 4
        num = (6, 7, 5)[n]
        R = (.15, .15, .13)[n]
        pal = k.each([["#25272b", "#2f4a63", "#b9443a", "#e2ddcf", "#4a5a44", "#c9a24a", "#8b8d8f"], ["#7a2f2c", "#2b3a4f", "#c9b48c", "#25272b", "#5a7a6a", "#d0733a", "#8b8d8f", "#e2ddcf"], ["#d9c391", "#c8ad78", "#e6dcc0", "#8f7a55", "#dfd0a8"]])
        for t in range(tiers):
            z = H - .16 - t * (.30 if n < 2 else .37)
            k.tube([(R * math.cos(a), R * math.sin(a), z + .055) for a in np.linspace(0, TAU, 21)[:-1]], .004, m, 6, closed=True)
            for a in (0, 1, 2):
                k.tube([(0, 0, z + .055), (R * math.cos(a * TAU / 3), R * math.sin(a * TAU / 3), z + .055)], .0035, m, 5, detail=True)
            for i in range(num):
                if k.chance(.06):
                    continue
                c = pal[int(k.u(0, len(pal)))]
                with k.at(rz=360 * (i + .5 * (t % 2)) / num + t * 11 + k.u(-4, 4)):
                    if n == 0:           # hung by the strap: the crown outwards, the peak down
                        M = cloth(c)
                        with k.at(0, -R - .075, z, rx=62 + k.u(-6, 6)):
                            k.lathe([(.092, -.01), (.093, .03), (.082, .072), (.052, .100), (0, .108)], M, 12, sy=1.1, sharp=90)
                            k.lathe([(0, .113), (.009, .111), (.009, .106)], M, 6, detail=True)
                            f = lambda u, v: np.column_stack([(u - .5) * .165 * (1 - .10 * v ** 2), -.092 - .072 * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1)) * v + .04 * (2 * u - 1) ** 2 * (1 - v * .4), .0 - .012 * v - .020 * (2 * u - 1) ** 2])  # noqa: E731
                            k.grid(f, 6, 2, M.but(tint=lin(c) * .85), thick=.004)
                            if i % 2 == 0:
                                k.box((0, -.104, .040), (.066, .005, .036), cloth(("#e2ddcf", "#c8452c", "#e3a83c", "#2f5a7a")[(i // 2 + t) % 4]), .002)
                    elif n == 1:         # knitted: a band rolled up, stripes, a bobble
                        M = cloth(c, "fleece", scale=1.4)
                        c2 = lin(pal[int(k.u(0, len(pal)))])
                        with k.at(0, -R - .055, z - .02, rx=8):
                            strip = i % 3 == 0
                            k.lathe([(.094, -.105), (.100, -.075), (.100, -.045), (.092, -.040), (.094, 0), (.080, .055), (.045, .088), (0, .094)], M, 12, sy=.55, sharp=110, tint=(lambda V, c=lin(c), c2=c2: np.where((np.floor((V[:, 2] + .5) / .028) % 2 == 0)[:, None], c, c2)) if strip else M.tint)
                            if i % 2:
                                k.lathe([(0, -.026), (.020, -.018), (.027, 0), (.020, .018), (0, .026)], cloth("#e2ddcf" if i % 4 == 1 else c, "fleece"), 8, c=(0, 0, .108), sharp=120)
                    else:                # straw brims, face on
                        M = Mat("straw", c, .85, wear=0, dirt=.1, scale=.7)
                        r = (.165, .185, .15)[i % 3]
                        with k.at(0, -R - .03, z - .02, rx=78 + k.u(-5, 5)):
                            k.lathe([(.088, 0), (.092, .012), (r * .75, .006), (r, -.012), (r, -.016), (r * .75, .002), (.088, -.004)], M, 18, sy=1.08, sharp=100)
                            k.lathe([(.090, .0), (.090, .062), (.076, .090), (.040, .100), (0, .096)], M, 14, sy=1.1, sharp=100)
                            k.lathe([(.0915, .010), (.0925, .038), (.0905, .040)], cloth(("#25272b", "#b9443a", "#2f4a63", "#e2ddcf")[(i + t) % 4]), 14, sy=1.1)
        with k.at(0, 0, H):
            k.lathe([(0, .03), (.02, .02), (.02, 0), (0, 0)], m, 10)
            with k.at(rz=k.u(-14, 14)):
                price(k, k.each(["CAPS $12", "KNIT  $10", "HATS\u2009$15", "", ""]), 0, 0, .09, .27, .13)
    elif n == 3:
        col = Mat("paint", "#e8e5dc", .35, wear=.2, dirt=.25)
        k.box((0, 0, .98), (.24, .24, 1.16), col, .004)
        k.box((0, 0, .385), (.30, .30, .03), col, .004), k.box((0, 0, 1.575), (.30, .30, .03), col, .004)
        fr = ["#1c1c1e", "#6a3f22", "#b9443a", "#d8d2c2", "#2f5a7a", "#c9a24a", "#3f5f46"]
        for f in range(4):
            with k.at(rz=90 * f):
                for r in range(9):
                    z = 1.50 - r * .122
                    if k.chance(.07):
                        continue
                    M = Mat("plastic", k.pick(fr), .2, wear=0, dirt=.05)
                    gl = Mat("plastic", k.pick(["#17191c", "#2b2620", "#1e2a30", "#3a2418"]), .06, wear=0, dirt=.04)
                    k.box((0, -.128, z + .022), (.050, .016, .010), col, 0, detail=True)
                    rd = r % 3
                    for s in (-1, 1):
                        O = rrect(.056, .043, .016 if rd else .0205, 2, s * .034, 0) if rd != 1 else circle(.026, 10, 0, s * .034)[:, :2]
                        with k.at(0, -.150, z, rx=90 + 6):
                            chip(k, O, 0, .004, M), chip(k, (O - [s * .034, 0]) * .80 + [s * .034, 0], .004, .0046, gl)
                        k.box((s * .066, -.140, z + .012), (.006, .034, .006), M, 0, detail=True)
                    k.tube([(-.010, -.152, z + .008), (0, -.153, z + .012), (.010, -.152, z + .008)], .0022, M, 3, detail=True)
                    if r % 2 == 0:
                        k.box((.0, -.152, z - .024), (.018, .001, .012), Mat("paper", "#e9e6dc", .8), 0, detail=True)
        with k.at(0, 0, 1.70):
            k.box((0, 0, 0), (.22, .012, .20), col, .004), k.box((0, -.0072, 0), (.19, .002, .17), Mat("steel", "#cfd6da", .04, wear=0, dirt=.05), .0005)
            price(k, "$8  2/$14", 0, .010, .155, .24, .10)
    else:                                # flat boards with hooks full of small things
        for f in range(4):
            with k.at(rz=90 * f + 45):
                gridwall(k, .165, 0, .42, H - .04, .31, WIRE, 4, 12)
                for r in range(7):
                    for q in range(4):
                        for sd in (-1, 1):
                            if k.chance(.17):
                                continue
                            x, z = .045 + q * .078, H - .10 - r * .148
                            c = k.pick(["#c8452c", "#e3a83c", "#2f6a9a", "#5a8f5a", "#d9d4c4", "#25272b", "#d06a9a", "#8a5a34"])
                            M = Mat("plastic", c, .25, wear=0, dirt=.05)
                            k.tube([(x, 0, z), (x, sd * .030, z)], .0014, CHROME, 3, caps=False, detail=True)
                            k.box((x, sd * .026, z - .014), (.0016, .0016, .022), CHROME, 0, detail=True)
                            what = (r * 3 + q) % 4
                            with k.at(x, sd * .026, z - .044):
                                if what == 0:
                                    k.box((0, 0, 0), (.026, .005, .044), M, 0)
                                elif what == 1:
                                    k.lathe([(0, -.017), (.0155, -.007), (.0155, .007), (0, .017)], M, 5, sharp=80, least=5)
                                elif what == 2:
                                    k.box((0, 0, -.004), (.040, .010, .016), M, 0), k.box((0, 0, .009), (.030, .008, .012), M.but(tint=lin("#e6dfc8")), 0)
                                else:
                                    with k.at(rx=90 if sd < 0 else -90):
                                        chip(k, [(.018 * math.cos(a) * (1 if j % 2 else .5), .018 * math.sin(a) * (1 if j % 2 else .5)) for j, a in enumerate(np.linspace(0, TAU, 10, endpoint=False))], -.002, .002, M)
        price(k, "NAMES A \u2013 Z", 0, 0, H + .07, .26, .11)


@kind("magnet_board", 4, OUT, "shop goods", scale=(1, 1), budget=8400, coarse=900, back=True)
def magnet_board(k):
    """a sheet of steel on legs, full of magnets: cars of the cable line, bridges, crabs, letters, fruit"""
    n = k.n
    W, H = k.each([(.90, 1.10), (.70, 1.25), (1.10, .95), (.80, 1.15)])
    z0 = 1.72 - H
    m = k.each([CREAM, WIRE, PINE, CREAM])
    lean = 7
    with k.at(0, .06, 0, rx=lean):
        k.box((0, 0, z0 + H / 2), (W, .010, H), Mat("paint", k.each(["#e6e2d6", "#24272b", "#d9d3c2", "#3f6a78"]), .45, wear=.2, dirt=.2), .002)
        for s in (-1, 1):
            k.box((s * (W / 2 + .010), 0, z0 + H / 2), (.022, .026, H + .04), m, .003), k.box((0, 0, z0 + H / 2 + s * (H / 2 + .010)), (W, .026, .022), m, .003)
            k.box((s * (W / 2 - .05), .012, z0 / 2 + .02), (.030, .022, z0 + .02), m, .003)
        nx, nz = int(W / .082), int(H / .088)
        cols = ["#c8452c", "#e3a83c", "#2f6a9a", "#5a8f5a", "#e6dfc8", "#25272b", "#d06a9a", "#8a5a34", "#e07a3a"]
        for i in range(nx):
            for j in range(nz):
                if k.chance(.10):
                    continue
                x, z = (i - (nx - 1) / 2) * .082 + k.u(-.006, .006), z0 + (j + .7) * .088 + k.u(-.006, .006)
                what = (i // 2 + (j // 2) * 3 + n) % 6
                c, c2 = k.pick(cols), k.pick(cols)
                M, M2 = Mat("plastic", c, .3, wear=0, dirt=.05), Mat("plastic", c2, .3, wear=0, dirt=.05)
                with k.at(x, -.006, z, ry=k.u(-9, 9), rx=0):
                    with k.at(rx=90):             # x to the right, y up, z to the street
                        if what == 0:             # a cable car
                            r = Mat("plastic", "#8a2f26" if (i + j) % 3 else "#2f5a46", .3, wear=0, dirt=.05)
                            k.box((0, -.008, .004), (.058, .018, .008), r, 0), k.box((0, .008, .004), (.050, .015, .007), Mat("plastic", "#e3cf98", .3, wear=0), 0), k.box((0, .018, .004), (.062, .006, .009), r, 0)
                        elif what == 1:           # a bridge
                            r = Mat("plastic", "#b8452f", .35, wear=0, dirt=.05)
                            k.box((0, -.010, .003), (.066, .005, .006), r, 0)
                            for s in (-1, 1):
                                k.box((s * .017, .002, .003), (.006, .044, .006), r, 0)
                            k.tube([(-.033, -.006, .003), (-.017, .022, .003), (0, -.002, .003), (.017, .022, .003), (.033, -.006, .003)], .0012, r, 3)
                        elif what == 2:           # a crab
                            r = Mat("plastic", "#c8502c", .3, wear=0, dirt=.05)
                            k.lathe([(0, .012), (.014, .009), (.022, 0)], r, 7, sy=.7)
                            for s in (-1, 1):
                                k.lathe([(0, .007), (.008, 0)], r, 5, c=(s * .024, .017, 0))
                        elif what == 3:           # a picture under a dome of resin
                            k.lathe([(0, .0075), (.019, .006), (.026, 0)], M, 9)
                            k.lathe([(0, .0085), (.010, .0078), (.011, .0070)], M2, 6, detail=True)
                        elif what == 4:           # an oblong with a word
                            k.box((0, 0, .002), (.062, .038, .004), M, 0)
                            k.box((0, -.007, .0042), (.050, .012, .0008), M2, 0, detail=True)
                        else:                     # a letter
                            k.letters("AEFHKLMNTVWXYZ"[int(k.u(0, 14))], "Righteous", .045, .0038, M, 0, 0, 0)
        price(k, k.each(["$4 EACH  3 FOR $10", "MAGNETS!", "$3", "YOUR LETTER HERE"]), 0, 0, z0 + H + .085, W * .55, .12)
    for s in (-1, 1):                    # the leg behind
        k.beam((s * W * .30, .10, z0 + H * .55), (s * W * .34, .46, .012), .024, .018, m if n == 2 else CHROME if n != 1 else WIRE, bev=.002)
    k.box((0, .30, .36), (W * .62, .014, .02), m if n == 2 else CHROME, .002)


def tote(k, x, z, y, c, w=.36, h=.39, seed=0, handle=None):
    """a flat bag of canvas on a peg; z = the peg"""
    m = cloth(c, dirt=.12)

    def f(side):
        def g(u, v):
            X = (u - .5) * w * (1 - .05 * np.sin(v * math.pi))
            bul = .030 * np.sin(np.clip(u, 0, 1) * math.pi) ** .5 * np.sin(np.clip(1 - v, 0, 1) * math.pi * .55 + .2)
            return np.column_stack([x + X, y + side * bul + .007 * np.sin(X * 19 + seed + v * 2) * v, z - .20 - h * (1 - v) + .012 * np.abs(2 * u - 1) ** 2 * v])
        return g
    k.grid(f(-1), 10, 8, m), k.grid(lambda u, v: f(1)(1 - u, v), 6, 4, m)
    H = Mat("canvas", handle or c, .95, wear=0, dirt=.15)
    for s in (-1, 1):
        k.tube(spline([(x - .085, y + s * .010, z - .21), (x - .05, y + s * .008, z - .08), (x - .006, y, z + .004), (x + .006, y, z + .004), (x + .05, y + s * .008, z - .08), (x + .085, y + s * .010, z - .21)], 3), .011, H, 5, flat=.25, up=(0, 1, 0))
    return lambda a, b: y - .030


@kind("tote_rack", 5, OUT, "shop goods", scale=(1, 1), budget=8000, coarse=900, back=True)
def tote_rack(k):
    """0 cloth bags on a frame of pine, 1 backpacks on wire, 2 handbags on a tree, 3 string bags and baskets, 4 purses of coloured felt"""
    n = k.n
    if n in (0, 3):
        W, H = 1.18, 1.72
        for s in (-1, 1):
            for t in (-1, 1):
                k.beam((s * W / 2, t * .30, 0), (s * W / 2, t * .022, H), .042, .021, PINE, up=(1, 0, 0), bev=.002)
            k.beam((s * W / 2 - s * .012, -.17, .74), (s * W / 2 - s * .012, .17, .74), .035, .014, PINE, bev=.002)
            k.lathe([(0, -.012), (.009, -.012), (.009, .012), (0, .012)], CHROME, 8, c=(s * W / 2, 0, H - .06))
        yb = lambda z: -.30 + .278 * z / H  # noqa: E731
        T = [("FOG CITY", "#d9d0b8", "bridge"), ("GOOD BREAD", "#c9d0c4", "sun"), ("CARRY ON UPHILL", "#d9d0b8", "hills"), ("TWO CRABS", "#2f4a63", "crab"), ("BOOKS ETC", "#d9d0b8", None), ("49 HILLS", "#b9564a", "heart")]
        for r, z in enumerate((1.60, .90)):
            k.beam((-W / 2 - .02, yb(z) - .016, z), (W / 2 + .02, yb(z) - .016, z), .055, .016, PINE, up=(0, 1, 0), bev=.002)
            for q in range(3):
                x, y = (q - 1) * .385, yb(z) - .030
                k.tube([(x, y + .01, z), (x, y - .075, z + .018)], .008, PINE, 7)
                if n == 0:
                    t, c, a = T[r * 3 + q]
                    f = tote(k, x, z + .010, y - .045, c, seed=r * 3 + q)
                    dark = sum(lin(c)) < .8
                    if a:
                        art(k, a, x, z - .36, .20, f, *(("#d9d0b8", "#e3a83c", "#c86a3c") if dark else ("#b9443a", "#d9a24a", "#2f5a7a")))
                    printed(k, t, ("Righteous", "Lobster", "PermanentMarker", "Shrikhand", "AbrilFatface", "Limelight")[r * 3 + q], .026 if a else .040, "#e9e2cf" if dark else "#25313d", x, y - .09, z - (.52 if a else .38), .26)
                else:                    # nets, and baskets of straw with leather handles
                    if (q + r) % 2:
                        c = k.pick(["#c8452c", "#2f6a5a", "#d9d0b8", "#d9a24a"])
                        M = Mat("canvas", c, .9, wear=0, dirt=.1)
                        for a in np.linspace(0, TAU, 12, endpoint=False):
                            for d in (-1, 1):
                                b = a + d * np.linspace(0, 1.5, 6)
                                rr = np.array([.05, .085, .095, .09, .065, .015])
                                k.tube(np.column_stack([x + rr * np.cos(b), y - .06 + rr * .45 * np.sin(b), z - .22 - np.array([0, .06, .13, .20, .26, .29])]), .0018, M, 3, detail=not a < .1)
                        k.tube([(x + .05 * math.cos(a), y - .06 + .022 * math.sin(a), z - .22) for a in np.linspace(0, TAU, 13)[:-1]], .004, M, 5, closed=True)
                        for s in (-1, 1):
                            k.tube([(x + s * .045, y - .06, z - .22), (x + s * .004, y - .055, z + .014)], .004, M, 5)
                        for i, (a, b, e) in enumerate(((-.036, .0, -.452), (.036, .008, -.450), (.0, -.012, -.392), (-.048, .004, -.380), (.045, -.004, -.376))):      # oranges in it
                            k.lathe([(0, -.036), (.025, -.026), (.036, 0), (.025, .026), (0, .036)], Mat("plastic", ("#d97a24", "#d98a2c", "#cf6f1e")[i % 3], .5, wear=0, dirt=.05), 9, c=(x + a, y - .06 + b, z + e), sharp=120)
                    else:
                        M = Mat("wicker", "#c4a36c", .85, wear=.1, dirt=.15, scale=.8)
                        k.lathe([(0, 0), (.11, 0), (.135, .06), (.165, .24), (.172, .24), (.160, .235), (.125, .03), (0, .02)], M, 18, c=(x, y - .085, z - .43), sy=.48, sharp=70)
                        for s in (-1, 1):
                            k.tube(spline([(x - .075, y - .085 + s * .055, z - .21), (x - .05, y - .07 + s * .02, z - .05), (x, y - .05, z + .012), (x + .05, y - .07 + s * .02, z - .05), (x + .075, y - .085 + s * .055, z - .21)], 3), .0055, Mat("leather", "#6a4328", .6), 6)
        price(k, k.each(["BAGS $10", "", "", "FROM $14", ""]), .0, -.075, H + .03, .30, .13)
        return
    if n == 1:
        W, H = 1.14, 1.80
        gridwall(k, 0, 0, .20, H, W, WIRE, 10, 13)
        for s in (-1, 1):
            feet(k, s * W * .38, 0, WIRE)
        cols = ["#2b3a4f", "#7a2f2c", "#3f5846", "#25272b", "#c9862f", "#5a6d7f", "#6a4a6a", "#25272b", "#b0a48c"]
        for i in range(9):
            x, z, c = (i % 3 - 1) * .375, H - .10 - (i // 3) * .545, cols[i]
            M, D = cloth(c, scale=.8), cloth(c).but(tint=lin(c) * .7)
            s = (1, .92, 1.04)[i % 3]
            k.tube([(x, 0, z), (x, -.10, z + .010)], .0035, WIRE, 5)
            k.tube(spline([(x - .03, -.035, z - .03), (x, -.035, z + .012), (x + .03, -.035, z - .03)], 4), .007, D, 6, flat=.4, up=(0, 1, 0))
            k.pillow((x, -.105, z - .235 * s), (.29 * s, .155, .42 * s), M, .075, (6, 4, 7), puff=.012, noise=.006)
            k.pillow((x, -.195, z - .315 * s), (.215 * s, .065, .22 * s), D if i % 2 else M, .03, (4, 2, 4), puff=.008, noise=.004)
            k.tube(spline([(x - .10 * s, -.190, z - .19), (x, -.196, z - .075), (x + .10 * s, -.190, z - .19)], 5), .0032, Mat("plastic", "#d6b04a" if i % 4 == 0 else "#1b1c1e", .4), 5, detail=True)
            k.box((x + .05 * s, -.229, z - .30), (.05, .004, .028), Mat("leather", "#8a5f3a", .6), .001, detail=True)
            for e in (-1, 1):
                k.tube([(x + e * .09, -.022, z - .06), (x + e * .115, -.016, z - .25), (x + e * .10, -.03, z - .43)], .017, D, 5, flat=.3, up=(0, 1, 0), detail=True)
            if i % 3 == 1:
                k.box((x - .08, -.236, z - .40), (.045, .001, .07), Mat("paper", "#e9e0c0", .8), 0, detail=True)
        price(k, "ANY BAG $35", -.30, -.03, .27, .30, .13)
        return
    if n == 2:                           # a tree of hooks with handbags all around
        H = 1.72
        k.lathe(fillet([(0, 0), (.23, 0), (.23, .015), (.03, .05), (0, .05)], .005, 2), CHROME, 26), k.tube([(0, 0, .04), (0, 0, H)], .015, CHROME, 10)
        cols = ["#6a3f28", "#1d1e20", "#8a2f2c", "#c9a878", "#2f4a45", "#b98a9a", "#3a4660", "#d6cdb8"]
        for t in range(3):
            for i in range(5):
                a, z = i * TAU / 5 + t * .6, H - .08 - t * .50
                c = cols[(i * 3 + t) % 8]
                M = Mat("leather", c, .45, wear=.05, dirt=.08, scale=.7)
                with k.at(rz=math.degrees(a)):
                    k.tube([(0, 0, z - .03), (0, -.17, z), (0, -.19, z + .025)], .005, CHROME, 6)
                    w, h, d = ((.27, .20, .10), (.22, .24, .08), (.30, .17, .12))[(i + t) % 3]
                    dr = (.16, .20, .13)[(i + t) % 3]
                    k.pillow((0, -.175, z - dr - h / 2), (w, d, h), M, .028, (5, 3, 4), puff=.004, noise=.002)
                    if (i + t) % 3 != 1:
                        k.pillow((0, -.175 - d / 2 - .004, z - dr - h * .30), (w * .94, .016, h * .58), M.but(tint=M.tint * .9), .007, (4, 1, 3))
                    k.box((0, -.175 - d / 2 - .016, z - dr - h * .50), (.024, .006, .016), Mat("steel", "#c9a24a", .2), .002)
                    k.tube(spline([(-w * .33, -.175, z - dr), (-w * .22, -.175, z - .045), (0, -.175, z + .006), (w * .22, -.175, z - .045), (w * .33, -.175, z - dr)], 4), .006, M, 6)
                    if i % 2:
                        k.box((w * .3, -.175 - d / 2 - .02, z - dr - h * .8), (.03, .001, .05), Mat("paper", "#e9e0c0", .8), 0, detail=True)
        return price(k, "BAGS", 0, 0, H + .06, .22, .11)
    W, H = .96, 1.62                     # purses on a ladder
    for s in (-1, 1):
        k.beam((s * W / 2, -.20, 0), (s * W / 2, .22, H), .045, .025, DARK, up=(1, 0, 0), bev=.002)
        k.beam((s * W / 2, .20, 0), (s * W / 2, .20, 1.50), .030, .020, DARK, up=(1, 0, 0), bev=.002)
    for r in range(5):
        z = 1.50 - r * .30
        y = -.20 + .42 * z / H
        k.tube([(-W / 2, y, z), (W / 2, y, z)], .012, DARK, 8)
        for q in range(6):
            if k.chance(.08):
                continue
            x, c = (q - 2.5) * .152 + k.u(-.008, .008), k.pick(["#c8553c", "#e0b04a", "#4f8a80", "#8a5a8a", "#d9cdb0", "#3a5a7a", "#c98a9a", "#7a8f5a"])
            M = cloth(c, "fleece", scale=1.2)
            with k.at(x, y - .020, z, rz=k.u(-14, 14)):
                k.tube([(-.035, 0, -.08), (-.006, .0, .016), (.006, 0, .016), (.035, 0, -.08)], .0028, M, 4)
                k.pillow((0, -.004, -.125), (.115, .036, .095), M, .02, (4, 2, 3), puff=.006)
                k.box((0, -.026, -.115), (.024, .006, .024), cloth(k.pick(["#e9e2cf", "#c8452c", "#2f4a63", "#e0b04a"]), "fleece"), .004)
    price(k, "FELTED BY HAND  $6", 0, .02, H + .03, .36, .10)


@kind("scarf_ladder", 5, OUT, "shop goods", scale=(1, 1), budget=8000, coarse=1000, back=True)
def scarf_ladder(k):
    """0 scarves of wool over the rungs of a ladder, 1 printed silks, 2 shawls with fringes, 3 ponchos and blankets, 4 rugs hung over a rail"""
    n = k.n
    white = "#ffffff"
    W, H, rungs = k.each([(.86, 1.70, 5), (.80, 1.64, 4), (.95, 1.72, 3), (1.15, 1.66, 2), (1.30, 1.52, 1)])
    m = k.each([PINE, DARK, PINE, DARK, WIRE])
    pals = k.each([["#7a2f2c", "#c9b48c", "#3a4a5a", "#6f7a5a", "#d9d2c2", "#a55a34"], ["#c8553c", "#e0b04a", "#2f6a7a", "#d98a9a", "#e6e0cf", "#4a4a7a"], ["#5a2f3a", "#c9a86a", "#2f4a45", "#8a8078"], ["#a5452c", "#d9c49a", "#2f4a5a"], ["#8a3a2c", "#c9a878", "#2b3a4f"]])
    M = Mat(k.each(["fleece", "canvas", "fleece", "fleece", "rug"]), white, .95 if n != 1 else .45, wear=0, dirt=.08, var=.04, dust=.08)
    yb = (lambda z: -.24 + .22 * z / H) if n < 4 else (lambda z: 0 * z)
    if n < 4:
        for s in (-1, 1):
            k.beam((s * W / 2, yb(0), 0), (s * W / 2, yb(H), H), .050, .024, m, up=(1, 0, 0), bev=.002)
            k.beam((s * W / 2, .22, 0), (s * W / 2, yb(H) + .02, H - .06), .032, .020, m, up=(1, 0, 0), bev=.002)
    else:
        for s in (-1, 1):
            k.tube([(s * W / 2, -.27, .016), (s * W / 2, .27, .016)], .016, m, 8), k.tube([(s * W / 2, 0, .016), (s * W / 2, 0, H)], .016, m, 9)
    P = [np.array([lin(c) for c in np.roll(pals, i)]) for i in range(len(pals))]
    one = lambda C, f: np.array([C[i] for i in f.astype(int) % len(C)])  # noqa: E731
    pats = [lambda u, v, C: one(C, (np.abs((v * 14) % 1 - .5) < .16) * 1),                                              # bands
            lambda u, v, C: one(C, 2 * ((np.abs((u * 3) % 1 - .5) < .2) & (np.abs((v * 9) % 1 - .5) < .2)) + 1 * ((np.abs((u * 3) % 1 - .5) < .2) ^ (np.abs((v * 9) % 1 - .5) < .2))),   # plaid
            lambda u, v, C: one(C, 0 * u),                                                                             # plain
            lambda u, v, C: one(C, (np.floor(np.abs(v - .5) * 2 * 5.999) % 3)),                                         # broad fields
            lambda u, v, C: one(C, ((u * 6 + np.abs((v * 12) % 2 - 1) * 1.5) % 3 > 1.6) * 1 + ((v * 12) % 6 > 5) * 2)]   # zigzags
    for r in range(rungs):
        z = H - .12 - r * ((H - .5) / max(rungs, 1) if n < 4 else 0)
        y = yb(z)
        k.tube([(-W / 2, y, z), (W / 2, y, z)], .013, m, 9)
        num = (3, 3, 2, 1, 1)[n]
        for i in range(num):
            w = ((W - .10) / num) * (.84 if num > 1 else .96)
            x = (i - (num - 1) / 2) * (W - .08) / num
            C = P[(r * 2 + i) % len(P)]
            f = pats[(r + i * 2 + n) % 5] if n != 3 else pats[(4, 3)[r]] if r < 2 else pats[0]
            if n == 4:
                f = lambda u, v, C: one(C, ((np.abs(u - .5) > .42) | (np.abs(v % .55 - .275) > .245)) * 1 + 2 * (np.abs(u - .5) * 1.4 + np.abs((v * 3.6) % 1 - .5) < .26))  # noqa: E731
            front, back = k.each([(k.u(.30, .42), .2), (k.u(.32, .44), .18), (k.u(.44, .56), .25), (.62, .34), (1.10, .70)])
            with k.at(0, y, z):
                drape(k, x, w, front, back, M, (.010, .013, .014, .016, .005)[n], (7, 8, 5, 3, 1.4)[n], lambda u, v, f=f, C=C: f(u, v, C), (.005, .002, .006, .006, .010)[n], .018, (7, 8, 11, 26, 20)[n], (12, 13, 15, 26, 34)[n])
                if n in (0, 2, 4):
                    F = Mat("canvas", "#ddd5c2" if n == 4 else pals[(r * 2 + i) % len(pals)], .95, wear=0, dirt=.1)
                    num_f = (9, 0, 18, 0, 30)[n]
                    for j in range(num_f):
                        a = x + (j / (num_f - 1) - .5) * w * .95
                        k.tube([(a, -.022, -front + .006), (a + k.u(-.004, .004), -.022 + k.u(-.004, .004), -front - (.05 if n != 2 else .09))], .0020, F, 3, detail=True)
    if n == 4:                           # and three rolled up in front of the feet
        for i, (c, L) in enumerate((("#7a3a30", 1.0), ("#b9a27a", 1.15), ("#3a4a55", .9))):
            q = np.linspace(0, 5.2 * TAU, 74)
            rr = .020 + .0066 * q / TAU * 1.4
            with k.at(-.02, -.16 - i * .10, .055 + (.0 if i < 2 else .0), ry=90, rz=k.u(-3, 3)):
                k.lathe([(0, -L / 2), (.048, -L / 2), (.050, -L / 2 + .01), (.050, L / 2 - .01), (.048, L / 2), (0, L / 2)], Mat("rug", c, .95, wear=0, dirt=.15), 16, sharp=50)
                for s in (-1, 1):
                    k.tube(np.column_stack([rr * np.cos(q), rr * np.sin(q), np.full(74, s * (L / 2 + .001))]), .0016, Mat("canvas", "#d9cdb0", .95, wear=0), 3, detail=True)
                for s in (-.3, .3):
                    k.lathe([(.0525, -.008), (.0525, .008)], Mat("film", "#d9d4c4", .4), 14, c=(0, 0, s * L))
    price(k, k.each(["WOOL $18", "SILKY! $9", "SHAWLS", "BLANKETS $30", "RUGS FROM $45"]), W * .22 if n < 4 else -.3, yb(H) - (.03 if n < 4 else -.0), H + (.07 if n < 4 else .10), .28, .12)


@kind("toy_tiers", 5, OUT, "shop goods", scale=(1, 1), budget=8500, coarse=1500, back=True, own=(3,))
def toy_tiers(k):
    """steps covered with cloth or paint, on them 0 cars of the cable line, 1 globes with snow in them, 2 mugs, 3 little wooden houses in a row, 4 paper fans and small drums"""
    n = k.n
    W = k.each([1.05, .90, 1.05, 1.10, .95])
    steps = 3
    col = k.each([Mat("paint", "#b8b2a0", .6, wear=.4, dirt=.35), cloth("#2c3a55", "fleece"), PINE, Mat("paint", "#e6e2d6", .5, wear=.3, dirt=.25), Mat("paint", "#9a2f28", .5, wear=.4, dirt=.3)])
    D, h0, dh = .225, .62, .20
    for i in range(steps):
        y0, z = -.34 + i * D, h0 + i * dh
        k.box((0, y0 + D / 2, z - .012), (W, D + .004, .024), col, .003)
        k.box((0, y0 + .008, z - .024 - (dh if i else .10) / 2 + .0), (W, .014, dh if i else .10), col.but(tint=col.tint * .85), .002)
    for s in (-1, 1):

        with k.at(s * (W / 2 - .012), 0, 0):
            for i in range(steps):
                k.box((0, -.34 + i * D + (.675 - i * D) / 2, h0 + i * dh - .024 - (dh if i else .10) / 2), (.018, .675 - i * D, dh if i else .10), col.but(tint=col.tint * .9), .001)
        for y in (-.30, .30):
            k.box((s * (W / 2 - .04), y, (h0 - .12) / 2), (.045, .045, h0 - .12), PINE if n != 1 else BLACK, .003)
    k.box((0, .327, h0 + dh - .02), (W, .012, 2 * dh + .10), col.but(tint=col.tint * .8), .002)
    pal = ["#c8452c", "#e3a83c", "#2f6a9a", "#5a8f5a", "#e6dfc8", "#8a5a34", "#d98a9a", "#5a4a7a"]
    for i in range(steps):
        z, y = h0 + i * dh, -.34 + (i + .48) * D
        if n == 0:
            for q in range(4):
                if k.chance(.05):
                    continue
                r = Mat("paint", ("#8a2a22", "#2f5a46", "#8a2a22", "#c9a24a")[(q + i) % 4], .35, wear=.1, dirt=.1)
                c = Mat("paint", "#e6d7a8", .4, wear=.1, dirt=.1)
                with k.at((q - 1.5) * .25 + k.u(-.01, .01), y, z, rz=k.u(-14, 14)):
                    k.box((0, 0, .030), (.20, .068, .012), r, .001), k.box((0, 0, .052), (.19, .062, .032), r, .001)
                    for s in (-1, 1):
                        for e in range(6):
                            k.box((-.082 + e * .0328, s * .029, .086), (.006, .005, .040), c, 0, detail=False)
                        k.box((0, s * .030, .067), (.186, .004, .006), c, 0)
                        for e in (-1, 1):
                            with k.at(e * .055, s * .024, .014, rx=90):
                                k.lathe([(0, -.004), (.014, -.004), (.014, .004), (0, .004)], Mat("steel", "#3a3b3d", .4), 10)
                    k.box((0, 0, .084), (.17, .044, .034), Mat("plastic", "#2a3238", .12, wear=0), .001)
                    k.box((0, 0, .110), (.21, .074, .010), c, .002), k.box((0, 0, .122), (.17, .034, .014), r, .002)
                    for e in (-1, 1):
                        k.lathe([(0, 0), (.008, .002), (.007, .008), (0, .009)], Mat("plastic", "#f2d27a", .2), 7, c=(e * .101, 0, .066), detail=True)
        elif n == 1:
            for q in range(6):
                if k.chance(.05):
                    continue
                s = (1, .82, .92)[(q + i) % 3]
                with k.at((q - 2.5) * .145 + k.u(-.008, .008), y + k.u(-.02, .02), z):
                    b = pal[(q * 3 + i) % 8]
                    k.lathe(fillet([(0, 0), (.046 * s, 0), (.046 * s, .010), (.036 * s, .030), (.034 * s, .034), (0, .034)], .003), Mat("ceramic", b, .3, wear=0, dirt=.05), 16)
                    R = .043 * s
                    a = np.linspace(-1.0, math.pi / 2, 9)
                    k.lathe(np.column_stack([R * np.cos(a), .034 + R * .84 + R * np.sin(a)]), Mat("plastic", "#b9cdd6", .03, wear=0, dirt=.02), 18, sharp=120)      # the water, as light as the sky in it
                    k.lathe([(.90 * R, .034 + R * .52), (.60 * R, .034 + R * .30), (0, .034 + R * .22)], Mat("ceramic", "#eef0ee", .7, wear=0), 14)
                    k.box((0, -R * .99, .034 + R * .70), (.018, .001, .026), Mat("paper", ("#b8452f", "#5a4a3a", "#2f5a46")[(q + i) % 3], .5), 0, detail=True)
        elif n == 2:
            for q in range(7):
                if k.chance(.05):
                    continue
                c = pal[(q * 5 + i * 3) % 8]
                M = Mat("ceramic", c, .18, wear=0, dirt=.05)
                with k.at((q - 3) * .143 + k.u(-.006, .006), y, z, rz=k.u(-35, 35)):
                    k.lathe(fillet([(0, 0), (.037, 0), (.040, .004), (.040, .092), (.0375, .092), (.0365, .010), (0, .008)], .0015), M, 16)
                    k.tube(spline([(.039, 0, .076), (.066, 0, .070), (.070, 0, .044), (.058, 0, .024), (.039, 0, .020)], 4), .0052, M, 6)
                    k.box((0, -.0404, .048), (.034, .0015, .034), Mat("paper", "#efe9d8" if sum(lin(c)) < 1.0 else "#2f4a63", .5), 0)
                    if (q + i) % 2:
                        k.box((0, -.0414, .046), (.022, .0012, .012), Mat("paper", "#c8452c", .5), 0, detail=True)
        elif n == 3:
            x = -W / 2 + .06
            j = 0
            while x < W / 2 - .06:
                w = k.u(.072, .092)
                c, t = pal[(j * 3 + i * 5) % 8], ("#efe9d8", "#e6dfc8")[j % 2]
                h = k.u(.105, .135)
                C, T = Mat("paint", c, .5, wear=.05, dirt=.1), Mat("paint", t, .5, wear=0, dirt=.1)
                rz = k.u(-6, 6)
                if k.lod:                        # a gable house and the dark of its windows: larger ones in their place would be the first thing one sees change
                    q, d = w / 2 - .003, .044
                    with k.at(x + w / 2, y, z, rz=rz):
                        k.add([(-q, -d, 0), (q, -d, 0), (q, -d, h), (0, -d, h + w * .6), (-q, -d, h), (q, d, 0), (q, d, h), (0, d, h + w * .6), (-q, d, 0), (-q, d, h)], [[0, 1, 2, 3, 4], [1, 5, 6, 2], [8, 0, 4, 9]], C, solid=False)
                        k.add([(-w / 2, -d - .008, h), (0, -d - .008, h + w * .62), (w / 2, -d - .008, h), (-w / 2, d, h), (0, d, h + w * .62), (w / 2, d, h)], [[0, 1, 4, 3], [1, 2, 5, 4]], Mat("paint", "#4a4038", .6), solid=False)
                        k.add([(-w * .32, -d - .002, h * .22), (-w * .08, -d - .002, h * .22), (-w * .08, -d - .002, h * .86), (-w * .32, -d - .002, h * .86), (w * .13, -d - .002, h * .04), (w * .35, -d - .002, h * .04), (w * .35, -d - .002, h * .78), (w * .13, -d - .002, h * .78)], [[0, 1, 2, 3], [4, 5, 6, 7]], Mat("paint", "#5f6264", .5), solid=False)
                    x, j = x + w + .006, j + 1
                    continue
                with k.at(x + w / 2, y, z, rz=rz):
                    k.box((0, 0, h / 2), (w - .006, .080, h), C, .001)
                    with k.at(0, .040, h, rx=90):
                        k.prism([(-w / 2, 0), (w / 2, 0), (0, w * .62)], 0, .080, Mat("paint", "#4a4038", .6), .0)
                    k.box((-w * .20, -.044, h * .56), (w * .38, .014, h * .78), C.but(tint=C.tint * 1.12), .001)
                    for e in (.34, .72):
                        k.box((-w * .20, -.0515, h * e), (w * .24, .002, h * .20), Mat("plastic", "#26303a", .15), 0), k.box((-w * .20, -.0515, h * (e + .13)), (w * .34, .004, .005), T, 0, detail=True)
                    k.box((w * .24, -.0405, h * .20), (w * .24, .002, h * .36), T, 0), k.box((w * .24, -.0405, h * .70), (w * .22, .002, h * .22), Mat("plastic", "#26303a", .15), 0)
                    k.box((0, -.046, h - .004), (w, .016, .007), T, .001)
                x, j = x + w + .006, j + 1
        else:
            for q in range(5):
                x = (q - 2) * .175 + k.u(-.01, .01)
                if (q + i) % 2:                  # a fan, open, leaning back
                    c, c2 = lin(pal[(q * 3 + i) % 8]), lin("#efe6cf")
                    with k.at(x, y + .04, z + .012, rx=-16):
                        k.grid(lambda u, v: np.column_stack([(.022 + .118 * v) * np.cos(math.pi * (.06 + .88 * u)), .0035 * np.cos(u * math.pi * 22), (.022 + .118 * v) * np.sin(math.pi * (.06 + .88 * u))]), 22, 3, Mat("paper", "#ffffff", .8, wear=0, dirt=.05), tint=lambda u, v: np.where(((v > .86) | (np.abs(np.hypot((u - .5) * 3.2, (v - .55) * 1.4)) < .28))[:, None], c, c2), thick=.0012)
                        for e in np.linspace(.06, .94, 9):
                            k.beam((0, .003, 0), (.10 * math.cos(math.pi * e), .003, .10 * math.sin(math.pi * e)), .004, .0015, Mat("wood", "#4a3222", .5), up=(0, 1, 0), bev=0, detail=True)
                else:                            # a drum on a stick with two beads
                    c = pal[(q + i * 3) % 8]
                    with k.at(x, y, z, rx=-10 * 0):
                        k.lathe([(0, 0), (.026, 0), (.026, .010), (.006, .012)], Mat("wood", "#5d4330", .5), 12)
                        k.tube([(0, 0, .010), (0, 0, .11)], .0042, Mat("wood", "#c2a478", .6), 7)
                        with k.at(0, 0, .140, rx=90):
                            k.lathe([(0, -.014), (.034, -.014), (.038, -.008), (.038, .008), (.034, .014), (0, .014)], Mat("paint", c, .35, wear=0), 16), k.lathe([(0, .0150), (.030, .0146)], Mat("paper", "#efe6cf", .6), 14)
                            k.lathe([(0, .0158), (.013, .0155)], Mat("paint", "#c8452c", .5), 10, detail=True)
                        for s in (-1, 1):
                            k.tube([(s * .037, 0, .140), (s * .050, 0, .112)], .0009, Mat("canvas", "#c8452c"), 3, detail=True), k.lathe([(0, -.005), (.005, 0), (0, .005)], Mat("wood", "#c8452c", .4), 6, c=(s * .050, 0, .108), detail=True)
    price(k, k.each(["CLANG CLANG  $12", "SNOW! (IT NEVER DOES)  $8", "MUGS  2 / $15", "PAINTED LADIES  $6", "FANS $2  DRUMS $3"]), 0, -.350, h0 - .075, W * .62, .085)


@kind("broom_barrel", 5, OUT, "shop goods", scale=(1, 1), budget=6500, coarse=800)
def broom_barrel(k):
    """0 brooms and mops standing in a barrel, 1 rakes and shovels in a bin, 2 plungers and brushes, 3 rolls of paper and mats of bamboo, 4 dusters and swatters"""
    n = k.n
    if n in (0, 3):
        m = Mat("wood", "#8a6844" if n == 0 else "#6a4e36", .7, wear=.3, dirt=.35)
        z, R = np.array([0, .14, .30, .46, .60]), np.array([.205, .235, .245, .235, .21])
        for i in range(18):
            a = i * TAU / 18
            k.loft([[((r + e) * math.cos(a + s * .168), (r + e) * math.sin(a + s * .168), q) for e, s in ((0, -1), (0, 1), (-.018, 1), (-.018, -1))] for q, r in zip(z, R)], m.but(tint=m.tint * k.u(.82, 1.15)), sharp=30)
        for q in (.05, .20, .42, .555):
            r = np.interp(q, z, R) + .0015
            k.lathe([(r, q - .014), (r + .002, q - .012), (r + .002, q + .012), (r, q + .014)], Mat("rust", "#4a4642", .6), 24)
        k.lathe([(0, .30), (.21, .30)], Mat("paper", "#4a3c2c", .9), 16)
        base, rim, top = .06, .17, .60
    else:
        c = ("#6f7577", "#3f6a8a", "#8a8f90")[(n - 1) % 3]
        m = Mat("galv" if n != 2 else "plastic", c if n == 2 else "#a9aeb0", .45, wear=.2, dirt=.35)
        k.lathe([(0, 0), (.17, 0), (.175, .01), (.225, .56), (.235, .565), (.235, .580), (.218, .580), (.166, .02), (0, .02)], m, 26, sharp=35)
        for q in (.16, .40):
            r = np.interp(q, [0, .56], [.175, .225])
            k.lathe([(r, q - .010), (r + .005, q), (r, q + .010)], m, 26)
        k.lathe([(0, .30), (.196, .30)], Mat("paper", "#4a3c2c", .9), 16)
        base, rim, top = .06, .16, .575
    num = (9, 8, 10, 11, 12)[n]
    for i in range(num):
        a = i * 2.4 + k.u(-.2, .2)
        r1 = rim * (.35 + .65 * ((i % 3) / 2)) * .98
        f, g = np.array([r1 * .5 * math.cos(a + 2.6), r1 * .5 * math.sin(a + 2.6), base + .25]), np.array([r1 * math.cos(a), r1 * math.sin(a), top])
        d = (g - f) / np.linalg.norm(g - f)
        up = lambda L: f + d * L  # noqa: E731
        X = np.cross(d, [0, 1, 0]) if abs(d[1]) < .9 else np.cross(d, [1, 0, 0])
        X = X / np.linalg.norm(X)
        q = k.u(0, TAU)
        X = X * math.cos(q) + np.cross(d, X) * math.sin(q)
        Y = np.cross(d, X)
        F = np.eye(4)
        L = (k.u(1.02, 1.16), k.u(.98, 1.18), k.u(.42, .60), k.u(.55, .95), k.u(.52, .74))[n]
        F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = X, Y, d, up(L)
        c = k.pick(["#c8452c", "#2f6a9a", "#d9b24a", "#5a8f5a", "#d9d4c4"])
        if n in (0, 1):
            k.tube([f, up(L)], .0115, Mat("wood", "#c9ad80", .6, wear=.05, dirt=.1) if i % 3 else Mat("paint", c, .35), 8)
        with k.frame(F):
            if n == 0 and i % 3 == 0:            # a string mop, head up
                k.box((0, 0, .02), (.13, .030, .040), Mat("plastic", c, .4), .004)
                for j in range(26):
                    b, w = k.u(0, TAU), k.u(.04, .10)
                    k.tube(spline([(k.u(-.055, .055), 0, .035), (w * math.cos(b), .4 * w * math.sin(b), .075), (1.5 * w * math.cos(b), .8 * w * math.sin(b), -.02 - k.u(0, .05)), (1.6 * w * math.cos(b), .9 * w * math.sin(b), -.16 - k.u(0, .05))], 3), .0052, Mat("canvas", "#e2dccb", .95, wear=0, dirt=.1), 4, detail=j > 12)
            elif n == 0:                         # a broom of straw, or of plastic
                M = Mat("straw", "#c9a860" if i % 3 == 1 else c, .85, wear=0, dirt=.1)
                k.loft([np.column_stack([rrect(w, t, min(w, t) * .4, 2), np.full(12, z)]) for w, t, z in ((.035, .030, -.04), (.11, .040, .03), (.19, .046, .10), (.25, .044, .27))], M, sharp=60)
                for z, w in ((.06, .152), (.10, .194), (.14, .206)):
                    k.box((0, 0, z), (w, .050, .004), Mat("canvas", "#b9443a" if i % 3 == 1 else "#2b2d30"), .001, detail=True)
                for j in range(9):
                    k.box(((j - 4) * .027, 0, .275 + k.u(-.006, .012)), (.016, .034, .022), M.but(tint=M.tint * k.u(.8, 1.15)), .002, detail=True)
            elif n == 1:
                if i % 3 == 0:                   # a fan rake
                    M = Mat("steel", "#4f8a5a", .4) if i % 2 else Mat("wood", "#c9a860", .6)
                    for j in range(13):
                        b = (j - 6) * .105
                        k.tube([(0, 0, 0), (.36 * math.sin(b), 0, .36 * math.cos(b)), (.385 * math.sin(b), .035, .385 * math.cos(b))], .0026, M, 4)
                    k.tube([(.22 * math.sin(b), .002, .22 * math.cos(b)) for b in np.linspace(-.63, .63, 7)], .0036, M, 5)
                elif i % 3 == 1:                 # a shovel
                    M = Mat("steel", "#50555a", .45, wear=.1, dirt=.1)
                    k.grid(lambda u, v: np.column_stack([(u - .5) * .21 * np.sqrt(np.clip(1.02 - np.clip((v - .45) / .55, 0, 1) ** 2.2, 0.02, 1)), .035 * (2 * u - 1) ** 2 - .02 * np.sin(v * 3), .02 + .28 * v]), 8, 7, M, thick=.003)
                    k.tube([(0, 0, -.10), (0, -.004, .07)], (.017, .012), M, 8)
                else:                            # a hoe or an iron rake
                    M = Mat("paint", "#7a2f28", .4, wear=.2)
                    k.box((0, 0, .01), (.36, .018, .012), M, .002)
                    for j in range(12):
                        k.box(((j - 5.5) * .030, .035, .010), (.006, .06, .006), M, 0)
            elif n == 2:
                k.tube([tuple([0, 0, -L + .05]), (0, 0, 0)], .010, Mat("wood", "#c9ad80", .5) if i % 2 else Mat("plastic", "#e6e2d6", .3), 7)
                if i % 2:                        # plungers, cup up
                    k.lathe([(.012, -.02), (.018, .0), (.055, .022), (.068, .060), (.063, .062), (.046, .028), (0, .012)], Mat("rubber", ("#a8402c", "#1f2022")[i % 4 // 2], .5, wear=0), 14, sharp=70)
                else:                            # brushes for the bowl
                    M = Mat("fleece", "#eceae2", .9, wear=0, scale=1.3)
                    k.lathe([(.010, -.03), (.035, -.02), (.042, .02), (.036, .055), (0, .065)], M, 10, sharp=100)
            elif n == 3:
                R, c = k.u(.022, .038), k.pick(["#c9b07a", "#b99a62", "#d9cdb0", "#7a3a30", "#3a5a6a", "#e3ded0"])
                with k.at(0, 0, -L * .5):
                    k.lathe([(0, -L * .5), (R, -L * .5), (R, L * .5), (0, L * .5 - .004)], Mat("straw" if i % 2 else "paper", c, .8, wear=0, dirt=.1), 12, sharp=40)
                    if i % 2:
                        for z in np.arange(-L * .4, L * .48, .11):
                            k.lathe([(R + .0012, z - .002), (R + .0012, z + .002)], Mat("canvas", "#5a4a34"), 12, detail=True)
                    k.lathe([(0, L * .5 + .0005), (R * .42, L * .5 + .0005)], Mat("paper", "#2a2520", .9), 10)
            else:
                k.tube([(0, 0, -L + .05), (0, 0, 0)], .0065, Mat("plastic", c, .35) if i % 2 else Mat("wicker", "#c4a36c", .7), 6)
                if i % 2:                        # a swatter
                    k.box((0, 0, .06), (.095, .0025, .12), Mat("plastic", c, .4), .001)
                    for j in range(5):
                        k.box((0, -.0018, .018 + j * .021), (.08, .0008, .004), Mat("plastic", "#20242a", .6), 0, detail=True)
                else:                            # a duster of feathers
                    M = Mat("fleece", k.pick(["#4a3a30", "#c98a9a", "#d9b24a", "#6a8fa8"]), .95, wear=0)
                    G = np.linspace(0, TAU, 15)[:-1]
                    k.loft([np.column_stack([r * (1 + g * np.cos(G * 7 + t)) * np.cos(G), r * (1 + g * np.cos(G * 7 + t)) * np.sin(G), np.full(14, e)]) for r, e, g, t in ((.008, -.06, 0, 0), (.040, -.02, .12, 0), (.064, .03, .16, 1.6), (.074, .08, .16, 3.1), (.068, .13, .18, 4.7), (.044, .175, .20, 6), (.010, .195, 0, 0))], M, sharp=140, tint=lambda V, M=M: M.tint * (.72 + .5 * vnoise(V, .018, 4))[:, None])
    y = -.262 if n in (0, 3) else -.232
    price(k, k.each(["BROOMS $9", "RAKES $14", "$4 EACH", "ROLLS $6", "$2"]), 0, y, .33 if n in (0, 3) else .28, .20, .11, rx=-0 if n in (0, 3) else -5)


@kind("phone_rack", 3, OUT, "shop goods", scale=(1, 1), budget=8400, coarse=900, back=True)
def phone_rack(k):
    """0 cases for phones on a panel, 1 cables, chargers and ear buds, 2 cases on a turning stand under a sign"""
    n = k.n
    pal = ["#1d1e21", "#c8452c", "#d98a9a", "#8ac0c0", "#e3a83c", "#5a6fa8", "#d9d4c4", "#7a9a5a", "#6a4a7a", "#2f4a63"]

    def case(x, y, z, c, i):
        M = Mat("plastic", c, .3, wear=0, dirt=.04)
        with k.at(x, y, z, rx=90):
            chip(k, rrect(.074, .150, .012, 1), 0, .008, M)
            chip(k, rrect(.026, .030, .006, 1, -.018, .050), .008, .0086, Mat("plastic", "#101114", .2), detail=True)
            t = i % 5
            if t == 1:
                k.lathe([(0, .0090), (.022, .0084)], Mat("plastic", pal[(i * 3 + 2) % 10], .3), 12, c=(0, -.018, 0))
            elif t == 2:
                for j in range(4):
                    k.box((0, .010 - j * .022, .0084), (.072, .010, .0010), Mat("plastic", pal[(i + j * 2) % 10], .3), 0, rot=0)
            elif t == 3:
                for j in range(6):
                    k.lathe([(0, .0088), (.007, .0084)], Mat("plastic", pal[(i + j) % 10], .3), 5, c=(k.u(-.026, .026), k.u(-.060, .022), 0), detail=True)
        k.box((x, y - .004, z + .088), (.030, .004, .018), Mat("plastic", "#d9dde0", .1, wear=0), 0)

    def pack(x, y, z, c, i):             # a card with a bubble
        k.box((x, y, z), (.085, .002, .145), Mat("paper", ("#e9e6de", "#25272b", "#d9543a", "#2f6a9a")[i % 4], .5, wear=0), 0)
        k.box((x, y - .010, z - .018), (.062, .020, .080), Mat("plastic", "#c3ccd2", .06, wear=0, dirt=.02), .005)
        k.box((x, y - .0016, z + .048), (.066, .0012, .022), Mat("paper", c, .5), 0)
        k.tube([(x + .024 * math.cos(a), y - .021, z - .018 + .030 * math.sin(a)) for a in np.linspace(0, TAU, 9)[:-1]], .0035, Mat("plastic", ("#e9e6de", "#25272b")[i % 4 == 0], .4), 4, closed=True, detail=True)
    if n < 2:
        W, H = (1.0, 1.72) if n == 0 else (.80, 1.66)
        m = (WIRE, CREAM)[n]
        gridwall(k, 0, 0, .30, H, W, m, 10, 13)
        for s in (-1, 1):
            feet(k, s * W * .38, 0, m)
        nx, nz = (9, 6) if n == 0 else (7, 7)
        for r in range(nz):
            for q in range(nx):
                x, z = (q - (nx - 1) / 2) * W / nx * .97, H - .14 - r * (.215 if n == 0 else .178)
                if k.chance(.08):
                    continue
                k.tube([(x, 0, z + .085), (x, -.075, z + .088)], .0018, CHROME, 4)
                for e in range(2 if k.chance(.6) else 1):
                    (case if n == 0 else pack)(x + k.u(-.003, .003), -.050 - e * .014, z, pal[(q * 3 + r * 7 + e) % 10], q + r * 2)
        words_ = (("CASES $10", "ALL PHONES"), ("CHARGERS", "$5 \u2013 $15"))[n]
        k.box((0, -.004, H + .10), (W * .86, .012, .18), Mat("plastic", ("#c8362c", "#2f6a9a")[n], .35, wear=.1), .003)
        words(k, words_[0], "Bungee", .074, "#f3ead0", 0, -.0104, H + .130, W * .7), words(k, words_[1], "Righteous", .034, "#f3ead0", 0, -.0104, H + .052, W * .6)
        return
    k.lathe(fillet([(0, 0), (.25, 0), (.25, .018), (.05, .045), (0, .045)], .006, 2), BLACK, 26), k.tube([(0, 0, .04), (0, 0, 1.60)], .016, BLACK, 10)
    for f in range(3):
        with k.at(rz=120 * f):
            k.box((0, -.115, 1.0), (.38, .008, 1.12), Mat("plastic", "#e3e0d8", .4, wear=.1, dirt=.2), .002)
            for r in range(5):
                for q in range(4):
                    if k.chance(.08):
                        continue
                    case((q - 1.5) * .092, -.135, 1.46 - r * .212, pal[(q * 3 + r * 7 + f * 4) % 10], q + r * 2 + f)
                    k.tube([((q - 1.5) * .092, -.118, 1.46 - r * .212 + .086), ((q - 1.5) * .092, -.150, 1.46 - r * .212 + .088)], .0018, CHROME, 4, detail=True)
    k.lathe([(0, 0), (.19, 0), (.19, .20), (0, .20)], Mat("plastic", "#e0b23a", .4, wear=.1), 28, c=(0, 0, 1.60), sharp=40)
    for a in (0, 120, 240):
        with k.at(rz=a):
            printed(k, "SCREENS FIXED", "Bungee", .050, "#24272b", 0, -.25, 1.73, .20), printed(k, "WHILE YOU WAIT", "Righteous", .026, "#24272b", 0, -.25, 1.655, .20)


def fold_table(k, W, D, H, m, legs=CHROME):
    """a folding table: a top and two trestles of tube"""
    k.box((0, 0, H - .014), (W, D, .028), m, .006)
    for s in (-1, 1):
        x = s * (W / 2 - .16)
        k.tube([(x, -D / 2 + .05, .01), (x, -D / 2 + .05, H - .03)], .0125, legs, 7), k.tube([(x, D / 2 - .05, .01), (x, D / 2 - .05, H - .03)], .0125, legs, 7), k.tube([(x, -D / 2 + .05, .14), (x, D / 2 - .05, .14)], .010, legs, 6)


@kind("shoe_boxes", 4, OUT, "shop goods", scale=(1, 1), budget=8400, coarse=1000, back=True)
def shoe_boxes(k):
    """0 a wall of boxes with a pair on top, 1 a table of odd pairs, 2 slippers on wire, 3 rubber sandals in a bin"""
    from recipes_bulk import _shoe
    n = k.n
    if n == 0:
        cols = ["#d9732f", "#25272b", "#c9a878", "#b9443a", "#e6e1d5", "#3f6a8a", "#8b8d8f", "#5f7a5a"]
        for c in range(4):
            z = 0
            brand = cols[(c * 3 + 1) % 8]
            for r in range((9, 7, 8, 5)[c]):
                w, d, h = .335, .205 + .008 * (c % 2), .118
                if k.chance(.2):
                    brand = k.pick(cols)
                C = Mat("cardboard", brand, .8, wear=.15, dirt=.15)
                with k.at((c - 1.5) * .225 + k.u(-.004, .004), k.u(-.012, .012), z, rz=90 + k.u(-3, 3)):
                    k.box((0, 0, h / 2 - .012), (w, d, h - .024), C, .002), k.box((0, 0, h - .018), (w + .006, d + .006, .034), C.but(tint=C.tint * (1.15 if sum(lin(brand)) < .6 else .8)), .002)
                    k.box((-w / 2 - .0035, .02, h * .42), (.001, .075, .042), Mat("paper", "#efece2", .7, wear=0), 0)
                    for j in range(3):
                        k.box((-w / 2 - .0045, .02, h * .42 + .012 - j * .010), (.0008, .06 - .018 * j, .003), Mat("paper", "#25272b", .7), 0, detail=True)
                z += h
            for s in (-1, 1) if c in (1, 3) else ():
                with k.at((c - 1.5) * .225 + s * .050, -.01, z, rz=k.u(-6, 6)):
                    _shoe(k, Mat("canvas" if c == 1 else "leather", "#d9d4c6" if c == 1 else "#5a3a26", .8 if c == 1 else .45, wear=0, dirt=.08), c * 2 + s, sole="#e6e2d6" if c == 1 else "#2a2622")
        price(k, "ALL SIZES  $25", .11, -.1775, .53, .20, .085)
    elif n == 1:
        W, D, H = 1.30, .62, .74
        fold_table(k, W, D, H, Mat("plastic", "#d9d7cf", .5, wear=.2, dirt=.3))
        for i in range(8):
            x, y = (i % 4 - 1.5) * .31, -.155 + (i // 4) * .30
            lay, c, sole = (("canvas", "#b9443a", "#e6e2d6"), ("leather", "#25211e", "#1d1c1b"), ("canvas", "#2f4a63", "#e6e2d6"), ("leather", "#7a4f30", "#3a2a1e"), ("canvas", "#d9b24a", "#e6e2d6"), ("canvas", "#dcd8cc", "#c9a878"), ("leather", "#4a2a26", "#2a1f1c"), ("canvas", "#5f7a5a", "#e6e2d6"))[i]
            up = .12 if i // 4 else 0
            if up:
                C = Mat("cardboard", ("#c9a878", "#b9443a", "#e6e1d5", "#3f6a8a")[i % 4], .8, wear=.1, dirt=.15)
                k.box((x, y, H + .055), (.30, .29, .11), C, .003), k.box((x, y, H + .10), (.306, .296, .030), C.but(tint=C.tint * .85), .002)
            for s in (-1, 1):
                with k.at(x + s * .054, y, H + up, rz=k.u(-7, 7), rx=0):
                    _shoe(k, Mat(lay, c, .85 if lay == "canvas" else .42, wear=0, dirt=.08), i * 2 + s, sole=sole)
        price(k, "PAIRS THAT MATCH  $20", 0, -D / 2 - .004, H - .06, .46, .10)
    else:
        def slipper(c, c2, fuzzy):
            """toe to -y, sole at z = 0"""
            O = np.array([(-.036, .13), (.036, .13), (.040, .02), (.050, -.06), (.040, -.12), (0, -.138), (-.042, -.12), (-.048, -.06), (-.038, .02)])
            k.prism(O, 0, .016, Mat("foam" if not fuzzy else "rubber", c2, .8, wear=0, dirt=.1), sharp=50)
            if fuzzy:
                M = cloth(c, "fleece", scale=1.5)
                k.prism(O * .94, .016, .021, M.but(tint=M.tint * 1.2), sharp=50)
                k.grid(lambda u, v: np.column_stack([.050 * np.cos(math.pi * u) * (1 - .25 * v ** 2), -.02 - .112 * v, .018 + .050 * np.sin(math.pi * u) * (1 - .55 * v ** 2)]), 8, 4, M, thick=.006)
            else:
                M = Mat("rubber", c, .5, wear=0, dirt=.08)
                for s in (-1, 1):
                    k.tube(spline([(0, -.075, .016), (s * .010, -.066, .034), (s * .034, -.01, .036), (s * .040, .02, .012)], 3), .0062, M, 5, flat=.6)
        pal = ["#c8452c", "#d98a9a", "#2f6a9a", "#e3a83c", "#25272b", "#5a8f7a", "#e6dfc8", "#7a5a8a"]
        if n == 2:
            W, H = 1.00, 1.62
            gridwall(k, 0, 0, .24, H, W, CREAM, 10, 12)
            for s in (-1, 1):
                feet(k, s * W * .38, 0, CREAM)
            for r in range(4):
                for q in range(4):
                    if k.chance(.05):
                        continue
                    x, z, c = (q - 1.5) * .243, H - .06 - r * .335, pal[(q * 3 + r * 5) % 8]
                    k.tube([(x, 0, z + .01), (x, -.13, z + .02)], .003, CHROME, 5)
                    for s in (-1, 1):            # hung by the heel, the toe down, soles to the panel
                        with k.at(x + s * .053, -.055 - .030 * (s > 0), z - .142, rx=90, rz=0):
                            slipper(c, "#d9d4c6", True) if (q + r) % 3 else slipper(c, pal[(q + r * 3 + 2) % 8], False)
            price(k, "HOUSE SLIPPERS $5", 0, -.01, H + .07, .42, .11)
        else:
            W, D, H = .86, .60, .58
            for s in (-1, 1):                    # a bin of wire on legs
                for y in (-1, 1):
                    k.tube([(s * W / 2, y * D / 2, 0), (s * W / 2, y * D / 2, H)], .010, CREAM, 6)
            for z in (.26, .37, .48, H):
                k.tube([(-W / 2, -D / 2, z), (W / 2, -D / 2, z), (W / 2, D / 2, z), (-W / 2, D / 2, z)], .005 if z < H else .009, CREAM, 6, closed=True)
            for i in range(1, 12):
                x = -W / 2 + W * i / 12
                for y in (-1, 1):
                    k.tube([(x, y * D / 2, .26), (x, y * D / 2, H)], .0025, CREAM, 4, detail=True)
            for i in range(1, 8):
                for s in (-1, 1):
                    k.tube([(s * W / 2, -D / 2 + D * i / 8, .26), (s * W / 2, -D / 2 + D * i / 8, H)], .0025, CREAM, 4, detail=True)
            k.box((0, 0, .27), (W - .01, D - .01, .01), Mat("cardboard", "#a98a5f", .9), .001), k.pillow((0, 0, .385), (W - .04, D - .04, .20), Mat("rubber", "#ffffff", .7, wear=0, dirt=.3), .04, (12, 8, 3), noise=.035,
                                                                                                                                     tint=lambda V: np.array([lin(c) for c in pal])[(vnoise(V, .035, 3) * 997).astype(int) % 8] * .28)
            for i in range(26):
                a, r = i * 2.4, math.sqrt((i + .5) / 26)
                c = pal[int(k.u(0, 8))]
                with k.at(.33 * r * math.cos(a), .19 * r * math.sin(a), .475 + .10 * (1 - r * r) + k.u(0, .03), rx=k.u(-26, 26), ry=k.u(-26, 26) + (180 if i % 4 == 0 else 0), rz=k.u(0, 360)):
                    slipper(c, pal[int(k.u(0, 8))], False)
            price(k, "BEACH SANDALS  $3", 0, -D / 2 - .012, .43, .46, .13)


@kind("trinket_bins", 6, OUT, "shop goods", scale=(1, 1), budget=8150, coarse=1100, back=True)
def trinket_bins(k):
    """a stand in two steps with bins of small things, as before the shops of Grant Avenue: 0 toys and balls, 1 bracelets, beads and jade, 2 paper boxes and pencils, 3 back scratchers, chopsticks and fans, 4 cups and bowls, 5 soaps, sponges and brushes"""
    n = k.n
    W, D = k.each([1.20, 1.05, 1.10, 1.15, 1.25, 1.0]), .62
    wood = Mat("paint", k.each(["#8a2a22", "#5d4330", "#3f5f56", "#8a2a22", "#6a6f72", "#dcd8cc"]), .55, wear=.45, dirt=.35)
    z = (.50, .70)
    for s in (-1, 1):
        for y, h in ((-.29, z[0]), (.0, z[1]), (.29, z[1])):
            k.box((s * (W / 2 - .025), y, h / 2), (.045, .045, h), wood, .003)
        k.box((s * (W / 2 - .025), 0, .16), (.025, D - .06, .045), wood, .002)
    k.box((0, -.155, z[0] - .012), (W, .31, .024), wood, .002), k.box((0, .155, z[1] - .012), (W, .31, .024), wood, .002), k.box((0, -.308, z[0] - .035), (W, .012, .07), wood, .002), k.box((0, .004, z[1] - .10), (W, .012, .18), wood, .002)
    k.box((0, 0, .175), (W - .06, D - .06, .018), wood, .002)
    pal = ["#c8452c", "#e3a83c", "#2f6a9a", "#5a8f5a", "#d98a9a", "#e6dfc8", "#7a5a8a", "#e07a3a", "#4aa0a0"]
    for i in range(3):                   # stock under the stand
        w = k.u(.26, .34)
        k.box(((i - 1) * W * .31, k.u(-.05, .03), .185 + .10), (w, .36, .20), KRAFT, .003), k.box(((i - 1) * W * .31, 0, .2865), (.05, .37, .002), Mat("film", "#c9b088", .3), 0)
    num = 5 if W > 1.08 else 4
    cw = (W - .03) / num
    P = lambda c, r=.3, l="plastic": Mat(l, c, r, wear=0, dirt=.06)  # noqa: E731
    for row in range(2):
        for i in range(num):
            x, y, zb = (i - (num - 1) / 2) * cw, -.155 + row * .31, z[row]
            bc = P(k.each(["#e9e6dc", "#25272b", "#e9e6dc", "#c8452c", "#3f6a8a", "#d9dde0"]), .35)
            w, d, h = cw - .014, .285, .095
            O = [(-w / 2 + .012, -d / 2 + .012), (w / 2 - .012, -d / 2 + .012), (w / 2 - .012, d / 2 - .012), (-w / 2 + .012, d / 2 - .012)]
            U = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
            with k.at(x, y, zb):
                k.loft([np.column_stack([np.array(q) * f, np.full(4, e)]) for q, f, e in ((O, 1, 0), (U, 1, h), (U, .965, h), (O, .94, .006))], bc, (True, True), sharp=30)
                what = (i + row * 2) % 5
                c0 = pal[(i * 2 + row * 3 + n) % 9]
                k.box((0, 0, .030), (w * .88, d * .88, .050), P(c0, .7).but(tint=lin(c0) * .35), .01)
                many = (16, 20, 18, 0, 0, 22)[n]
                for j in range(many):
                    a, r = j * 2.39996, math.sqrt((j + .5) / many)
                    px, py = r * math.cos(a) * w * .40, r * math.sin(a) * d * .40
                    pz = .062 + .030 * (1 - r * r) + k.u(0, .010)
                    c = pal[int(k.u(0, 9))]
                    with k.at(px, py, pz, rx=k.u(-30, 30), ry=k.u(-30, 30), rz=k.u(0, 360)):
                        if n == 0:
                            if what == 0:
                                k.lathe([(0, -.020), (.015, -.013), (.020, 0), (.015, .013), (0, .020)], P(c), 6, sharp=120)
                            elif what == 1:      # little cars
                                k.box((0, 0, -.004), (.030, .062, .013), P(c), 0), k.box((0, .004, .007), (.024, .030, .012), P("#26303a", .12), 0)
                                k.box((0, -.018, -.010), (.034, .012, .010), P("#1b1c1e"), 0), k.box((0, .018, -.010), (.034, .012, .010), P("#1b1c1e"), 0)
                            elif what == 2:      # ducks
                                k.lathe([(0, -.014), (.017, -.008), (.018, .002), (0, .012)], P("#e6bd3a"), 6, sharp=120), k.lathe([(0, .010), (.010, .016), (.009, .026), (0, .030)], P("#e6bd3a"), 5, c=(0, -.010, 0), sharp=120), k.box((0, -.022, .018), (.008, .010, .004), P("#d9642c"), 0)
                            elif what == 3:      # finger traps, whistles
                                k.tube([(-.045, 0, 0), (.045, 0, 0)], .0085, Mat("wicker", c, .7, scale=.4), 5)
                            else:                # tops
                                k.lathe([(0, -.022), (.022, .004), (.020, .009), (.004, .012), (.003, .027)], P(c), 6)
                        elif n == 1:
                            if what in (0, 3):   # bangles
                                k.tube([(.030 * math.cos(q), .030 * math.sin(q), 0) for q in np.linspace(0, TAU, 11)[:-1]], .0046, P(("#5f9a72", "#8fb89a", "#3f7a5a", "#c9d6c0", "#b9443a", "#e0b04a")[j % 6], .12), 4, closed=True, sharp=120)
                            elif what in (1, 4):  # strings of beads
                                G = np.linspace(0, TAU, 17)[:-1]
                                k.tube(np.column_stack([.026 * np.cos(G), .026 * np.sin(G), 0 * G]), [.0072, .0030] * 8, P(("#6a3f28", "#5f9a72", "#25272b", "#c8452c", "#d9a24a")[j % 5], .25, "ceramic"), 3, closed=True, sharp=120, simplify=False)
                            else:                # polished stones, pendants
                                k.lathe([(0, -.009), (.016, -.004), (.018, .002), (0, .010)], P(("#5f9a72", "#8a5a34", "#b98a9a", "#e6e1d5", "#3a4660")[j % 5], .1, "ceramic"), 7, sharp=120, sy=.72)
                        elif n == 2:
                            if what in (0, 2):   # small boxes with silk
                                k.box((0, 0, 0), (.055, .040, .022), Mat("canvas", c, .5, wear=0, dirt=.05), 0), k.box((0, 0, .0118), (.030, .018, .0008), Mat("paper", "#d9b24a", .4), 0)
                            elif what in (1, 3):  # pencils and brushes
                                k.tube([(-.075, 0, 0), (.070, 0, 0)], .0038, P(c), 5), k.tube([(.070, 0, 0), (.084, 0, 0)], (.0038, .0006), Mat("wood", "#d9b98a", .7), 5)
                            else:                # note books
                                k.box((0, 0, 0), (.075, .105, .009), Mat("paper", c, .6, wear=0, dirt=.05), .001), k.box((.002, 0, 0), (.0755, .100, .006), Mat("paper", "#e9e4d4", .8), 0)
                        elif n == 3:
                            pass
                        elif n == 4:
                            pass
                        else:
                            if what in (0, 3):
                                k.pillow((0, 0, 0), (.070, .045, .024), P(("#e9e2cf", "#d9b8c0", "#b9c9a8", "#c9a878")[j % 4], .5), .010, (2, 1, 1))
                            elif what == 1:
                                k.pillow((0, 0, 0), (.080, .055, .028), Mat("foam", ("#e3b83c", "#5a9a5a", "#d9739a")[j % 3], .9, wear=0, dirt=.05), .005, (1, 1, 1)), k.box((0, 0, .015), (.079, .054, .006), Mat("fleece", "#2f5a3a", .95), 0)
                            elif what == 2:
                                k.lathe([(0, -.016), (.022, -.012), (.022, .012), (0, .016)], Mat("wood", "#c9ad80", .6), 7), k.lathe([(.020, -.026), (.022, -.012)], Mat("straw", "#d9c9a0", .9), 7)
                            else:
                                k.lathe([(0, -.03), (.014, -.03), (.014, .02), (.006, .026), (.006, .036), (0, .037)], P(c, .2), 6)
                if n == 3:                       # upright bundles in tubs
                    for j in range(19):
                        a, r = j * 2.4, math.sqrt((j + .5) / 20)
                        px, py, L = r * math.cos(a) * w * .30, r * math.sin(a) * d * .30, (.36, .22, .30, .24, .32)[what] * k.u(.92, 1.05)
                        e = (px * 1.5, py * 1.35, L)
                        if what in (0, 2):       # back scratchers, a hand at the end
                            M = Mat("wood", ("#c2a06a", "#6a3f28")[what // 2], .5)
                            k.tube([(px, py, .02), e], .0042, M, 5), k.box((e[0], e[1] - .004, L + .012), (.024, .007, .030), M, .002)
                        elif what in (1, 3):     # chopsticks
                            k.tube([(px, py, .02), e], (.0024, .0040), P(("#8a2a22", "#25272b", "#c2a06a")[j % 3], .25), 4)
                        elif j < 12:             # fans, closed
                            k.beam((px, py, .02), e, .020, .009, P(c0 if j % 2 else "#25272b", .4), bev=.001)
                elif n == 4:                     # bowls and cups in stacks
                    small = what % 2 == 0
                    for a, b in ((-.27, -.22), (.27, -.24), (.02, .22)) if small else ((0, -.20), (0, .24)):
                        R = .047 if small else .068
                        M = P(("#e9ebe8", "#2f4a7a", "#7a9a8a", "#c9543a", "#e6dcc0")[(what + row) % 5], .12, "ceramic")
                        m = 2 + int(k.u(0, 3))
                        e = .010 + m * .021
                        S = [(R * .45, .012)] + [q for j in range(m) for q in ((R * .93, .010 + j * .021 + .038), (R, .010 + j * .021 + .049))]
                        k.lathe(S + [(R, e + .048), (R * .97, e + .049), (R * .5, e + .016), (0, e + .012)], M, 11 if small else 16, c=(a * w, b * d, 0), sharp=50)
                        k.lathe([(R * 1.002, e + .036), (R * 1.006, e + .0435)], P("#2f4a7a" if what != 1 else "#e9ebe8", .2, "ceramic"), 11 if small else 16, c=(a * w, b * d, 0), detail=True)
            if (i + row) % 2 == 0:
                price(k, ("$1", "$1.50", "3/$5", "$2", "$.99", "$3", "2/$1")[(i * 2 + row + n) % 7], x, y - .150, zb + h + .025, .095, .065, rx=-12)


@kind("lucky_bamboo", 5, {"sidewalk_shop": 0, "cafe_inside": 1}, "plants", scale=(.94, 1.06), budget=6500, coarse=700)
def lucky_bamboo(k):
    """green canes in glazed pots: 0 a tower tied with red ribbon, 1 a lattice, 2 curls, 3 three short ones on a low bench, 4 a tray of small jars"""
    n = k.n
    glaze = lambda c: Mat("ceramic", c, .15, wear=0, dirt=.1)  # noqa: E731
    CANE, LEAFC = Mat("plastic", "#5f8a3a", .4, wear=0, dirt=.08), Mat("plastic", "#4f8a38", .45, wear=0, dirt=.05)
    RED, GOLD = Mat("canvas", "#b8281f", .5, wear=0, dirt=.05), Mat("steel", "#c9a040", .3)

    def leaves(p, m, s=1.0, sd=0):
        for j in range(m):
            a, L = j * 2.4 + sd, s * k.u(.09, .14)
            up = k.u(.5, 1.0)
            Q = np.array([p, p + np.array([math.cos(a) * L * .35, math.sin(a) * L * .35, L * .50 * up]), p + np.array([math.cos(a) * L * .85, math.sin(a) * L * .85, L * .42 * up]), p + np.array([math.cos(a) * L * 1.15, math.sin(a) * L * 1.15, L * .10 * up])])
            side = np.array([-math.sin(a), math.cos(a), 0])
            w = np.array([.004, .011, .008, .0005]) * s
            k.grid(lambda u, v, Q=Q, side=side, w=w: Q[np.rint(v * 3).astype(int)] + side * ((u - .5) * 2 * w[np.rint(v * 3).astype(int)])[:, None] - np.array([0, 0, 1]) * (np.abs(u - .5) * -2 * .3 * w[np.rint(v * 3).astype(int)])[:, None], 2, 3, LEAFC.but(tint=LEAFC.tint * k.u(.8, 1.25)))

    def cane(P, r=.0055, top=5, s=1.0, joints=True):
        P = np.asarray(P, float)
        k.tube(P, r, CANE.but(tint=CANE.tint * k.u(.85, 1.15)), 5, caps=False)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        for q in np.arange(.05, d[-1], .075) if joints else ():    # the joints
            c = np.array([np.interp(q, d, P[:, i]) for i in range(3)])
            c2 = np.array([np.interp(q + .004, d, P[:, i]) for i in range(3)])
            k.tube([c, c2], r * 1.16, CANE.but(tint=lin("#b9b98a")), 5, caps=False, detail=True)
        if top:
            leaves(P[-1] - [0, 0, .01], top, s, k.u(0, 6))

    def pot(r, h, c, square=False, x=0, y=0, z=0):
        M = glaze(c)
        if square:
            q = lambda s, a: np.column_stack([rrect(2 * r * s, 2 * r * s, .012, 2) + [x, y], np.full(12, z + a)])  # noqa: E731
            k.loft([q(.80, 0), q(1, h * .5), q(1.02, h), q(.94, h), q(.90, h - .02)], M, sharp=40)
        else:
            k.lathe(fillet([(0, 0), (r * .66, 0), (r * .70, .012), (r, h * .55), (r * .92, h * .92), (r * .98, h), (r * .88, h), (r * .84, h - .02), (0, h - .02)], .004), M, 22, c=(x, y, z), sharp=60)
        for j in range(12):
            a, e = j * 2.4, r * .72 * math.sqrt((j + .5) / 12)
            k.lathe([(0, -.004), (.010, 0), (0, .007)], Mat("ceramic", ("#d9d4c8", "#b9b0a0", "#8a8378")[j % 3], .5), 6, c=(x + e * math.cos(a), y + e * math.sin(a), z + h - .018), detail=j > 9)
    if n == 0:
        pot(.13, .15, "#8a1f1a")
        z = .13
        for t, (R, H, m) in enumerate(((.085, .20, 19), (.062, .34, 13), (.036, .47, 7))):
            for j in range(m):
                a = j * TAU / m
                cane([(R * math.cos(a), R * math.sin(a), z), (R * math.cos(a), R * math.sin(a), z + H)], .0066, 2, .66)
            k.lathe([(R + .0068, z + H * .62), (R + .009, z + H * .62 + .008), (R + .0068, z + H * .62 + .016)], RED, 26)
            k.lathe([(R + .0092, z + H * .62 + .006), (R + .0092, z + H * .62 + .010)], GOLD, 26, detail=True)
        for s in (-1, 1):                        # a bow
            k.tube(spline([(0, -.094, z + .135), (s * .035, -.100, z + .155), (s * .042, -.098, z + .125), (0, -.094, z + .132)], 4), .006, RED, 5, flat=.25), k.tube([(0, -.095, z + .13), (s * .022, -.100, z + .06)], .006, RED, 5, flat=.25)
        k.box((0, -.1125, .085), (.052, .012, .052), GOLD, .002)
    elif n == 1:
        pot(.105, .13, "#e6e6e0", True)
        R, m, H = .070, 9, .46
        for d in (-1, 1):
            for j in range(m):
                q = np.linspace(0, 1, 8)
                a = j * TAU / m + d * q * 2.6
                r = R * (1 + .30 * np.sin(q * math.pi)) + d * .0035
                cane(np.column_stack([r * np.cos(a), r * np.sin(a), .11 + H * q]), .0052, 3, .6)
        k.lathe([(R + .009, .55), (R + .011, .558), (R + .009, .566)], RED, 24)
    elif n == 2:
        pot(.10, .20, "#2f4a45")
        for j in range(9):
            a, H = j * 2.4, k.u(.42, .66)
            r = .05 * math.sqrt((j + .5) / 9)
            q = np.linspace(0, 1, 18)
            w = .036 * np.clip((q - .62) / .1, 0, 1)
            P = np.column_stack([r * math.cos(a) * (1 + 1.2 * q) + w * np.cos(q * 26 + a), r * math.sin(a) * (1 + 1.2 * q) + w * np.sin(q * 26 + a), .17 + H * q])
            cane(P, .006, 6, .85)
        k.lathe([(.066, .33), (.070, .336), (.066, .342)], RED, 18)
    elif n == 3:
        k.box((0, 0, .27), (.74, .26, .022), DARK, .003)
        for s in (-1, 1):
            k.box((s * .32, 0, .13), (.022, .22, .26), DARK, .003)
        k.box((0, 0, .10), (.62, .02, .05), DARK, .002)
        for i, (c, m, H) in enumerate((("#2f5a7a", 6, .30), ("#c9a24a", 9, .40), ("#8a1f1a", 6, .26))):
            x = (i - 1) * .235
            pot(.085, .11, c, i == 1, x, 0, .281)
            for j in range(m):
                a, r = j * 2.4, .048 * math.sqrt((j + .5) / m)
                cane([(x + r * math.cos(a), r * math.sin(a), .36), (x + 1.3 * r * math.cos(a), 1.3 * r * math.sin(a), .36 + H * k.u(.75, 1.05))], .0058, 4, .75)
            k.lathe([(.056, .47), (.059, .475), (.056, .48)], RED, 16, c=(x, 0, 0))
        k.ground = True
    else:
        k.box((0, 0, .30), (.70, .42, .020), PINE, .002)
        for s in (-1, 1):
            for e in (-1, 1):
                k.box((s * .32, e * .18, .145), (.030, .030, .29), PINE, .002)
        for i in range(15):
            x, y = (i % 5 - 2) * .132, (i // 5 - 1) * .130
            c = ("#c8452c", "#e6e6e0", "#e3a83c", "#4a8a9a", "#d98a9a", "#2f3a4a")[(i * 5) % 6]
            k.lathe(fillet([(0, 0), (.032, 0), (.040, .025), (.036, .055), (.040, .064), (.034, .064), (.030, .050), (0, .050)], .003), glaze(c), 14, c=(x, y, .31), sharp=60)
            for j in range(3):
                a = j * 2.1 + i
                cane([(x + .010 * math.cos(a), y + .010 * math.sin(a), .355), (x + .022 * math.cos(a), y + .022 * math.sin(a), .355 + k.u(.11, .19))], .0050, 2, .7, False)
            k.lathe([(.0165, .400), (.018, .404), (.0165, .408)], RED, 10, c=(x, y, 0), detail=True)
        price(k, "LUCK  $4", 0, -.218, .275, .22, .08)


@kind("paper_parasols", 4, OUT, "shop goods", scale=(1, 1), budget=8000, coarse=1500, own=(0, 1))
def paper_parasols(k):
    """0 a jar of parasols, one open above it, 1 three open ones on a stand, 2 kites and wind socks on a pole, 3 umbrellas with ruffles hung by their crooks"""
    n = k.n
    BAMBOO = Mat("wood", "#c2a06a", .5, wear=.05, dirt=.1)

    def parasol(R, c, c2, ribs=24, rise=.30, crank=0, blossoms=True):
        """opened, its stick down -z from the tip at 0"""
        a0 = k.u(0, 6)

        def f(u, v):
            a, r = u * TAU, .035 + (R - .035) * v
            sagv = .010 * (1 - np.abs(np.cos(a * ribs / 2))) * v
            return np.column_stack([r * np.cos(a), r * np.sin(a), -rise * R * v ** 1.25 - sagv])

        def t(u, v):
            col = np.where((v > .93)[:, None], lin(c2), lin(c) * (.92 + .16 * (np.floor(u * ribs) % 2))[:, None])
            col = np.where(((v > .46) & (v < .62))[:, None], lin(c2) if blossoms else lin(c) * .6, col)
            return col
        k.grid(f, ribs * 2, 13, Mat("paper", "#ffffff", .55, wear=0, dirt=.05, dust=.05), tint=t, closed_u=True, thick=.0012 if not k.lod else 0)
        for i in range(ribs):
            a = i * TAU / ribs
            k.beam((.03 * math.cos(a), .03 * math.sin(a), -.008), (R * .98 * math.cos(a), R * .98 * math.sin(a), -rise * R - .006), .004, .0022, BAMBOO, bev=0, detail=i % 2 > 0)
            if i % 2 == 0:
                k.tube([(.014 * math.cos(a), .014 * math.sin(a), -.24 * R * 1.6), (R * .5 * math.cos(a), R * .5 * math.sin(a), -rise * R * .43 - .008)], .0016, BAMBOO, 3, detail=True)
        k.lathe([(0, .030), (.010, .024), (.036, -.002), (.036, -.012), (0, -.012)], Mat("paint", c2, .4), 14)
        k.tube([(0, 0, .01), (0, 0, -1.55 * R)], .0065, BAMBOO, 7)
        k.lathe([(0, -.02), (.016, -.02), (.016, .02), (0, .02)], BAMBOO, 10, c=(0, 0, -.24 * R * 1.6))
    if n == 0:
        k.lathe(fillet([(0, 0), (.13, 0), (.19, .22), (.17, .42), (.145, .47), (.165, .50), (.150, .50), (.13, .46), (.14, .30), (0, .28)], .01, 2), Mat("ceramic", "#dfe3e2", .15, wear=0, dirt=.12), 28, sharp=60)
        for z, r in ((.06, .148), (.205, .1885), (.40, .172)):
            k.lathe([(r + .001, z - .007), (r + .0025, z), (r + .001, z + .007)], Mat("ceramic", "#2f4a7a", .2), 28)
        for j in range(9):
            a = j * TAU / 9
            c = ("#c8452c", "#d98a9a", "#e3a83c", "#2f6a7a", "#e6dfc8", "#5a7a4a")[j % 6]
            r = .10
            f, g = np.array([r * .5 * math.cos(a + 2.8), r * .5 * math.sin(a + 2.8), .28]), np.array([r * 1.35 * math.cos(a), r * 1.35 * math.sin(a), .80])
            d = (g - f) / np.linalg.norm(g - f)
            k.tube([f, f + d * .16, f + d * .54, f + d * .60, f + d * .62], (.020, .024, .021, .012, .008), Mat("paper", c, .6, wear=0, dirt=.05), 9, sharp=60)
            k.tube([f + d * .62, f + d * .84], .0065, BAMBOO, 6), k.tube([f + d * .50, f + d * .515], .0222, Mat("canvas", "#2a2a2c"), 9, detail=True)
        with k.at(.02, .02, 1.50, rx=9, ry=-7):
            parasol(.42, "#c8452c", "#efe6cf")
        k.tube([(.02 + .080, .02 + .10, .86), (.03, .01, .28)], .0065, BAMBOO, 7)
        price(k, "PARASOLS $12", 0, -.205, .30, .24, .10, rx=5)
    elif n == 1:
        k.lathe(fillet([(0, 0), (.22, 0), (.22, .02), (.03, .05), (0, .05)], .006, 2), DARK, 26), k.tube([(0, 0, .04), (0, 0, 1.66)], .016, DARK, 9)
        for x, y, z, rx, ry, c, c2 in ((-.05, -.04, 1.62, 62, 8, "#d98a9a", "#f2e9dc"), (.05, -.03, 1.12, 68, -10, "#2f5a7a", "#efe6cf"), (-.02, -.03, .62, 64, 4, "#e3b04a", "#a5321f")):
            with k.at(x, y - .16, z, rx=rx, ry=ry):
                parasol(.36, c, c2, 20)
            k.tube([(0, 0, z - .10), (x, y - .05, z - .05)], .006, DARK, 6)
        price(k, "$12 / SMALL $7", 0, -.03, 1.90, .28, .11)
        k.tube([(0, 0, 1.66), (0, 0, 1.86)], .004, DARK, 5)
    elif n == 2:
        k.lathe(fillet([(0, 0), (.24, 0), (.24, .03), (.03, .06), (0, .06)], .006, 2), BLACK, 26), k.tube([(0, 0, .04), (0, 0, 2.02)], .014, CHROME, 9)
        for z in (1.96, 1.22):
            k.tube([(-.42, -.03, z), (.42, -.03, z)], .008, CHROME, 6)
        for i, (x, z) in enumerate(((-.38, 1.96), (.0, 1.96), (.38, 1.96), (-.0, 1.22), (.38, 1.22), (-.38, 1.22))):
            with k.at(x, .16, 0, rz=k.u(-12, 12)):
                c = ("#c8452c", "#2f6a9a", "#e3a83c", "#5a8f5a", "#7a5a8a", "#e07a3a")[i]
                if i % 2 == 0:                   # a carp of cloth, mouth up
                    cc = [lin(c), lin("#efe6cf"), lin("#26303a")]
                    q = np.linspace(0, TAU, 13)[:-1]
                    E = np.r_[0, -.03, -np.arange(.055, .40, .0225), -.46, -.52]
                    R = [(np.interp(-e, [0, .05, .16, .28, .38, .46, .52], [.052, .056, .050, .040, .022, .034, .050]), e) for e in E]
                    k.loft([np.column_stack([r * np.cos(q), -.25 + r * (.7 if e > -.40 else .25) * np.sin(q), np.full(12, z - .05 + e)]) for r, e in R], cloth("#ffffff"), (False, False), sharp=120,
                           tint=lambda V, z=z, cc=cc: np.array(cc)[np.where(V[:, 2] > z - .085, 1, np.where((np.floor((V[:, 2] - z) / .045) % 2) > 0, 0, 1))])
                    for s in (-1, 1):
                        k.box((s * .034, -.284, z - .105), (.020, .004, .020), Mat("paper", "#26303a", .6), .001)
                        k.tube([(s * .05, -.25, z - .05), (0, -.262, z + .018)], .0012, WIRE, 3, detail=True)
                else:                            # a kite in the shape of a diamond, with a tail
                    P = [(0, .24), (.17, .04), (0, -.26), (-.17, .04)]
                    for j in range(4):
                        a_, b_ = P[j], P[(j + 1) % 4]
                        V = np.array([(0, -.262, z - .30 + .04), (a_[0], -.25, z - .30 + a_[1]), (b_[0], -.25, z - .30 + b_[1])])
                        k.add(V, [[0, 2, 1]], Mat("plastic", (c, "#efe6cf", "#e3a83c", "#2f4a63")[(j + i) % 4], .5, wear=0), solid=False), k.add(V + [0, .002, 0], [[0, 1, 2]], Mat("plastic", (c, "#efe6cf", "#e3a83c", "#2f4a63")[(j + i) % 4], .5, wear=0), solid=False)
                    k.tube([(0, -.248, z - .06), (0, -.248, z - .56)], .003, BAMBOO, 4), k.tube([(-.17, -.248, z - .26), (.17, -.248, z - .26)], .003, BAMBOO, 4), k.tube([(0, -.262, z - .06), (0, -.268, z + .02)], .0012, WIRE, 3)
                    T = spline([(0, -.25, z - .56), (.03, -.24, z - .66), (-.02, -.26, z - .76), (.02, -.25, z - .86)], 4)
                    k.tube(T, .0016, WIRE, 3)
                    for j in (3, 6, 9):
                        k.box(tuple(T[j]), (.055, .003, .020), cloth(("#c8452c", "#e3a83c", "#2f6a9a")[j // 3 - 1]), .001)
        price(k, "KITES $10", 0, -.045, 2.06, .24, .11)
    else:
        W, H = 1.0, 1.70
        for s in (-1, 1):
            feet(k, s * W / 2, 0, CHROME, .54), k.tube([(s * W / 2, 0, .016), (s * W / 2, 0, H)], .013, CHROME, 9)
        k.tube([(-W / 2, 0, H), (W / 2, 0, H)], .013, CHROME, 9), k.tube([(-W / 2, 0, .24), (W / 2, 0, .24)], .009, CHROME, 7)
        for i in range(10):
            x, c = (i - 4.5) * .096, ("#25272b", "#8a2f2c", "#2f4a63", "#d98a9a", "#e3b04a", "#25272b", "#3f6a56", "#d9d4c4", "#6a4a7a", "#25272b")[i]
            with k.at(x, 0, H, rx=k.u(-4, 4), ry=k.u(-3, 3)):
                k.tube(spline([(0, .030, -.045), (0, .032, -.005), (0, .016, .020), (0, -.006, .018), (0, -.012, -.01), (0, -.010, -.10), (0, -.010, -.20)], 3), .0088, Mat("wood", ("#6a4328", "#25211e")[i % 2], .35), 7)
                M = cloth(c, scale=.5)
                q = np.linspace(0, TAU, 17)[:-1]
                k.loft([np.column_stack([r * (1 + g * np.cos(q * 8)) * np.cos(q + e * 2), -.010 + r * (1 + g * np.cos(q * 8)) * np.sin(q + e * 2), np.full(16, e)]) for r, e, g in ((.012, -.17, 0), (.034, -.24, .32), (.040, -.42, .30), (.034, -.66, .30), (.018, -.84, .25), (.007, -.90, 0))], M, sharp=60)
                k.tube([(0, -.010, -.90), (0, -.010, -.97)], (.0042, .0030), CHROME, 6)
                k.lathe([(.037, -.33), (.042, -.325), (.037, -.31)], M.but(tint=M.tint * .7), 12, c=(0, -.010, 0), detail=True)
        price(k, "RAIN COMES. $8", 0, -.016, H + .085, .36, .12)


@kind("basin_stack", 5, OUT, "shop goods", scale=(1, 1), budget=7500, coarse=900)
def basin_stack(k):
    """what a shop for the kitchen puts on the walk: 0 basins and buckets of plastic, 1 colanders and steamers, 2 waste baskets and laundry baskets, 3 woks and pots, 4 stools of plastic"""
    n = k.n
    pal = ["#c8452c", "#2f6a9a", "#d98a9a", "#4a9a7a", "#e3b03c", "#dcd8cc", "#6a8fb0"]
    P = lambda c, r=.4: Mat("plastic", c, r, wear=.1, dirt=.15)  # noqa: E731

    def basin(x, y, z, r, h, m, seg=26, foot=.72, lip=.012, slots=0):
        k.lathe([(0, 0), (r * foot, 0), (r * foot + .006, .004), (r, h), (r + lip, h + .002), (r + lip, h - .008), (r + lip - .003, h - .010), (r + lip - .003, h + .006), (r - .003, h + .006), (r * foot, .008), (0, .008)], m, seg, c=(x, y, z), sharp=40)
    if n == 0:
        for i, (x, y, r, h, m, dz) in enumerate(((-.42, .02, .20, .13, 9, .030), (.02, .05, .235, .16, 7, .034), (.43, -.02, .145, .25, 6, .055), (.20, -.27, .11, .08, 8, .022))):
            z = 0
            for j in range(m):
                with k.at(x + k.u(-.003, .003), y + k.u(-.003, .003), z, rx=k.u(-.8, .8), ry=k.u(-.8, .8)):
                    basin(0, 0, 0, r, h, P(pal[(j * 3 + i) % 7]) if i != 2 else P(pal[(i + j // 2) % 7]), 24 if j < m - 1 else 30, .74 if i != 2 else .78)
                z += dz
            if i == 2:
                k.tube(spline([(x - r - .008, y, z + h - .07), (x - r * .8, y - .06, z + h + .02), (x, y - .10, z + h + .012), (x + r * .8, y - .06, z + h + .02), (x + r + .008, y, z + h - .07)], 4), .0035, CHROME, 5)
        price(k, "BASINS $4  $6  $9", .02, -.225, .33, .30, .11, rx=-6)
    elif n == 1:
        for i, x in enumerate((-.36, .0, .36)):
            for s in (-1, 1):
                k.box((x + s * .13, 0, .15), (.028, .30, .30), PINE, .002)
        k.box((0, 0, .31), (1.12, .42, .022), PINE, .002)
        S = Mat("steel", "#bfc3c5", .25, wear=.05, dirt=.1)
        for i, x in enumerate((-.38, .0, .38)):
            z = .322
            if i == 1:                           # bamboo steamers
                for j in range(6):
                    r = .135 - .000 * j
                    M = Mat("wood", "#d1b27c", .6, wear=0, dirt=.1)
                    k.lathe([(r - .010, 0), (r, 0), (r, .052), (r - .010, .052), (r - .010, .010), (0, .010)], M.but(tint=M.tint * k.u(.88, 1.1)), 24, c=(x, 0, z), sharp=40)
                    k.lathe([(r + .0004, .010), (r + .003, .012), (r + .003, .024), (r + .0004, .026)], M.but(tint=M.tint * .8), 24, c=(x, 0, z))
                    z += .054
                k.lathe([(.136, 0), (.136, .014), (.110, .040), (0, .054)], Mat("wicker", "#d1b27c", .7, wear=0, dirt=.1, scale=.6), 24, c=(x, 0, z), sharp=60)
                k.tube(spline([(x - .022, 0, z + .050), (x, 0, z + .078), (x + .022, 0, z + .050)], 4), .005, Mat("wood", "#b99a62", .6), 5)
            else:
                for j in range(5):
                    r = (.17, .125)[i // 2]
                    basin(x, 0, z, r, r * .55, S if i == 0 else P(pal[(j * 2) % 7]), 24, .45, .010)
                    z += .026
                for ring in range(3):            # the holes of the top one are dark points outside
                    for a in np.linspace(0, TAU, 18, endpoint=False):
                        rr = r * (.62 + .13 * ring)
                        q = (rr / r - .45) / .55
                        k.box((x + (rr + .004) * math.cos(a), (rr + .004) * math.sin(a), z - .026 + r * .55 * q), (.008, .008, .008), Mat("plastic", "#1d1e20", .6), 0, detail=True)
        price(k, "STEAMERS $14", 0, -.214, .30, .28, .09)
    elif n == 2:
        for i, (x, y, m) in enumerate(((-.40, 0, 4), (.10, .03, 5), (.50, -.05, 6))):
            z = 0
            for j in range(m):
                c = P(pal[(j + i * 2) % 7])
                if i < 2:                        # laundry baskets with slots
                    a, b, h = (.29, .21, .27) if i == 0 else (.24, .24, .30)
                    e = np.linspace(0, TAU, 25)[:-1]
                    sq = lambda s, zz: np.column_stack([x + a * s * np.sign(np.cos(e)) * np.abs(np.cos(e)) ** .5, y + b * s * np.sign(np.sin(e)) * np.abs(np.sin(e)) ** .5, np.full(24, z + zz)])  # noqa: E731
                    k.loft([sq(.80, 0), sq(.84, .03), sq(.97, h - .02), sq(1.03, h - .018), sq(1.03, h), sq(.96, h), sq(.80, .02)], c, sharp=40)
                    for zz in (.09, .15, .21):
                        s = .84 + .13 * (zz - .03) / (h - .05) + .006
                        q = sq(s, zz)
                        if j == 0 or zz > h - .08:
                            for u in range(0, 24, 2):
                                k.beam(q[u], q[(u + 1) % 24], .030, .002, Mat("plastic", "#3a3c3e", .7), bev=0, detail=True)
                    z += .068
                else:
                    basin(x, y, z, .125, .28, c, 22, .74, .008)
                    z += .050
        price(k, "HOUSE THINGS", -.40, -.235, .42, .26, .10, rx=-4)
    elif n == 3:
        S, I = Mat("steel", "#c3c6c8", .2, wear=.05, dirt=.1), Mat("steel", "#33363a", .45, wear=.15, dirt=.15)
        fold_table(k, 1.15, .52, .62, PINE, WIRE)
        for i, x in enumerate((-.38, .02, .40)):
            z = .62
            if i == 0:                           # woks, one in another
                for j in range(6):
                    r = .185
                    a = np.linspace(0, 1, 8)
                    k.lathe(np.concatenate([np.column_stack([r * a, .085 * a ** 2]), np.column_stack([r * a[::-1] * .985, .085 * a[::-1] ** 2 + .003])]), I, 24, c=(x, 0, z), sharp=60)
                    if j % 2 == 0 or j == 5:
                        b = 200 + j * 14
                        d = np.array([math.cos(math.radians(b)), math.sin(math.radians(b)), 0])
                        k.tube([np.array([x, 0, z + .082]) + d * .18, np.array([x, 0, z + .115]) + d * .33], .009, Mat("wood", "#6a4328", .5), 6)
                    z += .017
            else:                                # pots with lids, smaller ones above
                for j, (r, h) in enumerate(((.15, .16), (.12, .13), (.09, .10))):
                    M = S if i == 1 else Mat("paint", ("#a5321f", "#2f4a63", "#d9d4c4")[j], .2, wear=.05, dirt=.1)
                    k.lathe(fillet([(0, 0), (r, 0), (r, h), (r + .005, h + .003), (r + .005, h + .008), (r * .5, h + .028), (0, h + .032)], .004), M, 24, c=(x, 0, z), sharp=40)
                    k.lathe([(0, 0), (.008, 0), (.014, .014), (0, .018)], BLACK, 10, c=(x, 0, z + h + .030)) if j == 2 else None
                    for s in (-1, 1):
                        k.tube(spline([(x + s * r, -.03, z + h * .8), (x + s * (r + .030), -.022, z + h * .82), (x + s * (r + .030), .022, z + h * .82), (x + s * r, .03, z + h * .8)], 3), .005, M if i == 1 else M, 5)
                    z += h + .026
        price(k, "WOKS $19  POTS $12", 0, -.27, .56, .40, .09)
    else:
        for i, x in enumerate((-.34, .06, .42)):
            z = 0
            for j in range((7, 9, 3)[i]):
                c = P(pal[(i * 2 + (j if i == 1 else 0)) % 7])
                H = .28 if i < 2 else .44
                w = .15 if i < 2 else .165
                with k.at(x, (0, .04, -.03)[i], z, rz=k.u(-2, 2)):
                    k.box((0, 0, H - .010), (2 * w * .84, 2 * w * .84, .020), c, .008, (2, 2, 1))
                    for s in (-1, 1):
                        for t in (-1, 1):
                            k.beam((s * w, t * w, 0), (s * w * .80, t * w * .80, H - .012), .036, .012, c, up=(s, t, 0), bev=.002)
                        if j == 0:
                            k.box((s * w * .93, 0, H * .35), (.008, 2 * w * .86, .026), c, .001), k.box((0, s * w * .93, H * .35), (2 * w * .86, .008, .026), c, .001)
                        k.box((s * w * .83, 0, H - .035), (.008, 2 * w * .80, .034), c, .001), k.box((0, s * w * .83, H - .035), (2 * w * .80, .008, .034), c, .001)
                    k.lathe([(0, .0005), (.022, .0005)], Mat("plastic", "#2a2c2e", .7), 10, c=(0, 0, H), detail=True)
                z += .062 if i < 2 else .075
        price(k, "STOOLS $5", .06, -.12, .60, .22, .09)


@kind("ball_net", 4, OUT, "shop goods", scale=(1, 1), budget=8200, coarse=900)
def ball_net(k):
    """0 a cage of balls, 1 hoops and pool noodles, 2 sand buckets and spades on a string, 3 a net of balls on a hook"""
    n = k.n
    pal = ["#c8452c", "#2f6a9a", "#e3b03c", "#4a9a5a", "#d9739a", "#e6e1d5", "#e07a3a", "#7a5a9a"]

    def ball(x, y, z, r, i):
        c, c2 = lin(pal[i % 8]), lin(pal[(i * 3 + 5) % 8])
        e = np.linspace(-math.pi / 2, math.pi / 2, 11)
        R = np.array([[1, 0, 0], [0, math.cos(i), -math.sin(i)], [0, math.sin(i), math.cos(i)]]) @ np.array([[math.cos(i * 2), -math.sin(i * 2), 0], [math.sin(i * 2), math.cos(i * 2), 0], [0, 0, 1]])
        o = np.array([x, y, z])

        def f(u, v):
            a, b = u * TAU, (v - .5) * math.pi
            return o + r * np.column_stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]) @ R.T
        k.grid(f, 14, 8, Mat("plastic", "#ffffff", .25, wear=0, dirt=.08), closed_u=True, sharp=150, tint=lambda u, v: np.where(((np.floor(u * 6) % 2 == 0) if i % 3 else (np.abs(v - .5) < .12))[:, None], c, c2))
    if n == 0:
        W, D, H = .82, .56, 1.12
        for s in (-1, 1):
            for t in (-1, 1):
                k.tube([(s * W / 2, t * D / 2, .0), (s * W / 2, t * D / 2, H)], .008, WIRE, 6)
        for z in (.14, .47, .80, H):
            k.tube([(-W / 2, -D / 2, z), (W / 2, -D / 2, z), (W / 2, D / 2, z), (-W / 2, D / 2, z)], .005, WIRE, 6, closed=True)
        for i in range(1, 9):
            for t in (-1, 1):
                k.tube([(-W / 2 + W * i / 9, t * D / 2, .14), (-W / 2 + W * i / 9, t * D / 2, H)], .0024, WIRE, 4, detail=t > 0)
        for i in range(1, 6):
            for s in (-1, 1):
                k.tube([(s * W / 2, -D / 2 + D * i / 6, .14), (s * W / 2, -D / 2 + D * i / 6, H)], .0024, WIRE, 4, detail=True)
        k.box((0, 0, .14), (W, D, .008), WIRE, 0)
        r, i = .105, 0
        for t in range(5):
            for a in range(4 if t % 2 == 0 else 3):
                for b in range(2):
                    x, y = (a - (1.5 if t % 2 == 0 else 1)) * .202, (b - .5) * .24 + (.03 if t % 2 else -.02)
                    ball(x + k.u(-.004, .004), y, .148 + r + t * .178, r * k.u(.90, 1.0), i + n)
                    i += 1
        price(k, "BALLS $5", 0, -D / 2 - .012, .98, .30, .15)
    elif n == 1:
        k.lathe([(0, 0), (.18, 0), (.185, .01), (.215, .46), (.225, .465), (.225, .48), (.205, .48), (.175, .02), (0, .02)], Mat("plastic", "#3f6a8a", .5, wear=.2, dirt=.25), 26, sharp=35)
        k.lathe([(0, .20), (.19, .20)], Mat("paper", "#2a2c2e", .9), 14)
        for i in range(11):                      # noodles of foam
            a, r = i * 2.4, .135 * math.sqrt((i + .5) / 11)
            L, b = k.u(1.22, 1.36), k.u(.05, .16)
            P = spline([(r * .8 * math.cos(a), r * .8 * math.sin(a), .20), (r * 1.2 * math.cos(a), r * 1.2 * math.sin(a), .62), ((r + b * .5) * math.cos(a) * 1.3, (r + b * .5) * math.sin(a) * 1.3, 1.05), ((r + b) * math.cos(a) * 1.7, (r + b) * math.sin(a) * 1.7, L)], 3)
            M = Mat("foam", pal[(i * 3) % 8], .8, wear=0, dirt=.1)
            k.tube(P, .031, M, 10), k.tube([P[-1], P[-1] + (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]) * .001], .011, Mat("foam", "#1d1e20", .9), 8)
        for i in range(6):                       # hoops, leaning on the bin
            R, x = .39 - .012 * i, .30 + i * .020
            c, c2 = lin(pal[i % 8]), lin(pal[(i + 3) % 8])
            q = np.linspace(0, TAU, 41)[:-1]
            with k.at(x + .07, -.02 + k.u(-.03, .03), R + .010, ry=-17 + k.u(-1.5, 1.5)):
                P = np.column_stack([0 * q, R * np.cos(q), R * np.sin(q)])
                k.tube(P, .0115, Mat("plastic", "#ffffff", .25, wear=0, dirt=.08), 7, closed=True, tint=lambda V, c=c, c2=c2: np.where((np.floor(np.arctan2(V[:, 2], V[:, 1]) / TAU * 20) % 2 == 0)[:, None], c, c2), simplify=False)
        price(k, "NOODLES $4  HOOPS $7", 0, -.222, .32, .26, .12, rx=-4)
    elif n == 2:
        for s in (-1, 1):
            k.tube([(s * .36, -.24, .012), (s * .30, 0, 1.62), (s * .36, .24, .012)], .012, PINE, 7)
        k.tube([(-.36, 0, 1.60), (.36, 0, 1.60)], .013, PINE, 8)
        for i in range(6):                       # buckets nested on strings
            x, z = (i % 3 - 1) * .215, 1.60 - .18 - (i // 3) * .66
            c = pal[(i * 3) % 8]
            k.tube([(x, 0, 1.60 if i < 3 else z + .62), (x, 0, z + .10)], .0018, WIRE, 4)
            k.tube(spline([(x - .080, 0, z), (x - .06, 0, z + .07), (x, 0, z + .10), (x + .06, 0, z + .07), (x + .080, 0, z)], 3), .0028, Mat("plastic", "#e6e1d5", .4), 5)
            for j in range(3):
                k.lathe([(0, 0), (.056, 0), (.080, .145), (.086, .147), (.086, .155), (.078, .155), (.054, .006), (0, .006)], Mat("plastic", pal[(i * 3 + j * 2) % 8], .35, wear=0, dirt=.08), 18, c=(x, 0, z - .150 - j * .034), sharp=40)
            for s in (-1, 1):                    # spade and rake tied to it
                M = Mat("plastic", pal[(i + 2 + s) % 8], .35, wear=0, dirt=.05)
                k.tube([(x + s * .035, -.088, z - .02), (x + s * .042, -.098, z - .16)], .006, M, 5)
                k.box((x + s * .046, -.101, z - .20), (.050, .006, .070), M, .002) if s < 0 else [k.box((x + .046 + (j - 1.5) * .014, -.103, z - .20), (.006, .006, .06), M, .001) for j in range(4)] and k.box((x + .046, -.101, z - .165), (.055, .007, .012), M, .001)
        price(k, "BEACH SET $6", 0, -.03, 1.70, .30, .11)
    else:
        k.lathe(fillet([(0, 0), (.26, 0), (.26, .025), (.03, .05), (0, .05)], .006, 2), BLACK, 26), k.tube(spline([(0, .12, .04), (0, .12, 1.70), (0, .08, 1.86), (0, -.05, 1.88), (0, -.10, 1.84)], 5), .014, CHROME, 9)
        i = 0
        for t, (m, R) in enumerate(((1, 0), (4, .125), (5, .150), (4, .125), (3, .100), (1, 0))):
            for j in range(m):
                a = j * TAU / max(m, 1) + t * .7
                ball(R * math.cos(a), -.10 + R * math.sin(a), .62 + t * .158, .096, i)
                i += 1
        M = Mat("canvas", "#d9d4c4", .9, wear=0, dirt=.1)
        zz = np.array([.50, .56, .70, .90, 1.10, 1.28, 1.42, 1.54, 1.70, 1.84])
        rr = np.array([.02, .12, .215, .252, .240, .205, .150, .07, .018, .006])
        for d in (-1, 1):
            for j in range(16):
                a = j * TAU / 16 + d * np.linspace(0, 2.2, 10)
                k.tube(np.column_stack([rr * np.cos(a), -.10 + rr * np.sin(a), zz]), .0021, M, 3)
        price(k, "ANY BALL $5", 0, -.02, .28, .26, .12)
        k.tube([(0, .11, .28), (0, -.018, .28)], .003, WIRE, 4)


@kind("granny_cart", 5, {"sidewalk_shop": 0, "bus_stop": .5, "stoop": .5}, "carts", scale=(1, 1), budget=6000, coarse=800)
def granny_cart(k):
    """a folding cart for the shopping: 0 of wire, 1 of wire with paper bags in it, 2 a trolley of plaid cloth, 3 four new ones folded at a shop, 4 with leeks and a bag of rice"""
    n = k.n

    def cart(m, W=.36, D=.30, H=.58, z0=.17, fold=False):
        """the handle at the back (+y)"""
        if fold:
            D = .06
        for s in (-1, 1):
            k.tube(spline([(s * W / 2, D / 2, .10), (s * W / 2, D / 2, z0 + H), (s * W / 2, D / 2 + .05, z0 + H + .22), (s * W / 2 * .92, D / 2 + .10, z0 + H + .27)], 3), .0075, m, 7)
            k.tube([(s * W / 2, D / 2, .10), (s * W / 2, -D / 2, z0)], .006, m, 6)
        k.tube([(-W / 2 * .92, D / 2 + .10, z0 + H + .27), (W / 2 * .92, D / 2 + .10, z0 + H + .27)], .0085, m, 7), k.tube([(-W * .30, D / 2 + .10, z0 + H + .27), (W * .30, D / 2 + .10, z0 + H + .27)], .013, BLACK, 9)
        for z, r in ((z0, .0045), (z0 + H * .34, .003), (z0 + H * .67, .003), (z0 + H, .0055)):
            k.tube([(-W / 2, -D / 2, z), (W / 2, -D / 2, z), (W / 2, D / 2, z), (-W / 2, D / 2, z)], r, m, 5, closed=True)
        for i in range(1, 9):
            x = -W / 2 + W * i / 9
            k.tube([(x, -D / 2, z0 + H), (x, -D / 2, z0), (x, D / 2, z0), (x, D / 2, z0 + H)], .0022, m, 4, detail=i % 2 > 0)
        if not fold:
            for i in range(1, 7):
                y = -D / 2 + D * i / 7
                k.tube([(-W / 2, y, z0 + H), (-W / 2, y, z0), (W / 2, y, z0), (W / 2, y, z0 + H)], .0022, m, 4, detail=i % 2 > 0)
        for s in (-1, 1):                        # large wheels behind, small ones in front
            with k.at(s * (W / 2 + .025), D / 2, .115, ry=90):
                k.tube([(.105 * math.cos(q), .105 * math.sin(q), 0) for q in np.linspace(0, TAU, 23)[:-1]], .0095, Mat("rubber", "#1d1d1e", .8, wear=.1, dirt=.4), 6, closed=True)
                k.lathe([(0, -.014), (.016, -.014), (.016, .014), (0, .014)], BLACK, 10)
                for q in range(8):
                    a = q * TAU / 8
                    k.tube([(.012 * math.cos(a), .012 * math.sin(a), 0), (.098 * math.cos(a), .098 * math.sin(a), 0)], .0018, CHROME, 3, detail=q % 2 > 0)
            k.tube([(s * W * .36, -D / 2 + .01, z0), (s * W * .36, -D / 2 - .01, .04)], .005, m, 5)
            with k.at(s * W * .36, -D / 2 - .01, .042, ry=90):
                k.lathe([(0, -.010), (.036, -.010), (.042, -.006), (.042, .006), (.036, .010), (0, .010)], Mat("rubber", "#232324", .7, dirt=.4), 14)
        k.tube([(-W / 2 - .03, D / 2, .115), (W / 2 + .03, D / 2, .115)], .006, m, 6)
    if n == 2:
        W, D = .34, .22
        base, l1, l2 = lin("#8a2a24"), lin("#1f2a3a"), lin("#d9c9a0")

        def plaid(V):
            a, b = V[:, 0] + V[:, 1], V[:, 2]
            q = np.where((np.abs((a / .09) % 1 - .5) < .18)[:, None] | (np.abs((b / .09) % 1 - .5) < .18)[:, None], l1, base)
            return np.where((np.abs((a / .09) % 1 - .02) < .05)[:, None] | (np.abs((b / .09) % 1 - .02) < .05)[:, None], l2, q)
        z = np.linspace(.10, .66, 26)
        R = []
        for q in z:
            t = (q - .10) / .56
            s = 1 + .05 * math.sin(t * math.pi) - .04 * (t > .96)
            o = rrect(W * s, D * s, .045, 5)
            m_ = 72
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([o, o[:1]]), axis=0), axis=1))]
            u = np.linspace(0, d[-1], m_, endpoint=False)
            o = np.vstack([o, o[:1]])
            R.append(np.column_stack([np.interp(u, d, o[:, 0]), np.interp(u, d, o[:, 1]) + .006 * np.sin(u * 40) * math.sin(t * math.pi), np.full(m_, q)]))
        k.loft(R, cloth("#ffffff", dirt=.15), sharp=80, tint=plaid)
        k.pillow((0, -.012, .672), (W * .98, D * 1.08, .05), cloth("#1f2a3a"), .022, (6, 4, 1), puff=.010)
        k.box((0, -D / 2 - .020, .60), (.045, .010, .11), Mat("leather", "#3a2a20", .5), .003), k.box((0, -D / 2 - .027, .565), (.024, .004, .018), CHROME, .002)
        k.box((0, -D / 2 - .012, .30), (.24, .014, .17), cloth("#1f2a3a"), .005)
        for s in (-1, 1):
            k.tube(spline([(s * .11, D / 2 + .02, .06), (s * .11, D / 2 + .02, .82), (s * .11, D / 2 + .045, .93), (s * .09, D / 2 + .09, .955)], 4), .0085, CHROME, 7)
            with k.at(s * .175, D / 2 + .02, .085, ry=90):
                k.lathe([(0, -.016), (.070, -.016), (.082, -.010), (.082, .010), (.070, .016), (0, .016)], Mat("rubber", "#232324", .7, dirt=.4), 20), k.lathe([(0, .0175), (.050, .0165)], Mat("plastic", "#b9bcbe", .4), 14), k.lathe([(.050, -.0165), (0, -.0175)], Mat("plastic", "#b9bcbe", .4), 14)
        k.tube([(-.09, D / 2 + .09, .955), (.09, D / 2 + .09, .955)], .0125, BLACK, 9), k.tube([(-.17, D / 2 + .02, .085), (.17, D / 2 + .02, .085)], .006, CHROME, 6), k.box((0, .02, .085), (.26, .20, .014), CHROME, .002)
        for s in (-1, 1):
            k.box((s * .10, -D / 2 + .02, .045), (.02, .02, .09), BLACK, .002)
        return
    if n == 3:
        for i, c in enumerate(("#1d1e20", "#a5321f", "#1d1e20", "#2f4a63")):
            with k.at((i - 1.5) * .05, .16 - i * .115, 0, rx=-5, rz=k.u(-3, 3)):
                cart(Mat("plastic", c, .4, wear=.1, dirt=.15), fold=True)
        return price(k, "CARTS $24", -.07, -.275, .58, .24, .10, rx=-5)
    cart((WIRE, CHROME, 0, 0, Mat("plastic", "#8a2a22", .4, wear=.3, dirt=.3))[n])
    if n == 1:
        for x, y, w, d, h, c, rz in ((-.08, .02, .16, .24, .40, "#b58f60", 2), (.09, .01, .15, .25, .34, "#c9ab7c", -3)):
            with k.at(x, y, .176, rz=rz):
                q = lambda s, z, e: np.column_stack([rrect(w * s, d * s, .006, 1) + np.array([[.004 * math.sin(j * 2 + z * 40) * e, .004 * math.cos(j * 3) * e] for j in range(8)]), np.full(8, z) + e * .010 * np.sin(np.arange(8) * 2.1)])  # noqa: E731
                k.loft([q(.98, 0, 0), q(1.0, h * .5, .5), q(1.0, h, 1), q(.96, h, 1), q(.95, h - .10, 0)], Mat("cardboard", c, .85, wear=.1, dirt=.15), sharp=30)
        G = Mat("plastic", "#4f7a34", .6, wear=0, dirt=.1)
        for j in range(5):
            k.tube(spline([(-.08 + j * .012, .02, .50), (-.10 + j * .02, .01, .66), (-.13 + j * .035, -.01, .76 + .02 * (j % 2))], 3), (.010, .008, .008, .007, .007, .006, .004)[:7], G.but(tint=G.tint * k.u(.8, 1.3)), 5)
        k.lathe([(0, 0), (.032, 0), (.034, .15), (.014, .20), (.014, .23), (0, .23)], Mat("plastic", "#d9dde0", .2), 12, c=(.09, -.05, .46)), k.pillow((.09, .07, .53), (.12, .10, .10), Mat("paper", "#c9a06a", .8), .03, (3, 3, 2), puff=.01)
    elif n == 4:
        k.pillow((0, .02, .27), (.33, .27, .18), Mat("plastic", "#e3dcc6", .6, wear=0, dirt=.2), .05, (6, 5, 3), puff=.012, noise=.008)
        k.box((0, -.117, .27), (.16, .006, .09), Mat("paper", "#b8342a", .6), .002)
        k.pillow((-.06, .02, .42), (.20, .24, .16), Mat("film", "#d9797a", .35, wear=0, dirt=.05), .05, (5, 5, 3), puff=.015, noise=.012)
        for s in (-1, 1):
            k.tube(spline([(-.06 + s * .05, .02, .49), (-.06 + s * .03, .02, .58), (-.06, .02, .60)], 4), .006, Mat("film", "#d9797a", .35), 5, flat=.4)
        for j in range(6):                       # leeks
            a = -.05 + j * .02
            Q = spline([(.09 + a * .3, .03 + a, .36), (.11 + a * .4, .01 + a, .62), (.14 + a * .8, -.02 + a * 1.4, .84 + .03 * (j % 3))], 4)
            k.tube(Q[:5], .013, Mat("plastic", "#e3e6d0", .5, wear=0), 7), k.tube(Q[4:], np.linspace(.0135, .020, len(Q) - 4), Mat("plastic", "#4a7a3a", .55, wear=0).but(tint=lin("#4a7a3a") * k.u(.8, 1.25)), 6, flat=.45)
