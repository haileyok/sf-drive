"""Over the shop doors: awnings with frames and sagging canvas, hanging signs on brackets, lit boxes, letters that stand off the wall, clocks, neon."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, rrect, spline, vnoise
from itemparts import screw

IRON = Mat("paint", "#1d1e1f", .45, .3, wear=.5, dirt=.5)
GALV = Mat("galv", "#a2a5a3", .45, wear=.25, dirt=.4)
CHAIN = Mat("steel", "#77797a", .4, wear=.2, dirt=.5)


def plate(k, w, h, m, t=.008, x=0, z=0, screws=True):
    """a wall plate with four screws"""
    with k.at(x, 0, z, rx=90):
        k.prism(rrect(w, h, min(w, h) * .12, 2), 0, t, m, .0015)
    if screws:
        for sx in (-1, 1):
            for sz in (-1, 1):
                screw(k, (x + sx * w * .36, -t, z + sz * h * .39), (0, -1, 0), .006)


def chain(k, a, b, m=CHAIN, r=.0022, pitch=.026):
    """links from a to b"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    if k.lod:
        return k.tube([a, b], r * 1.5, m, 4)
    n = max(1, int(L / pitch))
    d = (b - a) / L
    s = np.cross(d, (.3, .9, .1))
    s /= np.linalg.norm(s)
    t = np.cross(d, s)
    for i in range(n):
        c, e = a + (b - a) * (i + .5) / n, s if i % 2 else t
        q = np.linspace(0, TAU, 8, endpoint=False)
        k.tube(c + np.outer(np.cos(q), d) * pitch * .66 + np.outer(np.sin(q), e) * pitch * .3, r, m, 4, closed=True)


# ------------------------------------------------------------------ awnings
def canvas(k, W, fn, cols, stripe, nv, ribs, sag, thick=.003):
    """a roof of cloth: fn(v) -> (y, z) from the wall (v = 0) to the front; it hangs between the ribs. cols alternate every `stripe` metres"""
    n = max(1, round(W / stripe)) if len(cols) > 1 else 1
    for i in range(n):
        m = Mat("canvas", cols[i % len(cols)], .85, wear=0, dirt=.55, var=.05, fade=.35, dust=.35, scale=1.6)

        def f(u, v, i=i):
            x = (i + u) / n
            y, z = fn(v)
            t = (x * ribs) % 1
            q = np.sin(v * math.pi) ** .7
            return np.column_stack([(x - .5) * W, y, z - sag * 4 * t * (1 - t) * q + (vnoise(np.column_stack([x * W, v, 0 * v]), .3, k.n) - .5) * .012 * q])
        k.grid(f, 2 if n > 1 else ribs * 5, nv, m, thick=thick)


def valance(k, W, y, z, h, cols, stripe, text=None, tint="#f4f1e6", wave="round"):
    """the strip that hangs at the front, with a cut edge and printing"""
    n = max(1, round(W / stripe))
    for i in range(n):
        m = Mat("canvas", cols[i % len(cols)], .85, wear=0, dirt=.6, var=.05, fade=.3, dust=0, scale=1.6)

        def f(u, v, i=i):
            x = (i + u) / n
            cut = {"round": np.sin(u * math.pi) ** .6, "straight": 0 * u + 1, "point": 1 - np.abs(u - .5) * 2, "key": (np.abs(u - .5) < .3) * 1.0}[wave]
            return np.column_stack([(x - .5) * W, y - .004 + .010 * np.sin(x * W * 7 + k.n) * v ** 1.5, z - v * h * (.74 + .26 * cut)])
        k.grid(f, 4 if wave in ("round", "point") else 2 if wave == "straight" else 6, 2, m, thick=.003)
    if isinstance(text, str):       # painted on the cloth
        with k.at(0, y - .012, z - h * .40, rx=90):
            k.letters(text, ["BarlowCondensed-Bold", "Oswald", "DMSerifDisplay", "Limelight"][k.n % 4], .085, .0012, Mat("canvas", tint, .85, wear=0, dirt=.4, fade=.2), width=W * .9)
    elif text is not None:
        w = min(W * .94, 2.35)
        k.decal(f"aw_{text}", (0, y - .010, z - h * .40), (0, -1, 0), w=w, h=w * 190 / 2400 * (1.0 if w > 1.9 else 1.2), flat=True, nu=6, tint=tint, off=.008, rough=.85, dirt=.4)


AW = {"shop_awning": 6}


# kinds of shops: 0 goods, 1 clothes, 2 cafe, 3 restaurant, 4 laundry, 5 barber, 6 gallery, 7 corner store, 8 bar, 9 records and books, 10 empty
@kind("awning_slope", 28, AW, "awning", mount=(2.75, 3.1), scale=(1, 1), budget=7000,
      fits={1: (3, True), 2: (1, True), 3: (7,), 5: (0, True), 7: (9, True), 15: (2,), 16: (4,), 17: (5,), 18: (7, 8), 19: (3,), 20: (9,), 21: (6,), 22: (0, 1), 23: (3,), 24: (2,), 25: (0,), 26: (7,), 27: (4,)})
def awning_slope(k):
    """a sloping awning on a fixed frame. Origin = its upper edge on the wall; 2 to 4 m wide, 1.1 m deep"""
    W, D, H, cols, st, tx, wave = k.each([(2.4, 1.1, .78, ["#1f3f34", "#e9e3d2"], .2, None, "round"), (3.0, 1.15, .8, ["#7d211f"], .25, 3, "straight"), (2.0, .95, .7, ["#1f3350"], .25, 7, "round"), (3.6, 1.2, .85, ["#27292b"], .3, 4, "straight"),
                                         (3.0, 1.1, .75, ["#c8a23c", "#efe8d4"], .25, None, "point"), (2.6, 1.05, .8, ["#3f6b5c"], .26, 2, "key"), (4.0, 1.15, .8, ["#8a3f2c", "#e7dcc6"], .25, None, "straight"), (2.4, 1.0, .7, ["#cbbf9f"], .24, 6, "round"),
                                         (2.0, 1.0, .75, ["#2c5138"], .25, None, "round"), (3.2, 1.15, .8, ["#23355a", "#ece7da"], .2, None, "round"), (2.8, 1.1, .8, ["#1d1e20"], .3, None, "straight"), (2.2, 1.0, .72, ["#6c2430"], .22, None, "point"),
                                         (2.6, 1.05, .78, ["#e0b640", "#f2ecdc"], .22, None, "round"), (3.4, 1.15, .8, ["#a52a24", "#efe9dc"], .2, None, "round"), (3.8, 1.2, .85, ["#2f6a6b"], .28, None, "key"), (3.0, 1.1, .78, ["#3a2a20"], .3, "COFFEE  ·  PASTRIES  ·  TOAST", "straight"),
                                         (3.2, 1.1, .75, ["#2b4f86"], .3, "WASH & FOLD  ·  SAME DAY", "straight"), (2.6, 1.0, .75, ["#b98a86"], .26, "HAIR  ·  NAILS  ·  BROWS", "round"), (3.0, 1.15, .8, ["#5b1d22"], .3, "WINE  ·  BEER  ·  SPIRITS", "straight"),
                                         (3.0, 1.1, .8, ["#b5342a"], .25, "NOODLES  ·  DUMPLINGS  ·  TEA", "straight"), (3.4, 1.1, .78, ["#28433c"], .3, "USED & NEW  ·  WE BUY TOO", "straight"), (2.4, 1.0, .72, ["#d8d2c2"], .3, "FRAMES  ·  PRINTS", "straight"),
                                         (3.0, 1.1, .78, ["#8b5a34"], .25, "SHOES  ·  BAGS  ·  REPAIRS", "straight"), (3.6, 1.15, .8, ["#3f5a2e", "#e9e2cc"], .3, "LUNCH  ·  DINNER  ·  LATE", "straight"), (2.2, .95, .7, ["#d9c7a8"], .3, "COFFEE", "round"),
                                         (2.6, 1.05, .78, ["#4b6d3f"], .25, "PLANTS & FLOWERS", "round"), (3.4, 1.15, .8, ["#d9a92e"], .3, "GROCERIES  ·  ICE  ·  LOTTERY", "straight"), (2.6, 1.0, .75, ["#5f86a5", "#eef0ec"], .26, "DRY CLEANING", "straight")])
    ribs = max(2, round(W / 1.0))
    canvas(k, W, lambda v: (-.015 - D * v, -H * v), cols, st, 7, ribs, .028)
    for s in (-1, 1):  # closed sides
        k.grid(lambda u, v, s=s: np.column_stack([np.full(len(u), s * (W / 2 - .002)) + .008 * np.sin(u * 5) * v, -.02 - (D - .02) * u, -H * u - v * (H * (1 - u)) * .96]), 6, 4, Mat("canvas", cols[0], .85, wear=0, dirt=.6, fade=.3, scale=1.6), thick=.003)
    valance(k, W, -D - .012, -H + .004, .2, cols if tx is None else cols[:1], st, tx, "#f4f1e6" if k.n not in (7, 21, 24, 26) else "#5a2a20" if k.n != 26 else "#1d1d1f", wave)
    r = .011
    for y, z in ((-.02, -.012), (-D, -H - .014), (-.02, -H - .014)):
        k.tube([(-W / 2, y, z), (W / 2, y, z)], r, GALV, 7)
    for i in range(ribs + 1):
        x = (i / ribs - .5) * (W - .03)
        k.tube([(x, -.02, -.014), (x, -D, -H - .016)], r, GALV, 7), k.tube([(x, -.02, -H - .014), (x, -D, -H - .014)], r, GALV, 7)
        if 0 < i < ribs:
            k.tube([(x, -.02, -H - .014), (x, -D * .55, -H * .55 - .014)], r * .8, GALV, 6, detail=True)
        plate(k, .05, .09, GALV, .004, x, -.02), plate(k, .05, .09, GALV, .004, x, -H - .014)
    for i in range(int(W / .16)):  # the cord that laces the canvas to the front bar
        x = (i + .5) * .16 - W / 2
        k.tube([(x, -D + .02, -H + .004), (x + .05, -D + .010, -H - .030), (x + .09, -D + .02, -H + .002)], .002, Mat("canvas", "#d9d3c2", .9, dirt=.5), 3, detail=True)


@kind("awning_dome", 11, AW, "awning", mount=(2.8, 3.1), scale=(1, 1), budget=7000, fits={1: (2, True), 4: (0, True)})
def awning_dome(k):
    """a round-nosed awning over one door or window"""
    W, D, H, col, tx = k.each([(1.5, .95, .8, "#5e1f24", None), (2.2, .9, .75, "#1f4a4a", 0), (1.3, .8, .7, "#22262c", None), (1.8, 1.0, .9, "#a8652c", None), (2.4, .95, .8, "#2c3f2c", 1), (2.0, .95, .8, "#7a2b22", None), (1.6, .9, .75, "#27457a", None),
                            (2.6, 1.0, .85, "#1e1f22", None), (1.8, .9, .75, "#c9b98f", None), (2.2, .95, .8, "#365c45", None), (3.0, 1.0, .85, "#4a3040", None)])
    n = max(3, round(W / .4))
    m = Mat("canvas", col, .8, wear=0, dirt=.55, var=.05, fade=.35, dust=.4, scale=1.6)
    end = min(.42, W * .27) if k.n in (0, 2, 3, 6, 8, 9) else 0.0  # ends rounded like a quarter of an egg

    def arc(v):
        return D * np.sin(v * math.pi / 2), -H * (1 - np.cos(v * math.pi / 2))

    def plan(u, r, out=0.0):
        """a point on the bow seen from above: r = 0 the ridge on the wall, 1 the front bar"""
        if not end:
            return (u - .5) * W, -.012 - r - out, 0 * u + 1
        a_, t = W / 2 - end, u * 3
        x = np.where(t < 1, -a_ - (end * r / D + out) * np.cos(np.clip(t, 0, 1) * math.pi / 2), np.where(t > 2, a_ + (end * r / D + out) * np.sin(np.clip(t - 2, 0, 1) * math.pi / 2), (t - 1.5) * 2 * a_))
        q = np.where(t < 1, np.sin(np.clip(t, 0, 1) * math.pi / 2), np.where(t > 2, np.cos(np.clip(t - 2, 0, 1) * math.pi / 2), 1.0))
        return x, -.012 - (r + out) * q, q

    def f(u, v):
        r, z = arc(v)
        t = (u * n) % 1
        x, y, q = plan(u, r)
        return np.column_stack([x, y, z - .014 * 4 * t * (1 - t) * np.sin(v * math.pi)])
    k.grid(f, 24 if end else n * 4, 9, m, thick=.003)
    if end:  # a skirt along the bow
        k.grid(lambda u, v: np.column_stack([*plan(u, D, .003 + .006 * v * np.sin(u * 40))[:2], -H + .006 - v * .14 * (.82 + .18 * np.abs(np.sin(u * math.pi * 12)) ** .6)]), 72, 2, m, thick=.003)
    else:
        for s in (-1, 1):
            def g(u, v, s=s):
                r, z = arc(u)
                return np.column_stack([np.full(len(u), s * W / 2), -.012 - r, z + (-H - z) * v])
            k.grid(g, 9, 4, m, thick=.003)
        valance(k, W, -D - .016, -H + .004, .2, [col], .24, tx, "#efe6cf", "straight")
    a = np.linspace(.03, .985, 11)
    for i in range(n + 1):  # the bows, 16 mm under the canvas
        r, z = arc(a)
        x, y, _ = plan(np.full(11, .012 + .976 * i / n), r - .016 * np.sin(a * math.pi / 2))
        k.tube(np.column_stack([x, y, z - .018 * np.cos(a * math.pi / 2) - .010]), .008, GALV, 6)
    u = np.linspace(.004, .996, 25 if end else 2)
    k.tube(np.column_stack([*plan(u, np.full(len(u), D - .018))[:2], np.full(len(u), -H - .006)]), .009, GALV, 7)
    k.tube([(-W / 2 + .03, -.02, -H - .006), (W / 2 - .03, -.02, -H - .006)], .010, GALV, 7)


@kind("steel_canopy", 3, AW, "awning", mount=(2.8, 3.1), scale=(1, 1))
def steel_canopy(k):
    """a flat canopy hung from the wall on rods: folded steel, glass, or timber"""
    W, D = k.each([(2.8, 1.0), (2.2, .9), (3.4, 1.1)])
    m = [Mat("paint", "#2b2d2e", .45, .2, wear=.4, dirt=.6, dust=.5), Mat("steel", "#8b8f90", .4, wear=.2, dirt=.5), Mat("rust", "#6b4433", .85, .3, wear=.1, dirt=.4)][k.n]
    for y in (-.03, -D):
        k.box((0, y, 0), (W, .05, .13), m, .003, (6, 1, 1), grain=0)
    for s in (-1, 1):
        k.box((s * (W / 2 - .02), -D / 2, 0), (.04, D - .05, .13), m, .003, (1, 4, 1), grain=1)
    n = round(W / .7)
    for i in range(1, n):
        k.box(((i / n - .5) * W, -D / 2, -.01), (.03, D - .06, .09), m, .002, grain=1)
    if k.n == 0:
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .04), -.03 - v * (D - .05), .035 + .012 * (np.abs((u * W / .08) % 1 - .5) < .25)]), int(W / .02), 1, Mat("galv", "#9da09e", .5, wear=.1, dirt=.7, dust=.7), thick=.002)
    elif k.n == 1:
        k.box((0, -D / 2, .055), (W - .05, D - .05, .012), Mat("ceramic", "#7f938c", .06, wear=0, dirt=.35, dust=.5), .002, (4, 3, 1))
    else:
        for i in range(8):
            k.box((0, -.08 - (D - .13) * i / 7, .03), (W - .09, .1, .022), Mat("wood", k.pick("#9a6f45 #8a6340 #a57a4e"), .7, wear=.2, dirt=.5), .002, grain=0)
    for s in (-1, 1):
        x = s * (W / 2 - .25)
        k.tube([(x, -.02, .62), (x, -D + .1, .07)], .008, m, 7), plate(k, .1, .1, m, .008, x, .62)
        k.lathe(fillet([(0, -.03), (.014, -.03), (.014, .03), (0, .03)], .003), m, 10, c=(x, -D + .1, .08)), k.tube([(x - .02, -.02, .62), (x + .02, -.02, .62)], .006, CHAIN, 6, detail=True)
    k.touch((0, -D, .06), .5, .7, dirt=True)


# ------------------------------------------------------------------ hanging signs
def bracket(k, L, z=0.0, scroll=True, m=IRON, r=.012):
    """an iron arm out of the wall, with a scroll under it"""
    plate(k, .07, .32, m, .008, 0, z - .06)
    k.tube([(0, -.004, z), (0, -L, z)], r, m, 8)
    with k.at(0, -L, z, rx=90):
        k.lathe(fillet([(r, -.006), (r * 1.6, 0), (r * 1.5, .014), (0, .026)], .003), m, 12)
    if scroll:
        a = np.linspace(0, 1, 34)
        R, t = .062 * (1 - .8 * a), math.pi / 2 - a * TAU * 1.4
        k.tube(np.column_stack([0 * a, -.10 - R * np.cos(t), z - .075 + R * np.sin(t)]), .0055, m, 6)
        k.tube(spline([(0, -.006, z - .2), (0, -.09, z - .185), (0, -.2, z - .11), (0, -.36, z - .012)], 6), .0085, m, 7)
    else:
        k.tube([(0, -.006, z - .2), (0, -L * .62, z - .006)], .008, m, 7)


def hang(k, L, z, drop, half, m=CHAIN):
    """two chains from the arm down to the sign, `half` from its middle each -> the middle's y"""
    c = -L * .56
    q = np.linspace(0, TAU, 9, endpoint=False)
    for s in (-1, 1):
        k.tube(np.column_stack([.017 * np.cos(q), 0 * q + c + s * half, z - .004 + .017 * np.sin(q)]), .003, m, 5, closed=True, detail=True)
        chain(k, (0, c + s * half, z - .02), (0, c + s * half, z - drop + .012), m)
        k.lathe([(.006, 0), (.006, .016), (0, .018)], m, 8, c=(0, c + s * half, z - drop - .004), detail=True)
    return c


def both(k, fn):
    """draw on both faces of a sign that stands square to the wall"""
    for a in (90, -90):
        with k.at(rz=a):
            fn(a)


SIDE = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # an outline (x, y) stands up square to the wall: x -> y, y -> z
BL = {"shop_blade": 6}


@kind("blade_round", 6, BL, "sign", mount=(3.0, 3.5), scale=(1, 1), fits={0: (2,), 1: (), 2: (3,), 3: (8,), 4: (0,), 5: (8,)})
def blade_round(k):
    """a round or oval board on an iron bracket"""
    i, R, ry, L, wood = k.each([(0, .33, 1, .82, True), (2, .30, 1.12, .78, False), (4, .34, .85, .88, True), (8, .34, 1, .86, False), (7, .36, .85, .9, False), (9, .31, 1, .8, True)])
    drop = .1 + k.u(0, .04)
    q = .5
    c = hang(k, L, 0, drop + R * ry * (1 - math.sqrt(1 - q * q)), R * q)
    bracket(k, L)
    col = ["#c9a24a", "#e9e2cf", "#2b2f33", "#c9a24a", "#22262a", "#efe4c6"][k.n]
    fr = Mat("wood_paint", col, .5, wear=.6, dirt=.4) if wood else Mat("paint", col, .35, .4, wear=.4, dirt=.4)
    with k.at(0, c, -drop - R * ry, ry=k.u(-1.5, 1.5)):
        n = 44 if k.lod == 0 else 20
        with k.frame(SIDE):
            k.prism(circle(R, n, ry=R * ry)[:, :2], -.011, .011, Mat("wood_paint" if wood else "paint", "#8a8374", .6, wear=.3, dirt=.4), .002)
            for s in (-1, 1):
                k.tube(np.column_stack([circle(R - .006, n, ry=R * ry - .006)[:, :2], np.full(n, s * .012)]), .011, fr, 6, closed=True, up=(0, 0, 1))
        both(k, lambda a: k.decal(f"blade_{i}", (0, -.0112, 0), (0, -1, 0), w=2 * R * .99, h=2 * R * ry * .99, rough=.5, wear=.3, dirt=.35))


@kind("blade_board", 6, BL, "sign", mount=(3.0, 3.5), scale=(1, 1), fits={0: (5,), 1: (0,), 2: (9,), 3: (3,), 4: (2,), 5: ()})
def blade_board(k):
    """a shaped wooden board on chains: arched, shield, plain, notched"""
    i, w, h, L, shape = k.each([(1, .56, .56, .8, "arch"), (3, .5, .5, .75, "plain"), (5, .54, .54, .8, "shield"), (6, .5, .5, .72, "notch"), (0, .5, .5, .75, "arch"), (2, .52, .52, .78, "plain")])
    drop, a, b, c_ = .11, w / 2, h / 2, .05
    pts = {"plain": rrect(w, h, .012, 2), "notch": np.array([(a, -b + c_), (a, b - c_), (a - c_, b - c_), (a - c_, b), (-a + c_, b), (-a + c_, b - c_), (-a, b - c_), (-a, -b + c_), (-a + c_, -b + c_), (-a + c_, -b), (a - c_, -b), (a - c_, -b + c_)]),
           "arch": np.array([(a, -b), (a, b * .55)] + [(a * math.cos(t), b * .55 + b * .45 * math.sin(t)) for t in np.linspace(.25, math.pi - .25, 14)] + [(-a, b * .55), (-a, -b)]),
           "shield": np.array([(a, -b * .3), (a, b * .8), (a * .5, b * .86), (0, b), (-a * .5, b * .86), (-a, b * .8), (-a, -b * .3), (-a * .72, -b * .72), (0, -b), (a * .72, -b * .72)])}[shape]
    at = {"arch": .62, "shield": .8, "plain": .8, "notch": .7}[shape]
    top = {"arch": .55 + .45 * math.sqrt(1 - .62 ** 2), "shield": .82, "plain": 1, "notch": 1}[shape]
    bracket(k, L, scroll=k.n % 2 == 0)
    c = hang(k, L, 0, drop + b * (1 - top), a * at)
    ed = Mat("wood_paint", ["#8d2a22", "#0f1114", "#c9a24a", "#1a1a1a", "#d8c48e", "#c3b486"][k.n], .55, wear=.7, dirt=.4)
    with k.at(0, c, -drop - b, ry=k.u(-2, 2), rx=k.u(-1, 1)):
        with k.frame(SIDE):
            k.prism(pts, -.014, .014, ed, .003)
            if shape != "notch":
                for s in (-1, 1):  # a bead round the rim
                    k.tube(np.column_stack([pts * .965, np.full(len(pts), s * .0145)]), .006, ed, 5, closed=True, up=(0, 0, 1))
        both(k, lambda q: k.decal(f"blade_{i}", (0, -.0143, 0), (0, -1, 0), w=w * .93, h=h * .93, rough=.55, wear=.35, dirt=.4))


@kind("blade_box", 16, BL, "sign", mount=(3.6, 4.4), scale=(1, 1), lit=True,
      fits={0: (9,), 1: (1,), 2: (2,), 3: (), 4: (7,), 5: (9,), 6: (3,), 7: (8,), 8: (4,), 9: (5,), 10: (6,), 11: (7,), 12: (3,), 13: (0,), 14: (9,), 15: (8,)})
def blade_box(k):
    """a tall sheet-metal box on the wall with letters under each other, some with bulbs"""
    t, col, fg, w = k.each([("BOOKS", "#7a1f22", "#f3e6c4", .5), ("SHOES", "#1f4b52", "#f4efdf", .46), ("CAFE", "#1a1c20", "#f0b23c", .5), ("HOTEL", "#8f2a1f", "#f7ead0", .56), ("DELI", "#2c4a2f", "#f1e2b8", .48), ("PIANOS", "#20345c", "#efe3c2", .5), ("TACOS", "#d9812a", "#fbf1da", .5), ("WINE", "#3d1a2c", "#e9d9b0", .46), ("WASH", "#2f6fa0", "#f3f3ec", .5), ("HAIR", "#c9c3b4", "#1e1f22", .44),
                              ("ART", "#1b1b1d", "#f3f1ea", .42), ("MARKET", "#a62a22", "#f6ecd2", .54), ("PIZZA", "#1f5a3a", "#f3e2b8", .5), ("KEYS", "#e2b93a", "#1a1a1a", .46), ("VINYL", "#4a2a63", "#f2d45e", .48), ("BAR", "#17181b", "#ff9a5a", .46)])
    s, d = .30 if len(t) < 6 else .26, .15
    H = len(t) * s * 1.18 + .24
    m = Mat("paint", col, .4, .1, wear=.45, dirt=.55, fade=.25)
    f = "Anton" if k.n % 3 else "AlfaSlabOne"
    for z in (-H * .36, H * .36):
        k.box((0, -.07, z), (.05, .13, .05), IRON, .003), plate(k, .12, .16, IRON, .008, 0, z)
    with k.at(0, -.12 - w / 2, 0):
        top = np.array([(w / 2, -H / 2 + .05), (w / 2, H / 2 - .1), (w * .3, H / 2), (-w * .3, H / 2), (-w / 2, H / 2 - .1), (-w / 2, -H / 2 + .05), (-w * .3, -H / 2), (w * .3, -H / 2)]) if k.n % 2 == 0 else rrect(w, H, .05, 3)
        with k.frame(SIDE):
            k.prism(top, -d / 2, d / 2, m, .004)
            for q in (-1, 1):
                k.tube(np.column_stack([top * [.92, .975], np.full(len(top), q * (d / 2 + .002))]), .008, Mat("paint", fg, .4, wear=.4, dirt=.4), 5, closed=True, up=(0, 0, 1))
        lt = Mat("paint", fg, .4, wear=.4, dirt=.35)
        bulb = Mat("ceramic", "#ffe2b0", .12, wear=0, dirt=.1, glow=True)

        def side(a):
            for j, ch in enumerate(t):
                z = H / 2 - .12 - s * 1.18 * (j + .5)
                with k.at(0, -d / 2, z, rx=90):
                    k.letters(ch, f, s, .02, lt, width=w * .7)
                    if k.n in (2, 3, 7, 12, 15):  # a tube down the middle of each letter
                        k.letters(ch, f, s * .8, .004, bulb, z=.02, width=w * .48, detail=True)
            if k.n in (0, 4, 5, 6, 11):
                for q in range(int(H / .14)):
                    for x in (-1, 1):
                        with k.at(x * w * .41, -d / 2, -H / 2 + .12 + q * .14, rx=90):
                            k.lathe([(.012, 0), (.012, .008), (0, .008)], IRON, 8, detail=True), k.lathe([(0, .006), (.012, .008), (.0165, .02), (.012, .03), (0, .036)], bulb, 8)
        both(k, side)
    k.tube(spline([(.0, -.13, -H * .3), (.03, -.07, -H * .33), (.02, -.012, -H * .42)], 5), .007, Mat("rubber", "#161616", .7), 6, detail=True)


@kind("shop_letters", 18, {"shop_fascia": 6}, "sign", mount=(3.0, 3.6), scale=(1, 1), budget=8000,
      fits={0: (2,), 1: (0,), 2: (0,), 3: (9,), 4: (4,), 5: (6,), 6: (3,), 7: (2,), 8: (9,), 9: (4,), 10: (5,), 11: (6,), 12: (7,), 13: (8,), 14: (1,), 15: (0,), 16: (3,), 17: (1,)})
def shop_letters(k):
    """separate letters on rails, 34 mm deep; 1.6 to 3.2 m long"""
    t, f, s, col, met = k.each([("BAKERY", "AlfaSlabOne", .34, "#c9a24a", 1), ("Hardware", "Lobster", .4, "#a8281e", 0), ("FLORIST", "Limelight", .32, "#2f5a44", 0), ("BOOKS & PAPER", "DMSerifDisplay", .28, "#1c1d1f", 0), ("Laundry", "Pacifico", .36, "#2c5c8a", 0), ("PHOTO", "Righteous", .36, "#d9d9d4", 1), ("SEAFOOD", "BebasNeue", .4, "#1f4f6b", 0), ("Coffee", "Lobster", .4, "#3b2417", 0), ("RECORDS", "Righteous", .34, "#c8452c", 0), ("CLEANERS", "Oswald", .34, "#2b4f86", 0), ("BARBER", "Rye", .32, "#1c1d1f", 0),
                                ("gallery", "Syne", .34, "#1c1d1f", 0), ("MARKET", "ArchivoBlack", .34, "#a62a22", 0), ("Saloon", "Rye", .36, "#c9a24a", 1), ("SHOES", "BebasNeue", .42, "#d9d9d4", 1), ("Toys", "Shrikhand", .42, "#e0a02a", 0),
                                ("KITCHEN", "Limelight", .34, "#7a1f22", 0), ("Vintage", "Pacifico", .38, "#5b3a63", 0)])
    m = Mat("steel", col, .3, wear=.15, dirt=.35) if met else Mat("paint", col, .4, wear=.35, dirt=.45, fade=.2)
    W = min(3.2, len(t) * s * .78)
    with k.at(0, -.02, 0, rx=90):
        k.letters(t, f, s, .034, m, width=W)
    for z in (-s * .2, s * .2):
        k.box((0, -.010, z), (W * .97, .016, .02), Mat("galv", "#8c8f8d", .5, wear=.2, dirt=.6), .001, grain=0)


@kind("street_clock", 3, BL | {"wall_shop": 1}, "sign", mount=(3.2, 3.8), scale=(1, 1), lit=True)
def street_clock(k):
    """two faces on a bracket"""
    R, col = k.each([(.27, "#1c2a24"), (.31, "#26221e"), (.24, "#5a1f1f")])
    m = Mat("paint", col, .35, .3, wear=.5, dirt=.45)
    L = .2 + R
    bracket(k, L, R * .2, scroll=k.n != 2, m=m, r=.016)
    with k.at(0, -L - .04, 0):
        with k.at(ry=90):
            k.lathe(fillet([(R * .9, -.075), (R, -.08), (R + .022, -.06), (R + .022, .06), (R, .08), (R * .9, .075)], .008), m, 40)
        if k.n < 2:
            k.lathe(fillet([(.06, R), (.05, R + .02), (.012, R + .05), (.02, R + .09), (0, R + .1)], .006), m, 14)

        def face(a):
            c = circle(1, 40)[:, :2]
            T = np.array([(j, (j + 1) % 40, 40) for j in range(40)])
            uv = np.vstack([c, (0, 0)])[T].reshape(-1, 2) * .5 + .5
            with k.at(0, -.074, 0, rx=90):
                k.add(np.column_stack([np.vstack([c, (0, 0)]) * R * .905, np.zeros(41)]), T, Mat(label=f"clock_{k.n % 2}", rough=.25, wear=0, dirt=.15, glow=True), uv, solid=False)
            for ang, l, w in ((k.n * 77 + 305, .5, .02), (k.n * 134 + 40, .76, .013)):
                q = math.radians(ang)
                k.beam((-math.sin(q) * R * .14, -.076, -math.cos(q) * R * .14), (math.sin(q) * R * l, -.076, math.cos(q) * R * l), w, .003, Mat("paint", "#17181a", .5), (0, 1, 0), .0005)
            with k.at(0, -.076, 0, rx=90):
                k.lathe([(.013, 0), (.013, .005), (0, .006)], Mat("paint", "#17181a", .5), 12)
        both(k, face)


NEON = {"cup": [[(-.16, .02), (-.13, -.14), (-.06, -.19), (.06, -.19), (.13, -.14), (.16, .02), (-.16, .02)], [(.15, -.01), (.23, -.02), (.22, -.10), (.13, -.12)], [(-.06, .07), (-.09, .13), (-.04, .18), (-.07, .24)], [(.05, .07), (.02, .13), (.07, .18), (.04, .24)]],
        "glass": [[(-.18, .2), (0, 0), (.18, .2), (-.18, .2)], [(0, 0), (0, -.2)], [(-.09, -.2), (.09, -.2)], [(.05, .13), (.2, .3)]],
        "arrow": [[(-.28, .06), (.08, .06), (.08, .16), (.3, 0), (.08, -.16), (.08, -.06), (-.28, -.06), (-.28, .06)]],
        "fish": [[(-.26, 0), (-.14, .11), (.02, .12), (.14, .04), (.27, .13), (.23, 0), (.27, -.13), (.14, -.04), (.02, -.12), (-.14, -.11), (-.26, 0)], [(-.16, .05), (-.13, .02)], [(-.05, .08), (-.01, 0), (-.05, -.08)]],
        "bowl": [[(-.24, .03), (-.18, -.12), (-.08, -.18), (.08, -.18), (.18, -.12), (.24, .03), (-.24, .03)], [(-.12, .05), (-.15, .13), (-.09, .18)], [(0, .05), (-.03, .13), (.03, .18)], [(.05, .05), (.26, .27)], [(.09, .05), (.3, .24)]]}


@kind("neon_shape", 5, {"shop_window": 4, "wall_shop": 2}, "sign", mount=(1.7, 2.2), scale=(1, 1), lit=True, fits={0: (2,), 1: (8,), 3: (3,), 4: (3,)})
def neon_shape(k):
    """bent glass tubes on a board, with the transformer's leads"""
    nm = k.each(["cup", "glass", "arrow", "fish", "bowl"])
    cols = {"cup": ["#ff9a4a", "#ffd9a0"], "glass": ["#ff4f8a", "#6fe0ff"], "arrow": ["#ff5a3a", "#ffd45a"], "fish": ["#58c8ff", "#ff8a5a"], "bowl": ["#ff5a4a", "#ffe08a"]}[nm]
    if k.n in (0, 3):
        with k.at(rx=90):
            k.prism(rrect(.74, .6, .03, 3), .0, .008, Mat("plastic", "#101113", .15, wear=.1, dirt=.3), .001)
    else:
        for z in (-.16, .14):
            k.box((0, -.006, z), (.62, .01, .02), IRON, .001)
    for i, p in enumerate(NEON[nm]):
        P = np.array([(x, 0, z) for x, z in p], float)
        shut = len(P) > 2 and np.allclose(P[0], P[-1])
        Q = fillet(P[:-1] if shut else P, .02, 3, closed=shut)
        k.tube(Q + [0, -.04, 0], .0062, Mat("ceramic", cols[1 if i else 0], .08, wear=0, dirt=0, var=0, glow=True), 6, closed=shut, simplify=False)
        for q in (Q[0], Q[len(Q) // 2]):
            k.tube([q + [0, -.004, 0], q + [0, -.036, 0]], .004, Mat("ceramic", "#d9dcdc", .1), 5, detail=True)
    wire = Mat("rubber", "#111111", .6)
    k.box((.22, -.03, -.26), (.12, .05, .05), Mat("plastic", "#19191b", .5, dirt=.5), .004), k.tube(spline([(.16, -.03, -.26), (.05, -.03, -.24), (-.02, -.02, -.19)], 6), .003, wire, 5, detail=True)
    k.tube(spline([(.28, -.03, -.27), (.33, -.02, -.36), (.31, -.01, -.52)], 6), .0035, wire, 5)


@kind("green_cross", 2, BL, "sign", mount=(3.0, 3.6), scale=(1, 1), lit=True)
def green_cross(k):
    s = k.each([.6, .5])
    a = s / 6
    P = np.array([(a, a), (3 * a, a), (3 * a, -a), (a, -a), (a, -3 * a), (-a, -3 * a), (-a, -a), (-3 * a, -a), (-3 * a, a), (-a, a), (-a, 3 * a), (a, 3 * a)])[::-1]
    m = Mat("paint", ["#d8dad6", "#23282a"][k.n], .4, .2, wear=.3, dirt=.5)
    for z in (-a * .5, a * .5):
        k.box((0, -.08, z), (.03, .15, .03), IRON, .002)
    plate(k, .1, .22, IRON)
    with k.at(0, -.14 - s / 2, 0):
        with k.frame(SIDE):
            k.prism(P * 1.04, -.06, .06, m, .004)
            for d in (-1, 1):
                for f in (.92, .66, .4):
                    k.tube(np.column_stack([P * f, np.full(12, d * .066)]), .008, Mat("ceramic", "#3df08a", .1, wear=0, dirt=0, var=0, glow=True), 6, closed=True, up=(0, 0, 1), simplify=False)


@kind("pole_banner", 6, {"lamp_post": 5}, "sign", mount=(3.6, 4.2), scale=(1, 1))
def pole_banner(k):
    """a street banner between two arms; the origin is on the face of the post, the cloth stands square to it"""
    bg, a, b, c = k.each([("#1f4f6b", "FOG", "CITY", "#f1c04a"), ("#c8452c", "WINTER", "LIGHTS", "#fbeed2"), ("#2f5a3f", "FARM", "MARKET", "#f1e3b0"), ("#4a2f5f", "JAZZ", "ON 9TH", "#f4b8a0"), ("#e0a93c", "SLOW", "STREET", "#1c2f40"), ("#e9e4d6", "PLAY", "SAFE", "#a8281e")])
    W, H, sd = .58, 1.45, k.seed % 99
    for z in (H / 2 + .02, -H / 2 - .02):
        k.tube([(0, 0, z), (0, -W - .1, z)], .011, GALV, 8), k.lathe(fillet([(0, -.018), (.017, -.012), (.018, .008), (0, .02)], .004), GALV, 10, c=(0, -W - .1, z)), k.box((0, -.012, z), (.07, .024, .08), GALV, .003)
    cl = Mat("canvas", bg, .7, wear=0, dirt=.4, fade=.35, scale=1.4)
    ink = Mat("canvas", c, .7, wear=0, dirt=.3, fade=.2)

    def bend(P):
        u, v = (-P[:, 1] - .06) / W, np.clip(P[:, 2] / H + .5, 0, 1)
        s = np.sin(v * math.pi)
        Q = P.copy()
        Q[:, 0] += .035 * s * np.sin(u * 3 + sd) + .012 * np.sin(v * 9 + u * 4 + sd) * s
        return Q
    with k.warp(bend):
        k.grid(lambda u, v: np.column_stack([0 * u, -.06 - u * W, (v - .5) * H]), 8, 16, cl, thick=.003)
        for q in (90, -90):
            with k.at(0, -.06 - W / 2, 0, rz=q):
                for tx, z in ((a, -.33), (b, -.53)):
                    with k.at(0, -.0022, z, rx=90):
                        k.letters(tx, "BebasNeue", .15, .0012, ink, width=W * .82)
                with k.at(0, -.0022, .22, rx=90):
                    for j in range(4):
                        k.prism(circle(.21 - j * .05, 28)[:, :2], .0018 * j, .0018 * j + .0018, ink if j % 2 == 0 else cl, 0)
