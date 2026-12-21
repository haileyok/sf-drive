"""Those who sell on the pavement: carts with food, and tables. The seller stands behind (+y), whoever buys before it (-y). Every name is invented."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, kind, lin, rrect, spline, vnoise
from itemparts import book, bulge
from recipes_goods import words
from recipes_panes import skirt
from recipes_trade import fruit
from recipes_walk import BLACK, art, feet, fold_table, gridwall, price, tee
from recipes_works import CHROME, STEEL

INOX, FOIL = Mat("steel", "#c6c9ca", .32, wear=.15, dirt=.35), Mat("steel", "#d6d8da", .22, wear=0, dirt=.05)
RED, WOOD = "#c23a2c", Mat("wood", "#a9834f", .8, wear=.4, dirt=.4)
RUBBER = Mat("rubber", "#1f2022", .85, wear=0, dirt=.5)


def parasol(k, x, y, z, R, cols, n=8, flap=.13, lean=0.0, drop=.34):
    k.tube([(x, y, .02), (x, y, z - .03)], .019, Mat("steel", "#dcdcd8", .4, wear=.3, dirt=.3), 9)
    with k.at(x, y, z, rx=lean):
        def top(u, v):
            q = u * n % 1
            r = R * v * (1 - (1 - math.cos(math.pi / n) / np.cos((q - .5) * TAU / n)) * v)
            return np.column_stack([r * np.cos(u * TAU), r * np.sin(u * TAU), -drop * v ** 1.12 - .20 * q * (1 - q) * v ** 1.5 * (1 - .3 * v)])

        def edge(u, v):
            P = top(u, 0 * u + 1)
            return P - np.column_stack([P[:, 0] * .05 * v, P[:, 1] * .05 * v, v * flap * (1 + .10 * np.sin(u * TAU * n * 3))])
        for i in range(n):                                                                 # a cloth for each rib, so that the colours end at the seams
            m = Mat("canvas", cols[i % len(cols)], .9, wear=0, dirt=.3, cut=True)
            k.grid(lambda u, v, i=i: top((i + .001 + .998 * u) / n, v), 4, 5, m), k.grid(lambda u, v, i=i: edge((i + .001 + .998 * u) / n, v), 6, 1, m)
            a = i / n * TAU
            k.tube([(.02 * math.cos(a), .02 * math.sin(a), -.02), (R * .98 * math.cos(a), R * .98 * math.sin(a), -drop - .012)], .004, CHROME, 4, detail=True)
        k.lathe([(0, .05), (.02, .04), (.024, 0), (0, 0)], CHROME, 10)


def hoop(k, P, m, seg, **kw):
    """a profile that closes on itself: tyres, rims, shades"""
    k.lathe([*P, P[0]], m, seg, **kw)


def warped(k, what, fn, *a, **kw):
    with k.warp(fn):
        getattr(k, what)(*a, **kw)


def glaze(c, rough=.06, **kw):
    """glass that one doesn't look through: beads, balls, bottles"""
    return Mat("ceramic", c, rough, **{"wear": 0, "dirt": .04, **kw})


def lamp_(c="#ffe6bc"):
    return Mat("ceramic", c, .3, wear=0, dirt=0, glow=True)


def spoked(k, x, y, r, m, w=.03, n=12):
    """a tall wheel of a cart, its axle along y"""
    with k.at(x, y, r, rx=90):
        hoop(k, [(r - .03, -w / 2), (r - .004, -w / 2), (r, 0), (r - .004, w / 2), (r - .03, w / 2)], RUBBER, 30)
        hoop(k, [(r - .045, -w * .4), (r - .028, -w * .4), (r - .028, w * .4), (r - .045, w * .4)], m, 30)
        k.lathe([(0, -.04), (.03, -.04), (.03, .04), (0, .04)], m, 12)
        for i in range(n):
            a = i / n * TAU
            k.tube([(.02 * math.cos(a), .02 * math.sin(a), 0), ((r - .035) * math.cos(a), (r - .035) * math.sin(a), 0)], .006, m, 5)


def small_wheel(k, x, y, r=.10, w=.045):
    with k.at(x, y, r, rx=90):
        k.lathe([(0, -w / 2), (r * .55, -w / 2), (r * .6, -w * .3), (r * .62, -w / 2), (r, -w / 2 + .006), (r, w / 2 - .006), (r * .62, w / 2), (0, w / 2)], RUBBER, 18)
        k.lathe([(0, w / 2 + .001), (r * .5, w / 2 + .001), (r * .5, w / 2 - .004)], CHROME, 14)


def sausage(k, p, L, r, m, rz=0, bend=.012, bacon=None):
    x = np.linspace(-.5, .5, 7) * L
    with k.at(*p, rz=rz):
        k.tube(np.column_stack([x, bend * np.cos(x / L * math.pi), 0 * x]), np.array([.35, .9, 1, 1, 1, .9, .35]) * r, m, 8 if not k.lod else 5)
        if bacon and not k.lod:                                                            # a strip wound round it
            t = np.linspace(0, 1, 15)
            a = t * TAU * 2.6
            P = np.column_stack([(t - .5) * L * .8, bend + r * 1.12 * np.cos(a), r * 1.12 * np.sin(a)])
            k.tube(P, .0056, bacon, 3)


def strewn(k, m, cols, n, W, D, z, r, seed=0, flat=.5):
    """chopped things on a tray"""
    g = np.random.default_rng((k.seed, seed))
    n = n if not k.lod else n // 5
    s = r * g.uniform(.6, 1.3, n) * (1 if not k.lod else 1.9)
    e = np.sqrt(g.random(n))
    a = g.uniform(0, TAU, n)
    P = np.column_stack([np.cos(a) * e * W / 2, np.sin(a) * e * D / 2, z + (1 - e) * r * 4 * g.random(n)])
    q = g.normal(0, 1, (n, 3)) * [1, 1, flat]
    q /= np.linalg.norm(q, axis=1)[:, None]
    p = np.cross(q, [.3, .2, 1])
    p /= np.linalg.norm(p, axis=1)[:, None]
    V = np.stack([P - q * s[:, None], P + p * s[:, None] * .7, P + q * s[:, None], P - p * s[:, None] * .7, P + [0, 0, 1] * s[:, None] * .6], 1)
    F = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    C = np.array([lin(c) for c in cols])[g.integers(0, len(cols), n)] * g.uniform(.7, 1.15, (n, 1))
    k.add(V.reshape(-1, 3), (F[None] + (np.arange(n) * 5)[:, None, None]).reshape(-1, 3), m, tint=np.repeat(C, 5, 0), sharp=50, solid=False)


FOOD = Mat("plastic", "#ffffff", .5, wear=0, dirt=.1)


def squeeze(k, x, y, z, c, h=.17):
    m = Mat("plastic", c, .4, wear=.1, dirt=.2)
    k.lathe([(0, 0), (.030, 0), (.031, h * .68), (.024, h * .76), (.006, h), (0, h)], m, 12, c=(x, y, z))


@kind("hotdog_cart", 4, {}, "food", scale=(1, 1), budget=8300, coarse=1500, lit=True)
def hotdog_cart(k):
    """sausages wrapped in bacon on a sheet of foil over a flame, onions and peppers beside them: a cart of bent steel, a shopping cart that somebody has rebuilt, one with a parasol, one with a lamp for the night"""
    n = k.n
    W, D, H = k.each([(1.15, .62, .90), (.86, .54, .96), (1.25, .64, .92), (1.05, .60, .90)])
    if n == 1:                                                                             # on a shopping cart
        wire = Mat("steel", "#a9adb0", .35, wear=.3, dirt=.5)
        for i in range(9):
            x = (i / 8 - .5) * (W - .06)
            k.tube([(x, -D / 2 + .03, H - .06), (x, -D / 2 + .07, H - .50), (x, D / 2 - .07, H - .50), (x, D / 2 - .03, H - .06)], .0035, wire, 5)
        for i in range(6):
            z, e = H - .06 - i * .088, .03 + .008 * i
            k.tube([(s * (W / 2 - .03), t * (D / 2 - e), z) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))], .0035 if i else .007, wire, 5, closed=True)
        for s in (-1, 1):
            k.tube(spline([(-W / 2 + .06, s * (D / 2 - .10), H - .5), (-W / 2 + .1, s * (D / 2 - .09), .30), (-W / 2 + .06, s * (D / 2 - .08), .14)], 4), .011, wire, 8)
            k.tube([(-W / 2 + .08, s * (D / 2 - .09), .20), (W / 2 - .06, s * (D / 2 - .10), .22), (W / 2 - .06, s * (D / 2 - .10), H - .5)], .011, wire, 8)
        k.tube([(W / 2 + .10, -D / 2 + .06, H + .06), (W / 2 + .10, D / 2 - .06, H + .06)], .015, Mat("plastic", RED, .4, wear=.5, dirt=.3), 10)
        for s in (-1, 1):
            k.tube([(W / 2 - .04, s * (D / 2 - .06), H - .06), (W / 2 + .10, s * (D / 2 - .06), H + .06)], .009, wire, 7)
        k.box((.12, .02, H - .34), (.40, .34, .24), Mat("plastic", "#d8dcdc", .5, wear=.3, dirt=.4), .02)
    else:
        body = Mat("paint", k.each(["#c23a2c", "#ffffff", "#e0a01c", "#2f6f8f"]), .35, wear=.5, dirt=.4) if n != 2 else INOX
        k.box((0, 0, H * .62), (W, D, H * .44), body, .012), k.box((0, 0, H * .84), (W + .02, D + .02, .04), INOX, .006)
        k.box((0, D / 2 + .003, H * .62), (W * .7, .006, H * .32), INOX, .002, detail=True), k.tube([(-.06, D / 2 + .03, H * .70), (.06, D / 2 + .03, H * .70)], .006, CHROME, 6, detail=True)      # its door, on the side of the cook
        for x in (-W / 2 + .07, W / 2 - .07):
            for y in (-D / 2 + .06, D / 2 - .06):
                k.tube([(x, y, .10), (x, y, H * .42)], .014, INOX, 8)
        words(k, k.each(["HOT DOGS EL TIGRE", "", "BACON DOGS", "DOGOS LA NOCHE"]), "ArchivoBlack", .075, "#f6f0dc" if n != 2 else RED, -W * .02 if n == 0 else 0, -D / 2 - .0075, H * .70, W * .8)
        words(k, k.each(["$7", "", "ONIONS  PEPPERS  JALAPENO", "$8  WITH EVERYTHING"]), "PermanentMarker" if n else "ArchivoBlack", .042, "#f6f0dc" if n != 2 else "#26282a", 0, -D / 2 - .0075, H * .56, W * .8)
        k.tube(spline([(W / 2, -D / 2 + .08, H * .80), (W / 2 + .16, -D / 2 + .08, H * .86), (W / 2 + .16, D / 2 - .08, H * .86), (W / 2, D / 2 - .08, H * .80)], 5), .013, CHROME, 8)
    for x in (-W / 2 + .07, W / 2 - .07):
        for y in (-D / 2 + .06, D / 2 - .06):
            small_wheel(k, x, y, .10 if n != 1 else .065, .045 if n != 1 else .03)
    # the sheet over the flame
    z = H * .86 + .005 if n != 1 else H - .02
    k.box((-.08, -.02, z + .012), (W * .80, D * .84, .030), Mat("steel", "#3a3634", .5, wear=.3, dirt=.7), .006)
    k.grid(lambda u, v: np.column_stack([-.08 + (u - .5) * W * .84, -.02 + (v - .5) * D * .90, z + .030 + .010 * (vnoise(np.column_stack([u * 9, v * 6, 0 * u]), .4, 3) - .5) + .03 * np.clip(np.abs(v - .5) * 2 - .86, 0, 1) * 7 * .4]), 26, 12, FOIL, sharp=25)
    meat, bacon, g = Mat("plastic", "#8f3a22", .35, wear=0, dirt=.15), Mat("plastic", "#b8543a", .35, wear=0, dirt=.2), np.random.default_rng(k.seed)
    m = k.each([14, 9, 16, 12])
    for i in range(m if not k.lod else m // 2):
        sausage(k, (-W * .36 + (i % (m // 2)) * W * .62 / (m // 2) * (1 if not k.lod else 1), -.10 + .13 * (i // (m // 2)) + g.normal(0, .006), z + .052), .15, .0135 if not k.lod else .017, meat, 82 + g.normal(0, 7), bacon=bacon)
    strewn(k, FOOD, ("#d8c08a", "#c89a54", "#e4d6ac", "#8a5a2c"), 150, W * .40, D * .26, z + .040, .020, 1)          # onions
    strewn(k, FOOD, ("#4f7a2c", "#a83424", "#6a8f34", "#c8582a"), 70, W * .24, D * .30, z + .042, .018, 2)
    for i in range(3 if not k.lod else 1):                                                  # whole green peppers, blistered
        sausage(k, (W * .22 + .02 * i, .08 - .05 * i, z + .05), .09, .012, Mat("plastic", "#3f5a24", .4, wear=0, dirt=.4), 30 + 15 * i, .02)
    if n != 1:
        for i, c in enumerate(("#c22a1c", "#e6b41c", "#f0ece0", "#4a7a34")):
            squeeze(k, W / 2 - .10 - .075 * i, D / 2 - .06, H * .86 + .02, c)
        k.pillow((W / 2 - .10, -D / 2 + .13, H * .86 + .085), (.17, .22, .14), Mat("plastic", "#e8dcc0", .4, wear=0, dirt=.1), .05, (4, 5, 3), noise=.008)            # the bag with the buns
    else:
        for i, c in enumerate(("#c22a1c", "#e6b41c", "#f0ece0")):
            squeeze(k, W / 2 - .06, -.12 + .09 * i, H - .02, c)
    k.tube([(-W * .30, -D * .30, z + .06), (-W * .10, -D * .46, z + .075)], .006, CHROME, 6), k.tube([(-W * .30, -D * .28, z + .062), (-W * .12, -D * .49, z + .085)], .006, CHROME, 6)       # tongs
    if n in (0, 2):
        parasol(k, W * .36, D * .36, 2.18, 1.0, k.each([("#c8322c", "#f0ece0"), (), ("#e0a01c", "#c8322c", "#2f6a4a", "#f0ece0")]), 8, lean=-3)
    if n in (1, 3):                                                                        # a lamp on a pole: it is for when the bars close
        x, y = -W / 2 + .06, D / 2 - .05
        k.tube(spline([(x, y, H * .8), (x, y, 1.75), (x + .10, y - .12, 1.95), (x + .24, y - .22, 1.94)], 6), .010, CHROME, 7)
        with k.at(x + .26, y - .24, 1.92, rx=14):
            hoop(k, [(.012, .06), (.03, .05), (.075, 0), (.072, 0), (.028, .045)], Mat("paint", "#2a2c2e", .5), 18), k.lathe([(0, .012), (.03, .014), (.04, .030), (0, .036)], lamp_(), 12)


@kind("fruit_cart", 4, {}, "food", scale=(1, 1), budget=8400, coarse=1500)
def fruit_cart(k):
    """mango, melon and pineapple cut into spears on ice behind glass, bags of it hanging under a parasol in all colours, chile and lime"""
    n = k.n
    W, D, H = k.each([(1.30, .62, .86), (1.10, .58, .88), (1.40, .64, .86), (1.20, .60, .88)])
    body = Mat("paint", k.each(["#f0ece2", "#2f8f5a", "#e8b41c", "#d8602c"]), .35, wear=.4, dirt=.4)
    k.box((0, 0, H * .62), (W, D, H * .52), body, .012)
    k.box((0, 0, H * .355), (W - .06, D - .06, .03), INOX, .004)
    for s in (-1, 1):
        spoked(k, (W / 2 - .28) * (1 if n % 2 == 0 else -1), (-D / 2 - .035) * s, .25, Mat("paint", "#2a2c2e" if n else "#c23a2c", .4, wear=.3, dirt=.4), n=14)
    for y in (-D / 2 + .08, D / 2 - .08):
        k.tube([((W / 2 - .08) * (-1 if n % 2 == 0 else 1), y, 0), ((W / 2 - .08) * (-1 if n % 2 == 0 else 1), y, H * .37)], .014, INOX, 8)
        k.tube(spline([(-W / 2, y, H * .74), (-W / 2 - .18, y, H * .84), (-W / 2 - .30, y, H * .86)], 5), .012, CHROME, 8)
    k.tube([(-W / 2 - .30, -D / 2 + .06, H * .86), (-W / 2 - .30, D / 2 - .06, H * .86)], .015, BLACK, 9)
    words(k, k.each(["FRUTA FRESCA", "FRUTAS LUPITA", "FRESH FRUIT", "FRUTA DON CHUY"]), "ArchivoBlack", .095, k.each(["#c23a2c", "#f6f0dc", "#1f5a3a", "#f6f0dc"]), 0, -D / 2 - .004, H * .70, W * .86)
    words(k, k.each(["mango  sandia  pina  pepino", "con chile y limon", "MANGO  MELON  PINEAPPLE  $6", "vasos  $6"]), "PermanentMarker", .05, k.each(["#2f6a4a", "#f6f0dc", "#8a2a1c", "#f6f0dc"]), (-.16 if n % 2 == 0 else .16), -D / 2 - .004, H * .55, W * .62)
    # the case: ice, spears in rows, four panes
    z, h = H * .88, .34
    k.box((0, 0, z + .02), (W, D, .04), INOX, .004)
    g = np.random.default_rng(k.seed)
    sorts = {"mango": "#e89a1c", "melon": "#d83a34", "pina": "#ecc83a", "pepino": "#b8cc8a", "papaya": "#e0702c", "coco": "#f0ece2", "jicama": "#efe9d6", "canta": "#eaa05a"}
    row = k.each([("melon", "mango", "pina", "pepino", "papaya"), ("mango", "jicama", "melon", "coco"), ("pina", "melon", "canta", "mango", "pepino"), ("papaya", "mango", "melon", "pina")])
    w = (W - .06) / len(row)
    strewn(k, Mat("plastic", "#e4eef2", .12, wear=0, dirt=0), ("#e4eef2", "#f4f8fa", "#d0dee6"), 90, W * 1.1, D * 1.1, z + .05, .020, 3)
    for i, s in enumerate(row):
        x0, c = -W / 2 + .03 + w * (i + .5), lin(sorts[s])
        m = 5 if not k.lod else 3
        for j in range(m):
            for q in range(2):
                with k.at(x0 + (j - (m - 1) / 2) * (w - .03) / m + g.normal(0, .003), -.13 + .25 * q + g.normal(0, .008), z + .10 + .02 * (j % 2), rx=k.u(12, 24), ry=g.normal(0, 5), rz=g.normal(0, 6)):
                    e = (w - .03) / m * .43
                    k.prism([(-e, -.09), (e, -.09), (e, .08), (0, .10), (-e, .08)], -.012, .016, Mat("plastic", np.clip(c * g.uniform(.82, 1.08), 0, .95), .3, wear=0, dirt=0), .004)
                    if s in ("melon", "pepino") and not k.lod:                              # the rind
                        k.box((0, -.088, .002), (2 * e, .012, .028), Mat("plastic", "#4f7a34", .4, wear=0, dirt=0), .002)
        if i and not k.lod:
            k.box((x0 - w / 2, 0, z + .10), (.004, D - .05, .13), INOX, .001)
    for s in (-1, 1):
        for t in (-1, 1):
            k.box((s * (W / 2 - .012), t * (D / 2 - .012), z + h / 2 + .03), (.018, .018, h), INOX, .002)
    k.box((0, 0, z + h + .03), (W, D, .02), INOX, .003)
    for s in (-1, 1):                                                                      # of the panes only the edges show
        k.box((0, s * (D / 2 - .008), z + h * .55 + .03), (W - .03, .006, .008), glaze("#b8d0cc"), .001)
    for i, what in enumerate(k.each(["mango mango melon", "melon mango", "mango melon mango", "melon mango mango"]).split()):      # whole ones on top
        for j in range(3 if what == "mango" else 1):
            fruit(k, what, -W * .32 + i * W * .30 + .05 * j, .06 + .05 * (j % 2), z + h + .04 + (.045 if what == "mango" else .085))
    for i, c in enumerate(("#c22a1c", "#7aa03a", "#8a2a1c")):
        squeeze(k, W / 2 - .09 - .07 * i, -.10, z + h + .04, c)
    parasol(k, 0, D * .30, 2.28, 1.12, k.each([("#d8342c", "#f0c22c", "#2f8f5a", "#2f6fb0", "#e8762c", "#f0ece0"), ("#2f8f5a", "#f0ece0", "#c8322c"), ("#e0408a", "#f0c22c", "#3aa0b8", "#f0ece0"), ("#e8762c", "#f0ece0")]), 12 if n != 2 else 8, lean=2)
    R = 1.0                                                                                # bags of cut fruit on hooks from the ribs
    for i in range(7 if not k.lod else 3):
        a = -math.pi / 2 + (i - 3) * .42
        x, y, c = R * .78 * math.cos(a), D * .30 + R * .78 * math.sin(a), lin(sorts[row[i % len(row)]])
        k.tube([(x, y, 1.96), (x, y, 1.80)], .002, CHROME, 3, detail=True)
        with k.at(x, y, 1.66, rz=g.uniform(0, 90)):
            warped(k, "lathe", bulge((.10, .10, .28), .10, i), [(0, -.12), (.045, -.115), (.058, -.05), (.045, .06), (.012, .13), (.022, .16)], Mat("plastic", np.clip(c * .9 + .04, 0, .9), .2, wear=0, dirt=0), 9 if not k.lod else 6)


@kind("corn_cart", 3, {}, "food", scale=(1, 1), budget=8300, coarse=1500)
def corn_cart(k):
    """ears of maize: a pot that steams and a grate over coals on a cart with tall wheels, cheese, mayonnaise and chile in jars, bags of wheat crisps hung up like curtains"""
    n = k.n
    W, D, H = 1.20, .62, .88
    paint = Mat("wood_paint", k.each(["#2f7f8a", "#c23a2c", "#e4b02c"]), .5, wear=.7, dirt=.4)
    for i in range(4):
        k.box((0, 0, H - .08 - i * .105), (W, D, .098), paint.but(tint=paint.tint * k.u(.9, 1.08)), .006, grain=0)
    k.box((0, 0, H), (W + .10, D + .10, .035), INOX, .006)
    for s in (-1, 1):
        spoked(k, W * .20, s * (D / 2 + .035), .30, Mat("paint", "#e6e0cc", .45, wear=.4, dirt=.4), n=16)
        k.tube([(-W / 2 + .06, s * (D / 2 - .06), 0), (-W / 2 + .06, s * (D / 2 - .06), H - .4)], .022, paint, 6)
        k.tube([(-W / 2 - .02, s * (D / 2 - .05), H - .10), (-W / 2 - .34, s * (D / 2 - .05), H - .02)], .017, WOOD, 8)
    words(k, k.each(["ELOTES", "ESQUITES Y ELOTES", "ELOTES ASADOS"]), "ArchivoBlack", .13, k.each(["#f4e6a8", "#f6f0dc", "#8a2418"]), 0, -D / 2 - .003, H - .20, W * .9), words(k, "$6", "PermanentMarker", .10, "#f6f0dc", -W * .34, -D / 2 - .003, H - .37, .2)
    g = np.random.default_rng(k.seed)

    def cob(x, y, z, rz, rx=0, husk=True):
        with k.at(x, y, z, rz=rz, rx=rx):
            t = np.linspace(0, 1, 8 if not k.lod else 4)
            P = np.column_stack([(t - .5) * .19, 0 * t, 0 * t])
            k.tube(P, .024 * np.sqrt(np.clip(1.05 - t ** 3, 0, 1)) * np.where(t < .02, .7, 1), Mat("plastic", "#e4b43a", .45, wear=0, dirt=.25, var=.3, scale=.2), 10 if not k.lod else 6)
            if husk and not k.lod:
                for a in np.arange(5) / 5 * TAU:
                    k.grid(lambda u, v: np.column_stack([-.095 - .13 * v, (.012 + .035 * v) * np.cos(a + (u - .5) * 1.2), (.012 + .035 * v) * np.sin(a + (u - .5) * 1.2)]), 2, 4, Mat("leaf", "#b8b878", .8, wear=0))
    # the pot
    with k.at(-W * .27, .02, H + .018):
        k.lathe([(0, 0), (.20, 0), (.21, .02), (.21, .30), (.218, .305), (.205, .31), (.203, .10), (0, .10)], Mat("steel", "#b4b8ba", .35, wear=.3, dirt=.5), 28)
        for s in (-1, 1):
            k.tube(spline([(s * .21, -.05, .24), (s * .26, -.03, .25), (s * .26, .03, .25), (s * .21, .05, .24)], 4), .007, CHROME, 6)
        k.lathe([(0, .25), (.2, .25)], Mat("plastic", "#c8c090", .1, wear=0, dirt=.2), 20)
    for i in range(9 if not k.lod else 4):
        a = i * 2.4
        cob(-W * .27 + .10 * math.cos(a) * (i / 9) ** .5, .02 + .10 * math.sin(a) * (i / 9) ** .5, H + .30 + .02 * (i % 3), g.uniform(0, 360), g.uniform(-25, 25), False)
    # the grate over the coals
    k.box((W * .22, 0, H + .075), (.52, .46, .11), Mat("steel", "#2c2a2a", .6, wear=.4, dirt=.6), .008)
    strewn(k, Mat("concrete", "#ffffff", .95, wear=0, dirt=0), ("#2a2624", "#4a4440", "#8a3a1c", "#1c1a1a"), 90, .46, .40, H + .128, .024, 5)
    for i in range(11 if not k.lod else 4):
        x = W * .22 - .24 + .48 * i / 10
        k.tube([(x, -.23, H + .150), (x, .23, H + .150)], .0035, CHROME, 4)
    for i in range(6 if not k.lod else 3):
        cob(W * .22 - .16 + (i % 3) * .16, -.10 + .20 * (i // 3), H + .178, 82 + g.normal(0, 6))
    for i, (c, lid) in enumerate((("#f2eee0", "#2f5a9a"), ("#ece2c0", "#c23a2c"), ("#a8321c", "#f0ece0"))):
        k.lathe([(0, 0), (.045, 0), (.047, .11), (.040, .13), (0, .13)], Mat("plastic", c, .35, wear=0, dirt=.1), 14, c=(-.02 + .10 * i, D / 2 - .05, H + .018)), k.lathe([(0, .13), (.043, .13), (.043, .155), (0, .158)], Mat("plastic", lid, .4), 14, c=(-.02 + .10 * i, D / 2 - .05, H + .018))
    for s in (-1, 1):                                                                      # a frame with a cloth over it
        for t in (-1, 1):
            k.tube([(s * (W / 2 + .02), t * (D / 2 + .02), H), (s * (W / 2 + .02), t * (D / 2 + .02), 2.05)], .012, INOX, 7)
    cl = k.each([("#2f7f8a", "#f0ece0"), ("#c23a2c", "#f0ece0"), ("#e4b02c", "#c23a2c")])
    for i in range(11):
        can = Mat("canvas", cl[i % 2], .9, wear=0, dirt=.3, cut=True)
        k.grid(lambda u, v: np.column_stack([((u + i) / 11 - .5) * (W + .3), (v - .5) * (D + .5), 2.07 + .16 * np.cos((v - .5) * math.pi) - .02 * np.sin((u + i) / 11 * math.pi)]), 1, 7, can)
        for s in (-1, 1):
            k.grid(lambda u, v: np.column_stack([((u + i) / 11 - .5) * (W + .3), 0 * u + s * (D + .5) / 2, 2.07 - v * (.13 + .03 * np.abs(np.sin(u * math.pi)))]), 4 if not k.lod else 1, 1, can)
    k.tube([(-W / 2, -D / 2 - .02, 1.93), (W / 2, -D / 2 - .02, 1.93)], .006, INOX, 5)
    for i in range(6 if not k.lod else 3):                                                  # bags of crisps
        x = -W / 2 + .12 + i * (W - .24) / 5
        with k.at(x, -D / 2 - .02, 1.76, rz=g.normal(0, 14)):
            warped(k, "pillow", bulge((.15, .08, .27), .012, i), (0, 0, 0), (.15, .075, .27), Mat("plastic", g.choice(["#d89a3a", "#e4b85a", "#c86a2c"]), .25, wear=0, dirt=.1, var=.35, scale=.15), .03, (4, 2, 5))
            k.tube([(0, 0, .12), (0, 0, .17)], .008, Mat("plastic", RED, .5), 5, detail=True)


@kind("candy_cart", 3, {}, "food", scale=(1, 1), budget=8300, coarse=1500, lit=True)
def candy_cart(k):
    """a red cart with a glass case for popcorn, a blue one with candy floss on sticks, a white one with nuts in cones: two tall wheels and a striped roof"""
    n = k.n
    c, c2 = k.each([("#b8261e", "#f0ece0"), ("#3a8fb8", "#f4e4ec"), ("#ece8dc", "#8a5a2c")])
    W, D, H = 1.02, .56, .92
    m, gold = Mat("paint", c, .3, wear=.3, dirt=.25), Mat("steel", "#d8b45a", .3, wear=.2, dirt=.2)
    k.box((0, 0, H * .68), (W, D, H * .42), m, .010), k.box((0, 0, H * .905), (W + .05, D + .05, .025), gold, .005), k.box((0, 0, H * .46), (W + .02, D + .02, .02), gold, .004)
    for s in (-1, 1):
        spoked(k, -W * .24, s * (D / 2 + .04), .31, Mat("paint", "#f0ece0" if n != 2 else "#8a5a2c", .4, wear=.3, dirt=.3), n=16)
        k.tube([(W * .36, s * (D / 2 - .07), 0), (W * .36, s * (D / 2 - .07), H * .47)], .013, gold, 8)
        k.tube(spline([(W / 2, s * (D / 2 - .06), H * .78), (W / 2 + .22, s * (D / 2 - .06), H * .92), (W / 2 + .32, s * (D / 2 - .06), H * .96)], 5), .012, gold, 8)
    k.tube([(W / 2 + .32, -D / 2 + .04, H * .96), (W / 2 + .32, D / 2 - .04, H * .96)], .015, BLACK, 9)
    words(k, k.each(["POPCORN", "CANDY FLOSS", "ROASTED NUTS"]), "ArchivoBlack", .105, k.each(["#f4d878", "#f8f2f4", "#7a2a1c"]), 0, -D / 2 - .004, H * .80, W * .84), words(k, k.each(["$5  BAG", "$6", "$8  A CONE"]), "ArchivoBlack", .05, k.each(["#f4ead0", "#f8f2f4", "#7a2a1c"]), W * .28, -D / 2 - .004, H * .62, .34)
    z, h, X = H * .92, .56, W * .84
    for s in (-1, 1):
        for t in (-1, 1):
            k.box((s * X / 2, t * (D / 2 - .03), z + h / 2), (.018, .018, h), gold, .002)
    k.box((0, 0, z + h + .012), (X + .06, D + .02, .028), m, .006)
    g = np.random.default_rng(k.seed)
    if n == 0:
        q = 560 if not k.lod else 60
        rise = lambda u, v: z + .005 + (.085 + .20 * np.exp(-(((u - .5) * (X - .03) - .12) / .22) ** 2)) * np.minimum(1, 9 * np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)))  # noqa: E731
        k.grid(lambda u, v: np.column_stack([(u - .5) * (X - .03), (v - .5) * (D - .08), rise(u, v)]), 24, 12, Mat("plastic", "#d8c078", .9, wear=0, dirt=.2, var=.5, scale=.1))
        U = g.random((q, 2)) * [1, .75] ** np.ones((q, 1))
        U[: q // 3, 1] *= .16                                                              # more on the side that one sees
        strew = np.column_stack([(U[:, 0] - .5) * (X - .03), (U[:, 1] - .5) * (D - .08) - .004, rise(U[:, 0], U[:, 1]) + g.normal(0, .006, q)])
        r = .013 * (1 if not k.lod else 2.2)
        V = strew[:, None] + r * np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1.0]])[None] * g.uniform(.7, 1.2, (q, 1, 1))
        k.add(V.reshape(-1, 3), (np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])[None] + (np.arange(q) * 5)[:, None, None]).reshape(-1, 3), Mat("plastic", "#f4ecc4", .8, wear=0, dirt=0), tint=np.repeat(np.array([lin("#f4ecc8"), lin("#ecd890"), lin("#f8f4e0")])[g.integers(0, 3, q)], 5, 0), sharp=60, solid=False)
        k.lathe([(.02, .14), (.10, .13), (.11, 0), (0, 0)], CHROME, 18, c=(-X * .24, 0, z + .34)), k.tube([(-X * .24, 0, z + .48), (-X * .24, 0, z + h)], .008, CHROME, 6)
    elif n == 1:
        for i in range(8 if not k.lod else 4):
            x, y = -X / 2 + .10 + (i % 4) * (X - .20) / 3, -.09 + .18 * (i // 4)
            with k.at(x, y, z + .36 + .03 * (i % 2)):
                warped(k, "lathe", bulge((.16, .16, .26), .030, i), spline([(0, -.13), (.05, -.11), (.085, -.02), (.080, .07), (.04, .125), (0, .135)], 3 if not k.lod else 1), Mat("fleece", ("#f0a0c0", "#a0c8ec")[(i + i // 4) % 2], .98, wear=0, dirt=0), 18 if not k.lod else 7)
                k.tube([(0, 0, -.33), (0, 0, -.12)], .004, Mat("paper", "#f0ece0", .8), 5)
    else:
        for i in range(12 if not k.lod else 5):
            x, y = -X / 2 + .09 + (i % 6) * (X - .18) / 5, -.10 + .19 * (i // 6)
            with k.at(x, y, z + .02, rx=g.normal(0, 5), ry=g.normal(0, 5)):
                k.lathe([(0, 0), (.004, 0), (.036, .15), (.034, .15), (0, .10)], Mat("paper", g.choice(["#b88a54", "#c23a2c", "#e4d8b8"]), .85, wear=0), 12 if not k.lod else 6)
                k.lathe([(0, .175), (.02, .168), (.034, .145)], Mat("wood", "#8a4f24", .5, wear=0, dirt=0, var=.4, scale=.08), 9)
        k.lathe([(0, 0), (.13, 0), (.15, .10), (.16, .10), (.16, .11), (0, .09)], Mat("steel", "#b8703a", .3, wear=.3, dirt=.3), 22, c=(0, 0, z + .24))
        strewn(k, Mat("wood", "#ffffff", .5, wear=0, dirt=0), ("#8a4f24", "#a8642c", "#6a3a1c"), 80, .26, .26, z + .34, .016, 4)
    k.lathe([(0, .03), (.05, .02), (.06, 0), (0, 0)], lamp_(), 14, c=(0, 0, z + h - .035))
    # the roof on four thin posts
    for s in (-1, 1):
        for t in (-1, 1):
            k.tube([(s * (X / 2 + .02), t * (D / 2 - .02), z + h), (s * (X / 2 + .02), t * (D / 2 - .02), z + h + .42)], .009, gold, 7)

    def roof(u, v):
        t = (u * 4) % 1
        i = np.minimum((u * 4).astype(int), 3)
        Q = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], float) * [X / 2 + .12, D / 2 + .10]
        q = Q[i] * (1 - t)[:, None] + Q[i + 1] * t[:, None]
        return np.column_stack([q * v[:, None], z + h + .72 - .27 * v ** 1.2])

    def flap(u, v):
        P = roof(u, 0 * v + 1)
        P[:, 2] -= v * (.10 + .03 * np.abs(np.sin(u * 28 * math.pi)))
        return P
    for i in range(28):
        can = Mat("canvas", (c, c2)[i % 2], .9, wear=0, dirt=.2, cut=True)
        k.grid(lambda u, v: roof((u * .9998 + i) / 28, v), 1, 5, can), k.grid(lambda u, v: flap((u * .9998 + i) / 28, v), 4 if not k.lod else 1, 1, can)
    k.lathe([(0, .05), (.022, .03), (.022, .012), (.008, 0), (0, 0)], gold, 12, c=(0, 0, z + h + .72))


@kind("tarot_table", 3, {}, "market", scale=(1, 1), budget=8000, coarse=1300)
def tarot_table(k):
    """a card table under velvet to the ground, cards laid out, a ball of glass on brass feet, a candle in its own wax, two chairs and a board that says what it costs"""
    n = k.n
    c = k.each(["#4a2468", "#7a1c2c", "#1f3a5c"])
    vel = Mat("fleece", c, .98, wear=0, dirt=.15)
    skirt(k, .92, .74, .73, vel, seed=n)
    gold = Mat("steel", "#caa24a", .35, wear=.2, dirt=.2)
    for s in range(2):
        skirt_z = .74 + .002 * s
        k.box((0, 0, skirt_z), (.60 - .06 * s, .44 - .06 * s, .003), Mat("fleece", "#141218" if s else "#caa24a", .95, wear=0), .0005)
    g = np.random.default_rng(k.seed)
    spots = k.each([[(-.10, -.02, 0), (-.10, -.02, 90), (-.10, .11, 0), (-.10, -.15, 0), (-.20, -.02, 0), (0, -.02, 0), (.12, .12, 0), (.12, .02, 0), (.12, -.08, 0)], [(-.18, 0, -8), (-.06, .02, 0), (.06, .02, 0), (.18, 0, 8)], [(-.20 + .055 * i, .02 + .05 * math.sin(i * .5), 14 - 5 * i) for i in range(8)]])
    pic = ("#d8b83a", "#c23a2c", "#2f5a8a", "#5a3a7a", "#e4dcc4", "#3a7a5a")
    for i, (x, y, rz) in enumerate(spots):
        with k.at(x, y - .02, .7475 + .0012 * (i == 1), rz=rz + g.normal(0, 2)):
            k.prism(rrect(.068, .116, .005, 2), 0, .0010, Mat("paper", "#efe6cc", .6, wear=0, dirt=.05))
            q = pic[(i + n) % 6]
            k.prism(rrect(.056, .098, .002, 1), .0010, .0014, Mat("paper", q, .55, wear=0, dirt=0), detail=True)
            k.lathe([(0, .0019), (.017, .0019), (.017, .0014)], Mat("paper", "#f4e8b8" if q != "#e4dcc4" else "#c23a2c", .55, wear=0), 14, detail=True)
            for j in range(8 if n != 1 else 0):
                a = j / 8 * TAU
                k.prism([(math.cos(a) * .027, math.sin(a) * .027), (math.cos(a + .2) * .019, math.sin(a + .2) * .019), (math.cos(a - .2) * .019, math.sin(a - .2) * .019)], .0014, .0018, Mat("paper", "#f4e8b8", .55, wear=0), detail=True)
    with k.at(.31, .12, .742):                                                             # the ball
        hoop(k, [(.05, 0), (.055, .012), (.034, .022), (.030, .034), (.044, .046), (.036, .046), (.022, .03)], gold, 20)
        a = np.linspace(-math.pi / 2, math.pi / 2, 12)
        k.lathe(np.column_stack([.058 * np.cos(a), .098 + .058 * np.sin(a)]), glaze("#c8d4e4", .02), 24)
    with k.at(-.36, .20, .742):                                                            # the candle
        warped(k, "lathe", bulge((.07, .07, .14), .006, 3), [(0, .004), (.06, .003), (.05, .012), (.034, .022), (.030, .13), (.026, .135), (0, .128)], Mat("plastic", "#ece2c8", .5, wear=0, dirt=.05), 16)
        k.tube([(0, 0, .128), (.001, 0, .142)], .0012, BLACK, 4, detail=True), k.lathe([(0, .136), (.0055, .146), (.003, .160), (0, .170)], lamp_("#ffca70"), 7)
    k.box((.22, -.20, .756), (.072, .120, .028), Mat("paper", c, .6, wear=.2), .003)        # the rest of the pack
    for s in (-1, 1):                                                                      # a folding chair on both sides
        with k.at(.02 * s, s * .82, 0, rz=0 if s > 0 else 180):
            m = Mat("paint", k.each(["#5a4a3a", "#2a2c2e", "#8a8c8e"]), .5, wear=.5, dirt=.4)
            for q in (-1, 1):
                k.tube([(q * .21, .23, 0), (q * .20, -.17, .60 * .74), (q * .20, -.19, .45)], .011, m, 7), k.tube([(q * .19, -.20, 0), (q * .20, .14, .45), (q * .20, .22, .84)], .011, m, 7)
            k.box((0, 0, .45), (.38, .36, .022), Mat("fleece", c, .95, wear=0, dirt=.2) if n != 1 else m, .008), k.box((0, .205, .74), (.38, .018, .15), m, .006)
    with k.at(-.78, -.34, 0, rz=-14):                                                      # the board
        for s in (-1, 1):
            with k.at(0, s * .13, 0, rx=s * 8):
                k.box((0, 0, .42), (.48, .018, .80), WOOD, .003, grain=2), k.box((0, s * .0105, .44), (.41, .004, .68), Mat("wood_paint", "#1c1a26", .8, wear=.1, dirt=.2), .001)
        with k.at(0, -.13, 0, rx=-8):
            words(k, "TAROT", "ArchivoBlack", .075, "#e4c45a", 0, -.0135, .66, .37), words(k, k.each(["READINGS $20", "PALMS & CARDS", "ASK ME ANYTHING"]), "PermanentMarker", .038, "#ece6f4", 0, -.0135, .30, .37)
            with k.at(0, -.0135, .48, rx=90):
                k.prism([(.075 * math.cos(t), .075 * math.sin(t)) for t in np.linspace(.9, TAU - .9, 16)] + [(.050 * math.cos(t) + .035, .058 * math.sin(t)) for t in np.linspace(TAU - 1.1, 1.1, 14)], 0, .0012, Mat("paint", "#e4c45a", .5, wear=0))


@kind("jewelry_table", 4, {}, "market", scale=(1, 1), budget=8400, coarse=1400)
def jewelry_table(k):
    """a folding table under black cloth: hoops and drops on cards, necks with beads, trays of rings, bracelets on a bar; silver, beads, sea glass, brass"""
    n = k.n
    W, D, H = 1.80, .72, .74
    cl = Mat("canvas", k.each(["#1c1c20", "#3a2430", "#24384a", "#e8e0cc"]), .95, wear=0, dirt=.2)
    skirt(k, W, D, H, cl, seed=n)
    g = np.random.default_rng(k.seed)
    met = k.each([Mat("steel", "#d4d6d8", .22, wear=.1, dirt=.1), Mat("plastic", "#ffffff", .3, wear=0), glaze("#9ad0c4", .2), Mat("steel", "#caa04a", .25, wear=.1, dirt=.1)])
    cols = k.each([["#d4d6d8", "#3aa0a8", "#e8e6e0"], ["#c23a2c", "#e4b02c", "#2f6f8f", "#4f8a4a", "#e07a2c"], ["#7ac4b8", "#a8d8d0", "#6aa8c8", "#d8ecd8"], ["#caa04a", "#8a5a2c", "#e4dcc4"]])
    top = H + .008
    dark = Mat("fleece", "#141416" if n != 3 else "#6a4a34", .98, wear=0, dirt=.1)
    # steps with cards of earrings
    for r in range(3):
        y, z = .10 + .10 * r, top + .10 * r
        k.box((-W * .22, y, z + .05), (W * .48, .09, .10), dark, .004)
        for i in range(10 if not k.lod else 5):
            x = -W * .22 + (i - 4.5) * W * .46 / 10 * (1 if not k.lod else 1.9) + (0 if not k.lod else .30)
            with k.at(x, y - .05, z + .045, rx=-12):
                k.box((0, 0, 0), (.055, .0015, .08), Mat("paper", "#e8e0cc" if n != 3 else "#f4f0e6", .8, wear=0), .0003)
                if not k.lod:
                    for s in (-1, 1):
                        c = cols[int(g.integers(len(cols)))]
                        if (i + r) % 3 == 0:
                            k.tube(np.array([(s * .013 + .009 * math.cos(t), -.003, -.004 + .009 * math.sin(t)) for t in np.linspace(0, TAU, 9)[:-1]]), .0013, met.but(tint=lin(c)), 4, closed=True)
                        else:
                            k.lathe([(0, -.012), (.005, -.006), (.004, .004), (0, .012)], met.but(tint=lin(c)), 6, c=(s * .013, -.005, -.006))
    # necks with strings of beads
    for i in range(3 if not k.lod else 2):
        x = W * .12 + i * .17
        with k.at(x, .20, top, rz=g.normal(0, 6)):
            k.grid(lambda u, v: np.column_stack([(.075 - .045 * v ** 2 + .02 * np.sin(v * 3)) * np.cos(u * TAU), (.05 - .02 * v) * np.sin(u * TAU) + .03 * v, .24 * v + .01]), 14 if not k.lod else 8, 6, dark, closed_u=True)
            k.lathe([(0, 0), (.07, 0), (.07, .012), (0, .012)], dark, 14)
            for j in range(2 if not k.lod else 1):
                c, m = cols[(i + j) % len(cols)], 12 if not k.lod else 7
                for t in np.linspace(-1.25, 1.25, m):
                    q = .052 + .018 * j
                    k.lathe([(0, -.0055), (.0055, 0), (0, .0055)], met.but(tint=lin(cols[int(g.integers(len(cols)))] if n == 1 else c)), 5, c=(q * math.sin(t) * 1.05, -.052 + .035 * (t / 1.25) ** 2 - .004 * j, .165 - .030 * j - q * math.cos(t) * .95))
    # trays of rings
    for i in range(2):
        x = W * .16 + i * .32
        k.box((x, -.13, top + .012), (.28, .20, .024), Mat("wood", "#6a4a30", .6, wear=.2), .003), k.box((x, -.13, top + .025), (.262, .182, .006), dark, .002)
        for r in range(4 if not k.lod else 2):
            for c in range(7 if not k.lod else 3):
                p = (x - .115 + .033 * c * (1 if not k.lod else 2.4), -.20 + .035 * r * (1 if not k.lod else 2.2), top + .031)
                k.tube(np.array([(p[0] + .008 * math.cos(t), p[1], p[2] + .008 * math.sin(t)) for t in np.linspace(0, TAU, 8)[:-1]]), .0014 if not k.lod else .003, met.but(tint=lin(cols[0])), 4, closed=True)
                if (r + c) % 2 == 0 and not k.lod:
                    k.lathe([(0, .004), (.0035, 0), (0, -.002)], glaze(g.choice(["#3aa0a8", "#c23a2c", "#e4b02c", "#5a3a8a", "#2f8f5a"]), .1), 5, c=(p[0], p[1], p[2] + .010))
    # a bar with bracelets
    with k.at(-W * .24, -.20, top):
        for s in (-1, 1):
            k.box((s * .22, 0, .05), (.02, .06, .10), dark, .003)
        k.tube([(-.22, 0, .10), (.22, 0, .10)], .020, dark, 10)
        for i in range(12 if not k.lod else 6):
            x = -.19 + .38 * i / (11 if not k.lod else 5)
            k.tube(np.array([(x + .002 * math.sin(3 * t), .031 * math.cos(t), .094 + .034 * math.sin(t)) for t in np.linspace(0, TAU, 11)[:-1]]), .0040 if not k.lod else .008, met.but(tint=lin(cols[i % len(cols)])), 5, closed=True)
    price(k, k.each(["RINGS $15", "ALL $10", "SEA GLASS $20", "BRASS $12"]), W * .44, -.24, top + .055, .15, .10, rx=-12)
    k.tube([(-W * .47, .22, top), (-W * .47, .22, top + .32)], .008, CHROME, 7), k.lathe([(0, 0), (.06, 0), (.055, .012), (0, .014)], CHROME, 14, c=(-W * .47, .22, top))
    with k.at(-W * .47, .20, top + .33, rx=-6):                                            # a mirror to look into
        warped(k, "lathe", lambda V: V[:, [0, 2, 1]] * [1, -1, 1], [(0, .004), (.082, .004), (.088, 0), (.082, -.006), (0, -.006)], Mat("steel", "#eef2f4", .03, wear=0, dirt=0), 16)


@kind("tshirt_stand", 3, {}, "market", scale=(1, 1), budget=8500, coarse=1600)
def tshirt_stand(k):
    """two panels of wire that lean on each other with printed shirts, stacks of them on a table before it"""
    n = k.n
    W = 1.9
    for s in (-1, 1):
        gridwall(k, s * .48, .22, .06, 1.86, .92, BLACK if n != 1 else CHROME, 5, 9), feet(k, s * .48, .22, BLACK, .56)
    motif = k.each([("bridge", "sun", "car", "heart"), ("hills", "bridge", "heart", "sun"), ("sun", "car", "hills", "bridge")])
    cols = k.each([("#1e2226", "#e8e2d2", "#a83a34", "#2a4668"), ("#f0ece2", "#2c5a4a", "#e0a83a", "#3a3a44"), ("#2a4668", "#1e2226", "#d8d0bc", "#8a3a5a")])
    for i in range(4):
        x, z = (-.71, -.25, .25, .71)[i], (1.70, 1.62)[i % 2]
        tee(k, x, .15, z, cols[i], seed=n * 7 + i, w=.46, h=.64)
        art(k, motif[i], x, z - .30, .23, lambda a, b: .15 - .075, *(("#c8452c", "#e3a83c", "#8fb0c8") if i % 2 == 0 else ("#c8452c", "#e3a83c", "#2f5a7a")))
        if i % 3 != 1:
            words(k, ("SAN FRANCISCO", "415", "FOG CITY", "THE CITY")[(i + n) % 4], "ArchivoBlack", .032, "#e8e2d2" if cols[i] not in ("#e8e2d2", "#f0ece2", "#d8d0bc") else "#26282c", x, .15 - .078, z - .46, .24)
    with k.at(0, -.42, 0):
        fold_table(k, W, .60, .74, Mat("plastic", "#e4e2da", .6, wear=.3, dirt=.3))
        for i in range(5):
            for j in range(k.each([5, 6, 4]) if not k.lod else 2):
                h = .021 if not k.lod else .055
                k.pillow((-W / 2 + .20 + i * .375, k.u(-.01, .01), .742 + h * (j + .5)), (.29, .38, h), Mat("canvas", cols[(i + j * (n == 2)) % 4], .95, wear=0, dirt=.05), .008, (3, 3, 1))
            price(k, ("S", "M", "L", "XL", "KIDS")[i], -W / 2 + .20 + i * .375, -.24, .742 + .05, .08, .055, rx=-14)
        with k.at(0, -.302, .60):
            k.box((0, 0, 0), (1.0, .004, .22), Mat("paper", k.each(["#e8b83a", "#c23a2c", "#f0ece0"]), .8, wear=0), .001), words(k, k.each(["T-SHIRTS 3 FOR $20", "SHIRTS $10", "HOODIES & TEES"]), "ArchivoBlack", .075, k.each(["#1c1e20", "#f6f0dc", "#c23a2c"]), 0, -.0035, 0, .92)


def face(k, m, x, z, s, seed):
    """a face with too large a chin, drawn with a few lines on paper that faces -y"""
    g = np.random.default_rng(seed)
    y = 0

    def ln(P, r):                                                                          # a stroke, thinner at its ends
        P = np.asarray(P, float) * s
        if len(P) > 2 and k.lod:
            P = P[np.unique(np.r_[0:len(P):2, len(P) - 1])]
        d = np.gradient(P, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        w = (r * s * (1 if not k.lod else 1.4) * (.45 + .55 * np.sin(np.linspace(.25, math.pi - .25, len(P)))))[:, None]
        q = np.column_stack([-d[:, 1], d[:, 0]]) * w
        V = np.vstack([P + q, P - q])
        n = len(P)
        k.add(np.column_stack([x + V[:, 0], np.full(2 * n, y - .0008), z + V[:, 1]]), [[i, i + n, i + n + 1, i + 1] for i in range(n - 1)], m, sharp=20, solid=False)
    w, c, h = g.uniform(.26, .34), g.uniform(.16, .30), g.uniform(.30, .38)
    ln(spline([(-w, .10), (-w * 1.02, -.08), (-c, -h), (0, -h - .05), (c, -h), (w * 1.02, -.08), (w, .10)], 4), .010)
    for q in (-1, 1):
        t = np.linspace(0, TAU, 9)
        ln(np.column_stack([q * .12 + .055 * np.cos(t), .06 + .065 * np.sin(t)]), .008), ln(np.array([(q * .12 - .02, .05), (q * .12 + .02, .05)]), .022)
        ln(spline([(q * .06, .17), (q * .13, .20 + g.uniform(-.02, .03)), (q * .20, .16)], 3), .014), ln(spline([(q * w, .07), (q * (w + .07), .09), (q * (w + .05), -.03), (q * w, -.04)], 3), .009)
    ln(spline([(.01, .06), (-.05, -.08), (.0, -.12), (.05, -.09)], 3), .010)
    ln(spline([(-.15, -.17), (-.05, -.24), (.06, -.24), (.16, -.16)], 3), .011), ln(spline([(-.15, -.17), (0, -.19), (.16, -.16)], 3), .007)
    hair = g.integers(3)
    for i in range(16):
        a = math.pi * (i + .5) / 16
        p = np.array([w * 1.02 * math.cos(a), .10 + .26 * math.sin(a)])
        ln(spline([p, p * [1.10, 1.12] + g.normal(0, .012, 2), p * [1.18, 1.22 + .15 * (hair == 1)] + g.normal(0, .025, 2) - [0, .2 * (hair == 2) * abs(math.cos(a))]], 2), .010)
    ln(spline([(-.10, -h - .04), (-.12, -h - .16), (-.34, -h - .24)], 3), .010), ln(spline([(.10, -h - .04), (.12, -h - .16), (.34, -h - .24)], 3), .010)


@kind("caricature_stand", 3, {}, "market", scale=(1, 1), budget=8500, coarse=1400)
def caricature_stand(k):
    """somebody draws faces: an easel with one half done, a board full of finished ones, two low stools, a box of chalks"""
    n = k.n
    ink = Mat("paint", "#26241f", .8, wear=0, dirt=0)
    wood = Mat("wood", "#a5804f", .75, wear=.5, dirt=.4)
    # the easel, its back to those who walk by
    with k.at(.62, .10, 0, rz=16):
        for s in (-1, 1):
            k.beam((s * .30, -.10, 0), (s * .05, .02, 1.62), .034, .018, wood)
        k.beam((0, .46, 0), (0, .03, 1.50), .030, .018, wood), k.box((0, -.075, .84), (.62, .05, .022), wood, .003)
        with k.at(0, -.045, 1.20, rx=-6):
            k.box((0, 0, 0), (.54, .012, .70), Mat("wood", "#8a6a48", .8, wear=.3), .002), k.box((0, -.0085, 0), (.46, .002, .61), Mat("paper", "#f2ecdc", .85, wear=0), .0004)
            with k.at(0, -.0100, 0):
                face(k, ink, 0, .06, .44, n + 40)
        for i in range(5 if not k.lod else 0):
            k.tube([(-.24 + .035 * i, -.085, .858), (-.24 + .035 * i, -.03, .860)], .0045, Mat("plastic", ("#c23a2c", "#2f5a8a", "#e4b02c", "#2a2624", "#4f8a4a")[i], .9, wear=0), 5)
    # the board with those he likes best
    with k.at(-.50, .24, 0, rz=-7):
        W, H = 1.12, 1.36
        for s in (-1, 1):
            k.beam((s * (W / 2 - .04), -.02, 0), (s * (W / 2 - .04), .10, .52), .036, .020, wood), k.beam((s * (W / 2 - .04), .52, 0), (s * (W / 2 - .04), .14, 1.40), .030, .018, wood)
        with k.at(0, .06, .42, rx=-8):
            k.box((0, 0, H / 2), (W, .012, H), Mat("wood_paint", k.each(["#2a2c34", "#6a2a24", "#24443a"]), .8, wear=.3, dirt=.3), .003)
            words(k, k.each(["CARICATURES $15", "YOUR FACE IN 5 MINUTES", "PORTRAITS $20"]), "PermanentMarker", .070, "#f4ecd4", 0, -.0075, H - .10, W * .9)
            for i in range(6):
                x, z = (i % 3 - 1) * .36, .86 - .56 * (i // 3) + .02
                with k.at(x + k.u(-.01, .01), -.0068, z, ry=k.u(-2.5, 2.5)):
                    k.box((0, 0, 0), (.32, .0016, .46), Mat("paper", ("#f2ecdc", "#ece2c8", "#f4f0e6")[i % 3], .85, wear=0), .0003)
                    with k.at(0, -.0010, 0):
                        face(k, ink, 0, .05, .30, n * 10 + i)
    for x, y in ((.05, -.42), (.95, .72)):                                                 # stools
        c = Mat("canvas", k.each(["#2f5a8a", "#8a2f2a", "#3a3c3e"]), .9, wear=0, dirt=.35)
        with k.at(x, y, 0, rz=k.u(0, 90)):
            for s in (-1, 1):
                k.tube([(s * .16, -.16, 0), (-s * .16, -.16, .42)], .010, INOX, 7), k.tube([(s * .16, .16, 0), (-s * .16, .16, .42)], .010, INOX, 7), k.tube([(s * .16, -.17, .42), (s * .16, .17, .42)], .010, INOX, 7)
            k.grid(lambda u, v: np.column_stack([(u - .5) * .34, (v - .5) * .30, .425 - .030 * np.sin(u * math.pi)]), 8, 3, c, thick=.003)


@kind("souvenir_cart", 3, {}, "market", scale=(1, 1), budget=8500, coarse=1700)
def souvenir_cart(k):
    """a wagon of boards with a roof before the piers: caps, mugs, little cable cars and bridges in rows, bells on hooks, scarves"""
    n = k.n
    W, D, H = 1.70, .80, .78
    paint = Mat("wood_paint", k.each(["#24507a", "#a8322c", "#2f6a4f"]), .5, wear=.6, dirt=.35)
    trim = Mat("wood_paint", "#ece4cc", .5, wear=.6, dirt=.3)
    for i in range(5):
        k.box((0, 0, .30 + i * .094), (W, D, .088), paint.but(tint=paint.tint * k.u(.92, 1.06)), .004, grain=0)
    k.box((0, 0, H), (W + .08, D + .10, .03), trim, .005, grain=0), k.box((0, 0, .245), (W + .02, D + .02, .025), trim, .004, grain=0)
    for s in (-1, 1):
        spoked(k, -W * .28, s * (D / 2 + .05), .30, trim, .035, 12)
        spoked(k, W * .28, s * (D / 2 + .05), .30, trim, .035, 12)
        for x in (-W / 2, W / 2):
            k.box((x, s * (D / 2), 1.44), (.045, .045, 1.30), trim, .004, grain=2)
    # the roof with a board on it
    for s in (-1, 1):
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .34), s * v * (D / 2 + .22), 2.42 - .30 * v - .012 * np.sin(u * 9 * TAU) * 0]), 1, 1, paint, thick=.022)
    k.box((0, -D / 2 - .20, 2.02), (W + .10, .022, .20), trim, .004), words(k, k.each(["PIER GIFTS", "CABLE CAR CURIOS", "FOG & BAY SOUVENIRS"]), "ArchivoBlack", .11, k.each(["#24507a", "#a8322c", "#2f6a4f"]), 0, -D / 2 - .2125, 2.02, W * .92)
    top = H + .016
    g = np.random.default_rng(k.seed)
    for r in range(3):                                                                     # steps along the front
        y, z = -.24 + .20 * r, top + .15 * r
        if r:
            k.box((0, y, z - .075), (W - .06, .20, .15), trim, .003, grain=0)
        m = (13, 11, 9)[r] if not k.lod else (6, 5, 4)[r]
        what = ("car", "mug", "bridge")[(r + n) % 3]
        for i in range(m):
            x = (i - (m - 1) / 2) * (W - .22) / (m - 1)
            c = g.choice(["#a8322c", "#24507a", "#2f6a4f", "#e0a83a", "#ece4cc", "#1f2226"])
            with k.at(x, y - .02, z, rz=g.normal(0, 7)):
                if what == "mug":
                    k.lathe([(0, 0), (.036, 0), (.038, .004), (.038, .092), (.034, .092), (.033, .01), (0, .01)], Mat("ceramic", c, .25, wear=0, dirt=0), 14 if not k.lod else 7)
                    k.tube(spline([(.036, 0, .075), (.062, 0, .070), (.062, 0, .028), (.036, 0, .022)], 3), .005, Mat("ceramic", c, .25, wear=0, dirt=0), 5, detail=True)
                elif what == "car":
                    b = Mat("paint", c, .35, wear=.1, dirt=0)
                    k.box((0, 0, .040), (.105, .042, .036), b, .003), k.box((0, 0, .074), (.112, .050, .008), Mat("paint", "#ece4cc", .4), .002), k.box((0, 0, .062), (.095, .036, .016), Mat("wood", "#7a4a28", .5), .001)
                    k.box((0, 0, .012), (.085, .034, .020), BLACK, .002)
                else:
                    b = Mat("paint", "#b8402a", .45, wear=.1, dirt=0)
                    for s in (-1, 1):
                        k.box((s * .032, 0, .055), (.010, .016, .11), b, .001)
                    k.box((0, 0, .032), (.125, .016, .007), b, .001), k.tube([(q, 0, .042 + .062 * (abs(q) / .032 if abs(q) < .032 else max(0, 1 - (abs(q) - .032) / .03)) ** 2) for q in np.linspace(-.062, .062, 13)], .0022, b, 4, detail=True), k.box((0, 0, .003), (.13, .034, .006), Mat("wood", "#4a3424", .6), .001)
    for i in range(6 if not k.lod else 3):                                                  # caps along the edge of the roof
        x = -W / 2 + .16 + i * (W - .32) / (5 if not k.lod else 2)
        c = ("#1f2a44", "#8a2a24", "#2a2c2e", "#2f5a44", "#c8b48a", "#24507a")[(i + n) % 6]
        with k.at(x, -D / 2 + .02, 1.80, rx=62, rz=g.normal(0, 5)):
            a = np.linspace(0, math.pi / 2, 6)
            warped(k, "lathe", lambda V: V * [.95, 1.12, 1], np.column_stack([.090 * np.cos(a), .10 * np.sin(a)]), Mat("canvas", c, .95, wear=0), 16 if not k.lod else 8)
            k.grid(lambda u, v: np.column_stack([(u - .5) * .165, -.095 - .075 * v * np.sqrt(np.clip(1 - (2 * u - 1) ** 2 * .75, 0, 1)), .006 - .016 * (2 * u - 1) ** 2]), 8, 2, Mat("canvas", c, .95, wear=0), thick=.003)
            words(k, ("SF", "415", "BAY")[i % 3], "ArchivoBlack", .030, "#ece4cc", 0, -.094, .052, .07) if not k.lod else None
    for s in (-1, 1):                                                                      # scarves at both ends
        for i in range(3 if not k.lod else 2):
            c = ("#a8322c", "#e0a83a", "#3a7a8a", "#6a4a7a", "#d8d0bc", "#2f6a4f")[(i + 3 * (s > 0) + n) % 6]
            y0 = -.24 + .22 * i
            k.grid(lambda u, v: np.column_stack([s * (W / 2 + .04) + s * .018 * np.sin(u * 14 + i) * (.4 + v), y0 + (u - .5) * (.15 + .04 * v), 1.86 - v * (.72 + .05 * i)]), 14 if not k.lod else 5, 5, Mat("fleece", c, .98, wear=0, dirt=0), thick=.004)
        k.tube([(s * (W / 2 + .04), -D / 2, 1.87), (s * (W / 2 + .04), D / 2, 1.87)], .007, CHROME, 6)
    price(k, k.each(["MUGS $9", "MAGNETS 3 FOR $10", "CAPS $15"]), W * .30, -D / 2 - .06, H - .10, .30, .13)


@kind("bucket_drums", 3, {}, "market", scale=(1, 1), budget=7600, coarse=1200)
def bucket_drums(k):
    """somebody plays on what the building trade throws away: buckets upside down, a pot, two lids on a stand, a crate to sit on, a bucket with notes in it"""
    n = k.n
    g = np.random.default_rng(k.seed)
    cols = k.each([["#e8e6de", "#e07a24", "#e8e6de", "#2f6fa8"], ["#d8c02a", "#e8e6de", "#c23a2c", "#e8e6de", "#1f2022"], ["#e8e6de", "#e8e6de", "#e07a24"]])

    def pail(x, y, c, up=False, tilt=0, r=.150, h=.37):
        with k.at(x, y, 0 if not tilt else .05, rx=tilt, rz=g.uniform(0, 360)):
            m = Mat("plastic", c, .45, wear=.9, dirt=.5)
            p = [(r, 0), (r + .006, .004), (r + .006, .022), (r, .026), (r + .004, .060), (r + .004, .075), (r - .002, .078), (r * .88, h), (r * .86, h + .003), (0, h + .001)]
            if up:
                p = [(0, .002), (r * .86, 0), (r * .88, .004), (r - .002, h - .078), (r + .004, h - .075), (r + .004, h - .06), (r, h - .026), (r + .006, h - .02), (r + .006, h), (r - .004, h), (r * .85, .01), (0, .012)]
            k.lathe(p, m, 26 if not k.lod else 12)
            if not up:
                k.lathe([(0, h + .0035), (.055, h + .003)], Mat("plastic", "#5a5650", .7, wear=0, dirt=.8), 14, detail=True)          # where the sticks land
    pts = [(-.44, .02), (-.17, -.20), (.17, -.20), (.44, .02), (.60, .34)]
    for (x, y), c in zip(pts, cols):
        pail(x, y, c, tilt=g.uniform(4, 9) if abs(x) < .3 else 0)
    with k.at(.02, .62, 0, rz=12):                                                          # the crate
        m = Mat("plastic", k.each(["#2f5a9a", "#c23a2c", "#2a2c2e"]), .5, wear=.8, dirt=.5)
        for i in range(4):
            k.tube([(s * .16, t * .16, .02 + i * .085) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))], .010, m, 5, closed=True)
        for i in range(12):
            a = i % 3 - 1
            x, y = [(a * .13, -.16), (.16, a * .13), (a * .13, .16), (-.16, a * .13)][i // 3]
            k.box((x, y, .15), (.030 if i // 3 in (0, 2) else .008, .008 if i // 3 in (0, 2) else .030, .29), m, .001)
        k.box((0, 0, .29), (.33, .33, .012), m, .002), k.pillow((0, 0, .315), (.32, .32, .04), Mat("fleece", "#6a5a4a", .98, wear=0, dirt=.4), .015, (3, 3, 1))
    for s, h in ((-1, .72), (1, .60))[: 2 if n != 2 else 1]:                                 # pot lids on stands
        x, y = s * .72, .10 + .14 * (s > 0)
        for a in (0, 2.1, 4.2):
            k.tube([(x, y, .22), (x + .20 * math.cos(a), y + .20 * math.sin(a), .008)], .007, CHROME, 5)
        k.tube([(x, y, .18), (x, y, h + .02)], .007, CHROME, 6)
        with k.at(x, y, h, rx=8 * s, ry=6):
            k.lathe([(0, .030), (.05, .028), (.13, .004), (.150, 0), (.150, -.002), (.05, .025), (0, .027)], Mat("steel", "#b8b4a4", .3, wear=.7, dirt=.4), 26 if not k.lod else 12)
    for i, (x, y, rz) in enumerate(((-.10, -.12, 28), (.12, -.10, 152))):                   # sticks
        with k.at(x, y - .02, .395, rz=rz):
            k.tube([(-.20, 0, .004), (.17, 0, .010), (.20, 0, .010)], [.0072, .0062, .004], Mat("wood", "#d8b888", .6, wear=.3), 7)
    pail(-.10, -.72, k.each(["#e8e6de", "#2f6fa8", "#e8e6de"]), True, r=.13, h=.30)
    with k.at(-.10, -.72, 0):
        with k.at(0, -.1235, .15, rx=3):
            words(k, "TIPS", "PermanentMarker", .05, "#1c1e20" if n != 1 else "#f4f0e4", 0, -.0055, 0, .105)
        for i in range(9 if not k.lod else 3):
            with k.at(g.normal(0, .045), g.normal(0, .045), .06 + .012 * i, rx=g.uniform(-40, 40), ry=g.uniform(-30, 30), rz=g.uniform(0, 180)):
                k.box((0, 0, 0), (.13, .056, .0012), Mat("paper", "#9aa888", .85, wear=.3, dirt=.2), .0002)


@kind("book_table", 3, {}, "market", scale=(1, 1), budget=8400, coarse=1500)
def book_table(k):
    """used books on a table and in crates under it, spines up; a card says what each costs"""
    n = k.n
    W, D, H = 1.80, .72, .74
    fold_table(k, W, D, H, Mat("wood", "#8a6a48", .8, wear=.5, dirt=.4) if n != 1 else Mat("plastic", "#e4e2da", .6, wear=.3, dirt=.3))
    if n == 2:
        k.grid(lambda u, v: np.column_stack([(u - .5) * (W + .02), -D / 2 - .010 - .010 * np.sin(u * 44) * v, H + .003 - .44 * v]), 60 if not k.lod else 14, 3, Mat("canvas", "#5a3a2c", .95, wear=0, dirt=.3), thick=.002), k.box((0, 0, H + .002), (W + .02, D + .02, .004), Mat("canvas", "#5a3a2c", .95, wear=0, dirt=.3), .001)
    g = np.random.default_rng(k.seed)
    nx = 8 if not k.lod else 5
    for r in range(3 if not k.lod else 2):                                                  # face up in rows, some on piles
        for i in range(nx):
            x, y = -W / 2 + .10 + i * (W - .2) / (nx - 1), -D / 2 + .13 + r * (.235 if not k.lod else .34)
            m = int(g.integers(1, 4)) if not k.lod else 1
            z = H + .004
            for j in range(m):
                t = g.uniform(.014, .034)
                with k.at(x + g.normal(0, .006), y + g.normal(0, .006), z, rz=g.normal(0, 5)):
                    with k.at(0, 0, 0, rx=0):
                        if j < m - 1:
                            k.box((0, 0, t / 2), (.135, .205, t * .82), Mat("paper", "#e6dcc4", .9, wear=0, dirt=.2), .001), k.box((0, 0, t - .001), (.140, .210, .002), Mat("paper", g.choice(["#8a2f2a", "#2f4a6a", "#4a5a3a", "#c8a04a", "#2a2624"]), .6, wear=.4), .0004, detail=True)
                        else:
                            book(k, int(g.integers(24)), .140, .210, t, 0, 0, 0)
                z += t + .001
    for i in range(3):                                                                     # crates under the table with the cheap ones
        x = -.56 + .56 * i
        k.box((x, -.12, .012), (.46, .34, .014), WOOD, .002, grain=0)
        for s in (-1, 1):
            for q in range(3):
                k.box((x, -.12 + s * .17, .05 + .075 * q), (.46, .010, .062), WOOD.but(tint=WOOD.tint * k.u(.85, 1.1)), .001, grain=0)
            k.box((x + s * .225, -.12, .12), (.014, .33, .22), WOOD, .001, grain=2)
        m = 11 if not k.lod else 5
        for j in range(m):
            h = g.uniform(.17, .215)
            k.box((x - .20 + .40 * (j + .5) / m, -.12 + g.normal(0, .01), .02 + h / 2), (.40 / m * .92, .14, h), Mat("paper", g.choice(["#8a2f2a", "#2f4a6a", "#4a5a3a", "#c8a04a", "#2a2624", "#e4dcc4", "#6a4a6a", "#3a7a7a", "#b8602c"]), .6, wear=.5, dirt=.2), .001)
    price(k, k.each(["BOOKS $2", "PAPERBACKS $1", "TAKE 3 PAY 2"]), W * .36, -D / 2 + .02, H + .075, .26, .14, rx=-12), price(k, "BOXES 50c", 0, -.30, .30, .26, .09, "#e8d8a8")


@kind("incense_table", 3, {}, "market", scale=(1, 1), budget=8000, coarse=1200)
def incense_table(k):
    """bundles of incense in tall glasses, little bottles of oil in rows, jars of butter and soaps on printed cloth"""
    n = k.n
    W, D, H = 1.50, .66, .74
    a, b = (lin(c) for c in k.each([("#7a2a1c", "#e0a02c"), ("#1f4a4a", "#d8c49a"), ("#3a2450", "#c86a3a")]))
    skirt(k, W, D, H, Mat("canvas", k.each(["#7a2a1c", "#1f4a4a", "#3a2450"]), .95, wear=0, dirt=.15), seed=n)
    top = H + .008
    st = lambda u, v: np.where((((v * 9).astype(int) % 3 == 1) ^ (((u * 30).astype(int) % 5 == 0) & ((v * 9).astype(int) % 3 == 1)))[:, None], b, a)  # noqa: E731
    k.grid(lambda u, v: np.column_stack([(u - .5) * (W - .04), (v - .5) * .30 - .12, top + .002 + 0 * u]), 60 if not k.lod else 12, 9, Mat("canvas", "#ffffff", .95, wear=0, dirt=.1), tint=st, solid=False)
    g = np.random.default_rng(k.seed)
    for i in range(11 if not k.lod else 5):                                                 # incense
        x = -W / 2 + .11 + i * (W - .22) / (10 if not k.lod else 4)
        k.lathe([(0, 0), (.028, 0), (.030, .14), (.027, .14), (.025, .008), (0, .008)], glaze("#9ab0a8"), 14 if not k.lod else 7, c=(x, .24, top))
        c = lin(("#6a3a24", "#3a2a24", "#8a5a2c", "#5a2a3a", "#4a4a2c")[i % 5])
        for j in range(12 if not k.lod else 3):
            q, r = g.uniform(0, TAU), .020 * math.sqrt(g.random())
            p = np.array([x + r * math.cos(q), .24 + r * math.sin(q), top + .01])
            k.tube([p, p + [r * math.cos(q) * .9 + g.normal(0, .003), r * math.sin(q) * .9, .27]], .0021 if not k.lod else .008, Mat("wood", c, .95, wear=0, dirt=0), 4)
    for r in range(3 if not k.lod else 1):                                                  # oils
        for i in range(15 if not k.lod else 9):
            x, y = -W * .30 + (i - 7) * .042 * (1 if not k.lod else 2), .10 - .045 * r
            c = g.choice(["#c8902c", "#8a4a1c", "#d8c07a", "#6a7a3a", "#a83a2c", "#e4dcb0"])
            x += .26
            k.lathe([(0, 0), (.0115, 0), (.0115, .042), (.006, .048), (0, .048)], glaze(c, .1), 8 if not k.lod else 5, c=(x, y, top)), k.lathe([(0, .048), (.0075, .048), (.0075, .066), (0, .067)], BLACK, 7, c=(x, y, top), detail=True)
    for i in range(6 if not k.lod else 3):                                                  # jars
        x, y = -W / 2 + .12 + (i % 3) * .095, .06 - .10 * (i // 3)
        k.lathe([(0, 0), (.040, 0), (.041, .05), (0, .05)], Mat("plastic", "#ece2b8", .4, wear=0), 14 if not k.lod else 7, c=(x, y, top)), k.lathe([(0, .068), (.042, .068), (.043, .05), (0, .05)], Mat("plastic", "#2a2624" if n else "#c8a04a", .4), 14 if not k.lod else 7, c=(x, y, top))
    for i in range(14 if not k.lod else 5):                                                 # soaps on the cloth
        x, y = -W * .10 + (i % 7) * .10 * (1 if not k.lod else 1.4), -.10 - .09 * (i // 7)
        with k.at(x, y, top + .018, rz=g.normal(0, 8)):
            k.pillow((0, 0, 0), (.078, .052, .030), Mat("plastic", g.choice(["#1c1a18", "#c8a86a", "#8a9a5a", "#e4d8c0", "#b86a4a"]), .6, wear=.2, dirt=0), .006, (2, 2, 1))
    price(k, k.each(["OILS $8  2 FOR $15", "INCENSE $1 A STICK", "SHEA BUTTER $10"]), W * .33, -D / 2 + .05, top + .055, .26, .10, rx=-14)
