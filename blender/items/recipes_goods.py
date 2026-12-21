"""More that stands behind the glass, for the kinds of shops whose windows had little: laundries, barbers, galleries, corner stores, bars, books and records. The front looks at the street (-y)."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import book, can, lump

WIN = {"shop_window": 2}
CHROME = Mat("steel", "#b9bbbd", .18, wear=.05, dirt=.1)
BRASS = Mat("steel", "#c09a50", .28, wear=.1, dirt=.2)
BLACK = Mat("plastic", "#1a1b1d", .45, wear=.1, dirt=.15)
OAK = Mat("wood", "#b08a5c", .55, wear=.15, dirt=.15)
PALE = Mat("wood", "#cdb48c", .6, wear=.1, dirt=.1)
WHITE = Mat("ceramic", "#e9e6de", .2, wear=0, dirt=.1)


def words(k, text, font, size, c, x, y, z, width=None, detail=False, glow=False, deep=.0015):
    with k.at(x, y, z, rx=90):
        k.letters(text, font, size, deep, Mat("paint", c, .45, wear=.1, dirt=.1, glow=glow), width=width, detail=detail)


def tag(k, a, b, x, y, z, w=.2, c="#f3efe2"):
    """a price written by hand on a card"""
    dark = c == "#262a2d"
    with k.at(x, y, z, rz=k.u(-3, 3)):
        k.box((0, 0, 0), (w, .003, w * .68), Mat("paper", c, .8, wear=0, dirt=.05), 0)
        words(k, a, "CaveatBrush", w * .21, "#f0eee6" if dark else "#1b1b1b", 0, -.0018, w * .15, w * .9, deep=.0004)
        words(k, b, "PermanentMarker", w * .22, "#e6c35a" if dark else "#c41e1a", 0, -.0018, -w * .14, w * .84, deep=.0004)


def disc(k, r, m, c, seg=24, dome=0.0):
    """a round thing on a front that faces -y"""
    with k.at(*c, rx=90):
        k.lathe([(0, dome), (r * .5, dome * .8), (r, 0)] if dome else [(0, .001), (r, .001), (r, 0)], m, seg, sharp=60)


def rags(k, c, r, seed, cols, n=9):
    """washing in a heap or behind the glass of a drum"""
    g = np.random.default_rng(seed)
    for i in range(n if not k.lod else 4):
        a, q = g.uniform(0, TAU), r * math.sqrt(g.uniform(0, .75))
        with k.warp(lump(r * .16, r * .5, seed + i)):
            k.pillow((c[0] + q * math.cos(a), c[1] + g.uniform(-.2, .2) * r, c[2] + q * math.sin(a) * .8), (r * g.uniform(.6, 1.1), r * .55, r * g.uniform(.4, .7)), Mat("fleece", cols[i % len(cols)], .95, wear=0, dirt=.05), .05, (5, 4, 3))


# ------------------------------------------------------------------ laundry
@kind("dryer_bank", 4, WIN, "laundry", scale=(1, 1), budget=7000, coarse=420, lit=True)
def dryer_bank(k):
    """two machines over each other, as they stand along the back wall of a laundry"""
    c = Mat("paint", k.each(["#dcdad2", "#b9bdc0", "#d8a53a", "#6f9a9c"]), .35, 1.0 if k.n == 1 else 0, wear=.1, dirt=.2)
    W, H, D = .80, 1.98, .55
    k.box((0, 0, H / 2 + .02), (W, D, H - .04), c, .012, (2, 1, 5)), k.box((0, .02, .03), (W - .04, D - .06, .06), BLACK, .002)
    f = -D / 2
    cols = ["#c8432c", "#e9e4d8", "#2f4f7a", "#7a9a6a", "#d9a43a", "#3a3a40", "#c9a0b0"]
    for j in range(2):
        z = .56 + j * .93
        with k.at(0, f, z, rx=90):
            k.lathe(fillet([(.235, 0), (.31, 0), (.31, .03), (.29, .042), (.245, .03), (.235, .005)], .006), CHROME, 32, sharp=60)
        disc(k, .236, Mat("ceramic", "#0d0f12", .05, wear=0, dirt=.05), (0, f - .006, z), 28)
        if k.r.random() < .75:
            rags(k, (0, f - .010, z - .07), .15, k.n * 7 + j, cols[(k.n + j) % 3:], 7)
        k.box((.292, f - .045, z), (.03, .022, .12), CHROME, .005)
        k.box((-.02, f - .008, z + .375), (.70, .018, .085), BLACK if k.n != 2 else Mat("paint", "#4a3524", .4), .004)
        k.box((-.20, f - .0185, z + .375), (.12, .004, .040), Mat("plastic", lin("#c8f0b0") * [.4, .5, .35], .2, wear=0, dirt=0, glow=True), .001)
        words(k, f"{k.r.integers(4, 48)}", "ArchivoBlack", .026, "#0f1c10", -.20, f - .0207, z + .375, detail=True)
        for i in range(4):
            disc(k, .011, Mat("plastic", ["#d9d6cc", "#c8432c", "#d9d6cc", "#3f7a4c"][i], .4), (.02 + i * .045, f - .018, z + .375), 10, .005)
        k.box((.27, f - .020, z + .375), (.07, .012, .055), CHROME, .003), k.box((.27, f - .027, z + .375), (.004, .003, .028), BLACK, 0, detail=True)
    words(k, k.each(["DRY  6 MIN 25c", "DRY  6 MIN 25c", "HOT AIR", "TUMBLE DRY"]), "Inter", .032, "#3a3f44", 0, f - .0010, 1.955 - .005, .7, detail=True)


@kind("laundry_cart", 4, WIN | {"kerb_bulk": 1}, "laundry", scale=(1, 1), budget=5000, coarse=420)
def laundry_cart(k):
    """a wire basket on castors with a bar for shirts, with washing in it"""
    W, D, z0, h = .72, .48, .42, .40
    for s in (-1, 1):
        for t in (-1, 1):
            x, y = s * W * .44, t * D * .42
            k.tube([(x, y, .10), (x, y, z0)], .011, CHROME, 7), k.box((x, y, .085), (.03, .022, .04), CHROME, .003)
            with k.at(x + .012, y, .042, rx=90):
                k.lathe(fillet([(0, -.011), (.042, -.011), (.042, .011), (0, .011)], .003), Mat("rubber", "#3a3b3d", .7, wear=.2, dirt=.4), 14)
    ring = lambda w, d, z: [(x, y, z) for x, y in rrect(w, d, .05, 3)]  # noqa: E731
    for i, z in enumerate((z0, z0 + h * .5, z0 + h)):
        q = 1 + .06 * i
        k.tube(ring(W * q, D * q, z), .006 if i < 2 else .009, CHROME, 6, closed=True)
    n = 9 if not k.lod else 4
    for i in range(n + 1):
        x = (i / n - .5) * (W - .06)
        for s in (-1, 1):
            k.tube([(x, 0, z0), (x, s * D / 2, z0), (x * 1.12, s * D / 2 * 1.12, z0 + h)], .0028, CHROME, 4, up=(1, 0, 0), detail=i % 2 == 1)
    for i in range(1, 6):
        y = (i / 6 - .5) * D
        for s in (-1, 1):
            k.tube([(s * W / 2, y, z0), (s * W / 2 * 1.12, y * 1.12, z0 + h)], .0028, CHROME, 4, up=(0, 1, 0), detail=True)
    if k.n != 2:
        for s in (-1, 1):
            k.tube([(s * W * .5, 0, z0), (s * W * .5, 0, 1.72)], .010, CHROME, 8)
        k.tube([(-W * .62, 0, 1.72), (W * .62, 0, 1.72)], .012, CHROME, 8)
    cols = [["#e9e6de", "#cfd8dc", "#e9e6de"], ["#c8432c", "#2f4f7a", "#d9a43a"], ["#7a9a6a", "#e4dcc8", "#4a4d52"], ["#6a4a7a", "#c9a0b0", "#e9e4d8"]][k.n]
    rags(k, (0, 0, z0 + .20), .30, k.n + 3, cols, 13), rags(k, (0, 0, z0 + h * .9), .24, k.n + 11, cols[::-1], 9)
    if k.n in (0, 3):  # shirts on hangers
        for i in range(5 if not k.lod else 3):
            x = -.26 + i * (.13 if not k.lod else .26)
            m = Mat("canvas", ["#e9e6de", "#a9c0d4", "#e9e6de", "#d9c9c9", "#3a4a63"][i], .9, wear=0, dirt=.05, cut=False)
            k.tube([(x, 0, 1.70), (x, 0, 1.655)], .002, CHROME, 4, detail=True)
            with k.warp(lump(.02, .16, i * 5)):
                k.loft([np.column_stack([x + t * np.cos(np.linspace(0, TAU, 14, endpoint=False)), w * np.sin(np.linspace(0, TAU, 14, endpoint=False)), np.full(14, z)]) for z, w, t in ((1.65, .05, .012), (1.60, .17, .018), (1.52, .215, .022), (1.25, .20, .024), (.98, .215, .020))], m, sharp=80)


@kind("shell_chairs", 5, WIN, "seat", scale=(1, 1), budget=5200, coarse=460)
def shell_chairs(k):
    """moulded chairs on one beam, where people wait for the machines"""
    n = k.each([3, 4, 3, 2, 4])
    cols = k.each([["#d9702a"], ["#2f6f9a", "#d8a53a"], ["#b9b4a4"], ["#3f7a5a"], ["#c8432c", "#d9d4c6", "#2f6f9a", "#d8a53a"]])
    P = .56
    k.box((0, .05, .36), (n * P - .06, .05, .05), Mat("steel", "#3a3c3f", .4, wear=.1, dirt=.3), .004)
    for s in (-1, 1):
        x = s * (n * P / 2 - .30)
        k.box((x, .05, .19), (.045, .045, .34), CHROME, .004), k.beam((x, -.20, .018), (x, .30, .018), .05, .03, CHROME, bev=.006)
    a = np.array([(-.20, .455), (-.215, .435), (-.17, .425), (-.03, .405), (.10, .405), (.165, .44), (.195, .56), (.215, .70), (.235, .80), (.245, .82)])
    for i in range(n):
        m = Mat("plastic", cols[i % len(cols)], .32, wear=.2, dirt=.2)

        def shell(u, v, x0=(i - (n - 1) / 2) * P):
            t = v * (len(a) - 1)
            y, z = np.interp(t, range(len(a)), a[:, 0]), np.interp(t, range(len(a)), a[:, 1])
            w = np.interp(v, (0, .12, .5, .75, .92, 1), (.19, .22, .23, .21, .17, .13))
            q = 2 * u - 1
            cup = np.abs(q) ** 2.6
            back = np.clip((v - .5) * 4, 0, 1)
            return np.column_stack([x0 + q * w, y - cup * .07 * back, z + cup * .055 * (1 - back)])
        k.grid(shell, 12, 22, m, thick=.007, sharp=70)


# ------------------------------------------------------------------ barber
@kind("barber_station", 3, WIN, "barber", scale=(1, 1), budget=7000, coarse=460, lit=True)
def barber_station(k):
    """a counter with a mirror between two lights, bottles, combs in blue water"""
    w = k.each([OAK, Mat("wood_finish", "#4a2a1c", .4, wear=.1, dirt=.1), Mat("paint", "#e4e0d6", .4, wear=.1, dirt=.1)])
    top = k.each([Mat("ceramic", "#2a2c2e", .15), Mat("ceramic", "#d9d3c4", .2), Mat("steel", "#b9bbbd", .3)])
    k.box((0, .05, .41), (1.22, .38, .82), w, .006, (4, 1, 3), grain=2), k.box((0, .04, .84), (1.28, .44, .035), top, .005)
    for i in range(3):
        k.box((-.40 + i * .40, -.143, .62), (.37, .012, .26), w.but(tint=w.tint * .92), .004, grain=0), k.tube([(-.46 + i * .40, -.165, .66), (-.34 + i * .40, -.165, .66)], .006, BRASS, 7)
    k.box((0, .22, 1.42), (.86, .03, 1.02), w, .010, (3, 1, 3), grain=2), k.box((0, .203, 1.42), (.78, .004, .94), Mat("steel", "#cfd6da", .04, wear=0, dirt=.05), 0)
    for s in (-1, 1):
        if k.n == 1:
            for j in range(5):
                k.lathe([(0, .055), (.03, .035), (.036, .01), (.02, -.012), (0, -.012)][::-1], Mat("ceramic", lin("#ffe6b8") * [.6, .5, .36], .2, wear=0, dirt=0, glow=True), 14, c=(s * .50, .16, 1.02 + j * .20), sharp=90)
            k.box((s * .50, .21, 1.42), (.09, .04, 1.02), w, .005, grain=2)
        else:
            k.box((s * .49, .20, 1.42), (.055, .05, .86), Mat("ceramic", lin("#fff2dc") * [.55, .5, .42], .3, wear=0, dirt=0, glow=True), .02), k.box((s * .49, .225, 1.42), (.07, .02, .92), CHROME, .004)
    g = k.r
    x = -.56
    while x < .54:
        t = g.integers(5)
        y = g.uniform(-.06, .08)
        if t == 0:  # combs in blue water
            k.lathe(fillet([(0, 0), (.045, 0), (.045, .19), (.05, .20), (0, .20)], .004), Mat("ceramic", "#2f7fb8", .06, wear=0, dirt=.05), 18, c=(x, y, .858)), k.lathe([(.047, .20), (.047, .22), (.012, .235), (.012, .255), (0, .255)], CHROME, 16, c=(x, y, .858))
        elif t in (1, 2):
            h, r = g.uniform(.13, .22), g.uniform(.022, .034)
            k.lathe(fillet([(0, 0), (r, 0), (r, h * .72), (r * .4, h * .82), (r * .4, h), (0, h)], [0, .004, .008, .003, .002, 0]), Mat("plastic", k.pick("#1d1f22 #c8452c #e6dfcc #3f7a5a #d8a53a #7a4a2a"), .2, wear=0, dirt=.05), 14, c=(x, y, .858))
        elif t == 3:  # towels
            for j in range(3):
                k.pillow((x + .04, y + .02, .888 + j * .042), (.17, .20, .045), Mat("fleece", k.each(["#e9e6de", "#2a2c30", "#c9b8a0"]), .95, wear=0, dirt=.05), .02, (4, 4, 2))
            x += .10
        else:
            k.box((x, y, .885), (.05, .15, .05), BLACK, .012), k.box((x, y - .09, .885), (.044, .03, .018), CHROME, .002)
        x += g.uniform(.11, .17)


# ------------------------------------------------------------------ gallery
@kind("easel_painting", 8, WIN, "art", scale=(1, 1), budget=3600, coarse=300)
def easel_painting(k):
    """a picture on an easel, every look another picture"""
    m = k.each([OAK, Mat("wood_finish", "#3a251a", .45, wear=.1), PALE, BLACK])
    for s in (-1, 1):
        k.beam((s * .36, -.06, 0), (s * .07, .12, 1.82), .045, .022, m, (0, 1, 0), .003)
    k.beam((0, .58, 0), (0, .12, 1.70), .040, .022, m, (0, 1, 0), .003), k.beam((0, -.02, .25), (0, .13, 1.95), .045, .02, m, (0, 1, 0), .003)
    k.box((0, -.045, .74), (.78, .09, .028), m, .004, grain=0), k.box((0, .045, .52), (.52, .02, .045), m, .003, grain=0)
    w, h = .84, 1.075
    fr = k.each([Mat("wood_finish", "#c9a45a", .35, .3), BLACK, None, Mat("wood", "#d8c4a0", .6), None, Mat("wood_finish", "#4a2a1c", .4), BLACK, None])
    with k.at(0, -.040, .756, rx=-7):
        k.box((0, 0, h / 2), (w, .034, h), Mat("canvas", "#e6e1d4", .9, wear=0, dirt=.05, cut=False), .002)
        k.decal(f"art_{k.n}", (0, -.0175, h / 2), (0, -1, 0), w=w - .004, h=h - .004, flat=True, wear=0, dirt=.03, rough=.55)
        if fr:
            t = .05
            for s in (-1, 1):
                k.box((s * (w / 2 + t / 2 - .006), -.006, h / 2), (t, .055, h + 2 * t - .012), fr, .008, grain=2), k.box((0, -.007, h / 2 + s * (h / 2 + t / 2 - .006)), (w - .01, .053, t), fr, .008, grain=0)


@kind("small_bronze", 6, WIN, "art", scale=(1, 1), budget=5200, coarse=420)
def small_bronze(k):
    """something abstract, a head or a bird, on a white block"""
    k.box((0, 0, .50), (.36, .36, 1.0), Mat("paint", "#ebe8e0", .6, wear=.1, dirt=.15), .003)
    k.box((0, 0, 1.012), (.24, .20, .024), k.each([Mat("wood_finish", "#2a1c14", .3), Mat("concrete", "#3a3b3d", .3), OAK]), .002)
    m = k.each([Mat("steel", "#6a4a2a", .32, wear=.2, dirt=.2), Mat("concrete", "#d9d4c8", .5, wear=0, dirt=.1), Mat("steel", "#c3c7c8", .12, wear=0, dirt=.05), Mat("rust", "#7a3f22", .8, wear=0), Mat("ceramic", "#1f4f8a", .1, wear=0, dirt=.05), Mat("steel", "#8a6a3a", .25, wear=.1, dirt=.2)])
    with k.at(0, 0, 1.024):
        if k.n == 0:  # a long head
            k.loft([np.column_stack([a * np.cos(np.linspace(0, TAU, 22, endpoint=False)), y + b * np.sin(np.linspace(0, TAU, 22, endpoint=False)) * np.where(np.sin(np.linspace(0, TAU, 22, endpoint=False)) < 0, 1 + n * np.exp(-(np.cos(np.linspace(0, TAU, 22, endpoint=False)) / .18) ** 2), 1), np.full(22, z)])
                    for z, a, b, y, n in ((0, .045, .045, .02, 0), (.08, .042, .045, .02, 0), (.10, .055, .075, -.0, 0), (.15, .070, .092, -.0, .02), (.20, .076, .095, 0, .22), (.24, .078, .096, .002, .10), (.30, .080, .100, .008, 0), (.36, .070, .088, .012, 0), (.40, .045, .058, .014, 0), (.415, .008, .01, .014, 0))], m, sharp=100)
        elif k.n == 1:  # a pierced stone
            t = np.linspace(0, TAU, 30, endpoint=False)
            k.tube(np.column_stack([.12 * np.cos(t), .03 * np.sin(2 * t), .20 + .145 * np.sin(t)]), .055 + .022 * np.sin(t * 2 + .6), m, 16, closed=True, up=(0, 1, 0), sharp=100, simplify=False)
        elif k.n == 2:  # a bird going up
            t = np.linspace(0, 1, 24)
            k.tube(np.column_stack([.05 * np.sin(t * 2.4), 0 * t, .02 + .52 * t]), .012 + .038 * np.sin(np.pi * np.clip(t, 0, .93)) ** 1.2, m, 18, sharp=100, simplify=False)
        elif k.n == 3:  # plates
            for i in range(5):
                with k.at((i - 2) * .035, 0, .02 + .03 * i, rz=i * 24, ry=6 * i - 12):
                    k.box((0, 0, .13), (.14 - .012 * i, .010, .26), m, .002)
        elif k.n == 4:  # a vase that isn't one
            with k.warp(lambda P: P + np.column_stack([.03 * np.sin(P[:, 2] * 14), 0 * P[:, 0], 0 * P[:, 0]])):
                k.lathe([(0, .0), (.06, 0), (.105, .09), (.09, .17), (.035, .24), (.03, .29), (.055, .34), (.05, .34), (.02, .29), (0, .28)], m, 30, sharp=90)
        else:  # three people arm in arm
            for i in (-1, 0, 1):
                k.lathe([(0, 0), (.022, 0), (.03, .12), (.040, .20), (.030, .235), (.010, .245), (0, .247)], m, 14, c=(i * .065, .0, 0), sy=.7, sharp=80), k.lathe([(.021 * math.sin(a), .021 - .021 * math.cos(a)) for a in np.linspace(0, math.pi, 8)], m, 12, c=(i * .065, -.004, .25 + .01 * (i == 0)), sharp=100)
            k.tube(spline([(-.11, 0, .13), (-.075, -.02, .20), (0, -.028, .205), (.075, -.02, .20), (.11, 0, .13)], 4), .010, m, 8)


# ------------------------------------------------------------------ corner store
@kind("can_pyramid", 4, WIN, "store", scale=(1, 1), budget=8000, coarse=380)
def can_pyramid(k):
    """cans piled up in the window, on a crate or a barrel"""
    h0 = .42
    if k.n % 2 == 0:
        k.box((0, 0, h0 / 2), (.62, .46, h0), Mat("wood", "#a8885c", .7, wear=.2, dirt=.2), .004, (3, 2, 2), grain=0)
    else:
        k.box((0, 0, h0 / 2), (.66, .48, h0), Mat("canvas", k.each(["#2f5a4a", "#a8322c", "#2f4f7a", "#d8a53a"]), .9, wear=0, cut=False), .01, (4, 3, 2))
    q = [int(i) for i in k.r.permutation(8)[:2]]
    R, dz = .033, .1225
    rows = 4 if not k.lod else 3
    for lv in range(rows):
        n = 6 - lv if rows == 4 else 5 - lv
        for j in range(2 if lv < 3 else 1):
            for i in range(n):
                x, y = (i - (n - 1) / 2) * R * 2.12, (-.07 + j * R * 2.12) + (0 if lv < 3 else R)
                r = k.r.uniform(-25, 25)
                if k.lod or j:  # those behind are plain
                    with k.at(x, y, h0 + lv * dz):
                        k.lathe([(0, 0), (R * .85, 0), (R, .012), (R, .106), (R * .82, .121), (0, .118)], CHROME, 10), k.wrap(f"can_{q[lv % 2]}", R, .013, .104, 10, 180 + r, 540 + r, metal=.3, rough=.3)
                else:
                    can(k, f"can_{q[lv % 2]}", x, y, h0 + lv * dz, rz=r - 90)
    tag(k, *k.each([("cold ones", "$2.50"), ("hazy ipa", "4 for $17"), ("ginger beer", "2 for $5"), ("small batch", "$3.75 ea")]), 0, -.264, h0 - .13, .24, k.each(["#f3efe2", "#262a2d", "#f6e34a", "#f3efe2"]))


@kind("chip_rack", 4, WIN, "store", scale=(1, 1), budget=8000, coarse=520)
def chip_rack(k):
    """bags of crisps on a wire rack"""
    c = Mat("paint", k.each(["#c8322c", "#26282b", "#e0a92c", "#2f6f9a"]), .4, wear=.2, dirt=.2)
    W, H = .66, 1.52
    for s in (-1, 1):
        k.tube([(s * W / 2, -.20, .02), (s * W / 2, .16, .02), (s * W / 2, .16, H), ], .009, c, 7)
    for x in np.linspace(-W / 2, W / 2, 7)[1:-1]:
        k.tube([(x, .16, .1), (x, .16, H)], .0035, c, 4, detail=True)
    k.box((0, .15, H + .08), (W + .02, .02, .20), c, .004), words(k, k.each(["CRUNCH", "GOLDEN TIDE", "SNACKS", "SALT & FOG"]), "ArchivoBlack", .075, "#f3ead0", 0, .1385, H + .085, W * .86)
    q = k.r.permutation(4)
    for lv in range(4):
        z = .14 + lv * .35
        k.tube([(-W / 2, .16, z), (-W / 2, -.17, z - .03), (W / 2, -.17, z - .03), (W / 2, .16, z)], .006, c, 6), k.tube([(-W / 2, -.17, z + .04), (W / 2, -.17, z + .04)], .005, c, 6)
        for x in np.linspace(-W / 2, W / 2, 6)[1:-1]:
            k.tube([(x, .16, z), (x, -.17, z - .03)], .003, c, 4, detail=True)
        for i in range(4):
            for j in range(2):
                if j and k.lod or k.r.random() < .12:
                    continue
                with k.at((i - 1.5) * .160 + k.u(-.006, .006), -.10 + j * .10, z - .012 + .02 * j, rx=-k.u(8, 16), rz=k.u(-7, 7)):
                    k.pillow((0, 0, .115), (.150, .060, .215), Mat("film", ["#c8432c", "#2f6f9a", "#d8a53a", "#3f7a4c"][q[(i + lv) % 4] % 4], .25, .3, wear=0, dirt=0), .028, (5, 2, 6), puff=.006)
                    if j == 0:
                        k.decal(f"chips_{q[(i + lv) % 4]}", (0, -.030, .115), (0, -1, 0), w=.140, nu=3, nv=4, wear=0, dirt=.03, rough=.25, reach=.04)


@kind("drink_fridge", 4, WIN | {"cafe_inside": 1}, "store", scale=(1, 1), budget=8000, coarse=620, lit=True)
def drink_fridge(k):
    """a tall fridge with its door gone from sight: lit shelves full of bottles"""
    c = Mat("paint", k.each(["#e4e2da", "#26282b", "#c8322c", "#2f5f7a"]), .35, wear=.15, dirt=.2)
    W, H, D, t = .72, 1.98, .62, .045
    k.box((0, .02, .10), (W, D - .04, .20), BLACK, .004)
    for s in (-1, 1):
        k.box((s * (W - t) / 2, 0, .20 + (H - .20) / 2), (t, D, H - .20), c, .006)
        k.box((s * (W / 2 - t - .012), -D / 2 + .05, 1.0), (.020, .02, 1.42), Mat("ceramic", lin("#f2f8ff") * [.55, .6, .65], .3, wear=0, dirt=0, glow=True), .004)
    k.box((0, D / 2 - .02, 1.1), (W - .02, .04, H - .24), Mat("plastic", "#dfe3e6", .4, wear=0, dirt=.05), .001), k.box((0, 0, H - .14), (W - .02, D, .28), c, .008), k.box((0, 0, .235), (W - .02, D - .02, .07), c, .004)
    name = k.each(["COLD ONES", "FOG CITY SODA", "ICE COLD", "SPRING & CO"])
    k.box((0, -D / 2 - .004, H - .145), (W - .07, .012, .20), Mat("plastic", lin(k.each(["#e9f2f6", "#f2d9a0", "#f6e4dc", "#dcecf2"])) * .55, .3, wear=0, dirt=0, glow=True), .003), words(k, name, "ArchivoBlack", .062, k.each(["#1f5f8a", "#8a2a1c", "#c8322c", "#1f4f5a"]), 0, -D / 2 - .0102, H - .145, W - .16)
    k.box((-W / 2 + .035, -D / 2 - .016, 1.02), (.022, .03, .50), CHROME, .006)
    # what one sees through the wall of a bottle, its cap, its label: two of a sort next to each other, the same sort behind
    DRINKS = [("#1a0b06", "#c8322c", 0), ("#c9d6d8", "#2f6fb0", 1), ("#c8641c", "#e9e6de", 3), ("#6a3410", "#d8a53a", 5), ("#b8b46a", "#3f8a4c", 2), ("#b9c4c4", "#1d1f22", 7), ("#8a1c2c", "#e9e6de", 6), ("#2a4a26", "#d8a53a", 4)]
    sorts = k.r.permutation(8)
    for lv in range(5):
        z = .285 + lv * .282
        k.box((0, 0, z - .005), (W - .10, D - .10, .008), CHROME, .001)
        cans = (lv + k.n) % 5 in (1, 3)
        n = 8 if not k.lod else 4
        for i in range(n):
            col, cap, lab = DRINKS[sorts[(lv * 3 + (i // 2 if not k.lod else i)) % 8]]
            x, r, h = (i - (n - 1) / 2) * (.592 / n), (.031 if not k.lod else .062) if not cans else (.0325 if not k.lod else .062), (.205, .225, .19)[(lv + i // 2) % 3]
            gap = k.r.random() < .14
            for j in range((3 if cans else 2) if not k.lod else 1):
                if j == 0 and gap:                                                          # the front one is sold
                    continue
                y = -.215 + j * .070
                if cans:
                    for s in range(2 if j < 2 else 1):
                        if j == 0 and s and k.r.random() < .3:
                            continue
                        with k.at(x + k.u(-.001, .001), y, z + s * .1225):
                            k.lathe([(0, 0), (r * .85, 0), (r, .012), (r, .106), (r * .82, .121), (0, .118)], CHROME, 9 if j == 0 else 6)
                            if j < 2:
                                k.wrap(f"can_{lab}", r, .012, .105, 8 if j == 0 else 5, 180, 360, metal=.3, rough=.3, wear=0, dirt=0)
                    continue
                with k.at(x + k.u(-.001, .001), y, z):
                    q = Mat("ceramic", col, .06, wear=0, dirt=.02)
                    P = [(0, 0), (r, 0), (r, h * .60), (r * .42, h * .86), (r * .42, h), (0, h)]
                    k.lathe(fillet(P, [0, .004, .02, .012, .002, 0]) if j == 0 and not k.lod else P, q, 10 if j == 0 else 6, sharp=60)
                    k.wrap(f"can_{lab}", r + .0004, h * .22, h * .56, 8 if j == 0 else 4, 180, 360, wear=0, dirt=0)
                    k.lathe([(r * .47, h - .022), (r * .47, h + .002), (0, h + .002)], Mat("plastic", cap, .4, wear=0, dirt=0), 8 if j == 0 else 5, detail=True)


@kind("soda_stack", 4, WIN | {"grocery": 1}, "store", scale=(1, 1), budget=3600, coarse=260)
def soda_stack(k):
    """cartons of drinks stacked in the window with a price on them"""
    pal = [("#c8322c", "#f3ead0", "CHERRY FIZZ"), ("#2f6fb0", "#eaf2f6", "BAY WATER"), ("#3f8a4c", "#f2e6c0", "LIME TIDE"), ("#d8862c", "#3a1a10", "OLD ROOT")]
    w, d, h = .40, .265, .125
    n = [(2, 5), (3, 3), (2, 4), (3, 4)][k.n]
    for x in range(n[0]):
        for z in range(n[1] - (x == n[0] - 1) * int(k.r.integers(0, 2))):
            a, b, t = pal[(k.n + (z // 2 if k.n % 2 else x)) % 4]
            with k.at((x - (n[0] - 1) / 2) * (w + .008) + k.u(-.008, .008), k.u(-.01, .01), z * (h + .001), rz=k.u(-2, 2)):
                k.box((0, 0, h / 2), (w, d, h), Mat("cardboard", a, .4, wear=.1, dirt=.1), .003, (2, 1, 1))
                k.box((0, -d / 2 - .0004, h * .5), (w * .94, .001, h * .34), Mat("paint", b, .4, wear=0, dirt=.05), 0), words(k, t, "ArchivoBlack", .027, a, 0, -d / 2 - .001, h * .5, w * .84, deep=.0008)
                k.box((-w * .36, -d / 2 - .0004, h * .84), (.055, .001, .020), Mat("paint", b, .4, wear=0), 0, detail=True)
    tag(k, *k.each([("12 pack", "$6.99"), ("any two", "2 for $11"), ("24 cans", "$9.99"), ("pick & mix", "3 for $15")]), 0, -d / 2 - .016, h * n[1] * .62, .23, k.each(["#f6e34a", "#f3efe2"]))


# ------------------------------------------------------------------ bar
GAME = {"r": "#e8402c", "y": "#f0c83c", "w": "#f2efe4", "b": "#3a7ad8", "g": "#4ab050", "o": "#f08a3a", "p": "#a05ad0", "n": "#1f2f6a", "d": "#4a4f5a", "c": "#5fc8d8"}
CRAB = ("rr      rr", "r r    r r", "rr      rr", " r wrrw r ", " rrrrrrrr ", "  rrrrrr  ", " r r  r r ")


def game(g):
    """32 by 24 dots of a game that never was"""
    G = [[" "] * 32 for _ in range(24)]

    def put(x, z, rows, c=None):
        for j, row in enumerate(rows):
            for i, q in enumerate(row):
                if q != " " and 0 <= x + i < 32 and 0 <= z + j < 24:
                    G[z + j][x + i] = c or q
    put(1, 0, ["w www w ww", ], None), put(24, 0, ["y yy yy"])                          # points
    if g == 0:  # a ferry under the moon
        for i in range(14):
            put((i * 11 + 3) % 32, 2 + i * 5 % 11, ["w"])
        put(22, 3, [" www ", "wwwww", "wwwww", "wwwww", " www "])
        put(0, 17, ["b" * 32, "n" * 32, "bbnnbbbnnnbbbbnnbbbnnnbbbbnnbbbb", "n" * 32, "nnnbbnnnnnbbbnnnnnnbbnnnnbbnnnnn"])
        put(6, 12, ["    rr   ", "  wwwwww ", "  wbwbww ", "ooooooooo", " ooooooo "])
    elif g == 1:  # tacos come down
        for i, (x, z) in enumerate(((3, 3), (12, 5), (22, 3), (7, 10), (17, 11), (26, 9))):
            put(x, z, [" ggg ", "yyyyy", "yyyyy"] if i % 3 else [" rgr ", "yyyyy", "yyyyy"])
        put(13, 18, [" www ", " www ", "  o  ", "bbbbb", " b b "]), put(0, 23, ["o" * 32])
    elif g == 2:  # a road into the fog
        for z in range(10, 24):
            w = 2 + (z - 10) * 1.05
            put(0, z, ["g" * 32 if z % 4 < 2 else " " * 32]), put(int(16 - w), z, ["d" * int(2 * w)]), put(15, z, ["ww"] if z % 4 < 2 else [])
        for z in (5, 7, 8, 9):
            put(z % 3 * 2, z, ["c" * (26 - z % 4 * 3)])
        put(12, 18, [" rrrr ", "rccccr", "rrrrrr", "d    d"])
    elif g == 3:  # crabs
        for i in range(3):
            put(1 + i * 11, 3, CRAB, None if i == 1 else "o")
        put(6, 12, CRAB, "p"), put(18, 12, CRAB, "p"), put(15, 20, [" w ", "www", "www"]), put(16, 16, ["y", "y"]), put(0, 23, ["y" * 32])
    else:  # down the hill
        for x in range(32):
            for z in range(int(8 + x * .42), 24):
                G[z][x] = "d" if z < 11 + x * .42 else "g"
        for x, c in ((2, "p"), (9, "y"), (16, "c")):
            put(x, int(3 + x * .42), [" ccc "] * 0 + ["  w  ", " www ", "wwwww", "wbwbw", "wwwww", "wbwbw"], None), put(x + 1, int(5 + x * .42), [c * 3])
        put(22, 12, ["  w ", " rr ", "rr r", " b  ", "b b ", "yyyy"])
    return G


@kind("arcade_cabinet", 5, WIN | {"cafe_inside": 1}, "game", scale=(1, 1), budget=6500, coarse=520, lit=True)
def arcade_cabinet(k):
    """an old game that still takes quarters; all games are invented"""
    name, c, a, g = k.each([("MOON FERRY", "#1f2a4a", "#e0b43c", 0), ("TACO PANIC", "#c8432c", "#f2d9a0", 1), ("FOG RUNNER", "#26282b", "#5fb8c8", 2), ("CRAB LORD", "#5a2f6a", "#f08a4a", 3), ("HILL BOMB", "#2f6a4a", "#f2e6c0", 4)])
    side = [(-.30, 0), (.36, 0), (.36, 1.74), (-.22, 1.76), (-.26, 1.55), (-.12, 1.47), (-.02, 1.08), (-.32, .97), (-.33, .86), (-.24, .78), (-.24, .10), (-.30, .08)]
    W = .66
    body = Mat("paint", c, .4, wear=.25, dirt=.2)
    for s in (-1, 1):
        with k.frame(np.array([[0, 0, 1, s * (W / 2) - .011], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
            k.prism(side, 0, .022, body, .003)
            for j in range(3):  # stripes along the side
                q = .16 + j * .11
                k.prism([(-.20, q), (.32, q + .55), (.32, q + .61), (-.20, q + .06)], .0221 if s > 0 else -.0012, .0233 if s > 0 else -.0001, Mat("paint", lin(a) * [1, .8, .6][j], .4, wear=.3, dirt=.2), 0)
    k.box((0, .34, .87), (W - .03, .02, 1.72), BLACK, .002), k.box((0, -.225, .44), (W - .03, .02, .68), body, .003), k.box((0, .05, 1.735), (W - .03, .56, .02), body, .002)
    k.box((0, -.243, 1.655), (W - .035, .012, .17), Mat("plastic", lin(a) * .55, .3, wear=0, dirt=0, glow=True), .003), words(k, name, "ArchivoBlack", .075, c, 0, -.2495, 1.655, W * .84)
    with k.at(0, -.075, 1.27, rx=-14.5):
        k.box((0, .03, 0), (W - .03, .04, .44), BLACK, .003)
        k.box((0, .009, 0), (.52, .004, .39), Mat("ceramic", "#0a0c14", .08, wear=0, dirt=.02), 0)
        G, px = game(g), .50 / 32
        for z in range(24):                                                            # the picture: runs of one colour
            x = 0
            while x < 32:
                e = x + 1
                while e < 32 and G[z][e] == G[z][x]:
                    e += 1
                if G[z][x] != " ":
                    k.box(((x + e) / 2 * px - .25, .0062, .1875 - (z + .5) * px), ((e - x) * px, .002, px), Mat("plastic", lin(GAME[G[z][x]]) * .55, .2, wear=0, dirt=0, glow=True), 0)
                x = e
    with k.at(0, -.17, 1.030, rx=20):
        k.box((0, 0, 0), (W - .03, .31, .02), BLACK, .003)
        for s in (-1, 1):
            k.tube([(s * .19, -.01, .01), (s * .19, -.01, .075)], .006, CHROME, 7), k.lathe([(.017 * math.sin(q), .017 - .017 * math.cos(q)) for q in np.linspace(0, math.pi, 7)], Mat("plastic", ["#c8322c", "#2f6fb0"][s > 0], .2), 12, c=(s * .19, -.01, .072), sharp=90)
            for j in range(3):
                k.lathe(fillet([(.017, 0), (.017, .010), (.012, .016), (0, .016)], .003), Mat("plastic", ["#e0b43c", "#e9e6de", "#c8322c"][j], .25), 12, c=(s * .19 - .11 * (s if s > 0 else -1) + (j - 1) * .042, .03 - .02 * j, .01))
    k.box((0, -.242, .52), (.26, .014, .32), Mat("steel", "#4a4d50", .5, wear=.2, dirt=.3), .004)
    for s in (-1, 1):
        k.box((s * .055, -.252, .60), (.05, .008, .07), Mat("plastic", lin("#d8402a") * .6, .3, wear=0, dirt=0, glow=True), .002), k.box((s * .055, -.257, .60), (.004, .003, .026), BLACK, 0, detail=True)


@kind("jukebox", 3, WIN | {"cafe_inside": 1}, "game", scale=(1, 1), budget=7500, coarse=560, lit=True)
def jukebox(k):
    """a round-topped record machine with tubes of coloured light"""
    W, H, D = .82, 1.42, .58
    w = k.each([Mat("wood_finish", "#6a3a20", .3, wear=.1, dirt=.1), Mat("wood_finish", "#2a1c18", .25, wear=.1), Mat("paint", "#d9d4c6", .3, wear=.1)])
    arch = lambda a, z0, z1, n=18: [(-a, z0)] + [(a * math.cos(t), z1 - a + a * math.sin(t)) for t in np.linspace(math.pi, 0, n if not k.lod else 9)] + [(a, z0)]  # noqa: E731
    with k.at(0, D / 2, 0, rx=90):
        k.prism(arch(W / 2, .06, H), 0, D - .10, w, .012)
    k.box((0, .02, .03), (W - .08, D - .10, .06), BLACK, .003)
    f = -D / 2 + .10
    g = [("#f08a3a", "#e8d060"), ("#d9402a", "#5fb0e0"), ("#7ad08a", "#f0b0c0")][k.n]
    for i, (a, r) in enumerate(((.355, .034), (.285, .026))):
        P = [(x, f - .012, z) for x, z in arch(a, .12, H - (.41 - a) - .01)]
        k.tube(P, r, Mat("ceramic", lin(g[i]) * .62, .2, wear=0, dirt=0, glow=True), 10, sharp=80)
        for s in (-1, 1):
            for z in (.13, .52, .92):
                with k.at(s * a, f - .012, z):
                    k.lathe([(r + .004, -.012), (r + .006, 0), (r + .004, .012)], CHROME, 12)
    with k.at(0, f - .002, 0, rx=90):
        k.prism(arch(.245, .80, H - .17), 0, .006, Mat("paper", lin("#f6e6c0") * .5, .6, wear=0, dirt=0, glow=True), 0)
    for r_ in range(4):
        for c_ in range(2):
            k.box(((c_ - .5) * .21, f - .012, .86 + r_ * .055), (.19, .006, .040), WHITE, .001, detail=True), k.box(((c_ - .5) * .21, f - .0155, .86 + r_ * .055), (.17, .002, .006), Mat("paint", "#c8322c", .5), 0, detail=True)
    for i in range(12):
        k.box(((i - 5.5) * .034, f - .02, .765), (.024, .024, .030), WHITE if i % 4 else Mat("plastic", "#c8322c", .3), .004, detail=i % 2 == 1)
    k.box((0, f - .004, .44), (.46, .012, .52), Mat("canvas", "#8a6a3a", .9, wear=0, cut=False), .004)
    for i in range(7):
        k.tube([(-.22 + i * .073, f - .014, .19), (-.22 + i * .073, f - .014, .69)], .006, BRASS, 6, detail=i % 2 == 1)
    words(k, k.each(["SEALINE", "TWIN MOONS", "GOLDEN HOUR"]), "PlayfairDisplay", .055, "#f3e6c0", 0, f - .0225, .44, .40)


# ------------------------------------------------------------------ kitchen
@kind("steamer_stack", 3, WIN | {"cafe_inside": 1}, "kitchen", scale=(1, 1), budget=6000, coarse=420)
def steamer_stack(k):
    """bamboo steamers in towers on a steel table"""
    st = Mat("steel", "#b9bbbd", .3, wear=.1, dirt=.2)
    k.box((0, 0, .84), (1.10, .52, .03), st, .004), k.box((0, 0, .28), (1.0, .44, .02), st, .003)
    for s in (-1, 1):
        for t in (-1, 1):
            k.tube([(s * .50, t * .21, 0), (s * .50, t * .21, .83)], .016, st, 8)
    b, b2 = Mat("wicker", "#c9a266", .8, wear=.1, dirt=.15), Mat("wood", "#b8935a", .7, wear=.1, dirt=.15)
    for i, (x, r, n) in enumerate([[(-.32, .15, 6), (.0, .15, 4), (.33, .17, 7)], [(-.28, .20, 5), (.20, .24, 4)], [(-.36, .12, 8), (-.08, .12, 5), (.26, .20, 5)]][k.n]):
        for j in range(n):
            z = .856 + j * .068
            y = k.u(-.006, .006)
            k.lathe(fillet([(r - .012, 0), (r, 0), (r, .060), (r - .012, .060)], .003), b2, 26, c=(x, y, z)), k.lathe([(r + .001, .012), (r + .003, .016), (r + .001, .020)], b, 20, c=(x, y, z), detail=True)
        z = .856 + n * .068
        if (i + k.n) % 3 == 1:  # open, with buns
            k.lathe([(0, .012), (r - .012, .012)][::-1], b, 20, c=(x, 0, z - .03))
            for q in range(6 if not k.lod else 4):
                a = q / 5 * TAU
                p = (x + (r * .56 * math.cos(a) if q < 5 else 0), r * .56 * math.sin(a) if q < 5 else 0, z - .02)
                k.lathe([(0, .042), (.006, .040), (.026, .032), (.036, .012), (.030, 0), (0, 0)][::-1], Mat("ceramic", "#efe7d4", .7, wear=0, dirt=0), 14, c=p, sharp=80)
        else:
            k.lathe([(0, .042), (r * .4, .036), (r * .85, .014), (r + .004, .006), (r + .004, 0), (0, 0)][::-1], b, 26, c=(x, 0, z), sharp=70), k.tube([(x - .022, 0, z + .036), (x - .016, 0, z + .062), (x + .016, 0, z + .062), (x + .022, 0, z + .036)], .006, b2, 6)


@kind("fish_tank", 3, WIN, "kitchen", scale=(1, 1), budget=8000, coarse=460, lit=True)
def fish_tank(k):
    """two tanks over each other in the window of a fish restaurant, lit, with what is for dinner in them"""
    W, D = 1.12, .46
    fr = k.each([CHROME, BLACK, Mat("paint", "#2f6f7a", .4, wear=.2)])
    lights = Mat("ceramic", lin("#dff4ff") * [.5, .6, .66], .3, wear=0, dirt=0, glow=True)
    water = Mat("ceramic", lin(["#3f9ab0", "#4aa08a", "#5a9ac0"][k.n]) * .42, .15, wear=0, dirt=0, glow=True)
    k.box((0, 0, .20), (W, D, .40), Mat("ceramic", "#cfd8d8", .25, wear=.1, dirt=.25), .004)
    for lv in range(2):
        z, h = .42 + lv * .66, .52
        k.box((0, D / 2 - .012, z + h / 2), (W - .03, .012, h), water, 0), k.box((0, 0, z + .012), (W - .02, D - .02, .024), Mat("concrete", "#a8a494", .8, wear=0, dirt=.2), .002)
        for s in (-1, 1):
            k.box((s * (W / 2 - .008), 0, z + h / 2), (.004, D - .03, h), water, 0)
            for t in (-1, 1):
                k.box((s * (W / 2 - .012), t * (D / 2 - .012), z + h / 2 + .02), (.026, .026, h + .10), fr, .002)
        for zz in (z - .010, z + h + .03):
            k.box((0, -D / 2 + .010, zz), (W, .022, .05), fr, .002), k.box((0, 0, zz), (W - .01, D - .01, .014), fr, .001)
        k.box((0, .05, z + h - .012), (W - .10, .05, .022), lights, .004)
        g = np.random.default_rng(k.n * 3 + lv)
        if (lv + k.n) % 2 == 0:  # fish, all looking one way or the other
            for i in range(9 if not k.lod else 5):
                L, x, y, zf, s = g.uniform(.17, .27), g.uniform(-.40, .40), g.uniform(-.15, .12), z + g.uniform(.10, .42), g.choice([-1, 1])
                m = Mat("ceramic", ["#5a6260", "#a8622c", "#8a9290", "#c9c4b4"][int(g.integers(4))], .2, .2, wear=0, dirt=.05)
                t = np.linspace(0, 1, 12)
                r = L * .20 * np.sin(np.pi * np.clip(t * .93 + .02, 0, 1) ** .72) + .003
                with k.at(x, y, zf, rz=g.uniform(-18, 18) + (0 if s > 0 else 180)):
                    k.loft([np.column_stack([np.full(10, (q - .5) * L), rr * .42 * np.cos(np.linspace(0, TAU, 10, endpoint=False)), rr * np.sin(np.linspace(0, TAU, 10, endpoint=False))]) for q, rr in zip(t, r)], m, sharp=90)
                    k.grid(lambda u, v, L=L: np.column_stack([-L * .48 - L * .20 * u, .004 * np.sin(u * 5), (v - .5) * L * (.06 + .34 * u) + 0 * u]), 2, 2, m, thick=.002), k.grid(lambda u, v, L=L: np.column_stack([(u - .5) * L * .45, 0 * u, L * .16 + v * L * .10 * np.sin(np.pi * (u * .8 + .15))]), 4, 1, m, thick=.002)
        else:  # crabs in a heap
            for i in range(11 if not k.lod else 5):
                x, y = g.uniform(-.44, .44), g.uniform(-.14, .14)
                m = Mat("ceramic", g.choice(["#8a4a2a", "#a85a30", "#6a3a28"]), .4, wear=0, dirt=.2)
                with k.at(x, y, z + .05 + .07 * (i > 6), rz=g.uniform(0, 360), rx=g.uniform(-14, 14)):
                    k.lathe([(0, .035), (.05, .030), (.085, .010), (.080, -.004), (0, -.014)][::-1], m, 14, sy=.68, sharp=70)
                    for s in (-1, 1):
                        for j in range(4):
                            a = math.radians(-35 + j * 28)
                            k.tube([(s * .07 * math.cos(a), .05 * math.sin(a), .008), (s * .13 * math.cos(a), .12 * math.sin(a), .03), (s * .17 * math.cos(a), .17 * math.sin(a), -.03)], [.008, .007, .002], m, 5, detail=j % 2 == 1)
                        k.tube([(s * .06, -.05, .008), (s * .10, -.10, .02), (s * .05, -.14, .01)], [.010, .016, .006], m, 6)


@kind("paper_lanterns", 5, WIN | {"cafe_inside": 1}, "lamp", scale=(1, 1), budget=5200, coarse=360, lit=True)
def paper_lanterns(k):
    """lanterns under a ceiling at different heights; the origin is the ceiling"""
    k.ground, k.centre = False, (0, 0)
    L = k.each([[(0, .75, .17)], [(-.42, .62, .15), (.0, .85, .19), (.42, .58, .14)], [(-.3, .7, .20), (.34, .95, .16)], [(-.5, .55, .12), (-.17, .75, .12), (.17, .55, .12), (.5, .75, .12)], [(0, .8, .24)]])
    cols = k.each([["#d8301c"], ["#d8301c", "#e8b04a", "#d8301c"], ["#fff0d8", "#fff0d8"], ["#e85a6a", "#f0c04a", "#5ab0a0", "#e88a3a"], ["#fff0d8"]])
    red = k.n in (0, 1)
    for i, (x, d, r) in enumerate(L):
        m = Mat("paper", lin(cols[i]) * (.62 if red else .5), .8, wear=0, dirt=0, glow=True)
        n = 25 if not k.lod else 9
        t = np.linspace(-1.33, 1.33, n)
        sq = .82 if red else .96
        k.lathe([(r * math.cos(a) + (.0035 if j % 2 else 0), r * math.sin(a) * sq) for j, a in enumerate(t)], m, 30, c=(x, 0, -d), sharp=70)
        h = r * math.sin(1.33) * sq
        rim = Mat("paint", "#b8862c" if red else "#26282b", .4, .4 if red else 0)
        for s in (-1, 1):
            k.lathe(fillet([(0, -.008), (r * .26, -.008), (r * .26, .012), (0, .012)], .002), rim, 18, c=(x, 0, -d + s * h))
        k.tube([(x, 0, -.0), (x, 0, -d + h)], .0022, BLACK, 5)
        if red:
            k.lathe([(0, 0), (.011, 0), (.011, -.02), (.016, -.03), (.022, -.16), (0, -.16)], Mat("fleece", "#c8301c", .9, wear=0), 10, c=(x, 0, -d - h - .01))


# ------------------------------------------------------------------ clothes, homes, books, records
@kind("jeans_table", 4, WIN, "clothes", scale=(1, 1), budget=8000, coarse=420)
def jeans_table(k):
    """folded clothes in piles on a table"""
    top = k.each([OAK, PALE, Mat("wood_grey", "#8d7a60", .9), Mat("paint", "#26282b", .5)])
    leg = k.each([BLACK, PALE, BLACK, BRASS])
    k.box((0, 0, .73), (1.20, .60, .04), top, .004, (4, 2, 1), grain=0)
    for s in (-1, 1):
        for t in (-1, 1):
            k.beam((s * .55, t * .25, 0), (s * .55, t * .25, .71), .045, .045, leg, bev=.004)
    k.box((0, 0, .18), (1.06, .48, .025), top, .003, grain=0)
    C = k.each([["#2a3a5a", "#3a4f7a", "#1d2230", "#6a86a8"], ["#e4dfd2", "#c8a08a", "#8aa08a", "#4a4f58"], ["#a8432c", "#d8a53a", "#2f5a5a", "#e4dcc8"], ["#1d1f22", "#5a5d60", "#c9c5ba", "#7a2f2a"]])
    for q, (z0, xs) in enumerate(((.75, (-.42, -.14, .14, .42)), (.1925, (-.34, .02, .36)))):
        for i, x in enumerate(xs):
            for row in (0, 1) if q == 0 else (0,):
                n = int(k.r.integers(2, 7))
                c = C[(i + row + q) % 4]
                for j in range(n if not k.lod else 1):
                    h = .032 if not k.lod else .032 * n
                    k.pillow((x + k.u(-.006, .006), (-.13 + row * .27 if q == 0 else 0) + k.u(-.006, .006), z0 + h * (j + .5)), (.235, .235, h + .004), Mat("canvas", lin(c) * k.u(.88, 1.08), .92, wear=0, dirt=.05, cut=False), .015, (4, 4, 2), puff=.003)


@kind("table_setting", 4, WIN, "home", scale=(1, 1), budget=9000, coarse=460)
def table_setting(k):
    """a small table laid for people who will never come"""
    m = k.each([OAK, Mat("paint", "#e4e0d6", .5, wear=.1), Mat("wood_finish", "#3a251a", .3, wear=.1), PALE])
    k.lathe(fillet([(0, 0), (.45, 0), (.45, .028), (0, .028)], .008), m, 40, c=(0, 0, .72)), k.lathe([(.22, 0), (.20, .02), (.04, .05), (.032, .4), (.045, .72), (0, .72)], m, 24)
    a, b = k.each([("#e9e6de", "#3a5a7a"), ("#2f3a40", "#d8a53a"), ("#d9c9b0", "#a8432c"), ("#8aa8a0", "#e9e4d8")])
    P = lambda r, c, x, y, z: k.lathe([(0, .004), (r * .6, .004), (r, .016), (r + .002, .018), (r * .62, 0), (0, 0)][::-1], Mat("ceramic", c, .12, wear=0, dirt=.02), 28, c=(x, y, z), sharp=60)  # noqa: E731
    for i in range(3):
        t = -math.pi / 2 + i * TAU / 3 + .5
        x, y = .27 * math.cos(t), .27 * math.sin(t)
        P(.135, a, x, y, .748), P(.098, b, x, y, .764)
        k.lathe([(0, .034), (.03, .036), (.058, .062), (.062, .062), (.034, .022), (.02, .018), (0, .018)][::-1], Mat("ceramic", a, .12, wear=0), 22, c=(x, y, .764), sharp=70)
        u = np.array([-math.sin(t), math.cos(t)])
        for s, l in ((-.165, .19), (.165, .21)):
            q = np.array([x, y]) + u * s
            d = -np.array([math.cos(t), math.sin(t)])
            k.beam((*(q - d * l / 2), .7525), (*(q + d * l / 2), .7525), .010, .0025, CHROME, bev=.0008)
        gx, gy = np.array([x, y]) * .52 + u * .12
        k.lathe([(0, .0), (.032, .0), (.004, .006), (.0035, .075), (.03, .10), (.036, .14), (.03, .18), (.0285, .18), (.034, .14), (.02, .10), (0, .092)], Mat("ceramic", "#c9d8d8", .03, wear=0, dirt=0), 16, c=(gx, gy, .748), sharp=80)
    for i in range(3):
        h = .10 + .05 * i
        k.lathe([(0, 0), (.018, 0), (.018, h), (0, h - .003)], Mat("ceramic", "#efe6cf", .5, wear=0), 14, c=(-.05 + i * .05, .02 * (i % 2), .748)), k.tube([(-.05 + i * .05, .02 * (i % 2), .745 + h), (-.05 + i * .05, .02 * (i % 2), .758 + h)], .0012, BLACK, 4, detail=True)


@kind("globe_desk", 4, WIN, "books", scale=(1, 1), budget=8000, coarse=460)
def globe_desk(k):
    """an old desk with a typewriter, a globe and some books"""
    w = k.each([Mat("wood_finish", "#6a4026", .4, wear=.2, dirt=.15), OAK, Mat("wood_finish", "#3a251a", .4, wear=.2), Mat("paint", "#4f6a5a", .5, wear=.3)])
    k.box((0, 0, .72), (1.05, .50, .035), w, .005, (4, 2, 1), grain=0), k.box((0, .02, .64), (.95, .42, .12), w, .004, grain=0)
    for s in (-1, 1):
        for t in (-1, 1):
            k.lathe([(.014, 0), (.024, .30), (.030, .58), (.030, .62), (0, .62)], w, 12, c=(s * .46, t * .19 + .01, 0))
        disc(k, .012, BRASS, (s * .2, -.192, .64), 12, .012)
    # the globe
    c, r = np.array([.33, .04, 0]), .135
    k.lathe(fillet([(0, 0), (.085, 0), (.075, .018), (.016, .03), (.012, .07), (0, .07)], .004), BRASS, 22, c=(c[0], c[1], .738))
    sea, land = lin(k.each(["#7a9aa0", "#c9b48a", "#2f4f6a", "#8ab0b8"])), [lin(q) for q in ("#c9a868", "#8a9a5a", "#b8764a", "#d8c9a0")]
    z0 = .738 + .07 + r + .012

    def earth(u, v):
        q = np.column_stack([np.cos(u * TAU) * np.sin(v * math.pi), np.sin(u * TAU) * np.sin(v * math.pi), -np.cos(v * math.pi)])
        n, i = vnoise3(q, .75, 5)[:, 0], (vnoise3(q, .5, 9)[:, 0] * 2.5 + 1.5).clip(0, 3).astype(int)
        return np.where((n > .08)[:, None], np.array(land)[i], sea)
    with k.at(c[0], c[1], z0, ry=23):
        k.grid(lambda u, v: np.column_stack([r * np.cos(u * TAU) * np.sin(v * math.pi), r * np.sin(u * TAU) * np.sin(v * math.pi), -r * np.cos(v * math.pi)]), 40, 20, Mat("paper", "#ffffff", .3, wear=0, dirt=.1), closed_u=True, tint=earth, sharp=100)
        t = np.linspace(-math.pi / 2, math.pi / 2, 14)
        k.tube(np.column_stack([(r + .012) * np.cos(t), 0 * t, (r + .012) * np.sin(t)]), .005, BRASS, 6)
    # the typewriter
    m = Mat("paint", k.each(["#26282b", "#5a8a8a", "#a8322c", "#d9d2be"]), .3, wear=.25, dirt=.15)
    with k.at(-.14, -.02, .738, rz=k.u(-9, 9)):
        with k.frame(np.array([[0, 0, 1, -.15], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
            k.prism(fillet([(-.15, .012), (.14, .012), (.14, .10), (.06, .115), (-.02, .085), (-.15, .035)], .006, closed=True), 0, .30, m, .006)
        for r_ in range(4):
            for q in range(10 if r_ else 1):
                y, z = -.128 + r_ * .026, .042 + r_ * .0135
                if r_ == 0:
                    k.box((0, y, z + .004), (.16, .014, .008), BLACK, .002)
                else:
                    k.lathe([(0, .006), (.0085, .006), (.0085, 0), (0, 0)][::-1], WHITE if k.n % 2 else BLACK, 8, c=((q - 4.5) * .025 + r_ * .006, y, z + .004), detail=True)
        with k.at(0, .085, .135, ry=90):
            k.lathe(fillet([(0, -.18), (.018, -.18), (.018, .18), (0, .18)], .003), BLACK, 14), k.lathe(fillet([(0, .18), (.024, .18), (.024, .205), (0, .205)], .003), CHROME, 14), k.lathe(fillet([(0, -.205), (.024, -.205), (.024, -.18), (0, -.18)], .003), CHROME, 14)
        k.grid(lambda u, v: np.column_stack([(u - .5) * .21, .085 - .021 + .035 * v + .02 * v * v, .135 + .20 * v]), 2, 5, Mat("paper", "#efeade", .8, wear=0, dirt=.05), thick=.0006)
        for i in range(5):
            k.box((-.02 + .012 * (i % 2), .0655 + i * .001, .185 + i * .013), (.13 - .03 * (i % 3), .0006, .0025), BLACK, 0, detail=True)
    for j in range(int(k.r.integers(3, 6))):
        book(k, int(k.r.integers(12)), x=-.40, y=.05, z=.738 + j * .026, rz=k.u(-14, 14))


@kind("hifi_stack", 4, WIN, "records", scale=(1, 1), budget=8000, coarse=460, lit=True)
def hifi_stack(k):
    """a turntable on an amplifier between two loudspeakers, records leaning against them"""
    w = k.each([Mat("wood_finish", "#7a4a2a", .4, wear=.1, dirt=.1), PALE, Mat("wood_finish", "#3a251a", .35, wear=.1), OAK])
    k.box((0, .0, .26), (.60, .42, .52), w, .006, (3, 2, 2), grain=0), k.box((0, -.212, .26), (.53, .006, .44), BLACK, .002)
    for i in range(16 if not k.lod else 6):  # records in the box
        k.box((-.24 + i * (.031 if not k.lod else .09), -.10, .235), (.012 if not k.lod else .06, .24, .31), Mat("paper", k.pick("#c8432c #2f4f6a #e4dcc8 #d8a53a #26282b #7a9a8a #8a4a6a"), .5, wear=.1), .001, rot=k.u(-2, 2))
    k.box((0, 0, .575), (.46, .34, .11), CHROME, .006), k.box((-.06, -.173, .595), (.24, .006, .040), Mat("plastic", lin("#ffd89a") * [.6, .45, .25], .3, wear=0, dirt=0, glow=True), .001)
    for i, (x, r) in enumerate(((.15, .026), (-.19, .014), (-.145, .014), (.08, .012))):
        with k.at(x, -.170, .555 + (.018 if i == 0 else -.018 if i < 3 else 0), rx=90):
            k.lathe(fillet([(r, 0), (r * .92, .018), (0, .018)], .002), CHROME, 16)
    k.box((0, 0, .665), (.46, .36, .065), w, .005, grain=0), k.box((0, 0, .6995), (.45, .35, .005), BLACK, .001)
    k.lathe([(0, .012), (.148, .012), (.150, .002), (.150, 0)][::-1], Mat("rubber", "#1a1b1d", .5, wear=0), 36, c=(-.05, 0, .702)), k.lathe([(0, .0145), (.146, .0145), (.1465, .012)][::-1], Mat("plastic", "#101113", .15, wear=0, dirt=0), 36, c=(-.05, 0, .702)), k.lathe([(0, .0155), (.05, .0155), (.05, .0145)][::-1], Mat("paper", k.each(["#c8432c", "#d8a53a", "#2f6f9a", "#e4dcc8"]), .5), 20, c=(-.05, 0, .702))
    k.lathe(fillet([(0, 0), (.028, 0), (.028, .035), (0, .035)], .003), CHROME, 14, c=(.17, .11, .702)), k.tube([(.17, .15, .74), (.17, .10, .742), (.155, -.05, .735), (.10, -.085, .722)], .0045, CHROME, 6), k.box((.095, -.09, .722), (.022, .035, .012), BLACK, .002)
    for s in (-1, 1):
        x = s * .52
        k.box((x, .02, .42), (.32, .30, .84), w, .006, (2, 2, 4), grain=2), k.box((x, -.131, .42), (.29, .004, .80), Mat("canvas", "#1d1e20" if k.n != 3 else "#a8906a", .95, wear=0, cut=False), .001)
        if k.n in (1, 2):
            for z, r in ((.26, .115), (.56, .062), (.70, .032)):
                with k.at(x, -.133, z, rx=90):
                    k.lathe([(0, .012), (r * .28, .010), (r * .34, -.002), (r * .78, .004), (r * .84, .010), (r * .95, .006), (r, 0)], Mat("rubber", "#26272a", .55, wear=0), 24, sharp=60)
    i = int(k.r.integers(10))
    with k.at(.44 * k.pick([-1, 1]), -.20, .0, rx=-14):
        k.box((0, 0, .1575), (.315, .006, .315), Mat("paper", "#e4dcc8", .5), .0008), k.decal(f"record_{i}", (0, -.0031, .1575), (0, -1, 0), w=.31, flat=True, wear=.05, dirt=.03)
