"""Shops, cafés and markets: what stands in front of them, what hangs on their fronts, what they roll out in the morning."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import blade, book, bulge, bush, caster, crumple, flower_ball, lump, paper_cup
from recipes_street import netting

STEEL = Mat("steel", "#b4b7b8", .3, wear=.2, dirt=.35)
BLACK = Mat("plastic_grain", "#1b1b1d", .5, wear=.4, dirt=.4)
IRON = Mat("paint", "#1e1f20", .5, wear=.6, dirt=.45)
CORD = Mat("rubber", "#1a1a1b", .6, dirt=.4)


# ------------------------------------------------------------------ fruit, in few triangles
FRUIT = {  # radius, how long, colours, roughness, dimple
    "orange": (.037, .95, ["#d9780f", "#e0861c", "#d46f10"], .45, .10), "lemon": (.029, 1.4, ["#e0c02a", "#d9b82c", "#cfb531"], .45, -.25), "lime": (.026, 1.2, ["#5f8a24", "#739a2e", "#87a53a"], .4, -.18),
    "apple": (.037, .9, ["#a01c1c", "#8f1a20", "#b4402a"], .3, .22), "green_apple": (.036, .92, ["#8fae38", "#9cb648", "#87a432"], .3, .2), "avocado": (.034, 1.35, ["#3c4622", "#2f3420", "#4a5628"], .6, -.05),
    "tomato": (.034, .8, ["#b42a16", "#c23c1c", "#a82414"], .2, .15), "onion": (.036, .9, ["#b87f3c", "#c08c4a", "#a8702f"], .45, -.12), "red_onion": (.036, .88, ["#6a2038", "#7a2a44", "#5a1a30"], .4, -.12),
    "potato": (.034, 1.4, ["#a98757", "#9a7848", "#b5956a"], .85, 0), "sweet_potato": (.032, 1.9, ["#9a4f34", "#8a4430", "#a85c3c"], .8, 0), "peach": (.034, .95, ["#d98a4a", "#cf6a3c", "#e0a25a"], .7, .12),
    "mango": (.040, 1.35, ["#c9862c", "#b85c2c", "#9a9a3a"], .4, 0), "eggplant": (.036, 2.4, ["#2a1830", "#33203a", "#241428"], .2, 0), "melon": (.082, 1.0, ["#c2b184", "#cbbd94", "#b5a678"], .8, .03),
}


def fruit(k, what, x, y, z, seg=9, tilt=70):
    r, sq, cols, rough, dent = FRUIT[what]
    r *= k.u(.9, 1.07)
    c = lin(k.pick(cols)) * k.u(.88, 1.12)
    n = 3 if k.lod else 6 if r < .05 else 9
    if k.lod:
        seg, r = 9, r * 1.06  # half of it is left
    a = np.linspace(-math.pi / 2, math.pi / 2, n)
    p = np.column_stack([r * np.cos(a), r * sq * np.sin(a) * (1 - dent * np.exp(-((np.abs(a) - math.pi / 2) / .45) ** 2))])
    p[0, 0] = p[-1, 0] = 0
    if what in ("eggplant", "sweet_potato", "avocado"):  # thinner towards the stalk
        p[:, 0] *= 1 - .3 * np.clip(np.sin(a), 0, 1)
    sd = int(k.r.integers(9999))
    c2 = lin({"mango": "#a3402a", "peach": "#a8322a", "apple": "#c79a3a", "tomato": "#c25a20"}.get(what, k.pick(cols)))
    skin = lambda P: c + (c2 - c) * np.clip((vnoise(P, r * 1.6, sd, 1) - .5) * 3, 0, .8)[:, None]
    with k.at(x, y, z, k.u(-tilt, tilt), k.u(-tilt, tilt), k.u(0, 360)):
        with k.warp((lambda P: P + vnoise3(P, .035, sd, 1) * .006) if what in ("potato", "sweet_potato", "avocado", "mango") else (lambda P: P)):
            k.lathe(p, Mat("ceramic" if rough < .6 else "terracotta", c, rough, wear=0, dirt=.1, var=.08, dust=0, scale=.5), seg, least=4, sharp=90, tint=skin)
        if what == "tomato":
            for i in range(4):
                k.add([(0, 0, r * sq * .86), (.006 * math.cos(i * 1.57 + .4), .006 * math.sin(i * 1.57 + .4), r * sq * .88), (.017 * math.cos(i * 1.57), .017 * math.sin(i * 1.57), r * sq * .84), (.006 * math.cos(i * 1.57 - .4), .006 * math.sin(i * 1.57 - .4), r * sq * .88)], [[0, 1, 2, 3]], Mat("leaf", "#4a6a2a", .6, wear=0, cut=True), detail=True, solid=False, uv=[(.4, .4), (.5, .4), (.5, .5), (.4, .5)])


def heap(k, what, W, D, z, layers=1, more=.1, seg=6):
    """a tray of W x D with fruit in it: full layers, and some on top"""
    r = FRUIT[what][0]
    if k.lod:            # between fewer ones no empty tray shows
        k.box((0, 0, z + r * (.36 + .75 * (layers - 1))), (W - .008, D - .008, r * (.72 + 1.5 * (layers - 1))), Mat("terracotta", lin(FRUIT[what][2][0]) * .62, .8, wear=0, dirt=.1, dust=0), 0)
    for lay in range(layers + 1):
        nx, ny = max(1, int((W - .01) / (r * 2.03)) - lay % 2), max(1, int((D - .01) / (r * 2.03)) - lay % 2)
        for i in range(nx):
            for j in range(ny):
                if lay == layers and k.r.random() > more:
                    continue
                fruit(k, what, (i - (nx - 1) / 2) * min(r * 2.2, (W - .01) / nx) + k.u(-.004, .004), (j - (ny - 1) / 2) * min(r * 2.2, (D - .01) / ny) + k.u(-.004, .004), z + r * .9 + lay * r * 1.5, seg)


def tag(k, what, x, y, z, w=.11, rx=-14):
    with k.at(x, y, z, rx=rx, rz=k.u(-6, 6)):
        k.decal(f"tag_{what}", (0, 0, 0), (0, -1, 0), w=w, flat=True)
        k.tube([(0, .002, -.03), (0, .003, -.10)], .002, STEEL, 4, detail=True)


@kind("fruit_stand", 3, {"grocery": 9, "market": 6, "sidewalk_shop": 1}, "food", back=True, scale=(1, 1), budget=8000)
def fruit_stand(k):
    """steps of boards in front of a corner shop, crates tilted on them"""
    W = k.each([1.25, 1.2, 1.3])
    wood = Mat("wood_paint", k.each(["#35563f", "#8a3a2a", "#d6d2c4"]), .55, wear=1, dirt=.55) if k.n != 1 else Mat("wood", "#a5855a", .85, wear=.4, dirt=.5)
    what = k.each([["orange", "avocado", "apple", "mango"], ["tomato", "potato", "onion", "sweet_potato"], ["peach", "green_apple", "red_onion", "orange"]])
    rows, cols = 2, len(what) // 2
    for s in (-1, 1):  # stepped cheeks
        with k.at(s * (W / 2 - .012), 0, 0, rx=90, rz=90):
            k.prism([(-.42, 0), (.42, 0), (.42, .78), (.36, .82), (.04, .66), (.02, .52), (-.38, .36), (-.42, .32)], -.011, .011, wood, .002, grain=1)
    k.box((0, .38, .3), (W - .05, .018, .55), wood, .001, (4, 1, 2), grain=0), k.box((0, -.40, .16), (W - .05, .018, .28), wood, .002, (5, 1, 2), grain=0)
    cw = (W - .07) / cols
    slat = Mat("wood", "#b99a6c", .85, wear=.4, dirt=.4, var=.12)
    for i, w in enumerate(what):
        r, c = i // cols, i % cols
        x = (c - (cols - 1) / 2) * cw
        with k.at(x + k.u(-.006, .006), (-.18, .22)[r], (.42, .73)[r], rx=22 if r == 0 else 25, rz=k.u(-1.2, 1.2)):
            D = .40
            for s in (-1, 1):
                k.box((s * (cw / 2 - .012), 0, .05), (.009, D, .11), slat, .001, grain=1), k.box((0, s * (D / 2 - .005), .045), (cw - .03, .008, .10), slat, .001, grain=0)
            k.box((0, 0, .002), (cw - .03, D - .01, .005), slat, 0, grain=0), k.box((0, 0, .03), (cw - .035, D - .02, .004), Mat("paper", k.pick("#5a4a8a #3a6a4a #8a8478"), .9, wear=0), 0)
            heap(k, w, cw - .045, D - .02, .03)
            tag(k, w, cw * k.u(-.12, .12), -D / 2 + .03, .19, .115)
    k.touch((0, -.42, .3), .4, .6)


def banana(k, m, L=.19):
    """one, curving up from its stalk at the origin"""
    t = np.linspace(0, 1, 7 if not k.lod else 4)
    a = t * 1.15
    R = L / 1.15
    P = np.column_stack([0 * t, -R * np.sin(a), R * (1 - np.cos(a))])
    k.tube(P, np.interp(t, [0, .12, .3, .75, .93, 1], [.005, .009, .017, .017, .009, .0045]), m, 6, least=4, tint=lambda V: m.tint * np.where((np.linalg.norm(V, axis=1) > L * .93)[:, None], .18, 1.0) * (1 - .35 * (vnoise(V, .02, int(m.tint[0] * 1e4) % 99, 1) > .72))[:, None])


def banana_hand(k, n=6, green=0.0):
    c = lin("#d9ae2c") * (1 - green) + lin("#7f9a34") * green
    for i in range(n):
        a = (i - (n - 1) / 2) * 11
        with k.at(0, 0, .0 + .018 * (i % 2), k.u(-5, 5), 0, a), k.at(i * .004 - .012, 0, 0, ry=k.u(-12, 12)):
            banana(k, Mat("plastic", c * k.u(.88, 1.1), .5, wear=0, dirt=.25, var=.05, dust=.05), k.u(.17, .20))
    k.pillow((0, .012, .012), (.045, .035, .032), Mat("wood", "#6a6030", .9), .012, (2, 2, 1))


@kind("banana_box", 3, {"grocery": 7, "market": 5, "sidewalk_shop": 1, "alley": 3, "restaurant": 2, "kerb_bulk": 1}, "food")
def banana_box(k):
    W, D, H = .5, .4, .245
    c = Mat("cardboard", "#b0865a", .9, wear=.5, dirt=.35, var=.06)

    def tray(z, lid, i, rz):
        t = .006
        with k.at(0, 0, z, rz=rz), k.warp(lump(.006, .3, k.n * 5 + i)):
            g = .008 if lid else 0
            for s in (-1, 1):
                k.box((s * (W / 2 + g), 0, H / 2 + g), (t, D + 2 * g, H), c, .001, (1, 5, 3), inset=0)
                with k.at(0, s * (D / 2 + g), H / 2 + g, rx=90):
                    k.prism([(-W / 2 - g, -H / 2), (W / 2 + g, -H / 2), (W / 2 + g, H / 2), (-W / 2 - g, H / 2)], -t / 2, t / 2, c, 0, holes=[rrect(.1, .032, .015, 3, 0, H * .24)])
            if lid:  # a lid with the big hole in it
                k.prism(rrect(W + 2 * g, D + 2 * g, .002, 1), H + g - .003, H + g + .003, c, 0, holes=[rrect(.2, .13, .02, 3)])
            k.box((0, 0, .005), (W, D, .006), c, 0)
            k.decal(f"fruitbox_{(k.n + i) % 2}", (0, -D / 2 - g - .004, H * .42), (0, -1, 0), w=.42, h=.125, rough=.75, wear=.3), k.decal(f"fruitbox_{(k.n + i) % 2}", (W / 2 + g + .004, 0, H * .42), (1, 0, 0), w=.34, h=.105, rough=.75, wear=.3)
    n = k.each([2, 1, 3])
    for i in range(n):
        tray(i * (H + .012), i < n - 1 or k.n == 2, i, k.u(-5, 5) if i else 0)
    z = (n - 1) * (H + .012)
    if k.n != 2:
        k.box((0, 0, z + .05), (W - .02, D - .02, .06), Mat("cardboard", "#8a6844", .95, wear=0), .01)
        gr = k.each([.0, .35, 0])
        for i in range(7):
            with k.at((i % 4 - 1.5) * .115 + k.u(-.01, .01), (.11 if i < 4 else -.03) + k.u(-.01, .01), z + .085 + .035 * (i >= 4), k.u(-14, 4), k.u(-8, 8), k.u(-16, 16)):
                banana_hand(k, 5 if i < 4 else 6, gr)
        crumple(k, (.19, -.16, z + .12), .035, "#c9b38a")
    k.touch((0, -D / 2, z + H * .8), .15, .7)


@kind("melon_bin", 2, {"grocery": 5, "market": 3}, "food", scale=(1, 1), budget=8000)
def melon_bin(k):
    """a deep cardboard bin on a pallet, melons in it"""
    R, H = .52, .62
    oc = np.array([(R * math.cos(a), R * .92 * math.sin(a)) for a in (np.arange(8) + .5) * TAU / 8]) * [1.0, 1.0]
    w = Mat("wood", "#a58a62", .9, wear=.3, dirt=.6, var=.12)
    for y in (-.4, 0, .4):
        k.box((0, y, .05), (1.02, .09, .09), w, .003, grain=0)
    for i in range(7):
        k.box(((i - 3) * .155, 0, .105), (.095, 1.0, .018), w, .002, grain=1), i % 3 == 0 and k.box(((i - 3) * .155, 0, .009), (.095, 1.0, .017), w, .002, grain=1)
    c = Mat("cardboard", "#b58d5e", .9, wear=.6, dirt=.45)
    with k.warp(lump(.018, .4, k.n + 3)):
        n = []
        for i in range(8):  # double wall, open at the top
            a, b = oc[i], oc[(i + 1) % 8]
            m, d = (a + b) / 2, b - a
            L = np.linalg.norm(d)
            with k.at(m[0], m[1], .115 + H / 2, rz=math.degrees(math.atan2(d[1], d[0]))):
                k.box((0, 0, 0), (L + .012, .014, H), c, .002, (3, 1, 4), inset=0, grain=2)
        k.tape(np.concatenate([[(*(p * 1.022), .115 + H * .62) for p in np.concatenate([oc, oc[:1]])]]), np.array([(*(p / np.linalg.norm(p)), 0) for p in np.concatenate([oc, oc[:1]])]), .016, Mat("plastic", "#d9d6c8", .35, wear=0), conform=False)
    k.decal("crate_2" if k.n else "crate_0", (0, -R * .85 - .006, .45), (0, -1, 0), w=.42, h=.2, rough=.8)
    striped = k.n == 0
    r = .135 if striped else .085
    k.prism(oc * .97, .3, .52 if striped else .55, Mat("cardboard", "#6a5236", .95, wear=0), 0)
    pts = []
    for lay in range(2 if striped else 3):
        q = R * (.92 if lay == 0 else .7 if lay == 1 else .4) - r
        m = max(1, int(TAU * q / (2.02 * r)))
        for i in range(m):
            pts.append((q * math.cos(i * TAU / m + lay), q * .92 * math.sin(i * TAU / m + lay), .52 + r * .75 + lay * r * (.95 if striped else 1.0)))
        if lay == 0 or striped:
            pts.append((k.u(-.04, .04), 0, .52 + r * (.8 + lay)))
    for x, y, z in pts:
        if striped:  # watermelon: dark bands with ragged edges on light green
            q, sd = r * k.u(.9, 1.06), int(k.r.integers(9999))
            a = np.linspace(-math.pi / 2, math.pi / 2, 7)
            c0, c1 = lin("#7f9a58"), lin("#2c4424")

            def skin(P, sd=sd, q=q):
                t = np.arctan2(P[:, 1], P[:, 0]) + (vnoise(P, .03, sd, 2) - .5) * .5
                f = np.clip(np.cos(t * 7) * 1.4 + .1, 0, 1)[:, None]
                g = np.exp(-((P[:, 2] / q + 1.0) / .28) ** 2)[:, None] * .0
                return c0 * (1 - f) + c1 * f + g
            with k.at(x, y, z, k.pick([80, 95, 70]), k.u(-30, 30), k.u(0, 360)):
                k.lathe(np.column_stack([np.where(np.abs(a) > 1.57, 0, q * np.cos(a)), q * 1.22 * np.sin(a)]), Mat("plastic", "#4a6a34", .35, wear=0, dirt=.25, var=.06), 24, least=9, sharp=90, tint=skin), k.tube([(0, 0, q * 1.2), (.004, 0, q * 1.3), (.012, .004, q * 1.33)], .004, Mat("wood", "#6a6236", .9), 4, detail=True)
        else:
            fruit(k, "melon", x, y, z, 12, 90)
    with k.at(.1, -R * .72, .115 + H + .02, rx=-8):
        k.decal("tag_4", (0, 0, .07), (0, -1, 0), w=.2, flat=True), k.box((0, .006, .02), (.02, .006, .2), w, .001)


@kind("basket_stack", 3, {"grocery": 5, "sidewalk_shop": 2, "parking_lot": 1}, "food")
def basket_stack(k):
    """shopping baskets, one in the other"""
    n = k.each([6, 2, 1])
    m = Mat("plastic", k.each(["#a3221e", "#2f6a3f", "#24466e"]), .4, wear=.5, dirt=.45)
    W, D, H = .43, .30, .22
    for i in range(n):
        top = i == n - 1
        with k.at(k.u(-.004, .004) + .006 * i * (k.n == 0), k.u(-.004, .004), i * .042, rz=k.u(-1.5, 1.5)):
            ring = lambda s, z, r=.05: [(x * s, y * s, z) for x, y in rrect(W, D, r, 3)]
            k.loft([ring(.80, .0), ring(.82, .004), ring(1.0, H - .02), ring(1.05, H - .018), ring(1.05, H), ring(1.03, H), ring(.97, H - .012), ring(.79, .006)] if top or i == 0 else [ring(.95, H * .72), ring(1.0, H - .02), ring(1.05, H - .018), ring(1.05, H), ring(1.03, H), ring(.97, H - .012)], m, caps=(top or i == 0, top), sharp=40)
            if top or n < 3:  # the slits
                dk = Mat("plastic", "#120a0a", .9, wear=0, dirt=.3)
                for s in (-1, 1):
                    for x in np.linspace(-W * .36, W * .36, 11):
                        for z in (.055, .125):
                            f = .80 + .2 * z / (H - .02) + .008
                            k.add([(x * f - .007, s * D / 2 * f * 1.004, z - .024), (x * f + .007, s * D / 2 * f * 1.004, z - .024), (x * f + .007, s * D / 2 * (f + .043) * 1.004, z + .024), (x * f - .007, s * D / 2 * (f + .043) * 1.004, z + .024)], [[0, 1, 2, 3] if s < 0 else [3, 2, 1, 0]], dk, solid=False, detail=True)
            for s in (-1, 1):  # handles folded out
                lift = (.0, .55, 1.25)[k.n] if top else 0
                y0 = s * D * .10 * (1 if k.n == 2 else 0) + s * .02
                P = [(-W * .5, 0, H - .004), (-W * .5, s * .13 * math.cos(lift), H + .004 + .13 * math.sin(lift)), (W * .5, s * .13 * math.cos(lift), H + .004 + .13 * math.sin(lift)), (W * .5, 0, H - .004)]
                k.tube(fillet(P, .03, 3), .0055, BLACK if k.n != 1 else m, 6, detail=not top)
    if k.n == 2:
        with k.at(-.08, .02, .02):
            k.decal("receipt_0", (0, 0, .004), (0, 0, 1), (0, 1, 0), w=.07, flat=True, rot=30, curl=.01)
    k.touch((0, 0, n * .042 + H), .25, .6)


def canopy(k, m, R, z, drop, n=8, flap=.13, valance=None, sag=.05, tint=None):
    """cloth over n ribs: taut on the ribs, sinking between them"""
    nu, nv = n * 4, 8

    def f(u, v):
        a = u * TAU
        q = (a / TAU * n) % 1
        edge = math.cos(math.pi / n) / np.cos((q - .5) * TAU / n)  # straight sides between the ribs
        rr = R * v * (1 + (edge / math.cos(math.pi / n) * math.cos(math.pi / n) - 1) * v) / 1
        rr = R * v * (1 - (1 - edge) * v)
        zz = z - drop * v ** 1.12 - sag * 4 * q * (1 - q) * v ** 1.5 * (1 - .3 * v)
        return np.column_stack([rr * np.cos(a), rr * np.sin(a), zz])
    k.grid(f, nu, nv, m, closed_u=True, solid=False, tint=tint)
    if flap:
        def g(u, v):
            P = f(u, np.ones_like(u))
            q = (u * n) % 1
            P[:, 2] -= v * flap * (1 + .06 * np.sin(u * TAU * n * 3))
            P[:, :2] *= (1 - .05 * v * (.5 + vnoise(P, .2, k.seed % 99)))[:, None]
            return P
        k.grid(g, nu, 2, valance or m, closed_u=True, solid=False, tint=(lambda u, v: tint(u, 1 + 0 * v)) if tint and not valance else None)


@kind("patio_umbrella", 5, {"cafe": 7, "restaurant": 4, "yard": 2, "sidewalk_shop": 1}, "café", scale=(1, 1), budget=5000)
def patio_umbrella(k):
    R, H = k.each([1.35, 1.25, 1.4, 1.3, 1.3]), k.each([2.5, 2.4, 2.55, 2.45, 2.45])
    col = k.each(["#d9d3c2", "#7a2a24", "#2c4a44", "#c98a3c", "#24375a"])
    m = Mat("canvas", col, .92, wear=0, dirt=.3, var=.03, scale=1.2, cut=True, fade=.12)
    wood = k.n in (0, 2)
    p = Mat("wood_finish", "#a06a3a", .5, wear=.4, dirt=.3) if wood else Mat("paint", "#d6d5d0" if k.n != 3 else "#2a2a2b", .4, wear=.3)
    k.tube([(0, 0, .05), (0, 0, H)], .021, p, 12)
    k.lathe(fillet([(.021, H - .06), (.045, H - .06), (.045, H - .01), (.02, H + .02), (.014, H + .07), (0, H + .075)], .006), p, 12)
    # base
    if k.n in (0, 3):
        k.lathe(fillet([(0, 0), (.25, 0), (.255, .012), (.25, .05), (.06, .075), (.033, .09), (.033, .34), (.027, .345)], .012), Mat("paint", "#2a2a2b", .6, wear=.6, dirt=.6), 28)
        with k.at(.034, 0, .27, ry=90):
            k.lathe([(.006, 0), (.006, .02), (.018, .022), (.018, .036), (0, .037)], BLACK, 10, detail=True)
    else:
        with k.warp(lump(.008, .2, 3)):
            k.box((0, 0, .05), (.44, .44, .1), Mat("concrete", "#b3aea2", .95, wear=.3, dirt=.6), .014, (4, 4, 1))
        k.lathe([(.03, .1), (.03, .32), (.024, .322)], Mat("galv", "#a5a8a8", .5), 14)
    if k.n < 4:
        drop = .52
        st = None
        if k.n == 1:  # two-coloured panels
            c0, c1 = lin(col), lin("#e2dcc9")
            st = lambda u, v: np.where(((u * 16).astype(int) % 2 == 0)[:, None], c0, c1)
        canopy(k, m, R, H, drop, 8, .14 if k.n != 2 else 0, tint=st)
        k.lathe([(.055, H - .055), (.16, H - .02), (0, H + .03)], m.but(cut=True), 16)
        for i in range(8):  # ribs under the cloth, stretchers down to the slider
            a = i * TAU / 8
            d = np.array([math.cos(a), math.sin(a), 0])
            rib = lambda v: d * R * v + [0, 0, H - drop * v ** 1.12 - .012]
            k.tube([rib(.03), rib(.35), rib(.7), rib(.995)], .008 if wood else .005, p, 5), k.tube([rib(.48), d * .04 + [0, 0, H - .86]], .007 if wood else .004, p, 5)
        k.lathe(fillet([(.022, H - .90), (.045, H - .90), (.045, H - .84), (.022, H - .84)], .004), p, 14)
        k.tube([(.03, 0, H - .86), (.04, -.01, 1.35), (.028, .0, 1.25)], .003, Mat("straw", "#d9d4c4", .9), 4, detail=True)
        if k.n == 3:
            for i in range(0, 8, 2):
                k.tube([(R * .5 * math.cos(i * TAU / 8 + .39), R * .5 * math.sin(i * TAU / 8 + .39), H - .3), (.02, 0, H - .75)], .001, CORD, 3, detail=True)
    else:  # closed for the night, tied round the middle
        ph = k.u(0, 6)

        def f(u, v):
            a = u * TAU
            fold = np.abs(np.sin(a * 4 + ph + .3 * np.sin(v * 5)))
            r = np.interp(v, [0, .05, .3, .52, .58, .64, .85, 1], [.02, .05, .10, .085, .062, .085, .13, .145])
            r = r * (.45 + .75 * fold ** .7) + .012
            r = np.where((v > .56) & (v < .60), .062 + .006 * fold, r)
            return np.column_stack([r * np.cos(a), r * np.sin(a), H - .02 - v * (1.42 + .05 * np.sin(a * 4 + ph))])
        k.grid(f, 64, 20, m, closed_u=True, solid=False)
        k.lathe([(.068, H - .885), (.071, H - .87), (.071, H - .84), (.068, H - .825)], m.but(tint=m.tint * .8, cut=True), 18), k.tube([(.03, -.065, H - .85), (.05, -.08, H - .95), (.045, -.085, H - 1.06)], .008, m.but(tint=m.tint * .8), 4, flat=.25)


@kind("patio_heater", 2, {"cafe": 6, "restaurant": 5, "yard": 1}, "café", scale=(1, 1), lit=True)
def patio_heater(k):
    if k.n == 0:  # the mushroom
        s = Mat("steel", "#b9bbbc", .28, wear=.15, dirt=.35)
        k.lathe(fillet([(0, .0), (.23, .0), (.23, .03), (.225, .035), (.225, .62), (.2, .72), (.05, .76), (.032, .78), (.032, 1.78), (.075, 1.80), (.075, 1.84), (0, 1.84)], [0, .004, .004, .003, .03, .04, .02, .01, .004, .004, .004, 0]), s, 32, sharp=35)
        k.box((0, -.225, .33), (.26, .012, .44), s, .004, (4, 1, 1), detail=True), k.box((0, -.235, .5), (.06, .012, .012), BLACK, .003, detail=True)
        # emitter: a drum of mesh that glows at the top
        k.lathe([(.078, 1.84), (.082, 1.95), (.086, 2.04)], Mat("steel", "#5a4a42", .5, wear=0, dirt=.5), 24, a1=360)
        k.lathe([(.0865, 1.92), (.0875, 1.985), (.0865, 2.05)], Mat("terracotta", "#d9562a", .8, wear=0, dirt=0, glow=True), 24)
        for z in (1.86, 1.89, 2.055):
            k.tube(circle(.0885, 24, z), .003, s, 4, closed=True, up=(0, 0, 1))
        for i in range(3):
            a = i * TAU / 3
            k.tube([(.05 * math.cos(a), .05 * math.sin(a), 2.05), (.05 * math.cos(a), .05 * math.sin(a), 2.13)], .004, s, 5)
        k.lathe(fillet([(.0, 2.17), (.12, 2.16), (.34, 2.11), (.41, 2.075), (.413, 2.08), (.345, 2.118), (.12, 2.17), (0, 2.18)], .01), Mat("steel", "#c4c6c7", .25, wear=.1, dirt=.3), 40, sharp=60)
        with k.at(.0, -.04, 1.81, rx=90):
            k.lathe(fillet([(0, 0), (.02, 0), (.017, .03), (0, .03)], .003), BLACK, 14)
        k.tube([(.1, .0, .74), (.06, .02, .95), (.036, .01, 1.0)], .006, CORD, 6)
        for x in (-1, 1):
            with k.at(x * .07, .235, .035, ry=90):
                k.lathe(fillet([(0, -.012), (.035, -.012), (.035, .012), (0, .012)], .004), Mat("rubber", "#1c1c1d", .8, dirt=.6), 14)
    else:  # glass tube in a pyramid
        b = Mat("paint", "#232425", .45, wear=.4, dirt=.4)
        for x in (-1, 1):
            for y in (-1, 1):
                k.beam((x * .245, y * .245, .1), (x * .10, y * .10, 1.98), .026, .026, b, (x, y, 0), .003)
                k.tube([(x * .245, y * .245, .0), (x * .245, y * .245, .1)], .014, b, 8)
        ring = lambda s, z: np.column_stack([rrect(2 * s, 2 * s, .004, 1), np.full(8, z)])
        k.loft([ring(.255, .09), ring(.255, .13), ring(.20, .78), ring(.0, .78)], b, sharp=30)
        with k.at(0, -.226, .45, rx=-4.8):
            for i in range(7):
                k.box((0, -.004, (i - 3) * .06), (.24, .012, .02), b, .002, detail=True)
        g = Mat("ceramic", "#7c8480", .05, wear=0, dirt=.15)
        k.lathe([(.052, .80), (.052, 1.86)], g.but(cut=True), 18), k.tube([(0, 0, .8), (.006, .002, 1.1), (-.006, .004, 1.4), (.003, -.004, 1.75)], [.028, .020, .014, .004], Mat("terracotta", "#e8812c", .8, wear=0, dirt=0, glow=True), 8)
        for s in (-1, 1):  # guards
            for q in range(1, 10):
                z = .85 + q * .11
                r = .235 - (z - .1) * .077
                k.tube([(-r, s * r, z), (r, s * r, z)], .0022, STEEL, 4, detail=True), k.tube([(s * r, -r, z), (s * r, r, z)], .0022, STEEL, 4, detail=True)
        k.loft([ring(.115, 1.95), ring(.12, 1.98), ring(.26, 2.02), ring(.262, 2.03), ring(.10, 2.12), ring(.03, 2.13)], b, sharp=30)
        k.box((0, -.262, .72), (.12, .01, .06), STEEL, .003, detail=True)
    k.touch((0, -.2, .5), .3, .5)


@kind("planter_barrier", 4, {"cafe": 7, "restaurant": 5, "sidewalk_shop": 3}, "plants", scale=(1, 1), budget=8000)
def planter_barrier(k):
    """the long boxes that fence in the tables on the pavement"""
    L, D, H = k.each([(1.2, .36, .5), (1.0, .32, .62), (1.2, .34, .46), (.9, .4, .75)])
    if k.n in (0, 2):
        m = Mat("wood_finish" if k.n == 0 else "wood", ("#7a5232", 0, "#94713f")[k.n], .6, wear=.6, dirt=.5, var=.1)
        for i in range(4 if k.n == 0 else 3):
            n = 4 if k.n == 0 else 3
            h = (H - .06) / n
            z = .05 + h * (i + .5)
            for s in (-1, 1):
                k.box((k.u(-.003, .003), s * (D / 2 - .01), z), (L, .02, h - .006), m, .002, (4, 1, 1), grain=0), k.box((s * (L / 2 - .01), 0, z), (.02, D - .04, h - .006), m, .002, grain=1)
        for x in (-1, 1):
            for y in (-1, 1):
                k.box((x * (L / 2 - .02), y * (D / 2 + .008), H / 2 + .02), (.06, .018, H + .01), m, .002, grain=2)
        for s in (-1, 1):
            k.box((0, s * (D / 2 - .005), H + .01), (L + .03, .06, .02), m, .003, (4, 1, 1), grain=0)
    elif k.n == 1:  # rusty steel
        m = Mat("rust", "#7a4a2e", .85, .4, wear=.2, dirt=.4)
        for s in (-1, 1):
            k.box((0, s * (D / 2 - .002), H / 2), (L, .004, H), m, .0005, (5, 1, 3)), k.box((s * (L / 2 - .002), 0, H / 2), (.004, D, H), m, .0005, (1, 2, 3)), k.box((0, s * (D / 2 - .015), H - .002), (L, .03, .004), m, .0005), k.box((s * (L / 2 - .015), 0, H - .002), (.03, D - .05, .004), m, .0005)
    else:  # black boxes with a rail of cable
        m = Mat("paint", "#26282a", .55, wear=.6, dirt=.5)
        with k.warp(bulge((L, D, H), .004, 3)):
            k.box((0, 0, H / 2), (L, D, H), m, .006, (5, 2, 4))
        k.box((0, 0, H + .004), (L - .05, D - .05, .004), Mat("soil", "#3a2c20", 1), 0)
    k.box((0, 0, H - .06 if k.n != 3 else H - .02), (L - .03, D - .03, .02), Mat("soil", "#3b2d22", 1, wear=0), 0, (6, 3, 1))
    z = H - .05 if k.n != 3 else H
    if k.n in (0, 3):  # clipped box in balls or a row
        for i in range(3):
            bush(k, ((i - 1) * L * .31, 0, z + .15), .17, [f"twig_box_{j}" for j in range(4)], 170, .085, (1.0, .9, .95), "#e8efe0", low=-.6, start=.6, nv=1)
    elif k.n == 1:  # grasses
        for i in range(230 if not k.lod else 60):
            x, y = k.u(-.45, .45) * L, k.u(-.36, .36) * D
            blade(k, (x, y, z), k.u(0, 360), k.u(2, 20), k.u(.3, .62), k.u(.004, .007) * (1 if not k.lod else 2), Mat("blade", k.pick("#7d8f4c #93a05a #68803e #a89c62"), .6, wear=0, dirt=.1), droop=k.u(.2, .7), nv=4, nu=1)
    else:
        for i in range(4):
            bush(k, ((i - 1.5) * L * .235, k.u(-.02, .02), z + .13), .15, [f"twig_olive_{j % 2}" for j in range(4)] if i % 2 else [f"laurel_{j}" for j in range(3)], 70, .13, (1.05, .9, 1.0), "#e6ecd8", low=-.5, start=.4, nv=1)
    if k.n == 2:
        cig = Mat("paper", "#d8c9a8", .9)
        for i in range(3):
            with k.at(k.u(-.5, .5) * L, -D * .33, z + .02, rx=k.u(20, 60), rz=k.u(0, 360)):
                k.tube([(0, 0, 0), (0, 0, .028)], .0038, cig, 6, detail=True)
    k.touch((0, -D / 2, 0), .6, .7, dirt=True), k.touch((L * .4, -D / 2, H), .3, .6)


@kind("picnic_table", 3, {"park": 7, "yard": 3, "cafe": 2, "restaurant": 1, "waterfront": 4, "playground": 2}, "furniture", scale=(1, 1))
def picnic_table(k):
    L = k.each([1.8, 1.8, 1.5])
    if k.n != 1:
        m = Mat("wood" if k.n == 0 else "wood_paint", ("#8f7753", 0, "#7a3428")[k.n], .85 if k.n == 0 else .5, wear=.8, dirt=.55, var=.12)
        for i in range(5):
            k.box((k.u(-.004, .004), (i - 2) * .146, .735 + k.u(-.002, .002)), (L, .138, .038), m, .005, (6, 1, 1), grain=0)
        for s in (-1, 1):
            for j in (0, 1):
                k.box((k.u(-.004, .004), s * (.62 + .146 * j), .44), (L, .138, .038), m, .005, (6, 1, 1), grain=0)
            x = s * (L / 2 - .3)
            for q in (-1, 1):
                k.beam((x, q * .62, 0), (x, q * .16, .716), .088, .038, m, (1, 0, 0), .004)
            k.box((x + .039, 0, .40), (.038, 1.5, .088), m, .004, (1, 5, 1), grain=1), k.box((x + .039, 0, .67), (.038, .68, .088), m, .004, grain=1)
            k.beam((x - s * .03, 0, .66), (x - s * .52, 0, .69), .06, .035, m, (0, 1, 0), .003), k.beam((x, 0, .4), (x - s * .5, 0, .69), .07, .035, m, (0, 1, 0), .003)
            for q in (-1, 1):
                for z, y in ((.40, .36), (.67, .19)):
                    with k.at(x - .02, q * y, z, ry=-90):
                        k.lathe(fillet([(0, 0), (.011, 0), (.009, .007), (0, .009)], .002), Mat("galv", "#9a9c9c"), 10, detail=True)
    else:  # expanded steel, coated in green plastic, round
        m = Mat("rubber", "#274a34", .5, wear=.3, dirt=.5)
        R = .58
        k.lathe(fillet([(0, .735), (R - .03, .735), (R, .72), (R + .01, .735), (R - .02, .755), (0, .75)], .008), m, 40)
        dk = Mat("rubber", "#0d1510", .9, wear=0, dirt=.4)
        for a in np.linspace(0, TAU, 36, endpoint=False):  # holes, seen as dark lozenges
            for r in (.16, .27, .38, .49):
                if r < .2 and int(round(a / TAU * 36)) % 2:
                    continue
                c, s = math.cos(a), math.sin(a)
                k.add([(c * (r - .038) , s * (r - .038), .7552), (c * r - s * .012 * r / .3, s * r + c * .012 * r / .3, .7552), (c * (r + .038), s * (r + .038), .7552), (c * r + s * .012 * r / .3, s * r - c * .012 * r / .3, .7552)], [[0, 3, 2, 1]], dk, solid=False, detail=True)
        k.tube([(0, 0, 0), (0, 0, .74)], .05, m, 16)
        for i in range(4):
            a = i * TAU / 4 + .4
            d, e = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
            k.tube(fillet([d * .04 + [0, 0, .09], d * .55 + [0, 0, .09], d * .86 + [0, 0, .2], d * .9 + [0, 0, .43]], .1, 4), .026, m, 10)
            with k.at(*(d * .9), rz=math.degrees(a)):
                k.prism(rrect(.28, .62, .06, 4), .43, .452, m, .006)
                for x in (-.08, 0, .08):
                    for y in np.linspace(-.24, .24, 9):
                        k.add([(x - .028, y, .4524), (x, y - .009, .4524), (x + .028, y, .4524), (x, y + .009, .4524)], [[0, 1, 2, 3]], dk, solid=False, detail=True)
        k.lathe(fillet([(.24, 0), (.24, .008), (.06, .012), (.05, .02)], .003), m, 24)
    for s in (-1, 1):
        k.touch((.3 * s, s * .68, .46), .5, .7), k.touch((.4 * s, -.25 * s, .755), .35, .5)


@kind("rope_stanchion", 3, {"sidewalk_shop": 3, "restaurant": 3, "cafe": 1, "office_lobby": 4}, "café")
def rope_stanchion(k):
    n, d = k.each([(3, 1.1), (2, 1.4), (2, 1.2)])
    m = Mat("steel", k.each(["#c9a255", "#c4c6c7", "#c4c6c7"]), .16, wear=.2, dirt=.3) if k.n != 1 else Mat("paint", "#1d1e1f", .4, wear=.4)
    X = [((i - (n - 1) / 2) * d, k.u(-.05, .05)) for i in range(n)]
    for i, (x, y) in enumerate(X):
        with k.at(x, y, 0, k.u(-1, 1), k.u(-1, 1), k.u(-15, 15)):
            if k.n != 1:
                k.lathe(fillet([(0, 0), (.16, 0), (.163, .006), (.155, .016), (.06, .04), (.03, .055), (.026, .07), (.026, .86), (.04, .87), (.04, .90), (.026, .91), (.022, .93), (.034, .95), (.036, .975), (.022, 1.0), (0, 1.004)], [0, .003, .003, .004, .012, .01, .01, .004, .004, .004, .003, .006, .008, .008, .008, 0]), m, 28)
            else:
                k.lathe(fillet([(0, 0), (.17, 0), (.173, .01), (.165, .022), (.033, .034), (.033, .90), (.036, .905), (.036, 1.0), (0, 1.003)], [0, .003, .006, .006, .004, .002, .002, .006, 0]), m, 28)
    for a, b in zip(X[:-1], X[1:]):
        if k.n != 1:
            t = np.linspace(0, 1, 15)
            P = np.column_stack([a[0] + .04 + (b[0] - a[0] - .08) * t, a[1] + (b[1] - a[1]) * t, .885 - .23 * (1 - (2 * t - 1) ** 2)])
            k.tube(P[1:-1], .017 + .0007 * (np.arange(13) % 2), Mat("fleece", k.each(["#7a1420", 0, "#1a1a1c"]), .95, wear=0, dirt=.25, scale=.4), 9, sharp=80)
            for q, z in ((P[:2], 0), (P[-2:][::-1], 0)):
                k.tube([q[0], q[1], q[1] + (q[1] - q[0]) * .3], [.008, .021, .021], m, 10)
        else:
            for y in (0,):
                k.grid(lambda u, v: np.column_stack([a[0] + .036 + (b[0] - a[0] - .072) * u, a[1] + (b[1] - a[1]) * u, .955 + (v - .5) * .05 - .035 * np.sin(u * math.pi)]), 8, 1, Mat("canvas", "#2a4a8a", .8, wear=0, dirt=.2, cut=True, scale=.3))


@kind("chair_stack", 3, {"cafe": 5, "restaurant": 4, "alley": 2, "loading_dock": 1, "sidewalk_shop": 1}, "furniture", back=True, budget=8000)
def chair_stack(k):
    """put away for the night"""
    n = k.each([5, 7, 3])
    fr = Mat("paint", "#1f2021", .4, wear=.7, dirt=.4) if k.n != 1 else STEEL
    seat = k.each([Mat("wood_finish", "#8f5e34", .4, wear=.7, dirt=.3), Mat("plastic", "#2b5a78", .4, wear=.4, dirt=.4), Mat("leather", "#6a1f1c", .5, wear=.7, dirt=.35)])
    for i in range(n):
        with k.at(k.u(-.006, .006), -.035 * i + .1, .075 * i, rz=k.u(-1.6, 1.6)):
            for s in (-1, 1):
                k.tube(fillet([(s * .205, -.21, 0), (s * .185, -.195, .44), (s * .185, .15, .45), (s * .19, .245, .86)], .03, 2), .0105, fr, 7)
                k.tube([(s * .19, .1, .445), (s * .215, .26, 0)], .0105, fr, 7)
                k.lathe(fillet([(0, 0), (.014, 0), (.013, .03), (0, .03)], .002), Mat("rubber", "#1b1b1c", .8), 8, c=(s * .205, -.21, 0), detail=True)
            k.tube([(-.185, -.1, .44), (.185, -.1, .44)], .008, fr, 6, detail=True)
            if k.n == 2:
                k.pillow((0, -.02, .47), (.39, .39, .045), seat, .02, (3, 3, 1), puff=.012), k.pillow((0, .245, .74), (.37, .03, .22), seat, .013, (3, 1, 2), puff=.01)
            else:
                k.grid(lambda u, v: ((u - .5) * .40, -.22 + v * .40, .456 - .014 * np.sin(u * math.pi) * np.sin(np.clip(v * 1.2, 0, 1) * math.pi) - .018 * np.clip(.12 - v, 0, 1) / .12), 6, 6, seat, thick=.009), k.grid(lambda u, v: ((u - .5) * .39, .205 + .05 * v + .022 * np.sin(u * math.pi), .66 + v * .19), 6, 3, seat, thick=.009)
    if k.n == 0:  # a chain through the frames
        ch = Mat("galv", "#a5a7a7", .4, wear=.2)
        P = spline([(-.22, -.18, .30), (-.26, -.24, .55), (-.24, -.26, .72), (-.1, -.33, .74), (.1, -.33, .70), (.24, -.25, .62), (.26, -.2, .3), (.24, -.2, .02), (.34, -.3, .01)], 8)
        q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        for i, l in enumerate(np.arange(0, q[-1], .032)):
            a, b = (np.array([np.interp(l + e, q, P[:, c]) for c in range(3)]) for e in (-.004, .034))
            k.beam(a, b, .016 if i % 2 else .005, .005 if i % 2 else .016, ch, (0, .3, 1), 0, detail=k.lod == 1)
        k.box((.02, -.345, .66), (.045, .02, .05), Mat("steel", "#c9a255", .3), .004), k.tube(fillet([(.005, -.345, .68), (.005, -.345, .72), (.035, -.345, .72), (.035, -.345, .68)], .014, 3), .004, STEEL, 6)


@kind("mop_bucket", 2, {"restaurant": 5, "alley": 4, "loading_dock": 3, "office_lobby": 2, "sidewalk_shop": 1}, "cleaning")
def mop_bucket(k):
    y = Mat("plastic", "#d9a51c", .42, wear=.6, dirt=.6)
    ring = lambda w, d, z, r=.05: np.column_stack([rrect(w, d, r, 3), np.full(16, z)])
    k.loft([ring(.34, .24, .07), ring(.36, .26, .08), ring(.42, .31, .40), ring(.45, .34, .405), ring(.45, .34, .425), ring(.41, .30, .42), ring(.35, .25, .09)], y, sharp=40)
    k.loft([ring(.385, .275, .25), ring(.386, .276, .252)], Mat("film", "#6a6a5c", .12, wear=0, dirt=.3))
    for x in (-1, 1):
        for q in (-1, 1):
            caster(k, x * .15, q * .1, .078, .03, k.u(0, 360))
    # wringer over one end
    w = Mat("plastic", "#c79514", .45, wear=.6, dirt=.6)
    k.loft([ring(.20, .27, .32, .02) + [.10, 0, 0], ring(.24, .30, .52, .02) + [.11, 0, 0], ring(.26, .32, .53, .02) + [.11, 0, 0], ring(.26, .32, .55, .02) + [.11, 0, 0], ring(.22, .28, .55, .02) + [.11, 0, 0], ring(.18, .25, .33, .02) + [.10, 0, 0]], w, sharp=40)
    for i in range(6):
        k.box((.10, -.152, .42), (.012, .01, .16), w, .002) if i == 0 else k.box((.10 + (i - 3) * .034, -.149 - .002 * (i % 2), .43), (.008, .006, .14), Mat("plastic", "#5a4208", .8), .001, detail=True)
    k.tube(fillet([(.17, .165, .53), (.21, .17, .62), (.33, .17, .80), (.33, -.0, .80)], .03, 3), .011, STEEL, 9), k.tube([(.33, .02, .80), (.33, -.14, .80)], .016, BLACK, 9)
    k.tube(fillet([(-.215, -.17, .41), (-.34, -.17, .56), (-.34, .17, .56), (-.215, .17, .41)], .03, 3), .008, STEEL, 8) if k.n == 0 else None
    # the mop
    head = Mat("straw", "#a39a85", .98, wear=0, dirt=.7, var=.15)
    a = np.array([.09, .0, .47]) if k.n == 0 else np.array([-.08, 0, .30])
    b = a + (np.array([-.28, .42, 1.12]) if k.n == 0 else np.array([-.42, .2, 1.15]))
    d = (b - a) / np.linalg.norm(b - a)
    k.tube([a + d * .04, a + (b - a) * .5 + [0, 0, -.004], b], .0125, Mat("wood", "#b5935e", .7, wear=.5, dirt=.4), 9), k.tube([a, a + d * .12], .019, Mat("plastic", "#2b5fa0", .5), 9)
    for i in range(60 if not k.lod else 18):
        t = i * 2.4
        r = k.u(.02, .11)
        e = a + [r * math.cos(t), r * .9 * math.sin(t), -k.u(.06, .20)]
        k.tube([a + d * .03, a + [r * .7 * math.cos(t), r * .7 * math.sin(t), .0], e], [.004, .006, .005], head, 4, sharp=80, least=3)
    k.decal("caution_0", (0, -.158, .22), (0, -1, 0), w=.13, rough=.5)
    k.touch((0, 0, .1), .3, .7, dirt=True)


@kind("wet_floor", 4, {"sidewalk_shop": 2, "restaurant": 4, "grocery": 3, "office_lobby": 3, "alley": 1}, "cleaning")
def wet_floor(k):
    m = Mat("plastic", "#d9a51c", .42, wear=.6, dirt=.5)
    W, H, T = .30, .62, .012
    out = [(-W / 2, 0), (-W / 2 + .03, 0), (-W / 2 + .05, .03), (W / 2 - .05, .03), (W / 2 - .03, 0), (W / 2, 0), (W * .36, H - .03), (W * .28, H), (-W * .28, H), (-W * .36, H - .03)]

    def leaf_(s):
        with k.at(rx=90):
            k.prism(out, -T / 2, T / 2, m, .003, holes=[rrect(.1, .026, .012, 3, 0, H - .045)])
        with k.at(0, -T / 2 - .0008, H * .44):
            k.decal("wet", (0, 0, 0), (0, -1, 0), w=.215, h=.43, flat=True, rough=.4, wear=.4)
    if k.n == 3:  # kicked over, flat
        with k.at(0, 0, .010, rx=-90), k.at(rx=0):
            leaf_(1)
        with k.at(.01, .0, .026, rx=-90, rz=1.5):
            leaf_(1)
    else:
        g = k.each([15, 13, 17])
        with k.at(0, -H * math.sin(math.radians(g)), 0, rx=-g):
            leaf_(1)
        with k.at(0, H * math.sin(math.radians(g)), 0, rz=180), k.at(rx=-g):
            leaf_(1)
        k.tube([(-W * .27, 0, H * .985 * math.cos(math.radians(g))), (W * .27, 0, H * .985 * math.cos(math.radians(g)))], .007, m, 8)
        if k.n == 2:
            k.tube([(-.1, -.13, .16), (-.09, 0, .14), (-.1, .13, .16)], .0025, Mat("straw", "#d9d4c4", .9), 4)


@kind("propane_cage", 2, {"grocery": 2, "parking_lot": 5, "alley": 1, "sidewalk_shop": 1}, "shop front", back=True, scale=(1, 1), budget=8000)
def propane_cage(k):
    W, D, H = k.each([(1.2, .62, 1.62), (.95, .60, .95)])
    fr = Mat("paint", "#d2d1cb" if k.n == 0 else "#35383a", .45, wear=.8, dirt=.5)
    b = .032
    for x in ((-1, 0, 1) if k.n == 0 else (-1, 1)):
        for y in (-1, 1):
            k.box((x * (W - b) / 2, y * (D - b) / 2, H / 2 + .03), (b, b, H - .06), fr, .002, (1, 1, 3))
    lv = (.06, H * .5, H) if k.n == 0 else (.06, H)
    for z in lv:
        for s in (-1, 1):
            k.box((0, s * (D - b) / 2, z), (W, b, b), fr, .002), k.box((s * (W - b) / 2, 0, z), (b, D, b), fr, .002)
        if z < H:
            k.box((0, 0, z + .012), (W - .03, D - .03, .006), Mat("galv", "#8f9292", .5, dirt=.6), 0)
    k.box((0, 0, H + .018), (W + .04, D + .04, .012), fr, .003, (4, 2, 1))
    for x in (-1, 1):
        for y in (-1, 1):
            k.box((x * (W / 2 - .04), y * (D / 2 - .04), .02), (.08, .08, .04), fr, .003)
    y = D / 2 - .004
    netting(k, [(-W / 2, -y, .07), (W / 2, -y, .07), (W / 2, -y, H), (-W / 2, -y, H)], "wiremesh")
    for s in (-1, 1):
        x = s * (W / 2 - .004)
        netting(k, [(x, -y, .07), (x, y, .07), (x, y, H), (x, -y, H)], "wiremesh")
    wh = Mat("paint", "#d5d4ce", .4, wear=.7, dirt=.5)
    for z in lv[:-1]:  # the bottles
        for i in range(4 if k.n == 0 else 3):
            n = 4 if k.n == 0 else 3
            if k.chance(.12):
                continue
            x = (i - (n - 1) / 2) * (W - .06) / n
            with k.at(x + k.u(-.01, .01), k.u(-.03, .05), z + .016, rz=k.u(0, 360)):
                k.lathe(fillet([(.10, 0), (.105, 0), (.105, .03), (.13, .06), (.152, .12), (.152, .27), (.13, .33), (.05, .365), (.02, .37), (0, .37)], [0, .002, .01, .02, .03, .03, .03, .02, .004, 0]), wh, 18)
                k.lathe([(.085, .345), (.09, .445), (.093, .445), (.089, .345)], wh, 14, a0=40, a1=320), k.lathe(fillet([(.022, .37), (.022, .40), (.03, .405), (.03, .425), (0, .43)], .003), Mat("steel", "#b08d4a", .4), 10)
    with k.at(0, -D / 2 - .006, H * .5 if k.n == 0 else H * .62):
        k.box((0, 0, 0), (.44, .003, .21), Mat("paint", "#d5d4ce", .5), .0005), k.decal("propane", (0, -.0025, 0), (0, -1, 0), w=.42, flat=True)
    k.box((W * .02 if k.n else W * .06, -D / 2 - .012, H * .30), (.05, .024, .05), Mat("steel", "#c9a255", .3), .004)
    k.touch((0, -D / 2, H * .3), .3, .6)


@kind("ice_freezer", 2, {"grocery": 4, "parking_lot": 2, "sidewalk_shop": 1}, "shop front", back=True, scale=(1, 1))
def ice_freezer(k):
    W, D, H = k.each([(1.35, .78, 1.75), (.95, .72, 1.55)])
    m = Mat("paint", "#dfe2e2", .35, wear=.7, dirt=.55, fade=.1)
    k.box((0, 0, .06), (W - .08, D - .1, .1), IRON, .004), k.box((0, .02, .09 + (H - .09) / 2), (W, D - .04, H - .09), m, .012, (4, 3, 5))
    n = 2 if k.n == 0 else 1
    h0, h1 = .16, H - .34
    for i in range(n):
        w = (W - .04) / n
        x = (i - (n - 1) / 2) * w
        with k.at(x, -D / 2 + .02, (h0 + h1) / 2, rx=0):
            k.box((0, -.012, 0), (w - .02, .05, h1 - h0), m, .012, (3, 1, 4)), k.box((0, .014, 0), (w - .04, .012, h1 - h0 - .03), Mat("rubber", "#6a6a68", .9), .002)
            s = 1 if i == 0 and n == 2 else -1
            for z in (-1, 1):
                k.box((s * (w / 2 - .06), -.05, z * .11), (.03, .034, .03), STEEL, .004)
                k.box((-s * (w / 2 - .02), -.04, z * (h1 - h0) * .36), (.035, .02, .07), STEEL, .003, detail=True)
            k.tube([(s * (w / 2 - .06), -.066, -.13), (s * (w / 2 - .06), -.066, .13)], .009, STEEL, 8)
            k.decal("ice", (-s * .02, -.0372, .12), (0, -1, 0), w=min(.52, w - .16), h=min(.52, w - .16) * .5, flat=True, rough=.35, wear=.4)
    k.box((0, -D / 2 + .012, H - .17), (W - .02, .03, .29), Mat("paint", "#1f63b0", .35, wear=.6, dirt=.4), .004), k.decal("ice", (0, -D / 2 - .0036, H - .17), (0, -1, 0), w=.72, h=.268, rough=.35, wear=.4)
    k.box((0, .1, H + .03), (.6, .4, .06), IRON, .006), k.decal("tag_4", (W * .3, -D / 2 - .05, h1 - .12), (0, -1, 0), w=.13, flat=True, rot=3)
    for i in range(9):
        k.box((0, -D / 2 + .068, .045 + i * .008), (W - .2, .004, .003), IRON, 0, detail=True)
    k.touch((0, -D / 2, 0), .7, 1, dirt=True), k.touch((0, -D / 2, .9), .25, .6)


@kind("vending_machine", 5, {"grocery": 2, "parking_lot": 2, "alley": 1, "sidewalk_shop": 1, "office_lobby": 3}, "shop front", back=True, scale=(1, 1), lit=True, budget=7000, coarse=520)
def vending_machine(k):
    """0 cans behind the glass, 1 an old one with big buttons, 2 crisps and sweets, 3 bottles, 4 a blue one for water; the light inside stays on at night"""
    from recipes_goods import words
    n = k.n
    W, D, H = .94, .80, 1.83
    m = Mat("paint", k.each(["#a31b15", "#1f2a3a", "#26282b", "#1f5a3c", "#2a6aa8"]), .35, wear=.5, dirt=.45)
    G = lambda c, r=.4: Mat("plastic", c, r, wear=0, dirt=0, dust=0, glow=True)  # noqa: E731
    y, zb = -D / 2, .08
    for x in (-1, 1):
        for q in (-1, 1):
            k.box((x * (W / 2 - .08), q * (D / 2 - .1), .03), (.06, .06, .06), IRON, .003)
    if n == 1:                                                                             # the front is one lit picture with a row of buttons beside it
        k.box((0, 0, (H + zb) / 2), (W, D, H - zb), m, .012, (3, 3, 6)), k.box((-.075, y - .004, 1.08), (.68, .014, 1.24), IRON, .006)
        k.box((-.075, y - .012, 1.08), (.64, .006, 1.20), G("#c9d8e0"), 0)
        for i in range(5):                                                                 # bands like water, a big glass with ice
            k.grid(lambda u, v, i=i: np.column_stack([-.075 + (u - .5) * .636, 0 * u + y - .0155 - i * .0004, .49 + v * (.46 - .07 * i) + .025 * np.sin(u * 7 + i * 1.3) * v]), 12 if not k.lod else 4, 1, G(["#7ab4d0", "#4f94bc", "#2f74a4", "#1f5688", "#153a66"][i]))
        words(k, "COLD", "Chango", .20, "#b8241c", -.075, y - .018, 1.52, .56, glow=True), words(k, "DRINKS", "Chango", .12, "#1f3a66", -.075, y - .018, 1.32, .56, glow=True)
        for i in range(7):
            z = 1.60 - i * .115
            k.box((.355, y - .010, z), (.150, .026, .092), Mat("plastic", "#d8dcd8", .3, wear=.3), .004), k.box((.355, y - .0238, z), (.134, .002, .076), G(["#c4342a", "#e8a02a", "#3f8a4a", "#2f6fae", "#8a4a9a", "#e8e2d4", "#d86a2a"][i]), 0)
            words(k, ["COLA", "ORANGE", "LIME", "SODA", "GRAPE", "WATER", "TEA"][i], "Oswald", .034, "#f4efe2" if i != 5 else "#26282b", .355, y - .0256, z, .10, glow=True)
        words(k, "MURK", "PermanentMarker", .30, "#15171a", -.10, y - .0195, .80, .52), [k.decal(f"stick_{i * 2}", (k.u(-.33, .15), y - .0165, k.u(.55, 1.2)), (0, -1, 0), w=.085, flat=True, rot=k.u(-30, 30)) for i in range(4)]
        side = .355
    else:                                                                                  # a room behind the front, open towards us
        x0, x1, z0, z1, deep = -.42, .20, .42, 1.62, .34
        k.box((0, (D - .10 + deep) / 2 - D / 2 + .05, (H + zb) / 2), (W, D - deep - .02, H - zb), m, .010, (3, 3, 6))
        yy = y + (deep + .02) / 2
        for c, s_ in ((((x0 - W / 2) / 2, yy, (H + zb) / 2), (x0 + W / 2, deep + .04, H - zb)), (((x1 + W / 2) / 2, yy, (H + zb) / 2), (W / 2 - x1, deep + .04, H - zb)),
                      (((x0 + x1) / 2, yy, (z1 + H) / 2), (x1 - x0, deep + .04, H - z1)), (((x0 + x1) / 2, yy, (z0 + zb) / 2), (x1 - x0, deep + .04, z0 - zb))):
            k.box(c, s_, m, .008, (2, 2, 4))
        k.box(((x0 + x1) / 2, y + deep - .005, (z0 + z1) / 2), (x1 - x0, .006, z1 - z0), G("#a9b4b8", .8), 0)
        for x in (x0 + .012, x1 - .012):                                                   # tubes of light in the corners
            k.box((x, y + .06, (z0 + z1) / 2), (.018, .03, z1 - z0 - .02), G("#f4f8fa"), 0)
        rows = {0: 5, 2: 5, 3: 4, 4: 4}[n]
        g = np.random.default_rng((k.seed, 3))
        for r in range(rows):
            z = z0 + .012 + r * (z1 - z0 - .02) / rows
            k.box(((x0 + x1) / 2, y + .19, z), (x1 - x0 - .01, .27, .010), G("#8f9698", .5), 0), k.box(((x0 + x1) / 2, y + .052, z - .004), (x1 - x0 - .01, .006, .030), G("#c9cdcd"), 0)
            cols = {0: 7, 2: 5, 3: 6, 4: 6}[n]
            for c in range(cols):
                x, h = x0 + .045 + (c + .5) * (x1 - x0 - .09) / cols, (z1 - z0) / rows
                k.box((x, y + .0485, z - .004), (.030, .002, .018), G("#f0c83a"), 0, detail=True)
                if g.random() < .07:                                                       # sold out
                    continue
                if n == 0:
                    t = ["#d8a21c", "#2f6fae", "#3f8a4a", "#c4302a", "#8a4a9a", "#d8d4c8", "#e8702a"][(c // 2 + r * 3) % 7]
                    for e in (0, 1) if not k.lod else (0,):
                        k.lathe(fillet([(0, 0), (.024, 0), (.030, .010), (.030, .100), (.024, .112), (0, .112)], .003), G(t, .25), 12, least=5, c=(x, y + .10 + e * .075, z + .006)), k.lathe([(.0302, .035), (.0302, .075)], G("#f0ebdc", .3), 12, least=5, c=(x, y + .10 + e * .075, z + .006), detail=True)
                elif n == 2:
                    t = ["#d8a21c", "#c4302a", "#2f6fae", "#3f8a4a", "#e8702a", "#8a4a9a", "#e8d8b0"][(c * 2 + r * 3) % 7]
                    if r > 2 or r == 0:                                                    # bags
                        k.pillow((x, y + .10, z + h * .42), (.092, .055, h * .72), G(t, .35), .016, (4, 2, 4), puff=.012), k.box((x, y + .067, z + h * .46), (.056, .004, .050), G("#f4efe2"), 0, detail=True)
                    else:
                        k.box((x, y + .11, z + .075), (.040 if c % 2 else .075, .10, .13), G(t, .35), .004), k.box((x, y + .0585, z + .085), (.030, .002, .055), G("#f4efe2"), 0, detail=True)
                    for q in range(3 if not k.lod else 0):                                 # the wire that pushes them out
                        k.lathe([(.040, -.0014), (.0428, 0), (.040, .0014)], G("#c9cdcd"), 10, c=(x, y + .075 + q * .045, z + .045), detail=True) if False else None
                else:
                    t = (["#6a3a1a", "#c4302a", "#e8a02a", "#3f8a4a", "#d8d4c8", "#8a2a5a"] if n == 3 else ["#a8d0e4", "#c4e0ec", "#8fc0dc"])[(c // 2 + r * (2 if n == 3 else 1)) % (6 if n == 3 else 3)]
                    k.lathe(fillet([(0, 0), (.028, 0), (.031, .015), (.031, .120), (.012, .175), (.012, .200), (0, .200)], .006), G(t, .15), 12, least=5, c=(x, y + .10, z + .006))
                    k.lathe([(.0125, .185), (.0145, .186), (.0145, .206), (0, .207)], G(["#c4302a", "#e8e2d4", "#2f6fae"][(c + r) % 3], .4), 9, least=4, c=(x, y + .10, z + .006)), k.lathe([(.0314, .040), (.0314, .092)], G("#efe9da" if n == 3 else "#2f6fae", .4), 12, least=5, c=(x, y + .10, z + .006), detail=True)
        T, c = {0: ("THIRSTY?", "#f7e9c8"), 2: ("SNACKS", "#f0c83a"), 3: ("ICE COLD", "#f4efe2"), 4: ("aqua fria", "#f4f8fa")}[n]
        words(k, T, "Chango" if n != 4 else "CaveatBrush", .10 if n != 4 else .15, c, -.02, y - .0218, 1.725, .74, glow=True)
        k.box(((x0 + x1) / 2, y - .022, .27), (.50, .016, .17), BLACK, .008), k.box(((x0 + x1) / 2, y - .032, .28), (.44, .008, .11), Mat("plastic", "#2f3336", .3, wear=.5), .003), words(k, "PUSH", "Oswald", .035, "#a9adad", (x0 + x1) / 2, y - .0375, .28)
        side = .335
    k.box((side, y - .024 if n != 1 else y - .006, 1.12 if n != 1 else .74), (.20, .020, .52 if n != 1 else .20), Mat("steel", "#5a5e60", .4, wear=.4, dirt=.4), .004)      # where one pays
    if n != 1:
        k.box((side, y - .0355, 1.32), (.13, .004, .045), G("#0c2417", .2), 0), words(k, "$2.75", "ShareTechMono", .026, "#58e08a", side, y - .0385, 1.32, glow=True)
        for r in range(4):
            for c in range(3):
                k.box((side + (c - 1) * .038, y - .036, 1.262 - r * .036), (.030, .006, .028), Mat("plastic", "#cfd1cf", .4, wear=.3), .002, detail=True)
        k.box((side, y - .036, 1.065), (.10, .008, .040), BLACK, .003), k.box((side, y - .0405, 1.065), (.075, .002, .004), G("#58e08a"), 0), k.box((side, y - .036, .965), (.012, .008, .040), BLACK, .002)
        if n in (0, 3):
            k.box((side + .005, y - .0215, .70), (.15, .001, .17), Mat("paper", "#f3f0e6", .8), 0)
            for i, t in enumerate(("out of", "the good", "one") if n == 0 else ("no $1", "bills", ":(")):
                words(k, t, "GochiHand", .030, "#1c2f8a", side + .005, y - .0225, .750 - i * .048, .12)
        if n in (2, 3):
            [k.decal(f"stick_{i * 2 + n}", (k.u(-.40, .10), y - .0215, k.u(.10, .16)), (0, -1, 0), w=.06, flat=True, rot=k.u(-30, 30)) for i in range(2)]
    else:
        k.box((side, y - .0175, .79), (.012, .006, .040), BLACK, .001), k.box((side, y - .0175, .72), (.10, .006, .022), BLACK, .002), k.box((-.075, y - .012, .27), (.42, .024, .17), BLACK, .010)
    k.box((W / 2 - .02, y - .034, .56), (.028, .016, .05), STEEL, .003, detail=True)
    k.touch((.2, y, .85), .25, .6), k.touch((0, y, .05), .6, 1, dirt=True)


# ------------------------------------------------------------------ on the front of a shop
def neon(k, P, r, c):
    k.tube(P, r, Mat("ceramic", c, .2, wear=0, dirt=0, dust=0, glow=True), 6, least=4)


@kind("open_sign", 5, {"wall_shop": 9, "wall_door": 1}, "sign", mount=(1.7, 2.2), lit=True)
def open_sign(k):
    """in the window or beside the door, humming"""
    if k.n in (0, 1):  # glass tubes on a black board
        W, H = .56, .28
        k.box((0, -.016, 0), (W, .012, H), Mat("plastic", "#101112", .25, wear=.2, dirt=.35), .004)
        t = np.linspace(0, TAU, 33)[:-1]
        e = np.column_stack([(W / 2 - .025) * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .55, np.full(32, -.036), (H / 2 - .025) * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .55])
        a, b = [("#4fb7ff", "#ff5a3c"), ("#7dff9a", "#ff4fa0")][k.n]
        k.tube(e[:-1], .0055, Mat("ceramic", a, .2, wear=0, dirt=0, glow=True), 6, least=4)
        s, h = .046, .062
        L = {"O": [[(math.cos(q) * s, math.sin(q) * h) for q in np.linspace(1.7, 1.45 + TAU, 15)]], "P": [[(-s * .8, -h), (-s * .8, h), (s * .3, h), (s * .85, h * .55), (s * .3, h * .05), (-s * .72, h * .05)]],
             "E": [[(s * .75, h), (-s * .75, h), (-s * .75, -h), (s * .75, -h)], [(-s * .65, 0), (s * .55, 0)]], "N": [[(-s * .8, -h), (-s * .8, h), (s * .8, -h), (s * .8, h)]]}
        for i, ch in enumerate("OPEN"):
            for st in L[ch]:
                q = fillet([(x, z) for x, z in st], .012, 2) if ch != "O" else np.array(st)
                P = np.column_stack([q[:, 0] + (i - 1.5) * .113, np.full(len(q), -.040), q[:, 1]])
                neon(k, P, .006, b)
                for e_ in (P[0], P[-1]):
                    k.tube([e_, e_ + [0, .02, 0]], .0065, BLACK, 6, detail=True)
        for x in (-1, 1):
            k.tube([(x * W * .4, -.012, H / 2), (x * W * .3, -.008, H / 2 + .16)], .0012, STEEL, 3), k.lathe([(.008, 0), (0, .006)], STEEL, 8, c=(x * W * .3, -.008, H / 2 + .16), detail=True)
        k.box((0, -.012, -H / 2 - .02), (.12, .02, .04), BLACK, .004), k.tube(spline([(.05, -.01, -H / 2 - .03), (.09, -.01, -H / 2 - .12), (.2, -.008, -H / 2 - .2), (.24, -.006, -H / 2 - .42)], 5), .003, CORD, 5)
    elif k.n == 2:  # dots of light
        W, H = .48, .24
        k.box((0, -.014, 0), (W, .02, H), Mat("plastic", "#0f1011", .3, wear=.3, dirt=.3), .006)
        F = {"O": ["111", "101", "101", "101", "111"], "P": ["111", "101", "111", "100", "100"], "E": ["111", "100", "110", "100", "111"], "N": ["1001", "1101", "1011", "1001", "1001"]}
        x = -.166
        for ch in "OPEN":
            for r, row in enumerate(F[ch]):
                for c, v in enumerate(row):
                    if v == "1":
                        k.box((x + c * .021, -.026, .046 - r * .023), (.013, .006, .013), Mat("ceramic", "#ff3a24", .2, wear=0, dirt=0, glow=True), .002)
            x += .021 * len(F[ch][0]) + .024
        for i in range(24):
            a = i / 24 * TAU
            k.box(((W / 2 - .02) * np.clip(1.3 * math.cos(a), -1, 1), -.026, (H / 2 - .02) * np.clip(1.3 * math.sin(a), -1, 1)), (.011, .006, .011), Mat("ceramic", "#3a7dff", .2, wear=0, dirt=0, glow=True), .002)
        k.tube([(-.15, -.01, H / 2), (0, -.006, H / 2 + .12), (.15, -.01, H / 2)], .001, STEEL, 3)
    else:  # painted board on a string
        W, H = (.36, .16) if k.n == 3 else (.30, .30)
        m = Mat("wood_paint", ("#e4dfd0", "#23466a")[k.n - 3], .5, wear=1, dirt=.35)
        with k.at(ry=k.u(-3, 3)):
            if k.n == 3:
                k.box((0, -.016, 0), (W, .014, H), m, .003, (4, 1, 2), grain=0), k.box((0, -.0232, 0), (W - .03, .0015, H - .03), Mat("wood_paint", "#24604a", .5, wear=1), .0004)
                fg = "#e8e2d0"
            else:
                with k.at(0, -.009, 0, rx=90):
                    k.prism(circle(W / 2, 36)[:, :2], 0, .014, m, .003, grain=0)
                fg = "#f1c95a"
            with k.at(0, -.0243, 0, rx=90):
                k.letters("OPEN", "AlfaSlabOne" if k.n == 3 else "Lobster", .06 if k.n == 3 else .062, .0022, Mat("paint", fg, .5, wear=.5), 0, 0 if k.n == 3 else .025), k.n == 4 and k.letters("come in, we're bored", "Kalam-Bold", .015, .0012, Mat("paint", "#e8e2d0", .6), 0, -.055, width=.22)
            for x in (-1, 1):
                k.tube([(x * W * .38, -.016, H / 2 - .02), (0, -.006, H / 2 + .16)], .0016, Mat("straw", "#a58a5a", .9), 4)
            k.lathe(fillet([(0, 0), (.009, .001), (.006, .008), (0, .01)], .001), Mat("steel", "#b08d4a", .4), 10, c=(0, -.008, H / 2 + .158), detail=True)


@kind("barber_pole", 2, {"wall_shop": 2}, "sign", mount=(1.8, 2.1), lit=True)
def barber_pole(k):
    H, r = k.each([(.52, .055), (.62, .065)])
    c = Mat("steel", "#c4c6c7", .18, wear=.2, dirt=.3)
    k.box((0, -.010, 0), (.10, .02, H + .1), c, .004)
    with k.at(0, -.10, 0):
        for s in (-1, 1):
            with k.at(0, 0, s * H / 2, rx=0 if s > 0 else 180):
                k.lathe(fillet([(r + .002, -.02), (r + .014, -.018), (r + .014, .02), (r - .005, .035), (r * .75, .06), (.02, .085), (.014, .1), (0, .105)], .006), c, 28)
            k.beam((0, .09, s * H * .44), (0, .03, s * H * .5), .045, .02, c, (1, 0, 0), .004)
        w, a, b = lin("#efece2"), lin("#a81a1a"), lin("#1c3f86")

        def tint(u, v):
            q = (u + v * H / (TAU * r) * 1.35) % 1
            return np.where((q < .22)[:, None], a, np.where(((q > .5) & (q < .72))[:, None], b, w))
        # bands follow the slope: the grid is sheared with them
        n = 18
        slope = H / (TAU * r) * 1.35
        for i, (q0, q1, col) in enumerate(((0, .22, "#b01c1c"), (.22, .5, "#efece2"), (.5, .72, "#1f4796"), (.72, 1, "#efece2"))):
            def f(u, v, q0=q0, q1=q1):
                t = (q0 + (q1 - q0) * u - v * slope) * TAU
                return np.column_stack([r * np.cos(t), r * np.sin(t), (v - .5) * H])
            k.grid(f, 3 if q1 - q0 < .25 else 4, 26, Mat("ceramic", col, .08, wear=0, dirt=.1, var=0, glow=True), solid=True, sharp=80)


@kind("poster_layers", 5, {"wall_low": 3, "alley": 3, "wall_shop": 2, "construction": 3}, "paper", mount=(1.2, 1.5), budget=3000)
def poster_layers(k):
    """bills pasted over bills, edges coming away, half of them torn off"""
    n, W, H = k.each([(6, 1.5, 1.25), (3, .95, .65), (4, 1.0, 1.2), (2, .5, .65), (8, 1.95, 1.25)])
    w, h = .46, .61
    slots = [(i, j) for j in range(max(1, int(H / h))) for i in range(max(1, int(W / w)))]
    o = 0
    glue = Mat("paper", "#b9b2a0", .9, wear=0, dirt=.6)
    pick = list(k.r.permutation(6))
    for q in range(n + len(slots) // 2):
        i, j = slots[q % len(slots)]
        o += .0007
        x, z = (i - (int(W / w) - 1) / 2) * w * 1.03 + k.u(-.012, .012), (j - (max(1, int(H / h)) - 1) / 2) * h * 1.02 + k.u(-.015, .015)
        lab = pick[(q // len(slots) * 2 + (i + j * 2)) % 6] if q < len(slots) else pick[(q * 5 + 1) % 6]
        c = int(k.r.integers(4))
        lift = k.u(.0, .05) if q >= len(slots) // 2 else 0
        with k.at(x, -o - .0012, z, ry=k.u(-1.6, 1.6)):
            def f(u, v, c=c, lift=lift, sd=q):
                a, b = (u if c in (0, 1) else 1 - u), (v if c in (0, 2) else 1 - v)
                p = np.clip(.30 - np.hypot(a, b * 1.3), 0, 1) / .30
                P = np.column_stack([(u - .5) * w, 0 * u, (v - .5) * h])
                P[:, 1] -= lift * p ** 1.6 + .0012 * vnoise(P, .06, sd, 2)
                P[:, 0] += (.5 - u) * lift * p * .6
                return P
            k.grid(f, 9, 11, Mat(label=f"poster_{lab}", rough=.75, wear=.35, dirt=.4, fade=.18, dust=.1))
    for i in range(k.each([5, 2, 4, 1, 7])):  # rags of older ones
        k.decal(f"rip_{i % 3}", (k.u(-.5, .5) * W, -o - .002 - i * .0004, k.u(-.55, .55) * H), (0, -1, 0), w=k.u(.12, .26), flat=True, rot=k.u(0, 360), curl=.004, rough=.95)


@kind("gumball_machine", 2, {"grocery": 3, "sidewalk_shop": 2, "office_lobby": 1}, "shop front", back=True, budget=7000)
def gumball_machine(k):
    red = Mat("paint", k.each(["#a8201a", "#1f5a3a"]), .3, wear=.6, dirt=.35)
    ch = Mat("steel", "#c4c6c7", .2, wear=.2, dirt=.35)
    H = .78
    k.lathe(fillet([(0, 0), (.16, 0), (.165, .012), (.15, .03), (.05, .06), (.03, .09), (.03, H - .02), (.055, H), (0, H)], .01), Mat("paint", "#1f2021", .4, wear=.6, dirt=.5), 28)
    for x in ((0,) if k.n == 0 else (-.13, .13)):
        with k.at(x, 0, H):
            if k.n:
                k.box((0, 0, -.005), (.24, .2, .012), ch, .003)
            ring = lambda w, z, r=.02: np.column_stack([rrect(w, w, r, 3), np.full(16, z)])
            k.loft([ring(.19, 0), ring(.19, .02), ring(.17, .03), ring(.165, .16), ring(.18, .17), ring(.18, .185), ring(.10, .19)], red, sharp=35)
            # crank and flap
            with k.at(0, -.086, .115, rx=90):
                k.lathe(fillet([(0, 0), (.034, 0), (.034, .008), (.022, .012), (.022, .022), (0, .022)], .002), ch, 20), k.box((0, 0, .026), (.05, .011, .012), ch, .003, rot=0)
            k.box((0, -.092, .045), (.055, .016, .045), ch, .004)
            cols = ["#c23a2a", "#e0b02a", "#3a7a3f", "#e6e0d4", "#2f5fa5", "#d97a2a", "#c65a8a"]
            if k.n == 0:  # globe: the balls lie against the glass
                R = .135
                C = np.array([0, 0, .19 + R * .92])
                for i in range(330):
                    zc = 1 - 2 * (i + .5) / 330
                    a = i * 2.399963
                    d = np.array([math.sqrt(1 - zc * zc) * math.cos(a), math.sqrt(1 - zc * zc) * math.sin(a), zc])
                    if zc > .42 + .06 * math.sin(a * 2) or zc < -.86 or (d[1] > .75) or (k.lod and i % 4):
                        continue
                    r_ = .0115 * (1 if not k.lod else 1.8)
                    k.lathe([(0, -r_), (r_ * .75, -r_ * .66), (r_, 0), (r_ * .75, r_ * .66), (0, r_)], Mat("ceramic", k.pick(cols), .15, wear=0, dirt=.05), 6, c=tuple(C + d * (R - .013)), least=4, sharp=90)
                k.lathe([(0, .19 + R * .92 + R * .36), (R * .9, .19 + R * .92 + R * .36)], Mat("ceramic", "#a5542a", .3, wear=0), 16, detail=True)
                k.lathe(fillet([(.055, C[2] + R * .90), (.062, C[2] + R * .93), (.055, C[2] + R * 1.03), (.02, C[2] + R * 1.09), (0, C[2] + R * 1.09)], .004), red, 20), k.lathe(fillet([(0, C[2] + R * 1.09), (.012, C[2] + R * 1.1), (.012, C[2] + R * 1.2), (0, C[2] + R * 1.21)], .003), ch, 12)
                k.lathe([(.075, .19), (.085, .2), (.082, .206), (.06, .205)], ch, 20)
            else:
                for z in (.19, .40):
                    k.loft([ring(.185, z), ring(.185, z + .012)], ch)
                for a in (-1, 1):
                    for b in (-1, 1):
                        k.box((a * .084, b * .084, .30), (.012, .012, .21), ch, .002)
                fillc = cols if x < 0 else ["#c8842c", "#b8742a", "#a5642a"]
                for i in range(6 if not k.lod else 4):
                    for j in range(6 if not k.lod else 4):
                        for (dx, dy) in ((1, 0), (0, 1)):
                            if k.lod == 0 or dx:
                                st = .026 if not k.lod else .04
                                u_ = (i - (2.5 if not k.lod else 1.5)) * st + k.u(-.003, .003)
                                zz = .212 + j * (.025 if not k.lod else .04)
                                if zz > .37:
                                    continue
                                for sg in ((-1, 1) if dx == 0 else (-1,)):
                                    p = (u_, -.074, zz) if dx else (sg * .074, u_, zz)
                                    k.lathe([(0, -.0118), (.0108, -.005), (.0108, .005), (0, .0118)], Mat("ceramic", k.pick(fillc), .15, wear=0, dirt=.05), 6, c=p, least=4, sharp=90)
                k.loft([ring(.19, .412), ring(.19, .43), ring(.14, .46), ring(.06, .465)], red, sharp=35)
    k.touch((0, -.1, H + .1), .1, .8)


def hanging(k, what, col, x, z, turn=0.0, seed=0):
    """a garment on a hanger, seen edge-on along the rail"""
    w, h = {"shirt": (.44, .68), "dress": (.42, 1.12), "coat": (.50, .98), "trousers": (.30, .98)}[what]
    m = Mat("canvas" if what != "dress" else "fleece", col, .95, wear=0, dirt=.15, var=.05, scale=.6, cut=True)
    with k.at(x, 0, z, rz=turn):
        k.tube(spline([(0, .0, .035), (0, .012, .052), (0, .028, .04), (0, .018, .02), (0, .0, .0), (0, 0, -.03)], 4), .0016, STEEL, 4), k.tube([(0, -w * .43, -.085), (0, 0, -.03), (0, w * .43, -.085)], .006, Mat("plastic", k.pick("#1d1d1e #d8d5cc #6a4a30"), .4), 5)
        for s in (-1, 1):  # front and back hang apart a little, folds run down
            def f(u, v, s=s):
                y = (u - .5) * w * (1 - .0 * v)
                top = -.03 - .055 * np.abs(u - .5) * 2 - .02 * (np.abs(u - .5) < .14) * (s > 0)
                fold = np.sin(u * 19 + seed + 2 * np.sin(v * 3)) * .014 * v + np.sin(u * 7 + seed * 2) * .012 * v
                thick = (.018 + .02 * np.sin(np.clip(v * 1.2, 0, 1) * math.pi)) * np.sqrt(np.clip(1 - (2 * np.abs(u - .5)) ** 4, 0, 1))
                flare = {"dress": 1 + .25 * v, "coat": 1 + .1 * v}.get(what, 1)
                return np.column_stack([s * thick + fold * .8, y * flare, top - v * h + .012 * np.sin(u * 9 + seed)])
            k.grid(f, 10, 7, m)
        if what in ("shirt", "coat"):  # sleeves
            for s in (-1, 1):
                L = .56 if what == "coat" or seed % 2 else .24
                k.tube(spline([(0, s * w * .44, -.10), (.004, s * w * .52, -.10 - L * .3), (0, s * w * .53, -.10 - L * .7), (.006, s * w * .52, -.10 - L)], 3), [.045] * 3 + [.05] * 3 + [.045] * 3 + [.04], m.but(tint=m.tint * .94), 8, flat=.42, caps=False, sharp=80, up=(1, 0, 0))


@kind("clothes_rail", 3, {"sidewalk_shop": 6, "market": 5, "sidewalk_home": 1}, "shop front", scale=(1, 1), budget=8000)
def clothes_rail(k):
    L, H = k.each([1.3, 1.1, 1.5]), 1.5
    m = Mat("steel", "#c0c2c3", .25, wear=.2, dirt=.35) if k.n != 1 else Mat("paint", "#1e1f20", .45, wear=.6)
    for s in (-1, 1):
        k.tube([(s * L / 2, -.23, .09), (s * L / 2, .23, .09)], .013, m, 9), k.tube([(s * L / 2, 0, .09), (s * L / 2, 0, H)], .013, m, 10)
        for y in (-.2, .2):
            caster(k, s * L / 2, y, .085, .025, k.u(0, 360))
    k.tube([(-L / 2 - .05, 0, H), (L / 2 + .05, 0, H)], .0145, m, 10), k.tube([(-L / 2, 0, .16), (L / 2, 0, .16)], .009, m, 8)
    n = k.each([12, 9, 13])
    kinds_ = k.each([["shirt", "shirt", "coat", "dress"], ["coat", "coat", "shirt"], ["dress", "shirt", "dress", "trousers"]])
    pal = k.each([["#2f4058", "#b7ad98", "#7a3a34", "#4a5a4a", "#c98a3c", "#1f2023", "#8aa0b0", "#d9d2c2"], ["#5a4632", "#1f2023", "#3a4a3a", "#6a6a6c", "#8a5a34"], ["#8a3a4a", "#c9b48c", "#2c4a5a", "#d9d2c2", "#a55a34", "#5a4a6a", "#4a6a5a"]])
    x = -L / 2 + .09
    for i in range(n):
        x += (L - .2) / n * k.u(.75, 1.2)
        if x > L / 2 - .08:
            break
        hanging(k, kinds_[i % len(kinds_)], k.pick(pal), x, H - .0 - .018, k.u(-13, 13), i)
    with k.at(-L * .18, -.27, H + .02):
        k.tube([(0, .27, 0), (0, .0, .02)], .003, STEEL, 4), k.decal(f"tag_{(2, 7, 1)[k.n]}", (0, -.001, .08), (0, -1, 0), w=.17, flat=True)


def spined(k, i, w, h, t, x, z, front):
    """a book on a shelf in few triangles: covers, pages set back at the top, the spine"""
    c = Mat("paper", k.pick("#23415a #d9d2c0 #c2963c #8f3028 #4d6b52 #e9e4da #6b3f54 #16181c #2f6f63 #5a4a3a"), .5, wear=.4)
    y = front + w / 2
    for s in (-1, 1):
        k.box((x + s * (t / 2 - .001), y, z + h / 2), (.002, w, h), c, 0, detail=True)
    k.box((x, y + .001, z + h / 2 - .003), (t - .003, w - .004, h - .008), Mat("paper", k.pick("#d8cfb8 #cbbd98 #e2dcce"), .9, wear=0, dirt=.3, scale=.4), 0) if not k.lod else k.box((x, y, z + h / 2), (t, w, h), c, 0)
    k.add([(x - t / 2, front - .0004, z), (x + t / 2, front - .0004, z), (x + t / 2, front - .0004, z + h), (x - t / 2, front - .0004, z + h)], [[0, 1, 2, 3]], Mat(label=f"spine_{i % 24}", rough=.45, wear=.6, dirt=.3), [(0, 0), (1, 0), (1, 1), (0, 1)], solid=False)


@kind("book_cart", 3, {"sidewalk_shop": 4, "market": 2, "stoop": 1}, "books", back=True, scale=(1, 1), budget=8000)
def book_cart(k):
    """the dollar books outside the bookshop"""
    W, H, D = k.each([(.95, 1.0, .34), (.75, .82, .30), (1.0, .60, .34)])
    m = Mat("wood_finish" if k.n == 0 else "wood_paint", k.each(["#7a5030", "#3a5a4a", "#a8842e"]), .5, wear=.9, dirt=.35)
    z0 = .10
    for s in (-1, 1):
        k.box((s * (W / 2 - .01), 0, z0 + (H - z0) / 2), (.02, D, H - z0), m, .003, (1, 2, 4), grain=2)
        for y in (-1, 1):
            caster(k, s * (W / 2 - .06), y * (D / 2 - .05), z0, .035, k.u(0, 360))
    n = k.each([3, 2, 1])
    sh = [z0 + .01 + i * (H - z0 - .03) / n for i in range(n)]
    for z in sh:
        k.box((0, 0, z), (W - .04, D, .02), m, .002, (4, 1, 1), grain=0)
    k.box((0, D / 2 - .008, z0 + (H - z0) / 2), (W - .04, .012, H - z0), m, .001, (3, 1, 3), grain=0)
    for r, z in enumerate(sh):
        x = -W / 2 + .025
        i = int(k.r.integers(24))
        while x < W / 2 - .055:
            t, h, w = k.u(.016, .042) * (1.25 if k.n == 0 else 1), k.u(.17, .245), .15
            if k.lod:
                t *= 2.2
            if k.chance(.05):
                x += k.u(.02, .05)
            if x + t > W / 2 - .03:
                break
            i += 1 + int(k.r.integers(3))
            spined(k, i, w, min(h, (H - z0) / n - .05), t, x + t / 2, z + .0105, -D / 2 + k.u(.01, .035))
            x += t + .0012
    for i in range(2 if k.n != 2 else 5):  # more on top or in piles
        with k.at((i - .5) * .3 if k.n != 2 else (i - 2) * .17, k.u(-.03, .03), H + .001 if k.n != 2 else sh[0] + .27):
            [book(k, i * 3 + j, .14, .21, .022, 0, 0, j * .0225, k.u(-20, 20)) for j in range(2 if k.n else 1)] if k.n != 2 else None
    with k.at(W * .22, -D / 2 - .004, H - .06):
        k.decal(f"tag_{(12, 7, 8)[k.n]}", (0, 0, 0), (0, -1, 0), w=.16, flat=True, rot=k.u(-4, 4))
    k.touch((0, -D / 2, H * .6), .4, .7)


@kind("sale_table", 4, {"sidewalk_home": 3, "driveway": 5, "market": 4, "stoop": 1, "yard": 2}, "yard sale", scale=(1, 1), budget=8000)
def sale_table(k):
    """a folding table with somebody's things"""
    W, D, H = k.each([(1.8, .74, .73), (1.2, .6, .73), (1.8, .74, .73), (1.2, .6, .73)])
    top = Mat("plastic_grain", "#cfcdc4", .55, wear=.4, dirt=.5)
    k.prism(rrect(W, D, .03, 3), H - .042, H, top, .008)
    leg = Mat("paint", "#7d8082", .4, wear=.5, dirt=.4)
    for s in (-1, 1):
        x = s * (W / 2 - .25)
        k.tube(fillet([(x, -D / 2 + .1, H - .04), (x + s * .1, -D / 2 + .06, .02), (x + s * .1, D / 2 - .06, .02), (x, D / 2 - .1, H - .04)], .04, 3), .0135, leg, 9), k.tube([(x + s * .04, -D / 2 + .08, H * .55), (x + s * .04, D / 2 - .08, H * .55)], .009, leg, 7), k.tube([(x + s * .04, 0, H * .55), (x - s * .2, 0, H - .045)], .008, leg, 6)
    if k.n in (1, 2):  # cloth over it
        c = Mat("canvas", k.each([0, "#a8433a", "#35506e", 0]), .95, wear=0, dirt=.2, cut=True, var=.04)

        def cl(u, v):
            x, y = (u - .5) * (W + .5), (v - .5) * (D + .5)
            ox, oy = np.clip(np.abs(x) - W / 2 - .004, 0, 1), np.clip(np.abs(y) - D / 2 - .004, 0, 1)
            z = H + .003 - np.hypot(ox, oy) * (1 - .1 * (ox > 0) * (oy > 0)) - .0
            f = .02 * np.sin(x * 17 + 2) * (oy > 0) * np.clip(oy / .1, 0, 1) + .02 * np.sin(y * 19) * (ox > 0) * np.clip(ox / .1, 0, 1)
            return np.column_stack([np.clip(x, -W / 2 - .006, W / 2 + .006) + np.sign(x) * (ox > 0) * (.012 + f), np.clip(y, -D / 2 - .006, D / 2 + .006) + np.sign(y) * (oy > 0) * (.012 + f), z])
        k.grid(cl, 40, 24, c)
    z = H + .004
    mug = lambda x, y, c: (k.lathe(fillet([(0, .004), (.03, 0), (.038, .004), (.039, .09), (.0365, .09), (.035, .008), (0, .008)], .002), Mat("ceramic", c, .15, wear=.1, dirt=.15), 18, c=(x, y, z)), k.tube(spline([(x + .038, y, z + .072), (x + .062, y, z + .068), (x + .064, y, z + .035), (x + .038, y, z + .02)], 3), .0048, Mat("ceramic", c, .15, wear=.1), 6))
    plate = lambda x, y, r, c, n=1: [k.lathe(fillet([(0, .002), (r * .6, 0), (r, .016), (r * .98, .018), (r * .6, .005), (0, .005)], .002), Mat("ceramic", c, .15, wear=.1, dirt=.12), 24, c=(x + k.u(-.003, .003), y, z + i * .006)) for i in range(n)]
    if k.n in (0, 3):
        plate(-W * .36, .1, .125, "#d6d8d2", 5), plate(-W * .36, -.18, .085, "#4a6a86", 4), mug(-W * .22, -.2, "#a8433a"), mug(-W * .17, -.1, "#d9c9a0"), mug(-W * .23, .0, "#2f4a5a")
        k.lathe(fillet([(0, .003), (.05, 0), (.06, .02), (.085, .12), (.06, .2), (.045, .25), (.06, .28), (.056, .28), (.04, .25), (0, .24)], .02), Mat("ceramic", k.pick("#3a6a6a #8a4a34"), .2, wear=.05), 24, c=(-W * .10, .16, z))
        with k.at(.12, .1, z, rz=12):  # a table lamp
            k.lathe(fillet([(0, 0), (.07, 0), (.07, .015), (.02, .04), (.045, .12), (.03, .2), (.008, .23), (.008, .33)], .012), Mat("ceramic", "#c9b48c", .25), 20), k.lathe([(.13, .26), (.08, .44), (.078, .44), (.128, .26)], Mat("paper", "#e6dcc2", .9, wear=0, dirt=.25), 26)
        for i in range(4):
            book(k, 2 + i, .15, .22, .025, .34, -.12, z + .0252 * i, k.u(-15, 15))
        for i in range(5):  # records
            with k.at(W * .36, .02 + i * .008 - .02, z + .152, rx=-6 - i, rz=2):
                k.box((0, 0, 0), (.31, .004, .31), Mat("paper", k.pick("#a8433a #d9c9a0 #23415a #3a3a3c #c98a3c"), .6, wear=.6), .0005), i == 0 and k.decal("flyer_2", (0, -.0025, 0), (0, -1, 0), w=.30, h=.30, flat=True)
        k.box((W * .36, .06, z + .06), (.34, .09, .12), Mat("cardboard", "#b0865a", .9), .002)
    if k.n == 1:  # lemonade
        with k.at(-.2, .05, z):
            k.lathe(fillet([(0, .004), (.075, 0), (.08, .01), (.085, .24), (.07, .28), (.074, .285), (.07, .285), (.066, .28), (0, .27)], .01), Mat("ceramic", "#e6d98a", .08, wear=0, dirt=.05), 26), k.tube(spline([(.084, 0, .23), (.14, 0, .2), (.135, 0, .09), (.082, 0, .06)], 4), .009, Mat("ceramic", "#c9d6d2", .08, wear=0), 7)
        for i in range(3):
            with k.at(.02 + i * .1, -.12 + .05 * (i % 2), z):
                paper_cup(k, "cup_2", lid=False)
        for i in range(6):
            fruit(k, "lemon", .32 + .062 * (i % 3), .06 + .062 * (i // 3) + .02 * (i % 3), z + .03, 9)
        with k.at(0, -D / 2 - .058, H - .2):
            k.box((0, 0, 0), (.56, .004, .32), Mat("cardboard", "#e3dfd2", .9, wear=0), .001), [(k.at(0, -.0026, y_, rx=90).__enter__(), k.letters(t, f, s_, .0006, Mat("paper", c_, .9, wear=0)), k.ops.pop()) for t, f, s_, y_, c_ in (("LEMONADE", "Chango", .050, .055, "#c23a2a"), ("50c · or advice, free", "Kalam-Bold", .030, -.06, "#23415a"))]
    if k.n == 2:  # toys and odds
        with k.at(-.6, 0, z):
            for i in range(5):
                k.box((k.u(-.12, .12), k.u(-.16, .16), .022 + .045 * (i == 4)), (.045, .045, .045), Mat("wood_paint", k.pick("#b5342a #2f5fa5 #d9a52a #3f7a4a"), .5, wear=.7), .003, rot=0)
        with k.at(-.2, .08, z, rz=25):  # tin truck
            r_ = Mat("paint", "#a8322a", .35, wear=.9, dirt=.3)
            k.box((0, 0, .055), (.26, .1, .02), IRON, .003), k.box((-.085, 0, .105), (.08, .096, .08), r_, .01), k.box((.05, 0, .10), (.16, .10, .06), Mat("paint", "#d9a52a", .35, wear=.9), .006)
            for a in (-.085, .02, .09):
                for s in (-1, 1):
                    with k.at(a, s * .05, .03, rx=90):
                        k.lathe(fillet([(0, -.012), (.03, -.012), (.03, .012), (0, .012)], .004), Mat("rubber", "#1c1c1d", .8), 14)
        with k.at(.18, .05, z + .11, rz=-15):  # a globe on its foot
            k.lathe([(.11 * math.cos(a), .02 + .11 * math.sin(a)) if abs(a) < 1.57 else (0, .02 + .11 * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 13)], Mat("plastic", "#3a6a8a", .35, wear=0, dirt=.1), 24, sharp=90, tint=lambda P: np.where((vnoise(P, .07, 11, 3) > .54)[:, None], lin("#9a9a5a"), lin("#3a6a8a"))), k.lathe(fillet([(0, -.11), (.07, -.11), (.07, -.1), (.012, -.09), (.01, -.08)], .004), Mat("wood_finish", "#6a4226", .4), 20)
        for i in range(6):
            book(k, 5 + i, .13, .19, .02, .56, -.05, z + .0202 * i, k.u(-15, 15))
        with k.at(.52, .2, z):
            crumple(k, (0, 0, .03), .03)
        mug(.0, -.22, "#d9d2c2"), mug(.09, -.24, "#3a6a6a")
    k.decal(f"tag_{(12, 3, 7, 13)[k.n]}", (W * .1 if k.n != 1 else W * .42, -D / 2 + .1, z + .0015), (0, -.35, 1), (0, 1, .3), w=.12, flat=True)


@kind("balloon_sign", 3, {"sidewalk_home": 2, "sidewalk_shop": 2, "stoop": 1}, "sign", scale=(1, 1))
def balloon_sign(k):
    """an open house: a board and three balloons that pull at their strings"""
    W, H = .62, .92
    fr = Mat("paint", "#d8d6cf", .45, wear=.7, dirt=.4)
    for s in (-1, 1):
        with k.at(0, s * .22, 0, rx=s * 13):
            with k.at(0, 0, H / 2, rx=90):
                k.prism(rrect(W, H, .02, 3), -.009, .009, fr, .003)
            for x in (-1, 1):
                k.box((x * (W / 2 - .05), 0, -.002), (.05, .03, .03), BLACK, .004)
    c = k.each(["#8a2a34", "#1f4a6a", "#2f5a3f"])
    with k.at(0, -.22, 0, rx=-13):
        k.box((0, -.0105, H * .52), (W - .04, .002, H - .1), Mat("paint", c, .45, wear=.4, dirt=.35), .0004)
        for t, f, s_, z in ((("OPEN", "FRESH", "GRAND")[k.n], "Oswald", .12, .69), (("HOUSE", "EGGS", "OPENING")[k.n], "Oswald", .12 if k.n < 2 else .085, .52), (("SUN 1-4 · bring socks", "laid by hens, probably", "come see the new sink")[k.n], "Kalam-Bold", .032, .39)):
            with k.at(0, -.0118, z, rx=90):
                k.letters(t, f, s_, .0008, Mat("paint", "#ece7da", .5, wear=.2, dirt=.2), width=W * .8 if s_ > .05 else W * .74)
        with k.at(0, -.0118, .24, rx=90):
            k.prism([(-.18, .02), (.06, .02), (.06, .05), (.16, 0), (.06, -.05), (.06, -.02), (-.18, -.02)], 0, .0008, Mat("paint", "#ece7da", .5), 0)
    tops = [(-.16, .05, 1.75), (.12, -.08, 1.92), (.02, .16, 2.08)]
    cols = k.each([["#c22a34", "#e6e2d8", "#c22a34"], ["#2f6fae", "#e0b02a", "#e6e2d8"], ["#c65a8a", "#e0b02a", "#3f8a7a"]])
    for (x, y, z), col in zip(tops, cols):
        a = np.linspace(-math.pi / 2, math.pi / 2, 13)
        r = .135
        pr = np.column_stack([r * np.cos(a) * (1 + .0 * a), r * 1.18 * np.sin(a) - .035 * np.exp(-((a + math.pi / 2) / .35) ** 2)])
        pr[0, 0] = .006
        pr[-1, 0] = 0
        with k.at(x, y, z, k.u(-12, 12), k.u(-12, 12)):
            k.lathe([(0, pr[0, 1] - .012), (.014, pr[0, 1] - .014), *pr], Mat("rubber", col, .22, wear=0, dirt=.05, var=.02, dust=0), 24, sharp=90)
        P = spline([(x, y, z - .21), (x * .7 + k.u(-.03, .03), y * .7, z * .72), (x * .25, y * .2, 1.12), (0, 0, .94)], 5)
        k.tube(P, .0012, Mat("straw", "#e6e2d8", .8), 3)
    k.tube([(-.02, 0, .93), (0, -.03, .96), (.02, 0, .93), (0, .03, .95)], .002, Mat("straw", "#e6e2d8", .8), 4, closed=True)


@kind("candle_shrine", 3, {"sidewalk_home": 1, "sidewalk_shop": 1, "tree_bed": 2, "bus_stop": 1}, "memorial", lit=True, budget=8000, back=True)
def candle_shrine(k):
    """candles in tall glasses, flowers in their wrapping, a card: somebody is remembered here"""
    n = k.each([9, 14, 5])
    glass = ["#d9d6cc", "#a82a24", "#d9d6cc", "#2f5f9a", "#3f7a4a", "#d9a52a", "#d8d2c4", "#7a3a7a"]
    done = []
    for i in range(n):
        for _ in range(60):
            x, y = k.r.normal(0, .26 if n > 6 else .16), k.u(-.24, .05)
            if all(math.hypot(x - a, y - b) > .074 for a, b in done):
                break
        done.append((x, y))
        c, r, h = lin(k.pick(glass)), .031, .205
        fill = k.u(.25, .9)
        wax = lin(k.pick("#e8e2d0 #e8e2d0 #b5302a"))
        with k.at(x, y, 0, rz=k.u(0, 360)):
            def tone(P, c=c, fill=fill):
                q = np.clip(P[:, 2] / h, 0, 1)
                return np.where((q > fill)[:, None], c * .30, c)
            k.lathe([(0, .002), (r - .003, 0), (r, .004), *[(r, h * t) for t in np.linspace(.1, .97, 6)], (r, h), (r - .003, h), (r - .003, h * fill), (0, h * fill - .002)][::1 if not k.lod else 2], Mat("ceramic", c, .06, wear=0, dirt=.15, var=.02), 14, least=7, sharp=50, tint=tone)
            if k.chance(.6):
                k.wrap(f"wine_{int(k.r.integers(6))}", r, .05, .13, 10, 200, 340, rough=.3)
            lit_ = k.chance(.7)
            if lit_ and h * fill < h - .02:
                k.lathe([(0, 0), (.0045, .006), (.003, .016), (0, .026)], Mat("ceramic", "#ffc45a", .5, wear=0, dirt=0, glow=True), 6, c=(0, 0, h * fill + .003), sharp=90), k.lathe([(0, .0), (r - .0035, .0)], Mat("ceramic", wax * np.array([1.0, .62, .28]), .5, wear=0, dirt=0, glow=True), 12, c=(0, 0, h * fill + .0006))
    for i in range(k.each([3, 4, 2])):  # bunches in paper, lying at the back
        x = (i - (k.each([3, 4, 2]) - 1) / 2) * .24
        col = k.pick("#d9d2c2 #c9a84a #b5546a #e6e2d8")
        with k.at(x, .10 + k.u(-.02, .03), .035, rx=k.u(4, 16), rz=k.u(-35, 35)):
            m = Mat("paper", col, .8, wear=0, dirt=.2, cut=True)

            def cone(u, v):
                a = (u - .5) * TAU * .92 - math.pi / 2
                r = .018 + .075 * v ** 1.2 + .010 * np.sin(u * 23) * v
                return np.column_stack([r * np.cos(a), .14 - v * .34 - .02 * np.sin(u * 17) * v ** 3, r * np.sin(a) * .7 + .02 + .02 * v])
            k.grid(cone, 22, 5, m), k.tube([(0, .24, .0), (0, .12, .015), (0, -.1, .04)], .008, Mat("wood", "#4a6a30", .8), 6)
            fc = k.pick("#c9302c #e6e0d4 #e0b02a #c65a8a #8a5aa0")
            for j in range(7 if not k.lod else 3):
                a = j * 2.4
                flower_ball(k, (math.cos(a) * .028 * math.sqrt(j), -.17 - .02 * math.sin(j * 3), .045 + math.sin(a) * .02 * math.sqrt(j)), .024, fc if j % 3 else "#e6e0d4", 6, j % 3)
    with k.at(k.each([-.05, .1, .0]), .16, .12, rx=-14, rz=k.u(-8, 8)):  # a picture leaning in the middle
        k.box((0, .004, 0), (.19, .012, .24), Mat("wood_finish", "#5a3a24", .4, wear=.5), .003), k.decal(f"mag_{k.n}", (0, -.0026, 0), (0, -1, 0), w=.15, h=.20, flat=True, rough=.2)
    k.decal(f"mourn_{k.n}", (.2, -.27, .0012), (0, 0, 1), (0, 1, 0), flat=True, rot=15, curl=.01)


@kind("postcard_rack", 2, {"sidewalk_shop": 4, "market": 2, "waterfront": 3}, "shop front", budget=7000)
def postcard_rack(k):
    """a spinner: four sides of wire pockets"""
    m = Mat("paint", ("#d8d6cf", "#1d1e1f")[k.n], .4, wear=.6, dirt=.35)
    k.lathe(fillet([(0, 0), (.2, 0), (.205, .01), (.19, .025), (.03, .04), (.016, .06)], .006), m, 26), k.tube([(0, 0, .04), (0, 0, 1.62)], .013, m, 10)
    W = .30
    with k.at(rz=k.each([18, 35])):
        for z in (.36, 1.52):
            k.tube(np.column_stack([rrect(W, W, .02, 2), np.full(12, z)]), .004, m, 5, closed=True, up=(0, 0, 1))
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            k.tube([(sx * .145, sy * .145, .36), (sx * .145, sy * .145, 1.52)], .004, m, 5)
        for z in (.4, 1.5):
            k.beam((-.145, -.145, z), (.145, .145, z), .004, .012, m, (0, 0, 1), 0), k.beam((.145, -.145, z), (-.145, .145, z), .004, .012, m, (0, 0, 1), 0)
        for f in range(4):
            with k.at(rz=f * 90):
                for r in range(6 if k.n == 0 else 5):
                    z = .42 + r * (.18 if k.n == 0 else .22)
                    for c in range(2):
                        x = (c - .5) * .142
                        if k.chance(.08):
                            continue
                        for q in range(2):
                            q_ = f + r * 3 + c * 5 + q * 7
                            lab = f"poster_{q_ % 6}" if q_ % 4 == 0 else f"flyer_{q_ % 5}" if q_ % 4 == 1 else f"mag_{q_ % 3}" if q_ % 4 == 2 else f"book_{q_ % 12}"
                            with k.at(x + k.u(-.003, .003), -W / 2 - .012 - q * .003, z + .07 + q * k.u(-.006, .002), rx=-9):
                                if q == 1 or not k.lod:
                                    k.decal(lab, (0, 0, 0), (0, -1, 0), w=.118, h=.155 if k.n == 0 else .175, flat=True, rough=.25, tint="#f4f2ec", mat=Mat(label=lab, rough=.25, wear=0, dirt=.1, cut=True))
                        for dz in (-.012, .028):
                            k.tube([(x - .062, -W / 2, z + dz), (x - .062, -W / 2 - .024, z + dz), (x + .062, -W / 2 - .024, z + dz), (x + .062, -W / 2, z + dz)], .0014, m, 3, detail=True)
        with k.at(0, 0, 1.62):
            k.box((0, 0, .05), (.30, .012, .11), Mat("paint", "#a8322a", .4, wear=.5), .003)
            for s in (0, 180):
                with k.at(rz=s), k.at(0, -.0068, .05, rx=90):
                    k.letters("POSTCARDS", "Oswald", .038, .0008, Mat("paint", "#ece7da", .5), 0, .018), k.letters("4 for $3 · fog included", "Kalam-Bold", .015, .0006, Mat("paint", "#ece7da", .5), 0, -.026)
