"""What grows in the ground in front of San Francisco's houses: scanned plants, hedges, strap leaves, flowering shrubs, climbers. Roots at z = 0, no pots."""
import math

import numpy as np
from itemkit import LABELS, TAU, Mat, kind, lin, spline, vnoise
from itemparts import blade, bush, card, flower_ball, leaf, rosette, sprig
from recipes_scrub import cards
from scans import plant

YARD = {"front_yard": 5, "yard": 2, "tree_bed": 1}
STEM = Mat("straw", "#6d7f45", .8, wear=0, dirt=.1)
BARK = Mat("wood_grey", "#7d6a55", .95, wear=0, dirt=.3, var=.1)
DARK = Mat("soil", "#161d0e", dirt=0, wear=0, cut=False)


def spread(k, n, r, q0=0.0):
    """n places in a round bed, evenly strewn -> (angle in degrees, x, y, share of the radius)"""
    for i in range(n):
        a, q = i * 137.5 + k.u(-14, 14), max(q0, math.sqrt((i + .4) / n))
        yield a, math.cos(math.radians(a)) * q * r, math.sin(math.radians(a)) * q * r, q


def shell(k, label, at, size, tint="#ffffff", tilt=.35, cup=-.22, dark=.55, up=None, n_=2):
    """patches of leaves over a surface: at = [(point, normal, light 0..1)]"""
    t0 = lin(tint)
    for i, (p, n, l) in enumerate(at):
        n = np.asarray(n, float) / np.linalg.norm(n) + k.r.normal(0, tilt, 3)
        card(k, label, p, n, size * k.u(.8, 1.2), up=k.r.normal(0, 1, 3) if up is None else np.asarray(up) + k.r.normal(0, .35, 3), cup=cup, tint=np.clip(t0 * (dark + (1 - dark) * l) * k.u(.8, 1.15), 0, 1.3), n_=n_ if k.lod == 0 else 1)


def frond(k, label, a, b, hw, base, az, lean, L, droop=.8, fold=.25, nv=3, tint="#ffffff", dark=.5, twist=0.0, wide=1.0):
    """one leaf cut out of a printed picture: its root a and tip b in percent of the picture (y down), hw = half its width there. It starts at `base`, leans
    `lean` degrees from upright towards az and bends over by `droop` (radians)."""
    a, b = np.array([a[0], 100 - a[1]]) / 100, np.array([b[0], 100 - b[1]]) / 100
    d = b - a
    s_, W = np.array([d[1], -d[0]]) / np.linalg.norm(d) * hw / 100, 2 * L * hw / 100 / np.linalg.norm(d) * wide
    q = np.linspace(0, 1, 13)
    th = np.radians(lean) + droop * q ** 1.4
    X, Z = (np.concatenate([[0], np.cumsum((f(th)[1:] + f(th)[:-1]) / 2 * L / 12)]) for f in (np.sin, np.cos))
    c, e = math.cos(math.radians(az)), math.sin(math.radians(az))
    t0, tw = lin(tint) * k.u(.85, 1.15), math.radians(twist)

    def fn(u, v):
        x, z, t, o = np.interp(v, q, X), np.interp(v, q, Z), np.interp(v, q, th), (u - .5) * W
        up = np.abs(u - .5) * W * 2 * fold + o * math.sin(tw)
        r, o = x - np.cos(t) * up, o * math.cos(tw)
        return np.column_stack([base[0] + r * c - o * e, base[1] + r * e + o * c, base[2] + z + np.sin(t) * up])
    k.grid(fn, 2, nv, Mat(label=label, cut=True, rough=.5, wear=0, dirt=.05, var=.06, dust=0), tint=lambda u, v: t0[None] * (dark + (1 - dark) * np.clip(v * 1.6, 0, 1))[:, None],
           uvfn=lambda u, v: (a[0] + d[0] * v + s_[0] * (u - .5) * 2, a[1] + d[1] * v + s_[1] * (u - .5) * 2))


# ------------------------------------------------------------------ scans
@kind("fern_clump", 5, YARD | {"tree_bed": 2}, "greens", scale=(.8, 1.25), budget=8000)
def fern_clump(k):
    """sword ferns, 0.7 to 1.2 m across"""
    sets = k.each([[(0, 0, 0, 1.15), (1, .1, .2, .9)], [(2, 0, 0, 1.1)], [(1, 0, 0, 1.2), (0, -.28, .1, .8), (3, .3, -.12, .9)], [(3, 0, 0, 1.2), (0, .12, .1, .7)], [(1, 0, 0, 1.0), (2, .2, .16, .9), (0, -.2, -.2, .7)]])
    tint = k.each(["#dfe8cf", "#c9d9b4", "#d5dfc4", "#e3e3b8", "#bccfa8"])
    order = [0, 1, 2, 3]
    for j, (i, x, y, s) in enumerate(sets):
        plant(k, "fern_02", order[i], x, y, 0, k.u(0, 360), s, 2400, tint, dark=.5)
    for i in range(3 if k.n % 2 else 0):  # last year's fronds
        a = k.u(0, TAU)
        sprig(k, "fern_0", (0, 0, .03), (math.cos(a), math.sin(a), .12), k.u(.35, .5), None, .3, .15, "#b98a55", 5)


@kind("gazania_patch", 4, YARD | {"tree_bed": 3}, "flowers", scale=(.8, 1.2), budget=1700, coarse=195)
def gazania_patch(k):
    """low mats with orange and yellow daisies, 0.5 to 0.9 m"""
    n, r = k.each([(9, .3), (6, .22), (13, .42), (8, .28)])
    LEAF = [((2, 58), (54, 37), 8.5), ((74, 66), (28, 61), 8), ((91, 59), (68, 53), 5), ((92, 8), (61, 25), 7.5)]
    tone = ["#f1f3e6", "#e0e8cc", "#ccd8bc"]
    far = k.lod > 0
    for j, (a, x, y, q) in enumerate(spread(k, n, r)):
        m = (4 if far else max(6, round(68 / n)))
        for i in range(m):
            l, z = LEAF[(i + j) % 4], i * 137.5 + a
            frond(k, "scan_1", *l, (x + .012 * math.cos(z), y + .012 * math.sin(z), 0), z, k.u(38, 68), k.u(.12, .19) * (1.35 if far else 1), k.u(.25, .8), .22, 3, tone[(i + j) % 3], .4, k.u(-25, 25), 1.5 if far else 1)
        for i in range((1 if q < .8 or j % 2 else 0) if far else 2 if (j + k.n) % 3 else 1):  # flowers look at the sky
            b, h = k.u(0, TAU), k.u(.12, .19)
            t = np.array([x + math.cos(b) * .05, y + math.sin(b) * .05, h])
            k.tube([(x, y, 0), (x + math.cos(b) * .02, y + math.sin(b) * .02, h * .6), t], .0022, STEM, 3, detail=True)
            shut = not far and (i + j) % 5 == 4
            card(k, "bloom_0", t, (math.cos(b) * .5, math.sin(b) * .5, 1) if not shut else (math.cos(b), math.sin(b), .5), k.u(.062, .082) * (.7 if shut else 1.15 if far else 1), k.r.normal(0, 1, 3), .9 if shut else .22,
                 k.pick(["#ffffff", "#fff3d0", "#ffe0c0"]))


@kind("periwinkle_patch", 3, YARD | {"tree_bed": 3}, "flowers", scale=(.85, 1.2), budget=1700, coarse=195)
def periwinkle_patch(k):
    """a loose mound of leafy shoots, each with its flower"""
    n, r, h = k.each([(100, .26, .2), (124, .37, .24), (78, .19, .17)])
    far = k.lod > 0
    n = n // 4 if far else n
    at = []
    for i in range(6 if far else 15):       # the dense inside
        q, a = math.sqrt((i + .5) / (6 if far else 15)) * .82, i * 2.39996
        at.append(((math.cos(a) * q * r, math.sin(a) * q * r, h * .5 * (1 - q ** 2) + .02), (math.cos(a) * q, math.sin(a) * q, .8), .15 + .4 * (1 - q)))
    shell(k, "mat_leaf_4", at, r * (1.15 if far else .8), "#dfe8cc", .3, -.35, .3)
    for i in range(n):
        q, a = math.sqrt((i + .5) / n), i * 2.39996
        o = np.array([math.cos(a), math.sin(a), 0])
        L = k.u(.11, .17) * (1.7 if far else 1)
        t = o * q * r * .92 + [0, 0, h * (1 - q ** 2.2) * k.u(.7, 1.1)]
        d = o * (.25 + q) + [k.u(-.45, .45), k.u(-.45, .45), k.u(.5, 1.3) * (1.15 - .6 * q)]
        sprig(k, f"twig_vinca_{int(i % 3 == 0)}", t - d / np.linalg.norm(d) * L * .35, d, L, o + [0, 0, .8], .25, .22, lin(k.pick(["#ffffff", "#eef3e0", "#dbe6c6"])) * (.55 + .45 * min(1, t[2] / h + .25 * q + .2)), 2, .5, 1.25)
    for i in range(6 if far else 18):       # open flowers over it
        q, a = math.sqrt(k.u(0, .95)), k.u(0, TAU)
        o = np.array([math.cos(a) * q, math.sin(a) * q, 0])
        card(k, "bloom_2", o * r + [0, 0, h * (1 - q ** 2.2) * .95 + k.u(-.01, .03)], o * .9 + [k.u(-.4, .4), k.u(-.4, .4), .9], k.u(.03, .042) * (1.6 if far else 1), k.r.normal(0, 1, 3), .2, k.pick(["#ffffff", "#f6d8ee", "#e8e0ff"]), n_=1)


@kind("dock_weeds", 5, {"tree_bed": 5, "front_yard": 2, "yard": 3, "alley": 3, "parking_lot": 2}, "weeds", scale=(.7, 1.4), budget=6500)
def dock_weeds(k):
    """flat rosettes that come up in every crack"""
    n, r = k.each([(1, 0), (3, .16), (2, .12), (5, .26), (4, .2)])
    for j, (a, x, y, q) in enumerate(spread(k, n, r)):
        plant(k, "weed_plant_02", (j + k.n) % 5, x if n > 1 else 0, y if n > 1 else 0, -.004, k.u(0, 360), k.u(1.0, 1.7), 1400, k.pick(["#ffffff", "#eef0d8", "#e4d9b0"]), dark=.8)


@kind("dandelions", 4, {"tree_bed": 5, "front_yard": 2, "yard": 3, "alley": 2, "park": 2}, "weeds", scale=(.8, 1.3), budget=7000)
def dandelions(k):
    ids = k.each([(0, 3), (1, 4, 2), (2, 3, 4), (0, 2, 4, 3)])
    for j, i in enumerate(ids):
        a = j * 2.4 + k.n
        plant(k, "dandelion_01", i, .13 * j * math.cos(a), .13 * j * math.sin(a), -.003, k.u(0, 360), k.u(1.0, 1.35), 3600 if i < 2 else 1100, "#ffffff", dark=.85)


@kind("sourgrass", 4, {"tree_bed": 6, "front_yard": 3, "yard": 4, "alley": 2, "park": 3}, "weeds", scale=(.8, 1.25), budget=7500)
def sourgrass(k):
    """yellow oxalis, the weed of every winter and spring in San Francisco"""
    n, r = k.each([(46, .2), (80, .32), (28, .13), (64, .26)])
    m = n if k.lod == 0 else n // 3
    big = 1 if k.lod == 0 else 1.7
    for j in range(m):  # clover leaves on thin stalks
        q, a = r * math.sqrt((j + .5) / m), j * 2.39996
        p = np.array([q * math.cos(a), q * math.sin(a), 0])
        h = k.u(.05, .13) * (1.1 - .4 * q / r)
        t = p + [k.u(-.02, .02), k.u(-.02, .02), h]
        k.tube([p, t], .0012, STEM, 3, caps=False, detail=True)
        e = k.r.normal(0, .25, 3) + [0, 0, 1]
        card(k, "bloom_3", t, e, k.u(.035, .055) * big, up=k.r.normal(0, 1, 3), cup=-.35, tint=np.clip(lin("#e9f3c9") * k.u(.7, 1.15), 0, 1.2), n_=2 if k.lod == 0 else 1)
    f = k.each([10, 22, 5, 15])
    for j in range(f if k.lod == 0 else f // 2):  # the flowers stand above them, a few to a stalk
        q, a = r * .9 * math.sqrt((j + .5) / f), j * 2.39996 + 1
        p = np.array([q * math.cos(a), q * math.sin(a), 0])
        t = p * 1.12 + [k.u(-.03, .03), k.u(-.03, .03), k.u(.16, .26)]
        k.tube(spline([p, (p + t) / 2 * [.97, .97, 1.05], t], 3), .0016, STEM, 4, caps=False)
        for u in range(k.each([3, 4, 3, 4]) if k.lod == 0 else 1):
            b = u * 1.7 + j
            c = t + np.array([math.cos(b) * .013, math.sin(b) * .013, k.u(-.004, .012)]) * (u > 0)
            card(k, "floret_1", c, (math.cos(b) * .7, math.sin(b) * .7, .8), k.u(.018, .026) * (1 if k.lod == 0 else 1.9), cup=.7, tint=np.clip(lin("#f6d81c") * k.u(.85, 1.15), 0, 1.2))


@kind("elephant_ear", 3, YARD | {"office_lobby": 2, "cafe_inside": 2, "shop_window": 1}, "greens", scale=(.85, 1.25), budget=8000)
def elephant_ear(k):
    plant(k, "potted_plant_02", 1, 0, 0, .1, k.u(0, 360), k.each([1.0, 1.25, .85]), 2400, k.each(["#ffffff", "#e3ecd2", "#f2f2dc"]), dark=.6)
    if k.n:
        plant(k, "potted_plant_02", 1, .24, .12, .09, k.u(0, 360), .7, 1000, "#e9f0da", dark=.55)


@kind("calathea_clump", 3, YARD | {"office_lobby": 3, "cafe_inside": 3}, "greens", scale=(.9, 1.25), budget=1700, coarse=195)
def calathea_clump(k):
    """broad striped leaves on thin stalks, 0.5 m high"""
    for j, (n, x, y, s) in enumerate(k.each([[(13, 0, 0, 1.1)], [(10, 0, 0, 1.1), (7, .26, .1, .95)], [(8, 0, 0, 1.12), (7, -.22, .12, 1.05), (6, .2, -.14, .95)]])):
        for i in range(n):
            q, a = (i + .5) / n, math.radians(i * 137.5 + 40 * j) + k.u(-.2, .2)
            o = np.array([math.cos(a), math.sin(a), 0])
            H, L, lean = (.16 + .30 * (1 - q)) * s * k.u(.85, 1.1), k.u(.2, .27) * s * (1 - .15 * q), 8 + 38 * q
            b = np.array([x, y, 0]) + o * .02
            t = b + o * H * math.tan(math.radians(lean)) * .8 + [0, 0, H]
            k.tube(spline([b, b * .4 + t * .6 - o * .02, t], 2), np.linspace(.005, .0032, 5), STEM, 4)
            z = math.degrees(a)
            m = LABELS["bigleaf_1"]["m"]
            frond(k, "bigleaf_1", (50, 99), (50, 1), 50, t, z, 48 + 30 * q + k.u(-8, 8), L, k.u(.7, 1.15), .16, 6, k.pick(["#ffffff", "#eaf0dc", "#dbe6cc"]), .62, k.u(-14, 14), m[0] / m[1] * .98)


# ------------------------------------------------------------------ hedges, one metre each: they tile along x
def hedge(k, H, D, label, twigs, tint, tw, ntw, size=.26, crisp=False):
    """a clipped hedge 1 m long: a dark core, patches of leaves over it, twigs that break the outline. crisp: as one sees it from the walk, shorn close:
    flat faces, short pale shoots of this year mostly on top, a bronze patch or two, the woody stems bare at the foot and its own dead leaves under it"""
    sd, k.airy = k.seed % 991, .26
    side, top = D * .33, H * .87                                                       # the core wears the picture of twig over twig: it shows between the patches
    pic = LABELS["scrub_mass_0"]["m"][0]
    m = Mat(label=f"scrub_mass_{0 if len(twigs) == 4 else 1}", rough=.9, wear=0, dirt=0, var=.08, dust=0, cut=True)
    foot = .80 if crisp else .92
    path = np.array([(-side * foot, 0), (-side, .12 * top), (-side, top - .06), (-side + .05, top), (side - .05, top), (side, top - .06), (side, .12 * top), (side * foot, 0)])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    turn = lambda x: 1 - np.abs(1 - x % 2)
    dark = lin(tint) * [.62, .80, .48]
    lie = lambda u, v: np.column_stack([u - .5, np.interp(v * run[-1], run, path[:, 0]), np.interp(v * run[-1], run, path[:, 1])])
    with k.rounded(lambda P: P / [1e9, D / 2, H / 2] + [0, 0, -.6], .6):
        k.grid(lie, 1, 14, m, sharp=85, uvfn=lambda u, v: (turn(u * 2), turn(v * run[-1] / pic + sd * .37)), tint=lambda u, v: dark[None] * (.35 + .65 * lie(u, v)[:, 2:] / top))
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: np.column_stack([np.full(len(u), s * .42), (u - .5) * 2 * side * s, v * (top - .02)]), 1, 2, m, sharp=85, uvfn=lambda u, v: (turn(u * 2 * side / pic), turn(v * top / pic)), tint=lambda u, v: dark[None] * (.35 + .65 * v)[:, None])
    near = k.lod == 0
    at = []
    step = size * (.56 if near else .85)
    nx, nz, ny = round(1 / step), max(2, round(H / step)), max(2, round(D / step))
    w = lambda x, z: (vnoise(np.array([[x, 0, z]]), .3, sd)[0] - .5) * (.07 if not crisp else .045)
    z0 = .05 if not crisp else .085
    for i in range(nx):
        x = (i + .5) / nx - .5
        for j in range(nz):
            z = z0 + (j + .3 + .4 * (i % 2)) / nz * (H - .08 if not crisp else H - z0 - .03)
            for s in (-1, 1):
                at.append(((x, s * (D / 2 - .035 + w(x + s, z)), z), (0, s, .12), .3 + .7 * z / H))
        for j in range(ny):
            y = ((j + .5) / ny - .5) * (D - .06)
            at.append(((x, y, H - .025 + w(x, y + 3) - .05 * (abs(y) / D * 2) ** 4), (0, y / D * .8, 1), 1.0))
    for s in (-1, 1):
        for j in range(nz):
            for i in range(ny):
                at.append(((s * .47, ((i + .5) / ny - .5) * D * .8, .06 + (j + .5) / nz * (H - .1)), (s, 0, .1), .35 + .6 * j / nz))

            for t in (-1, 1):
                at.append(((s * .46, t * (D / 2 - .05), .05 + (j + .5) / nz * (H - .1)), (s, t, .1), .3 + .6 * j / nz))

    def body(P):  # directions out of the clipped block, rounded at its upper edges
        q = P / [.5, D / 2, 1]
        return np.column_stack([np.sign(q[:, 0]) * np.clip(np.abs(q[:, 0]) - .9, 0, 1) * 6, np.sign(q[:, 1]) * np.clip(np.abs(q[:, 1]) - .35, 0, 1) * 1.6, np.clip((P[:, 2] - H * .75) / (H * .25), 0, 1) * .9 + .16])
    if crisp:                                                                          # a few patches gone bronze in the sun, the lowest dull
        g = np.random.default_rng((k.seed, 31))
        warm = vnoise(np.array([p for p, _, _ in at]) * [1, .3, 1], .22, sd + 9) > .72
        at = [(p, n_, l * (.8 + .2 * min(1, p[2] / .25))) for p, n_, l in at]
        with k.rounded(body, .7):
            shell(k, label, [a for a, f in zip(at, warm) if not f], size * (1 if near else 1.75), tint, .09, -.06, .45, n_=2 if size > .3 else 1)
            shell(k, label, [a for a, f in zip(at, warm) if f], size * (1 if near else 1.75), lin(tint) * [1.12, .98, .72], .09, -.06, .45, n_=2 if size > .3 else 1)
    else:
        with k.rounded(body, .7):
            shell(k, label, at, size * (1 if near else 1.75), tint, .20, -.10, .45, n_=2 if size > .3 else 1)
    n = int(ntw * (1 if near else .12) * (1.15 if crisp else 1))
    t0 = lin(tint)
    per = 2 * H + D
    with k.rounded(body, .45):
        for i in range(n):  # young shoots all over
            x, u = k.u(-.5, .5), ((i + .5) / n) * per
            if crisp:                                                                  # this year's shoots: most of them on top, where the light is
                u = H * .55 + (u / per) ** .8 * (per - H * 1.1) if i % 3 else u
            if u < H:
                p, d = (x, -D / 2 + .035, u), (0, -1, .7)
            elif u < H + D:
                p, d = (x, u - H - D / 2, H - .035), (0, .2 * (u - H - D / 2) / D, 1)
            else:
                p, d = (x, D / 2 - .035, per - u), (0, 1, .7)
            d = np.array(d, float) + k.r.normal(0, .40, 3)
            z = p[2] / H
            L, e = tw * k.u(.7, 1.3) * (1 if near else 2.2) * (.62 if crisp else 1), k.r.normal(0, 1, 3) + [0, 0, 1.2]      # drawn in this order, as before
            c = t0 * (.45 + .6 * z) * k.u(.75, 1.2)
            if crisp and z > .9:
                c = c * [1.05, 1.08, .78]
            sprig(k, twigs[i % len(twigs)], p, d, L, e, .08, .25, np.clip(c, 0, 1.3), 1, wide=.85)
    if crisp and near:
        from recipes_flora import fol
        wood = Mat("wood_grey", "#6e5e4c", .95, wear=0, dirt=.35, var=.12)
        for i in range(9):                                                             # bare stems where the leaves end above the soil
            x, y = (i + g.uniform(.1, .9)) / 9 - .5, g.uniform(-side, side) * .7
            k.tube([(x, y, 0), (x + g.normal(0, .01), y + g.normal(0, .01), .06), (x + g.normal(0, .02), y * 1.2, .12)], [.008, .006, .004], wood, 5)
        q = 22
        y = np.where(np.arange(q) % 2, 1, -1) * (D / 2 * g.uniform(.6, 1.15, q))
        fol(k, np.column_stack([g.uniform(-.5, .5, q), y, g.uniform(.002, .005, q)]), np.column_stack([g.normal(0, 1, (q, 2)), np.zeros(q)]), .016, .3, ("#8a6c44", "#a08a5a", "#6e5636", "#b0a070"),
            curl=-.05, fold=.4, nt=1, share=.2, seed=33, light=g.uniform(.55, .85, q))


EDGE = {"yard_edge": 6, "front_yard": 1}
BOX = ["twig_box_0", "twig_box_1", "twig_box_2", "twig_box_3"]


@kind("hedge_low", 4, EDGE, "hedge", scale=(1, 1), budget=8000)
def hedge_low(k):
    """box, 0.4 to 0.7 m high, 1 m long, tiles along x"""
    H, D, t = k.each([(.55, .4, "#e2e8cc"), (.42, .34, "#d2dcba"), (.7, .46, "#dfe0b8"), (.6, .42, "#c6d2ae")])
    hedge(k, H, D, "mat_leaf_0", BOX, t, .070, 640, size=.19, crisp=True)


@kind("hedge_mid", 4, EDGE, "hedge", scale=(1, 1), budget=8000)
def hedge_mid(k):
    """pittosporum and box at the height of a chest"""
    H, D, t, l = k.each([(1.05, .5, "#dfe6cc", 1), (1.25, .55, "#cfd9b8", 0), (.95, .5, "#e6e4bc", 1), (1.15, .6, "#c9d4b4", 1)])
    hedge(k, H, D, f"mat_leaf_{l}", BOX if l == 0 else ["laurel_0", "laurel_1", "twig_broad_0"], t, .074 if l == 0 else .108, 640 if l == 0 else 560, size=.21 if l == 0 else .27)


@kind("hedge_tall", 3, EDGE, "hedge", scale=(1, 1), budget=8000)
def hedge_tall(k):
    """a wall of leaves, 1.7 to 2.1 m"""
    H, D, t = k.each([(1.8, .6, "#d6dfc2"), (2.1, .65, "#c6d2b2"), (1.7, .55, "#e0dfba")])
    hedge(k, H, D, "mat_leaf_1", ["twig_broad_0", "twig_broad_1", "laurel_1"], t, .12, 620, size=.33)


# ------------------------------------------------------------------ strap leaves
def straps(k, n, L, w, tints, droop, lean, r0=.06, rough=.4, c=(0, 0, 0), foot=.6, belly=.35, stripe=None, nv=7):
    n0 = n
    n = n if k.lod == 0 else max(8, n // 3)
    for i in range(n):
        q = (i + .5) / n
        a = i * 137.5 + k.u(-15, 15)
        t = lin(tints[i % len(tints)]) * k.u(.75, 1.2)
        m = Mat("blade", "#ffffff", rough, wear=.05, dirt=.12, var=.08, dust=.2)
        hi = lin(stripe) if stripe else None

        def col(u, v, t=t):
            g = (.45 + .55 * np.clip(v * 2.2, 0, 1)) * (1 - .15 * np.clip(v * 5 - 4, 0, 1))
            base = t[None] * g[:, None]
            if hi is not None:
                e = np.clip((np.abs(u - .5) - .28) * 9, 0, 1)[:, None]
                base = base * (1 - e) + hi[None] * g[:, None] * e
            return base
        b = np.array(c, float) + [math.cos(math.radians(a)) * r0 * q, math.sin(math.radians(a)) * r0 * q, 0]
        blade(k, b, a, lean[0] + (lean[1] - lean[0]) * q, L * k.u(.7, 1.1) * (1 - .15 * q), w * k.u(.8, 1.15) * (1 if k.lod == 0 else 1.7), m, k.u(-35, 35), droop * k.u(.6, 1.3) * (.5 + q), .22, nv, (foot, belly), 2 if not stripe or k.lod else 4, tint=col)


@kind("agapanthus", 5, YARD | {"tree_bed": 3}, "flowers", scale=(.85, 1.2), budget=8000)
def agapanthus(k):
    """lily of the Nile: strap leaves and balls of blue or white trumpets"""
    n, fl, c, H = k.each([(70, 6, 0, .85), (56, 4, 1, .75), (90, 9, 0, .95), (44, 0, 0, .8), (64, 5, 0, .7)])
    straps(k, n, .52, .032, ["#5f8a3c", "#4f7a34", "#6d9444", "#8a9a4a"], .85, (8, 62), .13, foot=.8)
    for i in range(fl):
        a = i * 2.39996 + k.n
        b = np.array([math.cos(a), math.sin(a), 0])
        q = .2 * math.sqrt((i + .5) / fl)
        t = b * (q + k.u(.04, .16)) + [0, 0, H * k.u(.85, 1.1)]
        k.tube(spline([b * q * .4, b * q * .9 + [0, 0, H * .5], t], 5), np.linspace(.006, .0045, 11), STEM, 6)
        s = k.u(.12, .16)
        for j in range(5 if k.lod == 0 else 2):  # cards through the middle of the ball
            e = np.array([math.cos(j * 1.26 + i), math.sin(j * 1.26 + i), .25 * (j % 2)])
            card(k, f"umbel_{c}", t + [0, 0, .02], e, s * k.u(.9, 1.1) * (1 if k.lod == 0 else 1.2), cup=.15, tint=k.pick(["#ffffff", "#e6e8ff", "#d8dcf4"]) if c == 0 else "#f6f4ec")
        if k.lod == 0:
            card(k, f"umbel_{c}", t + [0, 0, .03], (.1, .1, 1), s, cup=-.5, tint="#ffffff")
    if fl == 0:  # gone over: dry stalks
        for i in range(4):
            a = i * 1.7
            t = np.array([math.cos(a) * .2, math.sin(a) * .2, H * k.u(.7, 1)])
            k.tube([(t[0] * .3, t[1] * .3, 0), t], .0045, Mat("straw", "#b39a66", .85), 5)
            for j in range(9):
                e = k.r.normal(0, 1, 3) + [0, 0, .5]
                k.tube([t, t + e / np.linalg.norm(e) * .05], .0012, Mat("straw", "#a98d58", .85), 3, detail=True)


@kind("flax", 5, YARD | {"tree_bed": 2}, "greens", scale=(.8, 1.2), budget=7500)
def flax(k):
    """New Zealand flax: stiff swords, green, bronze and striped"""
    n, L, t, st = k.each([(60, 1.15, ["#6d2f2c", "#7f3a30", "#5a2826"], None), (54, 1.25, ["#6f8446", "#5f7a40", "#7d8f4c"], None), (48, 1.0, ["#7a8a44", "#6b8040"], "#d9cf8a"), (40, .85, ["#8a3a34", "#a85a48", "#6d3030"], "#e0a08a"), (70, 1.35, ["#4f6a3a", "#66803f"], "#c9c07a")])
    straps(k, n, L, .05, t, .32, (4, 48), .10, .42, foot=.5, belly=.45, stripe=st)


def tussock(k, n, L, t, dr, le, heads=None, oats=False):
    n = n if k.lod == 0 else 46
    for i in range(n):
        q, a = math.sqrt((i + .5) / n), i * 137.5 + k.u(-20, 20)
        c = lin(t[i % 3]) * k.u(.7, 1.25)
        blade(k, (math.cos(math.radians(a)) * .07 * q, math.sin(math.radians(a)) * .07 * q, 0), a, le[0] + (le[1] - le[0]) * q ** 1.5, L * k.u(.65, 1.15), .006 * (1 if k.lod == 0 else 3.4), Mat("blade", "#ffffff", .55, wear=0, dirt=.1, var=.1, dust=.1), 0, dr * k.u(.5, 1.4), .1, 5, (.8, .3), 1,
              tint=lambda u, v, c=c: c[None] * (.4 + .6 * np.clip(v * 2, 0, 1))[:, None])
    if not heads:
        return
    c, m = lin(heads), 26 if k.lod == 0 else 8                                             # plumes, or the hanging grains of oats
    for i in range(m):
        a = i * 2.39996
        q = .1 + .3 * math.sqrt((i + .5) / m)
        p = np.array([math.cos(a) * q, math.sin(a) * q, L * k.u(1.0, 1.25)])
        k.tube(spline([(p[0] * .1, p[1] * .1, 0), p * [.45, .45, .7], p], 4), .0012, Mat("straw", "#b9a56a", .85), 3, caps=False)
        for j in range((7 if oats else 3) if k.lod == 0 else 1):
            b, w = a + j * 2.1, .035 if oats else .13
            blade(k, p * (1 - .05 * j if oats else 1) + [.004 * math.cos(b), .004 * math.sin(b), -.02 * j * oats], math.degrees(b), 95 + 20 * k.u(0, 1) if oats else 24, w * k.u(.8, 1.2), (.007 if oats else .013) * (1 if k.lod == 0 else 2), Mat("blade", "#ffffff", .8, wear=0, dirt=0, var=.1, dust=0), 0, .5, .1, 3, (.5, .4), 1,
                  tint=lambda u, v, t=c * k.u(.75, 1.15): np.tile(t, (len(u), 1)))


@kind("grass_clump", 5, YARD | {"tree_bed": 4, "park": 2}, "greens", scale=(.8, 1.3), budget=8000)
def grass_clump(k):
    """ornamental grasses: blue fescue, feather grass, dwarf mat rush, red fountain grass"""
    tussock(k, *k.each([(230, .26, ["#8fa5a0", "#7f9a98", "#a3b5a8"], .5, (3, 70)), (210, .62, ["#b9a868", "#a3a05a", "#c9b87c"], 1.0, (2, 40), "#c4b284"), (170, .55, ["#6f8a44", "#7f964a", "#5f7a3c"], .75, (4, 52)), (190, .65, ["#7a4038", "#8f5a44", "#5f3030"], .9, (3, 45), "#b08078"), (240, .42, ["#a8ad62", "#8f9c54", "#b9b070"], .85, (3, 60))]))


@kind("bunch_grass", 5, {"park": 1, "tree_bed": .6}, "greens", scale=(.8, 1.25), budget=8000)
def bunch_grass(k):
    """tussocks that nobody planted: old wild oats, needlegrass, fescue half dry, melic, rye bleached by the summer"""
    tussock(k, *k.each([(190, .52, ["#a8966a", "#96855a", "#b5a37a"], .8, (2, 48), "#b8a880", True), (200, .46, ["#84854e", "#9a8d60", "#6f7547"], .9, (3, 56), "#a3946e", True), (230, .30, ["#78836a", "#968e68", "#667257"], .6, (3, 66)), (170, .38, ["#7f8050", "#8f8a5a", "#a08f66"], 1.0, (3, 62)), (150, .60, ["#a59872", "#8c8058", "#b3a684"], .7, (2, 38), "#ac9c78", True)]))


@kind("cordyline", 3, YARD | {"front_yard": 3}, "greens", scale=(.85, 1.2), budget=7500)
def cordyline(k):
    """a small palm-like tree: one or three bare trunks with a head of swords"""
    t = k.each([["#5a7038", "#6b8044"], ["#5f2a2c", "#7a3a36"], ["#66793c", "#7d8a48"]])
    for j, (x, y, h, lx, ly) in enumerate(k.each([[(0, 0, 1.2, .06, .02)], [(0, 0, .8, -.05, 0), (.12, .05, .55, .14, .04)], [(0, 0, 1.7, .1, 0), (-.1, .06, 1.15, -.16, .08), (.09, -.07, .8, .15, -.12)]])):
        P = spline([(x, y, -.02), (x + lx * .35, y + ly * .35, h * .5), (x + lx, y + ly, h)], 6)
        R = np.linspace(.055, .035, len(P)) * (1 + .1 * np.sin(np.arange(len(P)) * 2.1))
        k.tube(P, R, Mat("wood_grey", "#8c7a64", .95, wear=0, dirt=.35, var=.15), 10)
        for i in range(14):  # rings of old leaf scars, dry skirts
            q = P[int(i / 14 * (len(P) - 1))]
            k.lathe([(.040, -.004), (.050 - .001 * i, 0), (.040, .005)], BARK, 9, c=tuple(q), detail=True)
        straps(k, 46 if j == 0 else 34, .62, .038, t, .55, (5, 118), .03, .42, tuple(P[-1] - [0, 0, .03]), .6, .5)
        for i in range(8 if k.lod == 0 else 2):
            blade(k, P[-1] - [0, 0, .06], i * 47, 135, .42, .035, Mat("blade", "#a88f5c", .85, wear=0, dirt=.3, var=.15), 20, .5, .3, 5, (.6, .4), 1)


@kind("calla_lily", 4, YARD | {"tree_bed": 2}, "flowers", scale=(.85, 1.2), budget=8000)
def calla_lily(k):
    """arrow leaves and white trumpets; they come up by themselves in wet corners"""
    n, f = k.each([(22, 5), (30, 9), (14, 2), (26, 6)])
    lf = Mat("leaf", "#4f7d38", .4, wear=0, dirt=.1, var=.1, dust=.1, cut=True)
    for i in range(n if k.lod == 0 else n // 2):
        a, q = i * 2.39996, math.sqrt((i + .5) / n)
        b = np.array([math.cos(a), math.sin(a), 0])
        t = b * (.06 + .34 * q) + [0, 0, k.u(.32, .62) * (1.15 - .5 * q)]
        k.tube(spline([b * .1 * q, b * .16 * q + t * [0, 0, .55], t], 4), .0055, STEM.but(tint=lin("#7f9c4e")), 5, caps=False, detail=q < .3)
        c = lin(k.pick(["#5b8a3e", "#4d7a36", "#6a9446"])) * k.u(.8, 1.15) * (.6 + .4 * q)
        leaf(k, t, b + [0, 0, k.u(-.1, .7)], k.u(.22, .34) * (1 if k.lod == 0 else 1.25), k.u(.13, .18) * (1 if k.lod == 0 else 1.25), lf, curl=k.u(.25, .6), nv=5, fold=.35, tint=c, heart=True)
    white, yel = Mat("ceramic", "#f3f1e6", .35, wear=0, dirt=.08, var=.02, dust=0), Mat("fleece", "#e6b422", .9, wear=0, dirt=0)
    for i in range(f):
        a = i * 2.39996 + .7
        q = .26 * math.sqrt((i + .5) / f)
        b = np.array([math.cos(a), math.sin(a), 0])
        t = b * (q + .05) + [0, 0, k.u(.55, .82)]
        k.tube(spline([b * q * .4, b * q * .8 + [0, 0, .35], t], 5), .0065, STEM.but(tint=lin("#7fa050")), 6)
        L = k.u(.12, .17)
        with k.at(*t, rx=k.u(-12, 12), ry=k.u(-12, 12), rz=k.u(0, 360)):
            def cup(u, v):  # a funnel wrapped round itself, one side drawn out to a tip
                th = u * TAU * 1.06 - math.pi * .53
                front = (np.cos(th) * .5 + .5) ** 3
                r = .008 + (.044 + .012 * front) * v ** 1.7
                return np.column_stack([r * np.cos(th) * (1 + .5 * front * v ** 3), r * np.sin(th), L * v * (.62 + .38 * front) - .02 * front * v ** 4])
            k.grid(cup, 14, 6, white.but(cut=True), sharp=80)
            k.tube([(0, 0, .015), (.002, 0, L * .62)], [.0055, .0035], yel, 6)


@kind("canna", 3, YARD | {"tree_bed": 1}, "flowers", scale=(.85, 1.15), budget=7000)
def canna(k):
    """big paddle leaves on a stem, red and orange flowers on top"""
    ld, c = k.each([("#5f8a3c", "#e0401e"), ("#5a3a34", "#ee8a1a"), ("#6d9440", "#f0c12c")])
    lf = Mat("leaf", ld, .4, wear=0, dirt=.12, var=.1, dust=.1, cut=True)
    for j in range(k.each([6, 5, 7])):
        a0, H = j * 2.39996, k.u(.9, 1.4)
        x, y = .13 * math.sqrt(j) * math.cos(a0), .13 * math.sqrt(j) * math.sin(a0)
        P = np.array([(x, y, 0), (x + k.u(-.03, .03), y + k.u(-.03, .03), H)])
        k.tube(P, [.012, .007], STEM.but(tint=lin(ld)), 7)
        for i in range(8):
            if k.lod and i % 3:
                continue
            t = .06 + .115 * i
            q = P[0] + (P[1] - P[0]) * t
            a = a0 + i * 2.6 + k.u(-.3, .3)
            leaf(k, q, (math.cos(a), math.sin(a), 1.5 - .1 * i), k.u(.40, .54) * (1 - .06 * i), .2 * (1 - .06 * i), lf, curl=k.u(.35, .65), nv=6, fold=.4, tint=lin(ld) * k.u(.7, 1.2) * (.6 + .08 * i), heart=False)
        for i in range(9 if j % 2 == 0 else 0):
            e = k.r.normal(0, .8, 3) + [0, 0, .6]
            card(k, "floret_3", P[1] + [k.u(-.03, .03), k.u(-.03, .03), k.u(-.03, .14)], e, k.u(.06, .09), cup=.6, tint=np.clip(lin(c) * k.u(.8, 1.2), 0, 1.2))


# ------------------------------------------------------------------ flowering shrubs
def dome(k, r, h, label, n, size, tint, core=.72, z0=0.0, c=(0, 0)):
    """patches of leaves on a dome with a dark inside"""
    sd = k.seed % 997
    k.grid(lambda u, v: np.column_stack([c[0] + np.cos(u * TAU) * np.sin(v * math.pi / 2) * r * core, c[1] + np.sin(u * TAU) * np.sin(v * math.pi / 2) * r * core, z0 + np.cos(v * math.pi / 2) * h * core]) * (.86 + .3 * vnoise(np.column_stack([np.cos(u * TAU), np.sin(u * TAU), v * 2]), .5, sd))[:, None] ** [1, 1, 1], 12, 5, DARK, solid=True, closed_u=True)
    at = []
    n = n if k.lod == 0 else max(9, n // 3)
    for i in range(n):
        z = (i + .5) / n
        s, a = math.sqrt(1 - z * z), i * 2.39996
        d = np.array([math.cos(a) * s, math.sin(a) * s, z])
        w = .84 + .3 * vnoise(d[None] * 1.0, .5, sd + 3)[0]
        at.append((np.array([c[0], c[1], z0]) + d * [r, r, h] * w * .93 + [0, 0, .02], d / [r, r, h] * min(r, h), .2 + .8 * z))
    with k.rounded(lambda P: (P - [c[0], c[1], z0 - h * .15]) / [r, r, h] / [r, r, h], .7):
        shell(k, label, at, size * (1 if k.lod == 0 else 1.6), tint, .24, -.16, .5)


@kind("shrub_round", 6, YARD | {"front_yard": 6, "tree_bed": 2, "park": 1}, "shrub", scale=(.75, 1.3), budget=8000, grown=True)
def shrub_round(k):
    """evergreen shrubs clipped or let go: camellia, box, pittosporum"""
    from recipes_flora import CLIPPED, double, mound, on
    r, h, tw, mass, t, dark, size, up, out = k.each([(.42, .8, "laurel", 1, "#e4e8d8", "#8c9884", .62, .55, .7), (.34, .55, CLIPPED, 0, "#ccd8b0", "#949f7c", .32, .15, .95), (.55, .95, ["twig_coffeeberry_0"], 1, "#e8e4c0", "#9a9c7c", .72, .55, .7),
                                                       (.38, 1.15, "laurel", 1, "#d8e0cc", "#848f7c", .60, .6, .65), (.60, .70, CLIPPED, 0, "#c0ccac", "#8a9678", .42, .15, .95), (.48, 1.30, "lemon", 1, "#d8dcc4", "#8a9478", .62, .6, .7)])
    d, f = mound(k, r, h, tw, mass, t, dark, size, 1.15 if mass else .95, up=up, out=out, lobes=4 if mass else 2, top=.8 if mass else .92, share=.72 if mass else .84)
    if k.n in (0, 3):                                                                      # camellias
        g = np.random.default_rng((k.seed, 9))
        for i in range(12 if k.n == 0 else 15):
            q = int(g.integers(6, 120))
            double(k, on(d, f, r, h, np.array([q]), 1.0)[0], d[q] + [0, 0, .2], g.uniform(.030, .040), ("#c8304a", "#d84a62") if k.n == 0 else ("#efeae2", "#f4f0e8"), ((1, 8, 80), (.72, 6, 58), (.45, 4, 32)), seed=30 + i)


@kind("hydrangea", 4, YARD | {"front_yard": 5}, "flowers", scale=(.85, 1.2), budget=8000, grown=True)
def hydrangea(k):
    """round shrub with big heads, blue, pink, white, or brown and dry"""
    from recipes_flora import mound, on
    r, h, cs, f = k.each([(.5, .8, ["#7f95d8", "#94a4de", "#a89ad4"], 15), (.45, .7, ["#d98aa8", "#e3a0b4", "#c97aa8"], 13), (.55, .95, ["#e6e8d4", "#d8e0c0", "#ece8dc"], 17), (.5, .85, ["#a88a68", "#9a7a62", "#b59a78"], 13)])
    d, out = mound(k, r, h, "velvet", 1, "#dce8c4" if k.n != 3 else "#e4d8a8", "#96a486", 1.3, 1.3, up=.35, out=.9, low=.02, n=f, reach=.38)
    for i in range(f):
        flower_ball(k, on(d, out, r, h, np.array([i]), 1.0)[0], k.u(.07, .1), cs[i % 3], 22 if not k.lod else 32, i % 2 if k.n == 2 else 0)


@kind("lavender_bush", 4, YARD | {"tree_bed": 4}, "flowers", scale=(.8, 1.25), budget=8000)
def lavender_bush(k):
    """lavender, rosemary or santolina: grey needles, many spikes"""
    R, f, t = k.each([(.3, 110, "#ffffff"), (.38, 150, "#ece2ff"), (.3, 0, "#ffffff"), (.26, 80, "#e2d2f0")])
    if k.n == 2:  # rosemary
        n = 330 if k.lod == 0 else 60
        for i in range(n):
            z = (i + .5) / n
            s, a = math.sqrt(1 - z * z), i * 2.39996
            d = np.array([math.cos(a) * s, math.sin(a) * s, z])
            sprig(k, f"twig_fir_{i % 3}", d * [R, R, .42] * k.u(.35, .85), d * [1, 1, .5] + [0, 0, .8] + k.r.normal(0, .2, 3), k.u(.14, .24), k.r.normal(0, 1, 3), -.05, .3, lin("#c3d0be") * k.u(.55, 1.1) * (.55 + .5 * z), 2, wide=.55 if k.lod == 0 else 1.2)
        dome(k, R * .9, .36, "mat_leaf_4", 10, .3, "#8a9a80")
        return
    bush(k, (0, 0, R * .32), R, ["twig_olive_0", "twig_olive_1"], 230, .16, (1, 1, .8), "#aebfa6", -.25, .4, .1, .8, "#39402c", .3, nv=2)
    n = f if k.lod == 0 else f // 4
    for i in range(n):
        a, q = i * 2.39996, math.sqrt((i + .5) / n)
        d = np.array([math.cos(a) * q * .8, math.sin(a) * q * .8, 1.0]) + k.r.normal(0, .09, 3)
        p = np.array([math.cos(a), math.sin(a), 0]) * R * .75 * q + [0, 0, R * .45 * (1.2 - q * .8)]
        for u in (0, 1.57)[:2 if k.lod == 0 else 1]:
            sprig(k, f"lavender_{i % 2}", p, d, k.u(.30, .42), (math.cos(u + i), math.sin(u + i), .1), .06, 0, lin(t) * k.u(.75, 1.1), 2, wide=.62 if k.lod == 0 else 1.4)


@kind("flower_spikes", 5, YARD | {"tree_bed": 2}, "flowers", scale=(.8, 1.2), budget=8000)
def flower_spikes(k):
    """pride of Madeira, red-hot pokers, foxgloves, salvia"""
    i0, n, H, r, base = k.each([(0, 17, .34, .5, "dome"), (1, 11, .30, .32, "strap"), (2, 5, .62, .2, "leaf"), (3, 36, .26, .36, "dome"), (0, 9, .4, .34, "dome")])
    z0 = {"dome": r * .9, "strap": .42, "leaf": .12}[base]
    if base == "dome":
        dome(k, r, z0 * .95, "mat_leaf_0", 130, .19, "#c3d2b0" if i0 == 0 else "#d9e2bc")
        for i in range(200 if k.lod == 0 else 30):  # long grey-green leaves
            z = (i + .5) / (200 if k.lod == 0 else 30)
            s, a = math.sqrt(1 - z * z), i * 2.39996
            d = np.array([math.cos(a) * s, math.sin(a) * s, z])
            sprig(k, f"willow_{i % 2}", d * [r, r, z0] * k.u(.72, .9), d + [0, 0, .5] + k.r.normal(0, .3, 3), k.u(.12, .2), None, .2, .2, lin("#c4d0b4") * k.u(.6, 1.1) * (.5 + .55 * z), 2, wide=1.4 if k.lod == 0 else 2.2)
    elif base == "strap":
        straps(k, 70, .6, .018, ["#6f8a50", "#5f7c46", "#84965a"], .9, (4, 60), .1)
    else:
        lf = Mat("leaf", "#6a8a4c", .7, wear=0, dirt=.1, var=.1, dust=.1, cut=True)
        for i in range(26 if k.lod == 0 else 9):
            a = i * 2.39996
            leaf(k, (math.cos(a) * .05, math.sin(a) * .05, .01 + .004 * i), (math.cos(a), math.sin(a), .25 + .05 * i * (i > 14)), k.u(.2, .32), .1, lf, curl=.3, nv=4, tint=lin("#6f9050") * k.u(.65, 1.1))
    for i in range(n if k.lod == 0 else max(3, n // 2)):
        a, q = i * 2.39996 + k.n, math.sqrt((i + .35) / n)
        b = np.array([math.cos(a), math.sin(a), 0]) * q
        p = b * r * .78 + [0, 0, z0 * (1 if base != "dome" else math.sqrt(max(.1, 1 - (q * .8) ** 2)))]
        d = b * .32 + [0, 0, 1] + k.r.normal(0, .05, 3)
        L = H * k.u(.75, 1.15)
        k.tube([b * r * .3, p, p + d * L * .3], .006, STEM, 5, detail=base == "dome")
        if i0 == 2 and k.lod == 0:  # foxglove: bells round the stalk, buds at the tip
            d = d / np.linalg.norm(d)
            k.tube([p, p + d * L], [.0055, .0025], STEM, 5)
            for j in range(34):
                q, w_ = j / 34, j * 2.39996
                e = np.array([math.cos(w_), math.sin(w_), -.75 + 1.2 * q])
                s = .034 * (1 - .78 * q ** 1.6)
                col = np.clip(lin(["#c9689a", "#dba0bc", "#efe4dc", "#b9558c", "#d98fb4"][i]) * k.u(.8, 1.15) * (1 - .25 * q) + np.array([.05, .10, .02]) * q ** 3, 0, 1)
                ex = np.cross(e, (0, 0, 1)); ex /= np.linalg.norm(ex); ez = e / np.linalg.norm(e)
                M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = ex, np.cross(ez, ex), ez, p + d * L * (.12 + .86 * q)
                with k.frame(M):
                    k.lathe([(.12 * s, 0), (.36 * s, .3 * s), (.38 * s, .95 * s), (.58 * s, 1.25 * s), (.30 * s, 1.05 * s), (.2 * s, .3 * s)] if q < .75 else [(0, 0), (.3 * s, .35 * s), (.22 * s, .8 * s), (0, s)], Mat("fleece", col, .7, wear=0, dirt=.03, var=.05, dust=0), 7, sharp=100, least=5)
            continue
        for u in range(3 if k.lod == 0 else 1):
            t = u * 1.05 + i
            sprig(k, f"spike_{i0}" if i0 else f"twig_echium_{k.n // 4}", p, d, L * (1 if i0 else 1.25), (math.cos(t), math.sin(t), .05), .02, 0, k.pick(["#ffffff", "#f1ecf6", "#e2dcea"]), 2, rough=.8, wide=1 if k.lod == 0 else 1.4)


@kind("rose_bush", 5, YARD | {"front_yard": 5}, "flowers", scale=(.85, 1.2), budget=8000)
def rose_bush(k):
    """thorny canes, grey and woody at the foot, leaves of five leaflets, glossy, red where they are new, some yellowed or spotted black; layered roses, a few spent and brown"""
    from recipes_flora import pics, unit
    cs, H, f = k.each([(["#c9203a", "#b01a30"], .9, 12), (["#f0b8c0", "#e89aa8"], .8, 15), (["#f4ecd6", "#efe2bc"], 1.0, 13), (["#f0a030", "#e87a2a"], .85, 11), (["#e8d048", "#f0dc6a"], .95, 12)])
    cane = Mat("straw", "#5f7038", .7, wear=0, dirt=.2)
    wood = Mat("wood_grey", "#74644e", .92, wear=0, dirt=.3, var=.12)
    j = 0
    LP, LD, LN, LZ = [], [], [], []
    for i in range(8):
        a = i * 2.39996
        b = np.array([math.cos(a), math.sin(a), 0])
        s = .12 + .3 * math.sqrt((i + .5) / 8)
        t = b * s + [0, 0, H * k.u(.7, 1.05)]
        P = spline([b * .03, b * s * .55 + [0, 0, H * .45], t], 4)
        m = len(P) // 3
        k.tube(P[:m + 1], np.linspace(.011, .008, m + 1), wood, 5)                          # old wood where the cane leaves the ground
        k.tube(P[m:], np.linspace(.008, .003, len(P) - m), cane, 4)
        side = [P]
        for q in range(3):  # side canes
            p = P[int(len(P) * (.35 + .18 * q))]
            c = k.u(0, TAU)
            Q = spline([p, p + [math.cos(c) * .09, math.sin(c) * .09, .10], p + [math.cos(c) * .16, math.sin(c) * .16, k.u(.18, .30)]], 2)
            k.tube(Q, np.linspace(.004, .002, len(Q)), cane, 3, detail=True)
            side.append(Q)
        for q in range(34 if k.lod == 0 else 14):                                          # leaves on the upper two thirds
            S = side[0 if q % 2 else 1 + q // 2 % 3]
            p = S[int((.3 + .7 * k.u(0, 1)) * (len(S) - 1))]
            c = k.u(0, TAU)
            e = unit(np.array([math.cos(c), math.sin(c), k.u(-.25, .55)]))
            LP.append(p + e * k.u(0, .03)), LD.append(e), LN.append(unit(np.array([0, 0, 1.0]) - e * e[2] + k.r.normal(0, .35, 3))), LZ.append(k.u(.085, .125))
        for q in range(2):
            if j >= f:
                break
            j += 1
            c = t + [k.u(-.07, .07) * q, k.u(-.07, .07) * q, k.u(0, .05) - .06 * q]
            n = np.array([k.u(-.4, .4), k.u(-.4, .4), 1]) + b * .5
            R = k.u(.035, .052)
            spent = j % 6 == 5
            for u in range(4 if k.lod == 0 else 2):  # shells of petals, the inner ones steeper
                col = lin(cs[(i + q) % 2]) * (1.1 - .14 * u) * k.u(.9, 1.1) if not spent else lin("#8a5c3e") * k.u(.8, 1.1) * (1 - .1 * u)
                card(k, "floret_4", c + n / np.linalg.norm(n) * .004 * u, n + k.r.normal(0, .1, 3) - ([0, 0, .6] if spent else 0), R * 2 * (1 - .2 * u) * (.7 if spent else 1), up=k.r.normal(0, 1, 3),
                     cup=(.35 + .55 * u) * (1.6 if spent else 1), tint=np.clip(col, 0, 1.2), n_=3 if k.lod == 0 else 2)
    LP, LD, LN, LZ = map(np.array, (LP, LD, LN, LZ))
    LN = unit(LN - LD * np.einsum("ij,ij->i", LN, LD)[:, None])
    X = np.cross(LD, LN)
    P, D, N = [], [], []                                                                   # five leaflets: two pairs and the one at the end
    for t, sd in ((.32, -1), (.32, 1), (.64, -1), (.64, 1), (.92, 0)):
        P.append(LP + LD * (LZ * t)[:, None]), D.append(unit(LD * (.55 if sd else 1) + X * sd)), N.append(LN)
    P, D, N = (np.concatenate(v) for v in (P, D, N))
    w = np.tile(LZ, 5) * np.repeat([.46, .46, .52, .52, .58], len(LZ))
    z = np.clip(P[:, 2] / H, 0, 1)
    g = np.random.default_rng((k.seed, 4))
    spot = g.random(len(P)) < .035 * (1.5 - z)
    new = (z > .78) & (g.random(len(P)) < .5)
    odd = np.arange(len(P)) % 2 == 1
    for i, (lab, m, tints) in enumerate((("serrate_0", ~spot & ~new & ~odd, ("#a8c094", "#9cb888", "#b4c898")), ("serrate_1", ~spot & ~new & odd, ("#a8c094", "#94b084")),
                                         ("serrate_1", new & ~spot, ("#d8a890", "#c8a484", "#b8b888")))):      # the new ones red
        pics(k, lab, P[m], N[m], w[m], tints, up=D[m], cup=.18, share=.36, seed=5 + i, stalk=True, under=1, dead=.05 if i < 2 else 0, sear=("#f0d070", "#e0b860"), light=.5 + .55 * z[m], fine=1)
    pics(k, "leaf_9", P[spot] + D[spot] * w[spot, None] * .5, N[spot], w[spot] * 1.15, ("#ffffff", "#f0e8c8"), up=np.cross(N[spot], D[spot]), cup=.15, share=.3, seed=6, under=0, light=.7 + .3 * z[spot], fine=1)


@kind("ground_cover", 4, YARD | {"tree_bed": 4}, "greens", scale=(.85, 1.25), budget=6500)
def ground_cover(k):
    """a creeping mat, 0.7 to 1.1 m: periwinkle, ivy, thyme, jasmine"""
    l, r, t, f = k.each([(4, .4, "#e0e8cc", None), (2, .5, "#d4dec4", None), (0, .36, "#e6e8c0", "#c98ad0"), (3, .45, "#dce4c8", None)])
    n = 44 if k.lod == 0 else 14
    at = []
    for i in range(n):
        q, a = math.sqrt((i + .5) / n), i * 2.39996
        x, y = math.cos(a) * q * r, math.sin(a) * q * r
        at.append(((x, y, .02 + .075 * (1 - q ** 3) * (.6 + .8 * k.u(0, 1))), (x * .5, y * .5, 1), .5 + .5 * k.u(0, 1)))
    shell(k, f"mat_leaf_{l}", at, .3 if k.lod == 0 else .46, t, .22, -.3, .55)
    m = 170 if k.lod == 0 else 20
    tw = [["twig_vinca_0", "twig_vinca_1"], ["ivyleaf_0", "ivyleaf_1", "ivyleaf_2"], ["twig_box_0", "twig_box_2"], ["laurel_0", "laurel_2"]][k.n]
    for i in range(m):
        q, a = math.sqrt((i + .5) / m), i * 2.39996 + .5
        p = (math.cos(a) * q * r, math.sin(a) * q * r, .03 + .06 * (1 - q ** 3))
        sprig(k, tw[i % len(tw)], p, (math.cos(a + k.u(-1, 1)), math.sin(a + k.u(-1, 1)), k.u(.2, 1.3)), k.u(.05, .09) * (1.4 if k.n == 0 else 1) * (1 if k.lod == 0 else 2), None, .3, .2, lin(t) * k.u(.6, 1.15), 2)
    if f:
        for i in range(60 if k.lod == 0 else 14):
            a, q = k.u(0, TAU), r * .95 * math.sqrt(k.u(0, 1))
            card(k, "floret_2", (math.cos(a) * q, math.sin(a) * q, k.u(.09, .13)), (k.u(-.4, .4), k.u(-.4, .4), 1), k.u(.012, .02) * (1 if k.lod == 0 else 2.2), tint=f, n_=1)


def fleshy(k, c, r, tint, n=14, tip=None, lift=(14, 72), w=.30, seed=0, dead=2, glaze=False):
    """a rosette of thick leaves (echeveria, aeonium): the outer ones lie out long and flat, the inner ones stand short and close; keeled, the tips coloured,
    the oldest at the foot dried flat on the ground"""
    from recipes_flora import BLADE, SEAR, fol
    q = (np.arange(n) + 1) / n
    a = np.radians(np.arange(n) * 137.5 + k.u(0, 360))
    e = np.radians(lift[1] - (lift[1] - lift[0]) * q ** .8)
    D = np.column_stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    U = np.column_stack([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)])
    P = np.asarray(c, float) + np.column_stack([np.cos(a), np.sin(a), 0 * a]) * (r * .06 * q)[:, None] + [0, 0, 1] * (r * .22 * (1 - q) + .004)[:, None]
    t = lin(tint) * 1.3
    fol(k, P, D, r * (.32 + .68 * q), w, (t, t * [.94, 1.02, 1.04]), up=U, curl=-.12, fold=.35, shape=lambda v: np.sin(math.pi * np.clip(v, 0, 1) ** .7) ** .42, nt=2, share=.5, mat=BLADE.but(rough=.4 if glaze else .62),
        seed=seed, light=.62 + .45 * (1 - q), tip=tip)
    if dead and not k.lod:
        b = np.radians(k.u(0, 360) + np.arange(dead) * 140)
        fol(k, np.asarray(c, float) + np.column_stack([np.cos(b), np.sin(b), 0 * b]) * r * .25 + [0, 0, .003], np.column_stack([np.cos(b), np.sin(b), 0 * b - .08]), r * .8, w * .8, SEAR[2:], curl=-.06, fold=.3,
            nt=1, share=.2, mat=BLADE, seed=seed + 50)


def gravel(k, r, tint="#6a6458", sd=0):
    """the bed of small stones under succulents, with a ragged edge"""
    nu, nv = (28, 3) if not k.lod else (10, 1)
    rim = lambda u: r * (.78 + .26 * vnoise(np.column_stack([np.cos(u * TAU), np.sin(u * TAU), 0 * u]) * 1.4, .4, sd) + .12 * vnoise(np.column_stack([np.cos(u * TAU), np.sin(u * TAU), 0 * u]) * 4, .3, sd + 2))  # noqa: E731
    k.grid(lambda u, v: np.column_stack([np.cos(u * TAU) * rim(u) * v, np.sin(u * TAU) * rim(u) * v, np.where(v > .99, -.002, .004 + .004 * vnoise(np.column_stack([u * 9, v * 3, 0 * u]), .3, sd + 1))]),
           nu, nv, Mat("concrete", tint, .95, wear=0, dirt=.35, var=.25, scale=2.2), closed_u=True)


@kind("succulent_bed", 4, YARD | {"tree_bed": 4}, "greens", scale=(.85, 1.2), budget=2600, coarse=900, grown=True)
def succulent_bed(k):
    """echeverias, aeoniums and blue chalk sticks set close together in a bed of small stones: thick keeled leaves with a bloom on them, red tips,
    dried leaves at their feet, a few pups"""
    n, r = k.each([(16, .3), (11, .24), (22, .4), (13, .3)])
    cols = [("#9fb0a4", "#c0707a"), ("#98aab0", "#c08a98"), ("#8ea468", None), ("#4a3038", "#7d3f4c"), ("#b0b890", "#c96a4a"), ("#7f9a64", "#a8433c")]
    gravel(k, r * 1.0, k.each(["#6a6458", "#5c564c", "#726c62", "#645e54"]), k.seed % 991)
    for i, (a, x, y, q) in enumerate(spread(k, n, r)):
        c = cols[(i * 5 + k.n) % 6]
        k.r = np.random.default_rng((k.seed, i))                                          # each for itself: the coarse form draws fewer numbers
        if (i + k.n) % 5 == 3:  # chalk sticks
            for j in range(14 if k.lod == 0 else 8):
                b = j * 2.4
                p = np.array([x + math.cos(b) * .012 * math.sqrt(j), y + math.sin(b) * .012 * math.sqrt(j), 0])
                e = np.array([math.cos(b) * .38, math.sin(b) * .38, 1]) * k.u(.07, .13)
                k.tube([p, p + e * .6, p + e], [.0055, .006, .002], Mat("plastic", "#8fa4a8", .7, wear=0, dirt=.15, var=.12), 4, caps=False)
        elif (i + k.n) % 4 == 1:  # aeonium on a stalk, a flat rosette
            h = k.u(.08, .2)
            k.tube([(x, y, 0), (x + .006, y, h * .6), (x + .01, y, h)], [.009, .008, .007], BARK, 6)
            fleshy(k, (x + .01, y, h), k.u(.07, .1), c[0] if c[0] != "#4a3038" else "#3a2028", 16, c[1], (6, 48), .36, seed=10 + i, dead=0, glaze=True)
        else:
            R = k.u(.06, .11)
            fleshy(k, (x, y, .003), R, c[0], 14, c[1], (22, 78), .42, seed=10 + i, dead=2 if R > .08 else 0)
            if R > .09 and k.lod == 0:                                                     # a pup at its side
                b = k.u(0, TAU)
                fleshy(k, (x + math.cos(b) * R * 1.05, y + math.sin(b) * R * 1.05, .003), R * .38, c[0], 7, c[1], (24, 70), .38, seed=60 + i, dead=0)
    g = Mat("concrete", "#a89c8a", .95, wear=0, dirt=.3, var=.2)
    for i in range(9):
        a, q = k.u(0, TAU), r * 1.08 * math.sqrt(k.u(.05, 1))
        k.lathe([(.011, 0), (.012, .008), (0, .013)], g, 5, c=(q * math.cos(a), q * math.sin(a), -.002), sy=k.u(.6, 1), detail=True)


@kind("agave", 4, YARD | {"front_yard": 3, "tree_bed": 2}, "greens", scale=(.7, 1.3), budget=6500)
def agave(k):
    """century plant, 0.6 to 1 m, blue, striped or fox-tail"""
    n, R, t, e, w, m = k.each([(26, .5, "#74897f", None, .13, 58), (30, .55, "#6b8450", "#d9cf8e", .10, 64), (38, .42, "#9db3a0", None, .12, 60), (24, .45, "#4f6a58", None, .14, 55)])
    m_ = Mat("blade", "#ffffff", .5, wear=.15, dirt=.2, var=.06, dust=.5)
    n1 = n if k.lod == 0 else n // 2
    t0, e0 = lin(t), None if e is None else lin(e)
    for i in range(n1):
        q = (i + 1) / n1

        def col(u, v, j=k.u(.85, 1.12)):
            c = t0[None] * (j * (.55 + .45 * np.clip(v * 2.5, 0, 1)))[:, None]
            if e0 is not None:
                b = np.clip((np.abs(u - .5) - (.33 if k.n == 1 else .44)) * 12, 0, 1)[:, None]
                c = c * (1 - b) + e0 * b
            q = np.clip(v * 9 - 8, 0, 1)[:, None]  # the dark spine at the tip
            return c * (1 - q) + np.array([.05, .025, .02]) * q
        L = R * (.55 + .55 * q)
        blade(k, (0, 0, (1 - q) * R * .28 + .01), i * 137.5, 6 + m * q, L, R * w * 2 * (1 if k.lod == 0 else 1.4), m_, 0, k.u(-.12, .05) * q, .32, 9, (.75, .5), 4 if k.lod == 0 else 2, tint=col)
    k.lathe([(0, .12), (.05, .1), (.07, 0)], Mat("wood_grey", "#6a5a48", .95), 10)


# ------------------------------------------------------------------ on walls and fences, mounted at the ground
WALLS = {"wall_climb": 6}


#        twigs, how long they are drawn, tint, how many per m2, dark leaves close to the wall
CLIMB = {"bougainvillea": (("twig_lemon_0", "twig_lemon_1", "twig_lemon_2"), .24, "#c0d49a", 190, "mat_leaf_1"),
         "wisteria": (("twig_nandina_0", "twig_nandina_0", "twig_lemon_1"), .32, "#d8e2a0", 150, "mat_leaf_1"), "jasmine": (("twig_lemon_0", "twig_laurel_0", "twig_laurel_2"), .18, "#bccf9c", 260, "mat_leaf_3"),
         "trumpet": (("twig_nandina_0", "twig_laurel_1", "twig_lemon_0"), .28, "#b8c88e", 170, "mat_leaf_1"), "potato": (("twig_lemon_0", "twig_laurel_2", "twig_lemon_2"), .20, "#c0d09e", 230, "mat_leaf_1"),
         "rose": (("twig_blackberry_0", "twig_laurel_1", "twig_blackberry_1"), .24, "#b8d098", 180, "mat_leaf_1"), "fig": (("twig_lemon_0", "twig_lemon_1", "twig_lemon_2"), .13, "#a4b880", 420, "mat_leaf_3"),
         "ivy": (("ivyleaf_0", "ivyleaf_1", "ivyleaf_2", "ivyleaf_3"), .10, "#b4c29c", 460, "mat_leaf_2"), "vinca": (("ivyleaf_0", "twig_laurel_2", "ivyleaf_2"), .105, "#b8cc94", 380, "mat_leaf_4")}


def foliage(k, sp, W, H, f, depth, tint=None, most=780):
    """leaves of one sort over a wall as deep as f(x 0..1, z 0..1) says, nothing where it is 0; a few shoots reach out of it. -> where they are: [(x, z, how deep), ...]"""
    from recipes_flora import few
    twigs, long, own, m, under = CLIMB[sp]
    tint, flat = tint or own, sp in ("fig", "ivy")
    k.ops.append(lambda P: np.column_stack([P[:, 0], np.minimum(P[:, 1], -.003), P[:, 2]]))  # nothing grows into the wall; stays on for the flowers
    g = np.random.default_rng((k.seed, 2))
    U = (np.arange(1, 2401)[:, None] * [.7548777, .5698403]) % 1                           # evenly strewn
    D = np.array([f(u, v) for u, v in U])
    hit = np.flatnonzero(D > 0)
    m = int(min(most * (1.5 if flat else 1), m * W * H * len(hit) / len(U)))
    j = hit[np.arange(m) % len(hit)]
    Q, thick, r = U[j] + (np.arange(m) >= len(hit))[:, None] * g.normal(0, .02, (m, 2)), np.clip(D[j], 0, 1), g.random(m) ** .7
    P = np.column_stack([(Q[:, 0] - .5) * W, 0 * r, np.clip(Q[:, 1], 0, 1) * H])
    with k.rounded(lambda V: np.tile([0, -1.0, .35], (len(V), 1)), .5):
        q = np.flatnonzero(thick > .3)[::6 if k.lod < 2 else 9]                            # what one sees between the leaves
        shell(k, under, [((P[i, 0], -.012 - .25 * depth * thick[i], P[i, 2]), (0, -1, .1), .1) for i in q], .24 if k.lod == 0 else .34, tint, .21, -.03, .30, up=(0, 0, 1), n_=1)
        s, z = few(k, g, m, .22) if k.lod else (np.arange(m), 1)
        n, r, t = len(s), r[s], thick[s]
        E = np.column_stack([g.uniform(-1, 1, n), -(.25 if flat else .75) * g.uniform(.2, 1.1, n), g.uniform(-1.1, .55 if not flat else .9, n)])
        away = (g.random(n) < .22) & (t < .45)                                             # young shoots at the edge
        E[away] += np.column_stack([np.sign(g.normal(0, 1, n)) * .9, 0 * r - .5, g.uniform(-.2, 1.1, n)])[away]
        L = long * z * g.uniform(.75, 1.25, n) * (1 + (.7 if sp not in ("ivy", "vinca") else -.15) * away)      # single leaves are no longer out there
        N = np.column_stack([g.normal(0, .35, n), -np.ones(n), .45 + g.normal(0, .3, n)])
        E /= np.linalg.norm(E, axis=1)[:, None]
        B = P[s] + np.column_stack([g.normal(0, .03, n), -.012 - depth * t * r, g.normal(0, .03, n)]) - E * (L * np.where(away, .1, .45))[:, None]     # the middle of a twig is where the plant is, not its foot
        B[:, 2] = np.maximum(B[:, 2], .03)
        col = lin(tint) * (1.38 * g.uniform(.72, 1.18, n) * (.45 + .55 * r))[:, None] * g.uniform(.94, 1.06, (n, 3)) * np.where(away[:, None], [1.2, 1.15, .9], 1)
        w = g.integers(0, len(twigs), n)
        for i, name in enumerate(twigs):
            c = np.flatnonzero(w == i)
            if len(c):
                cards(k, name, B[c], E[c], N[c], L[c], np.clip(col[c], 0, 1.25), 2 if k.lod == 0 and not flat else 1, .18 if not flat else .05)
    return [(a, b, d) for (a, b), d in zip(Q, thick)]


def climber(k, W, H, sp, tint, shape, depth=.12, stem=True):
    """leaves of one sort over a wall: shape(x 0..1, z 0..1) -> how thick they are there, <= 0 for bare wall"""
    if stem:
        for i in range(k.each([3, 2, 4, 3])):
            x = k.u(-.3, .3) * W
            P = spline([(x * .3, -.03, 0), (x * .5 + k.u(-.1, .1), -.025, H * .3), (x, -.02, H * .62), (x * 1.3, -.02, H * .9)], 6)
            k.tube(P, np.linspace(.018, .004, len(P)) * k.u(.7, 1.2), BARK, 6)
            for j in range(4):
                q = P[int(len(P) * (.25 + .18 * j))]
                k.tube(spline([q, q + [k.u(-.25, .25), 0, .15], q + [k.u(-.5, .5), .005, k.u(.2, .45)]], 4), .004, BARK, 4, detail=True)
    return foliage(k, sp, W, H, ragged(k, W, shape, H), depth, tint)


def ragged(k, W, shape, H=2.4):
    """it ends in fingers, not along a line, and its sides aren't plumb either"""
    n = lambda x, y, e: vnoise(np.array([[x, y, 7]]), e, k.seed % 967)[0]  # noqa: E731
    top = lambda u: .84 + .30 * (n(u * W * 2.2, 0, .5) - .3)  # noqa: E731
    side = lambda v, s: .30 * (.62 * n(v * H * .9, 11 + s, .5) + .38 * n(v * H * 3.1, 17 + s, .5) - .22)  # noqa: E731
    return lambda u, v: shape(u, v) if v < top(u) and u > side(v, 0) and 1 - u > side(v, 5) else 0


def blob(k, cx, cz, rx, rz, rag=.35):
    sd = k.seed % 983

    def f(u, v):
        q = 1 - math.hypot((u - cx) / rx, (v - cz) / rz)
        return q * 1.6 + (vnoise(np.array([[u * 3, v * 3, 0]]), .35, sd)[0] - .5) * rag * 2
    return f


@kind("ivy_wall", 4, WALLS, "greens", scale=(.9, 1.15), budget=8000, grown=True, mount=(0, 0))
def ivy_wall(k):
    """English ivy that has climbed a wall, 1.6 to 3 m high"""
    W, H, n = k.each([(1.8, 2.4, 150), (1.3, 1.7, 100), (2.4, 3.0, 210), (1.5, 2.8, 140)])
    f = k.each([blob(k, .47, .24, .45, .74, .7), blob(k, .40, .2, .46, .70, .75), blob(k, .54, .28, .46, .70, .65), blob(k, .56, .36, .40, .70, .7)])
    climber(k, W, H, "ivy", k.each(["#b4c29c", "#a2b48a", "#acbc90", "#bcc08c"]), f, .06)


@kind("jasmine_wall", 3, WALLS, "flowers", scale=(.9, 1.15), budget=8000, grown=True, mount=(0, 0))
def jasmine_wall(k):
    """star jasmine on a trellis, white stars"""
    W, H, n = k.each([(1.4, 2.1, 130), (1.0, 1.6, 90), (1.9, 2.3, 170)])
    f = k.each([blob(k, .5, .5, .55, .62), blob(k, .5, .5, .55, .62), blob(k, .5, .55, .55, .6)])
    lat = Mat("wood", "#a5794a", .8, wear=.4, dirt=.4) if k.n != 1 else Mat("wood_paint", "#dcd7ca", .6, wear=.7, dirt=.5)
    for i in range(7):
        k.box(((i / 6 - .5) * W * .8, -.012, H * .46), (.022, .010, H * .86), lat, .001, grain=2)
        k.box((0, -.022, .1 + i / 6 * H * .76), (W * .84, .010, .022), lat, .001, grain=0)
    climber(k, W, H, "jasmine", k.each(["#bccf9c", "#aec490", "#c4d2a4"]), f, .09)


@kind("bougainvillea", 5, WALLS, "flowers", scale=(.9, 1.2), budget=8000, grown=True, mount=(0, 0))
def bougainvillea(k):
    """a cascade of magenta, coral or white over a wall or a garage door"""
    W, H, n, c = k.each([(1.9, 2.6, 60, 0), (2.6, 2.9, 90, 0), (1.5, 2.2, 46, 1), (2.0, 2.8, 64, 2), (3.0, 3.2, 110, 0)])
    f = k.each([blob(k, .5, .7, .52, .42), blob(k, .45, .72, .55, .36), blob(k, .5, .62, .5, .5), blob(k, .55, .7, .5, .4), blob(k, .5, .78, .55, .3)])
    pts = climber(k, W, H, "bougainvillea", "#c0d49a", f, .14)
    m = (k.each([500, 580, 430, 500, 580]), 80, 34)[k.lod]
    for i in range(m):
        u, v, d = pts[(i * 7) % len(pts)]
        p = ((u - .5) * W + k.u(-.2, .2), -.05 - .16 * max(0, d) * k.u(.3, 1), v * H + k.u(-.2, .2))
        e = np.array([k.u(-.8, .8), -k.u(.3, 1), k.u(-.9, .7)])
        sprig(k, f"bract_{c}", p, e, k.u(.11, .19) * (1, 2.2, 3.2)[k.lod], (0, -1, .6) + k.r.normal(0, .3, 3), .35, .2, np.clip(k.u(.65, 1.15) * np.array([1, 1, 1]), 0, 1.2), 2 if k.lod < 2 else 1, rough=.7)


@kind("vine_fence", 3, WALLS | {"yard_edge": 1}, "greens", scale=(.95, 1.1), budget=8000, grown=True, mount=(0, 0))
def vine_fence(k):
    """potato vine and passion flower hanging over the top of a fence, 0.6 m deep at 1.6 m"""
    W, H, l, fl, c = k.each([(1.8, 1.75, 1, "floret_1", "#8a6fd0"), (1.4, 1.6, 4, "floret_1", "#f0eef4"), (2.2, 1.85, 1, "floret_2", "#e8a02c")])
    sd = k.seed % 977

    def f(u, v):
        edge = .45 + .28 * (vnoise(np.array([[u * W, 0, 0]]), .35, sd)[0] - .5) * 2
        return (v - edge) * 3 * min(1, 5 * u, 5 * (1 - u)) + .1 if v > edge else 0
    pts = climber(k, W, H, "potato", k.each(["#bccc9a", "#c6d4a8", "#b0c28c"]), f, .17, False)
    for i in range(110 if k.lod == 0 else 26):
        u, v, d = pts[(i * 5) % len(pts)]
        card(k, fl, ((u - .5) * W + k.u(-.12, .12), -.10 - .17 * max(0, d) * k.u(.7, 1), v * H + k.u(-.1, .1)), (k.u(-.4, .4), -1, k.u(0, .6)), k.u(.026, .036) * (1 if k.lod == 0 else 2), cup=.25, tint=np.clip(lin(c) * k.u(.8, 1.15), 0, 1.2), n_=1)
