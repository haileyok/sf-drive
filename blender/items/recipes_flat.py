"""Fittings that lie in the pavement: nothing here is thicker than a centimetre."""
import math

import numpy as np
from itemkit import TAU, Mat, circle, fillet, kind, lin, rrect, vnoise
from itemparts import lump, soil

IRON = Mat("rust", "#4a4039", .7, .55, wear=.5, dirt=.6, var=.06)
STEEL = Mat("steel", "#7d7f7e", .5, wear=.4, dirt=.8)
CONC = Mat("concrete", "#a49d91", .95, wear=.4, dirt=.6, var=.06)
GAP = Mat("soil", "#1f1a15", .98, wear=0, dirt=0, cut=False)
F = {"sidewalk_flat": 6}


def cast(k, text, font, size, depth, m, *a, **kw):
    """letters cast into a lid: soot and grit stay round them, feet polish the tops of iron ones"""
    q = .5 if m.layer == "concrete" else 1.5
    k.letters(text, font, size, depth, m.but(tint=np.clip(m.tint * q, 0, .8), wear=0, dirt=.15, dust=0, rough=m.rough * .75), *a, **kw)


def studs(k, P, m, z, h=.003, a=.006, b=None, turn=None):
    """many small raised points or lozenges as one part: P (n, 2), a x b their half axes"""
    P = np.asarray(P, float)
    b = b or a
    t = np.zeros(len(P)) if turn is None else np.asarray(turn, float)
    c, s = np.cos(t), np.sin(t)
    V, Fa = [], []
    for i, (u, v, q) in enumerate(((a, 0, 0), (0, b, 0), (-a, 0, 0), (0, -b, 0), (a * .45, 0, h), (0, b * .45, h), (-a * .45, 0, h), (0, -b * .45, h))):
        V.append(np.column_stack([P[:, 0] + u * c - v * s, P[:, 1] + u * s + v * c, np.full(len(P), z + q)]))
    V = np.stack(V, 1).reshape(-1, 3)
    o = np.arange(len(P))[:, None] * 8
    Fa = np.concatenate([o + np.array([f]) for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7))])
    k.add(V, Fa, m, solid=False, detail=True, sharp=25)


def hexes(r, a):
    """points of a hexagonal grid inside a circle"""
    return [(x, y) for i in range(-40, 41) for j in range(-40, 41) for x, y in [((i + .5 * (j % 2)) * a, j * a * .866)] if x * x + y * y < r * r]


def rim(k, r0, r1, m, z=.004, seg=48):
    k.lathe(fillet([(r1, 0), (r1, z), (r0, z), (r0, 0)], .0008), m, seg, least=20)


@kind("manhole_lid", 5, F | {"street_work": 0}, "paving", far=False)
def manhole_lid(k):
    r = k.each([.33, .30, .27, .36, .22])
    m = IRON.but(tint=lin(k.each(["#4a4039", "#575049", "#3f3833", "#4f4a45", "#54463a"])))
    rim(k, r + .006, r + .05, m, .005)
    k.lathe([(r + .007, .0008), (0, .0008)], GAP, 30)
    k.lathe(fillet([(0, .004), (r - .002, .004), (r, .003), (r, 0)][::-1], .0008), m, 48, least=20)
    z = .004
    if k.n == 0:
        P = [p for p in hexes(r - .03, .034) if abs(p[1]) > .05 or abs(p[0]) > r * .8]
        studs(k, P, m, z, .0035, .010)
        cast(k, "SEWER", "Oswald", .052, .003, m, 0, 0, z)
    elif k.n == 1:  # rings and spokes
        for q in (.3, .55, .8):
            k.lathe(fillet([(r * q - .006, z), (r * q - .005, z + .0035), (r * q + .005, z + .0035), (r * q + .006, z)][::-1], .0006), m, 40, least=16)
        for i in range(24):
            a = i / 24 * TAU
            for q0, q1 in ((.33, .52), (.58, .77), (.83, .96)):
                if (i % 2 and q0 < .5):
                    continue
                k.beam((r * q0 * math.cos(a), r * q0 * math.sin(a), z + .001), (r * q1 * math.cos(a), r * q1 * math.sin(a), z + .001), .008, .005, m, (0, 0, 1), 0, detail=True)
        k.lathe(fillet([(r * .14, z), (r * .14, z + .003), (0, z + .003)], .001), m, 20)
    elif k.n == 2:  # squares
        a = .036
        P = [(i * a, j * a) for i in range(-9, 10) for j in range(-9, 10) if math.hypot(i * a, j * a) < r - .028 and not (abs(j) < 2 and abs(i) < 5)]
        studs(k, P, m, z, .0035, .018, turn=[math.pi / 4] * len(P))
        cast(k, "WATER", "BarlowCondensed-Bold", .045, .003, m, 0, .0, z, width=.28)
    elif k.n == 3:  # letters in a ring
        for i, c in enumerate("CITY AND COUNTY  *  POWER  *  "):
            if c == " ":
                continue
            a = math.pi / 2 - i / 30 * TAU
            with k.at((r - .045) * math.cos(a), (r - .045) * math.sin(a), z, rz=math.degrees(a) - 90):
                cast(k, c, "BarlowCondensed-Bold", .036 if c != "*" else .012, .003, m)
        k.lathe(fillet([(r - .085, z), (r - .083, z + .003), (r - .077, z + .003), (r - .075, z)][::-1], .0006), m, 40, least=16)
        studs(k, hexes(r - .095, .03), m, z, .0035, .012, .005, turn=[(i % 2) * math.pi / 2 for i in range(len(hexes(r - .095, .03)))])
    else:
        studs(k, [p for p in hexes(r - .02, .026) if math.hypot(*p) > .07], m, z, .003, .0075)
        cast(k, "CO", "Oswald", .06, .003, m, 0, 0, z)
    for s in (-1, 1):  # pick holes
        k.box((s * (r - .02), 0, z + .0002), (.024, .012, .0008), GAP, 0)
    k.touch((0, 0, 0), r * .9, .5)


@kind("water_box", 4, F, "paving", far=False)
def water_box(k):
    W, D = k.each([(.3, .5), (.28, .42), (.36, .6), (.3, .45)])
    m = CONC.but(tint=lin(k.each(["#a49d91", "#b3aca0", "#8f897e", "#a8927e"])))
    k.prism(rrect(W + .03, D + .03, .012, 2), 0, .003, GAP, 0)
    with k.warp(lump(.0012, .12, k.n)):
        k.prism(rrect(W + .07, D + .07, .02, 3), 0, .005, m, .002, holes=[rrect(W + .012, D + .012, .012, 2)])
        k.prism(rrect(W, D, .010, 3), 0, .0065, m.but(tint=m.tint * k.u(.85, 1.1)), .003, holes=[rrect(.13, .1, .01, 2, 0, -D * .12)] if k.n != 3 else [])
    if k.n != 3:  # the reader's flap
        k.prism(rrect(.126, .096, .009, 2, 0, -D * .12), 0, .006, IRON, .0012)
        cast(k, "WATER" if k.n == 0 else "METER", "BarlowCondensed-Bold", .018, .0015, IRON, 0, -D * .12, .006)
        k.tube([(-.05, -D * .12 + .05, .0045), (.05, -D * .12 + .05, .0045)], .0025, STEEL, 6)
        cast(k, "WATER DEPT", "Oswald", .02, .0009, m, 0, D * .3, .0063)
    else:
        cast(k, "WATER", "Oswald", .045, .0009, m, 0, .02, .0063)
        for s in (-1, 1):
            k.box((0, s * D * .36, .0066), (.03, .012, .0006), GAP, 0)
    k.touch((0, 0, 0), .3, .6)


@kind("pull_box", 5, F, "paving", far=False)
def pull_box(k):
    W, D, t = k.each([(.44, .27, "STREET LIGHTING"), (.61, .33, "ELECTRIC"), (.44, .27, "COMM"), (.76, .46, "TELEPHONE"), (.3, .3, "SIGNAL")])
    m = CONC.but(tint=lin("#8d897f")) if k.n in (0, 1, 4) else IRON if k.n == 2 else STEEL
    k.prism(rrect(W + .04, D + .04, .012, 2), 0, .002, GAP, 0)
    k.prism(rrect(W + .075, D + .075, .02, 3), 0, .0055, CONC, .002, holes=[rrect(W + .010, D + .010, .012, 2)])
    k.prism(rrect(W, D, .010, 3), 0, .006, m, .0015)
    cast(k, t, "BarlowCondensed-Bold", .042 if k.n != 4 else .035, .0016, m, 0, 0, .006, width=W * .8)
    if k.n in (2, 3):  # chequer plate
        P = [(x, y) for i in range(int(W / .032)) for j in range(int(D / .032)) for x, y in [(-W / 2 + .032 * (i + .7), -D / 2 + .032 * (j + .7))] if abs(y) > .035 and abs(x) < W / 2 - .02 and abs(y) < D / 2 - .015]
        studs(k, P, m, .006, .0014, .012, .004, turn=[math.pi / 4 * (1 if int(round((x + y) / .032)) % 2 else -1) for x, y in P])
    for s in (-1, 1):  # bolts and slots
        with k.at(s * (W / 2 - .028), (D / 2 - .028) * s, .006):
            k.lathe(fillet([(.013, 0), (.012, .0022), (0, .0022)], .0006), STEEL, 6, sharp=20)
        k.box((s * (W / 2 - .03), -(D / 2 - .03) * s, .0062), (.03, .011, .0006), GAP, 0)
    k.touch((0, 0, 0), .35, .6)


@kind("cleanout", 5, F, "paving", far=False)
def cleanout(k):
    r = k.each([.055, .075, .10, .05, .09])
    b = [Mat("steel", "#8f7440", .4, wear=.4, dirt=.6), IRON, IRON, Mat("plastic", "#d9d5c8", .5, wear=.5, dirt=.8), STEEL][k.n]
    q = circle(1, 18)
    a = np.arange(18) / 18 * TAU
    w = (r + .05) * (1 + .12 * (vnoise(np.column_stack([np.cos(a), np.sin(a), 0 * a]), .6, k.n) - .5) * 2)
    k.prism(q[:, :2] * w[:, None], 0, .0022, CONC.but(tint=lin("#b5aea2")), .0005)
    rim(k, r + .002, r + .012, b, .0055, 30)
    k.lathe([(r + .003, .0025), (0, .0025)], GAP, 20)
    k.lathe(fillet([(0, .005), (r - .001, .005), (r, .0042), (r, 0)][::-1], .0005), b, 30)
    if k.n in (0, 3):
        k.prism([(-.012, -.012), (.012, -.012), (.012, .012), (-.012, .012)], .005, .0092, b, .001)
    elif k.n == 1:
        cast(k, "C.O.", "Oswald", .04, .002, b, 0, 0, .005)
    elif k.n == 2:
        cast(k, "S.V.", "BarlowCondensed-Bold", .06, .002, b, 0, 0, .005)
        rim(k, r * .8, r * .85, b, .0068, 30)
    else:
        cast(k, "GAS", "BarlowCondensed-Bold", .042, .002, b, 0, 0, .005)
        studs(k, [((r - .014) * math.cos(t), (r - .014) * math.sin(t)) for t in np.arange(16) / 16 * TAU], b, .005, .002, .005)
    k.touch((0, 0, 0), .1, .5)


@kind("tree_grate", 3, {"sidewalk_flat": 2}, "paving", scale=(1, 1), far=False)
def tree_grate(k):
    W = k.each([1.2, 1.2, .9])
    h = .0095
    m = IRON.but(tint=lin(k.each(["#3f3833", "#54453a", "#3a3b3c"])))
    k.prism(rrect(W - .02, W - .02, .01, 1), 0, .0015, Mat("soil", "#2a2019", .98, wear=0, dirt=0, cut=False), 0)
    ri = .2
    holes = [circle(ri, 28)[:, :2]]
    if k.n == 0:  # rays
        for ring, (q0, q1, n) in enumerate(((.25, .37, 20), (.41, .56, 32))):
            for i in range(n):
                a = (i + .5 * (ring % 2)) / n * TAU
                c, s = math.cos(a), math.sin(a)
                t = .0085 + .003 * ring
                holes.append([(q0 * c - t * s * .7, q0 * s + t * c * .7), (q0 * c + t * s * .7, q0 * s - t * c * .7), (q1 * c + t * s, q1 * s - t * c), (q1 * c - t * s, q1 * s + t * c)])
        for x in (-1, 1):
            for y in (-1, 1):
                for i in range(3):
                    p = (W / 2 - .06 - .05 * i)
                    L = .08 - .02 * i
                    holes.append([(x * p - .01 * x, y * (W / 2 - .05)), (x * p + .008 * x, y * (W / 2 - .05)), (x * p + .008 * x, y * (W / 2 - .05 - L)), (x * p - .01 * x, y * (W / 2 - .05 - L))])
    else:  # straight slots
        n = int(W / .045)
        for i in range(n):
            y = -W / 2 + W * (i + .5) / n
            x0 = math.sqrt(max(0, (ri + .035) ** 2 - y * y)) if abs(y) < ri + .035 else 0
            segs = [(-W / 2 + .05, -max(x0, .014)), (max(x0, .014), W / 2 - .05)]
            if abs(y) > W / 2 - .05:
                continue
            for a, b in segs:
                cuts = np.linspace(a, b, 3 if b - a > .35 else 2)
                for u, v in zip(cuts[:-1], cuts[1:]):
                    if v - u > .05:
                        holes.append([(u + .008, y - .0085), (v - .008, y - .0085), (v - .008, y + .0085), (u + .008, y + .0085)])
    half = W / 2
    k.prism(rrect(W, W, .012, 2), .0, h, m, .0012, holes=holes)
    k.box((0, half * .6, h + .0002), (.005, half * .74, .0004), GAP, 0), k.box((0, -half * .6, h + .0002), (.005, half * .74, .0004), GAP, 0)
    for i in range(9):
        k.decal(f"litter_{i % 4}", (k.u(-.5, .5) * W, k.u(-.5, .5) * W, h), (0, 0, 1), rot=k.u(0, 360), w=.06, nu=2, curl=.0015, flat=True, detail=True)


@kind("cellar_door", 3, {"sidewalk_flat": 2, "sidewalk_shop": 0}, "paving", scale=(1, 1), far=False, budget=8000)
def cellar_door(k):
    W, D = k.each([(1.3, 1.5), (1.2, 1.1), (1.5, 1.8)])
    m = [Mat("steel", "#8a8d8b", .5, wear=.3, dirt=.4), Mat("galv", "#8d908e", .5, wear=.4, dirt=.4), Mat("rust", "#5a463a", .85, .4, wear=.3, dirt=.5)][k.n]
    k.prism(rrect(W + .02, D + .02, .004, 1), 0, .001, GAP, 0)
    k.prism(rrect(W + .1, D + .1, .008, 1), 0, .005, m, .0012, holes=[rrect(W + .008, D + .008, .004, 1)])
    sd = k.seed % 99
    for s in (-1, 1):
        w = W / 2 - .003
        with k.warp(lambda P: P + np.column_stack([0 * P[:, 0], 0 * P[:, 0], (vnoise(P, .4, sd) - .5) * .003 * (P[:, 2] > .002)])):
            k.box((s * W / 4, 0, .0032), (w, D, .005), m.but(tint=m.tint * k.u(.88, 1.1)), .001, (4, 7, 1), inset=0, grain=1)
            a = .040
            P = [(s * W / 4 + (i - (int(w / a) - 1) / 2) * a, (j - (int(D / a) - 1) / 2) * a) for i in range(int(w / a)) for j in range(int(D / a))]
            studs(k, P, m, .0055, .0016, .015, .0045, turn=[math.pi / 4 * (1 if (q % int(D / a) + q // int(D / a)) % 2 else -1) for q in range(len(P))])
            for y in (-D * .36, D * .36):  # hinges
                k.box((s * (W / 2 - .012), y, .0062), (.07, .1, .0035), m, .001), k.tube([(s * (W / 2 + .003), y - .05, .006), (s * (W / 2 + .003), y + .05, .006)], .0035, m, 7)
            with k.at(s * .07, -D * .3, .0066):  # a recessed ring
                k.lathe([(.04, .0002), (0, .0002)], GAP, 18), k.tube(circle(.028, 16, .0013), .0015, STEEL, 5, closed=True, up=(0, 0, 1))
    k.touch((.3, -.4, 0), .4, .25), k.touch((-.35, .2, 0), .4, .25)


@kind("vault_lights", 3, {"sidewalk_flat": 1}, "paving", scale=(1, 1), far=False, budget=7000)
def vault_lights(k):
    """glass set in iron or concrete that once lit the basements below the pavement"""
    W, D = k.each([(1.2, .8), (.9, .9), (1.5, .6)])
    m = IRON if k.n == 0 else CONC.but(tint=lin("#8f897e"))
    k.prism(rrect(W, D, .006, 1), 0, .006, m, .0015)
    a = k.each([.062, .075, .066])
    nx, ny = int((W - .06) / a), int((D - .06) / a)
    n = 7 if k.n != 1 else 4
    far = []
    for i in range(nx):
        for j in range(ny):
            x, y = (i - (nx - 1) / 2) * a, (j - (ny - 1) / 2) * a
            q = k.r.random()
            c = lin("#5d5072") if q < .55 else lin("#869890") if q < .8 else lin("#4a4038") if q < .92 else None
            if k.lod:
                if c is not None and (i + j) % 2 == 0:
                    far.append((x, y))
                continue
            if c is None:  # filled with cement when it broke
                k.lathe([(0, .0066), (a * .36, .0062)][::-1], CONC, n, c=(x, y, 0), a0=45)
                continue
            k.lathe([(0, .0078), (a * .30, .0076), (a * .37, .006)][::-1], Mat("ceramic", c * k.u(.5, 1.1), .1, wear=0, dirt=.3, dust=.2, var=.1), n, c=(x, y, 0), a0=45, a1=405, sharp=60)
    if far:
        P, q = np.array(far), a * .42
        V = np.concatenate([np.column_stack([P + [sx * q, sy * q], np.full(len(P), .0066)]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        k.add(V, np.arange(len(P))[:, None] + np.arange(4)[None] * len(P), Mat("ceramic", "#4a3d52", .15, wear=0, dirt=.3), solid=False)
    k.touch((0, 0, 0), .5, .5)


@kind("trench_drain", 3, {"sidewalk_flat": 2, "driveway": 2, "loading_dock": 1}, "paving", scale=(1, 1), far=False)
def trench_drain(k):
    L, W = k.each([(1.5, .16), (2.0, .2), (.4, .4)])
    m = [Mat("galv", "#8d908e", .5, wear=.5, dirt=.8), IRON, IRON][k.n]
    k.prism(rrect(L, W, .003, 1), 0, .001, GAP, 0)
    holes = []
    if k.n == 2:
        holes = [[(x - .009, y0), (x + .009, y0), (x + .009, y1), (x - .009, y1)] for x in np.arange(-.15, .16, .03) for y0, y1 in ((-.16, -.01), (.01, .16))]
    else:
        n = int(L / .034)
        for i in range(n):
            x = -L / 2 + L * (i + .5) / n
            holes.append([(x - .008, -W / 2 + .03), (x + .008, -W / 2 + .03), (x + .008, W / 2 - .03), (x - .008, W / 2 - .03)])
    k.prism(rrect(L, W, .003, 1), .0, .008, m, .001, holes=holes)
    for s in (-1, 1):
        k.box((0, s * (W / 2 + .012), .0035), (L + .04, .018, .007), m, .001)
    for i in range(6):
        k.decal(f"litter_{i % 4}", (k.u(-.5, .5) * L, k.u(-.5, .5) * W, .008), (0, 0, 1), rot=k.u(0, 360), w=.055, nu=2, curl=.002, flat=True)


@kind("spray_marks", 5, {"sidewalk_flat": 5, "street_work": 3}, "paving", far=False)
def spray_marks(k):
    """painted by the utility locators before somebody digs"""
    k.decal(f"spray_{k.n}", (0, 0, 0), (0, 0, 1), (0, 1, 0), w=.8, flat=True, nu=6, nv=6, off=.0025, rough=.8, wear=.45, dirt=.3)
    if k.n < 3:
        k.decal(f"spray_{(k.n + 1) % 4}", (.35, -.62, 0), (0, 0, 1), (0, 1, 0), w=.55, rot=k.u(60, 110), flat=True, nu=5, nv=5, off=.0025, rough=.8, wear=.5, dirt=.3)


@kind("paving_stamp", 14, {"sidewalk_flat": 3}, "paving", far=False)
def paving_stamp(k):
    """rolled into the wet cement by whoever laid it; from look 9 on somebody was quicker than the cement"""
    k.decal(f"cstamp_{k.n}", (0, 0, 0), (0, 0, 1), (0, 1, 0), w=.34 if k.n < 9 else .42, rot=0 if k.n < 9 else k.u(-14, 14), flat=True, nu=6, nv=5, off=.002, rough=.95, wear=0, dirt=.2)
