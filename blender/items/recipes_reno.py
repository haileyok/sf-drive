"""The sixth set, first part, houses being worked on: saws on their stands, trestles, a bathtub at the kerb, old sashes, insulation, a small roller, a loader, steam cleaners, broken paving, turf on a pallet, painters, a drain machine, sacks.
recipes_corso.py has the rest of it: feasts, gardens, water, old stones."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, rrect, spline, vnoise, vnoise3
from itemparts import caster, crumple, wheel
from recipes_corner import BLACK, PINE, RUB, STEEL, YELLOW, ring, rope
from recipes_goods import words
from recipes_litter import rods
from recipes_shift import CORD, knob
from recipes_site import pallet_boards
from recipes_works import GALV, TYRE, lamp, road_wheel

PLY = Mat("plywood", "#c8a874", .85, wear=.3, dirt=.35)
BLADE = Mat("steel", "#aeb3b6", .25, wear=.3, dirt=.2)
DUST = Mat("soil", "#d2b384", .95, wear=0, dirt=0, cut=False)
CHALKY = Mat("concrete", "#a9a59b", .95, wear=.2, dirt=.4)


def heap(k, c, r, h, m, seed=0, flat=1.0, n=(22, 5)):
    """a low heap whose rim runs out on the ground"""
    def fn(u, v):
        q = r * v * (1 + .30 * (vnoise(np.column_stack([np.cos(u * TAU), np.sin(u * TAU), 0 * u]) * 1.3, .5, seed) - .5))
        x, y = q * np.cos(u * TAU), q * np.sin(u * TAU) * flat
        z = h * (1 - v ** 1.6) + (vnoise(np.column_stack([x, y, 0 * x]), r * .22, seed + 5) - .5) * h * .5 * (1 - v ** 3)
        return np.column_stack([c[0] + x, c[1] + y, c[2] + np.maximum(z, -.004)])
    k.grid(fn, *n, m, solid=True, closed_u=True)


def dusting(k, c, R, m, n=90, seed=0, big=.045, flat=.8):
    """what lies round a saw: small ragged patches, dense in the middle and single ones outside, no edge anywhere"""
    g = np.random.default_rng(seed + 900)
    V, F = [], []
    for i in range(n if not k.lod else n // 5):
        r, a = R * g.uniform(0, 1) ** .8, g.uniform(0, TAU)
        s = big * g.uniform(.25, 1) * (1.25 - .8 * r / R) * (1.6 if k.lod else 1)
        m_ = 7
        t = np.sort(g.uniform(0, TAU, m_))
        q = s * g.uniform(.45, 1.15, m_)
        o = np.array([c[0] + r * math.cos(a), c[1] + r * flat * math.sin(a)])
        b = len(V)
        V += [(o[0] + e * math.cos(f), o[1] + e * math.sin(f), .0006) for e, f in zip(q, t)] + [(o[0], o[1], .0010 + .10 * s * (1 - r / R) + .0005 * (i % 5))]
        F += [[b + j, b + (j + 1) % m_, b + m_] for j in range(m_)]
    k.add(np.array(V), F, m, sharp=180, solid=False)


def blade_(k, c, r, axis="x", guard=None):
    with k.at(*c, ry=90 if axis == "x" else 0, rx=90 if axis == "y" else 0):
        k.lathe([(0, -.0015), (r, -.0012), (r, .0012), (0, .0015)], BLADE, 36, sharp=30), k.lathe([(0, -.012), (.022, -.012), (.022, .012), (0, .012)], BLACK, 12)
        if guard:
            k.lathe(fillet([(r * .3, -.028), (r * 1.08, -.028), (r * 1.08, .028), (r * .3, .028)], .008), guard, 24, a0=-8 if axis == "x" else 0, a1=188 if axis == "x" else 180)


def folding_legs(k, x, w, d, z, m=GALV):
    """a pair of legs that spread, under a stand of height z"""
    for s in (-1, 1):
        k.tube([(x, s * d * .32, z), (x + w * .2, s * d * .60, .012)], .013, m, 8), k.lathe([(0, 0), (.020, 0), (.018, .03), (0, .03)], RUB, 8, c=(x + w * .2, s * d * .60, 0))
    k.tube([(x + w * .1, -d * .46, z * .5), (x + w * .1, d * .46, z * .5)], .010, m, 7)


# ------------------------------------------------------------------ tools
@kind("miter_saw", 4, {}, "work", scale=(1, 1), budget=9000)
def miter_saw(k):
    """saws set up before a house: a mitre saw on its folding stand, a table saw, a wet saw for tiles, a folding bench with a circular saw; offcuts and dust under them. The worker stands at -y"""
    n = k.n
    c = Mat("plastic", k.each(["#d8a81e", "#1f6a72", "#c8541c", "#a8261e"]), .5, wear=.4, dirt=.4)
    g = np.random.default_rng(n + 5)
    if n == 0:
        k.tube([(-.95, 0, .80), (.95, 0, .80)], .026, GALV, 10), k.tube([(-.50, .16, .80), (.50, .16, .80)], .012, GALV, 7)
        for s in (-1, 1):
            folding_legs(k, s * .42, s * .7, .62, .80)
            k.box((s * .86, 0, .86), (.05, .26, .05), GALV, .004), k.tube([(s * .86, -.13, .895), (s * .86, .13, .895)], .014, BLACK, 9)
        k.lathe(fillet([(0, .82), (.19, .82), (.19, .875), (0, .878)], .008), STEEL, 30), k.box((0, .06, .925), (.62, .022, .09), STEEL, .004), k.box((0, .02, .85), (.60, .22, .045), STEEL, .006)
        k.beam((0, .10, .88), (0, .27, 1.16), .07, .05, c, (1, 0, 0), .008), k.beam((0, .27, 1.16), (0, -.05, 1.22), .07, .06, c, (0, 0, 1), .008)
        blade_(k, (0, 0, 1.10), .127, "x")
        with k.at(0, 0, 1.10, ry=90):
            k.lathe(fillet([(.03, -.030), (.140, -.030), (.140, .030), (.03, .030)], .008), c, 26, a0=70, a1=290)
        with k.at(.03, 0, 1.13, ry=90):
            k.lathe(fillet([(0, 0), (.055, 0), (.055, .16), (.045, .18), (0, .18)], .008), BLACK, 18)
        k.tube(spline([(0, -.06, 1.21), (0, -.16, 1.26), (0, -.20, 1.19), (0, -.11, 1.12)], 5), .015, BLACK, 8)
        k.box((-.30, -.02, .905), (1.35, .14, .038), PINE, .003, grain=0)
    elif n == 1:
        k.box((0, 0, .72), (.70, .56, .30), c, .012, taper=.94), k.box((0, 0, .885), (.76, .62, .03), STEEL, .004), k.box((.52, 0, .885), (.26, .62, .025), STEEL, .004)
        blade_(k, (.0, .02, .895), .100, "x"), k.box((.14, 0, .93), (.045, .64, .05), Mat("paint", "#c4c7c8", .35, wear=.3, dirt=.3), .003)
        k.beam((0, .16, .90), (0, .13, 1.03), .04, .008, BLACK, (1, 0, 0), .002), k.box((0, .05, 1.02), (.022, .24, .05), Mat("plastic", "#c8d0d2", .2, wear=.1, dirt=.4), .004)
        for x in (-.28, .28):
            for y in (-.24, .24):
                k.tube([(x, y, .60), (x * 1.35, y * 1.15, .02)], .015, GALV, 8)
        for y in (-.27, .27):
            k.tube([(-.36, y, .22), (.36, y, .22)], .010, GALV, 6)
        for y in (-.30, .30):
            road_wheel(k, (.40, y, .10), .10, .035, "#2b2d2f", nuts=0)
        k.box((-.20, -.10, .915), (.10, 1.50, .024), PLY, .002, grain=1), k.box((-.30, -.285, .74), (.05, .02, .07), Mat("plastic", "#c81e1a", .4, wear=.2, dirt=.2), .006)
        with k.at(-.02, -.281, .67):
            words(k, "HOLT 254", "ArchivoBlack", .045, "#e8e6de", 0, 0, 0, .3)
    elif n == 2:
        for s in (-1, 1):
            folding_legs(k, s * .30, s * .5, .60, .64)
        q = rrect(.92, .58, .04, 4)
        k.loft([np.column_stack([q * a, np.full(len(q), z)]) for a, z in ((.94, .64), (1, .80), (.985, .80), (.93, .67))], Mat("plastic", "#23282b", .5, wear=.2, dirt=.7), (True, True))
        k.box((0, 0, .70), (.84, .50, .004), Mat("ceramic", "#8d8a80", .06, wear=0, dirt=.2), 0), k.box((-.10, 0, .80), (.52, .44, .02), STEEL, .003)
        k.beam((.36, .24, .66), (.36, .24, 1.12), .06, .05, c, (0, 1, 0), .006), k.beam((.40, .24, 1.12), (-.42, .24, 1.12), .055, .055, c, (0, 0, 1), .006)
        with k.at(-.10, .14, 1.02):
            k.box((0, .10, .05), (.16, .15, .13), c, .02)
        blade_(k, (-.10, .02, .93), .125, "y")
        with k.at(-.10, .02, .93, rx=90):
            k.lathe(fillet([(.03, -.025), (.135, -.025), (.135, .025), (.03, .025)], .008), c, 22, a0=0, a1=180)
        k.box((-.10, -.10, .817), (.30, .30, .010), Mat("ceramic", "#d8d2c4", .15, wear=.1, dirt=.2), .002)
        for i in range(9):
            k.box((-.72 + g.uniform(-.006, .006), .05 + g.uniform(-.006, .006), .006 + i * .0105), (.30, .30, .010), Mat("ceramic", ["#d8d2c4", "#cfc8b8"][i % 2], .15, wear=.1, dirt=.25), .001)
        for i in range(5):
            with k.at(-.38 + .10 * i, -.44 + g.uniform(-.06, .06), .006, rz=g.uniform(0, 90)):
                k.box((0, 0, 0), (g.uniform(.05, .13), .15, .010), Mat("ceramic", "#d8d2c4", .2, wear=.1, dirt=.4), .001)
        k.tube(spline([(.36, .28, .75), (.55, .34, .30), (.70, .30, .02), (1.0, .10, .01), (1.25, .35, .01)], 6), .008, CORD, 6)
        dusting(k, (.05, -.05), .75, Mat("soil", "#b9b3a6", .8, wear=0, dirt=0, cut=False), 150, 3)
    else:
        k.box((0, -.13, .79), (.62, .17, .045), PLY, .003), k.box((0, .12, .79), (.62, .20, .045), PLY, .003)
        for s in (-1, 1):
            for t in (-1, 1):
                k.beam((s * .27, t * .10, .76), (s * .30, t * .30, .02), .05, .025, c, (1, 0, 0), .003)
            k.beam((s * .29, -.26, .14), (s * .29, .26, .14), .04, .02, c, (1, 0, 0), .003), k.tube([(s * .20, -.22, .765), (s * .20, -.30, .765)], .010, STEEL, 7), knob(k, (s * .20, -.31, .755), .022)
        k.box((.15, 0, .825), (1.65, .235, .022), PINE, .003, grain=0)
        with k.at(-.12, 0, .84, rz=12):
            k.box((0, 0, .004), (.27, .15, .005), STEEL, .001), blade_(k, (0, -.02, .03), .082, "y")
            with k.at(0, -.03, .05, rx=90):
                k.lathe(fillet([(.02, -.02), (.092, -.02), (.092, .02), (.02, .02)], .006), c, 22, a0=0, a1=180)
            k.box((0, .055, .07), (.12, .11, .10), c, .02), k.tube(spline([(-.09, .03, .10), (-.05, .03, .17), (.06, .03, .165), (.10, .03, .09)], 5), .016, BLACK, 8)
        k.tube(spline([(-.22, .06, .92), (-.45, .20, .70), (-.50, .40, .02), (-.90, .50, .01), (-1.1, .20, .01)], 6), .005, CORD, 5)
    for i in range(12 if n != 2 else 0):                                                   # offcuts and dust
        a, r = g.uniform(0, TAU), g.uniform(.25, .75)
        with k.at(r * math.cos(a), r * .7 * math.sin(a), .019, rz=g.uniform(0, 180)):
            k.box((0, 0, 0), (g.uniform(.04, .28), .09 if i % 3 else .04, .038), PINE.but(tint=PINE.tint * g.uniform(.85, 1.2)), .002, grain=0)
    if n != 2:
        heap(k, (.05, .08, 0), .17, .022, DUST, n + 4, .75, (18, 4)), dusting(k, (.05, .08), .70, DUST, 210, n)


@kind("sawhorses", 4, {}, "work", scale=(1, 1), budget=7000)
def sawhorses(k):
    """two trestles with what is being done on them: a door with fresh paint, boards primed in a row, a worktop, a second door stripped down to its wood"""
    n = k.n
    g = np.random.default_rng(n + 2)
    wood = [PINE, Mat("plastic", "#d8a01e", .5, wear=.4, dirt=.5), PINE.but(tint=PINE.tint * .8), Mat("steel", "#3f5a78", .4, wear=.5, dirt=.5)][n]
    for s in (-1, 1):
        with k.at(s * .62, 0, 0, rz=s * g.uniform(-6, 6)):
            k.box((0, 0, .735), (.045, .95, .09), wood, .004, grain=1)
            for y in (-.38, .38):
                for t in (-1, 1):
                    k.beam((t * .02, y, .74), (t * .20, y * 1.12, .006), .075, .028, wood, (0, 1, 0), .003)
                k.beam((-.10, y * 1.05, .36), (.10, y * 1.05, .36), .06, .016, wood, (0, 1, 0), .002)
            for i in range(4):                                                           # paint of other jobs
                k.box((0, g.uniform(-.4, .4), .7815), (.046, g.uniform(.02, .07), .001), Mat("paint", ["#dcd8cc", "#5a7a8a", "#a84a2a", "#e6c46a"][i], .5, wear=.4, dirt=.2), 0)
    z = .78
    if n in (0, 3):                                                                        # a door on its back, four panels
        m = Mat("wood_paint", "#2f5a6a", .25, wear=0, dirt=.08) if n == 0 else Mat("wood", "#a8743e", .85, wear=.4, dirt=.35)
        W, L, T = .81, 2.03, .036
        for y in (-W / 2 + .057, W / 2 - .057, 0):
            k.box((0, y, z + T / 2), (L, .114, T), m, .003, grain=0)
        for x, w in ((-L / 2 + .06, .12), (-.10, .20), (L / 2 - .11, .22)):
            k.box((x, 0, z + T / 2), (w, W, T - .0006), m, .003, grain=1)
        k.box((0, 0, z + T / 2), (L - .02, W - .02, .012), m, 0, grain=0)
        for x0, x1 in ((-.915, -.20), (0, .785)):
            for t in (-1, 1):
                k.box(((x0 + x1) / 2, t * .20, z + T / 2 + .006), (x1 - x0 - .07, .21, .016), m, .007, grain=0)
        k.lathe([(.027, z + T), (.027, z + T + .0008), (0, z + T + .0004)][::-1], Mat("plastic", "#14110f", .9, wear=0, dirt=0), 14, c=(.05, -.345, 0))
        if n == 3:                                                                         # patches of the old paint
            for i in range(16):
                with k.at(g.uniform(-.9, .9), g.choice([-.345, 0, .345]) + g.uniform(-.03, .03), z + T, rz=g.uniform(-9, 9)):
                    k.prism(np.column_stack([np.cos(np.arange(9) / 9 * TAU) * .09 * g.uniform(.5, 1.2, 9), np.sin(np.arange(9) / 9 * TAU) * .022 * g.uniform(.5, 1.2, 9)]), -.0002, .0005, Mat("wood_paint", "#c9c0a4", .6, wear=.5, dirt=.3))
    elif n == 1:
        for i in range(7):
            k.box((g.uniform(-.05, .05), -.36 + i * .12, z + .010), (2.44, .089, .019), Mat("wood_paint", "#e6e3da", .55, wear=.05, dirt=.1), .002, grain=0)
        for i in range(3):
            k.box((.9 + .02 * i, -.36 + i * .12, z + .0205), (.60 - .1 * i, .080, .0006), Mat("wood_paint", "#c8d2d0", .15, wear=0, dirt=0), 0)
    else:
        k.box((0, 0, z + .019), (2.3, .62, .038), Mat("wood_finish", "#8a5a30", .35, wear=.1, dirt=.15), .004, grain=0)
        q = rrect(.52, .40, .04, 4)
        k.box((.35, 0, z + .0386), (.52, .40, .0006), Mat("paper", "#d8d0ba", .9, wear=0, dirt=.2), 0), k.loft([np.column_stack([q + [.35, 0], np.full(len(q), zz)]) for zz in (z + .0388, z + .0396)], Mat("plastic", "#2a2a2a", .9, wear=0, dirt=0))
        for x in (-.9, -.2):
            k.box((x, -.31, z + .02), (.04, .03, .16), BLACK, .004), k.box((x, -.28, z + .10), (.04, .10, .02), BLACK, .004), k.tube([(x, -.25, z + .10), (x, -.25, z - .16)], .008, STEEL, 7)
    # tin, tray, brush
    k.lathe(fillet([(0, 0), (.083, 0), (.083, .19), (.078, .19), (.076, .13), (0, .13)], .003), Mat("steel", "#aeb2b4", .35, wear=.2, dirt=.4), 24, c=(-.15, -.48, 0)), k.lathe([(0, .135), (.076, .135)][::-1], Mat("paint", k.each(["#2f5a6a", "#e6e3da", "#8a5a30", "#a86a2a"]), .15, wear=0, dirt=0), 20, c=(-.15, -.48, 0))
    k.tube(spline([(-.233, -.48, .185), (-.20, -.53, .27), (-.10, -.53, .27), (-.067, -.48, .185)], 6), .002, STEEL, 5)
    if n < 2:
        zt = z + (.037 if n == 0 else .021)
        with k.at(-.75 if n == 0 else -.5, -.12, zt, rz=25):
            k.tube([(0, -.11, .018), (0, .11, .018)], .021, Mat("fleece", "#2f5a6a" if n == 0 else "#e6e3da", .9, wear=0, dirt=0), 14), k.tube(spline([(0, .115, .018), (0, .15, .02), (.08, .15, .03), (.10, .02, .04), (.24, .02, .05)], 5), .0035, STEEL, 6), k.tube([(.20, .02, .046), (.33, .02, .056)], .014, YELLOW, 9)


# ------------------------------------------------------------------ what came out of the house
@kind("old_tub", 4, {"kerb_bulk": .8, "alley": .4}, "bulk", scale=(1, 1), budget=8000)
def old_tub(k):
    """a bathroom at the kerb: a tub on claw feet, a tub of the fifties with its apron, a washbasin on its foot and one that lies, a kitchen sink of iron with its board"""
    n = k.n
    en = Mat("ceramic", k.each(["#e6e4da", "#8fae98", "#e8e4da", "#e8e6dc"]), .18, wear=.12, dirt=.16, var=.02)
    out = [Mat("paint", "#3a4a44", .6, wear=.55, dirt=.6), en, en, Mat("rust", "#6a5a4c", .8, wear=.4, dirt=.6)][n]

    def basin(L, W, H, z0, wall, r, deep, lip=.03, m=en, o=out, foot=.0, sq=.86):
        def ring_(a, b, z, e=0.0):
            q = rrect(L * a, W * b, min(r, L * a / 2.01, W * b / 2.01), 7)
            return np.column_stack([q[:, 0] + e, q[:, 1], np.full(len(q), z)])
        k.loft([ring_(.55, .55, z0), ring_(sq, sq, z0 + H * .10), ring_(.95, .95, z0 + H * .55), ring_(.965, .955, z0 + H - .02)], o, (True, False))
        k.loft([ring_(.965, .955, z0 + H - .02), ring_(1.0, 1.0, z0 + H - .010), ring_(1.0, 1.0, z0 + H), ring_(1 - 2 * lip / L, 1 - 2 * lip / W, z0 + H + .004), ring_(1 - 2 * (lip + wall) / L, 1 - 2 * (lip + wall) / W, z0 + H - .02),
                ring_(.84, .80, z0 + H * .5), ring_(.76, .68, z0 + H - deep + .05), ring_(.62, .5, z0 + H - deep)], m, (False, True), sharp=80)
    if n == 0:
        basin(1.52, .76, .46, .14, .02, .36, .43, .035)
        for sx in (-1, 1):
            for sy in (-1, 1):
                k.tube(spline([(sx * .46, sy * .20, .24), (sx * .54, sy * .27, .17), (sx * .52, sy * .29, .07), (sx * .56, sy * .31, .025)], 5), [.03, .032, .030, .024, .020, .018, .02, .024, .026, .026, .026, .028, .03, .03, .03, .03][:16], STEEL.but(tint=lin("#5c5348")), 9)
        crumple(k, (.3, .05, .245), .10, "#cfc3ab")
    elif n == 1:
        q = rrect(1.52, .76, .03, 3)
        k.loft([np.column_stack([q, np.full(len(q), z)]) for z in (0, .388)], en, (False, False)), basin(1.52, .76, .40, .0, .05, .10, .34, .05, o=en, sq=.95)
        k.box((0, -.385, .19), (1.30, .012, .26), en, .005)
        for i, (x, y) in enumerate(((.1, .0), (.45, .05), (-.3, -.04))):                   # tiles that were knocked off lie in it
            for j in range(9):
                with k.at(x + k.u(-.16, .16), y + k.u(-.12, .12), .10 + .010 * j, rx=k.u(-20, 20), ry=k.u(-20, 20), rz=k.u(0, 90)):
                    k.box((0, 0, 0), (.108, .108, .007), Mat("ceramic", ["#d8b8a8", "#8fae98", "#e2ded2"][(i + j) % 3], .2, wear=.2, dirt=.5), .001)
    elif n == 2:
        def sink():
            q0 = lambda a, b: rrect(a, b, min(a, b) * .30, 5)  # noqa: E731
            k.loft([np.column_stack([q0(a, b), np.full(len(q0(a, b)), z)]) for a, b, z in ((.24, .22, .60), (.40, .34, .68), (.58, .47, .80), (.60, .49, .82), (.60, .49, .835), (.52, .40, .84), (.46, .33, .80), (.36, .25, .72), (.10, .09, .69))], en, (True, True), sharp=80)
            k.box((0, .215, .865), (.56, .055, .06), en, .012)
            for x in (-.10, 0, .10):
                k.lathe([(0, .835), (.016, .835), (.012, .87), (.024, .885), (0, .895)], STEEL, 9, c=(x, .16, 0))
        with k.at(-.35, 0, 0, rz=8):
            sink(), k.loft([np.column_stack([rrect(a, b, .05, 4), np.full(len(rrect(a, b, .05, 4)), z)]) for a, b, z in ((.28, .24, 0), (.27, .23, .04), (.16, .15, .12), (.15, .14, .50), (.20, .19, .62))], en)
        with k.at(.42, -.02, .245, rx=-90, rz=0):
            with k.at(0, 0, -.60):
                sink()
        k.tube(spline([(.05, -.32, .02), (.16, -.40, .02), (.20, -.30, .02), (.10, -.20, .02)], 5), .017, Mat("steel", "#b9bcbd", .25, wear=.4, dirt=.5), 9)
    else:
        with k.at(0, 0, .0):
            k.box((0, .02, .30), (.74, .52, .60), Mat("wood_paint", "#c4c6ae", .6, wear=.4, dirt=.3), .006), k.box((-.185, -.244, .30), (.355, .018, .52), Mat("wood_paint", "#c4c6ae", .6, wear=.4, dirt=.3), .005), k.box((.185, -.250, .30), (.355, .018, .52), Mat("wood_paint", "#c4c6ae", .6, wear=.4, dirt=.3), .005)
            knob(k, (-.04, -.262, .36), .014, STEEL), knob(k, (.05, -.268, .36), .014, STEEL)
        with k.at(-.25, .0, .60):
            basin(.56, .54, .20, .0, .012, .06, .185, .02, sq=.97)
        for i in range(9):
            k.box((.12 + i * .062, 0, .795 - i * .0012), (.052, .50, .012), en, .004)
        k.box((.37, 0, .775), (.56, .54, .028), en, .008), k.box((.10, .255, .87), (1.14, .03, .16), en, .010)
        for s in (-1, 1):
            k.lathe(fillet([(0, 0), (.022, 0), (.022, .012), (.012, .02), (.012, .05), (0, .05)], .003), STEEL, 10, c=(-.25 + s * .10, .22, .87))
        k.tube(spline([(-.25, .24, .90), (-.25, .16, .97), (-.25, .06, .95), (-.25, .05, .90)], 5), .011, STEEL, 9)


@kind("window_frames", 3, {}, "bulk", scale=(1, 1), budget=8000, back=True)
def window_frames(k):
    """windows leaning on a wall (at +y): old sashes with flaking paint, a rack with panes of glass on its two sides, new frames in film"""
    n = k.n
    g = np.random.default_rng(n + 1)
    glass = Mat("ceramic", "#2a3232", .04, wear=0, dirt=0, var=0, dust=0)

    def sash(W, H, m, nx, ny, T=.040, r=.05, pane=True):
        for x in (-1, 1):
            k.box((x * (W - r) / 2, 0, H / 2), (r, T, H), m, .002, grain=2)
        k.box((0, 0, r * .6), (W - 2 * r, T, r * 1.2), m, .002, grain=0), k.box((0, 0, H - r / 2), (W - 2 * r, T, r), m, .002, grain=0)
        for i in range(1, nx):
            k.box((-W / 2 + r + (W - 2 * r) * i / nx, 0, H / 2), (.022, T * .8, H - 2 * r), m, .002, grain=2)
        for i in range(1, ny):
            k.box((0, 0, r * 1.2 + (H - 2.2 * r) * i / ny), (W - 2 * r, T * .78, .022), m, .002, grain=0)
        if pane:
            k.box((0, .004, H / 2), (W - 2 * r + .01, .004, H - 2 * r + .02), glass, 0)
    if n == 0:
        for i, (x, W, H, c, nx, ny) in enumerate(((-.62, .82, .92, "#d8d4c6", 1, 1), (-.52, .80, 1.05, "#b9c4bc", 2, 2), (.02, .70, 1.36, "#dcd8cc", 3, 3), (.42, .86, .90, "#d2cdbc", 1, 1), (.50, .84, .96, "#8a5a3a", 2, 1), (.60, .60, 1.10, "#cfcabb", 1, 2))):
            with k.at(x, .16 - .052 * i - (0 if i % 2 else .01), 0, rx=-11 - 1.4 * i, rz=g.uniform(-3, 3)):
                sash(W, H, Mat("wood_paint", c, .7, wear=.75, dirt=.6), nx, ny, pane=i != 2)
        for i in range(12):                                                                # flakes and putty
            with k.at(g.uniform(-.8, .8), g.uniform(-.34, -.16), .002, rz=g.uniform(0, 180)):
                k.box((0, 0, 0), (g.uniform(.015, .06), .012, .002), Mat("wood_paint", "#d8d4c6", .8, wear=.2, dirt=.4), 0)
    elif n == 1:
        for x in (-.70, .70):
            k.beam((x, -.36, .16), (x, -.02, 1.75), .05, .04, GALV, (1, 0, 0), .003), k.beam((x, .36, .16), (x, .02, 1.75), .05, .04, GALV, (1, 0, 0), .003), k.box((x, 0, .16), (.05, .80, .05), GALV, .003)
            for y in (-.33, .33):
                caster(k, x, y, .13, .055)
        for z in (.62, 1.15, 1.72):
            for s in (-1, 1):
                y = s * (.36 - (z - .16) / 1.59 * .34)
                k.box((0, y, z), (1.44, .035, .035), GALV, .003)
        k.box((0, 0, .17), (1.44, .035, .05), GALV, .003)
        for s in (-1, 1):
            k.box((0, s * .37, .20), (1.44, .07, .03), RUB, .003)
            for i in range(4 if s < 0 else 2):
                with k.at(g.uniform(-.10, .10), s * (.385 + i * .010), .215, rx=s * 12.1):
                    W, H = (1.25, 1.45, 1.05, .9)[i], (1.35, 1.15, .95, .70)[i]
                    k.box((0, 0, H / 2), (W, .006, H), Mat("ceramic", ["#33443f", "#2c3c38", "#384a45", "#30413c"][i], .03, wear=0, dirt=0, var=0, dust=0), 0)
                    for e in (-1, 1):
                        k.box((e * W / 2, 0, H / 2), (.004, .0066, H), Mat("ceramic", "#3f8a78", .1, wear=0, dirt=0), 0)
                    k.box((0, 0, H), (W, .0066, .004), Mat("ceramic", "#3f8a78", .1, wear=0, dirt=0), 0)
                    if i == 3 or s > 0 and i == 1:
                        k.box((W * .3, s * .0045, H * .7), (.10, .001, .06), Mat("paper", "#e8e4d8", .7, wear=0, dirt=.1), 0)
        for z in (.7, 1.2):
            k.box((0, -.40 + (z - .2) * .21, z), (1.52, .012, .04), Mat("canvas", "#d8a01e", .9, wear=0, dirt=.3), .002)
    else:
        for i, (x, W, H) in enumerate(((-.45, .92, 1.52), (.50, .92, 1.52), (-.02, 1.20, 1.0), (.30, .62, .92))):
            with k.at(x, .14 - .075 * i, 0, rx=-9 - 2 * i):
                m = Mat("paint", ["#e8e8e4", "#e8e8e4", "#3a3d40", "#3a3d40"][i], .35, wear=.02, dirt=.1)
                sash(W, H, m, 1, 1 if i > 1 else 2, .06, .06)
                for x_ in (-1, 1):                                                         # corners of card, a sticker
                    for z_ in (.05, H - .05):
                        k.box((x_ * (W / 2 - .05), -.004, z_), (.14, .078, .13), Mat("cardboard", "#b18a5c", .95, wear=.1, dirt=.2), .002)
                k.box((.05, -.0005, H * .5), (.18, .010, .13), Mat("paper", "#eeeade", .7, wear=0, dirt=.05), 0)
                words(k, "HALYARD", "ArchivoBlack", .026, "#1f5a8a", .05, -.006, H * .5 + .025, .15), words(k, "36 x 60  LOW-E", "ArchivoBlack", .012, "#22262a", .05, -.006, H * .5 - .025, .15)


@kind("insulation_rolls", 3, {}, "site", scale=(1, 1), budget=8000)
def insulation_rolls(k):
    """glass wool in rolls: standing in their sacks, lying in a stack, one opened and run out over the ground"""
    n = k.n
    wool = Mat("fleece", k.each(["#d88a94", "#d8bc62", "#d88a94"]), .98, wear=0, dirt=.12, var=.10)
    print_ = k.each(["#a8262a", "#2f4a8a", "#a8262a"])

    def roll(R, L, film=True, seed=0):
        a = np.linspace(0, TAU, 22, endpoint=False)
        rings = []
        for t in np.linspace(0, 1, 9):
            r = R * (.94 + .06 * math.sin(t * math.pi) ** .4) * (1 + .05 * (vnoise(np.column_stack([np.cos(a), np.sin(a), a * 0 + t * 3]), .6, seed) - .5))
            rings.append(np.column_stack([r * np.cos(a), r * np.sin(a), np.full(len(a), t * L)]))
        k.loft(rings, Mat("film", "#e6e2dc", .25, wear=0, dirt=.2, cut=False) if film else wool, (False, False), sharp=80)
        for z, s in ((.004, -1), (L - .004, 1)):                                           # the ends: the wool in its turns
            for i in range(5):
                r0, r1 = R * .93 * i / 5, R * .93 * (i + 1) / 5 - .006
                k.lathe([(r0, z - s * .02), (r0 + .01, z + s * .006), (r1 - .01, z + s * .006), (r1, z - s * .02)][::s], wool.but(tint=wool.tint * (1 if i % 2 else .82)), 20)
        if film:
            k.lathe([(R * .985, L * .27), (R * 1.03, L * .272), (R * 1.03, L * .328), (R * .985, L * .33)], Mat("paint", print_, .4, wear=0, dirt=.1), 22)
            with k.warp(lambda V: np.column_stack([(R * 1.012 - V[:, 1] * 1.0) * np.sin(V[:, 0] / R), -(R * 1.012 - V[:, 1]) * np.cos(V[:, 0] / R), V[:, 2]])):
                for q in (-1.0, 1.0):
                    words(k, "THERMA WOOL", "ArchivoBlack", .10, print_, q * R * 1.5, 0, L * .62, R * 2.0, deep=.001), words(k, "R-19   16 in", "ArchivoBlack", .045, "#22262a", q * R * 1.5, 0, L * .44, R * 1.3, deep=.001)
    if n == 0:
        for i, (x, y, rz) in enumerate(((-.52, .05, 20), (.03, .12, 140), (.55, -.02, 250), (-.20, -.45, 80))):
            with k.at(x, y, 0, rz=rz):
                roll(.255, 1.18 if i < 3 else .60, True, i)
        with k.at(-.02, .10, 1.44, ry=90, rz=8):
            with k.at(0, 0, -.55):
                roll(.25, 1.1, True, 8)
    elif n == 1:
        for i, (x, z) in enumerate(((-.54, .25), (0, .25), (.54, .25), (-.27, .69), (.27, .69), (0, 1.13))):
            with k.at(x, .6, z, rx=90, rz=0):
                with k.at(0, 0, .02 * (i % 3), rz=90 + 40 * i):
                    roll(.25, 1.2, True, i)
        for s in (-1, 1):
            k.box((s * .95, 0, .05), (.10, 1.0, .10), PINE, .004, grain=1)
    else:
        with k.at(-.75, .28, .26, rx=90, rz=0):
            roll(.25, .58, False, 4)
        k.grid(lambda u, v: np.column_stack([-.75 + 2.3 * u, (v - .5) * .58, .05 + .035 * np.sin(v * math.pi) ** .3 + .02 * (vnoise(np.column_stack([u * 2.3, v * .58, 0 * u]), .10, 3) - .5) + .03 * np.sin(u * 9)]), 40, 8, wool, solid=True)
        for y in (-1, 1):
            k.grid(lambda u, v, y=y: np.column_stack([-.75 + 2.3 * u, y * (.29 + .006 * np.sin(u * 60)), (.05 + .03 * np.sin(u * 9)) * v]), 40, 2, wool.but(tint=wool.tint * .85), solid=True)
        k.box((1.45, 0, .05), (.20, .56, .10), wool.but(tint=wool.tint * .9), .03)
        with k.at(.55, .62, 0, rz=30):
            roll(.25, 1.18, True, 9)
        k.beam((.4, -.42, .012), (1.0, -.52, .012), .10, .018, PLY, (0, 0, 1), .002)


# ------------------------------------------------------------------ machines
@kind("road_roller", 2, {}, "roadwork", scale=(1, 1), budget=15000, coarse=2600)
def road_roller(k):
    """a roller for small jobs of asphalt: two drums, a seat between them, a bar over the head. 2.4 m long along x, its nose at -x"""
    n = k.n
    c = Mat("paint", k.each(["#d8921a", "#c8b432"]), .4, wear=.4, dirt=.6, fade=.2)
    dk = Mat("paint", "#2a2c2e", .5, wear=.4, dirt=.6)
    drum = Mat("steel", "#8f9294", .35, wear=.5, dirt=.65)
    R, W = .33, .92
    for x in (-.80, .80):
        with k.at(x, W / 2, R, rx=90):
            k.lathe(fillet([(R * .55, .03), (R * .92, .02), (R, .03), (R, W - .03), (R * .92, W - .02), (R * .55, W - .03)], .008), drum, 40), k.lathe([(0, .06), (R * .6, .05)][::-1], dk, 28), k.lathe([(0, W - .06), (R * .6, W - .05)], dk, 28)
        for s in (-1, 1):
            k.beam((x, s * (W / 2 + .03), R), (x * .62, s * (W / 2 + .03), .66), .15, .035, c, (0, 1, 0), .006)
            with k.at(x, s * (W / 2 + .03), R, rx=90 * s):
                k.lathe(fillet([(0, -.03), (.085, -.03), (.085, .03), (0, .03)], .005), dk, 18)
        k.box((x + (.30 if x < 0 else -.30) * .2, 0, 2 * R + .045), (.05, W * .96, .05), dk, .004)
        for i in range(2):                                                                 # scraper
            k.box((x + (i - .5) * .5, 0, R * 1.72), (.02, W * .97, .05), RUB, .002)
    k.box((-.80, 0, .80), (.62, .86, .24), c, .04), k.box((-1.09, 0, .82), (.06, .60, .15), dk, .01), k.box((.80, 0, .82), (.66, .86, .28), c, .04)       # hoods over the drums: water in front, engine behind
    for i in range(6):
        k.box((1.136, 0, .74 + i * .032), (.008, .62, .016), dk, .002)
    k.box((0, 0, .48), (1.0, .74, .18), dk, .01), k.box((-.12, 0, .59), (.62, .90, .025), Mat("steel", "#5c6062", .6, wear=.5, dirt=.6), .003)
    k.pillow((.32, 0, .98), (.42, .48, .10), Mat("leather", "#1b1c1d", .55, wear=.1, dirt=.4), .04, (5, 5, 1), puff=.01)
    with k.at(.52, 0, 1.22, ry=-8):
        k.pillow((0, 0, 0), (.09, .46, .42), Mat("leather", "#1b1c1d", .55, wear=.1, dirt=.4), .035, (1, 5, 5), puff=.01)
    k.box((.32, 0, .84), (.36, .42, .20), dk, .01)
    k.beam((-.42, 0, .60), (-.30, 0, 1.08), .10, .08, dk, (0, 1, 0), .01), k.box((-.36, 0, 1.12), (.22, .46, .07), c, .015)
    with k.at(-.24, 0, 1.24, ry=-32):
        ring(k, (0, 0, 0), .17, .014, BLACK, 26), k.tube([(-.17, 0, 0), (.17, 0, 0)], .009, BLACK, 6), k.tube([(0, 0, 0), (0, 0, -.14)], .016, BLACK, 8)
    for s in (-1, 1):
        k.tube(fillet([(.62, s * .42, .60), (.62, s * .42, 2.28), (.62, 0, 2.36)], .09), .028, dk, 9)
        k.tube(fillet([(.05, s * .45, .60), (.05, s * .45, 1.05), (.50, s * .45, 1.05), (.50, s * .45, .90)], .06), .016, c, 8)
        lamp(k, (-1.12, s * .33, .86), (.13, .08), "#e8e4d8", (-1, 0, 0)), lamp(k, (1.14, s * .36, .92), (.09, .05), "#a81e1a", (1, 0, 0))
    k.lathe(fillet([(0, 2.36), (.05, 2.36), (.055, 2.38), (.05, 2.48), (0, 2.49)], .006), Mat("plastic", "#e0781a", .2, wear=0, dirt=.2), 14, c=(.62, 0, 0))
    for s in (-1, 1):
        with k.at(0, 0, 0, rz=0 if s < 0 else 180):
            words(k, k.each(["KESTREL", "BRAMWELL"]), "ArchivoBlack", .10, "#1b1c1d", -.80 * -s * (1 if s < 0 else 1), -.431, .78, .46)
    k.lathe([(0, .94), (.05, .94), (.05, .97), (0, .98)], BLACK, 14, c=(-.70, .20, 0)), k.tube([(.95, .30, .95), (.95, .30, 1.16)], .022, dk, 10)


@kind("skid_steer", 3, {}, "site", scale=(1, 1), budget=17000, coarse=2800)
def skid_steer(k):
    """a compact loader: four lugged wheels, a cage to sit in, two arms; with a bucket, with forks under sacks, with the bucket up over a heap of soil. 3.3 m along x, its nose at -x"""
    n = k.n
    c = Mat("paint", k.each(["#e6e2d6", "#d8901c", "#2f6a8a"]), .4, wear=.4, dirt=.6, fade=.2)
    dk = Mat("paint", "#26282a", .5, wear=.4, dirt=.6)
    accent = Mat("paint", k.each(["#c8401c", "#26282a", "#e6e2d6"]), .4, wear=.35, dirt=.5)
    for x in (-.48, .52):
        for s in (-1, 1):
            road_wheel(k, (x, s * .70, .40), .40, .27, k.each(["#e6e2d6", "#e6e2d6", "#c8c8c2"]), side=1 if s < 0 else -1, nuts=6)
            for i in range(18 if not k.lod else 0):                                        # lugs
                a = i / 18 * TAU
                with k.at(x + .405 * math.cos(a), s * .70 + (.06 if i % 2 else -.06), .40 + .405 * math.sin(a), ry=-math.degrees(a), rz=0):
                    k.box((0, 0, 0), (.026, .15, .05), TYRE, .004, rot=0)
    k.box((.05, 0, .52), (1.75, 1.08, .42), dk, .02), k.box((.62, 0, .98), (.80, 1.10, .56), c, .05), k.box((1.05, 0, .88), (.06, 1.02, .60), accent, .015)
    for i in range(7):
        k.box((1.084, 0, .72 + i * .055), (.01, .78, .028), dk, .002)
    for s in (-1, 1):
        lamp(k, (1.09, s * .44, 1.10), (.09, .12), "#a81e1a")
        k.beam((-.66, s * .42, .70), (-.62, s * .42, 1.94), .06, .05, dk, (0, 1, 0), .004), k.beam((.26, s * .42, 1.2), (.24, s * .42, 1.94), .07, .05, dk, (0, 1, 0), .004)                   # cage
        for i in range(5):
            k.box((-.20, s * .42, .98 + i * .16), (.86, .012, .022), dk, 0)
        for i in range(6):
            k.box((-.56 + i * .15, s * .42, 1.30), (.022, .012, 1.05), dk, 0)
        lamp(k, (-.68, s * .33, 1.86), (.10, .07), "#e8e4d8", (-1, 0, 0))
    k.box((-.20, 0, 1.96), (.98, .92, .05), c, .015)
    k.pillow((.02, 0, .92), (.42, .46, .10), Mat("leather", "#1b1c1d", .55, wear=.1, dirt=.4), .04, (4, 4, 1)), k.pillow((.20, 0, 1.22), (.09, .46, .52), Mat("leather", "#1b1c1d", .55, wear=.1, dirt=.4), .035, (1, 4, 4))
    k.box((-.20, 0, .78), (.90, .80, .10), dk, .01)
    for s in (-1, 1):
        k.tube([(-.30, s * .24, .82), (-.34, s * .24, 1.12)], .012, dk, 7), k.lathe([(0, 0), (.022, .01), (.018, .06), (0, .07)], BLACK, 9, c=(-.34, s * .24, 1.10))
    up = 0 if n != 2 else 1
    E = np.array([-1.18, .42]) if not up else np.array([-1.55, 1.95])                      # x, z of the foot of the arms
    H = np.array([.92, 1.42]) if not up else np.array([.88, 1.52])
    K = np.array([-.72, 1.10]) if not up else np.array([-.95, 2.28])
    for s in (-1, 1):
        y = s * .62
        k.beam((H[0], y, H[1]), (K[0], y, K[1]), .16, .07, c, (0, 1, 0), .008), k.beam((K[0] + .03, y, K[1] + .03), (E[0], y, E[1]), .14, .07, c, (0, 1, 0), .008)
        k.beam((.90, y * .98, .95), (H[0], y * .98, H[1]), .14, .08, dk, (0, 1, 0), .006)
        a, b = np.array([.55, 1.05]), H + (K - H) * .5
        k.tube([(a[0], y * .92, a[1]), ((a[0] + b[0]) / 2, y * .92, (a[1] + b[1]) / 2)], .034, dk, 10), k.tube([((a[0] + b[0]) / 2, y * .92, (a[1] + b[1]) / 2), (b[0], y * .92, b[1])], .018, STEEL, 9)
        with k.at(.62, 0, 0, rz=0 if s < 0 else 180):
            words(k, k.each(["TERRIER 60", "BRAMWELL", "KESTREL S4"]), "ArchivoBlack", .11, k.each(["#c8401c", "#26282a", "#e6e2d6"]), 0, -.556, .98, .62)
    k.box((E[0], 0, E[1] + .04), (.07, 1.30, .10), c, .006)
    if n != 1:
        with k.at(E[0] - .05, 0, E[1] - .28 if not up else E[1] - .20, ry=0 if not up else -14):
            p = np.array([(0, .50), (0, .12), (-.10, 0), (-.62, -.03), (-.62, -.01), (-.12, .03), (-.03, .14), (-.03, .50)]) + [0, -.10]
            with k.at(0, .76, 0, rx=90):
                k.prism(p, 0, 1.52, Mat("steel", "#5c5a56", .55, wear=.7, dirt=.7), .003)
            for s in (-1, 1):
                with k.at(0, s * .755 + (.01 if s > 0 else 0), 0, rx=90):
                    k.prism([(0, .40), (0, .02), (-.10, -.10), (-.62, -.13), (-.30, .16)], 0, .012, Mat("steel", "#5c5a56", .55, wear=.7, dirt=.7), .002)
            if not up:
                def fill(u, v):
                    x, y = -.03 - .50 * v, (u - .5) * 1.44
                    return np.column_stack([x, y, .02 + .26 * (1 - v) ** .8 * np.sin(np.clip(u, .02, .98) * math.pi) ** .4 - .10 * v + .05 * (vnoise(np.column_stack([x, y, 0 * x]), .10, 4) - .5)])
                k.grid(fill, 26, 9, Mat("soil", "#6a5238", 1, wear=0, dirt=0, cut=False), solid=True)
    else:
        k.box((E[0] - .06, 0, .40), (.05, 1.15, .42), dk, .006)
        for i in range(8):
            k.box((E[0] - .06, -.5 + i / 7, .74), (.03, .025, .36), dk, .002)
        for s in (-1, 1):
            k.box((E[0] - .58, s * .30, .185), (1.05, .10, .04), Mat("steel", "#5c5a56", .5, wear=.7, dirt=.6), .004, taper=.98), k.box((E[0] - .10, s * .30, .40), (.045, .10, .45), Mat("steel", "#5c5a56", .5, wear=.7, dirt=.6), .004)
        with k.at(E[0] - .66, 0, .205, rz=90):
            pallet_boards(k)
            for z in range(3):
                for i in range(4):
                    k.pillow((-.29 + .58 * (i % 2), -.24 + .48 * (i // 2), .19 + .125 * z), (.56, .44, .125), Mat("paper", ["#c8b48a", "#bfa87a"][(i + z) % 2], .9, wear=.1, dirt=.3), .05, (4, 4, 1), noise=.012)
    if up:
        heap(k, (-1.95, 0, 0), .85, .55, Mat("soil", "#6a5238", 1, wear=0, dirt=0, cut=False), 6, 1.1, (30, 8))


@kind("steam_cleaner", 3, {}, "cleaning", scale=(1, 1), budget=7900)
def steam_cleaner(k):
    """for washing the sidewalk: a hot water machine on four wheels with its lance, one with the round hood that is pushed over the paving, a tank with pump and reel on a frame"""
    n = k.n
    c = Mat("plastic", k.each(["#c8401c", "#2f5a8a", "#3f4a44"]), .45, wear=.4, dirt=.5)
    fr = Mat("paint", "#26282a", .5, wear=.5, dirt=.6)

    def hose(pts, m=Mat("rubber", "#c8a01e", .6, wear=.2, dirt=.5), r=.009):
        k.tube(spline(np.asarray(pts, float), 7), r, m, 7, simplify=False)

    def lance(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        k.tube([a, a + (b - a) * .35], .013, BLACK, 8), k.tube([a + (b - a) * .35, b], .007, STEEL, 7), k.tube([b, b + (b - a) * .04], .012, BLACK, 7)
        k.tube([a + (b - a) * .06, a + (b - a) * .06 + [0, 0, -.12]], .015, BLACK, 7)
    if n < 2:
        k.box((0, 0, .20), (.98, .56, .04), fr, .006)
        for x, r in ((-.32, .13), (.32, .16)):
            for s in (-1, 1):
                road_wheel(k, (x, s * .31, r), r, .07, "#c4c4be", nuts=0)
        with k.at(.22, .0, .22):
            k.lathe(fillet([(0, 0), (.20, 0), (.205, .02), (.205, .56), (.17, .62), (.075, .64), (.075, .72), (0, .72)], .008), Mat("steel", "#b9bcbd", .3, wear=.3, dirt=.5), 30), k.lathe([(.207, .12), (.209, .13), (.209, .17), (.207, .18)], c, 30)
        k.box((-.24, 0, .42), (.42, .46, .38), c, .04), k.box((-.24, 0, .66), (.38, .40, .12), fr, .02), k.lathe([(0, 0), (.035, 0), (.035, .03), (0, .035)], BLACK, 12, c=(-.34, .10, .72))
        k.tube(fillet([(.44, -.24, .24), (.52, -.24, .92), (.52, .24, .92), (.44, .24, .24)], .06), .016, fr, 8), k.tube(fillet([(-.48, -.25, .24), (-.48, -.25, .80), (-.48, .25, .80), (-.48, .25, .24)], .06), .014, fr, 8)
        for i in range(5):
            k.box((-.458, 0, .32 + i * .04), (.008, .34, .018), fr, .002)
        words(k, k.each(["STREAMLINE", "KOLBE 200"]), "ArchivoBlack", .055, "#efece2", -.24, -.232, .44, .34)
        k.lathe([(0, 0), (.028, 0), (.028, .012), (0, .014)], Mat("ceramic", "#e6e4dc", .2, wear=0, dirt=.1), 16, c=(-.10, -.02, .725))
        if n == 0:
            hose([(-.45, .1, .34), (-.80, .3, .03), (-1.2, -.1, .012), (-.9, -.6, .012), (-.3, -.75, .012), (.2, -.55, .012), (.42, -.42, .5), (.40, -.28, .78)]), lance((.52, -.26, .98), (-.40, -.32, .60))
        else:
            hose([(-.45, .1, .34), (-.70, .35, .03), (-1.0, .1, .012), (-1.25, -.25, .10), (-1.30, -.45, .20)])
            with k.at(-1.30, -.45, 0):
                k.lathe(fillet([(.26, .02), (.27, .05), (.24, .12), (.06, .15), (.05, .19), (0, .19)], .01), Mat("steel", "#c0c4c6", .25, wear=.3, dirt=.4), 34), k.lathe([(.262, .003), (.268, .003), (.268, .04), (.262, .04)], Mat("straw", "#26282a", .9, wear=0, dirt=.3), 34)
                for s in (-1, 1):
                    k.tube(fillet([(s * .10, .05, .13), (s * .16, .55, .85), (s * .20, .75, .98)], .12), .012, fr, 8)
                k.tube([(-.13, .33, .54), (.13, .33, .54)], .010, fr, 6)
    else:
        for y in (-1, 1):
            k.box((0, y * .36, .07), (1.7, .06, .10), fr, .004)
        for x in (-.8, 0, .8):
            k.box((x, 0, .07), (.06, .72, .08), fr, .004)
        k.box((0, 0, .125), (1.7, .78, .012), Mat("steel", "#6a6e70", .5, wear=.5, dirt=.6), .002)
        with k.at(-.38, .36, .56, rx=90):
            q = 24
            k.lathe(fillet([(0, 0), (.36, .02), (.42, .06), (.42, .66), (.36, .70), (0, .72)], .02), Mat("plastic", "#dcd8c4", .4, wear=.2, dirt=.4), q)
        k.lathe(fillet([(0, .97), (.10, .97), (.10, 1.0), (0, 1.01)], .006), BLACK, 18, c=(-.38, 0, 0))
        for x in (-.60, -.16):
            k.box((x, 0, .16), (.05, .66, .10), fr, .004)
        k.box((.38, .10, .30), (.40, .34, .30), c, .03), k.box((.38, .10, .49), (.34, .28, .10), fr, .02), k.lathe(fillet([(0, 0), (.06, 0), (.06, .12), (0, .12)], .008), Mat("steel", "#c0a050", .3, wear=.3, dirt=.4), 14, c=(.18, -.20, .13))
        with k.at(.66, .30, .52, rx=90):                                                  # the reel
            for z in (0, .52):
                k.lathe([(.05, z), (.27, z), (.27, z + .012), (.05, z + .012)], c, 28)
            k.lathe([(.09, 0), (.09, .52)], fr, 14)
            for j in range(3):
                r = .13 + j * .035
                k.tube([(r * math.cos(a), r * math.sin(a), .03 + .47 * (a / (12 * TAU))) for a in np.linspace(0, 12 * TAU, 12 * (16 if not k.lod else 6))], .017, Mat("rubber", "#c8a01e", .6, wear=.2, dirt=.4), 5, simplify=False)
        for y in (-.24, .32):
            k.beam((.66, y, .13), (.66, y, .52), .06, .012, fr, (0, 1, 0), .002)
        hose([(.55, -.1, .24), (.75, -.5, .02), (.4, -.85, .012), (-.3, -.7, .012), (-.8, -.95, .012), (-1.1, -.6, .012)]), lance((-1.1, -.6, .03), (-1.9, -.35, .02))


@kind("drain_machine", 3, {}, "work", scale=(1, 1), budget=8000)
def drain_machine(k):
    """a plumber's things at the kerb: the drum with the cable that clears drains, black pipe with its bends, a chest of tools"""
    n = k.n
    c = Mat("paint", k.each(["#c8301c", "#2f6a4a", "#d8a01e"]), .45, wear=.5, dirt=.5)
    if n < 2:
        for s in (-1, 1):
            road_wheel(k, (.30, s * .24, .14), .14, .05, "#26282a", nuts=0)
            k.tube(fillet([(-.38, s * .20, .02), (-.36, s * .20, .26), (.34, s * .20, .20), (.52, s * .20, .95), (.60, s * .17, 1.02)], .06), .015, c, 8)
        k.tube([(.60, -.17, 1.02), (.60, .17, 1.02)], .016, BLACK, 8), k.tube([(-.36, -.20, .26), (-.36, .20, .26)], .013, c, 7), k.tube([(-.38, -.20, .02), (-.38, .20, .02)], .014, RUB, 7)
        with k.at(.02, .15, .46, rx=90, rz=0):                                             # the drum
            k.lathe(fillet([(.10, 0), (.25, .0), (.28, .03), (.28, .27), (.25, .30), (.09, .30)], .012), Mat("plastic", "#26282a", .5, wear=.4, dirt=.5), 32)
            for j in range(5):
                ring(k, (0, 0, .06 + .045 * j), .20 - .012 * (j % 2), .009, STEEL, 34, 1, 6)
            k.lathe([(0, .10), (.12, .10)], c, 18)
        k.box((.05, .24, .42), (.22, .14, .16), c, .015), k.tube([(-.20, 0, .50), (-.62, 0, .56)], .022, STEEL, 10), k.lathe(fillet([(0, 0), (.05, 0), (.05, .10), (0, .10)], .008), BLACK, 14, c=(-.40, 0, .48))
        k.tube(spline([(-.62, 0, .56), (-.90, -.05, .40), (-1.05, -.15, .06), (-1.25, -.30, .012), (-1.55, -.20, .012), (-1.5, .10, .012), (-1.2, .08, .012)], 9), .0095, STEEL, 6, simplify=False)
        with k.at(-.15, -.50, 0, rz=8):
            k.box((0, 0, .12), (.50, .24, .22), Mat("plastic", "#26282a", .6, wear=.5, dirt=.5), .015), k.box((0, 0, .245), (.52, .25, .035), c, .012), k.tube(fillet([(-.12, 0, .26), (-.12, 0, .31), (.12, 0, .31), (.12, 0, .26)], .02), .011, BLACK, 7), words(k, "RAPID ROOTER", "ArchivoBlack", .04, "#efece2", 0, -.1215, .13, .34)
        if n == 1:
            for i in range(3):
                k.tube([(-.9, .45 + i * .062, .027), (.9, .50 + i * .062, .027)], .027, Mat("plastic", "#17181a", .45, wear=.3, dirt=.5), 12, caps=False)
    else:
        P = Mat("plastic", "#17181a", .45, wear=.3, dirt=.5)
        g = np.random.default_rng(3)
        for i in range(7):
            y, z = (-.24 + i * .115, .055) if i < 4 else (-.18 + (i - 4) * .115, .150)
            k.tube([(-1.0 + g.uniform(-.1, .1), y, z), (1.0 + g.uniform(-.1, .1), y + g.uniform(-.02, .02), z)], .053, P, 16, caps=False)
        for i in range(9):                                                                 # bends and branches in a box
            with k.at(-.35 + .24 * (i % 4), -.52 + .10 * (i // 4), .10 + .09 * (i // 4), rx=g.uniform(-40, 40), rz=g.uniform(0, 360)):
                k.tube(spline([(-.07, 0, 0), (0, 0, .015), (.055, 0, .075)], 5), .040, P, 12, caps=False), k.tube([(-.085, 0, -.003), (-.045, 0, .001)], .046, P, 12)
        w = Mat("cardboard", "#b18a5c", .95, wear=.3, dirt=.35)
        for y, d in ((-.65, 0), (-.27, 0)):
            k.box((.0, y, .09), (1.02, .006, .18), w, 0)
        for x in (-.51, .51):
            k.box((x, -.46, .09), (.006, .38, .18), w, 0)
        k.box((0, -.46, .004), (1.02, .38, .006), w, 0)
        with k.at(.95, -.45, 0, rz=-20):
            k.lathe(fillet([(0, 0), (.12, 0), (.145, .36), (.15, .365), (.15, .38), (.138, .38), (.115, .02), (0, .02)], .004), c, 24), k.tube([(.0, .05, .08), (.10, .04, .55)], .012, STEEL, 8), k.tube([(.02, -.04, .08), (-.09, -.05, .50)], .010, Mat("paint", "#c8301c", .4, wear=.4, dirt=.3), 8)
            k.box((-.09, -.05, .53), (.09, .02, .05), STEEL, .004)


@kind("painters_kit", 4, {}, "work", scale=(1, 1), budget=8000)
def painters_kit(k):
    """painters at work: a cloth with the splashes of many jobs, buckets, a tray, rollers on their poles, a machine that sprays"""
    n = k.n
    g = np.random.default_rng(n + 8)
    cloth = Mat("canvas", k.each(["#cfc4a8", "#d8d2c0", "#c4b896", "#b9c0bc"]), .95, wear=0, dirt=.3, cut=False)
    cols = ["#e4e0d2", k.each(["#5a7f8c", "#a8543a", "#6a7a4a", "#3a4a66"]), "#d8b45a", "#c9c4b4"]
    W, D = 2.2, 1.5

    def sheet(u, v):
        x, y = (u - .5) * W * (1 + .05 * np.sin(v * 7 + n)), (v - .5) * D * (1 + .06 * np.sin(u * 6 + n))
        q = np.column_stack([x * .7 + y * .4, y - x * .3, 0 * x])
        z = .006 + .055 * np.clip(vnoise(q, .22, n + 3) - .52, 0, 1) * 2 + .012 * vnoise(q, .07, n + 9)
        return np.column_stack([x, y, z])

    def spots(u, v):
        x, y = (u - .5) * W, (v - .5) * D
        t = np.tile(cloth.tint, (len(u), 1)) * (.85 + .3 * vnoise(np.column_stack([x, y, 0 * x]), .3, n))[:, None]
        for i in range(26):
            r = g2.uniform(.03, .13) if i > 4 else g2.uniform(.12, .28)
            d = np.hypot((x - g2.uniform(-W / 2, W / 2)) / g2.uniform(.6, 1.6), y - g2.uniform(-D / 2, D / 2)) + .06 * (vnoise(np.column_stack([x, y, 0 * x]), .06, i) - .5)
            a = np.clip((r - d) / .015, 0, 1)[:, None] * .85
            t = t * (1 - a) + lin(cols[i % 4]) * a
        return t
    g2 = np.random.default_rng(n + 20)
    k.grid(sheet, 58, 40, cloth.but(tint="#ffffff"), solid=True, tint=spots)

    def bucket(x, y, c, lid=False, z=.02):
        b = Mat("plastic", "#e8e6e0", .45, wear=.2, dirt=.35)
        with k.at(x, y, z, rz=g.uniform(0, 360)):
            k.lathe(fillet([(0, 0), (.130, 0), (.148, .30), (.153, .305), (.153, .335), (.158, .34), (.158, .365), (.150, .365), (.146, .33), (.140, .24), (0, .24)], .003), b, 28)
            k.lathe([(0, .245), (.141, .245)][::-1], Mat("paint", c, .12, wear=0, dirt=0), 24) if not lid else k.lathe(fillet([(0, .372), (.150, .372), (.160, .375), (.160, .355)][::-1], .003), b, 28)
            for i in range(5):                                                             # runs of paint
                a = g.uniform(-2.4, -.7)
                k.tube([(.150 * math.cos(a), .150 * math.sin(a), .33), (.137 * math.cos(a), .137 * math.sin(a), g.uniform(.08, .25))], [.010, .006], Mat("paint", c, .25, wear=0, dirt=0), 5, flat=.5)
            k.tube([(.157 * math.cos(a), .157 * math.sin(a), .345 - .26 * math.sin(a) ** 2 * 1) for a in np.linspace(math.pi, TAU, 14)], .0022, STEEL, 5)
    bucket(-.55, .28, cols[1]), bucket(-.22, .42, cols[0], n % 2 == 1)
    if n in (1, 3):
        bucket(-.40, .36, cols[2], True, .392)
    # tray and rollers
    with k.at(.15, -.15, .03, rz=k.u(-30, 30)):
        q = rrect(.38, .28, .02, 3)
        k.loft([np.column_stack([q * a, z + (q[:, 0] > 0) * e]) for a, z, e in ((.9, 0, .035), (1, .055, .0), (.985, .055, .0), (.89, .004, .035))], Mat("plastic", "#26282a", .5, wear=.3, dirt=.3), (True, True)), k.box((-.07, 0, .022), (.20, .23, .003), Mat("paint", cols[1], .12, wear=0, dirt=0), 0)
    for i in range(2):
        a = np.array([.10 + .25 * i, -.05, .07 + .02 * i])
        b = np.array([.85 + .1 * i, .45 - .5 * i, .04])
        d = (b - a) / np.linalg.norm(b - a)
        s = np.array([-d[1], d[0], 0])
        k.tube([a - s * .115, a + s * .115], .024, Mat("fleece", cols[1] if i == 0 else cols[0], .85, wear=0, dirt=0), 14), k.tube(spline([a + s * .12, a + s * .15 + d * .02, a + d * .12 + s * .12, a + d * .2, a + d * .26], 5), .0036, STEEL, 6), k.tube([a + d * .24, a + d * .38], .014, Mat("plastic", "#c8301c", .5, wear=.2, dirt=.3), 9), k.tube([a + d * .36, b], .011, PINE, 8)
    if n in (0, 2):                                                                        # the machine that sprays
        with k.at(.62, .42, .02, rz=-25):
            fr = Mat("steel", "#4a4e52", .4, wear=.4, dirt=.4)
            for s in (-1, 1):
                road_wheel(k, (.16, s * .20, .11), .11, .045, "#26282a", nuts=0), k.tube(fillet([(-.16, s * .16, .01), (-.12, s * .16, .30), (.14, s * .16, .30), (.22, s * .16, .85)], .05), .012, fr, 8)
            k.tube([(.22, -.16, .85), (.22, .16, .85)], .014, BLACK, 8), k.box((0, 0, .36), (.34, .22, .18), Mat("plastic", "#d8a01e", .45, wear=.3, dirt=.4), .03), k.lathe(fillet([(0, 0), (.04, 0), (.04, .20), (0, .20)], .008), STEEL, 14, c=(-.14, -.06, .10))
            k.tube([(-.14, -.06, .10), (-.14, -.06, -.01)], .012, STEEL, 7), words(k, "AIRJET", "ArchivoBlack", .045, "#22262a", 0, -.112, .36, .2)
            k.tube(spline([(-.14, -.1, .28), (-.35, -.3, .05), (-.2, -.6, .01), (.3, -.7, .01), (.45, -.35, .012), (.1, -.42, .02), (-.05, -.75, .012), (-.6, -.7, .02)], 7), .007, Mat("rubber", "#2f5a8a", .5, wear=.1, dirt=.2), 6, simplify=False)
    k.box((-.75, -.35, .03), (.20, .075, .012), Mat("wood", "#c8a05a", .6, wear=.3, dirt=.3), .003), k.box((-.88, -.35, .03), (.08, .08, .02), Mat("straw", cols[1], .8, wear=0, dirt=0), .003)
    ring(k, (-.62, -.50, .038), .052, .012, Mat("paper", "#3a6a9a", .8, wear=0, dirt=.2), 20, 1, 6)


# ------------------------------------------------------------------ in heaps, on pallets
@kind("broken_slabs", 4, {}, "roadwork", scale=(.95, 1.05), budget=7000)
def broken_slabs(k):
    """a sidewalk that has been broken up: slabs with the stones in their edges in a heap, some with the wire that was in them, bricks from a chimney, lumps of old asphalt"""
    n = k.n
    g = np.random.default_rng(n + 31)
    top = Mat("concrete", k.each(["#a8a498", "#9c988c", "#8d4a36", "#3a3a3a"]), .95, wear=.15, dirt=.45)
    side = Mat("concrete", k.each(["#8f8878", "#857e70", "#9a5a42", "#2c2b2b"]), 1, wear=0, dirt=.55)

    def slab(R, T, seed):
        r = np.random.default_rng(seed)
        m = int(r.integers(5, 9))
        a = np.arange(m) / m * TAU + r.uniform(-.3, .3, m)
        q = np.column_stack([np.cos(a), np.sin(a)]) * (R * r.uniform(.6, 1.05, m))[:, None] * [1.15, .85]
        P = []
        for i in range(m):                                                                 # ragged edges
            for t in np.linspace(0, 1, 5)[:-1]:
                P.append(q[i] * (1 - t) + q[(i + 1) % m] * t + r.normal(0, R * .018, 2) * (t > 0))
        P = np.array(P)
        lo = P * (1 + r.uniform(-.06, .03, len(P)))[:, None]
        k.loft([np.column_stack([lo, np.full(len(P), -T / 2)]), np.column_stack([P * .99 + r.normal(0, .005, P.shape), np.full(len(P), 0)]), np.column_stack([P, np.full(len(P), T / 2)])], side, (True, False), sharp=25)
        k.prism(P * .998, T / 2 - .004, T / 2 + .0008, top)
        if n == 1 and seed % 2:
            for i in range(3):
                e = q[i % m]
                d = e / np.linalg.norm(e)
                k.tube(spline([(*(e * .9), 0), (*(e + d * .10), .0), (*(e + d * .22), r.uniform(-.05, .09))], 4), .005, Mat("rust", "#7a4a30", .8, wear=.3, dirt=.4), 5)
    if n != 2:
        N = (17, 15, 0, 20)[n] if not k.lod else 9
        for i in range(N):
            f = i / N
            ring_ = .62 * (1 - f) ** .6
            a = i * 2.4
            with k.at(ring_ * math.cos(a) * 1.15, ring_ * math.sin(a) * .8, .05 + .46 * f ** 1.1, rx=g.uniform(-26, 26) * (1 if i > 3 else .3), ry=g.uniform(-26, 26) * (1 if i > 3 else .3), rz=g.uniform(0, 360)):
                slab(g.uniform(.17, .34) * (1.1 - .3 * f) * (.75 if n == 3 else 1), .095 if n != 3 else .07, 100 * n + i)
    else:
        for i in range(105 if not k.lod else 30):
            f = (i / 105 if not k.lod else i / 30)
            r = .60 * (1 - f) ** .55 * math.sqrt(g.uniform(.1, 1))
            a = g.uniform(0, TAU)
            with k.at(r * math.cos(a) * 1.1, r * math.sin(a) * .85, .03 + .42 * f * (1 - r / .75), rx=g.uniform(-35, 35), ry=g.uniform(-35, 35), rz=g.uniform(0, 360)):
                k.box((0, 0, 0), (.203 * (1 if i % 4 else .55), .098, .062), Mat("concrete", lin(["#8d4a36", "#a05a42", "#7a4232", "#9c6a50"][i % 4]) * g.uniform(.85, 1.15), .95, wear=.2, dirt=.4), .005)
    grit = Mat("soil", k.each(["#8a8272", "#7d7666", "#a08a76", "#3f3c3a"]), 1, wear=0, dirt=0, cut=False)
    heap(k, (0, 0, 0), .52, .10, grit, n, .8), dusting(k, (0, 0), 1.0, grit, 150, n, .085)
    for i in range(26 if not k.lod else 6):                                                # crumbs round it
        a, r, s = g.uniform(0, TAU), g.uniform(.75, 1.05), g.uniform(.015, .05)
        with k.at(r * math.cos(a), r * .8 * math.sin(a), s * .3, rx=g.uniform(0, 90), rz=g.uniform(0, 90)):
            k.box((0, 0, 0), (s, s * .8, s * .6), side, s * .12)


@kind("sod_pallet", 3, {}, "garden", scale=(1, 1), budget=8000)
def sod_pallet(k):
    """turf for a new lawn: rolls on a pallet, the same half used with one being laid, slabs that lie flat"""
    n = k.n
    grass, earth = Mat("fleece", "#56693a", .98, wear=0, dirt=.05, var=.10), Mat("soil", "#4c3a28", 1, wear=0, dirt=0, cut=False)

    def roll(x, y, z, R=.105, L=.60):
        turns = 2.1
        a = np.linspace(0, turns * TAU, 24 if not k.lod else 10)
        r = R * (.30 + .70 * a / a[-1])

        def fn(off):
            return lambda u, v: np.column_stack([x + (np.interp(u, np.linspace(0, 1, len(a)), r) + off) * np.cos(u * turns * TAU + x * 9), y + (v - .5) * L + .006 * np.sin(u * 40), z + (np.interp(u, np.linspace(0, 1, len(a)), r) + off) * np.sin(u * turns * TAU + x * 9)])
        k.grid(fn(0), len(a), 2, earth, thick=.012, solid=True), k.grid(fn(-.014), len(a), 1, grass, thick=.010, solid=True)
        k.tube([(x, y - L / 2 + .02, z), (x, y + L / 2 - .02, z)], R * .3, grass, 8)
    def turf(x0, y0, w, d, z, sd=0):
        """the green side of a piece that lies: short grass, lighter and darker, ragged at the rim"""
        q = lambda u, v: np.column_stack([x0 + u * w, y0 + v * d, 0 * u])  # noqa: E731
        k.grid(lambda u, v: q(u, v) + np.column_stack([(vnoise(q(v, u) * 7, .5, sd) - .5) * .018, (vnoise(q(u, v) * 7, .5, sd + 3) - .5) * .018, z + .022 * vnoise(q(u, v), .022, sd + 5) - .03 * (np.maximum(np.abs(u - .5), np.abs(v - .5)) > .499)]), int(w / .035), int(d / .035), grass.but(tint="#ffffff"), solid=True, sharp=180,
               tint=lambda u, v: lin("#56693a") * (.45 + .8 * vnoise(q(u, v), .03, sd + 8, 2) + .4 * vnoise(q(u, v), .25, sd + 9))[:, None])
    if n < 2:
        pallet_boards(k)
        for lay in range(4 if n == 0 else 2):
            for i in range(5 - lay % 2 if n == 0 else 5 - 2 * lay):
                for s in (-1, 1):
                    roll((i - (4 - lay % 2) / 2 if n == 0 else i - 2 + lay * .6) * .225, s * .30, .128 + .11 + lay * .19)
    if n == 1:
        for i in range(2):
            turf(-2.2 - .3 * i, -.90 + i * .612, 1.45, .60, .012, i)
        roll(-.86, .012, .10)
    if n == 2:
        pallet_boards(k)
        g = np.random.default_rng(4)
        for lay in range(13):
            for i in range(3 if not lay % 2 else 2):
                w = 1.2 / (3 if not lay % 2 else 2)
                q = (.128 + lay * .042, (i - ((3 if not lay % 2 else 2) - 1) / 2) * w)
                if lay > 9 and (i + lay) % 3 == 0:
                    continue
                with k.at(q[1] + g.uniform(-.012, .012), g.uniform(-.015, .015), q[0], rz=g.uniform(-1.5, 1.5)):
                    k.box((0, 0, .013), (w - .012, .98, .026), earth, .006, (4, 8, 1)), k.box((0, 0, .033), (w - .006, .985, .013), grass, .005, (4, 8, 1)) if lay < 11 else turf(-(w - .006) / 2, -.4925, w - .006, .985, .026, lay * 3 + i)


def on_top(k, W, D, H, puff, noise):
    """for k.warp: what is written flat at z = 0 lies on the upper side of k.pillow((0, 0, H / 2), (W, D, H), puff=, noise=)"""
    h = np.array([W, D, H]) / 2

    def fn(V):
        q = np.clip(1 - (V[:, 0] / h[0]) ** 2, 0, 1) * np.clip(1 - (V[:, 1] / h[1]) ** 2, 0, 1)
        P = np.column_stack([V[:, 0], V[:, 1], h[2] + puff * np.sqrt(q)])
        P = P + vnoise3(P, max(.05, h.max() * .5), k.seed % 9973, 2) * noise
        return P + np.column_stack([0 * q, 0 * q, h[2] + V[:, 2]])
    return fn


BAGS = ["#2f6a3a", "#c8a01e", "#7a3f2a", "#3a5a8a"]


@kind("soil_bags", 4, {"alley": .2}, "garden", scale=(1, 1), budget=7000)
def soil_bags(k):
    """sacks of potting soil, bark, sand and mortar in a stack, one of them open"""
    n = k.n
    g = np.random.default_rng(n + 41)
    c = BAGS[n]
    m = Mat("film" if n < 2 else "paper", c, .35 if n < 2 else .9, wear=.05, dirt=.3, cut=False)
    text = [("POTTING MIX", "GREEN HOLLOW"), ("CEDAR BARK", "OLD GROVE"), ("REDWOOD SOIL", "SEQUOIA & SON"), ("MORTAR", "PACIFIC MIX")][n]

    def sack(W=.66, D=.42, H=.13, face=True, top=True):
        k.pillow((0, 0, H / 2), (W, D, H), m, .055, (7, 5, 1) if n != 2 else (6, 4, 1), puff=.012, noise=.016)
        for s in (-1, 1):
            k.box((s * (W / 2 + .012), 0, H * .5), (.05, D * .86, .006), m, .001, (1, 5, 1))
        if face:                                                                          # printed on the long side that shows and on top
            k.box((0, -D / 2 - .008, H * .5), (W * .74, .010, H * .62), Mat("paint", "#efe9d8", .5, wear=.05, dirt=.2), .003), words(k, text[0], "ArchivoBlack", .042, c, 0, -D / 2 - .0135, H * .52, W * .66, deep=.0008)
        if not top and n == 2:                                                             # nobody sees what is printed on those below
            return
        with k.warp(on_top(k, W, D, H, .012, .016)):
            with k.at(0, 0, .0022, rx=-90):
                words(k, text[1], "ArchivoBlack", .05, "#efe9d8", 0, 0, .04, W * .6, deep=.0006), words(k, text[0], "ArchivoBlack", .065, "#efe9d8", 0, 0, -.06, W * .7, deep=.0006)
    lays = (5, 4, 5, 5)[n]
    for i in range(lays):
        for x in ((-.36, .36) if i < lays - 1 else (-.36,)):
            with k.at(x + g.uniform(-.02, .02), g.uniform(-.02, .02), i * .122, rz=g.uniform(-3, 3)):
                sack(top=i >= lays - 2)
    with k.at(.42, -.50 if n != 3 else -.46, 0, rz=24):
        sack(face=False)
    if n in (0, 2):                                                                        # soil has run out of the open one
        heap(k, (.80, -.38, 0), .20, .05, Mat("soil", "#33261a", 1, wear=0, dirt=0, cut=False), n + 2, .8, (14, 3))


@kind("rice_sacks", 5, {}, "food", scale=(1, 1), budget=8000)
def rice_sacks(k):
    """rice, flour, beans and onions in sacks before a grocer: in a stack, standing with their mouths rolled down and a scoop in them"""
    n = k.n
    g = np.random.default_rng(n + 51)
    if n in (0, 1, 3):
        c, p, t = [("#e8e4d6", "#b8261e", ("GOLDEN CRANE", "JASMINE RICE", "50 LB")), ("#dcd4bc", "#2f5a8a", ("HARBOR MILL", "BREAD FLOUR", "50 LB")), None, ("#e6d8b0", "#2f6a3a", ("LUCKY HARVEST", "SUSHI RICE", "40 LB"))][n]
        m = Mat("canvas", c, .8, wear=.05, dirt=.25, cut=False)
        for i in range((9, 7, 0, 8)[n]):
            lay, s = divmod(i, 2)
            with k.at((s - .5) * .50 + g.uniform(-.015, .015) + (.25 if i == (9, 7, 0, 8)[n] - 1 and n < 2 else 0), g.uniform(-.02, .02), lay * .135, rz=g.uniform(-3, 3)):
                k.pillow((0, 0, .07), (.46, .72, .14), m, .06, (5, 7, 1), puff=.012, noise=.014)
                words(k, t[1], "ArchivoBlack", .034, p, 0, -.378, .075, .36, deep=.001)
                with k.warp(on_top(k, .46, .72, .14, .012, .014)), k.at(0, 0, .0022, rx=-90):
                    words(k, t[0], "ArchivoBlack", .05, p, 0, 0, .20, .38, deep=.0008), words(k, t[1], "ArchivoBlack", .07, p, 0, 0, .0, .40, deep=.0008), words(k, t[2], "ArchivoBlack", .04, "#26282a", 0, 0, -.22, .16, deep=.0008)
    else:
        goods = [("#efe9dc", "#e2dac4"), ("#6a2a1e", "#7a3426"), ("#c8a878", "#d2b48a"), ("#1f1c1a", "#2b2725")] if n == 2 else [("#c8822a", "#b8701e"), ("#8a2f4a", "#a04060"), ("#e6dcb8", "#d8cca0"), ("#b89a6a", "#a8895a")]
        for i, x in enumerate((-.60, -.20, .20, .60)):
            H = (.52, .60, .48, .56)[i]
            m = Mat("canvas", ["#c0a87c", "#dcd2b8", "#b89c6e", "#cfc0a0"][i], .95, wear=.05, dirt=.3, cut=False)
            a = np.linspace(0, TAU, 26, endpoint=False)
            rings = []
            for z, r in ((0, .15), (.04, .185), (H * .4, .195), (H * .8, .185), (H - .02, .180), (H, .188), (H - .015, .205), (H - .055, .207)):
                e = r * (1 + .07 * (vnoise(np.column_stack([np.cos(a), np.sin(a), 0 * a + z * 4]), .5, i + 7 * n) - .5) + .012 * np.sin(a * 9))
                rings.append(np.column_stack([x + e * np.cos(a), g.uniform(-.004, .004) + e * np.sin(a) * .95, np.full(len(a), z)]))
            k.loft(rings, m, (True, False), sharp=90)
            k.loft([rings[5] * [1, 1, 1] - [0, 0, .001], (rings[5] - [x, 0, 0]) * [.90, .90, 1] + [x, 0, -.05]], m, (False, False), sharp=90)
            if n == 2:                                                                     # small grain: a heap with a fine relief
                heap(k, (x, 0, H - .07), .17, .06, Mat("soil", goods[i][0], .8, wear=0, dirt=0, cut=False, scale=.5), i, 1, (20, 6))
            else:                                                                          # onions, potatoes: single ones
                heap(k, (x, 0, H - .10), .165, .03, Mat("soil", goods[i][1], .8, wear=0, dirt=0, cut=False), i, 1, (14, 3))
                for j in range(24 if not k.lod else 7):
                    r_, a_ = .135 * math.sqrt(j / 24 if not k.lod else j / 7), j * 2.4
                    s = g.uniform(.030, .040) * (1.6 if k.lod else 1)
                    with k.at(x + r_ * math.cos(a_), r_ * math.sin(a_), H - .055 + .035 * (1 - r_ / .14) + g.uniform(-.01, .01), rx=g.uniform(-50, 50), ry=g.uniform(-50, 50)):
                        k.lathe([(0, -s * .85), (s * .7, -s * .62), (s, 0), (s * .72, s * .62), (s * .2, s * .95), (0, s * (1.25 if i < 2 else .97))], Mat("leather", goods[i][j % 2], .45 if i < 2 else .8, wear=0, dirt=.15), 10, sharp=180, sy=.92)
            with k.at(x, -.02, H + .02, rz=0):
                if i % 2 == 0:
                    with k.at(.03, 0, 0, rx=k.u(20, 40), rz=k.u(-60, 60)):
                        k.loft([np.column_stack([q, np.full(len(q), z)]) for q, z in ((rrect(.09, .035, .015, 3), 0), (rrect(.09, .055, .015, 3), .12))], STEEL, (True, False))
                k.box((0, -.17, .03), (.13, .003, .09), Mat("paper", "#f3efe2", .8, wear=0, dirt=.05), 0), words(k, ["RICE", "BEANS", "OATS", "LENTILS"][i] if n == 2 else ["ONION", "RED", "GARLIC", "POTATO"][i], "CaveatBrush", .034, "#1b1b1b", 0, -.172, .045, .11, deep=.0004), words(k, ["1.49", "2.19", "1.99", "2.49"][i], "PermanentMarker", .030, "#c41e1a", 0, -.172, .008, .10, deep=.0004)
