"""The thirteenth set: what stands on flat roofs and in back and front yards when one looks down on them from a hill: ways of boards and steps over pipes, rails with weights, patches of silver and tar, weather stations;
clothes airers with arms, canes with beans, corn, rows of greens, a man of straw, a tall skeleton that stays all year, sails for shade, fruit trees on wires; and parts of cars before a garage."""
import math

import numpy as np
from itemkit import TAU, Mat, fillet, kind, lin, spline, vnoise
from itemparts import blade, card, sprig

GALV = Mat("galv", "#a0a3a0", .5, wear=.15, dirt=.55)
ALU = Mat("steel", "#abadad", .45, wear=.15, dirt=.6)
CHROME = Mat("steel", "#b8bbbc", .25, wear=.25, dirt=.35)
RUB = Mat("rubber", "#1c1c1d", .85, wear=0, dirt=.6)
GREY = Mat("wood_grey", "#8d7f69", .95, wear=.1, dirt=.55, var=.1)
CANE = Mat("wood", "#b99a5e", .6, wear=.05, dirt=.35, var=.08)
TWINE = Mat("canvas", "#b8a378", .95, wear=0, dirt=.3)
STEM = Mat("leaf", "#6f8a44", .6, wear=0, dirt=.05, cut=False)
SOIL = Mat("soil", "#33261a", .95, wear=0, dirt=0, cut=False)
R = {"roof": 3}


def ball(k, c, r, m, sq=(1, 1, 1), nu=18, nv=11, **kw):
    k.grid(lambda u, v: (c[0] + r * sq[0] * np.sin(v * math.pi) * np.cos(u * TAU), c[1] + r * sq[1] * np.sin(v * math.pi) * np.sin(u * TAU), c[2] + r * sq[2] * np.cos(v * math.pi)), nu, nv, m, closed_u=True, solid=True, sharp=85, **kw)


def patch(u, v, w, d, seed):
    """a square turned into a patch with round corners and an edge no spade has straightened -> x, y, how far out (1 = the edge)"""
    a, b = u * 2 - 1, v * 2 - 1
    m = np.maximum(np.abs(a), np.abs(b))
    q = m / np.maximum((a ** 4 + b ** 4) ** .25, 1e-6)
    t = np.arctan2(b, a)
    q = q * (1 + m ** 2 * (.05 * np.sin(t * 3 + seed) + .035 * np.sin(t * 7 + seed * 2.3) + .025 * np.sin(t * 13 + seed * 1.7)))
    return a * q * w / 2, b * q * d / 2, m


def bed(k, w, d, h, seed=0, amp=.03, nx=18, ny=10, m=SOIL):
    """dug earth that runs out to nothing at its edge"""
    def f(u, v):
        x, y, r = patch(u, v, w, d, seed)
        e = np.clip((1 - r) * 5, 0, 1) ** .6
        return np.column_stack([x, y, e * (h + amp * (vnoise(np.column_stack([x, y, 0 * u]), .14, seed, 3) - .4)) - .02 * (1 - e)])
    k.grid(f, nx, ny, m, uvfn=lambda u, v: (u * w, v * d))


# ------------------------------------------------------------------ roofs
@kind("roof_walk", 5, R, "roof", scale=(1, 1), budget=6500, coarse=900)
def roof_walk(k):
    """a way across the roof, 4 m along x: boards on sleepers, rubber mats, slabs, steel grating, old pallet boards"""
    L, W = 4.0, .72
    if k.n in (0, 4):
        for x in np.linspace(-L / 2 + .15, L / 2 - .15, 6):
            k.box((x, 0, .035), (.07, W, .07), GREY.but(tint=GREY.tint * k.u(.75, 1)), .003, grain=1)
        n = 5
        for i in range(n):
            t = GREY.tint * k.u(.8, 1.15) if k.n == 0 else lin(k.pick("#9a7a52 #8d7f69 #a58a62 #7d705e"))
            a = k.u(-.05, .05) if k.n == 0 else k.u(-.18, .18)
            k.box((a, (i + .5) / n * W - W / 2, .084), (L - (.0 if k.n == 0 else k.u(0, .5)), W / n - .012, .026), GREY.but(tint=t), .003, (8, 1, 1), grain=0, tint=None)
    elif k.n == 1:
        m = Mat("rubber", "#2b2a29", .92, wear=.2, dirt=.75, var=.08)
        for i in range(5):
            with k.at(-L / 2 + .4 + i * .81, k.u(-.02, .02), 0, rz=k.u(-1.5, 1.5)):
                k.box((0, 0, .013), (.78, W, .026), m.but(tint=m.tint * k.u(.8, 1.3)), .006, (4, 4, 1))
                for y in np.linspace(-.29, .29, 9):
                    k.box((0, y, .0275), (.72, .022, .005), m, .001, detail=True)
    elif k.n == 2:
        m = Mat("concrete", "#a59f93", .92, wear=.4, dirt=.65, var=.1)
        for i in range(8):
            for j in range(2):
                with k.at(-L / 2 + .25 + i * .5, (j - .5) * .43, k.u(0, .006), rz=k.u(-2, 2)):
                    k.box((0, 0, .025), (.475, .41, .05), m.but(tint=m.tint * k.u(.82, 1.12)), .006, (2, 2, 1))
    else:
        for x in np.linspace(-L / 2 + .1, L / 2 - .1, 5):
            k.box((x, 0, .05), (.10, W + .08, .10), RUB, .004), k.box((x, 0, .115), (.041, W + .1, .035), GALV, .003)
        for s in (-1, 1):
            k.box((0, s * W / 2, .150), (L, .006, .036), GALV, .001)
        for y in np.linspace(-W / 2 + .04, W / 2 - .04, 15):
            k.box((0, y, .152), (L, .0045, .030), GALV, 0)
        for x in np.linspace(-L / 2 + .05, L / 2 - .05, 40 if not k.lod else 14):
            k.box((x, 0, .164), (.005, W, .006), GALV, 0)


@kind("roof_steps", 4, {"roof": 1.5}, "roof", scale=(1, 1), budget=6500, coarse=1100)
def roof_steps(k):
    """steps that lead over a run of pipes and down again, with a rail; one of timber"""
    H, W, n = k.each([(.62, .66, 3), (.84, .66, 4), (.55, .72, 3), (.62, .60, 3)])
    top, run = .74, .25
    m = [GALV, Mat("paint", "#c9a22c", .5, .2, wear=.6, dirt=.5), GREY, Mat("paint", "#8f9694", .5, .2, wear=.5, dirt=.5)][k.n]
    x1 = top / 2 + run * (n - 1) + .06
    for s in (-1, 1):
        for t in (-1, 1):
            k.beam((t * x1, s * W / 2, .02), (t * top / 2, s * W / 2, H - .03), .035 if k.n != 2 else .045, .16, m, (0, 0, 1), .003)
            k.box((t * x1, s * W / 2, .012), (.20, .10, .024), RUB, .004)
        k.box((0, s * W / 2, H - .05), (top + .06, .035 if k.n != 2 else .045, .12), m, .003, grain=0)
    for i in range(n):
        z = H * (i + 1) / n
        for t in ((-1, 1) if i < n - 1 else (0,)):
            w = .24 if t else top
            c = (t * (top / 2 + run * (n - 1 - i) - .11), 0, z - .015)
            if k.n == 2:
                for j in range(2 if t else 5):
                    b = w / (2 if t else 5)
                    k.box((c[0] - w / 2 + (j + .5) * b, 0, z - .015), (b - .008, W + .04, .03), GREY.but(tint=GREY.tint * k.u(.8, 1.15)), .003, grain=1)
            else:
                k.box(c, (w, W - .04, .028), m, .003)
                for j in range(int(w / .035)):
                    k.box((c[0] - w / 2 + .02 + j * .035, 0, z + .001), (.012, W - .07, .006), m.but(tint=m.tint * .6), 0, detail=True)
    r = .019
    for s in (-1, 1) if k.n != 3 else (1,):
        P = [(-x1 + .02, s * (W / 2 + .03), .95), (-top / 2, s * (W / 2 + .03), H + .95), (top / 2, s * (W / 2 + .03), H + .95), (x1 - .02, s * (W / 2 + .03), .95)]
        k.tube(fillet(P, .08, 3), r, m if k.n != 2 else GALV, 9), k.tube(fillet([(a, b, c - .46) for a, b, c in P], .05, 2), r * .8, m if k.n != 2 else GALV, 8)
        for x, z0, z1 in ((-x1 + .02, .10, .95), (-top / 2, H - .1, H + .95), (top / 2, H - .1, H + .95), (x1 - .02, .10, .95)):
            k.tube([(x, s * (W / 2 + .03), z0), (x, s * (W / 2 + .03), z1)], r, m if k.n != 2 else GALV, 9)


@kind("roof_rail", 4, {"roof": 2}, "roof", scale=(1, 1), budget=5000, coarse=700)
def roof_rail(k):
    """a rail that isn't screwed down but held by weights, 3 m along x"""
    L = 3.0
    m = [GALV, Mat("paint", "#d8a81e", .45, .2, wear=.5, dirt=.45), Mat("paint", "#e6e3da", .45, .1, wear=.5, dirt=.6), GALV][k.n]
    for x in (-L / 2 + .06, 0, L / 2 - .06):
        k.tube([(x, 0, .05), (x, 0, 1.08)], .021, m, 10)
        k.tube(fillet([(x, 0, .30), (x, .16, .12), (x, 1.05, .08)], .08, 3) if k.n != 3 else [(x, 0, .62), (x, .72, .07)], .019, m, 8), k.tube([(x, -.18, .07), (x, 1.08 if k.n != 3 else .8, .07)], .019, m, 8)
        if k.n in (0, 2):
            k.lathe(fillet([(0, 0), (.17, 0), (.18, .02), (.17, .09), (.05, .115), (0, .115)], .01), Mat("concrete", "#8f8a80", .9, wear=.3, dirt=.6) if k.n == 0 else RUB, 20, c=(x, 1.02, 0))
            k.lathe(fillet([(0, 0), (.10, 0), (.10, .035), (0, .04)], .005), RUB, 14, c=(x, -.16, 0))
        else:
            for y in (.82, .98) if k.n == 1 else (.60, .75):
                k.pillow((x, y, .13), (.30, .17, .12), Mat("canvas", k.pick("#b9a988 #c7b99a #8d8468"), .9, wear=0, dirt=.5), .05, (5, 4, 2), puff=.01)
    for z in (1.06, .58):
        k.tube([(-L / 2, 0, z), (L / 2, 0, z)], .019, m, 9)
    for x in (-L / 2 + .06, 0, L / 2 - .06):
        for z in (1.06, .58):
            k.lathe([(.027, -.035), (.031, -.03), (.031, .03), (.027, .035)], m.but(tint=m.tint * .8), 10, c=(x, 0, z), detail=True)
    k.box((0, -.012, .16), (L, .008, .15), m if k.n in (1, 3) else ALU, .002)
    if k.n == 2:                                                              # a net tied to it
        for i in range(24 if not k.lod else 0):
            x = -L / 2 + (i + .5) * L / 24
            k.tube([(x, 0, .24), (x, .004 * math.sin(i), .58), (x, 0, 1.05)], .0022, Mat("plastic", "#d86a1e", .6, wear=0, dirt=.3), 3)
        for z in np.linspace(.30, 1.0, 7 if not k.lod else 0):
            k.tube([(-L / 2, 0, z), (0, .012, z - .015), (L / 2, 0, z)], .0022, Mat("plastic", "#d86a1e", .6, wear=0, dirt=.3), 3)


@kind("roof_patch", 9, {"roof": 5}, "roof", scale=(.85, 1.2), budget=3500, coarse=260, far=True, own=False)
def roof_patch(k):
    """where a flat roof leaked: sheets of felt laid over it, tar out of a bucket, silver paint, a strip of tape along a seam"""
    g = np.random.default_rng(k.seed)
    TAR, FELT, SILVER, WHITE = (Mat("rubber", "#1e1c1a", .75, wear=0, dirt=.45, var=.12), Mat("rubber", "#5a5854", .95, wear=0, dirt=.5, var=.1), Mat("paint", "#b9bcbc", .42, .35, wear=0, dirt=.5, var=.1), Mat("paint", "#dcdad0", .7, wear=0, dirt=.6, var=.1))

    def blob(cx, cy, rx, ry, z, h, m, n=34, rough=.16, sq=2.0):
        ph = g.uniform(0, TAU, 5)
        a = np.linspace(0, TAU, n, endpoint=False)
        r = 1 + rough * sum(np.sin(a * (j + 2) + ph[j]) / (j + 1.4) for j in range(5)) * .6
        c, s = np.cos(a), np.sin(a)
        q = (np.abs(c) ** sq + np.abs(s) ** sq) ** (-1 / sq)
        k.prism(np.column_stack([cx + rx * r * q * c, cy + ry * r * q * s]), z, z + h, m, .002)

    def sheet(cx, cy, w, d, rz, z, m, lift=0.0):
        with k.at(cx, cy, z, rz=rz):
            k.grid(lambda u, v: np.column_stack([(u - .5) * w, (v - .5) * d, .006 + .006 * vnoise(np.column_stack([u * w, v * d, 0 * u]), .3, int(g.integers(99)), 2) + lift * np.clip(u + v - 1.6, 0, 1) ** 1.5]), 10, 8, m, thick=.005)
    if k.n in (0, 5):                                                         # squares of felt with tar round their edges
        for i in range(2 + k.n // 5):
            x, y, w, d, rz = [(-.45, 0, 1.0, .9, 4), (.52, .18, .9, 1.1, -7), (.1, -.75, 1.3, .5, 12)][i]
            with k.at(x, y, 0, rz=rz):
                blob(0, 0, w / 2 + .07, d / 2 + .07, 0, .004, TAR, 40, .05, 7)
            sheet(x, y, w, d, rz, .004, FELT.but(tint=FELT.tint * g.uniform(.7, 1.4)), .05 if i == 1 else 0)
    elif k.n == 1:
        for i in range(5):
            blob(g.uniform(-.9, .9), g.uniform(-.5, .5), g.uniform(.18, .5), g.uniform(.15, .35), .0008 * i, .004, TAR, 30, .22)
    elif k.n in (2, 6):                                                       # silver, laid on with a broom in strokes
        for i in range(6 if k.n == 2 else 9):
            with k.at(0, -.75 + i * .27 if k.n == 2 else -1.1 + i * .27, 0, rz=g.uniform(-3, 3)):
                blob(g.uniform(-.2, .2), 0, g.uniform(.8, 1.25), .16, .0007 * (i % 3), .003, SILVER.but(tint=SILVER.tint * g.uniform(.8, 1.1)), 36, .07, 5)
    elif k.n in (3, 7):                                                       # a long seam taped over
        m = SILVER if k.n == 3 else WHITE
        P = [(-2.0, 0), (-.6, .03), (.7, -.02), (2.0, .02)]
        for i in range(3):
            a, b = np.array(P[i]), np.array(P[i + 1])
            with k.at(*(a + b) / 2, 0, rz=math.degrees(math.atan2(*(b - a)[::-1]))):
                k.box((0, 0, .003 + .0012 * i), (np.linalg.norm(b - a) + .12, .16, .004), m.but(tint=m.tint * g.uniform(.8, 1.08)), .001, (6, 2, 1))
        for i in range(3):
            blob(g.uniform(-1.6, 1.6), g.uniform(-.1, .1), .22, .16, .006, .003, m, 24, .2)
    elif k.n == 4:                                                            # white elastic coat round a drain
        blob(0, 0, 1.0, .85, 0, .004, WHITE, 44, .10, 3), blob(.1, 0, .30, .28, .004, .002, WHITE.but(tint=WHITE.tint * .55), 26, .2)
        k.lathe([(.05, .004), (.11, .005), (.12, .012), (.10, .016), (.05, .010)], Mat("rust", "#6a4a38", .8, .4), 20, c=(.1, 0, 0))
        for i in range(8):
            a = i * TAU / 8
            k.tube([(.1 + .05 * math.cos(a), .05 * math.sin(a), .012), (.1 + .035 * math.cos(a), .035 * math.sin(a), .075), (.1, 0, .09)], .005, Mat("rust", "#6a4a38", .8, .4), 5, detail=True)
    else:                                                                     # a board and two bricks on a hole, for now
        sheet(0, 0, 1.5, 1.1, 3, .0, Mat("film", "#2f5f9a", .4, wear=0, dirt=.5, cut=False), .16)
        for x, y, r in ((-.6, -.42, 10), (.62, -.40, -20), (-.58, .42, 70), (.1, .05, 34)):
            with k.at(x, y, .016, rz=r):
                k.box((0, 0, .03), (.20, .095, .058), Mat("terracotta", k.pick("#8a4a36 #9a5a42"), .9, wear=.2, dirt=.4), .004)


@kind("weather_station", 4, {"roof": 1.2, "yard": .4}, "aerial", scale=(.95, 1.05), budget=5500, coarse=900)
def weather_station(k):
    """cups that turn, a vane, a white hat of plates round the thermometer, a funnel for rain"""
    H = k.each([2.1, 1.5, 2.6, 1.8])
    W = Mat("plastic", "#e6e5df", .45, wear=.1, dirt=.4)
    if k.n in (0, 2):
        for i in range(3):
            a = i * TAU / 3 + .5
            k.tube([(.62 * math.cos(a), .62 * math.sin(a), .01), (0, 0, .95)], .013, GALV, 7), k.box((.62 * math.cos(a), .62 * math.sin(a), .008), (.10, .10, .016), RUB, .003)
    else:
        k.box((0, 0, .06), (.42, .42, .12), Mat("concrete", "#9c968a", .9, wear=.3, dirt=.6), .01), k.tube([(0, 0, .1), (0, 0, .2)], .03, GALV, 10)
    k.tube([(0, 0, .02), (0, 0, H)], .017, GALV, 10)
    k.tube([(-.42, 0, H - .06), (.42, 0, H - .06)], .011, GALV, 8)
    for i in range(3):                                                        # cups
        a = i * TAU / 3 + k.u(0, 1)
        e = np.array([math.cos(a), math.sin(a), 0]) * .085
        c = np.array([-.42, 0, H + .07])
        k.tube([c, c + e], .003, Mat("plastic", "#26282a", .4), 5)
        with k.at(*(c + e), rz=math.degrees(a), rx=90):
            k.lathe([(0, .026), (.018, .020), (.027, 0), (.024, 0), (.016, .016), (0, .022)], Mat("plastic", "#26282a", .4), 12)
    k.tube([(-.42, 0, H - .06), (-.42, 0, H + .08)], .009, W, 8), k.tube([(.42, 0, H - .06), (.42, 0, H + .06)], .009, W, 8)
    with k.at(.42, 0, H + .07, rz=k.u(0, 360)):
        k.tube([(-.13, 0, 0), (.13, 0, 0)], .004, Mat("plastic", "#26282a", .4), 6), k.lathe([(0, 0), (.012, .004), (0, .03)], Mat("plastic", "#26282a", .4), 8, c=(0, 0, -.01))
        k.prism([(-.15, -.045), (-.07, -.012), (-.07, .012), (-.15, .045)], -.002, .002, W) if k.n == 1 else None
        with k.at(-.11, 0, 0, rx=90):
            k.prism([(-.06, -.05), (.03, -.008), (.03, .008), (-.06, .05)], -.0015, .0015, W)
    z = H - .52
    k.tube([(0, 0, z + .16), (0, -.16, z + .16)], .007, W, 6)                   # shield of plates
    for i in range(7):
        k.lathe([(.02, .010), (.062, 0), (.066, .002), (.024, .014)], W, 18, c=(0, -.16, z + i * .022))
    k.lathe([(0, .015), (.058, 0), (.06, .004), (0, .024)], W, 18, c=(0, -.16, z + .155))
    k.box((0, .05, z - .22), (.20, .10, .26), Mat("paint", "#d6d5cd", .4, .1, wear=.2, dirt=.4), .006), k.box((0, -.002, z - .22), (.17, .006, .22), Mat("paint", "#c4c3bb", .4, .1, wear=.2, dirt=.4), .002)
    if k.n != 1:
        with k.at(0, -.05, z + .36, rx=-52):
            k.box((0, 0, 0), (.30, .008, .22), ALU, .002), k.box((0, -.005, 0), (.28, .003, .20), Mat("ceramic", "#16202e", .12, wear=0, dirt=.3), 0)
        k.tube([(.18, .12, .02), (.18, .12, .55)], .012, GALV, 7), k.lathe([(.05, .52), (.062, .54), (.064, .78), (.058, .78), (.02, .62), (0, .62)], W, 18, c=(.18, .12, 0))
    if k.n == 2:
        k.tube([(0, 0, H), (0, 0, H + .5)], [.006, .002], W, 6)
    k.tube(spline([(.02, .03, z - .35), (.05, .10, .7), (.12, .3, .03), (.5, .5, .012)], 5), .004, RUB, 5)


# ------------------------------------------------------------------ yards
@kind("rotary_airer", 5, {"yard": 2.5, "roof": .8}, "laundry", scale=(.95, 1.05), budget=8000, coarse=1300)
def rotary_airer(k):
    """four arms on a post with lines between them, and what hangs on it; one stands empty"""
    H, A = 1.85, 1.05
    k.tube([(0, 0, 0), (0, 0, H + .1)], .022, ALU, 10), k.lathe([(0, .0), (.10, 0), (.10, .02), (.035, .05), (0, .05)], Mat("concrete", "#98928a", .9, dirt=.6), 16)
    turn = k.u(0, 90)
    ends = []
    for i in range(4):
        a = math.radians(turn + i * 90)
        e = np.array([math.cos(a), math.sin(a), 0])
        ends.append(e)
        k.tube([e * .02 + [0, 0, H - .55], e * A + [0, 0, H + .22]], .011, ALU, 7), k.tube([e * .03 + [0, 0, H - .05], e * A * .52 + [0, 0, H - .16]], .007, ALU, 6)
    k.lathe([(.022, H - .60), (.042, H - .58), (.042, H - .50), (.022, H - .48)], Mat("plastic", "#2f6a4a", .5), 14), k.lathe([(.022, H - .1), (.04, H - .08), (.04, H - .02), (0, H + .13)], Mat("plastic", "#2f6a4a", .5), 14)
    zl = lambda t: H - .55 + .77 * t  # noqa: E731
    line = Mat("plastic", "#dfe3dc", .5, wear=0, dirt=.2)
    for t in (.42, .56, .70, .84, .97):
        for i in range(4):
            a, b = ends[i] * A * t, ends[(i + 1) % 4] * A * t
            k.tube([(*a[:2], zl(t)), (*((a + b) / 2)[:2], zl(t) - .02), (*b[:2], zl(t))], .002, line, 4, simplify=False)
    if k.n == 3:
        return
    cols = k.each([["#e9e6dc", "#c9d6de", "#7f9a86"], ["#c8503c", "#e0c98a", "#2f4a6a"], ["#e9e6dc", "#e9e6dc", "#d9b0a8"], [], ["#3a3c40", "#6a7f9a", "#c9c2b0", "#a83a4a"]])
    sd = k.seed % 61
    for t, sides in ((.97, (0, 1, 3)), (.70, (0, 2, 1))):
        for i in sides:
            a, b = ends[i] * A * t, ends[(i + 1) % 4] * A * t
            L = np.linalg.norm(b - a)
            d, n = (b - a) / L, np.array([ends[i][0] + ends[(i + 1) % 4][0], ends[i][1] + ends[(i + 1) % 4][1], 0]) / math.sqrt(2)
            s = .10
            while s < L - .32:
                w = min(L - .08 - s, k.u(.32, .85))
                h = k.u(.45, .95) if w < .6 else k.u(.8, 1.1)
                h = min(h, zl(t) - .35)
                c = lin(k.pick(cols)) * k.u(.85, 1.08)

                def fn(u, v, s=s, w=w, h=h, q=k.u(0, 9)):
                    p = a[None] + (s + w * u)[:, None] * d
                    o = .035 * v ** 1.2 * np.sin(u * w * 15 + q + 1.2 * np.sin(u * 4)) + .07 * v ** 1.6 * np.sin(q + sd)
                    p = p + o[:, None] * n
                    p[:, 2] = zl(t) - .02 * np.sin(np.clip((s + w * u) / L, 0, 1) * math.pi) - h * v - .012 * np.sin(u * math.pi * max(2, round(w / .25))) ** 2 * (1 - v)
                    return p
                k.grid(fn, max(6, int(w * 24)), 8, Mat("canvas", c, .95, wear=0, dirt=.08, var=.05, dust=0), thick=.0025)
                for q in (s + .03, s + w - .03):
                    p = a + d * q
                    k.box((p[0], p[1], zl(t) - .018), (.010, .012, .055), Mat("wood", k.pick("#c9a878 #3a7ab0 #d8502c"), .7, wear=0, dirt=.2), .001, detail=True)
                s += w + k.u(.03, .22)


@kind("bean_canes", 5, {"yard": 2, "front_yard": .25}, "garden", scale=(.92, 1.1), budget=8300, coarse=1100, grown=True)
def bean_canes(k):
    """canes tied at the top like a tent, with beans, peas or sweet peas climbing up them; one in winter with only the string"""
    n, H, r = k.each([(7, 1.95, .46), (6, 1.7, .40), (8, 2.1, .50), (7, 1.9, .46), (6, 1.8, .42)])
    top = np.array([0, 0, H * .92])
    bed(k, r * 2.5, r * 2.5, .05, k.n, .03, 12, 12)
    for i in range(n):
        a = i * TAU / n + .2
        f = np.array([r * math.cos(a), r * math.sin(a), .0])
        P = [f, top + (top - f) * .10 + [0, 0, 0]]
        k.tube(P, .0075, CANE, 6)
        if k.n == 3:
            continue
        m = int({0: 26, 1: 10, 2: 8}[k.lod])
        for j in range(m):
            t = (j + .5) / m * k.u(.86, 1.0)
            p = f + (top - f) * t
            b = j * 2.4 + i
            d = np.array([math.cos(b), math.sin(b), k.u(-.1, .5)])
            L = k.u(.09, .14) * (1.15 - .5 * t) * {0: 1, 1: 1.7, 2: 2.0}[k.lod]
            if k.n in (0, 2, 4):
                card(k, f"serrate_{j % 2}", p + d * .02, np.array([d[0] * .7, d[1] * .7, .7]), L * 1.35, up=d, cup=-.25, tint=lin("#a9c878") * k.u(.75, 1.25), stalk=True)
            else:
                sprig(k, f"twig_vinca_{j % 2}", p, d, L * 1.3, droop=.3, tint="#a8c48a")
            if j % 4 == 1 and k.lod == 0:
                if k.n in (0, 4):
                    q = p + d * .05
                    k.tube([q, q + [d[0] * .02, d[1] * .02, -.07], q + [d[0] * .01, d[1] * .01, -.15]], [.003, .0055, .002], STEM.but(tint=lin("#7fa04a" if k.n == 0 else "#7a3a5a")), 6)
                elif k.n in (1, 2):
                    card(k, f"floret_{j % 5}", p + d * .07, d + [0, 0, .4], .05, tint=lin(k.pick("#d85a9a #a86ad0 #f0e6f0 #c83a5a" if k.n == 1 else "#d8402a #e06a3a")), cup=.4)
    for z, q in ((H * .30, .68), (H * .56, .40)) if k.n != 1 else ((H * .25, .73), (H * .45, .52), (H * .65, .31)):
        P = [(r * q * math.cos(i * TAU / n + .2), r * q * math.sin(i * TAU / n + .2), z) for i in range(n)]
        k.tube(P, .0025, TWINE, 4, closed=True, simplify=False)
    k.lathe([(.022, -.03), (.030, -.02), (.030, .02), (.022, .03)], TWINE, 9, c=tuple(top))


@kind("corn_patch", 4, {"yard": 1.5, "front_yard": .2}, "garden", scale=(.9, 1.1), budget=8300, coarse=1300, grown=True)
def corn_patch(k):
    """a dozen stalks of corn in a square, man high, with ears and tassels; one gone dry"""
    dry = k.n == 3
    nx, ny, H = k.each([(4, 3, 1.9), (3, 3, 1.6), (5, 2, 2.1), (4, 3, 1.8)])
    bed(k, nx * .34 + .3, ny * .36 + .3, .05, k.n)
    base = lin("#c9b06a" if dry else "#7d9a4a")
    m = Mat("blade", "#ffffff", .6, wear=0, dirt=.05, var=.06)
    for i in range(nx):
        for j in range(ny):
            x, y, h = (i - (nx - 1) / 2) * .34 + k.u(-.04, .04), (j - (ny - 1) / 2) * .36 + k.u(-.04, .04), H * k.u(.82, 1.08)
            lx, ly = k.u(-.07, .07), k.u(-.07, .07)
            P = spline([(x, y, .02), (x + lx * .3, y + ly * .3, h * .45), (x + lx, y + ly, h * .9)], 5)
            k.tube(P, np.linspace(.012, .005, len(P)), STEM.but(tint=base * .9), 6 if not k.lod else 4)
            a0 = k.u(0, 180)
            nl = {0: 9, 1: 6, 2: 5}[k.lod]
            for q in range(nl):
                t = .12 + .72 * q / nl
                p = P[int(t * (len(P) - 1))]
                p = p + (P[min(len(P) - 1, int(t * (len(P) - 1)) + 1)] - p) * .5
                blade(k, p, a0 + 180 * q + k.u(-22, 22), k.u(24, 40), h * k.u(.32, .42), .062 * {0: 1, 1: 1.4, 2: 1.7}[k.lod], m, k.u(-40, 40), k.u(.75, 1.15) + (.35 if dry else 0), .18, {0: 6, 1: 4, 2: 3}[k.lod], (.7, .25), 1 if k.lod else 2, base * k.u(.75, 1.2) * 1.5)
            for q in range({0: 7, 1: 3, 2: 0}[k.lod]):                             # tassel
                a = q * 2.4
                e = P[-1]
                k.tube([e, e + [.03 * math.cos(a), .03 * math.sin(a), .12], e + [.09 * math.cos(a), .09 * math.sin(a), .17 + .02 * (q % 3)]], .003 if not k.lod else .006, STEM.but(tint=lin("#c8b274")), 4)
            if (i + j) % 2 == 0 and k.lod < 2:                                     # an ear in its husk
                t = k.u(.42, .55)
                p = P[int(t * (len(P) - 1))]
                a = math.radians(a0 + 90)
                d = np.array([math.cos(a) * .45, math.sin(a) * .45, .9])
                k.tube([p, p + d * .05, p + d * .14, p + d * .21], [.010, .022, .021, .007], STEM.but(tint=base * 1.15), 8), k.tube([p + d * .20, p + d * .24 + [.01, 0, -.01]], [.006, .003], Mat("fleece", "#7a4a2a", .9, wear=0), 4, detail=True)


@kind("veg_rows", 6, {"yard": 2.5, "front_yard": .3}, "garden", scale=(.92, 1.08), budget=8300, coarse=1300, grown=True)
def veg_rows(k):
    """three rows in the earth: lettuces, cabbages, chard, leeks, kale and marigolds, squash that runs all over"""
    W, D = 2.2, 1.35
    g = np.random.default_rng(k.seed)

    def soil(u, v):
        x, y, r = patch(u, v, W + .15, D + .15, k.n)
        e = np.clip((1 - r) * 7, 0, 1) ** .7
        return np.column_stack([x, y, e * (.05 + .045 * np.cos(y / D * 3 * TAU) + .03 * (vnoise(np.column_stack([x, y, 0 * x]), .13, k.n, 3) - .4)) - .02 * (1 - e)])
    k.grid(soil, 22, 21, SOIL, uvfn=lambda u, v: (u * W, v * D))
    big, near = {0: 1, 1: 1.5, 2: 1.9}[k.lod], k.lod == 0
    for j in range(3):
        y = (j - 1) * D / 3 + D * 0
        what = [["lettuce", "red", "lettuce"], ["cabbage", "cabbage", "red cabbage"], ["chard", "chard", "leek"], ["leek", "leek", "lettuce"], ["kale", "marigold", "kale"], ["squash", "", "squash"]][k.n][j]
        step = {"lettuce": .24, "red": .24, "cabbage": .40, "red cabbage": .40, "chard": .30, "leek": .13, "kale": .38, "marigold": .26, "squash": .8, "": 9}[what]
        for x in np.arange(-W / 2 + .18 + step * .2, W / 2 - .12, step if k.lod < 2 or step > .2 else step * 2):
            if g.random() < .07:
                continue
            p = np.array([x + g.uniform(-.02, .02), y + g.uniform(-.02, .02), .09])
            if "cabbage" in what:
                c = lin("#9db8a0" if what == "cabbage" else "#7a5a78")
                ball(k, p + [0, 0, .06], .085, Mat("leaf", c * 1.15, .5, wear=0, dirt=.05, cut=False), (1, 1, .85), 10, 6)
                for i in range(10 if near else 5):
                    a, q = i * 2.4, i / 10
                    d = np.array([math.cos(a), math.sin(a), .25 + .7 * (1 - q)])
                    card(k, f"bigleaf_{i % 4}", p + d * .02, np.array([-d[0], -d[1], 1.1]), (.20 + .05 * q) * (1.2 if not near else 1), up=d, cup=.45, tint=c * g.uniform(.8, 1.2) * 1.4, stalk=True, n_=3 if near else 2)
            elif what in ("lettuce", "red", "kale"):
                c = lin({"lettuce": "#a3c060", "red": "#8a4a44", "kale": "#5a7560"}[what])
                for i in range((13 if what != "kale" else 11) if near else 6):
                    a, q = i * 2.4, i / 13
                    d = np.array([math.cos(a), math.sin(a), .3 + 1.3 * (1 - q)])
                    b = p + [0, 0, .16 * (1 - q) if what == "kale" else 0]
                    card(k, f"bigleaf_{(i + j) % 4}", b, np.array([-d[0], -d[1], .9]), (.12 + .05 * q) * (1.6 if what == "kale" else 1) * (1.25 if not near else 1), up=d, cup=.45, tint=c * g.uniform(.75, 1.25) * 1.45, stalk=True, n_=3 if near else 2)
                if what == "kale":
                    k.tube([p - [0, 0, .04], p + [0, 0, .20]], .012, STEM, 6)
            elif what == "chard":
                c = lin(g.choice(["#c83a4a", "#e0a83a", "#e8e0d0", "#d85a7a"]))
                for i in range(8 if near else 4):
                    a = i * 2.4
                    d = np.array([math.cos(a) * .5, math.sin(a) * .5, 1.0])
                    d /= np.linalg.norm(d)
                    h = g.uniform(.11, .18)
                    k.tube([p - [0, 0, .02], p + d * h], [.007, .004], Mat("ceramic", c, .4, wear=0, dirt=0), 5), card(k, f"bigleaf_{i % 4}", p + d * h, np.array([-d[0], -d[1], .6]), g.uniform(.20, .27) * (1.2 if not near else 1), up=d + [d[0] * .8, d[1] * .8, 0], cup=.3, tint=lin("#6f9050") * g.uniform(.7, 1.2) * 1.3, stalk=True, n_=3 if near else 2)
            elif what == "leek":
                k.tube([p - [0, 0, .03], p + [0, 0, .11]], .011, Mat("ceramic", "#d8dcc0", .5, wear=0, dirt=.1), 7)
                for i in range(5 if near else 3):
                    blade(k, p + [0, 0, .09], (i % 2) * 180 + 90 + g.uniform(-18, 18), 10 + 9 * i, g.uniform(.28, .40), .026 * big, Mat("blade", "#ffffff", .5, wear=0, dirt=.05), 0, .5 + .14 * i, .35, 5 if near else 3, (.9, .2), 2 if near else 1, lin("#6f8f7a") * g.uniform(.8, 1.15) * 1.5)
            elif what == "marigold":
                for i in range(9 if near else 4):
                    a = i * 2.4
                    d = np.array([math.cos(a), math.sin(a), 1.0])
                    sprig(k, f"fern_{i % 2}", p, d, g.uniform(.12, .20) * big, droop=.1, tint="#8aa860")
                    if i % 2 == 0:
                        card(k, f"floret_{i % 5}", p + d * .13, (d[0] * .3, d[1] * .3, 1), .055 * big, tint=lin("#f0902a") * g.uniform(.8, 1.15), cup=.3)
            else:                                                                  # squash: big leaves on stalks, and what grows below them
                for i in range(12 if near else 7):
                    a, q = g.uniform(0, TAU), g.uniform(.05, .52)
                    b = p + [math.cos(a) * q, math.sin(a) * q * .7, 0]
                    b = np.clip(b, (-W / 2, -D / 2, 0), (W / 2, D / 2, 1))
                    h = g.uniform(.16, .34)
                    k.tube([b - [0, 0, .05], b + [.02, .02, h]], .005, STEM, 5), card(k, f"bigleaf_{i % 4}", b + [.02, .02, h], (math.cos(a) * .4, math.sin(a) * .4, 1), g.uniform(.24, .36) * (1.15 if not near else 1), up=(math.cos(a), math.sin(a), 0), cup=-.18, tint=lin("#7a9a50") * g.uniform(.75, 1.2) * 1.4, n_=3 if near else 2)
                q = p + [.12, -.14, -.02]
                k.lathe([(0, 0), (.06, .005), (.095, .05), (.085, .10), (.03, .125), (0, .12)], Mat("ceramic", g.choice(["#e07a22", "#d8a03a", "#5f7a3c"]), .4, wear=0, dirt=.1), 14, c=tuple(q))
    for j in range(3):                                                         # a stick with a tag at the head of each row
        y = (j - 1) * D / 3
        with k.at(-W / 2 + .10, y, .06, rz=k.u(-10, 10) - 90, rx=k.u(-8, 8)):
            k.box((0, 0, .07), (.024, .003, .18), Mat("wood", "#d8c49a", .8, wear=0, dirt=.3), 0), k.box((0, -.002, .13), (.045, .002, .055), Mat("paper", "#efe9d8", .8, wear=0, dirt=.2), 0, detail=True)


@kind("scarecrow", 5, {"yard": .8, "front_yard": .3}, "garden", scale=(.95, 1.05), budget=8000, coarse=1200)
def scarecrow(k):
    """a man of straw on a cross of broomsticks, in clothes that were somebody's"""
    H = 1.72
    k.tube([(0, .02, 0), (0, .02, H)], .018, GREY, 8), k.tube([(-.72, .02, 1.34 + k.u(-.03, .03)), (.72, .02, 1.34 + k.u(-.03, .03))], .015, GREY, 8)
    sh, tr, hat = k.each([("#a83a32", "#3a4f6e", "#c9a65a"), ("#4a6a8a", "#5a4a38", "#3a3028"), ("#d8b04a", "#3f4a3a", "#c9a65a"), ("#e0dccf", "#2f3a50", "#7a3a2a"), ("#5f7a52", "#6a5a48", "#c9a65a")])
    S, T = Mat("canvas", sh, .95, wear=.1, dirt=.35, fade=.4), Mat("canvas", tr, .95, wear=.2, dirt=.45, fade=.4)
    f = lambda a, z, w: 1 + .06 * np.sin(a * 5 + z * 9 + k.n) + .04 * np.sin(a * 11 + z * 23)  # noqa: E731
    a = np.linspace(0, TAU, 21 if not k.lod else 11)[:-1]
    ring = lambda z, w, d, o=0.0: np.column_stack([w * np.cos(a) * f(a, z, w), o + d * np.sin(a) * f(a, z, w), np.full(len(a), z) + .012 * np.sin(a * 3 + z * 9)])  # noqa: E731
    k.loft([ring(.80, .20, .13), ring(.86, .215, .14), ring(1.0, .20, .14), ring(1.18, .215, .145), ring(1.33, .225, .13), ring(1.42, .15, .10), ring(1.46, .07, .07)], S, sharp=75)
    for s in (-1, 1):                                                         # sleeves, legs, straw out of the ends
        P = [(s * .16, 0, 1.34), (s * .34, 0, 1.335), (s * .52, -.01, 1.30), (s * .66, -.01, 1.27 + k.u(-.03, .02))]
        k.tube(P, [.085, .078, .07, .065], S, 11)
        L = [(s * .085, 0, .84), (s * .10, -.015, .60), (s * .115, .0, .36), (s * .12, .02, .20)]
        k.tube(L, [.10, .088, .08, .085], T, 11)
        for e, d in ((np.array(P[-1]), np.array([s, 0, -.25])), (np.array(L[-1]), np.array([0, 0, -1.0]))):
            for i in range(16 if not k.lod else 7):
                q = np.array([math.sin(i * 2.4), math.cos(i * 2.4), math.sin(i * 1.7)]) * .045 * (1 if not k.lod else 1.2)
                k.tube([e - d * .05 + q * .6, e + d * k.u(.08, .16) + q * 1.5], .0028 if not k.lod else .006, Mat("straw", "#c9a95e", .8, wear=0, dirt=.1), 3)
    k.box((0, 0, .83), (.42, .29, .035), Mat("leather", "#4a2f1f", .6), .006)
    if k.n in (0, 4):                                                         # braces
        for s in (-1, 1):
            k.grid(lambda u, v, s=s: np.column_stack([s * (.09 + .02 * v) + (u - .5) * .03, -.148 - .012 * np.sin(v * 3) + .05 * np.clip(v - .75, 0, 1) * 2, .84 + .56 * v]), 1, 9, T, thick=.004)
    elif k.n == 1:
        k.box((-.09, -.152, 1.20), (.10, .008, .12), S.but(tint=lin(sh) * .8), .002), k.box((.08, -.150, 1.02), (.09, .008, .09), Mat("canvas", "#c8a03a", .95), .002)
    ball(k, (0, 0, 1.58), .125, Mat("canvas", "#cbb384", .95, wear=0, dirt=.35), (1, .95, 1.1))
    INK = Mat("canvas", "#2a2320", .9, wear=0)
    for s in (-1, 1):
        ball(k, (s * .045, -.113, 1.61), .015, Mat("ceramic", "#1a1a1a", .3), (1, .5, 1), 9, 6)
    k.tube([(.055 * math.sin(t), -.119 + .02 * abs(math.sin(t)) ** 2, 1.545 - .022 * math.cos(t)) for t in np.linspace(-1.3, 1.3, 9)], .004, INK, 5)
    k.tube([(0, -.118, 1.585), (0, -.155, 1.578)], [.014, .003], Mat("canvas", "#d8702c", .9), 7)
    HT = Mat("straw" if hat == "#c9a65a" else "fleece", hat, .9, wear=0, dirt=.3)
    k.grid(lambda u, v: np.column_stack([(.10 + .15 * v) * np.cos(u * TAU), (.10 + .15 * v) * np.sin(u * TAU), 1.665 - .035 * v ** 2 + .018 * v * np.sin(u * TAU * 2 + k.n)]), 26, 3, HT, closed_u=True, thick=.006)
    k.lathe([(.122, 1.655), (.118, 1.72), (.10, 1.775), (.06, 1.785), (0, 1.775)], HT, 20), k.lathe([(.124, 1.665), (.1235, 1.69), (.121, 1.695)], Mat("canvas", sh, .9), 20)
    if k.n in (2, 3):                                                         # a scarf
        k.lathe(fillet([(.07, 1.425), (.105, 1.435), (.11, 1.475), (.075, 1.49)], .012), Mat("fleece", "#2f5a6a" if k.n == 2 else "#b8322c", .95), 18)
        k.grid(lambda u, v: np.column_stack([.05 + (u - .5) * .08 + .02 * v, -.115 - .05 * np.sin(v * 2.2), 1.45 - .32 * v]), 3, 7, Mat("fleece", "#2f5a6a" if k.n == 2 else "#b8322c", .95), thick=.008)
    if k.n == 4:                                                              # tins that rattle
        for s in (-1, 1):
            k.tube([(s * .5, -.02, 1.24), (s * .5, -.02, 1.0)], .0015, TWINE, 3), k.lathe([(0, .90), (.034, .90), (.034, 1.0), (.031, 1.0), (.031, .905), (0, .905)], CHROME, 14, c=(s * .5, -.02, 0))


@kind("shade_sail", 5, {"yard": 1.2, "roof": .6}, "garden", scale=(.95, 1.05), budget=6500, coarse=1100)
def shade_sail(k):
    """a stretched cloth against the sun on posts, over a yard: three corners or four"""
    c = k.each(["#d8cfb8", "#c86a3a", "#8a9a8c", "#d9b45a", "#b9c4c8"])
    M = Mat("canvas", c, .9, wear=0, dirt=.35, fade=.3)
    Q = k.each([[(-1.6, -1.2, 2.5), (1.6, -1.0, 2.1), (0, 1.6, 2.8)], [(-1.5, -1.3, 2.2), (1.5, -1.3, 2.7), (1.4, 1.3, 2.2), (-1.6, 1.3, 2.7)], [(-1.4, -1.4, 2.7), (1.7, -.9, 2.3), (-.2, 1.7, 2.3)], [(-1.5, -1.1, 2.6), (1.5, -1.3, 2.2), (1.5, 1.3, 2.6), (-1.5, 1.2, 2.2)], [(-1.7, -1.0, 2.2), (1.5, -1.3, 2.8), (.3, 1.6, 2.4)]])
    Q = [np.array(q) for q in Q]
    mid = sum(Q) / len(Q)
    four = len(Q) == 4
    if not four:
        Q = [Q[0], Q[1], Q[2], Q[2]]

    def fn(u, v):
        u2, v2 = u, v
        P = ((1 - u2) * (1 - v2))[:, None] * Q[0] + (u2 * (1 - v2))[:, None] * Q[1] + (u2 * v2)[:, None] * Q[2] + ((1 - u2) * v2)[:, None] * Q[3]
        e = np.stack([4 * u2 * (1 - u2) * (1 - v2) ** 3, 4 * v2 * (1 - v2) * u2 ** 3, (4 * u2 * (1 - u2) * v2 ** 3) if four else 0 * u, 4 * v2 * (1 - v2) * (1 - u2) ** 3], 1)
        return P + (e.sum(1) * .16)[:, None] * (mid - P) * [1, 1, .3]
    k.grid(fn, 16, 14, M, thick=.004, sharp=80)
    st = [ALU, Mat("paint", "#2a2c2e", .45, .2, wear=.3, dirt=.4), GALV, Mat("wood", "#a87a4c", .8, wear=.1, dirt=.4), Mat("paint", "#e4e2da", .4, .1, wear=.3, dirt=.4)][k.n]
    for q in Q[: 4 if four else 3]:
        o = (q - mid) * [1, 1, 0]
        o = o / np.linalg.norm(o)
        f = q + o * .28
        lean = o * .10
        k.tube([(f[0] - lean[0], f[1] - lean[1], 0), (f[0] + lean[0], f[1] + lean[1], q[2] + .10)], .038 if k.n != 3 else .055, st, 12), k.lathe(fillet([(0, 0), (.13, 0), (.13, .03), (.06, .05), (0, .05)], .006), Mat("concrete", "#98928a", .9, dirt=.6), 16, c=(f[0] - lean[0], f[1] - lean[1], 0))
        k.tube([q - o * .02, q + o * .10], .005, CHROME, 6), k.tube([q + o * .10, f + lean * (q[2] / (q[2] + .1)) + [0, 0, 0] - o * .02], .009, CHROME, 7)


@kind("tall_skeleton", 5, {"front_yard": .12, "yard": .3}, "ornament", scale=(1, 1), budget=8300, coarse=1500)
def tall_skeleton(k):
    """the plastic skeleton three metres high that somebody put out one October and never took in again; it wears what the month asks for"""
    B = Mat("plastic", "#d8cfb4", .55, wear=.1, dirt=.45, var=.08)
    D = Mat("plastic", "#1c1a18", .8, wear=0, dirt=0)
    k.box((0, .05, .015), (.95, .70, .03), Mat("paint", "#26282a", .5, .3, wear=.4, dirt=.5), .004)
    bone = lambda a, b, r=.028, e=1.55: (k.tube([a, np.array(a) + (np.array(b) - a) * .08, np.array(a) + (np.array(b) - a) * .2, np.array(a) + (np.array(b) - a) * .8, np.array(a) + (np.array(b) - a) * .92, b], [r * e * .8, r * e, r, r, r * e, r * e * .8], B, 9))  # noqa: E731
    hip, neck = 1.45, 2.36
    for s in (-1, 1):
        kn, an = (s * .20, -.05, .80), (s * .19, .02, .16)
        bone((s * .16, 0, hip - .04), kn, .032), bone(kn, an, .026), bone((s * .225, -.02, .78), (s * .225, .03, .17), .013, 1.2)
        ball(k, (s * .20, -.075, .80), .040, B, (1, .7, 1), 10, 7)
        for i in range(4):
            k.tube([(s * (.165 + .018 * i), .02, .12), (s * (.16 + .027 * i), -.10, .07), (s * (.16 + .032 * i), -.24 + .02 * i, .045)], .012, B, 6)
        k.box((s * .19, .05, .09), (.07, .13, .08), B, .02)
        k.grid(lambda u, v, s=s: np.column_stack([s * (.05 + .16 * np.sin(v * math.pi * .55)), -.02 + .13 * np.cos(u * math.pi * 1.1 + .1) * (.5 + .5 * v), hip - .12 + .30 * v]), 7, 6, B, thick=.022)
    k.box((0, .06, hip + .04), (.12, .06, .20), B, .02)
    n = 13
    for i in range(n):                                                        # the back
        t = i / (n - 1)
        k.lathe([(0, 0), (.040, 0), (.044, .012), (.044, .040), (.040, .052), (0, .052)], B, 10, c=(0, .055 - .05 * math.sin(t * math.pi), hip + .16 + t * (neck - hip - .16)))
        k.tube([(0, .08 - .05 * math.sin(t * math.pi), hip + .18 + t * (neck - hip - .16)), (0, .14 - .05 * math.sin(t * math.pi), hip + .15 + t * (neck - hip - .16))], [.014, .006], B, 5, detail=True)
    for i in range(8):                                                        # ribs
        z, w, d = 2.24 - i * .068, .15 + .075 * math.sin((i + 1.5) / 9 * math.pi), .13 + .04 * math.sin((i + 1) / 9 * math.pi)
        for s in (-1, 1):
            k.tube([(s * w * math.sin(t), .05 - d * .62 * (1 - math.cos(t)) , z + .02 - .09 * (t / math.pi)) for t in np.linspace(.12, math.pi * (.93 if i < 6 else .62), 9)], .0125, B, 6)
    k.box((0, -.115, 2.02), (.055, .022, .32), B, .008)
    for s in (-1, 1):
        k.tube([(0, -.10, 2.28), (s * .14, -.07, 2.31), (s * .27, .02, 2.33)], .015, B, 7), k.grid(lambda u, v, s=s: np.column_stack([s * (.10 + .17 * u), .115 + 0 * u, 2.32 - .26 * v * (1 - .7 * np.abs(u - .3))]), 4, 5, B, thick=.014)
        up = (k.n == 1 and s > 0) or k.n == 4
        el = (s * .42, -.05, 1.90) if not up else (s * .50, -.05, 2.18)
        wr = {True: (s * .55, -.12, 2.62), False: (s * .40, -.32, 1.62) if k.n != 3 else (s * .36, -.05, 1.44)}[up]
        bone((s * .29, .02, 2.31), el, .024), bone(el, wr, .018), bone((el[0] + s * .012, el[1] + .02, el[2]), (wr[0] + s * .02, wr[1] + .015, wr[2]), .011, 1.2)
        d = np.array(wr) - el
        d /= np.linalg.norm(d)
        q = np.cross(d, (0, 1, 0)) if abs(d[1]) < .9 else np.array([1.0, 0, 0])
        q /= np.linalg.norm(q)
        k.box(tuple(np.array(wr) + d * .03), (.06, .04, .05), B, .012)
        for i in range(5):
            b = np.array(wr) + d * .05 + q * (i - 2) * .018
            k.tube([b, b + d * .08 + q * (i - 2) * .012, b + d * (.15 if i else .10) + q * (i - 2) * .02 + [0, -.03, -.01]], [.009, .008, .005], B, 5)
    k.tube([(0, .0, neck - .02), (0, -.01, neck + .14)], .034, B, 9)
    z = neck + .30                                                            # the head
    ball(k, (0, .015, z + .02), .165, B, (.92, 1.12, 1.02), 20, 13)
    k.loft([np.column_stack([w * np.cos(t), -.10 + o + d * np.sin(t), np.full(14, h)]) for t in [np.linspace(0, TAU, 14, endpoint=False)] for w, d, h, o in ((.060, .045, z - .225, -.02), (.085, .06, z - .20, 0), (.092, .07, z - .12, .01), (.112, .075, z - .05, .0), (.12, .08, z + .02, 0))], B, sharp=70)
    for s in (-1, 1):
        ball(k, (s * .060, -.165, z - .005), .040, D, (1, .45, 1.05), 12, 8), ball(k, (s * .112, -.105, z - .055), .036, B, (.7, 1.1, .6), 9, 6)
        if k.n in (0, 2):
            ball(k, (s * .060, -.176, z - .005), .017, Mat("ceramic", "#e8c23a", .15, wear=0), (1, .5, 1), 9, 6)
    k.tube([(0, -.178, z - .045), (0, -.172, z - .085)], [.006, .019], D, 7)
    for i in range(8):
        k.box(((i - 3.5) * .0185, -.176 + .0011 * (i - 3.5) ** 2, z - .142), (.016, .014, .030), Mat("ceramic", "#e6dcc0", .4, wear=0, dirt=.2), .003), k.box(((i - 3.5) * .0175, -.172 + .0011 * (i - 3.5) ** 2, z - .178), (.015, .014, .026), Mat("ceramic", "#e6dcc0", .4, wear=0, dirt=.2), .003)
    k.box((0, -.170, z - .160), (.13, .010, .010), D, 0)
    if k.n == 0:                                                              # a straw hat and a garden fork
        H = Mat("straw", "#c9a65a", .85, wear=0, dirt=.3)
        k.lathe([(.165, z + .10), (.34, z + .075), (.345, z + .085), (.17, z + .115), (.15, z + .20), (.10, z + .245), (0, z + .25)], H, 26), k.lathe([(.171, z + .112), (.165, z + .145)], Mat("canvas", "#a83a32", .9), 24)
        k.tube([(.41, -.34, .02), (.41, -.34, 1.95)], .018, CANE, 8), k.box((.41, -.34, 2.0), (.20, .03, .035), RUB, .006)
        for i in range(4):
            k.tube([(.41 + (i - 1.5) * .055, -.34, 2.01), (.41 + (i - 1.5) * .055, -.345, 2.28)], [.007, .003], ALU, 5)
    elif k.n == 1:                                                            # a scarf in the colours of no club
        for a, c in ((0, "#c8322c"), (1, "#efe8d8")):
            k.lathe(fillet([(.05, neck - .01 + .05 * a), (.105, neck + .0 + .05 * a), (.11, neck + .045 + .05 * a), (.055, neck + .06 + .05 * a)], .012), Mat("fleece", c, .95), 16)
        for i in range(8):
            k.box((-.09, -.135 - .003 * i, neck - .03 - .075 * i), (.10, .016, .076), Mat("fleece", "#c8322c" if i % 2 else "#efe8d8", .95), .004)
    elif k.n == 2:                                                            # flowers round its neck, sun glasses
        for i in range(24):
            a = i * TAU / 24
            card(k, f"floret_{i % 5}", (.20 * math.sin(a), -.06 - .13 * math.cos(a) * .9 + .06, 2.30 - .16 * (.5 + .5 * math.cos(a))), (math.sin(a) * .5, -.8 * math.cos(a) - .3, .5), .11, tint=lin(["#e0509a", "#f0c03a", "#f4efe6", "#e8703a"][i % 4]), cup=.3)
        for s in (-1, 1):
            k.box((s * .068, -.192, z + .0), (.105, .012, .072), Mat("ceramic", "#141414", .08, wear=0), .012)
        k.box((0, -.194, z + .02), (.06, .010, .012), Mat("plastic", "#d8407a", .3), .003)
    elif k.n == 3:                                                            # an apron: it cooks
        A = Mat("canvas", "#2f5a7a", .9, wear=.1, dirt=.3)
        k.grid(lambda u, v: np.column_stack([(u - .5) * (.30 + .26 * np.clip(v * 1.6, 0, 1)), -.175 - .05 * np.cos((u - .5) * 2.4) + .012 * np.sin(u * 17), 2.10 - 1.12 * v]), 14, 12, A, thick=.006)
        for s in (-1, 1):
            k.tube([(s * .14, -.18, 2.10), (s * .12, -.06, 2.34), (0, .10, 2.38)], .008, A, 6)
    else:                                                                     # a balloon-red ribbon and both hands up
        with k.at(0, -.13, neck - .02, rx=90):
            k.prism([(-.17, -.07), (0, -.018), (.17, -.07), (.17, .07), (0, .018), (-.17, .07)], -.015, .015, Mat("canvas", "#c8322c", .8), .006), k.lathe([(0, .03), (.03, .025), (.034, 0)], Mat("canvas", "#8a1f1c", .8), 12)
    for s in (-1, 1):                                                         # guys that hold it in the wind
        k.tube([(s * .02, .10, 2.05), (s * .95, .55, .02)], .003, ALU, 4)
        k.tube([(s * .95, .55, .10), (s * .97, .56, -.02)], .007, GALV, 5)


@kind("tree_on_wires", 4, {"yard": 1, "yard_edge": .15}, "garden", scale=(.95, 1.05), budget=8300, coarse=1100, grown=True)
def tree_on_wires(k):
    """a fruit tree trained flat along wires between two posts, 2.6 m along x: three storeys of arms, apples, pears, lemons, or bare"""
    W, H = 2.6, 1.75
    for s in (-1, 1):
        k.box((s * W / 2, .06, H / 2 + .03), (.075, .075, H + .06), GREY.but(tint=GREY.tint * k.u(.8, 1.1)), .005, grain=2)
    Z = (.50, 1.0, 1.5)
    for z in Z:
        k.tube([(-W / 2, .03, z), (W / 2, .03, z)], .0018, GALV, 3)
    bark = Mat("wood_grey", "#6f6252", .95, wear=0, dirt=.3)
    k.tube(spline([(0, 0, -.02), (.02, 0, .5), (-.01, 0, 1.0), (0, 0, 1.52)], 4), np.linspace(.032, .014, 13), bark, 9)
    lf, tint, fr = k.each([("twig_citrus", "#a8b890", "#b03028"), ("twig_broad", "#a8c078", "#b8a83a"), ("twig_lemon", "#ffffff", "#e8c22a"), ("twig_deadtwig", "#b8a890", None)])
    for q, z in enumerate(Z):
        for s in (-1, 1):
            L = W / 2 - .1 - .10 * q * k.u(0, 1)
            P = spline([(0, 0, z - .10), (s * .10, 0, z - .01), (s * L * .5, .0, z + .01), (s * L, 0, z + .03)], 5)
            k.tube(P, np.linspace(.020 - .003 * q, .007, len(P)), bark, 7)
            n = {0: 22, 1: 11, 2: 8}[k.lod]
            for i in range(n):
                p = P[int((.10 + .88 * i / n) * (len(P) - 1))]
                a = k.u(-.7, .7)
                d = np.array([s * k.u(-.2, .6), math.sin(a) - .25, .9 + .3 * math.cos(a) if i % 3 else -.4])
                lab = f"{lf}_{i % (3 if lf in ('twig_laurel', 'twig_lemon', 'twig_deadtwig') else 2)}"
                sprig(k, lab, p, d, k.u(.16, .27) * {0: 1, 1: 1.45, 2: 1.8}[k.lod], up=(0, -1, .3), droop=.15, tint=lin(tint) * k.u(.75, 1.15))
            if fr:
                for i in range({0: 5, 1: 4, 2: 2}[k.lod]):
                    p = np.array([s * L * (.2 + .17 * i) + k.u(-.03, .03), -.05, z - .06])
                    r = .041 if k.n == 0 else .034
                    k.lathe([(0, -r * (1 if k.n != 1 else 1.0)), (r * .75, -r * .7), (r, 0), (r * (.8 if k.n != 1 else .55), r * .75), (r * .2, r * (.9 if k.n != 1 else 1.4)), (0, r * (.85 if k.n != 1 else 1.4))], Mat("ceramic", lin(fr) * k.u(.8, 1.1), .35, wear=0, dirt=.05), 12, c=tuple(p), least=7)
    bed(k, 1.1, .7, .05, k.n, .03, 8, 6)


# ------------------------------------------------------------------ before garages
@kind("car_bits", 9, {"driveway": .5, "kerb_bulk": .3, "alley": .8, "car_repair": 5}, "car parts", scale=(.97, 1.03), budget=7000, coarse=800)
def car_bits(k):
    """what comes off a car and isn't thrown away: a seat, a bumper, a door, a bonnet, an engine on its stand, exhaust pipes, four wheels in a heap, a box full of plugs and hoses, a tail gate"""
    paint = Mat("paint", k.each(["#26282b", "#8a9096", "#a8342c", "#2f4f7a", "#26282b", "#8a5a3a", "#26282b", "#26282b", "#d8d6ce"]), .25, .2, wear=.5, dirt=.5)
    dark = Mat("plastic_grain", "#232426", .6, wear=.3, dirt=.5)
    if k.n == 0:                                                              # a seat
        F = Mat("canvas", "#3a3c42", .95, wear=.3, dirt=.45)
        with k.at(rz=k.u(-20, 20)):
            for s in (-1, 1):
                k.box((s * .19, 0, .025), (.035, .50, .05), ALU, .004)
            k.pillow((0, -.02, .20), (.50, .50, .17), F, .06, (8, 8, 3), puff=.02)
            for s in (-1, 1):
                with k.at(s * .22, -.02, .235, ry=s * -14):
                    k.pillow((0, 0, 0), (.10, .48, .13), F.but(tint=F.tint * .8), .045, (3, 8, 3))
            with k.at(0, .27, .26, rx=-16):
                k.pillow((0, .0, .32), (.48, .14, .62), F, .055, (8, 3, 10), puff=.02)
                for s in (-1, 1):
                    k.pillow((s * .21, -.045, .28), (.10, .13, .46), F.but(tint=F.tint * .8), .045, (3, 3, 8))
                k.pillow((0, -.01, .76), (.28, .11, .18), F, .05, (5, 3, 4)), k.tube([(-.06, 0, .60), (-.06, 0, .70)], .007, CHROME, 6), k.tube([(.06, 0, .60), (.06, 0, .70)], .007, CHROME, 6)
            k.box((.275, .20, .20), (.03, .13, .10), dark, .01)
    elif k.n == 1:                                                            # a bumper leans on the wall
        with k.at(0, 0, 0, rx=-14, rz=2):
            def f(u, v):
                x = (u - .5) * 1.72
                e = np.abs(u * 2 - 1)
                y = .30 * e ** 5 + .02 * np.cos(v * math.pi * 1.6)
                return np.column_stack([x * (1 - .04 * e ** 6), y - .10 * np.sin(v * math.pi) ** .6, .03 + .50 * v])
            k.grid(f, 26, 9, paint, thick=.006)
            k.box((0, -.095, .16), (.95, .018, .11), dark, .008)
            for i in range(9 if not k.lod else 4):
                k.box((0, -.108, .115 + .092 * i / (8 if not k.lod else 3)), (.90, .006, .005), dark.but(tint=dark.tint * 2.2), 0)
            for s in (-1, 1):
                ball(k, (s * .62, -.075, .17), .05, Mat("ceramic", "#c8d2d6", .08, wear=0), (1, .35, 1), 14, 8)
    elif k.n in (2, 8):                                                       # a door; a tail gate
        P = [(-.52, .02), (.50, .02), (.55, .30), (.54, .66), (-.55, .66), (-.56, .25)] if k.n == 2 else [(-.62, .02), (.62, .02), (.64, .34), (.60, .60), (-.60, .60), (-.64, .34)]
        with k.at(0, 0, 0, rx=-13, rz=k.u(-3, 3)):
            with k.at(rx=90):
                k.prism(P, -.05, .04, paint, .015, steps=2)
                Q = [(-.55, .66), (.54, .66), (.20, 1.08), (-.42, 1.08)] if k.n == 2 else [(-.60, .60), (.60, .60), (.50, 1.02), (-.50, 1.02)]
                q = np.array(Q)
                c = q.mean(0)
                k.prism(Q, -.035, .025, paint.but(tint=paint.tint * .8), .006, holes=[c + (q - c) * .86])
                k.prism(c + (q - c) * .87, -.006, -.002, Mat("ceramic", "#3c4a4c", .06, wear=0, dirt=.3))
            if k.n == 2:
                k.box((.36, -.058, .56), (.17, .022, .028), CHROME, .008), k.box((0, -.046, .33), (1.02, .012, .025), dark, .004), k.box((-.56, -.02, .74), (.05, .14, .10), paint, .025)
            else:
                k.box((0, -.05, .30), (.42, .012, .13), Mat("paper", "#d8d6c8", .5), .003)
                for s in (-1, 1):
                    k.box((s * .53, -.045, .44), (.15, .022, .20), Mat("ceramic", "#a81f1c", .12, wear=0), .012)
    elif k.n == 3:                                                            # a bonnet
        with k.at(0, 0, 0, rx=-17):
            k.grid(lambda u, v: np.column_stack([(u - .5) * (1.36 - .16 * v ** 3), -.045 * np.cos((u - .5) * 2.6) - .05 * np.sin(v * 2.4), .02 + 1.02 * v]), 14, 12, paint, thick=.012)
            for s in (-1, 1):
                k.tube([(s * .30, -.10, .10), (s * .22, -.115, .55), (s * .16, -.095, .98)], .010, paint, 6)
    elif k.n == 4:                                                            # an engine on its stand
        A, I = Mat("steel", "#9a9c9a", .5, wear=.2, dirt=.75), Mat("rust", "#5a4a40", .8, .4, wear=.2, dirt=.6)
        St = Mat("paint", "#b8322c", .4, .2, wear=.5, dirt=.5)
        k.box((0, .30, .06), (.80, .06, .06), St, .004), k.box((0, -.02, .06), (.06, .80, .06), St, .004), k.box((0, .30, .44), (.07, .07, .72), St, .004), k.box((0, -.40, .06), (.5, .06, .06), St, .004)
        for x, y in ((-.37, .30), (.37, .30), (-.22, -.40), (.22, -.40)):
            ball(k, (x, y, .025), .025, RUB, (1, .6, 1), 10, 6)
        with k.at(0, .02, .80):
            k.box((0, 0, 0), (.30, .46, .30), I, .015, (3, 4, 3)), k.box((0, 0, .20), (.26, .46, .12), A, .012), k.box((0, 0, .285), (.22, .43, .055), Mat("paint", "#26282b", .4, wear=.4, dirt=.5), .015), k.box((0, 0, -.19), (.22, .42, .10), A, .015)
            k.lathe([(0, 0), (.055, 0), (.062, .02), (.062, .075), (0, .08)], A, 14, c=(.0, 0, -.33))
            for i in range(4):
                y = -.165 + .11 * i
                k.tube(spline([(.13, y, .20), (.24, y, .16), (.27, y * .5 - .02, .0), (.27, -.02, -.12)], 4), .019, I, 8), k.tube(spline([(-.13, y, .20), (-.22, y, .24), (-.26, y, .34)], 4), .022, A, 8)
            k.box((-.27, 0, .37), (.09, .44, .07), A, .02)
            for c, r in (((-.10, -.255, .05), .06), ((.09, -.255, .10), .05), ((0, -.255, -.10), .08)):
                with k.at(*c, rx=90):
                    k.lathe([(0, 0), (r * .9, 0), (r, .008), (r * .86, .016), (r, .024), (r * .9, .03), (0, .03)], ALU, 20)
            k.tube([(-.16, -.275, .05), (.0, -.275, -.18), (.14, -.275, .10), (-.10, -.275, .115)], .006, RUB, 5, closed=True, simplify=False)
            for i in range(3):
                k.tube(spline([(.05 - .05 * i, .1, .31), (.12, -.1 + .1 * i, .40), (.2, .1, .34)], 4), .006, RUB, 5)
        k.box((0, 0, .008), (.62, .55, .010), Mat("cardboard", "#8a7452", .9, dirt=.7), .001)
    elif k.n == 5:                                                            # exhaust pipes
        Ru = Mat("rust", "#7a5a44", .8, .5, wear=.2, dirt=.4)
        with k.at(rz=k.u(-8, 8)):
            k.tube(spline([(-1.0, .05, .04), (-.35, .02, .04), (-.1, .10, .05), (.35, .06, .09)], 5), .026, Ru, 10)
            with k.at(.55, .06, .10, ry=90):
                k.loft([np.column_stack([w * np.cos(t), d * np.sin(t), np.full(16, h)]) for t in [np.linspace(0, TAU, 16, endpoint=False)] for w, d, h in ((.03, .03, -.24), (.08, .12, -.20), (.085, .13, .18), (.03, .03, .23))], Ru, sharp=60)
            k.tube([(.76, .06, .10), (.95, .06, .10), (1.05, .06, .06)], .024, ALU, 10)
        k.tube([(-.6, -.18, .03), (.1, -.24, .03), (.45, -.20, .03)], .022, Ru, 9)
    elif k.n == 6:                                                            # wheels in a heap
        for i in range(4):
            with k.at(k.u(-.03, .03), k.u(-.03, .03), .105 + .205 * i, rz=k.u(0, 360), ry=k.u(-1.5, 1.5)):
                k.lathe(fillet([(.20, -.095), (.29, -.10), (.315, -.07), (.32, 0), (.315, .07), (.29, .10), (.20, .095)], .015), RUB, 30), k.lathe([(.205, -.09), (.19, -.06), (.185, .06), (.205, .09)], ALU, 24)
                k.lathe([(0, .045), (.05, .05), (.055, .035), (0, .03)], ALU, 14)
                for j in range(5 if i == 3 else 0):
                    with k.at(rz=72 * j):
                        k.box((.11, 0, .04), (.16, .05, .022), ALU, .008)
    else:                                                                     # a crate of small things
        k.box((0, 0, .012), (.50, .36, .02), Mat("plastic", "#3a5a7a", .5, wear=.4, dirt=.5), .003)
        for s in (-1, 1):
            k.box((0, s * .175, .13), (.50, .012, .24), Mat("plastic", "#3a5a7a", .5, wear=.4, dirt=.5), .004), k.box((s * .244, 0, .13), (.012, .36, .24), Mat("plastic", "#3a5a7a", .5, wear=.4, dirt=.5), .004)
        k.grid(lambda u, v: np.column_stack([(u - .5) * .47, (v - .5) * .33, .14 + .06 * vnoise(np.column_stack([u, v, 0 * u]), .2, 5, 2)]), 8, 6, Mat("rubber", "#1a1a1b", .7, wear=0, dirt=.4))
        for i in range(7):
            p = np.array([k.u(-.18, .18), k.u(-.12, .12), .20 + .02 * i])
            k.tube(spline([p, p + [k.u(-.1, .1), k.u(-.1, .1), .06], p + [k.u(-.16, .16), k.u(-.1, .1), .02]], 5), k.pick([.012, .018, .007]), k.each([RUB, dark, RUB, ALU]) if i % 3 else Mat("plastic", "#a83a2c", .5), 8)
        for i in range(3):
            with k.at(-.14 + .14 * i, .02 - .06 * (i % 2), .235, rx=k.u(-40, 40), rz=k.u(0, 90)):
                k.lathe([(0, 0), (.045, 0), (.05, .01), (.05, .05), (.045, .06), (0, .06)], ALU if i != 1 else Mat("plastic", "#e08a2a", .4), 16)
        k.lathe([(0, 0), (.055, 0), (.058, .01), (.058, .15), (.03, .18), (.025, .20), (0, .20)], Mat("plastic", "#d8d4c4", .4, dirt=.4), 16, c=(.36, -.05, 0))


@kind("one_wheel", 5, {"stoop": .15, "sidewalk_shop": .1, "cafe": .25, "restaurant": .1}, "bikes", scale=(1, 1), budget=5500, coarse=600)
def one_wheel(k):
    """what people ride to work who don't ride a bicycle: a board with a wheel in the middle, a wheel with two pedals, a folded scooter; and the helmet"""
    if k.n in (0, 3):                                                         # a board on one fat wheel, one end down
        with k.at(0, 0, .0, ry=k.each([13, 0, 0, -13, 0])):
            with k.at(0, 0, .148):
                with k.at(rx=90):
                    k.lathe(fillet([(.07, -.08), (.12, -.085), (.142, -.05), (.146, 0), (.142, .05), (.12, .085), (.07, .08)], .015), RUB, 30), k.lathe([(0, -.07), (.075, -.075), (.075, .075), (0, .07)], ALU, 20)
                for s in (-1, 1):
                    k.box((s * .245, 0, .005), (.20, .235, .035), Mat("wood_finish", "#2b2a2a", .7, wear=.3, dirt=.5), .012, (2, 2, 1)), k.box((s * .245, 0, .0235), (.18, .21, .002), Mat("rubber", "#38393b", .95, wear=0, dirt=.5), 0), k.box((s * .345, 0, -.005), (.05, .22, .05), dark_(k), .018)
                    k.box((0, s * .115, 0), (.62, .022, .045), ALU, .006)
                k.box((.372, 0, .0), (.004, .14, .012), Mat("plastic", "#ffe8c0" if k.n == 0 else "#e0302a", .2, glow=True), .001)
    elif k.n in (1, 4):                                                       # a wheel in a shell
        B = Mat("plastic_grain", k.each(["", "#26282b", "", "", "#3a4a5a"]) or "#26282b", .45, wear=.4, dirt=.4)
        with k.at(0, .03, 0, rx=k.each([0, -9, 0, 0, -9])):
            with k.at(0, 0, .215, rx=90):
                k.lathe(fillet([(.13, -.032), (.19, -.034), (.212, -.018), (.215, 0), (.212, .018), (.19, .034), (.13, .032)], .010), RUB, 32)
            for s in (-1, 1):
                with k.at(0, s * .062, .24, rx=90 * s):
                    k.lathe(fillet([(0, .016), (.12, .018), (.175, .006), (.18, -.02), (0, -.02)], .008), B, 28)
                k.box((0, s * .125, .13), (.20, .10, .018), ALU, .006) if k.n == 1 else k.box((0, s * .092, .21), (.20, .018, .11), ALU, .006)
            k.box((0, 0, .425), (.16, .11, .05), B, .018), k.tube(fillet([(-.06, 0, .445), (-.06, 0, .50), (.06, 0, .50), (.06, 0, .445)], .02), .009, dark_(k), 7)
            k.box((0, -.058, .43), (.07, .004, .016), Mat("plastic", "#e8f4ff", .2, glow=True), .002), k.lathe([(0, .0)] + [(.03, .0), (.03, .004), (0, .004)], ALU, 12, c=(0, 0, .45), detail=True)
    else:                                                                     # an electric scooter, folded
        D = dark_(k)
        with k.at(rz=k.u(-6, 6)):
            k.box((0, 0, .12), (.52, .16, .055), D, .015), k.box((0, 0, .149), (.44, .13, .003), Mat("rubber", "#4a4c4e", .95), 0)
            for x in (-.42, .40):
                with k.at(x, 0, .105, rx=90):
                    k.lathe(fillet([(.05, -.022), (.092, -.024), (.105, -.010), (.105, .010), (.092, .024), (.05, .022)], .006), RUB, 26), k.lathe([(0, -.02), (.055, -.018), (.055, .018), (0, .02)], ALU, 16)
            k.tube([(.26, 0, .12), (.36, 0, .16), (.40, 0, .22)], .024, D, 9), k.tube([(-.26, 0, .13), (-.36, 0, .17), (-.45, 0, .22)], .020, D, 8)
            k.tube([(.40, 0, .22), (.30, 0, .26), (-.42, 0, .30)], [.026, .020, .018], ALU, 10), k.tube([(-.42, -.22, .305), (-.42, .22, .305)], .014, D, 9)
            for s in (-1, 1):
                k.tube([(-.42, s * .14, .305), (-.42, s * .225, .305)], .019, RUB, 9), k.tube([(-.42, s * .12, .31), (-.47, s * .20, .30)], .005, ALU, 5)
            k.box((-.42, 0, .325), (.05, .09, .02), D, .006)
    H = Mat("plastic", k.each(["#d8d6ce", "#c83a2c", "#26282b", "#3a7a8a", "#e0b03a"]), .25, wear=.2, dirt=.3)           # the helmet
    with k.at(k.each([.10, .33, -.05, -.12, .33]), k.each([-.33, -.02, -.32, -.34, -.04]), 0, rz=k.u(0, 360)):
        t = np.linspace(0, math.pi / 2, 9)
        k.lathe([(.094, 0), (.110, .008), (.113, .03)] + [(.113 * math.cos(a) ** .9, .035 + .110 * math.sin(a)) for a in t[1:-1]] + [(0, .145)], H, 26, sy=1.28)
        for i in range(5):                                                                 # slots along the top for the wind
            x = (i - 2) * .036
            P = [(x * (1 - .25 * abs(y) / .1), y, .037 + .110 * math.sqrt(max(0, 1 - (x / .113) ** 2 - (y / .145) ** 2))) for y in np.linspace(-.095, .10, 9)]
            k.tube(P, .0075, dark_(k), 5, flat=.35, up=(0, 0, 1))
        k.box((0, -.150, .042), (.13, .045, .006), dark_(k), .002)
        k.tube(spline([(-.10, .0, .02), (-.13, -.08, .008), (-.02, -.20, .006), (.09, -.13, .008), (.10, 0, .02)], 5), .005, RUB, 5, flat=.4)


def dark_(k):
    return Mat("plastic_grain", "#232426", .55, wear=.3, dirt=.45)
